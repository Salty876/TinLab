#include "sim_layout.hpp"

namespace {

inline float4 quat_mul(float4 a, float4 b) {
    return float4(
        a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz),
        a.w * b.w - dot(a.xyz, b.xyz)
    );
}

inline float4 quat_conj(float4 q) {
    return float4(-q.xyz, q.w);
}

inline float3 quat_rotate(float4 q, float3 v) {
    float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

inline float3 quat_rotate_inv(float4 q, float3 v) {
    return quat_rotate(quat_conj(q), v);
}

inline float4 quat_normalize_safe(float4 q) {
    float len_sq = dot(q, q);
    if (len_sq < 1e-12f || !isfinite(len_sq)) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    return q / sqrt(len_sq);
}

inline float4 quat_from_rotvec(float3 rotvec) {
    float theta = length(rotvec);
    if (theta > 1e-6f) {
        float half_theta = 0.5f * theta;
        float s = sin(half_theta) / theta;
        return float4(rotvec * s, cos(half_theta));
    }
    float theta_sq = dot(rotvec, rotvec);
    return quat_normalize_safe(
        float4(rotvec * (0.5f - theta_sq / 48.0f), 1.0f - theta_sq * 0.125f)
    );
}

} // namespace

// Buffer slot contract (SharedArena 256-byte aligned offsets):
//   0: SimConfig         (constant)
//   1: body_inv_inertia  (device const, .xyz = diag(1/Ixx, 1/Iyy, 1/Izz), .w = 0)
//   2: body_pos          (device, .xyz = world pos, .w = inv_mass)
//   3: body_prev_pos     (device, .xyz = prev world pos, .w = inv_mass)
//   4: body_quat         (device, (x, y, z, w))
//   5: body_prev_quat    (device, (x, y, z, w))
//   6: body_lin_vel      (device, .xyz = world linear vel, .w = 0)
//   7: body_ang_vel      (device, .xyz = world angular vel, .w = 0)

kernel void rb_predict(
    constant tiny_xpbd::SimConfig& cfg             [[buffer(0)]],
    device const tiny_xpbd::Vec4* body_inv_inertia [[buffer(1)]],
    device tiny_xpbd::Vec4* body_pos               [[buffer(2)]],
    device tiny_xpbd::Vec4* body_prev_pos          [[buffer(3)]],
    device tiny_xpbd::Vec4* body_quat              [[buffer(4)]],
    device tiny_xpbd::Vec4* body_prev_quat         [[buffer(5)]],
    device tiny_xpbd::Vec4* body_lin_vel           [[buffer(6)]],
    device tiny_xpbd::Vec4* body_ang_vel           [[buffer(7)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint total_bodies = cfg.num_envs * cfg.num_bodies;
    if (tid >= total_bodies) {
        return;
    }

    const float dt = cfg.substep_dt;
    const float4 pos_m = body_pos[tid];
    float4 quat = quat_normalize_safe(body_quat[tid]);

    // Snapshot previous pose even for static bodies so derive_vel sees zero delta.
    body_prev_pos[tid] = pos_m;
    body_prev_quat[tid] = quat;

    const float inv_mass = pos_m.w;
    if (inv_mass <= 0.0f) {
        body_quat[tid] = quat;
        body_lin_vel[tid] = float4(0.0f);
        body_ang_vel[tid] = float4(0.0f);
        return;
    }

    float3 pos = pos_m.xyz;
    float3 vel = body_lin_vel[tid].xyz;
    float3 omega = body_ang_vel[tid].xyz;
    const float3 inv_I_b = body_inv_inertia[tid].xyz;

    // Semi-implicit linear prediction under gravity.
    vel += cfg.gravity.xyz * dt;
    pos += vel * dt;

    // Gyroscopic Euler term in body frame when all three principal inertias are finite/positive.
    if (all(inv_I_b > float3(0.0f))) {
        const float3 I_b = 1.0f / inv_I_b;
        float3 omega_b = quat_rotate_inv(quat, omega);
        const float3 gyro = -cross(omega_b, I_b * omega_b);
        omega_b += (gyro * inv_I_b) * dt;
        omega = quat_rotate(quat, omega_b);
    }

    // World-frame angular velocity uses left multiplication: q_next = exp(0.5 * dt * omega) * q.
    const float4 dq = quat_from_rotvec(omega * dt);
    quat = quat_normalize_safe(quat_mul(dq, quat));

    body_pos[tid] = float4(pos, inv_mass);
    body_quat[tid] = quat;
    body_lin_vel[tid] = float4(vel, 0.0f);
    body_ang_vel[tid] = float4(omega, 0.0f);
}

kernel void rb_derive_vel(
    constant tiny_xpbd::SimConfig& cfg          [[buffer(0)]],
    device const tiny_xpbd::Vec4* body_pos      [[buffer(2)]],
    device const tiny_xpbd::Vec4* body_prev_pos [[buffer(3)]],
    device const tiny_xpbd::Vec4* body_quat     [[buffer(4)]],
    device const tiny_xpbd::Vec4* body_prev_quat[[buffer(5)]],
    device tiny_xpbd::Vec4* body_lin_vel        [[buffer(6)]],
    device tiny_xpbd::Vec4* body_ang_vel        [[buffer(7)]],
    uint tid [[thread_position_in_grid]]
) {
    const uint total_bodies = cfg.num_envs * cfg.num_bodies;
    if (tid >= total_bodies) {
        return;
    }

    const float4 pos_m = body_pos[tid];
    if (pos_m.w <= 0.0f) {
        body_lin_vel[tid] = float4(0.0f);
        body_ang_vel[tid] = float4(0.0f);
        return;
    }

    const float dt = cfg.substep_dt;
    if (dt <= 0.0f) {
        return;
    }
    const float inv_dt = 1.0f / dt;

    const float3 lin_vel = (pos_m.xyz - body_prev_pos[tid].xyz) * inv_dt;

    // World-frame delta quaternion: dq = q * conj(q_prev).
    float4 dq = quat_normalize_safe(quat_mul(body_quat[tid], quat_conj(body_prev_quat[tid])));

    // Enforce shortest-arc hemisphere so crossing the q.w sign flip never injects a 2*pi spike.
    if (dq.w < 0.0f) {
        dq = -dq;
    }

    const float sin_half = length(dq.xyz);
    float3 ang_vel;
    if (sin_half > 1e-6f) {
        const float angle = 2.0f * atan2(sin_half, dq.w);
        ang_vel = (dq.xyz / sin_half) * (angle * inv_dt);
    } else {
        ang_vel = dq.xyz * (2.0f * inv_dt);
    }

    body_lin_vel[tid] = float4(lin_vel, 0.0f);
    body_ang_vel[tid] = float4(ang_vel, 0.0f);
}