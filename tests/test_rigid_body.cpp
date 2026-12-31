#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "sim_layout.hpp"
#include "substep_runner.hpp"

#ifndef TINLAB_SHADER_PATH
#define TINLAB_SHADER_PATH "shaders/rigid_body.metal"
#endif

#ifndef TINLAB_INCLUDE_DIR
#define TINLAB_INCLUDE_DIR "include"
#endif

namespace {

using tiny_xpbd::ArenaOffsets;
using tiny_xpbd::SimConfig;
using tiny_xpbd::SubstepRunner;
using tiny_xpbd::Vec4;
using tiny_xpbd::compute_arena_layout;
using tiny_xpbd::kArenaAlign;

struct AutoreleaseScope {
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    ~AutoreleaseScope() { pool->release(); }
};

template <typename T>
struct MetalPtr {
    T* ptr = nullptr;
    explicit MetalPtr(T* p = nullptr) : ptr(p) {}
    ~MetalPtr() {
        if (ptr != nullptr) {
            ptr->release();
        }
    }
    MetalPtr(const MetalPtr&) = delete;
    MetalPtr& operator=(const MetalPtr&) = delete;
    MetalPtr(MetalPtr&& other) noexcept : ptr(other.ptr) { other.ptr = nullptr; }
    MetalPtr& operator=(MetalPtr&& other) noexcept {
        if (this != &other) {
            if (ptr != nullptr) {
                ptr->release();
            }
            ptr = other.ptr;
            other.ptr = nullptr;
        }
        return *this;
    }
    T* get() const noexcept { return ptr; }
    T* operator->() const noexcept { return ptr; }
    explicit operator bool() const noexcept { return ptr != nullptr; }
};

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("FAIL: " + msg);
    }
}

float len3(Vec4 v) {
    return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

float dist3(Vec4 a, Vec4 b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    const float dz = a.z - b.z;
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

float len4(Vec4 v) {
    return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
}

float dist4(Vec4 a, Vec4 b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    const float dz = a.z - b.z;
    const float dw = a.w - b.w;
    return std::sqrt(dx * dx + dy * dy + dz * dz + dw * dw);
}

float quat_dist(Vec4 a, Vec4 b) {
    return std::min(dist4(a, b), dist4(a, Vec4{-b.x, -b.y, -b.z, -b.w}));
}

Vec4 normalize_quat(Vec4 q) {
    const float n = len4(q);
    return Vec4{q.x / n, q.y / n, q.z / n, q.w / n};
}

// Double-precision CPU oracle matching rb_predict + rb_derive_vel
struct Vec3d {
    double x, y, z;
};
struct Quatd {
    double x, y, z, w; // (x, y, z, w)
};

Vec3d cross_d(Vec3d a, Vec3d b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

double dot_d(Vec3d a, Vec3d b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

double len_d(Vec3d v) {
    return std::sqrt(dot_d(v, v));
}

Quatd quat_mul_d(Quatd a, Quatd b) {
    const Vec3d av{a.x, a.y, a.z};
    const Vec3d bv{b.x, b.y, b.z};
    const Vec3d c = cross_d(av, bv);
    return {
        a.w * b.x + b.w * a.x + c.x,
        a.w * b.y + b.w * a.y + c.y,
        a.w * b.z + b.w * a.z + c.z,
        a.w * b.w - dot_d(av, bv),
    };
}

Quatd quat_conj_d(Quatd q) {
    return {-q.x, -q.y, -q.z, q.w};
}

Quatd quat_norm_d(Quatd q) {
    const double n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    return {q.x / n, q.y / n, q.z / n, q.w / n};
}

Vec3d quat_rotate_d(Quatd q, Vec3d v) {
    const Vec3d qv{q.x, q.y, q.z};
    const Vec3d c1 = cross_d(qv, v);
    const Vec3d t{2.0 * c1.x, 2.0 * c1.y, 2.0 * c1.z};
    const Vec3d c2 = cross_d(qv, t);
    return {v.x + q.w * t.x + c2.x, v.y + q.w * t.y + c2.y, v.z + q.w * t.z + c2.z};
}

Quatd quat_from_rotvec_d(Vec3d rv) {
    const double theta = len_d(rv);
    if (theta > 1e-12) {
        const double half = 0.5 * theta;
        const double s = std::sin(half) / theta;
        return {rv.x * s, rv.y * s, rv.z * s, std::cos(half)};
    }
    return quat_norm_d({0.5 * rv.x, 0.5 * rv.y, 0.5 * rv.z, 1.0});
}

void step_gyro_oracle(Quatd& q, Vec3d& w, Vec3d inv_I_b, double dt, uint32_t substeps) {
    const Vec3d I_b{1.0 / inv_I_b.x, 1.0 / inv_I_b.y, 1.0 / inv_I_b.z};
    for (uint32_t s = 0; s < substeps; ++s) {
        const Quatd q_prev = quat_norm_d(q);
        Vec3d wb = quat_rotate_d(quat_conj_d(q_prev), w);
        const Vec3d Iw{I_b.x * wb.x, I_b.y * wb.y, I_b.z * wb.z};
        const Vec3d g = cross_d(wb, Iw);
        wb.x += (-g.x * inv_I_b.x) * dt;
        wb.y += (-g.y * inv_I_b.y) * dt;
        wb.z += (-g.z * inv_I_b.z) * dt;
        const Vec3d w_next = quat_rotate_d(q_prev, wb);

        const Quatd dq_step = quat_from_rotvec_d({w_next.x * dt, w_next.y * dt, w_next.z * dt});
        q = quat_norm_d(quat_mul_d(dq_step, q_prev));

        // Match rb_derive_vel
        Quatd dq = quat_norm_d(quat_mul_d(q, quat_conj_d(q_prev)));
        if (dq.w < 0.0) {
            dq = {-dq.x, -dq.y, -dq.z, -dq.w};
        }
        const double sin_half = len_d({dq.x, dq.y, dq.z});
        if (sin_half > 1e-12) {
            const double angle = 2.0 * std::atan2(sin_half, dq.w);
            const double scale = (angle / sin_half) / dt;
            w = {dq.x * scale, dq.y * scale, dq.z * scale};
        } else {
            const double scale = 2.0 / dt;
            w = {dq.x * scale, dq.y * scale, dq.z * scale};
        }
    }
}

struct ArenaView {
    MetalPtr<MTL::Buffer> buffer;
    ArenaOffsets offsets{};
    uint8_t* base = nullptr;

    Vec4* slice(uint64_t offset) const {
        return reinterpret_cast<Vec4*>(base + offset);
    }
};

ArenaView make_arena(MTL::Device* device, const SimConfig& cfg) {
    ArenaView a;
    a.offsets = compute_arena_layout(cfg);
    a.buffer = MetalPtr<MTL::Buffer>(
        device->newBuffer(static_cast<NS::UInteger>(a.offsets.total_bytes),
                          MTL::ResourceStorageModeShared));
    require(static_cast<bool>(a.buffer), "Failed to allocate SharedArena MTL::Buffer");
    a.base = static_cast<uint8_t*>(a.buffer->contents());
    std::memset(a.base, 0, static_cast<size_t>(a.offsets.total_bytes));
    return a;
}

SimConfig base_cfg(uint32_t num_envs, uint32_t num_bodies, uint32_t num_substeps, float substep_dt) {
    SimConfig cfg{};
    cfg.gravity = Vec4{0.0f, 0.0f, -9.81f, 0.0f};
    cfg.substep_dt = substep_dt;
    cfg.num_substeps = num_substeps;
    cfg.dt = substep_dt * static_cast<float>(num_substeps);
    cfg.num_iters = 1;
    cfg.num_envs = num_envs;
    cfg.num_bodies = num_bodies;
    return cfg;
}

void test_layout_alignment_and_overlap() {
    SimConfig cfg = base_cfg(16, 5, 10, 1.0f / 600.0f);
    cfg.num_joints = 7;
    cfg.num_colliders = 3;
    cfg.num_particles = 12;
    cfg.num_dist_constraints = 9;
    cfg.num_tet_constraints = 4;
    cfg.num_dofs = 6;
    cfg.obs_dim = 18;

    const ArenaOffsets o = compute_arena_layout(cfg);
    const uint64_t total_bodies = static_cast<uint64_t>(cfg.num_envs) * cfg.num_bodies;
    const uint64_t total_particles = static_cast<uint64_t>(cfg.num_envs) * cfg.num_particles;
    const uint64_t total_dofs = static_cast<uint64_t>(cfg.num_envs) * cfg.num_dofs;
    const uint64_t total_obs = static_cast<uint64_t>(cfg.num_envs) * cfg.obs_dim;

    struct Slice {
        const char* name;
        uint64_t offset;
        uint64_t bytes;
    };
    const std::vector<Slice> slices = {
        {"joints", o.joints, cfg.num_joints * sizeof(tiny_xpbd::JointDesc)},
        {"colliders", o.colliders, cfg.num_colliders * sizeof(tiny_xpbd::SDFColliderDesc)},
        {"dist_constraints", o.dist_constraints, cfg.num_dist_constraints * sizeof(tiny_xpbd::DistConstraintDesc)},
        {"tet_constraints", o.tet_constraints, cfg.num_tet_constraints * sizeof(tiny_xpbd::TetConstraintDesc)},
        {"body_inv_inertia", o.body_inv_inertia, total_bodies * sizeof(Vec4)},
        {"body_pos", o.body_pos, total_bodies * sizeof(Vec4)},
        {"body_prev_pos", o.body_prev_pos, total_bodies * sizeof(Vec4)},
        {"body_quat", o.body_quat, total_bodies * sizeof(Vec4)},
        {"body_prev_quat", o.body_prev_quat, total_bodies * sizeof(Vec4)},
        {"body_lin_vel", o.body_lin_vel, total_bodies * sizeof(Vec4)},
        {"body_ang_vel", o.body_ang_vel, total_bodies * sizeof(Vec4)},
        {"particle_pos", o.particle_pos, total_particles * sizeof(Vec4)},
        {"particle_prev_pos", o.particle_prev_pos, total_particles * sizeof(Vec4)},
        {"particle_vel", o.particle_vel, total_particles * sizeof(Vec4)},
        {"joint_pos", o.joint_pos, total_dofs * sizeof(float)},
        {"joint_vel", o.joint_vel, total_dofs * sizeof(tiny_xpbd::VelScalar)},
        {"actions", o.actions, total_dofs * sizeof(float)},
        {"reset_mask", o.reset_mask, cfg.num_envs * sizeof(tiny_xpbd::FlagType)},
        {"obs", o.obs, total_obs * sizeof(tiny_xpbd::ObsScalar)},
        {"rewards", o.rewards, cfg.num_envs * sizeof(float)},
    };

    require(o.total_bytes % kArenaAlign == 0, "total_bytes not 256-byte aligned");
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (const auto& s : slices) {
        require(s.offset % kArenaAlign == 0, std::string(s.name) + " offset not 256-byte aligned");
        require(s.offset <= o.total_bytes && s.bytes <= o.total_bytes - s.offset,
                std::string(s.name) + " exceeds total_bytes");
        if (s.bytes > 0) {
            ranges.push_back({s.offset, s.offset + s.bytes});
        }
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        require(ranges[i - 1].second <= ranges[i].first, "Arena slice overlap detected");
    }
    std::cout << "[PASS] layout alignment & overlap (total_bytes=" << o.total_bytes << ")\n";
}

void test_free_fall_parity(MTL::Device* device, MTL::CommandQueue* queue, SubstepRunner& runner) {
    constexpr uint32_t kSubsteps = 1000;
    constexpr float kDt = 1.0f / 600.0f;
    const SimConfig cfg = base_cfg(1, 1, kSubsteps, kDt);
    ArenaView a = make_arena(device, cfg);

    const Vec4 p0{0.25f, -0.5f, 10.0f, 0.5f}; // inv_mass = 0.5 (mass = 2 kg)
    const Vec4 v0{1.5f, -0.75f, 2.0f, 0.0f};
    a.slice(a.offsets.body_inv_inertia)[0] = Vec4{1.0f, 1.0f, 1.0f, 0.0f};
    a.slice(a.offsets.body_pos)[0] = p0;
    a.slice(a.offsets.body_quat)[0] = Vec4{0.0f, 0.0f, 0.0f, 1.0f};
    a.slice(a.offsets.body_lin_vel)[0] = v0;
    a.slice(a.offsets.body_ang_vel)[0] = Vec4{0.0f, 0.0f, 0.0f, 0.0f};

    runner.step(queue, a.buffer.get(), a.offsets, cfg);

    // Shadow rb_predict + rb_derive_vel in float32 (matches ULP*inv_dt rounding at z=10)
    Vec4 cp = p0;
    Vec4 cv = v0;
    const float g_f = -9.81f;
    const float dt_f = kDt;
    const float inv_dt_f = 1.0f / kDt;
    for (uint32_t s = 0; s < kSubsteps; ++s) {
        const Vec4 prev = cp;
        cv.z += g_f * dt_f;
        cp.x += cv.x * dt_f;
        cp.y += cv.y * dt_f;
        cp.z += cv.z * dt_f;
        cv.x = (cp.x - prev.x) * inv_dt_f;
        cv.y = (cp.y - prev.y) * inv_dt_f;
        cv.z = (cp.z - prev.z) * inv_dt_f;
    }

    const Vec4 got_p = a.slice(a.offsets.body_pos)[0];
    const Vec4 got_v = a.slice(a.offsets.body_lin_vel)[0];
    require(dist3(got_p, cp) < 1e-4f, "free-fall position mismatch vs float32 reference");
    require(dist3(got_v, cv) < 1e-4f, "free-fall velocity mismatch vs float32 reference");
    require(std::abs(got_p.w - p0.w) < 1e-6f, "inv_mass in body_pos.w was modified");
    std::cout << "[PASS] free-fall parity (pos_err=" << dist3(got_p, cp)
              << ", vel_err=" << dist3(got_v, cv) << ")\n";
}
void test_quat_stability_and_sign_flip(MTL::Device* device, MTL::CommandQueue* queue, SubstepRunner& runner) {
    constexpr uint32_t kChunks = 10;
    constexpr uint32_t kSubstepsPerChunk = 100;
    constexpr float kDt = 1.0f / 240.0f;
    SimConfig cfg = base_cfg(1, 1, kSubstepsPerChunk, kDt);
    cfg.gravity = Vec4{0.0f, 0.0f, 0.0f, 0.0f};
    ArenaView a = make_arena(device, cfg);

    // Symmetric inertia -> zero gyroscopic torque -> omega must remain constant.
    // |omega| * 1000 * (1/240) ~= 46.6 rad (~7.4 revolutions), crossing q.w < 0 repeatedly.
    const Vec4 w0{3.0f, -4.0f, 10.0f, 0.0f};
    a.slice(a.offsets.body_inv_inertia)[0] = Vec4{0.5f, 0.5f, 0.5f, 0.0f};
    a.slice(a.offsets.body_pos)[0] = Vec4{0.0f, 0.0f, 0.0f, 1.0f};
    a.slice(a.offsets.body_quat)[0] = Vec4{0.0f, 0.0f, 0.0f, 1.0f};
    a.slice(a.offsets.body_ang_vel)[0] = w0;

    bool saw_neg_qw = false;
    bool saw_pos_qw = false;
    for (uint32_t c = 0; c < kChunks; ++c) {
        runner.step(queue, a.buffer.get(), a.offsets, cfg);

        const Vec4 q = a.slice(a.offsets.body_quat)[0];
        require(std::abs(len4(q) - 1.0f) < 1e-5f, "quaternion norm drifted");
        if (q.w < -0.1f) {
            saw_neg_qw = true;
        }
        if (c > 0 && q.w > 0.1f) {
            saw_pos_qw = true;
        }
    }

    const Vec4 got_w = a.slice(a.offsets.body_ang_vel)[0];
    require(saw_neg_qw && saw_pos_qw, "test did not cross quaternion w sign flip");
    require(dist3(got_w, w0) < 0.05f, "angular velocity drifted across 1000 substeps");
    std::cout << "[PASS] quat stability & q.w sign flip (w_err=" << dist3(got_w, w0)
              << ", norm=" << len4(a.slice(a.offsets.body_quat)[0]) << ")\n";
}

void test_asymmetric_gyro_oracle(MTL::Device* device, MTL::CommandQueue* queue, SubstepRunner& runner) {
    constexpr uint32_t kSubsteps = 600;
    constexpr float kDt = 1.0f / 600.0f;
    SimConfig cfg = base_cfg(1, 1, kSubsteps, kDt);
    cfg.gravity = Vec4{0.0f, 0.0f, 0.0f, 0.0f};
    ArenaView a = make_arena(device, cfg);

    const Vec4 inv_I{1.0f, 0.5f, 1.0f / 3.0f, 0.0f}; // I = (1, 2, 3)
    const Vec4 q0 = normalize_quat(Vec4{0.1f, -0.2f, 0.3f, 0.9f});
    const Vec4 w0{2.0f, 0.5f, 1.5f, 0.0f};

    a.slice(a.offsets.body_inv_inertia)[0] = inv_I;
    a.slice(a.offsets.body_pos)[0] = Vec4{0.0f, 0.0f, 0.0f, 1.0f};
    a.slice(a.offsets.body_quat)[0] = q0;
    a.slice(a.offsets.body_ang_vel)[0] = w0;

    runner.step(queue, a.buffer.get(), a.offsets, cfg);

    Quatd q_ref{q0.x, q0.y, q0.z, q0.w};
    Vec3d w_ref{w0.x, w0.y, w0.z};
    step_gyro_oracle(q_ref, w_ref, {inv_I.x, inv_I.y, inv_I.z}, kDt, kSubsteps);

    const Vec4 got_q = a.slice(a.offsets.body_quat)[0];
    const Vec4 got_w = a.slice(a.offsets.body_ang_vel)[0];
    const float q_err = quat_dist(got_q, Vec4{
        static_cast<float>(q_ref.x), static_cast<float>(q_ref.y),
        static_cast<float>(q_ref.z), static_cast<float>(q_ref.w)});
    const float w_err = dist3(got_w, Vec4{
        static_cast<float>(w_ref.x), static_cast<float>(w_ref.y),
        static_cast<float>(w_ref.z), 0.0f});

    require(q_err < 1e-3f, "gyro oracle quaternion mismatch");
    require(w_err < 5e-3f, "gyro oracle angular velocity mismatch");
    std::cout << "[PASS] asymmetric gyroscopic tumble vs fp64 oracle (q_err=" << q_err
              << ", w_err=" << w_err << ")\n";
}

void test_static_isolation(MTL::Device* device, MTL::CommandQueue* queue, SubstepRunner& runner) {
    const SimConfig cfg = base_cfg(1, 2, 200, 1.0f / 600.0f);
    ArenaView a = make_arena(device, cfg);

    const Vec4 static_p{1.0f, 2.0f, 3.0f, 0.0f}; // inv_mass == 0
    const Vec4 static_q = normalize_quat(Vec4{0.2f, -0.3f, 0.4f, 0.8f});
    a.slice(a.offsets.body_inv_inertia)[0] = Vec4{0.0f, 0.0f, 0.0f, 0.0f};
    a.slice(a.offsets.body_pos)[0] = static_p;
    a.slice(a.offsets.body_quat)[0] = static_q;
    a.slice(a.offsets.body_lin_vel)[0] = Vec4{5.0f, -6.0f, 7.0f, 0.0f};
    a.slice(a.offsets.body_ang_vel)[0] = Vec4{1.0f, 2.0f, 3.0f, 0.0f};

    a.slice(a.offsets.body_inv_inertia)[1] = Vec4{1.0f, 1.0f, 1.0f, 0.0f};
    a.slice(a.offsets.body_pos)[1] = Vec4{0.0f, 0.0f, 5.0f, 1.0f};
    a.slice(a.offsets.body_quat)[1] = Vec4{0.0f, 0.0f, 0.0f, 1.0f};

    runner.step(queue, a.buffer.get(), a.offsets, cfg);

    require(dist4(a.slice(a.offsets.body_pos)[0], static_p) < 1e-6f, "static body moved");
    require(quat_dist(a.slice(a.offsets.body_quat)[0], static_q) < 1e-6f, "static body rotated");
    require(len3(a.slice(a.offsets.body_lin_vel)[0]) == 0.0f, "static body lin_vel not zero");
    require(len3(a.slice(a.offsets.body_ang_vel)[0]) == 0.0f, "static body ang_vel not zero");
    require(a.slice(a.offsets.body_pos)[1].z < 5.0f, "dynamic neighbor did not fall");
    std::cout << "[PASS] static isolation\n";
}

void test_multi_env_independence(MTL::Device* device, MTL::CommandQueue* queue, SubstepRunner& runner) {
    constexpr uint32_t kEnvs = 8;
    constexpr uint32_t kBodies = 4;
    constexpr uint32_t kSubsteps = 120;
    const SimConfig cfg_all = base_cfg(kEnvs, kBodies, kSubsteps, 1.0f / 600.0f);
    const SimConfig cfg_one = base_cfg(1, kBodies, kSubsteps, 1.0f / 600.0f);

    ArenaView all = make_arena(device, cfg_all);
    auto fill_env = [](ArenaView& view, uint32_t dst_env, uint32_t src_env) {
        for (uint32_t b = 0; b < kBodies; ++b) {
            const uint32_t idx = dst_env * kBodies + b;
            const float fe = static_cast<float>(src_env + 1);
            const float fb = static_cast<float>(b + 1);
            const float inv_m = (b == 0) ? 0.0f : (0.25f * fb);
            view.slice(view.offsets.body_inv_inertia)[idx] =
                (b == 0) ? Vec4{0.0f, 0.0f, 0.0f, 0.0f} : Vec4{0.5f * fb, 0.7f + 0.1f * fe, 0.4f * fb, 0.0f};
            view.slice(view.offsets.body_pos)[idx] = Vec4{fe, -fb, 2.0f + fe, inv_m};
            view.slice(view.offsets.body_quat)[idx] =
                normalize_quat(Vec4{0.1f * fe, -0.05f * fb, 0.2f * fb, 1.0f});
            view.slice(view.offsets.body_lin_vel)[idx] = Vec4{0.3f * fe, -0.2f * fb, 0.5f * fe, 0.0f};
            view.slice(view.offsets.body_ang_vel)[idx] = Vec4{0.4f * fb, -0.3f * fe, 0.6f * fb, 0.0f};
        }
    };

    for (uint32_t e = 0; e < kEnvs; ++e) {
        fill_env(all, e, e);
    }
    runner.step(queue, all.buffer.get(), all.offsets, cfg_all);

    for (uint32_t e = 0; e < kEnvs; ++e) {
        ArenaView solo = make_arena(device, cfg_one);
        fill_env(solo, 0, e);
        runner.step(queue, solo.buffer.get(), solo.offsets, cfg_one);

        for (uint32_t b = 0; b < kBodies; ++b) {
            const uint32_t g = e * kBodies + b;
            require(dist4(all.slice(all.offsets.body_pos)[g], solo.slice(solo.offsets.body_pos)[b]) < 1e-6f,
                    "multi-env body_pos mismatch");
            require(dist4(all.slice(all.offsets.body_quat)[g], solo.slice(solo.offsets.body_quat)[b]) < 1e-6f,
                    "multi-env body_quat mismatch");
            require(dist3(all.slice(all.offsets.body_lin_vel)[g], solo.slice(solo.offsets.body_lin_vel)[b]) < 1e-6f,
                    "multi-env body_lin_vel mismatch");
            require(dist3(all.slice(all.offsets.body_ang_vel)[g], solo.slice(solo.offsets.body_ang_vel)[b]) < 1e-6f,
                    "multi-env body_ang_vel mismatch");
        }
    }
    std::cout << "[PASS] multi-env independence (" << kEnvs << " envs x " << kBodies << " bodies)\n";
}

void test_constraint_pass_rebind_and_validation(MTL::Device* device,
                                                MTL::CommandQueue* queue,
                                                SubstepRunner& runner) {
    constexpr uint32_t kSubsteps = 5;
    constexpr float kDt = 1.0f / 600.0f;
    const SimConfig cfg = base_cfg(1, 1, kSubsteps, kDt);
    ArenaView a = make_arena(device, cfg);
    a.slice(a.offsets.body_inv_inertia)[0] = Vec4{1.0f, 1.0f, 1.0f, 0.0f};
    a.slice(a.offsets.body_pos)[0] = Vec4{0.0f, 0.0f, 5.0f, 1.0f};
    a.slice(a.offsets.body_quat)[0] = Vec4{0.0f, 0.0f, 0.0f, 1.0f};

    // Overwrite slot 0 inside constraint_pass; SubstepRunner must rebind before rb_derive_vel.
    SimConfig poisoned{};
    poisoned.num_envs = 0;
    poisoned.substep_dt = 999.0f;
    uint32_t calls = 0;
    runner.step(queue, a.buffer.get(), a.offsets, cfg,
                [&](MTL::ComputeCommandEncoder* enc, MTL::Buffer*, const ArenaOffsets&, const SimConfig&) {
                    ++calls;
                    enc->setBytes(&poisoned, sizeof(SimConfig), 0);
                });

    const float expected_vz = -9.81f * static_cast<float>(kSubsteps) * kDt;
    require(calls == kSubsteps, "constraint_pass call count mismatch");
    require(std::abs(a.slice(a.offsets.body_lin_vel)[0].z - expected_vz) < 1e-3f,
            "slot 0 was not rebound before rb_derive_vel");
    require(calls == kSubsteps, "constraint_pass call count mismatch");
    require(std::abs(a.slice(a.offsets.body_lin_vel)[0].z - expected_vz) < 1e-3f,
            "slot 0 was not rebound before rb_derive_vel");

    // Pre-flight validation checks
    SimConfig bad_dt = cfg;
    bad_dt.substep_dt = 0.0f;
    bool threw_dt = false;
    try {
        runner.step(queue, a.buffer.get(), a.offsets, bad_dt);
    } catch (const std::invalid_argument&) {
        threw_dt = true;
    }
    require(threw_dt, "expected invalid_argument for substep_dt <= 0");

    ArenaOffsets bad_off = a.offsets;
    bad_off.body_pos += 16;
    bool threw_align = false;
    try {
        runner.step(queue, a.buffer.get(), bad_off, cfg);
    } catch (const std::invalid_argument&) {
        threw_align = true;
    }
    require(threw_align, "expected invalid_argument for unaligned offset");

    std::cout << "[PASS] constraint_pass rebind & pre-flight validation\n";
}

void report_gpu_timing(MTL::Device* device, MTL::CommandQueue* queue, SubstepRunner& runner) {
    constexpr uint32_t kEnvs = 1024;
    constexpr uint32_t kBodies = 4;
    constexpr uint32_t kSubsteps = 100;
    const SimConfig cfg = base_cfg(kEnvs, kBodies, kSubsteps, 1.0f / 600.0f);
    ArenaView a = make_arena(device, cfg);
    for (uint32_t i = 0; i < kEnvs * kBodies; ++i) {
        a.slice(a.offsets.body_inv_inertia)[i] = Vec4{1.0f, 1.0f, 1.0f, 0.0f};
        a.slice(a.offsets.body_pos)[i] = Vec4{0.0f, 0.0f, 5.0f, 1.0f};
        a.slice(a.offsets.body_quat)[i] = Vec4{0.0f, 0.0f, 0.0f, 1.0f};
    }

    runner.step(queue, a.buffer.get(), a.offsets, cfg);
    std::cout << "[INFO] " << kEnvs << " envs x " << kBodies << " bodies x " << kSubsteps
              << " substeps in 1 cmd buffer: " << runner.last_gpu_ms() << " ms GPU\n";
}

} // namespace

int main() {
    AutoreleaseScope pool;
    try {
        MetalPtr<MTL::Device> device(MTL::CreateSystemDefaultDevice());
        require(static_cast<bool>(device), "No Metal device available");

        MetalPtr<MTL::CommandQueue> queue(device->newCommandQueue());
        require(static_cast<bool>(queue), "Failed to create MTL::CommandQueue");

        SubstepRunner runner(device.get(), TINLAB_SHADER_PATH, TINLAB_INCLUDE_DIR);

        test_layout_alignment_and_overlap();
        test_free_fall_parity(device.get(), queue.get(), runner);
        test_quat_stability_and_sign_flip(device.get(), queue.get(), runner);
        test_asymmetric_gyro_oracle(device.get(), queue.get(), runner);
        test_static_isolation(device.get(), queue.get(), runner);
        test_multi_env_independence(device.get(), queue.get(), runner);
        test_constraint_pass_rebind_and_validation(device.get(), queue.get(), runner);
        report_gpu_timing(device.get(), queue.get(), runner);

        std::cout << "All rigid_body tests passed.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}