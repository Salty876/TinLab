#include <metal_stdlib>
using namespace metal;

struct ParticleParams {
    float dt;
    float gravity;
    uint count;
    uint _pad;
};

kernel void step_particles(
    device float* pos_x [[buffer(0)]],
    device float* pos_y [[buffer(1)]],
    device float* pos_z [[buffer(2)]],
    device float* vel_x [[buffer(3)]],
    device float* vel_y [[buffer(4)]],
    device float* vel_z [[buffer(5)]],
    constant ParticleParams& params [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
   if (tid >= params.count) {
    return;
   }

    float px = pos_x[tid];
    float py = pos_y[tid];
    float pz = pos_z[tid];
    float vx = vel_x[tid];
    float vy = vel_y[tid];
    float vz = vel_z[tid];


    vy += params.dt * params.gravity;
    px += params.dt * vx;
    py += params.dt * vy;
    pz += params.dt * vz;
    

    if (py <= 0) {
        py = 0.f;
        if (vy < 0.0f) {
            vy = 0.0f;
        }
    }

    pos_x[tid] = px;
    pos_y[tid] = py;
    pos_z[tid] = pz;
    vel_x[tid] = vx;
    vel_y[tid] = vy;
    vel_z[tid] = vz;
}