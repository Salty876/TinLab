#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include "compute_pipeline.hpp"
#include "metal_context.hpp"
#include "shared_arena.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

namespace {

struct ParticleParams {
    float dt;
    float gravity;
    uint32_t count;
    uint32_t _pad;
};

static_assert(sizeof(ParticleParams) == 16, "ParticleParams must match 16-byte MSL layout");

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "[FAIL] " << message << "\n";
        std::exit(1);
    }
}

}  // namespace

int main() {
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();

    {
        constexpr uint32_t kNumParticles = 4096;
        constexpr uint32_t kNumSubsteps = 1000;
        constexpr float kDt = 0.01f;        // 1000 * 0.01s = 10.0s total simulated time
        constexpr float kGravity = -9.81f;  // Drops ~490m in 10s, so all particles settle

        // 1. Initialize Metal device, command queue, and compute pipeline
        MetalContext ctx;
        const std::string shader_path = std::string(TINLAB_SHADER_DIR) + "/particles.metal";
        ComputePipeline pipeline(ctx.device(), shader_path, "step_particles");
        require(pipeline.state() != nullptr, "ComputePipelineState should not be null");

        // 2. Allocate SoA particle buffers inside SharedArena (6 * 16 KB = 96 KB)
        SharedArena arena(ctx.device(), 256 * 1024);
        auto pos_x = arena.allocate<float>(kNumParticles);
        auto pos_y = arena.allocate<float>(kNumParticles);
        auto pos_z = arena.allocate<float>(kNumParticles);
        auto vel_x = arena.allocate<float>(kNumParticles);
        auto vel_y = arena.allocate<float>(kNumParticles);
        auto vel_z = arena.allocate<float>(kNumParticles);

        // 3. Seed initial positions (heights from 1m to 100m) and horizontal drift
        for (uint32_t i = 0; i < kNumParticles; ++i) {
            pos_x.ptr[i] = 0.0f;
            pos_y.ptr[i] = 1.0f + static_cast<float>(i % 100);
            pos_z.ptr[i] = 0.0f;

            vel_x.ptr[i] = 1.0f;
            vel_y.ptr[i] = 0.0f;
            vel_z.ptr[i] = -0.5f;
        }

        ParticleParams params{kDt, kGravity, kNumParticles, 0};

        // 4. Size 1D threadgroup around Apple's 32-wide SIMD-group
        const NS::UInteger simd_width = pipeline.state()->threadExecutionWidth();
        const NS::UInteger max_threads = pipeline.state()->maxTotalThreadsPerThreadgroup();
        const NS::UInteger threads_per_group = std::min<NS::UInteger>(simd_width * 8, max_threads);

        const MTL::Size grid_size = MTL::Size::Make(kNumParticles, 1, 1);
        const MTL::Size tg_size = MTL::Size::Make(threads_per_group, 1, 1);

        std::cout << "Dispatching " << kNumSubsteps << " substeps x " << kNumParticles
                  << " particles (SIMD width=" << simd_width
                  << ", threadgroup=" << threads_per_group << ")\n";

        // 5. Encode all 1,000 substeps into a SINGLE command buffer (zero CPU round-trips)
        MTL::CommandBuffer* cmd = ctx.queue()->commandBuffer();
        require(cmd != nullptr, "Failed to create MTL::CommandBuffer");

        MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder();
        require(enc != nullptr, "Failed to create MTL::ComputeCommandEncoder");

        enc->setComputePipelineState(pipeline.state());
        enc->setBuffer(arena.buffer(), pos_x.offset, 0);
        enc->setBuffer(arena.buffer(), pos_y.offset, 1);
        enc->setBuffer(arena.buffer(), pos_z.offset, 2);
        enc->setBuffer(arena.buffer(), vel_x.offset, 3);
        enc->setBuffer(arena.buffer(), vel_y.offset, 4);
        enc->setBuffer(arena.buffer(), vel_z.offset, 5);
        enc->setBytes(&params, sizeof(ParticleParams), 6);

        for (uint32_t step = 0; step < kNumSubsteps; ++step) {
            enc->dispatchThreads(grid_size, tg_size);
        }

        enc->endEncoding();
        cmd->commit();
        cmd->waitUntilCompleted();

        require(cmd->status() == MTL::CommandBufferStatusCompleted,
                "CommandBuffer did not complete cleanly");
        require(cmd->error() == nullptr, "CommandBuffer reported a Metal execution error");

        // 6. Verify all 4,096 particles settled on the floor AND actually ran all 1,000 steps
        const float expected_x = 1.0f * kDt * static_cast<float>(kNumSubsteps);   // +10.0
        const float expected_z = -0.5f * kDt * static_cast<float>(kNumSubsteps);  // -5.0

        for (uint32_t i = 0; i < kNumParticles; ++i) {
            require(pos_y.ptr[i] == 0.0f, "Particle did not settle at y == 0");
            require(vel_y.ptr[i] == 0.0f, "Settled particle should have vy == 0");
            require(std::fabs(pos_x.ptr[i] - expected_x) < 1e-2f,
                    "Particle pos_x did not integrate across all 1,000 substeps");
            require(std::fabs(pos_z.ptr[i] - expected_z) < 1e-2f,
                    "Particle pos_z did not integrate across all 1,000 substeps");
        }
    }

    pool->release();
    std::cout << "[PASS] All 4,096 particles settled at y == 0 after 1,000 GPU substeps.\n";
    return 0;
}