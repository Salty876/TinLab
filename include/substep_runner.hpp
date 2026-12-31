#pragma once

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <cstdint>
#include <functional>
#include <string>

#include "compute_pipeline.hpp"
#include "sim_layout.hpp"

namespace tiny_xpbd {

class SubstepRunner {
public:
    using ConstraintPass = std::function<void(
        MTL::ComputeCommandEncoder* encoder,
        MTL::Buffer* arena_buffer,
        const ArenaOffsets& offsets,
        const SimConfig& cfg)>;

    SubstepRunner(MTL::Device* device,
                  const std::string& shader_path,
                  const std::string& include_dir)
        : predict_(device, shader_path, "rb_predict", include_dir),
          derive_vel_(device, shader_path, "rb_derive_vel", include_dir) {}

    // Move-only: owns GPU pipeline handles.
    // Leaving `noexcept` off `= default` lets C++17 deduce it from ComputePipeline
    // instead of implicitly deleting the move op if a member isn't marked noexcept.
    SubstepRunner(const SubstepRunner&) = delete;
    SubstepRunner& operator=(const SubstepRunner&) = delete;
    SubstepRunner(SubstepRunner&&) = default;
    SubstepRunner& operator=(SubstepRunner&&) = default;

    void step(MTL::CommandQueue* queue, MTL::Buffer* arena_buffer, const ArenaOffsets& offsets, const SimConfig& cfg, const ConstraintPass& constraint_pass = {}) {
        
        
        // Validation

        if (queue == nullptr || arena_buffer == nullptr) {
            throw std::invalid_argument("Null arguments");
        }

        uint64_t total_bodies = cfg.num_envs * cfg.num_bodies;
        if (cfg.num_substeps == 0 || total_bodies == 0) {
            return;
        }

        if (cfg.substep_dt <= 0.0f) {
            throw std::invalid_argument("substep_dt must be > 0");
        }
        if (static_cast<uint64_t>(arena_buffer->length()) < offsets.total_bytes) {
            throw std::invalid_argument("arena_buffer is smaller than offsets.total_bytes");
        }

        const uint64_t arena_len = static_cast<uint64_t>(arena_buffer->length());
        const uint64_t body_slice_bytes = total_bodies * sizeof(Vec4);


        auto validate_slice = [arena_len, body_slice_bytes](uint64_t offset, const char* name) {
            if (offset % kArenaAlign != 0) {
                throw std::invalid_argument(
                    std::string(name) + " offset is not " + std::to_string(kArenaAlign) + "-byte aligned");
            }
            if (offset > arena_len || body_slice_bytes > arena_len - offset) {
                throw std::invalid_argument(
                    std::string(name) + " slice exceeds arena buffer length");
            }
        };

        validate_slice(offsets.body_inv_inertia, "body_inv_inertia");
        validate_slice(offsets.body_ang_vel, "body_ang_vel");
        validate_slice(offsets.body_lin_vel, "body_lin_vel");
        validate_slice(offsets.body_pos, "body_pos");
        validate_slice(offsets.body_prev_pos, "body_prev_pos");
        validate_slice(offsets.body_quat, "body_quat");
        validate_slice(offsets.body_prev_quat, "body_prev_quat");

        // Pick SIMD-aligned threadgroup size and group count
        MTL::ComputePipelineState* predict_pso = predict_.state();
        MTL::ComputePipelineState* derive_pso  = derive_vel_.state();

        const NS::UInteger max_tg = std::min(
            predict_pso->maxTotalThreadsPerThreadgroup(),
            derive_pso->maxTotalThreadsPerThreadgroup());
        const NS::UInteger simd_w = std::max<NS::UInteger>(1, predict_pso->threadExecutionWidth());
        const NS::UInteger capped = std::min<NS::UInteger>(256, max_tg);
        const NS::UInteger tg_cap = (capped >= simd_w) ? (capped / simd_w) * simd_w : capped;
        const NS::UInteger total_u = static_cast<NS::UInteger>(total_bodies);
        const NS::UInteger rounded_bodies = ((total_u + simd_w - 1) / simd_w) * simd_w;
        const NS::UInteger tg_size = std::max<NS::UInteger>(1, std::min(tg_cap, rounded_bodies));
        const NS::UInteger num_groups = (total_u + tg_size - 1) / tg_size;

        // Autorelease pool + command buffer + serial encoder
        struct AutoreleaseScope {
            NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
            ~AutoreleaseScope() { pool->release(); }
        } autorelease_scope;

        MTL::CommandBuffer* cmd = queue->commandBuffer();
        if (cmd == nullptr) {
            throw std::runtime_error("Failed to create MTL::CommandBuffer");
        }

        MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder(MTL::DispatchTypeSerial);
        if (enc == nullptr) {
            throw std::runtime_error("Failed to create MTL::ComputeCommandEncoder");
        }

        // Bind helper matching shaders/rigid_body.metal slots 0..7
        auto bind_rb_buffers = [&]() {
            enc->setBytes(&cfg, sizeof(SimConfig), 0);
            enc->setBuffer(arena_buffer, static_cast<NS::UInteger>(offsets.body_inv_inertia), 1);
            enc->setBuffer(arena_buffer, static_cast<NS::UInteger>(offsets.body_pos), 2);
            enc->setBuffer(arena_buffer, static_cast<NS::UInteger>(offsets.body_prev_pos), 3);
            enc->setBuffer(arena_buffer, static_cast<NS::UInteger>(offsets.body_quat), 4);
            enc->setBuffer(arena_buffer, static_cast<NS::UInteger>(offsets.body_prev_quat), 5);
            enc->setBuffer(arena_buffer, static_cast<NS::UInteger>(offsets.body_lin_vel), 6);
            enc->setBuffer(arena_buffer, static_cast<NS::UInteger>(offsets.body_ang_vel), 7);
        };

        // Substep encoding loop with exception safety
        const MTL::Size grid_groups = MTL::Size::Make(num_groups, 1, 1);
        const MTL::Size tg_dims     = MTL::Size::Make(tg_size, 1, 1);

        try {
            bind_rb_buffers();

            for (uint32_t s = 0; s < cfg.num_substeps; ++s) {
                enc->setComputePipelineState(predict_pso);
                enc->dispatchThreadgroups(grid_groups, tg_dims);

                if (constraint_pass) {
                    constraint_pass(enc, arena_buffer, offsets, cfg);
                    bind_rb_buffers();
                }

                enc->setComputePipelineState(derive_pso);
                enc->dispatchThreadgroups(grid_groups, tg_dims);
            }
        } catch (...) {
            enc->endEncoding();
            throw;
        }

        enc->endEncoding();
        cmd->commit();
        cmd->waitUntilCompleted();

        if (cmd->status() == MTL::CommandBufferStatusError) {
            NS::Error* err = cmd->error();
            const std::string msg =
                (err != nullptr && err->localizedDescription() != nullptr)
                    ? err->localizedDescription()->utf8String()
                    : "Unknown Metal GPU error";
            throw std::runtime_error("Metal command buffer failed: " + msg);
        }

        const double start_s = cmd->GPUStartTime();
        const double end_s   = cmd->GPUEndTime();
        last_gpu_time_s_ = (end_s >= start_s) ? (end_s - start_s) : 0.0;
    }

    double last_gpu_ms() const noexcept {
        return last_gpu_time_s_ * 1000.0;
    }

private:
    ComputePipeline predict_;
    ComputePipeline derive_vel_;
    double last_gpu_time_s_ = 0.0;
};

} // namespace tiny_xpbd