#pragma once

/*
*  - ALL quaternions follow the following convention: (x, y, z, w)
*  - Env-outer 2d array is just a contigous list of all items for every environment in memory. To Acess a specific item in memory you need
*    to hit a quick env_outer[env_num * item_amt + item_num]
*  - Follow robotics standard. In (x, y, z) coords, +z points towards the sky
*  - May use vec4s for quaternions, static descriptors, and positoons and store inverse mass as the w. For stuff like velocities and other 1D values
     we could flat 1D arrays/lists. NEVER USE vec3s. Actual waste
*  - Our shared buffer stores EVERYTHING the simulation uses, so we gotta make sure evrything gets a 256 byte offset so metal isn't mad/sad.
*  - Do not use size_t, bool or long types in shared structs as both compilers do not agree on that (metal and c++). 
*/


// Compiler switch

#ifdef __METAL_VERSION__
    #include <metal_stdlib>
    using namespace metal;
#else
    #include <cstdint>
    #include <cstddef>
    #include <simd/simd.h>

#endif

namespace tiny_xpbd {
    #ifdef __METAL_VERSION__
    using Vec4 = float4;
    using Int4 = int4;
    #else
    using Vec4 = simd::float4;
    using Int4 = simd::int4;
    #endif


    using VelScalar = float; // Might swithc to half
    using ObsScalar = float; // same here
    using FlagType = uint8_t; // Use this instead of a bool


    #ifdef __METAL_VERSION__
    constexpr constant uint32_t kArenaAlign = 256;
    constexpr constant int32_t kBodyWorldIdx = -1;
    #else
    constexpr uint32_t kArenaAlign = 256;
    constexpr int32_t kBodyWorldIdx = -1;
    #endif

    // The big 5
    struct SimConfig {
        // Should be 64 bytes large with 16 bytes aligned if not bugging
        tiny_xpbd::Vec4 gravity;
        float dt;
        float substep_dt;
        uint32_t num_substeps;
        uint32_t num_iters;
        uint32_t num_envs;
        uint32_t num_bodies;
        uint32_t num_joints;
        uint32_t num_colliders;
        uint32_t num_particles;
        uint32_t num_dist_constraints;
        uint32_t num_tet_constraints;
        uint32_t num_dofs;
        uint32_t obs_dim;
        uint32_t _pad[3]; // keeps sizeof(SimConfig) == 80 (multiple of 16, no implicit padding)
    };

    enum class JointType: uint32_t {
        REVOLUTE = 0,
        FIXED = 1,
        CONTINUOUS = 2,
        PRISMATIC = 3,

        // For the future if we ever do 2dof joints someday no kanye
        SPHERICAL = 4,
        PLANAR = 5,
        CYLINDRICAL = 6,
        UNIVERSAL = 7,
    };

    struct JointDesc {
        // The geometry stuff
        tiny_xpbd::Vec4 local_anchor_a;
        tiny_xpbd::Vec4 local_anchor_b;
        tiny_xpbd::Vec4 local_axis_a;
        tiny_xpbd::Vec4 local_axis_b;
        // The topology stuff
        int32_t body_a;
        int32_t body_b;
        JointType joint_type;
        int32_t dof_idx;
        // The limit and solver stuff
        float lower_limit;
        float upper_limit;
        float compliance;
        float damping;
    };

    enum class ShapeType: uint32_t {
        PLANE = 0,
        SPHERE = 1,
        CAPSULE = 2,
        BOX = 3,
    };

    struct SDFColliderDesc {
        // Transfrom and shape info
        Vec4 local_pos;
        Vec4 local_quat;
        Vec4 dims;
        // Propreties of the collider
        int32_t body_idx;
        ShapeType shape_type;
        float friction;
        float restitution;
    };

    struct DistConstraintDesc {
        uint32_t i;
        uint32_t j;
        float rest_length;
        float compliance;
    };

    struct TetConstraintDesc {
        uint32_t i0;
        uint32_t i1;
        uint32_t i2;
        uint32_t i3;
        float rest_volume;
        float compliance;
    };

    // Shared by metal and c++
    struct ArenaOffsets {
        // 1D blueprint offsets
        uint64_t joints;
        uint64_t colliders;
        uint64_t dist_constraints;
        uint64_t tet_constraints;
        // Rigid body states
        uint64_t body_inv_inertia;
        uint64_t body_pos;
        uint64_t body_prev_pos;
        uint64_t body_quat;
        uint64_t body_prev_quat;
        uint64_t body_lin_vel;
        uint64_t body_ang_vel;
        // Soft body state offsets
        uint64_t particle_pos;
        uint64_t particle_prev_pos;
        uint64_t particle_vel;
        // Control and RL stuff
        uint64_t joint_pos;
        uint64_t joint_vel;
        uint64_t actions;
        uint64_t reset_mask;
        uint64_t obs;
        uint64_t rewards;

        uint64_t total_bytes;
    };

    #ifndef __METAL_VERSION__
    inline uint64_t align_up(uint64_t cursor, uint64_t alignment) {
        cursor = (cursor + alignment - 1) & ~(alignment - 1);
        return cursor;
    }

    inline ArenaOffsets compute_arena_layout(const SimConfig& cfg) {
        uint64_t cursor = 0;
        ArenaOffsets arena = {};
        auto alloc_slice = [&cursor](uint64_t count, uint64_t elem_bytes) {
            cursor = align_up(cursor, kArenaAlign);
            uint64_t start = cursor;
            cursor += static_cast<uint64_t>(count * elem_bytes);
            return start;
        };

        uint64_t total_bodies = static_cast<uint64_t>(cfg.num_envs) * cfg.num_bodies;
        uint64_t total_particles = static_cast<uint64_t>(cfg.num_envs) * cfg.num_particles;
        uint64_t total_dofs = static_cast<uint64_t>(cfg.num_envs) * cfg.num_dofs;
        uint64_t total_obs = static_cast<uint64_t>(cfg.num_envs) * cfg.obs_dim;



        arena.joints = alloc_slice(cfg.num_joints, sizeof(JointDesc));
        arena.colliders = alloc_slice(cfg.num_colliders, sizeof(SDFColliderDesc));


       
        arena.dist_constraints = alloc_slice(cfg.num_dist_constraints, sizeof(DistConstraintDesc));
        arena.tet_constraints = alloc_slice(cfg.num_tet_constraints, sizeof(TetConstraintDesc));
        arena.body_inv_inertia = alloc_slice(total_bodies, sizeof(Vec4));

        arena.body_pos = alloc_slice(total_bodies, sizeof(Vec4));
        arena.body_prev_pos = alloc_slice(total_bodies, sizeof(Vec4));
        arena.body_quat = alloc_slice(total_bodies, sizeof(Vec4));
        arena.body_prev_quat = alloc_slice(total_bodies, sizeof(Vec4));
        arena.body_lin_vel = alloc_slice(total_bodies, sizeof(Vec4));
        arena.body_ang_vel = alloc_slice(total_bodies, sizeof(Vec4));

        arena.particle_pos = alloc_slice(total_particles, sizeof(Vec4));
        arena.particle_prev_pos = alloc_slice(total_particles, sizeof(Vec4));
        arena.particle_vel = alloc_slice(total_particles, sizeof(Vec4));

        arena.joint_pos = alloc_slice(total_dofs, sizeof(float));
        arena.joint_vel = alloc_slice(total_dofs, sizeof(VelScalar));
        arena.actions = alloc_slice(total_dofs, sizeof(float));
        arena.reset_mask = alloc_slice(cfg.num_envs, sizeof(FlagType));
        arena.obs = alloc_slice(total_obs, sizeof(ObsScalar));
        arena.rewards = alloc_slice(cfg.num_envs, sizeof(float));

        arena.total_bytes = align_up(cursor, kArenaAlign);

        return arena;
    }
    #endif

    // Part 4: Cross-compiler ABI layout verification (runs on both C++17 and Metal)
    static_assert(kArenaAlign > 0 && (kArenaAlign & (kArenaAlign - 1)) == 0,
                  "kArenaAlign must be a power of two");

    static_assert(sizeof(Vec4) == 16 && alignof(Vec4) == 16,
                  "Vec4 must be 16 bytes and 16-byte aligned");
    static_assert(sizeof(Int4) == 16 && alignof(Int4) == 16,
                  "Int4 must be 16 bytes and 16-byte aligned");
    static_assert(sizeof(FlagType) == 1 && alignof(FlagType) == 1,
                  "FlagType must be 1 byte");

    static_assert(sizeof(JointType) == 4 && alignof(JointType) == 4,
                  "JointType must be 4 bytes and 4-byte aligned");
    static_assert(sizeof(ShapeType) == 4 && alignof(ShapeType) == 4,
                  "ShapeType must be 4 bytes and 4-byte aligned");

    static_assert(sizeof(SimConfig) == 80 && alignof(SimConfig) == 16,
                  "SimConfig layout mismatch");
    static_assert(sizeof(JointDesc) == 96 && alignof(JointDesc) == 16,
                  "JointDesc layout mismatch");
    static_assert(sizeof(SDFColliderDesc) == 64 && alignof(SDFColliderDesc) == 16,
                  "SDFColliderDesc layout mismatch");
    static_assert(sizeof(DistConstraintDesc) == 16 && alignof(DistConstraintDesc) == 4,
                  "DistConstraintDesc layout mismatch");
    static_assert(sizeof(TetConstraintDesc) == 24 && alignof(TetConstraintDesc) == 4,
                  "TetConstraintDesc layout mismatch");
    static_assert(sizeof(ArenaOffsets) == 168 && alignof(ArenaOffsets) == 8,
                  "ArenaOffsets layout mismatch (19 x uint64_t)");
    


}
