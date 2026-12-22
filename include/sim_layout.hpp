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
}
