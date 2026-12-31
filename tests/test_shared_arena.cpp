#include <Foundation/Foundation.hpp>
#include "metal_context.hpp"
#include "shared_arena.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {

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
        // 1. Initialize MetalContext and verify handles
        MetalContext ctx;
        require(ctx.device() != nullptr, "Metal device should not be null");
        require(ctx.queue() != nullptr, "Metal command queue should not be null");
        std::cout << "Using GPU: " << ctx.device()->name()->utf8String() << "\n";

        // 2. Allocate a 4 KB SharedArena
        constexpr uint64_t kCapacity = 4096;
        SharedArena arena(ctx.device(), kCapacity);
        require(arena.buffer() != nullptr, "Arena buffer should not be null");
        require(arena.capacity() == kCapacity, "Arena capacity mismatch");
        require(arena.used() == 0, "Fresh arena should have used() == 0");

        // 3. Default 256-byte alignment & zero-initialization
        auto floats = arena.allocate<float>(3);  // 12 bytes at offset 0
        require(floats.offset == 0, "First slice should start at offset 0");
        require(floats.count == 3, "First slice count mismatch");
        for (uint64_t i = 0; i < floats.count; ++i) {
            require(floats.ptr[i] == 0.0f, "Arena memory should be zero-initialized");
        }

        auto ints = arena.allocate<uint32_t>(5);  // 20 bytes, must align up to 256
        require(ints.offset == 256, "Second slice should align up to 256");
        require(ints.offset % 256 == 0, "Slice offset must be 256-byte aligned");
        require(arena.used() == 256 + 5 * sizeof(uint32_t), "Arena used() mismatch");

        // 4. Unified memory pointer math (write via slice.ptr, read via raw buffer + offset)
        floats.ptr[0] = 1.5f;
        floats.ptr[1] = -2.25f;
        floats.ptr[2] = 42.0f;

        ints.ptr[0] = 100u;
        ints.ptr[4] = 999u;

        auto* base = static_cast<uint8_t*>(arena.buffer()->contents());
        auto* raw_floats = reinterpret_cast<float*>(base + floats.offset);
        auto* raw_ints = reinterpret_cast<uint32_t*>(base + ints.offset);

        require(raw_floats[0] == 1.5f && raw_floats[1] == -2.25f && raw_floats[2] == 42.0f,
                "Float slice pointer math mismatch");
        require(raw_ints[0] == 100u && raw_ints[4] == 999u,
                "Uint32 slice pointer math mismatch");

        // 5. Invalid alignment rejection
        bool caught_bad_align = false;
        try {
            (void)arena.allocate<float>(1, 100);  // Not a power of 2
        } catch (const std::invalid_argument&) {
            caught_bad_align = true;
        }
        require(caught_bad_align, "Non-power-of-2 alignment should throw std::invalid_argument");

        // 6. Transactional OOM (throws without modifying cursor_)
        const uint64_t used_before_oom = arena.used();
        bool caught_oom = false;
        try {
            (void)arena.allocate<uint8_t>(kCapacity);  // Exceeds remaining space
        } catch (const std::out_of_range&) {
            caught_oom = true;
        }
        require(caught_oom, "Out-of-bounds allocation should throw std::out_of_range");
        require(arena.used() == used_before_oom, "Failed allocation must not advance cursor_");

        // 7. Reset
        arena.reset();
        require(arena.used() == 0, "reset() should zero used()");

        // 8. Move semantics (Arena + Context)
        SharedArena moved_arena = std::move(arena);
        require(arena.buffer() == nullptr, "Moved-from arena buffer must be null");
        require(moved_arena.buffer() != nullptr, "Moved-to arena buffer must be valid");
        require(moved_arena.capacity() == kCapacity, "Moved-to arena capacity mismatch");

        MetalContext moved_ctx = std::move(ctx);
        require(ctx.device() == nullptr && ctx.queue() == nullptr,
                "Moved-from MetalContext handles must be null");
        require(moved_ctx.device() != nullptr && moved_ctx.queue() != nullptr,
                "Moved-to MetalContext handles must be valid");
    }

    pool->release();
    std::cout << "[PASS] All SharedArena and MetalContext checks passed.\n";
    return 0;
}