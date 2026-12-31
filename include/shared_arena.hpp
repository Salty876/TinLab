#pragma once

#include <cstdint>
#include <Metal/Metal.hpp>
#include <stdexcept>
#include <limits>
#include <cstring>



template <typename T>
struct ArenaSlice {
    T* ptr;
    uint64_t offset;
    uint64_t count;
};


class SharedArena {
    public:
    SharedArena(MTL::Device* device, uint64_t cap_bytes) {
        if (device == nullptr || cap_bytes == 0) {
            throw std::invalid_argument("invalid SharedArena() constructor arguments");
        }

        buffer_ = device->newBuffer(cap_bytes, MTL::ResourceStorageModeShared);
        if (buffer_ == nullptr) {
            throw std::runtime_error("failed to allocate buffer");
        }
        capacity_ = cap_bytes;
        cursor_ = 0;
        std::memset(buffer_->contents(), 0, capacity_);
    }

    ~SharedArena() {
        if (buffer_ != nullptr) {
            buffer_->release();
        }
    }

    SharedArena(const SharedArena&) = delete;
    SharedArena& operator=(const SharedArena&) = delete;

    SharedArena(SharedArena&& other) noexcept: buffer_(other.buffer_), capacity_(other.capacity_), cursor_(other.cursor_) {
        other.buffer_ = nullptr; 
        other.capacity_ = 0;
        other.cursor_ = 0;
    }

    SharedArena& operator=(SharedArena&& other) noexcept {
        if (this != &other) {
            if (buffer_ != nullptr) {
                buffer_->release();
            }
            buffer_ = other.buffer_;
            capacity_ = other.capacity_;
            cursor_ = other.cursor_;
            
            other.buffer_ = nullptr;
            other.capacity_ = 0;
            other.cursor_ = 0;
        }
        return *this;
    }

    template <typename T>
    ArenaSlice<T> allocate(uint64_t count, uint64_t align = 256) {
        if (!((align > 0) && ((align & (align - 1)) == 0)) || !(align >= alignof(T))) {
            throw std::invalid_argument("align argument is invalid");
        }

        // int overflow
        if (count > std::numeric_limits<uint64_t>::max() / sizeof(T)) {
            throw std::overflow_error("count integer overflowed");
        }

        const uint64_t bytes = count * sizeof(T);

        uint64_t aligned_offset = (cursor_ + align - 1) & ~(align - 1);

        if (aligned_offset < cursor_ || aligned_offset > capacity_ || bytes > capacity_ - aligned_offset) {
            throw std::out_of_range("aligned offset out of range");
        }

        cursor_ = aligned_offset + bytes;

        uint8_t* ptr = static_cast<uint8_t*>(buffer_->contents()) + aligned_offset;
        T* derived_ptr = reinterpret_cast<T*>(ptr);
        return {derived_ptr, aligned_offset, count};
    }

    void reset(){
        cursor_ = 0;
    }

    MTL::Buffer* buffer() const noexcept {
        return buffer_;
    } 

    uint64_t capacity() const noexcept {
        return capacity_;
    }

    uint64_t used() const noexcept {
        return cursor_;
    }

    private:
        MTL::Buffer* buffer_;
        uint64_t capacity_;
        uint64_t cursor_;

};


