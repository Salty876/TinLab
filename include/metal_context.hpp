#pragma once

#include <Metal/Metal.hpp>
#include <stdexcept>


class MetalContext{
    public:
        MetalContext(): device_(nullptr), queue_(nullptr) {
            device_ = MTL::CreateSystemDefaultDevice();
            if (device_ == nullptr) {
                throw std::runtime_error("Failed to create Metal device");
            }

            queue_ = device_->newCommandQueue();
            if (queue_ == nullptr) {
                device_->release();
                throw std::runtime_error("Failed to create Metal queue");
            }
        }

        ~MetalContext() {
            if (queue_ != nullptr) {
                queue_->release();
            }

            if (device_ != nullptr) {
                device_->release();
            }
        }

        // Delete the copy ops
        MetalContext(const MetalContext&) = delete;
        MetalContext& operator=(const MetalContext&) = delete;

        // Overload move ops
        MetalContext(MetalContext&& other) noexcept: device_(other.device_), queue_(other.queue_) {
            other.queue_ = nullptr;
            other.device_ = nullptr;
        }

        MetalContext& operator=(MetalContext&& other) noexcept {
            if (this != &other) {
                if (queue_ != nullptr) {
                    queue_->release();
                }
                queue_ = other.queue_;

                if (device_ != nullptr) {
                    device_->release();
                }
                device_ = other.device_;

                other.queue_ = nullptr;
                other.device_ = nullptr;
            }
            return *this;
        }

        MTL::Device* device() const noexcept {
            return device_;
        }

        MTL::CommandQueue* queue() const noexcept {
            return queue_;
        }

    private:
        MTL::Device* device_;
        MTL::CommandQueue* queue_;
};