#pragma once

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

class ComputePipeline {
public:
    ComputePipeline(MTL::Device* device, const std::string& shader_path, const char* entry_point) {
        if (device == nullptr || entry_point == nullptr) {
            throw std::invalid_argument("Invalid arguments to ComputePipeline");
        }

        // Read the .metal shader file into a string
        std::ifstream file(shader_path);
        if (!file.is_open()) {
            throw std::runtime_error("Failed to open shader file: " + shader_path);
        }
        std::ostringstream ss;
        ss << file.rdbuf();
        const std::string source = ss.str();

        // Compile the shader source into an MTL::Library
        NS::Error* error = nullptr;
        NS::String* ns_source = NS::String::string(source.c_str(), NS::UTF8StringEncoding);
        MTL::Library* library = device->newLibrary(ns_source, nullptr, &error);
        if (library == nullptr) {
            std::string msg = error ? error->localizedDescription()->utf8String() : "Unknown error";
            throw std::runtime_error("Failed to compile Metal library: " + msg);
        }

        // Load the kernel function from `library` using `entry_point`.
        MTL::Function* function = library->newFunction(NS::String::string(entry_point, NS::UTF8StringEncoding));
        if (function == nullptr) {
            library->release();
            throw std::runtime_error("Failed to load kernel function");
        }

        // Create `pso_` via device->newComputePipelineState(function, &error).
        error = nullptr;
        pso_ = device->newComputePipelineState(function, &error);
        function->release();
        library->release();
        if (pso_ == nullptr) {
            std::string msg = error ? error->localizedDescription()->utf8String() : "Unknown error";
            throw std::runtime_error("Failed to compute pipeline state: " + msg);
        }

    }

    ~ComputePipeline() {
        if (pso_ != nullptr) {
            pso_->release();
        }
    }

    ComputePipeline(const ComputePipeline&) = delete;
    ComputePipeline& operator=(const ComputePipeline&) = delete;


    ComputePipeline(ComputePipeline&& other) noexcept : pso_(other.pso_) {
        other.pso_ = nullptr;
    }

    ComputePipeline& operator=(ComputePipeline&& other) noexcept {
        if (this != &other) {
            if (pso_ != nullptr) {
                pso_->release();
            }
            pso_ = other.pso_;
            other.pso_ = nullptr;
        }
        return *this;
    }

    MTL::ComputePipelineState* state() const noexcept {
        return pso_;
    }

private:
    MTL::ComputePipelineState* pso_ = nullptr;
};