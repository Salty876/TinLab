#pragma once

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <filesystem>
#include <unordered_set>

inline std::string strip_pragma_once(const std::string& text) {
    std::istringstream in(text);
    std::ostringstream out;
    std::string line;
    while (std::getline(in, line)) {
        const auto first = line.find_first_not_of(" \t\r");
        const bool is_pragma_once =
            first != std::string::npos &&
            line.compare(first, 12, "#pragma once") == 0 &&
            (first + 12 == line.size() ||
             line[first + 12] == ' ' ||
             line[first + 12] == '\t' ||
             line[first + 12] == '\r');
        out << (is_pragma_once ? "\n" : line + "\n");
    }
    return out.str();
}

inline std::string load_shader_source(const std::string& shader_path,
                                      const std::string& include_dir,
                                      std::unordered_set<std::string>& included) {
    namespace fs = std::filesystem;
    std::ifstream file(shader_path);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open shader file: " + shader_path);
    }

    const fs::path shader_dir = fs::path(shader_path).parent_path();
    const fs::path fallback_dir = include_dir.empty() ? shader_dir : fs::path(include_dir);

    std::ostringstream out;
    std::string line;
    while (std::getline(file, line)) {
        const auto first = line.find_first_not_of(" \t");
        if (first != std::string::npos && line.compare(first, 9, "#include ") == 0) {
            const auto open_q = line.find('"', first + 9);
            const auto close_q =
                (open_q != std::string::npos) ? line.find('"', open_q + 1) : std::string::npos;
            if (open_q != std::string::npos && close_q != std::string::npos) {
                const std::string header = line.substr(open_q + 1, close_q - open_q - 1);
                fs::path header_path = shader_dir / header;
                if (!fs::exists(header_path)) {
                    header_path = fallback_dir / header;
                }
                const std::string key = fs::weakly_canonical(header_path).string();
                if (included.insert(key).second) {
                    out << strip_pragma_once(
                        load_shader_source(header_path.string(), include_dir, included));
                }
                continue;
            }
        }
        out << line << '\n';
    }
    return out.str();
}

class ComputePipeline {
public:
    ComputePipeline(MTL::Device* device, const std::string& shader_path, const char* entry_point, const std::string& include_dir = "") {
        if (device == nullptr || entry_point == nullptr) {
            throw std::invalid_argument("Invalid arguments to ComputePipeline");
        }

        std::unordered_set<std::string> included;
        const std::string source = load_shader_source(shader_path, include_dir, included);

        // Read the .metal shader file into a string
        std::ifstream file(shader_path);
        if (!file.is_open()) {
            throw std::runtime_error("Failed to open shader file: " + shader_path);
        }
        std::ostringstream ss;
        ss << file.rdbuf();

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