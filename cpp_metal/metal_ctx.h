#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace infopt {

struct Buffer {
    void* mtl_buf = nullptr;   // id<MTLBuffer> (bridged)
    void* cpu_ptr = nullptr;   // unified memory pointer
    size_t nbytes = 0;
};

class MetalContext {
public:
    MetalContext();
    ~MetalContext();

    MetalContext(const MetalContext&) = delete;
    MetalContext& operator=(const MetalContext&) = delete;

    std::string device_name() const;
    void load_shader_file(const std::string& path);
    void load_shader_source(const std::string& source, const std::string& label = "shader");

    // Pre-compile and cache pipeline by kernel function name
    void* get_pipeline(const std::string& fn_name);

    // Unified-memory (StorageModeShared) buffer allocation
    Buffer alloc_buffer(size_t nbytes);
    Buffer alloc_from_data(const void* data, size_t nbytes);
    void free_buffer(Buffer& buf);

    // Single command buffer + single serial compute encoder pass
    void begin_pass();
    void dispatch_threads(
        void* pipeline,
        const std::vector<Buffer>& buffers,
        const std::vector<std::pair<const void*, size_t>>& bytes_args,
        uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
        uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
        size_t threadgroup_mem_bytes = 0,
        uint32_t threadgroup_mem_idx = 0
    );
    void dispatch_threadgroups(
        void* pipeline,
        const std::vector<Buffer>& buffers,
        const std::vector<std::pair<const void*, size_t>>& bytes_args,
        uint32_t ntg_x, uint32_t ntg_y, uint32_t ntg_z,
        uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
        size_t threadgroup_mem_bytes = 0,
        uint32_t threadgroup_mem_idx = 0
    );
    void end_pass_and_wait();

    // Direct accessors for advanced Metal (e.g. MPSMatrixMultiplication if benchmarked)
    void* raw_device() const;
    void* raw_command_buffer() const;
    size_t allocated_bytes() const;
    void end_compute_encoder_if_active();
    void resume_compute_encoder();

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace infopt
