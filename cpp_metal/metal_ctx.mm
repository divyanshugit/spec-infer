#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_ctx.h"

#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace infopt {

struct MetalContext::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    std::vector<id<MTLLibrary>> libraries;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;

    id<MTLCommandBuffer> active_cmd = nil;
    id<MTLComputeCommandEncoder> active_enc = nil;
};

MetalContext::MetalContext() : impl_(new Impl()) {
    @autoreleasepool {
        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) {
            throw std::runtime_error("Failed to create default Metal device");
        }
        impl_->queue = [impl_->device newCommandQueue];
        if (!impl_->queue) {
            throw std::runtime_error("Failed to create Metal command queue");
        }
    }
}

MetalContext::~MetalContext() {
    delete impl_;
}

std::string MetalContext::device_name() const {
    @autoreleasepool {
        return std::string([[impl_->device name] UTF8String]);
    }
}

void MetalContext::load_shader_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open shader file: " + path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    load_shader_source(oss.str(), path);
}

void MetalContext::load_shader_source(const std::string& source, const std::string& label) {
    @autoreleasepool {
        NSString* src = [NSString stringWithUTF8String:source.c_str()];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeFast;
        opts.languageVersion = MTLLanguageVersion4_0;
        NSError* err = nil;
        id<MTLLibrary> lib = [impl_->device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
            throw std::runtime_error("Metal shader compile failed (" + label + "): " + msg);
        }
        impl_->libraries.push_back(lib);
    }
}

void* MetalContext::get_pipeline(const std::string& fn_name) {
    auto it = impl_->pipelines.find(fn_name);
    if (it != impl_->pipelines.end()) {
        return (__bridge void*)it->second;
    }
    @autoreleasepool {
        NSString* name = [NSString stringWithUTF8String:fn_name.c_str()];
        id<MTLFunction> fn = nil;
        for (auto rit = impl_->libraries.rbegin(); rit != impl_->libraries.rend(); ++rit) {
            fn = [*rit newFunctionWithName:name];
            if (fn) break;
        }
        if (!fn) {
            throw std::runtime_error("Metal kernel function not found: " + fn_name);
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [impl_->device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::string msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
            throw std::runtime_error("Failed to create pipeline for " + fn_name + ": " + msg);
        }
        impl_->pipelines[fn_name] = pso;
        return (__bridge void*)pso;
    }
}

Buffer MetalContext::alloc_buffer(size_t nbytes) {
    if (nbytes == 0) nbytes = 16;
    @autoreleasepool {
        id<MTLBuffer> buf = [impl_->device newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
        if (!buf) {
            throw std::runtime_error("Failed to allocate Metal buffer of size " + std::to_string(nbytes));
        }
        Buffer out;
        out.mtl_buf = (__bridge_retained void*)buf;
        out.cpu_ptr = [buf contents];
        out.nbytes = nbytes;
        return out;
    }
}

Buffer MetalContext::alloc_from_data(const void* data, size_t nbytes) {
    Buffer b = alloc_buffer(nbytes);
    if (data && nbytes > 0) {
        std::memcpy(b.cpu_ptr, data, nbytes);
    }
    return b;
}

void MetalContext::free_buffer(Buffer& buf) {
    if (buf.mtl_buf) {
        @autoreleasepool {
            id<MTLBuffer> mtl = (__bridge_transfer id<MTLBuffer>)buf.mtl_buf;
            (void)mtl;
        }
        buf.mtl_buf = nullptr;
        buf.cpu_ptr = nullptr;
        buf.nbytes = 0;
    }
}

void MetalContext::begin_pass() {
    impl_->active_cmd = [impl_->queue commandBuffer];
    impl_->active_enc = [impl_->active_cmd computeCommandEncoder];
}

void MetalContext::end_compute_encoder_if_active() {
    if (impl_->active_enc) {
        [impl_->active_enc endEncoding];
        impl_->active_enc = nil;
    }
}

void MetalContext::resume_compute_encoder() {
    if (!impl_->active_enc && impl_->active_cmd) {
        impl_->active_enc = [impl_->active_cmd computeCommandEncoder];
    }
}

static void bind_args(
    id<MTLComputeCommandEncoder> enc,
    const std::vector<Buffer>& buffers,
    const std::vector<std::pair<const void*, size_t>>& bytes_args,
    size_t threadgroup_mem_bytes,
    uint32_t threadgroup_mem_idx
) {
    NSUInteger idx = 0;
    for (const auto& b : buffers) {
        [enc setBuffer:(__bridge id<MTLBuffer>)b.mtl_buf offset:0 atIndex:idx++];
    }
    for (const auto& kv : bytes_args) {
        [enc setBytes:kv.first length:kv.second atIndex:idx++];
    }
    if (threadgroup_mem_bytes > 0) {
        [enc setThreadgroupMemoryLength:threadgroup_mem_bytes atIndex:threadgroup_mem_idx];
    }
}

void MetalContext::dispatch_threads(
    void* pipeline,
    const std::vector<Buffer>& buffers,
    const std::vector<std::pair<const void*, size_t>>& bytes_args,
    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
    uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
    size_t threadgroup_mem_bytes,
    uint32_t threadgroup_mem_idx
) {
    resume_compute_encoder();
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pipeline;
    [impl_->active_enc setComputePipelineState:pso];
    bind_args(impl_->active_enc, buffers, bytes_args, threadgroup_mem_bytes, threadgroup_mem_idx);
    [impl_->active_enc dispatchThreads:MTLSizeMake(grid_x, grid_y, grid_z)
                 threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, tg_z)];
}

void MetalContext::dispatch_threadgroups(
    void* pipeline,
    const std::vector<Buffer>& buffers,
    const std::vector<std::pair<const void*, size_t>>& bytes_args,
    uint32_t ntg_x, uint32_t ntg_y, uint32_t ntg_z,
    uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
    size_t threadgroup_mem_bytes,
    uint32_t threadgroup_mem_idx
) {
    resume_compute_encoder();
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pipeline;
    [impl_->active_enc setComputePipelineState:pso];
    bind_args(impl_->active_enc, buffers, bytes_args, threadgroup_mem_bytes, threadgroup_mem_idx);
    [impl_->active_enc dispatchThreadgroups:MTLSizeMake(ntg_x, ntg_y, ntg_z)
                     threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, tg_z)];
}

void MetalContext::end_pass_and_wait() {
    end_compute_encoder_if_active();
    if (impl_->active_cmd) {
        [impl_->active_cmd commit];
        [impl_->active_cmd waitUntilCompleted];
        if (impl_->active_cmd.status == MTLCommandBufferStatusError) {
            NSString* desc = [impl_->active_cmd.error localizedDescription];
            impl_->active_cmd = nil;
            throw std::runtime_error(std::string("Metal command buffer error: ") + [desc UTF8String]);
        }
        impl_->active_cmd = nil;
    }
}

void* MetalContext::raw_device() const {
    return (__bridge void*)impl_->device;
}

void* MetalContext::raw_command_buffer() const {
    return (__bridge void*)impl_->active_cmd;
}

size_t MetalContext::allocated_bytes() const {
    return static_cast<size_t>([impl_->device currentAllocatedSize]);
}

}  // namespace infopt
