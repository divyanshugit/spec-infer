#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "metal_ctx.h"

namespace infopt {

enum class TensorDType : uint32_t {
    FP32 = 0,
    FP16 = 1,
    INT8 = 2,
    INT32 = 3,
};

struct TensorEntry {
    std::string name;
    TensorDType dtype = TensorDType::FP32;
    std::vector<uint32_t> shape;
    uint64_t nbytes = 0;
    Buffer buf;
};

class WeightStore {
public:
    WeightStore() = default;
    ~WeightStore() {
        clear();
    }

    WeightStore(const WeightStore&) = delete;
    WeightStore& operator=(const WeightStore&) = delete;

    void clear() {
        if (ctx_) {
            for (auto& kv : tensors_) {
                ctx_->free_buffer(kv.second.buf);
            }
        }
        tensors_.clear();
        config_json_.clear();
        ctx_ = nullptr;
    }

    void load(MetalContext& ctx, const std::string& path) {
        clear();
        ctx_ = &ctx;
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs.is_open()) {
            throw std::runtime_error("Cannot open weight file: " + path);
        }

        char magic[8];
        ifs.read(magic, 8);
        if (std::memcmp(magic, "INFOPT01", 8) != 0) {
            throw std::runtime_error("Invalid weight file magic in: " + path);
        }

        uint32_t cfg_len = 0;
        uint32_t n_tensors = 0;
        ifs.read(reinterpret_cast<char*>(&cfg_len), sizeof(uint32_t));
        ifs.read(reinterpret_cast<char*>(&n_tensors), sizeof(uint32_t));

        config_json_.resize(cfg_len);
        ifs.read(config_json_.data(), cfg_len);

        struct RawMeta {
            std::string name;
            TensorDType dtype;
            std::vector<uint32_t> shape;
            uint64_t offset;
            uint64_t nbytes;
        };
        std::vector<RawMeta> metas;
        metas.reserve(n_tensors);

        for (uint32_t i = 0; i < n_tensors; ++i) {
            RawMeta m;
            uint32_t name_len = 0;
            uint32_t dtype_u = 0;
            uint32_t ndim = 0;
            ifs.read(reinterpret_cast<char*>(&name_len), 4);
            m.name.resize(name_len);
            ifs.read(m.name.data(), name_len);
            ifs.read(reinterpret_cast<char*>(&dtype_u), 4);
            ifs.read(reinterpret_cast<char*>(&ndim), 4);
            m.dtype = static_cast<TensorDType>(dtype_u);
            m.shape.resize(ndim);
            ifs.read(reinterpret_cast<char*>(m.shape.data()), ndim * 4);
            ifs.read(reinterpret_cast<char*>(&m.offset), 8);
            ifs.read(reinterpret_cast<char*>(&m.nbytes), 8);
            metas.push_back(std::move(m));
        }

        for (const auto& m : metas) {
            TensorEntry e;
            e.name = m.name;
            e.dtype = m.dtype;
            e.shape = m.shape;
            e.nbytes = m.nbytes;
            e.buf = ctx.alloc_buffer(m.nbytes);
            ifs.seekg(static_cast<std::streamoff>(m.offset), std::ios::beg);
            ifs.read(static_cast<char*>(e.buf.cpu_ptr), static_cast<std::streamsize>(m.nbytes));
            if (!ifs) {
                throw std::runtime_error("Failed reading tensor data for: " + m.name);
            }
            tensors_[m.name] = std::move(e);
        }
    }

    const std::string& config_json() const { return config_json_; }

    bool has(const std::string& name) const {
        return tensors_.find(name) != tensors_.end();
    }

    const TensorEntry& get(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            throw std::runtime_error("Missing tensor in WeightStore: " + name);
        }
        return it->second;
    }

    Buffer buf(const std::string& name) const {
        return get(name).buf;
    }

private:
    MetalContext* ctx_ = nullptr;
    std::string config_json_;
    std::unordered_map<std::string, TensorEntry> tensors_;
};

}  // namespace infopt
