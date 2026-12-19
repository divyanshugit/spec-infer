#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "metal_ctx.h"
#include "weight_loader.h"

namespace infopt {

struct DebertaConfig {
    uint32_t hidden_size = 768;
    uint32_t intermediate_size = 3072;
    uint32_t num_hidden_layers = 12;
    uint32_t num_attention_heads = 12;
    uint32_t head_dim = 64;
    uint32_t max_pos = 512;
    uint32_t position_buckets = 256;
    float norm_eps = 1e-7f;
    bool is_int8 = false;
};

class DebertaEngine {
public:
    DebertaEngine(
        const std::string& weights_path,
        const std::string& shader_dir,
        uint32_t max_seq = 512,
        uint32_t max_tokens = 0,
        uint32_t max_batch = 128
    );
    ~DebertaEngine();

    // Runs entire 12-layer DeBERTa-v3 forward pass inside a SINGLE Metal command buffer!
    void forward(const int32_t* input_ids, uint32_t seq_len, float out_logits[2]);

    // Ragged (varlen) batch forward with lossless [CLS]-only Layer 11 across B prompts!
    void forward_batch(const int32_t* flat_ids, const int32_t* cu_seqlens, uint32_t B, float* out_logits);

    const DebertaConfig& config() const { return cfg_; }
    std::string device_name() const { return ctx_.device_name(); }
    size_t allocated_bytes() const { return ctx_.allocated_bytes(); }

private:
    struct LinearWeight {
        bool is_int8 = false;
        Buffer w;
        Buffer scale;
    };

    struct LayerWeights {
        bool is_last = false;
        LinearWeight wqkv;
        Buffer bqkv;
        LinearWeight wq;
        Buffer bq;
        LinearWeight wkv;
        Buffer bkv;
        Buffer pos_q;
        Buffer pos_k;
        LinearWeight wo;
        Buffer bo;
        Buffer aln_w;
        Buffer aln_b;
        LinearWeight wi;
        Buffer bi;
        LinearWeight wf;
        Buffer bf;
        Buffer fln_w;
        Buffer fln_b;
    };

    void parse_config(const std::string& json_str);
    LinearWeight load_linear(const std::string& prefix, bool allow_int8);
    void dispatch_linear(
        Buffer A, const LinearWeight& W, Buffer C,
        uint32_t M, uint32_t N, uint32_t K,
        uint32_t epilogue, Buffer bias, Buffer residual
    );
    void dispatch_fused_qkv(
        Buffer A, const LinearWeight& W, Buffer bias,
        Buffer o0, Buffer o1, Buffer o2,
        uint32_t S, uint32_t nh, uint32_t H, uint32_t num_parts
    );

    MetalContext ctx_;
    WeightStore store_;
    DebertaConfig cfg_;
    uint32_t max_seq_ = 512;
    uint32_t max_tokens_ = 512;
    uint32_t max_batch_ = 128;
    std::vector<int32_t> bucket_1d_host_;

    Buffer emb_w_;
    Buffer emb_ln_w_;
    Buffer emb_ln_b_;
    Buffer bucket_1d_;
    std::vector<LayerWeights> layers_;
    LinearWeight pool_w_;
    Buffer pool_b_;
    LinearWeight cls_w_;
    Buffer cls_b_;
    Buffer dummy_zero_;

    // Pre-allocated scratchpads (no buf_qkv_!)
    Buffer buf_ids_;
    Buffer buf_x_;
    Buffer buf_y_;
    Buffer buf_q_;
    Buffer buf_k_;
    Buffer buf_v_;
    Buffer buf_c2p_;
    Buffer buf_p2c_;
    Buffer buf_attn_;
    Buffer buf_ffn_;
    Buffer buf_pool_;
    Buffer buf_logits_;
    Buffer buf_cls_;
    Buffer buf_cu_seq_;
    Buffer buf_tile_seq_;
    Buffer buf_tile_q0_;

    // Pipelines
    void* pso_embed_ln_ = nullptr;
    void* pso_ln_ = nullptr;
    void* pso_deb_attn_v1_ = nullptr;
    void* pso_deb_pos_scores_ = nullptr;
    void* pso_deb_fa_2pass_ = nullptr;
    void* pso_deb_fa_varlen_2pass_ = nullptr;
    void* pso_deb_cls_attn_varlen_ = nullptr;
    void* pso_gather_rows_ = nullptr;

    void* pso_mpp_fp16_16x32_ = nullptr;
    void* pso_mpp_fp16_32x64_ = nullptr;
    void* pso_mpp_fp16_64x64_ = nullptr;
    void* pso_mpp_fp16_64x128_ = nullptr;
    void* pso_mpp_int8_16x32_ = nullptr;
    void* pso_mpp_int8_32x64_ = nullptr;
    void* pso_mpp_int8_64x64_ = nullptr;
    void* pso_mpp_int8_64x128_ = nullptr;

    void* pso_qkv_split_fp16_16_ = nullptr;
    void* pso_qkv_split_fp16_32_ = nullptr;
    void* pso_qkv_split_fp16_64_ = nullptr;
    void* pso_qkv_split_int8_16_ = nullptr;
    void* pso_qkv_split_int8_32_ = nullptr;
    void* pso_qkv_split_int8_64_ = nullptr;

    void* pso_gemv_fp16_ = nullptr;
    void* pso_gemv_int8_ = nullptr;
};

}  // namespace infopt
