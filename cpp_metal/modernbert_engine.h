#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "metal_ctx.h"
#include "weight_loader.h"

namespace infopt {

struct ModernBertConfig {
    uint32_t hidden_size = 384;
    uint32_t intermediate_size = 1152;
    uint32_t num_hidden_layers = 22;
    uint32_t num_attention_heads = 6;
    uint32_t head_dim = 64;
    uint32_t sliding_window = 64;
    float full_rope_theta = 160000.0f;
    float local_rope_theta = 160000.0f;
    float norm_eps = 1e-5f;
    bool use_mean_pool = true;
    bool is_int8 = false;
    std::vector<uint8_t> is_sliding;
};

class ModernBertEngine {
public:
    ModernBertEngine(
        const std::string& weights_path,
        const std::string& shader_dir,
        uint32_t max_seq = 512,
        uint32_t max_tokens = 0,
        uint32_t max_batch = 128
    );
    ~ModernBertEngine();

    // Runs entire 22-layer forward pass inside a SINGLE Metal command buffer!
    void forward(const int32_t* input_ids, uint32_t seq_len, float out_logits[2]);

    // Ragged (varlen) batch forward: zero PAD tokens, B variable-length prompts in 1 command buffer!
    // cu_seqlens has length B + 1 (cu_seqlens[0] == 0, cu_seqlens[B] == total_tokens).
    // out_logits has length 2 * B.
    void forward_batch(const int32_t* flat_ids, const int32_t* cu_seqlens, uint32_t B, float* out_logits);

    const ModernBertConfig& config() const { return cfg_; }
    std::string device_name() const { return ctx_.device_name(); }
    size_t allocated_bytes() const { return ctx_.allocated_bytes(); }

private:
    struct LinearWeight {
        bool is_int8 = false;
        Buffer w;       // FP16 [N, K] or INT8 [N, K]
        Buffer scale;   // FP16 [N] (only if is_int8)
    };

    struct LayerWeights {
        bool has_attn_norm = false;
        Buffer attn_norm;
        LinearWeight wqkv;
        LinearWeight wo;
        Buffer mlp_norm;
        LinearWeight wi;
        LinearWeight w_mlp_o;
    };

    void parse_config(const std::string& json_str);
    LinearWeight load_linear(const std::string& prefix, bool allow_int8);
    void dispatch_linear(
        Buffer A, const LinearWeight& W, Buffer C,
        uint32_t M, uint32_t N, uint32_t K,
        uint32_t epilogue, Buffer bias, Buffer residual
    );
    void dispatch_fused_wqkv_rope(
        Buffer A, const LinearWeight& Wqkv, Buffer cos_b, Buffer sin_b,
        uint32_t S, uint32_t nh, uint32_t H
    );
    void dispatch_fused_wqkv_rope_varlen(
        Buffer A, const LinearWeight& Wqkv, Buffer cos_b, Buffer sin_b,
        uint32_t T, uint32_t nh, uint32_t H
    );
    void dispatch_fused_geglu(Buffer A, const LinearWeight& Wi, Buffer C, uint32_t M, uint32_t I, uint32_t K);

    MetalContext ctx_;
    WeightStore store_;
    ModernBertConfig cfg_;
    uint32_t max_seq_ = 512;
    uint32_t max_tokens_ = 512;
    uint32_t max_batch_ = 128;

    // Weights
    Buffer emb_w_;
    Buffer emb_norm_;
    std::vector<LayerWeights> layers_;
    Buffer final_norm_;
    LinearWeight head_dense_;
    Buffer head_norm_;
    LinearWeight cls_w_;
    Buffer cls_b_;
    Buffer dummy_zero_;

    // Precomputed RoPE cos/sin lookup tables [max_seq, head_dim/2]
    Buffer buf_cos_full_;
    Buffer buf_sin_full_;
    Buffer buf_cos_local_;
    Buffer buf_sin_local_;

    // Pre-allocated unified-memory scratchpads (no buf_qkv_, no buf_wi_!)
    Buffer buf_ids_;
    Buffer buf_x_;
    Buffer buf_norm_;
    Buffer buf_q_;
    Buffer buf_k_;
    Buffer buf_v_;
    Buffer buf_attn_;
    Buffer buf_act_;
    Buffer buf_pool_;
    Buffer buf_head_;
    Buffer buf_head_ln_;
    Buffer buf_logits_;
    Buffer buf_pos_ids_;
    Buffer buf_cu_seq_;
    Buffer buf_tile_seq_;
    Buffer buf_tile_q0_;

    // Cached Metal compute pipelines
    void* pso_embed_ln_ = nullptr;
    void* pso_ln_ = nullptr;
    void* pso_attn_v1_ = nullptr;
    void* pso_attn_fa_32x64_ = nullptr;
    void* pso_attn_fa_varlen_32x64_ = nullptr;
    void* pso_mean_pool_ = nullptr;
    void* pso_mean_pool_varlen_ = nullptr;

    void* pso_mpp_fp16_16x32_ = nullptr;
    void* pso_mpp_fp16_32x64_ = nullptr;
    void* pso_mpp_fp16_64x64_ = nullptr;
    void* pso_mpp_fp16_64x128_ = nullptr;
    void* pso_mpp_int8_16x32_ = nullptr;
    void* pso_mpp_int8_32x64_ = nullptr;
    void* pso_mpp_int8_64x64_ = nullptr;
    void* pso_mpp_int8_64x128_ = nullptr;

    void* pso_wqkv_rope_fp16_16_ = nullptr;
    void* pso_wqkv_rope_fp16_32_ = nullptr;
    void* pso_wqkv_rope_fp16_64_ = nullptr;
    void* pso_wqkv_rope_int8_16_ = nullptr;
    void* pso_wqkv_rope_int8_32_ = nullptr;
    void* pso_wqkv_rope_int8_64_ = nullptr;
    void* pso_wqkv_rope_vl_fp16_32_ = nullptr;
    void* pso_wqkv_rope_vl_fp16_64_ = nullptr;
    void* pso_wqkv_rope_vl_int8_32_ = nullptr;
    void* pso_wqkv_rope_vl_int8_64_ = nullptr;

    void* pso_geglu_fp16_16x32_ = nullptr;
    void* pso_geglu_fp16_32x64_ = nullptr;
    void* pso_geglu_fp16_64x64_ = nullptr;
    void* pso_geglu_int8_16x32_ = nullptr;
    void* pso_geglu_int8_32x64_ = nullptr;
    void* pso_geglu_int8_64x64_ = nullptr;

    void* pso_gemv_fp16_ = nullptr;
    void* pso_gemv_int8_ = nullptr;
};

}  // namespace infopt
