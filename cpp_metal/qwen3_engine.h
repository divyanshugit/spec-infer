#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "metal_ctx.h"
#include "weight_loader.h"

namespace infopt {

struct Qwen3Config {
    uint32_t hidden_size = 1024;
    uint32_t intermediate_size = 3072;
    uint32_t num_hidden_layers = 28;
    uint32_t num_attention_heads = 16;
    uint32_t num_key_value_heads = 8;
    uint32_t head_dim = 128;
    float rope_theta = 1000000.0f;
    float rms_eps = 1e-6f;
    bool is_int8 = false;
};

class Qwen3RerankerEngine {
public:
    Qwen3RerankerEngine(
        const std::string& weights_path,
        const std::string& shader_dir,
        uint32_t max_seq = 512,
        uint32_t max_tokens = 0,
        uint32_t max_batch = 128
    );
    ~Qwen3RerankerEngine();

    // B = 1 single-command-buffer forward (out_logits = [logit_no, logit_yes])
    void forward(const int32_t* input_ids, uint32_t seq_len, float out_logits[2]);

    // Ragged (varlen) batch forward (zero PAD tokens, last-token-only Layer 27, 2-row lm_head)
    void forward_batch(const int32_t* flat_ids, const int32_t* cu_seqlens, uint32_t B, float* out_logits);

    // RAG Shared Query-Prefix KV Batch Forward:
    //   Runs prefix_ids[0..P-1] ONCE across all 28 layers, saving prefix KV per layer,
    //   then scores B variable-length document suffixes attending over [prefix_KV, suffix_KV]!
    void forward_batch_prefix(
        const int32_t* prefix_ids, uint32_t P,
        const int32_t* suffix_flat_ids, const int32_t* cu_suffix_lens,
        uint32_t B, float* out_logits
    );

    const Qwen3Config& config() const { return cfg_; }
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
        Buffer in_norm;
        LinearWeight wqkv;     // [Q_dim + 2*KV_dim, H] (layers 0..26)
        LinearWeight wq;       // [Q_dim, H] (layer 27)
        LinearWeight wkv;      // [2*KV_dim, H] (layer 27)
        Buffer q_norm;         // [128]
        Buffer k_norm;         // [128]
        LinearWeight wo;       // [H, Q_dim]
        Buffer post_norm;
        LinearWeight w_gu;     // stacked [W_gate (I, H); W_up (I, H)] -> [2*I, H]
        LinearWeight w_down;   // [H, I]
    };

    void parse_config(const std::string& json_str);
    LinearWeight load_linear(const std::string& prefix, bool allow_int8);
    void dispatch_linear(
        Buffer A, const LinearWeight& W, Buffer C,
        uint32_t M, uint32_t N, uint32_t K,
        uint32_t epilogue, Buffer bias, Buffer residual
    );
    void dispatch_fused_swiglu(Buffer A, const LinearWeight& Wgu, Buffer C, uint32_t M, uint32_t I, uint32_t K);

    void run_varlen_impl(
        const int32_t* prefix_ids, uint32_t P,
        const int32_t* flat_ids, const int32_t* cu_seqlens,
        uint32_t B, float* out_logits
    );

    MetalContext ctx_;
    WeightStore store_;
    Qwen3Config cfg_;
    uint32_t max_seq_ = 512;
    uint32_t max_tokens_ = 512;
    uint32_t max_batch_ = 128;

    Buffer emb_w_;
    std::vector<LayerWeights> layers_;
    Buffer final_norm_;
    LinearWeight lm_head_2_;  // Pruned [2, H]: row 0 = "no", row 1 = "yes"!
    Buffer dummy_zero_;

    // Precomputed RoPE LUT [max_seq * 2, 64] (supports P + S up to max_seq*2)
    Buffer buf_cos_;
    Buffer buf_sin_;

    // Prefix KV cache [L] of [nkv, max_seq, 128]
    std::vector<Buffer> buf_pref_k_;
    std::vector<Buffer> buf_pref_v_;

    // Main scratchpads
    Buffer buf_ids_;
    Buffer buf_pos_ids_;
    Buffer buf_x_;
    Buffer buf_norm_;
    Buffer buf_qkv_;
    Buffer buf_q_;
    Buffer buf_k_;
    Buffer buf_v_;
    Buffer buf_attn_;
    Buffer buf_act_;
    Buffer buf_last_;
    Buffer buf_last_norm_;
    Buffer buf_last_pos_;
    Buffer buf_logits_;
    Buffer buf_cu_seq_;
    Buffer buf_tile_seq_;
    Buffer buf_tile_q0_;

    // Prefix-pass scratchpads (P <= max_seq)
    Buffer buf_p_ids_;
    Buffer buf_p_pos_;
    Buffer buf_p_cu_;
    Buffer buf_p_tseq_;
    Buffer buf_p_tq0_;

    // Pipelines
    void* pso_embed_ = nullptr;
    void* pso_rmsnorm_ = nullptr;
    void* pso_qknorm_rope_ = nullptr;
    void* pso_gqa_fa_ = nullptr;
    void* pso_last_attn_ = nullptr;
    void* pso_gather_last_ = nullptr;

    void* pso_mpp_fp16_16x32_ = nullptr;
    void* pso_mpp_fp16_32x64_ = nullptr;
    void* pso_mpp_fp16_64x64_ = nullptr;
    void* pso_mpp_fp16_64x128_ = nullptr;
    void* pso_mpp_int8_16x32_ = nullptr;
    void* pso_mpp_int8_32x64_ = nullptr;
    void* pso_mpp_int8_64x64_ = nullptr;

    void* pso_swiglu_fp16_16x32_ = nullptr;
    void* pso_swiglu_fp16_32x64_ = nullptr;
    void* pso_swiglu_fp16_64x64_ = nullptr;
    void* pso_swiglu_int8_16x32_ = nullptr;
    void* pso_swiglu_int8_32x64_ = nullptr;
    void* pso_swiglu_int8_64x64_ = nullptr;

    void* pso_gemv_fp16_ = nullptr;
    void* pso_gemv_int8_ = nullptr;
};

}  // namespace infopt
