#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "qwen3_engine.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace infopt {

namespace {

inline uint32_t ceil_div(uint32_t a, uint32_t b) {
    return (a + b - 1) / b;
}

float half_to_float(uint16_t h) {
    __fp16 f;
    std::memcpy(&f, &h, sizeof(uint16_t));
    return static_cast<float>(f);
}

NSDictionary* parse_json_dict(const std::string& s) {
    NSData* data = [NSData dataWithBytes:s.data() length:s.size()];
    NSError* err = nil;
    id obj = [NSJSONSerialization JSONObjectWithData:data options:0 error:&err];
    if (!obj || ![obj isKindOfClass:[NSDictionary class]]) {
        throw std::runtime_error("Failed to parse Qwen3 config JSON");
    }
    return (NSDictionary*)obj;
}

void fill_rope_lut(float* cos_out, float* sin_out, uint32_t max_pos, uint32_t head_dim, float theta) {
    uint32_t half_d = head_dim >> 1;
    std::vector<double> inv_freq(half_d);
    for (uint32_t d = 0; d < half_d; ++d) {
        inv_freq[d] = std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(d) / static_cast<double>(head_dim));
    }
    for (uint32_t s = 0; s < max_pos; ++s) {
        for (uint32_t d = 0; d < half_d; ++d) {
            double ang = static_cast<double>(s) * inv_freq[d];
            cos_out[s * half_d + d] = static_cast<float>(std::cos(ang));
            sin_out[s * half_d + d] = static_cast<float>(std::sin(ang));
        }
    }
}

}  // namespace

Qwen3RerankerEngine::Qwen3RerankerEngine(
    const std::string& weights_path,
    const std::string& shader_dir,
    uint32_t max_seq,
    uint32_t max_tokens,
    uint32_t max_batch
) : max_seq_(max_seq),
    max_tokens_(max_tokens > 0 ? max_tokens : max_seq),
    max_batch_(max_batch > 0 ? max_batch : 1) {
    store_.load(ctx_, weights_path);
    parse_config(store_.config_json());

    ctx_.load_shader_file(shader_dir + "/gemm.metal");
    ctx_.load_shader_file(shader_dir + "/gemm_mpp.metal");
    ctx_.load_shader_file(shader_dir + "/qwen3_ops.metal");

    pso_embed_           = ctx_.get_pipeline("qwen3_embed_fp16");
    pso_rmsnorm_         = ctx_.get_pipeline("rmsnorm_simd_fp16");
    pso_qknorm_rope_     = ctx_.get_pipeline("qwen3_qknorm_rope_scatter_d128");
    pso_gqa_fa_          = ctx_.get_pipeline("mpp_qwen3_gqa_causal_fa_32x32_d128");
    pso_last_attn_       = ctx_.get_pipeline("qwen3_last_tok_gqa_attn_d128");
    pso_gather_last_     = ctx_.get_pipeline("gather_last_rows_fp16");

    pso_mpp_fp16_16x32_  = ctx_.get_pipeline("mpp_gemm_fp16_16x32");
    pso_mpp_fp16_32x64_  = ctx_.get_pipeline("mpp_gemm_fp16_32x64");
    pso_mpp_fp16_64x64_  = ctx_.get_pipeline("mpp_gemm_fp16_64x64");
    pso_mpp_fp16_64x128_ = ctx_.get_pipeline("mpp_gemm_fp16_64x128");
    pso_mpp_int8_16x32_  = ctx_.get_pipeline("mpp_gemm_int8_16x32");
    pso_mpp_int8_32x64_  = ctx_.get_pipeline("mpp_gemm_int8_32x64");
    pso_mpp_int8_64x64_  = ctx_.get_pipeline("mpp_gemm_int8_64x64");

    pso_swiglu_fp16_16x32_ = ctx_.get_pipeline("mpp_gemm_swiglu_fp16_16x32");
    pso_swiglu_fp16_32x64_ = ctx_.get_pipeline("mpp_gemm_swiglu_fp16_32x64");
    pso_swiglu_fp16_64x64_ = ctx_.get_pipeline("mpp_gemm_swiglu_fp16_64x64");
    pso_swiglu_int8_16x32_ = ctx_.get_pipeline("mpp_gemm_swiglu_int8_16x32");
    pso_swiglu_int8_32x64_ = ctx_.get_pipeline("mpp_gemm_swiglu_int8_32x64");
    pso_swiglu_int8_64x64_ = ctx_.get_pipeline("mpp_gemm_swiglu_int8_64x64");

    pso_gemv_fp16_       = ctx_.get_pipeline("gemv_fp16");
    pso_gemv_int8_       = ctx_.get_pipeline("gemv_int8");

    emb_w_ = store_.buf("emb.weight");
    layers_.resize(cfg_.num_hidden_layers);
    for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
        std::string p = "l" + std::to_string(i);
        auto& lw = layers_[i];
        lw.is_last = (i == cfg_.num_hidden_layers - 1);
        lw.in_norm = store_.buf(p + ".in_norm");
        if (!lw.is_last) {
            lw.wqkv = load_linear(p + ".wqkv", cfg_.is_int8);
        } else {
            lw.wq  = load_linear(p + ".wq", cfg_.is_int8);
            lw.wkv = load_linear(p + ".wkv", cfg_.is_int8);
        }
        lw.q_norm    = store_.buf(p + ".q_norm");
        lw.k_norm    = store_.buf(p + ".k_norm");
        lw.wo        = load_linear(p + ".wo", cfg_.is_int8);
        lw.post_norm = store_.buf(p + ".post_norm");
        lw.w_gu      = load_linear(p + ".w_gu", cfg_.is_int8);
        lw.w_down    = load_linear(p + ".w_down", cfg_.is_int8);
    }
    final_norm_ = store_.buf("final_norm");
    lm_head_2_  = load_linear("lm_head_2", false);

    uint32_t H = cfg_.hidden_size;
    uint32_t I = cfg_.intermediate_size;
    uint32_t Q_dim = cfg_.num_attention_heads * cfg_.head_dim;
    uint32_t KV_dim = cfg_.num_key_value_heads * cfg_.head_dim;
    uint32_t QKV_dim = Q_dim + 2 * KV_dim;
    uint32_t max_rope_pos = max_seq_ * 2;

    dummy_zero_ = ctx_.alloc_buffer(std::max({H, I, QKV_dim}) * sizeof(uint16_t));
    std::memset(dummy_zero_.cpu_ptr, 0, dummy_zero_.nbytes);

    size_t lut_bytes = static_cast<size_t>(max_rope_pos) * (cfg_.head_dim >> 1) * sizeof(float);
    buf_cos_ = ctx_.alloc_buffer(lut_bytes);
    buf_sin_ = ctx_.alloc_buffer(lut_bytes);
    fill_rope_lut(static_cast<float*>(buf_cos_.cpu_ptr), static_cast<float*>(buf_sin_.cpu_ptr), max_rope_pos, cfg_.head_dim, cfg_.rope_theta);

    // Prefix KV cache buffers (one per layer: [nkv, max_seq, 128])
    size_t pref_kv_bytes = static_cast<size_t>(cfg_.num_key_value_heads) * max_seq_ * cfg_.head_dim * sizeof(uint16_t);
    buf_pref_k_.resize(cfg_.num_hidden_layers);
    buf_pref_v_.resize(cfg_.num_hidden_layers);
    for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
        buf_pref_k_[i] = ctx_.alloc_buffer(pref_kv_bytes);
        buf_pref_v_[i] = ctx_.alloc_buffer(pref_kv_bytes);
    }

    const uint32_t max_tiles = max_batch_ + ceil_div(max_tokens_, 32) + 16;
    buf_ids_       = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * sizeof(int32_t));
    buf_pos_ids_   = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * sizeof(int32_t));
    buf_x_         = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_norm_      = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_qkv_       = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * QKV_dim * sizeof(uint16_t));
    buf_q_         = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * Q_dim * sizeof(uint16_t));
    buf_k_         = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * KV_dim * sizeof(uint16_t));
    buf_v_         = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * KV_dim * sizeof(uint16_t));
    buf_attn_      = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * Q_dim * sizeof(uint16_t));
    buf_act_       = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * I * sizeof(uint16_t));
    buf_last_      = ctx_.alloc_buffer(static_cast<size_t>(max_batch_) * H * sizeof(uint16_t));
    buf_last_norm_ = ctx_.alloc_buffer(static_cast<size_t>(max_batch_) * H * sizeof(uint16_t));
    buf_last_pos_  = ctx_.alloc_buffer(static_cast<size_t>(max_batch_) * sizeof(int32_t));
    buf_logits_    = ctx_.alloc_buffer(static_cast<size_t>(max_batch_) * 4 * sizeof(uint16_t));
    buf_cu_seq_    = ctx_.alloc_buffer(static_cast<size_t>(max_batch_ + 1) * sizeof(int32_t));
    buf_tile_seq_  = ctx_.alloc_buffer(static_cast<size_t>(max_tiles) * sizeof(int32_t));
    buf_tile_q0_   = ctx_.alloc_buffer(static_cast<size_t>(max_tiles) * sizeof(int32_t));

    // Prefix-pass small metadata buffers
    uint32_t max_p_tiles = ceil_div(max_seq_, 32) + 4;
    buf_p_ids_  = ctx_.alloc_buffer(static_cast<size_t>(max_seq_) * sizeof(int32_t));
    buf_p_pos_  = ctx_.alloc_buffer(static_cast<size_t>(max_seq_) * sizeof(int32_t));
    buf_p_cu_   = ctx_.alloc_buffer(2 * sizeof(int32_t));
    buf_p_tseq_ = ctx_.alloc_buffer(static_cast<size_t>(max_p_tiles) * sizeof(int32_t));
    buf_p_tq0_  = ctx_.alloc_buffer(static_cast<size_t>(max_p_tiles) * sizeof(int32_t));
}

Qwen3RerankerEngine::~Qwen3RerankerEngine() {
    ctx_.free_buffer(dummy_zero_);
    ctx_.free_buffer(buf_cos_);
    ctx_.free_buffer(buf_sin_);
    for (auto& b : buf_pref_k_) ctx_.free_buffer(b);
    for (auto& b : buf_pref_v_) ctx_.free_buffer(b);
    ctx_.free_buffer(buf_ids_);
    ctx_.free_buffer(buf_pos_ids_);
    ctx_.free_buffer(buf_x_);
    ctx_.free_buffer(buf_norm_);
    ctx_.free_buffer(buf_qkv_);
    ctx_.free_buffer(buf_q_);
    ctx_.free_buffer(buf_k_);
    ctx_.free_buffer(buf_v_);
    ctx_.free_buffer(buf_attn_);
    ctx_.free_buffer(buf_act_);
    ctx_.free_buffer(buf_last_);
    ctx_.free_buffer(buf_last_norm_);
    ctx_.free_buffer(buf_last_pos_);
    ctx_.free_buffer(buf_logits_);
    ctx_.free_buffer(buf_cu_seq_);
    ctx_.free_buffer(buf_tile_seq_);
    ctx_.free_buffer(buf_tile_q0_);
    ctx_.free_buffer(buf_p_ids_);
    ctx_.free_buffer(buf_p_pos_);
    ctx_.free_buffer(buf_p_cu_);
    ctx_.free_buffer(buf_p_tseq_);
    ctx_.free_buffer(buf_p_tq0_);
}

void Qwen3RerankerEngine::parse_config(const std::string& json_str) {
    @autoreleasepool {
        NSDictionary* d = parse_json_dict(json_str);
        cfg_.hidden_size         = [d[@"hidden_size"] unsignedIntValue];
        cfg_.intermediate_size   = [d[@"intermediate_size"] unsignedIntValue];
        cfg_.num_hidden_layers   = [d[@"num_hidden_layers"] unsignedIntValue];
        cfg_.num_attention_heads = [d[@"num_attention_heads"] unsignedIntValue];
        cfg_.num_key_value_heads = [d[@"num_key_value_heads"] unsignedIntValue];
        cfg_.head_dim            = [d[@"head_dim"] unsignedIntValue];
        cfg_.rope_theta          = [d[@"rope_theta"] floatValue];
        cfg_.rms_eps             = [d[@"rms_eps"] floatValue];
        NSString* q = d[@"quant"];
        cfg_.is_int8 = [q isEqualToString:@"int8"];
    }
}

Qwen3RerankerEngine::LinearWeight Qwen3RerankerEngine::load_linear(const std::string& prefix, bool allow_int8) {
    LinearWeight lw;
    if (allow_int8 && store_.has(prefix + ".q")) {
        lw.is_int8 = true;
        lw.w = store_.buf(prefix + ".q");
        lw.scale = store_.buf(prefix + ".s");
    } else {
        lw.is_int8 = false;
        lw.w = store_.buf(prefix);
    }
    return lw;
}

void Qwen3RerankerEngine::dispatch_linear(
    Buffer A, const LinearWeight& W, Buffer C,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t epilogue, Buffer bias, Buffer residual
) {
    int32_t Mi = static_cast<int32_t>(M);
    int32_t Ni = static_cast<int32_t>(N);
    int32_t Ki = static_cast<int32_t>(K);
    if (W.is_int8) {
        if (M == 1) {
            ctx_.dispatch_threadgroups(pso_gemv_int8_, {A, W.w, W.scale, bias, residual, C},
                {{&N, 4}, {&K, 4}, {&epilogue, 4}}, ceil_div(N, 4), 1, 1, 128, 1, 1);
        } else if (M <= 32) {
            ctx_.dispatch_threadgroups(pso_mpp_int8_16x32_, {A, W.w, W.scale, bias, residual, C},
                {{&Mi, 4}, {&Ni, 4}, {&Ki, 4}, {&epilogue, 4}}, ceil_div(N, 32), ceil_div(M, 16), 1, 64, 1, 1);
        } else if (M <= 64) {
            ctx_.dispatch_threadgroups(pso_mpp_int8_32x64_, {A, W.w, W.scale, bias, residual, C},
                {{&Mi, 4}, {&Ni, 4}, {&Ki, 4}, {&epilogue, 4}}, ceil_div(N, 64), ceil_div(M, 32), 1, 128, 1, 1);
        } else {
            ctx_.dispatch_threadgroups(pso_mpp_int8_64x64_, {A, W.w, W.scale, bias, residual, C},
                {{&Mi, 4}, {&Ni, 4}, {&Ki, 4}, {&epilogue, 4}}, ceil_div(N, 64), ceil_div(M, 64), 1, 128, 1, 1);
        }
    } else {
        if (M == 1) {
            ctx_.dispatch_threadgroups(pso_gemv_fp16_, {A, W.w, bias, residual, C},
                {{&N, 4}, {&K, 4}, {&epilogue, 4}}, ceil_div(N, 4), 1, 1, 128, 1, 1);
        } else if (M <= 32) {
            ctx_.dispatch_threadgroups(pso_mpp_fp16_16x32_, {A, W.w, bias, residual, C},
                {{&Mi, 4}, {&Ni, 4}, {&Ki, 4}, {&epilogue, 4}}, ceil_div(N, 32), ceil_div(M, 16), 1, 64, 1, 1);
        } else if (M <= 64) {
            ctx_.dispatch_threadgroups(pso_mpp_fp16_32x64_, {A, W.w, bias, residual, C},
                {{&Mi, 4}, {&Ni, 4}, {&Ki, 4}, {&epilogue, 4}}, ceil_div(N, 64), ceil_div(M, 32), 1, 128, 1, 1);
        } else if (M <= 256 || N < 128) {
            ctx_.dispatch_threadgroups(pso_mpp_fp16_64x64_, {A, W.w, bias, residual, C},
                {{&Mi, 4}, {&Ni, 4}, {&Ki, 4}, {&epilogue, 4}}, ceil_div(N, 64), ceil_div(M, 64), 1, 128, 1, 1);
        } else {
            ctx_.dispatch_threadgroups(pso_mpp_fp16_64x128_, {A, W.w, bias, residual, C},
                {{&Mi, 4}, {&Ni, 4}, {&Ki, 4}, {&epilogue, 4}}, ceil_div(N, 128), ceil_div(M, 64), 1, 128, 1, 1);
        }
    }
}

void Qwen3RerankerEngine::dispatch_fused_swiglu(
    Buffer A, const LinearWeight& Wgu, Buffer C, uint32_t M, uint32_t I, uint32_t K
) {
    int32_t Mi = static_cast<int32_t>(M);
    int32_t Ii = static_cast<int32_t>(I);
    int32_t Ki = static_cast<int32_t>(K);
    if (Wgu.is_int8) {
        if (M <= 32) {
            ctx_.dispatch_threadgroups(pso_swiglu_int8_16x32_, {A, Wgu.w, Wgu.scale, C},
                {{&Mi, 4}, {&Ii, 4}, {&Ki, 4}}, ceil_div(I, 32), ceil_div(M, 16), 1, 64, 1, 1);
        } else if (M <= 96) {
            ctx_.dispatch_threadgroups(pso_swiglu_int8_32x64_, {A, Wgu.w, Wgu.scale, C},
                {{&Mi, 4}, {&Ii, 4}, {&Ki, 4}}, ceil_div(I, 64), ceil_div(M, 32), 1, 128, 1, 1);
        } else {
            ctx_.dispatch_threadgroups(pso_swiglu_int8_64x64_, {A, Wgu.w, Wgu.scale, C},
                {{&Mi, 4}, {&Ii, 4}, {&Ki, 4}}, ceil_div(I, 64), ceil_div(M, 64), 1, 128, 1, 1);
        }
    } else {
        if (M <= 32) {
            ctx_.dispatch_threadgroups(pso_swiglu_fp16_16x32_, {A, Wgu.w, C},
                {{&Mi, 4}, {&Ii, 4}, {&Ki, 4}}, ceil_div(I, 32), ceil_div(M, 16), 1, 64, 1, 1);
        } else if (M <= 96) {
            ctx_.dispatch_threadgroups(pso_swiglu_fp16_32x64_, {A, Wgu.w, C},
                {{&Mi, 4}, {&Ii, 4}, {&Ki, 4}}, ceil_div(I, 64), ceil_div(M, 32), 1, 128, 1, 1);
        } else {
            ctx_.dispatch_threadgroups(pso_swiglu_fp16_64x64_, {A, Wgu.w, C},
                {{&Mi, 4}, {&Ii, 4}, {&Ki, 4}}, ceil_div(I, 64), ceil_div(M, 64), 1, 128, 1, 1);
        }
    }
}

void Qwen3RerankerEngine::forward(const int32_t* input_ids, uint32_t S, float out_logits[2]) {
    int32_t cu[2] = {0, static_cast<int32_t>(S)};
    run_varlen_impl(nullptr, 0, input_ids, cu, 1, out_logits);
}

void Qwen3RerankerEngine::forward_batch(
    const int32_t* flat_ids, const int32_t* cu_seqlens, uint32_t B, float* out_logits
) {
    run_varlen_impl(nullptr, 0, flat_ids, cu_seqlens, B, out_logits);
}

void Qwen3RerankerEngine::forward_batch_prefix(
    const int32_t* prefix_ids, uint32_t P,
    const int32_t* suffix_flat_ids, const int32_t* cu_suffix_lens,
    uint32_t B, float* out_logits
) {
    run_varlen_impl(prefix_ids, P, suffix_flat_ids, cu_suffix_lens, B, out_logits);
}

void Qwen3RerankerEngine::run_varlen_impl(
    const int32_t* prefix_ids, uint32_t P,
    const int32_t* flat_ids, const int32_t* cu_seqlens,
    uint32_t B, float* out_logits
) {
    if (B == 0 || B > max_batch_) {
        throw std::runtime_error("Qwen3 invalid batch size: " + std::to_string(B));
    }
    if (P > max_seq_) {
        throw std::runtime_error("Qwen3 prefix exceeds max_seq: " + std::to_string(P));
    }
    const uint32_t T = static_cast<uint32_t>(cu_seqlens[B]);
    if (T == 0 || T > max_tokens_) {
        throw std::runtime_error("Qwen3 invalid total_tokens: " + std::to_string(T));
    }

    // Prepare suffix metadata
    std::memcpy(buf_ids_.cpu_ptr, flat_ids, static_cast<size_t>(T) * sizeof(int32_t));
    std::memcpy(buf_cu_seq_.cpu_ptr, cu_seqlens, static_cast<size_t>(B + 1) * sizeof(int32_t));

    int32_t* pos_ptr      = static_cast<int32_t*>(buf_pos_ids_.cpu_ptr);
    int32_t* last_pos_ptr = static_cast<int32_t*>(buf_last_pos_.cpu_ptr);
    int32_t* tseq_ptr     = static_cast<int32_t*>(buf_tile_seq_.cpu_ptr);
    int32_t* tq0_ptr      = static_cast<int32_t*>(buf_tile_q0_.cpu_ptr);
    uint32_t num_tiles = 0;
    for (uint32_t b = 0; b < B; ++b) {
        int32_t start = cu_seqlens[b];
        int32_t len = cu_seqlens[b + 1] - start;
        if (len <= 0 || static_cast<uint32_t>(len) + P > max_seq_ * 2) {
            throw std::runtime_error("Qwen3 invalid seq len: " + std::to_string(len));
        }
        for (int32_t p = 0; p < len; ++p) pos_ptr[start + p] = static_cast<int32_t>(P) + p;
        last_pos_ptr[b] = static_cast<int32_t>(P) + len - 1;
        for (int32_t q0 = 0; q0 < len; q0 += 32) {
            tseq_ptr[num_tiles] = static_cast<int32_t>(b);
            tq0_ptr[num_tiles] = q0;
            ++num_tiles;
        }
    }

    // Prepare prefix metadata if P > 0
    uint32_t num_p_tiles = 0;
    if (P > 0) {
        std::memcpy(buf_p_ids_.cpu_ptr, prefix_ids, static_cast<size_t>(P) * sizeof(int32_t));
        int32_t* ppos  = static_cast<int32_t*>(buf_p_pos_.cpu_ptr);
        int32_t* pcu   = static_cast<int32_t*>(buf_p_cu_.cpu_ptr);
        int32_t* ptseq = static_cast<int32_t*>(buf_p_tseq_.cpu_ptr);
        int32_t* ptq0  = static_cast<int32_t*>(buf_p_tq0_.cpu_ptr);
        pcu[0] = 0;
        pcu[1] = static_cast<int32_t>(P);
        for (uint32_t p = 0; p < P; ++p) ppos[p] = static_cast<int32_t>(p);
        for (uint32_t q0 = 0; q0 < P; q0 += 32) {
            ptseq[num_p_tiles] = 0;
            ptq0[num_p_tiles] = static_cast<int32_t>(q0);
            ++num_p_tiles;
        }
    }

    const uint32_t H = cfg_.hidden_size;
    const uint32_t I = cfg_.intermediate_size;
    const uint32_t nh = cfg_.num_attention_heads;
    const uint32_t nkv = cfg_.num_key_value_heads;
    const uint32_t hd = cfg_.head_dim;
    const uint32_t Q_dim = nh * hd;
    const uint32_t KV_dim = nkv * hd;
    const uint32_t QKV_dim = Q_dim + 2 * KV_dim;
    const float eps = cfg_.rms_eps;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    const int32_t Bi = static_cast<int32_t>(B);
    const int32_t Ti = static_cast<int32_t>(T);
    const int32_t Pi = static_cast<int32_t>(P);
    const int32_t nhi = static_cast<int32_t>(nh);
    const int32_t nkvi = static_cast<int32_t>(nkv);
    const int32_t zero_i = 0;
    const int32_t mode0 = 0, mode1 = 1, mode2 = 2;

    @autoreleasepool {
        ctx_.begin_pass();

        // ====================================================================
        // PHASE 1 (Optional): Shared Query-Prefix Pass (runs ONCE for P tokens!)
        // ====================================================================
        if (P > 0) {
            uint32_t H4 = H >> 2;
            ctx_.dispatch_threads(
                pso_embed_, {buf_p_ids_, emb_w_, buf_x_},
                {{&P, 4}, {&H, 4}}, H4, P, 1, std::min(H4, 64u), 1, 1
            );
            for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
                const auto& lw = layers_[i];
                ctx_.dispatch_threadgroups(
                    pso_rmsnorm_, {buf_x_, lw.in_norm, buf_norm_},
                    {{&P, 4}, {&H, 4}, {&eps, 4}}, P, 1, 1, 32, 1, 1
                );

                if (!lw.is_last) {
                    dispatch_linear(buf_norm_, lw.wqkv, buf_qkv_, P, QKV_dim, H, 0, dummy_zero_, dummy_zero_);
                    ctx_.dispatch_threadgroups(
                        pso_qknorm_rope_,
                        {buf_qkv_, lw.q_norm, lw.k_norm, buf_cos_, buf_sin_, buf_p_pos_,
                         buf_q_, buf_pref_k_[i], buf_pref_v_[i]},
                        {{&Pi, 4}, {&nhi, 4}, {&nkvi, 4}, {&mode0, 4}, {&eps, 4}},
                        P, nh + 2 * nkv, 1, 32, 1, 1
                    );
                    ctx_.dispatch_threadgroups(
                        pso_gqa_fa_,
                        {buf_q_, buf_pref_k_[i], buf_pref_v_[i], dummy_zero_, dummy_zero_, buf_attn_,
                         buf_p_cu_, buf_p_tseq_, buf_p_tq0_},
                        {{&Pi, 4}, {&zero_i, 4}, {&zero_i, 4}, {&nhi, 4}, {&nkvi, 4}, {&scale, 4}},
                        num_p_tiles, nh, 1, 128, 1, 1
                    );
                    dispatch_linear(buf_attn_, lw.wo, buf_x_, P, H, Q_dim, 2, dummy_zero_, buf_x_);

                    ctx_.dispatch_threadgroups(
                        pso_rmsnorm_, {buf_x_, lw.post_norm, buf_norm_},
                        {{&P, 4}, {&H, 4}, {&eps, 4}}, P, 1, 1, 32, 1, 1
                    );
                    dispatch_fused_swiglu(buf_norm_, lw.w_gu, buf_act_, P, I, H);
                    dispatch_linear(buf_act_, lw.w_down, buf_x_, P, H, I, 2, dummy_zero_, buf_x_);
                } else {
                    // Layer 27 prefix: ONLY need prefix K & V! Skip Layer 27 Q, attn, Wo, FFN on prefix!
                    dispatch_linear(buf_norm_, lw.wkv, buf_qkv_, P, 2 * KV_dim, H, 0, dummy_zero_, dummy_zero_);
                    ctx_.dispatch_threadgroups(
                        pso_qknorm_rope_,
                        {buf_qkv_, lw.q_norm, lw.k_norm, buf_cos_, buf_sin_, buf_p_pos_,
                         dummy_zero_, buf_pref_k_[i], buf_pref_v_[i]},
                        {{&Pi, 4}, {&nhi, 4}, {&nkvi, 4}, {&mode1, 4}, {&eps, 4}},
                        P, 2 * nkv, 1, 32, 1, 1
                    );
                }
            }
        }

        // ====================================================================
        // PHASE 2: Ragged Varlen Pass across all B sequences (or B doc suffixes)
        // ====================================================================
        uint32_t H4 = H >> 2;
        ctx_.dispatch_threads(
            pso_embed_, {buf_ids_, emb_w_, buf_x_},
            {{&T, 4}, {&H, 4}}, H4, T, 1, std::min(H4, 64u), 1, 1
        );

        for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
            const auto& lw = layers_[i];
            if (!lw.is_last) {
                ctx_.dispatch_threadgroups(
                    pso_rmsnorm_, {buf_x_, lw.in_norm, buf_norm_},
                    {{&T, 4}, {&H, 4}, {&eps, 4}}, T, 1, 1, 32, 1, 1
                );
                dispatch_linear(buf_norm_, lw.wqkv, buf_qkv_, T, QKV_dim, H, 0, dummy_zero_, dummy_zero_);
                ctx_.dispatch_threadgroups(
                    pso_qknorm_rope_,
                    {buf_qkv_, lw.q_norm, lw.k_norm, buf_cos_, buf_sin_, buf_pos_ids_,
                     buf_q_, buf_k_, buf_v_},
                    {{&Ti, 4}, {&nhi, 4}, {&nkvi, 4}, {&mode0, 4}, {&eps, 4}},
                    T, nh + 2 * nkv, 1, 32, 1, 1
                );

                ctx_.dispatch_threadgroups(
                    pso_gqa_fa_,
                    {buf_q_, buf_k_, buf_v_, buf_pref_k_[i], buf_pref_v_[i], buf_attn_,
                     buf_cu_seq_, buf_tile_seq_, buf_tile_q0_},
                    {{&Ti, 4}, {&Pi, 4}, {&Pi, 4}, {&nhi, 4}, {&nkvi, 4}, {&scale, 4}},
                    num_tiles, nh, 1, 128, 1, 1
                );

                dispatch_linear(buf_attn_, lw.wo, buf_x_, T, H, Q_dim, 2, dummy_zero_, buf_x_);

                ctx_.dispatch_threadgroups(
                    pso_rmsnorm_, {buf_x_, lw.post_norm, buf_norm_},
                    {{&T, 4}, {&H, 4}, {&eps, 4}}, T, 1, 1, 32, 1, 1
                );
                dispatch_fused_swiglu(buf_norm_, lw.w_gu, buf_act_, T, I, H);
                dispatch_linear(buf_act_, lw.w_down, buf_x_, T, H, I, 2, dummy_zero_, buf_x_);
            } else {
                // Layer 27: Lossless LAST-TOKEN-ONLY across all B sequences (~98% FFN skipped!)
                ctx_.dispatch_threads(
                    pso_gather_last_, {buf_x_, buf_cu_seq_, buf_last_},
                    {{&B, 4}, {&H, 4}}, H, B, 1, std::min(H, 64u), 1, 1
                );
                // Norm all T tokens for K, V
                ctx_.dispatch_threadgroups(
                    pso_rmsnorm_, {buf_x_, lw.in_norm, buf_norm_},
                    {{&T, 4}, {&H, 4}, {&eps, 4}}, T, 1, 1, 32, 1, 1
                );
                dispatch_linear(buf_norm_, lw.wkv, buf_qkv_, T, 2 * KV_dim, H, 0, dummy_zero_, dummy_zero_);
                ctx_.dispatch_threadgroups(
                    pso_qknorm_rope_,
                    {buf_qkv_, lw.q_norm, lw.k_norm, buf_cos_, buf_sin_, buf_pos_ids_,
                     dummy_zero_, buf_k_, buf_v_},
                    {{&Ti, 4}, {&nhi, 4}, {&nkvi, 4}, {&mode1, 4}, {&eps, 4}},
                    T, 2 * nkv, 1, 32, 1, 1
                );

                // Norm only B last tokens for Q_last
                ctx_.dispatch_threadgroups(
                    pso_rmsnorm_, {buf_last_, lw.in_norm, buf_last_norm_},
                    {{&B, 4}, {&H, 4}, {&eps, 4}}, B, 1, 1, 32, 1, 1
                );
                dispatch_linear(buf_last_norm_, lw.wq, buf_qkv_, B, Q_dim, H, 0, dummy_zero_, dummy_zero_);
                ctx_.dispatch_threadgroups(
                    pso_qknorm_rope_,
                    {buf_qkv_, lw.q_norm, lw.k_norm, buf_cos_, buf_sin_, buf_last_pos_,
                     buf_q_, dummy_zero_, dummy_zero_},
                    {{&Bi, 4}, {&nhi, 4}, {&nkvi, 4}, {&mode2, 4}, {&eps, 4}},
                    B, nh, 1, 32, 1, 1
                );

                // Last-token-only causal GQA attention attending over [prefix_KV, suffix_KV]
                ctx_.dispatch_threadgroups(
                    pso_last_attn_,
                    {buf_q_, buf_k_, buf_v_, buf_pref_k_[i], buf_pref_v_[i], buf_cu_seq_, buf_attn_},
                    {{&Bi, 4}, {&Ti, 4}, {&Pi, 4}, {&Pi, 4}, {&nhi, 4}, {&nkvi, 4}, {&scale, 4}},
                    B, nh, 1, 32, 1, 1
                );

                // Wo + residual -> RMSNorm -> Fused SwiGLU -> W_down + residual on ONLY B tokens!
                dispatch_linear(buf_attn_, lw.wo, buf_last_, B, H, Q_dim, 2, dummy_zero_, buf_last_);
                ctx_.dispatch_threadgroups(
                    pso_rmsnorm_, {buf_last_, lw.post_norm, buf_last_norm_},
                    {{&B, 4}, {&H, 4}, {&eps, 4}}, B, 1, 1, 32, 1, 1
                );
                dispatch_fused_swiglu(buf_last_norm_, lw.w_gu, buf_act_, B, I, H);
                dispatch_linear(buf_act_, lw.w_down, buf_last_, B, H, I, 2, dummy_zero_, buf_last_);
            }
        }

        // 3. Final RMSNorm -> 2-row Pruned lm_head ([no, yes] = 4 KB instead of 310 MB!)
        ctx_.dispatch_threadgroups(
            pso_rmsnorm_, {buf_last_, final_norm_, buf_last_norm_},
            {{&B, 4}, {&H, 4}, {&eps, 4}}, B, 1, 1, 32, 1, 1
        );
        dispatch_linear(buf_last_norm_, lm_head_2_, buf_logits_, B, 2, H, 0, dummy_zero_, dummy_zero_);

        ctx_.end_pass_and_wait();
    }

    const uint16_t* raw = static_cast<const uint16_t*>(buf_logits_.cpu_ptr);
    for (uint32_t b = 0; b < B; ++b) {
        out_logits[2 * b + 0] = half_to_float(raw[2 * b + 0]);  // "no"
        out_logits[2 * b + 1] = half_to_float(raw[2 * b + 1]);  // "yes"
    }
}

}  // namespace infopt
