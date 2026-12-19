#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "modernbert_engine.h"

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
        throw std::runtime_error("Failed to parse model config JSON");
    }
    return (NSDictionary*)obj;
}

void fill_rope_lut(float* cos_out, float* sin_out, uint32_t max_seq, uint32_t head_dim, float theta) {
    uint32_t half_d = head_dim >> 1;
    std::vector<double> inv_freq(half_d);
    for (uint32_t d = 0; d < half_d; ++d) {
        inv_freq[d] = std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(d) / static_cast<double>(head_dim));
    }
    for (uint32_t s = 0; s < max_seq; ++s) {
        for (uint32_t d = 0; d < half_d; ++d) {
            double ang = static_cast<double>(s) * inv_freq[d];
            cos_out[s * half_d + d] = static_cast<float>(std::cos(ang));
            sin_out[s * half_d + d] = static_cast<float>(std::sin(ang));
        }
    }
}

}  // namespace

ModernBertEngine::ModernBertEngine(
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

    ctx_.load_shader_file(shader_dir + "/common_ops.metal");
    ctx_.load_shader_file(shader_dir + "/gemm.metal");
    ctx_.load_shader_file(shader_dir + "/gemm_mpp.metal");
    ctx_.load_shader_file(shader_dir + "/fused_qkv_mpp.metal");
    ctx_.load_shader_file(shader_dir + "/attention.metal");
    ctx_.load_shader_file(shader_dir + "/attention_mpp.metal");
    ctx_.load_shader_file(shader_dir + "/varlen_ops.metal");

    pso_embed_ln_         = ctx_.get_pipeline("modernbert_embed_ln_simd_fp16");
    pso_ln_               = ctx_.get_pipeline("layernorm_simd_fp16");
    pso_attn_v1_          = ctx_.get_pipeline("modernbert_flash_attn_d64_fp16");
    pso_attn_fa_32x64_    = ctx_.get_pipeline("mpp_modernbert_fa_32x64");
    pso_attn_fa_varlen_32x64_ = ctx_.get_pipeline("mpp_modernbert_fa_varlen_32x64");
    pso_mean_pool_        = ctx_.get_pipeline("mean_pool_fp16");
    pso_mean_pool_varlen_ = ctx_.get_pipeline("mean_pool_varlen_fp16");

    pso_mpp_fp16_16x32_   = ctx_.get_pipeline("mpp_gemm_fp16_16x32");
    pso_mpp_fp16_32x64_   = ctx_.get_pipeline("mpp_gemm_fp16_32x64");
    pso_mpp_fp16_64x64_   = ctx_.get_pipeline("mpp_gemm_fp16_64x64");
    pso_mpp_fp16_64x128_  = ctx_.get_pipeline("mpp_gemm_fp16_64x128");
    pso_mpp_int8_16x32_   = ctx_.get_pipeline("mpp_gemm_int8_16x32");
    pso_mpp_int8_32x64_   = ctx_.get_pipeline("mpp_gemm_int8_32x64");
    pso_mpp_int8_64x64_   = ctx_.get_pipeline("mpp_gemm_int8_64x64");
    pso_mpp_int8_64x128_  = ctx_.get_pipeline("mpp_gemm_int8_64x128");

    pso_wqkv_rope_fp16_16_ = ctx_.get_pipeline("mpp_modernbert_wqkv_rope_fp16_16");
    pso_wqkv_rope_fp16_32_ = ctx_.get_pipeline("mpp_modernbert_wqkv_rope_fp16_32");
    pso_wqkv_rope_fp16_64_ = ctx_.get_pipeline("mpp_modernbert_wqkv_rope_fp16_64");
    pso_wqkv_rope_int8_16_ = ctx_.get_pipeline("mpp_modernbert_wqkv_rope_int8_16");
    pso_wqkv_rope_int8_32_ = ctx_.get_pipeline("mpp_modernbert_wqkv_rope_int8_32");
    pso_wqkv_rope_int8_64_ = ctx_.get_pipeline("mpp_modernbert_wqkv_rope_int8_64");
    pso_wqkv_rope_vl_fp16_32_ = ctx_.get_pipeline("mpp_modernbert_wqkv_rope_varlen_fp16_32");
    pso_wqkv_rope_vl_fp16_64_ = ctx_.get_pipeline("mpp_modernbert_wqkv_rope_varlen_fp16_64");
    pso_wqkv_rope_vl_int8_32_ = ctx_.get_pipeline("mpp_modernbert_wqkv_rope_varlen_int8_32");
    pso_wqkv_rope_vl_int8_64_ = ctx_.get_pipeline("mpp_modernbert_wqkv_rope_varlen_int8_64");

    pso_geglu_fp16_16x32_ = ctx_.get_pipeline("mpp_gemm_geglu_fp16_16x32");
    pso_geglu_fp16_32x64_ = ctx_.get_pipeline("mpp_gemm_geglu_fp16_32x64");
    pso_geglu_fp16_64x64_ = ctx_.get_pipeline("mpp_gemm_geglu_fp16_64x64");
    pso_geglu_int8_16x32_ = ctx_.get_pipeline("mpp_gemm_geglu_int8_16x32");
    pso_geglu_int8_32x64_ = ctx_.get_pipeline("mpp_gemm_geglu_int8_32x64");
    pso_geglu_int8_64x64_ = ctx_.get_pipeline("mpp_gemm_geglu_int8_64x64");

    pso_gemv_fp16_        = ctx_.get_pipeline("gemv_fp16");
    pso_gemv_int8_        = ctx_.get_pipeline("gemv_int8");

    emb_w_ = store_.buf("emb.weight");
    emb_norm_ = store_.buf("emb.norm");

    layers_.resize(cfg_.num_hidden_layers);
    for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
        std::string p = "l" + std::to_string(i);
        if (store_.has(p + ".attn_norm")) {
            layers_[i].has_attn_norm = true;
            layers_[i].attn_norm = store_.buf(p + ".attn_norm");
        }
        layers_[i].wqkv     = load_linear(p + ".wqkv", cfg_.is_int8);
        layers_[i].wo       = load_linear(p + ".wo", cfg_.is_int8);
        layers_[i].mlp_norm = store_.buf(p + ".mlp_norm");
        layers_[i].wi       = load_linear(p + ".wi", cfg_.is_int8);
        layers_[i].w_mlp_o  = load_linear(p + ".w_mlp_o", cfg_.is_int8);
    }

    final_norm_ = store_.buf("final_norm");
    head_dense_ = load_linear("head.dense", false);
    head_norm_  = store_.buf("head.norm");
    cls_w_      = load_linear("classifier.weight", false);
    cls_b_      = store_.buf("classifier.bias");

    uint32_t H = cfg_.hidden_size;
    uint32_t I = cfg_.intermediate_size;
    uint32_t half_d = cfg_.head_dim >> 1;

    dummy_zero_ = ctx_.alloc_buffer(std::max({H, 2 * I, 3 * H}) * sizeof(uint16_t));
    std::memset(dummy_zero_.cpu_ptr, 0, dummy_zero_.nbytes);

    size_t lut_bytes = static_cast<size_t>(max_seq_) * half_d * sizeof(float);
    buf_cos_full_  = ctx_.alloc_buffer(lut_bytes);
    buf_sin_full_  = ctx_.alloc_buffer(lut_bytes);
    buf_cos_local_ = ctx_.alloc_buffer(lut_bytes);
    buf_sin_local_ = ctx_.alloc_buffer(lut_bytes);
    fill_rope_lut(static_cast<float*>(buf_cos_full_.cpu_ptr),  static_cast<float*>(buf_sin_full_.cpu_ptr),  max_seq_, cfg_.head_dim, cfg_.full_rope_theta);
    fill_rope_lut(static_cast<float*>(buf_cos_local_.cpu_ptr), static_cast<float*>(buf_sin_local_.cpu_ptr), max_seq_, cfg_.head_dim, cfg_.local_rope_theta);

    // Pre-allocated scratchpads (neither buf_qkv_ nor buf_wi_ needed!)
    const uint32_t max_tiles = max_batch_ + ceil_div(max_tokens_, 32) + 16;
    buf_ids_      = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * sizeof(int32_t));
    buf_x_        = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_norm_     = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_q_        = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_k_        = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_v_        = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_attn_     = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_act_      = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * I * sizeof(uint16_t));
    buf_pool_     = ctx_.alloc_buffer(static_cast<size_t>(max_batch_) * H * sizeof(uint16_t));
    buf_head_     = ctx_.alloc_buffer(static_cast<size_t>(max_batch_) * H * sizeof(uint16_t));
    buf_head_ln_  = ctx_.alloc_buffer(static_cast<size_t>(max_batch_) * H * sizeof(uint16_t));
    buf_logits_   = ctx_.alloc_buffer(static_cast<size_t>(max_batch_) * 4 * sizeof(uint16_t));
    buf_pos_ids_  = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * sizeof(int32_t));
    buf_cu_seq_   = ctx_.alloc_buffer(static_cast<size_t>(max_batch_ + 1) * sizeof(int32_t));
    buf_tile_seq_ = ctx_.alloc_buffer(static_cast<size_t>(max_tiles) * sizeof(int32_t));
    buf_tile_q0_  = ctx_.alloc_buffer(static_cast<size_t>(max_tiles) * sizeof(int32_t));
}

ModernBertEngine::~ModernBertEngine() {
    ctx_.free_buffer(dummy_zero_);
    ctx_.free_buffer(buf_cos_full_);
    ctx_.free_buffer(buf_sin_full_);
    ctx_.free_buffer(buf_cos_local_);
    ctx_.free_buffer(buf_sin_local_);
    ctx_.free_buffer(buf_ids_);
    ctx_.free_buffer(buf_x_);
    ctx_.free_buffer(buf_norm_);
    ctx_.free_buffer(buf_q_);
    ctx_.free_buffer(buf_k_);
    ctx_.free_buffer(buf_v_);
    ctx_.free_buffer(buf_attn_);
    ctx_.free_buffer(buf_act_);
    ctx_.free_buffer(buf_pool_);
    ctx_.free_buffer(buf_head_);
    ctx_.free_buffer(buf_head_ln_);
    ctx_.free_buffer(buf_logits_);
    ctx_.free_buffer(buf_pos_ids_);
    ctx_.free_buffer(buf_cu_seq_);
    ctx_.free_buffer(buf_tile_seq_);
    ctx_.free_buffer(buf_tile_q0_);
}

void ModernBertEngine::parse_config(const std::string& json_str) {
    @autoreleasepool {
        NSDictionary* d = parse_json_dict(json_str);
        cfg_.hidden_size         = [d[@"hidden_size"] unsignedIntValue];
        cfg_.intermediate_size   = [d[@"intermediate_size"] unsignedIntValue];
        cfg_.num_hidden_layers   = [d[@"num_hidden_layers"] unsignedIntValue];
        cfg_.num_attention_heads = [d[@"num_attention_heads"] unsignedIntValue];
        cfg_.head_dim            = [d[@"head_dim"] unsignedIntValue];
        cfg_.sliding_window      = [d[@"sliding_window"] unsignedIntValue];
        cfg_.full_rope_theta     = [d[@"full_rope_theta"] floatValue];
        cfg_.local_rope_theta    = [d[@"local_rope_theta"] floatValue];
        cfg_.norm_eps            = [d[@"norm_eps"] floatValue];
        NSString* pool = d[@"classifier_pooling"];
        cfg_.use_mean_pool = [pool isEqualToString:@"mean"];
        NSString* q = d[@"quant"];
        cfg_.is_int8 = [q isEqualToString:@"int8"];
        NSArray* sl = d[@"is_sliding"];
        cfg_.is_sliding.clear();
        for (NSNumber* num in sl) {
            cfg_.is_sliding.push_back([num unsignedCharValue]);
        }
    }
}

ModernBertEngine::LinearWeight ModernBertEngine::load_linear(const std::string& prefix, bool allow_int8) {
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

void ModernBertEngine::dispatch_linear(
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

void ModernBertEngine::dispatch_fused_wqkv_rope(
    Buffer A, const LinearWeight& Wqkv, Buffer cos_b, Buffer sin_b,
    uint32_t S, uint32_t nh, uint32_t H
) {
    int32_t Si = static_cast<int32_t>(S);
    int32_t nhi = static_cast<int32_t>(nh);
    int32_t Hi = static_cast<int32_t>(H);
    if (Wqkv.is_int8) {
        if (S <= 32) {
            ctx_.dispatch_threadgroups(pso_wqkv_rope_int8_16_, {A, Wqkv.w, Wqkv.scale, cos_b, sin_b, buf_q_, buf_k_, buf_v_},
                {{&Si, 4}, {&nhi, 4}, {&Hi, 4}}, 3 * nh, ceil_div(S, 16), 1, 64, 1, 1);
        } else if (S <= 96) {
            ctx_.dispatch_threadgroups(pso_wqkv_rope_int8_32_, {A, Wqkv.w, Wqkv.scale, cos_b, sin_b, buf_q_, buf_k_, buf_v_},
                {{&Si, 4}, {&nhi, 4}, {&Hi, 4}}, 3 * nh, ceil_div(S, 32), 1, 128, 1, 1);
        } else {
            ctx_.dispatch_threadgroups(pso_wqkv_rope_int8_64_, {A, Wqkv.w, Wqkv.scale, cos_b, sin_b, buf_q_, buf_k_, buf_v_},
                {{&Si, 4}, {&nhi, 4}, {&Hi, 4}}, 3 * nh, ceil_div(S, 64), 1, 128, 1, 1);
        }
    } else {
        if (S <= 32) {
            ctx_.dispatch_threadgroups(pso_wqkv_rope_fp16_16_, {A, Wqkv.w, cos_b, sin_b, buf_q_, buf_k_, buf_v_},
                {{&Si, 4}, {&nhi, 4}, {&Hi, 4}}, 3 * nh, ceil_div(S, 16), 1, 64, 1, 1);
        } else if (S <= 96) {
            ctx_.dispatch_threadgroups(pso_wqkv_rope_fp16_32_, {A, Wqkv.w, cos_b, sin_b, buf_q_, buf_k_, buf_v_},
                {{&Si, 4}, {&nhi, 4}, {&Hi, 4}}, 3 * nh, ceil_div(S, 32), 1, 128, 1, 1);
        } else {
            ctx_.dispatch_threadgroups(pso_wqkv_rope_fp16_64_, {A, Wqkv.w, cos_b, sin_b, buf_q_, buf_k_, buf_v_},
                {{&Si, 4}, {&nhi, 4}, {&Hi, 4}}, 3 * nh, ceil_div(S, 64), 1, 128, 1, 1);
        }
    }
}

void ModernBertEngine::dispatch_fused_wqkv_rope_varlen(
    Buffer A, const LinearWeight& Wqkv, Buffer cos_b, Buffer sin_b,
    uint32_t T, uint32_t nh, uint32_t H
) {
    int32_t Ti = static_cast<int32_t>(T);
    int32_t nhi = static_cast<int32_t>(nh);
    int32_t Hi = static_cast<int32_t>(H);
    if (Wqkv.is_int8) {
        if (T <= 96) {
            ctx_.dispatch_threadgroups(pso_wqkv_rope_vl_int8_32_,
                {A, Wqkv.w, Wqkv.scale, cos_b, sin_b, buf_pos_ids_, buf_q_, buf_k_, buf_v_},
                {{&Ti, 4}, {&nhi, 4}, {&Hi, 4}}, 3 * nh, ceil_div(T, 32), 1, 128, 1, 1);
        } else {
            ctx_.dispatch_threadgroups(pso_wqkv_rope_vl_int8_64_,
                {A, Wqkv.w, Wqkv.scale, cos_b, sin_b, buf_pos_ids_, buf_q_, buf_k_, buf_v_},
                {{&Ti, 4}, {&nhi, 4}, {&Hi, 4}}, 3 * nh, ceil_div(T, 64), 1, 128, 1, 1);
        }
    } else {
        if (T <= 96) {
            ctx_.dispatch_threadgroups(pso_wqkv_rope_vl_fp16_32_,
                {A, Wqkv.w, cos_b, sin_b, buf_pos_ids_, buf_q_, buf_k_, buf_v_},
                {{&Ti, 4}, {&nhi, 4}, {&Hi, 4}}, 3 * nh, ceil_div(T, 32), 1, 128, 1, 1);
        } else {
            ctx_.dispatch_threadgroups(pso_wqkv_rope_vl_fp16_64_,
                {A, Wqkv.w, cos_b, sin_b, buf_pos_ids_, buf_q_, buf_k_, buf_v_},
                {{&Ti, 4}, {&nhi, 4}, {&Hi, 4}}, 3 * nh, ceil_div(T, 64), 1, 128, 1, 1);
        }
    }
}

void ModernBertEngine::dispatch_fused_geglu(
    Buffer A, const LinearWeight& Wi, Buffer C, uint32_t M, uint32_t I, uint32_t K
) {
    int32_t Mi = static_cast<int32_t>(M);
    int32_t Ii = static_cast<int32_t>(I);
    int32_t Ki = static_cast<int32_t>(K);
    if (Wi.is_int8) {
        if (M <= 32) {
            ctx_.dispatch_threadgroups(pso_geglu_int8_16x32_, {A, Wi.w, Wi.scale, C},
                {{&Mi, 4}, {&Ii, 4}, {&Ki, 4}}, ceil_div(I, 32), ceil_div(M, 16), 1, 64, 1, 1);
        } else if (M <= 96) {
            ctx_.dispatch_threadgroups(pso_geglu_int8_32x64_, {A, Wi.w, Wi.scale, C},
                {{&Mi, 4}, {&Ii, 4}, {&Ki, 4}}, ceil_div(I, 64), ceil_div(M, 32), 1, 128, 1, 1);
        } else {
            ctx_.dispatch_threadgroups(pso_geglu_int8_64x64_, {A, Wi.w, Wi.scale, C},
                {{&Mi, 4}, {&Ii, 4}, {&Ki, 4}}, ceil_div(I, 64), ceil_div(M, 64), 1, 128, 1, 1);
        }
    } else {
        if (M <= 32) {
            ctx_.dispatch_threadgroups(pso_geglu_fp16_16x32_, {A, Wi.w, C},
                {{&Mi, 4}, {&Ii, 4}, {&Ki, 4}}, ceil_div(I, 32), ceil_div(M, 16), 1, 64, 1, 1);
        } else if (M <= 96) {
            ctx_.dispatch_threadgroups(pso_geglu_fp16_32x64_, {A, Wi.w, C},
                {{&Mi, 4}, {&Ii, 4}, {&Ki, 4}}, ceil_div(I, 64), ceil_div(M, 32), 1, 128, 1, 1);
        } else {
            ctx_.dispatch_threadgroups(pso_geglu_fp16_64x64_, {A, Wi.w, C},
                {{&Mi, 4}, {&Ii, 4}, {&Ki, 4}}, ceil_div(I, 64), ceil_div(M, 64), 1, 128, 1, 1);
        }
    }
}

void ModernBertEngine::forward(const int32_t* input_ids, uint32_t S, float out_logits[2]) {
    if (S == 0 || S > max_seq_) {
        throw std::runtime_error("Invalid seq_len: " + std::to_string(S));
    }
    std::memcpy(buf_ids_.cpu_ptr, input_ids, S * sizeof(int32_t));

    const uint32_t H = cfg_.hidden_size;
    const uint32_t I = cfg_.intermediate_size;
    const uint32_t nh = cfg_.num_attention_heads;
    const uint32_t hd = cfg_.head_dim;
    const float eps = cfg_.norm_eps;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const uint32_t zero_u = 0;
    const uint32_t one_u = 1;
    const int32_t Si = static_cast<int32_t>(S);
    const int32_t nhi = static_cast<int32_t>(nh);

    @autoreleasepool {
        ctx_.begin_pass();

        // 1. Fused Embedding + Single-Simdgroup half4 LayerNorm
        ctx_.dispatch_threadgroups(
            pso_embed_ln_,
            {buf_ids_, emb_w_, emb_norm_, buf_x_},
            {{&S, 4}, {&H, 4}, {&eps, 4}},
            S, 1, 1,
            32, 1, 1
        );

        // 2. 22 ModernBERT layers — ONLY 7 dispatches/layer (down from 10+ in PyTorch!)
        for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
            const auto& layer = layers_[i];
            Buffer attn_in = buf_x_;
            if (layer.has_attn_norm) {
                ctx_.dispatch_threadgroups(
                    pso_ln_,
                    {buf_x_, layer.attn_norm, dummy_zero_, buf_norm_},
                    {{&S, 4}, {&H, 4}, {&eps, 4}, {&zero_u, 4}},
                    S, 1, 1,
                    32, 1, 1
                );
                attn_in = buf_norm_;
            }

            // FUSED Wqkv + RoPE + Head-Major Scatter (zero buf_qkv!)
            Buffer cos_b = cfg_.is_sliding[i] ? buf_cos_local_ : buf_cos_full_;
            Buffer sin_b = cfg_.is_sliding[i] ? buf_sin_local_ : buf_sin_full_;
            dispatch_fused_wqkv_rope(attn_in, layer.wqkv, cos_b, sin_b, S, nh, H);

            // FlashAttention: simd_sum for tiny S <= 32, BK=64 Neural Accelerator FlashAttention for S > 32!
            uint32_t win_u = cfg_.is_sliding[i] ? cfg_.sliding_window : 0u;
            if (S <= 32) {
                ctx_.dispatch_threadgroups(
                    pso_attn_v1_,
                    {buf_q_, buf_k_, buf_v_, buf_attn_},
                    {{&S, 4}, {&S, 4}, {&nh, 4}, {&win_u, 4}, {&scale, 4}},
                    ceil_div(S, 4), nh, 1,
                    128, 1, 1
                );
            } else {
                int32_t wini = static_cast<int32_t>(win_u);
                ctx_.dispatch_threadgroups(
                    pso_attn_fa_32x64_,
                    {buf_q_, buf_k_, buf_v_, buf_attn_},
                    {{&Si, 4}, {&nhi, 4}, {&wini, 4}, {&scale, 4}},
                    ceil_div(S, 32), nh, 1,
                    128, 1, 1
                );
            }

            // Wo + residual fused directly into buf_x_
            dispatch_linear(buf_attn_, layer.wo, buf_x_, S, H, H, 2, dummy_zero_, buf_x_);

            // MLP norm
            ctx_.dispatch_threadgroups(
                pso_ln_,
                {buf_x_, layer.mlp_norm, dummy_zero_, buf_norm_},
                {{&S, 4}, {&H, 4}, {&eps, 4}, {&zero_u, 4}},
                S, 1, 1,
                32, 1, 1
            );

            // FUSED Wi + GeGLU
            dispatch_fused_geglu(buf_norm_, layer.wi, buf_act_, S, I, H);

            // MLP Wo + residual fused directly into buf_x_
            dispatch_linear(buf_act_, layer.w_mlp_o, buf_x_, S, H, I, 2, dummy_zero_, buf_x_);
        }

        // 3. Final Norm + Pooling + Head + Classifier
        ctx_.dispatch_threadgroups(
            pso_ln_,
            {buf_x_, final_norm_, dummy_zero_, buf_norm_},
            {{&S, 4}, {&H, 4}, {&eps, 4}, {&zero_u, 4}},
            S, 1, 1,
            32, 1, 1
        );

        Buffer pooled = buf_norm_;
        if (cfg_.use_mean_pool) {
            ctx_.dispatch_threads(
                pso_mean_pool_,
                {buf_norm_, buf_pool_},
                {{&S, 4}, {&H, 4}},
                H, 1, 1,
                std::min(H, 256u), 1, 1
            );
            pooled = buf_pool_;
        }

        dispatch_linear(pooled, head_dense_, buf_head_, 1, H, H, 4, dummy_zero_, dummy_zero_);
        ctx_.dispatch_threadgroups(
            pso_ln_,
            {buf_head_, head_norm_, dummy_zero_, buf_head_ln_},
            {{&one_u, 4}, {&H, 4}, {&eps, 4}, {&zero_u, 4}},
            1, 1, 1,
            32, 1, 1
        );
        dispatch_linear(buf_head_ln_, cls_w_, buf_logits_, 1, 2, H, 1, cls_b_, dummy_zero_);

        ctx_.end_pass_and_wait();
    }

    const uint16_t* raw_logits = static_cast<const uint16_t*>(buf_logits_.cpu_ptr);
    out_logits[0] = half_to_float(raw_logits[0]);
    out_logits[1] = half_to_float(raw_logits[1]);
}

void ModernBertEngine::forward_batch(
    const int32_t* flat_ids,
    const int32_t* cu_seqlens,
    uint32_t B,
    float* out_logits
) {
    if (B == 0 || B > max_batch_) {
        throw std::runtime_error("Invalid batch size: " + std::to_string(B));
    }
    if (B == 1) {
        forward(flat_ids, static_cast<uint32_t>(cu_seqlens[1] - cu_seqlens[0]), out_logits);
        return;
    }

    const uint32_t T = static_cast<uint32_t>(cu_seqlens[B]);
    if (T == 0 || T > max_tokens_) {
        throw std::runtime_error("Invalid total_tokens in batch: " + std::to_string(T));
    }

    std::memcpy(buf_ids_.cpu_ptr, flat_ids, static_cast<size_t>(T) * sizeof(int32_t));
    std::memcpy(buf_cu_seq_.cpu_ptr, cu_seqlens, static_cast<size_t>(B + 1) * sizeof(int32_t));

    int32_t* pos_ptr = static_cast<int32_t*>(buf_pos_ids_.cpu_ptr);
    int32_t* tseq_ptr = static_cast<int32_t*>(buf_tile_seq_.cpu_ptr);
    int32_t* tq0_ptr = static_cast<int32_t*>(buf_tile_q0_.cpu_ptr);
    uint32_t num_tiles = 0;
    for (uint32_t b = 0; b < B; ++b) {
        int32_t start = cu_seqlens[b];
        int32_t len = cu_seqlens[b + 1] - start;
        if (len <= 0 || static_cast<uint32_t>(len) > max_seq_) {
            throw std::runtime_error("Invalid sequence length in batch: " + std::to_string(len));
        }
        for (int32_t p = 0; p < len; ++p) pos_ptr[start + p] = p;
        for (int32_t q0 = 0; q0 < len; q0 += 32) {
            tseq_ptr[num_tiles] = static_cast<int32_t>(b);
            tq0_ptr[num_tiles] = q0;
            ++num_tiles;
        }
    }

    const uint32_t H = cfg_.hidden_size;
    const uint32_t I = cfg_.intermediate_size;
    const uint32_t nh = cfg_.num_attention_heads;
    const uint32_t hd = cfg_.head_dim;
    const float eps = cfg_.norm_eps;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const uint32_t zero_u = 0;
    const int32_t Ti = static_cast<int32_t>(T);
    const int32_t nhi = static_cast<int32_t>(nh);

    @autoreleasepool {
        ctx_.begin_pass();

        // 1. Fused Embedding + LN over all T packed tokens (zero PAD tokens!)
        ctx_.dispatch_threadgroups(
            pso_embed_ln_,
            {buf_ids_, emb_w_, emb_norm_, buf_x_},
            {{&T, 4}, {&H, 4}, {&eps, 4}},
            T, 1, 1,
            32, 1, 1
        );

        // 2. 22 ModernBERT layers (ragged varlen)
        for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
            const auto& layer = layers_[i];
            Buffer attn_in = buf_x_;
            if (layer.has_attn_norm) {
                ctx_.dispatch_threadgroups(
                    pso_ln_,
                    {buf_x_, layer.attn_norm, dummy_zero_, buf_norm_},
                    {{&T, 4}, {&H, 4}, {&eps, 4}, {&zero_u, 4}},
                    T, 1, 1,
                    32, 1, 1
                );
                attn_in = buf_norm_;
            }

            Buffer cos_b = cfg_.is_sliding[i] ? buf_cos_local_ : buf_cos_full_;
            Buffer sin_b = cfg_.is_sliding[i] ? buf_sin_local_ : buf_sin_full_;
            dispatch_fused_wqkv_rope_varlen(attn_in, layer.wqkv, cos_b, sin_b, T, nh, H);

            int32_t wini = cfg_.is_sliding[i] ? static_cast<int32_t>(cfg_.sliding_window) : 0;
            ctx_.dispatch_threadgroups(
                pso_attn_fa_varlen_32x64_,
                {buf_q_, buf_k_, buf_v_, buf_attn_, buf_cu_seq_, buf_tile_seq_, buf_tile_q0_},
                {{&Ti, 4}, {&nhi, 4}, {&wini, 4}, {&scale, 4}},
                num_tiles, nh, 1,
                128, 1, 1
            );

            dispatch_linear(buf_attn_, layer.wo, buf_x_, T, H, H, 2, dummy_zero_, buf_x_);

            ctx_.dispatch_threadgroups(
                pso_ln_,
                {buf_x_, layer.mlp_norm, dummy_zero_, buf_norm_},
                {{&T, 4}, {&H, 4}, {&eps, 4}, {&zero_u, 4}},
                T, 1, 1,
                32, 1, 1
            );

            dispatch_fused_geglu(buf_norm_, layer.wi, buf_act_, T, I, H);
            dispatch_linear(buf_act_, layer.w_mlp_o, buf_x_, T, H, I, 2, dummy_zero_, buf_x_);
        }

        // 3. Final Norm -> Varlen Mean Pool [B, H] -> Head -> Classifier [B, 2]
        ctx_.dispatch_threadgroups(
            pso_ln_,
            {buf_x_, final_norm_, dummy_zero_, buf_norm_},
            {{&T, 4}, {&H, 4}, {&eps, 4}, {&zero_u, 4}},
            T, 1, 1,
            32, 1, 1
        );

        ctx_.dispatch_threads(
            pso_mean_pool_varlen_,
            {buf_norm_, buf_cu_seq_, buf_pool_},
            {{&B, 4}, {&H, 4}},
            H, B, 1,
            std::min(H, 64u), 1, 1
        );

        dispatch_linear(buf_pool_, head_dense_, buf_head_, B, H, H, 4, dummy_zero_, dummy_zero_);
        ctx_.dispatch_threadgroups(
            pso_ln_,
            {buf_head_, head_norm_, dummy_zero_, buf_head_ln_},
            {{&B, 4}, {&H, 4}, {&eps, 4}, {&zero_u, 4}},
            B, 1, 1,
            32, 1, 1
        );
        dispatch_linear(buf_head_ln_, cls_w_, buf_logits_, B, 2, H, 1, cls_b_, dummy_zero_);

        ctx_.end_pass_and_wait();
    }

    const uint16_t* raw_logits = static_cast<const uint16_t*>(buf_logits_.cpu_ptr);
    for (uint32_t b = 0; b < B; ++b) {
        out_logits[2 * b + 0] = half_to_float(raw_logits[2 * b + 0]);
        out_logits[2 * b + 1] = half_to_float(raw_logits[2 * b + 1]);
    }
}

}  // namespace infopt
