#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "deberta_engine.h"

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
        throw std::runtime_error("Failed to parse DeBERTa config JSON");
    }
    return (NSDictionary*)obj;
}

}  // namespace

DebertaEngine::DebertaEngine(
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
    ctx_.load_shader_file(shader_dir + "/deberta_attn.metal");
    ctx_.load_shader_file(shader_dir + "/attention_mpp.metal");
    ctx_.load_shader_file(shader_dir + "/varlen_ops.metal");

    pso_embed_ln_         = ctx_.get_pipeline("deberta_embed_ln_simd_fp16");
    pso_ln_               = ctx_.get_pipeline("layernorm_simd_fp16");
    pso_deb_attn_v1_      = ctx_.get_pipeline("deberta_disentangled_attn_d64_fp16");
    pso_deb_pos_scores_   = ctx_.get_pipeline("mpp_deberta_pos_scores");
    pso_deb_fa_2pass_     = ctx_.get_pipeline("mpp_deberta_fa_32x64_2pass");
    pso_deb_fa_varlen_2pass_ = ctx_.get_pipeline("mpp_deberta_fa_varlen_32x64_2pass");
    pso_deb_cls_attn_varlen_ = ctx_.get_pipeline("deberta_cls_attn_varlen_d64_fp16");
    pso_gather_rows_      = ctx_.get_pipeline("gather_rows_fp16");

    pso_mpp_fp16_16x32_   = ctx_.get_pipeline("mpp_gemm_fp16_16x32");
    pso_mpp_fp16_32x64_   = ctx_.get_pipeline("mpp_gemm_fp16_32x64");
    pso_mpp_fp16_64x64_   = ctx_.get_pipeline("mpp_gemm_fp16_64x64");
    pso_mpp_fp16_64x128_  = ctx_.get_pipeline("mpp_gemm_fp16_64x128");
    pso_mpp_int8_16x32_   = ctx_.get_pipeline("mpp_gemm_int8_16x32");
    pso_mpp_int8_32x64_   = ctx_.get_pipeline("mpp_gemm_int8_32x64");
    pso_mpp_int8_64x64_   = ctx_.get_pipeline("mpp_gemm_int8_64x64");
    pso_mpp_int8_64x128_  = ctx_.get_pipeline("mpp_gemm_int8_64x128");

    pso_qkv_split_fp16_16_ = ctx_.get_pipeline("mpp_deberta_wqkv_split_fp16_16");
    pso_qkv_split_fp16_32_ = ctx_.get_pipeline("mpp_deberta_wqkv_split_fp16_32");
    pso_qkv_split_fp16_64_ = ctx_.get_pipeline("mpp_deberta_wqkv_split_fp16_64");
    pso_qkv_split_int8_16_ = ctx_.get_pipeline("mpp_deberta_wqkv_split_int8_16");
    pso_qkv_split_int8_32_ = ctx_.get_pipeline("mpp_deberta_wqkv_split_int8_32");
    pso_qkv_split_int8_64_ = ctx_.get_pipeline("mpp_deberta_wqkv_split_int8_64");

    pso_gemv_fp16_        = ctx_.get_pipeline("gemv_fp16");
    pso_gemv_int8_        = ctx_.get_pipeline("gemv_int8");

    emb_w_     = store_.buf("emb.weight");
    emb_ln_w_  = store_.buf("emb.ln_w");
    emb_ln_b_  = store_.buf("emb.ln_b");
    bucket_1d_ = store_.buf("bucket_1d");
    {
        const auto& be = store_.get("bucket_1d");
        size_t n_elem = be.nbytes / sizeof(int32_t);
        bucket_1d_host_.resize(n_elem);
        std::memcpy(bucket_1d_host_.data(), be.buf.cpu_ptr, be.nbytes);
    }

    layers_.resize(cfg_.num_hidden_layers);
    for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
        std::string p = "l" + std::to_string(i);
        auto& lw = layers_[i];
        lw.is_last = (i == cfg_.num_hidden_layers - 1);
        lw.pos_q = store_.buf(p + ".pos_q");
        lw.pos_k = store_.buf(p + ".pos_k");
        if (!lw.is_last) {
            lw.wqkv = load_linear(p + ".wqkv", cfg_.is_int8);
            lw.bqkv = store_.buf(p + ".bqkv");
        } else {
            lw.wq  = load_linear(p + ".wq", cfg_.is_int8);
            lw.bq  = store_.buf(p + ".bq");
            lw.wkv = load_linear(p + ".wkv", cfg_.is_int8);
            lw.bkv = store_.buf(p + ".bkv");
        }
        lw.wo    = load_linear(p + ".wo", cfg_.is_int8);
        lw.bo    = store_.buf(p + ".bo");
        lw.aln_w = store_.buf(p + ".aln_w");
        lw.aln_b = store_.buf(p + ".aln_b");
        lw.wi    = load_linear(p + ".wi", cfg_.is_int8);
        lw.bi    = store_.buf(p + ".bi");
        lw.wf    = load_linear(p + ".wf", cfg_.is_int8);
        lw.bf    = store_.buf(p + ".bf");
        lw.fln_w = store_.buf(p + ".fln_w");
        lw.fln_b = store_.buf(p + ".fln_b");
    }

    pool_w_ = load_linear("pool.w", false);
    pool_b_ = store_.buf("pool.b");
    cls_w_  = load_linear("cls.w", false);
    cls_b_  = store_.buf("cls.b");

    uint32_t H = cfg_.hidden_size;
    uint32_t I = cfg_.intermediate_size;
    uint32_t nh = cfg_.num_attention_heads;
    dummy_zero_ = ctx_.alloc_buffer(std::max({H, I, 3 * H}) * sizeof(uint16_t));
    std::memset(dummy_zero_.cpu_ptr, 0, dummy_zero_.nbytes);

    const uint32_t max_tiles = max_batch_ + ceil_div(max_tokens_, 32) + 16;
    buf_ids_      = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * sizeof(int32_t));
    buf_x_        = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_y_        = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_q_        = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_k_        = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_v_        = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_c2p_      = ctx_.alloc_buffer(static_cast<size_t>(nh) * max_tokens_ * 512 * sizeof(uint16_t));
    buf_p2c_      = ctx_.alloc_buffer(static_cast<size_t>(nh) * max_tokens_ * 512 * sizeof(uint16_t));
    buf_attn_     = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_ffn_      = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * I * sizeof(uint16_t));
    buf_pool_     = ctx_.alloc_buffer(static_cast<size_t>(max_batch_) * H * sizeof(uint16_t));
    buf_logits_   = ctx_.alloc_buffer(static_cast<size_t>(max_batch_) * 4 * sizeof(uint16_t));
    buf_cls_      = ctx_.alloc_buffer(static_cast<size_t>(max_batch_) * H * sizeof(uint16_t));
    buf_cu_seq_   = ctx_.alloc_buffer(static_cast<size_t>(max_batch_ + 1) * sizeof(int32_t));
    buf_tile_seq_ = ctx_.alloc_buffer(static_cast<size_t>(max_tiles) * sizeof(int32_t));
    buf_tile_q0_  = ctx_.alloc_buffer(static_cast<size_t>(max_tiles) * sizeof(int32_t));
}

DebertaEngine::~DebertaEngine() {
    ctx_.free_buffer(dummy_zero_);
    ctx_.free_buffer(buf_ids_);
    ctx_.free_buffer(buf_x_);
    ctx_.free_buffer(buf_y_);
    ctx_.free_buffer(buf_q_);
    ctx_.free_buffer(buf_k_);
    ctx_.free_buffer(buf_v_);
    ctx_.free_buffer(buf_c2p_);
    ctx_.free_buffer(buf_p2c_);
    ctx_.free_buffer(buf_attn_);
    ctx_.free_buffer(buf_ffn_);
    ctx_.free_buffer(buf_pool_);
    ctx_.free_buffer(buf_logits_);
    ctx_.free_buffer(buf_cls_);
    ctx_.free_buffer(buf_cu_seq_);
    ctx_.free_buffer(buf_tile_seq_);
    ctx_.free_buffer(buf_tile_q0_);
}

void DebertaEngine::parse_config(const std::string& json_str) {
    @autoreleasepool {
        NSDictionary* d = parse_json_dict(json_str);
        cfg_.hidden_size         = [d[@"hidden_size"] unsignedIntValue];
        cfg_.intermediate_size   = [d[@"intermediate_size"] unsignedIntValue];
        cfg_.num_hidden_layers   = [d[@"num_hidden_layers"] unsignedIntValue];
        cfg_.num_attention_heads = [d[@"num_attention_heads"] unsignedIntValue];
        cfg_.head_dim            = [d[@"head_dim"] unsignedIntValue];
        cfg_.max_pos             = [d[@"max_pos"] unsignedIntValue];
        cfg_.position_buckets    = [d[@"position_buckets"] unsignedIntValue];
        cfg_.norm_eps            = [d[@"norm_eps"] floatValue];
        NSString* q = d[@"quant"];
        cfg_.is_int8 = [q isEqualToString:@"int8"];
    }
}

DebertaEngine::LinearWeight DebertaEngine::load_linear(const std::string& prefix, bool allow_int8) {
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

void DebertaEngine::dispatch_linear(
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

void DebertaEngine::dispatch_fused_qkv(
    Buffer A, const LinearWeight& W, Buffer bias,
    Buffer o0, Buffer o1, Buffer o2,
    uint32_t S, uint32_t nh, uint32_t H, uint32_t num_parts
) {
    int32_t Si = static_cast<int32_t>(S);
    int32_t nhi = static_cast<int32_t>(nh);
    int32_t Hi = static_cast<int32_t>(H);
    int32_t npi = static_cast<int32_t>(num_parts);
    if (W.is_int8) {
        if (S <= 32) {
            ctx_.dispatch_threadgroups(pso_qkv_split_int8_16_, {A, W.w, W.scale, bias, o0, o1, o2},
                {{&Si, 4}, {&nhi, 4}, {&Hi, 4}, {&npi, 4}}, num_parts * nh, ceil_div(S, 16), 1, 64, 1, 1);
        } else if (S <= 96) {
            ctx_.dispatch_threadgroups(pso_qkv_split_int8_32_, {A, W.w, W.scale, bias, o0, o1, o2},
                {{&Si, 4}, {&nhi, 4}, {&Hi, 4}, {&npi, 4}}, num_parts * nh, ceil_div(S, 32), 1, 128, 1, 1);
        } else {
            ctx_.dispatch_threadgroups(pso_qkv_split_int8_64_, {A, W.w, W.scale, bias, o0, o1, o2},
                {{&Si, 4}, {&nhi, 4}, {&Hi, 4}, {&npi, 4}}, num_parts * nh, ceil_div(S, 64), 1, 128, 1, 1);
        }
    } else {
        if (S <= 32) {
            ctx_.dispatch_threadgroups(pso_qkv_split_fp16_16_, {A, W.w, bias, o0, o1, o2},
                {{&Si, 4}, {&nhi, 4}, {&Hi, 4}, {&npi, 4}}, num_parts * nh, ceil_div(S, 16), 1, 64, 1, 1);
        } else if (S <= 96) {
            ctx_.dispatch_threadgroups(pso_qkv_split_fp16_32_, {A, W.w, bias, o0, o1, o2},
                {{&Si, 4}, {&nhi, 4}, {&Hi, 4}, {&npi, 4}}, num_parts * nh, ceil_div(S, 32), 1, 128, 1, 1);
        } else {
            ctx_.dispatch_threadgroups(pso_qkv_split_fp16_64_, {A, W.w, bias, o0, o1, o2},
                {{&Si, 4}, {&nhi, 4}, {&Hi, 4}, {&npi, 4}}, num_parts * nh, ceil_div(S, 64), 1, 128, 1, 1);
        }
    }
}

void DebertaEngine::forward(const int32_t* input_ids, uint32_t S, float out_logits[2]) {
    if (S == 0 || S > max_seq_) {
        throw std::runtime_error("Invalid seq_len: " + std::to_string(S));
    }
    std::memcpy(buf_ids_.cpu_ptr, input_ids, S * sizeof(int32_t));

    const uint32_t H = cfg_.hidden_size;
    const uint32_t I = cfg_.intermediate_size;
    const uint32_t nh = cfg_.num_attention_heads;
    const uint32_t hd = cfg_.head_dim;
    const float eps = cfg_.norm_eps;
    const uint32_t bucket_offset = cfg_.max_pos - 1;
    const float scale = 1.0f / std::sqrt(3.0f * static_cast<float>(hd));
    const uint32_t one_u = 1;
    const int32_t Si = static_cast<int32_t>(S);
    const int32_t nhi = static_cast<int32_t>(nh);
    const int32_t boff_i = static_cast<int32_t>(bucket_offset);

    // Exact active bucket range for sequence length S
    const int32_t b_lo = bucket_1d_host_[static_cast<size_t>(boff_i - (Si - 1))];
    const int32_t b_hi = bucket_1d_host_[static_cast<size_t>(boff_i + (Si - 1))];
    const int32_t B_span = b_hi - b_lo + 1;

    @autoreleasepool {
        ctx_.begin_pass();

        // 1. Fused Embedding + Single-Simdgroup half4 LayerNorm
        ctx_.dispatch_threadgroups(
            pso_embed_ln_,
            {buf_ids_, emb_w_, emb_ln_w_, emb_ln_b_, buf_x_},
            {{&S, 4}, {&H, 4}, {&eps, 4}},
            S, 1, 1,
            32, 1, 1
        );

        // 2. 12 DeBERTa-v3 layers inside ONE single Metal command buffer!
        for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
            const auto& lw = layers_[i];
            const uint32_t S_q = lw.is_last ? 1u : S;

            if (!lw.is_last) {
                // FUSED Wqkv + Bias + Head-Major Q/K/V Scatter (zero buf_qkv!)
                dispatch_fused_qkv(buf_x_, lw.wqkv, lw.bqkv, buf_q_, buf_k_, buf_v_, S, nh, H, 3);
            } else {
                // Lossless [CLS]-only final layer: M=1 GEMV for Q[0], fused Wkv scatter for K, V!
                dispatch_linear(buf_x_, lw.wq, buf_q_, 1, H, H, 1, lw.bq, dummy_zero_);
                dispatch_fused_qkv(buf_x_, lw.wkv, lw.bkv, buf_k_, buf_v_, dummy_zero_, S, nh, H, 2);
            }

            // Disentangled Relative Attention:
            //   - S_q == 1 ([CLS]-only) or S <= 32 -> register-resident simd_sum
            //   - S > 32 -> 2-Pass Active-Bucket Neural Accelerator FlashAttention (BK=64)!
            if (S_q == 1 || S <= 32) {
                ctx_.dispatch_threadgroups(
                    pso_deb_attn_v1_,
                    {buf_q_, buf_k_, buf_v_, lw.pos_k, lw.pos_q, bucket_1d_, buf_attn_},
                    {{&S_q, 4}, {&S, 4}, {&nh, 4}, {&bucket_offset, 4}, {&scale, 4}},
                    ceil_div(S_q, 4), nh, 1,
                    128, 1, 1
                );
            } else {
                ctx_.dispatch_threadgroups(
                    pso_deb_pos_scores_,
                    {buf_q_, buf_k_, lw.pos_k, lw.pos_q, buf_c2p_, buf_p2c_},
                    {{&Si, 4}, {&nhi, 4}, {&b_lo, 4}, {&B_span, 4}},
                    ceil_div(static_cast<uint32_t>(B_span), 64), ceil_div(S, 64), 2 * nh,
                    128, 1, 1
                );
                ctx_.dispatch_threadgroups(
                    pso_deb_fa_2pass_,
                    {buf_q_, buf_k_, buf_v_, buf_c2p_, buf_p2c_, bucket_1d_, buf_attn_},
                    {{&Si, 4}, {&nhi, 4}, {&boff_i, 4}, {&b_lo, 4}, {&B_span, 4}, {&scale, 4}},
                    ceil_div(S, 32), nh, 1,
                    128, 1, 1
                );
            }

            // Wo + bias + residual -> buf_y_, Post-LN -> buf_x_
            dispatch_linear(buf_attn_, lw.wo, buf_y_, S_q, H, H, 3, lw.bo, buf_x_);
            ctx_.dispatch_threadgroups(
                pso_ln_,
                {buf_y_, lw.aln_w, lw.aln_b, buf_x_},
                {{&S_q, 4}, {&H, 4}, {&eps, 4}, {&one_u, 4}},
                S_q, 1, 1,
                32, 1, 1
            );

            // FFN up + bias + GELU -> buf_ffn_
            dispatch_linear(buf_x_, lw.wi, buf_ffn_, S_q, I, H, 4, lw.bi, dummy_zero_);
            // FFN down + bias + residual -> buf_y_, Post-LN -> buf_x_
            dispatch_linear(buf_ffn_, lw.wf, buf_y_, S_q, H, I, 3, lw.bf, buf_x_);
            ctx_.dispatch_threadgroups(
                pso_ln_,
                {buf_y_, lw.fln_w, lw.fln_b, buf_x_},
                {{&S_q, 4}, {&H, 4}, {&eps, 4}, {&one_u, 4}},
                S_q, 1, 1,
                32, 1, 1
            );
        }

        // 3. ContextPooler (token 0 -> dense + GELU) -> Classifier
        dispatch_linear(buf_x_, pool_w_, buf_pool_, 1, H, H, 4, pool_b_, dummy_zero_);
        dispatch_linear(buf_pool_, cls_w_, buf_logits_, 1, 2, H, 1, cls_b_, dummy_zero_);

        ctx_.end_pass_and_wait();
    }

    const uint16_t* raw = static_cast<const uint16_t*>(buf_logits_.cpu_ptr);
    out_logits[0] = half_to_float(raw[0]);
    out_logits[1] = half_to_float(raw[1]);
}

void DebertaEngine::forward_batch(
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

    int32_t* tseq_ptr = static_cast<int32_t*>(buf_tile_seq_.cpu_ptr);
    int32_t* tq0_ptr = static_cast<int32_t*>(buf_tile_q0_.cpu_ptr);
    uint32_t num_tiles = 0;
    int32_t max_S = 1;
    for (uint32_t b = 0; b < B; ++b) {
        int32_t len = cu_seqlens[b + 1] - cu_seqlens[b];
        if (len <= 0 || static_cast<uint32_t>(len) > max_seq_) {
            throw std::runtime_error("Invalid sequence length in batch: " + std::to_string(len));
        }
        if (len > max_S) max_S = len;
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
    const uint32_t bucket_offset = cfg_.max_pos - 1;
    const float scale = 1.0f / std::sqrt(3.0f * static_cast<float>(hd));
    const uint32_t one_u = 1;
    const int32_t Bi = static_cast<int32_t>(B);
    const int32_t Ti = static_cast<int32_t>(T);
    const int32_t nhi = static_cast<int32_t>(nh);
    const int32_t boff_i = static_cast<int32_t>(bucket_offset);

    const int32_t b_lo = bucket_1d_host_[static_cast<size_t>(boff_i - (max_S - 1))];
    const int32_t b_hi = bucket_1d_host_[static_cast<size_t>(boff_i + (max_S - 1))];
    const int32_t B_span = b_hi - b_lo + 1;

    @autoreleasepool {
        ctx_.begin_pass();

        // 1. Fused Embedding + LayerNorm over T packed tokens
        ctx_.dispatch_threadgroups(
            pso_embed_ln_,
            {buf_ids_, emb_w_, emb_ln_w_, emb_ln_b_, buf_x_},
            {{&T, 4}, {&H, 4}, {&eps, 4}},
            T, 1, 1,
            32, 1, 1
        );

        // 2. Layers 0..10 (full ragged tokens) + Layer 11 (lossless [CLS]-only across B sequences!)
        for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
            const auto& lw = layers_[i];
            if (!lw.is_last) {
                dispatch_fused_qkv(buf_x_, lw.wqkv, lw.bqkv, buf_q_, buf_k_, buf_v_, T, nh, H, 3);

                ctx_.dispatch_threadgroups(
                    pso_deb_pos_scores_,
                    {buf_q_, buf_k_, lw.pos_k, lw.pos_q, buf_c2p_, buf_p2c_},
                    {{&Ti, 4}, {&nhi, 4}, {&b_lo, 4}, {&B_span, 4}},
                    ceil_div(static_cast<uint32_t>(B_span), 64), ceil_div(T, 64), 2 * nh,
                    128, 1, 1
                );
                ctx_.dispatch_threadgroups(
                    pso_deb_fa_varlen_2pass_,
                    {buf_q_, buf_k_, buf_v_, buf_c2p_, buf_p2c_, bucket_1d_, buf_attn_,
                     buf_cu_seq_, buf_tile_seq_, buf_tile_q0_},
                    {{&Ti, 4}, {&nhi, 4}, {&boff_i, 4}, {&b_lo, 4}, {&B_span, 4}, {&scale, 4}},
                    num_tiles, nh, 1,
                    128, 1, 1
                );

                dispatch_linear(buf_attn_, lw.wo, buf_y_, T, H, H, 3, lw.bo, buf_x_);
                ctx_.dispatch_threadgroups(
                    pso_ln_,
                    {buf_y_, lw.aln_w, lw.aln_b, buf_x_},
                    {{&T, 4}, {&H, 4}, {&eps, 4}, {&one_u, 4}},
                    T, 1, 1,
                    32, 1, 1
                );

                dispatch_linear(buf_x_, lw.wi, buf_ffn_, T, I, H, 4, lw.bi, dummy_zero_);
                dispatch_linear(buf_ffn_, lw.wf, buf_y_, T, H, I, 3, lw.bf, buf_x_);
                ctx_.dispatch_threadgroups(
                    pso_ln_,
                    {buf_y_, lw.fln_w, lw.fln_b, buf_x_},
                    {{&T, 4}, {&H, 4}, {&eps, 4}, {&one_u, 4}},
                    T, 1, 1,
                    32, 1, 1
                );
            } else {
                // Layer 11: gather B [CLS] rows -> run Wq, attention, Wo, FFN on B tokens instead of T!
                ctx_.dispatch_threads(
                    pso_gather_rows_,
                    {buf_x_, buf_cu_seq_, buf_cls_},
                    {{&B, 4}, {&H, 4}},
                    H, B, 1,
                    std::min(H, 64u), 1, 1
                );
                dispatch_linear(buf_cls_, lw.wq, buf_q_, B, H, H, 1, lw.bq, dummy_zero_);
                dispatch_fused_qkv(buf_x_, lw.wkv, lw.bkv, buf_k_, buf_v_, dummy_zero_, T, nh, H, 2);

                ctx_.dispatch_threadgroups(
                    pso_deb_cls_attn_varlen_,
                    {buf_q_, buf_k_, buf_v_, lw.pos_k, lw.pos_q, bucket_1d_, buf_cu_seq_, buf_attn_},
                    {{&Bi, 4}, {&Ti, 4}, {&nhi, 4}, {&boff_i, 4}, {&scale, 4}},
                    B, nh, 1,
                    32, 1, 1
                );

                dispatch_linear(buf_attn_, lw.wo, buf_y_, B, H, H, 3, lw.bo, buf_cls_);
                ctx_.dispatch_threadgroups(
                    pso_ln_,
                    {buf_y_, lw.aln_w, lw.aln_b, buf_cls_},
                    {{&B, 4}, {&H, 4}, {&eps, 4}, {&one_u, 4}},
                    B, 1, 1,
                    32, 1, 1
                );

                dispatch_linear(buf_cls_, lw.wi, buf_ffn_, B, I, H, 4, lw.bi, dummy_zero_);
                dispatch_linear(buf_ffn_, lw.wf, buf_y_, B, H, I, 3, lw.bf, buf_cls_);
                ctx_.dispatch_threadgroups(
                    pso_ln_,
                    {buf_y_, lw.fln_w, lw.fln_b, buf_cls_},
                    {{&B, 4}, {&H, 4}, {&eps, 4}, {&one_u, 4}},
                    B, 1, 1,
                    32, 1, 1
                );
            }
        }

        // 3. ContextPooler [B, H] -> Classifier [B, 2]
        dispatch_linear(buf_cls_, pool_w_, buf_pool_, B, H, H, 4, pool_b_, dummy_zero_);
        dispatch_linear(buf_pool_, cls_w_, buf_logits_, B, 2, H, 1, cls_b_, dummy_zero_);

        ctx_.end_pass_and_wait();
    }

    const uint16_t* raw = static_cast<const uint16_t*>(buf_logits_.cpu_ptr);
    for (uint32_t b = 0; b < B; ++b) {
        out_logits[2 * b + 0] = half_to_float(raw[2 * b + 0]);
        out_logits[2 * b + 1] = half_to_float(raw[2 * b + 1]);
    }
}

}  // namespace infopt
