#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "xlmr_engine.h"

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
        throw std::runtime_error("Failed to parse XLM-R config JSON");
    }
    return (NSDictionary*)obj;
}

}  // namespace

XlmrEngine::XlmrEngine(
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
    ctx_.load_shader_file(shader_dir + "/xlmr_ops.metal");

    pso_embed_ln_             = ctx_.get_pipeline("xlmr_embed_ln_simd_fp16");
    pso_ln_                   = ctx_.get_pipeline("layernorm_simd_fp16");
    pso_attn_v1_              = ctx_.get_pipeline("modernbert_flash_attn_d64_fp16");
    pso_attn_fa_32x64_        = ctx_.get_pipeline("mpp_modernbert_fa_32x64");
    pso_attn_fa_varlen_32x64_ = ctx_.get_pipeline("mpp_modernbert_fa_varlen_32x64");
    pso_cls_attn_varlen_      = ctx_.get_pipeline("xlmr_cls_attn_varlen_d64_fp16");
    pso_gather_rows_          = ctx_.get_pipeline("gather_rows_fp16");
    pso_tanh_                 = ctx_.get_pipeline("tanh_inplace_fp16");

    pso_mpp_fp16_16x32_       = ctx_.get_pipeline("mpp_gemm_fp16_16x32");
    pso_mpp_fp16_32x64_       = ctx_.get_pipeline("mpp_gemm_fp16_32x64");
    pso_mpp_fp16_64x64_       = ctx_.get_pipeline("mpp_gemm_fp16_64x64");
    pso_mpp_fp16_64x128_      = ctx_.get_pipeline("mpp_gemm_fp16_64x128");
    pso_mpp_int8_16x32_       = ctx_.get_pipeline("mpp_gemm_int8_16x32");
    pso_mpp_int8_32x64_       = ctx_.get_pipeline("mpp_gemm_int8_32x64");
    pso_mpp_int8_64x64_       = ctx_.get_pipeline("mpp_gemm_int8_64x64");

    pso_qkv_split_fp16_16_    = ctx_.get_pipeline("mpp_deberta_wqkv_split_fp16_16");
    pso_qkv_split_fp16_32_    = ctx_.get_pipeline("mpp_deberta_wqkv_split_fp16_32");
    pso_qkv_split_fp16_64_    = ctx_.get_pipeline("mpp_deberta_wqkv_split_fp16_64");
    pso_qkv_split_int8_16_    = ctx_.get_pipeline("mpp_deberta_wqkv_split_int8_16");
    pso_qkv_split_int8_32_    = ctx_.get_pipeline("mpp_deberta_wqkv_split_int8_32");
    pso_qkv_split_int8_64_    = ctx_.get_pipeline("mpp_deberta_wqkv_split_int8_64");

    pso_gemv_fp16_            = ctx_.get_pipeline("gemv_fp16");
    pso_gemv_int8_            = ctx_.get_pipeline("gemv_int8");

    emb_w_     = store_.buf("emb.weight");
    pos_baked_ = store_.buf("emb.pos_baked");
    emb_ln_w_  = store_.buf("emb.ln_w");
    emb_ln_b_  = store_.buf("emb.ln_b");

    layers_.resize(cfg_.num_hidden_layers);
    for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
        std::string p = "l" + std::to_string(i);
        auto& lw = layers_[i];
        lw.is_last = (i == cfg_.num_hidden_layers - 1);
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

    head_dense_   = load_linear("head.dense", false);
    head_dense_b_ = store_.buf("head.dense_b");
    head_out_     = load_linear("head.out", false);
    head_out_b_   = store_.buf("head.out_b");

    uint32_t H = cfg_.hidden_size;
    uint32_t I = cfg_.intermediate_size;
    dummy_zero_ = ctx_.alloc_buffer(std::max({H, I, 3 * H}) * sizeof(uint16_t));
    std::memset(dummy_zero_.cpu_ptr, 0, dummy_zero_.nbytes);

    const uint32_t max_tiles = max_batch_ + ceil_div(max_tokens_, 32) + 16;
    buf_ids_      = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * sizeof(int32_t));
    buf_pos_ids_  = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * sizeof(int32_t));
    buf_x_        = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_y_        = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_q_        = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_k_        = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_v_        = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_attn_     = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * H * sizeof(uint16_t));
    buf_ffn_      = ctx_.alloc_buffer(static_cast<size_t>(max_tokens_) * I * sizeof(uint16_t));
    buf_cls_      = ctx_.alloc_buffer(static_cast<size_t>(max_batch_) * H * sizeof(uint16_t));
    buf_head_     = ctx_.alloc_buffer(static_cast<size_t>(max_batch_) * H * sizeof(uint16_t));
    buf_logits_   = ctx_.alloc_buffer(static_cast<size_t>(max_batch_) * 4 * sizeof(uint16_t));
    buf_cu_seq_   = ctx_.alloc_buffer(static_cast<size_t>(max_batch_ + 1) * sizeof(int32_t));
    buf_tile_seq_ = ctx_.alloc_buffer(static_cast<size_t>(max_tiles) * sizeof(int32_t));
    buf_tile_q0_  = ctx_.alloc_buffer(static_cast<size_t>(max_tiles) * sizeof(int32_t));
}

XlmrEngine::~XlmrEngine() {
    ctx_.free_buffer(dummy_zero_);
    ctx_.free_buffer(buf_ids_);
    ctx_.free_buffer(buf_pos_ids_);
    ctx_.free_buffer(buf_x_);
    ctx_.free_buffer(buf_y_);
    ctx_.free_buffer(buf_q_);
    ctx_.free_buffer(buf_k_);
    ctx_.free_buffer(buf_v_);
    ctx_.free_buffer(buf_attn_);
    ctx_.free_buffer(buf_ffn_);
    ctx_.free_buffer(buf_cls_);
    ctx_.free_buffer(buf_head_);
    ctx_.free_buffer(buf_logits_);
    ctx_.free_buffer(buf_cu_seq_);
    ctx_.free_buffer(buf_tile_seq_);
    ctx_.free_buffer(buf_tile_q0_);
}

void XlmrEngine::parse_config(const std::string& json_str) {
    @autoreleasepool {
        NSDictionary* d = parse_json_dict(json_str);
        cfg_.hidden_size         = [d[@"hidden_size"] unsignedIntValue];
        cfg_.intermediate_size   = [d[@"intermediate_size"] unsignedIntValue];
        cfg_.num_hidden_layers   = [d[@"num_hidden_layers"] unsignedIntValue];
        cfg_.num_attention_heads = [d[@"num_attention_heads"] unsignedIntValue];
        cfg_.head_dim            = [d[@"head_dim"] unsignedIntValue];
        cfg_.norm_eps            = [d[@"norm_eps"] floatValue];
        NSString* q = d[@"quant"];
        cfg_.is_int8 = [q isEqualToString:@"int8"];
    }
}

XlmrEngine::LinearWeight XlmrEngine::load_linear(const std::string& prefix, bool allow_int8) {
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

void XlmrEngine::dispatch_linear(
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

void XlmrEngine::dispatch_fused_qkv(
    Buffer A, const LinearWeight& W, Buffer bias,
    Buffer o0, Buffer o1, Buffer o2,
    uint32_t T, uint32_t nh, uint32_t H, uint32_t num_parts
) {
    int32_t Ti = static_cast<int32_t>(T);
    int32_t nhi = static_cast<int32_t>(nh);
    int32_t Hi = static_cast<int32_t>(H);
    int32_t npi = static_cast<int32_t>(num_parts);
    if (W.is_int8) {
        if (T <= 32) {
            ctx_.dispatch_threadgroups(pso_qkv_split_int8_16_, {A, W.w, W.scale, bias, o0, o1, o2},
                {{&Ti, 4}, {&nhi, 4}, {&Hi, 4}, {&npi, 4}}, num_parts * nh, ceil_div(T, 16), 1, 64, 1, 1);
        } else if (T <= 96) {
            ctx_.dispatch_threadgroups(pso_qkv_split_int8_32_, {A, W.w, W.scale, bias, o0, o1, o2},
                {{&Ti, 4}, {&nhi, 4}, {&Hi, 4}, {&npi, 4}}, num_parts * nh, ceil_div(T, 32), 1, 128, 1, 1);
        } else {
            ctx_.dispatch_threadgroups(pso_qkv_split_int8_64_, {A, W.w, W.scale, bias, o0, o1, o2},
                {{&Ti, 4}, {&nhi, 4}, {&Hi, 4}, {&npi, 4}}, num_parts * nh, ceil_div(T, 64), 1, 128, 1, 1);
        }
    } else {
        if (T <= 32) {
            ctx_.dispatch_threadgroups(pso_qkv_split_fp16_16_, {A, W.w, bias, o0, o1, o2},
                {{&Ti, 4}, {&nhi, 4}, {&Hi, 4}, {&npi, 4}}, num_parts * nh, ceil_div(T, 16), 1, 64, 1, 1);
        } else if (T <= 96) {
            ctx_.dispatch_threadgroups(pso_qkv_split_fp16_32_, {A, W.w, bias, o0, o1, o2},
                {{&Ti, 4}, {&nhi, 4}, {&Hi, 4}, {&npi, 4}}, num_parts * nh, ceil_div(T, 32), 1, 128, 1, 1);
        } else {
            ctx_.dispatch_threadgroups(pso_qkv_split_fp16_64_, {A, W.w, bias, o0, o1, o2},
                {{&Ti, 4}, {&nhi, 4}, {&Hi, 4}, {&npi, 4}}, num_parts * nh, ceil_div(T, 64), 1, 128, 1, 1);
        }
    }
}

void XlmrEngine::forward(const int32_t* input_ids, uint32_t S, float out_logits[2]) {
    int32_t cu[2] = {0, static_cast<int32_t>(S)};
    forward_batch(input_ids, cu, 1, out_logits);
}

void XlmrEngine::forward_batch(
    const int32_t* flat_ids,
    const int32_t* cu_seqlens,
    uint32_t B,
    float* out_logits
) {
    if (B == 0 || B > max_batch_) {
        throw std::runtime_error("XlmrEngine invalid batch size: " + std::to_string(B));
    }
    const uint32_t T = static_cast<uint32_t>(cu_seqlens[B]);
    if (T == 0 || T > max_tokens_) {
        throw std::runtime_error("XlmrEngine invalid total_tokens: " + std::to_string(T));
    }

    std::memcpy(buf_ids_.cpu_ptr, flat_ids, static_cast<size_t>(T) * sizeof(int32_t));
    std::memcpy(buf_cu_seq_.cpu_ptr, cu_seqlens, static_cast<size_t>(B + 1) * sizeof(int32_t));

    int32_t* pos_ptr  = static_cast<int32_t*>(buf_pos_ids_.cpu_ptr);
    int32_t* tseq_ptr = static_cast<int32_t*>(buf_tile_seq_.cpu_ptr);
    int32_t* tq0_ptr  = static_cast<int32_t*>(buf_tile_q0_.cpu_ptr);
    uint32_t num_tiles = 0;
    for (uint32_t b = 0; b < B; ++b) {
        int32_t start = cu_seqlens[b];
        int32_t len = cu_seqlens[b + 1] - start;
        if (len <= 0 || static_cast<uint32_t>(len) > max_seq_) {
            throw std::runtime_error("XlmrEngine invalid seq len: " + std::to_string(len));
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
    const uint32_t one_u = 1;
    const int32_t Bi = static_cast<int32_t>(B);
    const int32_t Ti = static_cast<int32_t>(T);
    const int32_t nhi = static_cast<int32_t>(nh);
    const int32_t zero_i = 0;

    @autoreleasepool {
        ctx_.begin_pass();

        // 1. Fused Word + Baked Pos Embedding + 1-simdgroup LayerNorm
        ctx_.dispatch_threadgroups(
            pso_embed_ln_,
            {buf_ids_, buf_pos_ids_, emb_w_, pos_baked_, emb_ln_w_, emb_ln_b_, buf_x_},
            {{&T, 4}, {&H, 4}, {&eps, 4}},
            T, 1, 1, 32, 1, 1
        );

        // 2. Layers 0..22 (full ragged tokens) + Layer 23 (lossless [CLS]-only across B sequences!)
        for (uint32_t i = 0; i < cfg_.num_hidden_layers; ++i) {
            const auto& lw = layers_[i];
            if (!lw.is_last) {
                dispatch_fused_qkv(buf_x_, lw.wqkv, lw.bqkv, buf_q_, buf_k_, buf_v_, T, nh, H, 3);

                if (B == 1 && T <= 32) {
                    uint32_t win_u = 0;
                    ctx_.dispatch_threadgroups(
                        pso_attn_v1_,
                        {buf_q_, buf_k_, buf_v_, buf_attn_},
                        {{&T, 4}, {&T, 4}, {&nh, 4}, {&win_u, 4}, {&scale, 4}},
                        ceil_div(T, 4), nh, 1, 128, 1, 1
                    );
                } else if (B == 1) {
                    ctx_.dispatch_threadgroups(
                        pso_attn_fa_32x64_,
                        {buf_q_, buf_k_, buf_v_, buf_attn_},
                        {{&Ti, 4}, {&nhi, 4}, {&zero_i, 4}, {&scale, 4}},
                        ceil_div(T, 32), nh, 1, 128, 1, 1
                    );
                } else {
                    ctx_.dispatch_threadgroups(
                        pso_attn_fa_varlen_32x64_,
                        {buf_q_, buf_k_, buf_v_, buf_attn_, buf_cu_seq_, buf_tile_seq_, buf_tile_q0_},
                        {{&Ti, 4}, {&nhi, 4}, {&zero_i, 4}, {&scale, 4}},
                        num_tiles, nh, 1, 128, 1, 1
                    );
                }

                dispatch_linear(buf_attn_, lw.wo, buf_y_, T, H, H, 3, lw.bo, buf_x_);
                ctx_.dispatch_threadgroups(
                    pso_ln_, {buf_y_, lw.aln_w, lw.aln_b, buf_x_},
                    {{&T, 4}, {&H, 4}, {&eps, 4}, {&one_u, 4}}, T, 1, 1, 32, 1, 1
                );

                dispatch_linear(buf_x_, lw.wi, buf_ffn_, T, I, H, 4, lw.bi, dummy_zero_);
                dispatch_linear(buf_ffn_, lw.wf, buf_y_, T, H, I, 3, lw.bf, buf_x_);
                ctx_.dispatch_threadgroups(
                    pso_ln_, {buf_y_, lw.fln_w, lw.fln_b, buf_x_},
                    {{&T, 4}, {&H, 4}, {&eps, 4}, {&one_u, 4}}, T, 1, 1, 32, 1, 1
                );
            } else {
                // Layer 23: lossless [CLS]-only! Skips ~98% of the giant 1024->4096->1024 FFN!
                ctx_.dispatch_threads(
                    pso_gather_rows_, {buf_x_, buf_cu_seq_, buf_cls_},
                    {{&B, 4}, {&H, 4}}, H, B, 1, std::min(H, 64u), 1, 1
                );
                dispatch_linear(buf_cls_, lw.wq, buf_q_, B, H, H, 1, lw.bq, dummy_zero_);
                dispatch_fused_qkv(buf_x_, lw.wkv, lw.bkv, buf_k_, buf_v_, dummy_zero_, T, nh, H, 2);

                ctx_.dispatch_threadgroups(
                    pso_cls_attn_varlen_,
                    {buf_q_, buf_k_, buf_v_, buf_cu_seq_, buf_attn_},
                    {{&Bi, 4}, {&Ti, 4}, {&nhi, 4}, {&scale, 4}},
                    B, nh, 1, 32, 1, 1
                );

                dispatch_linear(buf_attn_, lw.wo, buf_y_, B, H, H, 3, lw.bo, buf_cls_);
                ctx_.dispatch_threadgroups(
                    pso_ln_, {buf_y_, lw.aln_w, lw.aln_b, buf_cls_},
                    {{&B, 4}, {&H, 4}, {&eps, 4}, {&one_u, 4}}, B, 1, 1, 32, 1, 1
                );

                dispatch_linear(buf_cls_, lw.wi, buf_ffn_, B, I, H, 4, lw.bi, dummy_zero_);
                dispatch_linear(buf_ffn_, lw.wf, buf_y_, B, H, I, 3, lw.bf, buf_cls_);
                ctx_.dispatch_threadgroups(
                    pso_ln_, {buf_y_, lw.fln_w, lw.fln_b, buf_cls_},
                    {{&B, 4}, {&H, 4}, {&eps, 4}, {&one_u, 4}}, B, 1, 1, 32, 1, 1
                );
            }
        }

        // 3. XLMRobertaClassificationHead: dense + tanh -> out_proj [B, 2] (row 0 = relevance score)
        dispatch_linear(buf_cls_, head_dense_, buf_head_, B, H, H, 1, head_dense_b_, dummy_zero_);
        uint32_t bh = B * H;
        ctx_.dispatch_threads(pso_tanh_, {buf_head_}, {{&bh, 4}}, bh, 1, 1, std::min(bh, 256u), 1, 1);
        dispatch_linear(buf_head_, head_out_, buf_logits_, B, 2, H, 1, head_out_b_, dummy_zero_);

        ctx_.end_pass_and_wait();
    }

    const uint16_t* raw = static_cast<const uint16_t*>(buf_logits_.cpu_ptr);
    for (uint32_t b = 0; b < B; ++b) {
        out_logits[2 * b + 0] = half_to_float(raw[2 * b + 0]);
        out_logits[2 * b + 1] = half_to_float(raw[2 * b + 1]);
    }
}

}  // namespace infopt
