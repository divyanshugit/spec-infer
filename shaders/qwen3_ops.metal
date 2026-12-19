#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Qwen3-Reranker-0.6B Metal 4 Kernels (Apple M5 Pro)
//   - H=1024, I=3072, L=28, nh=16, nkv=8 (2:1 GQA), hd=128, QK-RMSNorm, SwiGLU
//   - Task-specific wins:
//     1) 2-row lm_head pruning (151,669 -> 2: "no", "yes")
//     2) Last-token-only Layer 27 (~98% FLOPs skipped losslessly)
//     3) Shared query-prefix KV cache across all B candidate passages!
//     4) Zero-padding ragged (varlen) causal GQA FlashAttention (hd=128)
// ============================================================================

inline float qwen_silu(float x) {
    return x / (1.0f + exp(-x));
}

// 1. Embedding Lookup [T] -> [T, H] (FP16, vectorized half4)
kernel void qwen3_embed_fp16(
    device const int32_t* input_ids [[buffer(0)]],
    device const half* emb_weight   [[buffer(1)]],
    device half* out                [[buffer(2)]],
    constant uint& T                [[buffer(3)]],
    constant uint& H                [[buffer(4)]],
    uint2 gid                       [[thread_position_in_grid]]
) {
    uint i4 = gid.x;
    uint row = gid.y;
    uint H4 = H >> 2;
    if (i4 >= H4 || row >= T) return;
    uint64_t tok = uint64_t(input_ids[row]);
    device const half4* src4 = (device const half4*)(emb_weight + tok * H);
    device half4* dst4       = (device half4*)(out + uint64_t(row) * H);
    dst4[i4] = src4[i4];
}

// 2. Single-Simdgroup half4 RMSNorm (zero barriers, zero threadgroup memory)
//    Dispatch: threadgroups = (T, 1, 1), tg_size = (32, 1, 1)
kernel void rmsnorm_simd_fp16(
    device const half* X    [[buffer(0)]],
    device const half* W    [[buffer(1)]],
    device half* Out        [[buffer(2)]],
    constant uint& T        [[buffer(3)]],
    constant uint& H        [[buffer(4)]],
    constant float& eps     [[buffer(5)]],
    uint row                [[threadgroup_position_in_grid]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    if (row >= T) return;
    device const half4* x4 = (device const half4*)(X + uint64_t(row) * H);
    device const half4* w4 = (device const half4*)W;
    device half4* o4       = (device half4*)(Out + uint64_t(row) * H);
    uint H4 = H >> 2;

    float sum_sq = 0.0f;
    for (uint i = lane; i < H4; i += 32) {
        float4 v = float4(x4[i]);
        sum_sq += dot(v, v);
    }
    float inv_rms = rsqrt(simd_sum(sum_sq) / float(H) + eps);
    for (uint i = lane; i < H4; i += 32) {
        o4[i] = half4(float4(x4[i]) * inv_rms * float4(w4[i]));
    }
}

// 3. Fused QK-RMSNorm + Rotate-Half RoPE + Head-Major Q/K/V Scatter (hd = 128)
//    Input qkv: [T, (nh + 2*nkv) * 128]
//    Output:    Q[nh, T, 128], K[nkv, T, 128], V[nkv, T, 128]
//    mode == 0: full Q, K, V (grid_y = nh + 2*nkv)
//    mode == 1: KV only (Layer 27: input is [T, 2*nkv*128], grid_y = 2*nkv)
//    mode == 2: Q only  (Layer 27 last-toks: input is [B, nh*128], grid_y = nh, writes token-major Q_last[B, nh*128])
//    Dispatch: threadgroups = (T, grid_y, 1), tg_size = (32, 1, 1)
kernel void qwen3_qknorm_rope_scatter_d128(
    device const half* qkv          [[buffer(0)]],
    device const half* q_norm_w     [[buffer(1)]],  // [128]
    device const half* k_norm_w     [[buffer(2)]],  // [128]
    device const float* cos_lut     [[buffer(3)]],  // [max_pos, 64]
    device const float* sin_lut     [[buffer(4)]],  // [max_pos, 64]
    device const int32_t* pos_ids   [[buffer(5)]],  // [T]
    device half* Q_out              [[buffer(6)]],
    device half* K_out              [[buffer(7)]],
    device half* V_out              [[buffer(8)]],
    constant int& T                 [[buffer(9)]],
    constant int& nh                [[buffer(10)]],
    constant int& nkv               [[buffer(11)]],
    constant int& mode              [[buffer(12)]],
    constant float& eps             [[buffer(13)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    int t = int(tgid.x);
    int hb = int(tgid.y);
    if (t >= T) return;

    int stride_heads = (mode == 0) ? (nh + 2 * nkv) : ((mode == 1) ? (2 * nkv) : nh);
    device const half* src = qkv + (uint64_t(t) * stride_heads + hb) * 128;

    // Determine role: 0=Q, 1=K, 2=V and local head index
    int role = 0;
    int h = hb;
    if (mode == 0) {
        if (hb < nh) { role = 0; h = hb; }
        else if (hb < nh + nkv) { role = 1; h = hb - nh; }
        else { role = 2; h = hb - nh - nkv; }
    } else if (mode == 1) {
        if (hb < nkv) { role = 1; h = hb; }
        else { role = 2; h = hb - nkv; }
    } else {
        role = 0; h = hb;
    }

    if (role == 2) {
        device half* dst = V_out + (uint64_t(h) * T + t) * 128;
        dst[lane]      = src[lane];
        dst[lane + 32] = src[lane + 32];
        dst[lane + 64] = src[lane + 64];
        dst[lane + 96] = src[lane + 96];
        return;
    }

    // Load 4 elements per lane arranged as two rotate-half pairs: (lane, lane+64) and (lane+32, lane+96)
    float a0 = float(src[lane]);
    float a1 = float(src[lane + 32]);
    float b0 = float(src[lane + 64]);
    float b1 = float(src[lane + 96]);

    float sq = a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1;
    float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + eps);

    device const half* nw = (role == 0) ? q_norm_w : k_norm_w;
    a0 *= inv_rms * float(nw[lane]);
    a1 *= inv_rms * float(nw[lane + 32]);
    b0 *= inv_rms * float(nw[lane + 64]);
    b1 *= inv_rms * float(nw[lane + 96]);

    int pos = pos_ids[t];
    float c0 = cos_lut[pos * 64 + lane];
    float s0 = sin_lut[pos * 64 + lane];
    float c1 = cos_lut[pos * 64 + lane + 32];
    float s1 = sin_lut[pos * 64 + lane + 32];

    float ra0 = a0 * c0 - b0 * s0;
    float rb0 = b0 * c0 + a0 * s0;
    float ra1 = a1 * c1 - b1 * s1;
    float rb1 = b1 * c1 + a1 * s1;

    device half* dst;
    if (mode == 2) {
        // Token-major Q_last[B, nh * 128]
        dst = Q_out + (uint64_t(t) * nh + h) * 128;
    } else {
        dst = ((role == 0) ? Q_out : K_out) + (uint64_t(h) * T + t) * 128;
    }
    dst[lane]      = half(ra0);
    dst[lane + 32] = half(ra1);
    dst[lane + 64] = half(rb0);
    dst[lane + 96] = half(rb1);
}

// 4. Causal GQA FlashAttention (BQ=32, BK=32, D=128, 2:1 GQA) on M5 Pro Neural Accelerator
//    Handles B=1, ragged varlen (B>1), AND shared query-prefix KV (P > 0)!
//    Threadgroup memory: S_buf (4 KB) + P_buf (2 KB) + O_buf (16 KB) = 22 KB.
//    Dispatch: threadgroups = (num_tiles, nh, 1), tg_size = (128, 1, 1)
kernel void mpp_qwen3_gqa_causal_fa_32x32_d128(
    device half* Q                  [[buffer(0)]],   // [nh, T, 128]
    device half* K                  [[buffer(1)]],   // [nkv, T, 128]
    device half* V                  [[buffer(2)]],   // [nkv, T, 128]
    device half* pref_K             [[buffer(3)]],   // [nkv, P_stride, 128] (unused if P == 0)
    device half* pref_V             [[buffer(4)]],   // [nkv, P_stride, 128]
    device half* Out                [[buffer(5)]],   // [T, nh * 128]
    device const int32_t* cu_seq    [[buffer(6)]],   // [B + 1]
    device const int32_t* tile_seq  [[buffer(7)]],   // [num_tiles]
    device const int32_t* tile_q0   [[buffer(8)]],   // [num_tiles]
    constant int& T                 [[buffer(9)]],
    constant int& P                 [[buffer(10)]],  // shared prefix length (0 for standard causal)
    constant int& P_stride          [[buffer(11)]],  // allocated stride for pref_K/V per kv head
    constant int& nh                [[buffer(12)]],
    constant int& nkv               [[buffer(13)]],
    constant float& scale           [[buffer(14)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const int D = 128;
    int seq_id = tile_seq[tgid.x];
    int q0     = tile_q0[tgid.x];
    int h      = int(tgid.y);
    int start  = cu_seq[seq_id];
    int S      = cu_seq[seq_id + 1] - start;
    if (q0 >= S || h >= nh) return;

    int kv_h = h / (nh / nkv);
    device half* Q_h = Q + (uint64_t(h)    * T + start) * D;
    device half* K_h = K + (uint64_t(kv_h) * T + start) * D;
    device half* V_h = V + (uint64_t(kv_h) * T + start) * D;

    auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Q_h, dextents<int32_t, 2>(D, S));
    auto tK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(K_h, dextents<int32_t, 2>(D, S));
    auto tV = tensor<device half, dextents<int32_t, 2>, tensor_inline>(V_h, dextents<int32_t, 2>(D, S));
    auto mQ = tQ.slice(0, q0);

    threadgroup float S_buf[32 * 32];   // 4 KB
    threadgroup half  P_buf[32 * 32];   // 2 KB
    threadgroup float O_buf[32 * 128];  // 16 KB

    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(S_buf, dextents<int32_t, 2>(32, 32));
    auto tP = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(P_buf, dextents<int32_t, 2>(32, 32));
    auto tO = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(O_buf, dextents<int32_t, 2>(128, 32));

    float m_reg[8];
    float l_reg[8];
    #pragma clang loop unroll(full)
    for (int rr = 0; rr < 8; ++rr) {
        int row = int(simd_id) * 8 + rr;
        m_reg[rr] = -INFINITY;
        l_reg[rr] = 0.0f;
        O_buf[row * 128 + lane]      = 0.0f;
        O_buf[row * 128 + lane + 32] = 0.0f;
        O_buf[row * 128 + lane + 64] = 0.0f;
        O_buf[row * 128 + lane + 96] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(32, 32, 128, false, true, false);
    constexpr auto pv_desc = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

    // Phase A: Attend over shared query-prefix KV (all keys < suffix queries, 100% causal valid!)
    if (P > 0) {
        device half* pK_h = pref_K + uint64_t(kv_h) * P_stride * D;
        device half* pV_h = pref_V + uint64_t(kv_h) * P_stride * D;
        auto tpK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(pK_h, dextents<int32_t, 2>(D, P));
        auto tpV = tensor<device half, dextents<int32_t, 2>, tensor_inline>(pV_h, dextents<int32_t, 2>(D, P));

        for (int k0 = 0; k0 < P; k0 += 32) {
            auto mK = tpK.slice(0, k0);
            auto sT = qk_op.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
            qk_op.run(mQ, mK, sT);
            sT.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (int rr = 0; rr < 8; ++rr) {
                int row = int(simd_id) * 8 + rr;
                int gq = q0 + row;
                int gk = k0 + int(lane);
                bool valid = (gq < S) && (gk < P);
                float sc = valid ? (S_buf[row * 32 + lane] * scale) : -INFINITY;

                float m_new = max(m_reg[rr], simd_max(sc));
                float alpha = (m_reg[rr] == -INFINITY) ? 0.0f : exp(m_reg[rr] - m_new);
                float p = valid ? exp(sc - m_new) : 0.0f;
                l_reg[rr] = l_reg[rr] * alpha + simd_sum(p);
                m_reg[rr] = m_new;
                P_buf[row * 32 + lane] = half(p);
                if (alpha != 1.0f) {
                    O_buf[row * 128 + lane]      *= alpha;
                    O_buf[row * 128 + lane + 32] *= alpha;
                    O_buf[row * 128 + lane + 64] *= alpha;
                    O_buf[row * 128 + lane + 96] *= alpha;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto mpV = tpV.slice(0, k0);
            pv_op.run(tP, mpV, tO);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Phase B: Causal self-attention over suffix/sequence tokens (skip upper triangle k0 >= q0 + 32!)
    int k_limit = min(S, q0 + 32);
    for (int k0 = 0; k0 < k_limit; k0 += 32) {
        auto mK = tK.slice(0, k0);
        auto sT = qk_op.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        qk_op.run(mQ, mK, sT);
        sT.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int rr = 0; rr < 8; ++rr) {
            int row = int(simd_id) * 8 + rr;
            int gq = q0 + row;
            int gk = k0 + int(lane);
            bool valid = (gq < S) && (gk < S) && (gk <= gq);
            float sc = valid ? (S_buf[row * 32 + lane] * scale) : -INFINITY;

            float m_new = max(m_reg[rr], simd_max(sc));
            float alpha = (m_reg[rr] == -INFINITY) ? 0.0f : exp(m_reg[rr] - m_new);
            float p = valid ? exp(sc - m_new) : 0.0f;
            l_reg[rr] = l_reg[rr] * alpha + simd_sum(p);
            m_reg[rr] = m_new;
            P_buf[row * 32 + lane] = half(p);
            if (alpha != 1.0f) {
                O_buf[row * 128 + lane]      *= alpha;
                O_buf[row * 128 + lane + 32] *= alpha;
                O_buf[row * 128 + lane + 64] *= alpha;
                O_buf[row * 128 + lane + 96] *= alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mV = tV.slice(0, k0);
        pv_op.run(tP, mV, tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int rr = 0; rr < 8; ++rr) {
        int row = int(simd_id) * 8 + rr;
        int gq = q0 + row;
        if (gq < S) {
            float inv_l = 1.0f / l_reg[rr];
            uint64_t out_off = (uint64_t(start + gq) * nh + h) * D;
            Out[out_off + lane]      = half(O_buf[row * 128 + lane]      * inv_l);
            Out[out_off + lane + 32] = half(O_buf[row * 128 + lane + 32] * inv_l);
            Out[out_off + lane + 64] = half(O_buf[row * 128 + lane + 64] * inv_l);
            Out[out_off + lane + 96] = half(O_buf[row * 128 + lane + 96] * inv_l);
        }
    }
}

// 5. Lossless Last-Token-Only Layer 27 GQA Causal Attention (1 simdgroup / (b, h), zero barriers)
//    Q_last: [B, nh * 128], K/V: [nkv, T, 128], pref_K/V: [nkv, P_stride, 128]
//    Dispatch: threadgroups = (B, nh, 1), tg_size = (32, 1, 1)
kernel void qwen3_last_tok_gqa_attn_d128(
    device const half* Q_last       [[buffer(0)]],
    device const half* K            [[buffer(1)]],
    device const half* V            [[buffer(2)]],
    device const half* pref_K       [[buffer(3)]],
    device const half* pref_V       [[buffer(4)]],
    device const int32_t* cu_seq    [[buffer(5)]],
    device half* Out                [[buffer(6)]],
    constant int& B                 [[buffer(7)]],
    constant int& T                 [[buffer(8)]],
    constant int& P                 [[buffer(9)]],
    constant int& P_stride          [[buffer(10)]],
    constant int& nh                [[buffer(11)]],
    constant int& nkv               [[buffer(12)]],
    constant float& scale           [[buffer(13)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    int b = int(tgid.x);
    int h = int(tgid.y);
    if (b >= B || h >= nh) return;

    int kv_h = h / (nh / nkv);
    int start = cu_seq[b];
    int S = cu_seq[b + 1] - start;

    uint64_t q_off = (uint64_t(b) * nh + h) * 128;
    float q0 = float(Q_last[q_off + lane]);
    float q1 = float(Q_last[q_off + lane + 32]);
    float q2 = float(Q_last[q_off + lane + 64]);
    float q3 = float(Q_last[q_off + lane + 96]);

    float m = -INFINITY, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    if (P > 0) {
        device const half* pK_h = pref_K + uint64_t(kv_h) * P_stride * 128;
        device const half* pV_h = pref_V + uint64_t(kv_h) * P_stride * 128;
        for (int k = 0; k < P; ++k) {
            uint64_t ko = uint64_t(k) * 128;
            float dot = q0 * float(pK_h[ko + lane]) + q1 * float(pK_h[ko + lane + 32])
                      + q2 * float(pK_h[ko + lane + 64]) + q3 * float(pK_h[ko + lane + 96]);
            float sc = simd_sum(dot) * scale;
            float m_new = max(m, sc);
            float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
            float p = exp(sc - m_new);
            o0 = o0 * alpha + p * float(pV_h[ko + lane]);
            o1 = o1 * alpha + p * float(pV_h[ko + lane + 32]);
            o2 = o2 * alpha + p * float(pV_h[ko + lane + 64]);
            o3 = o3 * alpha + p * float(pV_h[ko + lane + 96]);
            l = l * alpha + p;
            m = m_new;
        }
    }

    device const half* K_h = K + (uint64_t(kv_h) * T + start) * 128;
    device const half* V_h = V + (uint64_t(kv_h) * T + start) * 128;
    for (int k = 0; k < S; ++k) {
        uint64_t ko = uint64_t(k) * 128;
        float dot = q0 * float(K_h[ko + lane]) + q1 * float(K_h[ko + lane + 32])
                  + q2 * float(K_h[ko + lane + 64]) + q3 * float(K_h[ko + lane + 96]);
        float sc = simd_sum(dot) * scale;
        float m_new = max(m, sc);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        float p = exp(sc - m_new);
        o0 = o0 * alpha + p * float(V_h[ko + lane]);
        o1 = o1 * alpha + p * float(V_h[ko + lane + 32]);
        o2 = o2 * alpha + p * float(V_h[ko + lane + 64]);
        o3 = o3 * alpha + p * float(V_h[ko + lane + 96]);
        l = l * alpha + p;
        m = m_new;
    }

    float inv_l = 1.0f / l;
    Out[q_off + lane]      = half(o0 * inv_l);
    Out[q_off + lane + 32] = half(o1 * inv_l);
    Out[q_off + lane + 64] = half(o2 * inv_l);
    Out[q_off + lane + 96] = half(o3 * inv_l);
}

// 6. Gather Last Token Row per Sequence: Out[b, H] = X[cu_seq[b+1] - 1, H]
kernel void gather_last_rows_fp16(
    device const half* X            [[buffer(0)]],
    device const int32_t* cu_seq    [[buffer(1)]],
    device half* Out                [[buffer(2)]],
    constant uint& B                [[buffer(3)]],
    constant uint& H                [[buffer(4)]],
    uint2 gid                       [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint b = gid.y;
    if (d >= H || b >= B) return;
    int last = cu_seq[b + 1] - 1;
    Out[uint64_t(b) * H + d] = X[uint64_t(last) * H + d];
}

// 7. FUSED W_gate_up + SwiGLU on Neural Accelerator (5x less MLP DRAM traffic!)
//    W is stacked [W_gate (0..I-1); W_up (I..2I-1)] -> out = silu(A @ W_gate^T) * (A @ W_up^T)
template <int BM, int BN, int NSG>
inline void mpp_gemm_swiglu_fp16_impl(
    device half* A_ptr, device half* W_ptr, device half* C_ptr,
    int M, int I, int K, uint2 tgid
) {
    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(K, M));
    auto W = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W_ptr, dextents<int32_t, 2>(K, 2 * I));
    auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(I, M));

    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    int row0 = int(tgid.y) * BM, col0 = int(tgid.x) * BN;
    auto mA  = A.slice(0, row0);
    auto mWg = W.slice(0, col0);
    auto mWu = W.slice(0, I + col0);

    auto gT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mWg), float>();
    auto uT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mWu), float>();
    op.run(mA, mWg, gT);
    op.run(mA, mWu, uT);

    auto outT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mWg), half>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < gT.get_capacity(); ++i) {
        if (gT.is_valid_element(i)) outT[i] = half(qwen_silu(gT[i]) * uT[i]);
    }
    outT.store(C.slice(col0, row0));
}

template <int BM, int BN, int NSG>
inline void mpp_gemm_swiglu_int8_impl(
    device half* A_ptr, device int8_t* W_ptr, device const half* W_sc, device half* C_ptr,
    int M, int I, int K, uint2 tgid
) {
    auto A = tensor<device half,   dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(K, M));
    auto W = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_ptr, dextents<int32_t, 2>(K, 2 * I));
    auto C = tensor<device half,   dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(I, M));

    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    int row0 = int(tgid.y) * BM, col0 = int(tgid.x) * BN;
    auto mA  = A.slice(0, row0);
    auto mWg = W.slice(0, col0);
    auto mWu = W.slice(0, I + col0);

    auto gT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mWg), float>();
    auto uT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mWu), float>();
    op.run(mA, mWg, gT);
    op.run(mA, mWu, uT);

    auto outT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mWg), half>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < gT.get_capacity(); ++i) {
        if (gT.is_valid_element(i)) {
            auto idx = gT.get_multidimensional_index(i);
            int gn = col0 + int(idx[0]);
            float gv = gT[i] * ((gn < I) ? float(W_sc[gn]) : 0.0f);
            float uv = uT[i] * ((gn < I) ? float(W_sc[I + gn]) : 0.0f);
            outT[i] = half(qwen_silu(gv) * uv);
        }
    }
    outT.store(C.slice(col0, row0));
}

kernel void mpp_gemm_swiglu_fp16_16x32(
    device half* A [[buffer(0)]], device half* W [[buffer(1)]], device half* C [[buffer(2)]],
    constant int& M [[buffer(3)]], constant int& I [[buffer(4)]], constant int& K [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_swiglu_fp16_impl<16, 32, 2>(A, W, C, M, I, K, tgid); }

kernel void mpp_gemm_swiglu_fp16_32x64(
    device half* A [[buffer(0)]], device half* W [[buffer(1)]], device half* C [[buffer(2)]],
    constant int& M [[buffer(3)]], constant int& I [[buffer(4)]], constant int& K [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_swiglu_fp16_impl<32, 64, 4>(A, W, C, M, I, K, tgid); }

kernel void mpp_gemm_swiglu_fp16_64x64(
    device half* A [[buffer(0)]], device half* W [[buffer(1)]], device half* C [[buffer(2)]],
    constant int& M [[buffer(3)]], constant int& I [[buffer(4)]], constant int& K [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_swiglu_fp16_impl<64, 64, 4>(A, W, C, M, I, K, tgid); }

kernel void mpp_gemm_swiglu_int8_16x32(
    device half* A [[buffer(0)]], device int8_t* W [[buffer(1)]], device const half* W_sc [[buffer(2)]], device half* C [[buffer(3)]],
    constant int& M [[buffer(4)]], constant int& I [[buffer(5)]], constant int& K [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_swiglu_int8_impl<16, 32, 2>(A, W, W_sc, C, M, I, K, tgid); }

kernel void mpp_gemm_swiglu_int8_32x64(
    device half* A [[buffer(0)]], device int8_t* W [[buffer(1)]], device const half* W_sc [[buffer(2)]], device half* C [[buffer(3)]],
    constant int& M [[buffer(4)]], constant int& I [[buffer(5)]], constant int& K [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_swiglu_int8_impl<32, 64, 4>(A, W, W_sc, C, M, I, K, tgid); }

kernel void mpp_gemm_swiglu_int8_64x64(
    device half* A [[buffer(0)]], device int8_t* W [[buffer(1)]], device const half* W_sc [[buffer(2)]], device half* C [[buffer(3)]],
    constant int& M [[buffer(4)]], constant int& I [[buffer(5)]], constant int& K [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_swiglu_int8_impl<64, 64, 4>(A, W, W_sc, C, M, I, K, tgid); }
