#include <metal_stdlib>
using namespace metal;

// ============================================================================
// XLM-RoBERTa (BAAI/bge-reranker-v2-m3) specialized Metal 4 kernels
//   - Reuses gemm_mpp.metal, fused_qkv_mpp.metal (deberta split), attention_mpp.metal,
//     varlen_ops.metal (fa_varlen + gather_rows), and common_ops.metal (layernorm_simd).
//   - Adds: baked word+pos Embedding+LayerNorm, [CLS]-only Layer 23 attention, tanh.
// ============================================================================

// 1. Fused Embedding (word + baked pos_emb[pos] incl. pad+1 offset & token_type[0]) + 1-sg LayerNorm
//    Dispatch: threadgroups = (T, 1, 1), tg_size = (32, 1, 1)
kernel void xlmr_embed_ln_simd_fp16(
    device const int32_t* input_ids [[buffer(0)]],
    device const int32_t* pos_ids   [[buffer(1)]],
    device const half* emb_weight   [[buffer(2)]],
    device const half* pos_weight   [[buffer(3)]],  // pre-baked [max_seq, H] = pos[p+2] + tok_type[0]
    device const half* ln_weight    [[buffer(4)]],
    device const half* ln_bias      [[buffer(5)]],
    device half* out                [[buffer(6)]],
    constant uint& T                [[buffer(7)]],
    constant uint& H                [[buffer(8)]],
    constant float& eps             [[buffer(9)]],
    uint row                        [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    if (row >= T) return;
    uint64_t tok = uint64_t(input_ids[row]);
    uint64_t pos = uint64_t(pos_ids[row]);
    device const half4* w4 = (device const half4*)(emb_weight + tok * H);
    device const half4* p4 = (device const half4*)(pos_weight + pos * H);
    device const half4* g4 = (device const half4*)ln_weight;
    device const half4* b4 = (device const half4*)ln_bias;
    device half4* dst4     = (device half4*)(out + uint64_t(row) * H);
    uint H4 = H >> 2;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (uint i = lane; i < H4; i += 32) {
        float4 v = float4(w4[i]) + float4(p4[i]);
        sum    += v.x + v.y + v.z + v.w;
        sum_sq += dot(v, v);
    }
    sum    = simd_sum(sum);
    sum_sq = simd_sum(sum_sq);
    float mean = sum / float(H);
    float inv_std = rsqrt(max(sum_sq / float(H) - mean * mean, 0.0f) + eps);

    for (uint i = lane; i < H4; i += 32) {
        float4 v = (float4(w4[i]) + float4(p4[i]) - mean) * inv_std * float4(g4[i]) + float4(b4[i]);
        dst4[i] = half4(v);
    }
}

// 2. Lossless [CLS]-only Attention for Layer 23 (works for both B=1 and ragged B>1)
//    Q_cls: [B, nh * 64] (token-major), K, V: [nh, T, 64] (head-major)
//    Out:   [B, nh * 64] (token-major)
//    Dispatch: threadgroups = (B, nh, 1), tg_size = (32, 1, 1)
kernel void xlmr_cls_attn_varlen_d64_fp16(
    device const half* Q_cls     [[buffer(0)]],
    device const half* K         [[buffer(1)]],
    device const half* V         [[buffer(2)]],
    device const int32_t* cu_seq [[buffer(3)]],
    device half* Out             [[buffer(4)]],
    constant int& B              [[buffer(5)]],
    constant int& T              [[buffer(6)]],
    constant int& nh             [[buffer(7)]],
    constant float& scale        [[buffer(8)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    int b = int(tgid.x);
    int h = int(tgid.y);
    if (b >= B || h >= nh) return;

    int start = cu_seq[b];
    int S = cu_seq[b + 1] - start;

    int q_off = (b * nh + h) * 64;
    float q0 = float(Q_cls[q_off + lane]);
    float q1 = float(Q_cls[q_off + lane + 32]);

    device const half* K_h = K + (h * T + start) * 64;
    device const half* V_h = V + (h * T + start) * 64;

    float m = -INFINITY;
    float l = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    for (int k = 0; k < S; ++k) {
        int k_off = k * 64;
        float dot = q0 * float(K_h[k_off + lane]) + q1 * float(K_h[k_off + lane + 32]);
        float sc = simd_sum(dot) * scale;

        float m_new = max(m, sc);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        float p = exp(sc - m_new);

        o0 = o0 * alpha + p * float(V_h[k_off + lane]);
        o1 = o1 * alpha + p * float(V_h[k_off + lane + 32]);
        l = l * alpha + p;
        m = m_new;
    }

    float inv_l = 1.0f / l;
    Out[q_off + lane]      = half(o0 * inv_l);
    Out[q_off + lane + 32] = half(o1 * inv_l);
}

// 3. In-place tanh for RobertaClassificationHead dense output [B, H]
kernel void tanh_inplace_fp16(
    device half* X      [[buffer(0)]],
    constant uint& N    [[buffer(1)]],
    uint gid            [[thread_position_in_grid]]
) {
    if (gid < N) {
        X[gid] = half(tanh(float(X[gid])));
    }
}
