#include <metal_stdlib>
using namespace metal;

// ============================================================================
// ModernBERT Tiled Register-Resident Bidirectional / Sliding-Window Attention
//   Q, K, V: [num_heads, S, D]  (FP16, D <= 128; optimized path for D == 64)
//   Out:     [S_q, num_heads * D]  (directly writes token-major [S_q, H]!)
//   window_half: 0 => full global attention; >0 => |q - k| <= window_half
//   Dispatch:
//     threadgroups = (ceil(S_q / 4), num_heads, 1)
//     tg_size      = (128, 1, 1)  (4 simdgroups -> 4 queries per threadgroup)
// ============================================================================
kernel void modernbert_flash_attn_d64_fp16(
    device const half* Q        [[buffer(0)]],
    device const half* K        [[buffer(1)]],
    device const half* V        [[buffer(2)]],
    device half* Out            [[buffer(3)]],
    constant uint& S_q          [[buffer(4)]],
    constant uint& S_kv         [[buffer(5)]],
    constant uint& num_heads    [[buffer(6)]],
    constant uint& window_half  [[buffer(7)]],
    constant float& scale       [[buffer(8)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint simd_id                [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    const uint D = 64;
    uint q = tgid.x * 4 + simd_id;
    uint h = tgid.y;
    if (q >= S_q || h >= num_heads) return;

    uint q_off = (h * S_kv + q) * D; // Q stored with stride S_kv (or S_q when S_q == S_kv; note: for cls_only q=0 so offset is h*S_q*D; handled via Q stride = S_q!)
    // Use S_q stride for Q so cls_only works with Q[num_heads, 1, D] too!
    q_off = (h * S_q + q) * D;
    float q0 = float(Q[q_off + lane]) * scale;
    float q1 = float(Q[q_off + lane + 32]) * scale;

    uint k_start = 0;
    uint k_end = S_kv;
    if (window_half > 0) {
        k_start = (q > window_half) ? (q - window_half) : 0;
        uint hi = q + window_half + 1;
        k_end = (hi < S_kv) ? hi : S_kv;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    uint kv_head_base = h * S_kv * D;
    for (uint k = k_start; k < k_end; ++k) {
        uint kv_off = kv_head_base + k * D;
        float k0 = float(K[kv_off + lane]);
        float k1 = float(K[kv_off + lane + 32]);
        float score = simd_sum(q0 * k0 + q1 * k1);

        float m_new = max(m_max, score);
        float alpha = exp(m_max - m_new);
        float p = exp(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        float v0 = float(V[kv_off + lane]);
        float v1 = float(V[kv_off + lane + 32]);
        o0 = o0 * alpha + p * v0;
        o1 = o1 * alpha + p * v1;
    }

    float inv_l = 1.0f / l_sum;
    uint out_off = (q * num_heads + h) * D;
    Out[out_off + lane]      = half(o0 * inv_l);
    Out[out_off + lane + 32] = half(o1 * inv_l);
}

// ============================================================================
// Generic Head-Dim version (supports D = 32, 64, 96, 128 via loop)
// ============================================================================
kernel void modernbert_flash_attn_generic_fp16(
    device const half* Q        [[buffer(0)]],
    device const half* K        [[buffer(1)]],
    device const half* V        [[buffer(2)]],
    device half* Out            [[buffer(3)]],
    constant uint& S_q          [[buffer(4)]],
    constant uint& S_kv         [[buffer(5)]],
    constant uint& num_heads    [[buffer(6)]],
    constant uint& head_dim     [[buffer(7)]],
    constant uint& window_half  [[buffer(8)]],
    constant float& scale       [[buffer(9)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint simd_id                [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint q = tgid.x * 4 + simd_id;
    uint h = tgid.y;
    if (q >= S_q || h >= num_heads) return;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint n_chunks = (head_dim + 31) >> 5;
    uint q_off = (h * S_q + q) * head_dim;
    for (uint c = 0; c < n_chunks; ++c) {
        uint d = c * 32 + lane;
        if (d < head_dim) q_reg[c] = float(Q[q_off + d]) * scale;
    }

    uint k_start = 0;
    uint k_end = S_kv;
    if (window_half > 0) {
        k_start = (q > window_half) ? (q - window_half) : 0;
        uint hi = q + window_half + 1;
        k_end = (hi < S_kv) ? hi : S_kv;
    }

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    uint kv_head_base = h * S_kv * head_dim;

    for (uint k = k_start; k < k_end; ++k) {
        uint kv_off = kv_head_base + k * head_dim;
        float dot_val = 0.0f;
        for (uint c = 0; c < n_chunks; ++c) {
            uint d = c * 32 + lane;
            if (d < head_dim) dot_val += q_reg[c] * float(K[kv_off + d]);
        }
        float score = simd_sum(dot_val);
        float m_new = max(m_max, score);
        float alpha = exp(m_max - m_new);
        float p = exp(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
        for (uint c = 0; c < n_chunks; ++c) {
            uint d = c * 32 + lane;
            if (d < head_dim) o_reg[c] = o_reg[c] * alpha + p * float(V[kv_off + d]);
        }
    }

    float inv_l = 1.0f / l_sum;
    uint out_off = (q * num_heads + h) * head_dim;
    for (uint c = 0; c < n_chunks; ++c) {
        uint d = c * 32 + lane;
        if (d < head_dim) Out[out_off + d] = half(o_reg[c] * inv_l);
    }
}
