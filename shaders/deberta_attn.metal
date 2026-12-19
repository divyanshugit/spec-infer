#include <metal_stdlib>
using namespace metal;

// ============================================================================
// 1. DeBERTa-v3 Fused Embedding Lookup + LayerNorm (with weight & bias)
// ============================================================================
kernel void deberta_embed_ln_fp16(
    device const int32_t* input_ids [[buffer(0)]],
    device const half* emb_weight   [[buffer(1)]],
    device const half* ln_weight    [[buffer(2)]],
    device const half* ln_bias      [[buffer(3)]],
    device half* out                [[buffer(4)]],
    constant uint& S                [[buffer(5)]],
    constant uint& H                [[buffer(6)]],
    constant float& eps             [[buffer(7)]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint tg_size                    [[threads_per_threadgroup]],
    uint row                        [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]
) {
    if (row >= S) return;
    int32_t tok = input_ids[row];
    device const half* src = emb_weight + (uint64_t)tok * H;
    device half* dst = out + (uint64_t)row * H;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (uint i = tid; i < H; i += tg_size) {
        float v = float(src[i]);
        sum += v;
        sum_sq += v * v;
    }

    sum = simd_sum(sum);
    sum_sq = simd_sum(sum_sq);

    threadgroup float shared_sum[32];
    threadgroup float shared_sq[32];
    if (simd_lane == 0) {
        shared_sum[simd_id] = sum;
        shared_sq[simd_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_simd = (tg_size + 31) / 32;
    if (simd_id == 0) {
        float s = (simd_lane < n_simd) ? shared_sum[simd_lane] : 0.0f;
        float sq = (simd_lane < n_simd) ? shared_sq[simd_lane] : 0.0f;
        s = simd_sum(s);
        sq = simd_sum(sq);
        if (simd_lane == 0) {
            float mean = s / float(H);
            float var = max(sq / float(H) - mean * mean, 0.0f);
            shared_sum[0] = mean;
            shared_sq[0] = rsqrt(var + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = shared_sum[0];
    float inv_std = shared_sq[0];
    for (uint i = tid; i < H; i += tg_size) {
        float v = (float(src[i]) - mean) * inv_std * float(ln_weight[i]) + float(ln_bias[i]);
        dst[i] = half(v);
    }
}

// ============================================================================
// 2. DeBERTa QKV Split to Head-Major [nh, S, hd]
//    Input qkv: [S, 3 * H] (from fused Wqkv)
// ============================================================================
kernel void deberta_qkv_split_fp16(
    device const half* qkv  [[buffer(0)]],
    device half* Q_out      [[buffer(1)]],
    device half* K_out      [[buffer(2)]],
    device half* V_out      [[buffer(3)]],
    constant uint& S        [[buffer(4)]],
    constant uint& nh       [[buffer(5)]],
    constant uint& hd       [[buffer(6)]],
    uint3 gid               [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    uint h = gid.z;
    if (d >= hd || s >= S || h >= nh) return;
    uint H = nh * hd;
    uint base_s = s * 3 * H + h * hd + d;
    uint out_idx = (h * S + s) * hd + d;
    Q_out[out_idx] = qkv[base_s];
    K_out[out_idx] = qkv[base_s + H];
    V_out[out_idx] = qkv[base_s + 2 * H];
}

// Split KV-only [S, 2*H] -> K, V [nh, S, hd] (used in [CLS]-only final layer!)
kernel void deberta_kv_split_fp16(
    device const half* kv   [[buffer(0)]],
    device half* K_out      [[buffer(1)]],
    device half* V_out      [[buffer(2)]],
    constant uint& S        [[buffer(3)]],
    constant uint& nh       [[buffer(4)]],
    constant uint& hd       [[buffer(5)]],
    uint3 gid               [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint s = gid.y;
    uint h = gid.z;
    if (d >= hd || s >= S || h >= nh) return;
    uint H = nh * hd;
    uint base_s = s * 2 * H + h * hd + d;
    uint out_idx = (h * S + s) * hd + d;
    K_out[out_idx] = kv[base_s];
    V_out[out_idx] = kv[base_s + H];
}

// ============================================================================
// 3. FUSED DeBERTa-v3 Disentangled Relative Attention (head_dim = 64)
//    Precomputed static pos_K, pos_Q: [nh, 512, 64] (eliminates 24 huge GEMMs!)
//    bucket_1d: uint16_t[2*max_pos - 1], indexed by (q - k + (max_pos - 1))
//    Computes in ONE register-resident pass with ZERO intermediate score matrix:
//      score(q, k) = (Q[q]·K[k] + Q[q]·pos_K[b] + K[k]·pos_Q[b]) / sqrt(3*64)
//      attn_out[q] = sum_k softmax(score(q, k)) * V[k]
//    Writes directly to token-major Out[S_q, nh * 64]!
//    Supports S_q = 1 for lossless [CLS]-only final layer!
//    Dispatch: threadgroups = (ceil(S_q / 4), nh, 1), tg_size = (128, 1, 1)
// ============================================================================
kernel void deberta_disentangled_attn_d64_fp16(
    device const half* Q            [[buffer(0)]],
    device const half* K            [[buffer(1)]],
    device const half* V            [[buffer(2)]],
    device const half* pos_K        [[buffer(3)]],  // [nh, 512, 64]
    device const half* pos_Q        [[buffer(4)]],  // [nh, 512, 64]
    device const int32_t* bucket_1d [[buffer(5)]],  // [1023]
    device half* Out                [[buffer(6)]],  // [S_q, nh * 64]
    constant uint& S_q              [[buffer(7)]],
    constant uint& S_kv             [[buffer(8)]],
    constant uint& nh               [[buffer(9)]],
    constant uint& bucket_offset    [[buffer(10)]], // max_pos - 1 = 511
    constant float& scale           [[buffer(11)]], // 1 / sqrt(3 * 64)
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint D = 64;
    uint q = tgid.x * 4 + simd_id;
    uint h = tgid.y;
    if (q >= S_q || h >= nh) return;

    uint q_off = (h * S_q + q) * D;
    float q0 = float(Q[q_off + lane]);
    float q1 = float(Q[q_off + lane + 32]);

    uint kv_head_base = h * S_kv * D;
    uint pos_head_base = h * 512 * D;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    int q_base_idx = int(q) + int(bucket_offset);
    for (uint k = 0; k < S_kv; ++k) {
        uint kv_off = kv_head_base + k * D;
        uint b_idx = uint(bucket_1d[q_base_idx - int(k)]);
        uint p_off = pos_head_base + b_idx * D;

        float k0  = float(K[kv_off + lane]);
        float k1  = float(K[kv_off + lane + 32]);
        float pk0 = float(pos_K[p_off + lane]);
        float pk1 = float(pos_K[p_off + lane + 32]);
        float pq0 = float(pos_Q[p_off + lane]);
        float pq1 = float(pos_Q[p_off + lane + 32]);

        // Combined c2c + c2p + p2c in ONE simd_sum!
        float partial = q0 * (k0 + pk0) + k0 * pq0 + q1 * (k1 + pk1) + k1 * pq1;
        float score = simd_sum(partial) * scale;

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
    uint out_off = (q * nh + h) * D;
    Out[out_off + lane]      = half(o0 * inv_l);
    Out[out_off + lane + 32] = half(o1 * inv_l);
}
