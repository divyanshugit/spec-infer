#include <metal_stdlib>
using namespace metal;

// Fast exact-tanh GELU (matches PyTorch gelu(approximate='none') or 'tanh' - we provide both)
inline float gelu_exact(float x) {
    // 0.5 * x * (1 + erf(x / sqrt(2)))
    // Abramowitz & Stegun 7.1.26 erf approximation (max err < 1.5e-7)
    float z = fabs(x) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float erf_abs = 1.0f - poly * exp(-z * z);
    float erf_val = (x >= 0.0f) ? erf_abs : -erf_abs;
    return 0.5f * x * (1.0f + erf_val);
}

inline float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

// ============================================================================
// 1. Fused Embedding Lookup + Bias-Free LayerNorm (ModernBERT)
//    One threadgroup (up to 256 threads) per token row.
// ============================================================================
kernel void modernbert_embed_ln_fp16(
    device const int32_t* input_ids [[buffer(0)]],
    device const half* emb_weight   [[buffer(1)]],
    device const half* ln_weight    [[buffer(2)]],
    device half* out                [[buffer(3)]],
    constant uint& S                [[buffer(4)]],
    constant uint& H                [[buffer(5)]],
    constant float& eps             [[buffer(6)]],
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
        float v = (float(src[i]) - mean) * inv_std * float(ln_weight[i]);
        dst[i] = half(v);
    }
}

// ============================================================================
// 2. LayerNorm (FP16 -> FP16), optional bias (has_bias = 0 or 1)
// ============================================================================
kernel void layernorm_fp16(
    device const half* x        [[buffer(0)]],
    device const half* weight   [[buffer(1)]],
    device const half* bias     [[buffer(2)]],
    device half* out            [[buffer(3)]],
    constant uint& S            [[buffer(4)]],
    constant uint& H            [[buffer(5)]],
    constant float& eps         [[buffer(6)]],
    constant uint& has_bias     [[buffer(7)]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]],
    uint row                    [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]
) {
    if (row >= S) return;
    device const half* src = x + (uint64_t)row * H;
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
    if (has_bias) {
        for (uint i = tid; i < H; i += tg_size) {
            float v = (float(src[i]) - mean) * inv_std * float(weight[i]) + float(bias[i]);
            dst[i] = half(v);
        }
    } else {
        for (uint i = tid; i < H; i += tg_size) {
            float v = (float(src[i]) - mean) * inv_std * float(weight[i]);
            dst[i] = half(v);
        }
    }
}

// ============================================================================
// 3. Fused Residual Add + LayerNorm
//    Computes: residual_out[i] = residual[i] + delta[i]
//              norm_out[i]     = LayerNorm(residual_out[i])
//    Saves a full DRAM read + write of [S, H]!
// ============================================================================
kernel void fused_add_layernorm_fp16(
    device half* residual       [[buffer(0)]],
    device const half* delta    [[buffer(1)]],
    device const half* weight   [[buffer(2)]],
    device const half* bias     [[buffer(3)]],
    device half* norm_out       [[buffer(4)]],
    constant uint& S            [[buffer(5)]],
    constant uint& H            [[buffer(6)]],
    constant float& eps         [[buffer(7)]],
    constant uint& has_bias     [[buffer(8)]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]],
    uint row                    [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]
) {
    if (row >= S) return;
    device half* res_row = residual + (uint64_t)row * H;
    device const half* del_row = delta + (uint64_t)row * H;
    device half* out_row = norm_out + (uint64_t)row * H;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (uint i = tid; i < H; i += tg_size) {
        float v = float(res_row[i]) + float(del_row[i]);
        res_row[i] = half(v);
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
    if (has_bias) {
        for (uint i = tid; i < H; i += tg_size) {
            float v = (float(res_row[i]) - mean) * inv_std * float(weight[i]) + float(bias[i]);
            out_row[i] = half(v);
        }
    } else {
        for (uint i = tid; i < H; i += tg_size) {
            float v = (float(res_row[i]) - mean) * inv_std * float(weight[i]);
            out_row[i] = half(v);
        }
    }
}

// ============================================================================
// 4. Fused QKV Split + RoPE (ModernBERT)
//    Input qkv: [S, 3 * H] where H = num_heads * head_dim
//    HF ModernBERT layout: qkv = [S, 3, num_heads, head_dim]
//    Outputs Q, K, V in head-major layout: [num_heads, S, head_dim]
//    Applies half-split RoPE (rotate_half: first D/2 paired with second D/2)
// ============================================================================
kernel void modernbert_qkv_rope_fp16(
    device const half* qkv      [[buffer(0)]],
    device half* Q_out          [[buffer(1)]],
    device half* K_out          [[buffer(2)]],
    device half* V_out          [[buffer(3)]],
    constant uint& S            [[buffer(4)]],
    constant uint& num_heads    [[buffer(5)]],
    constant uint& head_dim     [[buffer(6)]],
    constant float& rope_theta  [[buffer(7)]],
    uint3 gid                   [[thread_position_in_grid]]
) {
    // gid.x = pair index in [0, head_dim/2), gid.y = token s in [0, S), gid.z = head h in [0, num_heads)
    uint half_d = head_dim >> 1;
    uint d = gid.x;
    uint s = gid.y;
    uint h = gid.z;
    if (d >= half_d || s >= S || h >= num_heads) return;

    uint H = num_heads * head_dim;
    uint base_s = s * 3 * H;
    uint h_off = h * head_dim;

    // Q is chunk 0, K is chunk 1, V is chunk 2
    uint q_idx0 = base_s + h_off + d;
    uint q_idx1 = q_idx0 + half_d;
    uint k_idx0 = base_s + H + h_off + d;
    uint k_idx1 = k_idx0 + half_d;
    uint v_idx0 = base_s + 2 * H + h_off + d;
    uint v_idx1 = v_idx0 + half_d;

    // RoPE frequency: inv_freq = 1 / (theta^(2*d / head_dim))
    float freq = float(s) * pow(rope_theta, -2.0f * float(d) / float(head_dim));
    float c = cos(freq);
    float sn = sin(freq);

    float q0 = float(qkv[q_idx0]);
    float q1 = float(qkv[q_idx1]);
    float k0 = float(qkv[k_idx0]);
    float k1 = float(qkv[k_idx1]);

    uint out_base = (h * S + s) * head_dim;
    Q_out[out_base + d]          = half(q0 * c - q1 * sn);
    Q_out[out_base + d + half_d] = half(q1 * c + q0 * sn);
    K_out[out_base + d]          = half(k0 * c - k1 * sn);
    K_out[out_base + d + half_d] = half(k1 * c + k0 * sn);
    V_out[out_base + d]          = qkv[v_idx0];
    V_out[out_base + d + half_d] = qkv[v_idx1];
}

// ============================================================================
// 5. Fused GeGLU Activation: input [S, 2*I] -> out [S, I]
//    out[s, i] = GELU(in[s, i]) * in[s, i + I]
// ============================================================================
kernel void geglu_fp16(
    device const half* in_buf   [[buffer(0)]],
    device half* out_buf        [[buffer(1)]],
    constant uint& S            [[buffer(2)]],
    constant uint& I            [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint s = gid.y;
    if (i >= I || s >= S) return;
    uint base = s * (2 * I);
    float u = float(in_buf[base + i]);
    float g = float(in_buf[base + I + i]);
    out_buf[s * I + i] = half(gelu_exact(u) * g);
}

// ============================================================================
// 6. Mean Pooling [S, H] -> [1, H] (for ModernBERT classifier_pooling == "mean")
// ============================================================================
kernel void mean_pool_fp16(
    device const half* x        [[buffer(0)]],
    device half* out            [[buffer(1)]],
    constant uint& S            [[buffer(2)]],
    constant uint& H            [[buffer(3)]],
    uint tid                    [[thread_position_in_grid]]
) {
    if (tid >= H) return;
    float sum = 0.0f;
    for (uint s = 0; s < S; ++s) {
        sum += float(x[s * H + tid]);
    }
    out[tid] = half(sum / float(S));
}

// ============================================================================
// 7. Elementwise GELU + Residual Add helpers
// ============================================================================
kernel void gelu_inplace_fp16(
    device half* x              [[buffer(0)]],
    constant uint& N            [[buffer(1)]],
    uint gid                    [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    x[gid] = half(gelu_exact(float(x[gid])));
}

kernel void add_inplace_fp16(
    device half* dst            [[buffer(0)]],
    device const half* src      [[buffer(1)]],
    constant uint& N            [[buffer(2)]],
    uint gid                    [[thread_position_in_grid]]
) {
    if (gid >= N) return;
    dst[gid] = half(float(dst[gid]) + float(src[gid]));
}

// ============================================================================
// 8. V2 Fast Single-Simdgroup half4-Vectorized LayerNorm (ZERO barriers!)
//    1 simdgroup (32 threads) per threadgroup = S threadgroups (full occupancy!)
//    Requires H % 4 == 0 (384, 768 -> exact 3 or 6 half4 loads per lane!)
//    Dispatch: threadgroups = (S, 1, 1), tg_size = (32, 1, 1)
// ============================================================================
kernel void layernorm_simd_fp16(
    device const half* x        [[buffer(0)]],
    device const half* weight   [[buffer(1)]],
    device const half* bias     [[buffer(2)]],
    device half* out            [[buffer(3)]],
    constant uint& S            [[buffer(4)]],
    constant uint& H            [[buffer(5)]],
    constant float& eps         [[buffer(6)]],
    constant uint& has_bias     [[buffer(7)]],
    uint row                    [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    if (row >= S) return;

    uint h4 = H >> 2;
    device const half4* src4 = reinterpret_cast<device const half4*>(x + (uint64_t)row * H);
    device const half4* w4   = reinterpret_cast<device const half4*>(weight);
    device half4* dst4       = reinterpret_cast<device half4*>(out + (uint64_t)row * H);

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (uint i = lane; i < h4; i += 32) {
        float4 v = float4(src4[i]);
        sum += (v.x + v.y) + (v.z + v.w);
        sum_sq += dot(v, v);
    }
    sum = simd_sum(sum);
    sum_sq = simd_sum(sum_sq);

    float mean = sum / float(H);
    float inv_std = rsqrt(max(sum_sq / float(H) - mean * mean, 0.0f) + eps);

    if (has_bias) {
        device const half4* b4 = reinterpret_cast<device const half4*>(bias);
        for (uint i = lane; i < h4; i += 32) {
            float4 v = (float4(src4[i]) - mean) * inv_std * float4(w4[i]) + float4(b4[i]);
            dst4[i] = half4(v);
        }
    } else {
        for (uint i = lane; i < h4; i += 32) {
            float4 v = (float4(src4[i]) - mean) * inv_std * float4(w4[i]);
            dst4[i] = half4(v);
        }
    }
}

kernel void modernbert_embed_ln_simd_fp16(
    device const int32_t* input_ids [[buffer(0)]],
    device const half* emb_weight   [[buffer(1)]],
    device const half* ln_weight    [[buffer(2)]],
    device half* out                [[buffer(3)]],
    constant uint& S                [[buffer(4)]],
    constant uint& H                [[buffer(5)]],
    constant float& eps             [[buffer(6)]],
    uint row                        [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    if (row >= S) return;

    int32_t tok = input_ids[row];
    uint h4 = H >> 2;
    device const half4* src4 = reinterpret_cast<device const half4*>(emb_weight + (uint64_t)tok * H);
    device const half4* w4   = reinterpret_cast<device const half4*>(ln_weight);
    device half4* dst4       = reinterpret_cast<device half4*>(out + (uint64_t)row * H);

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (uint i = lane; i < h4; i += 32) {
        float4 v = float4(src4[i]);
        sum += (v.x + v.y) + (v.z + v.w);
        sum_sq += dot(v, v);
    }
    sum = simd_sum(sum);
    sum_sq = simd_sum(sum_sq);

    float mean = sum / float(H);
    float inv_std = rsqrt(max(sum_sq / float(H) - mean * mean, 0.0f) + eps);
    for (uint i = lane; i < h4; i += 32) {
        dst4[i] = half4((float4(src4[i]) - mean) * inv_std * float4(w4[i]));
    }
}

kernel void deberta_embed_ln_simd_fp16(
    device const int32_t* input_ids [[buffer(0)]],
    device const half* emb_weight   [[buffer(1)]],
    device const half* ln_weight    [[buffer(2)]],
    device const half* ln_bias      [[buffer(3)]],
    device half* out                [[buffer(4)]],
    constant uint& S                [[buffer(5)]],
    constant uint& H                [[buffer(6)]],
    constant float& eps             [[buffer(7)]],
    uint row                        [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    if (row >= S) return;

    int32_t tok = input_ids[row];
    uint h4 = H >> 2;
    device const half4* src4 = reinterpret_cast<device const half4*>(emb_weight + (uint64_t)tok * H);
    device const half4* w4   = reinterpret_cast<device const half4*>(ln_weight);
    device const half4* b4   = reinterpret_cast<device const half4*>(ln_bias);
    device half4* dst4       = reinterpret_cast<device half4*>(out + (uint64_t)row * H);

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (uint i = lane; i < h4; i += 32) {
        float4 v = float4(src4[i]);
        sum += (v.x + v.y) + (v.z + v.w);
        sum_sq += dot(v, v);
    }
    sum = simd_sum(sum);
    sum_sq = simd_sum(sum_sq);

    float mean = sum / float(H);
    float inv_std = rsqrt(max(sum_sq / float(H) - mean * mean, 0.0f) + eps);
    for (uint i = lane; i < h4; i += 32) {
        dst4[i] = half4((float4(src4[i]) - mean) * inv_std * float4(w4[i]) + float4(b4[i]));
    }
}

// ============================================================================
// 9. V2 Precomputed-LUT QKV Split + RoPE (ZERO pow/cos/sin at runtime!)
//    cos_lut, sin_lut: [max_seq, head_dim/2] (FP32)
// ============================================================================
kernel void modernbert_qkv_rope_lut_fp16(
    device const half* qkv      [[buffer(0)]],
    device const float* cos_lut [[buffer(1)]],
    device const float* sin_lut [[buffer(2)]],
    device half* Q_out          [[buffer(3)]],
    device half* K_out          [[buffer(4)]],
    device half* V_out          [[buffer(5)]],
    constant uint& S            [[buffer(6)]],
    constant uint& num_heads    [[buffer(7)]],
    constant uint& head_dim     [[buffer(8)]],
    uint3 gid                   [[thread_position_in_grid]]
) {
    uint half_d = head_dim >> 1;
    uint d = gid.x;
    uint s = gid.y;
    uint h = gid.z;
    if (d >= half_d || s >= S || h >= num_heads) return;

    uint H = num_heads * head_dim;
    uint base_s = s * 3 * H;
    uint h_off = h * head_dim;

    float c  = cos_lut[s * half_d + d];
    float sn = sin_lut[s * half_d + d];

    uint q_idx0 = base_s + h_off + d;
    uint k_idx0 = base_s + H + h_off + d;
    uint v_idx0 = base_s + 2 * H + h_off + d;

    float q0 = float(qkv[q_idx0]);
    float q1 = float(qkv[q_idx0 + half_d]);
    float k0 = float(qkv[k_idx0]);
    float k1 = float(qkv[k_idx0 + half_d]);

    uint out_base = (h * S + s) * head_dim;
    Q_out[out_base + d]          = half(q0 * c - q1 * sn);
    Q_out[out_base + d + half_d] = half(q1 * c + q0 * sn);
    K_out[out_base + d]          = half(k0 * c - k1 * sn);
    K_out[out_base + d + half_d] = half(k1 * c + k0 * sn);
    V_out[out_base + d]          = qkv[v_idx0];
    V_out[out_base + d + half_d] = qkv[v_idx0 + half_d];
}
