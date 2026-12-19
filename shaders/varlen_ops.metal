#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Ragged (varlen) continuous batching kernels for Apple M5 Pro (Metal 4).
// Zero PAD tokens: B variable-length prompts are packed contiguously into
// [T, H] where T = sum(S_i), indexed by cu_seqlens[B + 1] and pos_ids[T].
// ============================================================================

// 1. Varlen Fused Wqkv + RoPE + Head-Major Q/K/V Scatter (ModernBERT)
template <int BM, int NSG>
inline void mpp_modernbert_wqkv_rope_varlen_fp16_impl(
    device half* A_ptr,
    device half* W_ptr,
    device const float* cos_lut,
    device const float* sin_lut,
    device const int32_t* pos_ids,
    device half* Q_ptr,
    device half* K_ptr,
    device half* V_ptr,
    int T, int nh, int H,
    uint2 tgid, uint tid,
    threadgroup half* tile
) {
    int col_block = int(tgid.x);
    int part = col_block / nh;
    int h = col_block - part * nh;
    int row0 = int(tgid.y) * BM;
    int col0 = col_block * 64;

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(H, T));
    auto W = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W_ptr, dextents<int32_t, 2>(H, 3 * H));

    constexpr auto desc = matmul2d_descriptor(BM, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mA = A.slice(0, row0);
    auto mW = W.slice(0, col0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mW), float>();
    op.run(mA, mW, cT);

    auto outT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mW), half>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) outT[i] = half(cT[i]);
    }

    if (part == 2) {
        auto Vh = tensor<device half, dextents<int32_t, 2>, tensor_inline>(V_ptr + h * T * 64, dextents<int32_t, 2>(64, T));
        outT.store(Vh.slice(0, row0));
        return;
    }

    auto tTile = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(tile, dextents<int32_t, 2>(64, BM));
    outT.store(tTile);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* dst = ((part == 0) ? Q_ptr : K_ptr) + h * T * 64;
    uint d = tid & 31;
    uint r_init = tid >> 5;
    for (int r = int(r_init); r < BM; r += NSG) {
        int s = row0 + r;
        if (s < T) {
            int pos = pos_ids[s];
            float c  = cos_lut[pos * 32 + d];
            float sn = sin_lut[pos * 32 + d];
            float x0 = float(tile[r * 64 + d]);
            float x1 = float(tile[r * 64 + d + 32]);
            dst[s * 64 + d]      = half(x0 * c - x1 * sn);
            dst[s * 64 + d + 32] = half(x1 * c + x0 * sn);
        }
    }
}

template <int BM, int NSG>
inline void mpp_modernbert_wqkv_rope_varlen_int8_impl(
    device half* A_ptr,
    device int8_t* W_ptr,
    device const half* W_sc,
    device const float* cos_lut,
    device const float* sin_lut,
    device const int32_t* pos_ids,
    device half* Q_ptr,
    device half* K_ptr,
    device half* V_ptr,
    int T, int nh, int H,
    uint2 tgid, uint tid,
    threadgroup half* tile
) {
    int col_block = int(tgid.x);
    int part = col_block / nh;
    int h = col_block - part * nh;
    int row0 = int(tgid.y) * BM;
    int col0 = col_block * 64;

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(H, T));
    auto W = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_ptr, dextents<int32_t, 2>(H, 3 * H));

    constexpr auto desc = matmul2d_descriptor(BM, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto mA = A.slice(0, row0);
    auto mW = W.slice(0, col0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mW), float>();
    op.run(mA, mW, cT);

    auto outT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mW), half>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int gn = col0 + int(idx[0]);
            outT[i] = half(cT[i] * float(W_sc[gn]));
        }
    }

    if (part == 2) {
        auto Vh = tensor<device half, dextents<int32_t, 2>, tensor_inline>(V_ptr + h * T * 64, dextents<int32_t, 2>(64, T));
        outT.store(Vh.slice(0, row0));
        return;
    }

    auto tTile = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(tile, dextents<int32_t, 2>(64, BM));
    outT.store(tTile);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* dst = ((part == 0) ? Q_ptr : K_ptr) + h * T * 64;
    uint d = tid & 31;
    uint r_init = tid >> 5;
    for (int r = int(r_init); r < BM; r += NSG) {
        int s = row0 + r;
        if (s < T) {
            int pos = pos_ids[s];
            float c  = cos_lut[pos * 32 + d];
            float sn = sin_lut[pos * 32 + d];
            float x0 = float(tile[r * 64 + d]);
            float x1 = float(tile[r * 64 + d + 32]);
            dst[s * 64 + d]      = half(x0 * c - x1 * sn);
            dst[s * 64 + d + 32] = half(x1 * c + x0 * sn);
        }
    }
}

kernel void mpp_modernbert_wqkv_rope_varlen_fp16_32(
    device half* A [[buffer(0)]], device half* W [[buffer(1)]],
    device const float* cos_lut [[buffer(2)]], device const float* sin_lut [[buffer(3)]],
    device const int32_t* pos_ids [[buffer(4)]],
    device half* Q [[buffer(5)]], device half* K [[buffer(6)]], device half* V [[buffer(7)]],
    constant int& T [[buffer(8)]], constant int& nh [[buffer(9)]], constant int& H [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half tile[32 * 64]; mpp_modernbert_wqkv_rope_varlen_fp16_impl<32, 4>(A, W, cos_lut, sin_lut, pos_ids, Q, K, V, T, nh, H, tgid, tid, tile); }

kernel void mpp_modernbert_wqkv_rope_varlen_fp16_64(
    device half* A [[buffer(0)]], device half* W [[buffer(1)]],
    device const float* cos_lut [[buffer(2)]], device const float* sin_lut [[buffer(3)]],
    device const int32_t* pos_ids [[buffer(4)]],
    device half* Q [[buffer(5)]], device half* K [[buffer(6)]], device half* V [[buffer(7)]],
    constant int& T [[buffer(8)]], constant int& nh [[buffer(9)]], constant int& H [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half tile[64 * 64]; mpp_modernbert_wqkv_rope_varlen_fp16_impl<64, 4>(A, W, cos_lut, sin_lut, pos_ids, Q, K, V, T, nh, H, tgid, tid, tile); }

kernel void mpp_modernbert_wqkv_rope_varlen_int8_32(
    device half* A [[buffer(0)]], device int8_t* W [[buffer(1)]], device const half* W_sc [[buffer(2)]],
    device const float* cos_lut [[buffer(3)]], device const float* sin_lut [[buffer(4)]],
    device const int32_t* pos_ids [[buffer(5)]],
    device half* Q [[buffer(6)]], device half* K [[buffer(7)]], device half* V [[buffer(8)]],
    constant int& T [[buffer(9)]], constant int& nh [[buffer(10)]], constant int& H [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half tile[32 * 64]; mpp_modernbert_wqkv_rope_varlen_int8_impl<32, 4>(A, W, W_sc, cos_lut, sin_lut, pos_ids, Q, K, V, T, nh, H, tgid, tid, tile); }

kernel void mpp_modernbert_wqkv_rope_varlen_int8_64(
    device half* A [[buffer(0)]], device int8_t* W [[buffer(1)]], device const half* W_sc [[buffer(2)]],
    device const float* cos_lut [[buffer(3)]], device const float* sin_lut [[buffer(4)]],
    device const int32_t* pos_ids [[buffer(5)]],
    device half* Q [[buffer(6)]], device half* K [[buffer(7)]], device half* V [[buffer(8)]],
    constant int& T [[buffer(9)]], constant int& nh [[buffer(10)]], constant int& H [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half tile[64 * 64]; mpp_modernbert_wqkv_rope_varlen_int8_impl<64, 4>(A, W, W_sc, cos_lut, sin_lut, pos_ids, Q, K, V, T, nh, H, tgid, tid, tile); }

// ============================================================================
// 2. Varlen ModernBERT BQ=32, BK=64 Neural Accelerator FlashAttention
//    Dispatch: threadgroups = (num_tiles, nh, 1), tg_size = (128, 1, 1)
// ============================================================================
kernel void mpp_modernbert_fa_varlen_32x64(
    device half* Q                  [[buffer(0)]],
    device half* K                  [[buffer(1)]],
    device half* V                  [[buffer(2)]],
    device half* Out                [[buffer(3)]],
    device const int32_t* cu_seq    [[buffer(4)]],
    device const int32_t* tile_seq  [[buffer(5)]],
    device const int32_t* tile_q0   [[buffer(6)]],
    constant int& T                 [[buffer(7)]],
    constant int& nh                [[buffer(8)]],
    constant int& win_half          [[buffer(9)]],
    constant float& scale           [[buffer(10)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const int D = 64;
    int seq_id = tile_seq[tgid.x];
    int q0     = tile_q0[tgid.x];
    int h      = int(tgid.y);
    int start  = cu_seq[seq_id];
    int S      = cu_seq[seq_id + 1] - start;
    if (q0 >= S || h >= nh) return;

    int head_base = (h * T + start) * D;
    device half* Q_h = Q + head_base;
    device half* K_h = K + head_base;
    device half* V_h = V + head_base;

    auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Q_h, dextents<int32_t, 2>(D, S));
    auto tK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(K_h, dextents<int32_t, 2>(D, S));
    auto tV = tensor<device half, dextents<int32_t, 2>, tensor_inline>(V_h, dextents<int32_t, 2>(D, S));
    auto mQ = tQ.slice(0, q0);

    threadgroup float S_buf[32 * 64];
    threadgroup half  P_buf[32 * 64];
    threadgroup float O_buf[32 * 64];

    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(S_buf, dextents<int32_t, 2>(64, 32));
    auto tP = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(P_buf, dextents<int32_t, 2>(64, 32));
    auto tO = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(O_buf, dextents<int32_t, 2>(64, 32));

    float m_reg[8];
    float l_reg[8];
    #pragma clang loop unroll(full)
    for (int rr = 0; rr < 8; ++rr) {
        int row = int(simd_id) * 8 + rr;
        m_reg[rr] = -INFINITY;
        l_reg[rr] = 0.0f;
        O_buf[row * 64 + lane]      = 0.0f;
        O_buf[row * 64 + lane + 32] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(32, 64, 64, false, true, false);
    constexpr auto pv_desc = matmul2d_descriptor(32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

    int k_start = 0;
    int k_end = S;
    if (win_half > 0) {
        k_start = (q0 > win_half) ? ((q0 - win_half) & ~63) : 0;
        k_end = min(S, q0 + 31 + win_half + 1);
    }

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        auto mK = tK.slice(0, k0);
        auto sT = qk_op.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        qk_op.run(mQ, mK, sT);
        sT.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int rr = 0; rr < 8; ++rr) {
            int row = int(simd_id) * 8 + rr;
            int gq = q0 + row;
            int gk0 = k0 + int(lane);
            int gk1 = gk0 + 32;
            bool v0 = (gq < S) && (gk0 < S) && (win_half == 0 || abs(gq - gk0) <= win_half);
            bool v1 = (gq < S) && (gk1 < S) && (win_half == 0 || abs(gq - gk1) <= win_half);
            float sc0 = v0 ? (S_buf[row * 64 + lane]      * scale) : -INFINITY;
            float sc1 = v1 ? (S_buf[row * 64 + lane + 32] * scale) : -INFINITY;

            float row_max = simd_max(max(sc0, sc1));
            float m_new = max(m_reg[rr], row_max);
            float alpha = (m_reg[rr] == -INFINITY) ? 0.0f : exp(m_reg[rr] - m_new);
            float p0 = v0 ? exp(sc0 - m_new) : 0.0f;
            float p1 = v1 ? exp(sc1 - m_new) : 0.0f;
            float row_sum = simd_sum(p0 + p1);

            l_reg[rr] = l_reg[rr] * alpha + row_sum;
            m_reg[rr] = m_new;
            P_buf[row * 64 + lane]      = half(p0);
            P_buf[row * 64 + lane + 32] = half(p1);

            if (alpha != 1.0f) {
                O_buf[row * 64 + lane]      *= alpha;
                O_buf[row * 64 + lane + 32] *= alpha;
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
            int out_off = ((start + gq) * nh + h) * D;
            Out[out_off + lane]      = half(O_buf[row * 64 + lane] * inv_l);
            Out[out_off + lane + 32] = half(O_buf[row * 64 + lane + 32] * inv_l);
        }
    }
}

// ============================================================================
// 3. Varlen Mean Pool & Row Gather ([CLS])
// ============================================================================
kernel void mean_pool_varlen_fp16(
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
    int start = cu_seq[b];
    int end   = cu_seq[b + 1];
    float acc = 0.0f;
    for (int s = start; s < end; ++s) {
        acc += float(X[uint(s) * H + d]);
    }
    Out[b * H + d] = half(acc / float(end - start));
}

kernel void gather_rows_fp16(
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
    int start = cu_seq[b];
    Out[b * H + d] = X[uint(start) * H + d];
}

// ============================================================================
// 4. Varlen DeBERTa-v3 2-Pass FlashAttention (BQ=32, BK=64)
// ============================================================================
kernel void mpp_deberta_fa_varlen_32x64_2pass(
    device half* Q                  [[buffer(0)]],
    device half* K                  [[buffer(1)]],
    device half* V                  [[buffer(2)]],
    device const half* C2P          [[buffer(3)]],
    device const half* P2C          [[buffer(4)]],
    device const int32_t* bucket_1d [[buffer(5)]],
    device half* Out                [[buffer(6)]],
    device const int32_t* cu_seq    [[buffer(7)]],
    device const int32_t* tile_seq  [[buffer(8)]],
    device const int32_t* tile_q0   [[buffer(9)]],
    constant int& T                 [[buffer(10)]],
    constant int& nh                [[buffer(11)]],
    constant int& bucket_offset     [[buffer(12)]],
    constant int& b_lo              [[buffer(13)]],
    constant int& B_span            [[buffer(14)]],
    constant float& scale           [[buffer(15)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const int D = 64;
    int seq_id = tile_seq[tgid.x];
    int q0     = tile_q0[tgid.x];
    int h      = int(tgid.y);
    int start  = cu_seq[seq_id];
    int S      = cu_seq[seq_id + 1] - start;
    if (q0 >= S || h >= nh) return;

    int head_base = (h * T + start) * D;
    device half* Q_h = Q + head_base;
    device half* K_h = K + head_base;
    device half* V_h = V + head_base;
    device const half* c2p_h = C2P + (h * T + start) * B_span;
    device const half* p2c_h = P2C + (h * T + start) * B_span;

    auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Q_h, dextents<int32_t, 2>(D, S));
    auto tK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(K_h, dextents<int32_t, 2>(D, S));
    auto tV = tensor<device half, dextents<int32_t, 2>, tensor_inline>(V_h, dextents<int32_t, 2>(D, S));
    auto mQ = tQ.slice(0, q0);

    threadgroup float S_buf[32 * 64];
    threadgroup half  P_buf[32 * 64];
    threadgroup float O_buf[32 * 64];

    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(S_buf, dextents<int32_t, 2>(64, 32));
    auto tP = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(P_buf, dextents<int32_t, 2>(64, 32));
    auto tO = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(O_buf, dextents<int32_t, 2>(64, 32));

    float m_reg[8];
    float l_reg[8];
    #pragma clang loop unroll(full)
    for (int rr = 0; rr < 8; ++rr) {
        int row = int(simd_id) * 8 + rr;
        m_reg[rr] = -INFINITY;
        l_reg[rr] = 0.0f;
        O_buf[row * 64 + lane]      = 0.0f;
        O_buf[row * 64 + lane + 32] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(32, 64, 64, false, true, false);
    constexpr auto pv_desc = matmul2d_descriptor(32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

    for (int k0 = 0; k0 < S; k0 += 64) {
        auto mK = tK.slice(0, k0);
        auto sT = qk_op.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        qk_op.run(mQ, mK, sT);
        sT.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int rr = 0; rr < 8; ++rr) {
            int row = int(simd_id) * 8 + rr;
            int gq = q0 + row;
            int gk0 = k0 + int(lane);
            int gk1 = gk0 + 32;
            bool v0 = (gq < S) && (gk0 < S);
            bool v1 = (gq < S) && (gk1 < S);
            float sc0 = -INFINITY;
            float sc1 = -INFINITY;
            if (v0) {
                int b0 = int(bucket_1d[gq - gk0 + bucket_offset]) - b_lo;
                sc0 = (S_buf[row * 64 + lane] + float(c2p_h[gq * B_span + b0]) + float(p2c_h[gk0 * B_span + b0])) * scale;
            }
            if (v1) {
                int b1 = int(bucket_1d[gq - gk1 + bucket_offset]) - b_lo;
                sc1 = (S_buf[row * 64 + lane + 32] + float(c2p_h[gq * B_span + b1]) + float(p2c_h[gk1 * B_span + b1])) * scale;
            }

            float row_max = simd_max(max(sc0, sc1));
            float m_new = max(m_reg[rr], row_max);
            float alpha = (m_reg[rr] == -INFINITY) ? 0.0f : exp(m_reg[rr] - m_new);
            float p0 = v0 ? exp(sc0 - m_new) : 0.0f;
            float p1 = v1 ? exp(sc1 - m_new) : 0.0f;
            float row_sum = simd_sum(p0 + p1);

            l_reg[rr] = l_reg[rr] * alpha + row_sum;
            m_reg[rr] = m_new;
            P_buf[row * 64 + lane]      = half(p0);
            P_buf[row * 64 + lane + 32] = half(p1);

            if (alpha != 1.0f) {
                O_buf[row * 64 + lane]      *= alpha;
                O_buf[row * 64 + lane + 32] *= alpha;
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
            int out_off = ((start + gq) * nh + h) * D;
            Out[out_off + lane]      = half(O_buf[row * 64 + lane] * inv_l);
            Out[out_off + lane + 32] = half(O_buf[row * 64 + lane + 32] * inv_l);
        }
    }
}

// ============================================================================
// 5. Varlen DeBERTa-v3 Layer 11 [CLS]-Only Disentangled Attention (1 sg / seq)
//    Q_cls: [B, nh * 64] (token-major), K, V: [nh, T, 64] (head-major)
//    Out:   [B, nh * 64] (token-major)
//    Dispatch: threadgroups = (B, nh, 1), tg_size = (32, 1, 1)
// ============================================================================
kernel void deberta_cls_attn_varlen_d64_fp16(
    device const half* Q_cls        [[buffer(0)]],
    device const half* K            [[buffer(1)]],
    device const half* V            [[buffer(2)]],
    device const half* pos_K        [[buffer(3)]],
    device const half* pos_Q        [[buffer(4)]],
    device const int32_t* bucket_1d [[buffer(5)]],
    device const int32_t* cu_seq    [[buffer(6)]],
    device half* Out                [[buffer(7)]],
    constant int& B                 [[buffer(8)]],
    constant int& T                 [[buffer(9)]],
    constant int& nh                [[buffer(10)]],
    constant int& bucket_offset     [[buffer(11)]],
    constant float& scale           [[buffer(12)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]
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
    device const half* pK_h = pos_K + h * 512 * 64;
    device const half* pQ_h = pos_Q + h * 512 * 64;

    float m = -INFINITY;
    float l = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    for (int k = 0; k < S; ++k) {
        int b_idx = int(bucket_1d[-k + bucket_offset]);
        int k_off = k * 64;
        int p_off = b_idx * 64;

        float k0 = float(K_h[k_off + lane]);
        float k1 = float(K_h[k_off + lane + 32]);
        float pk0 = float(pK_h[p_off + lane]);
        float pk1 = float(pK_h[p_off + lane + 32]);
        float pq0 = float(pQ_h[p_off + lane]);
        float pq1 = float(pQ_h[p_off + lane + 32]);

        float dot = q0 * (k0 + pk0) + k0 * pq0 + q1 * (k1 + pk1) + k1 * pq1;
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
