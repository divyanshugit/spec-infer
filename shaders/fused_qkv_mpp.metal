#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// V3 FUSED Wqkv + RoPE + Head-Major Q/K/V Scatter (ModernBERT, head_dim = 64)
//   Since head_dim == 64 == BN, each threadgroup column tgid.x in [0, 3*nh)
//   produces EXACTLY ONE COMPLETE HEAD [BM, 64] of Q, K, or V!
//   - V (tgid.x >= 2*nh): direct hardware cooperative_tensor store to V[h, S, 64]!
//   - Q, K: 4KB/8KB threadgroup tile -> vectorized RoPE LUT -> direct store to Q/K[h, S, 64]!
//   Eliminates buf_qkv DRAM write+read AND 22 separate RoPE kernel launches!
// ============================================================================
template <int BM, int NSG>
inline void mpp_modernbert_wqkv_rope_fp16_impl(
    device half* A_ptr,
    device half* W_ptr,        // [3*H, H]
    device const float* cos_lut,
    device const float* sin_lut,
    device half* Q_ptr,        // [nh, S, 64]
    device half* K_ptr,        // [nh, S, 64]
    device half* V_ptr,        // [nh, S, 64]
    int S, int nh, int H,
    uint2 tgid,
    uint tid,
    threadgroup half* tile
) {
    int col_block = int(tgid.x);
    int part = col_block / nh; // 0=Q, 1=K, 2=V
    int h = col_block - part * nh;
    int row0 = int(tgid.y) * BM;
    int col0 = col_block * 64;

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(H, S));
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
        auto Vh = tensor<device half, dextents<int32_t, 2>, tensor_inline>(V_ptr + h * S * 64, dextents<int32_t, 2>(64, S));
        outT.store(Vh.slice(0, row0));
        return;
    }

    auto tTile = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(tile, dextents<int32_t, 2>(64, BM));
    outT.store(tTile);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* dst = ((part == 0) ? Q_ptr : K_ptr) + h * S * 64;
    uint d = tid & 31;
    uint r_init = tid >> 5;
    for (int r = int(r_init); r < BM; r += NSG) {
        int s = row0 + r;
        if (s < S) {
            float c  = cos_lut[s * 32 + d];
            float sn = sin_lut[s * 32 + d];
            float x0 = float(tile[r * 64 + d]);
            float x1 = float(tile[r * 64 + d + 32]);
            dst[s * 64 + d]      = half(x0 * c - x1 * sn);
            dst[s * 64 + d + 32] = half(x1 * c + x0 * sn);
        }
    }
}

template <int BM, int NSG>
inline void mpp_modernbert_wqkv_rope_int8_impl(
    device half* A_ptr,
    device int8_t* W_ptr,      // [3*H, H]
    device const half* W_sc,   // [3*H]
    device const float* cos_lut,
    device const float* sin_lut,
    device half* Q_ptr,
    device half* K_ptr,
    device half* V_ptr,
    int S, int nh, int H,
    uint2 tgid,
    uint tid,
    threadgroup half* tile
) {
    int col_block = int(tgid.x);
    int part = col_block / nh;
    int h = col_block - part * nh;
    int row0 = int(tgid.y) * BM;
    int col0 = col_block * 64;

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(H, S));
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
        auto Vh = tensor<device half, dextents<int32_t, 2>, tensor_inline>(V_ptr + h * S * 64, dextents<int32_t, 2>(64, S));
        outT.store(Vh.slice(0, row0));
        return;
    }

    auto tTile = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(tile, dextents<int32_t, 2>(64, BM));
    outT.store(tTile);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half* dst = ((part == 0) ? Q_ptr : K_ptr) + h * S * 64;
    uint d = tid & 31;
    uint r_init = tid >> 5;
    for (int r = int(r_init); r < BM; r += NSG) {
        int s = row0 + r;
        if (s < S) {
            float c  = cos_lut[s * 32 + d];
            float sn = sin_lut[s * 32 + d];
            float x0 = float(tile[r * 64 + d]);
            float x1 = float(tile[r * 64 + d + 32]);
            dst[s * 64 + d]      = half(x0 * c - x1 * sn);
            dst[s * 64 + d + 32] = half(x1 * c + x0 * sn);
        }
    }
}

template <int BM, int NSG>
inline void mpp_deberta_wqkv_split_fp16_impl(
    device half* A_ptr,
    device half* W_ptr,
    device const half* bias,
    device half* out0_ptr,
    device half* out1_ptr,
    device half* out2_ptr,
    int S, int nh, int H, int num_parts,
    uint2 tgid
) {
    int col_block = int(tgid.x);
    int part = col_block / nh;
    int h = col_block - part * nh;
    int row0 = int(tgid.y) * BM;
    int col0 = col_block * 64;

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(H, S));
    auto W = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W_ptr, dextents<int32_t, 2>(H, num_parts * H));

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
            outT[i] = half(cT[i] + float(bias[gn]));
        }
    }

    device half* dst_base = (part == 0) ? out0_ptr : ((part == 1) ? out1_ptr : out2_ptr);
    auto dst = tensor<device half, dextents<int32_t, 2>, tensor_inline>(dst_base + h * S * 64, dextents<int32_t, 2>(64, S));
    outT.store(dst.slice(0, row0));
}

template <int BM, int NSG>
inline void mpp_deberta_wqkv_split_int8_impl(
    device half* A_ptr,
    device int8_t* W_ptr,
    device const half* W_sc,
    device const half* bias,
    device half* out0_ptr,
    device half* out1_ptr,
    device half* out2_ptr,
    int S, int nh, int H, int num_parts,
    uint2 tgid
) {
    int col_block = int(tgid.x);
    int part = col_block / nh;
    int h = col_block - part * nh;
    int row0 = int(tgid.y) * BM;
    int col0 = col_block * 64;

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(H, S));
    auto W = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_ptr, dextents<int32_t, 2>(H, num_parts * H));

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
            outT[i] = half(cT[i] * float(W_sc[gn]) + float(bias[gn]));
        }
    }

    device half* dst_base = (part == 0) ? out0_ptr : ((part == 1) ? out1_ptr : out2_ptr);
    auto dst = tensor<device half, dextents<int32_t, 2>, tensor_inline>(dst_base + h * S * 64, dextents<int32_t, 2>(64, S));
    outT.store(dst.slice(0, row0));
}

// ============================================================================
// Exported Compute Kernels (16/2sg, 32/4sg, 64/4sg)
// ============================================================================
kernel void mpp_modernbert_wqkv_rope_fp16_16(
    device half* A [[buffer(0)]], device half* W [[buffer(1)]],
    device const float* cos_lut [[buffer(2)]], device const float* sin_lut [[buffer(3)]],
    device half* Q [[buffer(4)]], device half* K [[buffer(5)]], device half* V [[buffer(6)]],
    constant int& S [[buffer(7)]], constant int& nh [[buffer(8)]], constant int& H [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half tile[16 * 64]; mpp_modernbert_wqkv_rope_fp16_impl<16, 2>(A, W, cos_lut, sin_lut, Q, K, V, S, nh, H, tgid, tid, tile); }

kernel void mpp_modernbert_wqkv_rope_fp16_32(
    device half* A [[buffer(0)]], device half* W [[buffer(1)]],
    device const float* cos_lut [[buffer(2)]], device const float* sin_lut [[buffer(3)]],
    device half* Q [[buffer(4)]], device half* K [[buffer(5)]], device half* V [[buffer(6)]],
    constant int& S [[buffer(7)]], constant int& nh [[buffer(8)]], constant int& H [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half tile[32 * 64]; mpp_modernbert_wqkv_rope_fp16_impl<32, 4>(A, W, cos_lut, sin_lut, Q, K, V, S, nh, H, tgid, tid, tile); }

kernel void mpp_modernbert_wqkv_rope_fp16_64(
    device half* A [[buffer(0)]], device half* W [[buffer(1)]],
    device const float* cos_lut [[buffer(2)]], device const float* sin_lut [[buffer(3)]],
    device half* Q [[buffer(4)]], device half* K [[buffer(5)]], device half* V [[buffer(6)]],
    constant int& S [[buffer(7)]], constant int& nh [[buffer(8)]], constant int& H [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half tile[64 * 64]; mpp_modernbert_wqkv_rope_fp16_impl<64, 4>(A, W, cos_lut, sin_lut, Q, K, V, S, nh, H, tgid, tid, tile); }

kernel void mpp_modernbert_wqkv_rope_int8_16(
    device half* A [[buffer(0)]], device int8_t* W [[buffer(1)]], device const half* W_sc [[buffer(2)]],
    device const float* cos_lut [[buffer(3)]], device const float* sin_lut [[buffer(4)]],
    device half* Q [[buffer(5)]], device half* K [[buffer(6)]], device half* V [[buffer(7)]],
    constant int& S [[buffer(8)]], constant int& nh [[buffer(9)]], constant int& H [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half tile[16 * 64]; mpp_modernbert_wqkv_rope_int8_impl<16, 2>(A, W, W_sc, cos_lut, sin_lut, Q, K, V, S, nh, H, tgid, tid, tile); }

kernel void mpp_modernbert_wqkv_rope_int8_32(
    device half* A [[buffer(0)]], device int8_t* W [[buffer(1)]], device const half* W_sc [[buffer(2)]],
    device const float* cos_lut [[buffer(3)]], device const float* sin_lut [[buffer(4)]],
    device half* Q [[buffer(5)]], device half* K [[buffer(6)]], device half* V [[buffer(7)]],
    constant int& S [[buffer(8)]], constant int& nh [[buffer(9)]], constant int& H [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half tile[32 * 64]; mpp_modernbert_wqkv_rope_int8_impl<32, 4>(A, W, W_sc, cos_lut, sin_lut, Q, K, V, S, nh, H, tgid, tid, tile); }

kernel void mpp_modernbert_wqkv_rope_int8_64(
    device half* A [[buffer(0)]], device int8_t* W [[buffer(1)]], device const half* W_sc [[buffer(2)]],
    device const float* cos_lut [[buffer(3)]], device const float* sin_lut [[buffer(4)]],
    device half* Q [[buffer(5)]], device half* K [[buffer(6)]], device half* V [[buffer(7)]],
    constant int& S [[buffer(8)]], constant int& nh [[buffer(9)]], constant int& H [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup half tile[64 * 64]; mpp_modernbert_wqkv_rope_int8_impl<64, 4>(A, W, W_sc, cos_lut, sin_lut, Q, K, V, S, nh, H, tgid, tid, tile); }

kernel void mpp_deberta_wqkv_split_fp16_16(
    device half* A [[buffer(0)]], device half* W [[buffer(1)]], device const half* bias [[buffer(2)]],
    device half* o0 [[buffer(3)]], device half* o1 [[buffer(4)]], device half* o2 [[buffer(5)]],
    constant int& S [[buffer(6)]], constant int& nh [[buffer(7)]], constant int& H [[buffer(8)]], constant int& np [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_deberta_wqkv_split_fp16_impl<16, 2>(A, W, bias, o0, o1, o2, S, nh, H, np, tgid); }

kernel void mpp_deberta_wqkv_split_fp16_32(
    device half* A [[buffer(0)]], device half* W [[buffer(1)]], device const half* bias [[buffer(2)]],
    device half* o0 [[buffer(3)]], device half* o1 [[buffer(4)]], device half* o2 [[buffer(5)]],
    constant int& S [[buffer(6)]], constant int& nh [[buffer(7)]], constant int& H [[buffer(8)]], constant int& np [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_deberta_wqkv_split_fp16_impl<32, 4>(A, W, bias, o0, o1, o2, S, nh, H, np, tgid); }

kernel void mpp_deberta_wqkv_split_fp16_64(
    device half* A [[buffer(0)]], device half* W [[buffer(1)]], device const half* bias [[buffer(2)]],
    device half* o0 [[buffer(3)]], device half* o1 [[buffer(4)]], device half* o2 [[buffer(5)]],
    constant int& S [[buffer(6)]], constant int& nh [[buffer(7)]], constant int& H [[buffer(8)]], constant int& np [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_deberta_wqkv_split_fp16_impl<64, 4>(A, W, bias, o0, o1, o2, S, nh, H, np, tgid); }

kernel void mpp_deberta_wqkv_split_int8_16(
    device half* A [[buffer(0)]], device int8_t* W [[buffer(1)]], device const half* W_sc [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    device half* o0 [[buffer(4)]], device half* o1 [[buffer(5)]], device half* o2 [[buffer(6)]],
    constant int& S [[buffer(7)]], constant int& nh [[buffer(8)]], constant int& H [[buffer(9)]], constant int& np [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_deberta_wqkv_split_int8_impl<16, 2>(A, W, W_sc, bias, o0, o1, o2, S, nh, H, np, tgid); }

kernel void mpp_deberta_wqkv_split_int8_32(
    device half* A [[buffer(0)]], device int8_t* W [[buffer(1)]], device const half* W_sc [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    device half* o0 [[buffer(4)]], device half* o1 [[buffer(5)]], device half* o2 [[buffer(6)]],
    constant int& S [[buffer(7)]], constant int& nh [[buffer(8)]], constant int& H [[buffer(9)]], constant int& np [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_deberta_wqkv_split_int8_impl<32, 4>(A, W, W_sc, bias, o0, o1, o2, S, nh, H, np, tgid); }

kernel void mpp_deberta_wqkv_split_int8_64(
    device half* A [[buffer(0)]], device int8_t* W [[buffer(1)]], device const half* W_sc [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    device half* o0 [[buffer(4)]], device half* o1 [[buffer(5)]], device half* o2 [[buffer(6)]],
    constant int& S [[buffer(7)]], constant int& nh [[buffer(8)]], constant int& H [[buffer(9)]], constant int& np [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_deberta_wqkv_split_int8_impl<64, 4>(A, W, W_sc, bias, o0, o1, o2, S, nh, H, np, tgid); }
