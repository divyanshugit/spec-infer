#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float mpp_gelu_exact(float x) {
    float z = fabs(x) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float erf_abs = 1.0f - poly * exp(-z * z);
    float erf_val = (x >= 0.0f) ? erf_abs : -erf_abs;
    return 0.5f * x * (1.0f + erf_val);
}

// ============================================================================
// V3 M5 Pro Neural Accelerator FP16 GEMM (no redundant zero-init; mode::multiply)
// ============================================================================
template <int BM, int BN, int NSG>
inline void mpp_gemm_fp16_impl(
    device half* A_ptr,
    device half* B_ptr,
    device const half* bias,
    device half* residual_ptr,
    device half* C_ptr,
    int M, int N, int K,
    uint epilogue,
    uint2 tgid
) {
    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(K, M));
    auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B_ptr, dextents<int32_t, 2>(K, N));
    auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(N, M));

    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    int row0 = int(tgid.y) * BM;
    int col0 = int(tgid.x) * BN;
    auto mA = A.slice(0, row0);
    auto mB = B.slice(0, col0);
    auto mC = C.slice(col0, row0);

    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);

    auto outT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    if (epilogue == 0) {
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) outT[i] = half(cT[i]);
        }
    } else if (epilogue == 1) {
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int gn = col0 + int(idx[0]);
                outT[i] = half(cT[i] + ((gn < N) ? float(bias[gn]) : 0.0f));
            }
        }
    } else if (epilogue == 2) {
        auto R = tensor<device half, dextents<int32_t, 2>, tensor_inline>(residual_ptr, dextents<int32_t, 2>(N, M));
        auto mR = R.slice(col0, row0);
        outT.load(mR);
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) outT[i] = half(cT[i] + float(outT[i]));
        }
    } else if (epilogue == 3) {
        auto R = tensor<device half, dextents<int32_t, 2>, tensor_inline>(residual_ptr, dextents<int32_t, 2>(N, M));
        auto mR = R.slice(col0, row0);
        outT.load(mR);
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int gn = col0 + int(idx[0]);
                float bv = (gn < N) ? float(bias[gn]) : 0.0f;
                outT[i] = half(cT[i] + bv + float(outT[i]));
            }
        }
    } else if (epilogue == 4) {
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                int gn = col0 + int(idx[0]);
                float bv = (gn < N) ? float(bias[gn]) : 0.0f;
                outT[i] = half(mpp_gelu_exact(cT[i] + bv));
            }
        }
    }
    outT.store(mC);
}

// ============================================================================
// V3 M5 Pro Neural Accelerator Hardware Mixed-Precision FP16 x INT8 GEMM
// ============================================================================
template <int BM, int BN, int NSG>
inline void mpp_gemm_int8_impl(
    device half* A_ptr,
    device int8_t* B_ptr,
    device const half* B_scale,
    device const half* bias,
    device half* residual_ptr,
    device half* C_ptr,
    int M, int N, int K,
    uint epilogue,
    uint2 tgid
) {
    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(K, M));
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(B_ptr, dextents<int32_t, 2>(K, N));
    auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(N, M));

    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    int row0 = int(tgid.y) * BM;
    int col0 = int(tgid.x) * BN;
    auto mA = A.slice(0, row0);
    auto mB = B.slice(0, col0);
    auto mC = C.slice(col0, row0);

    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);

    auto outT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    if (epilogue == 2 || epilogue == 3) {
        auto R = tensor<device half, dextents<int32_t, 2>, tensor_inline>(residual_ptr, dextents<int32_t, 2>(N, M));
        auto mR = R.slice(col0, row0);
        outT.load(mR);
    }

    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int gn = col0 + int(idx[0]);
            float sc = (gn < N) ? float(B_scale[gn]) : 0.0f;
            float val = cT[i] * sc;
            if (epilogue == 1) {
                val += (gn < N) ? float(bias[gn]) : 0.0f;
            } else if (epilogue == 2) {
                val += float(outT[i]);
            } else if (epilogue == 3) {
                val += ((gn < N) ? float(bias[gn]) : 0.0f) + float(outT[i]);
            } else if (epilogue == 4) {
                val = mpp_gelu_exact(val + ((gn < N) ? float(bias[gn]) : 0.0f));
            }
            outT[i] = half(val);
        }
    }
    outT.store(mC);
}

// ============================================================================
// V3 FUSED Wi + GeGLU on M5 Pro Neural Accelerator
// ============================================================================
template <int BM, int BN, int NSG>
inline void mpp_gemm_geglu_fp16_impl(
    device half* A_ptr,
    device half* W_ptr,
    device half* C_ptr,
    int M, int I, int K,
    uint2 tgid
) {
    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(K, M));
    auto W = tensor<device half, dextents<int32_t, 2>, tensor_inline>(W_ptr, dextents<int32_t, 2>(K, 2 * I));
    auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(I, M));

    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    int row0 = int(tgid.y) * BM;
    int col0 = int(tgid.x) * BN;
    auto mA = A.slice(0, row0);
    auto mWu = W.slice(0, col0);
    auto mWg = W.slice(0, I + col0);
    auto mC = C.slice(col0, row0);

    auto uT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mWu), float>();
    auto gT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mWg), float>();
    op.run(mA, mWu, uT);
    op.run(mA, mWg, gT);

    auto outT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mWu), half>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < uT.get_capacity(); ++i) {
        if (uT.is_valid_element(i)) {
            outT[i] = half(mpp_gelu_exact(uT[i]) * gT[i]);
        }
    }
    outT.store(mC);
}

template <int BM, int BN, int NSG>
inline void mpp_gemm_geglu_int8_impl(
    device half* A_ptr,
    device int8_t* W_ptr,
    device const half* W_sc,
    device half* C_ptr,
    int M, int I, int K,
    uint2 tgid
) {
    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_ptr, dextents<int32_t, 2>(K, M));
    auto W = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(W_ptr, dextents<int32_t, 2>(K, 2 * I));
    auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(C_ptr, dextents<int32_t, 2>(I, M));

    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    int row0 = int(tgid.y) * BM;
    int col0 = int(tgid.x) * BN;
    auto mA = A.slice(0, row0);
    auto mWu = W.slice(0, col0);
    auto mWg = W.slice(0, I + col0);
    auto mC = C.slice(col0, row0);

    auto uT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mWu), float>();
    auto gT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mWg), float>();
    op.run(mA, mWu, uT);
    op.run(mA, mWg, gT);

    auto outT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mWu), half>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < uT.get_capacity(); ++i) {
        if (uT.is_valid_element(i)) {
            auto idx = uT.get_multidimensional_index(i);
            int gn = col0 + int(idx[0]);
            float su = (gn < I) ? float(W_sc[gn]) : 0.0f;
            float sg = (gn < I) ? float(W_sc[I + gn]) : 0.0f;
            outT[i] = half(mpp_gelu_exact(uT[i] * su) * (gT[i] * sg));
        }
    }
    outT.store(mC);
}

// ============================================================================
// Exported Compute Kernels (Shape-Specialized: 16x32, 32x64, 64x64, 64x128)
// ============================================================================
kernel void mpp_gemm_fp16_16x32(
    device half* A [[buffer(0)]], device half* B [[buffer(1)]],
    device const half* bias [[buffer(2)]], device half* residual [[buffer(3)]],
    device half* C [[buffer(4)]],
    constant int& M [[buffer(5)]], constant int& N [[buffer(6)]],
    constant int& K [[buffer(7)]], constant uint& epilogue [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_fp16_impl<16, 32, 2>(A, B, bias, residual, C, M, N, K, epilogue, tgid); }

kernel void mpp_gemm_fp16_32x64(
    device half* A [[buffer(0)]], device half* B [[buffer(1)]],
    device const half* bias [[buffer(2)]], device half* residual [[buffer(3)]],
    device half* C [[buffer(4)]],
    constant int& M [[buffer(5)]], constant int& N [[buffer(6)]],
    constant int& K [[buffer(7)]], constant uint& epilogue [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_fp16_impl<32, 64, 4>(A, B, bias, residual, C, M, N, K, epilogue, tgid); }

kernel void mpp_gemm_fp16_64x64(
    device half* A [[buffer(0)]], device half* B [[buffer(1)]],
    device const half* bias [[buffer(2)]], device half* residual [[buffer(3)]],
    device half* C [[buffer(4)]],
    constant int& M [[buffer(5)]], constant int& N [[buffer(6)]],
    constant int& K [[buffer(7)]], constant uint& epilogue [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_fp16_impl<64, 64, 4>(A, B, bias, residual, C, M, N, K, epilogue, tgid); }

kernel void mpp_gemm_fp16_64x128(
    device half* A [[buffer(0)]], device half* B [[buffer(1)]],
    device const half* bias [[buffer(2)]], device half* residual [[buffer(3)]],
    device half* C [[buffer(4)]],
    constant int& M [[buffer(5)]], constant int& N [[buffer(6)]],
    constant int& K [[buffer(7)]], constant uint& epilogue [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_fp16_impl<64, 128, 4>(A, B, bias, residual, C, M, N, K, epilogue, tgid); }

kernel void mpp_gemm_int8_16x32(
    device half* A [[buffer(0)]], device int8_t* B [[buffer(1)]],
    device const half* B_scale [[buffer(2)]], device const half* bias [[buffer(3)]],
    device half* residual [[buffer(4)]], device half* C [[buffer(5)]],
    constant int& M [[buffer(6)]], constant int& N [[buffer(7)]],
    constant int& K [[buffer(8)]], constant uint& epilogue [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_int8_impl<16, 32, 2>(A, B, B_scale, bias, residual, C, M, N, K, epilogue, tgid); }

kernel void mpp_gemm_int8_32x64(
    device half* A [[buffer(0)]], device int8_t* B [[buffer(1)]],
    device const half* B_scale [[buffer(2)]], device const half* bias [[buffer(3)]],
    device half* residual [[buffer(4)]], device half* C [[buffer(5)]],
    constant int& M [[buffer(6)]], constant int& N [[buffer(7)]],
    constant int& K [[buffer(8)]], constant uint& epilogue [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_int8_impl<32, 64, 4>(A, B, B_scale, bias, residual, C, M, N, K, epilogue, tgid); }

kernel void mpp_gemm_int8_64x64(
    device half* A [[buffer(0)]], device int8_t* B [[buffer(1)]],
    device const half* B_scale [[buffer(2)]], device const half* bias [[buffer(3)]],
    device half* residual [[buffer(4)]], device half* C [[buffer(5)]],
    constant int& M [[buffer(6)]], constant int& N [[buffer(7)]],
    constant int& K [[buffer(8)]], constant uint& epilogue [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_int8_impl<64, 64, 4>(A, B, B_scale, bias, residual, C, M, N, K, epilogue, tgid); }

kernel void mpp_gemm_int8_64x128(
    device half* A [[buffer(0)]], device int8_t* B [[buffer(1)]],
    device const half* B_scale [[buffer(2)]], device const half* bias [[buffer(3)]],
    device half* residual [[buffer(4)]], device half* C [[buffer(5)]],
    constant int& M [[buffer(6)]], constant int& N [[buffer(7)]],
    constant int& K [[buffer(8)]], constant uint& epilogue [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_int8_impl<64, 128, 4>(A, B, B_scale, bias, residual, C, M, N, K, epilogue, tgid); }

kernel void mpp_gemm_geglu_fp16_16x32(
    device half* A [[buffer(0)]], device half* W [[buffer(1)]], device half* C [[buffer(2)]],
    constant int& M [[buffer(3)]], constant int& I [[buffer(4)]], constant int& K [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_geglu_fp16_impl<16, 32, 2>(A, W, C, M, I, K, tgid); }

kernel void mpp_gemm_geglu_fp16_32x64(
    device half* A [[buffer(0)]], device half* W [[buffer(1)]], device half* C [[buffer(2)]],
    constant int& M [[buffer(3)]], constant int& I [[buffer(4)]], constant int& K [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_geglu_fp16_impl<32, 64, 4>(A, W, C, M, I, K, tgid); }

kernel void mpp_gemm_geglu_fp16_64x64(
    device half* A [[buffer(0)]], device half* W [[buffer(1)]], device half* C [[buffer(2)]],
    constant int& M [[buffer(3)]], constant int& I [[buffer(4)]], constant int& K [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_geglu_fp16_impl<64, 64, 4>(A, W, C, M, I, K, tgid); }

kernel void mpp_gemm_geglu_int8_16x32(
    device half* A [[buffer(0)]], device int8_t* W [[buffer(1)]],
    device const half* W_scale [[buffer(2)]], device half* C [[buffer(3)]],
    constant int& M [[buffer(4)]], constant int& I [[buffer(5)]], constant int& K [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_geglu_int8_impl<16, 32, 2>(A, W, W_scale, C, M, I, K, tgid); }

kernel void mpp_gemm_geglu_int8_32x64(
    device half* A [[buffer(0)]], device int8_t* W [[buffer(1)]],
    device const half* W_scale [[buffer(2)]], device half* C [[buffer(3)]],
    constant int& M [[buffer(4)]], constant int& I [[buffer(5)]], constant int& K [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_geglu_int8_impl<32, 64, 4>(A, W, W_scale, C, M, I, K, tgid); }

kernel void mpp_gemm_geglu_int8_64x64(
    device half* A [[buffer(0)]], device int8_t* W [[buffer(1)]],
    device const half* W_scale [[buffer(2)]], device half* C [[buffer(3)]],
    constant int& M [[buffer(4)]], constant int& I [[buffer(5)]], constant int& K [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) { mpp_gemm_geglu_int8_impl<64, 64, 4>(A, W, W_scale, C, M, I, K, tgid); }
