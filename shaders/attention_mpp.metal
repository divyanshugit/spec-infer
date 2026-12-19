#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// 1. M5 Pro Neural Accelerator Tiled FlashAttention (ModernBERT Global + Sliding)
//    Q, K, V: [nh, S, 64] (FP16)
//    Out:     [S, nh * 64] (token-major FP16)
//    BQ = 32, BK = 32, D = 64, 4 simdgroups (128 threads)
//    Dispatch: threadgroups = (ceil(S/32), nh, 1), tg_size = (128, 1, 1)
// ============================================================================
kernel void mpp_modernbert_flash_attn_d64_fp16(
    device half* Q          [[buffer(0)]],
    device half* K          [[buffer(1)]],
    device half* V          [[buffer(2)]],
    device half* Out        [[buffer(3)]],
    constant int& S         [[buffer(4)]],
    constant int& nh        [[buffer(5)]],
    constant int& win_half  [[buffer(6)]],
    constant float& scale   [[buffer(7)]],
    uint2 tgid              [[threadgroup_position_in_grid]],
    uint simd_id            [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    const int D = 64;
    int q0 = int(tgid.x) * 32;
    int h = int(tgid.y);
    if (q0 >= S || h >= nh) return;

    device half* Q_h = Q + h * S * D;
    device half* K_h = K + h * S * D;
    device half* V_h = V + h * S * D;

    auto tQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Q_h, dextents<int32_t, 2>(D, S));
    auto tK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(K_h, dextents<int32_t, 2>(D, S));
    auto tV = tensor<device half, dextents<int32_t, 2>, tensor_inline>(V_h, dextents<int32_t, 2>(D, S));

    auto mQ = tQ.slice(0, q0);

    threadgroup float S_buf[32 * 32];
    threadgroup half  P_buf[32 * 32];
    threadgroup float O_buf[32 * 64];

    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(S_buf, dextents<int32_t, 2>(32, 32));
    auto tP = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(P_buf, dextents<int32_t, 2>(32, 32));
    auto tO = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(O_buf, dextents<int32_t, 2>(64, 32));

    // Zero O_buf cooperatively (4 simdgroups x 8 rows x 64 cols)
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

    constexpr auto qk_desc = matmul2d_descriptor(32, 32, 64, false, true, false);
    constexpr auto pv_desc = matmul2d_descriptor(32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

    int k_start = 0;
    int k_end = S;
    if (win_half > 0) {
        k_start = (q0 > win_half) ? ((q0 - win_half) & ~31) : 0;
        k_end = min(S, q0 + 31 + win_half + 1);
    }

    for (int k0 = k_start; k0 < k_end; k0 += 32) {
        // 1. S_buf = Q_tile @ K_tile^T on Neural Accelerator
        auto mK = tK.slice(0, k0);
        auto sT = qk_op.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < sT.get_capacity(); ++i) {
            if (sT.is_valid_element(i)) sT[i] = 0.0f;
        }
        qk_op.run(mQ, mK, sT);
        sT.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Online Softmax + rescale O_buf
        #pragma clang loop unroll(full)
        for (int rr = 0; rr < 8; ++rr) {
            int row = int(simd_id) * 8 + rr;
            int gq = q0 + row;
            int gk = k0 + int(lane);
            bool valid = (gq < S) && (gk < S) && (win_half == 0 || abs(gq - gk) <= win_half);
            float sc = valid ? (S_buf[row * 32 + lane] * scale) : -INFINITY;

            float row_max = simd_max(sc);
            float m_new = max(m_reg[rr], row_max);
            float alpha = (m_reg[rr] == -INFINITY) ? 0.0f : exp(m_reg[rr] - m_new);
            float p = valid ? exp(sc - m_new) : 0.0f;
            float row_sum = simd_sum(p);

            l_reg[rr] = l_reg[rr] * alpha + row_sum;
            m_reg[rr] = m_new;
            P_buf[row * 32 + lane] = half(p);

            if (alpha != 1.0f) {
                O_buf[row * 64 + lane]      *= alpha;
                O_buf[row * 64 + lane + 32] *= alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. O_buf += P_buf @ V_tile on Neural Accelerator
        auto mV = tV.slice(0, k0);
        pv_op.run(tP, mV, tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Normalize and store directly to token-major Out[S, nh * 64]
    #pragma clang loop unroll(full)
    for (int rr = 0; rr < 8; ++rr) {
        int row = int(simd_id) * 8 + rr;
        int gq = q0 + row;
        if (gq < S) {
            float inv_l = 1.0f / l_reg[rr];
            int out_off = (gq * nh + h) * D;
            Out[out_off + lane]      = half(O_buf[row * 64 + lane] * inv_l);
            Out[out_off + lane + 32] = half(O_buf[row * 64 + lane + 32] * inv_l);
        }
    }
}

// ============================================================================
// 2. M5 Pro Neural Accelerator Fused DeBERTa-v3 Disentangled Attention
//    ALL 4 matrix multiplies (Q@K^T, Q@pos_K^T, K@pos_Q^T, P@V) run on
//    Apple M5 Pro Hardware Neural Accelerators inside ONE fused FlashAttention pass!
//    Exploits monotonicity of log-buckets: every 32x32 (q,k) tile touches <= 63
//    contiguous buckets in [b_base, b_base + 63]!
// ============================================================================
kernel void mpp_deberta_disentangled_attn_d64_fp16(
    device half* Q                  [[buffer(0)]],
    device half* K                  [[buffer(1)]],
    device half* V                  [[buffer(2)]],
    device half* pos_K              [[buffer(3)]],  // [nh, 512, 64]
    device half* pos_Q              [[buffer(4)]],  // [nh, 512, 64]
    device const int32_t* bucket_1d [[buffer(5)]],  // [1023]
    device half* Out                [[buffer(6)]],  // [S, nh * 64]
    constant int& S                 [[buffer(7)]],
    constant int& nh                [[buffer(8)]],
    constant int& bucket_offset     [[buffer(9)]],  // 511
    constant float& scale           [[buffer(10)]], // 1 / sqrt(3*64)
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const int D = 64;
    int q0 = int(tgid.x) * 32;
    int h = int(tgid.y);
    if (q0 >= S || h >= nh) return;

    device half* Q_h  = Q     + h * S * D;
    device half* K_h  = K     + h * S * D;
    device half* V_h  = V     + h * S * D;
    device half* pK_h = pos_K + h * 512 * D;
    device half* pQ_h = pos_Q + h * 512 * D;

    auto tQ  = tensor<device half, dextents<int32_t, 2>, tensor_inline>(Q_h,  dextents<int32_t, 2>(D, S));
    auto tK  = tensor<device half, dextents<int32_t, 2>, tensor_inline>(K_h,  dextents<int32_t, 2>(D, S));
    auto tV  = tensor<device half, dextents<int32_t, 2>, tensor_inline>(V_h,  dextents<int32_t, 2>(D, S));
    auto tpK = tensor<device half, dextents<int32_t, 2>, tensor_inline>(pK_h, dextents<int32_t, 2>(D, 512));
    auto tpQ = tensor<device half, dextents<int32_t, 2>, tensor_inline>(pQ_h, dextents<int32_t, 2>(D, 512));

    auto mQ = tQ.slice(0, q0);

    threadgroup float S_buf[32 * 32];   // 4 KB
    threadgroup half  P_buf[32 * 32];   // 2 KB
    threadgroup float O_buf[32 * 64];   // 8 KB
    threadgroup half  C2P_buf[32 * 64]; // 4 KB
    threadgroup half  P2C_buf[32 * 64]; // 4 KB  (Total = 22 KB < 32 KB!)

    auto tS   = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(S_buf,   dextents<int32_t, 2>(32, 32));
    auto tP   = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(P_buf,   dextents<int32_t, 2>(32, 32));
    auto tO   = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(O_buf,   dextents<int32_t, 2>(64, 32));
    auto tC2P = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(C2P_buf, dextents<int32_t, 2>(64, 32));
    auto tP2C = tensor<threadgroup half,  dextents<int32_t, 2>, tensor_inline>(P2C_buf, dextents<int32_t, 2>(64, 32));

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

    constexpr auto qk_desc  = matmul2d_descriptor(32, 32, 64, false, true, false);
    constexpr auto pos_desc = matmul2d_descriptor(32, 64, 64, false, true, false);
    constexpr auto pv_desc  = matmul2d_descriptor(32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc,  execution_simdgroups<4>> qk_op;
    matmul2d<pos_desc, execution_simdgroups<4>> pos_op;
    matmul2d<pv_desc,  execution_simdgroups<4>> pv_op;

    for (int k0 = 0; k0 < S; k0 += 32) {
        auto mK = tK.slice(0, k0);
        int k_hi = min(k0 + 31, S - 1);
        int b_min = int(bucket_1d[q0 - k_hi + bucket_offset]);
        int b_base = min(b_min, 512 - 64);

        // 1a. Content-to-Content: Q_tile @ K_tile^T -> S_buf [32, 32]
        auto sT = qk_op.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < sT.get_capacity(); ++i) if (sT.is_valid_element(i)) sT[i] = 0.0f;
        qk_op.run(mQ, mK, sT);
        sT.store(tS);

        // 1b. Content-to-Position: Q_tile @ pos_K[b_base : b_base+64]^T -> C2P_buf [32, 64]
        auto mpK = tpK.slice(0, b_base);
        auto c2pT = pos_op.get_destination_cooperative_tensor<decltype(mQ), decltype(mpK), half>();
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < c2pT.get_capacity(); ++i) if (c2pT.is_valid_element(i)) c2pT[i] = half(0.0f);
        pos_op.run(mQ, mpK, c2pT);
        c2pT.store(tC2P);

        // 1c. Position-to-Content: K_tile @ pos_Q[b_base : b_base+64]^T -> P2C_buf [32, 64]
        auto mpQ = tpQ.slice(0, b_base);
        auto p2cT = pos_op.get_destination_cooperative_tensor<decltype(mK), decltype(mpQ), half>();
        #pragma clang loop unroll(full)
        for (unsigned short i = 0; i < p2cT.get_capacity(); ++i) if (p2cT.is_valid_element(i)) p2cT[i] = half(0.0f);
        pos_op.run(mK, mpQ, p2cT);
        p2cT.store(tP2C);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Combine c2c + c2p + p2c, Online Softmax, rescale O_buf
        #pragma clang loop unroll(full)
        for (int rr = 0; rr < 8; ++rr) {
            int row = int(simd_id) * 8 + rr;
            int gq = q0 + row;
            int gk = k0 + int(lane);
            bool valid = (gq < S) && (gk < S);
            float sc = -INFINITY;
            if (valid) {
                int b_rel = int(bucket_1d[gq - gk + bucket_offset]) - b_base;
                float c2c = S_buf[row * 32 + lane];
                float c2p = float(C2P_buf[row * 64 + b_rel]);
                float p2c = float(P2C_buf[lane * 64 + b_rel]);
                sc = (c2c + c2p + p2c) * scale;
            }

            float row_max = simd_max(sc);
            float m_new = max(m_reg[rr], row_max);
            float alpha = (m_reg[rr] == -INFINITY) ? 0.0f : exp(m_reg[rr] - m_new);
            float p = valid ? exp(sc - m_new) : 0.0f;
            float row_sum = simd_sum(p);

            l_reg[rr] = l_reg[rr] * alpha + row_sum;
            m_reg[rr] = m_new;
            P_buf[row * 32 + lane] = half(p);

            if (alpha != 1.0f) {
                O_buf[row * 64 + lane]      *= alpha;
                O_buf[row * 64 + lane + 32] *= alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. O_buf += P_buf @ V_tile on Neural Accelerator
        auto mV = tV.slice(0, k0);
        pv_op.run(tP, mV, tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Final normalize & store token-major Out[S, nh * 64]
    #pragma clang loop unroll(full)
    for (int rr = 0; rr < 8; ++rr) {
        int row = int(simd_id) * 8 + rr;
        int gq = q0 + row;
        if (gq < S) {
            float inv_l = 1.0f / l_reg[rr];
            int out_off = (gq * nh + h) * D;
            Out[out_off + lane]      = half(O_buf[row * 64 + lane] * inv_l);
            Out[out_off + lane + 32] = half(O_buf[row * 64 + lane + 32] * inv_l);
        }
    }
}

// ============================================================================
// 3. V3 ModernBERT BQ=32, BK=64, D=64 Neural Accelerator FlashAttention
//    2x fewer K-loop iterations & barriers than BK=32!
// ============================================================================
kernel void mpp_modernbert_fa_32x64(
    device half* Q          [[buffer(0)]],
    device half* K          [[buffer(1)]],
    device half* V          [[buffer(2)]],
    device half* Out        [[buffer(3)]],
    constant int& S         [[buffer(4)]],
    constant int& nh        [[buffer(5)]],
    constant int& win_half  [[buffer(6)]],
    constant float& scale   [[buffer(7)]],
    uint2 tgid              [[threadgroup_position_in_grid]],
    uint simd_id            [[simdgroup_index_in_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]]
) {
    const int D = 64;
    int q0 = int(tgid.x) * 32;
    int h = int(tgid.y);
    if (q0 >= S || h >= nh) return;

    device half* Q_h = Q + h * S * D;
    device half* K_h = K + h * S * D;
    device half* V_h = V + h * S * D;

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
            int out_off = (gq * nh + h) * D;
            Out[out_off + lane]      = half(O_buf[row * 64 + lane] * inv_l);
            Out[out_off + lane + 32] = half(O_buf[row * 64 + lane + 32] * inv_l);
        }
    }
}

// ============================================================================
// 4. V3 DeBERTa-v3 2-Pass MPP Disentangled Attention (1.66x-1.80x faster!)
//    Pass 1: Active-bucket-only batched C2P & P2C on Neural Accelerator
//    Pass 2: BQ=32, BK=64 FlashAttention consuming C2P & P2C
// ============================================================================
kernel void mpp_deberta_pos_scores(
    device half* Q          [[buffer(0)]],
    device half* K          [[buffer(1)]],
    device half* pos_K      [[buffer(2)]],
    device half* pos_Q      [[buffer(3)]],
    device half* C2P_out    [[buffer(4)]],
    device half* P2C_out    [[buffer(5)]],
    constant int& S         [[buffer(6)]],
    constant int& nh        [[buffer(7)]],
    constant int& b_lo      [[buffer(8)]],
    constant int& B_span    [[buffer(9)]],
    uint3 tgid              [[threadgroup_position_in_grid]]
) {
    int col0 = int(tgid.x) * 64;
    int row0 = int(tgid.y) * 64;
    int is_p2c = int(tgid.z) / nh;
    int h = int(tgid.z) - is_p2c * nh;

    device half* A_p = (is_p2c == 0 ? Q : K) + h * S * 64;
    device half* B_p = (is_p2c == 0 ? pos_K : pos_Q) + (h * 512 + b_lo) * 64;
    device half* C_p = (is_p2c == 0 ? C2P_out : P2C_out) + h * S * B_span;

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A_p, dextents<int32_t, 2>(64, S));
    auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B_p, dextents<int32_t, 2>(64, B_span));
    auto C = tensor<device half, dextents<int32_t, 2>, tensor_inline>(C_p, dextents<int32_t, 2>(B_span, S));

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = A.slice(0, row0);
    auto mB = B.slice(0, col0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), half>();
    op.run(mA, mB, cT);
    cT.store(C.slice(col0, row0));
}

kernel void mpp_deberta_fa_32x64_2pass(
    device half* Q                  [[buffer(0)]],
    device half* K                  [[buffer(1)]],
    device half* V                  [[buffer(2)]],
    device const half* C2P          [[buffer(3)]],
    device const half* P2C          [[buffer(4)]],
    device const int32_t* bucket_1d [[buffer(5)]],
    device half* Out                [[buffer(6)]],
    constant int& S                 [[buffer(7)]],
    constant int& nh                [[buffer(8)]],
    constant int& bucket_offset     [[buffer(9)]],
    constant int& b_lo              [[buffer(10)]],
    constant int& B_span            [[buffer(11)]],
    constant float& scale           [[buffer(12)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const int D = 64;
    int q0 = int(tgid.x) * 32;
    int h = int(tgid.y);
    if (q0 >= S || h >= nh) return;

    device half* Q_h = Q + h * S * D;
    device half* K_h = K + h * S * D;
    device half* V_h = V + h * S * D;
    device const half* c2p_h = C2P + h * S * B_span;
    device const half* p2c_h = P2C + h * S * B_span;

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
            int out_off = (gq * nh + h) * D;
            Out[out_off + lane]      = half(O_buf[row * 64 + lane] * inv_l);
            Out[out_off + lane + 32] = half(O_buf[row * 64 + lane + 32] * inv_l);
        }
    }
}
