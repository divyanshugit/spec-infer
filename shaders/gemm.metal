#include <metal_stdlib>
using namespace metal;

inline float gemm_gelu_exact(float x) {
    float z = fabs(x) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float erf_abs = 1.0f - poly * exp(-z * z);
    float erf_val = (x >= 0.0f) ? erf_abs : -erf_abs;
    return 0.5f * x * (1.0f + erf_val);
}

// ============================================================================
// Skinny-M FP16 GEMM using simdgroup_matrix (BM=32, BN=32, BK=32)
// Computes C[M, N] = A[M, K] @ B[N, K]^T + optional bias / residual / GELU
//   epilogue:
//     0 = plain
//     1 = + bias[N]
//     2 = + residual[M, N] (in-place accumulate if C == residual)
//     3 = + bias[N] + residual[M, N]
//     4 = gelu(acc + bias[N])
// Dispatch: threadgroups = (ceil(N/32), ceil(M/32), 1), tg_size = (128, 1, 1)
// ============================================================================
kernel void gemm_fp16_32x32(
    device const half* A        [[buffer(0)]],
    device const half* B        [[buffer(1)]],
    device const half* bias     [[buffer(2)]],
    device const half* residual [[buffer(3)]],
    device half* C              [[buffer(4)]],
    constant uint& M            [[buffer(5)]],
    constant uint& N            [[buffer(6)]],
    constant uint& K            [[buffer(7)]],
    constant uint& epilogue     [[buffer(8)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]
) {
    const uint BM = 32;
    const uint BN = 32;
    const uint BK = 32;
    const uint PAD = 8; // stride = 40 halves = 80 bytes (16-byte aligned, bank-conflict free)

    uint block_n = tgid.x * BN;
    uint block_m = tgid.y * BM;
    if (block_m >= M || block_n >= N) return;

    threadgroup half As[BM * (BK + PAD)];
    threadgroup half Bs[BN * (BK + PAD)];

    uint sg_m = (simd_id >> 1) * 16; // 0 or 16
    uint sg_n = (simd_id & 1) * 16;  // 0 or 16

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 128 threads load 32x32 = 1024 halves -> 8 halves (two half4s) per thread
    uint load_row = tid >> 2;         // 0..31
    uint load_col = (tid & 3) * 8;    // 0, 8, 16, 24

    for (uint k0 = 0; k0 < K; k0 += BK) {
        // Load A tile [BM, BK]
        uint gm = block_m + load_row;
        uint gk = k0 + load_col;
        threadgroup half* a_dst = As + load_row * (BK + PAD) + load_col;
        if (gm < M && gk + 7 < K) {
            device const half4* a_src = reinterpret_cast<device const half4*>(A + gm * K + gk);
            *reinterpret_cast<threadgroup half4*>(a_dst)     = a_src[0];
            *reinterpret_cast<threadgroup half4*>(a_dst + 4) = a_src[1];
        } else {
            for (uint c = 0; c < 8; ++c) {
                a_dst[c] = (gm < M && gk + c < K) ? A[gm * K + gk + c] : half(0.0f);
            }
        }

        // Load B tile [BN, BK]
        uint gn = block_n + load_row;
        threadgroup half* b_dst = Bs + load_row * (BK + PAD) + load_col;
        if (gn < N && gk + 7 < K) {
            device const half4* b_src = reinterpret_cast<device const half4*>(B + gn * K + gk);
            *reinterpret_cast<threadgroup half4*>(b_dst)     = b_src[0];
            *reinterpret_cast<threadgroup half4*>(b_dst + 4) = b_src[1];
        } else {
            for (uint c = 0; c < 8; ++c) {
                b_dst[c] = (gn < N && gk + c < K) ? B[gn * K + gk + c] : half(0.0f);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4 steps of k=8 along BK=32
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a_frag[2];
            simdgroup_half8x8 b_frag[2];
            for (uint i = 0; i < 2; ++i) {
                simdgroup_load(a_frag[i], As + (sg_m + i * 8) * (BK + PAD) + kk, BK + PAD);
            }
            for (uint j = 0; j < 2; ++j) {
                // Bs is [BN, BK], transpose=true gives [BK, BN]
                simdgroup_load(b_frag[j], Bs + (sg_n + j * 8) * (BK + PAD) + kk, BK + PAD, ulong2(0, 0), true);
            }
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store through shared scratch [32, 32] in FP32 so bounds + epilogues are clean and fast
    threadgroup float Cs[BM * BN];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], Cs + (sg_m + i * 8) * BN + (sg_n + j * 8), BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads write 32x32 = 1024 outputs (8 per thread)
    uint out_row = tid >> 2;
    uint out_col = (tid & 3) * 8;
    uint gm = block_m + out_row;
    if (gm < M) {
        for (uint c = 0; c < 8; ++c) {
            uint gn = block_n + out_col + c;
            if (gn < N) {
                float val = Cs[out_row * BN + out_col + c];
                if (epilogue == 1) {
                    val += float(bias[gn]);
                } else if (epilogue == 2) {
                    val += float(residual[gm * N + gn]);
                } else if (epilogue == 3) {
                    val += float(bias[gn]) + float(residual[gm * N + gn]);
                } else if (epilogue == 4) {
                    val = gemm_gelu_exact(val + float(bias[gn]));
                }
                C[gm * N + gn] = half(val);
            }
        }
    }
}

// ============================================================================
// Extra-Skinny FP16 GEMM (BM=16, BN=64, BK=32) for short prompts (M <= 48)
// 4 simdgroups arranged 1x4: each computes 16x16.
// Dispatch: threadgroups = (ceil(N/64), ceil(M/16), 1), tg_size = (128, 1, 1)
// ============================================================================
kernel void gemm_fp16_16x64(
    device const half* A        [[buffer(0)]],
    device const half* B        [[buffer(1)]],
    device const half* bias     [[buffer(2)]],
    device const half* residual [[buffer(3)]],
    device half* C              [[buffer(4)]],
    constant uint& M            [[buffer(5)]],
    constant uint& N            [[buffer(6)]],
    constant uint& K            [[buffer(7)]],
    constant uint& epilogue     [[buffer(8)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]
) {
    const uint BM = 16;
    const uint BN = 64;
    const uint BK = 32;
    const uint PAD = 8;

    uint block_n = tgid.x * BN;
    uint block_m = tgid.y * BM;
    if (block_m >= M || block_n >= N) return;

    threadgroup half As[BM * (BK + PAD)];
    threadgroup half Bs[BN * (BK + PAD)];

    uint sg_n = simd_id * 16; // 0, 16, 32, 48

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // For A (16x32 = 512 halves): 128 threads -> 4 halves (1 half4) each
    uint a_row = tid >> 3;        // 0..15
    uint a_col = (tid & 7) * 4;   // 0, 4, ..., 28

    // For B (64x32 = 2048 halves): 128 threads -> 16 halves (2 rows of 8) each
    uint b_row0 = tid >> 2;       // 0..31
    uint b_col  = (tid & 3) * 8;  // 0, 8, 16, 24

    for (uint k0 = 0; k0 < K; k0 += BK) {
        // Load A
        uint gm = block_m + a_row;
        uint gk_a = k0 + a_col;
        threadgroup half* a_dst = As + a_row * (BK + PAD) + a_col;
        if (gm < M && gk_a + 3 < K) {
            *reinterpret_cast<threadgroup half4*>(a_dst) =
                *reinterpret_cast<device const half4*>(A + gm * K + gk_a);
        } else {
            for (uint c = 0; c < 4; ++c) {
                a_dst[c] = (gm < M && gk_a + c < K) ? A[gm * K + gk_a + c] : half(0.0f);
            }
        }

        // Load B (two passes of 32 rows)
        uint gk_b = k0 + b_col;
        for (uint r_off = 0; r_off < 64; r_off += 32) {
            uint lr = b_row0 + r_off;
            uint gn = block_n + lr;
            threadgroup half* b_dst = Bs + lr * (BK + PAD) + b_col;
            if (gn < N && gk_b + 7 < K) {
                device const half4* b_src = reinterpret_cast<device const half4*>(B + gn * K + gk_b);
                *reinterpret_cast<threadgroup half4*>(b_dst)     = b_src[0];
                *reinterpret_cast<threadgroup half4*>(b_dst + 4) = b_src[1];
            } else {
                for (uint c = 0; c < 8; ++c) {
                    b_dst[c] = (gn < N && gk_b + c < K) ? B[gn * K + gk_b + c] : half(0.0f);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a_frag[2];
            simdgroup_half8x8 b_frag[2];
            for (uint i = 0; i < 2; ++i) {
                simdgroup_load(a_frag[i], As + (i * 8) * (BK + PAD) + kk, BK + PAD);
            }
            for (uint j = 0; j < 2; ++j) {
                simdgroup_load(b_frag[j], Bs + (sg_n + j * 8) * (BK + PAD) + kk, BK + PAD, ulong2(0, 0), true);
            }
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[BM * BN];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], Cs + (i * 8) * BN + (sg_n + j * 8), BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 16x64 = 1024 outputs -> 8 per thread
    uint out_row = tid >> 3;       // 0..15
    uint out_col = (tid & 7) * 8;  // 0, 8, ..., 56
    uint gm = block_m + out_row;
    if (gm < M) {
        for (uint c = 0; c < 8; ++c) {
            uint gn = block_n + out_col + c;
            if (gn < N) {
                float val = Cs[out_row * BN + out_col + c];
                if (epilogue == 1) {
                    val += float(bias[gn]);
                } else if (epilogue == 2) {
                    val += float(residual[gm * N + gn]);
                } else if (epilogue == 3) {
                    val += float(bias[gn]) + float(residual[gm * N + gn]);
                } else if (epilogue == 4) {
                    val = gemm_gelu_exact(val + float(bias[gn]));
                }
                C[gm * N + gn] = half(val);
            }
        }
    }
}

// ============================================================================
// Weight-Only INT8 GEMM (BM=32, BN=32, BK=32) with per-row FP16 scales
// Halves weight DRAM traffic (huge win on memory-bound short-seq B=1!)
// ============================================================================
kernel void gemm_int8_32x32(
    device const half* A        [[buffer(0)]],
    device const char* B_q      [[buffer(1)]],
    device const half* B_scale  [[buffer(2)]],
    device const half* bias     [[buffer(3)]],
    device const half* residual [[buffer(4)]],
    device half* C              [[buffer(5)]],
    constant uint& M            [[buffer(6)]],
    constant uint& N            [[buffer(7)]],
    constant uint& K            [[buffer(8)]],
    constant uint& epilogue     [[buffer(9)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]
) {
    const uint BM = 32;
    const uint BN = 32;
    const uint BK = 32;
    const uint PAD = 8;

    uint block_n = tgid.x * BN;
    uint block_m = tgid.y * BM;
    if (block_m >= M || block_n >= N) return;

    threadgroup half As[BM * (BK + PAD)];
    threadgroup half Bs[BN * (BK + PAD)];

    uint sg_m = (simd_id >> 1) * 16;
    uint sg_n = (simd_id & 1) * 16;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint load_row = tid >> 2;
    uint load_col = (tid & 3) * 8;
    uint gn_load = block_n + load_row;
    half row_scale = (gn_load < N) ? B_scale[gn_load] : half(0.0f);

    for (uint k0 = 0; k0 < K; k0 += BK) {
        uint gm = block_m + load_row;
        uint gk = k0 + load_col;
        threadgroup half* a_dst = As + load_row * (BK + PAD) + load_col;
        if (gm < M && gk + 7 < K) {
            device const half4* a_src = reinterpret_cast<device const half4*>(A + gm * K + gk);
            *reinterpret_cast<threadgroup half4*>(a_dst)     = a_src[0];
            *reinterpret_cast<threadgroup half4*>(a_dst + 4) = a_src[1];
        } else {
            for (uint c = 0; c < 8; ++c) {
                a_dst[c] = (gm < M && gk + c < K) ? A[gm * K + gk + c] : half(0.0f);
            }
        }

        // Load INT8 B tile and dequantize on the fly into threadgroup memory
        threadgroup half* b_dst = Bs + load_row * (BK + PAD) + load_col;
        if (gn_load < N && gk + 7 < K) {
            device const char4* b_src = reinterpret_cast<device const char4*>(B_q + gn_load * K + gk);
            char4 q0 = b_src[0];
            char4 q1 = b_src[1];
            *reinterpret_cast<threadgroup half4*>(b_dst)     = half4(q0) * row_scale;
            *reinterpret_cast<threadgroup half4*>(b_dst + 4) = half4(q1) * row_scale;
        } else {
            for (uint c = 0; c < 8; ++c) {
                b_dst[c] = (gn_load < N && gk + c < K) ? (half(B_q[gn_load * K + gk + c]) * row_scale) : half(0.0f);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a_frag[2];
            simdgroup_half8x8 b_frag[2];
            for (uint i = 0; i < 2; ++i) {
                simdgroup_load(a_frag[i], As + (sg_m + i * 8) * (BK + PAD) + kk, BK + PAD);
            }
            for (uint j = 0; j < 2; ++j) {
                simdgroup_load(b_frag[j], Bs + (sg_n + j * 8) * (BK + PAD) + kk, BK + PAD, ulong2(0, 0), true);
            }
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[BM * BN];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], Cs + (sg_m + i * 8) * BN + (sg_n + j * 8), BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_row = tid >> 2;
    uint out_col = (tid & 3) * 8;
    uint gm = block_m + out_row;
    if (gm < M) {
        for (uint c = 0; c < 8; ++c) {
            uint gn = block_n + out_col + c;
            if (gn < N) {
                float val = Cs[out_row * BN + out_col + c];
                if (epilogue == 1) {
                    val += float(bias[gn]);
                } else if (epilogue == 2) {
                    val += float(residual[gm * N + gn]);
                } else if (epilogue == 3) {
                    val += float(bias[gn]) + float(residual[gm * N + gn]);
                } else if (epilogue == 4) {
                    val = gemm_gelu_exact(val + float(bias[gn]));
                }
                C[gm * N + gn] = half(val);
            }
        }
    }
}

// ============================================================================
// Extra-Skinny Weight-Only INT8 GEMM (BM=16, BN=64, BK=32)
// ============================================================================
kernel void gemm_int8_16x64(
    device const half* A        [[buffer(0)]],
    device const char* B_q      [[buffer(1)]],
    device const half* B_scale  [[buffer(2)]],
    device const half* bias     [[buffer(3)]],
    device const half* residual [[buffer(4)]],
    device half* C              [[buffer(5)]],
    constant uint& M            [[buffer(6)]],
    constant uint& N            [[buffer(7)]],
    constant uint& K            [[buffer(8)]],
    constant uint& epilogue     [[buffer(9)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]
) {
    const uint BM = 16;
    const uint BN = 64;
    const uint BK = 32;
    const uint PAD = 8;

    uint block_n = tgid.x * BN;
    uint block_m = tgid.y * BM;
    if (block_m >= M || block_n >= N) return;

    threadgroup half As[BM * (BK + PAD)];
    threadgroup half Bs[BN * (BK + PAD)];

    uint sg_n = simd_id * 16;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint a_row = tid >> 3;
    uint a_col = (tid & 7) * 4;
    uint b_row0 = tid >> 2;
    uint b_col  = (tid & 3) * 8;

    uint gn0 = block_n + b_row0;
    uint gn1 = block_n + b_row0 + 32;
    half sc0 = (gn0 < N) ? B_scale[gn0] : half(0.0f);
    half sc1 = (gn1 < N) ? B_scale[gn1] : half(0.0f);

    for (uint k0 = 0; k0 < K; k0 += BK) {
        uint gm = block_m + a_row;
        uint gk_a = k0 + a_col;
        threadgroup half* a_dst = As + a_row * (BK + PAD) + a_col;
        if (gm < M && gk_a + 3 < K) {
            *reinterpret_cast<threadgroup half4*>(a_dst) =
                *reinterpret_cast<device const half4*>(A + gm * K + gk_a);
        } else {
            for (uint c = 0; c < 4; ++c) {
                a_dst[c] = (gm < M && gk_a + c < K) ? A[gm * K + gk_a + c] : half(0.0f);
            }
        }

        uint gk_b = k0 + b_col;
        // Pass 0 (rows 0..31)
        {
            threadgroup half* b_dst = Bs + b_row0 * (BK + PAD) + b_col;
            if (gn0 < N && gk_b + 7 < K) {
                device const char4* b_src = reinterpret_cast<device const char4*>(B_q + gn0 * K + gk_b);
                *reinterpret_cast<threadgroup half4*>(b_dst)     = half4(b_src[0]) * sc0;
                *reinterpret_cast<threadgroup half4*>(b_dst + 4) = half4(b_src[1]) * sc0;
            } else {
                for (uint c = 0; c < 8; ++c) {
                    b_dst[c] = (gn0 < N && gk_b + c < K) ? (half(B_q[gn0 * K + gk_b + c]) * sc0) : half(0.0f);
                }
            }
        }
        // Pass 1 (rows 32..63)
        {
            threadgroup half* b_dst = Bs + (b_row0 + 32) * (BK + PAD) + b_col;
            if (gn1 < N && gk_b + 7 < K) {
                device const char4* b_src = reinterpret_cast<device const char4*>(B_q + gn1 * K + gk_b);
                *reinterpret_cast<threadgroup half4*>(b_dst)     = half4(b_src[0]) * sc1;
                *reinterpret_cast<threadgroup half4*>(b_dst + 4) = half4(b_src[1]) * sc1;
            } else {
                for (uint c = 0; c < 8; ++c) {
                    b_dst[c] = (gn1 < N && gk_b + c < K) ? (half(B_q[gn1 * K + gk_b + c]) * sc1) : half(0.0f);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a_frag[2];
            simdgroup_half8x8 b_frag[2];
            for (uint i = 0; i < 2; ++i) {
                simdgroup_load(a_frag[i], As + (i * 8) * (BK + PAD) + kk, BK + PAD);
            }
            for (uint j = 0; j < 2; ++j) {
                simdgroup_load(b_frag[j], Bs + (sg_n + j * 8) * (BK + PAD) + kk, BK + PAD, ulong2(0, 0), true);
            }
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float Cs[BM * BN];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], Cs + (i * 8) * BN + (sg_n + j * 8), BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_row = tid >> 3;
    uint out_col = (tid & 7) * 8;
    uint gm = block_m + out_row;
    if (gm < M) {
        for (uint c = 0; c < 8; ++c) {
            uint gn = block_n + out_col + c;
            if (gn < N) {
                float val = Cs[out_row * BN + out_col + c];
                if (epilogue == 1) {
                    val += float(bias[gn]);
                } else if (epilogue == 2) {
                    val += float(residual[gm * N + gn]);
                } else if (epilogue == 3) {
                    val += float(bias[gn]) + float(residual[gm * N + gn]);
                } else if (epilogue == 4) {
                    val = gemm_gelu_exact(val + float(bias[gn]));
                }
                C[gm * N + gn] = half(val);
            }
        }
    }
}

// ============================================================================
// Dedicated GEMV (M = 1) for [CLS]-only final layer & classifier head!
// Each simdgroup computes 1 output row using vectorized half4 loads.
// Dispatch: threadgroups = (ceil(N/4), 1, 1), tg_size = (128, 1, 1)
// ============================================================================
kernel void gemv_fp16(
    device const half* x        [[buffer(0)]],
    device const half* W        [[buffer(1)]],
    device const half* bias     [[buffer(2)]],
    device const half* residual [[buffer(3)]],
    device half* out            [[buffer(4)]],
    constant uint& N            [[buffer(5)]],
    constant uint& K            [[buffer(6)]],
    constant uint& epilogue     [[buffer(7)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint simd_id                [[simdgroup_index_in_threadgroup]],
    uint simd_lane              [[thread_index_in_simdgroup]]
) {
    uint n = tgid * 4 + simd_id;
    if (n >= N) return;

    device const half* w_row = W + (uint64_t)n * K;
    float acc = 0.0f;
    uint k4 = K >> 2;
    device const half4* x4 = reinterpret_cast<device const half4*>(x);
    device const half4* w4 = reinterpret_cast<device const half4*>(w_row);
    for (uint i = simd_lane; i < k4; i += 32) {
        float4 xv = float4(x4[i]);
        float4 wv = float4(w4[i]);
        acc += dot(xv, wv);
    }
    for (uint i = (k4 << 2) + simd_lane; i < K; i += 32) {
        acc += float(x[i]) * float(w_row[i]);
    }
    acc = simd_sum(acc);
    if (simd_lane == 0) {
        if (epilogue == 1) acc += float(bias[n]);
        else if (epilogue == 2) acc += float(residual[n]);
        else if (epilogue == 3) acc += float(bias[n]) + float(residual[n]);
        else if (epilogue == 4) acc = gemm_gelu_exact(acc + float(bias[n]));
        out[n] = half(acc);
    }
}

kernel void gemv_int8(
    device const half* x        [[buffer(0)]],
    device const char* W_q      [[buffer(1)]],
    device const half* W_scale  [[buffer(2)]],
    device const half* bias     [[buffer(3)]],
    device const half* residual [[buffer(4)]],
    device half* out            [[buffer(5)]],
    constant uint& N            [[buffer(6)]],
    constant uint& K            [[buffer(7)]],
    constant uint& epilogue     [[buffer(8)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint simd_id                [[simdgroup_index_in_threadgroup]],
    uint simd_lane              [[thread_index_in_simdgroup]]
) {
    uint n = tgid * 4 + simd_id;
    if (n >= N) return;

    device const char* w_row = W_q + (uint64_t)n * K;
    float acc = 0.0f;
    uint k4 = K >> 2;
    device const half4* x4 = reinterpret_cast<device const half4*>(x);
    device const char4* w4 = reinterpret_cast<device const char4*>(w_row);
    for (uint i = simd_lane; i < k4; i += 32) {
        float4 xv = float4(x4[i]);
        float4 wv = float4(w4[i]);
        acc += dot(xv, wv);
    }
    for (uint i = (k4 << 2) + simd_lane; i < K; i += 32) {
        acc += float(x[i]) * float(w_row[i]);
    }
    acc = simd_sum(acc) * float(W_scale[n]);
    if (simd_lane == 0) {
        if (epilogue == 1) acc += float(bias[n]);
        else if (epilogue == 2) acc += float(residual[n]);
        else if (epilogue == 3) acc += float(bias[n]) + float(residual[n]);
        else if (epilogue == 4) acc = gemm_gelu_exact(acc + float(bias[n]));
        out[n] = half(acc);
    }
}
