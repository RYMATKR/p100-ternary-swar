#include "ffi_api.h"
#include "swar_common.cuh"
#include <cuda_fp16.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// 5要素 = 1バイト (3^5 = 243 <= 256, 正味 26 Byte / 128要素 = 1.625 bit/param)
// T-MAC 共有メモリ LUT カーネル v3b (40-reg 維持 + 適応ブロック + skip_memset)
//
// アブレーション知見:
//   - smem_lut[26][244] (奇数パディング) + smem_x[128] + eval_row (40 regs) が
//     バンクコンフリクト回避と高 Occupancy のスイートスポット!
//   - M <= 8192 (5120x6144, 5120x17408) のみ ROWS_PER_THREAD = 2 (gridX=10) にして
//     5120x6144 の Wave Quantization (170 GB/s) を解消!
//   - skip_memset=1 で直前 Hadamard のゼロクリア融合と連携 (cudaMemsetAsync 257回消滅!)
// ---------------------------------------------------------------------------

constexpr int TMAC_THREADS = 256;

template <int ROWS_PER_THREAD>
__global__ __launch_bounds__(TMAC_THREADS, 4)
void tmac_lut_gemv_g128_v3_kernel(
    const uint4* __restrict__ W_b0_15,     // [num_groups, M_pad] 前半 16B (80要素)
    const uint2* __restrict__ W_b16_23,    // [num_groups, M_pad] 中盤  8B (40要素)
    const uint16_t* __restrict__ W_b24_25, // [num_groups, M_pad] 終盤  2B ( 8要素)
    const uint16_t* __restrict__ w_scales, // [num_groups, M_pad] FP16 Column-Major
    const float* __restrict__ X,           // [K] FP32 フル精度入力
    float* __restrict__ Y_f32,             // [M]
    int M,
    int num_groups,
    int m_pad,
    int groups_per_split
) {
    // 26 x 244 x 2B = 12,688B (+ smem_x 520B = 13.2 KB -> 4 Blocks/SM, 244 パディングでバンク衝突回避!)
    __shared__ __half smem_lut[26][244];
    __shared__ float smem_x[130];

    int tid = threadIdx.x; // 0..255
    int sk  = blockIdx.y;

    int sym_team = tid >> 7;
    int sym_k    = tid & 127;
    bool sym_active = (sym_k <= 121);
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f;
    if (sym_active) {
        int t = sym_k;
        w0 = static_cast<float>((t % 3) - 1); t /= 3;
        w1 = static_cast<float>((t % 3) - 1); t /= 3;
        w2 = static_cast<float>((t % 3) - 1); t /= 3;
        w3 = static_cast<float>((t % 3) - 1); t /= 3;
        w4 = static_cast<float>((t % 3) - 1);
    }

    int g_start = sk * groups_per_split;
    if (g_start >= num_groups) return;
    int g_end = g_start + groups_per_split;
    if (g_end > num_groups) g_end = num_groups;

    int row_base = blockIdx.x * (TMAC_THREADS * ROWS_PER_THREAD) + tid;
    int row0 = row_base;
    int row1 = row_base + 256;
    int row2 = row_base + 512;
    int row3 = row_base + 768;
    int row4 = row_base + 1024;
    bool v0 = (row0 < M);
    bool v1 = (ROWS_PER_THREAD >= 2) && (row1 < M);
    bool v2 = (ROWS_PER_THREAD >= 4) && (row2 < M);
    bool v3 = (ROWS_PER_THREAD >= 4) && (row3 < M);
    bool v4 = (ROWS_PER_THREAD >= 5) && (row4 < M);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float acc4 = 0.0f;

    auto eval_row = [&](size_t idx, float& acc_out) __attribute__((always_inline)) {
        uint4 p     = W_b0_15[idx];
        uint2 m     = W_b16_23[idx];
        uint16_t q  = W_b24_25[idx];
        uint16_t sb = w_scales[idx];

        __half h0  = __hadd(smem_lut[ 0][(p.x >>  0) & 0xFFu], smem_lut[ 1][(p.x >>  8) & 0xFFu]);
        __half h1  = __hadd(smem_lut[ 2][(p.x >> 16) & 0xFFu], smem_lut[ 3][(p.x >> 24) & 0xFFu]);
        __half h2  = __hadd(smem_lut[ 4][(p.y >>  0) & 0xFFu], smem_lut[ 5][(p.y >>  8) & 0xFFu]);
        __half h3  = __hadd(smem_lut[ 6][(p.y >> 16) & 0xFFu], smem_lut[ 7][(p.y >> 24) & 0xFFu]);
        __half h4  = __hadd(smem_lut[ 8][(p.z >>  0) & 0xFFu], smem_lut[ 9][(p.z >>  8) & 0xFFu]);
        __half h5  = __hadd(smem_lut[10][(p.z >> 16) & 0xFFu], smem_lut[11][(p.z >> 24) & 0xFFu]);
        __half h6  = __hadd(smem_lut[12][(p.w >>  0) & 0xFFu], smem_lut[13][(p.w >>  8) & 0xFFu]);
        __half h7  = __hadd(smem_lut[14][(p.w >> 16) & 0xFFu], smem_lut[15][(p.w >> 24) & 0xFFu]);
        __half h8  = __hadd(smem_lut[16][(m.x >>  0) & 0xFFu], smem_lut[17][(m.x >>  8) & 0xFFu]);
        __half h9  = __hadd(smem_lut[18][(m.x >> 16) & 0xFFu], smem_lut[19][(m.x >> 24) & 0xFFu]);
        __half h10 = __hadd(smem_lut[20][(m.y >>  0) & 0xFFu], smem_lut[21][(m.y >>  8) & 0xFFu]);
        __half h11 = __hadd(smem_lut[22][(m.y >> 16) & 0xFFu], smem_lut[23][(m.y >> 24) & 0xFFu]);
        __half h12 = __hadd(smem_lut[24][q & 0xFFu],           smem_lut[25][(q >> 8) & 0xFFu]);

        __half s0 = __hadd(__hadd(h0, h1), __hadd(h2, h3));
        __half s1 = __hadd(__hadd(h4, h5), __hadd(h6, h7));
        __half s2 = __hadd(__hadd(h8, h9), __hadd(h10, h11));
        float gsum = __half2float(__hadd(__hadd(s0, s1), __hadd(s2, h12)));
        float sc = __half2float(*reinterpret_cast<const __half*>(&sb));
        acc_out += gsum * sc;
    };

    for (int g = g_start; g < g_end; ++g) {
        if (tid < 128) {
            smem_x[tid] = X[g * 128 + tid];
        } else if (tid < 130) {
            smem_x[tid] = 0.0f;
        }
        __syncthreads();

        if (sym_active) {
            // 対称性 LUT[242 - k] = -LUT[k] により各チーム 13 グループのみ計算 (構築コスト半減!)
            #pragma unroll
            for (int step = 0; step < 13; ++step) {
                int j = step * 2 + sym_team;
                int xoff = j * 5;
                float val = w0 * smem_x[xoff + 0]
                          + w1 * smem_x[xoff + 1]
                          + w2 * smem_x[xoff + 2]
                          + w3 * smem_x[xoff + 3]
                          + w4 * smem_x[xoff + 4];
                __half h = __float2half(val);
                smem_lut[j][sym_k] = h;
                smem_lut[j][242 - sym_k] = __hneg(h);
            }
        }
        __syncthreads();

        size_t g_row_off = static_cast<size_t>(g) * m_pad;
        if (v0) eval_row(g_row_off + row0, acc0);
        if constexpr (ROWS_PER_THREAD >= 2) {
            if (v1) eval_row(g_row_off + row1, acc1);
        }
        if constexpr (ROWS_PER_THREAD >= 4) {
            if (v2) eval_row(g_row_off + row2, acc2);
            if (v3) eval_row(g_row_off + row3, acc3);
        }
        __syncthreads();
    }

    if (gridDim.y == 1) {
        if (v0) Y_f32[row0] = acc0;
        if constexpr (ROWS_PER_THREAD >= 2) { if (v1) Y_f32[row1] = acc1; }
        if constexpr (ROWS_PER_THREAD >= 4) {
            if (v2) Y_f32[row2] = acc2;
            if (v3) Y_f32[row3] = acc3;
        }
    } else {
        if (v0) atomicAdd(&Y_f32[row0], acc0);
        if constexpr (ROWS_PER_THREAD >= 2) { if (v1) atomicAdd(&Y_f32[row1], acc1); }
        if constexpr (ROWS_PER_THREAD >= 4) {
            if (v2) atomicAdd(&Y_f32[row2], acc2);
            if (v3) atomicAdd(&Y_f32[row3], acc3);
        }
    }
}

template <int ROWS_PER_THREAD>
__global__ __launch_bounds__(TMAC_THREADS, 4)
void tmac_lut_gemv_g128_v4_3ldg_kernel(
    const uint4* __restrict__ W_b0_15,        // [num_groups, M_pad] 前半 16B (80要素)
    const uint2* __restrict__ W_b16_23,       // [num_groups, M_pad] 中盤  8B (40要素)
    const uint32_t* __restrict__ W_b24_25_sc, // [num_groups, M_pad] 下位16b=b24_25, 上位16b=FP16 scale (32-bit 1発ロード!)
    const float* __restrict__ X,              // [K] FP32 フル精度入力
    float* __restrict__ Y_f32,                // [M]
    int M,
    int num_groups,
    int m_pad,
    int groups_per_split
) {
    // T-MAC v5: 3値対称性 LUT[242 - k] = -LUT[k] により 2チーム並列で LUT 構築計算量をちょうど半減!
    __shared__ __half smem_lut[26][244];
    __shared__ float smem_x[130]; // +2 パディング (j=25 の x[128], x[129] = 0.0f)

    int tid = threadIdx.x; // 0..255
    int sk  = blockIdx.y;

    // 2チーム (Warp 0..3: team 0 -> 偶数13グループ, Warp 4..7: team 1 -> 奇数13グループ)
    int sym_team = tid >> 7;  // 0 or 1
    int sym_k    = tid & 127; // 0..127 (0..121 が有効)
    bool sym_active = (sym_k <= 121);
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f;
    if (sym_active) {
        int t = sym_k;
        w0 = static_cast<float>((t % 3) - 1); t /= 3;
        w1 = static_cast<float>((t % 3) - 1); t /= 3;
        w2 = static_cast<float>((t % 3) - 1); t /= 3;
        w3 = static_cast<float>((t % 3) - 1); t /= 3;
        w4 = static_cast<float>((t % 3) - 1);
    }

    int g_start = sk * groups_per_split;
    if (g_start >= num_groups) return;
    int g_end = g_start + groups_per_split;
    if (g_end > num_groups) g_end = num_groups;

    int row_base = blockIdx.x * (TMAC_THREADS * ROWS_PER_THREAD) + tid;
    int row0 = row_base;
    int row1 = row_base + 256;
    int row2 = row_base + 512;
    int row3 = row_base + 768;
    int row4 = row_base + 1024;
    bool v0 = (row0 < M);
    bool v1 = (ROWS_PER_THREAD >= 2) && (row1 < M);
    bool v2 = (ROWS_PER_THREAD >= 4) && (row2 < M);
    bool v3 = (ROWS_PER_THREAD >= 4) && (row3 < M);
    bool v4 = (ROWS_PER_THREAD >= 5) && (row4 < M);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float acc4 = 0.0f;

    auto load_row = [&](size_t idx, uint4& p, uint2& m, uint32_t& qs) __attribute__((always_inline)) {
        p  = W_b0_15[idx];
        m  = W_b16_23[idx];
        qs = W_b24_25_sc[idx];
    };

    auto compute_row = [&](const uint4& p, const uint2& m, uint32_t qs, float& acc_out) __attribute__((always_inline)) {
        __half h0  = __hadd(smem_lut[ 0][(p.x >>  0) & 0xFFu], smem_lut[ 1][(p.x >>  8) & 0xFFu]);
        __half h1  = __hadd(smem_lut[ 2][(p.x >> 16) & 0xFFu], smem_lut[ 3][(p.x >> 24) & 0xFFu]);
        __half h2  = __hadd(smem_lut[ 4][(p.y >>  0) & 0xFFu], smem_lut[ 5][(p.y >>  8) & 0xFFu]);
        __half h3  = __hadd(smem_lut[ 6][(p.y >> 16) & 0xFFu], smem_lut[ 7][(p.y >> 24) & 0xFFu]);
        __half h4  = __hadd(smem_lut[ 8][(p.z >>  0) & 0xFFu], smem_lut[ 9][(p.z >>  8) & 0xFFu]);
        __half h5  = __hadd(smem_lut[10][(p.z >> 16) & 0xFFu], smem_lut[11][(p.z >> 24) & 0xFFu]);
        __half h6  = __hadd(smem_lut[12][(p.w >>  0) & 0xFFu], smem_lut[13][(p.w >>  8) & 0xFFu]);
        __half h7  = __hadd(smem_lut[14][(p.w >> 16) & 0xFFu], smem_lut[15][(p.w >> 24) & 0xFFu]);
        __half h8  = __hadd(smem_lut[16][(m.x >>  0) & 0xFFu], smem_lut[17][(m.x >>  8) & 0xFFu]);
        __half h9  = __hadd(smem_lut[18][(m.x >> 16) & 0xFFu], smem_lut[19][(m.x >> 24) & 0xFFu]);
        __half h10 = __hadd(smem_lut[20][(m.y >>  0) & 0xFFu], smem_lut[21][(m.y >>  8) & 0xFFu]);
        __half h11 = __hadd(smem_lut[22][(m.y >> 16) & 0xFFu], smem_lut[23][(m.y >> 24) & 0xFFu]);
        __half h12 = __hadd(smem_lut[24][(qs >>  0) & 0xFFu],  smem_lut[25][(qs >>  8) & 0xFFu]);

        __half s0 = __hadd(__hadd(h0, h1), __hadd(h2, h3));
        __half s1 = __hadd(__hadd(h4, h5), __hadd(h6, h7));
        __half s2 = __hadd(__hadd(h8, h9), __hadd(h10, h11));
        float gsum = __half2float(__hadd(__hadd(s0, s1), __hadd(s2, h12)));
        uint16_t sb = static_cast<uint16_t>(qs >> 16);
        float sc = __half2float(*reinterpret_cast<const __half*>(&sb));
        acc_out += gsum * sc;
    };

    for (int g = g_start; g < g_end; ++g) {
        if (tid < 128) {
            smem_x[tid] = X[g * 128 + tid];
        } else if (tid < 130) {
            smem_x[tid] = 0.0f;
        }
        __syncthreads();

        if (sym_active) {
            // 対称性 LUT[242 - k] = -LUT[k] により各チーム 13 グループのみ計算 (構築コスト半減!)
            #pragma unroll
            for (int step = 0; step < 13; ++step) {
                int j = step * 2 + sym_team;
                int xoff = j * 5;
                float val = w0 * smem_x[xoff + 0]
                          + w1 * smem_x[xoff + 1]
                          + w2 * smem_x[xoff + 2]
                          + w3 * smem_x[xoff + 3]
                          + w4 * smem_x[xoff + 4];
                __half h = __float2half(val);
                smem_lut[j][sym_k] = h;
                smem_lut[j][242 - sym_k] = __hneg(h);
            }
        }
        __syncthreads();

        // ダブルバッファ・ソフトウェアパイプライン: 計算中に次行の LDG を先行発行!
        size_t g_row_off = static_cast<size_t>(g) * m_pad;
        uint4 pA, pB;
        uint2 mA, mB;
        uint32_t qsA = 0, qsB = 0;

        if (v0) load_row(g_row_off + row0, pA, mA, qsA);
        if constexpr (ROWS_PER_THREAD >= 2) {
            if (v1) load_row(g_row_off + row1, pB, mB, qsB);
        }
        if (v0) compute_row(pA, mA, qsA, acc0);

        if constexpr (ROWS_PER_THREAD >= 4) {
            if (v2) load_row(g_row_off + row2, pA, mA, qsA);
        }
        if constexpr (ROWS_PER_THREAD >= 2) {
            if (v1) compute_row(pB, mB, qsB, acc1);
        }
        if constexpr (ROWS_PER_THREAD >= 4) {
            if (v3) load_row(g_row_off + row3, pB, mB, qsB);
            if (v2) compute_row(pA, mA, qsA, acc2);
            if constexpr (ROWS_PER_THREAD >= 5) {
                if (v4) load_row(g_row_off + row4, pA, mA, qsA);
            }
            if (v3) compute_row(pB, mB, qsB, acc3);
            if constexpr (ROWS_PER_THREAD >= 5) {
                if (v4) compute_row(pA, mA, qsA, acc4);
            }
        }
        if (g + 1 < g_end) __syncthreads();
    }

    if (gridDim.y == 1) {
        if (v0) Y_f32[row0] = acc0;
        if constexpr (ROWS_PER_THREAD >= 2) { if (v1) Y_f32[row1] = acc1; }
        if constexpr (ROWS_PER_THREAD >= 4) {
            if (v2) Y_f32[row2] = acc2;
            if (v3) Y_f32[row3] = acc3;
        }
        if constexpr (ROWS_PER_THREAD >= 5) { if (v4) Y_f32[row4] = acc4; }
    } else {
        if (v0) atomicAdd(&Y_f32[row0], acc0);
        if constexpr (ROWS_PER_THREAD >= 2) { if (v1) atomicAdd(&Y_f32[row1], acc1); }
        if constexpr (ROWS_PER_THREAD >= 4) {
            if (v2) atomicAdd(&Y_f32[row2], acc2);
            if (v3) atomicAdd(&Y_f32[row3], acc3);
        }
        if constexpr (ROWS_PER_THREAD >= 5) { if (v4) atomicAdd(&Y_f32[row4], acc4); }
    }
}

extern "C" int tmac_lut_gemv_g128_3ldg_f32(
    const uint32_t* d_w_b0_15,
    const uint32_t* d_w_b16_23,
    const uint32_t* d_w_b24_25_sc,
    const float* d_x,
    float* d_y,
    int M,
    int K,
    int split_k,
    int skip_memset
) {
    int m_pad = ((M + 7) / 8) * 8;
    int num_groups = K / 128;

    // 実乱数重みスイープ最適解:
    // - LM Head (M >= 100000): RPT=5 (1280行/Block -> grid_x=194 <= 224) で 1-Wave 完結!
    // - 小行列 (M <= 8192 && K <= 8192, 5120x6144 の 64 層): RPT=2 (grid=10x16=160) でバンク衝突隠蔽!
    // - その他大行列 (34816x5120 -> 34x14, 5120x17408 -> 5x34, 16384x5120 -> 16x14): RPT=4 最速!
    bool use_rows5 = (M >= 100000);
    bool use_rows2 = (!use_rows5 && M <= 8192 && K <= 8192);
    int rows_per_block = use_rows5 ? (TMAC_THREADS * 5) : (use_rows2 ? (TMAC_THREADS * 2) : (TMAC_THREADS * 4));
    int grid_x = (M + rows_per_block - 1) / rows_per_block;

    if (split_k <= 0) {
        if (use_rows5 || grid_x >= 128) {
            split_k = 1;
        } else if (use_rows2) {
            int target_blocks = 224;
            split_k = target_blocks / grid_x; // 10 -> 22 -> gps=3 -> actual=16 (10x16=160)
            if (split_k < 1) split_k = 1;
            if (split_k > num_groups) split_k = num_groups;
        } else {
            int target_blocks = (M >= 20000) ? 448 : 224;
            split_k = (target_blocks + grid_x - 1) / grid_x;
            if (split_k < 1) split_k = 1;
            if (split_k > 64) split_k = 64;
            if (split_k > num_groups) split_k = num_groups;
        }
    }
    int groups_per_split = (num_groups + split_k - 1) / split_k;
    int actual_split = (num_groups + groups_per_split - 1) / groups_per_split;

    if (actual_split > 1 && !skip_memset) {
        cudaError_t err = cudaMemsetAsync(d_y, 0, static_cast<size_t>(M) * sizeof(float), g_swar_stream);
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    dim3 grid(grid_x, actual_split);
    if (use_rows5) {
        tmac_lut_gemv_g128_v4_3ldg_kernel<5><<<grid, TMAC_THREADS, 0, g_swar_stream>>>(
            reinterpret_cast<const uint4*>(d_w_b0_15),
            reinterpret_cast<const uint2*>(d_w_b16_23),
            d_w_b24_25_sc,
            d_x,
            d_y,
            M, num_groups, m_pad, groups_per_split
        );
    } else if (use_rows2) {
        tmac_lut_gemv_g128_v4_3ldg_kernel<2><<<grid, TMAC_THREADS, 0, g_swar_stream>>>(
            reinterpret_cast<const uint4*>(d_w_b0_15),
            reinterpret_cast<const uint2*>(d_w_b16_23),
            d_w_b24_25_sc,
            d_x,
            d_y,
            M, num_groups, m_pad, groups_per_split
        );
    } else {
        tmac_lut_gemv_g128_v4_3ldg_kernel<4><<<grid, TMAC_THREADS, 0, g_swar_stream>>>(
            reinterpret_cast<const uint4*>(d_w_b0_15),
            reinterpret_cast<const uint2*>(d_w_b16_23),
            d_w_b24_25_sc,
            d_x,
            d_y,
            M, num_groups, m_pad, groups_per_split
        );
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int tmac_lut_gemv_g128_f32_ex(
    const uint32_t* d_w_b0_15,
    const uint32_t* d_w_b16_23,
    const uint16_t* d_w_b24_25,
    const uint16_t* d_w_scales,
    const float* d_x,
    float* d_y,
    int M,
    int K,
    int split_k,
    int skip_memset
) {
    int m_pad = ((M + 7) / 8) * 8;
    int num_groups = K / 128;

    // M <= 8192 (5120x6144, 5120x17408 等) は 2行/thread (gridX=10) で Wave Quantization 解消!
    bool use_rows2 = (M <= 8192);
    int rows_per_block = use_rows2 ? (TMAC_THREADS * 2) : (TMAC_THREADS * 4);
    int grid_x = (M + rows_per_block - 1) / rows_per_block;

    if (split_k <= 0) {
        // 4 Blocks/SM x 56 SM = 224 Blocks を「超えない」最大整数 (1波完結で端数波を撲滅!)
        int target_blocks = 224;
        split_k = target_blocks / grid_x;
        if (split_k < 1) split_k = 1;
        if (split_k > 32) split_k = 32;
        if (split_k > num_groups) split_k = num_groups;
    }
    int groups_per_split = (num_groups + split_k - 1) / split_k;
    int actual_split = (num_groups + groups_per_split - 1) / groups_per_split;

    if (actual_split > 1 && !skip_memset) {
        cudaError_t err = cudaMemsetAsync(d_y, 0, static_cast<size_t>(M) * sizeof(float), g_swar_stream);
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    dim3 grid(grid_x, actual_split);
    if (use_rows2) {
        tmac_lut_gemv_g128_v3_kernel<2><<<grid, TMAC_THREADS, 0, g_swar_stream>>>(
            reinterpret_cast<const uint4*>(d_w_b0_15),
            reinterpret_cast<const uint2*>(d_w_b16_23),
            d_w_b24_25,
            d_w_scales,
            d_x,
            d_y,
            M, num_groups, m_pad, groups_per_split
        );
    } else {
        tmac_lut_gemv_g128_v3_kernel<4><<<grid, TMAC_THREADS, 0, g_swar_stream>>>(
            reinterpret_cast<const uint4*>(d_w_b0_15),
            reinterpret_cast<const uint2*>(d_w_b16_23),
            d_w_b24_25,
            d_w_scales,
            d_x,
            d_y,
            M, num_groups, m_pad, groups_per_split
        );
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int tmac_lut_gemv_g128_f32(
    const uint32_t* d_w_b0_15,
    const uint32_t* d_w_b16_23,
    const uint16_t* d_w_b24_25,
    const uint16_t* d_w_scales,
    const float* d_x,
    float* d_y,
    int M,
    int K,
    int split_k
) {
    return tmac_lut_gemv_g128_f32_ex(
        d_w_b0_15, d_w_b16_23, d_w_b24_25, d_w_scales, d_x, d_y, M, K, split_k, 0
    );
}

// ---------------------------------------------------------------------------
// Batch-2 / Batch-4 T-MAC LUT GEMM (Speculative Decoding 検証用!)
// - 重み HBM2 ロード 1 回で B=2 または B=4 トークンを同時計算!
// - __half2 パック LUT (24.8 KB SMEM, 0-spill, 2 Blks/SM) + 3値反対称性 2チーム構築!
// ---------------------------------------------------------------------------
template <int RPT>
__global__ __launch_bounds__(TMAC_THREADS, 2)
void tmac_lut_gemv_g128_3ldg_b2_kernel(
    const uint4* __restrict__ W_b0_15,
    const uint2* __restrict__ W_b16_23,
    const uint32_t* __restrict__ W_b24_25_sc,
    const float* __restrict__ X, // [2, K]
    float* __restrict__ Y,       // [2, M]
    int M, int K, int num_groups, int m_pad, int gps
) {
    __shared__ __half2 smem_lut[26][244];
    __shared__ float2 smem_x[130];

    int tid = threadIdx.x;
    int sk = blockIdx.y;
    int sym_team = tid >> 7;
    int sym_k = tid & 127;
    bool sym_active = (sym_k <= 121);
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f;
    if (sym_active) {
        int t = sym_k;
        w0 = static_cast<float>((t % 3) - 1); t /= 3;
        w1 = static_cast<float>((t % 3) - 1); t /= 3;
        w2 = static_cast<float>((t % 3) - 1); t /= 3;
        w3 = static_cast<float>((t % 3) - 1); t /= 3;
        w4 = static_cast<float>((t % 3) - 1);
    }

    int g_start = sk * gps;
    if (g_start >= num_groups) return;
    int g_end = g_start + gps;
    if (g_end > num_groups) g_end = num_groups;

    int row_base = blockIdx.x * (TMAC_THREADS * RPT) + tid;
    float2 acc[RPT];
    #pragma unroll
    for (int r = 0; r < RPT; ++r) acc[r] = make_float2(0.0f, 0.0f);

    for (int g = g_start; g < g_end; ++g) {
        if (tid < 128) {
            smem_x[tid] = make_float2(X[g * 128 + tid], X[K + g * 128 + tid]);
        } else if (tid < 130) {
            smem_x[tid] = make_float2(0.0f, 0.0f);
        }
        __syncthreads();

        if (sym_active) {
            #pragma unroll
            for (int step = 0; step < 13; ++step) {
                int j = step * 2 + sym_team;
                int xoff = j * 5;
                float2 x0 = smem_x[xoff + 0], x1 = smem_x[xoff + 1], x2 = smem_x[xoff + 2];
                float2 x3 = smem_x[xoff + 3], x4 = smem_x[xoff + 4];
                float v0 = w0 * x0.x + w1 * x1.x + w2 * x2.x + w3 * x3.x + w4 * x4.x;
                float v1 = w0 * x0.y + w1 * x1.y + w2 * x2.y + w3 * x3.y + w4 * x4.y;
                __half2 h = __floats2half2_rn(v0, v1);
                smem_lut[j][sym_k] = h;
                smem_lut[j][242 - sym_k] = __hneg2(h);
            }
        }
        __syncthreads();

        size_t goff = static_cast<size_t>(g) * m_pad;
        #pragma unroll
        for (int r = 0; r < RPT; ++r) {
            int row = row_base + r * 256;
            if (row < M) {
                uint4 p     = W_b0_15[goff + row];
                uint2 m     = W_b16_23[goff + row];
                uint32_t qs = W_b24_25_sc[goff + row];

                __half2 h0  = __hadd2(smem_lut[ 0][(p.x >>  0) & 0xFFu], smem_lut[ 1][(p.x >>  8) & 0xFFu]);
                __half2 h1  = __hadd2(smem_lut[ 2][(p.x >> 16) & 0xFFu], smem_lut[ 3][(p.x >> 24) & 0xFFu]);
                __half2 h2  = __hadd2(smem_lut[ 4][(p.y >>  0) & 0xFFu], smem_lut[ 5][(p.y >>  8) & 0xFFu]);
                __half2 h3  = __hadd2(smem_lut[ 6][(p.y >> 16) & 0xFFu], smem_lut[ 7][(p.y >> 24) & 0xFFu]);
                __half2 h4  = __hadd2(smem_lut[ 8][(p.z >>  0) & 0xFFu], smem_lut[ 9][(p.z >>  8) & 0xFFu]);
                __half2 h5  = __hadd2(smem_lut[10][(p.z >> 16) & 0xFFu], smem_lut[11][(p.z >> 24) & 0xFFu]);
                __half2 h6  = __hadd2(smem_lut[12][(p.w >>  0) & 0xFFu], smem_lut[13][(p.w >>  8) & 0xFFu]);
                __half2 h7  = __hadd2(smem_lut[14][(p.w >> 16) & 0xFFu], smem_lut[15][(p.w >> 24) & 0xFFu]);
                __half2 h8  = __hadd2(smem_lut[16][(m.x >>  0) & 0xFFu], smem_lut[17][(m.x >>  8) & 0xFFu]);
                __half2 h9  = __hadd2(smem_lut[18][(m.x >> 16) & 0xFFu], smem_lut[19][(m.x >> 24) & 0xFFu]);
                __half2 h10 = __hadd2(smem_lut[20][(m.y >>  0) & 0xFFu], smem_lut[21][(m.y >>  8) & 0xFFu]);
                __half2 h11 = __hadd2(smem_lut[22][(m.y >> 16) & 0xFFu], smem_lut[23][(m.y >> 24) & 0xFFu]);
                __half2 h12 = __hadd2(smem_lut[24][(qs  >>  0) & 0xFFu], smem_lut[25][(qs  >>  8) & 0xFFu]);

                __half2 s0 = __hadd2(__hadd2(h0, h1), __hadd2(h2, h3));
                __half2 s1 = __hadd2(__hadd2(h4, h5), __hadd2(h6, h7));
                __half2 s2 = __hadd2(__hadd2(h8, h9), __hadd2(h10, h11));
                float2 gs = __half22float2(__hadd2(__hadd2(s0, s1), __hadd2(s2, h12)));
                uint16_t sb = static_cast<uint16_t>(qs >> 16);
                float sc = __half2float(*reinterpret_cast<const __half*>(&sb));
                acc[r].x += gs.x * sc;
                acc[r].y += gs.y * sc;
            }
        }
        if (g + 1 < g_end) __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < RPT; ++r) {
        int row = row_base + r * 256;
        if (row < M) {
            if (gridDim.y == 1) {
                Y[row]     = acc[r].x;
                Y[M + row] = acc[r].y;
            } else {
                atomicAdd(&Y[row], acc[r].x);
                atomicAdd(&Y[M + row], acc[r].y);
            }
        }
    }
}

template <int RPT>
__global__ __launch_bounds__(TMAC_THREADS, 2)
void tmac_lut_gemv_g128_3ldg_b4_kernel(
    const uint4* __restrict__ W_b0_15,
    const uint2* __restrict__ W_b16_23,
    const uint32_t* __restrict__ W_b24_25_sc,
    const float* __restrict__ X, // [4, K]
    float* __restrict__ Y,       // [4, M]
    int M, int K, int num_groups, int m_pad, int gps
) {
    __shared__ __half2 smem_lut[2][13][244]; // 24.8 KB
    __shared__ float4 smem_x[130];

    int tid = threadIdx.x;
    int sk = blockIdx.y;
    int sym_team = tid >> 7;
    int sym_k = tid & 127;
    bool sym_active = (sym_k <= 121);
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f;
    if (sym_active) {
        int t = sym_k;
        w0 = static_cast<float>((t % 3) - 1); t /= 3;
        w1 = static_cast<float>((t % 3) - 1); t /= 3;
        w2 = static_cast<float>((t % 3) - 1); t /= 3;
        w3 = static_cast<float>((t % 3) - 1); t /= 3;
        w4 = static_cast<float>((t % 3) - 1);
    }

    int g_start = sk * gps;
    if (g_start >= num_groups) return;
    int g_end = g_start + gps;
    if (g_end > num_groups) g_end = num_groups;

    int row_base = blockIdx.x * (TMAC_THREADS * RPT) + tid;
    float4 acc[RPT];
    #pragma unroll
    for (int r = 0; r < RPT; ++r) acc[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int g = g_start; g < g_end; ++g) {
        if (tid < 128) {
            smem_x[tid] = make_float4(
                X[g * 128 + tid],
                X[K + g * 128 + tid],
                X[2 * K + g * 128 + tid],
                X[3 * K + g * 128 + tid]
            );
        } else if (tid < 130) {
            smem_x[tid] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        __syncthreads();

        size_t goff = static_cast<size_t>(g) * m_pad;
        uint4 p_reg[RPT];
        uint2 m_reg[RPT];
        uint32_t qs_reg[RPT];
        #pragma unroll
        for (int r = 0; r < RPT; ++r) {
            int row = row_base + r * 256;
            if (row < M) {
                p_reg[r]  = W_b0_15[goff + row];
                m_reg[r]  = W_b16_23[goff + row];
                qs_reg[r] = W_b24_25_sc[goff + row];
            }
        }

        // Pass 0: j = 0..12
        if (sym_active) {
            #pragma unroll
            for (int j = 0; j < 13; ++j) {
                int xoff = j * 5;
                float4 x0 = smem_x[xoff + 0], x1 = smem_x[xoff + 1], x2 = smem_x[xoff + 2];
                float4 x3 = smem_x[xoff + 3], x4 = smem_x[xoff + 4];
                __half2 h;
                if (sym_team == 0) {
                    h = __floats2half2_rn(
                        w0 * x0.x + w1 * x1.x + w2 * x2.x + w3 * x3.x + w4 * x4.x,
                        w0 * x0.y + w1 * x1.y + w2 * x2.y + w3 * x3.y + w4 * x4.y
                    );
                } else {
                    h = __floats2half2_rn(
                        w0 * x0.z + w1 * x1.z + w2 * x2.z + w3 * x3.z + w4 * x4.z,
                        w0 * x0.w + w1 * x1.w + w2 * x2.w + w3 * x3.w + w4 * x4.w
                    );
                }
                smem_lut[sym_team][j][sym_k] = h;
                smem_lut[sym_team][j][242 - sym_k] = __hneg2(h);
            }
        }
        __syncthreads();

        __half2 part01[RPT], part23[RPT];
        #pragma unroll
        for (int r = 0; r < RPT; ++r) {
            int row = row_base + r * 256;
            if (row < M) {
                uint4 p = p_reg[r];
                auto sum13 = [&](int pt) __attribute__((always_inline)) -> __half2 {
                    __half2 h0 = __hadd2(smem_lut[pt][ 0][(p.x >>  0) & 0xFFu], smem_lut[pt][ 1][(p.x >>  8) & 0xFFu]);
                    __half2 h1 = __hadd2(smem_lut[pt][ 2][(p.x >> 16) & 0xFFu], smem_lut[pt][ 3][(p.x >> 24) & 0xFFu]);
                    __half2 h2 = __hadd2(smem_lut[pt][ 4][(p.y >>  0) & 0xFFu], smem_lut[pt][ 5][(p.y >>  8) & 0xFFu]);
                    __half2 h3 = __hadd2(smem_lut[pt][ 6][(p.y >> 16) & 0xFFu], smem_lut[pt][ 7][(p.y >> 24) & 0xFFu]);
                    __half2 h4 = __hadd2(smem_lut[pt][ 8][(p.z >>  0) & 0xFFu], smem_lut[pt][ 9][(p.z >>  8) & 0xFFu]);
                    __half2 h5 = __hadd2(smem_lut[pt][10][(p.z >> 16) & 0xFFu], smem_lut[pt][11][(p.z >> 24) & 0xFFu]);
                    __half2 h6 = smem_lut[pt][12][(p.w >>  0) & 0xFFu];
                    return __hadd2(__hadd2(__hadd2(h0, h1), __hadd2(h2, h3)), __hadd2(__hadd2(h4, h5), h6));
                };
                part01[r] = sum13(0);
                part23[r] = sum13(1);
            }
        }
        __syncthreads();

        // Pass 1: j = 13..25
        if (sym_active) {
            #pragma unroll
            for (int j = 0; j < 13; ++j) {
                int xoff = (13 + j) * 5;
                float4 x0 = smem_x[xoff + 0], x1 = smem_x[xoff + 1], x2 = smem_x[xoff + 2];
                float4 x3 = smem_x[xoff + 3], x4 = smem_x[xoff + 4];
                __half2 h;
                if (sym_team == 0) {
                    h = __floats2half2_rn(
                        w0 * x0.x + w1 * x1.x + w2 * x2.x + w3 * x3.x + w4 * x4.x,
                        w0 * x0.y + w1 * x1.y + w2 * x2.y + w3 * x3.y + w4 * x4.y
                    );
                } else {
                    h = __floats2half2_rn(
                        w0 * x0.z + w1 * x1.z + w2 * x2.z + w3 * x3.z + w4 * x4.z,
                        w0 * x0.w + w1 * x1.w + w2 * x2.w + w3 * x3.w + w4 * x4.w
                    );
                }
                smem_lut[sym_team][j][sym_k] = h;
                smem_lut[sym_team][j][242 - sym_k] = __hneg2(h);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < RPT; ++r) {
            int row = row_base + r * 256;
            if (row < M) {
                uint4 p = p_reg[r];
                uint2 m = m_reg[r];
                uint32_t qs = qs_reg[r];
                auto sum13b = [&](int pt) __attribute__((always_inline)) -> __half2 {
                    __half2 h0 = __hadd2(smem_lut[pt][ 0][(p.w >>  8) & 0xFFu], smem_lut[pt][ 1][(p.w >> 16) & 0xFFu]);
                    __half2 h1 = __hadd2(smem_lut[pt][ 2][(p.w >> 24) & 0xFFu], smem_lut[pt][ 3][(m.x >>  0) & 0xFFu]);
                    __half2 h2 = __hadd2(smem_lut[pt][ 4][(m.x >>  8) & 0xFFu], smem_lut[pt][ 5][(m.x >> 16) & 0xFFu]);
                    __half2 h3 = __hadd2(smem_lut[pt][ 6][(m.x >> 24) & 0xFFu], smem_lut[pt][ 7][(m.y >>  0) & 0xFFu]);
                    __half2 h4 = __hadd2(smem_lut[pt][ 8][(m.y >>  8) & 0xFFu], smem_lut[pt][ 9][(m.y >> 16) & 0xFFu]);
                    __half2 h5 = __hadd2(smem_lut[pt][10][(m.y >> 24) & 0xFFu], smem_lut[pt][11][(qs  >>  0) & 0xFFu]);
                    __half2 h6 = smem_lut[pt][12][(qs  >>  8) & 0xFFu];
                    return __hadd2(__hadd2(__hadd2(h0, h1), __hadd2(h2, h3)), __hadd2(__hadd2(h4, h5), h6));
                };
                float2 s01 = __half22float2(__hadd2(part01[r], sum13b(0)));
                float2 s23 = __half22float2(__hadd2(part23[r], sum13b(1)));
                uint16_t sb = static_cast<uint16_t>(qs >> 16);
                float sc = __half2float(*reinterpret_cast<const __half*>(&sb));
                acc[r].x += s01.x * sc; acc[r].y += s01.y * sc;
                acc[r].z += s23.x * sc; acc[r].w += s23.y * sc;
            }
        }
        if (g + 1 < g_end) __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < RPT; ++r) {
        int row = row_base + r * 256;
        if (row < M) {
            if (gridDim.y == 1) {
                Y[row]         = acc[r].x;
                Y[M + row]     = acc[r].y;
                Y[2 * M + row] = acc[r].z;
                Y[3 * M + row] = acc[r].w;
            } else {
                atomicAdd(&Y[row], acc[r].x);
                atomicAdd(&Y[M + row], acc[r].y);
                atomicAdd(&Y[2 * M + row], acc[r].z);
                atomicAdd(&Y[3 * M + row], acc[r].w);
            }
        }
    }
}

extern "C" int tmac_lut_gemv_g128_3ldg_batch_f32(
    const uint32_t* d_w_b0_15,
    const uint32_t* d_w_b16_23,
    const uint32_t* d_w_b24_25_sc,
    const float* d_x, // [B, K] (B = 2 or 4)
    float* d_y,       // [B, M]
    int B,
    int M,
    int K
) {
    int m_pad = ((M + 7) / 8) * 8;
    int num_groups = K / 128;

    bool use_b4 = (B > 2);
    int rpt = (M <= 8192 && K <= 8192) ? 2 : 4;
    int rows_per_block = TMAC_THREADS * rpt;
    int grid_x = (M + rows_per_block - 1) / rows_per_block;

    int split_k = 1;
    if (grid_x < 128) {
        int target_blocks = (M >= 20000) ? 448 : 224;
        split_k = (target_blocks + grid_x - 1) / grid_x;
        if (split_k < 1) split_k = 1;
        if (split_k > 34) split_k = 34;
        if (split_k > num_groups) split_k = num_groups;
    }
    int groups_per_split = (num_groups + split_k - 1) / split_k;
    int actual_split = (num_groups + groups_per_split - 1) / groups_per_split;

    int actual_b = use_b4 ? 4 : 2;
    if (actual_split > 1) {
        cudaError_t err = cudaMemsetAsync(d_y, 0, static_cast<size_t>(actual_b) * M * sizeof(float), g_swar_stream);
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    dim3 grid(grid_x, actual_split);
    if (use_b4) {
        if (rpt == 2) {
            tmac_lut_gemv_g128_3ldg_b4_kernel<2><<<grid, TMAC_THREADS, 0, g_swar_stream>>>(
                reinterpret_cast<const uint4*>(d_w_b0_15),
                reinterpret_cast<const uint2*>(d_w_b16_23),
                d_w_b24_25_sc,
                d_x, d_y, M, K, num_groups, m_pad, groups_per_split
            );
        } else {
            tmac_lut_gemv_g128_3ldg_b4_kernel<4><<<grid, TMAC_THREADS, 0, g_swar_stream>>>(
                reinterpret_cast<const uint4*>(d_w_b0_15),
                reinterpret_cast<const uint2*>(d_w_b16_23),
                d_w_b24_25_sc,
                d_x, d_y, M, K, num_groups, m_pad, groups_per_split
            );
        }
    } else if (rpt == 2) {
        tmac_lut_gemv_g128_3ldg_b2_kernel<2><<<grid, TMAC_THREADS, 0, g_swar_stream>>>(
            reinterpret_cast<const uint4*>(d_w_b0_15),
            reinterpret_cast<const uint2*>(d_w_b16_23),
            d_w_b24_25_sc,
            d_x, d_y, M, K, num_groups, m_pad, groups_per_split
        );
    } else {
        tmac_lut_gemv_g128_3ldg_b2_kernel<4><<<grid, TMAC_THREADS, 0, g_swar_stream>>>(
            reinterpret_cast<const uint4*>(d_w_b0_15),
            reinterpret_cast<const uint2*>(d_w_b16_23),
            d_w_b24_25_sc,
            d_x, d_y, M, K, num_groups, m_pad, groups_per_split
        );
    }
    return static_cast<int>(cudaGetLastError());
}
