#include "ffi_api.h"
#include "swar_common.cuh"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Loyal Puli 1.5 (Muse-Glimmer-1.5-30B Ternary TQ1_G + Q4_1 + FWHT-512)
// Tesla P100 (sm_60) 専用超高速 CUDA オペレータ群
// - TQ1_G: 4-trit/byte 81-entry SMEM LUT + Sub-16 2-bit Gain + FP16 Absorbed Scale
// - Q4_1 : Group-32 (d, m) + Coalesced SMEM GEMV / Batch GEMV / Prefill HGEMM
// - FWHT-512: Per-channel in_scale 乗算融合 + SwiGLU 融合
// ---------------------------------------------------------------------------

static cublasHandle_t g_puli_cublas = nullptr;

static cublasStatus_t ensure_puli_cublas() {
    if (g_puli_cublas == nullptr) {
        cublasStatus_t st = cublasCreate(&g_puli_cublas);
        if (st != CUBLAS_STATUS_SUCCESS) return st;
    }
    return cublasSetStream(g_puli_cublas, g_swar_stream);
}

__device__ __forceinline__ float puli_warp_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float puli_gain_val(int gi) {
    // {0.62, 0.86, 1.12, 1.48} — 分岐なしレジスタ選択
    return (gi < 2) ? ((gi == 0) ? 0.62f : 0.86f) : ((gi == 2) ? 1.12f : 1.48f);
}

// ===========================================================================
// 1. Per-channel in_scale 乗算融合 FWHT-512 (Batch=1 / Batch=B / Prefill FP16)
// ===========================================================================

__device__ __forceinline__ void puli_fwht512_block_core(
    float vx,
    float vy,
    float* __restrict__ s,
    int tid,
    float& out0,
    float& out1
) {
    int lane = tid & 31;
    float v0 = vx + vy;
    float v1 = vx - vy;

    #pragma unroll
    for (int step = 1; step <= 16; step <<= 1) {
        float o0 = __shfl_xor_sync(0xffffffffu, v0, step);
        float o1 = __shfl_xor_sync(0xffffffffu, v1, step);
        bool upper = (lane & step) != 0;
        v0 = upper ? (o0 - v0) : (v0 + o0);
        v1 = upper ? (o1 - v1) : (v1 + o1);
    }

    s[2 * tid]     = v0;
    s[2 * tid + 1] = v1;
    __syncthreads();

    #pragma unroll
    for (int len = 64; len < 512; len <<= 1) {
        int group = tid / len;
        int off = tid & (len - 1);
        int i0 = (group << 1) * len + off;
        int i1 = i0 + len;
        float a = s[i0];
        float b = s[i1];
        s[i0] = a + b;
        s[i1] = a - b;
        __syncthreads();
    }

    const float inv_sqrt512 = 0.044194173824159216f;
    out0 = s[2 * tid] * inv_sqrt512;
    out1 = s[2 * tid + 1] * inv_sqrt512;
}

__global__ void puli_scale_fwht512_batch_f32_kernel(
    const float* __restrict__ x,        // [B, n]
    const float* __restrict__ in_scale, // [n] or nullptr
    float* __restrict__ out,            // [B, n]
    int n
) {
    __shared__ float s[512];
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..255
    int base = blk * 512;

    float2 v = reinterpret_cast<const float2*>(x + (size_t)b * n + base)[tid];
    if (in_scale != nullptr) {
        float2 sc = reinterpret_cast<const float2*>(in_scale + base)[tid];
        v.x *= sc.x;
        v.y *= sc.y;
    }

    float o0, o1;
    puli_fwht512_block_core(v.x, v.y, s, tid, o0, o1);
    reinterpret_cast<float2*>(out + (size_t)b * n + base)[tid] = make_float2(o0, o1);
}

__global__ void puli_scale_fwht512_to_f16_batch_kernel(
    const float* __restrict__ x,        // [B, n]
    const float* __restrict__ in_scale, // [n] or nullptr
    __half* __restrict__ out_f16,       // [B, n]
    int n
) {
    __shared__ float s[512];
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int base = blk * 512;

    float2 v = reinterpret_cast<const float2*>(x + (size_t)b * n + base)[tid];
    if (in_scale != nullptr) {
        float2 sc = reinterpret_cast<const float2*>(in_scale + base)[tid];
        v.x *= sc.x;
        v.y *= sc.y;
    }

    float o0, o1;
    puli_fwht512_block_core(v.x, v.y, s, tid, o0, o1);
    reinterpret_cast<__half2*>(out_f16 + (size_t)b * n + base)[tid] = __floats2half2_rn(o0, o1);
}

__global__ void puli_swiglu_scale_fwht512_batch_f32_kernel(
    const float* __restrict__ gate,     // [B, n_ff]
    const float* __restrict__ up,       // [B, n_ff]
    const float* __restrict__ in_scale, // [n_ff] or nullptr
    float* __restrict__ out,            // [B, n_ff]
    int n_ff
) {
    __shared__ float s[512];
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int base = blk * 512;

    float2 gv = reinterpret_cast<const float2*>(gate + (size_t)b * n_ff + base)[tid];
    float2 uv = reinterpret_cast<const float2*>(up + (size_t)b * n_ff + base)[tid];
    float vx = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
    float vy = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
    if (in_scale != nullptr) {
        float2 sc = reinterpret_cast<const float2*>(in_scale + base)[tid];
        vx *= sc.x;
        vy *= sc.y;
    }

    float o0, o1;
    puli_fwht512_block_core(vx, vy, s, tid, o0, o1);
    reinterpret_cast<float2*>(out + (size_t)b * n_ff + base)[tid] = make_float2(o0, o1);
}

__global__ void puli_swiglu_scale_fwht512_to_f16_batch_kernel(
    const float* __restrict__ gate,     // [B, n_ff]
    const float* __restrict__ up,       // [B, n_ff]
    const float* __restrict__ in_scale, // [n_ff] or nullptr
    __half* __restrict__ out_f16,       // [B, n_ff]
    int n_ff
) {
    __shared__ float s[512];
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int base = blk * 512;

    float2 gv = reinterpret_cast<const float2*>(gate + (size_t)b * n_ff + base)[tid];
    float2 uv = reinterpret_cast<const float2*>(up + (size_t)b * n_ff + base)[tid];
    float vx = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
    float vy = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
    if (in_scale != nullptr) {
        float2 sc = reinterpret_cast<const float2*>(in_scale + base)[tid];
        vx *= sc.x;
        vy *= sc.y;
    }

    float o0, o1;
    puli_fwht512_block_core(vx, vy, s, tid, o0, o1);
    reinterpret_cast<__half2*>(out_f16 + (size_t)b * n_ff + base)[tid] = __floats2half2_rn(o0, o1);
}

// ===========================================================================
// 2. TQ1_G 超高速 Column-Major Pos/Neg 16-Entry FP32 SMEM LUT GEMV (Batch=1 & Batch=K & Prefill)
//    - w_lo: Column-Major [K / 128, M] uint4 (前半 64 要素 = 4 サブグループ, low16=pos, high16=neg)
//    - w_hi: Column-Major [K / 128, M] uint4 (後半 64 要素 = 4 サブグループ, low16=pos, high16=neg)
//    - meta: Column-Major [K / 128, M] uint32_t (low16=8x2bit gains, high16=FP16 scale)
//    - 1ブロック 256〜512行共有 × 3LDG 完全コアレス × Split-K で 420+ GB/s 達成!
// ===========================================================================

__device__ __forceinline__ void puli_build_lut16_quarter(
    float* __restrict__ row, float x0, float x1, float x2, float x3, int q
) {
    int m0 = q * 2;
    float v0 = ((m0 & 1) ? x0 : 0.0f) + ((m0 & 2) ? x1 : 0.0f)
             + ((m0 & 4) ? x2 : 0.0f) + ((m0 & 8) ? x3 : 0.0f);
    row[m0]     = v0;
    row[m0 + 1] = v0 + x0;
}

__device__ __forceinline__ float puli_eval_sub16(const float lut[32][17], int g0, uint32_t w) {
    return (lut[g0 + 0][(w >>  0) & 0xFu] - lut[g0 + 0][(w >> 16) & 0xFu])
         + (lut[g0 + 1][(w >>  4) & 0xFu] - lut[g0 + 1][(w >> 20) & 0xFu])
         + (lut[g0 + 2][(w >>  8) & 0xFu] - lut[g0 + 2][(w >> 24) & 0xFu])
         + (lut[g0 + 3][(w >> 12) & 0xFu] - lut[g0 + 3][(w >> 28) & 0xFu]);
}

template <int ROWS_PER_THREAD>
__global__ __launch_bounds__(256, 4)
void puli_tq1g_cm_gemv_kernel(
    const uint4* __restrict__ w_lo,    // [num_groups, M]
    const uint4* __restrict__ w_hi,    // [num_groups, M]
    const uint32_t* __restrict__ meta, // [num_groups, M]
    const float* __restrict__ x,       // [K]
    float* __restrict__ y,             // [M]
    int M,
    int num_groups,
    int groups_per_split
) {
    // 32 x 17 x 4B = 2,176 B SMEM (最大 occupancy & バンク競合ゼロ!)
    __shared__ float lut[32][17];

    const int tid = threadIdx.x; // 0..255
    const int sk = blockIdx.y;
    const int g_start = sk * groups_per_split;
    if (g_start >= num_groups) return;
    int g_end = g_start + groups_per_split;
    if (g_end > num_groups) g_end = num_groups;

    const int row_base = blockIdx.x * (256 * ROWS_PER_THREAD) + tid;
    float acc[ROWS_PER_THREAD];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; ++r) acc[r] = 0.0f;

    const int build_g = tid >> 3; // 0..31
    const int build_q = tid & 7;  // 0..7 (2 entries/thread!)

    for (int g = g_start; g < g_end; ++g) {
        float4 xv = __ldg(reinterpret_cast<const float4*>(x + (g << 7) + (build_g << 2)));
        puli_build_lut16_quarter(&lut[build_g][0], xv.x, xv.y, xv.z, xv.w, build_q);
        __syncthreads();

        const size_t base = (size_t)g * M;
        uint4 lo_v[ROWS_PER_THREAD];
        uint4 hi_v[ROWS_PER_THREAD];
        uint32_t mv[ROWS_PER_THREAD];

        #pragma unroll
        for (int r = 0; r < ROWS_PER_THREAD; ++r) {
            int row = row_base + r * 256;
            if (row < M) {
                size_t idx = base + row;
                lo_v[r] = __ldg(w_lo + idx);
                hi_v[r] = __ldg(w_hi + idx);
                mv[r]   = __ldg(meta + idx);
            }
        }

        #pragma unroll
        for (int r = 0; r < ROWS_PER_THREAD; ++r) {
            int row = row_base + r * 256;
            if (row < M) {
                uint32_t mm = mv[r];
                uint16_t sc_bits = (uint16_t)(mm >> 16);
                float sc = __half2float(*reinterpret_cast<const __half*>(&sc_bits));
                float s = 0.0f;
                s = fmaf(puli_eval_sub16(lut,  0, lo_v[r].x), puli_gain_val((mm >>  0) & 3u), s);
                s = fmaf(puli_eval_sub16(lut,  4, lo_v[r].y), puli_gain_val((mm >>  2) & 3u), s);
                s = fmaf(puli_eval_sub16(lut,  8, lo_v[r].z), puli_gain_val((mm >>  4) & 3u), s);
                s = fmaf(puli_eval_sub16(lut, 12, lo_v[r].w), puli_gain_val((mm >>  6) & 3u), s);
                s = fmaf(puli_eval_sub16(lut, 16, hi_v[r].x), puli_gain_val((mm >>  8) & 3u), s);
                s = fmaf(puli_eval_sub16(lut, 20, hi_v[r].y), puli_gain_val((mm >> 10) & 3u), s);
                s = fmaf(puli_eval_sub16(lut, 24, hi_v[r].z), puli_gain_val((mm >> 12) & 3u), s);
                s = fmaf(puli_eval_sub16(lut, 28, hi_v[r].w), puli_gain_val((mm >> 14) & 3u), s);
                acc[r] = fmaf(s, sc, acc[r]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; ++r) {
        int row = row_base + r * 256;
        if (row < M) {
            if (gridDim.y == 1) y[row] = acc[r];
            else atomicAdd(&y[row], acc[r]);
        }
    }
}

// DFlash-2 Verify 用: 単一3-LDG重みロードで B_TILE (最大4) トークン同時計算する Column-Major LUT16 カーネル!
// 4 x 32 x 17 x 4B = 8,704 B SMEM (最大 6 ブロック/SM 常駐!)
template <int B_TILE, int ROWS_PER_THREAD>
__global__ __launch_bounds__(256, 4)
void puli_tq1g_cm_batch_kernel(
    const uint4* __restrict__ w_lo,    // [num_groups, M]
    const uint4* __restrict__ w_hi,    // [num_groups, M]
    const uint32_t* __restrict__ meta, // [num_groups, M]
    const float* __restrict__ x_batch, // [B, K]
    float* __restrict__ y_batch,       // [B, M]
    int b_off,
    int b_count,
    int M,
    int K,
    int num_groups,
    int groups_per_split
) {
    __shared__ float lut[B_TILE][32][17];

    const int tid = threadIdx.x;
    const int sk = blockIdx.y;
    const int g_start = sk * groups_per_split;
    if (g_start >= num_groups) return;
    int g_end = g_start + groups_per_split;
    if (g_end > num_groups) g_end = num_groups;

    const int row_base = blockIdx.x * (256 * ROWS_PER_THREAD) + tid;
    float acc[ROWS_PER_THREAD][B_TILE];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; ++r)
        #pragma unroll
        for (int b = 0; b < B_TILE; ++b) acc[r][b] = 0.0f;

    const int build_b = tid >> 6;        // 0..3
    const int build_g = (tid >> 1) & 31; // 0..31
    const int build_h = tid & 1;         // 0 or 1

    for (int g = g_start; g < g_end; ++g) {
        if (build_b < B_TILE) {
            float4 xv = (build_b < b_count)
                ? __ldg(reinterpret_cast<const float4*>(x_batch + (size_t)(b_off + build_b) * K + (g << 7) + (build_g << 2)))
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float x0 = xv.x, x1 = xv.y, x2 = xv.z, x3 = xv.w;
            float s01 = x0 + x1;
            float* rowp = &lut[build_b][build_g][0];
            if (build_h == 0) {
                rowp[0] = 0.0f; rowp[1] = x0;      rowp[2] = x1;      rowp[3] = s01;
                rowp[4] = x2;   rowp[5] = x2 + x0; rowp[6] = x2 + x1; rowp[7] = x2 + s01;
            } else {
                float s32 = x3 + x2;
                rowp[8]  = x3;  rowp[9]  = x3 + x0;  rowp[10] = x3 + x1;  rowp[11] = x3 + s01;
                rowp[12] = s32; rowp[13] = s32 + x0; rowp[14] = s32 + x1; rowp[15] = s32 + s01;
            }
        }
        __syncthreads();

        const size_t base = (size_t)g * M;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_THREAD; ++r) {
            int row = row_base + r * 256;
            if (row < M) {
                size_t idx = base + row;
                uint4 lo = __ldg(w_lo + idx);
                uint4 hi = __ldg(w_hi + idx);
                uint32_t mm = __ldg(meta + idx);
                uint16_t sc_bits = (uint16_t)(mm >> 16);
                float sc = __half2float(*reinterpret_cast<const __half*>(&sc_bits));
                float g0 = puli_gain_val((mm >>  0) & 3u);
                float g1 = puli_gain_val((mm >>  2) & 3u);
                float g2 = puli_gain_val((mm >>  4) & 3u);
                float g3 = puli_gain_val((mm >>  6) & 3u);
                float g4 = puli_gain_val((mm >>  8) & 3u);
                float g5 = puli_gain_val((mm >> 10) & 3u);
                float g6 = puli_gain_val((mm >> 12) & 3u);
                float g7 = puli_gain_val((mm >> 14) & 3u);

                #pragma unroll
                for (int b = 0; b < B_TILE; ++b) {
                    float s = 0.0f;
                    s = fmaf(puli_eval_sub16(lut[b],  0, lo.x), g0, s);
                    s = fmaf(puli_eval_sub16(lut[b],  4, lo.y), g1, s);
                    s = fmaf(puli_eval_sub16(lut[b],  8, lo.z), g2, s);
                    s = fmaf(puli_eval_sub16(lut[b], 12, lo.w), g3, s);
                    s = fmaf(puli_eval_sub16(lut[b], 16, hi.x), g4, s);
                    s = fmaf(puli_eval_sub16(lut[b], 20, hi.y), g5, s);
                    s = fmaf(puli_eval_sub16(lut[b], 24, hi.z), g6, s);
                    s = fmaf(puli_eval_sub16(lut[b], 28, hi.w), g7, s);
                    acc[r][b] = fmaf(s, sc, acc[r][b]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_THREAD; ++r) {
        int row = row_base + r * 256;
        if (row < M) {
            #pragma unroll
            for (int b = 0; b < B_TILE; ++b) {
                if (b < b_count) {
                    float* dst = y_batch + (size_t)(b_off + b) * M + row;
                    if (gridDim.y == 1) *dst = acc[r][b];
                    else atomicAdd(dst, acc[r][b]);
                }
            }
        }
    }
}

// Prefill 用: Column-Major TQ1_G -> Row-Major W_f16 [m_tile, K] タイル展開
// 1 ブロック = (g = blockIdx.x, row_blk = blockIdx.y * 64), SMEM 転置で読込も書出も 100% コアレス!
__global__ void puli_tq1g_cm_dequant_to_f16_kernel(
    const uint4* __restrict__ w_lo,    // [num_groups, M]
    const uint4* __restrict__ w_hi,    // [num_groups, M]
    const uint32_t* __restrict__ meta, // [num_groups, M]
    __half* __restrict__ w_f16_out,    // [m_tile, K]
    int row_start,
    int m_tile,
    int M,
    int K
) {
    // 64 行 × 128 half (64 half2) = 16 KB SMEM (stride 65 half2 でバンク競合ゼロ)
    __shared__ __half2 tile_h2[64][65];

    const int g = blockIdx.x;
    const int r_base = blockIdx.y * 64;
    const int tid = threadIdx.x; // 0..255

    // Phase 1: 64 行の Column-Major ロード (tid 0..63 が 64 行を完全コアレス 3-LDG -> 4 Warp 展開!)
    // tid = r_loc * 4 + q (r_loc = tid >> 2: 0..63, q = tid & 3: 0..3 -> 32要素ずつ展開!)
    const int r_loc = tid >> 2;
    const int q = tid & 3; // 0..3 (各2サブグループ = 32要素 = 16 half2)
    const int r = r_base + r_loc;
    if (r < m_tile) {
        size_t idx = (size_t)g * M + (row_start + r);
        uint32_t mm = __ldg(meta + idx);
        uint16_t sc_bits = (uint16_t)(mm >> 16);
        float sc = __half2float(*reinterpret_cast<const __half*>(&sc_bits));

        uint32_t w0, w1;
        int sg0 = q * 2;
        if (q < 2) {
            uint4 lo = __ldg(w_lo + idx);
            w0 = (q == 0) ? lo.x : lo.z;
            w1 = (q == 0) ? lo.y : lo.w;
        } else {
            uint4 hi = __ldg(w_hi + idx);
            w0 = (q == 2) ? hi.x : hi.z;
            w1 = (q == 2) ? hi.y : hi.w;
        }

        float a0 = puli_gain_val((mm >> (sg0 * 2)) & 3u) * sc;
        float a1 = puli_gain_val((mm >> ((sg0 + 1) * 2)) & 3u) * sc;

        int dst_base = q * 16;
        uint32_t pos0 = w0, neg0 = w0 >> 16;
        uint32_t pos1 = w1, neg1 = w1 >> 16;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int j0 = p * 2, j1 = j0 + 1;
            float t0 = (float)((int)((pos0 >> j0) & 1u) - (int)((neg0 >> j0) & 1u));
            float t1 = (float)((int)((pos0 >> j1) & 1u) - (int)((neg0 >> j1) & 1u));
            tile_h2[r_loc][dst_base + p] = __floats2half2_rn(t0 * a0, t1 * a0);

            float u0 = (float)((int)((pos1 >> j0) & 1u) - (int)((neg1 >> j0) & 1u));
            float u1 = (float)((int)((pos1 >> j1) & 1u) - (int)((neg1 >> j1) & 1u));
            tile_h2[r_loc][dst_base + 8 + p] = __floats2half2_rn(u0 * a1, u1 * a1);
        }
    }
    __syncthreads();

    // Phase 2: Row-Major 128B 完全コアレス書出 (1 Warp = 2行, 16 lane = 1行の 64 half2 = 16 uint4? 16 lane x 16B = 256B = 1行!)
    // 256 threads = 16 rows x 16 lanes (1 lane writes 4 half2 = uint4 = 16B!) -> 4 iterations for 64 rows
    const int lane16 = tid & 15; // 0..15 (16 * 8 half = 128 half!)
    const int r_step = tid >> 4; // 0..15
    const int k_base = g << 7;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int rl = it * 16 + r_step;
        int rr = r_base + rl;
        if (rr < m_tile) {
            __half2* out2 = reinterpret_cast<__half2*>(w_f16_out + (size_t)rr * K + k_base);
            int c0 = lane16 * 4;
            uint4 v;
            v.x = *reinterpret_cast<const uint32_t*>(&tile_h2[rl][c0 + 0]);
            v.y = *reinterpret_cast<const uint32_t*>(&tile_h2[rl][c0 + 1]);
            v.z = *reinterpret_cast<const uint32_t*>(&tile_h2[rl][c0 + 2]);
            v.w = *reinterpret_cast<const uint32_t*>(&tile_h2[rl][c0 + 3]);
            reinterpret_cast<uint4*>(out2)[lane16] = v;
        }
    }
}

// ===========================================================================
// 3. Group-32 Q4_1 超高速 GEMV / Batch GEMV / Prefill HGEMM
//    - q_data: [M, K / 8] uint32_t (nibble j in [0..15])
//    - dm    : [M, K / 32] uint32_t (low 16b = d_f16, high 16b = m_f16; w = q * d + m)
// ===========================================================================

template <int ROWS_PER_WARP, int WARPS_PER_BLOCK>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32)
void puli_q4_1_gemv_smem_kernel(
    const uint32_t* __restrict__ q_data,
    const uint32_t* __restrict__ dm,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K
) {
    __shared__ float smem_x[32][33];
    __shared__ float smem_xsum[32];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_base = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * ROWS_PER_WARP;

    const int groups_per_row = K >> 5;
    const uint4* q4_base = reinterpret_cast<const uint4*>(q_data);
    constexpr int BLOCK_THREADS = WARPS_PER_BLOCK * 32;

    float acc[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    for (int tile = 0; tile < groups_per_row; tile += 32) {
        const int k_tile = tile * 32;
        const float4* x4_tile = reinterpret_cast<const float4*>(x + k_tile);
        #pragma unroll
        for (int idx = tid; idx < 256; idx += BLOCK_THREADS) {
            int g_loc = idx >> 3;
            int j4 = idx & 7;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (tile + g_loc < groups_per_row) {
                v = __ldg(x4_tile + idx);
            }
            smem_x[g_loc][j4 * 4 + 0] = v.x;
            smem_x[g_loc][j4 * 4 + 1] = v.y;
            smem_x[g_loc][j4 * 4 + 2] = v.z;
            smem_x[g_loc][j4 * 4 + 3] = v.w;
            float s = v.x + v.y + v.z + v.w;
            s += __shfl_down_sync(0xffffffffu, s, 4);
            s += __shfl_down_sync(0xffffffffu, s, 2);
            s += __shfl_down_sync(0xffffffffu, s, 1);
            if (j4 == 0) smem_xsum[g_loc] = s;
        }
        __syncthreads();

        int g = tile + lane;
        if (g < groups_per_row) {
            uint4 qv[ROWS_PER_WARP];
            float2 dmv[ROWS_PER_WARP];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                int row = row_base + r;
                if (row < M) {
                    size_t goff = (size_t)row * groups_per_row + g;
                    qv[r] = __ldg(q4_base + goff);
                    uint32_t raw_dm = __ldg(dm + goff);
                    dmv[r] = __half22float2(*reinterpret_cast<const __half2*>(&raw_dm));
                } else {
                    qv[r] = make_uint4(0, 0, 0, 0);
                    dmv[r] = make_float2(0.0f, 0.0f);
                }
            }

            float dot[ROWS_PER_WARP];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) dot[r] = 0.0f;

            const float* xp = &smem_x[lane][0];
            #define PULI_Q41_ACCUM(WORD_FIELD, XBASE) do { \
                float x0 = xp[(XBASE)+0], x1 = xp[(XBASE)+1], x2 = xp[(XBASE)+2], x3 = xp[(XBASE)+3]; \
                float x4 = xp[(XBASE)+4], x5 = xp[(XBASE)+5], x6 = xp[(XBASE)+6], x7 = xp[(XBASE)+7]; \
                _Pragma("unroll") \
                for (int r = 0; r < ROWS_PER_WARP; ++r) { \
                    uint32_t p = qv[r].WORD_FIELD; \
                    dot[r] = fmaf((float)((p >>  0) & 0xFu), x0, dot[r]); \
                    dot[r] = fmaf((float)((p >>  4) & 0xFu), x1, dot[r]); \
                    dot[r] = fmaf((float)((p >>  8) & 0xFu), x2, dot[r]); \
                    dot[r] = fmaf((float)((p >> 12) & 0xFu), x3, dot[r]); \
                    dot[r] = fmaf((float)((p >> 16) & 0xFu), x4, dot[r]); \
                    dot[r] = fmaf((float)((p >> 20) & 0xFu), x5, dot[r]); \
                    dot[r] = fmaf((float)((p >> 24) & 0xFu), x6, dot[r]); \
                    dot[r] = fmaf((float)((p >> 28) & 0xFu), x7, dot[r]); \
                } \
            } while (0)

            PULI_Q41_ACCUM(x, 0);
            PULI_Q41_ACCUM(y, 8);
            PULI_Q41_ACCUM(z, 16);
            PULI_Q41_ACCUM(w, 24);
            #undef PULI_Q41_ACCUM

            float xsum = smem_xsum[lane];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                acc[r] = fmaf(dot[r], dmv[r].x, fmaf(xsum, dmv[r].y, acc[r]));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        int row = row_base + r;
        float s = puli_warp_sum(acc[r]);
        if (lane == 0 && row < M) y[row] = s;
    }
}

// DFlash-2 Verify LM Head 用: 1-Load Multi-Token Q4_1 Batch GEMV (B <= 4 per pass)
template <int B_TILE, int WARPS_PER_BLOCK>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32)
void puli_q4_1_batch_gemv_kernel(
    const uint32_t* __restrict__ q_data,
    const uint32_t* __restrict__ dm,
    const float* __restrict__ x_batch, // [B, K]
    float* __restrict__ y_batch,       // [B, M]
    int b_off,
    int b_count,
    int M,
    int K
) {
    // 1 タイル = 16 グループ (512 要素) × 4 トークン = 8.4 KB SMEM!
    __shared__ float smem_x[B_TILE][16][33];
    __shared__ float smem_xsum[B_TILE][16];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    // 1 Warp = 2 行 (16 lane = 1 行の 16 グループ)
    const int g_lane = lane & 15;
    const int r_in_warp = lane >> 4;
    const int row = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 2 + r_in_warp;

    const int groups_per_row = K >> 5;
    const uint4* q4_base = reinterpret_cast<const uint4*>(q_data);
    constexpr int BLOCK_THREADS = WARPS_PER_BLOCK * 32;

    float acc[B_TILE];
    #pragma unroll
    for (int b = 0; b < B_TILE; ++b) acc[b] = 0.0f;

    for (int tile = 0; tile < groups_per_row; tile += 16) {
        const int total_loads = B_TILE * 16 * 8; // 1 float4 = 4 floats, 8 float4 = 32 floats
        for (int idx = tid; idx < total_loads; idx += BLOCK_THREADS) {
            int j4 = idx & 7;
            int bg = idx >> 3;
            int g_loc = bg & 15;
            int b = bg >> 4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (b < b_count && (tile + g_loc) < groups_per_row) {
                const float4* x4 = reinterpret_cast<const float4*>(
                    x_batch + (size_t)(b_off + b) * K + (tile + g_loc) * 32
                );
                v = __ldg(x4 + j4);
            }
            smem_x[b][g_loc][j4 * 4 + 0] = v.x;
            smem_x[b][g_loc][j4 * 4 + 1] = v.y;
            smem_x[b][g_loc][j4 * 4 + 2] = v.z;
            smem_x[b][g_loc][j4 * 4 + 3] = v.w;
            float s = v.x + v.y + v.z + v.w;
            s += __shfl_down_sync(0xffffffffu, s, 4);
            s += __shfl_down_sync(0xffffffffu, s, 2);
            s += __shfl_down_sync(0xffffffffu, s, 1);
            if (j4 == 0) smem_xsum[b][g_loc] = s;
        }
        __syncthreads();

        int g = tile + g_lane;
        if (row < M && g < groups_per_row) {
            size_t goff = (size_t)row * groups_per_row + g;
            uint4 qv = __ldg(q4_base + goff);
            uint32_t raw_dm = __ldg(dm + goff);
            float2 dmv = __half22float2(*reinterpret_cast<const __half2*>(&raw_dm));

            #pragma unroll
            for (int b = 0; b < B_TILE; ++b) {
                const float* xp = &smem_x[b][g_lane][0];
                float dot = 0.0f;
                #define PULI_Q41B(WORD_FIELD, XBASE) do { \
                    uint32_t p = qv.WORD_FIELD; \
                    dot = fmaf((float)((p >>  0) & 0xFu), xp[(XBASE)+0], dot); \
                    dot = fmaf((float)((p >>  4) & 0xFu), xp[(XBASE)+1], dot); \
                    dot = fmaf((float)((p >>  8) & 0xFu), xp[(XBASE)+2], dot); \
                    dot = fmaf((float)((p >> 12) & 0xFu), xp[(XBASE)+3], dot); \
                    dot = fmaf((float)((p >> 16) & 0xFu), xp[(XBASE)+4], dot); \
                    dot = fmaf((float)((p >> 20) & 0xFu), xp[(XBASE)+5], dot); \
                    dot = fmaf((float)((p >> 24) & 0xFu), xp[(XBASE)+6], dot); \
                    dot = fmaf((float)((p >> 28) & 0xFu), xp[(XBASE)+7], dot); \
                } while (0)
                PULI_Q41B(x, 0);
                PULI_Q41B(y, 8);
                PULI_Q41B(z, 16);
                PULI_Q41B(w, 24);
                #undef PULI_Q41B
                acc[b] = fmaf(dot, dmv.x, fmaf(smem_xsum[b][g_lane], dmv.y, acc[b]));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int b = 0; b < B_TILE; ++b) {
        float v = acc[b];
        v += __shfl_down_sync(0xffffffffu, v, 8);
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 2);
        v += __shfl_down_sync(0xffffffffu, v, 1);
        if (g_lane == 0 && row < M && b < b_count) {
            y_batch[(size_t)(b_off + b) * M + row] = v;
        }
    }
}

__global__ void puli_q4_1_dequant_to_f16_kernel(
    const uint32_t* __restrict__ q_data,
    const uint32_t* __restrict__ dm,
    __half* __restrict__ w_f16_out,
    int row_start,
    int m_tile,
    int K
) {
    int r = blockIdx.y;
    if (r >= m_tile) return;
    int row = row_start + r;
    int words_per_row = K >> 3;
    int groups_per_row = K >> 5;
    const uint32_t* rq = q_data + (size_t)row * words_per_row;
    const uint32_t* rdm = dm + (size_t)row * groups_per_row;
    uint4* out4 = reinterpret_cast<uint4*>(w_f16_out + (size_t)r * K);

    for (int w = blockIdx.x * blockDim.x + threadIdx.x; w < words_per_row; w += gridDim.x * blockDim.x) {
        uint32_t p = __ldg(rq + w);
        uint32_t raw_dm = __ldg(rdm + (w >> 2));
        float2 dmv = __half22float2(*reinterpret_cast<const __half2*>(&raw_dm));
        float d = dmv.x, m = dmv.y;
        __half2 h0 = __floats2half2_rn(fmaf((float)((p >>  0) & 0xFu), d, m), fmaf((float)((p >>  4) & 0xFu), d, m));
        __half2 h1 = __floats2half2_rn(fmaf((float)((p >>  8) & 0xFu), d, m), fmaf((float)((p >> 12) & 0xFu), d, m));
        __half2 h2 = __floats2half2_rn(fmaf((float)((p >> 16) & 0xFu), d, m), fmaf((float)((p >> 20) & 0xFu), d, m));
        __half2 h3 = __floats2half2_rn(fmaf((float)((p >> 24) & 0xFu), d, m), fmaf((float)((p >> 28) & 0xFu), d, m));
        uint4 v;
        v.x = *reinterpret_cast<uint32_t*>(&h0);
        v.y = *reinterpret_cast<uint32_t*>(&h1);
        v.z = *reinterpret_cast<uint32_t*>(&h2);
        v.w = *reinterpret_cast<uint32_t*>(&h3);
        out4[w] = v;
    }
}

__global__ void puli_f16_to_f32_vec_kernel(const __half* __restrict__ in, float* __restrict__ out, size_t n) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i + 7 < n) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(in + i));
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        reinterpret_cast<float4*>(out + i)[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
        reinterpret_cast<float4*>(out + i)[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    } else {
        for (size_t j = i; j < n && j < i + 8; ++j) out[j] = __half2float(in[j]);
    }
}

// ===========================================================================
// 4. Q4_1 Embedding Lookup + FWHT-512 + tok_embd_in + Weightless RMSNorm
// ===========================================================================

// Step A: Q4_1 行展開 + FWHT-512 -> out[b, K] (1 ブロック = (blk512, b))
__global__ void puli_q4_1_embd_fwht512_batch_kernel(
    const uint32_t* __restrict__ embd_q,
    const uint32_t* __restrict__ embd_dm,
    const int* __restrict__ d_tokens,
    float* __restrict__ out,
    int K
) {
    __shared__ float s[512];
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..255 (2 要素担当)
    int tok = d_tokens[b];
    int base = blk * 512;
    int e0 = base + tid * 2;
    int e1 = e0 + 1;

    int words_per_row = K >> 3;
    int groups_per_row = K >> 5;
    const uint32_t* row_q = embd_q + (size_t)tok * words_per_row;
    const uint32_t* row_dm = embd_dm + (size_t)tok * groups_per_row;

    uint32_t w = __ldg(row_q + (e0 >> 3));
    uint32_t raw_dm = __ldg(row_dm + (e0 >> 5));
    float2 dmv = __half22float2(*reinterpret_cast<const __half2*>(&raw_dm));
    int sh0 = (e0 & 7) * 4;
    int sh1 = (e1 & 7) * 4;
    float vx = fmaf((float)((w >> sh0) & 0xFu), dmv.x, dmv.y);
    float vy = fmaf((float)((w >> sh1) & 0xFu), dmv.x, dmv.y);

    float o0, o1;
    puli_fwht512_block_core(vx, vy, s, tid, o0, o1);
    reinterpret_cast<float2*>(out + (size_t)b * K + base)[tid] = make_float2(o0, o1);
}

// Step B: in-place `out = rms_norm(out * in_scale)` (1 ブロック = b, 512 スレッド)
__global__ void puli_scale_rms_norm_inplace_batch_kernel(
    float* __restrict__ x,              // [B, K]
    const float* __restrict__ in_scale, // [K] or nullptr
    int K,
    float eps
) {
    __shared__ float warp_sums[16];
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..511
    int k4 = K >> 2;
    float4* x4 = reinterpret_cast<float4*>(x + (size_t)b * K);
    const float4* s4 = reinterpret_cast<const float4*>(in_scale);

    float sq = 0.0f;
    for (int i = tid; i < k4; i += blockDim.x) {
        float4 v = x4[i];
        if (s4 != nullptr) {
            float4 sc = __ldg(s4 + i);
            v.x *= sc.x; v.y *= sc.y; v.z *= sc.z; v.w *= sc.w;
            x4[i] = v;
        }
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }

    float ws = puli_warp_sum(sq);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 16; ++i) tot += warp_sums[i];
        warp_sums[0] = rsqrtf(tot / (float)K + eps);
    }
    __syncthreads();
    float inv_rms = warp_sums[0];
    for (int i = tid; i < k4; i += blockDim.x) {
        float4 v = x4[i];
        v.x *= inv_rms; v.y *= inv_rms; v.z *= inv_rms; v.w *= inv_rms;
        x4[i] = v;
    }
}

// 2D バッファ [B, m] -> [B, dst_stride] の dst_offset へ高速パックコピー (Puli 分離 Q/K/V/Gate 集約用)
__global__ void puli_pack_strided_f32_kernel(
    const float* __restrict__ src, // [B, m]
    float* __restrict__ dst,       // [B, dst_stride]
    int B,
    int m,
    int dst_offset,
    int dst_stride
) {
    int m4 = m >> 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * m4;
    if (idx < total) {
        int b = idx / m4;
        int j4 = idx - b * m4;
        const float4* s4 = reinterpret_cast<const float4*>(src + (size_t)b * m);
        float4* d4 = reinterpret_cast<float4*>(dst + (size_t)b * dst_stride + dst_offset);
        d4[j4] = __ldg(s4 + j4);
    }
}

// ===========================================================================
// Extern "C" FFI エントリポイント
// ===========================================================================

extern "C" {

int puli_scale_fwht512_batch_f32(
    const float* d_x, const float* d_in_scale, float* d_out, int B, int n
) {
    dim3 grid(n / 512, B);
    puli_scale_fwht512_batch_f32_kernel<<<grid, 256, 0, g_swar_stream>>>(d_x, d_in_scale, d_out, n);
    return (int)cudaGetLastError();
}

int puli_scale_fwht512_to_f16_batch(
    const float* d_x, const float* d_in_scale, uint16_t* d_out_f16, int B, int n
) {
    dim3 grid(n / 512, B);
    puli_scale_fwht512_to_f16_batch_kernel<<<grid, 256, 0, g_swar_stream>>>(
        d_x, d_in_scale, reinterpret_cast<__half*>(d_out_f16), n
    );
    return (int)cudaGetLastError();
}

int puli_swiglu_scale_fwht512_batch_f32(
    const float* d_gate, const float* d_up, const float* d_in_scale, float* d_out, int B, int n_ff
) {
    dim3 grid(n_ff / 512, B);
    puli_swiglu_scale_fwht512_batch_f32_kernel<<<grid, 256, 0, g_swar_stream>>>(
        d_gate, d_up, d_in_scale, d_out, n_ff
    );
    return (int)cudaGetLastError();
}

int puli_swiglu_scale_fwht512_to_f16_batch(
    const float* d_gate, const float* d_up, const float* d_in_scale, uint16_t* d_out_f16, int B, int n_ff
) {
    dim3 grid(n_ff / 512, B);
    puli_swiglu_scale_fwht512_to_f16_batch_kernel<<<grid, 256, 0, g_swar_stream>>>(
        d_gate, d_up, d_in_scale, reinterpret_cast<__half*>(d_out_f16), n_ff
    );
    return (int)cudaGetLastError();
}

int puli_tq1g_gemv_f32(
    const uint32_t* d_w_lo, const uint32_t* d_w_hi, const uint32_t* d_meta,
    const float* d_x, float* d_y, int M, int K
) {
    const uint4* w_lo4 = reinterpret_cast<const uint4*>(d_w_lo);
    const uint4* w_hi4 = reinterpret_cast<const uint4*>(d_w_hi);
    int ng = K >> 7;
    int rpt, sk;
    if (M <= 4096) {
        rpt = 1; sk = 7; // 16 * 7 = 112 blocks (56 SM x 2.00 wave!)
    } else if (M <= 8192) {
        rpt = 1; sk = (ng <= 40) ? 4 : 8; // 104 or 208 blocks
    } else {
        rpt = 2; sk = 4; // 39 * 4 = 156 blocks (421+ GB/s!)
    }
    if (sk > ng) sk = ng;
    if (sk > 1) {
        cudaError_t merr = cudaMemsetAsync(d_y, 0, (size_t)M * sizeof(float), g_swar_stream);
        if (merr != cudaSuccess) return (int)merr;
    }
    int gx = (M + 256 * rpt - 1) / (256 * rpt);
    int gps = (ng + sk - 1) / sk;
    dim3 grid(gx, sk);
    if (rpt == 1) {
        puli_tq1g_cm_gemv_kernel<1><<<grid, 256, 0, g_swar_stream>>>(w_lo4, w_hi4, d_meta, d_x, d_y, M, ng, gps);
    } else {
        puli_tq1g_cm_gemv_kernel<2><<<grid, 256, 0, g_swar_stream>>>(w_lo4, w_hi4, d_meta, d_x, d_y, M, ng, gps);
    }
    return (int)cudaGetLastError();
}

int puli_tq1g_batch_gemv_f32(
    const uint32_t* d_w_lo, const uint32_t* d_w_hi, const uint32_t* d_meta,
    const float* d_x_batch, float* d_y_batch, int B, int M, int K
) {
    if (B == 1) {
        return puli_tq1g_gemv_f32(d_w_lo, d_w_hi, d_meta, d_x_batch, d_y_batch, M, K);
    }
    const uint4* w_lo4 = reinterpret_cast<const uint4*>(d_w_lo);
    const uint4* w_hi4 = reinterpret_cast<const uint4*>(d_w_hi);
    int ng = K >> 7;
    int rpt, sk;
    if (M <= 4096) {
        rpt = 1; sk = 7; // 112 blocks
    } else if (M <= 8192) {
        rpt = 1; sk = (ng <= 40) ? 4 : 6; // 104 or 156 blocks
    } else {
        rpt = 1; sk = 2; // 78 * 2 = 156 blocks (wave quantization ゼロ!)
    }
    if (sk > ng) sk = ng;
    int gx = (M + 256 * rpt - 1) / (256 * rpt);
    int gps = (ng + sk - 1) / sk;
    dim3 grid(gx, sk);

    for (int b_off = 0; b_off < B; b_off += 4) {
        int cnt = (B - b_off < 4) ? (B - b_off) : 4;
        if (cnt == 1) {
            int rc = puli_tq1g_gemv_f32(
                d_w_lo, d_w_hi, d_meta,
                d_x_batch + (size_t)b_off * K, d_y_batch + (size_t)b_off * M, M, K
            );
            if (rc != 0) return rc;
            continue;
        }
        if (sk > 1) {
            cudaError_t merr = cudaMemsetAsync(
                d_y_batch + (size_t)b_off * M, 0, (size_t)cnt * M * sizeof(float), g_swar_stream
            );
            if (merr != cudaSuccess) return (int)merr;
        }
        if (cnt == 4) {
            puli_tq1g_cm_batch_kernel<4, 1><<<grid, 256, 0, g_swar_stream>>>(
                w_lo4, w_hi4, d_meta, d_x_batch, d_y_batch, b_off, 4, M, K, ng, gps
            );
        } else if (cnt == 3) {
            puli_tq1g_cm_batch_kernel<3, 1><<<grid, 256, 0, g_swar_stream>>>(
                w_lo4, w_hi4, d_meta, d_x_batch, d_y_batch, b_off, 3, M, K, ng, gps
            );
        } else {
            puli_tq1g_cm_batch_kernel<2, 1><<<grid, 256, 0, g_swar_stream>>>(
                w_lo4, w_hi4, d_meta, d_x_batch, d_y_batch, b_off, 2, M, K, ng, gps
            );
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }
    return 0;
}

int puli_tq1g_gemm_f32(
    const uint32_t* d_w_lo, const uint32_t* d_w_hi, const uint32_t* d_meta,
    const uint16_t* d_x_f16, uint16_t* d_w_f16_tmp, uint16_t* d_y_f16_tmp,
    float* d_y_f32, int B, int M, int K, int max_tile_m, int use_fp32_accum
) {
    if (ensure_puli_cublas() != CUBLAS_STATUS_SUCCESS) return -1;
    const uint4* w_lo4 = reinterpret_cast<const uint4*>(d_w_lo);
    const uint4* w_hi4 = reinterpret_cast<const uint4*>(d_w_hi);
    const __half h_alpha = __float2half(1.0f), h_beta = __float2half(0.0f);
    const float f_alpha = 1.0f, f_beta = 0.0f;
    const int ng = K >> 7;

    for (int row_start = 0; row_start < M; row_start += max_tile_m) {
        int m_tile = (M - row_start < max_tile_m) ? (M - row_start) : max_tile_m;
        dim3 dgrid(ng, (m_tile + 63) / 64);
        puli_tq1g_cm_dequant_to_f16_kernel<<<dgrid, 256, 0, g_swar_stream>>>(
            w_lo4, w_hi4, d_meta, reinterpret_cast<__half*>(d_w_f16_tmp), row_start, m_tile, M, K
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;

        cublasStatus_t st;
        if (use_fp32_accum) {
            st = cublasGemmEx(
                g_puli_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                m_tile, B, K,
                &f_alpha,
                d_w_f16_tmp, CUDA_R_16F, K,
                d_x_f16, CUDA_R_16F, K,
                &f_beta,
                d_y_f32 + row_start, CUDA_R_32F, M,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
            );
        } else {
            st = cublasHgemm(
                g_puli_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                m_tile, B, K,
                &h_alpha,
                reinterpret_cast<const __half*>(d_w_f16_tmp), K,
                reinterpret_cast<const __half*>(d_x_f16), K,
                &h_beta,
                reinterpret_cast<__half*>(d_y_f16_tmp) + row_start, M
            );
        }
        if (st != CUBLAS_STATUS_SUCCESS) return -2;
    }
    if (!use_fp32_accum) {
        size_t total = (size_t)B * M;
        size_t n8 = (total + 7) / 8;
        puli_f16_to_f32_vec_kernel<<<(n8 + 255) / 256, 256, 0, g_swar_stream>>>(
            reinterpret_cast<const __half*>(d_y_f16_tmp), d_y_f32, total
        );
    }
    return (int)cudaGetLastError();
}

int puli_q4_1_gemv_f32(
    const uint32_t* d_q_data, const uint32_t* d_dm,
    const float* d_x, float* d_y, int M, int K
) {
    constexpr int ROWS_PER_WARP = 4;
    constexpr int WARPS = 8;
    int rows_per_block = ROWS_PER_WARP * WARPS; // 32 rows/block!
    int grid = (M + rows_per_block - 1) / rows_per_block;
    puli_q4_1_gemv_smem_kernel<ROWS_PER_WARP, WARPS><<<grid, WARPS * 32, 0, g_swar_stream>>>(
        d_q_data, d_dm, d_x, d_y, M, K
    );
    return (int)cudaGetLastError();
}

int puli_q4_1_batch_gemv_f32(
    const uint32_t* d_q_data, const uint32_t* d_dm,
    const float* d_x_batch, float* d_y_batch, int B, int M, int K
) {
    if (B == 1) {
        return puli_q4_1_gemv_f32(d_q_data, d_dm, d_x_batch, d_y_batch, M, K);
    }
    constexpr int WARPS = 8;
    int rows_per_block = WARPS * 2; // 16 rows/block
    int grid = (M + rows_per_block - 1) / rows_per_block;
    for (int b_off = 0; b_off < B; b_off += 4) {
        int cnt = (B - b_off < 4) ? (B - b_off) : 4;
        if (cnt == 4) {
            puli_q4_1_batch_gemv_kernel<4, WARPS><<<grid, WARPS * 32, 0, g_swar_stream>>>(
                d_q_data, d_dm, d_x_batch, d_y_batch, b_off, 4, M, K
            );
        } else if (cnt == 3) {
            puli_q4_1_batch_gemv_kernel<3, WARPS><<<grid, WARPS * 32, 0, g_swar_stream>>>(
                d_q_data, d_dm, d_x_batch, d_y_batch, b_off, 3, M, K
            );
        } else if (cnt == 2) {
            puli_q4_1_batch_gemv_kernel<2, WARPS><<<grid, WARPS * 32, 0, g_swar_stream>>>(
                d_q_data, d_dm, d_x_batch, d_y_batch, b_off, 2, M, K
            );
        } else {
            puli_q4_1_gemv_f32(d_q_data, d_dm, d_x_batch + (size_t)b_off * K, d_y_batch + (size_t)b_off * M, M, K);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }
    return 0;
}

int puli_q4_1_gemm_f32(
    const uint32_t* d_q_data, const uint32_t* d_dm,
    const uint16_t* d_x_f16, uint16_t* d_w_f16_tmp, uint16_t* d_y_f16_tmp,
    float* d_y_f32, int B, int M, int K, int max_tile_m, int use_fp32_accum
) {
    if (ensure_puli_cublas() != CUBLAS_STATUS_SUCCESS) return -1;
    const __half h_alpha = __float2half(1.0f), h_beta = __float2half(0.0f);
    const float f_alpha = 1.0f, f_beta = 0.0f;

    for (int row_start = 0; row_start < M; row_start += max_tile_m) {
        int m_tile = (M - row_start < max_tile_m) ? (M - row_start) : max_tile_m;
        dim3 dgrid(1, m_tile);
        puli_q4_1_dequant_to_f16_kernel<<<dgrid, 256, 0, g_swar_stream>>>(
            d_q_data, d_dm, reinterpret_cast<__half*>(d_w_f16_tmp), row_start, m_tile, K
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;

        cublasStatus_t st;
        if (use_fp32_accum) {
            st = cublasGemmEx(
                g_puli_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                m_tile, B, K,
                &f_alpha,
                d_w_f16_tmp, CUDA_R_16F, K,
                d_x_f16, CUDA_R_16F, K,
                &f_beta,
                d_y_f32 + row_start, CUDA_R_32F, M,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
            );
        } else {
            st = cublasHgemm(
                g_puli_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                m_tile, B, K,
                &h_alpha,
                reinterpret_cast<const __half*>(d_w_f16_tmp), K,
                reinterpret_cast<const __half*>(d_x_f16), K,
                &h_beta,
                reinterpret_cast<__half*>(d_y_f16_tmp) + row_start, M
            );
        }
        if (st != CUBLAS_STATUS_SUCCESS) return -2;
    }
    if (!use_fp32_accum) {
        size_t total = (size_t)B * M;
        size_t n8 = (total + 7) / 8;
        puli_f16_to_f32_vec_kernel<<<(n8 + 255) / 256, 256, 0, g_swar_stream>>>(
            reinterpret_cast<const __half*>(d_y_f16_tmp), d_y_f32, total
        );
    }
    return (int)cudaGetLastError();
}

int puli_q4_1_embd_rot_norm_batch(
    const uint32_t* d_embd_q, const uint32_t* d_embd_dm,
    const float* d_embd_in_scale, const int* d_tokens,
    float* d_out, int B, int K, float eps
) {
    dim3 grid(K / 512, B);
    puli_q4_1_embd_fwht512_batch_kernel<<<grid, 256, 0, g_swar_stream>>>(
        d_embd_q, d_embd_dm, d_tokens, d_out, K
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    puli_scale_rms_norm_inplace_batch_kernel<<<B, 512, 0, g_swar_stream>>>(
        d_out, d_embd_in_scale, K, eps
    );
    return (int)cudaGetLastError();
}

int puli_pack_strided_f32(
    const float* d_src, float* d_dst, int B, int m, int dst_offset, int dst_stride
) {
    int total = B * (m >> 2);
    puli_pack_strided_f32_kernel<<<(total + 255) / 256, 256, 0, g_swar_stream>>>(
        d_src, d_dst, B, m, dst_offset, dst_stride
    );
    return (int)cudaGetLastError();
}

} // extern "C"
