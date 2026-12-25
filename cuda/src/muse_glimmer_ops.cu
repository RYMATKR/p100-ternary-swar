#include "ffi_api.h"
#include "swar_common.cuh"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Meta Muse-Glimmer-1.5-30B 推論用 CUDA オペレータ群 (Tesla P100 / sm_60)
// - 全重み VRAM 常駐 (RAM 退避ゼロ) + 全 52 層 CUDA Graph 完結対応
// - 52 層 MLP: FWHT-512 + 既存 T-MAC 5-trit LUT (1.75 bpw)
// - Attention / Embed / LM Head: Group-32 Q4_0 / Q8_0 Warp-Coalesced GEMV
// - 39 層 Sliding Window (W=2048, RoPE) + 13 層 NoPE Full Attention (GQA 32Q/2KV)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float mg_warp_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float mg_warp_max(float v) {
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 1));
    return v;
}

// ===========================================================================
// 1. FWHT-512 (レジスタ + Warp Shuffle 化: __syncthreads 10回 -> 4回) + ゼロクリア融合
// ===========================================================================

__global__ void mg_fwht512_zero_kernel(
    const float* __restrict__ x,
    const float* __restrict__ signs, // [512] or nullptr
    float* __restrict__ out,
    int n,
    float* __restrict__ y_zero,
    int y_len
) {
    __shared__ float s[512];
    int blk = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int base = blk * 512;

    float2 v = reinterpret_cast<const float2*>(x + base)[tid];
    if (signs != nullptr) {
        float2 sg = reinterpret_cast<const float2*>(signs)[tid];
        v.x *= sg.x;
        v.y *= sg.y;
    }

    // Stage 0 (len = 1): レジスタ内バタフライ
    float v0 = v.x + v.y;
    float v1 = v.x - v.y;

    // Stage 1..5 (len = 2, 4, 8, 16, 32): Warp 内 __shfl_xor_sync (同期・SMEM ゼロ!)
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

    // Stage 6..8 (len = 64, 128, 256): 残り 3 段のみ SMEM バタフライ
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
    reinterpret_cast<float2*>(out + base)[tid] = make_float2(
        s[2 * tid] * inv_sqrt512,
        s[2 * tid + 1] * inv_sqrt512
    );

    if (y_zero != nullptr && y_len > 0) {
        int gid = blk * blockDim.x + tid;
        int stride = gridDim.x * blockDim.x;
        int y4 = y_len >> 2;
        float4* z4 = reinterpret_cast<float4*>(y_zero);
        const float4 z0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = gid; i < y4; i += stride) {
            z4[i] = z0;
        }
        int rem = (y4 << 2) + gid;
        if (rem < y_len) y_zero[rem] = 0.0f;
    }
}

// SwiGLU (silu(gate) * up) + FWHT-512 (Warp Shuffle) + 出力ゼロクリア完全 1 カーネル融合!
__global__ void mg_swiglu_fwht512_zero_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ signs, // [512] or nullptr
    float* __restrict__ out,
    int n_ff,
    float* __restrict__ y_zero,
    int y_len
) {
    __shared__ float s[512];
    int blk = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int base = blk * 512;

    float2 gv = reinterpret_cast<const float2*>(gate + base)[tid];
    float2 uv = reinterpret_cast<const float2*>(up + base)[tid];
    float2 v;
    v.x = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
    v.y = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
    if (signs != nullptr) {
        float2 sg = reinterpret_cast<const float2*>(signs)[tid];
        v.x *= sg.x;
        v.y *= sg.y;
    }

    float v0 = v.x + v.y;
    float v1 = v.x - v.y;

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
        int p0 = (group << 1) * len + off;
        int p1 = p0 + len;
        float a = s[p0];
        float b = s[p1];
        s[p0] = a + b;
        s[p1] = a - b;
        __syncthreads();
    }

    const float inv_sqrt512 = 0.044194173824159216f;
    reinterpret_cast<float2*>(out + base)[tid] = make_float2(
        s[2 * tid] * inv_sqrt512,
        s[2 * tid + 1] * inv_sqrt512
    );

    if (y_zero != nullptr && y_len > 0) {
        int gid = blk * blockDim.x + tid;
        int stride = gridDim.x * blockDim.x;
        int y4 = y_len >> 2;
        float4* z4 = reinterpret_cast<float4*>(y_zero);
        const float4 z0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = gid; i < y4; i += stride) {
            z4[i] = z0;
        }
        int rem = (y4 << 2) + gid;
        if (rem < y_len) y_zero[rem] = 0.0f;
    }
}

// ===========================================================================
// 2. Group-32 Q4_0 / Q8_0 超高速 GEMV v2 (uint4 128-bit + 0-way SMEM + Multi-Row ILP)
// ===========================================================================

template <int ROWS_PER_WARP, int WARPS_PER_BLOCK>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32)
void mg_q4_0_gemv_smem_kernel(
    const uint32_t* __restrict__ q_data, // [M, K / 8] (each nibble = q + 8, q in [-8, +7])
    const uint16_t* __restrict__ scales, // [M, K / 32] FP16
    const float* __restrict__ x,         // [K]
    float* __restrict__ y,               // [M]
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

    float acc[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    constexpr int BLOCK_THREADS = WARPS_PER_BLOCK * 32;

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
            float sc[ROWS_PER_WARP];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                int row = row_base + r;
                if (row < M) {
                    size_t goff = (size_t)row * groups_per_row + g;
                    qv[r] = __ldg(q4_base + goff);
                    uint16_t sb = __ldg(scales + goff);
                    sc[r] = __half2float(*reinterpret_cast<const __half*>(&sb));
                } else {
                    qv[r] = make_uint4(0, 0, 0, 0);
                    sc[r] = 0.0f;
                }
            }

            float dot[ROWS_PER_WARP];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) dot[r] = 0.0f;

            const float* xp = &smem_x[lane][0];
            #define MG_Q4_ACCUM(WORD_FIELD, XBASE) do { \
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

            MG_Q4_ACCUM(x, 0);
            MG_Q4_ACCUM(y, 8);
            MG_Q4_ACCUM(z, 16);
            MG_Q4_ACCUM(w, 24);
            #undef MG_Q4_ACCUM

            float xsum = smem_xsum[lane];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                acc[r] = fmaf(fmaf(-8.0f, xsum, dot[r]), sc[r], acc[r]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        int row = row_base + r;
        float s = mg_warp_sum(acc[r]);
        if (lane == 0 && row < M) y[row] = s;
    }
}

template <int ROWS_PER_WARP, int WARPS_PER_BLOCK>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32)
void mg_q4_0_gemv_direct_kernel(
    const uint32_t* __restrict__ q_data,
    const uint16_t* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * ROWS_PER_WARP;
    const int groups_per_row = K >> 5;
    const uint4* q4_base = reinterpret_cast<const uint4*>(q_data);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    for (int g = lane; g < groups_per_row; g += 32) {
        uint4 qv[ROWS_PER_WARP];
        float sc[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int row = row_base + r;
            if (row < M) {
                size_t goff = (size_t)row * groups_per_row + g;
                qv[r] = __ldg(q4_base + goff);
                uint16_t sb = __ldg(scales + goff);
                sc[r] = __half2float(*reinterpret_cast<const __half*>(&sb));
            } else {
                qv[r] = make_uint4(0, 0, 0, 0);
                sc[r] = 0.0f;
            }
        }
        float dot[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) dot[r] = 0.0f;
        float xsum = 0.0f;

        #define MG_Q4_DIR(WORD_FIELD, X4OFF) do { \
            float4 va = __ldg(x4 + g * 8 + (X4OFF)); \
            float4 vb = __ldg(x4 + g * 8 + (X4OFF) + 1); \
            xsum += (va.x + va.y + va.z + va.w) + (vb.x + vb.y + vb.z + vb.w); \
            _Pragma("unroll") \
            for (int r = 0; r < ROWS_PER_WARP; ++r) { \
                uint32_t p = qv[r].WORD_FIELD; \
                dot[r] = fmaf((float)((p >>  0) & 0xFu), va.x, dot[r]); \
                dot[r] = fmaf((float)((p >>  4) & 0xFu), va.y, dot[r]); \
                dot[r] = fmaf((float)((p >>  8) & 0xFu), va.z, dot[r]); \
                dot[r] = fmaf((float)((p >> 12) & 0xFu), va.w, dot[r]); \
                dot[r] = fmaf((float)((p >> 16) & 0xFu), vb.x, dot[r]); \
                dot[r] = fmaf((float)((p >> 20) & 0xFu), vb.y, dot[r]); \
                dot[r] = fmaf((float)((p >> 24) & 0xFu), vb.z, dot[r]); \
                dot[r] = fmaf((float)((p >> 28) & 0xFu), vb.w, dot[r]); \
            } \
        } while (0)

        MG_Q4_DIR(x, 0);
        MG_Q4_DIR(y, 2);
        MG_Q4_DIR(z, 4);
        MG_Q4_DIR(w, 6);
        #undef MG_Q4_DIR

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            acc[r] = fmaf(fmaf(-8.0f, xsum, dot[r]), sc[r], acc[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        int row = row_base + r;
        float s = mg_warp_sum(acc[r]);
        if (lane == 0 && row < M) y[row] = s;
    }
}

template <int ROWS_PER_WARP, int WARPS_PER_BLOCK>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32)
void mg_q8_0_gemv_smem_kernel(
    const uint32_t* __restrict__ q_data, // [M, K / 4] (4 x int8 packed)
    const uint16_t* __restrict__ scales, // [M, K / 32] FP16
    const float* __restrict__ x,         // [K]
    float* __restrict__ y,               // [M]
    int M,
    int K
) {
    __shared__ float smem_x[32][17];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_base = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * ROWS_PER_WARP;

    const int q4_per_row = K >> 4;
    const int groups_per_row = K >> 5;
    const uint4* q4_base = reinterpret_cast<const uint4*>(q_data);

    float acc[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    constexpr int BLOCK_THREADS = WARPS_PER_BLOCK * 32;

    for (int tile = 0; tile < q4_per_row; tile += 32) {
        const int k_tile = tile * 16;
        #pragma unroll
        for (int idx = tid; idx < 512; idx += BLOCK_THREADS) {
            int k = k_tile + idx;
            smem_x[idx >> 4][idx & 15] = (k < K) ? __ldg(x + k) : 0.0f;
        }
        __syncthreads();

        int q4_idx = tile + lane;
        if (q4_idx < q4_per_row) {
            int g = q4_idx >> 1;
            uint4 qv[ROWS_PER_WARP];
            float sc[ROWS_PER_WARP];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                int row = row_base + r;
                if (row < M) {
                    qv[r] = __ldg(q4_base + (size_t)row * q4_per_row + q4_idx);
                    uint16_t sb = __ldg(scales + (size_t)row * groups_per_row + g);
                    sc[r] = __half2float(*reinterpret_cast<const __half*>(&sb));
                } else {
                    qv[r] = make_uint4(0, 0, 0, 0);
                    sc[r] = 0.0f;
                }
            }

            float dot[ROWS_PER_WARP];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) dot[r] = 0.0f;

            const float* xp = &smem_x[lane][0];
            #define MG_Q8_ACCUM(WORD_FIELD, XBASE) do { \
                float x0 = xp[(XBASE)+0], x1 = xp[(XBASE)+1], x2 = xp[(XBASE)+2], x3 = xp[(XBASE)+3]; \
                _Pragma("unroll") \
                for (int r = 0; r < ROWS_PER_WARP; ++r) { \
                    uint32_t p = qv[r].WORD_FIELD; \
                    dot[r] = fmaf((float)(int8_t)(p & 0xFFu), x0, dot[r]); \
                    dot[r] = fmaf((float)(int8_t)((p >> 8) & 0xFFu), x1, dot[r]); \
                    dot[r] = fmaf((float)(int8_t)((p >> 16) & 0xFFu), x2, dot[r]); \
                    dot[r] = fmaf((float)(int8_t)((p >> 24) & 0xFFu), x3, dot[r]); \
                } \
            } while (0)

            MG_Q8_ACCUM(x, 0);
            MG_Q8_ACCUM(y, 4);
            MG_Q8_ACCUM(z, 8);
            MG_Q8_ACCUM(w, 12);
            #undef MG_Q8_ACCUM

            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                acc[r] = fmaf(dot[r], sc[r], acc[r]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        int row = row_base + r;
        float s = mg_warp_sum(acc[r]);
        if (lane == 0 && row < M) y[row] = s;
    }
}

template <int ROWS_PER_WARP, int WARPS_PER_BLOCK>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32)
void mg_q8_0_gemv_direct_kernel(
    const uint32_t* __restrict__ q_data,
    const uint16_t* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * ROWS_PER_WARP;
    const int q4_per_row = K >> 4;
    const int groups_per_row = K >> 5;
    const uint4* q4_base = reinterpret_cast<const uint4*>(q_data);
    const float4* x4 = reinterpret_cast<const float4*>(x);

    float acc[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    for (int q4_idx = lane; q4_idx < q4_per_row; q4_idx += 32) {
        int g = q4_idx >> 1;
        uint4 qv[ROWS_PER_WARP];
        float sc[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int row = row_base + r;
            if (row < M) {
                qv[r] = __ldg(q4_base + (size_t)row * q4_per_row + q4_idx);
                uint16_t sb = __ldg(scales + (size_t)row * groups_per_row + g);
                sc[r] = __half2float(*reinterpret_cast<const __half*>(&sb));
            } else {
                qv[r] = make_uint4(0, 0, 0, 0);
                sc[r] = 0.0f;
            }
        }
        float dot[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) dot[r] = 0.0f;

        #define MG_Q8_DIR(WORD_FIELD, X4OFF) do { \
            float4 v = __ldg(x4 + q4_idx * 4 + (X4OFF)); \
            _Pragma("unroll") \
            for (int r = 0; r < ROWS_PER_WARP; ++r) { \
                uint32_t p = qv[r].WORD_FIELD; \
                dot[r] = fmaf((float)(int8_t)(p & 0xFFu), v.x, dot[r]); \
                dot[r] = fmaf((float)(int8_t)((p >> 8) & 0xFFu), v.y, dot[r]); \
                dot[r] = fmaf((float)(int8_t)((p >> 16) & 0xFFu), v.z, dot[r]); \
                dot[r] = fmaf((float)(int8_t)((p >> 24) & 0xFFu), v.w, dot[r]); \
            } \
        } while (0)

        MG_Q8_DIR(x, 0);
        MG_Q8_DIR(y, 1);
        MG_Q8_DIR(z, 2);
        MG_Q8_DIR(w, 3);
        #undef MG_Q8_DIR

        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            acc[r] = fmaf(dot[r], sc[r], acc[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        int row = row_base + r;
        float s = mg_warp_sum(acc[r]);
        if (lane == 0 && row < M) y[row] = s;
    }
}

// ===========================================================================
// 3. VRAM 常駐 Q4_0 Embedding Lookup + 重みなし RMSNorm (1 カーネル完結)
// ===========================================================================

__global__ void mg_q4_0_embd_norm_lookup_kernel(
    const uint32_t* __restrict__ embd_q, // [vocab, K / 8]
    const uint16_t* __restrict__ embd_s, // [vocab, K / 32] FP16
    const int* __restrict__ d_token_id,
    float* __restrict__ out,             // [K]
    int K,
    float eps
) {
    __shared__ float warp_sums[16];
    int tid = threadIdx.x; // 512 threads = 16 warps
    int tok = d_token_id[0];
    int words_per_row = K >> 3;
    int groups_per_row = K >> 5;
    const uint32_t* row_q = embd_q + (size_t)tok * words_per_row;
    const uint16_t* row_s = embd_s + (size_t)tok * groups_per_row;

    float sq_sum = 0.0f;
    for (int w = tid; w < words_per_row; w += blockDim.x) {
        uint32_t packed = row_q[w];
        float sc = __half2float(*reinterpret_cast<const __half*>(&row_s[w >> 2]));
        int base = w << 3;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = (float)((int)((packed >> (j * 4)) & 0xFu) - 8) * sc;
            out[base + j] = v;
            sq_sum += v * v;
        }
    }

    float ws = mg_warp_sum(sq_sum);
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) warp_sums[wid] = ws;
    __syncthreads();

    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 16; ++i) tot += warp_sums[i];
        inv_rms = rsqrtf(tot / (float)K + eps);
    }
    __syncthreads();

    float scale = inv_rms;
    float4* o4 = reinterpret_cast<float4*>(out);
    int k4 = K >> 2;
    for (int i = tid; i < k4; i += blockDim.x) {
        float4 v = o4[i];
        v.x *= scale;
        v.y *= scale;
        v.z *= scale;
        v.w *= scale;
        o4[i] = v;
    }
}

// ===========================================================================
// 4. Centered RMSNorm ((1 + w)) & Post-Norm Residual + Next-Norm 融合
// ===========================================================================

__global__ void mg_centered_rms_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n,
    float eps
) {
    __shared__ float warp_sums[16];
    int tid = threadIdx.x; // 512 threads
    int n4 = n >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* o4 = reinterpret_cast<float4*>(out);

    float sq = 0.0f;
    for (int i = tid; i < n4; i += blockDim.x) {
        float4 v = x4[i];
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    float ws = mg_warp_sum(sq);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
    __syncthreads();

    __shared__ float inv_rms;
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 16; ++i) tot += warp_sums[i];
        inv_rms = rsqrtf(tot / (float)n + eps);
    }
    __syncthreads();

    float sc = inv_rms;
    for (int i = tid; i < n4; i += blockDim.x) {
        float4 xv = x4[i];
        float4 wv = w4[i];
        o4[i] = make_float4(
            xv.x * sc * (1.0f + wv.x),
            xv.y * sc * (1.0f + wv.y),
            xv.z * sc * (1.0f + wv.z),
            xv.w * sc * (1.0f + wv.w)
        );
    }
}

// x = x + centered_norm(proj, w_post, eps_post);
// out_next = (next_is_centered ? centered_norm : plain_norm)(x, w_next, eps_next)
// 1024 threads + float4 レジスタキャッシュ (proj / x のグローバル再読込ゼロ!)
__global__ void mg_post_norm_add_next_norm_kernel(
    float* __restrict__ x,
    const float* __restrict__ proj,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    float* __restrict__ out_next,
    int n,
    float eps_post,
    float eps_next,
    int next_is_centered
) {
    __shared__ float warp_sums[32];
    int tid = threadIdx.x; // 1024 threads = 32 warps
    int n4 = n >> 2;
    float4* x4 = reinterpret_cast<float4*>(x);
    const float4* p4 = reinterpret_cast<const float4*>(proj);
    const float4* wp4 = reinterpret_cast<const float4*>(w_post);
    const float4* wn4 = reinterpret_cast<const float4*>(w_next);
    float4* o4 = reinterpret_cast<float4*>(out_next);

    // Step 1: post_norm variance on proj (レジスタ p_reg にキャッシュ!)
    float4 p_reg[2];
    int c = 0;
    float sq_p = 0.0f;
    for (int i = tid; i < n4; i += 1024) {
        float4 pv = p4[i];
        if (c < 2) p_reg[c] = pv;
        c++;
        sq_p += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
    }
    float wsp = mg_warp_sum(sq_p);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = wsp;
    __syncthreads();

    if (tid < 32) {
        float tot = mg_warp_sum(warp_sums[tid]);
        if (tid == 0) warp_sums[0] = rsqrtf(tot / (float)n + eps_post);
    }
    __syncthreads();

    // Step 2: x += centered_norm(proj) and cache updated x in x_reg
    float ip = warp_sums[0];
    float4 x_reg[2];
    c = 0;
    float sq_x = 0.0f;
    for (int i = tid; i < n4; i += 1024) {
        float4 xv = x4[i];
        float4 pv = (c < 2) ? p_reg[c] : p4[i];
        float4 wp = wp4[i];
        xv.x += pv.x * ip * (1.0f + wp.x);
        xv.y += pv.y * ip * (1.0f + wp.y);
        xv.z += pv.z * ip * (1.0f + wp.z);
        xv.w += pv.w * ip * (1.0f + wp.w);
        x4[i] = xv;
        if (c < 2) x_reg[c] = xv;
        c++;
        sq_x += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    float wsx = mg_warp_sum(sq_x);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = wsx;
    __syncthreads();

    if (tid < 32) {
        float tot = mg_warp_sum(warp_sums[tid]);
        if (tid == 0) warp_sums[0] = rsqrtf(tot / (float)n + eps_next);
    }
    __syncthreads();

    // Step 3: next norm from x_reg (no second global read of x!)
    float inx = warp_sums[0];
    float bias = next_is_centered ? 1.0f : 0.0f;
    c = 0;
    for (int i = tid; i < n4; i += 1024) {
        float4 xv = (c < 2) ? x_reg[c] : x4[i];
        c++;
        float4 wn = wn4[i];
        o4[i] = make_float4(
            xv.x * inx * (bias + wn.x),
            xv.y * inx * (bias + wn.y),
            xv.z * inx * (bias + wn.z),
            xv.w * inx * (bias + wn.w)
        );
    }
}

// ===========================================================================
// 5. QK-Norm (重みなし) + qk_scale_factor + Sliding-Only RoPE + FP16 KV 書込
// ===========================================================================

__global__ void mg_qk_norm_rope_kv_write_kernel(
    const float* __restrict__ qkvg, // [q_dim (4096) + kv_dim (256) + kv_dim (256) + q_dim (4096)]
    float* __restrict__ q_out,      // [n_head * head_dim]
    __half* __restrict__ k_cache,   // [n_head_kv, kv_cap, head_dim]
    __half* __restrict__ v_cache,   // [n_head_kv, kv_cap, head_dim]
    int n_head,
    int n_head_kv,
    int head_dim,                   // 128
    int kv_cap,                     // full: max_ctx, sliding: sliding_window (2048)
    int is_full,                    // 1 = NoPE Full, 0 = RoPE Sliding
    const int* __restrict__ d_pos,
    float rope_theta,
    float rms_eps,
    float qk_scale_factor
) {
    int blk = blockIdx.x;
    int tid = threadIdx.x; // 0..127 (head_dim = 128)
    int pos = d_pos[0];
    int slot = is_full ? pos : (pos % kv_cap);
    int q_dim = n_head * head_dim;
    int kv_dim = n_head_kv * head_dim;

    __shared__ float s[128];
    __shared__ float warp_sums[4];

    if (blk < n_head) {
        // Query head
        const float* q_src = qkvg + blk * head_dim;
        float val = q_src[tid];
        float ws = mg_warp_sum(val * val);
        if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
        __syncthreads();
        __shared__ float inv;
        if (tid == 0) {
            float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
            inv = rsqrtf(tot / (float)head_dim + rms_eps) * qk_scale_factor;
        }
        __syncthreads();
        s[tid] = val * inv;
        __syncthreads();

        float out_v = s[tid];
        if (!is_full) {
            int half_d = head_dim >> 1; // 64
            int pair = (tid < half_d) ? tid : (tid - half_d);
            float inv_freq = exp2f(-((float)(2 * pair) / (float)head_dim) * log2f(rope_theta));
            float ang = (float)pos * inv_freq;
            float sn, c;
            sincosf(ang, &sn, &c);
            if (tid < half_d) {
                out_v = s[tid] * c - s[tid + half_d] * sn;
            } else {
                out_v = s[tid] * c + s[tid - half_d] * sn;
            }
        }
        q_out[blk * head_dim + tid] = out_v;
    } else if (blk < n_head + n_head_kv) {
        // Key head
        int kvh = blk - n_head;
        const float* k_src = qkvg + q_dim + kvh * head_dim;
        float val = k_src[tid];
        float ws = mg_warp_sum(val * val);
        if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
        __syncthreads();
        __shared__ float inv;
        if (tid == 0) {
            float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
            inv = rsqrtf(tot / (float)head_dim + rms_eps);
        }
        __syncthreads();
        s[tid] = val * inv;
        __syncthreads();

        float out_v = s[tid];
        if (!is_full) {
            int half_d = head_dim >> 1;
            int pair = (tid < half_d) ? tid : (tid - half_d);
            float inv_freq = exp2f(-((float)(2 * pair) / (float)head_dim) * log2f(rope_theta));
            float ang = (float)pos * inv_freq;
            float sn, c;
            sincosf(ang, &sn, &c);
            if (tid < half_d) {
                out_v = s[tid] * c - s[tid + half_d] * sn;
            } else {
                out_v = s[tid] * c + s[tid - half_d] * sn;
            }
        }
        size_t dst_off = ((size_t)kvh * kv_cap + (size_t)slot) * head_dim + tid;
        k_cache[dst_off] = __float2half(out_v);
    } else {
        // Value head
        int kvh = blk - n_head - n_head_kv;
        if (kvh < n_head_kv) {
            const float* v_src = qkvg + q_dim + kv_dim + kvh * head_dim;
            size_t dst_off = ((size_t)kvh * kv_cap + (size_t)slot) * head_dim + tid;
            v_cache[dst_off] = __float2half(v_src[tid]);
        }
    }
}

// ===========================================================================
// 6. 8-Warp 並列 GQA Decode FlashAttention + Sigmoid Output Gate 融合
// ===========================================================================

__global__ void mg_attn_decode_gated_kernel(
    const float* __restrict__ q,      // [n_head, 128]
    const float* __restrict__ gate,   // [n_head, 128] (= qkvg + q_dim + 2*kv_dim)
    const __half* __restrict__ k_cache, // [n_head_kv, kv_cap, 128]
    const __half* __restrict__ v_cache, // [n_head_kv, kv_cap, 128]
    float* __restrict__ attn_out,     // [n_head, 128]
    int n_head,
    int n_head_kv,
    int kv_cap,
    int is_full,
    const int* __restrict__ d_pos
) {
    // 1 Block = 1 Q head, 256 threads = 8 warps, head_dim = 128 -> 4 elements/lane
    int qh = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5; // 0..7
    int lane = tid & 31;
    int kvh = qh / (n_head / n_head_kv);
    int pos = d_pos[0];

    int t_end = pos + 1;
    int t_start = is_full ? 0 : ((t_end > kv_cap) ? (t_end - kv_cap) : 0);

    const float* q_ptr = q + qh * 128;
    float q0 = q_ptr[lane * 4 + 0];
    float q1 = q_ptr[lane * 4 + 1];
    float q2 = q_ptr[lane * 4 + 2];
    float q3 = q_ptr[lane * 4 + 3];

    const __half* kc_base = k_cache + (size_t)kvh * kv_cap * 128;
    const __half* vc_base = v_cache + (size_t)kvh * kv_cap * 128;

    const float inv_sqrt_d = 0.08838834764831845f; // 1 / sqrt(128)
    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = t_start + wid; t < t_end; t += 8) {
        int slot = is_full ? t : (t % kv_cap);
        const __half* kp = kc_base + (size_t)slot * 128 + lane * 4;
        const __half* vp = vc_base + (size_t)slot * 128 + lane * 4;

        float k0 = __half2float(kp[0]);
        float k1 = __half2float(kp[1]);
        float k2 = __half2float(kp[2]);
        float k3 = __half2float(kp[3]);

        float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
        dot = mg_warp_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0) * inv_sqrt_d;

        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;

        o0 = o0 * alpha + beta * __half2float(vp[0]);
        o1 = o1 * alpha + beta * __half2float(vp[1]);
        o2 = o2 * alpha + beta * __half2float(vp[2]);
        o3 = o3 * alpha + beta * __half2float(vp[3]);
        m_i = m_new;
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][128];

    if (lane == 0) {
        sm_m[wid] = m_i;
        sm_l[wid] = l_i;
    }
    sm_o[wid][lane * 4 + 0] = o0;
    sm_o[wid][lane * 4 + 1] = o1;
    sm_o[wid][lane * 4 + 2] = o2;
    sm_o[wid][lane * 4 + 3] = o3;
    __syncthreads();

    // Merge 8 warps across 128 dimensions using threads 0..127
    if (tid < 128) {
        float m_global = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                m_global = fmaxf(m_global, sm_m[w]);
            }
        }
        float l_global = 0.0f;
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                float factor = expf(sm_m[w] - m_global);
                l_global += sm_l[w] * factor;
                acc += sm_o[w][tid] * factor;
            }
        }
        float val = (l_global > 0.0f) ? (acc / l_global) : 0.0f;
        float g = gate[qh * 128 + tid];
        float sig = 1.0f / (1.0f + expf(-g));
        attn_out[qh * 128 + tid] = val * sig;
    }
}

// 6b. FlashDecoding (Split-KV across SMs: 32 heads x 4 splits = 128 blocks -> 56 SMs フル稼働!)
//     CUDA Graph 100% 互換: 短文 (kv_len < 256) は sp=0 のみ動作、長文は 4 分割並列走査!
__global__ void mg_attn_decode_splitkv_stage1_kernel(
    const float* __restrict__ q,        // [n_head, 128]
    const __half* __restrict__ k_cache, // [n_head_kv, kv_cap, 128]
    const __half* __restrict__ v_cache, // [n_head_kv, kv_cap, 128]
    float* __restrict__ part_m,         // [n_head, 4]
    float* __restrict__ part_l,         // [n_head, 4]
    float* __restrict__ part_o,         // [n_head, 4, 128]
    int n_head,
    int n_head_kv,
    int kv_cap,
    int is_full,
    const int* __restrict__ d_pos
) {
    int qh = blockIdx.x;
    int sp = blockIdx.y; // 0..3
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int kvh = qh / (n_head / n_head_kv);
    int pos = d_pos[0];

    int t_end = pos + 1;
    int t_start = is_full ? 0 : ((t_end > kv_cap) ? (t_end - kv_cap) : 0);
    int kv_len = t_end - t_start;

    int s0, s1;
    if (kv_len < 256) {
        if (sp > 0) {
            if (tid == 0) {
                part_m[qh * 4 + sp] = -1e30f;
                part_l[qh * 4 + sp] = 0.0f;
            }
            return;
        }
        s0 = t_start;
        s1 = t_end;
    } else {
        int chunk = (kv_len + 3) >> 2;
        s0 = t_start + sp * chunk;
        s1 = s0 + chunk;
        if (s1 > t_end) s1 = t_end;
        if (s0 >= s1) {
            if (tid == 0) {
                part_m[qh * 4 + sp] = -1e30f;
                part_l[qh * 4 + sp] = 0.0f;
            }
            return;
        }
    }

    const float* q_ptr = q + qh * 128;
    float q0 = q_ptr[lane * 4 + 0];
    float q1 = q_ptr[lane * 4 + 1];
    float q2 = q_ptr[lane * 4 + 2];
    float q3 = q_ptr[lane * 4 + 3];

    const __half* kc_base = k_cache + (size_t)kvh * kv_cap * 128;
    const __half* vc_base = v_cache + (size_t)kvh * kv_cap * 128;

    const float inv_sqrt_d = 0.08838834764831845f;
    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = s0 + wid; t < s1; t += 8) {
        int slot = is_full ? t : (t % kv_cap);
        const __half* kp = kc_base + (size_t)slot * 128 + lane * 4;
        const __half* vp = vc_base + (size_t)slot * 128 + lane * 4;

        float dot = q0 * __half2float(kp[0]) + q1 * __half2float(kp[1])
                  + q2 * __half2float(kp[2]) + q3 * __half2float(kp[3]);
        dot = mg_warp_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0) * inv_sqrt_d;

        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;

        o0 = o0 * alpha + beta * __half2float(vp[0]);
        o1 = o1 * alpha + beta * __half2float(vp[1]);
        o2 = o2 * alpha + beta * __half2float(vp[2]);
        o3 = o3 * alpha + beta * __half2float(vp[3]);
        m_i = m_new;
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][128];

    if (lane == 0) {
        sm_m[wid] = m_i;
        sm_l[wid] = l_i;
    }
    sm_o[wid][lane * 4 + 0] = o0;
    sm_o[wid][lane * 4 + 1] = o1;
    sm_o[wid][lane * 4 + 2] = o2;
    sm_o[wid][lane * 4 + 3] = o3;
    __syncthreads();

    if (tid < 128) {
        float m_blk = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) m_blk = fmaxf(m_blk, sm_m[w]);
        }
        float l_blk = 0.0f;
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                float factor = expf(sm_m[w] - m_blk);
                l_blk += sm_l[w] * factor;
                acc += sm_o[w][tid] * factor;
            }
        }
        if (tid == 0) {
            part_m[qh * 4 + sp] = m_blk;
            part_l[qh * 4 + sp] = l_blk;
        }
        part_o[((size_t)qh * 4 + sp) * 128 + tid] = acc;
    }
}

__global__ void mg_attn_decode_splitkv_stage2_kernel(
    const float* __restrict__ gate,   // [n_head, 128]
    const float* __restrict__ part_m, // [n_head, 4]
    const float* __restrict__ part_l, // [n_head, 4]
    const float* __restrict__ part_o, // [n_head, 4, 128]
    float* __restrict__ attn_out      // [n_head, 128]
) {
    int qh = blockIdx.x;
    int tid = threadIdx.x; // 0..127

    float m_g = -1e30f;
    float pm[4], pl[4];
    #pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
        pm[sp] = part_m[qh * 4 + sp];
        pl[sp] = part_l[qh * 4 + sp];
        if (pl[sp] > 0.0f) m_g = fmaxf(m_g, pm[sp]);
    }
    float l_g = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
        if (pl[sp] > 0.0f) {
            float factor = expf(pm[sp] - m_g);
            l_g += pl[sp] * factor;
            acc += part_o[((size_t)qh * 4 + sp) * 128 + tid] * factor;
        }
    }
    float val = (l_g > 0.0f) ? (acc / l_g) : 0.0f;
    float g = gate[qh * 128 + tid];
    float sig = 1.0f / (1.0f + expf(-g));
    attn_out[qh * 128 + tid] = val * sig;
}

// ===========================================================================
// 7. Logit Multiplier + Tanh Softcap + 2-Stage GPU Argmax
// ===========================================================================

__global__ void mg_logit_softcap_kernel(
    float* __restrict__ logits,
    int n_vocab,
    float output_multiplier,
    float softcap
) {
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int base = i4 << 2;
    if (base + 3 < n_vocab) {
        float4 v = reinterpret_cast<float4*>(logits)[i4];
        v.x *= output_multiplier;
        v.y *= output_multiplier;
        v.z *= output_multiplier;
        v.w *= output_multiplier;
        if (softcap > 0.0f) {
            float inv_sc = 1.0f / softcap;
            v.x = softcap * tanhf(v.x * inv_sc);
            v.y = softcap * tanhf(v.y * inv_sc);
            v.z = softcap * tanhf(v.z * inv_sc);
            v.w = softcap * tanhf(v.w * inv_sc);
        }
        reinterpret_cast<float4*>(logits)[i4] = v;
    } else {
        for (int idx = base; idx < n_vocab; ++idx) {
            float v = logits[idx] * output_multiplier;
            if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
            logits[idx] = v;
        }
    }
}

__global__ void mg_set_tok_pos_kernel(int* __restrict__ d_tok, int* __restrict__ d_pos, int tok, int pos) {
    d_tok[0] = tok;
    d_pos[0] = pos;
}

// ===========================================================================
// C FFI エクスポート
// ===========================================================================

extern "C" {

int mg_fwht512_zero(
    const float* d_x,
    const float* d_signs512,
    float* d_out,
    int n,
    float* d_y_zero,
    int y_len
) {
    if (n <= 0 || (n % 512) != 0) return -1;
    int blocks = n / 512;
    mg_fwht512_zero_kernel<<<blocks, 256, 0, g_swar_stream>>>(
        d_x, d_signs512, d_out, n, d_y_zero, y_len
    );
    return (int)cudaGetLastError();
}

int mg_swiglu_fwht512_zero(
    const float* d_gate,
    const float* d_up,
    const float* d_signs512,
    float* d_out,
    int n_ff,
    float* d_y_zero,
    int y_len
) {
    if (n_ff <= 0 || (n_ff % 512) != 0) return -1;
    int blocks = n_ff / 512;
    mg_swiglu_fwht512_zero_kernel<<<blocks, 256, 0, g_swar_stream>>>(
        d_gate, d_up, d_signs512, d_out, n_ff, d_y_zero, y_len
    );
    return (int)cudaGetLastError();
}

int mg_q4_0_gemv_f32(
    const uint32_t* d_q_data,
    const uint16_t* d_scales,
    const float* d_x,
    float* d_y,
    int M,
    int K
) {
    if (M >= 32768) {
        int blocks = (M + 15) / 16;
        mg_q4_0_gemv_direct_kernel<4, 4><<<blocks, 128, 0, g_swar_stream>>>(
            d_q_data, d_scales, d_x, d_y, M, K
        );
    } else {
        int blocks = (M + 15) / 16;
        mg_q4_0_gemv_smem_kernel<2, 8><<<blocks, 256, 0, g_swar_stream>>>(
            d_q_data, d_scales, d_x, d_y, M, K
        );
    }
    return (int)cudaGetLastError();
}

int mg_q8_0_gemv_f32(
    const uint32_t* d_q_data,
    const uint16_t* d_scales,
    const float* d_x,
    float* d_y,
    int M,
    int K
) {
    int blocks = (M + 15) / 16;
    if (M >= 65536) {
        mg_q8_0_gemv_smem_kernel<4, 4><<<blocks, 128, 0, g_swar_stream>>>(
            d_q_data, d_scales, d_x, d_y, M, K
        );
    } else if (K <= 4096) {
        mg_q8_0_gemv_direct_kernel<4, 4><<<blocks, 128, 0, g_swar_stream>>>(
            d_q_data, d_scales, d_x, d_y, M, K
        );
    } else {
        mg_q8_0_gemv_smem_kernel<2, 8><<<blocks, 256, 0, g_swar_stream>>>(
            d_q_data, d_scales, d_x, d_y, M, K
        );
    }
    return (int)cudaGetLastError();
}

int mg_q4_0_embd_norm_lookup(
    const uint32_t* d_embd_q,
    const uint16_t* d_embd_s,
    const int* d_token_id,
    float* d_out,
    int K,
    float eps
) {
    mg_q4_0_embd_norm_lookup_kernel<<<1, 512, 0, g_swar_stream>>>(
        d_embd_q, d_embd_s, d_token_id, d_out, K, eps
    );
    return (int)cudaGetLastError();
}

int mg_centered_rms_norm(
    const float* d_x,
    const float* d_w,
    float* d_out,
    int n,
    float eps
) {
    mg_centered_rms_norm_kernel<<<1, 512, 0, g_swar_stream>>>(
        d_x, d_w, d_out, n, eps
    );
    return (int)cudaGetLastError();
}

int mg_post_norm_add_next_norm(
    float* d_x,
    const float* d_proj,
    const float* d_w_post,
    const float* d_w_next,
    float* d_out_next,
    int n,
    float eps_post,
    float eps_next,
    int next_is_centered
) {
    mg_post_norm_add_next_norm_kernel<<<1, 1024, 0, g_swar_stream>>>(
        d_x, d_proj, d_w_post, d_w_next, d_out_next, n, eps_post, eps_next, next_is_centered
    );
    return (int)cudaGetLastError();
}

int mg_qk_norm_rope_kv_write(
    const float* d_qkvg,
    float* d_q_out,
    uint16_t* d_k_cache,
    uint16_t* d_v_cache,
    int n_head,
    int n_head_kv,
    int head_dim,
    int kv_cap,
    int is_full,
    const int* d_pos,
    float rope_theta,
    float rms_eps,
    float qk_scale_factor
) {
    int blocks = n_head + 2 * n_head_kv;
    mg_qk_norm_rope_kv_write_kernel<<<blocks, head_dim, 0, g_swar_stream>>>(
        d_qkvg,
        d_q_out,
        reinterpret_cast<__half*>(d_k_cache),
        reinterpret_cast<__half*>(d_v_cache),
        n_head,
        n_head_kv,
        head_dim,
        kv_cap,
        is_full,
        d_pos,
        rope_theta,
        rms_eps,
        qk_scale_factor
    );
    return (int)cudaGetLastError();
}

int mg_attn_decode_gated(
    const float* d_q,
    const float* d_gate,
    const uint16_t* d_k_cache,
    const uint16_t* d_v_cache,
    float* d_attn_out,
    int n_head,
    int n_head_kv,
    int kv_cap,
    int is_full,
    const int* d_pos
) {
    mg_attn_decode_gated_kernel<<<n_head, 256, 0, g_swar_stream>>>(
        d_q,
        d_gate,
        reinterpret_cast<const __half*>(d_k_cache),
        reinterpret_cast<const __half*>(d_v_cache),
        d_attn_out,
        n_head,
        n_head_kv,
        kv_cap,
        is_full,
        d_pos
    );
    return (int)cudaGetLastError();
}

int mg_attn_decode_gated_splitkv(
    const float* d_q,
    const float* d_gate,
    const uint16_t* d_k_cache,
    const uint16_t* d_v_cache,
    float* d_part_m,
    float* d_part_l,
    float* d_part_o,
    float* d_attn_out,
    int n_head,
    int n_head_kv,
    int kv_cap,
    int is_full,
    const int* d_pos
) {
    dim3 g1(n_head, 4);
    mg_attn_decode_splitkv_stage1_kernel<<<g1, 256, 0, g_swar_stream>>>(
        d_q,
        reinterpret_cast<const __half*>(d_k_cache),
        reinterpret_cast<const __half*>(d_v_cache),
        d_part_m,
        d_part_l,
        d_part_o,
        n_head,
        n_head_kv,
        kv_cap,
        is_full,
        d_pos
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    mg_attn_decode_splitkv_stage2_kernel<<<n_head, 128, 0, g_swar_stream>>>(
        d_gate, d_part_m, d_part_l, d_part_o, d_attn_out
    );
    return (int)cudaGetLastError();
}

int mg_logit_softcap(
    float* d_logits,
    int n_vocab,
    float output_multiplier,
    float softcap
) {
    int n4 = (n_vocab + 3) / 4;
    int blocks = (n4 + 255) / 256;
    mg_logit_softcap_kernel<<<blocks, 256, 0, g_swar_stream>>>(
        d_logits, n_vocab, output_multiplier, softcap
    );
    return (int)cudaGetLastError();
}

int mg_set_tok_pos(
    int* d_tok,
    int* d_pos,
    int tok,
    int pos
) {
    mg_set_tok_pos_kernel<<<1, 1, 0, g_swar_stream>>>(d_tok, d_pos, tok, pos);
    return (int)cudaGetLastError();
}

} // extern "C"

// ===========================================================================
// 8. Chunked HGEMM Prefill 用バッチオペレータ群 (Tesla P100 倍速 FP16 18.7 TFLOPS)
// ===========================================================================

static cublasHandle_t g_mg_cublas = nullptr;

static inline cublasStatus_t ensure_mg_cublas() {
    if (!g_mg_cublas) {
        cublasStatus_t st = cublasCreate(&g_mg_cublas);
        if (st != CUBLAS_STATUS_SUCCESS) return st;
        cublasSetStream(g_mg_cublas, g_swar_stream);
    }
    return CUBLAS_STATUS_SUCCESS;
}

// Q4_0 [M, K/8] + scales [M, K/32] -> W_f16 [m_tile, K] Row-Major (STG.128 完全コアレス!)
__global__ void mg_q4_0_dequant_to_f16_kernel(
    const uint32_t* __restrict__ q_data,
    const uint16_t* __restrict__ scales,
    __half* __restrict__ w_f16_out, // [m_tile, K]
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
    const uint16_t* rs = scales + (size_t)row * groups_per_row;
    uint4* out4 = reinterpret_cast<uint4*>(w_f16_out + (size_t)r * K);

    for (int w = blockIdx.x * blockDim.x + threadIdx.x; w < words_per_row; w += gridDim.x * blockDim.x) {
        uint32_t p = __ldg(rq + w);
        uint16_t sb = __ldg(rs + (w >> 2));
        float sc = __half2float(*reinterpret_cast<const __half*>(&sb));
        __half2 h0 = __floats2half2_rn((float)((int)((p >>  0) & 0xFu) - 8) * sc, (float)((int)((p >>  4) & 0xFu) - 8) * sc);
        __half2 h1 = __floats2half2_rn((float)((int)((p >>  8) & 0xFu) - 8) * sc, (float)((int)((p >> 12) & 0xFu) - 8) * sc);
        __half2 h2 = __floats2half2_rn((float)((int)((p >> 16) & 0xFu) - 8) * sc, (float)((int)((p >> 20) & 0xFu) - 8) * sc);
        __half2 h3 = __floats2half2_rn((float)((int)((p >> 24) & 0xFu) - 8) * sc, (float)((int)((p >> 28) & 0xFu) - 8) * sc);
        uint4 v;
        v.x = *reinterpret_cast<uint32_t*>(&h0);
        v.y = *reinterpret_cast<uint32_t*>(&h1);
        v.z = *reinterpret_cast<uint32_t*>(&h2);
        v.w = *reinterpret_cast<uint32_t*>(&h3);
        out4[w] = v;
    }
}

// Q8_0 [M, K/4] + scales [M, K/32] -> W_f16 [m_tile, K] Row-Major (STG.128 完全コアレス!)
__global__ void mg_q8_0_dequant_to_f16_kernel(
    const uint32_t* __restrict__ q_data,
    const uint16_t* __restrict__ scales,
    __half* __restrict__ w_f16_out, // [m_tile, K]
    int row_start,
    int m_tile,
    int K
) {
    int r = blockIdx.y;
    if (r >= m_tile) return;
    int row = row_start + r;
    int pairs_per_row = K >> 3; // 1 pair = uint2 = 8 int8 = 8 half = uint4!
    int groups_per_row = K >> 5;
    const uint2* rq2 = reinterpret_cast<const uint2*>(q_data + (size_t)row * (K >> 2));
    const uint16_t* rs = scales + (size_t)row * groups_per_row;
    uint4* out4 = reinterpret_cast<uint4*>(w_f16_out + (size_t)r * K);

    for (int w = blockIdx.x * blockDim.x + threadIdx.x; w < pairs_per_row; w += gridDim.x * blockDim.x) {
        uint2 p = __ldg(rq2 + w);
        uint16_t sb = __ldg(rs + (w >> 2));
        float sc = __half2float(*reinterpret_cast<const __half*>(&sb));
        __half2 h0 = __floats2half2_rn((float)(int8_t)(p.x & 0xFFu) * sc,        (float)(int8_t)((p.x >>  8) & 0xFFu) * sc);
        __half2 h1 = __floats2half2_rn((float)(int8_t)((p.x >> 16) & 0xFFu) * sc, (float)(int8_t)((p.x >> 24) & 0xFFu) * sc);
        __half2 h2 = __floats2half2_rn((float)(int8_t)(p.y & 0xFFu) * sc,        (float)(int8_t)((p.y >>  8) & 0xFFu) * sc);
        __half2 h3 = __floats2half2_rn((float)(int8_t)((p.y >> 16) & 0xFFu) * sc, (float)(int8_t)((p.y >> 24) & 0xFFu) * sc);
        uint4 v;
        v.x = *reinterpret_cast<uint32_t*>(&h0);
        v.y = *reinterpret_cast<uint32_t*>(&h1);
        v.z = *reinterpret_cast<uint32_t*>(&h2);
        v.w = *reinterpret_cast<uint32_t*>(&h3);
        out4[w] = v;
    }
}

__global__ void mg_f16_to_f32_vec_kernel(const __half* __restrict__ in, float* __restrict__ out, size_t n) {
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

__global__ void mg_q4_0_embd_norm_batch_kernel(
    const uint32_t* __restrict__ embd_q,
    const uint16_t* __restrict__ embd_s,
    const int* __restrict__ d_tokens, // [B]
    float* __restrict__ out,          // [B, K]
    int K,
    float eps
) {
    __shared__ float warp_sums[16];
    int b = blockIdx.x;
    int tid = threadIdx.x; // 512
    int tok = d_tokens[b];
    int words_per_row = K >> 3;
    int groups_per_row = K >> 5;
    const uint32_t* row_q = embd_q + (size_t)tok * words_per_row;
    const uint16_t* row_s = embd_s + (size_t)tok * groups_per_row;
    float* out_b = out + (size_t)b * K;

    float sq_sum = 0.0f;
    for (int w = tid; w < words_per_row; w += blockDim.x) {
        uint32_t packed = __ldg(row_q + w);
        uint16_t sb = __ldg(row_s + (w >> 2));
        float sc = __half2float(*reinterpret_cast<const __half*>(&sb));
        int base = w << 3;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = (float)((int)((packed >> (j * 4)) & 0xFu) - 8) * sc;
            out_b[base + j] = v;
            sq_sum += v * v;
        }
    }
    float ws = mg_warp_sum(sq_sum);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 16; ++i) tot += warp_sums[i];
        warp_sums[0] = rsqrtf(tot / (float)K + eps);
    }
    __syncthreads();
    float scale = warp_sums[0];
    float4* o4 = reinterpret_cast<float4*>(out_b);
    int k4 = K >> 2;
    for (int i = tid; i < k4; i += blockDim.x) {
        float4 v = o4[i];
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        o4[i] = v;
    }
}

__global__ void mg_centered_rms_norm_batch_kernel(
    const float* __restrict__ x, // [B, n]
    const float* __restrict__ w, // [n]
    float* __restrict__ out,     // [B, n]
    int n,
    float eps
) {
    __shared__ float warp_sums[32];
    int b = blockIdx.x;
    int tid = threadIdx.x; // 1024
    int n4 = n >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)b * n);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* o4 = reinterpret_cast<float4*>(out + (size_t)b * n);

    float4 x_reg[2];
    int c = 0;
    float sq = 0.0f;
    for (int i = tid; i < n4; i += 1024) {
        float4 v = x4[i];
        if (c < 2) x_reg[c] = v;
        c++;
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    float ws = mg_warp_sum(sq);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
    __syncthreads();
    if (tid < 32) {
        float tot = mg_warp_sum(warp_sums[tid]);
        if (tid == 0) warp_sums[0] = rsqrtf(tot / (float)n + eps);
    }
    __syncthreads();
    float sc = warp_sums[0];
    c = 0;
    for (int i = tid; i < n4; i += 1024) {
        float4 xv = (c < 2) ? x_reg[c] : x4[i];
        c++;
        float4 wv = w4[i];
        o4[i] = make_float4(
            xv.x * sc * (1.0f + wv.x),
            xv.y * sc * (1.0f + wv.y),
            xv.z * sc * (1.0f + wv.z),
            xv.w * sc * (1.0f + wv.w)
        );
    }
}

__global__ void mg_post_norm_add_next_norm_batch_kernel(
    float* __restrict__ x,          // [B, n]
    const float* __restrict__ proj, // [B, n]
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    float* __restrict__ out_next,   // [B, n]
    int n,
    float eps_post,
    float eps_next,
    int next_is_centered
) {
    __shared__ float warp_sums[32];
    int b = blockIdx.x;
    int tid = threadIdx.x; // 1024
    int n4 = n >> 2;
    float4* x4 = reinterpret_cast<float4*>(x + (size_t)b * n);
    const float4* p4 = reinterpret_cast<const float4*>(proj + (size_t)b * n);
    const float4* wp4 = reinterpret_cast<const float4*>(w_post);
    const float4* wn4 = reinterpret_cast<const float4*>(w_next);
    float4* o4 = reinterpret_cast<float4*>(out_next + (size_t)b * n);

    float4 p_reg[2];
    int c = 0;
    float sq_p = 0.0f;
    for (int i = tid; i < n4; i += 1024) {
        float4 pv = p4[i];
        if (c < 2) p_reg[c] = pv;
        c++;
        sq_p += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
    }
    float wsp = mg_warp_sum(sq_p);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = wsp;
    __syncthreads();
    if (tid < 32) {
        float tot = mg_warp_sum(warp_sums[tid]);
        if (tid == 0) warp_sums[0] = rsqrtf(tot / (float)n + eps_post);
    }
    __syncthreads();

    float ip = warp_sums[0];
    float4 x_reg[2];
    c = 0;
    float sq_x = 0.0f;
    for (int i = tid; i < n4; i += 1024) {
        float4 xv = x4[i];
        float4 pv = (c < 2) ? p_reg[c] : p4[i];
        float4 wp = wp4[i];
        xv.x += pv.x * ip * (1.0f + wp.x);
        xv.y += pv.y * ip * (1.0f + wp.y);
        xv.z += pv.z * ip * (1.0f + wp.z);
        xv.w += pv.w * ip * (1.0f + wp.w);
        x4[i] = xv;
        if (c < 2) x_reg[c] = xv;
        c++;
        sq_x += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    float wsx = mg_warp_sum(sq_x);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = wsx;
    __syncthreads();
    if (tid < 32) {
        float tot = mg_warp_sum(warp_sums[tid]);
        if (tid == 0) warp_sums[0] = rsqrtf(tot / (float)n + eps_next);
    }
    __syncthreads();

    float inx = warp_sums[0];
    float bias = next_is_centered ? 1.0f : 0.0f;
    c = 0;
    for (int i = tid; i < n4; i += 1024) {
        float4 xv = (c < 2) ? x_reg[c] : x4[i];
        c++;
        float4 wn = wn4[i];
        o4[i] = make_float4(
            xv.x * inx * (bias + wn.x),
            xv.y * inx * (bias + wn.y),
            xv.z * inx * (bias + wn.z),
            xv.w * inx * (bias + wn.w)
        );
    }
}

// Batch FWHT-512 -> FP16 (Grid = (n/512, B), Block = 256)
__global__ void mg_fwht512_to_f16_batch_kernel(
    const float* __restrict__ x,      // [B, n]
    const float* __restrict__ signs,  // [512] or nullptr
    __half* __restrict__ out_f16,     // [B, n]
    int n
) {
    __shared__ float s[512];
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    size_t row_off = (size_t)b * n + (size_t)blk * 512;

    float2 v = reinterpret_cast<const float2*>(x + row_off)[tid];
    if (signs != nullptr) {
        float2 sg = reinterpret_cast<const float2*>(signs)[tid];
        v.x *= sg.x; v.y *= sg.y;
    }
    float v0 = v.x + v.y;
    float v1 = v.x - v.y;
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
        float a = s[i0], bv = s[i1];
        s[i0] = a + bv;
        s[i1] = a - bv;
        __syncthreads();
    }
    const float inv_sqrt512 = 0.044194173824159216f;
    reinterpret_cast<__half2*>(out_f16 + row_off)[tid] = __floats2half2_rn(
        s[2 * tid] * inv_sqrt512, s[2 * tid + 1] * inv_sqrt512
    );
}

// Batch SwiGLU (+ optional FWHT-512) -> FP16 (Grid = (n_ff/512, B), Block = 256)
__global__ void mg_swiglu_to_f16_batch_kernel(
    const float* __restrict__ gate_up, // [B, 2 * n_ff]
    const float* __restrict__ signs,   // [512] or nullptr
    __half* __restrict__ out_f16,      // [B, n_ff]
    int n_ff,
    int apply_fwht
) {
    __shared__ float s[512];
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;
    int base = blk * 512;
    const float* row = gate_up + (size_t)b * (2 * n_ff);

    float2 gv = reinterpret_cast<const float2*>(row + base)[tid];
    float2 uv = reinterpret_cast<const float2*>(row + n_ff + base)[tid];
    float2 v;
    v.x = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
    v.y = (gv.y / (1.0f + expf(-gv.y))) * uv.y;

    size_t out_off = (size_t)b * n_ff + base;
    if (!apply_fwht) {
        reinterpret_cast<__half2*>(out_f16 + out_off)[tid] = __floats2half2_rn(v.x, v.y);
        return;
    }

    if (signs != nullptr) {
        float2 sg = reinterpret_cast<const float2*>(signs)[tid];
        v.x *= sg.x; v.y *= sg.y;
    }
    float v0 = v.x + v.y;
    float v1 = v.x - v.y;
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
        float a = s[i0], bv = s[i1];
        s[i0] = a + bv;
        s[i1] = a - bv;
        __syncthreads();
    }
    const float inv_sqrt512 = 0.044194173824159216f;
    reinterpret_cast<__half2*>(out_f16 + out_off)[tid] = __floats2half2_rn(
        s[2 * tid] * inv_sqrt512, s[2 * tid + 1] * inv_sqrt512
    );
}

// Batch QK-Norm + qk_scale_factor + Sliding-Only RoPE + KV Write (Grid = (n_head + 2*n_head_kv, B), Block = head_dim)
__global__ void mg_qk_norm_rope_kv_write_batch_kernel(
    const float* __restrict__ qkvg, // [B, 2*q_dim + 2*kv_dim]
    float* __restrict__ q_out,      // [B, q_dim]
    __half* __restrict__ k_cache,   // [n_head_kv, kv_cap, head_dim]
    __half* __restrict__ v_cache,   // [n_head_kv, kv_cap, head_dim]
    int n_head,
    int n_head_kv,
    int head_dim,
    int kv_cap,
    int is_full,
    int start_pos,
    float rope_theta,
    float rms_eps,
    float qk_scale_factor
) {
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int pos = start_pos + b;
    int slot = is_full ? pos : (pos % kv_cap);
    int q_dim = n_head * head_dim;
    int kv_dim = n_head_kv * head_dim;
    int stride = q_dim * 2 + kv_dim * 2;
    const float* qkvg_b = qkvg + (size_t)b * stride;

    __shared__ float s[128];
    __shared__ float warp_sums[4];

    if (blk < n_head) {
        const float* q_src = qkvg_b + blk * head_dim;
        float val = q_src[tid];
        float ws = mg_warp_sum(val * val);
        if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
        __syncthreads();
        __shared__ float inv;
        if (tid == 0) {
            float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
            inv = rsqrtf(tot / (float)head_dim + rms_eps) * qk_scale_factor;
        }
        __syncthreads();
        s[tid] = val * inv;
        __syncthreads();

        float out_v = s[tid];
        if (!is_full) {
            int half_d = head_dim >> 1;
            int pair = (tid < half_d) ? tid : (tid - half_d);
            float inv_freq = exp2f(-((float)(2 * pair) / (float)head_dim) * log2f(rope_theta));
            float ang = (float)pos * inv_freq;
            float sn, c;
            sincosf(ang, &sn, &c);
            out_v = (tid < half_d) ? (s[tid] * c - s[tid + half_d] * sn) : (s[tid] * c + s[tid - half_d] * sn);
        }
        q_out[(size_t)b * q_dim + blk * head_dim + tid] = out_v;
    } else if (blk < n_head + n_head_kv) {
        int kvh = blk - n_head;
        const float* k_src = qkvg_b + q_dim + kvh * head_dim;
        float val = k_src[tid];
        float ws = mg_warp_sum(val * val);
        if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
        __syncthreads();
        __shared__ float inv;
        if (tid == 0) {
            float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
            inv = rsqrtf(tot / (float)head_dim + rms_eps);
        }
        __syncthreads();
        s[tid] = val * inv;
        __syncthreads();

        float out_v = s[tid];
        if (!is_full) {
            int half_d = head_dim >> 1;
            int pair = (tid < half_d) ? tid : (tid - half_d);
            float inv_freq = exp2f(-((float)(2 * pair) / (float)head_dim) * log2f(rope_theta));
            float ang = (float)pos * inv_freq;
            float sn, c;
            sincosf(ang, &sn, &c);
            out_v = (tid < half_d) ? (s[tid] * c - s[tid + half_d] * sn) : (s[tid] * c + s[tid - half_d] * sn);
        }
        size_t dst_off = ((size_t)kvh * kv_cap + (size_t)slot) * head_dim + tid;
        k_cache[dst_off] = __float2half(out_v);
    } else {
        int kvh = blk - n_head - n_head_kv;
        if (kvh < n_head_kv) {
            const float* v_src = qkvg_b + q_dim + kv_dim + kvh * head_dim;
            size_t dst_off = ((size_t)kvh * kv_cap + (size_t)slot) * head_dim + tid;
            v_cache[dst_off] = __float2half(v_src[tid]);
        }
    }
}

// Batch Causal Sliding/Full FlashAttention + Sigmoid Gate (Grid = (n_head, B), Block = 256)
__global__ void mg_attn_prefill_gated_batch_kernel(
    const float* __restrict__ q,        // [B, q_dim]
    const float* __restrict__ qkvg,     // [B, 2*q_dim + 2*kv_dim] (gate is at offset q_dim + 2*kv_dim)
    const __half* __restrict__ k_cache, // [n_head_kv, kv_cap, 128]
    const __half* __restrict__ v_cache, // [n_head_kv, kv_cap, 128]
    float* __restrict__ attn_out,       // [B, q_dim]
    int n_head,
    int n_head_kv,
    int kv_cap,
    int is_full,
    int start_pos
) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int kvh = qh / (n_head / n_head_kv);
    int pos = start_pos + b;
    int q_dim = n_head * 128;
    int kv_dim = n_head_kv * 128;
    int stride = q_dim * 2 + kv_dim * 2;

    int t_end = pos + 1;
    int t_start = is_full ? 0 : ((t_end > kv_cap) ? (t_end - kv_cap) : 0);

    const float* q_ptr = q + (size_t)b * q_dim + qh * 128;
    float q0 = q_ptr[lane * 4 + 0];
    float q1 = q_ptr[lane * 4 + 1];
    float q2 = q_ptr[lane * 4 + 2];
    float q3 = q_ptr[lane * 4 + 3];

    const __half* kc_base = k_cache + (size_t)kvh * kv_cap * 128;
    const __half* vc_base = v_cache + (size_t)kvh * kv_cap * 128;

    const float inv_sqrt_d = 0.08838834764831845f;
    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = t_start + wid; t < t_end; t += 8) {
        int slot = is_full ? t : (t % kv_cap);
        const __half* kp = kc_base + (size_t)slot * 128 + lane * 4;
        const __half* vp = vc_base + (size_t)slot * 128 + lane * 4;

        float dot = q0 * __half2float(kp[0]) + q1 * __half2float(kp[1])
                  + q2 * __half2float(kp[2]) + q3 * __half2float(kp[3]);
        dot = mg_warp_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0) * inv_sqrt_d;

        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;

        o0 = o0 * alpha + beta * __half2float(vp[0]);
        o1 = o1 * alpha + beta * __half2float(vp[1]);
        o2 = o2 * alpha + beta * __half2float(vp[2]);
        o3 = o3 * alpha + beta * __half2float(vp[3]);
        m_i = m_new;
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][128];

    if (lane == 0) {
        sm_m[wid] = m_i;
        sm_l[wid] = l_i;
    }
    sm_o[wid][lane * 4 + 0] = o0;
    sm_o[wid][lane * 4 + 1] = o1;
    sm_o[wid][lane * 4 + 2] = o2;
    sm_o[wid][lane * 4 + 3] = o3;
    __syncthreads();

    if (tid < 128) {
        float m_global = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) m_global = fmaxf(m_global, sm_m[w]);
        }
        float l_global = 0.0f;
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                float factor = expf(sm_m[w] - m_global);
                l_global += sm_l[w] * factor;
                acc += sm_o[w][tid] * factor;
            }
        }
        float val = (l_global > 0.0f) ? (acc / l_global) : 0.0f;
        const float* gate_b = qkvg + (size_t)b * stride + q_dim + 2 * kv_dim;
        float g = gate_b[qh * 128 + tid];
        float sig = 1.0f / (1.0f + expf(-g));
        attn_out[(size_t)b * q_dim + qh * 128 + tid] = val * sig;
    }
}

extern "C" {

int mg_q4_0_gemm_f32(
    const uint32_t* d_q_data,
    const uint16_t* d_scales,
    const uint16_t* d_x_f16,
    uint16_t* d_w_f16_tmp,
    uint16_t* d_y_f16_tmp,
    float* d_y_f32,
    int B, int M, int K, int max_tile_m, int use_fp32_accum
) {
    if (ensure_mg_cublas() != CUBLAS_STATUS_SUCCESS) return -1;
    const __half h_alpha = __float2half(1.0f), h_beta = __float2half(0.0f);
    const float f_alpha = 1.0f, f_beta = 0.0f;

    for (int row_start = 0; row_start < M; row_start += max_tile_m) {
        int m_tile = (M - row_start < max_tile_m) ? (M - row_start) : max_tile_m;
        dim3 dgrid(1, m_tile);
        mg_q4_0_dequant_to_f16_kernel<<<dgrid, 256, 0, g_swar_stream>>>(
            d_q_data, d_scales, reinterpret_cast<__half*>(d_w_f16_tmp), row_start, m_tile, K
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;

        cublasStatus_t st;
        if (use_fp32_accum) {
            st = cublasGemmEx(
                g_mg_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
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
                g_mg_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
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
        mg_f16_to_f32_vec_kernel<<<(n8 + 255) / 256, 256, 0, g_swar_stream>>>(
            reinterpret_cast<const __half*>(d_y_f16_tmp), d_y_f32, total
        );
    }
    return (int)cudaGetLastError();
}

int mg_q8_0_gemm_f32(
    const uint32_t* d_q_data,
    const uint16_t* d_scales,
    const uint16_t* d_x_f16,
    uint16_t* d_w_f16_tmp,
    uint16_t* d_y_f16_tmp,
    float* d_y_f32,
    int B, int M, int K, int max_tile_m, int use_fp32_accum
) {
    if (ensure_mg_cublas() != CUBLAS_STATUS_SUCCESS) return -1;
    const __half h_alpha = __float2half(1.0f), h_beta = __float2half(0.0f);
    const float f_alpha = 1.0f, f_beta = 0.0f;

    for (int row_start = 0; row_start < M; row_start += max_tile_m) {
        int m_tile = (M - row_start < max_tile_m) ? (M - row_start) : max_tile_m;
        dim3 dgrid(1, m_tile);
        mg_q8_0_dequant_to_f16_kernel<<<dgrid, 256, 0, g_swar_stream>>>(
            d_q_data, d_scales, reinterpret_cast<__half*>(d_w_f16_tmp), row_start, m_tile, K
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;

        cublasStatus_t st;
        if (use_fp32_accum) {
            st = cublasGemmEx(
                g_mg_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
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
                g_mg_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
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
        mg_f16_to_f32_vec_kernel<<<(n8 + 255) / 256, 256, 0, g_swar_stream>>>(
            reinterpret_cast<const __half*>(d_y_f16_tmp), d_y_f32, total
        );
    }
    return (int)cudaGetLastError();
}

int mg_q4_0_embd_norm_batch(
    const uint32_t* d_embd_q, const uint16_t* d_embd_s,
    const int* d_tokens, float* d_out, int B, int K, float eps
) {
    mg_q4_0_embd_norm_batch_kernel<<<B, 512, 0, g_swar_stream>>>(d_embd_q, d_embd_s, d_tokens, d_out, K, eps);
    return (int)cudaGetLastError();
}

int mg_centered_rms_norm_batch(const float* d_x, const float* d_w, float* d_out, int B, int n, float eps) {
    mg_centered_rms_norm_batch_kernel<<<B, 1024, 0, g_swar_stream>>>(d_x, d_w, d_out, n, eps);
    return (int)cudaGetLastError();
}

int mg_post_norm_add_next_norm_batch(
    float* d_x, const float* d_proj, const float* d_w_post, const float* d_w_next,
    float* d_out_next, int B, int n, float eps_post, float eps_next, int next_is_centered
) {
    mg_post_norm_add_next_norm_batch_kernel<<<B, 1024, 0, g_swar_stream>>>(
        d_x, d_proj, d_w_post, d_w_next, d_out_next, n, eps_post, eps_next, next_is_centered
    );
    return (int)cudaGetLastError();
}

int mg_fwht512_to_f16_batch(const float* d_x, const float* d_signs512, uint16_t* d_out_f16, int B, int n) {
    dim3 grid(n / 512, B);
    mg_fwht512_to_f16_batch_kernel<<<grid, 256, 0, g_swar_stream>>>(
        d_x, d_signs512, reinterpret_cast<__half*>(d_out_f16), n
    );
    return (int)cudaGetLastError();
}

int mg_swiglu_to_f16_batch(
    const float* d_gate_up, const float* d_signs512, uint16_t* d_out_f16, int B, int n_ff, int apply_fwht
) {
    dim3 grid(n_ff / 512, B);
    mg_swiglu_to_f16_batch_kernel<<<grid, 256, 0, g_swar_stream>>>(
        d_gate_up, d_signs512, reinterpret_cast<__half*>(d_out_f16), n_ff, apply_fwht
    );
    return (int)cudaGetLastError();
}

int mg_qk_norm_rope_kv_write_batch(
    const float* d_qkvg, float* d_q_out, uint16_t* d_k_cache, uint16_t* d_v_cache,
    int B, int n_head, int n_head_kv, int head_dim, int kv_cap, int is_full,
    int start_pos, float rope_theta, float rms_eps, float qk_scale_factor
) {
    dim3 grid(n_head + 2 * n_head_kv, B);
    mg_qk_norm_rope_kv_write_batch_kernel<<<grid, head_dim, 0, g_swar_stream>>>(
        d_qkvg, d_q_out, reinterpret_cast<__half*>(d_k_cache), reinterpret_cast<__half*>(d_v_cache),
        n_head, n_head_kv, head_dim, kv_cap, is_full, start_pos, rope_theta, rms_eps, qk_scale_factor
    );
    return (int)cudaGetLastError();
}

int mg_attn_prefill_gated_batch(
    const float* d_q, const float* d_qkvg, const uint16_t* d_k_cache, const uint16_t* d_v_cache,
    float* d_attn_out, int B, int n_head, int n_head_kv, int kv_cap, int is_full, int start_pos
) {
    dim3 grid(n_head, B);
    mg_attn_prefill_gated_batch_kernel<<<grid, 256, 0, g_swar_stream>>>(
        d_q, d_qkvg, reinterpret_cast<const __half*>(d_k_cache), reinterpret_cast<const __half*>(d_v_cache),
        d_attn_out, n_head, n_head_kv, kv_cap, is_full, start_pos
    );
    return (int)cudaGetLastError();
}

} // extern "C"

// ===========================================================================
// 11. Full-Attention 専用 Group-32 Q4_0 KV キャッシュ (NoPE 13層向け, VRAM 3.55x 削減!)
//     - k_q4 / v_q4: [n_head_kv, kv_cap, 32] uint16_t (1 u16 = 4 nibbles = 4 elements)
//     - k_s  / v_s : [n_head_kv, kv_cap,  4] __half   (1 scale / 32 elements)
// ===========================================================================

__device__ __forceinline__ void mg_write_q4_head128(
    float val, int tid, uint16_t* __restrict__ q4_dst, __half* __restrict__ s_dst
) {
    int wid = tid >> 5;   // 0..3 (group index)
    int lane = tid & 31;  // 0..31
    float amax = fabsf(val);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float d = amax * (1.0f / 7.0f);
    float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(val * inv_d);
    q = (q < -7) ? -7 : ((q > 7) ? 7 : q);
    uint32_t nib = (uint32_t)(q + 8);
    uint32_t n1 = __shfl_down_sync(0xffffffffu, nib, 1);
    uint32_t n2 = __shfl_down_sync(0xffffffffu, nib, 2);
    uint32_t n3 = __shfl_down_sync(0xffffffffu, nib, 3);
    if ((lane & 3) == 0) {
        q4_dst[wid * 8 + (lane >> 2)] = (uint16_t)(nib | (n1 << 4) | (n2 << 8) | (n3 << 12));
    }
    if (lane == 0) {
        s_dst[wid] = __float2half(d);
    }
}

__global__ void mg_qk_norm_kv_write_q4_full_kernel(
    const float* __restrict__ qkvg,
    float* __restrict__ q_out,
    uint16_t* __restrict__ k_q4,
    __half* __restrict__ k_s,
    uint16_t* __restrict__ v_q4,
    __half* __restrict__ v_s,
    int n_head, int n_head_kv, int head_dim, int kv_cap,
    const int* __restrict__ d_pos, float rms_eps, float qk_scale_factor
) {
    int blk = blockIdx.x;
    int tid = threadIdx.x; // 0..127
    int pos = d_pos[0];
    int q_dim = n_head * head_dim;
    int kv_dim = n_head_kv * head_dim;
    __shared__ float warp_sums[4];
    __shared__ float inv;

    if (blk < n_head) {
        const float* q_src = qkvg + blk * head_dim;
        float val = q_src[tid];
        float ws = mg_warp_sum(val * val);
        if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
        __syncthreads();
        if (tid == 0) {
            float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
            inv = rsqrtf(tot / (float)head_dim + rms_eps) * qk_scale_factor;
        }
        __syncthreads();
        q_out[blk * head_dim + tid] = val * inv;
    } else if (blk < n_head + n_head_kv) {
        int kvh = blk - n_head;
        const float* k_src = qkvg + q_dim + kvh * head_dim;
        float val = k_src[tid];
        float ws = mg_warp_sum(val * val);
        if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
        __syncthreads();
        if (tid == 0) {
            float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
            inv = rsqrtf(tot / (float)head_dim + rms_eps);
        }
        __syncthreads();
        size_t tok_idx = (size_t)kvh * kv_cap + (size_t)pos;
        mg_write_q4_head128(val * inv, tid, k_q4 + tok_idx * 32, k_s + tok_idx * 4);
    } else {
        int kvh = blk - n_head - n_head_kv;
        if (kvh < n_head_kv) {
            const float* v_src = qkvg + q_dim + kv_dim + kvh * head_dim;
            size_t tok_idx = (size_t)kvh * kv_cap + (size_t)pos;
            mg_write_q4_head128(v_src[tid], tid, v_q4 + tok_idx * 32, v_s + tok_idx * 4);
        }
    }
}

__global__ void mg_qk_norm_kv_write_q4_full_batch_kernel(
    const float* __restrict__ qkvg,
    float* __restrict__ q_out,
    uint16_t* __restrict__ k_q4,
    __half* __restrict__ k_s,
    uint16_t* __restrict__ v_q4,
    __half* __restrict__ v_s,
    int n_head, int n_head_kv, int head_dim, int kv_cap,
    int start_pos, float rms_eps, float qk_scale_factor
) {
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int pos = start_pos + b;
    int q_dim = n_head * head_dim;
    int kv_dim = n_head_kv * head_dim;
    int stride = q_dim * 2 + kv_dim * 2;
    const float* qkvg_b = qkvg + (size_t)b * stride;
    __shared__ float warp_sums[4];
    __shared__ float inv;

    if (blk < n_head) {
        const float* q_src = qkvg_b + blk * head_dim;
        float val = q_src[tid];
        float ws = mg_warp_sum(val * val);
        if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
        __syncthreads();
        if (tid == 0) {
            float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
            inv = rsqrtf(tot / (float)head_dim + rms_eps) * qk_scale_factor;
        }
        __syncthreads();
        q_out[(size_t)b * q_dim + blk * head_dim + tid] = val * inv;
    } else if (blk < n_head + n_head_kv) {
        int kvh = blk - n_head;
        const float* k_src = qkvg_b + q_dim + kvh * head_dim;
        float val = k_src[tid];
        float ws = mg_warp_sum(val * val);
        if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
        __syncthreads();
        if (tid == 0) {
            float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
            inv = rsqrtf(tot / (float)head_dim + rms_eps);
        }
        __syncthreads();
        size_t tok_idx = (size_t)kvh * kv_cap + (size_t)pos;
        mg_write_q4_head128(val * inv, tid, k_q4 + tok_idx * 32, k_s + tok_idx * 4);
    } else {
        int kvh = blk - n_head - n_head_kv;
        if (kvh < n_head_kv) {
            const float* v_src = qkvg_b + q_dim + kv_dim + kvh * head_dim;
            size_t tok_idx = (size_t)kvh * kv_cap + (size_t)pos;
            mg_write_q4_head128(v_src[tid], tid, v_q4 + tok_idx * 32, v_s + tok_idx * 4);
        }
    }
}

__global__ void mg_attn_decode_q4_full_splitkv_stage1_kernel(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_q4,
    const __half* __restrict__ k_s,
    const uint16_t* __restrict__ v_q4,
    const __half* __restrict__ v_s,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head, int n_head_kv, int kv_cap, const int* __restrict__ d_pos
) {
    int qh = blockIdx.x;
    int sp = blockIdx.y; // 0..3
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g_idx = lane >> 3; // 0..3
    int kvh = qh / (n_head / n_head_kv);
    int t_end = d_pos[0] + 1;

    int s0, s1;
    if (t_end < 256) {
        if (sp > 0) {
            if (tid == 0) { part_m[qh * 4 + sp] = -1e30f; part_l[qh * 4 + sp] = 0.0f; }
            return;
        }
        s0 = 0; s1 = t_end;
    } else {
        int chunk = (t_end + 3) >> 2;
        s0 = sp * chunk;
        s1 = s0 + chunk;
        if (s1 > t_end) s1 = t_end;
        if (s0 >= s1) {
            if (tid == 0) { part_m[qh * 4 + sp] = -1e30f; part_l[qh * 4 + sp] = 0.0f; }
            return;
        }
    }

    const float* q_ptr = q + qh * 128;
    float q0 = q_ptr[lane * 4 + 0], q1 = q_ptr[lane * 4 + 1];
    float q2 = q_ptr[lane * 4 + 2], q3 = q_ptr[lane * 4 + 3];

    const uint16_t* kq_base = k_q4 + (size_t)kvh * kv_cap * 32;
    const __half*   ks_base = k_s  + (size_t)kvh * kv_cap * 4;
    const uint16_t* vq_base = v_q4 + (size_t)kvh * kv_cap * 32;
    const __half*   vs_base = v_s  + (size_t)kvh * kv_cap * 4;

    const float inv_sqrt_d = 0.08838834764831845f;
    float m_i = -1e30f, l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = s0 + wid; t < s1; t += 8) {
        uint16_t pk = __ldg(kq_base + (size_t)t * 32 + lane);
        float ks = __half2float(__ldg(ks_base + (size_t)t * 4 + g_idx));
        float dot = (q0 * ((float)((pk >>  0) & 0xFu) - 8.0f)
                   + q1 * ((float)((pk >>  4) & 0xFu) - 8.0f)
                   + q2 * ((float)((pk >>  8) & 0xFu) - 8.0f)
                   + q3 * ((float)((pk >> 12) & 0xFu) - 8.0f)) * ks;
        dot = mg_warp_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0) * inv_sqrt_d;

        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;

        uint16_t pv = __ldg(vq_base + (size_t)t * 32 + lane);
        float bvs = beta * __half2float(__ldg(vs_base + (size_t)t * 4 + g_idx));
        o0 = fmaf(o0, alpha, bvs * ((float)((pv >>  0) & 0xFu) - 8.0f));
        o1 = fmaf(o1, alpha, bvs * ((float)((pv >>  4) & 0xFu) - 8.0f));
        o2 = fmaf(o2, alpha, bvs * ((float)((pv >>  8) & 0xFu) - 8.0f));
        o3 = fmaf(o3, alpha, bvs * ((float)((pv >> 12) & 0xFu) - 8.0f));
        m_i = m_new;
    }

    __shared__ float sm_m[8], sm_l[8], sm_o[8][128];
    if (lane == 0) { sm_m[wid] = m_i; sm_l[wid] = l_i; }
    sm_o[wid][lane * 4 + 0] = o0; sm_o[wid][lane * 4 + 1] = o1;
    sm_o[wid][lane * 4 + 2] = o2; sm_o[wid][lane * 4 + 3] = o3;
    __syncthreads();

    if (tid < 128) {
        float m_blk = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (sm_l[w] > 0.0f) m_blk = fmaxf(m_blk, sm_m[w]);
        float l_blk = 0.0f, acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                float factor = expf(sm_m[w] - m_blk);
                l_blk += sm_l[w] * factor;
                acc += sm_o[w][tid] * factor;
            }
        }
        if (tid == 0) { part_m[qh * 4 + sp] = m_blk; part_l[qh * 4 + sp] = l_blk; }
        part_o[((size_t)qh * 4 + sp) * 128 + tid] = acc;
    }
}

__global__ void mg_attn_prefill_q4_full_batch_kernel(
    const float* __restrict__ q,
    const float* __restrict__ qkvg,
    const uint16_t* __restrict__ k_q4,
    const __half* __restrict__ k_s,
    const uint16_t* __restrict__ v_q4,
    const __half* __restrict__ v_s,
    float* __restrict__ attn_out,
    int n_head, int n_head_kv, int kv_cap, int start_pos
) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g_idx = lane >> 3;
    int kvh = qh / (n_head / n_head_kv);
    int pos = start_pos + b;
    int q_dim = n_head * 128;
    int kv_dim = n_head_kv * 128;
    int stride = q_dim * 2 + kv_dim * 2;
    int t_end = pos + 1;

    const float* q_ptr = q + (size_t)b * q_dim + qh * 128;
    float q0 = q_ptr[lane * 4 + 0], q1 = q_ptr[lane * 4 + 1];
    float q2 = q_ptr[lane * 4 + 2], q3 = q_ptr[lane * 4 + 3];

    const uint16_t* kq_base = k_q4 + (size_t)kvh * kv_cap * 32;
    const __half*   ks_base = k_s  + (size_t)kvh * kv_cap * 4;
    const uint16_t* vq_base = v_q4 + (size_t)kvh * kv_cap * 32;
    const __half*   vs_base = v_s  + (size_t)kvh * kv_cap * 4;

    const float inv_sqrt_d = 0.08838834764831845f;
    float m_i = -1e30f, l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = wid; t < t_end; t += 8) {
        uint16_t pk = __ldg(kq_base + (size_t)t * 32 + lane);
        float ks = __half2float(__ldg(ks_base + (size_t)t * 4 + g_idx));
        float dot = (q0 * ((float)((pk >>  0) & 0xFu) - 8.0f)
                   + q1 * ((float)((pk >>  4) & 0xFu) - 8.0f)
                   + q2 * ((float)((pk >>  8) & 0xFu) - 8.0f)
                   + q3 * ((float)((pk >> 12) & 0xFu) - 8.0f)) * ks;
        dot = mg_warp_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0) * inv_sqrt_d;

        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;

        uint16_t pv = __ldg(vq_base + (size_t)t * 32 + lane);
        float bvs = beta * __half2float(__ldg(vs_base + (size_t)t * 4 + g_idx));
        o0 = fmaf(o0, alpha, bvs * ((float)((pv >>  0) & 0xFu) - 8.0f));
        o1 = fmaf(o1, alpha, bvs * ((float)((pv >>  4) & 0xFu) - 8.0f));
        o2 = fmaf(o2, alpha, bvs * ((float)((pv >>  8) & 0xFu) - 8.0f));
        o3 = fmaf(o3, alpha, bvs * ((float)((pv >> 12) & 0xFu) - 8.0f));
        m_i = m_new;
    }

    __shared__ float sm_m[8], sm_l[8], sm_o[8][128];
    if (lane == 0) { sm_m[wid] = m_i; sm_l[wid] = l_i; }
    sm_o[wid][lane * 4 + 0] = o0; sm_o[wid][lane * 4 + 1] = o1;
    sm_o[wid][lane * 4 + 2] = o2; sm_o[wid][lane * 4 + 3] = o3;
    __syncthreads();

    if (tid < 128) {
        float m_global = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (sm_l[w] > 0.0f) m_global = fmaxf(m_global, sm_m[w]);
        float l_global = 0.0f, acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                float factor = expf(sm_m[w] - m_global);
                l_global += sm_l[w] * factor;
                acc += sm_o[w][tid] * factor;
            }
        }
        float val = (l_global > 0.0f) ? (acc / l_global) : 0.0f;
        const float* gate_b = qkvg + (size_t)b * stride + q_dim + 2 * kv_dim;
        float g = gate_b[qh * 128 + tid];
        attn_out[(size_t)b * q_dim + qh * 128 + tid] = val / (1.0f + expf(-g));
    }
}

extern "C" {

int mg_qk_norm_kv_write_q4_full(
    const float* d_qkvg, float* d_q_out,
    uint16_t* d_k_q4, uint16_t* d_k_s, uint16_t* d_v_q4, uint16_t* d_v_s,
    int n_head, int n_head_kv, int head_dim, int kv_cap,
    const int* d_pos, float rms_eps, float qk_scale_factor
) {
    int blocks = n_head + 2 * n_head_kv;
    mg_qk_norm_kv_write_q4_full_kernel<<<blocks, head_dim, 0, g_swar_stream>>>(
        d_qkvg, d_q_out, d_k_q4, reinterpret_cast<__half*>(d_k_s),
        d_v_q4, reinterpret_cast<__half*>(d_v_s),
        n_head, n_head_kv, head_dim, kv_cap, d_pos, rms_eps, qk_scale_factor
    );
    return (int)cudaGetLastError();
}

int mg_qk_norm_kv_write_q4_full_batch(
    const float* d_qkvg, float* d_q_out,
    uint16_t* d_k_q4, uint16_t* d_k_s, uint16_t* d_v_q4, uint16_t* d_v_s,
    int B, int n_head, int n_head_kv, int head_dim, int kv_cap,
    int start_pos, float rms_eps, float qk_scale_factor
) {
    dim3 grid(n_head + 2 * n_head_kv, B);
    mg_qk_norm_kv_write_q4_full_batch_kernel<<<grid, head_dim, 0, g_swar_stream>>>(
        d_qkvg, d_q_out, d_k_q4, reinterpret_cast<__half*>(d_k_s),
        d_v_q4, reinterpret_cast<__half*>(d_v_s),
        n_head, n_head_kv, head_dim, kv_cap, start_pos, rms_eps, qk_scale_factor
    );
    return (int)cudaGetLastError();
}

int mg_attn_decode_q4_full_splitkv(
    const float* d_q, const float* d_gate,
    const uint16_t* d_k_q4, const uint16_t* d_k_s,
    const uint16_t* d_v_q4, const uint16_t* d_v_s,
    float* d_part_m, float* d_part_l, float* d_part_o, float* d_attn_out,
    int n_head, int n_head_kv, int kv_cap, const int* d_pos
) {
    dim3 g1(n_head, 4);
    mg_attn_decode_q4_full_splitkv_stage1_kernel<<<g1, 256, 0, g_swar_stream>>>(
        d_q, d_k_q4, reinterpret_cast<const __half*>(d_k_s),
        d_v_q4, reinterpret_cast<const __half*>(d_v_s),
        d_part_m, d_part_l, d_part_o, n_head, n_head_kv, kv_cap, d_pos
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    mg_attn_decode_splitkv_stage2_kernel<<<n_head, 128, 0, g_swar_stream>>>(
        d_gate, d_part_m, d_part_l, d_part_o, d_attn_out
    );
    return (int)cudaGetLastError();
}

int mg_attn_prefill_q4_full_batch(
    const float* d_q, const float* d_qkvg,
    const uint16_t* d_k_q4, const uint16_t* d_k_s,
    const uint16_t* d_v_q4, const uint16_t* d_v_s,
    float* d_attn_out, int B, int n_head, int n_head_kv, int kv_cap, int start_pos
) {
    dim3 grid(n_head, B);
    mg_attn_prefill_q4_full_batch_kernel<<<grid, 256, 0, g_swar_stream>>>(
        d_q, d_qkvg, d_k_q4, reinterpret_cast<const __half*>(d_k_s),
        d_v_q4, reinterpret_cast<const __half*>(d_v_s),
        d_attn_out, n_head, n_head_kv, kv_cap, start_pos
    );
    return (int)cudaGetLastError();
}

} // extern "C"
