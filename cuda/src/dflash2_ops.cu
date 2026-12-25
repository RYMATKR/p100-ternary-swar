// ===========================================================================
// DFlash-2 Speculative Decoding & Outer-Product H2 Batch-B Verify Kernels
// Target: Tesla P100 (sm_60, 56 SMs, FP16x2 __hfma2 21.2 TFLOPS, 0 RAM offload)
// ===========================================================================

#include "swar_common.cuh"
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

extern cudaStream_t g_swar_stream;

namespace {

__device__ __forceinline__ float df2_warp_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ __half2 df2_nib2_h2(uint32_t p, __half2 h_bias) {
    uint32_t raw = ((p & 0x000Fu) | ((p & 0x00F0u) << 12)) | 0x64006400u;
    return __hadd2(*reinterpret_cast<const __half2*>(&raw), h_bias);
}

__device__ __forceinline__ __half2 df2_i8x2_to_h2(uint32_t p, __half2 h_bias) {
    uint32_t u0 = (p & 0xFFu) ^ 0x80u;
    uint32_t u1 = ((p >> 8) & 0xFFu) ^ 0x80u;
    uint32_t raw = (u0 | (u1 << 16)) | 0x64006400u;
    return __hadd2(*reinterpret_cast<const __half2*>(&raw), h_bias);
}

// ===========================================================================
// 1. Pre-scaled F32 -> FP16 Batch Conversion & SwiGLU -> Scaled FP16 / F32
// ===========================================================================

__global__ void mg_f32_to_f16_scaled_batch_kernel(
    const float* __restrict__ in,
    __half* __restrict__ out,
    size_t total,
    float scale
) {
    size_t i4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t base = i4 << 2;
    if (base + 3 < total) {
        float4 v = reinterpret_cast<const float4*>(in)[i4];
        __half2 h0 = __floats2half2_rn(v.x * scale, v.y * scale);
        __half2 h1 = __floats2half2_rn(v.z * scale, v.w * scale);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&h0);
        u.y = *reinterpret_cast<uint32_t*>(&h1);
        reinterpret_cast<uint2*>(out)[i4] = u;
    } else {
        for (size_t idx = base; idx < total && idx < base + 4; ++idx) {
            out[idx] = __float2half(in[idx] * scale);
        }
    }
}

__global__ void mg_fwht512_batch_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    float* __restrict__ out,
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
        int i0 = (group << 1) * len + off;
        int i1 = i0 + len;
        float a = s[i0], bv = s[i1];
        s[i0] = a + bv;
        s[i1] = a - bv;
        __syncthreads();
    }
    const float inv_sqrt512 = 0.044194173824159216f;
    reinterpret_cast<float2*>(out + row_off)[tid] = make_float2(
        s[2 * tid] * inv_sqrt512,
        s[2 * tid + 1] * inv_sqrt512
    );
}

__global__ void mg_swiglu_fwht512_batch_f32_kernel(
    const float* __restrict__ gate_up, // [B, 2 * n_ff]
    const float* __restrict__ signs,
    float* __restrict__ out_f32,       // [B, n_ff]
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
        reinterpret_cast<float2*>(out_f32 + out_off)[tid] = v;
        return;
    }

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
        int i0 = (group << 1) * len + off;
        int i1 = i0 + len;
        float a = s[i0], bv = s[i1];
        s[i0] = a + bv;
        s[i1] = a - bv;
        __syncthreads();
    }
    const float inv_sqrt512 = 0.044194173824159216f;
    reinterpret_cast<float2*>(out_f32 + out_off)[tid] = make_float2(
        s[2 * tid] * inv_sqrt512,
        s[2 * tid + 1] * inv_sqrt512
    );
}

__global__ void mg_swiglu_to_f16_scaled_batch_kernel(
    const float* __restrict__ gate_up, // [B, 2 * n_ff]
    __half* __restrict__ out_f16,      // [B, n_ff]
    int n_ff,
    float scale
) {
    int b = blockIdx.y;
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx + 1 >= n_ff) return;
    const float* row = gate_up + (size_t)b * (2 * n_ff);
    float2 gv = *reinterpret_cast<const float2*>(row + idx);
    float2 uv = *reinterpret_cast<const float2*>(row + n_ff + idx);
    float v0 = (gv.x / (1.0f + expf(-gv.x))) * uv.x * scale;
    float v1 = (gv.y / (1.0f + expf(-gv.y))) * uv.y * scale;
    *reinterpret_cast<__half2*>(out_f16 + (size_t)b * n_ff + idx) = __floats2half2_rn(v0, v1);
}

// ===========================================================================
// 2. Outer-Product v2 FP16x2 (__hfma2, 21.2 TFLOPS) Fused Q4_0 / Q8_0 Batch GEMM
//    - Q4_0: PRMT-swizzled SMEM pairs (0,4),(1,5),(2,6),(3,7) -> 2-inst dequant
//    - Q8_0: __byte_perm PRMT 1-inst unpack + 32-elem group fused scale
//    - RM=4, WARPS=4 (+ chunk4 for B=8): peak SMEM reuse & 0 register spill!
// ===========================================================================

template <int B_FIXED, int RM, int WARPS, bool CHUNK4>
__global__ __launch_bounds__(WARPS * 32)
void df2_q4_outer_h2_kernel(
    const uint32_t* __restrict__ q_data,
    const uint16_t* __restrict__ scales,
    const __half* __restrict__ x_f16, // [B_actual, K] (pre-scaled by 1/16)
    float* __restrict__ y,            // [B_actual, M]
    int B_actual, int M, int K, float post_scale
) {
    __shared__ __half2 smem_x[B_FIXED][32][17];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row_base = (blockIdx.x * WARPS + wid) * RM;
    const int gpr = K >> 5;
    const uint4* q4_base = reinterpret_cast<const uint4*>(q_data);
    constexpr int BT = WARPS * 32;
    const __half2 h_bias = __float2half2_rn(-1032.0f);
    const __half2 h_zero = __float2half2_rn(0.0f);

    float acc[RM][B_FIXED];
    #pragma unroll
    for (int r = 0; r < RM; ++r)
        #pragma unroll
        for (int b = 0; b < B_FIXED; ++b) acc[r][b] = 0.0f;

    int k_8_total = K >> 3;
    for (int tile = 0; tile < gpr; tile += 32) {
        int k_tile8 = tile * 4;
        #pragma unroll
        for (int b = 0; b < B_FIXED; ++b) {
            if (b < B_actual) {
                const uint4* xb8 = reinterpret_cast<const uint4*>(x_f16 + (size_t)b * K) + k_tile8;
                #pragma unroll
                for (int idx = tid; idx < 128; idx += BT) {
                    int g_loc = idx >> 2;
                    int w_loc = idx & 3;
                    if (k_tile8 + idx < k_8_total) {
                        uint4 v = __ldg(xb8 + idx);
                        uint32_t p04 = __byte_perm(v.x, v.z, 0x5410);
                        uint32_t p15 = __byte_perm(v.x, v.z, 0x7632);
                        uint32_t p26 = __byte_perm(v.y, v.w, 0x5410);
                        uint32_t p37 = __byte_perm(v.y, v.w, 0x7632);
                        smem_x[b][g_loc][w_loc * 4 + 0] = *reinterpret_cast<const __half2*>(&p04);
                        smem_x[b][g_loc][w_loc * 4 + 1] = *reinterpret_cast<const __half2*>(&p15);
                        smem_x[b][g_loc][w_loc * 4 + 2] = *reinterpret_cast<const __half2*>(&p26);
                        smem_x[b][g_loc][w_loc * 4 + 3] = *reinterpret_cast<const __half2*>(&p37);
                    } else {
                        smem_x[b][g_loc][w_loc * 4 + 0] = h_zero;
                        smem_x[b][g_loc][w_loc * 4 + 1] = h_zero;
                        smem_x[b][g_loc][w_loc * 4 + 2] = h_zero;
                        smem_x[b][g_loc][w_loc * 4 + 3] = h_zero;
                    }
                }
            } else {
                #pragma unroll
                for (int idx = tid; idx < 128; idx += BT) {
                    int g_loc = idx >> 2;
                    int w_loc = idx & 3;
                    smem_x[b][g_loc][w_loc * 4 + 0] = h_zero;
                    smem_x[b][g_loc][w_loc * 4 + 1] = h_zero;
                    smem_x[b][g_loc][w_loc * 4 + 2] = h_zero;
                    smem_x[b][g_loc][w_loc * 4 + 3] = h_zero;
                }
            }
        }
        __syncthreads();

        int g = tile + lane;
        if (g < gpr) {
            uint4 qv[RM];
            float sc[RM];
            #pragma unroll
            for (int r = 0; r < RM; ++r) {
                int row = row_base + r;
                if (row < M) {
                    size_t goff = (size_t)row * gpr + g;
                    qv[r] = __ldg(q4_base + goff);
                    uint16_t sb = __ldg(scales + goff);
                    sc[r] = __half2float(*reinterpret_cast<const __half*>(&sb)) * post_scale;
                } else {
                    qv[r] = make_uint4(0, 0, 0, 0);
                    sc[r] = 0.0f;
                }
            }

            if (CHUNK4 && B_FIXED == 8) {
                #pragma unroll
                for (int ch = 0; ch < 2; ++ch) {
                    int b0 = ch * 4;
                    __half2 hacc[RM][4];
                    #pragma unroll
                    for (int r = 0; r < RM; ++r)
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) hacc[r][b] = h_zero;

                    #define Q4_FAST4(FLD, SHIFT, JIDX) do { \
                        __half2 wr[RM]; \
                        _Pragma("unroll") \
                        for (int r = 0; r < RM; ++r) { \
                            uint32_t raw = ((qv[r].FLD >> (SHIFT)) & 0x000F000Fu) | 0x64006400u; \
                            wr[r] = __hadd2(*reinterpret_cast<const __half2*>(&raw), h_bias); \
                        } \
                        _Pragma("unroll") \
                        for (int b = 0; b < 4; ++b) { \
                            __half2 xb = smem_x[b0 + b][lane][JIDX]; \
                            _Pragma("unroll") \
                            for (int r = 0; r < RM; ++r) hacc[r][b] = __hfma2(wr[r], xb, hacc[r][b]); \
                        } \
                    } while (0)

                    Q4_FAST4(x,  0,  0); Q4_FAST4(x,  4,  1); Q4_FAST4(x,  8,  2); Q4_FAST4(x, 12,  3);
                    Q4_FAST4(y,  0,  4); Q4_FAST4(y,  4,  5); Q4_FAST4(y,  8,  6); Q4_FAST4(y, 12,  7);
                    Q4_FAST4(z,  0,  8); Q4_FAST4(z,  4,  9); Q4_FAST4(z,  8, 10); Q4_FAST4(z, 12, 11);
                    Q4_FAST4(w,  0, 12); Q4_FAST4(w,  4, 13); Q4_FAST4(w,  8, 14); Q4_FAST4(w, 12, 15);
                    #undef Q4_FAST4

                    #pragma unroll
                    for (int r = 0; r < RM; ++r)
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            float2 f = __half22float2(hacc[r][b]);
                            acc[r][b0 + b] = fmaf(f.x + f.y, sc[r], acc[r][b0 + b]);
                        }
                }
            } else {
                __half2 hacc[RM][B_FIXED];
                #pragma unroll
                for (int r = 0; r < RM; ++r)
                    #pragma unroll
                    for (int b = 0; b < B_FIXED; ++b) hacc[r][b] = h_zero;

                #define Q4_FAST(FLD, SHIFT, JIDX) do { \
                    __half2 wr[RM]; \
                    _Pragma("unroll") \
                    for (int r = 0; r < RM; ++r) { \
                        uint32_t raw = ((qv[r].FLD >> (SHIFT)) & 0x000F000Fu) | 0x64006400u; \
                        wr[r] = __hadd2(*reinterpret_cast<const __half2*>(&raw), h_bias); \
                    } \
                    _Pragma("unroll") \
                    for (int b = 0; b < B_FIXED; ++b) { \
                        __half2 xb = smem_x[b][lane][JIDX]; \
                        _Pragma("unroll") \
                        for (int r = 0; r < RM; ++r) hacc[r][b] = __hfma2(wr[r], xb, hacc[r][b]); \
                    } \
                } while (0)

                Q4_FAST(x,  0,  0); Q4_FAST(x,  4,  1); Q4_FAST(x,  8,  2); Q4_FAST(x, 12,  3);
                Q4_FAST(y,  0,  4); Q4_FAST(y,  4,  5); Q4_FAST(y,  8,  6); Q4_FAST(y, 12,  7);
                Q4_FAST(z,  0,  8); Q4_FAST(z,  4,  9); Q4_FAST(z,  8, 10); Q4_FAST(z, 12, 11);
                Q4_FAST(w,  0, 12); Q4_FAST(w,  4, 13); Q4_FAST(w,  8, 14); Q4_FAST(w, 12, 15);
                #undef Q4_FAST

                #pragma unroll
                for (int r = 0; r < RM; ++r)
                    #pragma unroll
                    for (int b = 0; b < B_FIXED; ++b) {
                        float2 f = __half22float2(hacc[r][b]);
                        acc[r][b] = fmaf(f.x + f.y, sc[r], acc[r][b]);
                    }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < RM; ++r) {
        int row = row_base + r;
        if (row < M) {
            #pragma unroll
            for (int b = 0; b < B_FIXED; ++b) {
                float s = df2_warp_sum(acc[r][b]);
                if (lane == 0 && b < B_actual) y[(size_t)b * M + row] = s;
            }
        }
    }
}

template <int B_FIXED, int RM, int WARPS, bool CHUNK4>
__global__ __launch_bounds__(WARPS * 32)
void df2_q8_outer_h2_kernel(
    const uint32_t* __restrict__ q_data,
    const uint16_t* __restrict__ scales,
    const __half* __restrict__ x_f16, // [B_actual, K] (pre-scaled by 1/256)
    float* __restrict__ y,            // [B_actual, M]
    int B_actual, int M, int K, float post_scale
) {
    __shared__ __half2 smem_x[B_FIXED][32][17];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row_base = (blockIdx.x * WARPS + wid) * RM;
    const int gpr = K >> 5;
    const uint4* q4_base = reinterpret_cast<const uint4*>(q_data);
    constexpr int BT = WARPS * 32;
    const __half2 h_bias = __float2half2_rn(-1152.0f);
    const __half2 h_zero = __float2half2_rn(0.0f);

    float acc[RM][B_FIXED];
    #pragma unroll
    for (int r = 0; r < RM; ++r)
        #pragma unroll
        for (int b = 0; b < B_FIXED; ++b) acc[r][b] = 0.0f;

    int k_h2_total = K >> 1;
    for (int tile = 0; tile < gpr; tile += 32) {
        int k_tile_h2 = tile * 16;
        #pragma unroll
        for (int b = 0; b < B_FIXED; ++b) {
            if (b < B_actual) {
                const __half2* xb2 = reinterpret_cast<const __half2*>(x_f16 + (size_t)b * K) + k_tile_h2;
                #pragma unroll
                for (int idx = tid; idx < 512; idx += BT) {
                    smem_x[b][idx >> 4][idx & 15] = (k_tile_h2 + idx < k_h2_total) ? __ldg(xb2 + idx) : h_zero;
                }
            } else {
                #pragma unroll
                for (int idx = tid; idx < 512; idx += BT) {
                    smem_x[b][idx >> 4][idx & 15] = h_zero;
                }
            }
        }
        __syncthreads();

        int g = tile + lane;
        if (g < gpr) {
            uint4 qa[RM], qb[RM];
            float sc[RM];
            #pragma unroll
            for (int r = 0; r < RM; ++r) {
                int row = row_base + r;
                if (row < M) {
                    size_t goff = (size_t)row * gpr + g;
                    qa[r] = __ldg(q4_base + goff * 2 + 0);
                    qb[r] = __ldg(q4_base + goff * 2 + 1);
                    uint16_t sb = __ldg(scales + goff);
                    sc[r] = __half2float(*reinterpret_cast<const __half*>(&sb)) * post_scale;
                } else {
                    qa[r] = make_uint4(0, 0, 0, 0);
                    qb[r] = make_uint4(0, 0, 0, 0);
                    sc[r] = 0.0f;
                }
            }

            if (CHUNK4 && B_FIXED == 8) {
                #pragma unroll
                for (int ch = 0; ch < 2; ++ch) {
                    int b0 = ch * 4;
                    __half2 hacc[RM][4];
                    #pragma unroll
                    for (int r = 0; r < RM; ++r)
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) hacc[r][b] = h_zero;

                    #define DO_Q8_4(ARR, FLD, J0) do { \
                        __half2 w0[RM], w1[RM]; \
                        _Pragma("unroll") \
                        for (int r = 0; r < RM; ++r) { \
                            uint32_t px = ARR[r].FLD ^ 0x80808080u; \
                            uint32_t r0 = __byte_perm(px, 0x64006400u, 0x7150); \
                            uint32_t r1 = __byte_perm(px, 0x64006400u, 0x7352); \
                            w0[r] = __hadd2(*reinterpret_cast<const __half2*>(&r0), h_bias); \
                            w1[r] = __hadd2(*reinterpret_cast<const __half2*>(&r1), h_bias); \
                        } \
                        _Pragma("unroll") \
                        for (int b = 0; b < 4; ++b) { \
                            __half2 x0 = smem_x[b0 + b][lane][J0]; \
                            __half2 x1 = smem_x[b0 + b][lane][(J0) + 1]; \
                            _Pragma("unroll") \
                            for (int r = 0; r < RM; ++r) { \
                                hacc[r][b] = __hfma2(w0[r], x0, hacc[r][b]); \
                                hacc[r][b] = __hfma2(w1[r], x1, hacc[r][b]); \
                            } \
                        } \
                    } while (0)

                    DO_Q8_4(qa, x,  0); DO_Q8_4(qa, y,  2); DO_Q8_4(qa, z,  4); DO_Q8_4(qa, w,  6);
                    DO_Q8_4(qb, x,  8); DO_Q8_4(qb, y, 10); DO_Q8_4(qb, z, 12); DO_Q8_4(qb, w, 14);
                    #undef DO_Q8_4

                    #pragma unroll
                    for (int r = 0; r < RM; ++r)
                        #pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            float2 f = __half22float2(hacc[r][b]);
                            acc[r][b0 + b] = fmaf(f.x + f.y, sc[r], acc[r][b0 + b]);
                        }
                }
            } else {
                __half2 hacc[RM][B_FIXED];
                #pragma unroll
                for (int r = 0; r < RM; ++r)
                    #pragma unroll
                    for (int b = 0; b < B_FIXED; ++b) hacc[r][b] = h_zero;

                #define DO_Q8(ARR, FLD, J0) do { \
                    __half2 w0[RM], w1[RM]; \
                    _Pragma("unroll") \
                    for (int r = 0; r < RM; ++r) { \
                        uint32_t px = ARR[r].FLD ^ 0x80808080u; \
                        uint32_t r0 = __byte_perm(px, 0x64006400u, 0x7150); \
                        uint32_t r1 = __byte_perm(px, 0x64006400u, 0x7352); \
                        w0[r] = __hadd2(*reinterpret_cast<const __half2*>(&r0), h_bias); \
                        w1[r] = __hadd2(*reinterpret_cast<const __half2*>(&r1), h_bias); \
                    } \
                    _Pragma("unroll") \
                    for (int b = 0; b < B_FIXED; ++b) { \
                        __half2 x0 = smem_x[b][lane][J0]; \
                        __half2 x1 = smem_x[b][lane][(J0) + 1]; \
                        _Pragma("unroll") \
                        for (int r = 0; r < RM; ++r) { \
                            hacc[r][b] = __hfma2(w0[r], x0, hacc[r][b]); \
                            hacc[r][b] = __hfma2(w1[r], x1, hacc[r][b]); \
                        } \
                    } \
                } while (0)

                DO_Q8(qa, x,  0); DO_Q8(qa, y,  2); DO_Q8(qa, z,  4); DO_Q8(qa, w,  6);
                DO_Q8(qb, x,  8); DO_Q8(qb, y, 10); DO_Q8(qb, z, 12); DO_Q8(qb, w, 14);
                #undef DO_Q8

                #pragma unroll
                for (int r = 0; r < RM; ++r)
                    #pragma unroll
                    for (int b = 0; b < B_FIXED; ++b) {
                        float2 f = __half22float2(hacc[r][b]);
                        acc[r][b] = fmaf(f.x + f.y, sc[r], acc[r][b]);
                    }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < RM; ++r) {
        int row = row_base + r;
        if (row < M) {
            #pragma unroll
            for (int b = 0; b < B_FIXED; ++b) {
                float s = df2_warp_sum(acc[r][b]);
                if (lane == 0 && b < B_actual) y[(size_t)b * M + row] = s;
            }
        }
    }
}

// ===========================================================================
// 3. Single-Load T-MAC Batch-4 / Batch-8 Kernel (B_actual guarded, 0 OOB)
// ===========================================================================

template <int RPT, int B_MAX>
__global__ __launch_bounds__(256, 2)
void df2_tmac_batch_kernel(
    const uint4* __restrict__ W_b0_15,
    const uint2* __restrict__ W_b16_23,
    const uint32_t* __restrict__ W_b24_25_sc,
    const float* __restrict__ X, // [B_actual, K]
    float* __restrict__ Y,       // [B_actual, M]
    int B_actual, int M, int K, int num_groups, int m_pad, int gps
) {
    __shared__ __half2 smem_lut[2][13][244]; // 25.4 KB
    __shared__ float smem_x[B_MAX][130];     // 2.08 KB (B=4) or 4.16 KB (B=8)

    const int tid = threadIdx.x;
    const int sk = blockIdx.y;
    const int sym_team = tid >> 7;
    const int sym_k = tid & 127;
    const bool sym_active = (sym_k <= 121);

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, w4 = 0.0f;
    if (sym_active) {
        int t = sym_k;
        w0 = (float)((t % 3) - 1); t /= 3;
        w1 = (float)((t % 3) - 1); t /= 3;
        w2 = (float)((t % 3) - 1); t /= 3;
        w3 = (float)((t % 3) - 1); t /= 3;
        w4 = (float)((t % 3) - 1);
    }

    int g_start = sk * gps;
    if (g_start >= num_groups) return;
    int g_end = g_start + gps;
    if (g_end > num_groups) g_end = num_groups;

    int row_base = blockIdx.x * (256 * RPT) + tid;
    float acc[RPT][B_MAX];
    #pragma unroll
    for (int r = 0; r < RPT; ++r)
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) acc[r][b] = 0.0f;

    constexpr int NUM_CHUNKS = B_MAX / 4; // 1 (B=4) or 2 (B=8)

    for (int g = g_start; g < g_end; ++g) {
        // Load X[0..B_actual-1][g*128 .. g*128+127]
        if (tid < 128) {
            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                smem_x[b][tid] = (b < B_actual) ? X[(size_t)b * K + g * 128 + tid] : 0.0f;
            }
        } else if (tid < 130) {
            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) smem_x[b][tid] = 0.0f;
        }
        __syncthreads();

        // Load weights ONCE per group from HBM!
        size_t goff = (size_t)g * m_pad;
        uint4 p_reg[RPT];
        uint2 m_reg[RPT];
        uint32_t qs_reg[RPT];
        float sc_reg[RPT];
        #pragma unroll
        for (int r = 0; r < RPT; ++r) {
            int row = row_base + r * 256;
            if (row < M) {
                p_reg[r] = W_b0_15[goff + row];
                m_reg[r] = W_b16_23[goff + row];
                qs_reg[r] = W_b24_25_sc[goff + row];
                uint16_t sb = (uint16_t)(qs_reg[r] >> 16);
                sc_reg[r] = __half2float(*reinterpret_cast<const __half*>(&sb));
            }
        }

        #pragma unroll
        for (int ch = 0; ch < NUM_CHUNKS; ++ch) {
            const int b_base = ch * 4;
            if (b_base >= B_actual) break;

            // Pass 0: j = 0..12
            if (sym_active) {
                int b0 = b_base + sym_team * 2;
                int b1 = b0 + 1;
                #pragma unroll
                for (int j = 0; j < 13; ++j) {
                    int xoff = j * 5;
                    float v0 = w0 * smem_x[b0][xoff + 0] + w1 * smem_x[b0][xoff + 1]
                             + w2 * smem_x[b0][xoff + 2] + w3 * smem_x[b0][xoff + 3]
                             + w4 * smem_x[b0][xoff + 4];
                    float v1 = w0 * smem_x[b1][xoff + 0] + w1 * smem_x[b1][xoff + 1]
                             + w2 * smem_x[b1][xoff + 2] + w3 * smem_x[b1][xoff + 3]
                             + w4 * smem_x[b1][xoff + 4];
                    __half2 h = __floats2half2_rn(v0, v1);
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
                int b0 = b_base + sym_team * 2;
                int b1 = b0 + 1;
                #pragma unroll
                for (int j = 0; j < 13; ++j) {
                    int xoff = (13 + j) * 5;
                    float v0 = w0 * smem_x[b0][xoff + 0] + w1 * smem_x[b0][xoff + 1]
                             + w2 * smem_x[b0][xoff + 2] + w3 * smem_x[b0][xoff + 3]
                             + w4 * smem_x[b0][xoff + 4];
                    float v1 = w0 * smem_x[b1][xoff + 0] + w1 * smem_x[b1][xoff + 1]
                             + w2 * smem_x[b1][xoff + 2] + w3 * smem_x[b1][xoff + 3]
                             + w4 * smem_x[b1][xoff + 4];
                    __half2 h = __floats2half2_rn(v0, v1);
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
                    float sc = sc_reg[r];
                    acc[r][b_base + 0] = fmaf(s01.x, sc, acc[r][b_base + 0]);
                    acc[r][b_base + 1] = fmaf(s01.y, sc, acc[r][b_base + 1]);
                    acc[r][b_base + 2] = fmaf(s23.x, sc, acc[r][b_base + 2]);
                    acc[r][b_base + 3] = fmaf(s23.y, sc, acc[r][b_base + 3]);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int r = 0; r < RPT; ++r) {
        int row = row_base + r * 256;
        if (row < M) {
            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                if (b < B_actual) {
                    if (gridDim.y == 1) {
                        Y[(size_t)b * M + row] = acc[r][b];
                    } else {
                        atomicAdd(&Y[(size_t)b * M + row], acc[r][b]);
                    }
                }
            }
        }
    }
}

// ===========================================================================
// 4. Target Verify Causal Sliding/Full Attention with Split-KV across SMs!
// ===========================================================================

__global__ void mg_attn_verify_splitkv_stage1_kernel(
    const float* __restrict__ q,        // [B, n_head * 128]
    const __half* __restrict__ k_cache, // [n_head_kv, kv_cap, 128]
    const __half* __restrict__ v_cache, // [n_head_kv, kv_cap, 128]
    float* __restrict__ part_m,         // [B, n_head, 4]
    float* __restrict__ part_l,         // [B, n_head, 4]
    float* __restrict__ part_o,         // [B, n_head, 4, 128]
    int n_head,
    int n_head_kv,
    int kv_cap,
    int is_full,
    int start_pos
) {
    int qh = blockIdx.x;
    int sp = blockIdx.y; // 0..3
    int b = blockIdx.z;  // 0..B-1
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int kvh = qh / (n_head / n_head_kv);
    int pos = start_pos + b;
    int q_dim = n_head * 128;

    int t_end = pos + 1;
    int t_start = is_full ? 0 : ((t_end > kv_cap) ? (t_end - kv_cap) : 0);
    int kv_len = t_end - t_start;

    size_t ml_idx = ((size_t)b * n_head + qh) * 4 + sp;
    int s0, s1;
    if (kv_len < 256) {
        if (sp > 0) {
            if (tid == 0) {
                part_m[ml_idx] = -1e30f;
                part_l[ml_idx] = 0.0f;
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
                part_m[ml_idx] = -1e30f;
                part_l[ml_idx] = 0.0f;
            }
            return;
        }
    }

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

    for (int t = s0 + wid; t < s1; t += 8) {
        int slot = is_full ? t : (t % kv_cap);
        const __half* kp = kc_base + (size_t)slot * 128 + lane * 4;
        const __half* vp = vc_base + (size_t)slot * 128 + lane * 4;

        float dot = q0 * __half2float(kp[0]) + q1 * __half2float(kp[1])
                  + q2 * __half2float(kp[2]) + q3 * __half2float(kp[3]);
        dot = df2_warp_sum(dot);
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
            part_m[ml_idx] = m_blk;
            part_l[ml_idx] = l_blk;
        }
        part_o[ml_idx * 128 + tid] = acc;
    }
}

__global__ void mg_attn_verify_splitkv_stage2_kernel(
    const float* __restrict__ qkvg,   // [B, 2*q_dim + 2*kv_dim]
    const float* __restrict__ part_m, // [B, n_head, 4]
    const float* __restrict__ part_l, // [B, n_head, 4]
    const float* __restrict__ part_o, // [B, n_head, 4, 128]
    float* __restrict__ attn_out,     // [B, n_head * 128]
    int n_head,
    int n_head_kv
) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int q_dim = n_head * 128;
    int kv_dim = n_head_kv * 128;
    int stride = q_dim * 2 + kv_dim * 2;
    size_t base_ml = ((size_t)b * n_head + qh) * 4;

    float m_g = -1e30f;
    float pm[4], pl[4];
    #pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
        pm[sp] = part_m[base_ml + sp];
        pl[sp] = part_l[base_ml + sp];
        if (pl[sp] > 0.0f) m_g = fmaxf(m_g, pm[sp]);
    }
    float l_g = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
        if (pl[sp] > 0.0f) {
            float factor = expf(pm[sp] - m_g);
            l_g += pl[sp] * factor;
            acc += part_o[(base_ml + sp) * 128 + tid] * factor;
        }
    }
    float val = (l_g > 0.0f) ? (acc / l_g) : 0.0f;
    const float* gate_b = qkvg + (size_t)b * stride + q_dim + 2 * kv_dim;
    float g = gate_b[qh * 128 + tid];
    float sig = 1.0f / (1.0f + expf(-g));
    attn_out[(size_t)b * q_dim + qh * 128 + tid] = val * sig;
}

// Extract Target Auxiliary Hidden State x [B, n_embd] into aux_f16 [B, num_taps * n_embd] (with optional scale)
__global__ void mg_extract_aux_to_f16_kernel(
    const float* __restrict__ x,        // [B, n_embd]
    __half* __restrict__ aux_f16,       // [B, num_taps * n_embd]
    int n_embd,
    int slot_idx,
    int num_taps,
    float scale
) {
    int b = blockIdx.y;
    int i2 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i2 + 1 >= n_embd) return;
    float2 v = *reinterpret_cast<const float2*>(x + (size_t)b * n_embd + i2);
    size_t dst = ((size_t)b * num_taps + slot_idx) * n_embd + i2;
    *reinterpret_cast<__half2*>(aux_f16 + dst) = __floats2half2_rn(v.x * scale, v.y * scale);
}

// ===========================================================================
// 5. DFlash-2 Draft Model Operators (RMSNorm, Dynamic Grouped Conv, Non-Causal SWA, TopK16, Selector Walk)
// ===========================================================================

__global__ void df2_rms_norm_batch_kernel(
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
    float ws = df2_warp_sum(sq);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
    __syncthreads();
    if (tid < 32) {
        float tot = df2_warp_sum(warp_sums[tid]);
        if (tid == 0) warp_sums[0] = rsqrtf(tot / (float)n + eps);
    }
    __syncthreads();
    float sc = warp_sums[0];
    c = 0;
    for (int i = tid; i < n4; i += 1024) {
        float4 xv = (c < 2) ? x_reg[c] : x4[i];
        c++;
        float4 wv = w4[i];
        o4[i] = make_float4(xv.x * sc * wv.x, xv.y * sc * wv.y, xv.z * sc * wv.z, xv.w * sc * wv.w);
    }
}

__global__ void df2_add_rms_norm_batch_kernel(
    float* __restrict__ x,          // [B, n] (in-place residual add)
    const float* __restrict__ res,  // [B, n]
    const float* __restrict__ w,    // [n]
    float* __restrict__ out,        // [B, n]
    int n,
    float eps
) {
    __shared__ float warp_sums[32];
    int b = blockIdx.x;
    int tid = threadIdx.x; // 1024
    int n4 = n >> 2;
    float4* x4 = reinterpret_cast<float4*>(x + (size_t)b * n);
    const float4* r4 = reinterpret_cast<const float4*>(res + (size_t)b * n);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* o4 = reinterpret_cast<float4*>(out + (size_t)b * n);

    float4 x_reg[2];
    int c = 0;
    float sq = 0.0f;
    for (int i = tid; i < n4; i += 1024) {
        float4 xv = x4[i];
        float4 rv = r4[i];
        xv.x += rv.x; xv.y += rv.y; xv.z += rv.z; xv.w += rv.w;
        x4[i] = xv;
        if (c < 2) x_reg[c] = xv;
        c++;
        sq += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    float ws = df2_warp_sum(sq);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
    __syncthreads();
    if (tid < 32) {
        float tot = df2_warp_sum(warp_sums[tid]);
        if (tid == 0) warp_sums[0] = rsqrtf(tot / (float)n + eps);
    }
    __syncthreads();
    float sc = warp_sums[0];
    c = 0;
    for (int i = tid; i < n4; i += 1024) {
        float4 xv = (c < 2) ? x_reg[c] : x4[i];
        c++;
        float4 wv = w4[i];
        o4[i] = make_float4(xv.x * sc * wv.x, xv.y * sc * wv.y, xv.z * sc * wv.z, xv.w * sc * wv.w);
    }
}

// Dynamic Grouped Conv: x [B, H], delta [B, 2, taps, num_groups], base [2, taps, H] -> out [B, H]
__global__ void df2_grouped_conv_batch_kernel(
    const float* __restrict__ x,
    const float* __restrict__ delta, // [B, 2 * taps * num_groups]
    const float* __restrict__ base,  // [2 * taps * H]
    float* __restrict__ out,         // [B, H]
    int H,
    int group_size,
    int taps,
    int side                         // 0 or 1
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (ch >= H) return;
    int num_groups = H / group_size;
    int grp = ch / group_size;
    int delta_stride = 2 * taps * num_groups;
    const float* delta_side = delta + (size_t)b * delta_stride + (size_t)side * taps * num_groups;
    const float* base_side = base + (size_t)side * taps * H;

    float c0 = base_side[ch] + delta_side[grp];
    float acc = c0 * x[(size_t)b * H + ch];
    for (int tap = 1; tap < taps; ++tap) {
        if (b >= tap) {
            float ct = base_side[(size_t)tap * H + ch] + delta_side[(size_t)tap * num_groups + grp];
            acc = fmaf(ct, x[(size_t)(b - tap) * H + ch], acc);
        }
    }
    out[(size_t)b * H + ch] = acc;
}

// Context K-Norm (weighted) + NeoX RoPE + Sliding Ring Buffer KV Write
// kv_in: [num_ctx, 2 * kv_dim] (K followed by V)
__global__ void df2_ctx_k_norm_rope_kv_write_kernel(
    const float* __restrict__ kv_in,
    const float* __restrict__ k_norm_w, // [128]
    __half* __restrict__ k_cache,       // [n_head_kv, kv_cap, 128]
    __half* __restrict__ v_cache,       // [n_head_kv, kv_cap, 128]
    int n_head_kv,
    int head_dim,
    int kv_cap,
    int start_pos,
    float rope_theta,
    float eps
) {
    int blk = blockIdx.x; // 0 .. 2*n_head_kv - 1
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int pos = start_pos + b;
    int slot = pos % kv_cap;
    int kv_dim = n_head_kv * head_dim;
    const float* row = kv_in + (size_t)b * (2 * kv_dim);

    if (blk < n_head_kv) {
        int kvh = blk;
        __shared__ float s[128];
        __shared__ float warp_sums[4];
        float val = row[kvh * head_dim + tid];
        float ws = df2_warp_sum(val * val);
        if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
        __syncthreads();
        __shared__ float inv;
        if (tid == 0) {
            float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
            inv = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s[tid] = val * inv * k_norm_w[tid];
        __syncthreads();

        int half_d = head_dim >> 1;
        int pair = (tid < half_d) ? tid : (tid - half_d);
        float inv_freq = exp2f(-((float)(2 * pair) / (float)head_dim) * log2f(rope_theta));
        float ang = (float)pos * inv_freq;
        float sn, c;
        sincosf(ang, &sn, &c);
        float out_v = (tid < half_d) ? (s[tid] * c - s[tid + half_d] * sn) : (s[tid] * c + s[tid - half_d] * sn);
        size_t dst_off = ((size_t)kvh * kv_cap + (size_t)slot) * head_dim + tid;
        k_cache[dst_off] = __float2half(out_v);
    } else {
        int kvh = blk - n_head_kv;
        if (kvh < n_head_kv) {
            float v_val = row[kv_dim + kvh * head_dim + tid];
            size_t dst_off = ((size_t)kvh * kv_cap + (size_t)slot) * head_dim + tid;
            v_cache[dst_off] = __float2half(v_val);
        }
    }
}

// Query QK-Norm (weighted) + NeoX RoPE -> q_out [B, q_dim], k_q_f16 [n_head_kv, B, 128], v_q_f16 [n_head_kv, B, 128]
__global__ void df2_query_qk_norm_rope_kernel(
    const float* __restrict__ qkv,      // [B, q_dim + 2 * kv_dim]
    const float* __restrict__ q_norm_w, // [128]
    const float* __restrict__ k_norm_w, // [128]
    float* __restrict__ q_out,          // [B, q_dim]
    __half* __restrict__ k_q_f16,       // [n_head_kv, B, 128]
    __half* __restrict__ v_q_f16,       // [n_head_kv, B, 128]
    int B,
    int n_head,
    int n_head_kv,
    int head_dim,
    int start_pos,
    float rope_theta,
    float eps
) {
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int pos = start_pos + b;
    int q_dim = n_head * head_dim;
    int kv_dim = n_head_kv * head_dim;
    int stride = q_dim + 2 * kv_dim;
    const float* row = qkv + (size_t)b * stride;

    __shared__ float s[128];
    __shared__ float warp_sums[4];

    if (blk < n_head) {
        float val = row[blk * head_dim + tid];
        float ws = df2_warp_sum(val * val);
        if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
        __syncthreads();
        __shared__ float inv;
        if (tid == 0) {
            float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
            inv = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s[tid] = val * inv * q_norm_w[tid];
        __syncthreads();

        int half_d = head_dim >> 1;
        int pair = (tid < half_d) ? tid : (tid - half_d);
        float inv_freq = exp2f(-((float)(2 * pair) / (float)head_dim) * log2f(rope_theta));
        float ang = (float)pos * inv_freq;
        float sn, c;
        sincosf(ang, &sn, &c);
        float out_v = (tid < half_d) ? (s[tid] * c - s[tid + half_d] * sn) : (s[tid] * c + s[tid - half_d] * sn);
        q_out[(size_t)b * q_dim + blk * head_dim + tid] = out_v;
    } else if (blk < n_head + n_head_kv) {
        int kvh = blk - n_head;
        float val = row[q_dim + kvh * head_dim + tid];
        float ws = df2_warp_sum(val * val);
        if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
        __syncthreads();
        __shared__ float inv;
        if (tid == 0) {
            float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
            inv = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s[tid] = val * inv * k_norm_w[tid];
        __syncthreads();

        int half_d = head_dim >> 1;
        int pair = (tid < half_d) ? tid : (tid - half_d);
        float inv_freq = exp2f(-((float)(2 * pair) / (float)head_dim) * log2f(rope_theta));
        float ang = (float)pos * inv_freq;
        float sn, c;
        sincosf(ang, &sn, &c);
        float out_v = (tid < half_d) ? (s[tid] * c - s[tid + half_d] * sn) : (s[tid] * c + s[tid - half_d] * sn);
        size_t dst_off = ((size_t)kvh * B + b) * head_dim + tid;
        k_q_f16[dst_off] = __float2half(out_v);
    } else {
        int kvh = blk - n_head - n_head_kv;
        if (kvh < n_head_kv) {
            float v_val = row[q_dim + kv_dim + kvh * head_dim + tid];
            size_t dst_off = ((size_t)kvh * B + b) * head_dim + tid;
            v_q_f16[dst_off] = __float2half(v_val);
        }
    }
}

// DFlash-2 Non-Causal Sliding Window Split-KV Attention (Stage 1 + Stage 2)
__global__ void df2_attn_noncausal_splitkv_stage1_kernel(
    const float* __restrict__ q,          // [B, n_head * 128]
    const __half* __restrict__ k_ctx,     // [n_head_kv, kv_cap, 128]
    const __half* __restrict__ v_ctx,     // [n_head_kv, kv_cap, 128]
    const __half* __restrict__ k_q,       // [n_head_kv, B, 128]
    const __half* __restrict__ v_q,       // [n_head_kv, B, 128]
    float* __restrict__ part_m,           // [B, n_head, 4]
    float* __restrict__ part_l,           // [B, n_head, 4]
    float* __restrict__ part_o,           // [B, n_head, 4, 128]
    int B,
    int n_head,
    int n_head_kv,
    int kv_cap,
    int ctx_len
) {
    int qh = blockIdx.x;
    int sp = blockIdx.y; // 0..3
    int b = blockIdx.z;  // 0..B-1
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int kvh = qh / (n_head / n_head_kv);
    int q_dim = n_head * 128;

    // Sliding window: query at pos = ctx_len + b attends to ctx [t_start, ctx_len) + all query [0, B)
    int t_start = (ctx_len + b + 1 > kv_cap) ? (ctx_len + b + 1 - kv_cap) : 0;
    if (t_start > ctx_len) t_start = ctx_len;
    int ctx_span = ctx_len - t_start;

    size_t ml_idx = ((size_t)b * n_head + qh) * 4 + sp;
    int s0, s1;
    if (ctx_span < 256) {
        if (sp > 0) {
            if (tid == 0) {
                part_m[ml_idx] = -1e30f;
                part_l[ml_idx] = 0.0f;
            }
            return;
        }
        s0 = t_start;
        s1 = ctx_len;
    } else {
        int chunk = (ctx_span + 3) >> 2;
        s0 = t_start + sp * chunk;
        s1 = s0 + chunk;
        if (s1 > ctx_len) s1 = ctx_len;
        if (s0 >= s1 && sp > 0) {
            if (tid == 0) {
                part_m[ml_idx] = -1e30f;
                part_l[ml_idx] = 0.0f;
            }
            return;
        }
    }

    const float* q_ptr = q + (size_t)b * q_dim + qh * 128;
    float q0 = q_ptr[lane * 4 + 0];
    float q1 = q_ptr[lane * 4 + 1];
    float q2 = q_ptr[lane * 4 + 2];
    float q3 = q_ptr[lane * 4 + 3];

    const __half* kc_base = k_ctx + (size_t)kvh * kv_cap * 128;
    const __half* vc_base = v_ctx + (size_t)kvh * kv_cap * 128;
    const __half* kq_base = k_q + (size_t)kvh * B * 128;
    const __half* vq_base = v_q + (size_t)kvh * B * 128;

    const float inv_sqrt_d = 0.08838834764831845f;
    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    // 1. Context KV slice
    for (int t = s0 + wid; t < s1; t += 8) {
        int slot = t % kv_cap;
        const __half* kp = kc_base + (size_t)slot * 128 + lane * 4;
        const __half* vp = vc_base + (size_t)slot * 128 + lane * 4;

        float dot = q0 * __half2float(kp[0]) + q1 * __half2float(kp[1])
                  + q2 * __half2float(kp[2]) + q3 * __half2float(kp[3]);
        dot = df2_warp_sum(dot);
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

    // 2. Non-causal Query KV (all 0..B-1), handled by sp == 0
    if (sp == 0) {
        for (int qj = wid; qj < B; qj += 8) {
            const __half* kp = kq_base + (size_t)qj * 128 + lane * 4;
            const __half* vp = vq_base + (size_t)qj * 128 + lane * 4;

            float dot = q0 * __half2float(kp[0]) + q1 * __half2float(kp[1])
                      + q2 * __half2float(kp[2]) + q3 * __half2float(kp[3]);
            dot = df2_warp_sum(dot);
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
            part_m[ml_idx] = m_blk;
            part_l[ml_idx] = l_blk;
        }
        part_o[ml_idx * 128 + tid] = acc;
    }
}

__global__ void df2_attn_noncausal_splitkv_stage2_kernel(
    const float* __restrict__ part_m, // [B, n_head, 4]
    const float* __restrict__ part_l, // [B, n_head, 4]
    const float* __restrict__ part_o, // [B, n_head, 4, 128]
    float* __restrict__ attn_out,     // [B, n_head * 128]
    int n_head
) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int q_dim = n_head * 128;
    size_t base_ml = ((size_t)b * n_head + qh) * 4;

    float m_g = -1e30f;
    float pm[4], pl[4];
    #pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
        pm[sp] = part_m[base_ml + sp];
        pl[sp] = part_l[base_ml + sp];
        if (pl[sp] > 0.0f) m_g = fmaxf(m_g, pm[sp]);
    }
    float l_g = 0.0f;
    float acc = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
        if (pl[sp] > 0.0f) {
            float factor = expf(pm[sp] - m_g);
            l_g += pl[sp] * factor;
            acc += part_o[(base_ml + sp) * 128 + tid] * factor;
        }
    }
    attn_out[(size_t)b * q_dim + qh * 128 + tid] = (l_g > 0.0f) ? (acc / l_g) : 0.0f;
}

// ===========================================================================
// 6. Top-16 Extraction (2-Stage Exact) & CandidateSelector Greedy Walk
// ===========================================================================

__device__ __forceinline__ void block_argmax_256(
    float val, int idx,
    float* sm_v, int* sm_i,
    float& out_v, int& out_i
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, val, off);
        int oi = __shfl_down_sync(0xffffffffu, idx, off);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
    if (lane == 0) {
        sm_v[wid] = val;
        sm_i[wid] = idx;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = -1e30f;
        int bi = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) {
                bv = sm_v[w];
                bi = sm_i[w];
            }
        }
        sm_v[0] = bv;
        sm_i[0] = bi;
    }
    __syncthreads();
    out_v = sm_v[0];
    out_i = sm_i[0];
}

// Stage 1: Grid=(128, K_slots), Block=256 -> each block extracts Top-16 from its slice of n_vocab
__global__ void df2_topk16_stage1_kernel(
    const float* __restrict__ logits, // [K_slots, n_vocab]
    float* __restrict__ tmp_vals,     // [K_slots, 128 * 16]
    int* __restrict__ tmp_ids,        // [K_slots, 128 * 16]
    int n_vocab,
    int top_k
) {
    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    __shared__ int picked[32];

    int blk = blockIdx.x; // 0..127
    int slot = blockIdx.y;
    int tid = threadIdx.x;
    const float* row = logits + (size_t)slot * n_vocab;

    int chunk = (n_vocab + 127) >> 7;
    int start = blk * chunk;
    int end = start + chunk;
    if (end > n_vocab) end = n_vocab;

    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e30f;
        int best_i = 0;
        for (int idx = start + tid; idx < end; idx += 256) {
            bool skip = false;
            for (int p = 0; p < k; ++p) {
                if (picked[p] == idx) { skip = true; break; }
            }
            if (!skip) {
                float v = row[idx];
                if (v > best_v) {
                    best_v = v;
                    best_i = idx;
                }
            }
        }
        float bv;
        int bi;
        block_argmax_256(best_v, best_i, sm_v, sm_i, bv, bi);
        if (tid == 0) {
            picked[k] = bi;
            size_t o = ((size_t)slot * 128 + blk) * top_k + k;
            tmp_vals[o] = bv;
            tmp_ids[o] = bi;
        }
        __syncthreads();
    }
}

// Stage 2: Grid=(1, K_slots), Block=256 -> merge 128 * top_k candidates into final Top-K
__global__ void df2_topk16_stage2_kernel(
    const float* __restrict__ tmp_vals, // [K_slots, 128 * top_k]
    const int* __restrict__ tmp_ids,    // [K_slots, 128 * top_k]
    float* __restrict__ out_vals,       // [K_slots, top_k]
    int* __restrict__ out_ids,          // [K_slots, top_k]
    int top_k
) {
    __shared__ float sm_v[8];
    __shared__ int sm_i[8];
    __shared__ int picked_pos[32];

    int slot = blockIdx.y;
    int tid = threadIdx.x;
    int n_cand = 128 * top_k;
    const float* rv = tmp_vals + (size_t)slot * n_cand;
    const int* ri = tmp_ids + (size_t)slot * n_cand;

    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e30f;
        int best_pos = 0;
        for (int pos = tid; pos < n_cand; pos += 256) {
            bool skip = false;
            for (int p = 0; p < k; ++p) {
                if (picked_pos[p] == pos) { skip = true; break; }
            }
            if (!skip) {
                float v = rv[pos];
                if (v > best_v) {
                    best_v = v;
                    best_pos = pos;
                }
            }
        }
        float bv;
        int bpos;
        block_argmax_256(best_v, best_pos, sm_v, sm_i, bv, bpos);
        if (tid == 0) {
            picked_pos[k] = bpos;
            out_vals[(size_t)slot * top_k + k] = bv;
            out_ids[(size_t)slot * top_k + k] = ri[bpos];
        }
        __syncthreads();
    }
}

// CandidateSelector Greedy Walk (Q8_0 Group-32 codebooks [vocab, 256])
__device__ __forceinline__ float df2_q8_elem(
    const uint32_t* __restrict__ q_data,
    const uint16_t* __restrict__ scales,
    int row, int col, int rank
) {
    int wpr = rank >> 2;
    int gpr = rank >> 5;
    uint32_t p = __ldg(q_data + (size_t)row * wpr + (col >> 2));
    int8_t qv = (int8_t)((p >> ((col & 3) * 8)) & 0xFFu);
    uint16_t sb = __ldg(scales + (size_t)row * gpr + (col >> 5));
    float sc = __half2float(*reinterpret_cast<const __half*>(&sb));
    return (float)qv * sc;
}

__global__ void df2_candidate_select_walk_kernel(
    const uint32_t* __restrict__ pred_q,
    const uint16_t* __restrict__ pred_s,
    const uint32_t* __restrict__ succ_q,
    const uint16_t* __restrict__ succ_s,
    const float* __restrict__ h_proj,     // [K_slots, rank]
    const int* __restrict__ cand_ids,     // [K_slots, top_k]
    const float* __restrict__ unary_vals, // [K_slots, top_k]
    int anchor_tok,
    int K_slots,
    int rank,                             // 256
    int top_k,                            // 16
    int n_vocab,
    int* __restrict__ out_tokens          // [K_slots]
) {
    __shared__ float warp_sums[8];
    __shared__ int cur_prev_tok;

    int tid = threadIdx.x; // 0..255 (rank = 256)
    int wid = tid >> 5;
    int lane = tid & 31;

    if (tid == 0) {
        int a = anchor_tok;
        if (a < 0) a = 0;
        if (a >= n_vocab) a = n_vocab - 1;
        cur_prev_tok = a;
    }
    __syncthreads();

    for (int s = 0; s < K_slots; ++s) {
        int prev = cur_prev_tok;
        float pv = (tid < rank)
            ? (df2_q8_elem(pred_q, pred_s, prev, tid, rank) * h_proj[(size_t)s * rank + tid])
            : 0.0f;

        float best_sc = -1e30f;
        int best_tok = 0;
        for (int c = 0; c < top_k; ++c) {
            int cid = cand_ids[(size_t)s * top_k + c];
            if (cid < 0) cid = 0;
            if (cid >= n_vocab) cid = n_vocab - 1;
            float sv = (tid < rank) ? df2_q8_elem(succ_q, succ_s, cid, tid, rank) : 0.0f;
            float ws = df2_warp_sum(pv * sv);
            if (lane == 0) warp_sums[wid] = ws;
            __syncthreads();
            if (tid == 0) {
                float dot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) dot += warp_sums[w];
                float sc = unary_vals[(size_t)s * top_k + c] + dot;
                if (sc > best_sc) {
                    best_sc = sc;
                    best_tok = cid;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            out_tokens[s] = best_tok;
            cur_prev_tok = best_tok;
        }
        __syncthreads();
    }
}

} // namespace

// ===========================================================================
// C FFI Exports
// ===========================================================================

extern "C" {

int mg_f32_to_f16_scaled_batch(const float* d_in, uint16_t* d_out, int B, int K, float scale) {
    size_t total = (size_t)B * K;
    size_t n4 = (total + 3) >> 2;
    mg_f32_to_f16_scaled_batch_kernel<<<(n4 + 255) / 256, 256, 0, g_swar_stream>>>(
        d_in, reinterpret_cast<__half*>(d_out), total, scale
    );
    return (int)cudaGetLastError();
}

int mg_fwht512_batch_f32(const float* d_x, const float* d_signs512, float* d_out, int B, int n) {
    dim3 grid(n / 512, B);
    mg_fwht512_batch_f32_kernel<<<grid, 256, 0, g_swar_stream>>>(d_x, d_signs512, d_out, n);
    return (int)cudaGetLastError();
}

int mg_swiglu_fwht512_batch_f32(
    const float* d_gate_up, const float* d_signs512, float* d_out_f32, int B, int n_ff, int apply_fwht
) {
    dim3 grid(n_ff / 512, B);
    mg_swiglu_fwht512_batch_f32_kernel<<<grid, 256, 0, g_swar_stream>>>(
        d_gate_up, d_signs512, d_out_f32, n_ff, apply_fwht
    );
    return (int)cudaGetLastError();
}

int mg_swiglu_to_f16_scaled_batch(
    const float* d_gate_up, uint16_t* d_out_f16, int B, int n_ff, float scale
) {
    dim3 grid((n_ff / 2 + 255) / 256, B);
    mg_swiglu_to_f16_scaled_batch_kernel<<<grid, 256, 0, g_swar_stream>>>(
        d_gate_up, reinterpret_cast<__half*>(d_out_f16), n_ff, scale
    );
    return (int)cudaGetLastError();
}

int mg_q4_0_outer_h2_gemm_f32(
    const uint32_t* d_q_data,
    const uint16_t* d_scales,
    const uint16_t* d_x_f16_scaled, // pre-scaled by 1/16
    float* d_y_f32,
    int B, int M, int K
) {
    const float post_scale = 16.0f;
    int blocks = (M + 15) / 16;
    for (int b0 = 0; b0 < B; b0 += 8) {
        int b_cur = (B - b0 < 8) ? (B - b0) : 8;
        const __half* x_ptr = reinterpret_cast<const __half*>(d_x_f16_scaled) + (size_t)b0 * K;
        float* y_ptr = d_y_f32 + (size_t)b0 * M;
        if (b_cur <= 4) {
            df2_q4_outer_h2_kernel<4, 4, 4, false><<<blocks, 128, 0, g_swar_stream>>>(
                d_q_data, d_scales, x_ptr, y_ptr, b_cur, M, K, post_scale
            );
        } else {
            df2_q4_outer_h2_kernel<8, 4, 4, true><<<blocks, 128, 0, g_swar_stream>>>(
                d_q_data, d_scales, x_ptr, y_ptr, b_cur, M, K, post_scale
            );
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }
    return 0;
}

int mg_q8_0_outer_h2_gemm_f32(
    const uint32_t* d_q_data,
    const uint16_t* d_scales,
    const uint16_t* d_x_f16_scaled, // pre-scaled by 1/256
    float* d_y_f32,
    int B, int M, int K
) {
    const float post_scale = 256.0f;
    int blocks = (M + 15) / 16;
    for (int b0 = 0; b0 < B; b0 += 8) {
        int b_cur = (B - b0 < 8) ? (B - b0) : 8;
        const __half* x_ptr = reinterpret_cast<const __half*>(d_x_f16_scaled) + (size_t)b0 * K;
        float* y_ptr = d_y_f32 + (size_t)b0 * M;
        if (b_cur <= 4) {
            df2_q8_outer_h2_kernel<4, 4, 4, false><<<blocks, 128, 0, g_swar_stream>>>(
                d_q_data, d_scales, x_ptr, y_ptr, b_cur, M, K, post_scale
            );
        } else {
            df2_q8_outer_h2_kernel<8, 4, 4, true><<<blocks, 128, 0, g_swar_stream>>>(
                d_q_data, d_scales, x_ptr, y_ptr, b_cur, M, K, post_scale
            );
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }
    return 0;
}

int mg_tmac_lut_batch_f32(
    const uint32_t* d_w_b0_15,
    const uint32_t* d_w_b16_23,
    const uint32_t* d_w_b24_25_sc,
    const float* d_x,
    float* d_y,
    int B, int M, int K
) {
    int m_pad = ((M + 7) / 8) * 8;
    int num_groups = K / 128;

    for (int b0 = 0; b0 < B; b0 += 8) {
        int b_cur = (B - b0 < 8) ? (B - b0) : 8;
        const float* x_ptr = d_x + (size_t)b0 * K;
        float* y_ptr = d_y + (size_t)b0 * M;

        int rpt = (b_cur <= 4 && M >= 16384) ? 4 : 2;
        int rows_per_block = 256 * rpt;
        int grid_x = (M + rows_per_block - 1) / rows_per_block;

        int split_k = 1;
        if (grid_x < 112) {
            int target_blocks = (M >= 20000) ? 336 : 224;
            split_k = (target_blocks + grid_x - 1) / grid_x;
            if (split_k < 1) split_k = 1;
            if (split_k > 32) split_k = 32;
            if (split_k > num_groups) split_k = num_groups;
        }
        int groups_per_split = (num_groups + split_k - 1) / split_k;
        int actual_split = (num_groups + groups_per_split - 1) / groups_per_split;

        if (actual_split > 1) {
            cudaError_t err = cudaMemsetAsync(y_ptr, 0, (size_t)b_cur * M * sizeof(float), g_swar_stream);
            if (err != cudaSuccess) return (int)err;
        }

        dim3 grid(grid_x, actual_split);
        if (b_cur <= 4) {
            if (rpt == 4) {
                df2_tmac_batch_kernel<4, 4><<<grid, 256, 0, g_swar_stream>>>(
                    reinterpret_cast<const uint4*>(d_w_b0_15),
                    reinterpret_cast<const uint2*>(d_w_b16_23),
                    d_w_b24_25_sc, x_ptr, y_ptr, b_cur, M, K, num_groups, m_pad, groups_per_split
                );
            } else {
                df2_tmac_batch_kernel<2, 4><<<grid, 256, 0, g_swar_stream>>>(
                    reinterpret_cast<const uint4*>(d_w_b0_15),
                    reinterpret_cast<const uint2*>(d_w_b16_23),
                    d_w_b24_25_sc, x_ptr, y_ptr, b_cur, M, K, num_groups, m_pad, groups_per_split
                );
            }
        } else {
            df2_tmac_batch_kernel<2, 8><<<grid, 256, 0, g_swar_stream>>>(
                reinterpret_cast<const uint4*>(d_w_b0_15),
                reinterpret_cast<const uint2*>(d_w_b16_23),
                d_w_b24_25_sc, x_ptr, y_ptr, b_cur, M, K, num_groups, m_pad, groups_per_split
            );
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }
    return 0;
}

int mg_attn_verify_gated_splitkv(
    const float* d_q,
    const float* d_qkvg,
    const uint16_t* d_k_cache,
    const uint16_t* d_v_cache,
    float* d_part_m,
    float* d_part_l,
    float* d_part_o,
    float* d_attn_out,
    int B, int n_head, int n_head_kv, int kv_cap, int is_full, int start_pos
) {
    dim3 g1(n_head, 4, B);
    mg_attn_verify_splitkv_stage1_kernel<<<g1, 256, 0, g_swar_stream>>>(
        d_q,
        reinterpret_cast<const __half*>(d_k_cache),
        reinterpret_cast<const __half*>(d_v_cache),
        d_part_m, d_part_l, d_part_o,
        n_head, n_head_kv, kv_cap, is_full, start_pos
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    dim3 g2(n_head, B);
    mg_attn_verify_splitkv_stage2_kernel<<<g2, 128, 0, g_swar_stream>>>(
        d_qkvg, d_part_m, d_part_l, d_part_o, d_attn_out, n_head, n_head_kv
    );
    return (int)cudaGetLastError();
}

int mg_extract_aux_to_f16(
    const float* d_x, uint16_t* d_aux_f16, int B, int n_embd, int slot_idx, int num_taps, float scale
) {
    dim3 grid((n_embd / 2 + 255) / 256, B);
    mg_extract_aux_to_f16_kernel<<<grid, 256, 0, g_swar_stream>>>(
        d_x, reinterpret_cast<__half*>(d_aux_f16), n_embd, slot_idx, num_taps, scale
    );
    return (int)cudaGetLastError();
}

int df2_rms_norm_batch(const float* d_x, const float* d_w, float* d_out, int B, int n, float eps) {
    df2_rms_norm_batch_kernel<<<B, 1024, 0, g_swar_stream>>>(d_x, d_w, d_out, n, eps);
    return (int)cudaGetLastError();
}

int df2_add_rms_norm_batch(float* d_x, const float* d_res, const float* d_w, float* d_out, int B, int n, float eps) {
    df2_add_rms_norm_batch_kernel<<<B, 1024, 0, g_swar_stream>>>(d_x, d_res, d_w, d_out, n, eps);
    return (int)cudaGetLastError();
}

int df2_grouped_conv_batch(
    const float* d_x, const float* d_delta, const float* d_base, float* d_out,
    int B, int H, int group_size, int taps, int side
) {
    dim3 grid((H + 255) / 256, B);
    df2_grouped_conv_batch_kernel<<<grid, 256, 0, g_swar_stream>>>(
        d_x, d_delta, d_base, d_out, H, group_size, taps, side
    );
    return (int)cudaGetLastError();
}

int df2_ctx_k_norm_rope_kv_write(
    const float* d_kv_in, const float* d_k_norm_w, uint16_t* d_k_cache, uint16_t* d_v_cache,
    int num_ctx, int n_head_kv, int head_dim, int kv_cap, int start_pos, float rope_theta, float eps
) {
    dim3 grid(2 * n_head_kv, num_ctx);
    df2_ctx_k_norm_rope_kv_write_kernel<<<grid, head_dim, 0, g_swar_stream>>>(
        d_kv_in, d_k_norm_w,
        reinterpret_cast<__half*>(d_k_cache),
        reinterpret_cast<__half*>(d_v_cache),
        n_head_kv, head_dim, kv_cap, start_pos, rope_theta, eps
    );
    return (int)cudaGetLastError();
}

int df2_query_qk_norm_rope(
    const float* d_qkv, const float* d_q_norm_w, const float* d_k_norm_w,
    float* d_q_out, uint16_t* d_k_q_f16, uint16_t* d_v_q_f16,
    int B, int n_head, int n_head_kv, int head_dim, int start_pos, float rope_theta, float eps
) {
    dim3 grid(n_head + 2 * n_head_kv, B);
    df2_query_qk_norm_rope_kernel<<<grid, head_dim, 0, g_swar_stream>>>(
        d_qkv, d_q_norm_w, d_k_norm_w, d_q_out,
        reinterpret_cast<__half*>(d_k_q_f16),
        reinterpret_cast<__half*>(d_v_q_f16),
        B, n_head, n_head_kv, head_dim, start_pos, rope_theta, eps
    );
    return (int)cudaGetLastError();
}

int df2_attn_noncausal_splitkv(
    const float* d_q, const uint16_t* d_k_ctx, const uint16_t* d_v_ctx,
    const uint16_t* d_k_q, const uint16_t* d_v_q,
    float* d_part_m, float* d_part_l, float* d_part_o, float* d_attn_out,
    int B, int n_head, int n_head_kv, int kv_cap, int ctx_len
) {
    dim3 g1(n_head, 4, B);
    df2_attn_noncausal_splitkv_stage1_kernel<<<g1, 256, 0, g_swar_stream>>>(
        d_q,
        reinterpret_cast<const __half*>(d_k_ctx),
        reinterpret_cast<const __half*>(d_v_ctx),
        reinterpret_cast<const __half*>(d_k_q),
        reinterpret_cast<const __half*>(d_v_q),
        d_part_m, d_part_l, d_part_o,
        B, n_head, n_head_kv, kv_cap, ctx_len
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    dim3 g2(n_head, B);
    df2_attn_noncausal_splitkv_stage2_kernel<<<g2, 128, 0, g_swar_stream>>>(
        d_part_m, d_part_l, d_part_o, d_attn_out, n_head
    );
    return (int)cudaGetLastError();
}

int df2_topk16_batch(
    const float* d_logits,
    float* d_tmp_vals, int* d_tmp_ids,
    float* d_out_vals, int* d_out_ids,
    int K_slots, int n_vocab, int top_k
) {
    dim3 g1(128, K_slots);
    df2_topk16_stage1_kernel<<<g1, 256, 0, g_swar_stream>>>(
        d_logits, d_tmp_vals, d_tmp_ids, n_vocab, top_k
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    dim3 g2(1, K_slots);
    df2_topk16_stage2_kernel<<<g2, 256, 0, g_swar_stream>>>(
        d_tmp_vals, d_tmp_ids, d_out_vals, d_out_ids, top_k
    );
    return (int)cudaGetLastError();
}

int df2_candidate_select_walk(
    const uint32_t* d_pred_q, const uint16_t* d_pred_s,
    const uint32_t* d_succ_q, const uint16_t* d_succ_s,
    const float* d_h_proj, const int* d_cand_ids, const float* d_unary_vals,
    int anchor_tok, int K_slots, int rank, int top_k, int n_vocab, int* d_out_tokens
) {
    df2_candidate_select_walk_kernel<<<1, 256, 0, g_swar_stream>>>(
        d_pred_q, d_pred_s, d_succ_q, d_succ_s,
        d_h_proj, d_cand_ids, d_unary_vals,
        anchor_tok, K_slots, rank, top_k, n_vocab, d_out_tokens
    );
    return (int)cudaGetLastError();
}

} // extern "C"

// ===========================================================================
// 7. CUDA Graph-Compatible Device-Pointer Variants (0-H2D Input Setup + d_pos)
// ===========================================================================

namespace {

__global__ void df2_set_draft_inputs_kernel(
    int* __restrict__ d_tokens,
    int* __restrict__ d_ctx_len,
    int* __restrict__ d_anchor,
    int anchor_tok, int mask_tok, int B, int ctx_len
) {
    int i = threadIdx.x;
    if (i < B) d_tokens[i] = (i == 0) ? anchor_tok : mask_tok;
    if (i == 0) {
        d_ctx_len[0] = ctx_len;
        d_anchor[0] = anchor_tok;
    }
}

__global__ void df2_set_verify_inputs4_kernel(
    int* __restrict__ d_tokens,
    int* __restrict__ d_start_pos,
    int t0, int t1, int t2, int t3, int b, int start_pos
) {
    if (b > 0) d_tokens[0] = t0;
    if (b > 1) d_tokens[1] = t1;
    if (b > 2) d_tokens[2] = t2;
    if (b > 3) d_tokens[3] = t3;
    d_start_pos[0] = start_pos;
}

__global__ void df2_set_i32_scalar_kernel(int* __restrict__ dst, int val) {
    dst[0] = val;
}

__global__ void mg_qk_norm_rope_kv_write_batch_dpos_kernel(
    const float* __restrict__ qkvg,
    float* __restrict__ q_out,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int n_head, int n_head_kv, int head_dim, int kv_cap, int is_full,
    const int* __restrict__ d_start_pos,
    float rope_theta, float rms_eps, float qk_scale_factor
) {
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int pos = d_start_pos[0] + b;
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
        float ws = df2_warp_sum(val * val);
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
        float ws = df2_warp_sum(val * val);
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

__global__ void mg_attn_verify_splitkv_stage1_dpos_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head, int n_head_kv, int kv_cap, int is_full,
    const int* __restrict__ d_start_pos
) {
    int qh = blockIdx.x;
    int sp = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int kvh = qh / (n_head / n_head_kv);
    int pos = d_start_pos[0] + b;
    int q_dim = n_head * 128;

    int t_end = pos + 1;
    int t_start = is_full ? 0 : ((t_end > kv_cap) ? (t_end - kv_cap) : 0);
    int kv_len = t_end - t_start;

    size_t ml_idx = ((size_t)b * n_head + qh) * 4 + sp;
    int s0, s1;
    if (kv_len < 256) {
        if (sp > 0) {
            if (tid == 0) { part_m[ml_idx] = -1e30f; part_l[ml_idx] = 0.0f; }
            return;
        }
        s0 = t_start; s1 = t_end;
    } else {
        int chunk = (kv_len + 3) >> 2;
        s0 = t_start + sp * chunk;
        s1 = s0 + chunk;
        if (s1 > t_end) s1 = t_end;
        if (s0 >= s1) {
            if (tid == 0) { part_m[ml_idx] = -1e30f; part_l[ml_idx] = 0.0f; }
            return;
        }
    }

    const float* q_ptr = q + (size_t)b * q_dim + qh * 128;
    float q0 = q_ptr[lane * 4 + 0], q1 = q_ptr[lane * 4 + 1];
    float q2 = q_ptr[lane * 4 + 2], q3 = q_ptr[lane * 4 + 3];
    const __half* kc_base = k_cache + (size_t)kvh * kv_cap * 128;
    const __half* vc_base = v_cache + (size_t)kvh * kv_cap * 128;

    const float inv_sqrt_d = 0.08838834764831845f;
    float m_i = -1e30f, l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = s0 + wid; t < s1; t += 8) {
        int slot = is_full ? t : (t % kv_cap);
        const __half* kp = kc_base + (size_t)slot * 128 + lane * 4;
        const __half* vp = vc_base + (size_t)slot * 128 + lane * 4;
        float dot = q0 * __half2float(kp[0]) + q1 * __half2float(kp[1])
                  + q2 * __half2float(kp[2]) + q3 * __half2float(kp[3]);
        dot = df2_warp_sum(dot);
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
        if (tid == 0) { part_m[ml_idx] = m_blk; part_l[ml_idx] = l_blk; }
        part_o[ml_idx * 128 + tid] = acc;
    }
}

__global__ void df2_query_qk_norm_rope_dpos_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    __half* __restrict__ k_q_f16,
    __half* __restrict__ v_q_f16,
    int B, int n_head, int n_head_kv, int head_dim,
    const int* __restrict__ d_start_pos,
    float rope_theta, float eps
) {
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int pos = d_start_pos[0] + b;
    int q_dim = n_head * head_dim;
    int kv_dim = n_head_kv * head_dim;
    int stride = q_dim + 2 * kv_dim;
    const float* row = qkv + (size_t)b * stride;

    __shared__ float s[128], warp_sums[4];

    if (blk < n_head) {
        float val = row[blk * head_dim + tid];
        float ws = df2_warp_sum(val * val);
        if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
        __syncthreads();
        __shared__ float inv;
        if (tid == 0) {
            float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
            inv = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s[tid] = val * inv * q_norm_w[tid];
        __syncthreads();

        int half_d = head_dim >> 1;
        int pair = (tid < half_d) ? tid : (tid - half_d);
        float inv_freq = exp2f(-((float)(2 * pair) / (float)head_dim) * log2f(rope_theta));
        float ang = (float)pos * inv_freq;
        float sn, c;
        sincosf(ang, &sn, &c);
        float out_v = (tid < half_d) ? (s[tid] * c - s[tid + half_d] * sn) : (s[tid] * c + s[tid - half_d] * sn);
        q_out[(size_t)b * q_dim + blk * head_dim + tid] = out_v;
    } else if (blk < n_head + n_head_kv) {
        int kvh = blk - n_head;
        float val = row[q_dim + kvh * head_dim + tid];
        float ws = df2_warp_sum(val * val);
        if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
        __syncthreads();
        __shared__ float inv;
        if (tid == 0) {
            float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
            inv = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s[tid] = val * inv * k_norm_w[tid];
        __syncthreads();

        int half_d = head_dim >> 1;
        int pair = (tid < half_d) ? tid : (tid - half_d);
        float inv_freq = exp2f(-((float)(2 * pair) / (float)head_dim) * log2f(rope_theta));
        float ang = (float)pos * inv_freq;
        float sn, c;
        sincosf(ang, &sn, &c);
        float out_v = (tid < half_d) ? (s[tid] * c - s[tid + half_d] * sn) : (s[tid] * c + s[tid - half_d] * sn);
        size_t dst_off = ((size_t)kvh * B + b) * head_dim + tid;
        k_q_f16[dst_off] = __float2half(out_v);
    } else {
        int kvh = blk - n_head - n_head_kv;
        if (kvh < n_head_kv) {
            float v_val = row[q_dim + kv_dim + kvh * head_dim + tid];
            size_t dst_off = ((size_t)kvh * B + b) * head_dim + tid;
            v_q_f16[dst_off] = __float2half(v_val);
        }
    }
}

__global__ void df2_attn_noncausal_splitkv_stage1_dctx_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_ctx,
    const __half* __restrict__ v_ctx,
    const __half* __restrict__ k_q,
    const __half* __restrict__ v_q,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int B, int n_head, int n_head_kv, int kv_cap,
    const int* __restrict__ d_ctx_len
) {
    int qh = blockIdx.x;
    int sp = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int kvh = qh / (n_head / n_head_kv);
    int ctx_len = d_ctx_len[0];
    int q_dim = n_head * 128;

    int t_start = (ctx_len + b + 1 > kv_cap) ? (ctx_len + b + 1 - kv_cap) : 0;
    if (t_start > ctx_len) t_start = ctx_len;
    int ctx_span = ctx_len - t_start;

    size_t ml_idx = ((size_t)b * n_head + qh) * 4 + sp;
    int s0, s1;
    if (ctx_span < 256) {
        if (sp > 0) {
            if (tid == 0) { part_m[ml_idx] = -1e30f; part_l[ml_idx] = 0.0f; }
            return;
        }
        s0 = t_start; s1 = ctx_len;
    } else {
        int chunk = (ctx_span + 3) >> 2;
        s0 = t_start + sp * chunk;
        s1 = s0 + chunk;
        if (s1 > ctx_len) s1 = ctx_len;
        if (s0 >= s1 && sp > 0) {
            if (tid == 0) { part_m[ml_idx] = -1e30f; part_l[ml_idx] = 0.0f; }
            return;
        }
    }

    const float* q_ptr = q + (size_t)b * q_dim + qh * 128;
    float q0 = q_ptr[lane * 4 + 0], q1 = q_ptr[lane * 4 + 1];
    float q2 = q_ptr[lane * 4 + 2], q3 = q_ptr[lane * 4 + 3];
    const __half* kc_base = k_ctx + (size_t)kvh * kv_cap * 128;
    const __half* vc_base = v_ctx + (size_t)kvh * kv_cap * 128;
    const __half* kq_base = k_q + (size_t)kvh * B * 128;
    const __half* vq_base = v_q + (size_t)kvh * B * 128;

    const float inv_sqrt_d = 0.08838834764831845f;
    float m_i = -1e30f, l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = s0 + wid; t < s1; t += 8) {
        int slot = t % kv_cap;
        const __half* kp = kc_base + (size_t)slot * 128 + lane * 4;
        const __half* vp = vc_base + (size_t)slot * 128 + lane * 4;
        float dot = q0 * __half2float(kp[0]) + q1 * __half2float(kp[1])
                  + q2 * __half2float(kp[2]) + q3 * __half2float(kp[3]);
        dot = df2_warp_sum(dot);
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

    if (sp == 0) {
        for (int qj = wid; qj < B; qj += 8) {
            const __half* kp = kq_base + (size_t)qj * 128 + lane * 4;
            const __half* vp = vq_base + (size_t)qj * 128 + lane * 4;
            float dot = q0 * __half2float(kp[0]) + q1 * __half2float(kp[1])
                      + q2 * __half2float(kp[2]) + q3 * __half2float(kp[3]);
            dot = df2_warp_sum(dot);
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
        if (tid == 0) { part_m[ml_idx] = m_blk; part_l[ml_idx] = l_blk; }
        part_o[ml_idx * 128 + tid] = acc;
    }
}

__global__ void df2_candidate_select_walk_danchor_kernel(
    const uint32_t* __restrict__ pred_q,
    const uint16_t* __restrict__ pred_s,
    const uint32_t* __restrict__ succ_q,
    const uint16_t* __restrict__ succ_s,
    const float* __restrict__ h_proj,
    const int* __restrict__ cand_ids,
    const float* __restrict__ unary_vals,
    const int* __restrict__ d_anchor_tok,
    int K_slots, int rank, int top_k, int n_vocab,
    int* __restrict__ out_tokens
) {
    __shared__ float warp_sums[8];
    __shared__ int cur_prev_tok;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    if (tid == 0) {
        int a = d_anchor_tok[0];
        if (a < 0) a = 0;
        if (a >= n_vocab) a = n_vocab - 1;
        cur_prev_tok = a;
    }
    __syncthreads();

    for (int s = 0; s < K_slots; ++s) {
        int prev = cur_prev_tok;
        float pv = (tid < rank)
            ? (df2_q8_elem(pred_q, pred_s, prev, tid, rank) * h_proj[(size_t)s * rank + tid])
            : 0.0f;

        float best_sc = -1e30f;
        int best_tok = 0;
        for (int c = 0; c < top_k; ++c) {
            int cid = cand_ids[(size_t)s * top_k + c];
            if (cid < 0) cid = 0;
            if (cid >= n_vocab) cid = n_vocab - 1;
            float sv = (tid < rank) ? df2_q8_elem(succ_q, succ_s, cid, tid, rank) : 0.0f;
            float ws = df2_warp_sum(pv * sv);
            if (lane == 0) warp_sums[wid] = ws;
            __syncthreads();
            if (tid == 0) {
                float dot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) dot += warp_sums[w];
                float sc = unary_vals[(size_t)s * top_k + c] + dot;
                if (sc > best_sc) {
                    best_sc = sc;
                    best_tok = cid;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            out_tokens[s] = best_tok;
            cur_prev_tok = best_tok;
        }
        __syncthreads();
    }
}

} // namespace

extern "C" {

int df2_set_draft_inputs(int* d_tokens, int* d_ctx_len, int* d_anchor, int anchor_tok, int mask_tok, int B, int ctx_len) {
    df2_set_draft_inputs_kernel<<<1, 32, 0, g_swar_stream>>>(d_tokens, d_ctx_len, d_anchor, anchor_tok, mask_tok, B, ctx_len);
    return (int)cudaGetLastError();
}

int df2_set_verify_inputs4(int* d_tokens, int* d_start_pos, int t0, int t1, int t2, int t3, int b, int start_pos) {
    df2_set_verify_inputs4_kernel<<<1, 1, 0, g_swar_stream>>>(d_tokens, d_start_pos, t0, t1, t2, t3, b, start_pos);
    return (int)cudaGetLastError();
}

int df2_set_i32_scalar(int* d_dst, int val) {
    df2_set_i32_scalar_kernel<<<1, 1, 0, g_swar_stream>>>(d_dst, val);
    return (int)cudaGetLastError();
}

int mg_qk_norm_rope_kv_write_batch_dpos(
    const float* d_qkvg, float* d_q_out, uint16_t* d_k_cache, uint16_t* d_v_cache,
    int B, int n_head, int n_head_kv, int head_dim, int kv_cap, int is_full,
    const int* d_start_pos, float rope_theta, float rms_eps, float qk_scale_factor
) {
    dim3 grid(n_head + 2 * n_head_kv, B);
    mg_qk_norm_rope_kv_write_batch_dpos_kernel<<<grid, head_dim, 0, g_swar_stream>>>(
        d_qkvg, d_q_out,
        reinterpret_cast<__half*>(d_k_cache), reinterpret_cast<__half*>(d_v_cache),
        n_head, n_head_kv, head_dim, kv_cap, is_full, d_start_pos, rope_theta, rms_eps, qk_scale_factor
    );
    return (int)cudaGetLastError();
}

int mg_attn_verify_gated_splitkv_dpos(
    const float* d_q, const float* d_qkvg,
    const uint16_t* d_k_cache, const uint16_t* d_v_cache,
    float* d_part_m, float* d_part_l, float* d_part_o, float* d_attn_out,
    int B, int n_head, int n_head_kv, int kv_cap, int is_full, const int* d_start_pos
) {
    dim3 g1(n_head, 4, B);
    mg_attn_verify_splitkv_stage1_dpos_kernel<<<g1, 256, 0, g_swar_stream>>>(
        d_q, reinterpret_cast<const __half*>(d_k_cache), reinterpret_cast<const __half*>(d_v_cache),
        d_part_m, d_part_l, d_part_o, n_head, n_head_kv, kv_cap, is_full, d_start_pos
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    dim3 g2(n_head, B);
    mg_attn_verify_splitkv_stage2_kernel<<<g2, 128, 0, g_swar_stream>>>(
        d_qkvg, d_part_m, d_part_l, d_part_o, d_attn_out, n_head, n_head_kv
    );
    return (int)cudaGetLastError();
}

int df2_query_qk_norm_rope_dpos(
    const float* d_qkv, const float* d_q_norm_w, const float* d_k_norm_w,
    float* d_q_out, uint16_t* d_k_q_f16, uint16_t* d_v_q_f16,
    int B, int n_head, int n_head_kv, int head_dim,
    const int* d_start_pos, float rope_theta, float eps
) {
    dim3 grid(n_head + 2 * n_head_kv, B);
    df2_query_qk_norm_rope_dpos_kernel<<<grid, head_dim, 0, g_swar_stream>>>(
        d_qkv, d_q_norm_w, d_k_norm_w, d_q_out,
        reinterpret_cast<__half*>(d_k_q_f16), reinterpret_cast<__half*>(d_v_q_f16),
        B, n_head, n_head_kv, head_dim, d_start_pos, rope_theta, eps
    );
    return (int)cudaGetLastError();
}

int df2_attn_noncausal_splitkv_dctx(
    const float* d_q, const uint16_t* d_k_ctx, const uint16_t* d_v_ctx,
    const uint16_t* d_k_q, const uint16_t* d_v_q,
    float* d_part_m, float* d_part_l, float* d_part_o, float* d_attn_out,
    int B, int n_head, int n_head_kv, int kv_cap, const int* d_ctx_len
) {
    dim3 g1(n_head, 4, B);
    df2_attn_noncausal_splitkv_stage1_dctx_kernel<<<g1, 256, 0, g_swar_stream>>>(
        d_q, reinterpret_cast<const __half*>(d_k_ctx), reinterpret_cast<const __half*>(d_v_ctx),
        reinterpret_cast<const __half*>(d_k_q), reinterpret_cast<const __half*>(d_v_q),
        d_part_m, d_part_l, d_part_o, B, n_head, n_head_kv, kv_cap, d_ctx_len
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    dim3 g2(n_head, B);
    df2_attn_noncausal_splitkv_stage2_kernel<<<g2, 128, 0, g_swar_stream>>>(
        d_part_m, d_part_l, d_part_o, d_attn_out, n_head
    );
    return (int)cudaGetLastError();
}

int df2_candidate_select_walk_danchor(
    const uint32_t* d_pred_q, const uint16_t* d_pred_s,
    const uint32_t* d_succ_q, const uint16_t* d_succ_s,
    const float* d_h_proj, const int* d_cand_ids, const float* d_unary_vals,
    const int* d_anchor_tok, int K_slots, int rank, int top_k, int n_vocab, int* d_out_tokens
) {
    df2_candidate_select_walk_danchor_kernel<<<1, 256, 0, g_swar_stream>>>(
        d_pred_q, d_pred_s, d_succ_q, d_succ_s,
        d_h_proj, d_cand_ids, d_unary_vals,
        d_anchor_tok, K_slots, rank, top_k, n_vocab, d_out_tokens
    );
    return (int)cudaGetLastError();
}

} // extern "C"

namespace {

__device__ __forceinline__ void df2_write_q4_head128(
    float val, int tid, uint16_t* __restrict__ q4_dst, __half* __restrict__ s_dst
) {
    int wid = tid >> 5;
    int lane = tid & 31;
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

__global__ void mg_qk_norm_kv_write_q4_full_batch_dpos_kernel(
    const float* __restrict__ qkvg,
    float* __restrict__ q_out,
    uint16_t* __restrict__ k_q4,
    __half* __restrict__ k_s,
    uint16_t* __restrict__ v_q4,
    __half* __restrict__ v_s,
    int n_head, int n_head_kv, int head_dim, int kv_cap,
    const int* __restrict__ d_start_pos, float rms_eps, float qk_scale_factor
) {
    int blk = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int pos = d_start_pos[0] + b;
    int q_dim = n_head * head_dim;
    int kv_dim = n_head_kv * head_dim;
    int stride = q_dim * 2 + kv_dim * 2;
    const float* qkvg_b = qkvg + (size_t)b * stride;
    __shared__ float warp_sums[4];
    __shared__ float inv;

    if (blk < n_head) {
        const float* q_src = qkvg_b + blk * head_dim;
        float val = q_src[tid];
        float ws = df2_warp_sum(val * val);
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
        float ws = df2_warp_sum(val * val);
        if ((tid & 31) == 0) warp_sums[tid >> 5] = ws;
        __syncthreads();
        if (tid == 0) {
            float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
            inv = rsqrtf(tot / (float)head_dim + rms_eps);
        }
        __syncthreads();
        size_t tok_idx = (size_t)kvh * kv_cap + (size_t)pos;
        df2_write_q4_head128(val * inv, tid, k_q4 + tok_idx * 32, k_s + tok_idx * 4);
    } else {
        int kvh = blk - n_head - n_head_kv;
        if (kvh < n_head_kv) {
            const float* v_src = qkvg_b + q_dim + kv_dim + kvh * head_dim;
            size_t tok_idx = (size_t)kvh * kv_cap + (size_t)pos;
            df2_write_q4_head128(v_src[tid], tid, v_q4 + tok_idx * 32, v_s + tok_idx * 4);
        }
    }
}

__global__ void mg_attn_verify_q4_full_splitkv_stage1_dpos_kernel(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k_q4,
    const __half* __restrict__ k_s,
    const uint16_t* __restrict__ v_q4,
    const __half* __restrict__ v_s,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head, int n_head_kv, int kv_cap, const int* __restrict__ d_start_pos
) {
    int qh = blockIdx.x;
    int sp = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g_idx = lane >> 3;
    int kvh = qh / (n_head / n_head_kv);
    int pos = d_start_pos[0] + b;
    int q_dim = n_head * 128;
    int t_end = pos + 1;

    size_t ml_idx = ((size_t)b * n_head + qh) * 4 + sp;
    int s0, s1;
    if (t_end < 256) {
        if (sp > 0) {
            if (tid == 0) { part_m[ml_idx] = -1e30f; part_l[ml_idx] = 0.0f; }
            return;
        }
        s0 = 0; s1 = t_end;
    } else {
        int chunk = (t_end + 3) >> 2;
        s0 = sp * chunk;
        s1 = s0 + chunk;
        if (s1 > t_end) s1 = t_end;
        if (s0 >= s1) {
            if (tid == 0) { part_m[ml_idx] = -1e30f; part_l[ml_idx] = 0.0f; }
            return;
        }
    }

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

    for (int t = s0 + wid; t < s1; t += 8) {
        uint16_t pk = __ldg(kq_base + (size_t)t * 32 + lane);
        float ks = __half2float(__ldg(ks_base + (size_t)t * 4 + g_idx));
        float dot = (q0 * ((float)((pk >>  0) & 0xFu) - 8.0f)
                   + q1 * ((float)((pk >>  4) & 0xFu) - 8.0f)
                   + q2 * ((float)((pk >>  8) & 0xFu) - 8.0f)
                   + q3 * ((float)((pk >> 12) & 0xFu) - 8.0f)) * ks;
        dot = df2_warp_sum(dot);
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
        if (tid == 0) { part_m[ml_idx] = m_blk; part_l[ml_idx] = l_blk; }
        part_o[ml_idx * 128 + tid] = acc;
    }
}

} // anonymous namespace

extern "C" {

int mg_qk_norm_kv_write_q4_full_batch_dpos(
    const float* d_qkvg, float* d_q_out,
    uint16_t* d_k_q4, uint16_t* d_k_s, uint16_t* d_v_q4, uint16_t* d_v_s,
    int B, int n_head, int n_head_kv, int head_dim, int kv_cap,
    const int* d_start_pos, float rms_eps, float qk_scale_factor
) {
    dim3 grid(n_head + 2 * n_head_kv, B);
    mg_qk_norm_kv_write_q4_full_batch_dpos_kernel<<<grid, head_dim, 0, g_swar_stream>>>(
        d_qkvg, d_q_out, d_k_q4, reinterpret_cast<__half*>(d_k_s),
        d_v_q4, reinterpret_cast<__half*>(d_v_s),
        n_head, n_head_kv, head_dim, kv_cap, d_start_pos, rms_eps, qk_scale_factor
    );
    return (int)cudaGetLastError();
}

int mg_attn_verify_q4_full_splitkv_dpos(
    const float* d_q, const float* d_qkvg,
    const uint16_t* d_k_q4, const uint16_t* d_k_s,
    const uint16_t* d_v_q4, const uint16_t* d_v_s,
    float* d_part_m, float* d_part_l, float* d_part_o, float* d_attn_out,
    int B, int n_head, int n_head_kv, int kv_cap, const int* d_start_pos
) {
    dim3 g1(n_head, 4, B);
    mg_attn_verify_q4_full_splitkv_stage1_dpos_kernel<<<g1, 256, 0, g_swar_stream>>>(
        d_q, d_k_q4, reinterpret_cast<const __half*>(d_k_s),
        d_v_q4, reinterpret_cast<const __half*>(d_v_s),
        d_part_m, d_part_l, d_part_o, n_head, n_head_kv, kv_cap, d_start_pos
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    dim3 g2(n_head, B);
    mg_attn_verify_splitkv_stage2_kernel<<<g2, 128, 0, g_swar_stream>>>(
        d_qkvg, d_part_m, d_part_l, d_part_o, d_attn_out, n_head, n_head_kv
    );
    return (int)cudaGetLastError();
}

} // extern "C"
