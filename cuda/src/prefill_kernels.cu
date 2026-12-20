#include "ffi_api.h"
#include "swar_common.cuh"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Hybrid Chunked Prefill 用 CUDA カーネル群 (P100 sm_60 倍速 FP16 18.7 TFLOPS 活用)
// - Decode パス (Batch=1 T-MAC + CUDA Graph) には一切影響せず Prefill のみ 10x+ 高速化!
// ---------------------------------------------------------------------------

static cublasHandle_t g_prefill_cublas = nullptr;
static cudaStream_t g_dequant_stream = nullptr;
static cudaEvent_t  g_dequant_done[2] = {nullptr, nullptr};
static cudaEvent_t  g_gemm_done[2]    = {nullptr, nullptr};

static inline cublasStatus_t ensure_prefill_cublas() {
    if (!g_prefill_cublas) {
        cublasStatus_t st = cublasCreate(&g_prefill_cublas);
        if (st != CUBLAS_STATUS_SUCCESS) return st;
        cublasSetStream(g_prefill_cublas, g_swar_stream);
    }
    if (!g_dequant_stream) {
        cudaStreamCreateWithFlags(&g_dequant_stream, cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&g_dequant_done[0], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&g_dequant_done[1], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&g_gemm_done[0],    cudaEventDisableTiming);
        cudaEventCreateWithFlags(&g_gemm_done[1],    cudaEventDisableTiming);
    }
    return CUBLAS_STATUS_SUCCESS;
}

static inline cublasGemmAlgo_t select_p100_hgemm_algo(int M, int N, int K) {
    if (N == 512) {
        if (M == 17408 && K == 5120)  return CUBLAS_GEMM_ALGO5;
        if (M == 5120  && K == 17408) return CUBLAS_GEMM_ALGO2;
        if (M == 16384 && K == 5120)  return CUBLAS_GEMM_ALGO6;
        if (M == 14336 && K == 5120)  return CUBLAS_GEMM_ALGO3;
        if (M == 5120  && K == 6144)  return CUBLAS_GEMM_ALGO2;
    }
    return CUBLAS_GEMM_DEFAULT;
}

__device__ __forceinline__ float pf_warp_reduce_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float pf_warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 1));
    return v;
}

// ---------------------------------------------------------------------------
// 1. T-MAC 5-trit/byte 重み -> 一時 FP16 展開カーネル (SMEM 16x256 転置 + STG.128 16発!)
//    出力: W_f16[K, M_tile] (Row-Major [K, M_tile] = cuBLAS Column-Major [M_tile, K], ld=M_tile!)
//    Grid = ((M_tile + 255) / 256, num_groups), Block = 256
// ---------------------------------------------------------------------------
__global__ void tmac_dequant_to_f16_kernel(
    const uint4* __restrict__ W_b0_15,
    const uint2* __restrict__ W_b16_23,
    const uint32_t* __restrict__ W_b24_25_sc,
    __half* __restrict__ W_f16_out, // [K, M_tile] (m 方向が連続 -> STG.128 完全コアレス!)
    int row_start,
    int M_tile,
    int m_pad
) {
    // 5-trit デコード LUT (243 x 16bit: 2bit x 5 = 0:-1, 1:0, 2:+1)
    __shared__ uint16_t s_dec[243];
    // 16 K-ステップ x 256 行の展開バッファ (8 KB, 16-byte アラインで STG.128 書き出し!)
    __shared__ __align__(16) __half s_tile[16][256];

    int tid = threadIdx.x;
    if (tid < 243) {
        int t = tid;
        uint16_t code = 0;
        #pragma unroll
        for (int e = 0; e < 5; ++e) {
            code |= static_cast<uint16_t>(t % 3) << (e * 2);
            t /= 3;
        }
        s_dec[tid] = code;
    }
    __syncthreads();

    int blk_r = blockIdx.x * 256;
    int r_local = blk_r + tid;
    bool valid_r = (r_local < M_tile);
    int g = blockIdx.y;

    uint4 p = make_uint4(0, 0, 0, 0);
    uint2 m = make_uint2(0, 0);
    uint32_t qs = 0;
    __half sc_tbl[3];
    sc_tbl[0] = __float2half(0.0f);
    sc_tbl[1] = __float2half(0.0f);
    sc_tbl[2] = __float2half(0.0f);

    if (valid_r) {
        size_t idx = static_cast<size_t>(g) * m_pad + (row_start + r_local);
        p  = __ldg(&W_b0_15[idx]);
        m  = __ldg(&W_b16_23[idx]);
        qs = __ldg(&W_b24_25_sc[idx]);
        uint16_t sb = static_cast<uint16_t>(qs >> 16);
        __half sc_pos = *reinterpret_cast<const __half*>(&sb);
        sc_tbl[0] = __hneg(sc_pos);
        sc_tbl[1] = __float2half(0.0f);
        sc_tbl[2] = sc_pos;
    }

    // 26 バイトを配列化
    uint8_t bytes[26];
    bytes[ 0] = (p.x >>  0) & 0xFFu; bytes[ 1] = (p.x >>  8) & 0xFFu;
    bytes[ 2] = (p.x >> 16) & 0xFFu; bytes[ 3] = (p.x >> 24) & 0xFFu;
    bytes[ 4] = (p.y >>  0) & 0xFFu; bytes[ 5] = (p.y >>  8) & 0xFFu;
    bytes[ 6] = (p.y >> 16) & 0xFFu; bytes[ 7] = (p.y >> 24) & 0xFFu;
    bytes[ 8] = (p.z >>  0) & 0xFFu; bytes[ 9] = (p.z >>  8) & 0xFFu;
    bytes[10] = (p.z >> 16) & 0xFFu; bytes[11] = (p.z >> 24) & 0xFFu;
    bytes[12] = (p.w >>  0) & 0xFFu; bytes[13] = (p.w >>  8) & 0xFFu;
    bytes[14] = (p.w >> 16) & 0xFFu; bytes[15] = (p.w >> 24) & 0xFFu;
    bytes[16] = (m.x >>  0) & 0xFFu; bytes[17] = (m.x >>  8) & 0xFFu;
    bytes[18] = (m.x >> 16) & 0xFFu; bytes[19] = (m.x >> 24) & 0xFFu;
    bytes[20] = (m.y >>  0) & 0xFFu; bytes[21] = (m.y >>  8) & 0xFFu;
    bytes[22] = (m.y >> 16) & 0xFFu; bytes[23] = (m.y >> 24) & 0xFFu;
    bytes[24] = (qs  >>  0) & 0xFFu; bytes[25] = (qs  >>  8) & 0xFFu;

    int kg = g * 128;
    int k_sub = tid >> 5;   // 0..7
    int col8  = tid & 31;   // 0..31 (各スレッド 8 half = uint4 = 16B!)
    bool full_blk = (blk_r + 256 <= M_tile) && ((M_tile & 7) == 0);

    // 15 要素 (3 バイト) ずつ 8 回 + 残り 8 要素 (2 バイト) = 計 9 回フラッシュ!
    auto flush_tile = [&](int k_base, int n_k) __attribute__((always_inline)) {
        __syncthreads();
        if (full_blk) {
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                int kk = pass * 8 + k_sub;
                if (kk < n_k) {
                    uint4 v4 = reinterpret_cast<const uint4*>(&s_tile[kk][col8 * 8])[0];
                    reinterpret_cast<uint4*>(W_f16_out + static_cast<size_t>(k_base + kk) * M_tile + blk_r)[col8] = v4;
                }
            }
        } else {
            for (int kk = 0; kk < n_k; ++kk) {
                if (valid_r) {
                    W_f16_out[static_cast<size_t>(k_base + kk) * M_tile + r_local] = s_tile[kk][tid];
                }
            }
        }
        __syncthreads();
    };

    // 0..119 (24 バイト = 8 グループ x 3 バイト = 15 要素ずつ)
    #pragma unroll
    for (int grp3 = 0; grp3 < 8; ++grp3) {
        if (valid_r) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                uint16_t code = s_dec[bytes[grp3 * 3 + j]];
                #pragma unroll
                for (int e = 0; e < 5; ++e) {
                    s_tile[j * 5 + e][tid] = sc_tbl[(code >> (e * 2)) & 3u];
                }
            }
        }
        flush_tile(kg + grp3 * 15, 15);
    }

    // 120..127 (残り 8 要素 = bytes[24] の 5 要素 + bytes[25] の 3 要素)
    if (valid_r) {
        uint16_t c24 = s_dec[bytes[24]];
        #pragma unroll
        for (int e = 0; e < 5; ++e) {
            s_tile[e][tid] = sc_tbl[(c24 >> (e * 2)) & 3u];
        }
        uint16_t c25 = s_dec[bytes[25]];
        #pragma unroll
        for (int e = 0; e < 3; ++e) {
            s_tile[5 + e][tid] = sc_tbl[(c25 >> (e * 2)) & 3u];
        }
    }
    flush_tile(kg + 120, 8);
}

// ---------------------------------------------------------------------------
// 2. バッチ化基本オペレータ群 (Embedding, RMSNorm, Add+RMSNorm, Hadamard->F16, SwiGLU+Hadamard->F16)
// ---------------------------------------------------------------------------
__global__ void prefill_pq2_0_embd_batch_kernel(
    const uint8_t* __restrict__ embd_raw,
    const int* __restrict__ d_token_ids, // [B]
    const float* __restrict__ signs,
    float* __restrict__ x_out,           // [B, n_embd]
    int n_embd,
    int apply_inv_hadamard
) {
    __shared__ float s[1024];
    int blk = blockIdx.x;
    int b   = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int base = blk * 1024;
    if (base >= n_embd) return;

    int token_id = d_token_ids[b];
    size_t row_bytes = static_cast<size_t>(n_embd / 128) * 34;
    const uint8_t* row = embd_raw + static_cast<size_t>(token_id) * row_bytes;

    int e0 = base + 2 * tid;
    int g = e0 >> 7;
    int local = e0 & 127;
    int q = local >> 2;
    int sub = local & 3;

    const uint8_t* blk_ptr = row + static_cast<size_t>(g) * 34;
    uint16_t d_bits = static_cast<uint16_t>(blk_ptr[0]) | (static_cast<uint16_t>(blk_ptr[1]) << 8);
    float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    uint8_t byte_val = blk_ptr[2 + q];
    float x0 = static_cast<float>(static_cast<int>((byte_val >> (sub * 2)) & 0x03u) - 1) * d;
    float x1 = static_cast<float>(static_cast<int>((byte_val >> ((sub + 1) * 2)) & 0x03u) - 1) * d;

    float* out_b = x_out + static_cast<size_t>(b) * n_embd;
    if (!apply_inv_hadamard) {
        reinterpret_cast<float2*>(out_b + base)[tid] = make_float2(x0, x1);
        return;
    }

    float v0 = x0 + x1;
    float v1 = x0 - x1;
    #pragma unroll
    for (int step = 1; step <= 16; step <<= 1) {
        float o0 = __shfl_xor_sync(0xffffffffu, v0, step);
        float o1 = __shfl_xor_sync(0xffffffffu, v1, step);
        bool upper = (lane & step) != 0;
        v0 = upper ? (o0 - v0) : (v0 + o0);
        v1 = upper ? (o1 - v1) : (v1 + o1);
    }
    s[2 * tid] = v0;
    s[2 * tid + 1] = v1;
    __syncthreads();
    #pragma unroll
    for (int len = 64; len < 1024; len <<= 1) {
        int group = tid / len;
        int offset = tid & (len - 1);
        int idx0 = group * (len << 1) + offset;
        int idx1 = idx0 + len;
        float a = s[idx0], bv = s[idx1];
        s[idx0] = a + bv;
        s[idx1] = a - bv;
        __syncthreads();
    }
    const float scale = 1.0f / 32.0f;
    float o0 = s[2 * tid] * scale;
    float o1 = s[2 * tid + 1] * scale;
    if (signs) {
        float2 sg = reinterpret_cast<const float2*>(signs + base)[tid];
        o0 *= sg.x; o1 *= sg.y;
    }
    reinterpret_cast<float2*>(out_b + base)[tid] = make_float2(o0, o1);
}

__global__ void prefill_rms_norm_batch_kernel(
    const float* __restrict__ x,   // [B, n]
    const float* __restrict__ w,   // [n]
    float* __restrict__ out,       // [B, n]
    int n,
    float eps
) {
    __shared__ float warp_sums[32];
    int b = blockIdx.x;
    int tid = threadIdx.x; // 1024
    int n4 = n >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(b) * n);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* o4 = reinterpret_cast<float4*>(out + static_cast<size_t>(b) * n);

    float4 x_reg[2];
    int c = 0;
    float sum = 0.0f;
    for (int i = tid; i < n4; i += 1024) {
        float4 xv = x4[i];
        if (c < 2) x_reg[c] = xv;
        c++;
        sum += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    sum = pf_warp_reduce_sum(sum);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float val = pf_warp_reduce_sum(warp_sums[tid]);
        if (tid == 0) warp_sums[0] = rsqrtf(val / static_cast<float>(n) + eps);
    }
    __syncthreads();
    float inv_rms = warp_sums[0];
    int k = 0;
    for (int i = tid; i < n4; i += 1024) {
        float4 xv = (k < 2) ? x_reg[k] : x4[i];
        k++;
        float4 wv = w4[i];
        o4[i] = make_float4(xv.x * inv_rms * wv.x, xv.y * inv_rms * wv.y,
                            xv.z * inv_rms * wv.z, xv.w * inv_rms * wv.w);
    }
}

__global__ void prefill_add_rms_norm_batch_kernel(
    float* __restrict__ x,         // [B, n]
    const float* __restrict__ res, // [B, n]
    const float* __restrict__ w,   // [n]
    float* __restrict__ out,       // [B, n]
    int n,
    float eps
) {
    __shared__ float warp_sums[32];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int n4 = n >> 2;
    float4* x4 = reinterpret_cast<float4*>(x + static_cast<size_t>(b) * n);
    const float4* r4 = reinterpret_cast<const float4*>(res + static_cast<size_t>(b) * n);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* o4 = reinterpret_cast<float4*>(out + static_cast<size_t>(b) * n);

    float4 x_reg[2];
    int c = 0;
    float sum = 0.0f;
    for (int i = tid; i < n4; i += 1024) {
        float4 xv = x4[i];
        float4 rv = r4[i];
        xv.x += rv.x; xv.y += rv.y; xv.z += rv.z; xv.w += rv.w;
        x4[i] = xv;
        if (c < 2) x_reg[c] = xv;
        c++;
        sum += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    sum = pf_warp_reduce_sum(sum);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float val = pf_warp_reduce_sum(warp_sums[tid]);
        if (tid == 0) warp_sums[0] = rsqrtf(val / static_cast<float>(n) + eps);
    }
    __syncthreads();
    float inv_rms = warp_sums[0];
    int k = 0;
    for (int i = tid; i < n4; i += 1024) {
        float4 xv = (k < 2) ? x_reg[k] : x4[i];
        k++;
        float4 wv = w4[i];
        o4[i] = make_float4(xv.x * inv_rms * wv.x, xv.y * inv_rms * wv.y,
                            xv.z * inv_rms * wv.z, xv.w * inv_rms * wv.w);
    }
}

__global__ void prefill_add_rms_norm_batch_f16res_kernel(
    float* __restrict__ x,          // [B, n]
    const __half* __restrict__ res, // [B, n] FP16 (Hgemm 出力を直接入力!)
    const float* __restrict__ w,    // [n]
    float* __restrict__ out,        // [B, n]
    int n,
    float eps
) {
    __shared__ float warp_sums[32];
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int n4 = n >> 2;
    float4* x4 = reinterpret_cast<float4*>(x + static_cast<size_t>(b) * n);
    const uint2* r2 = reinterpret_cast<const uint2*>(res + static_cast<size_t>(b) * n);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* o4 = reinterpret_cast<float4*>(out + static_cast<size_t>(b) * n);

    float4 x_reg[2];
    int c = 0;
    float sum = 0.0f;
    for (int i = tid; i < n4; i += 1024) {
        float4 xv = x4[i];
        uint2 rh = __ldg(&r2[i]);
        float2 r0 = __half22float2(*reinterpret_cast<const __half2*>(&rh.x));
        float2 r1 = __half22float2(*reinterpret_cast<const __half2*>(&rh.y));
        xv.x += r0.x; xv.y += r0.y; xv.z += r1.x; xv.w += r1.y;
        x4[i] = xv;
        if (c < 2) x_reg[c] = xv;
        c++;
        sum += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    sum = pf_warp_reduce_sum(sum);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float val = pf_warp_reduce_sum(warp_sums[tid]);
        if (tid == 0) warp_sums[0] = rsqrtf(val / static_cast<float>(n) + eps);
    }
    __syncthreads();
    float inv_rms = warp_sums[0];
    int k = 0;
    for (int i = tid; i < n4; i += 1024) {
        float4 xv = (k < 2) ? x_reg[k] : x4[i];
        k++;
        float4 wv = w4[i];
        o4[i] = make_float4(xv.x * inv_rms * wv.x, xv.y * inv_rms * wv.y,
                            xv.z * inv_rms * wv.z, xv.w * inv_rms * wv.w);
    }
}

__global__ void prefill_hadamard_to_f16_batch_kernel(
    const float* __restrict__ x_in, // [B, n]
    const float* __restrict__ signs,
    __half* __restrict__ x_out_f16, // [B, n]
    int n
) {
    __shared__ float s[1024];
    int blk = blockIdx.x;
    int b   = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int base = blk * 1024;
    if (base >= n) return;

    const float* src_b = x_in + static_cast<size_t>(b) * n;
    float2 v = reinterpret_cast<const float2*>(src_b + base)[tid];
    if (signs) {
        float2 sg = reinterpret_cast<const float2*>(signs + base)[tid];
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
    s[2 * tid] = v0;
    s[2 * tid + 1] = v1;
    __syncthreads();
    #pragma unroll
    for (int len = 64; len < 1024; len <<= 1) {
        int group = tid / len;
        int offset = tid & (len - 1);
        int idx0 = group * (len << 1) + offset;
        int idx1 = idx0 + len;
        float a = s[idx0], bv = s[idx1];
        s[idx0] = a + bv;
        s[idx1] = a - bv;
        __syncthreads();
    }
    const float scale = 1.0f / 32.0f;
    __half2* out2 = reinterpret_cast<__half2*>(x_out_f16 + static_cast<size_t>(b) * n + base);
    out2[tid] = __floats2half2_rn(s[2 * tid] * scale, s[2 * tid + 1] * scale);
}

__global__ void prefill_f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i8 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t base = i8 * 8;
    if (base + 8 <= n) {
        const float4* s4 = reinterpret_cast<const float4*>(src + base);
        float4 a = s4[0];
        float4 b = s4[1];
        __half2 h0 = __floats2half2_rn(a.x, a.y);
        __half2 h1 = __floats2half2_rn(a.z, a.w);
        __half2 h2 = __floats2half2_rn(b.x, b.y);
        __half2 h3 = __floats2half2_rn(b.z, b.w);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h0);
        out.y = *reinterpret_cast<const uint32_t*>(&h1);
        out.z = *reinterpret_cast<const uint32_t*>(&h2);
        out.w = *reinterpret_cast<const uint32_t*>(&h3);
        reinterpret_cast<uint4*>(dst + base)[0] = out;
    } else {
        for (size_t i = base; i < n; ++i) dst[i] = __float2half(src[i]);
    }
}

__global__ void prefill_f16_to_f32_kernel(const __half* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i8 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t base = i8 * 8;
    if (base + 8 <= n) {
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(src + base));
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        float4* d4 = reinterpret_cast<float4*>(dst + base);
        d4[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
        d4[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    } else {
        for (size_t i = base; i < n; ++i) dst[i] = __half2float(src[i]);
    }
}

__global__ void prefill_swiglu_hadamard_to_f16_batch_kernel(
    const float* __restrict__ gate_up, // [B, 2 * n_ff]
    const float* __restrict__ signs,
    __half* __restrict__ x_out_f16,    // [B, n_ff]
    int n_ff
) {
    __shared__ float s[1024];
    int blk = blockIdx.x;
    int b   = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int base = blk * 1024;
    if (base >= n_ff) return;

    const float* row = gate_up + static_cast<size_t>(b) * (2 * n_ff);
    float2 gv = reinterpret_cast<const float2*>(row + base)[tid];
    float2 uv = reinterpret_cast<const float2*>(row + n_ff + base)[tid];
    float2 v;
    v.x = (gv.x / (1.0f + __expf(-gv.x))) * uv.x;
    v.y = (gv.y / (1.0f + __expf(-gv.y))) * uv.y;
    if (signs) {
        float2 sg = reinterpret_cast<const float2*>(signs + base)[tid];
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
    s[2 * tid] = v0;
    s[2 * tid + 1] = v1;
    __syncthreads();
    #pragma unroll
    for (int len = 64; len < 1024; len <<= 1) {
        int group = tid / len;
        int offset = tid & (len - 1);
        int idx0 = group * (len << 1) + offset;
        int idx1 = idx0 + len;
        float a = s[idx0], bv = s[idx1];
        s[idx0] = a + bv;
        s[idx1] = a - bv;
        __syncthreads();
    }
    const float scale = 1.0f / 32.0f;
    __half2* out2 = reinterpret_cast<__half2*>(x_out_f16 + static_cast<size_t>(b) * n_ff + base);
    out2[tid] = __floats2half2_rn(s[2 * tid] * scale, s[2 * tid + 1] * scale);
}

__global__ void prefill_swiglu_hadamard_to_f16_from_f16_kernel(
    const __half* __restrict__ gate_up, // [B, 2 * n_ff] FP16 (Hgemm 出力を直接入力!)
    const float* __restrict__ signs,
    __half* __restrict__ x_out_f16,     // [B, n_ff]
    int n_ff
) {
    __shared__ float s[1024];
    int blk = blockIdx.x;
    int b   = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int base = blk * 1024;
    if (base >= n_ff) return;

    const __half* row = gate_up + static_cast<size_t>(b) * (2 * n_ff);
    __half2 gh = __ldg(reinterpret_cast<const __half2*>(row + base) + tid);
    __half2 uh = __ldg(reinterpret_cast<const __half2*>(row + n_ff + base) + tid);
    float2 gv = __half22float2(gh);
    float2 uv = __half22float2(uh);
    float2 v;
    v.x = (gv.x / (1.0f + __expf(-gv.x))) * uv.x;
    v.y = (gv.y / (1.0f + __expf(-gv.y))) * uv.y;
    if (signs) {
        float2 sg = reinterpret_cast<const float2*>(signs + base)[tid];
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
    s[2 * tid] = v0;
    s[2 * tid + 1] = v1;
    __syncthreads();
    #pragma unroll
    for (int len = 64; len < 1024; len <<= 1) {
        int group = tid / len;
        int offset = tid & (len - 1);
        int idx0 = group * (len << 1) + offset;
        int idx1 = idx0 + len;
        float a = s[idx0], bv = s[idx1];
        s[idx0] = a + bv;
        s[idx1] = a - bv;
        __syncthreads();
    }
    const float scale = 1.0f / 32.0f;
    __half2* out2 = reinterpret_cast<__half2*>(x_out_f16 + static_cast<size_t>(b) * n_ff + base);
    out2[tid] = __floats2half2_rn(s[2 * tid] * scale, s[2 * tid + 1] * scale);
}

// ---------------------------------------------------------------------------
// 3. バッチ化 GDN Conv1d + レジスタ常駐 1-pass GDN チャンク更新 (HBM2 状態往復 1/B!)
// ---------------------------------------------------------------------------
__global__ void prefill_gdn_conv1d_silu_batch_kernel(
    float* __restrict__ conv_state,       // [4, conv_dim]
    const float* __restrict__ qkv_z_batch,// [B, conv_dim + z_dim]
    const float* __restrict__ conv_weight,// [conv_dim, 4]
    float* __restrict__ conv_out_batch,   // [B, conv_dim]
    int B,
    int conv_dim,
    int qkv_z_stride
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    float s0 = conv_state[1 * conv_dim + c];
    float s1 = conv_state[2 * conv_dim + c];
    float s2 = conv_state[3 * conv_dim + c];
    const float* w = conv_weight + c * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (int b = 0; b < B; ++b) {
        float s3 = qkv_z_batch[static_cast<size_t>(b) * qkv_z_stride + c];
        float val = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        conv_out_batch[static_cast<size_t>(b) * conv_dim + c] = val / (1.0f + __expf(-val));
        s0 = s1; s1 = s2; s2 = s3;
    }
    conv_state[0 * conv_dim + c] = s0; // 1つ前の値だが次ステップで上書きされる
    conv_state[1 * conv_dim + c] = s0;
    conv_state[2 * conv_dim + c] = s1;
    conv_state[3 * conv_dim + c] = s2;
}

// 3a. GDN 事前並列準備カーネル: B トークン全並列で q/k L2 正規化 & beta/decay 事前計算 (インプレース!)
//     Grid = (num_k_heads * 2 + 1, B), Block = 128
__global__ void prefill_gdn_prep_qk_ba_kernel(
    float* __restrict__ conv_out_batch,   // [B, conv_dim] (前半 q[nk*128], 次 k[nk*128] をインプレース正規化)
    float* __restrict__ beta_alpha_batch, // [B, 2 * num_v_heads] (beta, decay へインプレース変換)
    const float* __restrict__ ssm_dt_bias,
    const float* __restrict__ ssm_a,
    int conv_dim,
    int num_k_heads,
    int num_v_heads,
    float eps
) {
    __shared__ float warp_sums[4];
    int bid = blockIdx.x;
    int b   = blockIdx.y;
    int tid = threadIdx.x; // 0..127

    if (bid < num_k_heads * 2) {
        bool is_q = (bid < num_k_heads);
        int hk = is_q ? bid : (bid - num_k_heads);
        float* ptr = conv_out_batch + static_cast<size_t>(b) * conv_dim + (is_q ? 0 : num_k_heads * 128) + hk * 128;
        float v = ptr[tid];
        float sq = pf_warp_reduce_sum(v * v);
        if ((tid & 31) == 0) warp_sums[tid >> 5] = sq;
        __syncthreads();
        float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
        float inv = rsqrtf(tot + eps) * (is_q ? (1.0f / sqrtf(128.0f)) : 1.0f);
        ptr[tid] = v * inv;
    } else if (tid < num_v_heads) {
        float* ba = beta_alpha_batch + static_cast<size_t>(b) * (2 * num_v_heads);
        float beta_raw = ba[tid];
        float alpha_raw = ba[num_v_heads + tid];
        ba[tid] = 1.0f / (1.0f + __expf(-beta_raw));
        float ab = alpha_raw + ssm_dt_bias[tid];
        float sp = (ab > 20.0f) ? ab : log1pf(__expf(ab));
        ba[num_v_heads + tid] = __expf(sp * ssm_a[tid]);
    }
}

// 3b. 状態 S をチャンク先頭で 1 回だけ __half2 レジスタ (16本!) へロード -> B トークン連続更新 (倍速 __hfma2 + 同期ゼロ!)
//     Grid = num_v_heads (48), Block = 512 (1行 4スレッド: 各スレッド 16 __half2 = 32 要素)
__global__ void prefill_gdn_chunk_kernel(
    const float* __restrict__ conv_out_batch,   // [B, conv_dim] (q, k 正規化済み!)
    const float* __restrict__ beta_alpha_batch, // [B, 2 * num_v_heads] (beta, decay 計算済み!)
    uint16_t* __restrict__ ssm_state_f16,       // [num_v_heads, 128, 128]
    float* __restrict__ out_perm_batch,         // [B, num_v_heads * 128] (Permute 済み位置へ生出力!)
    int B,
    int conv_dim,
    int num_k_heads,
    int num_v_heads
) {
    int hv = blockIdx.x;
    if (hv >= num_v_heads) return;
    int tid = threadIdx.x; // 0..511
    int j = tid >> 2;      // 0..127
    int q_id = tid & 3;    // 0..3
    int hk = hv % num_k_heads;
    int key_dim = num_k_heads * 128;

    int rep = num_v_heads / num_k_heads;
    int hv_out = (hv % num_k_heads) * rep + (hv / num_k_heads);

    // チャンク先頭で状態 S[hv, j, base..base+31] を __half2 x 16 (16 regs!) へ 1 回だけロード!
    uint4* S_row16 = reinterpret_cast<uint4*>(ssm_state_f16 + (static_cast<size_t>(hv) * 128 + j) * 128);
    int base_i8 = q_id * 4;
    __half2 s_reg[16];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint4 raw = S_row16[base_i8 + k];
        s_reg[k * 4 + 0] = *reinterpret_cast<const __half2*>(&raw.x);
        s_reg[k * 4 + 1] = *reinterpret_cast<const __half2*>(&raw.y);
        s_reg[k * 4 + 2] = *reinterpret_cast<const __half2*>(&raw.z);
        s_reg[k * 4 + 3] = *reinterpret_cast<const __half2*>(&raw.w);
    }

    int base32 = q_id * 32;
    size_t out_stride = static_cast<size_t>(num_v_heads) * 128;

    // 同期ゼロ・SFU ゼロ・P100 倍速 __hfma2 で B トークンを一気に駆け抜ける!
    for (int b = 0; b < B; ++b) {
        const float* conv_qkv = conv_out_batch + static_cast<size_t>(b) * conv_dim;
        const float4* q4 = reinterpret_cast<const float4*>(conv_qkv + hk * 128 + base32);
        const float4* k4 = reinterpret_cast<const float4*>(conv_qkv + key_dim + hk * 128 + base32);
        float v_j = __ldg(conv_qkv + 2 * key_dim + hv * 128 + j);

        const float* ba_b = beta_alpha_batch + static_cast<size_t>(b) * (2 * num_v_heads);
        float beta  = __ldg(&ba_b[hv]);
        float decay = __ldg(&ba_b[num_v_heads + hv]);

        __half2 kh[16];
        __half2 sk2 = __float2half2_rn(0.0f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float4 kv = __ldg(&k4[k]);
            kh[k * 2 + 0] = __floats2half2_rn(kv.x, kv.y);
            kh[k * 2 + 1] = __floats2half2_rn(kv.z, kv.w);
            sk2 = __hfma2(s_reg[k * 2 + 0], kh[k * 2 + 0], sk2);
            sk2 = __hfma2(s_reg[k * 2 + 1], kh[k * 2 + 1], sk2);
        }
        float2 skf = __half22float2(sk2);
        float sk_part = skf.x + skf.y;
        sk_part += __shfl_xor_sync(0xffffffffu, sk_part, 1);
        sk_part += __shfl_xor_sync(0xffffffffu, sk_part, 2);
        float d_j = (v_j - sk_part * decay) * beta;

        __half2 h_decay = __float2half2_rn(decay);
        __half2 h_dj    = __float2half2_rn(d_j);
        __half2 out2    = __float2half2_rn(0.0f);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float4 qv = __ldg(&q4[k]);
            __half2 qh0 = __floats2half2_rn(qv.x, qv.y);
            __half2 qh1 = __floats2half2_rn(qv.z, qv.w);
            s_reg[k * 2 + 0] = __hfma2(kh[k * 2 + 0], h_dj, __hmul2(s_reg[k * 2 + 0], h_decay));
            s_reg[k * 2 + 1] = __hfma2(kh[k * 2 + 1], h_dj, __hmul2(s_reg[k * 2 + 1], h_decay));
            out2 = __hfma2(s_reg[k * 2 + 0], qh0, out2);
            out2 = __hfma2(s_reg[k * 2 + 1], qh1, out2);
        }
        float2 of = __half22float2(out2);
        float out_part = of.x + of.y;
        out_part += __shfl_xor_sync(0xffffffffu, out_part, 1);
        out_part += __shfl_xor_sync(0xffffffffu, out_part, 2);

        if (q_id == 0) {
            out_perm_batch[static_cast<size_t>(b) * out_stride + hv_out * 128 + j] = out_part;
        }
    }

    // チャンク末尾で状態 S を FP16 のまま HBM2 へ 1 回だけ書き戻し!
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint4 out_raw_v;
        out_raw_v.x = *reinterpret_cast<const uint32_t*>(&s_reg[k * 4 + 0]);
        out_raw_v.y = *reinterpret_cast<const uint32_t*>(&s_reg[k * 4 + 1]);
        out_raw_v.z = *reinterpret_cast<const uint32_t*>(&s_reg[k * 4 + 2]);
        out_raw_v.w = *reinterpret_cast<const uint32_t*>(&s_reg[k * 4 + 3]);
        S_row16[base_i8 + k] = out_raw_v;
    }
}

// 3c. GDN 事後並列 RMSNorm + SiLU(z) (完全インプレース! Grid = (num_v_heads, B), Block = 128)
__global__ void prefill_gdn_post_norm_kernel(
    float* __restrict__ out_perm_batch,    // [B, num_v_heads * 128] (Permute 済み!)
    const float* __restrict__ qkv_z_batch, // [B, qkv_z_stride] (後半 z_gate)
    const float* __restrict__ ssm_norm_w,  // [128]
    int conv_dim,
    int qkv_z_stride,
    int num_k_heads,
    int num_v_heads,
    float eps
) {
    __shared__ float warp_sums[4];
    int hv = blockIdx.x;
    int b  = blockIdx.y;
    int j  = threadIdx.x; // 0..127

    int rep = num_v_heads / num_k_heads;
    int hv_out = (hv % num_k_heads) * rep + (hv / num_k_heads);

    float* row = out_perm_batch + static_cast<size_t>(b) * (num_v_heads * 128) + hv_out * 128;
    float out_j = row[j];
    float sq = pf_warp_reduce_sum(out_j * out_j);
    if ((j & 31) == 0) warp_sums[j >> 5] = sq;
    __syncthreads();
    float tot = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    float inv_rms = rsqrtf(tot / 128.0f + eps);
    float zv = qkv_z_batch[static_cast<size_t>(b) * qkv_z_stride + conv_dim + hv * 128 + j];
    float z_silu = zv / (1.0f + __expf(-zv));
    row[j] = out_j * inv_rms * ssm_norm_w[j] * z_silu;
}

// ---------------------------------------------------------------------------
// 4. バッチ化 Full Attention QKV Prep + Causal FlashAttention (Head-Major Q4_0 + LOP3 Magic-FP16!)
// ---------------------------------------------------------------------------
__global__ void prefill_full_attn_qkv_prep_batch_kernel(
    const float* __restrict__ qkv_full_batch, // [B, 2*n_head*hd + 2*n_head_kv*hd]
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out_batch,          // [B, n_head * hd]
    float* __restrict__ gate_out_batch,       // [B, n_head * hd]
    uint32_t* __restrict__ k_cache,           // [n_head_kv, max_ctx, 32] Q4_0
    uint32_t* __restrict__ v_cache,           // [n_head_kv, max_ctx, 32] Q4_0
    uint16_t* __restrict__ k_scales,          // [n_head_kv, max_ctx, 8] FP16
    uint16_t* __restrict__ v_scales,          // [n_head_kv, max_ctx, 8] FP16
    int n_head,
    int n_head_kv,
    int head_dim,
    int n_rot,
    int max_ctx,
    int start_pos,
    float freq_base,
    float eps
) {
    __shared__ float s_buf[256];
    __shared__ float warp_sums[8];
    __shared__ uint8_t s_uk[256];
    __shared__ uint8_t s_uv[256];

    int bid = blockIdx.x;
    int b   = blockIdx.y;
    int i   = threadIdx.x; // 0..255
    int pos = start_pos + b;

    int qg_len = n_head * head_dim * 2;
    int kv_len = n_head_kv * head_dim;
    int stride = qg_len + 2 * kv_len;
    const float* row = qkv_full_batch + static_cast<size_t>(b) * stride;

    bool is_q = (bid < n_head);
    int h = is_q ? bid : (bid - n_head);
    float val;
    if (is_q) {
        const float* src = row + h * (2 * head_dim);
        val = src[i];
        gate_out_batch[static_cast<size_t>(b) * (n_head * head_dim) + h * head_dim + i] = src[head_dim + i];
    } else {
        val = row[qg_len + h * head_dim + i];
    }

    float sq = pf_warp_reduce_sum(val * val);
    if ((i & 31) == 0) warp_sums[i >> 5] = sq;
    __syncthreads();
    if (i < 32) {
        float s = (i < 8) ? warp_sums[i] : 0.0f;
        s = pf_warp_reduce_sum(s);
        if (i == 0) warp_sums[0] = rsqrtf(s / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();
    float inv_rms = warp_sums[0];
    const float* norm_w = is_q ? q_norm_w : k_norm_w;
    s_buf[i] = val * inv_rms * norm_w[i];
    __syncthreads();

    int half_rot = n_rot >> 1;
    float out_v = s_buf[i];
    if (i < half_rot) {
        float freq = powf(freq_base, -static_cast<float>(2 * i) / static_cast<float>(n_rot));
        float sn, c;
        __sincosf(static_cast<float>(pos) * freq, &sn, &c);
        out_v = s_buf[i] * c - s_buf[i + half_rot] * sn;
    } else if (i < n_rot) {
        int j = i - half_rot;
        float freq = powf(freq_base, -static_cast<float>(2 * j) / static_cast<float>(n_rot));
        float sn, c;
        __sincosf(static_cast<float>(pos) * freq, &sn, &c);
        out_v = s_buf[j] * sn + s_buf[i] * c;
    }

    if (is_q) {
        q_out_batch[static_cast<size_t>(b) * (n_head * head_dim) + h * head_dim + i] = out_v;
    } else {
        float v_val = row[qg_len + kv_len + h * head_dim + i];
        float mk = pf_warp_reduce_max(fabsf(out_v));
        float mv = pf_warp_reduce_max(fabsf(v_val));
        mk = __shfl_sync(0xffffffffu, mk, 0);
        mv = __shfl_sync(0xffffffffu, mv, 0);

        float sk = (mk > 0.0f) ? (mk / 7.0f) : 0.0f;
        float sv = (mv > 0.0f) ? (mv / 7.0f) : 0.0f;
        float inv_sk = (sk > 0.0f) ? (7.0f / mk) : 0.0f;
        float inv_sv = (sv > 0.0f) ? (7.0f / mv) : 0.0f;

        int qk = max(-7, min(7, __float2int_rn(out_v * inv_sk)));
        int qv = max(-7, min(7, __float2int_rn(v_val * inv_sv)));
        s_uk[i] = static_cast<uint8_t>(qk + 8);
        s_uv[i] = static_cast<uint8_t>(qv + 8);

        size_t head_tok = static_cast<size_t>(h) * max_ctx + pos;
        if ((i & 31) == 0) {
            int grp = i >> 5;
            __half hsk = __float2half(sk);
            __half hsv = __float2half(sv);
            k_scales[head_tok * 8 + grp] = *reinterpret_cast<const uint16_t*>(&hsk);
            v_scales[head_tok * 8 + grp] = *reinterpret_cast<const uint16_t*>(&hsv);
        }
        __syncthreads();

        if (i < 32) {
            int bi = i * 8;
            uint32_t pk = (static_cast<uint32_t>(s_uk[bi+0]) <<  0) | (static_cast<uint32_t>(s_uk[bi+2]) <<  4)
                        | (static_cast<uint32_t>(s_uk[bi+4]) <<  8) | (static_cast<uint32_t>(s_uk[bi+6]) << 12)
                        | (static_cast<uint32_t>(s_uk[bi+1]) << 16) | (static_cast<uint32_t>(s_uk[bi+3]) << 20)
                        | (static_cast<uint32_t>(s_uk[bi+5]) << 24) | (static_cast<uint32_t>(s_uk[bi+7]) << 28);
            uint32_t pv = (static_cast<uint32_t>(s_uv[bi+0]) <<  0) | (static_cast<uint32_t>(s_uv[bi+2]) <<  4)
                        | (static_cast<uint32_t>(s_uv[bi+4]) <<  8) | (static_cast<uint32_t>(s_uv[bi+6]) << 12)
                        | (static_cast<uint32_t>(s_uv[bi+1]) << 16) | (static_cast<uint32_t>(s_uv[bi+3]) << 20)
                        | (static_cast<uint32_t>(s_uv[bi+5]) << 24) | (static_cast<uint32_t>(s_uv[bi+7]) << 28);
            k_cache[head_tok * 32 + i] = pk;
            v_cache[head_tok * 32 + i] = pv;
        }
    }
}

// Causal Prefill FlashAttention: Grid = (n_head_kv=4, B), Block = 192 (6 Warps = 6 Q heads 共有!)
// Decode 最速版と同一の 6-Token Simultaneous Cooperative SMEM Dequant + 2-tok half2 Reduce + 1-Shot 並列 expf + FP16 hacc!
__global__ __launch_bounds__(192, 8)
void prefill_full_attn_causal_kernel(
    const float* __restrict__ q_batch,     // [B, n_head * 256]
    const float* __restrict__ gate_batch,  // [B, n_head * 256]
    const uint32_t* __restrict__ k_cache,  // [n_head_kv, max_ctx, 32] Q4_0
    const uint32_t* __restrict__ v_cache,  // [n_head_kv, max_ctx, 32] Q4_0
    const uint16_t* __restrict__ k_scales, // [n_head_kv, max_ctx, 8]
    const uint16_t* __restrict__ v_scales, // [n_head_kv, max_ctx, 8]
    float* __restrict__ out_batch,         // [B, n_head * 256]
    int n_head,
    int n_head_kv,
    int max_ctx,
    int start_pos
) {
    __shared__ uint4 s_k[6][32];
    __shared__ uint4 s_v[6][32];

    int kv_h = blockIdx.x;
    int b    = blockIdx.y;
    int tid  = threadIdx.x; // 0..191
    int w    = tid >> 5;    // 0..5
    int lane = tid & 31;
    int grp  = lane >> 2;

    int gqa_rep = n_head / n_head_kv;
    int h = kv_h * gqa_rep + w;
    int seq_len = start_pos + b + 1;

    const float q_scale = 1.0f / 16.0f;
    const float4* q4 = reinterpret_cast<const float4*>(q_batch + (static_cast<size_t>(b) * n_head + h) * 256);
    float4 q0_f = q4[lane * 2 + 0];
    float4 q1_f = q4[lane * 2 + 1];
    __half2 qh0 = __floats2half2_rn(q0_f.x * q_scale, q0_f.y * q_scale);
    __half2 qh1 = __floats2half2_rn(q0_f.z * q_scale, q0_f.w * q_scale);
    __half2 qh2 = __floats2half2_rn(q1_f.x * q_scale, q1_f.y * q_scale);
    __half2 qh3 = __floats2half2_rn(q1_f.z * q_scale, q1_f.w * q_scale);
    const __half2 h_bias = __float2half2_rn(-1032.0f);

    float m_w = -1e30f;
    float l_w = 0.0f;
    __half2 hacc0 = __float2half2_rn(0.0f);
    __half2 hacc1 = __float2half2_rn(0.0f);
    __half2 hacc2 = __float2half2_rn(0.0f);
    __half2 hacc3 = __float2half2_rn(0.0f);

    size_t head_base = static_cast<size_t>(kv_h) * max_ctx;
    const uint32_t* k_head = k_cache + head_base * 32;
    const uint32_t* v_head = v_cache + head_base * 32;
    const uint16_t* ks_head = k_scales + head_base * 8;
    const uint16_t* vs_head = v_scales + head_base * 8;

    auto unpack_scaled_u4 = [&](uint32_t pk, uint16_t sc_bits) __attribute__((always_inline)) -> uint4 {
        __half2 h_sc = __half2half2(*reinterpret_cast<const __half*>(&sc_bits));
        uint32_t b0 = ((pk >>  0) & 0x000F000Fu) | 0x64006400u;
        uint32_t b1 = ((pk >>  4) & 0x000F000Fu) | 0x64006400u;
        uint32_t b2 = ((pk >>  8) & 0x000F000Fu) | 0x64006400u;
        uint32_t b3 = ((pk >> 12) & 0x000F000Fu) | 0x64006400u;
        __half2 h0 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&b0), h_bias), h_sc);
        __half2 h1 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&b1), h_bias), h_sc);
        __half2 h2 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&b2), h_bias), h_sc);
        __half2 h3 = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&b3), h_bias), h_sc);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h0);
        out.y = *reinterpret_cast<const uint32_t*>(&h1);
        out.z = *reinterpret_cast<const uint32_t*>(&h2);
        out.w = *reinterpret_cast<const uint32_t*>(&h3);
        return out;
    };

    auto dot_pair = [&](int dt0, int dt1) __attribute__((always_inline)) -> float2 {
        uint4 kv0 = s_k[dt0][lane];
        uint4 kv1 = s_k[dt1][lane];
        __half2 d0 = __hmul2(qh0, *reinterpret_cast<const __half2*>(&kv0.x));
        d0 = __hfma2(qh1, *reinterpret_cast<const __half2*>(&kv0.y), d0);
        d0 = __hfma2(qh2, *reinterpret_cast<const __half2*>(&kv0.z), d0);
        d0 = __hfma2(qh3, *reinterpret_cast<const __half2*>(&kv0.w), d0);
        __half2 d1 = __hmul2(qh0, *reinterpret_cast<const __half2*>(&kv1.x));
        d1 = __hfma2(qh1, *reinterpret_cast<const __half2*>(&kv1.y), d1);
        d1 = __hfma2(qh2, *reinterpret_cast<const __half2*>(&kv1.z), d1);
        d1 = __hfma2(qh3, *reinterpret_cast<const __half2*>(&kv1.w), d1);
        __half2 pair = __halves2half2(
            __hadd(__low2half(d0), __high2half(d0)),
            __hadd(__low2half(d1), __high2half(d1))
        );
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t raw = *reinterpret_cast<const uint32_t*>(&pair);
            uint32_t other = __shfl_xor_sync(0xffffffffu, raw, off);
            pair = __hadd2(pair, *reinterpret_cast<const __half2*>(&other));
        }
        return __half22float2(pair);
    };

    int t_base = 0;
    for (; t_base + 6 <= seq_len; t_base += 6) {
        int t_load = t_base + w;
        uint32_t pk  = __ldg(&k_head[static_cast<size_t>(t_load) * 32 + lane]);
        uint16_t ksb = __ldg(&ks_head[static_cast<size_t>(t_load) * 8 + grp]);
        uint32_t pv  = __ldg(&v_head[static_cast<size_t>(t_load) * 32 + lane]);
        uint16_t vsb = __ldg(&vs_head[static_cast<size_t>(t_load) * 8 + grp]);
        s_k[w][lane] = unpack_scaled_u4(pk, ksb);
        s_v[w][lane] = unpack_scaled_u4(pv, vsb);
        __syncthreads();

        float2 s01 = dot_pair(0, 1);
        float2 s23 = dot_pair(2, 3);
        float2 s45 = dot_pair(4, 5);

        float m_blk = fmaxf(fmaxf(fmaxf(s01.x, s01.y), fmaxf(s23.x, s23.y)), fmaxf(s45.x, s45.y));
        float m_new = fmaxf(m_w, m_blk);

        float my_arg = 0.0f;
        if      (lane == 0) my_arg = s01.x - m_new;
        else if (lane == 1) my_arg = s01.y - m_new;
        else if (lane == 2) my_arg = s23.x - m_new;
        else if (lane == 3) my_arg = s23.y - m_new;
        else if (lane == 4) my_arg = s45.x - m_new;
        else if (lane == 5) my_arg = s45.y - m_new;
        else if (lane == 6) my_arg = m_w   - m_new;
        float my_exp = (lane <= 6) ? __expf(my_arg) : 0.0f;

        float w0 = __shfl_sync(0xffffffffu, my_exp, 0);
        float w1 = __shfl_sync(0xffffffffu, my_exp, 1);
        float w2 = __shfl_sync(0xffffffffu, my_exp, 2);
        float w3 = __shfl_sync(0xffffffffu, my_exp, 3);
        float w4 = __shfl_sync(0xffffffffu, my_exp, 4);
        float w5 = __shfl_sync(0xffffffffu, my_exp, 5);
        float alpha = (l_w > 0.0f) ? __shfl_sync(0xffffffffu, my_exp, 6) : 0.0f;

        __half2 h_alpha = __float2half2_rn(alpha);
        hacc0 = __hmul2(hacc0, h_alpha);
        hacc1 = __hmul2(hacc1, h_alpha);
        hacc2 = __hmul2(hacc2, h_alpha);
        hacc3 = __hmul2(hacc3, h_alpha);
        l_w = l_w * alpha + (w0 + w1 + w2 + w3 + w4 + w5);
        m_w = m_new;

        auto acc_v = [&](float w_val, int dt) __attribute__((always_inline)) {
            __half2 hw = __float2half2_rn(w_val);
            uint4 vv = s_v[dt][lane];
            hacc0 = __hfma2(hw, *reinterpret_cast<const __half2*>(&vv.x), hacc0);
            hacc1 = __hfma2(hw, *reinterpret_cast<const __half2*>(&vv.y), hacc1);
            hacc2 = __hfma2(hw, *reinterpret_cast<const __half2*>(&vv.z), hacc2);
            hacc3 = __hfma2(hw, *reinterpret_cast<const __half2*>(&vv.w), hacc3);
        };
        acc_v(w0, 0); acc_v(w1, 1); acc_v(w2, 2); acc_v(w3, 3); acc_v(w4, 4); acc_v(w5, 5);

        if (t_base + 6 < seq_len) __syncthreads();
    }

    if (t_base < seq_len) {
        int n_tok = seq_len - t_base;
        if (t_base + w < seq_len) {
            int t_load = t_base + w;
            uint32_t pk  = __ldg(&k_head[static_cast<size_t>(t_load) * 32 + lane]);
            uint16_t ksb = __ldg(&ks_head[static_cast<size_t>(t_load) * 8 + grp]);
            uint32_t pv  = __ldg(&v_head[static_cast<size_t>(t_load) * 32 + lane]);
            uint16_t vsb = __ldg(&vs_head[static_cast<size_t>(t_load) * 8 + grp]);
            s_k[w][lane] = unpack_scaled_u4(pk, ksb);
            s_v[w][lane] = unpack_scaled_u4(pv, vsb);
        }
        __syncthreads();

        float scores[6];
        float m_blk = -1e30f;
        for (int dt = 0; dt < n_tok; ++dt) {
            uint4 kv = s_k[dt][lane];
            __half2 d = __hmul2(qh0, *reinterpret_cast<const __half2*>(&kv.x));
            d = __hfma2(qh1, *reinterpret_cast<const __half2*>(&kv.y), d);
            d = __hfma2(qh2, *reinterpret_cast<const __half2*>(&kv.z), d);
            d = __hfma2(qh3, *reinterpret_cast<const __half2*>(&kv.w), d);
            float2 df = __half22float2(d);
            float sc = pf_warp_reduce_sum(df.x + df.y);
            sc = __shfl_sync(0xffffffffu, sc, 0);
            scores[dt] = sc;
            m_blk = fmaxf(m_blk, sc);
        }
        float m_new = fmaxf(m_w, m_blk);
        float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
        __half2 h_alpha = __float2half2_rn(alpha);
        hacc0 = __hmul2(hacc0, h_alpha);
        hacc1 = __hmul2(hacc1, h_alpha);
        hacc2 = __hmul2(hacc2, h_alpha);
        hacc3 = __hmul2(hacc3, h_alpha);
        l_w *= alpha;
        m_w = m_new;

        for (int dt = 0; dt < n_tok; ++dt) {
            float w_exp = __expf(scores[dt] - m_new);
            l_w += w_exp;
            __half2 hw = __float2half2_rn(w_exp);
            uint4 vv = s_v[dt][lane];
            hacc0 = __hfma2(hw, *reinterpret_cast<const __half2*>(&vv.x), hacc0);
            hacc1 = __hfma2(hw, *reinterpret_cast<const __half2*>(&vv.y), hacc1);
            hacc2 = __hfma2(hw, *reinterpret_cast<const __half2*>(&vv.z), hacc2);
            hacc3 = __hfma2(hw, *reinterpret_cast<const __half2*>(&vv.w), hacc3);
        }
    }

    float inv_l = 1.0f / l_w;
    float2 f0 = __half22float2(hacc0);
    float2 f1 = __half22float2(hacc1);
    float2 f2 = __half22float2(hacc2);
    float2 f3 = __half22float2(hacc3);
    const float4* g4 = reinterpret_cast<const float4*>(gate_batch + (static_cast<size_t>(b) * n_head + h) * 256);
    float4 g0 = g4[lane * 2 + 0];
    float4 g1 = g4[lane * 2 + 1];
    float4* o4 = reinterpret_cast<float4*>(out_batch + (static_cast<size_t>(b) * n_head + h) * 256);
    o4[lane * 2 + 0] = make_float4(
        (f0.x * inv_l) / (1.0f + __expf(-g0.x)),
        (f0.y * inv_l) / (1.0f + __expf(-g0.y)),
        (f1.x * inv_l) / (1.0f + __expf(-g0.z)),
        (f1.y * inv_l) / (1.0f + __expf(-g0.w))
    );
    o4[lane * 2 + 1] = make_float4(
        (f2.x * inv_l) / (1.0f + __expf(-g1.x)),
        (f2.y * inv_l) / (1.0f + __expf(-g1.y)),
        (f3.x * inv_l) / (1.0f + __expf(-g1.z)),
        (f3.y * inv_l) / (1.0f + __expf(-g1.w))
    );
}

// ---------------------------------------------------------------------------
// extern "C" FFI エクスポート
// ---------------------------------------------------------------------------
extern "C" {

// 2 ストリーム・ダブルバッファ用: 指定スロット (0 or 1) へ g_dequant_stream で非同期展開!
int prefill_tmac_prefetch_tile(
    const uint32_t* d_w_b0_15,
    const uint32_t* d_w_b16_23,
    const uint32_t* d_w_b24_25_sc,
    uint16_t* d_w_f16_slot,
    int row_start,
    int m_tile,
    int M,
    int K,
    int slot
) {
    if (ensure_prefill_cublas() != CUBLAS_STATUS_SUCCESS) return -1;
    int s = slot & 1;
    // 前回このスロットを使った Hgemm の完了を待ってから上書き展開!
    cudaStreamWaitEvent(g_dequant_stream, g_gemm_done[s], 0);
    int m_pad = ((M + 7) / 8) * 8;
    int num_groups = K / 128;
    dim3 grid((m_tile + 255) / 256, num_groups);
    tmac_dequant_to_f16_kernel<<<grid, 256, 0, g_dequant_stream>>>(
        reinterpret_cast<const uint4*>(d_w_b0_15),
        reinterpret_cast<const uint2*>(d_w_b16_23),
        d_w_b24_25_sc,
        reinterpret_cast<__half*>(d_w_f16_slot),
        row_start,
        m_tile,
        m_pad
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    cudaEventRecord(g_dequant_done[s], g_dequant_stream);
    return 0;
}

// 2 ストリーム・ダブルバッファ用: prefetch 済みスロットを待って P100 最速 cublasGemmEx を実行!
int prefill_tmac_gemm_prefetched(
    const uint16_t* d_w_f16_slot,
    const uint16_t* d_x_f16,
    uint16_t* d_y_f16_tmp,
    float* d_y_f32_opt, // nullptr なら FP16 出力のまま (f16_to_f32 省略!)
    int B,
    int row_start,
    int m_tile,
    int M,
    int K,
    int slot,
    int convert_f32_now
) {
    if (ensure_prefill_cublas() != CUBLAS_STATUS_SUCCESS) return -1;
    int s = slot & 1;
    cudaStreamWaitEvent(g_swar_stream, g_dequant_done[s], 0);
    const __half alpha = __float2half(1.0f);
    const __half beta  = __float2half(0.0f);
    cublasGemmAlgo_t algo = select_p100_hgemm_algo(m_tile, B, K);
    cublasStatus_t st = cublasGemmEx(
        g_prefill_cublas,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        m_tile, B, K,
        &alpha,
        d_w_f16_slot, CUDA_R_16F, m_tile,
        d_x_f16,      CUDA_R_16F, K,
        &beta,
        reinterpret_cast<__half*>(d_y_f16_tmp) + row_start, CUDA_R_16F, M,
        CUBLAS_COMPUTE_16F,
        algo
    );
    if (st != CUBLAS_STATUS_SUCCESS) return -2;
    cudaEventRecord(g_gemm_done[s], g_swar_stream);
    if (convert_f32_now && d_y_f32_opt != nullptr) {
        size_t total = static_cast<size_t>(B) * M;
        size_t n8 = (total + 7) / 8;
        prefill_f16_to_f32_kernel<<<(n8 + 255) / 256, 256, 0, g_swar_stream>>>(
            reinterpret_cast<const __half*>(d_y_f16_tmp), d_y_f32_opt, total
        );
        return static_cast<int>(cudaGetLastError());
    }
    return 0;
}

int prefill_add_rms_norm_batch_f16res(
    float* d_x, const uint16_t* d_res_f16, const float* d_w, float* d_out, int B, int n, float eps
) {
    prefill_add_rms_norm_batch_f16res_kernel<<<B, 1024, 0, g_swar_stream>>>(
        d_x, reinterpret_cast<const __half*>(d_res_f16), d_w, d_out, n, eps
    );
    return static_cast<int>(cudaGetLastError());
}

int prefill_swiglu_hadamard_to_f16_from_f16(
    const uint16_t* d_gate_up_f16, const float* d_signs, uint16_t* d_out_f16, int B, int n_ff
) {
    dim3 grid(n_ff / 1024, B);
    prefill_swiglu_hadamard_to_f16_from_f16_kernel<<<grid, 512, 0, g_swar_stream>>>(
        reinterpret_cast<const __half*>(d_gate_up_f16), d_signs, reinterpret_cast<__half*>(d_out_f16), n_ff
    );
    return static_cast<int>(cudaGetLastError());
}

// T-MAC 5-trit 重み -> 一時 FP16 展開 (最大 tile_m 行ずつ) + cuBLAS Hgemm (18.7 TFLOPS!) -> Y_f32[B, M]
int prefill_tmac_gemm_f32(
    const uint32_t* d_w_b0_15,
    const uint32_t* d_w_b16_23,
    const uint32_t* d_w_b24_25_sc,
    const uint16_t* d_x_f16,     // [B, K] Row-Major FP16
    uint16_t* d_w_f16_tmp,       // 一時展開バッファ (少なくとも max_tile_m * K 個の half)
    uint16_t* d_y_f16_tmp,       // [B, M] Row-Major FP16
    float* d_y_f32,              // [B, M] Row-Major FP32
    int B,
    int M,
    int K,
    int max_tile_m
) {
    if (ensure_prefill_cublas() != CUBLAS_STATUS_SUCCESS) return -1;
    int m_pad = ((M + 7) / 8) * 8;
    int num_groups = K / 128;

    const __half alpha = __float2half(1.0f);
    const __half beta  = __float2half(0.0f);

    for (int row_start = 0; row_start < M; row_start += max_tile_m) {
        int m_tile = M - row_start;
        if (m_tile > max_tile_m) m_tile = max_tile_m;

        dim3 grid((m_tile + 255) / 256, num_groups);
        tmac_dequant_to_f16_kernel<<<grid, 256, 0, g_swar_stream>>>(
            reinterpret_cast<const uint4*>(d_w_b0_15),
            reinterpret_cast<const uint2*>(d_w_b16_23),
            d_w_b24_25_sc,
            reinterpret_cast<__half*>(d_w_f16_tmp),
            row_start,
            m_tile,
            m_pad
        );
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);

        // W_f16_tmp は Column-Major [m_tile, K] (ld=m_tile), X_f16 は Column-Major [K, B] (ld=K)
        // Y_f16_tmp + row_start は Column-Major [M, B] (ld=M) の [row_start..row_start+m_tile, 0..B]
        cublasStatus_t st = cublasHgemm(
            g_prefill_cublas,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            m_tile, B, K,
            &alpha,
            reinterpret_cast<const __half*>(d_w_f16_tmp), m_tile,
            reinterpret_cast<const __half*>(d_x_f16), K,
            &beta,
            reinterpret_cast<__half*>(d_y_f16_tmp) + row_start, M
        );
        if (st != CUBLAS_STATUS_SUCCESS) return -2;
    }

    size_t total = static_cast<size_t>(B) * M;
    size_t n8 = (total + 7) / 8;
    prefill_f16_to_f32_kernel<<<(n8 + 255) / 256, 256, 0, g_swar_stream>>>(
        reinterpret_cast<const __half*>(d_y_f16_tmp), d_y_f32, total
    );
    return static_cast<int>(cudaGetLastError());
}

// FP16 重み (ssm_beta_alpha [M, K] Row-Major) の cuBLAS Hgemm バッチ実行 -> Y_f32[B, M]
int prefill_f16_gemm_f32(
    const uint16_t* d_w_f16_rm,  // [M, K] Row-Major (= Column-Major [K, M], ld=K)
    const uint16_t* d_x_f16,     // [B, K] Row-Major (= Column-Major [K, B], ld=K)
    uint16_t* d_y_f16_tmp,       // [B, M]
    float* d_y_f32,              // [B, M]
    int B,
    int M,
    int K
) {
    if (ensure_prefill_cublas() != CUBLAS_STATUS_SUCCESS) return -1;
    const __half alpha = __float2half(1.0f);
    const __half beta  = __float2half(0.0f);
    cublasStatus_t st = cublasHgemm(
        g_prefill_cublas,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        M, B, K,
        &alpha,
        reinterpret_cast<const __half*>(d_w_f16_rm), K,
        reinterpret_cast<const __half*>(d_x_f16), K,
        &beta,
        reinterpret_cast<__half*>(d_y_f16_tmp), M
    );
    if (st != CUBLAS_STATUS_SUCCESS) return -2;
    size_t total = static_cast<size_t>(B) * M;
    size_t n8 = (total + 7) / 8;
    prefill_f16_to_f32_kernel<<<(n8 + 255) / 256, 256, 0, g_swar_stream>>>(
        reinterpret_cast<const __half*>(d_y_f16_tmp), d_y_f32, total
    );
    return static_cast<int>(cudaGetLastError());
}

int prefill_pq2_0_embd_batch(
    const uint8_t* d_embd_raw, const int* d_token_ids, const float* d_signs,
    float* d_x_out, int B, int n_embd, int apply_inv_hadamard
) {
    dim3 grid(n_embd / 1024, B);
    prefill_pq2_0_embd_batch_kernel<<<grid, 512, 0, g_swar_stream>>>(
        d_embd_raw, d_token_ids, d_signs, d_x_out, n_embd, apply_inv_hadamard
    );
    return static_cast<int>(cudaGetLastError());
}

int prefill_rms_norm_batch(const float* d_x, const float* d_w, float* d_out, int B, int n, float eps) {
    prefill_rms_norm_batch_kernel<<<B, 1024, 0, g_swar_stream>>>(d_x, d_w, d_out, n, eps);
    return static_cast<int>(cudaGetLastError());
}

int prefill_add_rms_norm_batch(float* d_x, const float* d_res, const float* d_w, float* d_out, int B, int n, float eps) {
    prefill_add_rms_norm_batch_kernel<<<B, 1024, 0, g_swar_stream>>>(d_x, d_res, d_w, d_out, n, eps);
    return static_cast<int>(cudaGetLastError());
}

int prefill_hadamard_to_f16_batch(const float* d_in, const float* d_signs, uint16_t* d_out_f16, int B, int n) {
    dim3 grid(n / 1024, B);
    prefill_hadamard_to_f16_batch_kernel<<<grid, 512, 0, g_swar_stream>>>(
        d_in, d_signs, reinterpret_cast<__half*>(d_out_f16), n
    );
    return static_cast<int>(cudaGetLastError());
}

int prefill_f32_to_f16_batch(const float* d_in, uint16_t* d_out_f16, int B, int n) {
    size_t total = static_cast<size_t>(B) * n;
    size_t n8 = (total + 7) / 8;
    prefill_f32_to_f16_kernel<<<(n8 + 255) / 256, 256, 0, g_swar_stream>>>(
        d_in, reinterpret_cast<__half*>(d_out_f16), total
    );
    return static_cast<int>(cudaGetLastError());
}

int prefill_swiglu_hadamard_to_f16_batch(
    const float* d_gate_up, const float* d_signs, uint16_t* d_out_f16, int B, int n_ff
) {
    dim3 grid(n_ff / 1024, B);
    prefill_swiglu_hadamard_to_f16_batch_kernel<<<grid, 512, 0, g_swar_stream>>>(
        d_gate_up, d_signs, reinterpret_cast<__half*>(d_out_f16), n_ff
    );
    return static_cast<int>(cudaGetLastError());
}

int prefill_gdn_conv1d_silu_batch(
    float* d_conv_state, const float* d_qkv_z_batch, const float* d_conv_weight,
    float* d_conv_out_batch, int B, int conv_dim, int qkv_z_stride
) {
    prefill_gdn_conv1d_silu_batch_kernel<<<(conv_dim + 255) / 256, 256, 0, g_swar_stream>>>(
        d_conv_state, d_qkv_z_batch, d_conv_weight, d_conv_out_batch, B, conv_dim, qkv_z_stride
    );
    return static_cast<int>(cudaGetLastError());
}

int prefill_gdn_chunk(
    const float* d_conv_out_batch, const float* d_qkv_z_batch, const float* d_beta_alpha_batch,
    const float* d_dt_bias, const float* d_ssm_a, const float* d_ssm_norm_w,
    uint16_t* d_ssm_state_f16, float* d_out_perm_batch,
    int B, int conv_dim, int qkv_z_stride, int num_k_heads, int num_v_heads, float eps
) {
    // 1. B トークン並列で q/k L2 正規化 & beta/decay 事前計算 (インプレース)
    dim3 prep_grid(num_k_heads * 2 + 1, B);
    prefill_gdn_prep_qk_ba_kernel<<<prep_grid, 128, 0, g_swar_stream>>>(
        const_cast<float*>(d_conv_out_batch),
        const_cast<float*>(d_beta_alpha_batch),
        d_dt_bias, d_ssm_a, conv_dim, num_k_heads, num_v_heads, eps
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    // 2. 同期ゼロ・SFU ゼロで状態 S を B トークン連続更新 (Permute 済み位置へ生出力)
    prefill_gdn_chunk_kernel<<<num_v_heads, 512, 0, g_swar_stream>>>(
        d_conv_out_batch, d_beta_alpha_batch,
        d_ssm_state_f16, d_out_perm_batch,
        B, conv_dim, num_k_heads, num_v_heads
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    // 3. B トークン並列でインプレース RMSNorm + SiLU(z)
    dim3 post_grid(num_v_heads, B);
    prefill_gdn_post_norm_kernel<<<post_grid, 128, 0, g_swar_stream>>>(
        d_out_perm_batch, d_qkv_z_batch, d_ssm_norm_w,
        conv_dim, qkv_z_stride, num_k_heads, num_v_heads, eps
    );
    return static_cast<int>(cudaGetLastError());
}

// Prefill バッチ完了後に Q4_0 k_cache から影響ページ [p_start..p_end] の Quest k_page_min/max を一括集計!
// Grid = (n_head_kv, num_pages_touched), Block = 256 (1スレッド = 1次元 i=0..255)
__global__ void prefill_full_attn_update_pages_kernel(
    const uint32_t* __restrict__ k_cache,  // [n_head_kv, max_ctx, 32]
    const uint16_t* __restrict__ k_scales, // [n_head_kv, max_ctx, 8]
    uint16_t* __restrict__ k_page_min,     // [n_head_kv, max_pages, 256]
    uint16_t* __restrict__ k_page_max,     // [n_head_kv, max_pages, 256]
    int max_ctx,
    int max_pages,
    int p_start,
    int valid_end
) {
    int h = blockIdx.x;
    int page = p_start + blockIdx.y;
    int i = threadIdx.x; // 0..255
    int t0 = page * 128;
    int t1 = t0 + 128;
    if (t1 > valid_end) t1 = valid_end;
    if (t0 >= t1) return;

    int word_idx = i >> 3;          // 0..31
    int sub = i & 7;                // 0..7
    int shift = ((sub & 1) ? 16 : 0) + (sub >> 1) * 4;
    int grp = i >> 5;               // 0..7

    size_t head_base = static_cast<size_t>(h) * max_ctx;
    const uint32_t* k_head = k_cache + head_base * 32;
    const uint16_t* ks_head = k_scales + head_base * 8;

    float mn = 1e30f;
    float mx = -1e30f;
    for (int t = t0; t < t1; ++t) {
        uint32_t pk = __ldg(&k_head[static_cast<size_t>(t) * 32 + word_idx]);
        uint16_t ksb = __ldg(&ks_head[static_cast<size_t>(t) * 8 + grp]);
        float sk = __half2float(*reinterpret_cast<const __half*>(&ksb));
        int u = static_cast<int>((pk >> shift) & 0xFu) - 8;
        float val = static_cast<float>(u) * sk;
        mn = fminf(mn, val);
        mx = fmaxf(mx, val);
    }
    size_t poff = (static_cast<size_t>(h) * max_pages + page) * 256 + i;
    __half hmn = __float2half(mn);
    __half hmx = __float2half(mx);
    k_page_min[poff] = *reinterpret_cast<const uint16_t*>(&hmn);
    k_page_max[poff] = *reinterpret_cast<const uint16_t*>(&hmx);
}

int prefill_full_attn_qkv_prep_batch(
    const float* d_qkv_full_batch, const float* d_q_norm_w, const float* d_k_norm_w,
    float* d_q_out_batch, float* d_gate_out_batch,
    uint32_t* d_k_cache, uint32_t* d_v_cache, uint16_t* d_k_scales, uint16_t* d_v_scales,
    uint16_t* d_k_page_min, uint16_t* d_k_page_max,
    int B, int n_head, int n_head_kv, int head_dim, int n_rot, int max_ctx, int start_pos,
    float freq_base, float eps
) {
    dim3 grid(n_head + n_head_kv, B);
    prefill_full_attn_qkv_prep_batch_kernel<<<grid, head_dim, 0, g_swar_stream>>>(
        d_qkv_full_batch, d_q_norm_w, d_k_norm_w, d_q_out_batch, d_gate_out_batch,
        d_k_cache, d_v_cache, d_k_scales, d_v_scales,
        n_head, n_head_kv, head_dim, n_rot, max_ctx, start_pos, freq_base, eps
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    if (d_k_page_min && d_k_page_max && B > 0) {
        int p_start = start_pos / 128;
        int p_end   = (start_pos + B - 1) / 128;
        int max_pages = (max_ctx + 127) / 128;
        dim3 pgrid(n_head_kv, p_end - p_start + 1);
        prefill_full_attn_update_pages_kernel<<<pgrid, 256, 0, g_swar_stream>>>(
            d_k_cache, d_k_scales, d_k_page_min, d_k_page_max,
            max_ctx, max_pages, p_start, start_pos + B
        );
    }
    return static_cast<int>(cudaGetLastError());
}

int prefill_full_attn_causal(
    const float* d_q_batch, const float* d_gate_batch,
    const uint32_t* d_k_cache, const uint32_t* d_v_cache,
    const uint16_t* d_k_scales, const uint16_t* d_v_scales,
    float* d_out_batch, int B, int n_head, int n_head_kv, int max_ctx, int start_pos
) {
    dim3 grid(n_head_kv, B);
    int gqa_rep = n_head / n_head_kv;
    prefill_full_attn_causal_kernel<<<grid, gqa_rep * 32, 0, g_swar_stream>>>(
        d_q_batch, d_gate_batch, d_k_cache, d_v_cache, d_k_scales, d_v_scales,
        d_out_batch, n_head, n_head_kv, max_ctx, start_pos
    );
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"

// ---------------------------------------------------------------------------
// 5. Speculative Decoding (Batch-B Verify, B=2..4) 用 極小補助カーネル群
// ---------------------------------------------------------------------------
__global__ void verify_hadamard_f32_batch_kernel(
    const float* __restrict__ x_in, // [B, n]
    const float* __restrict__ signs,
    float* __restrict__ x_out,      // [B, n]
    int n
) {
    __shared__ float s[1024];
    int blk = blockIdx.x;
    int b   = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int base = blk * 1024;
    if (base >= n) return;

    const float* src_b = x_in + static_cast<size_t>(b) * n;
    float2 v = reinterpret_cast<const float2*>(src_b + base)[tid];
    if (signs) {
        float2 sg = reinterpret_cast<const float2*>(signs + base)[tid];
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
    s[2 * tid] = v0;
    s[2 * tid + 1] = v1;
    __syncthreads();
    #pragma unroll
    for (int len = 64; len < 1024; len <<= 1) {
        int group = tid / len;
        int offset = tid & (len - 1);
        int idx0 = group * (len << 1) + offset;
        int idx1 = idx0 + len;
        float a = s[idx0], bv = s[idx1];
        s[idx0] = a + bv;
        s[idx1] = a - bv;
        __syncthreads();
    }
    const float scale = 1.0f / 32.0f;
    float2* out2 = reinterpret_cast<float2*>(x_out + static_cast<size_t>(b) * n + base);
    out2[tid] = make_float2(s[2 * tid] * scale, s[2 * tid + 1] * scale);
}

__global__ void verify_swiglu_hadamard_f32_batch_kernel(
    const float* __restrict__ gate_up, // [B, 2 * n_ff]
    const float* __restrict__ signs,
    float* __restrict__ x_out,         // [B, n_ff]
    int n_ff
) {
    __shared__ float s[1024];
    int blk = blockIdx.x;
    int b   = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int base = blk * 1024;
    if (base >= n_ff) return;

    const float* row = gate_up + static_cast<size_t>(b) * (2 * n_ff);
    float2 gv = reinterpret_cast<const float2*>(row + base)[tid];
    float2 uv = reinterpret_cast<const float2*>(row + n_ff + base)[tid];
    float2 v;
    v.x = (gv.x / (1.0f + __expf(-gv.x))) * uv.x;
    v.y = (gv.y / (1.0f + __expf(-gv.y))) * uv.y;
    if (signs) {
        float2 sg = reinterpret_cast<const float2*>(signs + base)[tid];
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
    s[2 * tid] = v0;
    s[2 * tid + 1] = v1;
    __syncthreads();
    #pragma unroll
    for (int len = 64; len < 1024; len <<= 1) {
        int group = tid / len;
        int offset = tid & (len - 1);
        int idx0 = group * (len << 1) + offset;
        int idx1 = idx0 + len;
        float a = s[idx0], bv = s[idx1];
        s[idx0] = a + bv;
        s[idx1] = a - bv;
        __syncthreads();
    }
    const float scale = 1.0f / 32.0f;
    float2* out2 = reinterpret_cast<float2*>(x_out + static_cast<size_t>(b) * n_ff + base);
    out2[tid] = make_float2(s[2 * tid] * scale, s[2 * tid + 1] * scale);
}

// FP16 重み [M, K] Row-Major x FP32 入力 [B, K] -> [B, M] (ssm_beta_alpha B=2..4 用, Grid = (M, B), Block = 256)
__global__ void verify_f16_gemv_batch_kernel(
    const uint16_t* __restrict__ w_f16, // [M, K]
    const float* __restrict__ x_batch,  // [B, K]
    float* __restrict__ y_batch,        // [B, M]
    int M, int K
) {
    __shared__ float warp_sums[8];
    int m = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x; // 0..255
    const uint4* w4 = reinterpret_cast<const uint4*>(w_f16 + static_cast<size_t>(m) * K);
    const float4* x4 = reinterpret_cast<const float4*>(x_batch + static_cast<size_t>(b) * K);
    int k8 = K >> 3;
    float sum = 0.0f;
    for (int i = tid; i < k8; i += 256) {
        uint4 raw = __ldg(&w4[i]);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        float4 xa = x4[i * 2 + 0];
        float4 xb = x4[i * 2 + 1];
        sum += f0.x * xa.x + f0.y * xa.y + f1.x * xa.z + f1.y * xa.w
             + f2.x * xb.x + f2.y * xb.y + f3.x * xb.z + f3.y * xb.w;
    }
    sum = pf_warp_reduce_sum(sum);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float val = (tid < 8) ? warp_sums[tid] : 0.0f;
        val = pf_warp_reduce_sum(val);
        if (tid == 0) y_batch[static_cast<size_t>(b) * M + m] = val;
    }
}

// Batch Argmax: Grid = B, Block = 1024 -> out_ids[b]
__global__ void verify_argmax_batch_kernel(
    const float* __restrict__ logits, // [B, n_vocab]
    int n_vocab,
    int* __restrict__ out_ids         // [B]
) {
    __shared__ float s_val[32];
    __shared__ int   s_idx[32];
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..1023
    const float* row = logits + static_cast<size_t>(b) * n_vocab;

    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < n_vocab; i += 1024) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        int oi   = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if ((tid & 31) == 0) {
        s_val[tid >> 5] = best_v;
        s_idx[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid < 32) {
        float v = s_val[tid];
        int idx = s_idx[tid];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, off);
            int oi   = __shfl_down_sync(0xffffffffu, idx, off);
            if (ov > v) { v = ov; idx = oi; }
        }
        if (tid == 0) out_ids[b] = idx;
    }
}

extern "C" {

int verify_hadamard_f32_batch(const float* d_in, const float* d_signs, float* d_out, int B, int n) {
    dim3 grid(n / 1024, B);
    verify_hadamard_f32_batch_kernel<<<grid, 512, 0, g_swar_stream>>>(d_in, d_signs, d_out, n);
    return static_cast<int>(cudaGetLastError());
}

int verify_swiglu_hadamard_f32_batch(const float* d_gate_up, const float* d_signs, float* d_out, int B, int n_ff) {
    dim3 grid(n_ff / 1024, B);
    verify_swiglu_hadamard_f32_batch_kernel<<<grid, 512, 0, g_swar_stream>>>(d_gate_up, d_signs, d_out, n_ff);
    return static_cast<int>(cudaGetLastError());
}

int verify_f16_gemv_batch(const uint16_t* d_w_f16, const float* d_x_batch, float* d_y_batch, int B, int M, int K) {
    dim3 grid(M, B);
    verify_f16_gemv_batch_kernel<<<grid, 256, 0, g_swar_stream>>>(d_w_f16, d_x_batch, d_y_batch, M, K);
    return static_cast<int>(cudaGetLastError());
}

int verify_argmax_batch(const float* d_logits, int B, int n_vocab, int* d_out_ids) {
    verify_argmax_batch_kernel<<<B, 1024, 0, g_swar_stream>>>(d_logits, n_vocab, d_out_ids);
    return static_cast<int>(cudaGetLastError());
}

int swar_cuda_memcpy_d2d_async(void* dst, const void* src, size_t bytes) {
    return static_cast<int>(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, g_swar_stream));
}

} // extern "C"
