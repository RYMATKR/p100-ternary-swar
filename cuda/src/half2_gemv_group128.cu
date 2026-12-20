#include "ffi_api.h"
#include "swar_common.cuh"
#include <cuda_fp16.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Tesla P100 (sm_60) 専用 ネイティブ倍速 half2 (18.7 TFLOPS) 3値 GEMV カーネル
//
// 特徴:
//   - 既存の Mode B パック済み重み W_packed_b (0.25 Byte/param) と FP16 スケールをそのまま使用
//   - 入力は量子化せず FP16 フル精度 (量子化誤差ゼロ、コサイン類似度 > 0.99999)
//   - 1スレッド = 8行 (half2 x 4本), 1回の uint2 ロード (8行 x 4列 = 32パラメータ) を
//     16エントリ half2 LUT (64 Byte!) で {-1.0, 0.0, +1.0} へ展開し __hfma2 連打!
// ---------------------------------------------------------------------------

constexpr int H2_BLOCK_THREADS = 64; // 64スレッド x 8行 = 512行/Block

// FWHT-1024 の結果をそのまま __half (FP16) で出力する融合カーネル
__global__ void hadamard_1024_to_f16_kernel(
    const float* __restrict__ x_in,
    const float* __restrict__ signs,
    __half* __restrict__ x_out_f16,
    int n
) {
    __shared__ float s[1024];
    int blk = blockIdx.x;
    int tid = threadIdx.x; // 0..511
    int base = blk * 1024;
    if (base >= n) return;

    int i0 = tid;
    int i1 = tid + 512;
    float v0 = x_in[base + i0];
    float v1 = x_in[base + i1];
    if (signs) {
        v0 *= signs[base + i0];
        v1 *= signs[base + i1];
    }
    s[i0] = v0;
    s[i1] = v1;
    __syncthreads();

    #pragma unroll
    for (int len = 1; len < 1024; len <<= 1) {
        int group = tid / len;
        int offset = tid % len;
        int idx0 = group * (len << 1) + offset;
        int idx1 = idx0 + len;
        float a = s[idx0];
        float b = s[idx1];
        s[idx0] = a + b;
        s[idx1] = a - b;
        __syncthreads();
    }

    const float scale = 1.0f / 32.0f;
    x_out_f16[base + i0] = __float2half(s[i0] * scale);
    x_out_f16[base + i1] = __float2half(s[i1] * scale);
}

__global__ void f32_to_f16_kernel(const float* __restrict__ x_in, __half* __restrict__ x_out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x_out[i] = __float2half(x_in[i]);
}

// 2行分の (p_2bit, n_2bit) から half2(w0, w1) を引く 16エントリ LUT (64 Byte)
// idx = (p & 3) | ((n & 3) << 2)
__global__ __launch_bounds__(H2_BLOCK_THREADS, 16)
void half2_gemv_g128_kernel(
    const uint2* __restrict__ W_packed_b,  // [K/4, num_row_blocks] (0.25 Byte/param)
    const uint16_t* __restrict__ w_scales, // [num_groups, M_pad] (FP16 Column-Major)
    const __half* __restrict__ X_f16,      // [K] (FP16 フル精度入力)
    float* __restrict__ Y_f32,             // [M]
    int M,
    int num_groups,
    int num_row_blocks,
    int groups_per_split
) {
    __shared__ __half smem_X[128];
    __shared__ __half2 smem_lut[16];

    int tid = threadIdx.x;
    int b   = blockIdx.x * H2_BLOCK_THREADS + tid;
    int sk  = blockIdx.y;
    bool valid_block = (b < num_row_blocks);

    if (tid < 16) {
        int p0 = (tid >> 0) & 1;
        int p1 = (tid >> 1) & 1;
        int n0 = (tid >> 2) & 1;
        int n1 = (tid >> 3) & 1;
        float w0 = static_cast<float>(p0 - n0);
        float w1 = static_cast<float>(p1 - n1);
        smem_lut[tid] = __floats2half2_rn(w0, w1);
    }
    __syncthreads();

    int g_start = sk * groups_per_split;
    if (g_start >= num_groups) return;
    int g_end = g_start + groups_per_split;
    if (g_end > num_groups) g_end = num_groups;

    int m_pad = num_row_blocks * 8;
    int row_base = b * 8;
    float acc_f32[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int g = g_start; g < g_end; ++g) {
        int k_base = g * 128;
        // 64 スレッド x 2 要素 = 128 個の __half をロード
        smem_X[tid]      = X_f16[k_base + tid];
        smem_X[tid + 64] = X_f16[k_base + tid + 64];
        __syncthreads();

        if (valid_block) {
            __half2 acc0 = __floats2half2_rn(0.0f, 0.0f);
            __half2 acc1 = __floats2half2_rn(0.0f, 0.0f);
            __half2 acc2 = __floats2half2_rn(0.0f, 0.0f);
            __half2 acc3 = __floats2half2_rn(0.0f, 0.0f);
            int k4_base = g * 32;

            #pragma unroll 4
            for (int q = 0; q < 32; ++q) {
                uint2 w = W_packed_b[(k4_base + q) * num_row_blocks + b];
                uint32_t wp = w.x;
                uint32_t wn = w.y;
                int tk = q << 2;

                // 4 列分 (sub = 0..3) を P100 倍速 __hfma2 で 8行同時累積!
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    __half2 xh = __half2half2(smem_X[tk + sub]);
                    uint32_t p8 = (wp >> (sub * 8)) & 0xFFu;
                    uint32_t n8 = (wn >> (sub * 8)) & 0xFFu;

                    __half2 w0 = smem_lut[((p8 >> 0) & 3u) | (((n8 >> 0) & 3u) << 2)];
                    __half2 w1 = smem_lut[((p8 >> 2) & 3u) | (((n8 >> 2) & 3u) << 2)];
                    __half2 w2 = smem_lut[((p8 >> 4) & 3u) | (((n8 >> 4) & 3u) << 2)];
                    __half2 w3 = smem_lut[((p8 >> 6) & 3u) | (((n8 >> 6) & 3u) << 2)];

                    acc0 = __hfma2(w0, xh, acc0);
                    acc1 = __hfma2(w1, xh, acc1);
                    acc2 = __hfma2(w2, xh, acc2);
                    acc3 = __hfma2(w3, xh, acc3);
                }
            }

            // 8 個の FP16 スケールを 1 回の 128bit (uint4) ロードで取得して FP32 累積!
            uint4 sc_raw = *reinterpret_cast<const uint4*>(w_scales + g * m_pad + row_base);
            float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sc_raw.x));
            float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sc_raw.y));
            float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(&sc_raw.z));
            float2 s3 = __half22float2(*reinterpret_cast<const __half2*>(&sc_raw.w));

            float2 a0 = __half22float2(acc0);
            float2 a1 = __half22float2(acc1);
            float2 a2 = __half22float2(acc2);
            float2 a3 = __half22float2(acc3);

            acc_f32[0] += a0.x * s0.x;
            acc_f32[1] += a0.y * s0.y;
            acc_f32[2] += a1.x * s1.x;
            acc_f32[3] += a1.y * s1.y;
            acc_f32[4] += a2.x * s2.x;
            acc_f32[5] += a2.y * s2.y;
            acc_f32[6] += a3.x * s3.x;
            acc_f32[7] += a3.y * s3.y;
        }
        __syncthreads();
    }

    if (valid_block) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int row = row_base + i;
            if (row < M) {
                if (gridDim.y == 1) {
                    Y_f32[row] = acc_f32[i];
                } else {
                    atomicAdd(&Y_f32[row], acc_f32[i]);
                }
            }
        }
    }
}

extern "C" {

int qwen35_hadamard_to_f16(const float* d_in, const float* d_signs, uint16_t* d_out_f16, int n) {
    int blocks = n / 1024;
    hadamard_1024_to_f16_kernel<<<blocks, 512, 0, g_swar_stream>>>(
        d_in, d_signs, reinterpret_cast<__half*>(d_out_f16), n
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen35_f32_to_f16(const float* d_in, uint16_t* d_out_f16, int n) {
    int blocks = (n + 255) / 256;
    f32_to_f16_kernel<<<blocks, 256, 0, g_swar_stream>>>(
        d_in, reinterpret_cast<__half*>(d_out_f16), n
    );
    return static_cast<int>(cudaGetLastError());
}

int half2_gemv_g128_f32(
    const uint32_t* d_w_packed_b,
    const uint16_t* d_w_scales,
    const uint16_t* d_x_f16,
    float* d_y,
    int M,
    int K,
    int split_k
) {
    int num_row_blocks = (M + 7) / 8;
    int grid_x = (num_row_blocks + H2_BLOCK_THREADS - 1) / H2_BLOCK_THREADS;
    int num_groups = K / 128;

    if (split_k <= 0) {
        int target_blocks = 560;
        split_k = (target_blocks + grid_x - 1) / grid_x;
        if (split_k < 1) split_k = 1;
        if (split_k > 32) split_k = 32;
        if (split_k > num_groups) split_k = num_groups;
    }
    int groups_per_split = (num_groups + split_k - 1) / split_k;
    int actual_split = (num_groups + groups_per_split - 1) / groups_per_split;

    if (actual_split > 1) {
        cudaError_t err = cudaMemsetAsync(d_y, 0, static_cast<size_t>(M) * sizeof(float), g_swar_stream);
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    dim3 grid(grid_x, actual_split);
    half2_gemv_g128_kernel<<<grid, H2_BLOCK_THREADS, 0, g_swar_stream>>>(
        reinterpret_cast<const uint2*>(d_w_packed_b),
        d_w_scales,
        reinterpret_cast<const __half*>(d_x_f16),
        d_y,
        M, num_groups, num_row_blocks, groups_per_split
    );
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
