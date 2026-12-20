#include "ffi_api.h"
#include "swar_common.cuh"
#include <cuda_fp16.h>
#include <math.h>

// ---------------------------------------------------------------------------
// Phase 4: Group-128 (Bonsai PQ2_0) 対応 SWAR カーネル & 入力ビット幅 DSE
//   - 1-plane (3bit: q in [-3, +3], 7段階)
//   - 2-plane (5.6bit: Q = 7*q_hi + q_lo in [-24, +24], 49段階)
//     ※ 1回の重みロード (0.25 B/param) と 1回のマスク展開を 2プレーンで共有！
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t g128_expand_u8(uint32_t b8) {
    uint32_t x = (b8 & 0x0Fu) | ((b8 & 0xF0u) << 12);
    x = (x & 0x00030003u) | ((x & 0x000C000Cu) << 6);
    x = (x & 0x01010101u) | ((x & 0x02020202u) << 3);
    return (x << 3) - x;
}

__device__ __forceinline__ uint32_t g128_select_lop3(
    uint32_t P, uint32_t N, uint32_t X_pos, uint32_t X_neg
) {
    uint32_t t1 = lop3<0xCA>(P, X_pos, SWAR_ZERO_BIAS);
    return lop3<0xCA>(N, X_neg, t1);
}

__device__ __forceinline__ void g128_flush_u8_to_i32(
    uint32_t& acc_even, uint32_t& acc_odd, int32_t Y[8]
) {
    Y[0] += static_cast<int32_t>((acc_even >>  0) & 0xFFu);
    Y[2] += static_cast<int32_t>((acc_even >>  8) & 0xFFu);
    Y[4] += static_cast<int32_t>((acc_even >> 16) & 0xFFu);
    Y[6] += static_cast<int32_t>((acc_even >> 24) & 0xFFu);
    Y[1] += static_cast<int32_t>((acc_odd  >>  0) & 0xFFu);
    Y[3] += static_cast<int32_t>((acc_odd  >>  8) & 0xFFu);
    Y[5] += static_cast<int32_t>((acc_odd  >> 16) & 0xFFu);
    Y[7] += static_cast<int32_t>((acc_odd  >> 24) & 0xFFu);
    acc_even = 0u;
    acc_odd  = 0u;
}

// 2-plane 統合回収: 7 * hi + lo を直接 1 本の Y_comb[8] へ合算 (レジスタ 8 本削減!)
__device__ __forceinline__ void g128_flush_2plane_comb(
    uint32_t& hi_even, uint32_t& hi_odd,
    uint32_t& lo_even, uint32_t& lo_odd,
    int32_t Y[8]
) {
    Y[0] += 7 * static_cast<int32_t>((hi_even >>  0) & 0xFFu) + static_cast<int32_t>((lo_even >>  0) & 0xFFu);
    Y[2] += 7 * static_cast<int32_t>((hi_even >>  8) & 0xFFu) + static_cast<int32_t>((lo_even >>  8) & 0xFFu);
    Y[4] += 7 * static_cast<int32_t>((hi_even >> 16) & 0xFFu) + static_cast<int32_t>((lo_even >> 16) & 0xFFu);
    Y[6] += 7 * static_cast<int32_t>((hi_even >> 24) & 0xFFu) + static_cast<int32_t>((lo_even >> 24) & 0xFFu);
    Y[1] += 7 * static_cast<int32_t>((hi_odd  >>  0) & 0xFFu) + static_cast<int32_t>((lo_odd  >>  0) & 0xFFu);
    Y[3] += 7 * static_cast<int32_t>((hi_odd  >>  8) & 0xFFu) + static_cast<int32_t>((lo_odd  >>  8) & 0xFFu);
    Y[5] += 7 * static_cast<int32_t>((hi_odd  >> 16) & 0xFFu) + static_cast<int32_t>((lo_odd  >> 16) & 0xFFu);
    Y[7] += 7 * static_cast<int32_t>((hi_odd  >> 24) & 0xFFu) + static_cast<int32_t>((lo_odd  >> 24) & 0xFFu);
    hi_even = 0u; hi_odd = 0u;
    lo_even = 0u; lo_odd = 0u;
}

// ---------------------------------------------------------------------------
// グループ128単位 入力動的量子化カーネル
// 1 Block (128スレッド) = 1 グループ (128要素)
// ---------------------------------------------------------------------------
__global__ void quantize_input_group128_1plane_kernel(
    const float* __restrict__ X,
    uint32_t* __restrict__ X_pos,
    uint32_t* __restrict__ X_neg,
    float* __restrict__ alpha_x_groups, // [num_groups]
    int num_groups
) {
    __shared__ float smem[128];
    int g = blockIdx.x;
    if (g >= num_groups) return;
    int tid = threadIdx.x;
    int idx = g * 128 + tid;

    float v = X[idx];
    smem[tid] = fabsf(v);
    __syncthreads();

    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            if (smem[tid + s] > smem[tid]) smem[tid] = smem[tid + s];
        }
        __syncthreads();
    }

    float max_val = smem[0];
    float alpha = (max_val > 0.0f) ? (max_val / 3.0f) : 0.0f;
    float inv_alpha = (max_val > 0.0f) ? (3.0f / max_val) : 0.0f;
    if (tid == 0) alpha_x_groups[g] = alpha;

    int q = 0;
    if (max_val > 0.0f) {
        int r = static_cast<int>(roundf(v * inv_alpha));
        if (r > 3) r = 3;
        if (r < -3) r = -3;
        q = r;
    }
    X_pos[idx] = static_cast<uint32_t>(q + 4) * SWAR_BROADCAST_ONES;
    X_neg[idx] = static_cast<uint32_t>(-q + 4) * SWAR_BROADCAST_ONES;
}

// 5.6bit (49段階: Q = 7 * q_hi + q_lo in [-24, +24]) 2プレーン量子化
__global__ void quantize_input_group128_2plane_kernel(
    const float* __restrict__ X,
    uint32_t* __restrict__ X_hi_pos,
    uint32_t* __restrict__ X_hi_neg,
    uint32_t* __restrict__ X_lo_pos,
    uint32_t* __restrict__ X_lo_neg,
    float* __restrict__ alpha_x_groups, // [num_groups]
    int num_groups
) {
    __shared__ float smem[128];
    int g = blockIdx.x;
    if (g >= num_groups) return;
    int tid = threadIdx.x;
    int idx = g * 128 + tid;

    float v = X[idx];
    smem[tid] = fabsf(v);
    __syncthreads();

    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            if (smem[tid + s] > smem[tid]) smem[tid] = smem[tid + s];
        }
        __syncthreads();
    }

    float max_val = smem[0];
    float alpha = (max_val > 0.0f) ? (max_val / 24.0f) : 0.0f;
    float inv_alpha = (max_val > 0.0f) ? (24.0f / max_val) : 0.0f;
    if (tid == 0) alpha_x_groups[g] = alpha;

    int q_hi = 0;
    int q_lo = 0;
    if (max_val > 0.0f) {
        int Q = static_cast<int>(roundf(v * inv_alpha));
        if (Q > 24) Q = 24;
        if (Q < -24) Q = -24;
        q_hi = static_cast<int>(roundf(static_cast<float>(Q) / 7.0f));
        if (q_hi > 3) q_hi = 3;
        if (q_hi < -3) q_hi = -3;
        q_lo = Q - 7 * q_hi;
    }
    X_hi_pos[idx] = static_cast<uint32_t>(q_hi + 4) * SWAR_BROADCAST_ONES;
    X_hi_neg[idx] = static_cast<uint32_t>(-q_hi + 4) * SWAR_BROADCAST_ONES;
    X_lo_pos[idx] = static_cast<uint32_t>(q_lo + 4) * SWAR_BROADCAST_ONES;
    X_lo_neg[idx] = static_cast<uint32_t>(-q_lo + 4) * SWAR_BROADCAST_ONES;
}

constexpr int G128_BLOCK_THREADS = 64; // 64スレッド x 8行 = 512行/Block (Split-K衝突半減)

// ---------------------------------------------------------------------------
// Group-128 Mode B Split-K SWAR GEMV (1-plane: 3bit 入力)
// ---------------------------------------------------------------------------
__global__ void swar_gemv_g128_1plane_kernel(
    const uint2* __restrict__ W_packed_b,    // [K/4, num_row_blocks]
    const uint16_t* __restrict__ w_scales,   // [num_groups, M_pad] (FP16 Column-Major)
    const uint32_t* __restrict__ X_pos,      // [K]
    const uint32_t* __restrict__ X_neg,      // [K]
    const float* __restrict__ alpha_x_groups,// [num_groups]
    float* __restrict__ Y_f32,               // [M]
    int M,
    int num_groups,
    int num_row_blocks,
    int groups_per_split
) {
    __shared__ uint32_t smem_X_pos[128];
    __shared__ uint32_t smem_X_neg[128];
    __shared__ uint32_t smem_expand[256];

    int tid = threadIdx.x;
    int b   = blockIdx.x * G128_BLOCK_THREADS + tid;
    int sk  = blockIdx.y;
    bool valid_block = (b < num_row_blocks);

    for (int i = tid; i < 256; i += G128_BLOCK_THREADS) {
        smem_expand[i] = g128_expand_u8(static_cast<uint32_t>(i));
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
        smem_X_pos[tid]      = X_pos[k_base + tid];
        smem_X_pos[tid + 64] = X_pos[k_base + tid + 64];
        smem_X_neg[tid]      = X_neg[k_base + tid];
        smem_X_neg[tid + 64] = X_neg[k_base + tid + 64];
        __syncthreads();

        if (valid_block) {
            int32_t Y[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            uint32_t acc_even = 0u;
            uint32_t acc_odd  = 0u;
            int k4_base = g * 32;

            #pragma unroll 4
            for (int outer = 0; outer < 4; ++outer) {
                #pragma unroll
                for (int inner = 0; inner < 8; ++inner) {
                    int q = outer * 8 + inner;
                    uint2 w = W_packed_b[(k4_base + q) * num_row_blocks + b];
                    uint32_t wp = w.x;
                    uint32_t wn = w.y;
                    int tk = q << 2;

                    uint32_t P0 = smem_expand[wp & 0xFFu];
                    uint32_t N0 = smem_expand[wn & 0xFFu];
                    uint32_t A  = g128_select_lop3(P0, N0, smem_X_pos[tk + 0], smem_X_neg[tk + 0]);

                    uint32_t P1 = smem_expand[(wp >> 8) & 0xFFu];
                    uint32_t N1 = smem_expand[(wn >> 8) & 0xFFu];
                    A += g128_select_lop3(P1, N1, smem_X_pos[tk + 1], smem_X_neg[tk + 1]);

                    acc_even += (A & SWAR_MASK_EVEN);
                    acc_odd  += ((A >> 4) & SWAR_MASK_EVEN);

                    uint32_t P2 = smem_expand[(wp >> 16) & 0xFFu];
                    uint32_t N2 = smem_expand[(wn >> 16) & 0xFFu];
                    A = g128_select_lop3(P2, N2, smem_X_pos[tk + 2], smem_X_neg[tk + 2]);

                    uint32_t P3 = smem_expand[(wp >> 24) & 0xFFu];
                    uint32_t N3 = smem_expand[(wn >> 24) & 0xFFu];
                    A += g128_select_lop3(P3, N3, smem_X_pos[tk + 3], smem_X_neg[tk + 3]);

                    acc_even += (A & SWAR_MASK_EVEN);
                    acc_odd  += ((A >> 4) & SWAR_MASK_EVEN);
                }
                g128_flush_u8_to_i32(acc_even, acc_odd, Y);
            }

            float ax = alpha_x_groups[g];
            // 8 個の FP16 スケールを 1 回の 128bit (uint4) ロードで取得!
            uint4 sc_raw = *reinterpret_cast<const uint4*>(w_scales + g * m_pad + row_base);
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&sc_raw.x));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&sc_raw.y));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&sc_raw.z));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&sc_raw.w));
            acc_f32[0] += static_cast<float>(Y[0] - 512) * (ax * f0.x);
            acc_f32[1] += static_cast<float>(Y[1] - 512) * (ax * f0.y);
            acc_f32[2] += static_cast<float>(Y[2] - 512) * (ax * f1.x);
            acc_f32[3] += static_cast<float>(Y[3] - 512) * (ax * f1.y);
            acc_f32[4] += static_cast<float>(Y[4] - 512) * (ax * f2.x);
            acc_f32[5] += static_cast<float>(Y[5] - 512) * (ax * f2.y);
            acc_f32[6] += static_cast<float>(Y[6] - 512) * (ax * f3.x);
            acc_f32[7] += static_cast<float>(Y[7] - 512) * (ax * f3.y);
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

// ---------------------------------------------------------------------------
// Group-128 Mode B Split-K SWAR GEMV (2-plane: 5.6bit 入力, 重みロード共有)
// __launch_bounds__(64, 16) により 64 レジスタ以下に収束させ Occupancy を 25% -> 50% へ倍増!
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(G128_BLOCK_THREADS, 16)
void swar_gemv_g128_2plane_kernel(
    const uint2* __restrict__ W_packed_b,    // [K/4, num_row_blocks]
    const uint16_t* __restrict__ w_scales,   // [num_groups, M_pad] (FP16 Column-Major)
    const uint32_t* __restrict__ X_hi_pos,
    const uint32_t* __restrict__ X_hi_neg,
    const uint32_t* __restrict__ X_lo_pos,
    const uint32_t* __restrict__ X_lo_neg,
    const float* __restrict__ alpha_x_groups,// [num_groups]
    float* __restrict__ Y_f32,               // [M]
    int M,
    int num_groups,
    int num_row_blocks,
    int groups_per_split
) {
    __shared__ uint32_t smem_X_hi_pos[128];
    __shared__ uint32_t smem_X_hi_neg[128];
    __shared__ uint32_t smem_X_lo_pos[128];
    __shared__ uint32_t smem_X_lo_neg[128];
    __shared__ uint32_t smem_expand[2][256]; // ワープ別複製で SMEM 競合を緩和 (2 KB)

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int b   = blockIdx.x * G128_BLOCK_THREADS + tid;
    int sk  = blockIdx.y;
    bool valid_block = (b < num_row_blocks);

    for (int i = tid; i < 256; i += G128_BLOCK_THREADS) {
        uint32_t m = g128_expand_u8(static_cast<uint32_t>(i));
        smem_expand[0][i] = m;
        smem_expand[1][i] = m;
    }
    __syncthreads();

    int g_start = sk * groups_per_split;
    if (g_start >= num_groups) return;
    int g_end = g_start + groups_per_split;
    if (g_end > num_groups) g_end = num_groups;

    int m_pad = num_row_blocks * 8;
    int row_base = b * 8;
    float acc_f32[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t* my_expand = smem_expand[warp_id];

    for (int g = g_start; g < g_end; ++g) {
        int k_base = g * 128;
        smem_X_hi_pos[tid]      = X_hi_pos[k_base + tid];
        smem_X_hi_pos[tid + 64] = X_hi_pos[k_base + tid + 64];
        smem_X_hi_neg[tid]      = X_hi_neg[k_base + tid];
        smem_X_hi_neg[tid + 64] = X_hi_neg[k_base + tid + 64];
        smem_X_lo_pos[tid]      = X_lo_pos[k_base + tid];
        smem_X_lo_pos[tid + 64] = X_lo_pos[k_base + tid + 64];
        smem_X_lo_neg[tid]      = X_lo_neg[k_base + tid];
        smem_X_lo_neg[tid + 64] = X_lo_neg[k_base + tid + 64];
        __syncthreads();

        if (valid_block) {
            int32_t Y_comb[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            uint32_t hi_even = 0u, hi_odd = 0u;
            uint32_t lo_even = 0u, lo_odd = 0u;
            int k4_base = g * 32;

            #pragma unroll 1
            for (int outer = 0; outer < 4; ++outer) {
                #pragma unroll 2
                for (int inner = 0; inner < 8; ++inner) {
                    int q = outer * 8 + inner;
                    uint2 w = W_packed_b[(k4_base + q) * num_row_blocks + b];
                    uint32_t wp = w.x;
                    uint32_t wn = w.y;
                    int tk = q << 2;

                    {
                        uint32_t P0 = my_expand[wp & 0xFFu];
                        uint32_t N0 = my_expand[wn & 0xFFu];
                        uint32_t P1 = my_expand[(wp >> 8) & 0xFFu];
                        uint32_t N1 = my_expand[(wn >> 8) & 0xFFu];

                        uint32_t A_hi = g128_select_lop3(P0, N0, smem_X_hi_pos[tk + 0], smem_X_hi_neg[tk + 0])
                                      + g128_select_lop3(P1, N1, smem_X_hi_pos[tk + 1], smem_X_hi_neg[tk + 1]);
                        uint32_t A_lo = g128_select_lop3(P0, N0, smem_X_lo_pos[tk + 0], smem_X_lo_neg[tk + 0])
                                      + g128_select_lop3(P1, N1, smem_X_lo_pos[tk + 1], smem_X_lo_neg[tk + 1]);

                        hi_even += (A_hi & SWAR_MASK_EVEN);
                        hi_odd  += ((A_hi >> 4) & SWAR_MASK_EVEN);
                        lo_even += (A_lo & SWAR_MASK_EVEN);
                        lo_odd  += ((A_lo >> 4) & SWAR_MASK_EVEN);
                    }

                    {
                        uint32_t P2 = my_expand[(wp >> 16) & 0xFFu];
                        uint32_t N2 = my_expand[(wn >> 16) & 0xFFu];
                        uint32_t P3 = my_expand[(wp >> 24) & 0xFFu];
                        uint32_t N3 = my_expand[(wn >> 24) & 0xFFu];

                        uint32_t A_hi = g128_select_lop3(P2, N2, smem_X_hi_pos[tk + 2], smem_X_hi_neg[tk + 2])
                                      + g128_select_lop3(P3, N3, smem_X_hi_pos[tk + 3], smem_X_hi_neg[tk + 3]);
                        uint32_t A_lo = g128_select_lop3(P2, N2, smem_X_lo_pos[tk + 2], smem_X_lo_neg[tk + 2])
                                      + g128_select_lop3(P3, N3, smem_X_lo_pos[tk + 3], smem_X_lo_neg[tk + 3]);

                        hi_even += (A_hi & SWAR_MASK_EVEN);
                        hi_odd  += ((A_hi >> 4) & SWAR_MASK_EVEN);
                        lo_even += (A_lo & SWAR_MASK_EVEN);
                        lo_odd  += ((A_lo >> 4) & SWAR_MASK_EVEN);
                    }
                }
                g128_flush_2plane_comb(hi_even, hi_odd, lo_even, lo_odd, Y_comb);
            }

            float ax = alpha_x_groups[g];
            uint4 sc_raw = *reinterpret_cast<const uint4*>(w_scales + g * m_pad + row_base);
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&sc_raw.x));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&sc_raw.y));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&sc_raw.z));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&sc_raw.w));
            // バイアス補正: 7 * 512 + 512 = 4096
            acc_f32[0] += static_cast<float>(Y_comb[0] - 4096) * (ax * f0.x);
            acc_f32[1] += static_cast<float>(Y_comb[1] - 4096) * (ax * f0.y);
            acc_f32[2] += static_cast<float>(Y_comb[2] - 4096) * (ax * f1.x);
            acc_f32[3] += static_cast<float>(Y_comb[3] - 4096) * (ax * f1.y);
            acc_f32[4] += static_cast<float>(Y_comb[4] - 4096) * (ax * f2.x);
            acc_f32[5] += static_cast<float>(Y_comb[5] - 4096) * (ax * f2.y);
            acc_f32[6] += static_cast<float>(Y_comb[6] - 4096) * (ax * f3.x);
            acc_f32[7] += static_cast<float>(Y_comb[7] - 4096) * (ax * f3.y);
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

int swar_quantize_input_g128_1plane(
    const float* d_x, uint32_t* d_x_pos, uint32_t* d_x_neg, float* d_alpha_x_groups, int K
) {
    int num_groups = K / 128;
    quantize_input_group128_1plane_kernel<<<num_groups, 128, 0, g_swar_stream>>>(
        d_x, d_x_pos, d_x_neg, d_alpha_x_groups, num_groups
    );
    return static_cast<int>(cudaGetLastError());
}

int swar_quantize_input_g128_2plane(
    const float* d_x,
    uint32_t* d_x_hi_pos, uint32_t* d_x_hi_neg,
    uint32_t* d_x_lo_pos, uint32_t* d_x_lo_neg,
    float* d_alpha_x_groups, int K
) {
    int num_groups = K / 128;
    quantize_input_group128_2plane_kernel<<<num_groups, 128, 0, g_swar_stream>>>(
        d_x, d_x_hi_pos, d_x_hi_neg, d_x_lo_pos, d_x_lo_neg, d_alpha_x_groups, num_groups
    );
    return static_cast<int>(cudaGetLastError());
}

int swar_gemv_g128_1plane_f32(
    const uint32_t* d_w_packed_b, const uint16_t* d_w_scales,
    const uint32_t* d_x_pos, const uint32_t* d_x_neg, const float* d_alpha_x_groups,
    float* d_y, int M, int K, int split_k
) {
    int num_row_blocks = (M + 7) / 8;
    int grid_x = (num_row_blocks + G128_BLOCK_THREADS - 1) / G128_BLOCK_THREADS;
    int num_groups = K / 128;

    if (split_k <= 0) {
        int target_blocks = 560; // 10 Blocks/SM x 64 threads = 20 Warps/SM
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
    swar_gemv_g128_1plane_kernel<<<grid, G128_BLOCK_THREADS, 0, g_swar_stream>>>(
        reinterpret_cast<const uint2*>(d_w_packed_b),
        d_w_scales, d_x_pos, d_x_neg, d_alpha_x_groups, d_y,
        M, num_groups, num_row_blocks, groups_per_split
    );
    return static_cast<int>(cudaGetLastError());
}

int swar_gemv_g128_2plane_f32(
    const uint32_t* d_w_packed_b, const uint16_t* d_w_scales,
    const uint32_t* d_x_hi_pos, const uint32_t* d_x_hi_neg,
    const uint32_t* d_x_lo_pos, const uint32_t* d_x_lo_neg,
    const float* d_alpha_x_groups,
    float* d_y, int M, int K, int split_k
) {
    int num_row_blocks = (M + 7) / 8;
    int grid_x = (num_row_blocks + G128_BLOCK_THREADS - 1) / G128_BLOCK_THREADS;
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
    swar_gemv_g128_2plane_kernel<<<grid, G128_BLOCK_THREADS, 0, g_swar_stream>>>(
        reinterpret_cast<const uint2*>(d_w_packed_b),
        d_w_scales, d_x_hi_pos, d_x_hi_neg, d_x_lo_pos, d_x_lo_neg,
        d_alpha_x_groups, d_y,
        M, num_groups, num_row_blocks, groups_per_split
    );
    return static_cast<int>(cudaGetLastError());
}

int swar_bench_g128_1plane_ms(
    const uint32_t* d_w_packed_b, const uint16_t* d_w_scales,
    const uint32_t* d_x_pos, const uint32_t* d_x_neg, const float* d_alpha_x_groups,
    float* d_y, int M, int K, int warmup, int iters, float* out_ms
) {
    for (int i = 0; i < warmup; ++i) {
        int rc = swar_gemv_g128_1plane_f32(d_w_packed_b, d_w_scales, d_x_pos, d_x_neg, d_alpha_x_groups, d_y, M, K, 0);
        if (rc != 0) return rc;
    }
    cudaDeviceSynchronize();
    cudaEvent_t s, e;
    cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    for (int i = 0; i < iters; ++i) {
        swar_gemv_g128_1plane_f32(d_w_packed_b, d_w_scales, d_x_pos, d_x_neg, d_alpha_x_groups, d_y, M, K, 0);
    }
    cudaEventRecord(e);
    cudaEventSynchronize(e);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, s, e);
    *out_ms = ms / static_cast<float>(iters);
    cudaEventDestroy(s); cudaEventDestroy(e);
    return 0;
}

int swar_bench_g128_2plane_ms(
    const uint32_t* d_w_packed_b, const uint16_t* d_w_scales,
    const uint32_t* d_x_hi_pos, const uint32_t* d_x_hi_neg,
    const uint32_t* d_x_lo_pos, const uint32_t* d_x_lo_neg,
    const float* d_alpha_x_groups,
    float* d_y, int M, int K, int warmup, int iters, float* out_ms
) {
    for (int i = 0; i < warmup; ++i) {
        int rc = swar_gemv_g128_2plane_f32(
            d_w_packed_b, d_w_scales, d_x_hi_pos, d_x_hi_neg, d_x_lo_pos, d_x_lo_neg,
            d_alpha_x_groups, d_y, M, K, 0
        );
        if (rc != 0) return rc;
    }
    cudaDeviceSynchronize();
    cudaEvent_t s, e;
    cudaEventCreate(&s); cudaEventCreate(&e);
    cudaEventRecord(s);
    for (int i = 0; i < iters; ++i) {
        swar_gemv_g128_2plane_f32(
            d_w_packed_b, d_w_scales, d_x_hi_pos, d_x_hi_neg, d_x_lo_pos, d_x_lo_neg,
            d_alpha_x_groups, d_y, M, K, 0
        );
    }
    cudaEventRecord(e);
    cudaEventSynchronize(e);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, s, e);
    *out_ms = ms / static_cast<float>(iters);
    cudaEventDestroy(s); cudaEventDestroy(e);
    return 0;
}

} // extern "C"
