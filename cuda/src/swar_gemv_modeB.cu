#include "ffi_api.h"
#include "swar_common.cuh"

// ---------------------------------------------------------------------------
// Phase 2: Mode B (2bit/param 極限圧縮 + LOP3.LUT + 2段 SWAR キャリー回収)
//
// パッキング形式:
//   8行 x 4列 (32パラメータ) を 1つの uint2 (64bit = 0.25 Byte/param) に格納
//   - w.x (uint32_t): 4列分の正ビットマスク (各列 8bit = lane 0..7)
//   - w.y (uint32_t): 4列分の負ビットマスク (各列 8bit = lane 0..7)
//   Column-Major: W_packed_b[k4 * num_row_blocks + b]
// ---------------------------------------------------------------------------

// 8bit フラグ (bit 0..7) を 4bit x 8レーンマスク (各レーン 0x7 または 0x0) に純レジスタ展開
__device__ __forceinline__ uint32_t expand_u8_to_4bit_mask(uint32_t b8) {
    uint32_t x = (b8 & 0x0Fu) | ((b8 & 0xF0u) << 12);
    x = (x & 0x00030003u) | ((x & 0x000C000Cu) << 6);
    x = (x & 0x01010101u) | ((x & 0x02020202u) << 3);
    return (x << 3) - x; // 各 1bit -> 0x7 (0b0111)
}

// LOP3.LUT (0xCA: (a & b) | (~a & c)) 2命令による 8レーン同時選択
__device__ __forceinline__ uint32_t swar_select_lop3(
    uint32_t P,
    uint32_t N,
    uint32_t X_pos,
    uint32_t X_neg
) {
    uint32_t t1 = lop3<0xCA>(P, X_pos, SWAR_ZERO_BIAS);
    return lop3<0xCA>(N, X_neg, t1);
}

// 2段目: 8bit x 4レーン累積器 (acc_even, acc_odd) を int32_t Y[8] へ回収してリセット
__device__ __forceinline__ void swar_flush_u8_to_i32(
    uint32_t& acc_even,
    uint32_t& acc_odd,
    int32_t Y[8]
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

template <bool OUTPUT_INT>
__global__ void swar_gemv_modeB_kernel(
    const uint2* __restrict__ W_packed_b, // [K_blocks4, num_row_blocks]
    const uint32_t* __restrict__ X_pos,   // [K]
    const uint32_t* __restrict__ X_neg,   // [K]
    const float* __restrict__ alpha_x,    // [1]
    const float* __restrict__ w_scales,   // [M]
    float* __restrict__ Y_f32,            // [M]
    int32_t* __restrict__ Y_i32,          // [M]
    int M,
    int K,
    int num_row_blocks
) {
    __shared__ uint32_t smem_X_pos[SWAR_TILE_K];
    __shared__ uint32_t smem_X_neg[SWAR_TILE_K];

    int tid = threadIdx.x;
    int b   = blockIdx.x * SWAR_BLOCK_THREADS + tid;
    bool valid_block = (b < num_row_blocks);

    int32_t Y[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k_base = 0; k_base < K; k_base += SWAR_TILE_K) {
        int tile_len = K - k_base;
        if (tile_len > SWAR_TILE_K) tile_len = SWAR_TILE_K;

        // タイル内ロード (K が 4 の倍数でない場合でも端数を 0x44444444 で埋める)
        int tile_len_pad4 = (tile_len + 3) & ~3;
        for (int i = tid; i < tile_len_pad4; i += SWAR_BLOCK_THREADS) {
            if (i < tile_len) {
                smem_X_pos[i] = X_pos[k_base + i];
                smem_X_neg[i] = X_neg[k_base + i];
            } else {
                smem_X_pos[i] = SWAR_ZERO_BIAS;
                smem_X_neg[i] = SWAR_ZERO_BIAS;
            }
        }
        __syncthreads();

        if (valid_block) {
            uint32_t acc_even = 0u;
            uint32_t acc_odd  = 0u;
            int k4_base = k_base >> 2;
            int num_k4  = tile_len_pad4 >> 2;

            // 8bit レーンは最大 255、2ステップあたり最大増加 14 -> 18回 (36ステップ = 9回のk4) まで安全
            // ここでは切りよく 8回の k4 (= 32ステップ = 16回の中間加算, 最大 14*16 = 224 <= 255) ごとに回収
            int flush_counter = 0;

            for (int q = 0; q < num_k4; ++q) {
                uint2 w = W_packed_b[(k4_base + q) * num_row_blocks + b];
                uint32_t wp = w.x;
                uint32_t wn = w.y;
                int tk = q << 2;

                // --- 前半 2 ステップ (tk+0, tk+1) ---
                {
                    uint32_t P0 = expand_u8_to_4bit_mask(wp & 0xFFu);
                    uint32_t N0 = expand_u8_to_4bit_mask(wn & 0xFFu);
                    uint32_t A  = swar_select_lop3(P0, N0, smem_X_pos[tk + 0], smem_X_neg[tk + 0]);

                    uint32_t P1 = expand_u8_to_4bit_mask((wp >> 8) & 0xFFu);
                    uint32_t N1 = expand_u8_to_4bit_mask((wn >> 8) & 0xFFu);
                    A += swar_select_lop3(P1, N1, smem_X_pos[tk + 1], smem_X_neg[tk + 1]);

                    // 1段目回収 (4bit x 8 -> 8bit x 4 x 2本)
                    acc_even += (A & SWAR_MASK_EVEN);
                    acc_odd  += ((A >> 4) & SWAR_MASK_EVEN);
                }

                // --- 後半 2 ステップ (tk+2, tk+3) ---
                {
                    uint32_t P2 = expand_u8_to_4bit_mask((wp >> 16) & 0xFFu);
                    uint32_t N2 = expand_u8_to_4bit_mask((wn >> 16) & 0xFFu);
                    uint32_t A  = swar_select_lop3(P2, N2, smem_X_pos[tk + 2], smem_X_neg[tk + 2]);

                    uint32_t P3 = expand_u8_to_4bit_mask((wp >> 24) & 0xFFu);
                    uint32_t N3 = expand_u8_to_4bit_mask((wn >> 24) & 0xFFu);
                    A += swar_select_lop3(P3, N3, smem_X_pos[tk + 3], smem_X_neg[tk + 3]);

                    acc_even += (A & SWAR_MASK_EVEN);
                    acc_odd  += ((A >> 4) & SWAR_MASK_EVEN);
                }

                flush_counter++;
                if (flush_counter == 8) {
                    swar_flush_u8_to_i32(acc_even, acc_odd, Y);
                    flush_counter = 0;
                }
            }

            if (flush_counter > 0) {
                swar_flush_u8_to_i32(acc_even, acc_odd, Y);
            }
        }
        __syncthreads();
    }

    if (valid_block) {
        // K が 4 の倍数でない場合はパディング分にも SWAR_ZERO_BIAS (4) が足されているため K_pad4 で補正
        int K_pad4 = (K + 3) & ~3;
        int32_t total_bias = SWAR_BIAS_PER_STEP * K_pad4;
        float ax = OUTPUT_INT ? 1.0f : alpha_x[0];
        int row_base = b * 8;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int row = row_base + i;
            if (row < M) {
                int32_t dot_i32 = Y[i] - total_bias;
                if constexpr (OUTPUT_INT) {
                    Y_i32[row] = dot_i32;
                } else {
                    Y_f32[row] = static_cast<float>(dot_i32) * (ax * w_scales[row]);
                }
            }
        }
    }
}

extern "C" {

int swar_gemv_modeB_f32(
    const uint32_t* d_w_packed_b,
    const uint32_t* d_x_pos,
    const uint32_t* d_x_neg,
    const float* d_alpha_x,
    const float* d_w_scales,
    float* d_y,
    int M,
    int K
) {
    int num_row_blocks = (M + 7) / 8;
    int grid = (num_row_blocks + SWAR_BLOCK_THREADS - 1) / SWAR_BLOCK_THREADS;
    swar_gemv_modeB_kernel<false><<<grid, SWAR_BLOCK_THREADS>>>(
        reinterpret_cast<const uint2*>(d_w_packed_b),
        d_x_pos,
        d_x_neg,
        d_alpha_x,
        d_w_scales,
        d_y,
        nullptr,
        M,
        K,
        num_row_blocks
    );
    return static_cast<int>(cudaGetLastError());
}

int swar_gemv_modeB_i32(
    const uint32_t* d_w_packed_b,
    const uint32_t* d_x_pos,
    const uint32_t* d_x_neg,
    int32_t* d_y_int,
    int M,
    int K
) {
    int num_row_blocks = (M + 7) / 8;
    int grid = (num_row_blocks + SWAR_BLOCK_THREADS - 1) / SWAR_BLOCK_THREADS;
    swar_gemv_modeB_kernel<true><<<grid, SWAR_BLOCK_THREADS>>>(
        reinterpret_cast<const uint2*>(d_w_packed_b),
        d_x_pos,
        d_x_neg,
        nullptr,
        nullptr,
        nullptr,
        d_y_int,
        M,
        K,
        num_row_blocks
    );
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"

// ---------------------------------------------------------------------------
// Phase 2 最適化版: Mode B + Split-K (全56 SM 稼働) + SMEM 256-entry expand 選択可能
// ---------------------------------------------------------------------------
template <bool USE_SMEM_EXPAND>
__global__ void swar_gemv_modeB_splitk_kernel(
    const uint2* __restrict__ W_packed_b, // [K_blocks4, num_row_blocks]
    const uint32_t* __restrict__ X_pos,   // [K]
    const uint32_t* __restrict__ X_neg,   // [K]
    const float* __restrict__ alpha_x,    // [1]
    const float* __restrict__ w_scales,   // [M]
    float* __restrict__ Y_f32,            // [M] (事前に 0 初期化済み, atomicAdd で合算)
    int M,
    int K,
    int num_row_blocks,
    int k4_per_split
) {
    __shared__ uint32_t smem_X_pos[SWAR_TILE_K];
    __shared__ uint32_t smem_X_neg[SWAR_TILE_K];
    __shared__ uint32_t smem_expand[USE_SMEM_EXPAND ? 256 : 1];

    int tid = threadIdx.x;
    int b   = blockIdx.x * SWAR_BLOCK_THREADS + tid;
    int sk  = blockIdx.y;
    bool valid_block = (b < num_row_blocks);

    if constexpr (USE_SMEM_EXPAND) {
        for (int i = tid; i < 256; i += SWAR_BLOCK_THREADS) {
            smem_expand[i] = expand_u8_to_4bit_mask(static_cast<uint32_t>(i));
        }
        __syncthreads();
    }

    int total_k4 = (K + 3) >> 2;
    int k4_start = sk * k4_per_split;
    if (k4_start >= total_k4) return;
    int k4_end = k4_start + k4_per_split;
    if (k4_end > total_k4) k4_end = total_k4;

    int32_t Y[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int k4_tile = SWAR_TILE_K >> 2; // 64 (256要素)

    for (int k4_base = k4_start; k4_base < k4_end; k4_base += k4_tile) {
        int num_k4 = k4_end - k4_base;
        if (num_k4 > k4_tile) num_k4 = k4_tile;
        int tile_elems = num_k4 << 2;
        int k_base = k4_base << 2;

        for (int i = tid; i < tile_elems; i += SWAR_BLOCK_THREADS) {
            int k_idx = k_base + i;
            if (k_idx < K) {
                smem_X_pos[i] = X_pos[k_idx];
                smem_X_neg[i] = X_neg[k_idx];
            } else {
                smem_X_pos[i] = SWAR_ZERO_BIAS;
                smem_X_neg[i] = SWAR_ZERO_BIAS;
            }
        }
        __syncthreads();

        if (valid_block) {
            uint32_t acc_even = 0u;
            uint32_t acc_odd  = 0u;
            int flush_counter = 0;

            for (int q = 0; q < num_k4; ++q) {
                uint2 w = W_packed_b[(k4_base + q) * num_row_blocks + b];
                uint32_t wp = w.x;
                uint32_t wn = w.y;
                int tk = q << 2;

                auto get_mask = [&](uint32_t b8) __attribute__((always_inline)) -> uint32_t {
                    if constexpr (USE_SMEM_EXPAND) {
                        return smem_expand[b8];
                    } else {
                        return expand_u8_to_4bit_mask(b8);
                    }
                };

                // 前半 2 ステップ
                {
                    uint32_t P0 = get_mask(wp & 0xFFu);
                    uint32_t N0 = get_mask(wn & 0xFFu);
                    uint32_t A  = swar_select_lop3(P0, N0, smem_X_pos[tk + 0], smem_X_neg[tk + 0]);

                    uint32_t P1 = get_mask((wp >> 8) & 0xFFu);
                    uint32_t N1 = get_mask((wn >> 8) & 0xFFu);
                    A += swar_select_lop3(P1, N1, smem_X_pos[tk + 1], smem_X_neg[tk + 1]);

                    acc_even += (A & SWAR_MASK_EVEN);
                    acc_odd  += ((A >> 4) & SWAR_MASK_EVEN);
                }

                // 後半 2 ステップ
                {
                    uint32_t P2 = get_mask((wp >> 16) & 0xFFu);
                    uint32_t N2 = get_mask((wn >> 16) & 0xFFu);
                    uint32_t A  = swar_select_lop3(P2, N2, smem_X_pos[tk + 2], smem_X_neg[tk + 2]);

                    uint32_t P3 = get_mask((wp >> 24) & 0xFFu);
                    uint32_t N3 = get_mask((wn >> 24) & 0xFFu);
                    A += swar_select_lop3(P3, N3, smem_X_pos[tk + 3], smem_X_neg[tk + 3]);

                    acc_even += (A & SWAR_MASK_EVEN);
                    acc_odd  += ((A >> 4) & SWAR_MASK_EVEN);
                }

                flush_counter++;
                if (flush_counter == 8) {
                    swar_flush_u8_to_i32(acc_even, acc_odd, Y);
                    flush_counter = 0;
                }
            }

            if (flush_counter > 0) {
                swar_flush_u8_to_i32(acc_even, acc_odd, Y);
            }
        }
        __syncthreads();
    }

    if (valid_block) {
        int my_steps = (k4_end - k4_start) << 2;
        int32_t local_bias = SWAR_BIAS_PER_STEP * my_steps;
        float ax = alpha_x[0];
        int row_base = b * 8;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int row = row_base + i;
            if (row < M) {
                float partial = static_cast<float>(Y[i] - local_bias) * (ax * w_scales[row]);
                if (gridDim.y == 1) {
                    Y_f32[row] = partial;
                } else {
                    atomicAdd(&Y_f32[row], partial);
                }
            }
        }
    }
}

extern "C" int swar_gemv_modeB_splitk_f32(
    const uint32_t* d_w_packed_b,
    const uint32_t* d_x_pos,
    const uint32_t* d_x_neg,
    const float* d_alpha_x,
    const float* d_w_scales,
    float* d_y,
    int M,
    int K,
    int split_k,
    int use_smem_expand
) {
    int num_row_blocks = (M + 7) / 8;
    int grid_x = (num_row_blocks + SWAR_BLOCK_THREADS - 1) / SWAR_BLOCK_THREADS;
    int total_k4 = (K + 3) >> 2;

    if (split_k <= 0) {
        // P100 (56 SM, 40 regs/thread -> 最大 12 Blocks/SM = 672 Blocks) に対し
        // 高 Occupancy (8 Blocks/SM = 448 Blocks) を狙う自動 Split-K
        int target_blocks = 448;
        split_k = (target_blocks + grid_x - 1) / grid_x;
        if (split_k < 1) split_k = 1;
        if (split_k > 64) split_k = 64;
        if (split_k > total_k4) split_k = total_k4;
    }

    int k4_per_split = (total_k4 + split_k - 1) / split_k;
    int actual_split_k = (total_k4 + k4_per_split - 1) / k4_per_split;

    if (actual_split_k > 1) {
        cudaError_t err = cudaMemsetAsync(d_y, 0, static_cast<size_t>(M) * sizeof(float));
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    dim3 grid(grid_x, actual_split_k);
    if (use_smem_expand) {
        swar_gemv_modeB_splitk_kernel<true><<<grid, SWAR_BLOCK_THREADS>>>(
            reinterpret_cast<const uint2*>(d_w_packed_b),
            d_x_pos, d_x_neg, d_alpha_x, d_w_scales, d_y,
            M, K, num_row_blocks, k4_per_split
        );
    } else {
        swar_gemv_modeB_splitk_kernel<false><<<grid, SWAR_BLOCK_THREADS>>>(
            reinterpret_cast<const uint2*>(d_w_packed_b),
            d_x_pos, d_x_neg, d_alpha_x, d_w_scales, d_y,
            M, K, num_row_blocks, k4_per_split
        );
    }
    return static_cast<int>(cudaGetLastError());
}
