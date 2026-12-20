#include "ffi_api.h"
#include "swar_common.cuh"

// ---------------------------------------------------------------------------
// Phase 1: Mode A (uint2 事前展開マスク, 1.0 Byte/param) 8レーン SWAR GEMV
// 仕様書 2.2〜2.4 節に厳密準拠したベースラインカーネル
// ---------------------------------------------------------------------------
template <bool OUTPUT_INT>
__global__ void swar_gemv_modeA_kernel(
    const uint2* __restrict__ W_packed, // Column-Major: [K, num_row_blocks]
    const uint32_t* __restrict__ X_pos, // [K]
    const uint32_t* __restrict__ X_neg, // [K]
    const float* __restrict__ alpha_x,  // [1] (OUTPUT_INT == false 時のみ参照)
    const float* __restrict__ w_scales, // [M] (OUTPUT_INT == false 時のみ参照)
    float* __restrict__ Y_f32,          // [M]
    int32_t* __restrict__ Y_i32,        // [M]
    int M,
    int K,
    int num_row_blocks
) {
    __shared__ uint32_t smem_X_pos[SWAR_TILE_K];
    __shared__ uint32_t smem_X_neg[SWAR_TILE_K];

    int tid = threadIdx.x;
    int b   = blockIdx.x * SWAR_BLOCK_THREADS + tid; // 担当行ブロック (8行分)
    bool valid_block = (b < num_row_blocks);

    int32_t Y[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    // K 次元を TILE_K (256) ごとにスライド
    for (int k_base = 0; k_base < K; k_base += SWAR_TILE_K) {
        int tile_len = K - k_base;
        if (tile_len > SWAR_TILE_K) tile_len = SWAR_TILE_K;

        // Step A: 128 スレッドが協調して 256 要素の X_pos, X_neg を SMEM へロード
        for (int i = tid; i < tile_len; i += SWAR_BLOCK_THREADS) {
            smem_X_pos[i] = X_pos[k_base + i];
            smem_X_neg[i] = X_neg[k_base + i];
        }
        __syncthreads();

        // Step B & C: SWAR 論理選択 + 2ステップごとのキャリー回収 (N_acc = 2)
        if (valid_block) {
            uint32_t A = 0u;
            int tk = 0;
            int pair_end = tile_len & ~1; // 2の倍数部分

            for (; tk < pair_end; tk += 2) {
                // ステップ 1
                {
                    uint2 w = W_packed[(k_base + tk) * num_row_blocks + b];
                    uint32_t P = w.x;
                    uint32_t N = w.y;
                    uint32_t Vk = (P & smem_X_pos[tk])
                                | (N & smem_X_neg[tk])
                                | (~(P | N) & SWAR_ZERO_BIAS);
                    A += Vk;
                }
                // ステップ 2 (最大値 7 + 7 = 14 <= 15 なので隣接レーンへの桁溢れゼロ)
                {
                    uint2 w = W_packed[(k_base + tk + 1) * num_row_blocks + b];
                    uint32_t P = w.x;
                    uint32_t N = w.y;
                    uint32_t Vk = (P & smem_X_pos[tk + 1])
                                | (N & smem_X_neg[tk + 1])
                                | (~(P | N) & SWAR_ZERO_BIAS);
                    A += Vk;
                }
                // 定期キャリー回収 (Unpack & Flush)
                swar_flush_to_i32(A, Y);
            }

            // K が奇数の場合の端数 1 ステップ
            if (tk < tile_len) {
                uint2 w = W_packed[(k_base + tk) * num_row_blocks + b];
                uint32_t P = w.x;
                uint32_t N = w.y;
                uint32_t Vk = (P & smem_X_pos[tk])
                            | (N & smem_X_neg[tk])
                            | (~(P | N) & SWAR_ZERO_BIAS);
                A += Vk;
                swar_flush_to_i32(A, Y);
            }
        }
        __syncthreads();
    }

    // Step D: バイアス除去 (-4K) および出力
    if (valid_block) {
        int32_t total_bias = SWAR_BIAS_PER_STEP * K;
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

int swar_gemv_modeA_f32(
    const uint32_t* d_w_packed,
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
    swar_gemv_modeA_kernel<false><<<grid, SWAR_BLOCK_THREADS>>>(
        reinterpret_cast<const uint2*>(d_w_packed),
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

int swar_gemv_modeA_i32(
    const uint32_t* d_w_packed,
    const uint32_t* d_x_pos,
    const uint32_t* d_x_neg,
    int32_t* d_y_int,
    int M,
    int K
) {
    int num_row_blocks = (M + 7) / 8;
    int grid = (num_row_blocks + SWAR_BLOCK_THREADS - 1) / SWAR_BLOCK_THREADS;
    swar_gemv_modeA_kernel<true><<<grid, SWAR_BLOCK_THREADS>>>(
        reinterpret_cast<const uint2*>(d_w_packed),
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
