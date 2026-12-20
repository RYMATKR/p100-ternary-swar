#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// CUDA Graph キャプチャ対応の共有ストリーム & 並列 DAG 用補助ストリーム
extern cudaStream_t g_swar_stream;
extern cudaStream_t g_aux_stream;

// 8レーン SWAR (4bit x 8レーン = 32bit) 定数定義
constexpr uint32_t SWAR_BROADCAST_ONES = 0x11111111u;
constexpr uint32_t SWAR_ZERO_BIAS      = 0x44444444u; // B = 4 を全8レーンに配置
constexpr uint32_t SWAR_MASK_EVEN      = 0x0F0F0F0Fu; // 偶数レーン (0, 2, 4, 6)
constexpr uint32_t SWAR_MASK_ODD       = 0xF0F0F0F0u; // 奇数レーン (1, 3, 5, 7)
constexpr int      SWAR_BIAS_PER_STEP  = 4;
constexpr int      SWAR_TILE_K         = 256;
constexpr int      SWAR_BLOCK_THREADS  = 128;         // 128スレッド x 8行 = 1024出力行/Block

// 8レーン分の 4bit 値を本命 int32_t 累積器 Y[8] へ回収して A をリセット
__device__ __forceinline__ void swar_flush_to_i32(uint32_t& A, int32_t Y[8]) {
    uint32_t even = A & SWAR_MASK_EVEN;
    uint32_t odd  = A & SWAR_MASK_ODD;

    Y[0] += static_cast<int32_t>((even >>  0) & 0x0Fu);
    Y[1] += static_cast<int32_t>((odd  >>  4) & 0x0Fu);
    Y[2] += static_cast<int32_t>((even >>  8) & 0x0Fu);
    Y[3] += static_cast<int32_t>((odd  >> 12) & 0x0Fu);
    Y[4] += static_cast<int32_t>((even >> 16) & 0x0Fu);
    Y[5] += static_cast<int32_t>((odd  >> 20) & 0x0Fu);
    Y[6] += static_cast<int32_t>((even >> 24) & 0x0Fu);
    Y[7] += static_cast<int32_t>((odd  >> 28) & 0x0Fu);

    A = 0u;
}

// Pascal (sm_60) PTX LOP3.LUT ヘルパ (Phase 2 でも共用)
// Truth table:
//   a = 0xF0, b = 0xCC, c = 0xAA
template <int LUT>
__device__ __forceinline__ uint32_t lop3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(d) : "r"(a), "r"(b), "r"(c), "n"(LUT));
    return d;
}
