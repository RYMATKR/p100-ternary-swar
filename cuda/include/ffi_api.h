#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// CUDA メモリ・同期ユーティリティ
int swar_cuda_malloc(void** ptr, size_t bytes);
int swar_cuda_free(void* ptr);
int swar_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes);
int swar_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes);
int swar_cuda_sync(void);
int swar_cuda_device_info(char* name_buf, int name_len, int* cc_major, int* cc_minor, int* sm_count);

// 入力 X (FP32) を 3bit [-3, +3] に動的量子化し、SWAR ブロードキャスト配列 X_pos / X_neg を生成
// out_alpha_x はホスト側へ返すかデバイス上の float[1] に書き込む
int swar_quantize_input_3bit(
    const float* d_x,
    uint32_t* d_x_pos,
    uint32_t* d_x_neg,
    float* d_alpha_x,
    int K
);

// Phase 1: Mode A (uint2 事前展開マスク) 8レーン SWAR GEMV (FP32出力版)
int swar_gemv_modeA_f32(
    const uint32_t* d_w_packed, // uint2 配列 [K * (M/8)] (uint32_t としては 2*K*(M/8) 個)
    const uint32_t* d_x_pos,    // [K]
    const uint32_t* d_x_neg,    // [K]
    const float* d_alpha_x,     // [1]
    const float* d_w_scales,    // [M]
    float* d_y,                 // [M]
    int M,
    int K
);

// Phase 1: Mode A 厳密整数内積出力版（ビット単位の正当性テスト用）
int swar_gemv_modeA_i32(
    const uint32_t* d_w_packed,
    const uint32_t* d_x_pos,
    const uint32_t* d_x_neg,
    int32_t* d_y_int,           // [M]
    int M,
    int K
);

// Phase 2: Mode B (2bit/param 極限圧縮 + LOP3.LUT + 2段SWAR回収) GEMV (FP32出力版)
// d_w_packed_b は Column-Major [K_blocks4, num_row_blocks] の uint2 配列 (0.25 Byte/param)
int swar_gemv_modeB_f32(
    const uint32_t* d_w_packed_b,
    const uint32_t* d_x_pos,
    const uint32_t* d_x_neg,
    const float* d_alpha_x,
    const float* d_w_scales,
    float* d_y,
    int M,
    int K
);

// Phase 2: Mode B 厳密整数内積出力版
int swar_gemv_modeB_i32(
    const uint32_t* d_w_packed_b,
    const uint32_t* d_x_pos,
    const uint32_t* d_x_neg,
    int32_t* d_y_int,
    int M,
    int K
);

// Phase 2: Mode B Split-K + SMEM-expand 最適化版 (P100 全56 SM 稼働)
// split_k <= 0 の場合は SM 数 (56) から自動で最適分割数を決定
int swar_gemv_modeB_splitk_f32(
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
);

// Phase 3: ベンチマーク用 cuBLAS (FP32 / FP16) & CUDA Event タイマー
int swar_bench_cublas_sgemm_ms(int M, int K, int warmup, int iters, float* out_ms);
int swar_bench_cublas_hgemm_ms(int M, int K, int warmup, int iters, float* out_ms);
int swar_bench_modeA_ms(
    const uint32_t* d_w_packed,
    const uint32_t* d_x_pos,
    const uint32_t* d_x_neg,
    const float* d_alpha_x,
    const float* d_w_scales,
    float* d_y,
    int M,
    int K,
    int warmup,
    int iters,
    float* out_ms
);
int swar_bench_modeB_ms(
    const uint32_t* d_w_packed_b,
    const uint32_t* d_x_pos,
    const uint32_t* d_x_neg,
    const float* d_alpha_x,
    const float* d_w_scales,
    float* d_y,
    int M,
    int K,
    int split_k,
    int use_smem_expand,
    int warmup,
    int iters,
    float* out_ms
);

// Phase 4: Group-128 (Bonsai PQ2_0) 対応 SWAR & 入力ビット幅 DSE
int swar_quantize_input_g128_1plane(
    const float* d_x, uint32_t* d_x_pos, uint32_t* d_x_neg, float* d_alpha_x_groups, int K
);
int swar_quantize_input_g128_2plane(
    const float* d_x,
    uint32_t* d_x_hi_pos, uint32_t* d_x_hi_neg,
    uint32_t* d_x_lo_pos, uint32_t* d_x_lo_neg,
    float* d_alpha_x_groups, int K
);
int swar_gemv_g128_1plane_f32(
    const uint32_t* d_w_packed_b, const uint16_t* d_w_scales,
    const uint32_t* d_x_pos, const uint32_t* d_x_neg, const float* d_alpha_x_groups,
    float* d_y, int M, int K, int split_k
);
int swar_gemv_g128_2plane_f32(
    const uint32_t* d_w_packed_b, const uint16_t* d_w_scales,
    const uint32_t* d_x_hi_pos, const uint32_t* d_x_hi_neg,
    const uint32_t* d_x_lo_pos, const uint32_t* d_x_lo_neg,
    const float* d_alpha_x_groups,
    float* d_y, int M, int K, int split_k
);
int swar_bench_g128_1plane_ms(
    const uint32_t* d_w_packed_b, const uint16_t* d_w_scales,
    const uint32_t* d_x_pos, const uint32_t* d_x_neg, const float* d_alpha_x_groups,
    float* d_y, int M, int K, int warmup, int iters, float* out_ms
);
int swar_bench_g128_2plane_ms(
    const uint32_t* d_w_packed_b, const uint16_t* d_w_scales,
    const uint32_t* d_x_hi_pos, const uint32_t* d_x_hi_neg,
    const uint32_t* d_x_lo_pos, const uint32_t* d_x_lo_neg,
    const float* d_alpha_x_groups,
    float* d_y, int M, int K, int warmup, int iters, float* out_ms
);

#ifdef __cplusplus
}
#endif
