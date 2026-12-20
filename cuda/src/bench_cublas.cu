#include "ffi_api.h"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

extern "C" {

int swar_bench_cublas_sgemm_ms(int M, int K, int warmup, int iters, float* out_ms) {
    cublasHandle_t handle;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) return -1;

    float *d_A = nullptr, *d_x = nullptr, *d_y = nullptr;
    if (cudaMalloc(&d_A, static_cast<size_t>(M) * K * sizeof(float)) != cudaSuccess) return -2;
    if (cudaMalloc(&d_x, static_cast<size_t>(K) * sizeof(float)) != cudaSuccess) return -3;
    if (cudaMalloc(&d_y, static_cast<size_t>(M) * sizeof(float)) != cudaSuccess) return -4;
    cudaMemset(d_A, 0, static_cast<size_t>(M) * K * sizeof(float));
    cudaMemset(d_x, 0, static_cast<size_t>(K) * sizeof(float));

    const float alpha = 1.0f;
    const float beta  = 0.0f;

    // Column-Major M x K に対して y = A * x (GEMV)
    for (int i = 0; i < warmup; ++i) {
        cublasSgemv(handle, CUBLAS_OP_N, M, K, &alpha, d_A, M, d_x, 1, &beta, d_y, 1);
    }
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i) {
        cublasSgemv(handle, CUBLAS_OP_N, M, K, &alpha, d_A, M, d_x, 1, &beta, d_y, 1);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    *out_ms = ms / static_cast<float>(iters);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_A);
    cudaFree(d_x);
    cudaFree(d_y);
    cublasDestroy(handle);
    return 0;
}

int swar_bench_cublas_hgemm_ms(int M, int K, int warmup, int iters, float* out_ms) {
    cublasHandle_t handle;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) return -1;

    __half *d_A = nullptr, *d_x = nullptr, *d_y = nullptr;
    if (cudaMalloc(&d_A, static_cast<size_t>(M) * K * sizeof(__half)) != cudaSuccess) return -2;
    if (cudaMalloc(&d_x, static_cast<size_t>(K) * sizeof(__half)) != cudaSuccess) return -3;
    if (cudaMalloc(&d_y, static_cast<size_t>(M) * sizeof(__half)) != cudaSuccess) return -4;
    cudaMemset(d_A, 0, static_cast<size_t>(M) * K * sizeof(__half));
    cudaMemset(d_x, 0, static_cast<size_t>(K) * sizeof(__half));

    const __half alpha = __float2half(1.0f);
    const __half beta  = __float2half(0.0f);

    // P100 ネイティブ FP16 (cublasHgemm, N=1)
    for (int i = 0; i < warmup; ++i) {
        cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, 1, K, &alpha, d_A, M, d_x, K, &beta, d_y, M);
    }
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i) {
        cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, 1, K, &alpha, d_A, M, d_x, K, &beta, d_y, M);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    *out_ms = ms / static_cast<float>(iters);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_A);
    cudaFree(d_x);
    cudaFree(d_y);
    cublasDestroy(handle);
    return 0;
}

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
) {
    for (int i = 0; i < warmup; ++i) {
        int rc = swar_gemv_modeA_f32(d_w_packed, d_x_pos, d_x_neg, d_alpha_x, d_w_scales, d_y, M, K);
        if (rc != 0) return rc;
    }
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i) {
        swar_gemv_modeA_f32(d_w_packed, d_x_pos, d_x_neg, d_alpha_x, d_w_scales, d_y, M, K);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    *out_ms = ms / static_cast<float>(iters);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
}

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
) {
    for (int i = 0; i < warmup; ++i) {
        int rc = swar_gemv_modeB_splitk_f32(
            d_w_packed_b, d_x_pos, d_x_neg, d_alpha_x, d_w_scales, d_y,
            M, K, split_k, use_smem_expand
        );
        if (rc != 0) return rc;
    }
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i) {
        swar_gemv_modeB_splitk_f32(
            d_w_packed_b, d_x_pos, d_x_neg, d_alpha_x, d_w_scales, d_y,
            M, K, split_k, use_smem_expand
        );
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    *out_ms = ms / static_cast<float>(iters);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
}

} // extern "C"
