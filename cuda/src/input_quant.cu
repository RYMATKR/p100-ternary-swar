#include "ffi_api.h"
#include "swar_common.cuh"
#include <math.h>
#include <string.h>

cudaStream_t g_swar_stream = nullptr;
cudaStream_t g_aux_stream  = nullptr;
static cudaEvent_t g_ev_fork = nullptr;
static cudaEvent_t g_ev_join = nullptr;

// ---------------------------------------------------------------------------
// CUDA ユーティリティ & CUDA Graph FFI 実装
// ---------------------------------------------------------------------------
extern "C" {

int swar_cuda_malloc(void** ptr, size_t bytes) {
    return static_cast<int>(cudaMalloc(ptr, bytes));
}

int swar_cuda_free(void* ptr) {
    return static_cast<int>(cudaFree(ptr));
}

int swar_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    return static_cast<int>(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

int swar_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes) {
    return static_cast<int>(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, g_swar_stream));
}

int swar_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    return static_cast<int>(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

int swar_cuda_memcpy_d2h_async(void* dst, const void* src, size_t bytes) {
    return static_cast<int>(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, g_swar_stream));
}

int swar_cuda_sync(void) {
    if (g_swar_stream) {
        return static_cast<int>(cudaStreamSynchronize(g_swar_stream));
    }
    return static_cast<int>(cudaDeviceSynchronize());
}

int swar_stream_init(void) {
    if (!g_swar_stream) {
        cudaError_t err = cudaStreamCreateWithFlags(&g_swar_stream, cudaStreamNonBlocking);
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    if (!g_aux_stream) {
        cudaError_t err = cudaStreamCreateWithFlags(&g_aux_stream, cudaStreamNonBlocking);
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    if (!g_ev_fork) {
        cudaError_t err = cudaEventCreateWithFlags(&g_ev_fork, cudaEventDisableTiming);
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    if (!g_ev_join) {
        cudaError_t err = cudaEventCreateWithFlags(&g_ev_join, cudaEventDisableTiming);
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    return 0;
}

int swar_aux_fork(void) {
    cudaError_t err = cudaEventRecord(g_ev_fork, g_swar_stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    return static_cast<int>(cudaStreamWaitEvent(g_aux_stream, g_ev_fork, 0));
}

int swar_aux_join(void) {
    cudaError_t err = cudaEventRecord(g_ev_join, g_aux_stream);
    if (err != cudaSuccess) return static_cast<int>(err);
    return static_cast<int>(cudaStreamWaitEvent(g_swar_stream, g_ev_join, 0));
}

int swar_graph_begin_capture(void) {
    if (!g_swar_stream) {
        int rc = swar_stream_init();
        if (rc != 0) return rc;
    }
    return static_cast<int>(cudaStreamBeginCapture(g_swar_stream, cudaStreamCaptureModeGlobal));
}

int swar_graph_end_capture(void** out_graph_exec) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(g_swar_stream, &graph);
    if (err != cudaSuccess) return static_cast<int>(err);
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) return static_cast<int>(err);
    *out_graph_exec = static_cast<void*>(exec);
    return 0;
}

int swar_graph_launch(void* graph_exec) {
    return static_cast<int>(cudaGraphLaunch(static_cast<cudaGraphExec_t>(graph_exec), g_swar_stream));
}

int swar_graph_destroy(void* graph_exec) {
    if (graph_exec) {
        return static_cast<int>(cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(graph_exec)));
    }
    return 0;
}

int swar_cuda_device_info(char* name_buf, int name_len, int* cc_major, int* cc_minor, int* sm_count) {
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    if (name_buf && name_len > 0) {
        strncpy(name_buf, prop.name, static_cast<size_t>(name_len - 1));
        name_buf[name_len - 1] = '\0';
    }
    if (cc_major) *cc_major = prop.major;
    if (cc_minor) *cc_minor = prop.minor;
    if (sm_count) *sm_count = prop.multiProcessorCount;
    return 0;
}

} // extern "C"

// ---------------------------------------------------------------------------
// 入力ベクトル X (FP32) の 3bit 動的量子化 & SWAR ブロードキャスト生成カーネル
// 1ブロック (256スレッド) で absmax 計算と全要素量子化を 1 カーネル起動で完結
// ---------------------------------------------------------------------------
__global__ void quantize_input_3bit_kernel(
    const float* __restrict__ X,
    uint32_t* __restrict__ X_pos,
    uint32_t* __restrict__ X_neg,
    float* __restrict__ out_alpha_x,
    int K
) {
    __shared__ float smem_max[256];
    int tid = threadIdx.x;

    // 1. スレッドごとのローカル absmax を計算
    float local_max = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        float v = fabsf(X[k]);
        if (v > local_max) local_max = v;
    }
    smem_max[tid] = local_max;
    __syncthreads();

    // 2. 共有メモリ上でブロックリダクション
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (smem_max[tid + stride] > smem_max[tid]) {
                smem_max[tid] = smem_max[tid + stride];
            }
        }
        __syncthreads();
    }

    float max_val = smem_max[0];
    float alpha = (max_val > 0.0f) ? (max_val / 3.0f) : 0.0f;
    float inv_alpha = (max_val > 0.0f) ? (3.0f / max_val) : 0.0f;

    if (tid == 0) {
        out_alpha_x[0] = alpha;
    }

    // 3. 各要素を q_k ∈ [-3, +3] に丸め、バイアス B=4 を加えて 8 レーンにブロードキャスト
    for (int k = tid; k < K; k += blockDim.x) {
        int q = 0;
        if (max_val > 0.0f) {
            float scaled = X[k] * inv_alpha;
            int r = static_cast<int>(roundf(scaled));
            if (r > 3) r = 3;
            if (r < -3) r = -3;
            q = r;
        }
        uint32_t up = static_cast<uint32_t>(q + SWAR_BIAS_PER_STEP);
        uint32_t un = static_cast<uint32_t>(-q + SWAR_BIAS_PER_STEP);
        X_pos[k] = up * SWAR_BROADCAST_ONES;
        X_neg[k] = un * SWAR_BROADCAST_ONES;
    }
}

extern "C" int swar_quantize_input_3bit(
    const float* d_x,
    uint32_t* d_x_pos,
    uint32_t* d_x_neg,
    float* d_alpha_x,
    int K
) {
    quantize_input_3bit_kernel<<<1, 256>>>(d_x, d_x_pos, d_x_neg, d_alpha_x, K);
    return static_cast<int>(cudaGetLastError());
}
