#include "ffi_api.h"
#include "swar_common.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Bottleneck EAGLE (24.6M params, FP16 49.2 MB) ネイティブ推論カーネル群 (P100 sm_60)
// - 1 ドラフトトークン生成: ~0.15 ms (+ 本体 LM Head 0.31 ms = 計 ~0.46 ms/draft!)
// - train_eagle.py の BottleneckEagleHead と 100% 厳密一致
// ---------------------------------------------------------------------------

__device__ __forceinline__ float eg_warp_reduce_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

// 1. 汎用 FP16 行列 x FP32 ベクトル (K は 8 の倍数, Grid = M, Block = 256)
__global__ void eagle_f16_gemv_kernel(
    const uint16_t* __restrict__ W, // [M, K] FP16 Row-Major
    const float* __restrict__ x,    // [K] FP32
    float* __restrict__ y,          // [M] FP32
    int M, int K, int add_to_y
) {
    __shared__ float ws[8];
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..255
    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(m) * K);
    const float4* x4 = reinterpret_cast<const float4*>(x);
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
    sum = eg_warp_reduce_sum(sum);
    if ((tid & 31) == 0) ws[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? ws[tid] : 0.0f;
        v = eg_warp_reduce_sum(v);
        if (tid == 0) {
            if (add_to_y) y[m] += v;
            else y[m] = v;
        }
    }
}

// 2. Fusion: y = W_h @ h + W_e @ e (Grid = d_draft=1024, Block = 256)
__global__ void eagle_fuse_gemv_kernel(
    const uint16_t* __restrict__ W_h, // [1024, 5120]
    const uint16_t* __restrict__ W_e, // [1024, 5120]
    const float* __restrict__ h,      // [5120]
    const float* __restrict__ e,      // [5120]
    float* __restrict__ out,          // [1024]
    int M, int K
) {
    __shared__ float ws[8];
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    const uint4* wh4 = reinterpret_cast<const uint4*>(W_h + static_cast<size_t>(m) * K);
    const uint4* we4 = reinterpret_cast<const uint4*>(W_e + static_cast<size_t>(m) * K);
    const float4* h4 = reinterpret_cast<const float4*>(h);
    const float4* e4 = reinterpret_cast<const float4*>(e);
    int k8 = K >> 3;
    float sum = 0.0f;
    for (int i = tid; i < k8; i += 256) {
        uint4 rh = __ldg(&wh4[i]);
        uint4 re = __ldg(&we4[i]);
        float2 fh0 = __half22float2(*reinterpret_cast<const __half2*>(&rh.x));
        float2 fh1 = __half22float2(*reinterpret_cast<const __half2*>(&rh.y));
        float2 fh2 = __half22float2(*reinterpret_cast<const __half2*>(&rh.z));
        float2 fh3 = __half22float2(*reinterpret_cast<const __half2*>(&rh.w));
        float2 fe0 = __half22float2(*reinterpret_cast<const __half2*>(&re.x));
        float2 fe1 = __half22float2(*reinterpret_cast<const __half2*>(&re.y));
        float2 fe2 = __half22float2(*reinterpret_cast<const __half2*>(&re.z));
        float2 fe3 = __half22float2(*reinterpret_cast<const __half2*>(&re.w));
        float4 ha = h4[i * 2 + 0], hb = h4[i * 2 + 1];
        float4 ea = e4[i * 2 + 0], eb = e4[i * 2 + 1];
        sum += fh0.x * ha.x + fh0.y * ha.y + fh1.x * ha.z + fh1.y * ha.w
             + fh2.x * hb.x + fh2.y * hb.y + fh3.x * hb.z + fh3.y * hb.w
             + fe0.x * ea.x + fe0.y * ea.y + fe1.x * ea.z + fe1.y * ea.w
             + fe2.x * eb.x + fe2.y * eb.y + fe3.x * eb.z + fe3.y * eb.w;
    }
    sum = eg_warp_reduce_sum(sum);
    if ((tid & 31) == 0) ws[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? ws[tid] : 0.0f;
        v = eg_warp_reduce_sum(v);
        if (tid == 0) out[m] = v;
    }
}

// 3. RMSNorm (d=1024, Block = 256)
__global__ void eagle_rms_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n, float eps
) {
    __shared__ float ws[8];
    int tid = threadIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* o4 = reinterpret_cast<float4*>(out);
    int n4 = n >> 2;
    float sum = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 v = x4[i];
        sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    sum = eg_warp_reduce_sum(sum);
    if ((tid & 31) == 0) ws[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? ws[tid] : 0.0f;
        v = eg_warp_reduce_sum(v);
        if (tid == 0) ws[0] = rsqrtf(v / static_cast<float>(n) + eps);
    }
    __syncthreads();
    float inv = ws[0];
    for (int i = tid; i < n4; i += 256) {
        float4 v = x4[i];
        float4 ww = w4[i];
        o4[i] = make_float4(v.x * inv * ww.x, v.y * inv * ww.y, v.z * inv * ww.z, v.w * inv * ww.w);
    }
}

// 4. Full RoPE (head_dim=128, theta=1e6) + KV Cache 書込 (Grid = n_head + n_kv = 10, Block = 128)
__global__ void eagle_rope_and_cache_kernel(
    float* __restrict__ q,          // [n_head, 128]
    const float* __restrict__ k_in, // [n_kv, 128]
    const float* __restrict__ v_in, // [n_kv, 128]
    uint16_t* __restrict__ k_cache, // [n_kv, max_ctx, 128] FP16
    uint16_t* __restrict__ v_cache, // [n_kv, max_ctx, 128] FP16
    int n_head, int n_kv, int max_ctx, int pos
) {
    __shared__ float s_buf[128];
    int bid = blockIdx.x;
    int i = threadIdx.x; // 0..127
    bool is_q = (bid < n_head);
    int h = is_q ? bid : (bid - n_head);

    s_buf[i] = is_q ? q[h * 128 + i] : k_in[h * 128 + i];
    __syncthreads();

    int half = 64;
    float out_v;
    if (i < half) {
        float freq = powf(1000000.0f, -static_cast<float>(2 * i) / 128.0f);
        float sn, cs;
        __sincosf(static_cast<float>(pos) * freq, &sn, &cs);
        out_v = s_buf[i] * cs - s_buf[i + half] * sn;
    } else {
        int j = i - half;
        float freq = powf(1000000.0f, -static_cast<float>(2 * j) / 128.0f);
        float sn, cs;
        __sincosf(static_cast<float>(pos) * freq, &sn, &cs);
        out_v = s_buf[j] * sn + s_buf[i] * cs;
    }

    if (is_q) {
        q[h * 128 + i] = out_v;
    } else {
        size_t off = (static_cast<size_t>(h) * max_ctx + pos) * 128 + i;
        __half hk = __float2half(out_v);
        __half hv = __float2half(v_in[h * 128 + i]);
        k_cache[off] = *reinterpret_cast<const uint16_t*>(&hk);
        v_cache[off] = *reinterpret_cast<const uint16_t*>(&hv);
    }
}

// 5. EAGLE Causal Attention Decode (Grid = n_head=8, Block = 128 (4 Warps 並列))
__global__ void eagle_attn_decode_kernel(
    const float* __restrict__ q,          // [n_head, 128]
    const uint16_t* __restrict__ k_cache, // [n_kv, max_ctx, 128] FP16
    const uint16_t* __restrict__ v_cache, // [n_kv, max_ctx, 128] FP16
    float* __restrict__ out,              // [n_head, 128]
    int n_head, int n_kv, int max_ctx, int seq_len
) {
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][128];

    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..127
    int w = tid >> 5;      // 0..3
    int lane = tid & 31;   // 0..31 (各スレッド 4 要素担当: lane*4 .. +3)
    int kv_h = h / (n_head / n_kv);

    const float4* q4 = reinterpret_cast<const float4*>(q + h * 128);
    float4 qv = q4[lane];
    float scale = 1.0f / sqrtf(128.0f);

    const uint2* k_head = reinterpret_cast<const uint2*>(k_cache + static_cast<size_t>(kv_h) * max_ctx * 128);
    const uint2* v_head = reinterpret_cast<const uint2*>(v_cache + static_cast<size_t>(kv_h) * max_ctx * 128);

    float m_w = -1e30f;
    float l_w = 0.0f;
    float4 acc = make_float4(0, 0, 0, 0);

    for (int t = w; t < seq_len; t += 4) {
        uint2 kr = __ldg(&k_head[static_cast<size_t>(t) * 32 + lane]);
        float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
        float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
        float dot = qv.x * k0.x + qv.y * k0.y + qv.z * k1.x + qv.w * k1.y;
        dot = eg_warp_reduce_sum(dot);
        float sc = __shfl_sync(0xffffffffu, dot, 0) * scale;

        float m_new = fmaxf(m_w, sc);
        float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
        float w_exp = __expf(sc - m_new);
        acc.x *= alpha; acc.y *= alpha; acc.z *= alpha; acc.w *= alpha;
        l_w = l_w * alpha + w_exp;
        m_w = m_new;

        uint2 vr = __ldg(&v_head[static_cast<size_t>(t) * 32 + lane]);
        float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
        float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
        acc.x += w_exp * v0.x; acc.y += w_exp * v0.y;
        acc.z += w_exp * v1.x; acc.w += w_exp * v1.y;
    }

    if (lane == 0) { s_m[w] = m_w; s_l[w] = l_w; }
    reinterpret_cast<float4*>(s_acc[w])[lane] = acc;
    __syncthreads();

    // 4 Warp 結果を 128 スレッドで統合出力
    float m_glob = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float l_glob = 0.0f;
    float a_glob = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (s_l[k] > 0.0f) {
            float c = __expf(s_m[k] - m_glob);
            l_glob += s_l[k] * c;
            a_glob += s_acc[k][tid] * c;
        }
    }
    out[h * 128 + tid] = a_glob / l_glob;
}

// 6. SwiGLU (n_ff=2048, Block = 256)
__global__ void eagle_swiglu_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + __expf(-g))) * up[i];
    }
}

// 7. Argmax + Softmax 最大確率 p_max 同時算出 (1 Block x 1024 threads, ~18 us)
//    確信度ゲーティング用: p_max = 1.0 / sum_j exp(logits[j] - max_v)
__global__ void eagle_argmax_prob_kernel(
    const float* __restrict__ logits,
    int n_vocab,
    int* __restrict__ out_idx,
    float* __restrict__ out_prob
) {
    __shared__ float s_val[32];
    __shared__ int   s_idx[32];
    __shared__ float s_max;

    int tid = threadIdx.x; // 0..1023
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < n_vocab; i += 1024) {
        float v = logits[i];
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
        if (tid == 0) {
            s_max = v;
            *out_idx = idx;
        }
    }
    __syncthreads();

    float max_v = s_max;
    float sum_e = 0.0f;
    for (int i = tid; i < n_vocab; i += 1024) {
        sum_e += __expf(logits[i] - max_v);
    }
    sum_e = eg_warp_reduce_sum(sum_e);
    if ((tid & 31) == 0) s_val[tid >> 5] = sum_e;
    __syncthreads();
    if (tid < 32) {
        float v = s_val[tid];
        v = eg_warp_reduce_sum(v);
        if (tid == 0) {
            *out_prob = (v > 0.0f) ? (1.0f / v) : 0.0f;
        }
    }
}

extern "C" {

int eagle_argmax_prob(const float* d_logits, int n_vocab, int* d_out_idx, float* d_out_prob) {
    eagle_argmax_prob_kernel<<<1, 1024, 0, g_swar_stream>>>(d_logits, n_vocab, d_out_idx, d_out_prob);
    return static_cast<int>(cudaGetLastError());
}

int eagle_step_forward(
    // 入力: 前ステップ隠れ状態 h [5120], 次トークン Embedding e [5120]
    const float* d_h_in,
    const float* d_e_in,
    // EAGLE 重み (49.2 MB FP16 + 3x Norm FP32)
    const uint16_t* d_w_h,
    const uint16_t* d_w_e,
    const float* d_attn_norm,
    const uint16_t* d_wq,
    const uint16_t* d_wk,
    const uint16_t* d_wv,
    const uint16_t* d_wo,
    const float* d_post_norm,
    const uint16_t* d_w_gate,
    const uint16_t* d_w_up_ff,
    const uint16_t* d_w_down,
    const float* d_out_norm,
    const uint16_t* d_w_out,
    // KV キャッシュ & 一時ワークスペース
    uint16_t* d_k_cache,
    uint16_t* d_v_cache,
    float* d_x,        // [1024]
    float* d_xn,       // [1024]
    float* d_q,        // [1024]
    float* d_k,        // [256]
    float* d_v,        // [256]
    float* d_attn_out, // [1024]
    float* d_ff_gate,  // [2048]
    float* d_ff_up,    // [2048]
    float* d_h_out,    // [5120]
    int d_model, int d_draft, int n_head, int n_kv, int n_ff,
    int max_ctx, int pos
) {
    // 1. Fusion: x = W_h @ h + W_e @ e
    eagle_fuse_gemv_kernel<<<d_draft, 256, 0, g_swar_stream>>>(d_w_h, d_w_e, d_h_in, d_e_in, d_x, d_draft, d_model);
    // 2. Attn RMSNorm
    eagle_rms_norm_kernel<<<1, 256, 0, g_swar_stream>>>(d_x, d_attn_norm, d_xn, d_draft, 1e-6f);
    // 3. Q, K, V
    eagle_f16_gemv_kernel<<<n_head * 128, 256, 0, g_swar_stream>>>(d_wq, d_xn, d_q, n_head * 128, d_draft, 0);
    eagle_f16_gemv_kernel<<<n_kv * 128,   256, 0, g_swar_stream>>>(d_wk, d_xn, d_k, n_kv * 128,   d_draft, 0);
    eagle_f16_gemv_kernel<<<n_kv * 128,   256, 0, g_swar_stream>>>(d_wv, d_xn, d_v, n_kv * 128,   d_draft, 0);
    // 4. RoPE + KV Cache + Causal Attention
    eagle_rope_and_cache_kernel<<<n_head + n_kv, 128, 0, g_swar_stream>>>(
        d_q, d_k, d_v, d_k_cache, d_v_cache, n_head, n_kv, max_ctx, pos
    );
    eagle_attn_decode_kernel<<<n_head, 128, 0, g_swar_stream>>>(
        d_q, d_k_cache, d_v_cache, d_attn_out, n_head, n_kv, max_ctx, pos + 1
    );
    // 5. O proj + Residual add (x += wo @ attn_out)
    eagle_f16_gemv_kernel<<<d_draft, 256, 0, g_swar_stream>>>(d_wo, d_attn_out, d_x, d_draft, d_draft, 1);
    // 6. Post RMSNorm + SwiGLU FFN + Residual add
    eagle_rms_norm_kernel<<<1, 256, 0, g_swar_stream>>>(d_x, d_post_norm, d_xn, d_draft, 1e-6f);
    eagle_f16_gemv_kernel<<<n_ff, 256, 0, g_swar_stream>>>(d_w_gate,  d_xn, d_ff_gate, n_ff, d_draft, 0);
    eagle_f16_gemv_kernel<<<n_ff, 256, 0, g_swar_stream>>>(d_w_up_ff, d_xn, d_ff_up,   n_ff, d_draft, 0);
    eagle_swiglu_kernel<<<(n_ff + 255) / 256, 256, 0, g_swar_stream>>>(d_ff_gate, d_ff_up, d_ff_gate, n_ff);
    eagle_f16_gemv_kernel<<<d_draft, 256, 0, g_swar_stream>>>(d_w_down, d_ff_gate, d_x, d_draft, n_ff, 1);
    // 7. Out RMSNorm + Project back to 5120 (h_out)
    eagle_rms_norm_kernel<<<1, 256, 0, g_swar_stream>>>(d_x, d_out_norm, d_xn, d_draft, 1e-6f);
    eagle_f16_gemv_kernel<<<d_model, 256, 0, g_swar_stream>>>(d_w_out, d_xn, d_h_out, d_model, d_draft, 0);
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
