#include "ffi_api.h"
#include "swar_common.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Qwen3.5 / Bonsai 2.5 27B 推論用 CUDA オペレータ群 (sm_60)
// ---------------------------------------------------------------------------

// 1. RMSNorm (float4 128bit ベクトルロード + Warp Shuffle 高速化)
__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, 1));
    return v;
}

__global__ void rms_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n,
    float eps
) {
    __shared__ float warp_sums[8];
    int tid = threadIdx.x; // 256 threads = 8 warps
    int n4 = n >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* o4 = reinterpret_cast<float4*>(out);

    float sum = 0.0f;
    for (int i = tid; i < n4; i += 256) {
        float4 v = x4[i];
        sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    sum = warp_reduce_sum(sum);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float val = (tid < 8) ? warp_sums[tid] : 0.0f;
        val = warp_reduce_sum(val);
        if (tid == 0) warp_sums[0] = rsqrtf(val / static_cast<float>(n) + eps);
    }
    __syncthreads();
    float inv_rms = warp_sums[0];
    for (int i = tid; i < n4; i += 256) {
        float4 xv = x4[i];
        float4 wv = w4[i];
        o4[i] = make_float4(
            xv.x * inv_rms * wv.x,
            xv.y * inv_rms * wv.y,
            xv.z * inv_rms * wv.z,
            xv.w * inv_rms * wv.w
        );
    }
}

// 1b. Residual 加算 + RMSNorm 融合カーネル (1024 threads + float4 レジスタキャッシュで 2周未満完結!)
__global__ void add_rms_norm_kernel(
    float* __restrict__ x,
    const float* __restrict__ res,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n,
    float eps
) {
    __shared__ float warp_sums[32];
    int tid = threadIdx.x; // 1024 threads = 32 warps
    int n4 = n >> 2;
    float4* x4 = reinterpret_cast<float4*>(x);
    const float4* r4 = reinterpret_cast<const float4*>(res);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* o4 = reinterpret_cast<float4*>(out);

    // n = 5120 -> n4 = 1280 -> 1024 threads で最大 2 個の float4 のみ!
    float4 x_reg[2];
    int count = 0;
    float sum = 0.0f;
    for (int i = tid; i < n4; i += 1024) {
        float4 xv = x4[i];
        float4 rv = r4[i];
        xv.x += rv.x; xv.y += rv.y; xv.z += rv.z; xv.w += rv.w;
        x4[i] = xv;
        if (count < 2) x_reg[count] = xv;
        count++;
        sum += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    sum = warp_reduce_sum(sum);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float val = warp_sums[tid];
        val = warp_reduce_sum(val);
        if (tid == 0) warp_sums[0] = rsqrtf(val / static_cast<float>(n) + eps);
    }
    __syncthreads();
    float inv_rms = warp_sums[0];
    int k = 0;
    for (int i = tid; i < n4; i += 1024) {
        float4 xv = (k < 2) ? x_reg[k] : x4[i];
        k++;
        float4 wv = w4[i];
        o4[i] = make_float4(
            xv.x * inv_rms * wv.x,
            xv.y * inv_rms * wv.y,
            xv.z * inv_rms * wv.z,
            xv.w * inv_rms * wv.w
        );
    }
}

// 2. Prism Normalized Sylvester Walsh-Hadamard 変換 (block_size = 1024)
//    下位 6 段 (len = 1, 2, 4, 8, 16, 32) をレジスタ + Warp Shuffle (__shfl_xor_sync) で完全実行!
//    __syncthreads() を 11回 -> 5回へ劇減し、さらに次段 GEMV 出力先のゼロクリアも相乗り可能!
template <bool INV>
__global__ void hadamard_1024_kernel(
    const float* __restrict__ x_in,
    const float* __restrict__ signs, // nullptr 可
    float* __restrict__ x_out,
    int n,
    float* __restrict__ zero_buf,    // nullptr 可 (次段 Split-K GEMV の出力先ゼロクリア融合!)
    int zero_n
) {
    __shared__ float s[1024];
    int blk = blockIdx.x;
    int tid = threadIdx.x; // 0..511
    int lane = tid & 31;
    int base = blk * 1024;
    if (base >= n) return;

    // 連続する 2 要素 (2*tid, 2*tid+1) を float2 でコアレスロード
    const float2* x2 = reinterpret_cast<const float2*>(x_in + base);
    float2 v = x2[tid];
    if constexpr (!INV) {
        if (signs) {
            const float2* sg2 = reinterpret_cast<const float2*>(signs + base);
            float2 sg = sg2[tid];
            v.x *= sg.x;
            v.y *= sg.y;
        }
    }

    // Stage 0 (len = 1): レジスタ内バタフライ (同期・シャッフル不要!)
    float v0 = v.x + v.y;
    float v1 = v.x - v.y;

    // Stage 1..5 (len = 2, 4, 8, 16, 32): Warp 内 __shfl_xor_sync (同期・SMEM 不要!)
    #pragma unroll
    for (int step = 1; step <= 16; step <<= 1) {
        float o0 = __shfl_xor_sync(0xffffffffu, v0, step);
        float o1 = __shfl_xor_sync(0xffffffffu, v1, step);
        bool upper = (lane & step) != 0;
        v0 = upper ? (o0 - v0) : (v0 + o0);
        v1 = upper ? (o1 - v1) : (v1 + o1);
    }

    s[2 * tid]     = v0;
    s[2 * tid + 1] = v1;
    __syncthreads();

    // Stage 6..9 (len = 64, 128, 256, 512): 残り 4 段のみ SMEM バタフライ!
    #pragma unroll
    for (int len = 64; len < 1024; len <<= 1) {
        int group = tid / len;
        int offset = tid & (len - 1);
        int idx0 = group * (len << 1) + offset;
        int idx1 = idx0 + len;
        float a = s[idx0];
        float b = s[idx1];
        s[idx0] = a + b;
        s[idx1] = a - b;
        __syncthreads();
    }

    const float scale = 1.0f / 32.0f; // 1 / sqrt(1024)
    float o0 = s[2 * tid]     * scale;
    float o1 = s[2 * tid + 1] * scale;
    if constexpr (INV) {
        if (signs) {
            const float2* sg2 = reinterpret_cast<const float2*>(signs + base);
            float2 sg = sg2[tid];
            o0 *= sg.x;
            o1 *= sg.y;
        }
    }
    float2* out2 = reinterpret_cast<float2*>(x_out + base);
    out2[tid] = make_float2(o0, o1);

    // 相乗りゼロクリア (次段 Split-K GEMV の cudaMemsetAsync 257回を完全消滅!)
    if (zero_buf != nullptr && zero_n > 0) {
        int gtid = blk * 512 + tid;
        int stride = gridDim.x * 512;
        int zn4 = zero_n >> 2;
        float4* z4 = reinterpret_cast<float4*>(zero_buf);
        const float4 z0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = gtid; i < zn4; i += stride) {
            z4[i] = z0;
        }
        int rem_base = zn4 << 2;
        if (rem_base + gtid < zero_n) {
            zero_buf[rem_base + gtid] = 0.0f;
        }
    }
}

// 2c. 融合カーネル: SwiGLU + Prism FWHT-1024 + 次段ゼロクリア (64回の swiglu + hadamard を 1 発化!)
__global__ void swiglu_hadamard_zero_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ signs,
    float* __restrict__ x_out,
    int n,
    float* __restrict__ zero_buf,
    int zero_n
) {
    __shared__ float s[1024];
    int blk = blockIdx.x;
    int tid = threadIdx.x; // 0..511
    int lane = tid & 31;
    int base = blk * 1024;
    if (base >= n) return;

    const float2* g2 = reinterpret_cast<const float2*>(gate + base);
    const float2* u2 = reinterpret_cast<const float2*>(up + base);
    float2 gv = g2[tid];
    float2 uv = u2[tid];
    float2 v;
    v.x = (gv.x / (1.0f + expf(-gv.x))) * uv.x;
    v.y = (gv.y / (1.0f + expf(-gv.y))) * uv.y;
    if (signs) {
        const float2* sg2 = reinterpret_cast<const float2*>(signs + base);
        float2 sg = sg2[tid];
        v.x *= sg.x;
        v.y *= sg.y;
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
    s[2 * tid]     = v0;
    s[2 * tid + 1] = v1;
    __syncthreads();

    #pragma unroll
    for (int len = 64; len < 1024; len <<= 1) {
        int group = tid / len;
        int offset = tid & (len - 1);
        int idx0 = group * (len << 1) + offset;
        int idx1 = idx0 + len;
        float a = s[idx0];
        float b = s[idx1];
        s[idx0] = a + b;
        s[idx1] = a - b;
        __syncthreads();
    }

    const float scale = 1.0f / 32.0f;
    float2* out2 = reinterpret_cast<float2*>(x_out + base);
    out2[tid] = make_float2(s[2 * tid] * scale, s[2 * tid + 1] * scale);

    if (zero_buf != nullptr && zero_n > 0) {
        int gtid = blk * 512 + tid;
        int stride = gridDim.x * 512;
        int zn4 = zero_n >> 2;
        float4* z4 = reinterpret_cast<float4*>(zero_buf);
        const float4 z0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = gtid; i < zn4; i += stride) {
            z4[i] = z0;
        }
        int rem_base = zn4 << 2;
        if (rem_base + gtid < zero_n) {
            zero_buf[rem_base + gtid] = 0.0f;
        }
    }
}

// 2d. 融合カーネル: Residual Add + RMSNorm + Prism FWHT-1024 + 次段ゼロクリア (128回を 1 発化!)
//     Grid = 1, Block = 512 (n = 5120 = 5 x 1024 をレジスタ x_reg[5] に保持して 1-pass 完結!)
__global__ void add_rms_norm_hadamard_zero_kernel(
    float* __restrict__ x,
    const float* __restrict__ res,
    const float* __restrict__ w,
    const float* __restrict__ signs,
    float* __restrict__ x_norm_out, // nullptr なら未回転 x_norm を書かない (FullAttn / FFN で帯域節約!)
    float* __restrict__ x_rot_out,
    int n,
    float eps,
    float* __restrict__ zero_buf,
    int zero_n
) {
    __shared__ float s[1024];
    __shared__ float warp_sums[16];

    int tid = threadIdx.x; // 0..511
    int lane = tid & 31;
    int num_blks = n / 1024; // 5 (for n=5120)

    float2* x2 = reinterpret_cast<float2*>(x);
    const float2* r2 = reinterpret_cast<const float2*>(res);
    const float2* w2 = reinterpret_cast<const float2*>(w);
    float2* xn2 = reinterpret_cast<float2*>(x_norm_out);
    float2* xr2 = reinterpret_cast<float2*>(x_rot_out);

    float2 x_reg[8];
    float sum = 0.0f;
    for (int b = 0; b < num_blks; ++b) {
        int idx = b * 512 + tid;
        float2 xv = x2[idx];
        float2 rv = r2[idx];
        xv.x += rv.x;
        xv.y += rv.y;
        x2[idx] = xv;
        if (b < 8) x_reg[b] = xv;
        sum += xv.x * xv.x + xv.y * xv.y;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) warp_sums[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float val = (tid < 16) ? warp_sums[tid] : 0.0f;
        val = warp_reduce_sum(val);
        if (tid == 0) warp_sums[0] = rsqrtf(val / static_cast<float>(n) + eps);
    }
    __syncthreads();
    float inv_rms = warp_sums[0];

    const float scale = 1.0f / 32.0f;
    for (int b = 0; b < num_blks; ++b) {
        int idx = b * 512 + tid;
        float2 xv = (b < 8) ? x_reg[b] : x2[idx];
        float2 wv = w2[idx];
        float2 nv = make_float2(xv.x * inv_rms * wv.x, xv.y * inv_rms * wv.y);
        if (xn2 != nullptr) {
            xn2[idx] = nv;
        }
        if (signs) {
            const float2* sg2 = reinterpret_cast<const float2*>(signs + b * 1024);
            float2 sg = sg2[tid];
            nv.x *= sg.x;
            nv.y *= sg.y;
        }

        float v0 = nv.x + nv.y;
        float v1 = nv.x - nv.y;
        #pragma unroll
        for (int step = 1; step <= 16; step <<= 1) {
            float o0 = __shfl_xor_sync(0xffffffffu, v0, step);
            float o1 = __shfl_xor_sync(0xffffffffu, v1, step);
            bool upper = (lane & step) != 0;
            v0 = upper ? (o0 - v0) : (v0 + o0);
            v1 = upper ? (o1 - v1) : (v1 + o1);
        }
        s[2 * tid]     = v0;
        s[2 * tid + 1] = v1;
        __syncthreads();

        #pragma unroll
        for (int len = 64; len < 1024; len <<= 1) {
            int group = tid / len;
            int offset = tid & (len - 1);
            int idx0 = group * (len << 1) + offset;
            int idx1 = idx0 + len;
            float a = s[idx0];
            float bval = s[idx1];
            s[idx0] = a + bval;
            s[idx1] = a - bval;
            __syncthreads();
        }
        xr2[idx] = make_float2(s[2 * tid] * scale, s[2 * tid + 1] * scale);
        __syncthreads();
    }

    // 相乗りゼロクリア (1 Block x 512 threads = 2048 floats/iter で最大 34816 要素を 17 回 STG.128)
    if (zero_buf != nullptr && zero_n > 0) {
        int zn4 = zero_n >> 2;
        float4* z4 = reinterpret_cast<float4*>(zero_buf);
        const float4 z0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = tid; i < zn4; i += 512) {
            z4[i] = z0;
        }
        int rem_base = zn4 << 2;
        if (rem_base + tid < zero_n) {
            zero_buf[rem_base + tid] = 0.0f;
        }
    }
}

// 2b. 融合カーネル: Prism FWHT-1024 + Group-128 SWAR 量子化 (1-plane / 2-plane)
//     x_rot のグローバルメモリ読み書きを完全排除！
//     1 Block = 512 スレッド = 1024 要素 = 8 個の Group-128
template <int PLANES>
__global__ void hadamard_quant_g128_kernel(
    const float* __restrict__ x_in,
    const float* __restrict__ signs,
    uint32_t* __restrict__ X_hi_pos,
    uint32_t* __restrict__ X_hi_neg,
    uint32_t* __restrict__ X_lo_pos,
    uint32_t* __restrict__ X_lo_neg,
    float* __restrict__ alpha_x_groups,
    int n
) {
    __shared__ float s[1024];
    __shared__ float smem_max[8][64]; // 8グループ x 64スレッド/グループ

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

    // 各スレッドを 8 個の Group-128 (各64スレッドが 2要素担当) に割り当て
    int g_local = tid >> 6;   // 0..7
    int t_local = tid & 63;   // 0..63
    int g_base  = g_local * 128;
    const float scale = 1.0f / 32.0f;

    float a0 = s[g_base + t_local] * scale;
    float a1 = s[g_base + t_local + 64] * scale;
    // グループ内 64 スレッド (2 Warps) のリダクションを Warp Shuffle で高速化 (__syncthreads 6回 -> 1回!)
    float local_m = fmaxf(fabsf(a0), fabsf(a1));
    local_m = warp_reduce_max(local_m);
    if ((t_local & 31) == 0) {
        smem_max[g_local][t_local >> 5] = local_m;
    }
    __syncthreads();
    float max_val = fmaxf(smem_max[g_local][0], smem_max[g_local][1]);
    int g_global = blk * 8 + g_local;

    auto emit_elem = [&](float v, int out_idx) __attribute__((always_inline)) {
        if constexpr (PLANES == 1) {
            float inv_a = (max_val > 0.0f) ? (3.0f / max_val) : 0.0f;
            int q = 0;
            if (max_val > 0.0f) {
                int r = static_cast<int>(roundf(v * inv_a));
                q = (r > 3) ? 3 : ((r < -3) ? -3 : r);
            }
            X_hi_pos[out_idx] = static_cast<uint32_t>(q + 4) * SWAR_BROADCAST_ONES;
            X_hi_neg[out_idx] = static_cast<uint32_t>(-q + 4) * SWAR_BROADCAST_ONES;
        } else {
            float inv_a = (max_val > 0.0f) ? (24.0f / max_val) : 0.0f;
            int q_hi = 0, q_lo = 0;
            if (max_val > 0.0f) {
                int Q = static_cast<int>(roundf(v * inv_a));
                if (Q > 24) Q = 24;
                if (Q < -24) Q = -24;
                q_hi = static_cast<int>(roundf(static_cast<float>(Q) / 7.0f));
                if (q_hi > 3) q_hi = 3;
                if (q_hi < -3) q_hi = -3;
                q_lo = Q - 7 * q_hi;
            }
            X_hi_pos[out_idx] = static_cast<uint32_t>(q_hi + 4) * SWAR_BROADCAST_ONES;
            X_hi_neg[out_idx] = static_cast<uint32_t>(-q_hi + 4) * SWAR_BROADCAST_ONES;
            X_lo_pos[out_idx] = static_cast<uint32_t>(q_lo + 4) * SWAR_BROADCAST_ONES;
            X_lo_neg[out_idx] = static_cast<uint32_t>(-q_lo + 4) * SWAR_BROADCAST_ONES;
        }
    };

    if (t_local == 0) {
        if constexpr (PLANES == 1) {
            alpha_x_groups[g_global] = (max_val > 0.0f) ? (max_val / 3.0f) : 0.0f;
        } else {
            alpha_x_groups[g_global] = (max_val > 0.0f) ? (max_val / 24.0f) : 0.0f;
        }
    }

    emit_elem(a0, base + g_base + t_local);
    emit_elem(a1, base + g_base + t_local + 64);
}

// 3. GDN ssm_out 用転置: tiled [hd, nk, rep] -> grouped [hd, rep, nk]
__global__ void gdn_permute_v_grouped_kernel(
    const float* __restrict__ inp,
    float* __restrict__ out,
    int hd,
    int nk,
    int rep
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = hd * nk * rep;
    if (idx >= total) return;
    // out index: [h_dim, r, k_head] -> out[(k_head * rep + r) * hd + h_dim]
    int h_dim = idx % hd;
    int tmp   = idx / hd;
    int r     = tmp % rep;
    int k_h   = tmp / rep;
    // inp index: [h_dim, k_head, r] -> inp[(r * nk + k_h) * hd + h_dim]
    int in_idx = (r * nk + k_h) * hd + h_dim;
    out[idx] = inp[in_idx];
}

// 4. Residual 加算: dst[i] += src[i]
__global__ void add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// 5. SwiGLU: out[i] = silu(gate[i]) * up[i]
__global__ void swiglu_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float s = g / (1.0f + expf(-g));
        out[i] = s * up[i];
    }
}

// 6. 小規模 F32 GEMV (ssm_alpha / ssm_beta: float4 128bit ロード + Warp Shuffle)
__global__ void f32_gemv_kernel(
    const float* __restrict__ W, // [M, K] row-major (K は 4 の倍数)
    const float* __restrict__ x, // [K]
    float* __restrict__ y,       // [M]
    int M,
    int K
) {
    __shared__ float warp_sums[8];
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    int k4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(W + static_cast<size_t>(row) * K);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float sum = 0.0f;
    for (int i = tid; i < k4; i += 256) {
        float4 wv = w4[i];
        float4 xv = x4[i];
        sum += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    sum = warp_reduce_sum(sum);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float val = (tid < 8) ? warp_sums[tid] : 0.0f;
        val = warp_reduce_sum(val);
        if (tid == 0) y[row] = val;
    }
}

// 6b. 小規模 F16 GEMV (ssm_alpha / ssm_beta: FP16 重み uint4=8half ロードで帯域半減!)
__global__ void f16_gemv_kernel(
    const uint16_t* __restrict__ W_f16, // [M, K] row-major FP16 (K は 8 の倍数)
    const float* __restrict__ x,        // [K]
    float* __restrict__ y,              // [M]
    int M,
    int K
) {
    __shared__ float warp_sums[8];
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    int k8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(W_f16 + static_cast<size_t>(row) * K);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float sum = 0.0f;
    for (int i = tid; i < k8; i += 256) {
        uint4 raw = w8[i];
        float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float2 c = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        float2 d = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        float4 x0 = x4[i * 2 + 0];
        float4 x1 = x4[i * 2 + 1];
        sum += a.x * x0.x + a.y * x0.y + b.x * x0.z + b.y * x0.w
             + c.x * x1.x + c.y * x1.y + d.x * x1.z + d.y * x1.w;
    }
    sum = warp_reduce_sum(sum);
    if ((tid & 31) == 0) warp_sums[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float val = (tid < 8) ? warp_sums[tid] : 0.0f;
        val = warp_reduce_sum(val);
        if (tid == 0) y[row] = val;
    }
}

// 7. GDN Conv1d (kernel_size=4) 状態シフト + Depthwise 畳み込み + SiLU
//    conv_state: [4, conv_dim] (Row 0 が最古, Row 3 が最新)
//    conv_weight: [conv_dim, 4] (GGML 順: ne0=4 が連続!)
__global__ void gdn_conv1d_silu_kernel(
    float* __restrict__ conv_state,       // [4, conv_dim]
    const float* __restrict__ qkv_new,    // [conv_dim]
    const float* __restrict__ conv_weight,// [conv_dim, 4]
    float* __restrict__ conv_out,         // [conv_dim]
    int conv_dim
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    float s0 = conv_state[1 * conv_dim + c];
    float s1 = conv_state[2 * conv_dim + c];
    float s2 = conv_state[3 * conv_dim + c];
    float s3 = qkv_new[c];

    conv_state[0 * conv_dim + c] = s0;
    conv_state[1 * conv_dim + c] = s1;
    conv_state[2 * conv_dim + c] = s2;
    conv_state[3 * conv_dim + c] = s3;

    const float* w = conv_weight + c * 4;
    float val = s0 * w[0] + s1 * w[1] + s2 * w[2] + s3 * w[3];
    conv_out[c] = val / (1.0f + expf(-val)); // SiLU
}

// 8. Gated DeltaNet 1トークン状態更新 + Gated RMSNorm (FP16 状態行列 S + uint4 128bit ロード!)
//    Grid = num_v_heads (48), Block = head_dim (128)
//    各スレッド j (0..127) が FP16 状態行列 S[hv, j, 0..127] (256B = uint4 x 16) を担当!
__global__ void gdn_step_fused_kernel(
    const float* __restrict__ conv_qkv,   // [2 * num_k_heads * 128 + num_v_heads * 128]
    const float* __restrict__ z_gate,     // [num_v_heads * 128]
    const float* __restrict__ beta_raw,   // [num_v_heads]
    const float* __restrict__ alpha_raw,  // [num_v_heads]
    const float* __restrict__ ssm_dt_bias,// [num_v_heads]
    const float* __restrict__ ssm_a,      // [num_v_heads]
    const float* __restrict__ ssm_norm_w, // [128]
    uint16_t* __restrict__ ssm_state_f16, // [num_v_heads, 128, 128] FP16 (帯域半減!)
    float* __restrict__ out,              // [num_v_heads * 128]
    int num_k_heads,
    int num_v_heads,
    float eps
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_out[128];
    __shared__ float s_red[128];

    int hv = blockIdx.x;
    if (hv >= num_v_heads) return;
    int j = threadIdx.x; // 0..127
    int hk = hv % num_k_heads;

    int key_dim = num_k_heads * 128;
    const float* q_ptr = conv_qkv + hk * 128;
    const float* k_ptr = conv_qkv + key_dim + hk * 128;
    const float* v_ptr = conv_qkv + 2 * key_dim + hv * 128;

    // 1. q, k の L2 正規化 (eps = 1e-6)
    float qv = q_ptr[j];
    float kv = k_ptr[j];
    s_red[j] = qv * qv;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (j < s) s_red[j] += s_red[j + s];
        __syncthreads();
    }
    float q_inv = rsqrtf(s_red[0] + eps) * (1.0f / sqrtf(128.0f));
    s_q[j] = qv * q_inv;

    s_red[j] = kv * kv;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (j < s) s_red[j] += s_red[j + s];
        __syncthreads();
    }
    float k_inv = rsqrtf(s_red[0] + eps);
    s_k[j] = kv * k_inv;
    __syncthreads();

    // 2. beta, decay
    float beta = 1.0f / (1.0f + expf(-beta_raw[hv]));
    float ab = alpha_raw[hv] + ssm_dt_bias[hv];
    float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
    float decay = expf(sp * ssm_a[hv]);

    // 3. FP16 状態 S[hv, j, 0..127] を uint4 (128bit = 8個の half) x 16回で読み書き!
    uint4* S_row16 = reinterpret_cast<uint4*>(ssm_state_f16 + (static_cast<size_t>(hv) * 128 + j) * 128);
    const float2* sk2 = reinterpret_cast<const float2*>(s_k);
    const float2* sq2 = reinterpret_cast<const float2*>(s_q);

    float sk = 0.0f;
    #pragma unroll 4
    for (int i8 = 0; i8 < 16; ++i8) {
        uint4 raw = S_row16[i8];
        float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float2 c = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        float2 d = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        float2 ka = sk2[i8 * 4 + 0], kb = sk2[i8 * 4 + 1], kc = sk2[i8 * 4 + 2], kd = sk2[i8 * 4 + 3];
        sk += (a.x * ka.x + a.y * ka.y + b.x * kb.x + b.y * kb.y
             + c.x * kc.x + c.y * kc.y + d.x * kd.x + d.y * kd.y);
    }
    sk *= decay;
    float d_j = (v_ptr[j] - sk) * beta;

    float out_j = 0.0f;
    #pragma unroll 4
    for (int i8 = 0; i8 < 16; ++i8) {
        uint4 raw = S_row16[i8];
        float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float2 c = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        float2 d = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        float2 ka = sk2[i8 * 4 + 0], kb = sk2[i8 * 4 + 1], kc = sk2[i8 * 4 + 2], kd = sk2[i8 * 4 + 3];
        float2 qa = sq2[i8 * 4 + 0], qb = sq2[i8 * 4 + 1], qc = sq2[i8 * 4 + 2], qd = sq2[i8 * 4 + 3];

        a.x = a.x * decay + ka.x * d_j; a.y = a.y * decay + ka.y * d_j;
        b.x = b.x * decay + kb.x * d_j; b.y = b.y * decay + kb.y * d_j;
        c.x = c.x * decay + kc.x * d_j; c.y = c.y * decay + kc.y * d_j;
        d.x = d.x * decay + kd.x * d_j; d.y = d.y * decay + kd.y * d_j;

        out_j += (a.x * qa.x + a.y * qa.y + b.x * qb.x + b.y * qb.y
                + c.x * qc.x + c.y * qc.y + d.x * qd.x + d.y * qd.y);

        __half2 ha = __float22half2_rn(a);
        __half2 hb = __float22half2_rn(b);
        __half2 hc = __float22half2_rn(c);
        __half2 hd = __float22half2_rn(d);
        uint4 out_raw;
        out_raw.x = *reinterpret_cast<const uint32_t*>(&ha);
        out_raw.y = *reinterpret_cast<const uint32_t*>(&hb);
        out_raw.z = *reinterpret_cast<const uint32_t*>(&hc);
        out_raw.w = *reinterpret_cast<const uint32_t*>(&hd);
        S_row16[i8] = out_raw;
    }

    // 4. Gated RMSNorm: rms_norm(out, ssm_norm_w) * silu(z[hv])
    s_out[j] = out_j;
    s_red[j] = out_j * out_j;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (j < s) s_red[j] += s_red[j + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_red[0] / 128.0f + eps);
    float normed = s_out[j] * inv_rms * ssm_norm_w[j];
    float zv = z_gate[hv * 128 + j];
    float z_silu = zv / (1.0f + expf(-zv));
    out[hv * 128 + j] = normed * z_silu;
}

// 8b. Gated DeltaNet 1-pass + 512-thread 4-way シャッフル + Permute 完全融合カーネル
//     Grid = num_v_heads (48), Block = 512 (1行あたり4スレッド: 各スレッド 4 uint4 = 64B のみ担当!)
//     - 各スレッドは s_cache[4] (16レジスタ) のみ保持 -> 超低レジスタ・メモリ並列性2倍!
//     - 4スレッド間は 2発の __shfl_xor_sync(..., 1) / (..., 2) で同期ゼロ合算!
__global__ void gdn_state_update_1pass_permute_kernel(
    const float* __restrict__ conv_qkv,
    const float* __restrict__ z_gate,
    const float* __restrict__ beta_raw,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ ssm_dt_bias,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_norm_w,
    uint16_t* __restrict__ ssm_state_f16,
    float* __restrict__ out_perm,
    int num_k_heads,
    int num_v_heads,
    float eps
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float warp_sums_q[4];
    __shared__ float warp_sums_k[4];
    __shared__ float warp_sums16[16];

    int hv = blockIdx.x;
    if (hv >= num_v_heads) return;
    int tid = threadIdx.x; // 0..511
    int j = tid >> 2;      // 0..127 (状態行)
    int q_id = tid & 3;    // 0..3 (各スレッド 4 個の uint4 = 32 half 担当!)
    int hk = hv % num_k_heads;

    int key_dim = num_k_heads * 128;
    const float* q_ptr = conv_qkv + hk * 128;
    const float* k_ptr = conv_qkv + key_dim + hk * 128;
    const float* v_ptr = conv_qkv + 2 * key_dim + hv * 128;

    // 1. q (tid 0..127) と k (tid 128..255) を同時並列 L2 正規化!
    float qk_val = 0.0f;
    if (tid < 128)      qk_val = q_ptr[tid];
    else if (tid < 256) qk_val = k_ptr[tid - 128];
    float qk_sq = warp_reduce_sum(qk_val * qk_val);
    if ((tid & 31) == 0) {
        if (tid < 128)      warp_sums_q[tid >> 5] = qk_sq;
        else if (tid < 256) warp_sums_k[(tid - 128) >> 5] = qk_sq;
    }
    __syncthreads();
    if (tid < 128) {
        float q_tot = warp_sums_q[0] + warp_sums_q[1] + warp_sums_q[2] + warp_sums_q[3];
        s_q[tid] = qk_val * rsqrtf(q_tot + eps) * (1.0f / sqrtf(128.0f));
    } else if (tid < 256) {
        float k_tot = warp_sums_k[0] + warp_sums_k[1] + warp_sums_k[2] + warp_sums_k[3];
        s_k[tid - 128] = qk_val * rsqrtf(k_tot + eps);
    }
    __syncthreads();

    // 2. beta, decay
    float beta = 1.0f / (1.0f + expf(-beta_raw[hv]));
    float ab = alpha_raw[hv] + ssm_dt_bias[hv];
    float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
    float decay = expf(sp * ssm_a[hv]);

    // 3. 1-pass FP16 状態ロード (各スレッド 4 個の uint4 = 64B のみ -> 16 regs!)
    uint4* S_row16 = reinterpret_cast<uint4*>(ssm_state_f16 + (static_cast<size_t>(hv) * 128 + j) * 128);
    const float2* sk2 = reinterpret_cast<const float2*>(s_k);
    const float2* sq2 = reinterpret_cast<const float2*>(s_q);

    int base_i8 = q_id * 4;
    uint4 s_cache[4];
    float sk_part = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i8 = base_i8 + k;
        uint4 raw = S_row16[i8];
        s_cache[k] = raw;
        float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float2 c = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        float2 d = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        float2 ka = sk2[i8 * 4 + 0], kb = sk2[i8 * 4 + 1], kc = sk2[i8 * 4 + 2], kd = sk2[i8 * 4 + 3];
        sk_part += (a.x * ka.x + a.y * ka.y + b.x * kb.x + b.y * kb.y
                  + c.x * kc.x + c.y * kc.y + d.x * kd.x + d.y * kd.y);
    }
    // 同一 Warp 内 4 スレッドで 2 発シャッフル合算 (同期ゼロ!)
    sk_part += __shfl_xor_sync(0xffffffffu, sk_part, 1);
    sk_part += __shfl_xor_sync(0xffffffffu, sk_part, 2);
    float sk = sk_part * decay;
    float d_j = (v_ptr[j] - sk) * beta;

    float out_part = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i8 = base_i8 + k;
        uint4 raw = s_cache[k];
        float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        float2 c = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        float2 d = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        float2 ka = sk2[i8 * 4 + 0], kb = sk2[i8 * 4 + 1], kc = sk2[i8 * 4 + 2], kd = sk2[i8 * 4 + 3];
        float2 qa = sq2[i8 * 4 + 0], qb = sq2[i8 * 4 + 1], qc = sq2[i8 * 4 + 2], qd = sq2[i8 * 4 + 3];

        a.x = a.x * decay + ka.x * d_j; a.y = a.y * decay + ka.y * d_j;
        b.x = b.x * decay + kb.x * d_j; b.y = b.y * decay + kb.y * d_j;
        c.x = c.x * decay + kc.x * d_j; c.y = c.y * decay + kc.y * d_j;
        d.x = d.x * decay + kd.x * d_j; d.y = d.y * decay + kd.y * d_j;

        out_part += (a.x * qa.x + a.y * qa.y + b.x * qb.x + b.y * qb.y
                   + c.x * qc.x + c.y * qc.y + d.x * qd.x + d.y * qd.y);

        __half2 ha = __float22half2_rn(a);
        __half2 hb = __float22half2_rn(b);
        __half2 hc = __float22half2_rn(c);
        __half2 hd = __float22half2_rn(d);
        uint4 out_raw_v;
        out_raw_v.x = *reinterpret_cast<const uint32_t*>(&ha);
        out_raw_v.y = *reinterpret_cast<const uint32_t*>(&hb);
        out_raw_v.z = *reinterpret_cast<const uint32_t*>(&hc);
        out_raw_v.w = *reinterpret_cast<const uint32_t*>(&hd);
        S_row16[i8] = out_raw_v;
    }

    out_part += __shfl_xor_sync(0xffffffffu, out_part, 1);
    out_part += __shfl_xor_sync(0xffffffffu, out_part, 2);
    float out_j = out_part;

    // 4. Gated RMSNorm + V-Grouped Permute 直接出力!
    float sq_j = (q_id == 0) ? (out_j * out_j) : 0.0f;
    sq_j = warp_reduce_sum(sq_j);
    if ((tid & 31) == 0) warp_sums16[tid >> 5] = sq_j;
    __syncthreads();
    if (tid < 32) {
        float s = (tid < 16) ? warp_sums16[tid] : 0.0f;
        s = warp_reduce_sum(s);
        if (tid == 0) warp_sums16[0] = rsqrtf(s / 128.0f + eps);
    }
    __syncthreads();
    if (q_id == 0) {
        float inv_rms = warp_sums16[0];
        float normed = out_j * inv_rms * ssm_norm_w[j];
        float zv = z_gate[hv * 128 + j];
        float z_silu = zv / (1.0f + expf(-zv));
        int rep = num_v_heads / num_k_heads;
        int r = hv / num_k_heads;
        int k_h = hv % num_k_heads;
        int hv_out = k_h * rep + r;
        out_perm[hv_out * 128 + j] = normed * z_silu;
    }
}

// 9. Full Attention 前処理:
//    - Qcur_full [n_head * head_dim * 2] から Q と Gate を分離
//    - Q (n_head x head_dim) と K (n_head_kv x head_dim) に RMSNorm + Partial NeoX RoPE (n_rot=64)
//    - K, V を KV キャッシュの pos 位置へ保存
__global__ void full_attn_q_prep_kernel(
    const float* __restrict__ qg_full,  // [n_head, 2 * head_dim]
    const float* __restrict__ q_norm_w, // [head_dim]
    float* __restrict__ q_out,          // [n_head, head_dim]
    float* __restrict__ gate_out,       // [n_head, head_dim]
    int n_head,
    int head_dim,
    int n_rot,
    const int* __restrict__ d_pos,
    float freq_base,
    float eps
) {
    __shared__ float s_q[256];
    __shared__ float s_red[256];
    int h = blockIdx.x;
    if (h >= n_head) return;
    int i = threadIdx.x; // 0..head_dim-1 (256)
    int pos = d_pos[0];

    const float* src = qg_full + h * (2 * head_dim);
    float qv = src[i];
    gate_out[h * head_dim + i] = src[head_dim + i];

    s_red[i] = qv * qv;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (i < s) s_red[i] += s_red[i + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_red[0] / static_cast<float>(head_dim) + eps);
    s_q[i] = qv * inv_rms * q_norm_w[i];
    __syncthreads();

    int half_rot = n_rot / 2;
    float out_v = s_q[i];
    if (i < half_rot) {
        float freq = powf(freq_base, -static_cast<float>(2 * i) / static_cast<float>(n_rot));
        float angle = static_cast<float>(pos) * freq;
        float c = cosf(angle);
        float sn = sinf(angle);
        out_v = s_q[i] * c - s_q[i + half_rot] * sn;
    } else if (i < n_rot) {
        int j = i - half_rot;
        float freq = powf(freq_base, -static_cast<float>(2 * j) / static_cast<float>(n_rot));
        float angle = static_cast<float>(pos) * freq;
        float c = cosf(angle);
        float sn = sinf(angle);
        out_v = s_q[j] * sn + s_q[i] * c;
    }
    q_out[h * head_dim + i] = out_v;
}

__global__ void full_attn_kv_prep_kernel(
    const float* __restrict__ k_in,     // [n_head_kv, head_dim]
    const float* __restrict__ v_in,     // [n_head_kv, head_dim]
    const float* __restrict__ k_norm_w, // [head_dim]
    float* __restrict__ k_cache,        // [max_ctx, n_head_kv, head_dim]
    float* __restrict__ v_cache,        // [max_ctx, n_head_kv, head_dim]
    int n_head_kv,
    int head_dim,
    int n_rot,
    const int* __restrict__ d_pos,
    float freq_base,
    float eps
) {
    __shared__ float s_k[256];
    __shared__ float s_red[256];
    int h = blockIdx.x;
    if (h >= n_head_kv) return;
    int i = threadIdx.x;
    int pos = d_pos[0];

    float kv = k_in[h * head_dim + i];
    s_red[i] = kv * kv;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (i < s) s_red[i] += s_red[i + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(s_red[0] / static_cast<float>(head_dim) + eps);
    s_k[i] = kv * inv_rms * k_norm_w[i];
    __syncthreads();

    int half_rot = n_rot / 2;
    float out_k = s_k[i];
    if (i < half_rot) {
        float freq = powf(freq_base, -static_cast<float>(2 * i) / static_cast<float>(n_rot));
        float angle = static_cast<float>(pos) * freq;
        float c = cosf(angle);
        float sn = sinf(angle);
        out_k = s_k[i] * c - s_k[i + half_rot] * sn;
    } else if (i < n_rot) {
        int j = i - half_rot;
        float freq = powf(freq_base, -static_cast<float>(2 * j) / static_cast<float>(n_rot));
        float angle = static_cast<float>(pos) * freq;
        float c = cosf(angle);
        float sn = sinf(angle);
        out_k = s_k[j] * sn + s_k[i] * c;
    }

    size_t cache_off = (static_cast<size_t>(pos) * n_head_kv + h) * head_dim + i;
    k_cache[cache_off] = out_k;
    v_cache[cache_off] = v_in[h * head_dim + i];
}

// 9c. Full Attention Q + K + V 前処理 完全並列融合カーネル (Grid = n_head + n_head_kv = 28 Blocks!)
//     Head-Major [n_head_kv, max_ctx, 32] (uint32_t = 8x 4-bit インターリーブ) + 32要素グループ FP16 スケール (Q4_0準拠!)
//     + Quest Page-Level Min/Max インデックス (page_size = 128, 256K でたった 134 MB!) を同時更新!
constexpr int ATTN_PAGE_SIZE = 128;

__global__ void full_attn_qkv_prep_fused_kernel(
    const float* __restrict__ qg_full,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint32_t* __restrict__ k_cache,     // [n_head_kv, max_ctx, 32] (128B/tok/head)
    uint32_t* __restrict__ v_cache,     // [n_head_kv, max_ctx, 32] (128B/tok/head)
    uint16_t* __restrict__ k_scales,    // [n_head_kv, max_ctx, 8] FP16 (32要素ごと1スケール)
    uint16_t* __restrict__ v_scales,    // [n_head_kv, max_ctx, 8] FP16
    uint16_t* __restrict__ k_page_min,  // [n_head_kv, max_pages, 256] FP16 (Quest 上界用)
    uint16_t* __restrict__ k_page_max,  // [n_head_kv, max_pages, 256] FP16
    int n_head,
    int n_head_kv,
    int head_dim,
    int n_rot,
    int max_ctx,
    const int* __restrict__ d_pos,
    float freq_base,
    float eps
) {
    __shared__ float s_buf[256];
    __shared__ float warp_sums[8];
    __shared__ uint8_t s_uk[256];
    __shared__ uint8_t s_uv[256];
    int bid = blockIdx.x;
    int i = threadIdx.x; // 0..255
    int pos = d_pos[0];

    bool is_q = (bid < n_head);
    int h = is_q ? bid : (bid - n_head);
    float val;
    if (is_q) {
        const float* src = qg_full + h * (2 * head_dim);
        val = src[i];
        gate_out[h * head_dim + i] = src[head_dim + i];
    } else {
        val = k_in[h * head_dim + i];
    }

    float sq = warp_reduce_sum(val * val);
    if ((i & 31) == 0) warp_sums[i >> 5] = sq;
    __syncthreads();
    if (i < 32) {
        float s = (i < 8) ? warp_sums[i] : 0.0f;
        s = warp_reduce_sum(s);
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
        q_out[h * head_dim + i] = out_v;
    } else {
        // 32要素 (ちょうど 1 Warp!) ごと Q4_0 対称量子化 (-7..+7, +8 オフセット -> 1..15)
        float v_val = v_in[h * head_dim + i];
        float mk = warp_reduce_max(fabsf(out_v));
        float mv = warp_reduce_max(fabsf(v_val));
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
            int grp = i >> 5; // 0..7
            __half hsk = __float2half(sk);
            __half hsv = __float2half(sv);
            k_scales[head_tok * 8 + grp] = *reinterpret_cast<const uint16_t*>(&hsk);
            v_scales[head_tok * 8 + grp] = *reinterpret_cast<const uint16_t*>(&hsv);
        }
        __syncthreads();

        // 8要素を 1 個の uint32_t にインターリーブ配置 (Magic-FP16 LOP3 1命令展開用!)
        if (i < 32) {
            int b = i * 8;
            uint32_t pk = (static_cast<uint32_t>(s_uk[b+0]) <<  0) | (static_cast<uint32_t>(s_uk[b+2]) <<  4)
                        | (static_cast<uint32_t>(s_uk[b+4]) <<  8) | (static_cast<uint32_t>(s_uk[b+6]) << 12)
                        | (static_cast<uint32_t>(s_uk[b+1]) << 16) | (static_cast<uint32_t>(s_uk[b+3]) << 20)
                        | (static_cast<uint32_t>(s_uk[b+5]) << 24) | (static_cast<uint32_t>(s_uk[b+7]) << 28);
            uint32_t pv = (static_cast<uint32_t>(s_uv[b+0]) <<  0) | (static_cast<uint32_t>(s_uv[b+2]) <<  4)
                        | (static_cast<uint32_t>(s_uv[b+4]) <<  8) | (static_cast<uint32_t>(s_uv[b+6]) << 12)
                        | (static_cast<uint32_t>(s_uv[b+1]) << 16) | (static_cast<uint32_t>(s_uv[b+3]) << 20)
                        | (static_cast<uint32_t>(s_uv[b+5]) << 24) | (static_cast<uint32_t>(s_uv[b+7]) << 28);
            k_cache[head_tok * 32 + i] = pk;
            v_cache[head_tok * 32 + i] = pv;
        }

        // Quest Page-Level Min/Max 更新 (128トークン単位、ロックフリー!)
        if (k_page_min && k_page_max) {
            int max_pages = (max_ctx + ATTN_PAGE_SIZE - 1) / ATTN_PAGE_SIZE;
            int page = pos / ATTN_PAGE_SIZE;
            size_t poff = (static_cast<size_t>(h) * max_pages + page) * 256 + i;
            if ((pos & (ATTN_PAGE_SIZE - 1)) == 0) {
                __half hk = __float2half(out_v);
                uint16_t bits = *reinterpret_cast<const uint16_t*>(&hk);
                k_page_min[poff] = bits;
                k_page_max[poff] = bits;
            } else {
                uint16_t old_min_b = k_page_min[poff];
                uint16_t old_max_b = k_page_max[poff];
                float mn = fminf(__half2float(*reinterpret_cast<const __half*>(&old_min_b)), out_v);
                float mx = fmaxf(__half2float(*reinterpret_cast<const __half*>(&old_max_b)), out_v);
                __half hmn = __float2half(mn);
                __half hmx = __float2half(mx);
                k_page_min[poff] = *reinterpret_cast<const uint16_t*>(&hmn);
                k_page_max[poff] = *reinterpret_cast<const uint16_t*>(&hmx);
            }
        }
    }
}

// 10a. Quest Page-Level Sparse Attention 選択カーネル (Stage 0)
//      Grid = n_head_kv (4 Blocks), Block = 256 (8 Warps: 1 Warp = 1 ページ並列評価!)
//      - 各 KV Head の 6 個の Q Head の要素別 [q_lo, q_hi] と [k_page_min, k_page_max] から厳密上界スコアを算出
//      - 先頭 2 ページ (256 tok Sink) + 末尾 16 ページ (2048 tok Local Window) を無条件保持
//      - 残りを 10 回二分探索 O(N) で Top-K 選択し、g_attn_sel_pages へ出力 (CUDA Graph 完全対応!)
constexpr int ATTN_MAX_PAGES = 2560; // 最大 327,680 トークン

__global__ void full_attn_quest_select_kernel(
    const float* __restrict__ q,            // [n_head, 256]
    const uint16_t* __restrict__ k_page_min,// [n_head_kv, max_pages, 256] FP16
    const uint16_t* __restrict__ k_page_max,// [n_head_kv, max_pages, 256] FP16
    int* __restrict__ sel_pages,            // [n_head_kv, ATTN_MAX_PAGES]
    int n_head,
    int n_head_kv,
    int max_ctx,
    const int* __restrict__ d_pos,
    int sparse_budget
) {
    int seq_len = d_pos[0] + 1;
    if (sparse_budget <= 0 || seq_len <= sparse_budget) return;

    __shared__ float s_q_lo[256];
    __shared__ float s_q_hi[256];
    __shared__ float s_scores[ATTN_MAX_PAGES];
    __shared__ float s_warp_min[8];
    __shared__ float s_warp_max[8];
    __shared__ int   s_cnt;

    int kv_h = blockIdx.x;  // 0..3
    int tid  = threadIdx.x; // 0..255
    int w    = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31

    int gqa_rep = n_head / n_head_kv; // 6
    int max_pages = (max_ctx + ATTN_PAGE_SIZE - 1) / ATTN_PAGE_SIZE;
    int num_pages = (seq_len + ATTN_PAGE_SIZE - 1) / ATTN_PAGE_SIZE;
    if (num_pages > ATTN_MAX_PAGES) num_pages = ATTN_MAX_PAGES;
    int target_pages = sparse_budget / ATTN_PAGE_SIZE;
    if (target_pages > num_pages) target_pages = num_pages;

    // 1. 6 個の Q Head の要素別 [q_lo, q_hi] を SMEM へ計算
    float q_lo = 1e30f, q_hi = -1e30f;
    #pragma unroll
    for (int r = 0; r < 6; ++r) {
        if (r < gqa_rep) {
            float qv = q[(kv_h * gqa_rep + r) * 256 + tid];
            q_lo = fminf(q_lo, qv);
            q_hi = fmaxf(q_hi, qv);
        }
    }
    s_q_lo[tid] = q_lo;
    s_q_hi[tid] = q_hi;
    __syncthreads();

    // 2. 全ページの厳密上界スコアを 8 Warp 並列で算出 (1 Warp = 1 ページ、各スレッド 8 次元担当!)
    float qlo_r[8], qhi_r[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        qlo_r[k] = s_q_lo[lane * 8 + k];
        qhi_r[k] = s_q_hi[lane * 8 + k];
    }

    const uint4* kmin_head = reinterpret_cast<const uint4*>(k_page_min + static_cast<size_t>(kv_h) * max_pages * 256);
    const uint4* kmax_head = reinterpret_cast<const uint4*>(k_page_max + static_cast<size_t>(kv_h) * max_pages * 256);

    float my_min = 1e30f, my_max = -1e30f;
    int local_start = num_pages - 16;
    for (int p = w; p < num_pages; p += 8) {
        if (p < 2 || p >= local_start) {
            if (lane == 0) s_scores[p] = 1e30f;
            continue;
        }
        uint4 mn4 = __ldg(&kmin_head[static_cast<size_t>(p) * 32 + lane]);
        uint4 mx4 = __ldg(&kmax_head[static_cast<size_t>(p) * 32 + lane]);
        float2 mn0 = __half22float2(*reinterpret_cast<const __half2*>(&mn4.x));
        float2 mn1 = __half22float2(*reinterpret_cast<const __half2*>(&mn4.y));
        float2 mn2 = __half22float2(*reinterpret_cast<const __half2*>(&mn4.z));
        float2 mn3 = __half22float2(*reinterpret_cast<const __half2*>(&mn4.w));
        float2 mx0 = __half22float2(*reinterpret_cast<const __half2*>(&mx4.x));
        float2 mx1 = __half22float2(*reinterpret_cast<const __half2*>(&mx4.y));
        float2 mx2 = __half22float2(*reinterpret_cast<const __half2*>(&mx4.z));
        float2 mx3 = __half22float2(*reinterpret_cast<const __half2*>(&mx4.w));

        auto ub_dim = [](float ql, float qh, float kl, float kh) __attribute__((always_inline)) -> float {
            return fmaxf(fmaxf(ql * kl, ql * kh), fmaxf(qh * kl, qh * kh));
        };
        float sum = ub_dim(qlo_r[0], qhi_r[0], mn0.x, mx0.x)
                  + ub_dim(qlo_r[1], qhi_r[1], mn0.y, mx0.y)
                  + ub_dim(qlo_r[2], qhi_r[2], mn1.x, mx1.x)
                  + ub_dim(qlo_r[3], qhi_r[3], mn1.y, mx1.y)
                  + ub_dim(qlo_r[4], qhi_r[4], mn2.x, mx2.x)
                  + ub_dim(qlo_r[5], qhi_r[5], mn2.y, mx2.y)
                  + ub_dim(qlo_r[6], qhi_r[6], mn3.x, mx3.x)
                  + ub_dim(qlo_r[7], qhi_r[7], mn3.y, mx3.y);
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            s_scores[p] = sum;
            my_min = fminf(my_min, sum);
            my_max = fmaxf(my_max, sum);
        }
    }
    if (lane == 0) {
        s_warp_min[w] = my_min;
        s_warp_max[w] = my_max;
    }
    __syncthreads();

    // 3. 10 回二分探索で Top-K 閾値 tau を O(N) 決定!
    float lo = s_warp_min[0], hi = s_warp_max[0];
    #pragma unroll
    for (int k = 1; k < 8; ++k) {
        lo = fminf(lo, s_warp_min[k]);
        hi = fmaxf(hi, s_warp_max[k]);
    }
    if (lo > hi) { lo = 0.0f; hi = 0.0f; }

    #pragma unroll
    for (int iter = 0; iter < 10; ++iter) {
        float mid = 0.5f * (lo + hi);
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        int c = 0;
        for (int p = tid; p < num_pages; p += 256) {
            if (s_scores[p] >= mid) c++;
        }
        c = warp_reduce_sum(static_cast<float>(c));
        if (lane == 0 && c > 0) atomicAdd(&s_cnt, c);
        __syncthreads();
        if (s_cnt >= target_pages) lo = mid;
        else hi = mid;
    }
    float tau = lo;

    // 4. 閾値以上のページを sel_pages[kv_h][0..target_pages-1] へ書き出し
    if (tid == 0) s_cnt = 0;
    __syncthreads();
    int* dst = sel_pages + kv_h * ATTN_MAX_PAGES;
    // Pass 1: score > tau (必須ページ含む)
    for (int p = tid; p < num_pages; p += 256) {
        if (s_scores[p] > tau) {
            int idx = atomicAdd(&s_cnt, 1);
            if (idx < target_pages) dst[idx] = p;
        }
    }
    __syncthreads();
    // Pass 2: 同点 (score == tau または残り) を target_pages まで埋める
    for (int p = tid; p < num_pages; p += 256) {
        if (s_scores[p] <= tau && s_scores[p] >= tau - 1e-4f) {
            int idx = atomicAdd(&s_cnt, 1);
            if (idx < target_pages) dst[idx] = p;
        }
    }
    __syncthreads();
    // 万一不足した場合の安全フォールバック
    if (s_cnt < target_pages) {
        for (int p = tid; p < num_pages; p += 256) {
            if (s_scores[p] < tau - 1e-4f) {
                int idx = atomicAdd(&s_cnt, 1);
                if (idx < target_pages) dst[idx] = p;
            }
        }
    }
}

// 10b. Full Attention 1トークンデコード: Head-Major Q4_0 GQA-Shared Split-112 6-Tok + FP16 hacc + Quest Sparse 対応!
//      - Dense 時 (sparse_budget == 0 || seq_len <= sparse_budget): 全トークン走査 (0-spill, 8 Blks/SM = 75% Occupancy!)
//      - Quest Sparse 時 (sparse_budget > 0 && seq_len > sparse_budget): 選択された Top-K ページのみ仮想連続インデックスで走査!
constexpr int ATTN_SPLIT_S = 112;

__global__ __launch_bounds__(192, 8)
void full_attn_splitkv_stage1_kernel(
    const float* __restrict__ q,          // [n_head, 256]
    const uint32_t* __restrict__ k_cache, // [n_head_kv, max_ctx, 32] Head-Major Q4_0
    const uint32_t* __restrict__ v_cache, // [n_head_kv, max_ctx, 32] Head-Major Q4_0
    const uint16_t* __restrict__ k_scales,// [n_head_kv, max_ctx, 8] FP16
    const uint16_t* __restrict__ v_scales,// [n_head_kv, max_ctx, 8] FP16
    const int* __restrict__ sel_pages,    // [n_head_kv, ATTN_MAX_PAGES] (Quest 選択ページID)
    float* __restrict__ part_m,           // [n_head, SPLIT_S]
    float* __restrict__ part_l,           // [n_head, SPLIT_S]
    float* __restrict__ part_acc,         // [n_head, SPLIT_S, 256]
    int n_head,
    int n_head_kv,
    int max_ctx,
    const int* __restrict__ d_pos,
    int sparse_budget
) {
    // 6 トークン x 32 uint4 (512B/tok) x 2 (K+V 同時) = 6,144 B (0-conflict LDS.128!)
    __shared__ uint4 s_k[6][32];
    __shared__ uint4 s_v[6][32];

    int kv_h = blockIdx.x;  // 0..3
    int sp   = blockIdx.y;  // 0..111
    int tid  = threadIdx.x; // 0..191 (6 Warps)
    int w    = tid >> 5;    // 0..5
    int lane = tid & 31;    // 0..31
    int grp  = lane >> 2;   // 0..7 (32要素スケールグループ番号)

    int gqa_rep = n_head / n_head_kv; // 6
    int h = kv_h * gqa_rep + w;
    int seq_len = d_pos[0] + 1;
    bool use_sparse = (sparse_budget > 0 && seq_len > sparse_budget);
    int eff_len = use_sparse ? sparse_budget : seq_len;

    int chunk = (eff_len + ATTN_SPLIT_S - 1) / ATTN_SPLIT_S;
    int t_start = sp * chunk;
    int t_end   = t_start + chunk;
    if (t_end > eff_len) t_end = eff_len;

    if (t_start >= t_end) {
        if (lane == 0) {
            part_m[h * ATTN_SPLIT_S + sp] = -1e30f;
            part_l[h * ATTN_SPLIT_S + sp] = 0.0f;
        }
        return;
    }

    const float q_scale = 1.0f / 16.0f;
    const float4* q4 = reinterpret_cast<const float4*>(q + h * 256);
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
    const int* spages = sel_pages + kv_h * ATTN_MAX_PAGES;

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

    auto map_tok = [&](int vt) __attribute__((always_inline)) -> int {
        if (!use_sparse) return vt;
        int p = spages[vt >> 7];
        int real_t = (p << 7) | (vt & 127);
        return (real_t < seq_len) ? real_t : (seq_len - 1);
    };

    // メイン高速パス: フル 6 トークン (分岐ゼロ + FP16 hacc0..3 でレジスタ 34本・0-spill!)
    int t_base = t_start;
    for (; t_base + 6 <= t_end; t_base += 6) {
        int t_load = map_tok(t_base + w);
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

        // 1-Shot 並列 __expf: lane 0..5 = w_exp[0..5], lane 6 = alpha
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
        acc_v(w0, 0);
        acc_v(w1, 1);
        acc_v(w2, 2);
        acc_v(w3, 3);
        acc_v(w4, 4);
        acc_v(w5, 5);

        if (t_base + 6 < t_end) __syncthreads();
    }

    // 端数パス (最大 5 トークン)
    if (t_base < t_end) {
        int n_tok = t_end - t_base;
        if (t_base + w < t_end) {
            int t_load = map_tok(t_base + w);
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
            float sc = warp_reduce_sum(df.x + df.y);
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

    if (lane == 0) {
        part_m[h * ATTN_SPLIT_S + sp] = m_w;
        part_l[h * ATTN_SPLIT_S + sp] = l_w;
    }
    float2 f0 = __half22float2(hacc0);
    float2 f1 = __half22float2(hacc1);
    float2 f2 = __half22float2(hacc2);
    float2 f3 = __half22float2(hacc3);
    float4* dst4 = reinterpret_cast<float4*>(part_acc + (static_cast<size_t>(h) * ATTN_SPLIT_S + sp) * 256);
    dst4[lane * 2 + 0] = make_float4(f0.x, f0.y, f1.x, f1.y);
    dst4[lane * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
}

__global__ void full_attn_splitkv_stage2_kernel(
    const float* __restrict__ part_m,   // [n_head, SPLIT_S]
    const float* __restrict__ part_l,   // [n_head, SPLIT_S]
    const float* __restrict__ part_acc, // [n_head, SPLIT_S, 256]
    const float* __restrict__ gate,     // [n_head, 256]
    float* __restrict__ out,            // [n_head, 256]
    int n_head
) {
    int h = blockIdx.x;
    if (h >= n_head) return;
    int i = threadIdx.x; // 0..255

    float m_glob = -1e30f;
    #pragma unroll
    for (int sp = 0; sp < ATTN_SPLIT_S; ++sp) {
        float l_sp = part_l[h * ATTN_SPLIT_S + sp];
        if (l_sp > 0.0f) {
            m_glob = fmaxf(m_glob, part_m[h * ATTN_SPLIT_S + sp]);
        }
    }

    float l_glob = 0.0f;
    float a_glob = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < ATTN_SPLIT_S; ++sp) {
        float l_sp = part_l[h * ATTN_SPLIT_S + sp];
        if (l_sp > 0.0f) {
            float c = __expf(part_m[h * ATTN_SPLIT_S + sp] - m_glob);
            l_glob += l_sp * c;
            a_glob += part_acc[(static_cast<size_t>(h) * ATTN_SPLIT_S + sp) * 256 + i] * c;
        }
    }
    float g = gate[h * 256 + i];
    float g_sig = 1.0f / (1.0f + __expf(-g));
    out[h * 256 + i] = (a_glob / l_glob) * g_sig;
}

// 11. 2段並列 GPU Argmax (56 Blocks x 256 threads -> 1 Block 64 threads: 0.41ms -> 0.02ms!)
__global__ void argmax_stage1_kernel(
    const float* __restrict__ x,
    int n,
    float* __restrict__ block_vals,
    int* __restrict__ block_idxs
) {
    __shared__ float s_val[256];
    __shared__ int   s_idx[256];
    int tid = threadIdx.x;
    int gid = blockIdx.x * 256 + tid;
    int stride = gridDim.x * 256;

    float best_v = -1e30f;
    int best_i = 0;
    for (int i = gid; i < n; i += stride) {
        float v = x[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid]) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_vals[blockIdx.x] = s_val[0];
        block_idxs[blockIdx.x] = s_idx[0];
    }
}

__global__ void argmax_stage2_kernel(
    const float* __restrict__ block_vals,
    const int* __restrict__ block_idxs,
    int num_blocks,
    int* __restrict__ out_idx
) {
    __shared__ float s_val[64];
    __shared__ int   s_idx[64];
    int tid = threadIdx.x;
    if (tid < num_blocks) {
        s_val[tid] = block_vals[tid];
        s_idx[tid] = block_idxs[tid];
    } else {
        s_val[tid] = -1e30f;
        s_idx[tid] = 0;
    }
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_val[tid + s] > s_val[tid]) {
                s_val[tid] = s_val[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_idx[0] = s_idx[0];
}

// 12. GPU 完結 PQ2_0 Embedding ルックアップ + 逆 Hadamard 融合カーネル (CPU デ量子化 & 20KB HtoD 完全消滅!)
//     Grid = n_embd / 1024 (5), Block = 512
__global__ void pq2_0_embd_lookup_kernel(
    const uint8_t* __restrict__ embd_raw, // [n_vocab, (n_embd/128)*34] 生 PQ2_0 バイト列
    const int* __restrict__ d_token_id,   // [1]
    const float* __restrict__ signs,      // nullptr 可 (inv_hadamard 時のみ使用)
    float* __restrict__ x_out,            // [n_embd]
    int n_embd,
    int apply_inv_hadamard
) {
    __shared__ float s[1024];
    int blk = blockIdx.x;
    int tid = threadIdx.x; // 0..511
    int lane = tid & 31;
    int base = blk * 1024;
    if (base >= n_embd) return;

    int token_id = d_token_id[0];
    size_t row_bytes = static_cast<size_t>(n_embd / 128) * 34;
    const uint8_t* row = embd_raw + static_cast<size_t>(token_id) * row_bytes;

    // 各スレッドが連続する 2 要素 (e0=2*tid, e1=2*tid+1) を同一バイトからデコード
    int e0 = base + 2 * tid;
    int g = e0 >> 7;        // group index
    int local = e0 & 127;   // 0..126 (偶数)
    int q = local >> 2;     // 0..31
    int sub = local & 3;    // 0 or 2

    const uint8_t* blk_ptr = row + static_cast<size_t>(g) * 34;
    uint16_t d_bits = static_cast<uint16_t>(blk_ptr[0]) | (static_cast<uint16_t>(blk_ptr[1]) << 8);
    float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    uint8_t byte_val = blk_ptr[2 + q];
    float x0 = static_cast<float>(static_cast<int>((byte_val >> (sub * 2)) & 0x03u) - 1) * d;
    float x1 = static_cast<float>(static_cast<int>((byte_val >> ((sub + 1) * 2)) & 0x03u) - 1) * d;

    if (!apply_inv_hadamard) {
        float2* out2 = reinterpret_cast<float2*>(x_out + base);
        out2[tid] = make_float2(x0, x1);
        return;
    }

    // 逆 FWHT-1024 (下位 6 段 Warp Shuffle + 上位 4 段 SMEM)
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
    s[2 * tid]     = v0;
    s[2 * tid + 1] = v1;
    __syncthreads();

    #pragma unroll
    for (int len = 64; len < 1024; len <<= 1) {
        int group = tid / len;
        int offset = tid & (len - 1);
        int idx0 = group * (len << 1) + offset;
        int idx1 = idx0 + len;
        float a = s[idx0];
        float b = s[idx1];
        s[idx0] = a + b;
        s[idx1] = a - b;
        __syncthreads();
    }

    const float scale = 1.0f / 32.0f;
    float o0 = s[2 * tid]     * scale;
    float o1 = s[2 * tid + 1] * scale;
    if (signs) {
        const float2* sg2 = reinterpret_cast<const float2*>(signs + base);
        float2 sg = sg2[tid];
        o0 *= sg.x;
        o1 *= sg.y;
    }
    float2* out2 = reinterpret_cast<float2*>(x_out + base);
    out2[tid] = make_float2(o0, o1);
}

// 静的小バッファ (Argmax 224B + Split-KV FlashDecoding 774KB, CUDA Graph 完全対応)
__device__ float g_argmax_bvals[64];
__device__ int   g_argmax_bidxs[64];
__device__ float g_attn_part_m[24 * ATTN_SPLIT_S];
__device__ float g_attn_part_l[24 * ATTN_SPLIT_S];
__device__ float g_attn_part_acc[24 * ATTN_SPLIT_S * 256];
__device__ int   g_attn_sel_pages[4 * ATTN_MAX_PAGES];

extern "C" {

int qwen35_rms_norm(const float* d_x, const float* d_w, float* d_out, int n, float eps) {
    rms_norm_kernel<<<1, 256, 0, g_swar_stream>>>(d_x, d_w, d_out, n, eps);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_add_rms_norm(float* d_x, const float* d_res, const float* d_w, float* d_out, int n, float eps) {
    add_rms_norm_kernel<<<1, 1024, 0, g_swar_stream>>>(d_x, d_res, d_w, d_out, n, eps);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_hadamard_fwd(const float* d_in, const float* d_signs, float* d_out, int n) {
    int blocks = n / 1024;
    hadamard_1024_kernel<false><<<blocks, 512, 0, g_swar_stream>>>(d_in, d_signs, d_out, n, nullptr, 0);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_hadamard_fwd_and_zero(
    const float* d_in, const float* d_signs, float* d_out, int n, float* d_zero_buf, int zero_n
) {
    int blocks = n / 1024;
    hadamard_1024_kernel<false><<<blocks, 512, 0, g_swar_stream>>>(d_in, d_signs, d_out, n, d_zero_buf, zero_n);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_swiglu_hadamard_zero(
    const float* d_gate, const float* d_up, const float* d_signs,
    float* d_out, int n, float* d_zero_buf, int zero_n
) {
    int blocks = n / 1024;
    swiglu_hadamard_zero_kernel<<<blocks, 512, 0, g_swar_stream>>>(
        d_gate, d_up, d_signs, d_out, n, d_zero_buf, zero_n
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen35_add_rms_norm_hadamard_zero(
    float* d_x, const float* d_res, const float* d_w, const float* d_signs,
    float* d_x_norm_out, float* d_x_rot_out, int n, float eps,
    float* d_zero_buf, int zero_n
) {
    add_rms_norm_hadamard_zero_kernel<<<1, 512, 0, g_swar_stream>>>(
        d_x, d_res, d_w, d_signs, d_x_norm_out, d_x_rot_out, n, eps, d_zero_buf, zero_n
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen35_hadamard_inv(const float* d_in, const float* d_signs, float* d_out, int n) {
    int blocks = n / 1024;
    hadamard_1024_kernel<true><<<blocks, 512, 0, g_swar_stream>>>(d_in, d_signs, d_out, n, nullptr, 0);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_hadamard_quant_g128_1plane(
    const float* d_in, const float* d_signs,
    uint32_t* d_x_pos, uint32_t* d_x_neg, float* d_alpha_x, int n
) {
    int blocks = n / 1024;
    hadamard_quant_g128_kernel<1><<<blocks, 512, 0, g_swar_stream>>>(
        d_in, d_signs, d_x_pos, d_x_neg, nullptr, nullptr, d_alpha_x, n
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen35_hadamard_quant_g128_2plane(
    const float* d_in, const float* d_signs,
    uint32_t* d_x_hi_pos, uint32_t* d_x_hi_neg,
    uint32_t* d_x_lo_pos, uint32_t* d_x_lo_neg,
    float* d_alpha_x, int n
) {
    int blocks = n / 1024;
    hadamard_quant_g128_kernel<2><<<blocks, 512, 0, g_swar_stream>>>(
        d_in, d_signs, d_x_hi_pos, d_x_hi_neg, d_x_lo_pos, d_x_lo_neg, d_alpha_x, n
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen35_gdn_permute_v_grouped(const float* d_in, float* d_out, int hd, int nk, int rep) {
    int total = hd * nk * rep;
    int blocks = (total + 255) / 256;
    gdn_permute_v_grouped_kernel<<<blocks, 256, 0, g_swar_stream>>>(d_in, d_out, hd, nk, rep);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_add_inplace(float* d_dst, const float* d_src, int n) {
    int blocks = (n + 255) / 256;
    add_inplace_kernel<<<blocks, 256, 0, g_swar_stream>>>(d_dst, d_src, n);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_swiglu(const float* d_gate, const float* d_up, float* d_out, int n) {
    int blocks = (n + 255) / 256;
    swiglu_kernel<<<blocks, 256, 0, g_swar_stream>>>(d_gate, d_up, d_out, n);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_f32_gemv(const float* d_w, const float* d_x, float* d_y, int M, int K) {
    f32_gemv_kernel<<<M, 256, 0, g_swar_stream>>>(d_w, d_x, d_y, M, K);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_f16_gemv(const uint16_t* d_w_f16, const float* d_x, float* d_y, int M, int K) {
    f16_gemv_kernel<<<M, 256, 0, g_swar_stream>>>(d_w_f16, d_x, d_y, M, K);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_f16_gemv_aux(const uint16_t* d_w_f16, const float* d_x, float* d_y, int M, int K) {
    f16_gemv_kernel<<<M, 256, 0, g_aux_stream>>>(d_w_f16, d_x, d_y, M, K);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_gdn_conv1d_silu(
    float* d_conv_state, const float* d_qkv_new, const float* d_conv_weight, float* d_conv_out, int conv_dim
) {
    int blocks = (conv_dim + 255) / 256;
    gdn_conv1d_silu_kernel<<<blocks, 256, 0, g_swar_stream>>>(d_conv_state, d_qkv_new, d_conv_weight, d_conv_out, conv_dim);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_gdn_step_fused(
    const float* d_conv_qkv, const float* d_z_gate,
    const float* d_beta_raw, const float* d_alpha_raw,
    const float* d_dt_bias, const float* d_ssm_a, const float* d_ssm_norm_w,
    uint16_t* d_ssm_state_f16, float* d_out,
    int num_k_heads, int num_v_heads, float eps
) {
    gdn_step_fused_kernel<<<num_v_heads, 128, 0, g_swar_stream>>>(
        d_conv_qkv, d_z_gate, d_beta_raw, d_alpha_raw,
        d_dt_bias, d_ssm_a, d_ssm_norm_w, d_ssm_state_f16, d_out,
        num_k_heads, num_v_heads, eps
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen35_gdn_step_1pass_permute(
    const float* d_conv_qkv, const float* d_z_gate,
    const float* d_beta_raw, const float* d_alpha_raw,
    const float* d_dt_bias, const float* d_ssm_a, const float* d_ssm_norm_w,
    uint16_t* d_ssm_state_f16, float* /*d_tmp_raw*/, float* d_out_perm,
    int num_k_heads, int num_v_heads, float eps
) {
    gdn_state_update_1pass_permute_kernel<<<num_v_heads, 512, 0, g_swar_stream>>>(
        d_conv_qkv, d_z_gate, d_beta_raw, d_alpha_raw, d_dt_bias, d_ssm_a,
        d_ssm_norm_w, d_ssm_state_f16, d_out_perm, num_k_heads, num_v_heads, eps
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen35_full_attn_qkv_prep(
    const float* d_qg_full, const float* d_k_in, const float* d_v_in,
    const float* d_q_norm_w, const float* d_k_norm_w,
    float* d_q_out, float* d_gate_out,
    uint32_t* d_k_cache, uint32_t* d_v_cache,
    uint16_t* d_k_scales, uint16_t* d_v_scales,
    uint16_t* d_k_page_min, uint16_t* d_k_page_max,
    int n_head, int n_head_kv, int head_dim, int n_rot, int max_ctx, const int* d_pos, float freq_base, float eps
) {
    full_attn_qkv_prep_fused_kernel<<<n_head + n_head_kv, head_dim, 0, g_swar_stream>>>(
        d_qg_full, d_k_in, d_v_in, d_q_norm_w, d_k_norm_w,
        d_q_out, d_gate_out, d_k_cache, d_v_cache, d_k_scales, d_v_scales,
        d_k_page_min, d_k_page_max,
        n_head, n_head_kv, head_dim, n_rot, max_ctx, d_pos, freq_base, eps
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen35_full_attn_decode(
    const float* d_q, const float* d_gate,
    const uint32_t* d_k_cache, const uint32_t* d_v_cache,
    const uint16_t* d_k_scales, const uint16_t* d_v_scales,
    const uint16_t* d_k_page_min, const uint16_t* d_k_page_max,
    float* d_out, int n_head, int n_head_kv, int /*head_dim*/, int max_ctx, const int* d_pos,
    int sparse_budget
) {
    float *pm = nullptr, *pl = nullptr, *pacc = nullptr;
    int *psel = nullptr;
    cudaGetSymbolAddress(reinterpret_cast<void**>(&pm), g_attn_part_m);
    cudaGetSymbolAddress(reinterpret_cast<void**>(&pl), g_attn_part_l);
    cudaGetSymbolAddress(reinterpret_cast<void**>(&pacc), g_attn_part_acc);
    cudaGetSymbolAddress(reinterpret_cast<void**>(&psel), g_attn_sel_pages);

    if (sparse_budget > 0 && d_k_page_min && d_k_page_max) {
        full_attn_quest_select_kernel<<<n_head_kv, 256, 0, g_swar_stream>>>(
            d_q, d_k_page_min, d_k_page_max, psel, n_head, n_head_kv, max_ctx, d_pos, sparse_budget
        );
        cudaError_t err0 = cudaGetLastError();
        if (err0 != cudaSuccess) return static_cast<int>(err0);
    }

    dim3 grid1(n_head_kv, ATTN_SPLIT_S); // 4 x 112 = 448 Blocks (56 SM x 8 Blks/SM!)
    int gqa_rep = n_head / n_head_kv;    // 6 -> 192 threads
    full_attn_splitkv_stage1_kernel<<<grid1, gqa_rep * 32, 0, g_swar_stream>>>(
        d_q, d_k_cache, d_v_cache, d_k_scales, d_v_scales, psel,
        pm, pl, pacc, n_head, n_head_kv, max_ctx, d_pos, sparse_budget
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    full_attn_splitkv_stage2_kernel<<<n_head, 256, 0, g_swar_stream>>>(
        pm, pl, pacc, d_gate, d_out, n_head
    );
    return static_cast<int>(cudaGetLastError());
}

int qwen35_argmax(const float* d_x, int n, int* d_out_idx) {
    float* bvals = nullptr;
    int* bidxs = nullptr;
    cudaGetSymbolAddress(reinterpret_cast<void**>(&bvals), g_argmax_bvals);
    cudaGetSymbolAddress(reinterpret_cast<void**>(&bidxs), g_argmax_bidxs);
    argmax_stage1_kernel<<<56, 256, 0, g_swar_stream>>>(d_x, n, bvals, bidxs);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    argmax_stage2_kernel<<<1, 64, 0, g_swar_stream>>>(bvals, bidxs, 56, d_out_idx);
    return static_cast<int>(cudaGetLastError());
}

int qwen35_pq2_0_embd_lookup(
    const uint8_t* d_embd_raw, const int* d_token_id, const float* d_signs,
    float* d_x_out, int n_embd, int apply_inv_hadamard
) {
    int blocks = n_embd / 1024;
    pq2_0_embd_lookup_kernel<<<blocks, 512, 0, g_swar_stream>>>(
        d_embd_raw, d_token_id, d_signs, d_x_out, n_embd, apply_inv_hadamard
    );
    return static_cast<int>(cudaGetLastError());
}

int swar_cuda_memset_zero(void* ptr, size_t bytes) {
    return static_cast<int>(cudaMemset(ptr, 0, bytes));
}

} // extern "C"
