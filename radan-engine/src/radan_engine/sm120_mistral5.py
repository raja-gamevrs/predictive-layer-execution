"""Native Blackwell sm_120a CUDA C++ / PTX 8.8 kernels for Mistral 5 Nano 95B.

Compiled in-process via NVRTC (`cuda_jit.py`, zero external `nvcc`/`cl.exe` required):
  - `mxfp8_gemv_sm120`: MXFP8 (E4M3FN + block-32 UE8M0) GEMV / M<=4 batch-invariant kernel.
  - `moe_up_relu2_sm120` & `moe_down_combine_sm120`: Fused 2-launch routed MXFP4 MoE reading
    directly from per-expert 64-bit pointer tables (transparently VRAM or Windows UVA pinned RAM!).
  - `wide_step_sm120`: Fused 3-stream wide residual update + 1 or 2 RMSNorm'd reads.
  - `gdp_step_sm120`: Fused 1-launch Gated DeltaProduct (conv4 + L2-norm + 3x Householder + gate + norm)
    with full head state `S[h, 64, 128]` held in registers!
  - `sdsa_causal_attend_sm120`: Zero-CPU-sync GPU SDSA sparse/causal MQA attention (CUDA-graph safe!).
"""

from __future__ import annotations

import torch

from radan_engine.cuda_jit import CudaKernel, compile_module

_CUDA_SRC = r"""
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ u16 f32_to_bf16(float f) {
    u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h;
}
__device__ __forceinline__ float bf16_to_f32(u16 b) {
    return __uint_as_float(((u32)b) << 16);
}
__device__ __forceinline__ float ue8m0_to_f32(u8 sc) {
    // 2^(sc - 127): exact single bit-shift for sc in [1..254]; handle sc==0 subnormal safely
    return (sc == 0) ? 5.877471754e-39f : __uint_as_float(((u32)sc) << 23);
}
__device__ __forceinline__ float2 e4m3x2_to_f32x2(u32 b2) {
    u32 h2; u16 p = (u16)(b2 & 0xFFFFu);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(p));
    u16 lo = (u16)(h2 & 0xFFFFu), hi = (u16)(h2 >> 16);
    float2 o;
    asm("cvt.f32.f16 %0, %1;" : "=f"(o.x) : "h"(lo));
    asm("cvt.f32.f16 %0, %1;" : "=f"(o.y) : "h"(hi));
    return o;
}
__device__ __forceinline__ float2 e2m1x2_to_f32x2(u32 b) {
    u32 h2;
    asm("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(h2) : "r"(b));
    u16 lo = (u16)(h2 & 0xFFFFu), hi = (u16)(h2 >> 16);
    float2 o;
    asm("cvt.f32.f16 %0, %1;" : "=f"(o.x) : "h"(lo));
    asm("cvt.f32.f16 %0, %1;" : "=f"(o.y) : "h"(hi));
    return o;
}
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ float capped_relu2_f32(float x, float cap) {
    float t = tanhf(x / cap) * cap;
    float r = t > 0.0f ? t : 0.0f;
    return r * r;
}

// ---------- 1. MXFP8 GEMV (M=1..4, K % 512 == 0, exact M=1 vs M=4 parity!) ----------
// 2 warps/row (64 threads/row, 2 rows/CTA). Each thread reads 16 FP8 bytes (uint4) = half of a block-32 group.
__device__ __forceinline__ float dot16_fp8(uint4 w16, const u32* __restrict__ xp) {
    float s = 0.0f;
    u32 words[4] = {w16.x, w16.y, w16.z, w16.w};
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        u32 wd = words[w];
        float2 f0 = e4m3x2_to_f32x2(wd);
        float2 f1 = e4m3x2_to_f32x2(wd >> 16);
        u32 x0 = __ldg(xp + w * 2);
        u32 x1 = __ldg(xp + w * 2 + 1);
        s = fmaf(__uint_as_float(x0 << 16), f0.x, s);
        s = fmaf(__uint_as_float(x0 & 0xFFFF0000u), f0.y, s);
        s = fmaf(__uint_as_float(x1 << 16), f1.x, s);
        s = fmaf(__uint_as_float(x1 & 0xFFFF0000u), f1.y, s);
    }
    return s;
}

extern "C" __global__ __launch_bounds__(128)
void mxfp8_gemv_m1_clean(
    const u16* __restrict__ x,
    const u8* __restrict__ w,
    const u8* __restrict__ sc,
    void* __restrict__ y,
    int N, int K, int out_f32
) {
    int local_row = threadIdx.x >> 6;
    int row = blockIdx.x * 2 + local_row;
    int lane64 = threadIdx.x & 63;
    int wir = lane64 >> 5;
    int lane = lane64 & 31;
    __shared__ float smem[2];
    if (row >= N) return;

    int ng = K >> 5;
    int n_half = K >> 4;
    const u8* wr = w + (u64)row * (u64)K;
    const u8* sr = sc + (u64)row * (u64)ng;
    const u32* xp = (const u32*)x;

    float acc = 0.0f;
    for (int h = lane64; h < n_half; h += 64) {
        uint4 w16;
        asm volatile("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(w16.x), "=r"(w16.y), "=r"(w16.z), "=r"(w16.w)
                     : "l"(wr + (u64)h * 16));
        u32 su;
        asm volatile("ld.global.cs.nc.u8 %0, [%1];" : "=r"(su) : "l"(sr + (h >> 1)));
        float sf = ue8m0_to_f32((u8)su);
        acc = fmaf(dot16_fp8(w16, xp + (u64)h * 8), sf, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0 && wir == 1) smem[local_row] = acc;
    __syncthreads();
    if (lane64 == 0) {
        float res = acc + smem[local_row];
        if (out_f32) ((float*)y)[row] = res;
        else ((u16*)y)[row] = f32_to_bf16(res);
    }
}

extern "C" __global__ __launch_bounds__(128)
void mxfp8_gemv_m4(
    const u16* __restrict__ x,
    const u8* __restrict__ w,
    const u8* __restrict__ sc,
    void* __restrict__ y,
    int M, int N, int K, int out_f32
) {
    int local_row = threadIdx.x >> 6;
    int row = blockIdx.x * 2 + local_row;
    int lane64 = threadIdx.x & 63;
    int wir = lane64 >> 5;
    int lane = lane64 & 31;
    __shared__ float smem[2][4];
    if (row >= N) return;

    int ng = K >> 5;
    int n_half = K >> 4;
    int ku32 = K >> 1;
    const u8* wr = w + (u64)row * (u64)K;
    const u8* sr = sc + (u64)row * (u64)ng;
    const u32* x_base = (const u32*)x;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int h = lane64; h < n_half; h += 64) {
        uint4 w16;
        asm volatile("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(w16.x), "=r"(w16.y), "=r"(w16.z), "=r"(w16.w)
                     : "l"(wr + (u64)h * 16));
        u32 su;
        asm volatile("ld.global.cs.nc.u8 %0, [%1];" : "=r"(su) : "l"(sr + (h >> 1)));
        float sf = ue8m0_to_f32((u8)su);
        const u32* xp = x_base + (u64)h * 8;
        a0 = fmaf(dot16_fp8(w16, xp), sf, a0);
        if (M > 1) a1 = fmaf(dot16_fp8(w16, xp + (u64)ku32), sf, a1);
        if (M > 2) a2 = fmaf(dot16_fp8(w16, xp + (u64)2 * ku32), sf, a2);
        if (M > 3) a3 = fmaf(dot16_fp8(w16, xp + (u64)3 * ku32), sf, a3);
    }
    a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
    if (lane == 0 && wir == 1) {
        smem[local_row][0] = a0; smem[local_row][1] = a1;
        smem[local_row][2] = a2; smem[local_row][3] = a3;
    }
    __syncthreads();
    if (lane64 == 0) {
        float vals[4] = {
            a0 + smem[local_row][0], a1 + smem[local_row][1],
            a2 + smem[local_row][2], a3 + smem[local_row][3],
        };
        for (int m = 0; m < M; ++m) {
            if (out_f32) ((float*)y)[(u64)m * N + row] = vals[m];
            else ((u16*)y)[(u64)m * N + row] = f32_to_bf16(vals[m]);
        }
    }
}

// ---------- 2. Fused Routed MXFP4 MoE (VRAM + Windows UVA pinned-RAM pointer tables!) ----------
__device__ __forceinline__ float dot32_mxfp4_bf16(uint4 w16, const u32* __restrict__ xp) {
    u32 words[4] = {w16.x, w16.y, w16.z, w16.w};
    float s = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        u32 wd = words[w];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            u32 xb = __ldg(xp + w * 4 + i);
            float2 wf = e2m1x2_to_f32x2((wd >> (i * 8)) & 0xFFu);
            s = fmaf(__uint_as_float(xb << 16), wf.x, s);
            s = fmaf(__uint_as_float(xb & 0xFFFF0000u), wf.y, s);
        }
    }
    return s;
}

// Grid: (ceil(ff_exp / 4), T * top_k, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void moe_up_relu2_sm120(
    const u16* __restrict__ lat,          // (T, K) BF16
    const long long* __restrict__ top_idx,// (T, top_k) int64
    const u64* __restrict__ w1_ptrs,      // (n_experts,) device/UVA ptrs
    const u64* __restrict__ w1s_ptrs,     // (n_experts,) device/UVA ptrs
    u16* __restrict__ h_out,              // (T * top_k, ff_exp) BF16
    int ff_exp, int K, int top_k, float cap
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= ff_exp) return;

    int tk = blockIdx.y;
    int t = tk / top_k;
    long long eid = top_idx[tk];
    const u8* w1 = (const u8*)w1_ptrs[eid];
    const u8* w1s = (const u8*)w1s_ptrs[eid];

    int ng = K >> 5; // block-32 groups (768/32 = 24 -> 1 single iteration!)
    const u8* wr = w1 + (u64)row * (u64)(K >> 1);
    const u8* sr = w1s + (u64)row * (u64)ng;
    const u32* xp = (const u32*)(lat + (u64)t * K);

    float acc = 0.0f;
    for (int g = lane; g < ng; g += 32) {
        uint4 w16;
        asm volatile("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(w16.x), "=r"(w16.y), "=r"(w16.z), "=r"(w16.w)
                     : "l"(wr + (u64)g * 16));
        u32 su;
        asm volatile("ld.global.cs.nc.u8 %0, [%1];" : "=r"(su) : "l"(sr + g));
        float sf = ue8m0_to_f32((u8)su);
        acc = fmaf(dot32_mxfp4_bf16(w16, xp + (u64)g * 16), sf, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        h_out[(u64)tk * ff_exp + row] = f32_to_bf16(capped_relu2_f32(acc, cap));
    }
}

// Grid: (ceil(latent / 4), T, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void moe_down_combine_sm120(
    const u16* __restrict__ h_in,         // (T * top_k, ff_exp) BF16
    const long long* __restrict__ top_idx,// (T, top_k) int64
    const float* __restrict__ rw,         // (T, top_k) F32
    const u64* __restrict__ w2_ptrs,      // (n_experts,) device/UVA ptrs
    const u64* __restrict__ w2s_ptrs,     // (n_experts,) device/UVA ptrs
    float* __restrict__ out,              // (T, latent) F32
    int latent, int ff_exp, int top_k
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= latent) return;

    int t = blockIdx.y;
    int ng = ff_exp >> 5; // 4096/32 = 128 -> 4 iters!
    int half_ff = ff_exp >> 1;
    float total = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        int tk = t * top_k + k;
        long long eid = top_idx[tk];
        float weight = rw[tk];
        const u8* w2 = (const u8*)w2_ptrs[eid];
        const u8* w2s = (const u8*)w2s_ptrs[eid];
        const u8* wr = w2 + (u64)row * (u64)half_ff;
        const u8* sr = w2s + (u64)row * (u64)ng;
        const u32* xp = (const u32*)(h_in + (u64)tk * ff_exp);

        float acc = 0.0f;
        for (int g = lane; g < ng; g += 32) {
            uint4 w16;
            asm volatile("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(w16.x), "=r"(w16.y), "=r"(w16.z), "=r"(w16.w)
                         : "l"(wr + (u64)g * 16));
            u32 su;
            asm volatile("ld.global.cs.nc.u8 %0, [%1];" : "=r"(su) : "l"(sr + g));
            float sf = ue8m0_to_f32((u8)su);
            acc = fmaf(dot32_mxfp4_bf16(w16, xp + (u64)g * 16), sf, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) total = fmaf(weight, acc, total);
    }
    if (lane == 0) {
        out[(u64)t * latent + row] = total;
    }
}

// ---------- 3. Fused 3-Stream Wide Residual Update + 1 or 2 Normed Reads ----------
// Grid: (T, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256)
void wide_step_sm120(
    float* __restrict__ streams,        // (3, T, D) F32 updated in-place!
    const u16* __restrict__ upd,        // (T, D) BF16 or nullptr
    const float* __restrict__ wr_l,     // (3,) F32 or nullptr
    const float* __restrict__ ret_l,    // (3,) F32 or nullptr
    const float* __restrict__ r0_l,     // (3,) F32
    const float* __restrict__ nw0,      // (D,) F32
    u16* __restrict__ out0,             // (T, D) BF16
    const float* __restrict__ r1_l,     // (3,) F32 or nullptr
    const float* __restrict__ nw1,      // (D,) F32 or nullptr
    u16* __restrict__ out1,             // (T, D) BF16 or nullptr
    int T, int D, int stride_s, float max_forget, float eps, int has_upd, int has_r1
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float smem[8];
    float wr0=0,wr1=0,wr2=0,rt0=1,rt1=1,rt2=1;
    if (has_upd) {
        wr0 = 2.0f / (1.0f + expf(-wr_l[0]));
        wr1 = 2.0f / (1.0f + expf(-wr_l[1]));
        wr2 = 2.0f / (1.0f + expf(-wr_l[2]));
        rt0 = 1.0f - max_forget / (1.0f + expf(ret_l[0]));
        rt1 = 1.0f - max_forget / (1.0f + expf(ret_l[1]));
        rt2 = 1.0f - max_forget / (1.0f + expf(ret_l[2]));
    }
    float rd0_0 = 1.0f / (1.0f + expf(-r0_l[0]));
    float rd0_1 = 1.0f / (1.0f + expf(-r0_l[1]));
    float rd0_2 = 1.0f / (1.0f + expf(-r0_l[2]));
    float rd1_0 = 0, rd1_1 = 0, rd1_2 = 0;
    if (has_r1) {
        rd1_0 = 1.0f / (1.0f + expf(-r1_l[0]));
        rd1_1 = 1.0f / (1.0f + expf(-r1_l[1]));
        rd1_2 = 1.0f / (1.0f + expf(-r1_l[2]));
    }

    u64 stride_s64 = (u64)stride_s;
    u64 base = (u64)t * D;
    float sq0 = 0.0f, sq1 = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float s0 = streams[base + d];
        float s1 = streams[stride_s64 + base + d];
        float s2 = streams[2 * stride_s64 + base + d];
        if (has_upd) {
            float u = bf16_to_f32(upd[base + d]);
            s0 = fmaf(s0, rt0, u * wr0);
            s1 = fmaf(s1, rt1, u * wr1);
            s2 = fmaf(s2, rt2, u * wr2);
            streams[base + d] = s0;
            streams[stride_s64 + base + d] = s1;
            streams[2 * stride_s64 + base + d] = s2;
        }
        float m0 = s0 * rd0_0 + s1 * rd0_1 + s2 * rd0_2;
        sq0 = fmaf(m0, m0, sq0);
        if (has_r1) {
            float m1 = s0 * rd1_0 + s1 * rd1_1 + s2 * rd1_2;
            sq1 = fmaf(m1, m1, sq1);
        }
    }
    int warp = tid >> 5, lane = tid & 31;
    sq0 = warp_sum(sq0);
    if (lane == 0) smem[warp] = sq0;
    __syncthreads();
    float inv0 = 0.0f;
    if (tid == 0) {
        float s = 0.0f;
        for (int i = 0; i < 8; ++i) s += smem[i];
        smem[0] = rsqrtf(s / (float)D + eps);
    }
    __syncthreads();
    inv0 = smem[0];

    float inv1 = 0.0f;
    if (has_r1) {
        sq1 = warp_sum(sq1);
        if (lane == 0) smem[warp] = sq1;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            for (int i = 0; i < 8; ++i) s += smem[i];
            smem[0] = rsqrtf(s / (float)D + eps);
        }
        __syncthreads();
        inv1 = smem[0];
    }

    for (int d = tid; d < D; d += 256) {
        float s0 = streams[base + d];
        float s1 = streams[stride_s64 + base + d];
        float s2 = streams[2 * stride_s64 + base + d];
        float m0 = s0 * rd0_0 + s1 * rd0_1 + s2 * rd0_2;
        out0[base + d] = f32_to_bf16(m0 * inv0 * nw0[d]);
        if (has_r1) {
            float m1 = s0 * rd1_0 + s1 * rd1_1 + s2 * rd1_2;
            out1[base + d] = f32_to_bf16(m1 * inv1 * nw1[d]);
        }
    }
}

// ---------- 4. Fused Gated DeltaProduct (GDP) Decode Kernel ----------
// Grid: (H, 1, 1) = 24 CTAs, Block: (128, 1, 1). Holds entire S[h, V=64, K=128] in registers!
// Exact sequential 4-tap conv + state update + L2-norm + softplus decay + 3x Householder + gate + RMSNorm.
extern "C" __global__ __launch_bounds__(128)
void gdp_step_sm120(
    const float* __restrict__ proj,       // (T, conv_cols + H*V) F32
    const float* __restrict__ ab_raw,     // (T, 2*H) F32
    const float* __restrict__ cw,         // (conv_cols, 4) F32
    const float* __restrict__ a_log,      // (H,) F32
    const float* __restrict__ dt_bias,    // (H,) F32
    const float* __restrict__ norm_w,     // (H*V,) F32
    float* __restrict__ state,            // (H, V, K) F32 updated in-place
    float* __restrict__ conv_state,       // (3, conv_cols) F32 updated in-place
    float* __restrict__ state_hist,       // (T, H, V, K) F32 if save_hist!=0
    float* __restrict__ conv_hist,        // (T, tm1, conv_cols) F32 if save_hist!=0
    u16* __restrict__ out,                // (T, H*V) BF16
    int T, int H, int K, int V, int N_HH, int taps, float qscale, float rms_eps, int save_hist
) {
    int h = blockIdx.x;
    int tid = threadIdx.x; // 0..127 -> column index k in [0..K) when K=128!
    int qc = H * K;
    int kc = H * N_HH * K;
    int vc = H * N_HH * V;
    int conv_cols = qc + kc + vc;
    int proj_stride = conv_cols + H * V;
    int ab_stride = H + H * N_HH;

    // Shared memory for normalized q, k[N], v[N], beta[N], gated output
    __shared__ float s_q[128];
    __shared__ float s_k[3][128];
    __shared__ float s_v[3][64];
    __shared__ float s_beta[3];
    __shared__ float s_decay;
    __shared__ float s_out[64];
    __shared__ float s_red[4];

    // Load S[h, V, K] into registers: thread `tid` owns column `tid` across all v=0..63!
    float S_reg[64];
    float* s_ptr = state + (u64)h * V * K;
    #pragma unroll
    for (int v = 0; v < 64; ++v) {
        S_reg[v] = (v < V && tid < K) ? s_ptr[v * K + tid] : 0.0f;
    }

    float ah_exp = expf(a_log[h]);
    float dt_b = dt_bias[h];
    int tm1 = taps - 1;

    // Helper indices for this head's slice inside conv_cols
    int q_off = h * K;
    int k_off = qc + h * N_HH * K;
    int v_off = qc + kc + h * N_HH * V;
    int g_off = conv_cols + h * V;

    for (int t = 0; t < T; ++t) {
        // 1. Causal depthwise conv + SiLU for q, k[0..2], v[0..2] (parallel across tid!)
        const float* p_cur = proj + (u64)t * proj_stride;
        auto conv_at = [&](int col) -> float {
            float acc = 0.0f;
            for (int j = 0; j < taps; ++j) {
                int src_t = t + j - tm1;
                float xv = (src_t < 0)
                    ? conv_state[(src_t + tm1) * conv_cols + col]
                    : proj[(u64)src_t * proj_stride + col];
                acc = fmaf(xv, cw[col * taps + j], acc);
            }
            return acc / (1.0f + expf(-acc)); // SiLU
        };

        if (tid < K) {
            s_q[tid] = conv_at(q_off + tid);
            for (int jj = 0; jj < N_HH; ++jj) s_k[jj][tid] = conv_at(k_off + jj * K + tid);
        }
        if (tid < V) {
            for (int jj = 0; jj < N_HH; ++jj) s_v[jj][tid] = conv_at(v_off + jj * V + tid);
        }
        __syncthreads();

        // 2. L2-norm q and each k[jj] (eps=1e-6) + compute decay/beta
        int warp = tid >> 5, lane = tid & 31;
        auto l2_norm = [&](float* arr) {
            float x = (tid < K) ? arr[tid] : 0.0f;
            float sq = warp_sum(x * x);
            if (lane == 0) s_red[warp] = sq;
            __syncthreads();
            float inv = rsqrtf(s_red[0] + s_red[1] + s_red[2] + s_red[3] + 1e-6f);
            if (tid < K) arr[tid] = x * inv;
            __syncthreads();
        };
        l2_norm(s_q);
        for (int jj = 0; jj < N_HH; ++jj) l2_norm(s_k[jj]);

        if (tid == 0) {
            float d_in = ab_raw[t * ab_stride + h];
            float sp = (d_in + dt_b > 20.0f) ? (d_in + dt_b) : log1pf(expf(d_in + dt_b));
            s_decay = expf(-ah_exp * sp);
            for (int jj = 0; jj < N_HH; ++jj) {
                float bi = ab_raw[t * ab_stride + H + h * N_HH + jj];
                s_beta[jj] = 1.0f / (1.0f + expf(-bi));
            }
        }
        __syncthreads();

        float dec = s_decay;
        #pragma unroll
        for (int v = 0; v < 64; ++v) S_reg[v] *= dec;

        // 3. 3x Householder updates in registers (thread `tid` owns column `tid`!)
        for (int jj = 0; jj < N_HH; ++jj) {
            float kj = (tid < K) ? s_k[jj][tid] : 0.0f;
            float bj = s_beta[jj];
            for (int v = 0; v < V; ++v) {
                float prod = S_reg[v] * kj;
                float sk = warp_sum(prod);
                if (lane == 0) s_red[warp] = sk;
                __syncthreads();
                float sk_tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
                float delta = bj * (s_v[jj][v] - sk_tot);
                S_reg[v] = fmaf(delta, kj, S_reg[v]);
                __syncthreads();
            }
        }

        // 4. Readout o[v] = sum_k S[v, k] * q[k] * qscale
        float qk = (tid < K) ? s_q[tid] : 0.0f;
        for (int v = 0; v < V; ++v) {
            float ov = warp_sum(S_reg[v] * qk);
            if (lane == 0) s_red[warp] = ov;
            __syncthreads();
            if (tid == 0) s_out[v] = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * qscale;
            __syncthreads();
        }

        // 5. Mamba2 output gate + per-head RMSNorm -> write BF16
        if (tid < V) {
            float gv = p_cur[g_off + tid];
            float gated = s_out[tid] * (gv / (1.0f + expf(-gv)));
            s_out[tid] = gated;
        }
        __syncthreads();
        float gv_sq = (tid < V) ? (s_out[tid] * s_out[tid]) : 0.0f;
        gv_sq = warp_sum(gv_sq);
        if (lane == 0) s_red[warp] = gv_sq;
        __syncthreads();
        if (tid < V) {
            float inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) / (float)V + rms_eps);
            out[(u64)t * (H * V) + h * V + tid] = f32_to_bf16(s_out[tid] * inv * norm_w[h * V + tid]);
        }
        // Optional per-token GDP + conv history snapshot (eliminates full-model replay on rejected MTP drafts!)
        if (save_hist) {
            float* sh = state_hist + ((u64)t * H + h) * V * K;
            #pragma unroll
            for (int v = 0; v < 64; ++v) {
                if (v < V && tid < K) sh[v * K + tid] = S_reg[v];
            }
            for (int slot = 0; slot < tm1; ++slot) {
                int src_t = (t + 1) + slot - tm1;
                auto load_hist_col = [&](int col) -> float {
                    return (src_t < 0)
                        ? conv_state[(src_t + tm1) * conv_cols + col]
                        : proj[(u64)src_t * proj_stride + col];
                };
                u64 ch_base = ((u64)t * tm1 + slot) * conv_cols;
                if (tid < K) {
                    conv_hist[ch_base + q_off + tid] = load_hist_col(q_off + tid);
                    for (int jj = 0; jj < N_HH; ++jj) {
                        conv_hist[ch_base + k_off + jj * K + tid] = load_hist_col(k_off + jj * K + tid);
                    }
                }
                if (tid < V) {
                    for (int jj = 0; jj < N_HH; ++jj) {
                        conv_hist[ch_base + v_off + jj * V + tid] = load_hist_col(v_off + jj * V + tid);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Write final S[h] & conv_state[h] back once!
    #pragma unroll
    for (int v = 0; v < 64; ++v) {
        if (v < V && tid < K) s_ptr[v * K + tid] = S_reg[v];
    }
    // Update conv_state for this head's columns
    for (int slot = 0; slot < tm1; ++slot) {
        int src_t = T + slot - tm1;
        auto load_col = [&](int col) -> float {
            return (src_t < 0)
                ? conv_state[(src_t + tm1) * conv_cols + col]
                : proj[(u64)src_t * proj_stride + col];
        };
        if (tid < K) {
            float nq = load_col(q_off + tid);
            conv_state[slot * conv_cols + q_off + tid] = nq;
            for (int jj = 0; jj < N_HH; ++jj) {
                float nk = load_col(k_off + jj * K + tid);
                conv_state[slot * conv_cols + k_off + jj * K + tid] = nk;
            }
        }
        if (tid < V) {
            for (int jj = 0; jj < N_HH; ++jj) {
                float nv = load_col(v_off + jj * V + tid);
                conv_state[slot * conv_cols + v_off + jj * V + tid] = nv;
            }
        }
        __syncthreads();
    }
}

// ---------- 5. Zero-CPU-Sync GPU SDSA Decode Cache Write + Causal Attend ----------
// Note: when pos + 1 <= topk (covers all decode up to 2048 ctx!), exact full causal MQA attend
// directly on GPU reading pos_ptr (NO pos.tolist() sync -> 100% CUDA-graph safe!).
// Grid: (n_head, T, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128)
void sdsa_write_kv_sm120(
    const float* __restrict__ k_in,     // (T, D) F32
    const float* __restrict__ v_in,     // (T, D) F32
    const float* __restrict__ ik_in,    // (T, D_idx) F32
    const long long* __restrict__ pos,  // (T,) int64
    u16* __restrict__ k_cache,          // (max_len, D) BF16
    u16* __restrict__ v_cache,          // (max_len, D) BF16
    u16* __restrict__ ik_cache,         // (max_len, D_idx) BF16
    int T, int D, int D_idx
) {
    int t = blockIdx.x;
    long long p = pos[t];
    for (int d = threadIdx.x; d < D; d += 128) {
        k_cache[p * D + d] = f32_to_bf16(k_in[t * D + d]);
        v_cache[p * D + d] = f32_to_bf16(v_in[t * D + d]);
    }
    for (int d = threadIdx.x; d < D_idx; d += 128) {
        ik_cache[p * D_idx + d] = f32_to_bf16(ik_in[t * D_idx + d]);
    }
}

// Grid: (n_head, T, 1), Block: (128, 1, 1), D=256 (each thread owns 2 dims: d and d+128)
extern "C" __global__ __launch_bounds__(128)
void sdsa_causal_attend_sm120(
    const float* __restrict__ q,        // (T, n_head, D) F32
    const u16* __restrict__ k_cache,    // (max_len, D) BF16
    const u16* __restrict__ v_cache,    // (max_len, D) BF16
    const long long* __restrict__ pos,  // (T,) int64
    u16* __restrict__ out,              // (T, n_head, D) BF16
    int n_head, int D, float scale
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    __shared__ float s_red[4];
    long long n_avail = pos[t] + 1;

    const float* qt = q + ((u64)t * n_head + h) * D;
    float q0 = qt[tid];
    float q1 = qt[tid + 128];

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    for (long long n = 0; n < n_avail; ++n) {
        float k0 = bf16_to_f32(__ldg(k_cache + n * D + tid));
        float k1 = bf16_to_f32(__ldg(k_cache + n * D + tid + 128));
        float dot = warp_sum(q0 * k0 + q1 * k1);
        if (lane == 0) s_red[warp] = dot;
        __syncthreads();
        float s = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * scale;
        float m_new = fmaxf(m_i, s);
        float alpha = expf(m_i - m_new);
        float p = expf(s - m_new);
        l_i = l_i * alpha + p;
        float v0 = bf16_to_f32(__ldg(v_cache + n * D + tid));
        float v1 = bf16_to_f32(__ldg(v_cache + n * D + tid + 128));
        o0 = o0 * alpha + p * v0;
        o1 = o1 * alpha + p * v1;
        m_i = m_new;
        __syncthreads();
    }
    float inv_l = 1.0f / fmaxf(l_i, 1e-12f);
    u16* ot = out + ((u64)t * n_head + h) * D;
    ot[tid] = f32_to_bf16(o0 * inv_l);
    ot[tid + 128] = f32_to_bf16(o1 * inv_l);
}
"""

_KERNELS: dict[str, CudaKernel] | None = None


def _get_kernels() -> dict[str, CudaKernel]:
    global _KERNELS
    if _KERNELS is None:
        mod = compile_module(_CUDA_SRC, "sm120_mistral5", flags=("--use_fast_math",))
        _KERNELS = {
            "mxfp8_m1": mod.get_kernel("mxfp8_gemv_m1_clean"),
            "mxfp8_m4": mod.get_kernel("mxfp8_gemv_m4"),
            "moe_up": mod.get_kernel("moe_up_relu2_sm120"),
            "moe_down": mod.get_kernel("moe_down_combine_sm120"),
            "wide_step": mod.get_kernel("wide_step_sm120"),
            "gdp_step": mod.get_kernel("gdp_step_sm120"),
            "sdsa_write": mod.get_kernel("sdsa_write_kv_sm120"),
            "sdsa_attend": mod.get_kernel("sdsa_causal_attend_sm120"),
        }
    return _KERNELS


def mxfp8_gemv_sm120(
    x: torch.Tensor,
    w_f8: torch.Tensor,
    sc_u8: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Native sm_120a MXFP8 GEMV (M=1..4, K % 512 == 0) with exact M=1 vs M=4 parity."""
    orig = x.shape
    K = orig[-1]
    x2 = x.contiguous().view(-1, K)
    if x2.dtype != torch.bfloat16:
        x2 = x2.to(torch.bfloat16)
    M = x2.shape[0]
    N = w_f8.shape[0]
    out_f32 = 1 if out_dtype == torch.float32 else 0
    y = torch.empty((M, N), device=x.device, dtype=out_dtype)
    ks = _get_kernels()
    if M == 1:
        ks["mxfp8_m1"].launch(((N + 1) // 2, 1, 1), (128, 1, 1), x2, w_f8, sc_u8, y, N, K, out_f32)
    else:
        ks["mxfp8_m4"].launch(((N + 1) // 2, 1, 1), (128, 1, 1), x2, w_f8, sc_u8, y, M, N, K, out_f32)
    return y.view(*orig[:-1], N)


def moe_mxfp4_fused_sm120(
    lat: torch.Tensor,
    top_idx: torch.Tensor,
    rw: torch.Tensor,
    w1_ptrs: torch.Tensor,
    w1s_ptrs: torch.Tensor,
    w2_ptrs: torch.Tensor,
    w2s_ptrs: torch.Tensor,
    h_buf: torch.Tensor,
    out_buf: torch.Tensor,
    ff_exp: int,
    latent: int,
    top_k: int,
    cap: float = 16.0,
) -> torch.Tensor:
    """2-launch native sm_120a routed MXFP4 MoE (supports VRAM + pinned-RAM UVA pointers!)."""
    T = lat.shape[0]
    ks = _get_kernels()
    ks["moe_up"].launch(
        ((ff_exp + 3) // 4, T * top_k, 1), (128, 1, 1),
        lat, top_idx, w1_ptrs, w1s_ptrs, h_buf, ff_exp, latent, top_k, float(cap),
    )
    ks["moe_down"].launch(
        ((latent + 3) // 4, T, 1), (128, 1, 1),
        h_buf, top_idx, rw, w2_ptrs, w2s_ptrs, out_buf, latent, ff_exp, top_k,
    )
    return out_buf[:T]


def wide_step_sm120(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retain_logit: torch.Tensor | None,
    max_forget: float,
    reads: list[tuple[torch.Tensor, torch.Tensor]],
    eps: float,
) -> list[torch.Tensor]:
    """In-place 3-stream wide residual write + 1 or 2 RMSNorm'd reads in 1 CUDA launch."""
    T, D = streams.shape[1], streams.shape[2]
    has_upd = 1 if (update is not None and write_logit is not None and retain_logit is not None) else 0
    has_r1 = 1 if len(reads) >= 2 else 0
    out0 = torch.empty((T, D), device=streams.device, dtype=torch.bfloat16)
    out1 = torch.empty((T, D), device=streams.device, dtype=torch.bfloat16) if has_r1 else out0
    upd_t = update.contiguous() if has_upd else out0
    wr_t = write_logit if has_upd else reads[0][0]
    rt_t = retain_logit if has_upd else reads[0][0]
    r1_l = reads[1][0] if has_r1 else reads[0][0]
    nw1 = reads[1][1] if has_r1 else reads[0][1]
    stride_s = int(streams.stride(0))
    _get_kernels()["wide_step"].launch(
        (T, 1, 1), (256, 1, 1),
        streams, upd_t, wr_t, rt_t,
        reads[0][0], reads[0][1], out0,
        r1_l, nw1, out1,
        T, D, stride_s, float(max_forget), float(eps), has_upd, has_r1,
    )
    return [out0, out1] if has_r1 else [out0]


def gdp_step_sm120(
    proj: torch.Tensor,
    ab_raw: torch.Tensor,
    cw: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    state: torch.Tensor,
    conv_state: torch.Tensor,
    T: int,
    H: int,
    K: int,
    V: int,
    N_HH: int,
    taps: int,
    qscale: float,
    rms_eps: float,
    state_hist: torch.Tensor | None = None,
    conv_hist: torch.Tensor | None = None,
) -> torch.Tensor:
    out = torch.empty((T, H * V), device=proj.device, dtype=torch.bfloat16)
    save_h = 1 if (state_hist is not None and conv_hist is not None) else 0
    sh = state_hist if save_h else state
    ch = conv_hist if save_h else conv_state
    _get_kernels()["gdp_step"].launch(
        (H, 1, 1), (128, 1, 1),
        proj.contiguous(), ab_raw.contiguous(), cw.contiguous(), a_log, dt_bias, norm_w,
        state, conv_state, sh, ch, out,
        T, H, K, V, N_HH, taps, float(qscale), float(rms_eps), save_h,
    )
    return out


def sdsa_write_kv_sm120(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    ik_in: torch.Tensor,
    pos_idx: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    ik_cache: torch.Tensor,
) -> None:
    T, D = k_in.shape
    D_idx = ik_in.shape[1]
    _get_kernels()["sdsa_write"].launch(
        (T, 1, 1), (128, 1, 1),
        k_in.contiguous(), v_in.contiguous(), ik_in.contiguous(), pos_idx.contiguous(),
        k_cache, v_cache, ik_cache, T, D, D_idx,
    )


def sdsa_causal_attend_sm120(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    pos_idx: torch.Tensor,
    n_head: int,
    head_dim: int,
    scale: float,
) -> torch.Tensor:
    T = q.shape[0]
    out = torch.empty((T, n_head, head_dim), device=q.device, dtype=torch.bfloat16)
    _get_kernels()["sdsa_attend"].launch(
        (n_head, T, 1), (128, 1, 1),
        q.contiguous(), k_cache, v_cache, pos_idx.contiguous(), out, n_head, head_dim, float(scale),
    )
    return out
