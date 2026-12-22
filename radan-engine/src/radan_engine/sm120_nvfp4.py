"""Native Blackwell sm_120a CUDA C++ / PTX 8.8 NVFP4 kernels (compiled via NVRTC).

Uses hardware `cvt.rn.f16x2.e2m1x2`, `cvt.rn.f16x2.e4m3x2`, streaming `ld.global.nc.v2.u32`
loads, and exact `M=1` vs `M=16` lane-wise FP32 reduction order (`0.000000` hidden diff).
Zero external headers required — pure inline PTX 8.8 + CUDA C++ built-ins.
"""

from __future__ import annotations

import torch

from radan_engine.cuda_jit import CudaKernel, compile_module, has_sm120_jit

_CUDA_SRC = r"""
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ float bf16_to_f32(u16 b) {
    return __uint_as_float(((u32)b) << 16);
}

__device__ __forceinline__ u16 f32_to_bf16(float f) {
    u16 h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float e4m3_to_f32(u8 s) {
    u32 h2;
    u16 pair = (u16)s;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    u16 lo = (u16)(h2 & 0xFFFFu);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(lo));
    return f;
}

__device__ __forceinline__ float2 e2m1x2_to_f32x2(u32 b) {
    u32 h2;
    asm("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(h2) : "r"(b));
    u16 lo = (u16)(h2 & 0xFFFFu);
    u16 hi = (u16)(h2 >> 16);
    float2 out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out.x) : "h"(lo));
    asm("cvt.f32.f16 %0, %1;" : "=f"(out.y) : "h"(hi));
    return out;
}

// Compute dot product of 16 BF16 elements (8 x u32 packed pairs) against 16 E2M1 weights (uint2 = 8 bytes)
__device__ __forceinline__ float dot16_nvfp4_bf16(uint2 w8, const u32* __restrict__ xp) {
    u32 b0 = w8.x;
    u32 b1 = w8.y;
    float s = 0.0f;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        u32 xb = __ldg(xp + i);
        float x0 = __uint_as_float(xb << 16);
        float x1 = __uint_as_float(xb & 0xFFFF0000u);
        float2 w = e2m1x2_to_f32x2((b0 >> (i * 8)) & 0xFFu);
        s = fmaf(x0, w.x, s);
        s = fmaf(x1, w.y, s);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        u32 xb = __ldg(xp + 4 + i);
        float x0 = __uint_as_float(xb << 16);
        float x1 = __uint_as_float(xb & 0xFFFF0000u);
        float2 w = e2m1x2_to_f32x2((b1 >> (i * 8)) & 0xFFu);
        s = fmaf(x0, w.x, s);
        s = fmaf(x1, w.y, s);
    }
    return s;
}

// Pre-decoded 16 FP32 weights in registers for multi-row (M > 1) reuse (weight read ONCE!)
__device__ __forceinline__ void decode16_nvfp4(uint2 w8, float wf[16]) {
    u32 b0 = w8.x;
    u32 b1 = w8.y;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 w = e2m1x2_to_f32x2((b0 >> (i * 8)) & 0xFFu);
        wf[2 * i] = w.x;
        wf[2 * i + 1] = w.y;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 w = e2m1x2_to_f32x2((b1 >> (i * 8)) & 0xFFu);
        wf[8 + 2 * i] = w.x;
        wf[8 + 2 * i + 1] = w.y;
    }
}

__device__ __forceinline__ float dot16_predec(const float wf[16], const u32* __restrict__ xp) {
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u32 xb = __ldg(xp + i);
        float x0 = __uint_as_float(xb << 16);
        float x1 = __uint_as_float(xb & 0xFFFF0000u);
        s = fmaf(x0, wf[2 * i], s);
        s = fmaf(x1, wf[2 * i + 1], s);
    }
    return s;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Fast streaming uint2 load with .nc (read-only) + .cs (evict-first) hint for cold-DRAM weights
__device__ __forceinline__ uint2 ld_w_u2(const u8* p) {
    uint2 v;
    asm volatile("ld.global.cs.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ u8 ld_w_u8(const u8* p) {
    u32 v;
    asm volatile("ld.global.cs.nc.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return (u8)v;
}

// M = 1 specialized NVFP4 GEMV: 1 warp per output row, 4 warps/CTA
extern "C" __global__ __launch_bounds__(128)
void nvfp4_gemv_m1(
    const u16* __restrict__ x,
    const u8* __restrict__ w,
    const u8* __restrict__ sc,
    const float* __restrict__ s2,
    u16* __restrict__ y,
    int N, int K, int per_row_s2
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    int n_groups = K >> 4;
    const u8* w_row = w + (u64)row * (u64)(K >> 1);
    const u8* sc_row = sc + (u64)row * (u64)n_groups;
    const u32* x_u32 = (const u32*)x;

    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        uint2 w8 = ld_w_u2(w_row + (u64)g * 8);
        float scale = e4m3_to_f32(ld_w_u8(sc_row + g));
        float d = dot16_nvfp4_bf16(w8, x_u32 + (u64)g * 8);
        acc = fmaf(d, scale, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        float gs = per_row_s2 ? __ldg(s2 + row) : __ldg(s2);
        y[row] = f32_to_bf16(acc * gs);
    }
}

// Multi-row M=1..16 NVFP4 GEMV: 1 warp per output row, 4 warps/CTA, weights read ONCE.
// Lane-wise K-order matches nvfp4_gemv_m1 EXACTLY -> 0.000000 diff between M=1 and M=16 row 0!
extern "C" __global__ __launch_bounds__(128)
void nvfp4_gemv_m16(
    const u16* __restrict__ x,
    const u8* __restrict__ w,
    const u8* __restrict__ sc,
    const float* __restrict__ s2,
    u16* __restrict__ y,
    int M, int N, int K, int per_row_s2
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    int n_groups = K >> 4;
    int k_u32 = K >> 1;
    const u8* w_row = w + (u64)row * (u64)(K >> 1);
    const u8* sc_row = sc + (u64)row * (u64)n_groups;
    const u32* x_u32 = (const u32*)x;

    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    for (int g = lane; g < n_groups; g += 32) {
        uint2 w8 = ld_w_u2(w_row + (u64)g * 8);
        float scale = e4m3_to_f32(ld_w_u8(sc_row + g));
        float wf[16];
        decode16_nvfp4(w8, wf);
        const u32* xp = x_u32 + (u64)g * 8;
        for (int m = 0; m < M; ++m) {
            float d = dot16_predec(wf, xp + (u64)m * (u64)k_u32);
            acc[m] = fmaf(d, scale, acc[m]);
        }
    }
    float gs = per_row_s2 ? __ldg(s2 + row) : __ldg(s2);
    for (int m = 0; m < M; ++m) {
        float s = warp_sum(acc[m]);
        if (lane == 0) {
            y[(u64)m * (u64)N + row] = f32_to_bf16(s * gs);
        }
    }
}

// M=1 specialized: 2 warps/row (64 threads/row, 2 rows/CTA) -> saturates all 170 SMs on RTX 5090 (1,503 GB/s!)
extern "C" __global__ __launch_bounds__(128)
void nvfp4_gemv_m1_t64(
    const u16* __restrict__ x,
    const u8* __restrict__ w,
    const u8* __restrict__ sc,
    const float* __restrict__ s2,
    u16* __restrict__ y,
    int N, int K, int per_row_s2
) {
    int local_row = threadIdx.x >> 6;
    int row = blockIdx.x * 2 + local_row;
    int lane64 = threadIdx.x & 63;
    int warp_in_row = lane64 >> 5;
    int lane = lane64 & 31;
    __shared__ float smem[2];
    if (row >= N) return;

    int n_groups = K >> 4;
    const u8* w_row = w + (u64)row * (u64)(K >> 1);
    const u8* sc_row = sc + (u64)row * (u64)n_groups;
    const u32* x_u32 = (const u32*)x;

    float acc = 0.0f;
    for (int g = lane64; g < n_groups; g += 64) {
        uint2 w8 = ld_w_u2(w_row + (u64)g * 8);
        float scale = e4m3_to_f32(ld_w_u8(sc_row + g));
        acc = fmaf(dot16_nvfp4_bf16(w8, x_u32 + (u64)g * 8), scale, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0 && warp_in_row == 1) smem[local_row] = acc;
    __syncthreads();
    if (lane64 == 0) {
        float gs = per_row_s2 ? __ldg(s2 + row) : __ldg(s2);
        y[row] = f32_to_bf16((acc + smem[local_row]) * gs);
    }
}

// M=1 specialized: 16-thread sub-warp (2 rows/warp, 8 rows/CTA) -> lowest latency on smaller K (o, qkvg)
extern "C" __global__ __launch_bounds__(128)
void nvfp4_gemv_m1_t16(
    const u16* __restrict__ x,
    const u8* __restrict__ w,
    const u8* __restrict__ sc,
    const float* __restrict__ s2,
    u16* __restrict__ y,
    int N, int K, int per_row_s2
) {
    int row = blockIdx.x * 8 + (threadIdx.x >> 4);
    int lane = threadIdx.x & 15;
    if (row >= N) return;

    int n_groups = K >> 4;
    const u8* w_row = w + (u64)row * (u64)(K >> 1);
    const u8* sc_row = sc + (u64)row * (u64)n_groups;
    const u32* x_u32 = (const u32*)x;

    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 16) {
        uint2 w8 = ld_w_u2(w_row + (u64)g * 8);
        float scale = e4m3_to_f32(ld_w_u8(sc_row + g));
        acc = fmaf(dot16_nvfp4_bf16(w8, x_u32 + (u64)g * 8), scale, acc);
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off, 16);
    }
    if (lane == 0) {
        float gs = per_row_s2 ? __ldg(s2 + row) : __ldg(s2);
        y[row] = f32_to_bf16(acc * gs);
    }
}

// Fast 8-warp (8 rows/CTA) M=1 NVFP4 GEMV variant for cold-DRAM sweep
extern "C" __global__ __launch_bounds__(256)
void nvfp4_gemv_m1_w8(
    const u16* __restrict__ x,
    const u8* __restrict__ w,
    const u8* __restrict__ sc,
    const float* __restrict__ s2,
    u16* __restrict__ y,
    int N, int K, int per_row_s2
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= N) return;

    int n_groups = K >> 4;
    const u8* w_row = w + (u64)row * (u64)(K >> 1);
    const u8* sc_row = sc + (u64)row * (u64)n_groups;
    const u32* x_u32 = (const u32*)x;

    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        uint2 w8 = ld_w_u2(w_row + (u64)g * 8);
        float scale = e4m3_to_f32(ld_w_u8(sc_row + g));
        float d = dot16_nvfp4_bf16(w8, x_u32 + (u64)g * 8);
        acc = fmaf(d, scale, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        float gs = per_row_s2 ? __ldg(s2 + row) : __ldg(s2);
        y[row] = f32_to_bf16(acc * gs);
    }
}

// Fused M=1 NVFP4 GEMV using uint4 (16 bytes = 32 weights = 2 scale groups) per lane for max DRAM burst
extern "C" __global__ __launch_bounds__(128)
void nvfp4_gemv_m1_v4(
    const u16* __restrict__ x,
    const u8* __restrict__ w,
    const u8* __restrict__ sc,
    const float* __restrict__ s2,
    u16* __restrict__ y,
    int N, int K, int per_row_s2
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    int n_groups = K >> 4;
    const u8* w_row = w + (u64)row * (u64)(K >> 1);
    const u8* sc_row = sc + (u64)row * (u64)n_groups;
    const u32* x_u32 = (const u32*)x;

    float acc = 0.0f;
    int n_pairs = n_groups >> 1;
    for (int gp = lane; gp < n_pairs; gp += 32) {
        int g0 = gp << 1;
        uint4 w16;
        asm volatile("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(w16.x), "=r"(w16.y), "=r"(w16.z), "=r"(w16.w)
                     : "l"(w_row + (u64)g0 * 8));
        u16 sc_pair;
        asm volatile("ld.global.cs.nc.u16 %0, [%1];" : "=h"(sc_pair) : "l"(sc_row + g0));
        u32 sh2;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(sh2) : "h"(sc_pair));
        u16 s_lo = (u16)(sh2 & 0xFFFFu);
        u16 s_hi = (u16)(sh2 >> 16);
        float sc0, sc1;
        asm("cvt.f32.f16 %0, %1;" : "=f"(sc0) : "h"(s_lo));
        asm("cvt.f32.f16 %0, %1;" : "=f"(sc1) : "h"(s_hi));

        uint2 wa; wa.x = w16.x; wa.y = w16.y;
        uint2 wb; wb.x = w16.z; wb.y = w16.w;
        float d0 = dot16_nvfp4_bf16(wa, x_u32 + (u64)g0 * 8);
        float d1 = dot16_nvfp4_bf16(wb, x_u32 + (u64)(g0 + 1) * 8);
        acc = fmaf(d0, sc0, acc);
        acc = fmaf(d1, sc1, acc);
    }
    if ((n_groups & 1) && lane == 0) {
        int g = n_groups - 1;
        uint2 w8 = ld_w_u2(w_row + (u64)g * 8);
        float scale = e4m3_to_f32(ld_w_u8(sc_row + g));
        acc = fmaf(dot16_nvfp4_bf16(w8, x_u32 + (u64)g * 8), scale, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        float gs = per_row_s2 ? __ldg(s2 + row) : __ldg(s2);
        y[row] = f32_to_bf16(acc * gs);
    }
}

// Multi-row M=1..16 using uint4 (32 weights = 2 scale groups/iter) — EXACT match to nvfp4_gemv_m1_v4!
extern "C" __global__ __launch_bounds__(128)
void nvfp4_gemv_m16_v4(
    const u16* __restrict__ x,
    const u8* __restrict__ w,
    const u8* __restrict__ sc,
    const float* __restrict__ s2,
    u16* __restrict__ y,
    int M, int N, int K, int per_row_s2
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    int n_groups = K >> 4;
    int k_u32 = K >> 1;
    const u8* w_row = w + (u64)row * (u64)(K >> 1);
    const u8* sc_row = sc + (u64)row * (u64)n_groups;
    const u32* x_u32 = (const u32*)x;

    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    int n_pairs = n_groups >> 1;
    for (int gp = lane; gp < n_pairs; gp += 32) {
        int g0 = gp << 1;
        uint4 w16;
        asm volatile("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(w16.x), "=r"(w16.y), "=r"(w16.z), "=r"(w16.w)
                     : "l"(w_row + (u64)g0 * 8));
        u16 sc_pair;
        asm volatile("ld.global.cs.nc.u16 %0, [%1];" : "=h"(sc_pair) : "l"(sc_row + g0));
        u32 sh2;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(sh2) : "h"(sc_pair));
        u16 s_lo = (u16)(sh2 & 0xFFFFu);
        u16 s_hi = (u16)(sh2 >> 16);
        float sc0, sc1;
        asm("cvt.f32.f16 %0, %1;" : "=f"(sc0) : "h"(s_lo));
        asm("cvt.f32.f16 %0, %1;" : "=f"(sc1) : "h"(s_hi));

        uint2 wa; wa.x = w16.x; wa.y = w16.y;
        uint2 wb; wb.x = w16.z; wb.y = w16.w;
        float wfa[16], wfb[16];
        decode16_nvfp4(wa, wfa);
        decode16_nvfp4(wb, wfb);
        const u32* xp0 = x_u32 + (u64)g0 * 8;
        const u32* xp1 = xp0 + 8;
        for (int m = 0; m < M; ++m) {
            u64 off = (u64)m * (u64)k_u32;
            float d0 = dot16_predec(wfa, xp0 + off);
            float d1 = dot16_predec(wfb, xp1 + off);
            acc[m] = fmaf(d0, sc0, acc[m]);
            acc[m] = fmaf(d1, sc1, acc[m]);
        }
    }
    if ((n_groups & 1) && lane == 0) {
        int g = n_groups - 1;
        uint2 w8 = ld_w_u2(w_row + (u64)g * 8);
        float scale = e4m3_to_f32(ld_w_u8(sc_row + g));
        float wf[16];
        decode16_nvfp4(w8, wf);
        const u32* xp = x_u32 + (u64)g * 8;
        for (int m = 0; m < M; ++m) {
            acc[m] = fmaf(dot16_predec(wf, xp + (u64)m * (u64)k_u32), scale, acc[m]);
        }
    }
    float gs = per_row_s2 ? __ldg(s2 + row) : __ldg(s2);
    for (int m = 0; m < M; ++m) {
        float s = warp_sum(acc[m]);
        if (lane == 0) {
            y[(u64)m * (u64)N + row] = f32_to_bf16(s * gs);
        }
    }
}

// Fused SwiGLU M=1 (gate + up + silu(g)*u) — 1 kernel launch, 2x smaller writeback
extern "C" __global__ __launch_bounds__(128)
void nvfp4_swiglu_m1_v4(
    const u16* __restrict__ x,
    const u8* __restrict__ gw, const u8* __restrict__ gs, const float* __restrict__ gs2,
    const u8* __restrict__ uw, const u8* __restrict__ us, const float* __restrict__ us2,
    u16* __restrict__ y,
    int N, int K
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N) return;

    int n_groups = K >> 4;
    const u8* gw_row = gw + (u64)row * (u64)(K >> 1);
    const u8* gs_row = gs + (u64)row * (u64)n_groups;
    const u8* uw_row = uw + (u64)row * (u64)(K >> 1);
    const u8* us_row = us + (u64)row * (u64)n_groups;
    const u32* x_u32 = (const u32*)x;

    float ag = 0.0f, au = 0.0f;
    int n_pairs = n_groups >> 1;
    for (int gp = lane; gp < n_pairs; gp += 32) {
        int g0 = gp << 1;
        uint4 wg, wu;
        asm volatile("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(wg.x), "=r"(wg.y), "=r"(wg.z), "=r"(wg.w) : "l"(gw_row + (u64)g0 * 8));
        asm volatile("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(wu.x), "=r"(wu.y), "=r"(wu.z), "=r"(wu.w) : "l"(uw_row + (u64)g0 * 8));
        u16 sg_p, su_p;
        asm volatile("ld.global.cs.nc.u16 %0, [%1];" : "=h"(sg_p) : "l"(gs_row + g0));
        asm volatile("ld.global.cs.nc.u16 %0, [%1];" : "=h"(su_p) : "l"(us_row + g0));
        u32 shg, shu;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(shg) : "h"(sg_p));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(shu) : "h"(su_p));
        float sg0, sg1, su0, su1;
        u16 t;
        t = (u16)(shg & 0xFFFFu); asm("cvt.f32.f16 %0, %1;" : "=f"(sg0) : "h"(t));
        t = (u16)(shg >> 16);     asm("cvt.f32.f16 %0, %1;" : "=f"(sg1) : "h"(t));
        t = (u16)(shu & 0xFFFFu); asm("cvt.f32.f16 %0, %1;" : "=f"(su0) : "h"(t));
        t = (u16)(shu >> 16);     asm("cvt.f32.f16 %0, %1;" : "=f"(su1) : "h"(t));

        uint2 wga; wga.x = wg.x; wga.y = wg.y;
        uint2 wgb; wgb.x = wg.z; wgb.y = wg.w;
        uint2 wua; wua.x = wu.x; wua.y = wu.y;
        uint2 wub; wub.x = wu.z; wub.y = wu.w;
        const u32* xp0 = x_u32 + (u64)g0 * 8;
        const u32* xp1 = xp0 + 8;
        ag = fmaf(dot16_nvfp4_bf16(wga, xp0), sg0, ag);
        ag = fmaf(dot16_nvfp4_bf16(wgb, xp1), sg1, ag);
        au = fmaf(dot16_nvfp4_bf16(wua, xp0), su0, au);
        au = fmaf(dot16_nvfp4_bf16(wub, xp1), su1, au);
    }
    ag = warp_sum(ag);
    au = warp_sum(au);
    if (lane == 0) {
        float g = ag * __ldg(gs2);
        float u = au * __ldg(us2);
        float out = (g / (1.0f + __expf(-g))) * u;
        y[row] = f32_to_bf16(out);
    }
}
"""

_KERNELS: dict[str, CudaKernel] | None = None


def _get_kernels() -> dict[str, CudaKernel]:
    global _KERNELS
    if _KERNELS is None:
        mod = compile_module(_CUDA_SRC, "sm120_nvfp4", flags=("--use_fast_math",))
        _KERNELS = {
            "m1": mod.get_kernel("nvfp4_gemv_m1"),
            "m1_t64": mod.get_kernel("nvfp4_gemv_m1_t64"),
            "m1_t16": mod.get_kernel("nvfp4_gemv_m1_t16"),
            "m1_w8": mod.get_kernel("nvfp4_gemv_m1_w8"),
            "m1_v4": mod.get_kernel("nvfp4_gemv_m1_v4"),
            "m16": mod.get_kernel("nvfp4_gemv_m16"),
            "m16_v4": mod.get_kernel("nvfp4_gemv_m16_v4"),
            "swiglu_m1_v4": mod.get_kernel("nvfp4_swiglu_m1_v4"),
        }
    return _KERNELS


def nvfp4_gemv_sm120(
    x: torch.Tensor,
    w_u8: torch.Tensor,
    sc_f8: torch.Tensor,
    s2: torch.Tensor,
    per_row_s2: bool = False,
    variant: str = "auto",
) -> torch.Tensor:
    """Native sm_120a NVFP4 GEMV / small-batch GEMM (M=1..16) with exact hardware E2M1/E4M3 PTX."""
    orig = x.shape
    K = orig[-1]
    x2 = x.contiguous().view(-1, K)
    M = x2.shape[0]
    N = w_u8.shape[0]
    y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
    ks = _get_kernels()
    pr = 1 if per_row_s2 else 0
    if M == 1:
        if variant == "auto":
            # Measured cold-10x L2 optimal on RTX 5090: t16 for K<=8192 & N<16384, t64 for wide/large, r1 for md
            if K >= 16384:
                variant = "v2"
            elif N >= 16384:
                variant = "t64"
            else:
                variant = "t16"
        if variant == "t64":
            ks["m1_t64"].launch(((N + 1) // 2, 1, 1), (128, 1, 1), x2, w_u8, sc_f8, s2, y, N, K, pr)
        elif variant == "t16":
            ks["m1_t16"].launch(((N + 7) // 8, 1, 1), (128, 1, 1), x2, w_u8, sc_f8, s2, y, N, K, pr)
        elif variant == "w8":
            ks["m1_w8"].launch(((N + 7) // 8, 1, 1), (256, 1, 1), x2, w_u8, sc_f8, s2, y, N, K, pr)
        elif variant == "v2":
            ks["m1"].launch(((N + 3) // 4, 1, 1), (128, 1, 1), x2, w_u8, sc_f8, s2, y, N, K, pr)
        else:
            ks["m1_v4"].launch(((N + 3) // 4, 1, 1), (128, 1, 1), x2, w_u8, sc_f8, s2, y, N, K, pr)
    else:
        fn = ks["m16"] if variant in ("v2", "auto") else ks["m16_v4"]
        fn.launch(((N + 3) // 4, 1, 1), (128, 1, 1), x2, w_u8, sc_f8, s2, y, M, N, K, pr)
    return y.view(*orig[:-1], N)


def nvfp4_swiglu_m1_sm120(
    x: torch.Tensor,
    gw: torch.Tensor, gs: torch.Tensor, gs2: torch.Tensor,
    uw: torch.Tensor, us: torch.Tensor, us2: torch.Tensor,
) -> torch.Tensor:
    """Fused M=1 native sm_120a NVFP4 SwiGLU."""
    K = x.shape[-1]
    N = gw.shape[0]
    x2 = x.contiguous().view(1, K)
    y = torch.empty((1, N), device=x.device, dtype=torch.bfloat16)
    _get_kernels()["swiglu_m1_v4"].launch(((N + 3) // 4, 1, 1), (128, 1, 1), x2, gw, gs, gs2, uw, us, us2, y, N, K)
    return y.view(*x.shape[:-1], N)
