"""Blackwell sm_120 MXFP8 (E4M3FN + block-32 UE8M0) & MXFP4 (E2M1 + block-32 UE8M0) kernels.

Used by Mistral 5 Nano 95B (`mistralai/NemoChonk-Nano-95B-A7B-Preview`):
  - Dense / Attention / Shared-Expert / LM-Head projections are MXFP8 (`float8_e4m3fn` + `float8_e8m0fnu` block-32).
    * Large M (>= 32): native Blackwell `F.scaled_mm(..., ScalingType.BlockWise1x32, SwizzleType.SWIZZLE_32_4_4)`.
    * Small M (<= 16): Triton `tl.dot_scaled(xt, None, "bf16", tl.trans(w), sc, "e4m3")`.
  - Routed MoE experts are MXFP4 (`uint8` packed E2M1 nibbles + `float8_e8m0fnu` block-32).
    * Exact Blackwell `tl.dot_scaled(xt, None, "bf16", tl.trans(w), sc, "e2m1")`.
  - On-the-fly BF16 (+ optional F32 `qscale_weight`) -> MXFP8 packer for loading Mistral consolidated checkpoints.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


def swizzle_mx_scales_32_4_4(sc_e8m0: torch.Tensor) -> torch.Tensor:
    """Pack (R, G) uint8/float8_e8m0fnu block-32 scales into flat cuBLASLt SWIZZLE_32_4_4 layout."""
    R, G = sc_e8m0.shape
    R_pad = ((R + 127) // 128) * 128
    G_pad = ((G + 3) // 4) * 4
    sc_u8 = sc_e8m0.view(torch.uint8)
    if R_pad != R or G_pad != G:
        p = torch.full((R_pad, G_pad), 127, device=sc_u8.device, dtype=torch.uint8)
        p[:R, :G] = sc_u8
    else:
        p = sc_u8
    return (
        p.view(R_pad // 128, 4, 32, G_pad // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(-1)
        .view(torch.float8_e8m0fnu)
    )


def pack_bf16_to_mxfp8(
    w_bf16: torch.Tensor, qscale: torch.Tensor | None = None, build_swiz: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Convert BF16 (N, K) weight (+ optional F32 qscale [N, K//32]) -> (w_f8, sc_e8m0_u8, sc_swiz_or_None)."""
    N, K = w_bf16.shape
    assert K % 32 == 0, f"K={K} must be divisible by 32 for MXFP8"
    CHUNK = 16384
    if N > CHUNK:
        w_q = torch.empty((N, K), device=w_bf16.device, dtype=torch.float8_e4m3fn)
        sc_u8 = torch.empty((N, K // 32), device=w_bf16.device, dtype=torch.uint8)
        for r0 in range(0, N, CHUNK):
            r1 = min(N, r0 + CHUNK)
            q_sub = qscale[r0:r1] if qscale is not None else None
            wq_sub, sc_sub, _ = pack_bf16_to_mxfp8(w_bf16[r0:r1], q_sub, build_swiz=False)
            w_q[r0:r1].copy_(wq_sub)
            sc_u8[r0:r1].copy_(sc_sub)
        swiz = swizzle_mx_scales_32_4_4(sc_u8) if (build_swiz and w_q.is_cuda) else None
        return w_q, sc_u8, swiz
    wf = w_bf16.float().view(N, K // 32, 32)
    if qscale is not None:
        s = qscale.float().clamp_min(1e-30)
        # Round scale up to next power of 2 for UE8M0
        exp = torch.ceil(torch.log2(s)).clamp(-127.0, 127.0)
        sc_u8 = (exp + 127.0).to(torch.uint8)
        sc_val = torch.pow(2.0, exp)
    else:
        amax = wf.abs().amax(dim=-1)
        s = (amax / 448.0).clamp_min(1e-30)
        exp = torch.ceil(torch.log2(s)).clamp(-127.0, 127.0)
        sc_u8 = (exp + 127.0).to(torch.uint8)
        sc_val = torch.pow(2.0, exp)
        # Exact zeros get scale 1.0 (127) with zero codes
        sc_val = torch.where(amax == 0.0, torch.ones_like(sc_val), sc_val)
        sc_u8 = torch.where(amax == 0.0, torch.full_like(sc_u8, 127), sc_u8)

    w_q = (wf / sc_val[..., None]).clamp(-448.0, 448.0).view(N, K).to(torch.float8_e4m3fn).contiguous()
    sc_u8 = sc_u8.contiguous()
    swiz = swizzle_mx_scales_32_4_4(sc_u8) if (build_swiz and w_q.is_cuda) else None
    return w_q, sc_u8, swiz


def pack_bf16_to_mxfp4(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert BF16/FP32 (N, K) weight -> (w_u8 [N, K//2] packed E2M1, sc_u8 [N, K//32] UE8M0)."""
    N, K = w_bf16.shape
    assert K % 32 == 0, f"K={K} must be divisible by 32 for MXFP4"
    wf = w_bf16.float().view(N, K // 32, 32)
    amax = wf.abs().amax(dim=-1)
    s = (amax / 6.0).clamp_min(1e-30)
    exp = torch.ceil(torch.log2(s)).clamp(-127.0, 127.0)
    sc_u8 = torch.where(amax == 0.0, torch.full_like(exp, 127.0), exp + 127.0).to(torch.uint8).contiguous()
    sc_val = torch.pow(2.0, sc_u8.float() - 127.0)
    v = (wf / sc_val[..., None]).clamp(-6.0, 6.0)
    sign = (v < 0).to(torch.uint8) << 3
    av = v.abs()
    mag = (
        (av >= 0.25).to(torch.uint8)
        + (av >= 0.75).to(torch.uint8)
        + (av >= 1.25).to(torch.uint8)
        + (av >= 1.75).to(torch.uint8)
        + (av >= 2.5).to(torch.uint8)
        + (av >= 3.5).to(torch.uint8)
        + (av >= 5.0).to(torch.uint8)
    )
    q = (sign | mag).view(N, K // 2, 2)
    packed = (q[..., 0] | (q[..., 1] << 4)).contiguous()
    return packed, sc_u8


def dequant_mxfp8_ref(w_f8: torch.Tensor, sc_u8: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    N, K = w_f8.shape
    sc = torch.pow(2.0, sc_u8.view(torch.uint8).float() - 127.0)
    return (w_f8.float().view(N, K // 32, 32) * sc[..., None]).view(N, K).to(dtype)


def dequant_mxfp4_ref(w_u8: torch.Tensor, sc_u8: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=w_u8.device, dtype=torch.float32,
    )
    N, half_k = w_u8.shape
    K = half_k * 2
    lo = lut[(w_u8 & 0x0F).long()]
    hi = lut[(w_u8 >> 4).long()]
    vals = torch.stack([lo, hi], dim=-1).view(N, K // 32, 32)
    sc = torch.pow(2.0, sc_u8.view(torch.uint8).float() - 127.0)
    return (vals * sc[..., None]).view(N, K).to(dtype)


@triton.jit
def _quant_mxfp8_act_swiz_kern(
    x_ptr, y_f8_ptr, y_swiz_ptr, K, NG, N_G4,
    BLOCK_G: tl.constexpr,
):
    """Quantize BF16/FP32 (M, K) -> (float8_e4m3fn, SWIZZLE_32_4_4 UE8M0) in ONE kernel."""
    m = tl.program_id(0)
    g0 = tl.program_id(1) * BLOCK_G
    rg = g0 + tl.arange(0, BLOCK_G)
    gmask = rg < NG
    di = tl.arange(0, 32)
    cols = rg[:, None] * 32 + di[None, :]
    cmask = gmask[:, None] & (cols < K)
    x = tl.load(x_ptr + m * K + cols, mask=cmask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    s_raw = tl.maximum(amax * (1.0 / 448.0), 1e-30)
    exp = tl.clamp(tl.extra.cuda.libdevice.ceil(tl.log2(s_raw)), -127.0, 127.0)
    exp = tl.where(amax == 0.0, 0.0, exp)
    sc_u8 = (exp + 127.0).to(tl.uint8)
    inv_sc = tl.where(amax == 0.0, 0.0, tl.exp2(-exp))
    s_idx = ((m // 128) * N_G4 + (rg >> 2)) * 512 + (m & 31) * 16 + ((m & 127) >> 5) * 4 + (rg & 3)
    tl.store(y_swiz_ptr + s_idx, sc_u8, mask=gmask)
    xq = tl.clamp(x * inv_sc[:, None], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(y_f8_ptr + m * K + cols, xq, mask=cmask)


def quantize_mxfp8_act_swizzled(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = x.shape
    ng = K // 32
    m_pad = ((M + 127) // 128) * 128
    g_pad = ((ng + 3) // 4) * 4
    y_f8 = torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn)
    y_sw = torch.full((m_pad * g_pad,), 127, device=x.device, dtype=torch.uint8)
    _quant_mxfp8_act_swiz_kern[(M, triton.cdiv(ng, 8))](
        x.contiguous(), y_f8, y_sw, K, ng, g_pad // 4, BLOCK_G=8, num_warps=4
    )
    return y_f8, y_sw.view(torch.float8_e8m0fnu)


@triton.autotune(
    configs=[
        triton.Config({"BN": bn, "BK": bk}, num_warps=w, num_stages=st)
        for bn in (32, 64, 128)
        for bk in (128, 256)
        for w in (4, 8)
        for st in (2, 3)
    ],
    key=["N", "K"],
)
@triton.jit
def _gemm_mxfp8_small(x_ptr, w_ptr, sc_ptr, y_ptr, M, N, K, BN: tl.constexpr, BK: tl.constexpr):
    m0 = tl.program_id(1) * 16
    rm = m0 + tl.arange(0, 16)
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    mmask, nmask = rm < M, rn < N
    ng = K // 32
    acc = tl.zeros((16, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        rg = k0 // 32 + tl.arange(0, BK // 32)
        kmask = rk < K
        gmask = rg < ng
        xt = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=mmask[:, None] & kmask[None, :], other=0.0).to(tl.bfloat16)
        w = tl.load(w_ptr + rn[:, None] * K + rk[None, :], mask=nmask[:, None] & kmask[None, :], other=0.0, eviction_policy="evict_first")
        s = tl.load(sc_ptr + rn[:, None] * ng + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=127, eviction_policy="evict_first")
        acc = tl.dot_scaled(xt, None, "bf16", tl.trans(w), s, "e4m3", acc=acc)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=mmask[:, None] & nmask[None, :])


def w8_mxfp8(
    x: torch.Tensor,
    w_f8: torch.Tensor,
    sc_u8: torch.Tensor,
    w_swiz: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """x (..., K) -> (..., N) via Blackwell MXFP8 (cuBLASLt BlockWise1x32 for M>=32 or Triton tl.dot_scaled)."""
    orig = x.shape
    K = orig[-1]
    x2 = x.contiguous().view(-1, K)
    M = x2.shape[0]
    N = w_f8.shape[0]
    if not x2.is_cuda or (K % 32 != 0):
        w_deq = dequant_mxfp8_ref(w_f8, sc_u8, dtype=torch.float32)
        return (x2.float() @ w_deq.t()).to(out_dtype).view(*orig[:-1], N)
    if 1 <= M <= 4 and (K % 512 == 0):
        from radan_engine.cuda_jit import has_sm120_jit
        if has_sm120_jit():
            from radan_engine.sm120_mistral5 import mxfp8_gemv_sm120
            return mxfp8_gemv_sm120(x2, w_f8, sc_u8.view(torch.uint8), out_dtype=out_dtype).view(*orig[:-1], N)
    if M >= 32 and w_swiz is not None and (N % 128 == 0) and (K % 128 == 0):
        xq, xs = quantize_mxfp8_act_swizzled(x2)
        y = F.scaled_mm(
            xq, w_f8.t(),
            scale_a=xs, scale_recipe_a=F.ScalingType.BlockWise1x32,
            scale_b=w_swiz, scale_recipe_b=F.ScalingType.BlockWise1x32,
            swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
            swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
            output_dtype=torch.bfloat16,
        )
        return y.to(out_dtype).view(*orig[:-1], N)
    y = torch.empty((M, N), device=x2.device, dtype=torch.bfloat16)
    _gemm_mxfp8_small[lambda meta: (triton.cdiv(N, meta["BN"]), triton.cdiv(M, 16))](
        x2, w_f8, sc_u8.view(torch.uint8), y, M, N, K
    )
    return y.to(out_dtype).view(*orig[:-1], N)


@triton.autotune(
    configs=[
        triton.Config({"BN": bn, "BK": bk}, num_warps=w, num_stages=st)
        for bn in (32, 64, 128)
        for bk in (128, 256)
        for w in (4, 8)
        for st in (2, 3)
    ],
    key=["N", "K"],
)
@triton.jit
def _gemm_mxfp4_small(x_ptr, w_ptr, sc_ptr, y_ptr, M, N, K, BN: tl.constexpr, BK: tl.constexpr):
    m0 = tl.program_id(1) * 16
    rm = m0 + tl.arange(0, 16)
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    mmask, nmask = rm < M, rn < N
    half_k = K // 2
    ng = K // 32
    acc = tl.zeros((16, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rkx = k0 + tl.arange(0, BK)
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        rg = k0 // 32 + tl.arange(0, BK // 32)
        xt = tl.load(x_ptr + rm[:, None] * K + rkx[None, :], mask=mmask[:, None] & (rkx[None, :] < K), other=0.0).to(tl.bfloat16)
        w = tl.load(w_ptr + rn[:, None] * half_k + rkb[None, :], mask=nmask[:, None] & (rkb[None, :] < half_k), other=0, eviction_policy="evict_first")
        s = tl.load(sc_ptr + rn[:, None] * ng + rg[None, :], mask=nmask[:, None] & (rg[None, :] < ng), other=127, eviction_policy="evict_first")
        acc = tl.dot_scaled(xt, None, "bf16", tl.trans(w), s, "e2m1", acc=acc)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=mmask[:, None] & nmask[None, :])


def w4_mxfp4(
    x: torch.Tensor,
    w_u8: torch.Tensor,
    sc_u8: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """x (..., K) @ dequant_mxfp4(w_u8, sc_u8)^T -> (..., N) via Blackwell sm_120 tl.dot_scaled (block-32 UE8M0)."""
    orig = x.shape
    K = orig[-1]
    x2 = x.contiguous().view(-1, K)
    M = x2.shape[0]
    N = w_u8.shape[0]
    if not x2.is_cuda or (K % 32 != 0):
        w_deq = dequant_mxfp4_ref(w_u8, sc_u8, dtype=torch.float32)
        return (x2.float() @ w_deq.t()).to(out_dtype).view(*orig[:-1], N)
    y = torch.empty((M, N), device=x2.device, dtype=torch.bfloat16)
    _gemm_mxfp4_small[lambda meta: (triton.cdiv(N, meta["BN"]), triton.cdiv(M, 16))](
        x2, w_u8, sc_u8.view(torch.uint8), y, M, N, K
    )
    return y.to(out_dtype).view(*orig[:-1], N)


def capped_relu2(x: torch.Tensor, cap: float = 16.0) -> torch.Tensor:
    """Mistral 5 Nano activation: relu(cap * tanh(x / cap)) ** 2."""
    xf = x.float()
    v = torch.clamp(cap * torch.tanh(xf / cap), min=0.0)
    return (v * v).to(x.dtype)
