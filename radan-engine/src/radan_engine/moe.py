"""CUDA-graph-safe Triton Mixture-of-Experts kernels for radan_engine.

Supports three quantized expert formats in three execution regimes:
  1. M == 1 (single-token decode): direct (topk, cdiv(N, BN)) grid, zero sort overhead.
  2. 2 <= M <= 16 (speculative verify pass): GPU-sorted expert grouping on a fixed
     (M * topk, cdiv(N, BN)) grid so each active expert's weights are loaded from HBM ONCE
     across all tokens routed to it, with zero dynamic allocations or host syncs.
  3. M > 16 (prefill): per-hit-expert dequant + cuBLAS F.linear (never materializes all E experts).

Formats:
  - moe_q4_0:  GGUF Q4_0 experts (Gemma 4 26B-A4B: split [gate; up], gelu_tanh, optional per-expert down_scale)
  - moe_nvfp4: Inkling 2 Mini NVFP4 experts (interleaved [gate, up], block-16 E4M3FN scales + amax/denom, softcapped SwiGLU)
  - moe_mxfp8: Inkling 2 Mini MXFP8 experts (layers 20-23: E4M3FN weights + block-32 UE8M0 scales, softcapped SwiGLU)
  - moe_int4:  Symmetric/asymmetric INT4 group-wise experts (Qwen3.5/3.8 MoE: SiLU(gate) * up)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# ---- Shared Triton device helpers ----------------------------------------------------------------

@triton.jit
def _gelu_tanh(x):
    # tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    k = 0.7978845608028654
    z = k * (x + 0.044715 * x * x * x)
    # tl.tanh may not exist on older triton builds; tanh(z) = 1 - 2 / (exp(2z) + 1)
    ez = tl.exp(tl.clamp(2.0 * z, -40.0, 40.0))
    th = (ez - 1.0) / (ez + 1.0)
    return 0.5 * x * (1.0 + th)


@triton.jit
def _tanh(x):
    ez = tl.exp(tl.clamp(2.0 * x, -40.0, 40.0))
    return (ez - 1.0) / (ez + 1.0)


@triton.jit
def _softcapped_swiglu(gate, up, gate_cap: tl.constexpr, up_cap: tl.constexpr):
    g_cap = _tanh(gate / gate_cap) * gate_cap
    u_cap = _tanh(up / up_cap) * up_cap
    return g_cap * tl.sigmoid(gate) * u_cap


@triton.jit
def _nvfp4_e2m1(q):
    """Branchless NVFP4 E2M1 nibble (int32 0..15) -> float32 without SFU exp2."""
    mag = q & 7
    mf = mag.to(tl.float32)
    val = tl.where(mag < 4, 0.5 * mf, tl.where(mag < 6, mf - 2.0, 2.0 * (mf - 4.0)))
    return tl.where((q & 8) != 0, -val, val)


@triton.jit
def _ue8m0_to_f32(s):
    """Fast IEEE-754 bitcast of OCP UE8M0 scale byte (uint8/int32) -> float32."""
    si = s.to(tl.int32) & 0xFF
    return tl.where(si == 0, 0.0, (si << 23).to(tl.float32, bitcast=True))


@triton.jit
def _moe_weighted_reduce_kernel(
    slot_ptr, wts_ptr, out_ptr,
    M, K, TOPK: tl.constexpr, BLOCK_K: tl.constexpr,
):
    m = tl.program_id(0)
    rk = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = rk < K
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for s in range(TOPK):
        w = tl.load(wts_ptr + m * TOPK + s).to(tl.float32)
        v = tl.load(slot_ptr + (m * TOPK + s) * K + rk, mask=mask, other=0.0).to(tl.float32)
        acc += v * w
    tl.store(out_ptr + m * K + rk, acc.to(tl.bfloat16), mask=mask)


def _moe_weighted_reduce(slot_out: torch.Tensor, topk_weights: torch.Tensor, M: int, topk: int, K: int, dtype) -> torch.Tensor:
    if topk <= 16 and dtype == torch.bfloat16:
        out = torch.empty((M, K), device=slot_out.device, dtype=torch.bfloat16)
        bk = 256
        _moe_weighted_reduce_kernel[(M, triton.cdiv(K, bk))](
            slot_out, topk_weights.contiguous(), out, M, K, TOPK=topk, BLOCK_K=bk, num_warps=4,
        )
        return out
    return (slot_out.view(M, topk, K).float() * topk_weights.float()[..., None]).sum(dim=1).to(dtype)


# ==================================================================================================
# 1. Q4_0 MoE (Gemma 4 26B-A4B)
# ==================================================================================================

@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (16, 32) for bk in (256, 512) for w in (4,)],
    key=["I", "K"])
@triton.jit
def _moe_q4_0_gate_up_m1(
    x_ptr, wq_ptr, wd_ptr, ids_ptr, act_ptr,
    I, K, stride_we, stride_de,
    BN: tl.constexpr, BK: tl.constexpr,
):
    slot = tl.program_id(0)
    e = tl.load(ids_ptr + slot)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < I
    half_k = K // 2
    ng_k = K // 32
    acc_g = tl.zeros((BN,), dtype=tl.float32)
    acc_u = tl.zeros((BN,), dtype=tl.float32)
    bi = tl.arange(0, BK // 32)[:, None]
    ei = tl.arange(0, 16)[None, :]
    wg_base = wq_ptr + e * stride_we
    dg_base = wd_ptr + e * stride_de
    for k0 in range(0, K, BK):
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_k
        rg = k0 // 32 + tl.arange(0, BK // 32)
        gmask = rg < ng_k

        idx_lo = k0 + bi * 32 + ei
        idx_hi = idx_lo + 16
        x_lo = tl.load(x_ptr + idx_lo, mask=idx_lo < K, other=0.0).to(tl.float32)
        x_hi = tl.load(x_ptr + idx_hi, mask=idx_hi < K, other=0.0).to(tl.float32)

        wg = tl.reshape(tl.load(wg_base + rn[:, None] * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0).to(tl.int32), (BN, BK // 32, 16))
        sg = tl.load(dg_base + rn[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0).to(tl.float32)
        acc_g += tl.sum(tl.sum((((wg & 15) - 8).to(tl.float32)) * x_lo[None] + (((wg >> 4) - 8).to(tl.float32)) * x_hi[None], axis=2) * sg, axis=1)

        wu = tl.reshape(tl.load(wg_base + (rn[:, None] + I) * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0).to(tl.int32), (BN, BK // 32, 16))
        su = tl.load(dg_base + (rn[:, None] + I) * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0).to(tl.float32)
        acc_u += tl.sum(tl.sum((((wu & 15) - 8).to(tl.float32)) * x_lo[None] + (((wu >> 4) - 8).to(tl.float32)) * x_hi[None], axis=2) * su, axis=1)

    out = (_gelu_tanh(acc_g) * acc_u).to(tl.bfloat16)
    tl.store(act_ptr + slot * I + rn, out, mask=nmask)


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (16, 32) for bk in (256, 512) for w in (4,)],
    key=["K", "I"])
@triton.jit
def _moe_q4_0_down_m1(
    act_ptr, wq_ptr, wd_ptr, ids_ptr, ds_ptr, out_ptr,
    K, I, stride_we, stride_de, HAS_DS: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    slot = tl.program_id(0)
    e = tl.load(ids_ptr + slot)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < K
    half_i = I // 2
    ng_i = I // 32
    acc = tl.zeros((BN,), dtype=tl.float32)
    bi = tl.arange(0, BK // 32)[:, None]
    ei = tl.arange(0, 16)[None, :]
    w_base = wq_ptr + e * stride_we
    d_base = wd_ptr + e * stride_de
    a_base = act_ptr + slot * I
    for k0 in range(0, I, BK):
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_i
        rg = k0 // 32 + tl.arange(0, BK // 32)
        gmask = rg < ng_i
        idx_lo = k0 + bi * 32 + ei
        idx_hi = idx_lo + 16
        a_lo = tl.load(a_base + idx_lo, mask=idx_lo < I, other=0.0).to(tl.float32)
        a_hi = tl.load(a_base + idx_hi, mask=idx_hi < I, other=0.0).to(tl.float32)
        w = tl.reshape(tl.load(w_base + rn[:, None] * half_i + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0).to(tl.int32), (BN, BK // 32, 16))
        s = tl.load(d_base + rn[:, None] * ng_i + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0).to(tl.float32)
        acc += tl.sum(tl.sum((((w & 15) - 8).to(tl.float32)) * a_lo[None] + (((w >> 4) - 8).to(tl.float32)) * a_hi[None], axis=2) * s, axis=1)
    if HAS_DS:
        acc = acc * tl.load(ds_ptr + e).to(tl.float32)
    tl.store(out_ptr + slot * K + rn, acc.to(tl.bfloat16), mask=nmask)


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (16, 32) for bk in (128, 256) for w in (4,)],
    key=["I", "K"])
@triton.jit
def _moe_q4_0_gate_up_grouped(
    x_ptr, wq_ptr, wd_ptr, sorted_exp_ptr, order_ptr, act_ptr,
    S, topk, I, K, stride_we, stride_de,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_s = tl.program_id(0)
    e = tl.load(sorted_exp_ptr + pid_s)
    prev_e = tl.load(sorted_exp_ptr + tl.maximum(0, pid_s - 1))
    if pid_s > 0 and e == prev_e:
        return

    r_vec = pid_s + tl.arange(0, 16)
    e_vec = tl.load(sorted_exp_ptr + r_vec, mask=r_vec < S, other=-1)
    rmask = (r_vec < S) & (e_vec == e)
    s_idx = tl.load(order_ptr + r_vec, mask=rmask, other=0)
    tok_idx = s_idx // topk

    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < I
    half_k = K // 2
    ng_k = K // 32
    acc_g = tl.zeros((16, BN), dtype=tl.float32)
    acc_u = tl.zeros((16, BN), dtype=tl.float32)
    bi = tl.arange(0, BK // 32)[:, None]
    ei = tl.arange(0, 16)[None, :]
    wg_base = wq_ptr + e * stride_we
    dg_base = wd_ptr + e * stride_de

    for k0 in range(0, K, BK):
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_k
        rg = k0 // 32 + tl.arange(0, BK // 32)
        gmask = rg < ng_k
        idx_lo = k0 + bi * 32 + ei
        idx_hi = idx_lo + 16
        x_lo = tl.load(x_ptr + tok_idx[:, None, None] * K + idx_lo[None, :, :], mask=rmask[:, None, None] & (idx_lo[None, :, :] < K), other=0.0).to(tl.bfloat16)
        x_hi = tl.load(x_ptr + tok_idx[:, None, None] * K + idx_hi[None, :, :], mask=rmask[:, None, None] & (idx_hi[None, :, :] < K), other=0.0).to(tl.bfloat16)
        xt = tl.reshape(tl.join(x_lo, x_hi), (16, BK))

        wg = tl.reshape(tl.load(wg_base + rn[:, None] * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0).to(tl.int32), (BN, BK // 32, 16))
        sg = tl.load(dg_base + rn[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0).to(tl.float32)[:, :, None]
        wdg = tl.reshape(tl.join((((wg & 15) - 8).to(tl.float32) * sg).to(tl.bfloat16), (((wg >> 4) - 8).to(tl.float32) * sg).to(tl.bfloat16)), (BN, BK))
        acc_g = tl.dot(xt, tl.trans(wdg), acc_g)

        wu = tl.reshape(tl.load(wg_base + (rn[:, None] + I) * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0).to(tl.int32), (BN, BK // 32, 16))
        su = tl.load(dg_base + (rn[:, None] + I) * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0).to(tl.float32)[:, :, None]
        wdu = tl.reshape(tl.join((((wu & 15) - 8).to(tl.float32) * su).to(tl.bfloat16), (((wu >> 4) - 8).to(tl.float32) * su).to(tl.bfloat16)), (BN, BK))
        acc_u = tl.dot(xt, tl.trans(wdu), acc_u)

    out = (_gelu_tanh(acc_g) * acc_u).to(tl.bfloat16)
    tl.store(act_ptr + s_idx[:, None] * I + rn[None, :], out, mask=rmask[:, None] & nmask[None, :])


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (16, 32) for bk in (128, 256) for w in (4,)],
    key=["K", "I"])
@triton.jit
def _moe_q4_0_down_grouped(
    act_ptr, wq_ptr, wd_ptr, sorted_exp_ptr, order_ptr, ds_ptr, out_ptr,
    S, K, I, stride_we, stride_de, HAS_DS: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_s = tl.program_id(0)
    e = tl.load(sorted_exp_ptr + pid_s)
    prev_e = tl.load(sorted_exp_ptr + tl.maximum(0, pid_s - 1))
    if pid_s > 0 and e == prev_e:
        return

    r_vec = pid_s + tl.arange(0, 16)
    e_vec = tl.load(sorted_exp_ptr + r_vec, mask=r_vec < S, other=-1)
    rmask = (r_vec < S) & (e_vec == e)
    s_idx = tl.load(order_ptr + r_vec, mask=rmask, other=0)

    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < K
    half_i = I // 2
    ng_i = I // 32
    acc = tl.zeros((16, BN), dtype=tl.float32)
    bi = tl.arange(0, BK // 32)[:, None]
    ei = tl.arange(0, 16)[None, :]
    w_base = wq_ptr + e * stride_we
    d_base = wd_ptr + e * stride_de

    for k0 in range(0, I, BK):
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_i
        rg = k0 // 32 + tl.arange(0, BK // 32)
        gmask = rg < ng_i
        idx_lo = k0 + bi * 32 + ei
        idx_hi = idx_lo + 16
        a_lo = tl.load(act_ptr + s_idx[:, None, None] * I + idx_lo[None, :, :], mask=rmask[:, None, None] & (idx_lo[None, :, :] < I), other=0.0).to(tl.bfloat16)
        a_hi = tl.load(act_ptr + s_idx[:, None, None] * I + idx_hi[None, :, :], mask=rmask[:, None, None] & (idx_hi[None, :, :] < I), other=0.0).to(tl.bfloat16)
        at = tl.reshape(tl.join(a_lo, a_hi), (16, BK))
        w = tl.reshape(tl.load(w_base + rn[:, None] * half_i + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0).to(tl.int32), (BN, BK // 32, 16))
        s = tl.load(d_base + rn[:, None] * ng_i + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0).to(tl.float32)[:, :, None]
        wd = tl.reshape(tl.join((((w & 15) - 8).to(tl.float32) * s).to(tl.bfloat16), (((w >> 4) - 8).to(tl.float32) * s).to(tl.bfloat16)), (BN, BK))
        acc = tl.dot(at, tl.trans(wd), acc)

    if HAS_DS:
        acc = acc * tl.load(ds_ptr + e).to(tl.float32)
    tl.store(out_ptr + s_idx[:, None] * K + rn[None, :], acc.to(tl.bfloat16), mask=rmask[:, None] & nmask[None, :])


def moe_q4_0(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_q: torch.Tensor,
    w13_d: torch.Tensor,
    w2_q: torch.Tensor,
    w2_d: torch.Tensor,
    down_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Q4_0 MoE forward for Gemma 4 26B-A4B (split [gate; up], gelu_tanh).
    x: (M, K) BF16, topk_ids: (M, topk) int64/int32, topk_weights: (M, topk) float/bf16.
    """
    M, K = x.shape
    topk = topk_ids.shape[1]
    E, two_I, half_k = w13_q.shape
    I = two_I // 2
    if M > 16:
        return _moe_q4_0_prefill(x, topk_ids, topk_weights, w13_q, w13_d, w2_q, w2_d, down_scale)
    x = x.contiguous()
    ids_flat = topk_ids.reshape(-1)
    act = torch.empty((M * topk, I), device=x.device, dtype=torch.bfloat16)
    slot_out = torch.empty((M * topk, K), device=x.device, dtype=torch.bfloat16)
    ds = down_scale if down_scale is not None else x
    has_ds = down_scale is not None
    if M == 1:
        _moe_q4_0_gate_up_m1[lambda meta: (topk, triton.cdiv(I, meta["BN"]))](
            x, w13_q, w13_d, ids_flat, act, I, K, w13_q.stride(0), w13_d.stride(0),
        )
        _moe_q4_0_down_m1[lambda meta: (topk, triton.cdiv(K, meta["BN"]))](
            act, w2_q, w2_d, ids_flat, ds, slot_out, K, I, w2_q.stride(0), w2_d.stride(0), HAS_DS=has_ds,
        )
    else:
        S = M * topk
        sorted_exp, order = torch.sort(ids_flat)
        _moe_q4_0_gate_up_grouped[lambda meta: (S, triton.cdiv(I, meta["BN"]))](
            x, w13_q, w13_d, sorted_exp, order, act, S, topk, I, K, w13_q.stride(0), w13_d.stride(0),
        )
        _moe_q4_0_down_grouped[lambda meta: (S, triton.cdiv(K, meta["BN"]))](
            act, w2_q, w2_d, sorted_exp, order, ds, slot_out, S, K, I, w2_q.stride(0), w2_d.stride(0), HAS_DS=has_ds,
        )
    return _moe_weighted_reduce(slot_out, topk_weights, M, topk, K, x.dtype)


def _dequant_q4_0_2d(qp: torch.Tensor, d: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    N, half_k = qp.shape
    K = half_k * 2
    b = qp.view(N, K // 32, 16)
    lo = (b & 0x0F).to(torch.int32) - 8
    hi = (b >> 4).to(torch.int32) - 8
    return (torch.cat([lo, hi], dim=-1).float() * d.float()[..., None]).view(N, K).to(dtype)


def _moe_q4_0_prefill(x, topk_ids, topk_weights, w13_q, w13_d, w2_q, w2_d, down_scale):
    M, K = x.shape
    E = w13_q.shape[0]
    out = torch.zeros((M, K), device=x.device, dtype=torch.float32)
    mask = F.one_hot(topk_ids.long(), num_classes=E).permute(2, 1, 0)
    hits = mask.sum(dim=(-1, -2)).nonzero(as_tuple=False).flatten().tolist()
    for e in hits:
        slot_pos, tok_idx = torch.where(mask[e])
        w13 = _dequant_q4_0_2d(w13_q[e], w13_d[e], x.dtype)
        w2 = _dequant_q4_0_2d(w2_q[e], w2_d[e], x.dtype)
        g, u = F.linear(x[tok_idx], w13).chunk(2, dim=-1)
        h = F.gelu(g.float(), approximate="tanh") * u.float()
        y = F.linear(h.to(x.dtype), w2).float()
        if down_scale is not None:
            y = y * down_scale[e].float()
        out.index_add_(0, tok_idx, y * topk_weights[tok_idx, slot_pos, None].float())
    return out.to(x.dtype)


# ==================================================================================================
# 2. NVFP4 MoE (Inkling 2 Mini layers 0..19: interleaved gate/up, block-16 E4M3FN scales + amax/denom)
# ==================================================================================================

@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (8, 16, 32) for bk in (256, 512) for w in (2, 4)],
    key=["I", "K"])
@triton.jit
def _moe_nvfp4_gate_up_m1(
    x_ptr, w_ptr, sc_ptr, amax_ptr, denom_ptr, ids_ptr, act_ptr,
    I, K, stride_we, stride_se,
    GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    slot = tl.program_id(0)
    e = tl.load(ids_ptr + slot)
    outer = tl.load(amax_ptr + e).to(tl.float32) / tl.load(denom_ptr).to(tl.float32)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < I
    half_k = K // 2
    ng_k = K // 16
    acc_g = tl.zeros((BN,), dtype=tl.float32)
    acc_u = tl.zeros((BN,), dtype=tl.float32)
    w_base = w_ptr + e * stride_we
    s_base = sc_ptr + e * stride_se
    for k0 in range(0, K, BK):
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_k
        rg = k0 // 16 + tl.arange(0, BK // 16)
        gmask = rg < ng_k
        rk_even = k0 + tl.arange(0, BK // 2) * 2
        x0 = tl.load(x_ptr + rk_even, mask=rk_even < K, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + rk_even + 1, mask=(rk_even + 1) < K, other=0.0).to(tl.float32)

        row_g = 2 * rn
        wg = tl.load(w_base + row_g[:, None] * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0, eviction_policy="evict_first").to(tl.int32)
        sg = tl.load(s_base + row_g[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first").to(tl.float32)
        dot_g = _nvfp4_e2m1(wg & 15) * x0[None, :] + _nvfp4_e2m1(wg >> 4) * x1[None, :]
        acc_g += tl.sum(tl.sum(tl.reshape(dot_g, (BN, BK // 16, 8)), axis=2) * sg, axis=1)

        row_u = 2 * rn + 1
        wu = tl.load(w_base + row_u[:, None] * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0, eviction_policy="evict_first").to(tl.int32)
        su = tl.load(s_base + row_u[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first").to(tl.float32)
        dot_u = _nvfp4_e2m1(wu & 15) * x0[None, :] + _nvfp4_e2m1(wu >> 4) * x1[None, :]
        acc_u += tl.sum(tl.sum(tl.reshape(dot_u, (BN, BK // 16, 8)), axis=2) * su, axis=1)

    acc_g = acc_g * outer
    acc_u = acc_u * outer
    out = _softcapped_swiglu(acc_g, acc_u, GATE_CAP, UP_CAP).to(tl.bfloat16)
    tl.store(act_ptr + slot * I + rn, out, mask=nmask)


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (8, 16, 32) for bk in (256, 512) for w in (2, 4)],
    key=["K", "I"])
@triton.jit
def _moe_nvfp4_down_m1(
    act_ptr, w_ptr, sc_ptr, amax_ptr, denom_ptr, ids_ptr, out_ptr,
    K, I, stride_we, stride_se,
    BN: tl.constexpr, BK: tl.constexpr,
):
    slot = tl.program_id(0)
    e = tl.load(ids_ptr + slot)
    outer = tl.load(amax_ptr + e).to(tl.float32) / tl.load(denom_ptr).to(tl.float32)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < K
    half_i = I // 2
    ng_i = I // 16
    acc = tl.zeros((BN,), dtype=tl.float32)
    w_base = w_ptr + e * stride_we
    s_base = sc_ptr + e * stride_se
    a_base = act_ptr + slot * I
    for k0 in range(0, I, BK):
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_i
        rg = k0 // 16 + tl.arange(0, BK // 16)
        gmask = rg < ng_i
        rk_even = k0 + tl.arange(0, BK // 2) * 2
        a0 = tl.load(a_base + rk_even, mask=rk_even < I, other=0.0).to(tl.float32)
        a1 = tl.load(a_base + rk_even + 1, mask=(rk_even + 1) < I, other=0.0).to(tl.float32)
        w = tl.load(w_base + rn[:, None] * half_i + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0, eviction_policy="evict_first").to(tl.int32)
        s = tl.load(s_base + rn[:, None] * ng_i + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first").to(tl.float32)
        dot = _nvfp4_e2m1(w & 15) * a0[None, :] + _nvfp4_e2m1(w >> 4) * a1[None, :]
        acc += tl.sum(tl.sum(tl.reshape(dot, (BN, BK // 16, 8)), axis=2) * s, axis=1)
    tl.store(out_ptr + slot * K + rn, (acc * outer).to(tl.bfloat16), mask=nmask)


@triton.autotune(
    configs=[
        triton.Config({"BN": bn, "BK": bk}, num_warps=4, num_stages=st)
        for bn in (16, 32, 64)
        for bk in (64, 128, 256)
        for st in (2, 3)
    ],
    key=["I", "K"])
@triton.jit
def _moe_nvfp4_gate_up_grouped(
    x_ptr, w_ptr, sc_ptr, amax_ptr, denom_ptr, sorted_exp_ptr, order_ptr, act_ptr,
    S, topk, I, K, stride_we, stride_se,
    GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_s = tl.program_id(0)
    e = tl.load(sorted_exp_ptr + pid_s)
    prev_e = tl.load(sorted_exp_ptr + tl.maximum(0, pid_s - 1))
    if pid_s > 0 and e == prev_e:
        return
    outer = tl.load(amax_ptr + e).to(tl.float32) / tl.load(denom_ptr).to(tl.float32)

    r_vec = pid_s + tl.arange(0, 16)
    e_vec = tl.load(sorted_exp_ptr + r_vec, mask=r_vec < S, other=-1)
    rmask = (r_vec < S) & (e_vec == e)
    s_idx = tl.load(order_ptr + r_vec, mask=rmask, other=0)
    tok_idx = s_idx // topk

    pid_n = tl.program_id(1)
    rn = pid_n * BN + tl.arange(0, BN)
    r2n = pid_n * (2 * BN) + tl.arange(0, 2 * BN)
    nmask = rn < I
    nmask2 = r2n < (2 * I)
    half_k = K // 2
    ng_k = K // 16
    acc = tl.zeros((16, 2 * BN), dtype=tl.float32)
    w_base = w_ptr + e * stride_we
    s_base = sc_ptr + e * stride_se

    for k0 in range(0, K, BK):
        rkx = k0 + tl.arange(0, BK)
        xt = tl.load(x_ptr + tok_idx[:, None] * K + rkx[None, :], mask=rmask[:, None] & (rkx[None, :] < K), other=0.0).to(tl.bfloat16)
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_k
        rg = k0 // 16 + tl.arange(0, BK // 16)
        gmask = rg < ng_k

        w = tl.load(w_base + r2n[:, None] * half_k + rkb[None, :], mask=nmask2[:, None] & bmask[None, :], other=0, eviction_policy="evict_first")
        s = tl.load(s_base + r2n[:, None] * ng_k + rg[None, :], mask=nmask2[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first")
        acc = tl.dot_scaled(xt, None, "bf16", tl.trans(w), s, "e2m1", acc=acc)

    acc_g, acc_u = tl.split(tl.reshape(acc, (16, BN, 2)))
    out = _softcapped_swiglu(acc_g * outer, acc_u * outer, GATE_CAP, UP_CAP).to(tl.bfloat16)
    tl.store(act_ptr + s_idx[:, None] * I + rn[None, :], out, mask=rmask[:, None] & nmask[None, :])


@triton.autotune(
    configs=[
        triton.Config({"BN": bn, "BK": bk}, num_warps=4, num_stages=st)
        for bn in (16, 32, 64)
        for bk in (64, 128, 256)
        for st in (2, 3)
    ],
    key=["K", "I"])
@triton.jit
def _moe_nvfp4_down_grouped(
    act_ptr, w_ptr, sc_ptr, amax_ptr, denom_ptr, sorted_exp_ptr, order_ptr, out_ptr,
    S, K, I, stride_we, stride_se,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_s = tl.program_id(0)
    e = tl.load(sorted_exp_ptr + pid_s)
    prev_e = tl.load(sorted_exp_ptr + tl.maximum(0, pid_s - 1))
    if pid_s > 0 and e == prev_e:
        return
    outer = tl.load(amax_ptr + e).to(tl.float32) / tl.load(denom_ptr).to(tl.float32)

    r_vec = pid_s + tl.arange(0, 16)
    e_vec = tl.load(sorted_exp_ptr + r_vec, mask=r_vec < S, other=-1)
    rmask = (r_vec < S) & (e_vec == e)
    s_idx = tl.load(order_ptr + r_vec, mask=rmask, other=0)

    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < K
    half_i = I // 2
    ng_i = I // 16
    acc = tl.zeros((16, BN), dtype=tl.float32)
    w_base = w_ptr + e * stride_we
    s_base = sc_ptr + e * stride_se

    for k0 in range(0, I, BK):
        rkx = k0 + tl.arange(0, BK)
        at = tl.load(act_ptr + s_idx[:, None] * I + rkx[None, :], mask=rmask[:, None] & (rkx[None, :] < I), other=0.0).to(tl.bfloat16)
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_i
        rg = k0 // 16 + tl.arange(0, BK // 16)
        gmask = rg < ng_i
        w = tl.load(w_base + rn[:, None] * half_i + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0, eviction_policy="evict_first")
        s = tl.load(s_base + rn[:, None] * ng_i + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first")
        acc = tl.dot_scaled(at, None, "bf16", tl.trans(w), s, "e2m1", acc=acc)

    tl.store(out_ptr + s_idx[:, None] * K + rn[None, :], (acc * outer).to(tl.bfloat16), mask=rmask[:, None] & nmask[None, :])


@triton.autotune(
    configs=[
        triton.Config({"BN": bn, "BK": bk}, num_warps=4, num_stages=st)
        for bn in (16, 32)
        for bk in (64, 128)
        for st in (2,)
    ],
    key=["I", "K"])
@triton.jit
def _moe_nvfp4_gate_up_tiled(
    x_ptr, w_ptr, sc_ptr, amax_ptr, denom_ptr, starts_ptr, ends_ptr, order_ptr, act_ptr,
    topk, I, K, stride_we, stride_se, MAX_TILES: tl.constexpr,
    GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid // MAX_TILES
    tile_t = pid % MAX_TILES
    t0 = tl.load(starts_ptr + e) + tile_t * 64
    end_e = tl.load(ends_ptr + e)
    if t0 >= end_e:
        return
    outer = tl.load(amax_ptr + e).to(tl.float32) / tl.load(denom_ptr).to(tl.float32)

    r_vec = t0 + tl.arange(0, 64)
    rmask = r_vec < end_e
    s_idx = tl.load(order_ptr + r_vec, mask=rmask, other=0)
    tok_idx = s_idx // topk

    pid_n = tl.program_id(1)
    rn = pid_n * BN + tl.arange(0, BN)
    r2n = pid_n * (2 * BN) + tl.arange(0, 2 * BN)
    nmask = rn < I
    nmask2 = r2n < (2 * I)
    half_k = K // 2
    ng_k = K // 16
    acc = tl.zeros((64, 2 * BN), dtype=tl.float32)
    w_base = w_ptr + e * stride_we
    s_base = sc_ptr + e * stride_se

    for k0 in range(0, K, BK):
        rkx = k0 + tl.arange(0, BK)
        xt = tl.load(x_ptr + tok_idx[:, None] * K + rkx[None, :], mask=rmask[:, None] & (rkx[None, :] < K), other=0.0).to(tl.bfloat16)
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_k
        rg = k0 // 16 + tl.arange(0, BK // 16)
        gmask = rg < ng_k

        w = tl.load(w_base + r2n[:, None] * half_k + rkb[None, :], mask=nmask2[:, None] & bmask[None, :], other=0, eviction_policy="evict_first")
        s = tl.load(s_base + r2n[:, None] * ng_k + rg[None, :], mask=nmask2[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first")
        acc = tl.dot_scaled(xt, None, "bf16", tl.trans(w), s, "e2m1", acc=acc)

    acc_g, acc_u = tl.split(tl.reshape(acc, (64, BN, 2)))
    out = _softcapped_swiglu(acc_g * outer, acc_u * outer, GATE_CAP, UP_CAP).to(tl.bfloat16)
    tl.store(act_ptr + s_idx[:, None] * I + rn[None, :], out, mask=rmask[:, None] & nmask[None, :])


@triton.autotune(
    configs=[
        triton.Config({"BN": bn, "BK": bk}, num_warps=4, num_stages=st)
        for bn in (16, 32, 64)
        for bk in (64, 128)
        for st in (2,)
    ],
    key=["K", "I"])
@triton.jit
def _moe_nvfp4_down_tiled(
    act_ptr, w_ptr, sc_ptr, amax_ptr, denom_ptr, starts_ptr, ends_ptr, order_ptr, out_ptr,
    K, I, stride_we, stride_se, MAX_TILES: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid // MAX_TILES
    tile_t = pid % MAX_TILES
    t0 = tl.load(starts_ptr + e) + tile_t * 64
    end_e = tl.load(ends_ptr + e)
    if t0 >= end_e:
        return
    outer = tl.load(amax_ptr + e).to(tl.float32) / tl.load(denom_ptr).to(tl.float32)

    r_vec = t0 + tl.arange(0, 64)
    rmask = r_vec < end_e
    s_idx = tl.load(order_ptr + r_vec, mask=rmask, other=0)

    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < K
    half_i = I // 2
    ng_i = I // 16
    acc = tl.zeros((64, BN), dtype=tl.float32)
    w_base = w_ptr + e * stride_we
    s_base = sc_ptr + e * stride_se

    for k0 in range(0, I, BK):
        rkx = k0 + tl.arange(0, BK)
        at = tl.load(act_ptr + s_idx[:, None] * I + rkx[None, :], mask=rmask[:, None] & (rkx[None, :] < I), other=0.0).to(tl.bfloat16)
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_i
        rg = k0 // 16 + tl.arange(0, BK // 16)
        gmask = rg < ng_i
        w = tl.load(w_base + rn[:, None] * half_i + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0, eviction_policy="evict_first")
        s = tl.load(s_base + rn[:, None] * ng_i + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first")
        acc = tl.dot_scaled(at, None, "bf16", tl.trans(w), s, "e2m1", acc=acc)

    tl.store(out_ptr + s_idx[:, None] * K + rn[None, :], (acc * outer).to(tl.bfloat16), mask=rmask[:, None] & nmask[None, :])


def _dequant_nvfp4_expert(w_u8: torch.Tensor, sc_f8: torch.Tensor, amax: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], device=w_u8.device, dtype=torch.float32)
    rows, half_c = w_u8.shape
    vals = torch.empty((rows, half_c * 2), device=w_u8.device, dtype=torch.float32)
    vals[:, 0::2] = lut[(w_u8 & 15).long()]
    vals[:, 1::2] = lut[(w_u8 >> 4).long()]
    vals = vals.view(rows, -1, 16) * sc_f8.float()[..., None]
    return (vals.view(rows, half_c * 2) * (amax.float() / denom.float())).to(torch.bfloat16)


def moe_nvfp4(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_w: torch.Tensor,
    w13_s: torch.Tensor,
    w13_amax: torch.Tensor,
    w13_denom: torch.Tensor,
    w2_w: torch.Tensor,
    w2_s: torch.Tensor,
    w2_amax: torch.Tensor,
    w2_denom: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Inkling 2 Mini NVFP4 MoE (interleaved gate/up rows, block-16 E4M3FN scales + amax/denom)."""
    M, K = x.shape
    topk = topk_ids.shape[1]
    E, two_I, _ = w13_w.shape
    I = two_I // 2
    x = x.contiguous()
    ids_flat = topk_ids.reshape(-1)
    act = torch.empty((M * topk, I), device=x.device, dtype=torch.bfloat16)
    slot_out = torch.empty((M * topk, K), device=x.device, dtype=torch.bfloat16)
    if M == 1:
        _moe_nvfp4_gate_up_m1[lambda meta: (topk, triton.cdiv(I, meta["BN"]))](
            x, w13_w, w13_s, w13_amax, w13_denom, ids_flat, act,
            I, K, w13_w.stride(0), w13_s.stride(0), GATE_CAP=gate_cap, UP_CAP=up_cap,
        )
        _moe_nvfp4_down_m1[lambda meta: (topk, triton.cdiv(K, meta["BN"]))](
            act, w2_w, w2_s, w2_amax, w2_denom, ids_flat, slot_out,
            K, I, w2_w.stride(0), w2_s.stride(0),
        )
    elif M <= 16:
        S = M * topk
        sorted_exp, order = torch.sort(ids_flat)
        _moe_nvfp4_gate_up_grouped[lambda meta: (S, triton.cdiv(I, meta["BN"]))](
            x, w13_w, w13_s, w13_amax, w13_denom, sorted_exp, order, act,
            S, topk, I, K, w13_w.stride(0), w13_s.stride(0), GATE_CAP=gate_cap, UP_CAP=up_cap,
        )
        _moe_nvfp4_down_grouped[lambda meta: (S, triton.cdiv(K, meta["BN"]))](
            act, w2_w, w2_s, w2_amax, w2_denom, sorted_exp, order, slot_out,
            S, K, I, w2_w.stride(0), w2_s.stride(0),
        )
    else:
        order = torch.argsort(ids_flat)
        counts = torch.zeros(E, device=x.device, dtype=torch.int64)
        counts.scatter_add_(0, ids_flat.long(), torch.ones_like(ids_flat, dtype=torch.int64))
        ends = counts.cumsum(0)
        starts = ends - counts
        max_tiles = triton.cdiv(M, 64)
        _moe_nvfp4_gate_up_tiled[lambda meta: (E * max_tiles, triton.cdiv(I, meta["BN"]))](
            x, w13_w, w13_s, w13_amax, w13_denom, starts, ends, order, act,
            topk, I, K, w13_w.stride(0), w13_s.stride(0), MAX_TILES=max_tiles, GATE_CAP=gate_cap, UP_CAP=up_cap,
        )
        _moe_nvfp4_down_tiled[lambda meta: (E * max_tiles, triton.cdiv(K, meta["BN"]))](
            act, w2_w, w2_s, w2_amax, w2_denom, starts, ends, order, slot_out,
            K, I, w2_w.stride(0), w2_s.stride(0), MAX_TILES=max_tiles,
        )
    return _moe_weighted_reduce(slot_out, topk_weights, M, topk, K, x.dtype)


# ==================================================================================================
# 2b. ModelOpt NVFP4 MoE (Qwen4-35B-A3B: independent gate/up s2 float32 scales, uncapped SwiGLU)
# ==================================================================================================

@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (16, 32, 64) for bk in (128, 256) for w in (2, 4)],
    key=["I", "K"])
@triton.jit
def _moe_nvfp4_mo_gate_up_m1(
    x_ptr, w_ptr, sc_ptr, s2_ptr, ids_ptr, act_ptr,
    I, K, stride_we, stride_se,
    BN: tl.constexpr, BK: tl.constexpr,
):
    slot = tl.program_id(0)
    e = tl.load(ids_ptr + slot)
    s2_g = tl.load(s2_ptr + e * 2).to(tl.float32)
    s2_u = tl.load(s2_ptr + e * 2 + 1).to(tl.float32)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < I
    half_k = K // 2
    ng_k = K // 16
    acc_g = tl.zeros((BN,), dtype=tl.float32)
    acc_u = tl.zeros((BN,), dtype=tl.float32)
    w_base = w_ptr + e * stride_we
    s_base = sc_ptr + e * stride_se
    for k0 in range(0, K, BK):
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_k
        rg = k0 // 16 + tl.arange(0, BK // 16)
        gmask = rg < ng_k
        rk_even = k0 + tl.arange(0, BK // 2) * 2
        x0 = tl.load(x_ptr + rk_even, mask=rk_even < K, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + rk_even + 1, mask=(rk_even + 1) < K, other=0.0).to(tl.float32)

        row_g = 2 * rn
        wg = tl.load(w_base + row_g[:, None] * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0, eviction_policy="evict_first").to(tl.int32)
        sg = tl.load(s_base + row_g[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first").to(tl.float32)
        dot_g = _nvfp4_e2m1(wg & 15) * x0[None, :] + _nvfp4_e2m1(wg >> 4) * x1[None, :]
        acc_g += tl.sum(tl.sum(tl.reshape(dot_g, (BN, BK // 16, 8)), axis=2) * sg, axis=1)

        row_u = 2 * rn + 1
        wu = tl.load(w_base + row_u[:, None] * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0, eviction_policy="evict_first").to(tl.int32)
        su = tl.load(s_base + row_u[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first").to(tl.float32)
        dot_u = _nvfp4_e2m1(wu & 15) * x0[None, :] + _nvfp4_e2m1(wu >> 4) * x1[None, :]
        acc_u += tl.sum(tl.sum(tl.reshape(dot_u, (BN, BK // 16, 8)), axis=2) * su, axis=1)

    g = acc_g * s2_g
    u = acc_u * s2_u
    out = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
    tl.store(act_ptr + slot * I + rn, out, mask=nmask)


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (16, 32, 64) for bk in (128, 256, 512) for w in (2, 4)],
    key=["K", "I"])
@triton.jit
def _moe_nvfp4_mo_down_m1(
    act_ptr, w_ptr, sc_ptr, s2_ptr, ids_ptr, out_ptr,
    K, I, stride_we, stride_se,
    BN: tl.constexpr, BK: tl.constexpr,
):
    slot = tl.program_id(0)
    e = tl.load(ids_ptr + slot)
    s2 = tl.load(s2_ptr + e).to(tl.float32)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < K
    half_i = I // 2
    ng_i = I // 16
    acc = tl.zeros((BN,), dtype=tl.float32)
    w_base = w_ptr + e * stride_we
    s_base = sc_ptr + e * stride_se
    a_base = act_ptr + slot * I
    for k0 in range(0, I, BK):
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_i
        rg = k0 // 16 + tl.arange(0, BK // 16)
        gmask = rg < ng_i
        rk_even = k0 + tl.arange(0, BK // 2) * 2
        a0 = tl.load(a_base + rk_even, mask=rk_even < I, other=0.0).to(tl.float32)
        a1 = tl.load(a_base + rk_even + 1, mask=(rk_even + 1) < I, other=0.0).to(tl.float32)
        w = tl.load(w_base + rn[:, None] * half_i + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0, eviction_policy="evict_first").to(tl.int32)
        s = tl.load(s_base + rn[:, None] * ng_i + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first").to(tl.float32)
        dot = _nvfp4_e2m1(w & 15) * a0[None, :] + _nvfp4_e2m1(w >> 4) * a1[None, :]
        acc += tl.sum(tl.sum(tl.reshape(dot, (BN, BK // 16, 8)), axis=2) * s, axis=1)
    tl.store(out_ptr + slot * K + rn, (acc * s2).to(tl.bfloat16), mask=nmask)


@triton.autotune(
    configs=[
        triton.Config({"BN": bn, "BK": bk}, num_warps=4, num_stages=st)
        for bn in (16, 32, 64)
        for bk in (64, 128, 256)
        for st in (2, 3)
    ],
    key=["I", "K"])
@triton.jit
def _moe_nvfp4_mo_gate_up_grouped(
    x_ptr, w_ptr, sc_ptr, s2_ptr, sorted_exp_ptr, order_ptr, act_ptr,
    S, topk, I, K, stride_we, stride_se,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_s = tl.program_id(0)
    e = tl.load(sorted_exp_ptr + pid_s)
    prev_e = tl.load(sorted_exp_ptr + tl.maximum(0, pid_s - 1))
    if pid_s > 0 and e == prev_e:
        return
    s2_g = tl.load(s2_ptr + e * 2).to(tl.float32)
    s2_u = tl.load(s2_ptr + e * 2 + 1).to(tl.float32)

    r_vec = pid_s + tl.arange(0, 16)
    e_vec = tl.load(sorted_exp_ptr + r_vec, mask=r_vec < S, other=-1)
    rmask = (r_vec < S) & (e_vec == e)
    s_idx = tl.load(order_ptr + r_vec, mask=rmask, other=0)
    tok_idx = s_idx // topk

    pid_n = tl.program_id(1)
    rn = pid_n * BN + tl.arange(0, BN)
    r2n = pid_n * (2 * BN) + tl.arange(0, 2 * BN)
    nmask = rn < I
    nmask2 = r2n < (2 * I)
    half_k = K // 2
    ng_k = K // 16
    acc = tl.zeros((16, 2 * BN), dtype=tl.float32)
    w_base = w_ptr + e * stride_we
    s_base = sc_ptr + e * stride_se

    for k0 in range(0, K, BK):
        rkx = k0 + tl.arange(0, BK)
        xt = tl.load(x_ptr + tok_idx[:, None] * K + rkx[None, :], mask=rmask[:, None] & (rkx[None, :] < K), other=0.0).to(tl.bfloat16)
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_k
        rg = k0 // 16 + tl.arange(0, BK // 16)
        gmask = rg < ng_k

        w = tl.load(w_base + r2n[:, None] * half_k + rkb[None, :], mask=nmask2[:, None] & bmask[None, :], other=0, eviction_policy="evict_first")
        s = tl.load(s_base + r2n[:, None] * ng_k + rg[None, :], mask=nmask2[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first")
        acc = tl.dot_scaled(xt, None, "bf16", tl.trans(w), s, "e2m1", acc=acc)

    acc_g, acc_u = tl.split(tl.reshape(acc, (16, BN, 2)))
    g = acc_g * s2_g
    u = acc_u * s2_u
    out = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
    tl.store(act_ptr + s_idx[:, None] * I + rn[None, :], out, mask=rmask[:, None] & nmask[None, :])


@triton.autotune(
    configs=[
        triton.Config({"BN": bn, "BK": bk}, num_warps=4, num_stages=st)
        for bn in (16, 32, 64)
        for bk in (64, 128, 256)
        for st in (2, 3)
    ],
    key=["K", "I"])
@triton.jit
def _moe_nvfp4_mo_down_grouped(
    act_ptr, w_ptr, sc_ptr, s2_ptr, sorted_exp_ptr, order_ptr, out_ptr,
    S, K, I, stride_we, stride_se,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_s = tl.program_id(0)
    e = tl.load(sorted_exp_ptr + pid_s)
    prev_e = tl.load(sorted_exp_ptr + tl.maximum(0, pid_s - 1))
    if pid_s > 0 and e == prev_e:
        return
    s2 = tl.load(s2_ptr + e).to(tl.float32)

    r_vec = pid_s + tl.arange(0, 16)
    e_vec = tl.load(sorted_exp_ptr + r_vec, mask=r_vec < S, other=-1)
    rmask = (r_vec < S) & (e_vec == e)
    s_idx = tl.load(order_ptr + r_vec, mask=rmask, other=0)

    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < K
    half_i = I // 2
    ng_i = I // 16
    acc = tl.zeros((16, BN), dtype=tl.float32)
    w_base = w_ptr + e * stride_we
    s_base = sc_ptr + e * stride_se

    for k0 in range(0, I, BK):
        rkx = k0 + tl.arange(0, BK)
        at = tl.load(act_ptr + s_idx[:, None] * I + rkx[None, :], mask=rmask[:, None] & (rkx[None, :] < I), other=0.0).to(tl.bfloat16)
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_i
        rg = k0 // 16 + tl.arange(0, BK // 16)
        gmask = rg < ng_i
        w = tl.load(w_base + rn[:, None] * half_i + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0, eviction_policy="evict_first")
        s = tl.load(s_base + rn[:, None] * ng_i + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first")
        acc = tl.dot_scaled(at, None, "bf16", tl.trans(w), s, "e2m1", acc=acc)

    tl.store(out_ptr + s_idx[:, None] * K + rn[None, :], (acc * s2).to(tl.bfloat16), mask=rmask[:, None] & nmask[None, :])


@triton.autotune(
    configs=[
        triton.Config({"BN": bn, "BK": bk}, num_warps=4, num_stages=st)
        for bn in (16, 32)
        for bk in (64, 128)
        for st in (2,)
    ],
    key=["I", "K"])
@triton.jit
def _moe_nvfp4_mo_gate_up_tiled(
    x_ptr, w_ptr, sc_ptr, s2_ptr, starts_ptr, ends_ptr, order_ptr, act_ptr,
    topk, I, K, stride_we, stride_se, MAX_TILES: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid // MAX_TILES
    tile_t = pid % MAX_TILES
    t0 = tl.load(starts_ptr + e) + tile_t * 64
    end_e = tl.load(ends_ptr + e)
    if t0 >= end_e:
        return
    s2_g = tl.load(s2_ptr + e * 2).to(tl.float32)
    s2_u = tl.load(s2_ptr + e * 2 + 1).to(tl.float32)

    r_vec = t0 + tl.arange(0, 64)
    rmask = r_vec < end_e
    s_idx = tl.load(order_ptr + r_vec, mask=rmask, other=0)
    tok_idx = s_idx // topk

    pid_n = tl.program_id(1)
    rn = pid_n * BN + tl.arange(0, BN)
    r2n = pid_n * (2 * BN) + tl.arange(0, 2 * BN)
    nmask = rn < I
    nmask2 = r2n < (2 * I)
    half_k = K // 2
    ng_k = K // 16
    acc = tl.zeros((64, 2 * BN), dtype=tl.float32)
    w_base = w_ptr + e * stride_we
    s_base = sc_ptr + e * stride_se

    for k0 in range(0, K, BK):
        rkx = k0 + tl.arange(0, BK)
        xt = tl.load(x_ptr + tok_idx[:, None] * K + rkx[None, :], mask=rmask[:, None] & (rkx[None, :] < K), other=0.0).to(tl.bfloat16)
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_k
        rg = k0 // 16 + tl.arange(0, BK // 16)
        gmask = rg < ng_k

        w = tl.load(w_base + r2n[:, None] * half_k + rkb[None, :], mask=nmask2[:, None] & bmask[None, :], other=0, eviction_policy="evict_first")
        s = tl.load(s_base + r2n[:, None] * ng_k + rg[None, :], mask=nmask2[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first")
        acc = tl.dot_scaled(xt, None, "bf16", tl.trans(w), s, "e2m1", acc=acc)

    acc_g, acc_u = tl.split(tl.reshape(acc, (64, BN, 2)))
    g = acc_g * s2_g
    u = acc_u * s2_u
    out = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
    tl.store(act_ptr + s_idx[:, None] * I + rn[None, :], out, mask=rmask[:, None] & nmask[None, :])


@triton.autotune(
    configs=[
        triton.Config({"BN": bn, "BK": bk}, num_warps=4, num_stages=st)
        for bn in (16, 32, 64)
        for bk in (64, 128)
        for st in (2,)
    ],
    key=["K", "I"])
@triton.jit
def _moe_nvfp4_mo_down_tiled(
    act_ptr, w_ptr, sc_ptr, s2_ptr, starts_ptr, ends_ptr, order_ptr, out_ptr,
    K, I, stride_we, stride_se, MAX_TILES: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid // MAX_TILES
    tile_t = pid % MAX_TILES
    t0 = tl.load(starts_ptr + e) + tile_t * 64
    end_e = tl.load(ends_ptr + e)
    if t0 >= end_e:
        return
    s2 = tl.load(s2_ptr + e).to(tl.float32)

    r_vec = t0 + tl.arange(0, 64)
    rmask = r_vec < end_e
    s_idx = tl.load(order_ptr + r_vec, mask=rmask, other=0)

    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < K
    half_i = I // 2
    ng_i = I // 16
    acc = tl.zeros((64, BN), dtype=tl.float32)
    w_base = w_ptr + e * stride_we
    s_base = sc_ptr + e * stride_se

    for k0 in range(0, I, BK):
        rkx = k0 + tl.arange(0, BK)
        at = tl.load(act_ptr + s_idx[:, None] * I + rkx[None, :], mask=rmask[:, None] & (rkx[None, :] < I), other=0.0).to(tl.bfloat16)
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_i
        rg = k0 // 16 + tl.arange(0, BK // 16)
        gmask = rg < ng_i
        w = tl.load(w_base + rn[:, None] * half_i + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0, eviction_policy="evict_first")
        s = tl.load(s_base + rn[:, None] * ng_i + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first")
        acc = tl.dot_scaled(at, None, "bf16", tl.trans(w), s, "e2m1", acc=acc)

    tl.store(out_ptr + s_idx[:, None] * K + rn[None, :], (acc * s2).to(tl.bfloat16), mask=rmask[:, None] & nmask[None, :])


def _dequant_nvfp4_mo_expert(w_u8: torch.Tensor, sc_f8: torch.Tensor, scale2: torch.Tensor) -> torch.Tensor:
    """Dequantize a single ModelOpt NVFP4 expert weight tensor with float32 per-tensor scale2."""
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], device=w_u8.device, dtype=torch.float32)
    rows, half_c = w_u8.shape
    vals = torch.empty((rows, half_c * 2), device=w_u8.device, dtype=torch.float32)
    vals[:, 0::2] = lut[(w_u8 & 15).long()]
    vals[:, 1::2] = lut[(w_u8 >> 4).long()]
    vals = vals.view(rows, -1, 16) * sc_f8.float()[..., None]
    return (vals.view(rows, half_c * 2) * scale2.float()).to(torch.bfloat16)


def moe_nvfp4_modelopt(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_w: torch.Tensor,
    w13_s: torch.Tensor,
    w13_s2: torch.Tensor,
    w2_w: torch.Tensor,
    w2_s: torch.Tensor,
    w2_s2: torch.Tensor,
) -> torch.Tensor:
    """ModelOpt NVFP4 MoE (interleaved gate/up rows, block-16 E4M3FN scales + per-tensor float32 s2, uncapped SwiGLU)."""
    M, K = x.shape
    topk = topk_ids.shape[1]
    E, two_I, _ = w13_w.shape
    I = two_I // 2
    x = x.contiguous()
    ids_flat = topk_ids.reshape(-1)
    act = torch.empty((M * topk, I), device=x.device, dtype=torch.bfloat16)
    slot_out = torch.empty((M * topk, K), device=x.device, dtype=torch.bfloat16)
    if M == 1:
        _moe_nvfp4_mo_gate_up_m1[lambda meta: (topk, triton.cdiv(I, meta["BN"]))](
            x, w13_w, w13_s, w13_s2, ids_flat, act,
            I, K, w13_w.stride(0), w13_s.stride(0),
        )
        _moe_nvfp4_mo_down_m1[lambda meta: (topk, triton.cdiv(K, meta["BN"]))](
            act, w2_w, w2_s, w2_s2, ids_flat, slot_out,
            K, I, w2_w.stride(0), w2_s.stride(0),
        )
    elif M <= 16:
        S = M * topk
        sorted_exp, order = torch.sort(ids_flat)
        _moe_nvfp4_mo_gate_up_grouped[lambda meta: (S, triton.cdiv(I, meta["BN"]))](
            x, w13_w, w13_s, w13_s2, sorted_exp, order, act,
            S, topk, I, K, w13_w.stride(0), w13_s.stride(0),
        )
        _moe_nvfp4_mo_down_grouped[lambda meta: (S, triton.cdiv(K, meta["BN"]))](
            act, w2_w, w2_s, w2_s2, sorted_exp, order, slot_out,
            S, K, I, w2_w.stride(0), w2_s.stride(0),
        )
    else:
        order = torch.argsort(ids_flat)
        counts = torch.zeros(E, device=x.device, dtype=torch.int64)
        counts.scatter_add_(0, ids_flat.long(), torch.ones_like(ids_flat, dtype=torch.int64))
        ends = counts.cumsum(0)
        starts = ends - counts
        max_tiles = triton.cdiv(M, 64)
        _moe_nvfp4_mo_gate_up_tiled[lambda meta: (E * max_tiles, triton.cdiv(I, meta["BN"]))](
            x, w13_w, w13_s, w13_s2, starts, ends, order, act,
            topk, I, K, w13_w.stride(0), w13_s.stride(0), MAX_TILES=max_tiles,
        )
        _moe_nvfp4_mo_down_tiled[lambda meta: (E * max_tiles, triton.cdiv(K, meta["BN"]))](
            act, w2_w, w2_s, w2_s2, starts, ends, order, slot_out,
            K, I, w2_w.stride(0), w2_s.stride(0), MAX_TILES=max_tiles,
        )
    return _moe_weighted_reduce(slot_out, topk_weights, M, topk, K, x.dtype)


# ==================================================================================================
# 3. MXFP8 MoE (Inkling 2 Mini layers 20..23: float8_e4m3fn + block-32 UE8M0 scales)
# ==================================================================================================

@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (8, 16, 32) for bk in (128, 256, 512) for w in (2, 4)],
    key=["I", "K"])
@triton.jit
def _moe_mxfp8_gate_up_m1(
    x_ptr, w_ptr, sc_ptr, ids_ptr, act_ptr,
    I, K, stride_we, stride_se,
    GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    slot = tl.program_id(0)
    e = tl.load(ids_ptr + slot)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < I
    ng_k = K // 32
    acc_g = tl.zeros((BN,), dtype=tl.float32)
    acc_u = tl.zeros((BN,), dtype=tl.float32)
    w_base = w_ptr + e * stride_we
    s_base = sc_ptr + e * stride_se
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < K
        rg = k0 // 32 + tl.arange(0, BK // 32)
        gmask = rg < ng_k
        xv = tl.load(x_ptr + rk, mask=kmask, other=0.0).to(tl.float32)

        row_g = 2 * rn
        wg = tl.load(w_base + row_g[:, None] * K + rk[None, :], mask=nmask[:, None] & kmask[None, :], other=0.0, eviction_policy="evict_first").to(tl.float32)
        sg = _ue8m0_to_f32(tl.load(s_base + row_g[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=127, eviction_policy="evict_first"))
        acc_g += tl.sum(tl.sum(tl.reshape(wg * xv[None, :], (BN, BK // 32, 32)), axis=2) * sg, axis=1)

        row_u = 2 * rn + 1
        wu = tl.load(w_base + row_u[:, None] * K + rk[None, :], mask=nmask[:, None] & kmask[None, :], other=0.0, eviction_policy="evict_first").to(tl.float32)
        su = _ue8m0_to_f32(tl.load(s_base + row_u[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=127, eviction_policy="evict_first"))
        acc_u += tl.sum(tl.sum(tl.reshape(wu * xv[None, :], (BN, BK // 32, 32)), axis=2) * su, axis=1)

    out = _softcapped_swiglu(acc_g, acc_u, GATE_CAP, UP_CAP).to(tl.bfloat16)
    tl.store(act_ptr + slot * I + rn, out, mask=nmask)


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (8, 16, 32) for bk in (128, 256, 512) for w in (2, 4)],
    key=["K", "I"])
@triton.jit
def _moe_mxfp8_down_m1(
    act_ptr, w_ptr, sc_ptr, ids_ptr, out_ptr,
    K, I, stride_we, stride_se,
    BN: tl.constexpr, BK: tl.constexpr,
):
    slot = tl.program_id(0)
    e = tl.load(ids_ptr + slot)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < K
    ng_i = I // 32
    acc = tl.zeros((BN,), dtype=tl.float32)
    w_base = w_ptr + e * stride_we
    s_base = sc_ptr + e * stride_se
    a_base = act_ptr + slot * I
    for k0 in range(0, I, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < I
        rg = k0 // 32 + tl.arange(0, BK // 32)
        gmask = rg < ng_i
        av = tl.load(a_base + rk, mask=kmask, other=0.0).to(tl.float32)
        w = tl.load(w_base + rn[:, None] * I + rk[None, :], mask=nmask[:, None] & kmask[None, :], other=0.0, eviction_policy="evict_first").to(tl.float32)
        s = _ue8m0_to_f32(tl.load(s_base + rn[:, None] * ng_i + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=127, eviction_policy="evict_first"))
        acc += tl.sum(tl.sum(tl.reshape(w * av[None, :], (BN, BK // 32, 32)), axis=2) * s, axis=1)
    tl.store(out_ptr + slot * K + rn, acc.to(tl.bfloat16), mask=nmask)


@triton.autotune(
    configs=[
        triton.Config({"BN": bn, "BK": bk}, num_warps=4, num_stages=st)
        for bn in (16, 32, 64)
        for bk in (64, 128, 256)
        for st in (2, 3)
    ],
    key=["I", "K"])
@triton.jit
def _moe_mxfp8_gate_up_grouped(
    x_ptr, w_ptr, sc_ptr, sorted_exp_ptr, order_ptr, act_ptr,
    S, topk, I, K, stride_we, stride_se,
    GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_s = tl.program_id(0)
    e = tl.load(sorted_exp_ptr + pid_s)
    prev_e = tl.load(sorted_exp_ptr + tl.maximum(0, pid_s - 1))
    if pid_s > 0 and e == prev_e:
        return
    r_vec = pid_s + tl.arange(0, 16)
    e_vec = tl.load(sorted_exp_ptr + r_vec, mask=r_vec < S, other=-1)
    rmask = (r_vec < S) & (e_vec == e)
    s_idx = tl.load(order_ptr + r_vec, mask=rmask, other=0)
    tok_idx = s_idx // topk

    pid_n = tl.program_id(1)
    rn = pid_n * BN + tl.arange(0, BN)
    r2n = pid_n * (2 * BN) + tl.arange(0, 2 * BN)
    nmask = rn < I
    nmask2 = r2n < (2 * I)
    ng_k = K // 32
    acc = tl.zeros((16, 2 * BN), dtype=tl.float32)
    w_base = w_ptr + e * stride_we
    s_base = sc_ptr + e * stride_se

    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < K
        rg = k0 // 32 + tl.arange(0, BK // 32)
        gmask = rg < ng_k
        xt = tl.load(x_ptr + tok_idx[:, None] * K + rk[None, :], mask=rmask[:, None] & kmask[None, :], other=0.0).to(tl.bfloat16)

        w = tl.load(w_base + r2n[:, None] * K + rk[None, :], mask=nmask2[:, None] & kmask[None, :], other=0.0, eviction_policy="evict_first")
        s = tl.load(s_base + r2n[:, None] * ng_k + rg[None, :], mask=nmask2[:, None] & gmask[None, :], other=127, eviction_policy="evict_first")
        acc = tl.dot_scaled(xt, None, "bf16", tl.trans(w), s, "e4m3", acc=acc)

    acc_g, acc_u = tl.split(tl.reshape(acc, (16, BN, 2)))
    out = _softcapped_swiglu(acc_g, acc_u, GATE_CAP, UP_CAP).to(tl.bfloat16)
    tl.store(act_ptr + s_idx[:, None] * I + rn[None, :], out, mask=rmask[:, None] & nmask[None, :])


@triton.autotune(
    configs=[
        triton.Config({"BN": bn, "BK": bk}, num_warps=4, num_stages=st)
        for bn in (16, 32, 64)
        for bk in (64, 128, 256)
        for st in (2, 3)
    ],
    key=["K", "I"])
@triton.jit
def _moe_mxfp8_down_grouped(
    act_ptr, w_ptr, sc_ptr, sorted_exp_ptr, order_ptr, out_ptr,
    S, K, I, stride_we, stride_se,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_s = tl.program_id(0)
    e = tl.load(sorted_exp_ptr + pid_s)
    prev_e = tl.load(sorted_exp_ptr + tl.maximum(0, pid_s - 1))
    if pid_s > 0 and e == prev_e:
        return
    r_vec = pid_s + tl.arange(0, 16)
    e_vec = tl.load(sorted_exp_ptr + r_vec, mask=r_vec < S, other=-1)
    rmask = (r_vec < S) & (e_vec == e)
    s_idx = tl.load(order_ptr + r_vec, mask=rmask, other=0)

    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < K
    ng_i = I // 32
    acc = tl.zeros((16, BN), dtype=tl.float32)
    w_base = w_ptr + e * stride_we
    s_base = sc_ptr + e * stride_se

    for k0 in range(0, I, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < I
        rg = k0 // 32 + tl.arange(0, BK // 32)
        gmask = rg < ng_i
        at = tl.load(act_ptr + s_idx[:, None] * I + rk[None, :], mask=rmask[:, None] & kmask[None, :], other=0.0).to(tl.bfloat16)
        w = tl.load(w_base + rn[:, None] * I + rk[None, :], mask=nmask[:, None] & kmask[None, :], other=0.0, eviction_policy="evict_first")
        s = tl.load(s_base + rn[:, None] * ng_i + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=127, eviction_policy="evict_first")
        acc = tl.dot_scaled(at, None, "bf16", tl.trans(w), s, "e4m3", acc=acc)

    tl.store(out_ptr + s_idx[:, None] * K + rn[None, :], acc.to(tl.bfloat16), mask=rmask[:, None] & nmask[None, :])


@triton.autotune(
    configs=[
        triton.Config({"BN": bn, "BK": bk}, num_warps=4, num_stages=st)
        for bn in (16, 32)
        for bk in (64, 128)
        for st in (2,)
    ],
    key=["I", "K"])
@triton.jit
def _moe_mxfp8_gate_up_tiled(
    x_ptr, w_ptr, sc_ptr, starts_ptr, ends_ptr, order_ptr, act_ptr,
    topk, I, K, stride_we, stride_se, MAX_TILES: tl.constexpr,
    GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid // MAX_TILES
    tile_t = pid % MAX_TILES
    t0 = tl.load(starts_ptr + e) + tile_t * 64
    end_e = tl.load(ends_ptr + e)
    if t0 >= end_e:
        return
    r_vec = t0 + tl.arange(0, 64)
    rmask = r_vec < end_e
    s_idx = tl.load(order_ptr + r_vec, mask=rmask, other=0)
    tok_idx = s_idx // topk

    pid_n = tl.program_id(1)
    rn = pid_n * BN + tl.arange(0, BN)
    r2n = pid_n * (2 * BN) + tl.arange(0, 2 * BN)
    nmask = rn < I
    nmask2 = r2n < (2 * I)
    ng_k = K // 32
    acc = tl.zeros((64, 2 * BN), dtype=tl.float32)
    w_base = w_ptr + e * stride_we
    s_base = sc_ptr + e * stride_se

    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < K
        rg = k0 // 32 + tl.arange(0, BK // 32)
        gmask = rg < ng_k
        xt = tl.load(x_ptr + tok_idx[:, None] * K + rk[None, :], mask=rmask[:, None] & kmask[None, :], other=0.0).to(tl.bfloat16)

        w = tl.load(w_base + r2n[:, None] * K + rk[None, :], mask=nmask2[:, None] & kmask[None, :], other=0.0, eviction_policy="evict_first")
        s = tl.load(s_base + r2n[:, None] * ng_k + rg[None, :], mask=nmask2[:, None] & gmask[None, :], other=127, eviction_policy="evict_first")
        acc = tl.dot_scaled(xt, None, "bf16", tl.trans(w), s, "e4m3", acc=acc)

    acc_g, acc_u = tl.split(tl.reshape(acc, (64, BN, 2)))
    out = _softcapped_swiglu(acc_g, acc_u, GATE_CAP, UP_CAP).to(tl.bfloat16)
    tl.store(act_ptr + s_idx[:, None] * I + rn[None, :], out, mask=rmask[:, None] & nmask[None, :])


@triton.autotune(
    configs=[
        triton.Config({"BN": bn, "BK": bk}, num_warps=4, num_stages=st)
        for bn in (16, 32, 64)
        for bk in (64, 128)
        for st in (2,)
    ],
    key=["K", "I"])
@triton.jit
def _moe_mxfp8_down_tiled(
    act_ptr, w_ptr, sc_ptr, starts_ptr, ends_ptr, order_ptr, out_ptr,
    K, I, stride_we, stride_se, MAX_TILES: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid // MAX_TILES
    tile_t = pid % MAX_TILES
    t0 = tl.load(starts_ptr + e) + tile_t * 64
    end_e = tl.load(ends_ptr + e)
    if t0 >= end_e:
        return
    r_vec = t0 + tl.arange(0, 64)
    rmask = r_vec < end_e
    s_idx = tl.load(order_ptr + r_vec, mask=rmask, other=0)

    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < K
    ng_i = I // 32
    acc = tl.zeros((64, BN), dtype=tl.float32)
    w_base = w_ptr + e * stride_we
    s_base = sc_ptr + e * stride_se

    for k0 in range(0, I, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < I
        rg = k0 // 32 + tl.arange(0, BK // 32)
        gmask = rg < ng_i
        at = tl.load(act_ptr + s_idx[:, None] * I + rk[None, :], mask=rmask[:, None] & kmask[None, :], other=0.0).to(tl.bfloat16)
        w = tl.load(w_base + rn[:, None] * I + rk[None, :], mask=nmask[:, None] & kmask[None, :], other=0.0, eviction_policy="evict_first")
        s = tl.load(s_base + rn[:, None] * ng_i + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=127, eviction_policy="evict_first")
        acc = tl.dot_scaled(at, None, "bf16", tl.trans(w), s, "e4m3", acc=acc)

    tl.store(out_ptr + s_idx[:, None] * K + rn[None, :], acc.to(tl.bfloat16), mask=rmask[:, None] & nmask[None, :])


def _dequant_mxfp8_expert(w_f8: torch.Tensor, sc_u8: torch.Tensor) -> torch.Tensor:
    rows, cols = w_f8.shape
    sc = torch.ldexp(torch.ones_like(sc_u8, dtype=torch.float32), sc_u8.to(torch.int32) - 127)
    return (w_f8.float().view(rows, cols // 32, 32) * sc[..., None]).view(rows, cols).to(torch.bfloat16)


def moe_mxfp8(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_w: torch.Tensor,
    w13_s: torch.Tensor,
    w2_w: torch.Tensor,
    w2_s: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Inkling 2 Mini MXFP8 MoE (layers 20..23: interleaved gate/up, block-32 UE8M0 scales)."""
    M, K = x.shape
    topk = topk_ids.shape[1]
    E, two_I, _ = w13_w.shape
    I = two_I // 2
    x = x.contiguous()
    ids_flat = topk_ids.reshape(-1)
    act = torch.empty((M * topk, I), device=x.device, dtype=torch.bfloat16)
    slot_out = torch.empty((M * topk, K), device=x.device, dtype=torch.bfloat16)
    if M == 1:
        _moe_mxfp8_gate_up_m1[lambda meta: (topk, triton.cdiv(I, meta["BN"]))](
            x, w13_w, w13_s, ids_flat, act, I, K, w13_w.stride(0), w13_s.stride(0), GATE_CAP=gate_cap, UP_CAP=up_cap,
        )
        _moe_mxfp8_down_m1[lambda meta: (topk, triton.cdiv(K, meta["BN"]))](
            act, w2_w, w2_s, ids_flat, slot_out, K, I, w2_w.stride(0), w2_s.stride(0),
        )
    elif M <= 16:
        S = M * topk
        sorted_exp, order = torch.sort(ids_flat)
        _moe_mxfp8_gate_up_grouped[lambda meta: (S, triton.cdiv(I, meta["BN"]))](
            x, w13_w, w13_s, sorted_exp, order, act, S, topk, I, K, w13_w.stride(0), w13_s.stride(0), GATE_CAP=gate_cap, UP_CAP=up_cap,
        )
        _moe_mxfp8_down_grouped[lambda meta: (S, triton.cdiv(K, meta["BN"]))](
            act, w2_w, w2_s, sorted_exp, order, slot_out, S, K, I, w2_w.stride(0), w2_s.stride(0),
        )
    else:
        order = torch.argsort(ids_flat)
        counts = torch.zeros(E, device=x.device, dtype=torch.int64)
        counts.scatter_add_(0, ids_flat.long(), torch.ones_like(ids_flat, dtype=torch.int64))
        ends = counts.cumsum(0)
        starts = ends - counts
        max_tiles = triton.cdiv(M, 64)
        _moe_mxfp8_gate_up_tiled[lambda meta: (E * max_tiles, triton.cdiv(I, meta["BN"]))](
            x, w13_w, w13_s, starts, ends, order, act, topk, I, K, w13_w.stride(0), w13_s.stride(0),
            MAX_TILES=max_tiles, GATE_CAP=gate_cap, UP_CAP=up_cap,
        )
        _moe_mxfp8_down_tiled[lambda meta: (E * max_tiles, triton.cdiv(K, meta["BN"]))](
            act, w2_w, w2_s, starts, ends, order, slot_out, K, I, w2_w.stride(0), w2_s.stride(0),
            MAX_TILES=max_tiles,
        )
    return _moe_weighted_reduce(slot_out, topk_weights, M, topk, K, x.dtype)


# ==================================================================================================
# 4. Symmetric INT4 MoE (Qwen3.5/3.8 MoE: split [gate; up], SiLU(gate) * up, group_size 128 or 32)
# ==================================================================================================

@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (16, 32) for bk in (256, 512) for w in (4,)],
    key=["I", "K", "GS"])
@triton.jit
def _moe_int4_gate_up_m1(
    x_ptr, wq_ptr, ws_ptr, ids_ptr, act_ptr,
    I, K, stride_we, stride_se, GS: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    slot = tl.program_id(0)
    e = tl.load(ids_ptr + slot)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < I
    half_k = K // 2
    ng_k = K // GS
    acc_g = tl.zeros((BN,), dtype=tl.float32)
    acc_u = tl.zeros((BN,), dtype=tl.float32)
    w_base = wq_ptr + e * stride_we
    s_base = ws_ptr + e * stride_se
    for k0 in range(0, K, BK):
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_k
        rg = k0 // GS + tl.arange(0, BK // GS)
        gmask = rg < ng_k
        rk_even = k0 + tl.arange(0, BK // 2) * 2
        x0 = tl.load(x_ptr + rk_even, mask=rk_even < K, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + rk_even + 1, mask=(rk_even + 1) < K, other=0.0).to(tl.float32)

        wg = tl.load(w_base + rn[:, None] * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0).to(tl.int32)
        sg = tl.load(s_base + rn[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0).to(tl.float32)
        dot_g = ((wg & 15) - 8).to(tl.float32) * x0[None, :] + ((wg >> 4) - 8).to(tl.float32) * x1[None, :]
        acc_g += tl.sum(tl.sum(tl.reshape(dot_g, (BN, BK // GS, GS // 2)), axis=2) * sg, axis=1)

        wu = tl.load(w_base + (rn[:, None] + I) * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0).to(tl.int32)
        su = tl.load(s_base + (rn[:, None] + I) * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0).to(tl.float32)
        dot_u = ((wu & 15) - 8).to(tl.float32) * x0[None, :] + ((wu >> 4) - 8).to(tl.float32) * x1[None, :]
        acc_u += tl.sum(tl.sum(tl.reshape(dot_u, (BN, BK // GS, GS // 2)), axis=2) * su, axis=1)

    out = (acc_g * tl.sigmoid(acc_g) * acc_u).to(tl.bfloat16)
    tl.store(act_ptr + slot * I + rn, out, mask=nmask)


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (16, 32) for bk in (256, 512) for w in (4,)],
    key=["K", "I", "GS"])
@triton.jit
def _moe_int4_down_m1(
    act_ptr, wq_ptr, ws_ptr, ids_ptr, out_ptr,
    K, I, stride_we, stride_se, GS: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    slot = tl.program_id(0)
    e = tl.load(ids_ptr + slot)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < K
    half_i = I // 2
    ng_i = I // GS
    acc = tl.zeros((BN,), dtype=tl.float32)
    w_base = wq_ptr + e * stride_we
    s_base = ws_ptr + e * stride_se
    a_base = act_ptr + slot * I
    for k0 in range(0, I, BK):
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_i
        rg = k0 // GS + tl.arange(0, BK // GS)
        gmask = rg < ng_i
        rk_even = k0 + tl.arange(0, BK // 2) * 2
        a0 = tl.load(a_base + rk_even, mask=rk_even < I, other=0.0).to(tl.float32)
        a1 = tl.load(a_base + rk_even + 1, mask=(rk_even + 1) < I, other=0.0).to(tl.float32)
        w = tl.load(w_base + rn[:, None] * half_i + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0, eviction_policy="evict_first").to(tl.int32)
        s = tl.load(s_base + rn[:, None] * ng_i + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first").to(tl.float32)
        dot = ((w & 15) - 8).to(tl.float32) * a0[None, :] + ((w >> 4) - 8).to(tl.float32) * a1[None, :]
        acc += tl.sum(tl.sum(tl.reshape(dot, (BN, BK // GS, GS // 2)), axis=2) * s, axis=1)
    tl.store(out_ptr + slot * K + rn, acc.to(tl.bfloat16), mask=nmask)


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (16, 32) for bk in (128, 256) for w in (4,)],
    key=["I", "K", "GS"])
@triton.jit
def _moe_int4_gate_up_grouped(
    x_ptr, wq_ptr, ws_ptr, sorted_exp_ptr, order_ptr, act_ptr,
    S, topk, I, K, stride_we, stride_se, GS: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_s = tl.program_id(0)
    e = tl.load(sorted_exp_ptr + pid_s)
    prev_e = tl.load(sorted_exp_ptr + tl.maximum(0, pid_s - 1))
    if pid_s > 0 and e == prev_e:
        return
    r_vec = pid_s + tl.arange(0, 16)
    e_vec = tl.load(sorted_exp_ptr + r_vec, mask=r_vec < S, other=-1)
    rmask = (r_vec < S) & (e_vec == e)
    s_idx = tl.load(order_ptr + r_vec, mask=rmask, other=0)
    tok_idx = s_idx // topk

    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < I
    half_k = K // 2
    ng_k = K // GS
    acc_g = tl.zeros((16, BN), dtype=tl.float32)
    acc_u = tl.zeros((16, BN), dtype=tl.float32)
    w_base = wq_ptr + e * stride_we
    s_base = ws_ptr + e * stride_se

    for k0 in range(0, K, BK):
        rkx = k0 + tl.arange(0, BK)
        xt = tl.load(x_ptr + tok_idx[:, None] * K + rkx[None, :], mask=rmask[:, None] & (rkx[None, :] < K), other=0.0).to(tl.bfloat16)
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_k
        rg = k0 // GS + tl.arange(0, BK // GS)
        gmask = rg < ng_k

        wg = tl.reshape(tl.load(w_base + rn[:, None] * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0).to(tl.int32), (BN, BK // GS, GS // 2))
        sg = tl.load(s_base + rn[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0).to(tl.float32)[:, :, None]
        wdg = tl.reshape(tl.join((((wg & 15) - 8).to(tl.float32) * sg).to(tl.bfloat16), (((wg >> 4) - 8).to(tl.float32) * sg).to(tl.bfloat16)), (BN, BK))
        acc_g = tl.dot(xt, tl.trans(wdg), acc_g)

        wu = tl.reshape(tl.load(w_base + (rn[:, None] + I) * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0).to(tl.int32), (BN, BK // GS, GS // 2))
        su = tl.load(s_base + (rn[:, None] + I) * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0).to(tl.float32)[:, :, None]
        wdu = tl.reshape(tl.join((((wu & 15) - 8).to(tl.float32) * su).to(tl.bfloat16), (((wu >> 4) - 8).to(tl.float32) * su).to(tl.bfloat16)), (BN, BK))
        acc_u = tl.dot(xt, tl.trans(wdu), acc_u)

    out = (acc_g * tl.sigmoid(acc_g) * acc_u).to(tl.bfloat16)
    tl.store(act_ptr + s_idx[:, None] * I + rn[None, :], out, mask=rmask[:, None] & nmask[None, :])


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (16, 32) for bk in (128, 256) for w in (4,)],
    key=["K", "I", "GS"])
@triton.jit
def _moe_int4_down_grouped(
    act_ptr, wq_ptr, ws_ptr, sorted_exp_ptr, order_ptr, out_ptr,
    S, K, I, stride_we, stride_se, GS: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_s = tl.program_id(0)
    e = tl.load(sorted_exp_ptr + pid_s)
    prev_e = tl.load(sorted_exp_ptr + tl.maximum(0, pid_s - 1))
    if pid_s > 0 and e == prev_e:
        return
    r_vec = pid_s + tl.arange(0, 16)
    e_vec = tl.load(sorted_exp_ptr + r_vec, mask=r_vec < S, other=-1)
    rmask = (r_vec < S) & (e_vec == e)
    s_idx = tl.load(order_ptr + r_vec, mask=rmask, other=0)

    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < K
    half_i = I // 2
    ng_i = I // GS
    acc = tl.zeros((16, BN), dtype=tl.float32)
    w_base = wq_ptr + e * stride_we
    s_base = ws_ptr + e * stride_se

    for k0 in range(0, I, BK):
        rkx = k0 + tl.arange(0, BK)
        at = tl.load(act_ptr + s_idx[:, None] * I + rkx[None, :], mask=rmask[:, None] & (rkx[None, :] < I), other=0.0).to(tl.bfloat16)
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_i
        rg = k0 // GS + tl.arange(0, BK // GS)
        gmask = rg < ng_i
        w = tl.reshape(tl.load(w_base + rn[:, None] * half_i + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0).to(tl.int32), (BN, BK // GS, GS // 2))
        s = tl.load(s_base + rn[:, None] * ng_i + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0).to(tl.float32)[:, :, None]
        wd = tl.reshape(tl.join((((w & 15) - 8).to(tl.float32) * s).to(tl.bfloat16), (((w >> 4) - 8).to(tl.float32) * s).to(tl.bfloat16)), (BN, BK))
        acc = tl.dot(at, tl.trans(wd), acc)

    tl.store(out_ptr + s_idx[:, None] * K + rn[None, :], acc.to(tl.bfloat16), mask=rmask[:, None] & nmask[None, :])


def moe_int4(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_q: torch.Tensor,
    w13_s: torch.Tensor,
    w2_q: torch.Tensor,
    w2_s: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Symmetric INT4 MoE forward (even/odd nibble packing along cols, codes 0..15 -> (q - 8) * scale)."""
    M, K = x.shape
    topk = topk_ids.shape[1]
    E, two_I, _ = w13_q.shape
    I = two_I // 2
    if M > 16:
        out = torch.zeros((M, K), device=x.device, dtype=torch.float32)
        mask = F.one_hot(topk_ids.long(), num_classes=E).permute(2, 1, 0)
        hits = mask.sum(dim=(-1, -2)).nonzero(as_tuple=False).flatten().tolist()
        for e in hits:
            sp, ti = torch.where(mask[e])
            def _deq(wq, ws):
                r, hc = wq.shape
                w = torch.empty((r, hc * 2), device=wq.device, dtype=torch.float32)
                w[:, 0::2] = (wq & 15).float() - 8.0
                w[:, 1::2] = (wq >> 4).float() - 8.0
                return (w.view(r, (hc * 2) // group_size, group_size) * ws.float()[..., None]).view(r, hc * 2).to(x.dtype)
            g, u = F.linear(x[ti], _deq(w13_q[e], w13_s[e])).chunk(2, dim=-1)
            y = F.linear((F.silu(g.float()) * u.float()).to(x.dtype), _deq(w2_q[e], w2_s[e])).float()
            out.index_add_(0, ti, y * topk_weights[ti, sp, None].float())
        return out.to(x.dtype)
    x = x.contiguous()
    ids_flat = topk_ids.reshape(-1)
    act = torch.empty((M * topk, I), device=x.device, dtype=torch.bfloat16)
    slot_out = torch.empty((M * topk, K), device=x.device, dtype=torch.bfloat16)
    if M == 1:
        _moe_int4_gate_up_m1[lambda meta: (topk, triton.cdiv(I, meta["BN"]))](
            x, w13_q, w13_s, ids_flat, act, I, K, w13_q.stride(0), w13_s.stride(0), GS=group_size,
        )
        _moe_int4_down_m1[lambda meta: (topk, triton.cdiv(K, meta["BN"]))](
            act, w2_q, w2_s, ids_flat, slot_out, K, I, w2_q.stride(0), w2_s.stride(0), GS=group_size,
        )
    else:
        S = M * topk
        sorted_exp, order = torch.sort(ids_flat)
        _moe_int4_gate_up_grouped[lambda meta: (S, triton.cdiv(I, meta["BN"]))](
            x, w13_q, w13_s, sorted_exp, order, act, S, topk, I, K, w13_q.stride(0), w13_s.stride(0), GS=group_size,
        )
        _moe_int4_down_grouped[lambda meta: (S, triton.cdiv(K, meta["BN"]))](
            act, w2_q, w2_s, sorted_exp, order, slot_out, S, K, I, w2_q.stride(0), w2_s.stride(0), GS=group_size,
        )
    return _moe_weighted_reduce(slot_out, topk_weights, M, topk, K, x.dtype)
