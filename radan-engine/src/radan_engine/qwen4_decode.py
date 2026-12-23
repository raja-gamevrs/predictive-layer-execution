"""Qwen4-35B-A3B hybrid MoE decoder (RadixArk NVFP4 + CPU FP8 PLE + QSA Sparse Attention + Gated DeltaNet + Hyper-Connections + MTP).

Architecture (40 layers = 10 x [3 x GatedDeltaNet + 1 x QwenSparseAttention], 4-stream Hyper-Connections,
layer 1 PLE n-gram hash table on CPU RAM, 256-expert top-8 uncapped SwiGLU MoE + shared expert):
  - Zero-centered RMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + w) in FP32
  - Grouped zero-centered RMSNorm (hc_count=4, group_size=2048) on hyper-connection residuals
  - Gated DeltaNet uses activation="sigmoid" on output gate (norm_w is 1-centered)
  - QSA: 4-token compressed indexer (budget=2048 -> top-512 groups + tail) with bit-exact Triton sparse attend
  - Built-in 1-layer MTP head quantized on load to NVFP4 (`moe_nvfp4_modelopt`) for <= 30 GiB VRAMGuard fit
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open

from typing import Callable

from radan_engine.decode import SpecPlan
from radan_engine.gguf_loader import (
    GGML_Q4_K,
    GGML_Q5_K,
    GGML_Q6_K,
    GGML_Q8_0,
    GGML_IQ4_NL,
    GGUFFile,
    dequant_iq4_nl_rows,
    dequant_q4_k_rows,
    dequant_q5_k_rows,
    dequant_q6_k_rows,
    dequant_raw_gpu,
)
from radan_engine.kernels import fp8_row_quantize, w4_nvfp4, w8_fp8, w8_fp8_row, w8a16
from radan_engine.kv import KVStore, _attn_merge
from radan_engine.moe import moe_nvfp4_modelopt
from radan_engine.vram import LoadCancelledError, VRAMGuard, estimate_kv_bytes, release_gpu_objects, vram_stats

LOG2E = 1.4426950408889634


def _qlinear(x: torch.Tensor, w):
    """Linear projection supporting BF16 tensors or quantized weight tuples ('fp8_row' / 'q8' / 'nvfp4')."""
    if isinstance(w, tuple):
        tag = w[0]
        if tag == "fp8_row":
            return w8_fp8_row(x, w[1], w[2])
        if tag == "q8":
            x2 = x.contiguous().view(-1, x.shape[-1])
            y = w8a16(x2, w[1], w[2])
            return y.view(*x.shape[:-1], w[1].shape[0])
        if tag == "nvfp4":
            return w4_nvfp4(x, w[1], w[2], w[3])
    return F.linear(x, w)


def _pack_dense(w: torch.Tensor, mode: str = "bf16"):
    """Optionally pack a 2D BF16 weight on GPU as per-row FP8 ('fp8_row') or keep BF16."""
    if mode == "fp8_row" and w.ndim == 2 and (w.shape[-1] % 32 == 0):
        w_f8, rs = fp8_row_quantize(w)
        return ("fp8_row", w_f8, rs)
    return w.contiguous()


def _unperm_v_heads(x: torch.Tensor, r: int, lk: int, dim: int) -> torch.Tensor:
    """Undo llama.cpp qwen4exp interleaved v-head layout (r, lk, ...) -> HF (lk, r, ...)."""
    sh = list(x.shape)
    lv = r * lk
    if sh[dim] == lv:
        ns = sh[:dim] + [r, lk] + sh[dim + 1:]
        return x.reshape(*ns).transpose(dim, dim + 1).reshape(*sh).contiguous()
    assert sh[dim] % lv == 0, f"dim={dim} size={sh[dim]} not divisible by lv={lv}"
    hd = sh[dim] // lv
    ns = sh[:dim] + [r, lk, hd] + sh[dim + 1:]
    return x.reshape(*ns).transpose(dim, dim + 1).reshape(*sh).contiguous()


class _GGUFRowTable:
    """Subscriptable zero-copy mmap row lookup table for CPU-resident GGUF embeddings / PLE."""

    def __init__(self, gguf: GGUFFile, name: str, row_fn, dtype: torch.dtype = torch.bfloat16):
        self.gguf = gguf
        self.name = name
        self.row_fn = row_fn
        self.dtype = dtype
        self.shape = gguf.tensors[name].shape

    def __getitem__(self, idx) -> torch.Tensor:
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.shape[0])
            ids = torch.arange(start, stop, step, dtype=torch.long)
            return self.row_fn(self.gguf, self.name, ids, dtype=self.dtype)
        if isinstance(idx, int):
            ids = torch.tensor([idx], dtype=torch.long)
            return self.row_fn(self.gguf, self.name, ids, dtype=self.dtype)[0]
        return self.row_fn(self.gguf, self.name, idx, dtype=self.dtype)


# ==================================================================================================
# 1. Norms, Hyper-Connections, & Qwen4 Sigmoid-Gated DeltaNet Helpers
# ==================================================================================================

@triton.jit
def _hc_grouped_zc_norm_kernel(X, W, Y, eps, HC: tl.constexpr, D: tl.constexpr, BD: tl.constexpr):
    pid = tl.program_id(0)
    t = pid // HC
    g = pid % HC
    cols = tl.arange(0, BD)
    mask = cols < D
    off = t * (HC * D) + g * D + cols
    x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + g * D + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    out = x * r * (1.0 + w)
    tl.store(Y + off, out.to(tl.bfloat16), mask=mask)


@triton.jit
def _hc_mix_reduce4_kernel(UP, HN, OUT, T, D, BD: tl.constexpr):
    t = tl.program_id(0)
    c0 = tl.program_id(1) * BD + tl.arange(0, BD)
    mask = c0 < D
    base = t * (4 * D) + c0
    acc = tl.zeros([BD], dtype=tl.float32)
    for g in tl.static_range(4):
        u = tl.load(UP + base + g * D, mask=mask, other=0.0).to(tl.float32)
        h = tl.load(HN + base + g * D, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sigmoid(u) * h
    tl.store(OUT + t * D + c0, (acc * 0.25).to(tl.bfloat16), mask=mask)


@triton.jit
def _hc_combine4_kernel(HYPER, BOUT, INJ, OUT, T, D, BD: tl.constexpr):
    t = tl.program_id(0)
    c0 = tl.program_id(1) * BD + tl.arange(0, BD)
    mask = c0 < D
    b = tl.load(BOUT + t * D + c0, mask=mask, other=0.0).to(tl.float32)
    base = t * (4 * D) + c0
    for g in tl.static_range(4):
        inj_g = tl.load(INJ + t * 4 + g).to(tl.float32)
        hg = tl.load(HYPER + base + g * D, mask=mask, other=0.0).to(tl.float32)
        tl.store(OUT + base + g * D, (hg + b * inj_g).to(tl.bfloat16), mask=mask)


def _zc_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())).type_as(x)


def _zc_norm_grouped(x: torch.Tensor, w: torch.Tensor, groups: int, gdim: int, eps: float) -> torch.Tensor:
    if x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2 and groups <= 8 and gdim <= 4096:
        T = x.shape[0]
        xc = x.contiguous()
        out = torch.empty_like(xc)
        bd = triton.next_power_of_2(gdim)
        _hc_grouped_zc_norm_kernel[(T * groups,)](xc, w, out, eps, HC=groups, D=gdim, BD=bd, num_warps=4)
        return out
    xf = x.float().view(*x.shape[:-1], groups, gdim)
    wf = w.float().view(groups, gdim)
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + wf)
    return out.flatten(-2).type_as(x)


def _hc_mix(
    hyper: torch.Tensor,
    hc_norm_w: torch.Tensor,
    w_down_inj: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    d: int,
    lr: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention/MLP hyper-connection mix: fused Triton norm + fused down+inject proj + fused Triton reduce."""
    h_norm = _zc_norm_grouped(hyper, hc_norm_w, hc, d, eps)
    di = _qlinear(h_norm, w_down_inj)
    m_down = F.silu(di[:, :lr].float() * (1.0 / hc)).to(hyper.dtype)
    inj = 2.0 * torch.sigmoid(di[:, lr:].float() * (1.0 / hc))
    up_logits = _qlinear(m_down, w_up)
    if hc == 4 and hyper.is_cuda and hyper.dtype == torch.bfloat16:
        T = hyper.shape[0]
        mixed = torch.empty((T, d), device=hyper.device, dtype=hyper.dtype)
        _hc_mix_reduce4_kernel[(T, triton.cdiv(d, 256))](up_logits, h_norm, mixed, T, d, BD=256, num_warps=4)
        return mixed, inj
    w_mix = torch.sigmoid(up_logits.float()).view(-1, hc, d)
    mixed = (w_mix * h_norm.float().view(-1, hc, d)).mean(dim=-2).to(hyper.dtype)
    return mixed, inj


def _hc_mix_only(
    hyper: torch.Tensor,
    hc_norm_w: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    d: int,
    eps: float,
) -> torch.Tensor:
    """Final/MTP hyper_connection_mixer (use_combine=False)."""
    h_norm = _zc_norm_grouped(hyper, hc_norm_w, hc, d, eps)
    m_down = F.silu(_qlinear(h_norm, w_down).float() * (1.0 / hc)).to(hyper.dtype)
    up_logits = _qlinear(m_down, w_up)
    if hc == 4 and hyper.is_cuda and hyper.dtype == torch.bfloat16:
        T = hyper.shape[0]
        mixed = torch.empty((T, d), device=hyper.device, dtype=hyper.dtype)
        _hc_mix_reduce4_kernel[(T, triton.cdiv(d, 256))](up_logits, h_norm, mixed, T, d, BD=256, num_warps=4)
        return mixed
    w_mix = torch.sigmoid(up_logits.float()).view(-1, hc, d)
    return (w_mix * h_norm.float().view(-1, hc, d)).mean(dim=-2).to(hyper.dtype)


def _hc_combine(hyper: torch.Tensor, block_out: torch.Tensor, inj: torch.Tensor, hc: int, d: int) -> torch.Tensor:
    if hc == 4 and hyper.is_cuda and hyper.dtype == torch.bfloat16:
        T = hyper.shape[0]
        out = torch.empty_like(hyper)
        _hc_combine4_kernel[(T, triton.cdiv(d, 256))](hyper, block_out, inj, out, T, d, BD=256, num_warps=4)
        return out
    return (hyper.float() + (block_out.float().unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)).to(hyper.dtype)


def _qwen4_delta_step(
    conv_state: torch.Tensor,
    mixed: torch.Tensor,
    conv_w: torch.Tensor,
    S: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    z: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    lk: int,
    dk: int,
    lv: int,
    dv: int,
):
    """One-token Qwen4 Gated DeltaNet step (1-centered norm_w + sigmoid(z) gate)."""
    full = torch.cat([conv_state[0], mixed.t()], -1).to(conv_w.dtype)
    cw = conv_w.float()
    cs = full[:, 0].float() * cw[:, 0]
    for i in range(1, conv_w.shape[-1]):
        cs = cs + full[:, i].float() * cw[:, i]
    conv = F.silu(cs).to(mixed.dtype)
    q, k, v = conv.split([lk * dk, lk * dk, lv * dv])
    r = lv // lk
    qa = q.view(lk, dk).repeat_interleave(r, 0).float()
    ka = k.view(lk, dk).repeat_interleave(r, 0).float()
    qa = qa * torch.rsqrt((qa * qa).sum(-1, keepdim=True) + 1e-6) / (dk ** 0.5)
    ka = ka * torch.rsqrt((ka * ka).sum(-1, keepdim=True) + 1e-6)
    beta = b.sigmoid()[0].float()
    g = (-A_log.float().exp() * F.softplus(a.float() + dt_bias))[0]
    S1 = S * g.exp()[:, None, None]
    delta = (v.view(lv, dv).float() - (S1 * ka[..., None]).sum(-2)) * beta[:, None]
    S2 = S1 + ka[..., None] * delta[:, None, :]
    o = (S2 * qa[..., None]).sum(-2).to(mixed.dtype)
    of = o.float()
    on = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps)).to(mixed.dtype)
    on = (norm_w * on).float() * torch.sigmoid(z.view(lv, dv).float())
    return full[None, :, 1:], S2, on.to(mixed.dtype).reshape(1, lv * dv)


def _qwen4_delta_verify(
    conv_state: torch.Tensor,
    mixed: torch.Tensor,
    conv_w: torch.Tensor,
    S: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    z: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    lk: int,
    dk: int,
    lv: int,
    dv: int,
):
    """Multi-row verify pass of Qwen4 Gated DeltaNet with intermediate state snapshots."""
    T, K = mixed.shape[0], conv_w.shape[-1]
    full = torch.cat([conv_state[0], mixed.t()], -1).to(conv_w.dtype)
    cw = conv_w.float()
    conv = full[:, 0:T].float() * cw[:, 0:1]
    for i in range(1, K):
        conv = conv + full[:, i:i + T].float() * cw[:, i:i + 1]
    conv = F.silu(conv).to(mixed.dtype).t()
    q, k, v = conv.split([lk * dk, lk * dk, lv * dv], -1)
    r = lv // lk
    qa = q.reshape(T, lk, dk).repeat_interleave(r, 1).float()
    ka = k.reshape(T, lk, dk).repeat_interleave(r, 1).float()
    qa = qa * torch.rsqrt((qa * qa).sum(-1, keepdim=True) + 1e-6) / (dk ** 0.5)
    ka = ka * torch.rsqrt((ka * ka).sum(-1, keepdim=True) + 1e-6)
    beta = b.sigmoid().float()
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)
    vf = v.reshape(T, lv, dv).float()
    hist, outs = [], []
    for t in range(T):
        S = S * g[t].exp()[:, None, None]
        delta = (vf[t] - (S * ka[t][..., None]).sum(-2)) * beta[t][:, None]
        S = S + ka[t][..., None] * delta[:, None, :]
        hist.append(S)
        outs.append((S * qa[t][..., None]).sum(-2))
    o = torch.stack(outs).to(mixed.dtype)
    of = o.reshape(-1, dv).float()
    on = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps)).to(mixed.dtype)
    on = (norm_w * on).float() * torch.sigmoid(z.reshape(-1, dv).float())
    return full[None], torch.stack(hist), on.to(mixed.dtype).reshape(T, lv * dv)


@triton.jit
def _q4_conv_silu_kernel(
    cs_ptr, mix_ptr, cw_ptr, full_out_ptr, conv_out_ptr,
    CDIM, stride_m, stride_fc, K: tl.constexpr, T: tl.constexpr, WRITE_CS_INPLACE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    rc = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = rc < CDIM
    c0 = tl.load(cs_ptr + rc * (K - 1) + 0, mask=mask, other=0.0).to(tl.float32)
    c1 = tl.load(cs_ptr + rc * (K - 1) + 1, mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(cs_ptr + rc * (K - 1) + 2, mask=mask, other=0.0).to(tl.float32)
    w0 = tl.load(cw_ptr + rc * K + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(cw_ptr + rc * K + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(cw_ptr + rc * K + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(cw_ptr + rc * K + 3, mask=mask, other=0.0).to(tl.float32)

    if WRITE_CS_INPLACE:
        x0 = tl.load(mix_ptr + rc, mask=mask, other=0.0).to(tl.bfloat16)
        xf = x0.to(tl.float32)
        acc = c0 * w0 + c1 * w1 + c2 * w2 + xf * w3
        sig = tl.sigmoid(acc)
        tl.store(conv_out_ptr + rc, (acc * sig).to(tl.bfloat16), mask=mask)
        tl.store(cs_ptr + rc * (K - 1) + 0, c1.to(tl.bfloat16), mask=mask)
        tl.store(cs_ptr + rc * (K - 1) + 1, c2.to(tl.bfloat16), mask=mask)
        tl.store(cs_ptr + rc * (K - 1) + 2, x0, mask=mask)
    else:
        tl.store(full_out_ptr + rc * stride_fc + 0, c0.to(tl.bfloat16), mask=mask)
        tl.store(full_out_ptr + rc * stride_fc + 1, c1.to(tl.bfloat16), mask=mask)
        tl.store(full_out_ptr + rc * stride_fc + 2, c2.to(tl.bfloat16), mask=mask)
        a, b, c = c0, c1, c2
        for t in tl.static_range(T):
            xt = tl.load(mix_ptr + t * stride_m + rc, mask=mask, other=0.0).to(tl.bfloat16)
            tl.store(full_out_ptr + rc * stride_fc + (K - 1 + t), xt, mask=mask)
            xf = xt.to(tl.float32)
            acc = a * w0 + b * w1 + c * w2 + xf * w3
            sig = tl.sigmoid(acc)
            tl.store(conv_out_ptr + t * CDIM + rc, (acc * sig).to(tl.bfloat16), mask=mask)
            a, b, c = b, c, xf


@triton.jit
def _q4_delta_rec_tile_kernel(
    conv_ptr, S_in_ptr, hist_ptr, out_ptr, b_ptr, a_ptr, Alog_ptr, dt_ptr,
    stride_ba, T: tl.constexpr, LK: tl.constexpr, DK: tl.constexpr, LV: tl.constexpr, DV: tl.constexpr,
    BV: tl.constexpr, WRITE_HIST: tl.constexpr, INPLACE_S: tl.constexpr,
):
    h = tl.program_id(0)
    vt = tl.program_id(1)
    kh = h // (LV // LK)
    rk = tl.arange(0, DK)
    rv = vt * BV + tl.arange(0, BV)
    cdim = 2 * LK * DK + LV * DV
    s_base = h * DK * DV + rk[:, None] * DV + rv[None, :]
    S = tl.load(S_in_ptr + s_base).to(tl.float32)

    alog = tl.load(Alog_ptr + h).to(tl.float32)
    dt_b = tl.load(dt_ptr + h).to(tl.float32)
    exp_alog = tl.exp(alog)
    inv_sqrt_dk: tl.constexpr = 1.0 / (DK ** 0.5)

    for t in tl.static_range(T):
        c_row = conv_ptr + t * cdim
        q_raw = tl.load(c_row + kh * DK + rk).to(tl.float32)
        k_raw = tl.load(c_row + LK * DK + kh * DK + rk).to(tl.float32)
        v_raw = tl.load(c_row + 2 * LK * DK + h * DV + rv).to(tl.float32)
        qa = q_raw * tl.rsqrt(tl.sum(q_raw * q_raw) + 1e-6) * inv_sqrt_dk
        ka = k_raw * tl.rsqrt(tl.sum(k_raw * k_raw) + 1e-6)

        bt = tl.sigmoid(tl.load(b_ptr + t * stride_ba + h).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        at_val = tl.load(a_ptr + t * stride_ba + h).to(tl.float32) + dt_b
        sp = tl.where(at_val > 20.0, at_val, tl.log(1.0 + tl.exp(at_val)))
        gt = -exp_alog * sp

        S = S * tl.exp(gt)
        pred_v = tl.sum(S * ka[:, None], axis=0)
        delta = (v_raw - pred_v) * bt
        S = S + ka[:, None] * delta[None, :]
        o_v = tl.sum(S * qa[:, None], axis=0)
        tl.store(out_ptr + t * LV * DV + h * DV + rv, o_v.to(tl.bfloat16))
        if WRITE_HIST:
            tl.store(hist_ptr + t * LV * DK * DV + s_base, S)
    if INPLACE_S:
        tl.store(S_in_ptr + s_base, S)


@triton.jit
def _q4_norm_sigmoid_kernel(
    o_ptr, nw_ptr, z_ptr, out_ptr, stride_z,
    T: tl.constexpr, LV: tl.constexpr, DV: tl.constexpr, eps: tl.constexpr,
):
    tid = tl.program_id(0)
    t = tid // LV
    h = tid % LV
    rv = tl.arange(0, DV)
    off = tid * DV + rv
    ov = tl.load(o_ptr + off).to(tl.bfloat16).to(tl.float32)
    on_bf = (ov * tl.rsqrt(tl.sum(ov * ov) / DV + eps)).to(tl.bfloat16)
    nw = tl.load(nw_ptr + rv).to(tl.bfloat16)
    zv = tl.load(z_ptr + t * stride_z + h * DV + rv).to(tl.float32)
    res = (nw * on_bf).to(tl.float32) * tl.sigmoid(zv)
    tl.store(out_ptr + off, res.to(tl.bfloat16))


_DELTA_UPPER_MASKS: dict[tuple[torch.device, int], torch.Tensor] = {}


@triton.jit
def _q4_delta_prefill_scan_kernel(
    kc_ptr, nv_ptr, qd_ptr, kd_ptr, intra_ptr, cd_ptr, s_in_ptr, s_out_ptr, out_ptr,
    NC, HAS_INIT: tl.constexpr, C: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr,
):
    """Inter-chunk recurrent scan keeping S[DK, BV] pinned in registers across all NC chunks."""
    h = tl.program_id(0)
    vt = tl.program_id(1)
    rk = tl.arange(0, DK)
    rc = tl.arange(0, C)
    rc2 = tl.arange(0, C)
    rv = vt * BV + tl.arange(0, BV)

    s_off = h * DK * DV + rk[:, None] * DV + rv[None, :]
    if HAS_INIT:
        S = tl.load(s_in_ptr + s_off).to(tl.float32)
    else:
        S = tl.zeros((DK, BV), dtype=tl.float32)

    s_bf = tl.zeros((DK, BV), dtype=tl.bfloat16)
    for c in range(NC):
        hc = h * NC + c
        s_bf = S.to(tl.bfloat16)
        kc = tl.load(kc_ptr + hc * C * DK + rc[:, None] * DK + rk[None, :]).to(tl.bfloat16)
        nv = tl.load(nv_ptr + hc * C * DV + rc[:, None] * DV + rv[None, :])
        v_new = nv - tl.dot(kc, s_bf)

        qd = tl.load(qd_ptr + hc * C * DK + rc[:, None] * DK + rk[None, :]).to(tl.bfloat16)
        inter = tl.dot(qd, s_bf)

        intr = tl.load(intra_ptr + hc * C * C + rc[:, None] * C + rc2[None, :]).to(tl.bfloat16)
        out_c = inter + tl.dot(intr, v_new.to(tl.bfloat16))
        tl.store(out_ptr + hc * C * DV + rc[:, None] * DV + rv[None, :], out_c.to(tl.bfloat16))

        kd = tl.load(kd_ptr + hc * C * DK + rc[:, None] * DK + rk[None, :]).to(tl.bfloat16)
        cdec = tl.load(cd_ptr + hc)
        S = S * cdec + tl.dot(tl.trans(kd), v_new.to(tl.bfloat16))

    tl.store(s_out_ptr + s_off, S)


def _q4_chunk_delta_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU chunked Gated DeltaNet matching transformers torch_chunk_gated_delta_rule."""
    T, lk, dk = q.shape
    lv, dv = v.shape[1], v.shape[2]
    dev = q.device
    C = chunk_size
    r = lv // lk

    qf = q.transpose(0, 1).float()
    kf = k.transpose(0, 1).float()
    qf = qf * torch.rsqrt((qf * qf).sum(-1, keepdim=True) + 1e-6) * (dk ** -0.5)
    kf = kf * torch.rsqrt((kf * kf).sum(-1, keepdim=True) + 1e-6)
    if r != 1:
        qf = qf.repeat_interleave(r, dim=0)
        kf = kf.repeat_interleave(r, dim=0)
    vf = v.transpose(0, 1).float()
    bf = beta.t().float()
    gf = g.t().float()

    pad = (-T) % C
    if pad:
        qf = F.pad(qf, (0, 0, 0, pad))
        kf = F.pad(kf, (0, 0, 0, pad))
        vf = F.pad(vf, (0, 0, 0, pad))
        bf = F.pad(bf, (0, pad))
        gf = F.pad(gf, (0, pad))
    Tp = T + pad
    NC = Tp // C
    qf = qf.reshape(lv, NC, C, dk)
    kf = kf.reshape(lv, NC, C, dk)
    vf = vf.reshape(lv, NC, C, dv)
    bf = bf.reshape(lv, NC, C, 1)
    gf = gf.reshape(lv, NC, C)

    mask = _DELTA_UPPER_MASKS.get((dev, C))
    if mask is None:
        mask = torch.ones((C, C), dtype=torch.bool, device=dev).triu(1)
        _DELTA_UPPER_MASKS[(dev, C)] = mask

    cum = gf.cumsum(dim=-1)
    pdec = (cum[..., None] - cum[..., None, :]).masked_fill(mask, float("-inf")).exp()
    kb = kf * bf
    vb = vf * bf
    kt = kf.transpose(-1, -2)
    ut = (kb @ kt) * pdec
    intra = (qf @ kt) * pdec
    exp_cum = cum.exp()[..., None]
    rhs = torch.cat([vb, kb * exp_cum], dim=-1)
    sol = torch.linalg.solve_triangular(ut, rhs, upper=False, unitriangular=True)
    nv = sol[..., :dv].contiguous()
    kc = sol[..., dv:].contiguous()
    qd = (qf * exp_cum).contiguous()
    kd = (kf * (cum[..., -1:] - cum).exp()[..., None]).contiguous()
    cdec = cum[..., -1].exp().contiguous()

    out = torch.empty((lv, NC, C, dv), device=dev, dtype=torch.bfloat16)
    s_out = torch.empty((1, lv, dk, dv), device=dev, dtype=torch.float32)
    s_in = initial_state if initial_state is not None else s_out
    _q4_delta_prefill_scan_kernel[(lv, dv // 32)](
        kc, nv, qd, kd, intra.contiguous(), cdec, s_in, s_out, out,
        NC, HAS_INIT=(initial_state is not None), C=C, DK=dk, DV=dv, BV=32, num_warps=4, num_stages=1,
    )
    out = out.reshape(lv, Tp, dv)[:, :T, :].transpose(0, 1).contiguous()
    return out, s_out


_FUSED: dict = {}


def _fused(name: str):
    if name not in _FUSED:
        import torch._dynamo

        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        _FUSED[name] = torch.compile(globals()[name], dynamic=False, options={"triton.cudagraphs": False})
    return _FUSED[name]


# ==================================================================================================
# 2. Triton QSA Sparse Attention Kernel (Constant-Time O(1) Attend over Selected Indices)
# ==================================================================================================

@triton.jit
def _qsa_sparse_split(
    Q, K, V, KS, VS, SEL, NS_SEL, O, MX, LS,
    g, S, SPLIT_S, scale_l2,
    sq_kv, sq_t, sk_kv, sk_n, ss_kv, ss_n,
    so_kv, so_t, so_s, so_r, sm_kv, sm_t, sm_s,
    D: tl.constexpr, HALF: tl.constexpr, ROWS: tl.constexpr, BN: tl.constexpr,
    MODE: tl.constexpr, GS: tl.constexpr,
):
    """Sparse-index split-K attention for QSA: one CTA per (kv_head, row_t, split_s)."""
    kv = tl.program_id(0)
    t = tl.program_id(1)
    sp = tl.program_id(2)
    s0 = sp * SPLIT_S
    if s0 >= S:
        return

    rk = tl.arange(0, D)
    rm = tl.arange(0, ROWS)
    rmask = rm < g

    # Load Q[kv, t, :g, :D] padded to (ROWS, D)
    q = tl.load(Q + kv * sq_kv + t * sq_t + rm[:, None] * D + rk[None, :], mask=rmask[:, None], other=0.0).to(tl.bfloat16)

    m_i = tl.full([ROWS], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([ROWS], dtype=tl.float32)
    acc = tl.zeros([ROWS, D], dtype=tl.float32)

    if MODE != 0:
        rg = tl.arange(0, D // GS)
        rk2 = tl.arange(0, HALF)

    k_base = K + kv * sk_kv
    v_base = V + kv * sk_kv
    ks_base = KS + kv * ss_kv
    vs_base = VS + kv * ss_kv
    sel_base = SEL + t * NS_SEL

    s_end = tl.minimum(S, s0 + SPLIT_S)
    for nb in range(s0, s_end, BN):
        off = nb + tl.arange(0, BN)
        inb = off < s_end
        idx = tl.load(sel_base + off, mask=inb, other=-1)
        vmask = inb & (idx >= 0)
        safe = tl.where(vmask, idx, 0)

        if MODE == 0:
            k = tl.load(k_base + safe[:, None] * sk_n + rk[None, :], mask=vmask[:, None], other=0.0)
            v = tl.load(v_base + safe[:, None] * sk_n + rk[None, :], mask=vmask[:, None], other=0.0)
        elif MODE == 1:
            kc = tl.load(k_base + safe[:, None] * sk_n + rk[None, :], mask=vmask[:, None], other=0).to(tl.float32)
            vc = tl.load(v_base + safe[:, None] * sk_n + rk[None, :], mask=vmask[:, None], other=0).to(tl.float32)
            ks = tl.load(ks_base + safe[:, None] * ss_n + rg[None, :], mask=vmask[:, None], other=0.0).to(tl.float32)
            vs = tl.load(vs_base + safe[:, None] * ss_n + rg[None, :], mask=vmask[:, None], other=0.0).to(tl.float32)
            k = (tl.reshape(kc, (BN, D // GS, GS)) * ks[:, :, None]).reshape(BN, D).to(tl.bfloat16)
            v = (tl.reshape(vc, (BN, D // GS, GS)) * vs[:, :, None]).reshape(BN, D).to(tl.bfloat16)
        else:
            kp = tl.load(k_base + safe[:, None] * sk_n + rk2[None, :], mask=vmask[:, None], other=0).to(tl.int32)
            vp = tl.load(v_base + safe[:, None] * sk_n + rk2[None, :], mask=vmask[:, None], other=0).to(tl.int32)
            ks = tl.load(ks_base + safe[:, None] * ss_n + rg[None, :], mask=vmask[:, None], other=0.0).to(tl.float32)
            vs = tl.load(vs_base + safe[:, None] * ss_n + rg[None, :], mask=vmask[:, None], other=0.0).to(tl.float32)
            kl = (kp & 15) - 8
            kh = (kp >> 4) - 8
            k = (tl.reshape(tl.join(kl, kh).permute(0, 2, 1), (BN, D // GS, GS)).to(tl.float32) * ks[:, :, None]).reshape(BN, D).to(tl.bfloat16)
            vl = (vp & 15) - 8
            vh = (vp >> 4) - 8
            v = (tl.reshape(tl.join(vl, vh).permute(0, 2, 1), (BN, D // GS, GS)).to(tl.float32) * vs[:, :, None]).reshape(BN, D).to(tl.bfloat16)

        qk = tl.dot(q, tl.trans(k)) * scale_l2
        qk = tl.where(vmask[None, :], qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        m_safe = tl.where(m_ij == float("-inf"), 0.0, m_ij)
        p = tl.where(vmask[None, :], tl.exp2(qk - m_safe[:, None]), 0.0)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.exp2(m_i - m_safe))
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_ij

    tl.store(O + kv * so_kv + t * so_t + sp * so_s + rm[:, None] * so_r + rk[None, :], acc, mask=rmask[:, None])
    tl.store(MX + kv * sm_kv + t * sm_t + sp * sm_s + rm, m_i, mask=rmask)
    tl.store(LS + kv * sm_kv + t * sm_t + sp * sm_s + rm, l_i, mask=rmask)


def select_qsa_indices(
    q_idx: torch.Tensor,
    k_comp_layer: torch.Tensor,
    pos_idx: torch.Tensor,
    budget: int,
    cr: int,
) -> torch.Tensor:
    """Vectorized top-K group selection for QSA across T query rows -> (T, budget + cr - 1) int32 (-1 padded)."""
    T = q_idx.shape[0]
    dev = q_idx.device
    end_pos = int(pos_idx[-1]) + 1
    max_cg = end_pos // cr
    n_g_budget = budget // cr
    ar_cr = torch.arange(cr, device=dev, dtype=torch.int32)
    ar_tail = torch.arange(cr - 1, device=dev, dtype=torch.int32)
    cg_t = ((pos_idx + 1) // cr).to(torch.int32)

    if max_cg <= n_g_budget:
        # All complete groups fit inside budget (fallback path for chunks crossing budget boundary)
        sel_cols = budget + (cr - 1)
        g_ar = torch.arange(n_g_budget, device=dev, dtype=torch.int32)
        exp_ids = (g_ar[None, :, None] * cr + ar_cr[None, None, :]).reshape(1, budget).expand(T, -1)
        valid_e = exp_ids < (cg_t[:, None] * cr)
        exp_ids = torch.where(valid_e, exp_ids, -1)
    else:
        k_act = k_comp_layer[:max_cg].float()  # (max_cg, D_idx)
        g_ar = torch.arange(max_cg, device=dev, dtype=torch.int32)[None, :]
        if T > 64 and max_cg > 4096:
            t_blk = 32
            top_vals_list = []
            top_g_list = []
            for t0 in range(0, T, t_blk):
                t1 = min(T, t0 + t_blk)
                sc_b = F.relu(torch.einsum("thd,gd->tgh", q_idx[t0:t1].float(), k_act)).sum(dim=-1)
                sc_b = sc_b.masked_fill(g_ar >= cg_t[t0:t1, None], float("-inf"))
                tv_b, tg_b = torch.topk(sc_b, n_g_budget, dim=-1)
                top_vals_list.append(tv_b)
                top_g_list.append(tg_b)
            top_vals = torch.cat(top_vals_list, dim=0)
            top_g = torch.cat(top_g_list, dim=0)
        else:
            sc = F.relu(torch.einsum("thd,gd->tgh", q_idx.float(), k_act)).sum(dim=-1)  # (T, max_cg)
            sc = sc.masked_fill(g_ar >= cg_t[:, None], float("-inf"))
            top_vals, top_g = torch.topk(sc, n_g_budget, dim=-1)
        valid_g = torch.isfinite(top_vals).unsqueeze(-1).expand(-1, -1, cr).reshape(T, budget)
        exp_ids = (top_g.to(torch.int32)[:, :, None] * cr + ar_cr[None, None, :]).reshape(T, budget)
        exp_ids = torch.where(valid_g, exp_ids, -1)

    tail_pos = cg_t[:, None] * cr + ar_tail[None, :]
    tail_ids = torch.where(tail_pos < (pos_idx[:, None].to(torch.int32) + 1), tail_pos, -1)
    return torch.cat([exp_ids, tail_ids], dim=-1)


def select_qsa_indices_verify_static(
    q_idx: torch.Tensor,
    k_comp_slice: torch.Tensor,
    kr_new: torch.Tensor | None,
    pos_idx: torch.Tensor,
    g_base: torch.Tensor,
    budget: int,
    cr: int,
    T: int,
) -> torch.Tensor:
    """CUDA-graph-safe verify top-K matching eager select_qsa_indices bit-for-bit.

    Scores existing compressed groups (`< g_base` in `k_comp_slice`) plus any complete groups formed
    within the verify window (`kr_new`, starting at `g_base`), plus each row's exact `< cr` tail tokens.
    """
    dev = q_idx.device
    max_cg = k_comp_slice.shape[0]
    n_g_budget = budget // cr
    ar_cr = torch.arange(cr, device=dev, dtype=torch.int32)
    ar_tail = torch.arange(cr - 1, device=dev, dtype=torch.int32)
    cg_t = ((pos_idx + 1) // cr).to(torch.int32)
    g_base_i32 = g_base.to(torch.int32)

    sc_old = F.relu(torch.einsum("thd,gd->tgh", q_idx.float(), k_comp_slice.float())).sum(dim=-1)
    g_ar = torch.arange(max_cg, device=dev, dtype=torch.int32)[None, :]
    sc_old = sc_old.masked_fill((g_ar >= g_base_i32[None]) | (g_ar >= cg_t[:, None]), float("-inf"))

    if kr_new is not None and kr_new.shape[0] > 0:
        n_new = kr_new.shape[0]
        sc_new = F.relu(torch.einsum("thd,gd->tgh", q_idx.float(), kr_new.float())).sum(dim=-1)
        new_g_ids = g_base_i32[None] + torch.arange(n_new, device=dev, dtype=torch.int32)[None, :]
        sc_new = sc_new.masked_fill(new_g_ids >= cg_t[:, None], float("-inf"))
        sc_all = torch.cat([sc_old, sc_new], dim=-1)
        g_ids_all = torch.cat([g_ar.expand(T, -1), new_g_ids.expand(T, -1)], dim=-1)
        top_vals, top_pos = torch.topk(sc_all, n_g_budget, dim=-1)
        top_g = g_ids_all.gather(1, top_pos)
    else:
        top_vals, top_g = torch.topk(sc_old, n_g_budget, dim=-1)
        top_g = top_g.to(torch.int32)

    valid_g = torch.isfinite(top_vals).unsqueeze(-1).expand(-1, -1, cr).reshape(T, budget)
    exp_ids = (top_g[:, :, None] * cr + ar_cr[None, None, :]).reshape(T, budget)
    exp_ids = torch.where(valid_g, exp_ids, -1)
    tail_pos = cg_t[:, None] * cr + ar_tail[None, :]
    tail_ids = torch.where(tail_pos < (pos_idx[:, None].to(torch.int32) + 1), tail_pos, -1)
    return torch.cat([exp_ids, tail_ids], dim=-1)


def select_qsa_indices_static(
    q_idx: torch.Tensor,
    k_comp_slice: torch.Tensor,
    pos_idx: torch.Tensor,
    budget: int,
    cr: int,
) -> torch.Tensor:
    """CUDA-graph-safe vectorized top-K selection over static-slice `k_comp_slice` (max_cg_cap, D_idx)."""
    T = q_idx.shape[0]
    dev = q_idx.device
    max_cg = k_comp_slice.shape[0]
    n_g_budget = budget // cr
    ar_cr = torch.arange(cr, device=dev, dtype=torch.int32)
    ar_tail = torch.arange(cr - 1, device=dev, dtype=torch.int32)
    cg_t = ((pos_idx + 1) // cr).to(torch.int32)

    sc = F.relu(torch.einsum("thd,gd->tgh", q_idx.float(), k_comp_slice.float())).sum(dim=-1)
    g_ar = torch.arange(max_cg, device=dev, dtype=torch.int32)[None, :]
    sc = sc.masked_fill(g_ar >= cg_t[:, None], float("-inf"))
    top_vals, top_g = torch.topk(sc, n_g_budget, dim=-1)
    valid_g = torch.isfinite(top_vals).unsqueeze(-1).expand(-1, -1, cr).reshape(T, budget)
    exp_ids = (top_g.to(torch.int32)[:, :, None] * cr + ar_cr[None, None, :]).reshape(T, budget)
    exp_ids = torch.where(valid_g, exp_ids, -1)
    tail_pos = cg_t[:, None] * cr + ar_tail[None, :]
    tail_ids = torch.where(tail_pos < (pos_idx[:, None].to(torch.int32) + 1), tail_pos, -1)
    return torch.cat([exp_ids, tail_ids], dim=-1)


def select_qsa_indices_verify_static(
    q_idx: torch.Tensor,
    k_comp_slice: torch.Tensor,
    kr_new: torch.Tensor | None,
    pos_idx: torch.Tensor,
    g_base: torch.Tensor,
    budget: int,
    cr: int,
    T: int,
) -> torch.Tensor:
    """CUDA-graph-safe verify top-K matching eager select_qsa_indices bit-for-bit.

    Scores existing compressed groups (`< g_base` in `k_comp_slice`) plus any complete groups formed
    within the verify window (`kr_new`, starting at `g_base`), plus each row's exact `< cr` tail tokens.
    """
    dev = q_idx.device
    max_cg = k_comp_slice.shape[0]
    n_g_budget = budget // cr
    ar_cr = torch.arange(cr, device=dev, dtype=torch.int32)
    ar_tail = torch.arange(cr - 1, device=dev, dtype=torch.int32)
    cg_t = ((pos_idx + 1) // cr).to(torch.int32)
    g_base_i32 = g_base.to(torch.int32)

    sc_old = F.relu(torch.einsum("thd,gd->tgh", q_idx.float(), k_comp_slice.float())).sum(dim=-1)
    g_ar = torch.arange(max_cg, device=dev, dtype=torch.int32)[None, :]
    sc_old = sc_old.masked_fill((g_ar >= g_base_i32[None]) | (g_ar >= cg_t[:, None]), float("-inf"))

    if kr_new is not None and kr_new.shape[0] > 0:
        n_new = kr_new.shape[0]
        sc_new = F.relu(torch.einsum("thd,gd->tgh", q_idx.float(), kr_new.float())).sum(dim=-1)
        new_g_ids = g_base_i32[None] + torch.arange(n_new, device=dev, dtype=torch.int32)[None, :]
        sc_new = sc_new.masked_fill(new_g_ids >= cg_t[:, None], float("-inf"))
        sc_all = torch.cat([sc_old, sc_new], dim=-1)
        g_ids_all = torch.cat([g_ar.expand(T, -1), new_g_ids.expand(T, -1)], dim=-1)
        top_vals, top_pos = torch.topk(sc_all, n_g_budget, dim=-1)
        top_g = g_ids_all.gather(1, top_pos)
    else:
        top_vals, top_g = torch.topk(sc_old, n_g_budget, dim=-1)
        top_g = top_g.to(torch.int32)

    valid_g = torch.isfinite(top_vals).unsqueeze(-1).expand(-1, -1, cr).reshape(T, budget)
    exp_ids = (top_g[:, :, None] * cr + ar_cr[None, None, :]).reshape(T, budget)
    exp_ids = torch.where(valid_g, exp_ids, -1)
    tail_pos = cg_t[:, None] * cr + ar_tail[None, :]
    tail_ids = torch.where(tail_pos < (pos_idx[:, None].to(torch.int32) + 1), tail_pos, -1)
    return torch.cat([exp_ids, tail_ids], dim=-1)


def qsa_attend_sparse(
    kv_store: KVStore,
    j: int,
    q: torch.Tensor,
    sel_idx: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Sparse attention over `kv_store[j]` at selected physical indices `sel_idx` (T, S_sel) int32 (-1 padded).

    Each query row t attends independently with exact ROWS=16 MMA tiling -> bit-exact M=1 vs M=2..16!
    """
    H, T, D = q.shape
    g = H // kv_store.kv
    S = sel_idx.shape[1]
    if kv_store.mode == "int4":
        q = (q.float() @ kv_store.R).to(torch.bfloat16)
    qr = q.permute(1, 0, 2).reshape(T, kv_store.kv, g, D).permute(1, 0, 2, 3).contiguous()  # (kv, T, g, D)
    sel_c = sel_idx.contiguous()

    split_s = 256
    ns = -(-S // split_s)
    bs = triton.next_power_of_2(ns)
    rows = triton.next_power_of_2(g)
    rows = max(16, rows)
    key = ("qsa", T, ns, rows)
    if key not in kv_store._bufs:
        kv_store._bufs[key] = (
            torch.empty(kv_store.kv, T, ns, rows, D, device=kv_store.dev, dtype=torch.float32),
            torch.empty(kv_store.kv, T, ns, rows, device=kv_store.dev, dtype=torch.float32),
            torch.empty(kv_store.kv, T, ns, rows, device=kv_store.dev, dtype=torch.float32),
            torch.empty(kv_store.kv, T, rows, D, device=kv_store.dev, dtype=torch.bfloat16),
        )
    O, MX, LS, OUT = kv_store._bufs[key]
    K, V, KS, VS = kv_store.k[j], kv_store.v[j], kv_store.ks[j], kv_store.vs[j]
    _qsa_sparse_split[(kv_store.kv, T, ns)](
        qr, K, V, KS, VS, sel_c, sel_c.stride(0), O, MX, LS,
        g, S, split_s, scale * LOG2E,
        qr.stride(0), qr.stride(1), K.stride(0), K.stride(1), KS.stride(0), KS.stride(1),
        O.stride(0), O.stride(1), O.stride(2), O.stride(3), MX.stride(0), MX.stride(1), MX.stride(2),
        D=D, HALF=D // 2, ROWS=rows, BN=64, MODE=kv_store.code, GS=kv_store.GS, num_warps=4,
    )
    # Reshape O, MX, LS, OUT to merge per (kv, t*rows + r)
    Om = O.permute(0, 2, 1, 3, 4).reshape(kv_store.kv, ns, T * rows, D)
    MXm = MX.permute(0, 2, 1, 3).reshape(kv_store.kv, ns, T * rows)
    LSm = LS.permute(0, 2, 1, 3).reshape(kv_store.kv, ns, T * rows)
    OUTm = OUT.reshape(kv_store.kv, T * rows, D)
    _attn_merge[(kv_store.kv, T * rows)](
        Om, MXm, LSm, OUTm, ns,
        Om.stride(0), Om.stride(1), Om.stride(2),
        MXm.stride(0), MXm.stride(1),
        OUTm.stride(0), OUTm.stride(1),
        D=D, BS=bs, CH=8, num_warps=4,
    )
    out = OUT[:, :, :g, :].permute(0, 2, 1, 3).reshape(H, T, D)
    if kv_store.mode == "int4":
        out = (out.float() @ kv_store.R.T).to(torch.bfloat16)
    return out


# ==================================================================================================
# 3. Quantized-on-Load Helpers for MTP BF16 Experts -> ModelOpt NVFP4
# ==================================================================================================

def quantize_bf16_experts_to_nvfp4(
    gate_up_bf16: torch.Tensor,
    down_bf16: torch.Tensor,
    device: torch.device | str | None = None,
    chunk_size: int = 4,
):
    """Quantize BF16 MTP experts [E, 2*I, K] (split [0:I]=gate, [I:2I]=up) and [E, K, I] to ModelOpt NVFP4."""
    out_dev = torch.device(device) if device is not None else gate_up_bf16.device
    e2m1_vals = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=out_dev, dtype=torch.float32,
    )

    def _quant_3d(w_3d: torch.Tensor):
        E, R, C = w_3d.shape
        packed = torch.empty((E, R, C // 2), device=out_dev, dtype=torch.uint8)
        sc_f8 = torch.empty((E, R, C // 16), device=out_dev, dtype=torch.float8_e4m3fn)
        s2 = torch.empty((E,), device=out_dev, dtype=torch.float32)
        for e0 in range(0, E, chunk_size):
            e1 = min(e0 + chunk_size, E)
            wf = w_3d[e0:e1].to(device=out_dev, dtype=torch.float32)
            amax_e = wf.abs().amax(dim=(1, 2)).clamp_min(1e-12)
            s2_c = amax_e / (448.0 * 6.0)
            wn = wf / s2_c[:, None, None]
            blk = wn.view(e1 - e0, R, C // 16, 16)
            bmax = blk.abs().amax(dim=-1).clamp_min(1e-12)
            sc_c = (bmax / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn)
            scaled = blk / sc_c.float()[..., None].clamp_min(1e-12)
            dist = (scaled[..., None] - e2m1_vals).abs()
            codes = dist.argmin(dim=-1).to(torch.uint8).view(e1 - e0, R, C)
            packed[e0:e1] = codes[..., 0::2] | (codes[..., 1::2] << 4)
            sc_f8[e0:e1] = sc_c
            s2[e0:e1] = s2_c
        return packed, sc_f8, s2

    E, two_I, K = gate_up_bf16.shape
    I = two_I // 2
    g_w, g_s, g_s2 = _quant_3d(gate_up_bf16[:, :I, :])
    u_w, u_s, u_s2 = _quant_3d(gate_up_bf16[:, I:, :])
    # Interleave gate & up rows (2*n=gate, 2*n+1=up) as moe_nvfp4_modelopt expects
    w13_w = torch.empty((E, two_I, K // 2), device=out_dev, dtype=torch.uint8)
    w13_s = torch.empty((E, two_I, K // 16), device=out_dev, dtype=torch.float8_e4m3fn)
    w13_w[:, 0::2, :] = g_w
    w13_w[:, 1::2, :] = u_w
    w13_s[:, 0::2, :] = g_s
    w13_s[:, 1::2, :] = u_s
    del g_w, u_w, g_s, u_s
    w13_s2 = torch.stack([g_s2, u_s2], dim=-1).contiguous()
    w2_w, w2_s, w2_s2 = _quant_3d(down_bf16)
    return w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2


def quantize_gguf_experts_to_nvfp4(
    gf: GGUFFile,
    gate_name: str,
    up_name: str,
    down_name: str,
    device: torch.device | str,
    chunk_size: int = 16,
):
    """Stream raw GGUF expert chunks directly to GPU, dequantize in CUDA, and pack into ModelOpt NVFP4."""
    out_dev = torch.device(device)
    e2m1_vals = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=out_dev, dtype=torch.float32,
    )
    gi, ui, di = gf.tensors[gate_name], gf.tensors[up_name], gf.tensors[down_name]
    E, I, K = gi.shape
    g_raw = gf.read_raw(gate_name).reshape(E, -1)
    u_raw = gf.read_raw(up_name).reshape(E, -1)
    d_raw = gf.read_raw(down_name).reshape(E, -1)

    w13_w = torch.empty((E, 2 * I, K // 2), device=out_dev, dtype=torch.uint8)
    w13_s = torch.empty((E, 2 * I, K // 16), device=out_dev, dtype=torch.float8_e4m3fn)
    w13_s2 = torch.empty((E, 2), device=out_dev, dtype=torch.float32)
    w2_w = torch.empty((E, K, I // 2), device=out_dev, dtype=torch.uint8)
    w2_s = torch.empty((E, K, I // 16), device=out_dev, dtype=torch.float8_e4m3fn)
    w2_s2 = torch.empty((E,), device=out_dev, dtype=torch.float32)

    def _q_gpu(wf: torch.Tensor):
        c, R, C = wf.shape
        amax_e = wf.abs().amax(dim=(1, 2)).clamp_min(1e-12)
        s2_c = amax_e / (448.0 * 6.0)
        blk = (wf / s2_c[:, None, None]).view(c, R, C // 16, 16)
        sc_c = (blk.abs().amax(dim=-1).clamp_min(1e-12) / 6.0).clamp(max=448.0).to(torch.float8_e4m3fn)
        scaled = blk / sc_c.float()[..., None].clamp_min(1e-12)
        codes = (scaled[..., None] - e2m1_vals).abs().argmin(dim=-1).to(torch.uint8).view(c, R, C)
        return codes[..., 0::2] | (codes[..., 1::2] << 4), sc_c, s2_c

    for e0 in range(0, E, chunk_size):
        e1 = min(E, e0 + chunk_size)
        ce = e1 - e0
        gf_w = dequant_raw_gpu(g_raw[e0:e1], gi.ggml_type, (ce, I, K), device=out_dev, dtype=torch.float32)
        uf_w = dequant_raw_gpu(u_raw[e0:e1], ui.ggml_type, (ce, I, K), device=out_dev, dtype=torch.float32)
        df_w = dequant_raw_gpu(d_raw[e0:e1], di.ggml_type, (ce, K, I), device=out_dev, dtype=torch.float32)
        gw, gs, gs2 = _q_gpu(gf_w)
        uw, us, us2 = _q_gpu(uf_w)
        dw, ds, ds2 = _q_gpu(df_w)
        w13_w[e0:e1, 0::2, :] = gw
        w13_w[e0:e1, 1::2, :] = uw
        w13_s[e0:e1, 0::2, :] = gs
        w13_s[e0:e1, 1::2, :] = us
        w13_s2[e0:e1, 0] = gs2
        w13_s2[e0:e1, 1] = us2
        w2_w[e0:e1] = dw
        w2_s[e0:e1] = ds
        w2_s2[e0:e1] = ds2
    return w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2


# ==================================================================================================
# 4. Pure-Math Building Blocks for PLE Hash & QSA Indexer (Testable Standalone)
# ==================================================================================================

def ple_shift_right_ignore_eos(token_history: torch.Tensor, shift: int, eos_token_id: int) -> torch.Tensor:
    """Exact replica of Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos for 1D token_history."""
    if shift == 0:
        return token_history
    L = token_history.shape[0]
    pos = torch.arange(L, dtype=torch.long)
    eos_pos = torch.where(token_history == eos_token_id, pos, -1)
    prev_eos_inc = torch.cummax(eos_pos, dim=0).values
    prev_eos = torch.cat([torch.full((1,), -1, dtype=torch.long), prev_eos_inc[:-1]], dim=0)
    seg_start = prev_eos + 1
    pos_in_seg = pos - seg_start
    src_pos = pos - shift
    shifted = token_history[src_pos.clamp_min(0)]
    valid = (pos_in_seg >= shift) & (src_pos >= 0)
    return torch.where(valid, shifted, torch.full_like(shifted, eos_token_id))


def ple_hash_indices(
    prev_ctx: torch.Tensor,
    input_ids_cpu: torch.Tensor,
    layer_multipliers: torch.Tensor,
    head_vocab_sizes: torch.Tensor,
    head_offsets: torch.Tensor,
    ngram_size: int,
    heads_per_ngram: int,
    eos_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact (T, (ngram_size-1)*heads_per_ngram) table row indices and next prev_ctx."""
    ctx_len = ngram_size - 1
    toks = input_ids_cpu.long()
    T = toks.shape[0]
    if T <= 8 and ngram_size == 3 and prev_ctx.shape[0] == 2:
        hist_l = prev_ctx.tolist() + toks.tolist()
        new_ctx = torch.tensor(hist_l[-2:], dtype=torch.long)
        m0, m1, m2 = layer_multipliers.tolist()[:3]
        hv = head_vocab_sizes.tolist()
        ho = head_offsets.tolist()
        n_cols = 2 * heads_per_ngram
        out_rows = [[0] * n_cols for _ in range(T)]
        MASK64 = 0xFFFFFFFFFFFFFFFF
        SIGN64 = 0x8000000000000000
        for t in range(T):
            k = 2 + t
            s0 = hist_l[k]
            p1 = hist_l[k - 1]
            s1 = p1 if p1 != eos_token_id else eos_token_id
            p2 = hist_l[k - 2]
            s2 = p2 if (p1 != eos_token_id and p2 != eos_token_id) else eos_token_id
            mx2 = (((s0 * m0) & MASK64) ^ ((s1 * m1) & MASK64))
            mx2 = (mx2 ^ SIGN64) - SIGN64
            mx3 = ((((s0 * m0) & MASK64) ^ ((s1 * m1) & MASK64)) ^ ((s2 * m2) & MASK64))
            mx3 = (mx3 ^ SIGN64) - SIGN64
            row = out_rows[t]
            for h_i in range(heads_per_ngram):
                row[h_i] = (mx2 % hv[h_i]) + ho[h_i]
                h3 = heads_per_ngram + h_i
                row[h3] = (mx3 % hv[h3]) + ho[h3]
        return torch.tensor(out_rows, dtype=torch.long), new_ctx

    hist = torch.cat([prev_ctx, toks], dim=0)
    new_ctx = hist[-ctx_len:].clone()
    shifted = [ple_shift_right_ignore_eos(hist, s, eos_token_id) for s in range(ngram_size)]
    blocks = []
    for ngram in range(2, ngram_size + 1):
        s_idx = (ngram - 2) * heads_per_ngram
        e_idx = s_idx + heads_per_ngram
        mixed = shifted[0] * layer_multipliers[0]
        for p in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, shifted[p] * layer_multipliers[p])
        hv = head_vocab_sizes[s_idx:e_idx]
        ho = head_offsets[s_idx:e_idx]
        ids = torch.remainder(mixed.unsqueeze(-1), hv.view(1, -1)) + ho.view(1, -1)
        blocks.append(ids)
    out_ids = torch.cat(blocks, dim=-1)[-T:].contiguous()
    return out_ids, new_ctx


class QSAIndexerState:
    """Maintains compressed group keys (compress_ratio=4) + rollback tail for all QSA layers."""

    def __init__(self, n_layers: int, max_len: int, head_dim: int, rot: int, compress_ratio: int, device, dtype):
        self.n_layers = n_layers
        self.max_len = max_len
        self.D = head_dim
        self.rot = rot
        self.cr = compress_ratio
        self.max_groups = (max_len + compress_ratio - 1) // compress_ratio
        self.k_comp = torch.zeros(n_layers, self.max_groups, head_dim, device=device, dtype=dtype)
        self.tail_k = torch.zeros(n_layers, compress_ratio, head_dim, device=device, dtype=dtype)
        self.tail_cos = torch.zeros(n_layers, compress_ratio, rot, device=device, dtype=dtype)
        self.tail_sin = torch.zeros(n_layers, compress_ratio, rot, device=device, dtype=dtype)
        self.cur_len = 0
        self.snap_tail = None
        self.snap_len = 0
        self.verify_k = None
        self.verify_cos = None
        self.verify_sin = None

    def zero_(self):
        self.cur_len = 0
        self.tail_k.zero_()
        self.tail_cos.zero_()
        self.tail_sin.zero_()

    def snapshot(self):
        return (self.cur_len, self.tail_k.clone(), self.tail_cos.clone(), self.tail_sin.clone())

    def restore(self, snap):
        self.cur_len = snap[0]
        self.tail_k.copy_(snap[1])
        self.tail_cos.copy_(snap[2])
        self.tail_sin.copy_(snap[3])

    def update(
        self,
        j: int,
        k_raw: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kn_w: torch.Tensor,
        eps: float,
        pos_start: int,
        commit_state: bool = True,
    ) -> int:
        """Append k_raw (T, D) at positions pos_start .. pos_start + T - 1 into compressed groups."""
        T = k_raw.shape[0]
        cr = self.cr
        tail_len = pos_start % cr
        if tail_len > 0:
            full_k = torch.cat([self.tail_k[j, :tail_len], k_raw], dim=0)
            full_cos = torch.cat([self.tail_cos[j, :tail_len], cos], dim=0)
            full_sin = torch.cat([self.tail_sin[j, :tail_len], sin], dim=0)
        else:
            full_k, full_cos, full_sin = k_raw, cos, sin

        total = full_k.shape[0]
        n_groups = total // cr
        g0 = pos_start // cr
        if n_groups > 0:
            gk = full_k[:n_groups * cr].view(n_groups, cr, self.D)
            km = _zc_norm(gk.float().mean(dim=1).to(k_raw.dtype), kn_w, eps)
            c0 = full_cos[:n_groups * cr:cr]
            s0 = full_sin[:n_groups * cr:cr]
            r, p = km[..., :self.rot], km[..., self.rot:]
            h = self.rot // 2
            kr = torch.cat([r * c0 + torch.cat([-r[..., h:], r[..., :h]], -1) * s0, p], -1)
            self.k_comp[j, g0:g0 + n_groups].copy_(kr)

        new_tail_len = total % cr
        if commit_state:
            if new_tail_len > 0:
                self.tail_k[j, :new_tail_len].copy_(full_k[n_groups * cr:])
                self.tail_cos[j, :new_tail_len].copy_(full_cos[n_groups * cr:])
                self.tail_sin[j, :new_tail_len].copy_(full_sin[n_groups * cr:])
        return pos_start + T

    def update_batch(
        self,
        k_raw_b: torch.Tensor,
        cos_b: torch.Tensor,
        sin_b: torch.Tensor,
        kn_w_all: torch.Tensor,
        eps: float,
        pos_start: int,
    ) -> int:
        """Vectorized update across all n_attn layers simultaneously (used by dec.commit)."""
        n_l, T, D = k_raw_b.shape
        cr = self.cr
        tail_len = pos_start % cr
        if tail_len > 0:
            full_k = torch.cat([self.tail_k[:, :tail_len], k_raw_b], dim=1)
            full_cos = torch.cat([self.tail_cos[:, :tail_len], cos_b], dim=1)
            full_sin = torch.cat([self.tail_sin[:, :tail_len], sin_b], dim=1)
        else:
            full_k, full_cos, full_sin = k_raw_b, cos_b, sin_b

        total = full_k.shape[1]
        n_groups = total // cr
        g0 = pos_start // cr
        if n_groups > 0:
            gk = full_k[:, :n_groups * cr].view(n_l, n_groups, cr, D)
            mean_k = gk.float().mean(dim=2).to(k_raw_b.dtype)
            wf = 1.0 + kn_w_all.float()[:, None, :]
            km = (mean_k.float() * torch.rsqrt(mean_k.float().pow(2).mean(dim=-1, keepdim=True) + eps) * wf).to(k_raw_b.dtype)
            c0 = full_cos[:, :n_groups * cr:cr]
            s0 = full_sin[:, :n_groups * cr:cr]
            r, p = km[..., :self.rot], km[..., self.rot:]
            h = self.rot // 2
            kr = torch.cat([r * c0 + torch.cat([-r[..., h:], r[..., :h]], -1) * s0, p], -1)
            self.k_comp[:, g0:g0 + n_groups].copy_(kr)

        new_tail_len = total % cr
        if new_tail_len > 0:
            self.tail_k[:, :new_tail_len].copy_(full_k[:, n_groups * cr:])
            self.tail_cos[:, :new_tail_len].copy_(full_cos[:, n_groups * cr:])
            self.tail_sin[:, :new_tail_len].copy_(full_sin[:, n_groups * cr:])
        return pos_start + T


# ==================================================================================================
# 5. Qwen4MoeDecoder
# ==================================================================================================

class Qwen4MoeDecoder:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("Use Qwen4MoeDecoder.from_nvfp4(...) to instantiate.")

    @classmethod
    def from_nvfp4(
        cls,
        model_dir: str,
        max_len: int = 4096,
        device: str = "cuda",
        kv_mode: str = "bf16",
        vram_guard: VRAMGuard | None = None,
        load_mtp: bool = True,
        dense_quant: str = "bf16",
        progress_cb: Callable[[str, int, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> "Qwen4MoeDecoder":
        """Load RadixArk/Qwen4-35B-A3B-NVFP4 within a <= 30 GiB VRAM budget.

        - PLE FP8 n-gram table (~20.48 GB) & embed_tokens (~1.02 GB BF16) reside on CPU RAM.
        - All 40 layers' 256 NVFP4 experts + fused dense projections + lm_head live on GPU.
        - dense_quant='fp8_row' quantizes dense projections + lm_head to per-row FP8 (~2.6 GiB saved).
        - Built-in MTP 256 BF16 experts are quantized on load to NVFP4 (~0.42 GB vs 1.61 GB).
        """
        def _chk_cancel():
            if cancel_check is not None and cancel_check():
                raise LoadCancelledError("Model load cancelled by user")

        def _emit(stage: str, pct: int, detail: str):
            if progress_cb is not None:
                progress_cb(stage, pct, detail)

        self = cls.__new__(cls)
        self.layers = []
        self.kv = None
        self.idx_state = None
        self._mtp_head = None
        self.embed_cpu = None
        self.ple_table_cpu = None
        raw_mtp: dict[str, torch.Tensor] = {}
        raw_cpu: dict[str, torch.Tensor] = {}
        cpu_ple_shards: dict[int, torch.Tensor] = {}

        try:
            root = Path(model_dir)
            raw_cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
            tc = raw_cfg.get("text_config", raw_cfg)
            self.cfg = tc
            self.model_dir = str(root)
            self.dev = torch.device(device)
            self.dtype = torch.bfloat16
            self.max_len = max_len
            self.kv_mode = kv_mode
            self.dense_quant = dense_quant

            guard = vram_guard or VRAMGuard(device=self.dev.index or 0)
            guard.snapshot("qwen4_nvfp4_before")

            # Dimensions from config
            self.d = int(tc["hidden_size"])
            self.hc = int(tc.get("hc_count", 4))
            self.hc_lr = int(tc.get("hc_lowrank", 256))
            self.hc_dim = self.hc * self.d
            self.eps = float(tc["rms_norm_eps"])
            self.nh = int(tc["num_attention_heads"])
            self.nkv = int(tc["num_key_value_heads"])
            self.hd = int(tc["head_dim"])
            self.lk = int(tc["linear_num_key_heads"])
            self.lv = int(tc["linear_num_value_heads"])
            self.dk = int(tc["linear_key_head_dim"])
            self.dv = int(tc["linear_value_head_dim"])
            self.conv_k = int(tc["linear_conv_kernel_dim"])
            self.moe_e = int(tc["num_experts"])
            self.moe_topk = int(tc["num_experts_per_tok"])
            self.moe_i = int(tc["moe_intermediate_size"])
            self.norm_topk_prob = bool(tc.get("norm_topk_prob", True))

            self.idx_nh = int(tc["indexer_n_heads"])
            self.idx_nkv = int(tc["indexer_kv_heads"])
            self.idx_hd = int(tc["indexer_head_dim"])
            self.idx_budget = int(tc["indexer_budget"])
            self.idx_cr = int(tc["indexer_compress_ratio"])

            eos = tc.get("eos_token_id", 248044)
            self.ple_eos_id = int(eos[0] if isinstance(eos, list) else eos)
            self.ple_layers = {int(x) - 1 for x in tc.get("ple_layer_ids", [])}
            self.ngram_size = int(tc.get("ngram_size", 3))
            self.heads_per_ngram = int(tc.get("heads_per_ngram", 8))
            self.ple_conv_k = int(tc.get("ple_conv_kernel_size", 4))
            self.ple_conv_state_len = (self.ple_conv_k - 1) * self.ngram_size

            self.types = ["delta" if t == "linear_attention" else "attn" for t in tc["layer_types"]]
            n_layers = len(self.types)
            n_attn = sum(1 for t in self.types if t == "attn")
            n_delta = n_layers - n_attn

            idx_file = root / "model.safetensors.index.json"
            wmap = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
            shard_files = sorted({root / v for v in wmap.values()})

            # Partition keys: CPU (embed + ple + staged raw_cpu) -> GPU packed layer-by-layer (zero OOM spike)
            ple_prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"

            # Estimate GPU footprint before allocating KV: ~17.12 GB experts + ~5.8 GB core + ~0.55 GB MTP + KV
            kv_bytes = estimate_kv_bytes(n_attn + (1 if load_mtp else 0), self.nkv, self.hd, max_len, mode=kv_mode)
            conv_dim = 2 * self.lk * self.dk + self.lv * self.dv
            delta_bytes = n_delta * (conv_dim * (self.conv_k - 1) * 2 + self.lv * self.dk * self.dv * 4)
            base_bytes = int((20.9 if dense_quant == "fp8_row" else 23.5) * 1024**3)
            guard.check_fit(base_bytes + kv_bytes + delta_bytes, f"Qwen4MoeDecoder(max_len={max_len}, kv={kv_mode}, dense={dense_quant})")

            n_shards = max(1, len(shard_files))
            for si, sf_path in enumerate(shard_files):
                _chk_cancel()
                _emit("weights", 15 + int(15 * (si + 1) / n_shards), f"Reading checkpoint shard {si + 1}/{n_shards} ({sf_path.name})...")
                with safe_open(str(sf_path), framework="pt", device="cpu") as sf:
                    for k in sf.keys():
                        if k.startswith("model.visual.") or k.endswith(".input_scale"):
                            continue
                        if k == "model.language_model.embed_tokens.weight":
                            t = sf.get_tensor(k).to(self.dtype).contiguous()
                            try:
                                t = t.pin_memory()
                            except Exception:
                                pass
                            self.embed_cpu = t
                            continue
                        if k.startswith(ple_prefix) and k.endswith(".weight"):
                            sid = int(k[len(ple_prefix):].split(".")[0])
                            cpu_ple_shards[sid] = sf.get_tensor(k)
                            continue
                        if "ple_embedding.layer_multipliers" in k:
                            self.ple_layer_multipliers = sf.get_tensor(k).long().cpu()
                            continue
                        if "ple_embedding.ngram_heads_vocab_sizes" in k:
                            self.ple_head_vocab_sizes = sf.get_tensor(k).long().cpu()
                            continue
                        if "ple_embedding.ngram_heads_offsets" in k:
                            self.ple_head_offsets = sf.get_tensor(k).long().cpu()
                            continue
                        if "ple_embedding.ngram_embedding.weight_scale" in k:
                            self.ple_weight_scale = float(sf.get_tensor(k).float().item())
                            continue
                        if k.startswith("mtp."):
                            if load_mtp:
                                raw_mtp[k[len("mtp."):]] = sf.get_tensor(k)
                            continue
                        raw_cpu[k] = sf.get_tensor(k)

            _chk_cancel()
            # Concatenate 128 PLE shards into single contiguous CPU table (~20.48 GB FP8)
            if cpu_ple_shards:
                ordered = [cpu_ple_shards[i] for i in sorted(cpu_ple_shards)]
                self.ple_table_cpu = torch.cat(ordered, dim=0).contiguous()
                del ordered
            cpu_ple_shards.clear()

            def pop_gpu(key: str, dtype=None) -> torch.Tensor:
                t = raw_cpu.pop(key).to(self.dev)
                return t.to(dtype) if dtype is not None else t

            lm_p = "model.language_model."
            self.lm_head = _pack_dense(pop_gpu("lm_head.weight", self.dtype), dense_quant)
            self.hc_mixer = {
                "norm": pop_gpu(f"{lm_p}hyper_connection_mixer.hc_norm.weight", self.dtype).contiguous(),
                "down": _pack_dense(pop_gpu(f"{lm_p}hyper_connection_mixer.input_mix_weight_down.weight", self.dtype), dense_quant),
                "up": _pack_dense(pop_gpu(f"{lm_p}hyper_connection_mixer.input_mix_weight_up.weight", self.dtype), dense_quant),
            }

            def take_hc(prefix: str) -> dict:
                norm = pop_gpu(f"{prefix}.hc_norm.weight", self.dtype).contiguous()
                down = pop_gpu(f"{prefix}.input_mix_weight_down.weight", self.dtype)
                inj = pop_gpu(f"{prefix}.block_inject_weight.weight", self.dtype)
                up = pop_gpu(f"{prefix}.input_mix_weight_up.weight", self.dtype).contiguous()
                return {"norm": norm, "down_inj": _pack_dense(torch.cat([down, inj], dim=0), dense_quant), "up": _pack_dense(up, dense_quant)}

            def pack_nvfp4_experts(prefix: str):
                E, I, K = self.moe_e, self.moe_i, self.d
                # Pack per layer on CPU then DMA once per buffer (avoids 92k small H2D copies and GPU double-buffering)
                w13_w = torch.empty((E, 2 * I, K // 2), dtype=torch.uint8)
                w13_s = torch.empty((E, 2 * I, K // 16), dtype=torch.float8_e4m3fn)
                w13_s2 = torch.empty((E, 2), dtype=torch.float32)
                w2_w = torch.empty((E, K, I // 2), dtype=torch.uint8)
                w2_s = torch.empty((E, K, I // 16), dtype=torch.float8_e4m3fn)
                w2_s2 = torch.empty((E,), dtype=torch.float32)
                for e in range(E):
                    ep = f"{prefix}.{e}"
                    w13_w[e, 0::2, :] = raw_cpu.pop(f"{ep}.gate_proj.weight")
                    w13_w[e, 1::2, :] = raw_cpu.pop(f"{ep}.up_proj.weight")
                    w13_s[e, 0::2, :] = raw_cpu.pop(f"{ep}.gate_proj.weight_scale")
                    w13_s[e, 1::2, :] = raw_cpu.pop(f"{ep}.up_proj.weight_scale")
                    w13_s2[e, 0] = raw_cpu.pop(f"{ep}.gate_proj.weight_scale_2").float()
                    w13_s2[e, 1] = raw_cpu.pop(f"{ep}.up_proj.weight_scale_2").float()
                    w2_w[e] = raw_cpu.pop(f"{ep}.down_proj.weight")
                    w2_s[e] = raw_cpu.pop(f"{ep}.down_proj.weight_scale")
                    w2_s2[e] = raw_cpu.pop(f"{ep}.down_proj.weight_scale_2").float()
                return (
                    w13_w.to(self.dev), w13_s.to(self.dev), w13_s2.to(self.dev),
                    w2_w.to(self.dev), w2_s.to(self.dev), w2_s2.to(self.dev),
                )

            self.layers, self.slot = [], []
            count = {"delta": 0, "attn": 0}
            with torch.no_grad():
                for i in range(n_layers):
                    _chk_cancel()
                    pct = 30 + int(35 * (i + 1) / max(1, n_layers))
                    _emit("weights", pct, f"Loading layer {i + 1}/{n_layers} ({dense_quant})...")
                    t = self.types[i]
                    p = f"{lm_p}layers.{i}"
                    L = {
                        "type": t,
                        "attn_hc": take_hc(f"{p}.attn_hyper_connection"),
                        "mlp_hc": take_hc(f"{p}.mlp_hyper_connection"),
                        "router": pop_gpu(f"{p}.mlp.gate.weight", self.dtype).contiguous(),
                        "sh_gu_g": _pack_dense(torch.cat([
                            pop_gpu(f"{p}.mlp.shared_expert.gate_proj.weight", self.dtype),
                            pop_gpu(f"{p}.mlp.shared_expert.up_proj.weight", self.dtype),
                            pop_gpu(f"{p}.mlp.shared_expert_gate.weight", self.dtype),
                        ], dim=0), dense_quant),
                        "sh_down": _pack_dense(pop_gpu(f"{p}.mlp.shared_expert.down_proj.weight", self.dtype), dense_quant),
                        "experts": pack_nvfp4_experts(f"{p}.mlp.experts"),
                    }
                    if i in self.ple_layers:
                        pp = f"{p}.ple"
                        L["ple"] = {
                            "key_proj": _pack_dense(pop_gpu(f"{pp}.key_proj.weight", self.dtype), dense_quant),
                            "value_proj": _pack_dense(pop_gpu(f"{pp}.value_proj.weight", self.dtype), dense_quant),
                            "norm_key": pop_gpu(f"{pp}.norm_key.weight", self.dtype).contiguous(),
                            "norm_query": pop_gpu(f"{pp}.norm_query.weight", self.dtype).contiguous(),
                            "norm_conv": pop_gpu(f"{pp}.norm_conv.weight", self.dtype).contiguous(),
                            "conv1d": pop_gpu(f"{pp}.conv1d.weight", self.dtype).squeeze(1).contiguous(),
                        }
                    if t == "delta":
                        la = f"{p}.linear_attn"
                        L.update({
                            "qkvzb_a": _pack_dense(torch.cat([
                                pop_gpu(f"{la}.in_proj_qkv.weight", self.dtype),
                                pop_gpu(f"{la}.in_proj_z.weight", self.dtype),
                                pop_gpu(f"{la}.in_proj_b.weight", self.dtype),
                                pop_gpu(f"{la}.in_proj_a.weight", self.dtype),
                            ], dim=0), dense_quant),
                            "out": _pack_dense(pop_gpu(f"{la}.out_proj.weight", self.dtype), dense_quant),
                            "conv": pop_gpu(f"{la}.conv1d.weight", self.dtype).squeeze(1).contiguous(),
                            "A_log": pop_gpu(f"{la}.A_log").contiguous(),
                            "dt_bias": pop_gpu(f"{la}.dt_bias").contiguous(),
                            "norm": pop_gpu(f"{la}.norm.weight", self.dtype).contiguous(),
                        })
                    else:
                        sa = f"{p}.self_attn"
                        L.update({
                            "qkvi": _pack_dense(torch.cat([
                                pop_gpu(f"{sa}.q_proj.weight", self.dtype),
                                pop_gpu(f"{sa}.k_proj.weight", self.dtype),
                                pop_gpu(f"{sa}.v_proj.weight", self.dtype),
                                pop_gpu(f"{sa}.indexer.index_qk_proj.weight", self.dtype),
                            ], dim=0), dense_quant),
                            "o": _pack_dense(pop_gpu(f"{sa}.o_proj.weight", self.dtype), dense_quant),
                            "qn": pop_gpu(f"{sa}.q_norm.weight", self.dtype).contiguous(),
                            "kn": pop_gpu(f"{sa}.k_norm.weight", self.dtype).contiguous(),
                            "idx_qn": pop_gpu(f"{sa}.indexer.q_layernorm.weight", self.dtype).contiguous(),
                            "idx_kn": pop_gpu(f"{sa}.indexer.k_layernorm.weight", self.dtype).contiguous(),
                        })
                    self.layers.append(L)
                    self.slot.append(count[t])
                    count[t] += 1
                torch.cuda.empty_cache()

            raw_cpu.clear()
            rp = tc.get("rope_parameters") or {}
            self.rot = int(self.hd * float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))))
            self.theta = float(rp.get("rope_theta", tc.get("rope_theta", 10_000_000.0)))
            self.n_attn = count["attn"]
            self.n_delta = count["delta"]

            _chk_cancel()
            _emit("kv_cache", 70, f"Allocating {kv_mode.upper()} KV cache ({max_len:,} tokens) & DeltaNet state...")
            # Runtime caches & recurrent/PLE/indexer states
            self.set_max_len(max_len)
            self.conv_state = torch.zeros(self.n_delta, 1, conv_dim, self.conv_k - 1, device=self.dev, dtype=self.dtype)
            self.rec_state = torch.zeros(self.n_delta, 1, self.lv, self.dk, self.dv, device=self.dev, dtype=torch.float32)
            self._delta_s_conv = torch.empty((1, conv_dim), device=self.dev, dtype=self.dtype)
            self._delta_s_obuf = torch.empty((1, self.lv, self.dv), device=self.dev, dtype=self.dtype)
            self._delta_s_on = torch.empty((1, self.lv * self.dv), device=self.dev, dtype=self.dtype)
            self.ple_conv_state = torch.zeros(1, self.hc_dim, self.ple_conv_state_len, device=self.dev, dtype=self.dtype)
            self.ple_token_hist = torch.full((self.ngram_size - 1,), self.ple_eos_id, dtype=torch.long)

            self.verify_rows = 0
            self.extending = False
            self.fuse = False
            self.last_hc_hidden = None
            self.eos_ids: tuple[int, ...] = ()
            self._eos_idx: torch.Tensor | None = None
            self.plan = SpecPlan()

            self._mtp_head = None
            if load_mtp and raw_mtp:
                _chk_cancel()
                _emit("drafter", 78, "Loading built-in MTP speculative head...")
                self._mtp_head = Qwen4MTPHead(self, raw_mtp, dense_quant=dense_quant)
            raw_mtp.clear()
            torch.cuda.empty_cache()
            guard.assert_no_spill("qwen4_nvfp4_load")
            return self
        except BaseException:
            raw_cpu.clear()
            raw_mtp.clear()
            cpu_ple_shards.clear()
            release_gpu_objects(self)
            raise

    @classmethod
    def from_gguf(
        cls,
        gguf_path: str,
        max_len: int = 4096,
        device: str = "cuda",
        kv_mode: str = "int8",
        vram_guard: VRAMGuard | None = None,
        load_mtp: bool = True,
        dense_quant: str = "fp8_row",
        progress_cb: Callable[[str, int, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> "Qwen4MoeDecoder":
        """Load Unsloth/llama.cpp qwen4exp GGUF (with companion shard-2 PLE) within <= 30 GiB VRAM."""
        def _chk_cancel():
            if cancel_check is not None and cancel_check():
                raise LoadCancelledError("Model load cancelled by user")

        def _emit(stage: str, pct: int, detail: str):
            if progress_cb is not None:
                progress_cb(stage, pct, detail)

        self = cls.__new__(cls)
        self.layers = []
        self.kv = None
        self.idx_state = None
        self._mtp_head = None
        self.embed_cpu = None
        self.ple_table_cpu = None
        self._gguf_handles = []
        try:
            _chk_cancel()
            p1 = Path(gguf_path)
            gf = GGUFFile(p1)
            m = gf.meta
            arch = str(m.get("general.architecture", "")).lower()
            assert arch.startswith("qwen4"), f"Expected qwen4* GGUF architecture, got {arch!r}"

            # Locate optional shard-2 carrying per_layer_token_embd.weight
            ple_gf = gf if "per_layer_token_embd.weight" in gf else None
            if ple_gf is None:
                cand = p1.parent / p1.name.replace("-00001-of-00002", "-00002-of-00002")
                if cand != p1 and cand.exists():
                    g2 = GGUFFile(cand)
                    if "per_layer_token_embd.weight" in g2:
                        ple_gf = g2
                    else:
                        g2.close()
                if ple_gf is None:
                    for sib in sorted(p1.parent.glob("*.gguf")):
                        if sib != p1:
                            g2 = GGUFFile(sib)
                            if "per_layer_token_embd.weight" in g2:
                                ple_gf = g2
                                break
                            g2.close()
            self._gguf_handles = [gf] + ([ple_gf] if (ple_gf is not None and ple_gf is not gf) else [])

            self.cfg = m
            self.model_dir = str(p1)
            self.dev = torch.device(device)
            self.dtype = torch.bfloat16
            self.max_len = max_len
            self.kv_mode = kv_mode
            self.dense_quant = dense_quant

            guard = vram_guard or VRAMGuard(device=self.dev.index or 0)
            guard.snapshot("qwen4_gguf_before")

            self.d = int(m[f"{arch}.embedding_length"])
            self.hc = int(m.get(f"{arch}.hyper_connection.count", 4))
            self.hc_lr = int(m.get(f"{arch}.hyper_connection.low_rank", 256))
            self.hc_dim = self.hc * self.d
            self.eps = float(m[f"{arch}.attention.layer_norm_rms_epsilon"])
            self.nh = int(m[f"{arch}.attention.head_count"])
            self.nkv = int(m[f"{arch}.attention.head_count_kv"])
            self.hd = int(m[f"{arch}.attention.key_length"])
            self.lk = int(m[f"{arch}.ssm.group_count"])
            self.lv = int(m[f"{arch}.ssm.time_step_rank"])
            self.dk = int(m[f"{arch}.ssm.state_size"])
            self.dv = int(m[f"{arch}.ssm.inner_size"]) // self.lv
            self.conv_k = int(m.get(f"{arch}.ssm.conv_kernel", 4))
            self.moe_e = int(m[f"{arch}.expert_count"])
            self.moe_topk = int(m[f"{arch}.expert_used_count"])
            self.moe_i = int(m[f"{arch}.expert_feed_forward_length"])
            self.norm_topk_prob = True

            self.idx_nh = int(m[f"{arch}.attention.indexer.head_count"])
            self.idx_hd = int(m[f"{arch}.attention.indexer.key_length"])
            self.idx_budget = int(m[f"{arch}.attention.indexer.top_k"])
            comp_ratios = [int(x) for x in m.get(f"{arch}.attention.compress_ratios", [4])]
            self.idx_cr = max([x for x in comp_ratios if x > 0], default=4)

            self.ple_eos_id = int(m.get(f"{arch}.ple.eos_token_id", 248044))
            self.ple_layers = {int(x) for x in m.get(f"{arch}.ple.layers", [])}
            self.ngram_size = int(m.get(f"{arch}.ple.ngram_size", 3))
            self.heads_per_ngram = int(m.get(f"{arch}.ple.heads_per_ngram", 8))
            self.ple_conv_k = int(m.get(f"{arch}.ple.conv_kernel", 4))
            self.ple_conv_state_len = (self.ple_conv_k - 1) * self.ngram_size

            n_nextn = int(m.get(f"{arch}.nextn_predict_layers", 0))
            total_blocks = int(m[f"{arch}.block_count"])
            n_layers = total_blocks - n_nextn
            rec_flags = list(m[f"{arch}.attention.recurrent_layers"])[:n_layers]
            self.types = ["delta" if bool(f) else "attn" for f in rec_flags]
            n_attn = sum(1 for t in self.types if t == "attn")
            n_delta = n_layers - n_attn

            first_attn = next(i for i, t in enumerate(self.types) if t == "attn")
            self.idx_nkv = gf.tensors[f"blk.{first_attn}.indexer.k_proj.weight"].shape[0] // self.idx_hd

            kv_bytes = estimate_kv_bytes(n_attn + (1 if (load_mtp and n_nextn > 0) else 0), self.nkv, self.hd, max_len, mode=kv_mode)
            conv_dim = 2 * self.lk * self.dk + self.lv * self.dv
            delta_bytes = n_delta * (conv_dim * (self.conv_k - 1) * 2 + self.lv * self.dk * self.dv * 4)
            base_bytes = int((20.9 if dense_quant == "fp8_row" else 23.5) * 1024**3)
            guard.check_fit(base_bytes + kv_bytes + delta_bytes, f"Qwen4MoeDecoder.from_gguf(max_len={max_len}, kv={kv_mode}, dense={dense_quant})")

            _emit("weights", 15, f"Mapping GGUF CPU tables ({p1.name})...")
            # CPU mmap row tables (zero multi-GB RAM copy)
            te_type = gf.tensors["token_embd.weight"].ggml_type
            if te_type == GGML_Q5_K:
                self.embed_cpu = _GGUFRowTable(gf, "token_embd.weight", dequant_q5_k_rows, self.dtype)
            elif te_type == GGML_Q4_K:
                self.embed_cpu = _GGUFRowTable(gf, "token_embd.weight", dequant_q4_k_rows, self.dtype)
            elif te_type == GGML_Q6_K:
                self.embed_cpu = _GGUFRowTable(gf, "token_embd.weight", dequant_q6_k_rows, self.dtype)
            else:
                self.embed_cpu = gf.read_tensor("token_embd.weight", device="cpu", dtype=self.dtype)

            if self.ple_layers and ple_gf is not None:
                self.ple_layer_multipliers = torch.tensor(m[f"{arch}.ple.layer_multipliers"], dtype=torch.long)
                self.ple_head_vocab_sizes = torch.tensor(m[f"{arch}.ple.head_vocab_sizes"], dtype=torch.long)
                self.ple_head_offsets = torch.tensor(m[f"{arch}.ple.head_offsets"], dtype=torch.long)
                self.ple_weight_scale = 1.0  # GGUF PLE table is already pre-scaled
                pt_type = ple_gf.tensors["per_layer_token_embd.weight"].ggml_type
                if pt_type == GGML_IQ4_NL:
                    self.ple_table_cpu = _GGUFRowTable(ple_gf, "per_layer_token_embd.weight", dequant_iq4_nl_rows, self.dtype)
                elif pt_type == GGML_Q5_K:
                    self.ple_table_cpu = _GGUFRowTable(ple_gf, "per_layer_token_embd.weight", dequant_q5_k_rows, self.dtype)
                elif pt_type == GGML_Q4_K:
                    self.ple_table_cpu = _GGUFRowTable(ple_gf, "per_layer_token_embd.weight", dequant_q4_k_rows, self.dtype)
                else:
                    self.ple_table_cpu = ple_gf.read_tensor("per_layer_token_embd.weight", device="cpu", dtype=self.dtype)
            else:
                self.ple_layers = set()
                self.ple_table_cpu = None

            def r_gpu(name: str, dtype=None) -> torch.Tensor:
                return gf.read_tensor(name, device=self.dev, dtype=dtype or self.dtype).contiguous()

            def r_zc_norm(name: str) -> torch.Tensor:
                # GGUF stores norms (except ssm_norm) as (1 + w); convert to 0-centered w for _zc_norm
                return (gf.read_tensor(name, device=self.dev, dtype=torch.float32) - 1.0).to(self.dtype).contiguous()

            def r_hc(prefix: str) -> dict:
                return {
                    "norm": r_zc_norm(f"{prefix}_norm.weight"),
                    "down_inj": _pack_dense(r_gpu(f"{prefix}_down_inject.weight"), dense_quant),
                    "up": _pack_dense(r_gpu(f"{prefix}_up.weight"), dense_quant),
                }

            self.lm_head = _pack_dense(r_gpu("output.weight"), dense_quant)
            self.hc_mixer = {
                "norm": r_zc_norm("output_hc_norm.weight"),
                "down": _pack_dense(r_gpu("output_hc_down.weight"), dense_quant),
                "up": _pack_dense(r_gpu("output_hc_up.weight"), dense_quant),
            }

            r_hd = self.lv // self.lk
            self.layers, self.slot = [], []
            count = {"delta": 0, "attn": 0}
            with torch.no_grad():
                for i in range(n_layers):
                    _chk_cancel()
                    pct = 18 + int(47 * (i + 1) / max(1, n_layers))
                    _emit("weights", pct, f"Loading & packing GGUF layer {i + 1}/{n_layers} ({dense_quant})...")
                    t = self.types[i]
                    p = f"blk.{i}"
                    experts = quantize_gguf_experts_to_nvfp4(
                        gf, f"{p}.ffn_gate_exps.weight", f"{p}.ffn_up_exps.weight", f"{p}.ffn_down_exps.weight",
                        device=self.dev, chunk_size=16,
                    )

                    L = {
                        "type": t,
                        "attn_hc": r_hc(f"{p}.hc_attn"),
                        "mlp_hc": r_hc(f"{p}.hc_ffn"),
                        "router": r_gpu(f"{p}.ffn_gate_inp.weight"),
                        "sh_gu_g": _pack_dense(torch.cat([
                            r_gpu(f"{p}.ffn_gate_shexp.weight"),
                            r_gpu(f"{p}.ffn_up_shexp.weight"),
                            r_gpu(f"{p}.ffn_gate_inp_shexp.weight").view(1, -1),
                        ], dim=0), dense_quant),
                        "sh_down": _pack_dense(r_gpu(f"{p}.ffn_down_shexp.weight"), dense_quant),
                        "experts": experts,
                    }
                    if i in self.ple_layers:
                        L["ple"] = {
                            "key_proj": _pack_dense(r_gpu(f"{p}.ple_key.weight"), dense_quant),
                            "value_proj": _pack_dense(r_gpu(f"{p}.ple_value.weight"), dense_quant),
                            "norm_key": r_zc_norm(f"{p}.ple_norm_key.weight"),
                            "norm_query": r_zc_norm(f"{p}.ple_norm_query.weight"),
                            "norm_conv": r_zc_norm(f"{p}.ple_norm_conv.weight"),
                            "conv1d": r_gpu(f"{p}.ple_conv1d.weight"),
                        }
                    if t == "delta":
                        qkv_sz = 2 * self.lk * self.dk
                        v_sz = self.lv * self.dv
                        gw = r_gpu(f"{p}.attn_qkv_gate.weight")
                        qk_w = gw[:qkv_sz]
                        v_w = _unperm_v_heads(gw[qkv_sz:qkv_sz + v_sz], r_hd, self.lk, dim=0)
                        z_w = _unperm_v_heads(gw[qkv_sz + v_sz:], r_hd, self.lk, dim=0)
                        del gw
                        ba = r_gpu(f"{p}.ssm_beta_alpha.weight")
                        b_w = _unperm_v_heads(ba[:self.lv], r_hd, self.lk, dim=0)
                        a_w = _unperm_v_heads(ba[self.lv:], r_hd, self.lk, dim=0)
                        del ba
                        out_w = _unperm_v_heads(r_gpu(f"{p}.ssm_out.weight"), r_hd, self.lk, dim=1)
                        conv_raw = r_gpu(f"{p}.ssm_conv1d.weight")
                        conv_w = torch.cat([conv_raw[:qkv_sz], _unperm_v_heads(conv_raw[qkv_sz:], r_hd, self.lk, dim=0)], dim=0)
                        ga_hf = _unperm_v_heads(r_gpu(f"{p}.ssm_a", dtype=torch.float32), r_hd, self.lk, dim=0)
                        a_log = torch.log((-ga_hf).clamp_min(1e-12)).contiguous()
                        dt_bias = _unperm_v_heads(r_gpu(f"{p}.ssm_dt.bias", dtype=torch.float32), r_hd, self.lk, dim=0)
                        L.update({
                            "qkvzb_a": _pack_dense(torch.cat([qk_w, v_w, z_w, b_w, a_w], dim=0), dense_quant),
                            "out": _pack_dense(out_w, dense_quant),
                            "conv": conv_w,
                            "A_log": a_log,
                            "dt_bias": dt_bias,
                            "norm": r_gpu(f"{p}.ssm_norm.weight"),  # 1-centered as stored
                        })
                        del qk_w, v_w, z_w, b_w, a_w, out_w, conv_raw
                    else:
                        L.update({
                            "qkvi": _pack_dense(torch.cat([
                                r_gpu(f"{p}.attn_q.weight"),
                                r_gpu(f"{p}.attn_k.weight"),
                                r_gpu(f"{p}.attn_v.weight"),
                                r_gpu(f"{p}.indexer.q_proj.weight"),
                                r_gpu(f"{p}.indexer.k_proj.weight"),
                            ], dim=0), dense_quant),
                            "o": _pack_dense(r_gpu(f"{p}.attn_output.weight"), dense_quant),
                            "qn": r_zc_norm(f"{p}.attn_q_norm.weight"),
                            "kn": r_zc_norm(f"{p}.attn_k_norm.weight"),
                            "idx_qn": r_zc_norm(f"{p}.indexer.q_norm.weight"),
                            "idx_kn": r_zc_norm(f"{p}.indexer.k_norm.weight"),
                        })
                    self.layers.append(L)
                    self.slot.append(count[t])
                    count[t] += 1
                    if (i + 1) % 8 == 0:
                        torch.cuda.empty_cache()
                torch.cuda.empty_cache()

            self.rot = int(m[f"{arch}.rope.dimension_count"])
            self.theta = float(m[f"{arch}.rope.freq_base"])
            self.n_attn = count["attn"]
            self.n_delta = count["delta"]

            _chk_cancel()
            _emit("kv_cache", 70, f"Allocating {kv_mode.upper()} KV cache ({max_len:,} tokens) & DeltaNet state...")
            self.set_max_len(max_len)
            self.conv_state = torch.zeros(self.n_delta, 1, conv_dim, self.conv_k - 1, device=self.dev, dtype=self.dtype)
            self.rec_state = torch.zeros(self.n_delta, 1, self.lv, self.dk, self.dv, device=self.dev, dtype=torch.float32)
            self._delta_s_conv = torch.empty((1, conv_dim), device=self.dev, dtype=self.dtype)
            self._delta_s_obuf = torch.empty((1, self.lv, self.dv), device=self.dev, dtype=self.dtype)
            self._delta_s_on = torch.empty((1, self.lv * self.dv), device=self.dev, dtype=self.dtype)
            self.ple_conv_state = torch.zeros(1, self.hc_dim, self.ple_conv_state_len, device=self.dev, dtype=self.dtype)
            self.ple_token_hist = torch.full((self.ngram_size - 1,), self.ple_eos_id, dtype=torch.long)

            self.verify_rows = 0
            self.extending = False
            self.fuse = False
            self.last_hc_hidden = None
            self.eos_ids: tuple[int, ...] = ()
            self._eos_idx: torch.Tensor | None = None
            self.plan = SpecPlan()

            self._mtp_head = None
            if load_mtp and n_nextn > 0 and f"blk.{n_layers}.nextn.eh_proj.weight" in gf:
                _chk_cancel()
                _emit("drafter", 78, "Loading built-in GGUF MTP speculative head...")
                self._mtp_head = Qwen4MTPHead.from_gguf(self, gf, n_layers, dense_quant=dense_quant)
            torch.cuda.empty_cache()
            guard.assert_no_spill("qwen4_gguf_load")
            return self
        except BaseException:
            for h in getattr(self, "_gguf_handles", ()):
                try:
                    h.close()
                except Exception:
                    pass
            release_gpu_objects(self)
            raise

    def compile_step(self, on: bool = True):
        self.fuse = on
        return self

    def set_eos_mask(self, eos_ids: tuple[int, ...] = ()):
        self.eos_ids = tuple(int(e) for e in eos_ids)
        self._eos_idx = torch.tensor(self.eos_ids, device=self.dev, dtype=torch.long) if self.eos_ids else None

    def set_max_len(self, max_len: int):
        self.max_len = max_len
        self.kv = None
        self.idx_state = None
        torch.cuda.empty_cache()
        inv = 1.0 / (self.theta ** (torch.arange(0, self.rot, 2, dtype=torch.float32, device=self.dev) / self.rot))
        ang = torch.arange(max_len, device=self.dev, dtype=torch.float32)[:, None] * inv[None]
        emb = torch.cat([ang, ang], -1)
        self.cos = emb.cos().to(self.dtype)
        self.sin = emb.sin().to(self.dtype)
        self.kv = KVStore(self.n_attn, self.nkv, max_len, self.hd, self.kv_mode, self.dev)
        self.idx_state = QSAIndexerState(
            self.n_attn, max_len, self.idx_hd, self.rot, self.idx_cr, self.dev, self.dtype
        )

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        if ids.device.type != "cpu":
            ids = ids.cpu()
        return self.embed_cpu[ids].to(self.dev, non_blocking=False)

    def _ple_embed(self, ids_cpu: torch.Tensor, commit_state: bool = True) -> torch.Tensor:
        out_ids, new_ctx = ple_hash_indices(
            self.ple_token_hist, ids_cpu, self.ple_layer_multipliers,
            self.ple_head_vocab_sizes, self.ple_head_offsets,
            self.ngram_size, self.heads_per_ngram, self.ple_eos_id,
        )
        T = ids_cpu.shape[0]
        if commit_state:
            self.ple_token_hist.copy_(new_ctx)
        else:
            # Verify pass keeps hist rows for each prefix commit(n)
            self._ple_verify_hist = torch.cat([self.ple_token_hist, ids_cpu.long()], dim=0)
        raw = self.ple_table_cpu[out_ids.view(-1)].to(self.dev, non_blocking=False)
        return (raw.float() * self.ple_weight_scale).to(self.dtype).view(T, self.d)

    def _rope(self, x: torch.Tensor, pos_idx: torch.Tensor) -> torch.Tensor:
        cos = self.cos[pos_idx][:, None]
        sin = self.sin[pos_idx][:, None]
        r, p = x[..., :self.rot], x[..., self.rot:]
        h = self.rot // 2
        return torch.cat([r * cos + torch.cat([-r[..., h:], r[..., :h]], -1) * sin, p], -1)

    def snapshot(self):
        return (
            self.rec_state.clone(),
            self.conv_state.clone(),
            self.ple_conv_state.clone(),
            self.ple_token_hist.clone(),
            self.idx_state.snapshot(),
        )

    def restore(self, snap):
        self.rec_state.copy_(snap[0])
        self.conv_state.copy_(snap[1])
        self.ple_conv_state.copy_(snap[2])
        self.ple_token_hist.copy_(snap[3])
        self.idx_state.restore(snap[4])

    def enable_verify(self, rows: int):
        self.verify_rows = rows
        self.rec_hist = torch.empty(self.n_delta, rows, self.lv, self.dk, self.dv, device=self.dev, dtype=torch.float32)
        conv_dim = self.conv_state.shape[2]
        self.conv_full = torch.empty(self.n_delta, 1, conv_dim, self.conv_k - 1 + rows, device=self.dev, dtype=self.dtype)
        self._delta_v_conv = torch.empty((rows, conv_dim), device=self.dev, dtype=self.dtype)
        self._delta_v_obuf = torch.empty((rows, self.lv, self.dv), device=self.dev, dtype=self.dtype)
        self._delta_v_on = torch.empty((rows, self.lv * self.dv), device=self.dev, dtype=self.dtype)
        self.ple_conv_full = torch.empty(1, self.hc_dim, self.ple_conv_state_len + rows, device=self.dev, dtype=self.dtype)
        self._v_idx_k = torch.empty(self.n_attn, rows, self.idx_hd, device=self.dev, dtype=self.dtype)
        self._v_idx_cos = torch.empty(self.n_attn, rows, self.rot, device=self.dev, dtype=self.dtype)
        self._v_idx_sin = torch.empty(self.n_attn, rows, self.rot, device=self.dev, dtype=self.dtype)
        self._v_hc_out = torch.empty(rows, self.hc_dim, device=self.dev, dtype=self.dtype)
        self._attn_layer_indices = [i for i, t in enumerate(self.types) if t == "attn"]
        self._all_idx_kn = (
            torch.stack([self.layers[li]["idx_kn"] for li in self._attn_layer_indices], dim=0).contiguous()
            if self._attn_layer_indices else None
        )
        self.idx_verify_tails = []

    def commit(self, n: torch.Tensor | int):
        ni = int(n)
        self.rec_state.copy_(self.rec_hist[:, ni].unsqueeze(1))
        self.conv_state.copy_(self.conv_full[..., ni + 1 : ni + self.conv_k])
        if self.ple_layers:
            self.ple_conv_state.copy_(self.ple_conv_full[..., ni + 1 : ni + 1 + self.ple_conv_state_len])
            ctx_len = self.ngram_size - 1
            self.ple_token_hist.copy_(self._ple_verify_hist[ni + 1 : ni + 1 + ctx_len])
        if getattr(self, "_graph_verify_pos0", None) is not None:
            p0 = self._graph_verify_pos0
            self._graph_verify_pos0 = None
            if self._all_idx_kn is not None:
                self.idx_state.update_batch(
                    self._v_idx_k[:, :ni + 1], self._v_idx_cos[:, :ni + 1], self._v_idx_sin[:, :ni + 1],
                    self._all_idx_kn, self.eps, p0,
                )
            self.idx_state.cur_len = p0 + ni + 1
        elif hasattr(self, "_idx_pos_start"):
            # Re-align QSA indexer tail from the accepted prefix row n
            pos_end = self._idx_pos_start + ni + 1
            cr = self.idx_cr
            new_tail = pos_end % cr
            if new_tail > 0 and self._idx_verify_raw:
                # Reconstruct exact tail slice for each QSA layer from saved verify keys
                for j, (fk, fcos, fsin, tail0_len, p0) in enumerate(self._idx_verify_raw):
                    off = (pos_end - new_tail) - (p0 - tail0_len)
                    self.idx_state.tail_k[j, :new_tail].copy_(fk[off:off + new_tail])
                    self.idx_state.tail_cos[j, :new_tail].copy_(fcos[off:off + new_tail])
                    self.idx_state.tail_sin[j, :new_tail].copy_(fsin[off:off + new_tail])
            self.idx_state.cur_len = pos_end

    def _run_ple(self, L: dict, hyper: torch.Tensor, ple_emb: torch.Tensor, prefill: bool) -> torch.Tensor:
        T = hyper.shape[0]
        p = L["ple"]
        key_n = _zc_norm_grouped(_qlinear(ple_emb, p["key_proj"]), p["norm_key"], self.hc, self.d, self.eps).view(T, self.hc, self.d)
        val = _qlinear(ple_emb, p["value_proj"])
        q_n = _zc_norm_grouped(hyper, p["norm_query"], self.hc, self.d, self.eps).view(T, self.hc, self.d)
        gate = (key_n.float() * q_n.float()).sum(dim=-1, keepdim=True) / math.sqrt(self.d)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate) * val.float().unsqueeze(-2)).flatten(-2).to(self.dtype)
        gated_n = _zc_norm_grouped(gated, p["norm_conv"], self.hc, self.d, self.eps)

        cw = p["conv1d"]
        xt = gated_n.t().unsqueeze(0)  # (1, hc_dim, T)
        full = torch.cat([self.ple_conv_state, xt], dim=-1)
        if prefill or self.extending:
            self.ple_conv_state.copy_(full[..., -self.ple_conv_state_len:])
            conv_out = F.silu(
                F.conv1d(full.float(), cw.float().unsqueeze(1), None, padding=0, dilation=self.ngram_size, groups=self.hc_dim)[..., -T:]
            ).to(self.dtype)[0].t()
        elif T == 1:
            cwf = cw.float()
            cs = full[0, :, 0].float() * cwf[:, 0] + full[0, :, 3].float() * cwf[:, 1] + full[0, :, 6].float() * cwf[:, 2] + full[0, :, 9].float() * cwf[:, 3]
            self.ple_conv_state.copy_(full[..., 1:])
            conv_out = F.silu(cs).to(self.dtype).unsqueeze(0)
        else:
            self.ple_conv_full[..., :full.shape[-1]].copy_(full)
            conv_out = F.silu(
                F.conv1d(full.float(), cw.float().unsqueeze(1), None, padding=0, dilation=self.ngram_size, groups=self.hc_dim)[..., -T:]
            ).to(self.dtype)[0].t()
        return (hyper.float() + gated.float() + conv_out.float()).to(self.dtype)

    def _run_delta(self, i: int, x: torch.Tensor, prefill: bool) -> torch.Tensor:
        L, j = self.layers[i], self.slot[i]
        T = x.shape[0]
        qkvzb_a = _qlinear(x, L["qkvzb_a"])
        cdim = 2 * self.lk * self.dk + self.lv * self.dv
        vdim = self.lv * self.dv
        mixed, z_flat, b, a = qkvzb_a.split([cdim, vdim, self.lv, self.lv], dim=-1)
        z = z_flat.view(T, self.lv, self.dv)

        if self.fuse and T == 1 and not prefill and not self.extending:
            if self.conv_k == 4 and x.device.type == "cuda" and getattr(self, "_delta_s_conv", None) is not None:
                _q4_conv_silu_kernel[(triton.cdiv(cdim, 128),)](
                    self.conv_state[j], mixed, L["conv"], self.conv_state[j], self._delta_s_conv,
                    cdim, mixed.stride(0), self.conv_k - 1, K=4, T=1, WRITE_CS_INPLACE=True, BLOCK_C=128,
                )
                _q4_delta_rec_tile_kernel[(self.lv, self.dv // 32)](
                    self._delta_s_conv, self.rec_state[j][0], self.rec_state[j][0], self._delta_s_obuf,
                    b, a, L["A_log"], L["dt_bias"], b.stride(0),
                    T=1, LK=self.lk, DK=self.dk, LV=self.lv, DV=self.dv, BV=32,
                    WRITE_HIST=False, INPLACE_S=True, num_warps=4,
                )
                _q4_norm_sigmoid_kernel[(self.lv,)](
                    self._delta_s_obuf, L["norm"], z_flat, self._delta_s_on, z_flat.stride(0),
                    T=1, LV=self.lv, DV=self.dv, eps=self.eps, num_warps=2,
                )
                return _qlinear(self._delta_s_on, L["out"])
            nc, S2, on = _fused("_qwen4_delta_step")(
                self.conv_state[j], mixed, L["conv"], self.rec_state[j][0],
                b, a, L["A_log"], L["dt_bias"], z, L["norm"],
                self.eps, self.lk, self.dk, self.lv, self.dv,
            )
            self.conv_state[j].copy_(nc)
            self.rec_state[j][0].copy_(S2)
            return _qlinear(on, L["out"])

        if self.fuse and 1 < T <= self.verify_rows and not prefill and not self.extending:
            if self.conv_k == 4 and x.device.type == "cuda" and getattr(self, "_delta_v_conv", None) is not None:
                _q4_conv_silu_kernel[(triton.cdiv(cdim, 128),)](
                    self.conv_state[j], mixed, L["conv"], self.conv_full[j, 0], self._delta_v_conv[:T],
                    cdim, mixed.stride(0), self.conv_full.stride(2), K=4, T=T, WRITE_CS_INPLACE=False, BLOCK_C=128,
                )
                _q4_delta_rec_tile_kernel[(self.lv, self.dv // 32)](
                    self._delta_v_conv[:T], self.rec_state[j][0], self.rec_hist[j], self._delta_v_obuf[:T],
                    b, a, L["A_log"], L["dt_bias"], b.stride(0),
                    T=T, LK=self.lk, DK=self.dk, LV=self.lv, DV=self.dv, BV=32,
                    WRITE_HIST=True, INPLACE_S=False, num_warps=4,
                )
                _q4_norm_sigmoid_kernel[(T * self.lv,)](
                    self._delta_v_obuf[:T], L["norm"], z_flat, self._delta_v_on[:T], z_flat.stride(0),
                    T=T, LV=self.lv, DV=self.dv, eps=self.eps, num_warps=2,
                )
                return _qlinear(self._delta_v_on[:T], L["out"])
            full, hist, on = _fused("_qwen4_delta_verify")(
                self.conv_state[j], mixed, L["conv"], self.rec_state[j][0],
                b, a, L["A_log"], L["dt_bias"], z, L["norm"],
                self.eps, self.lk, self.dk, self.lv, self.dv,
            )
            self.conv_full[j, ..., :full.shape[-1]].copy_(full)
            self.rec_hist[j, :T].copy_(hist)
            return _qlinear(on, L["out"])

        mt = mixed.t()[None]
        if prefill or (self.extending and T > 1):
            if self.extending and not prefill:
                full = torch.cat([self.conv_state[j], mt], -1).to(L["conv"].dtype)
                self.conv_state[j].copy_(full[..., -(self.conv_k - 1):])
                conv = F.silu(F.conv1d(full.float(), L["conv"].float().unsqueeze(1), None, padding=0, groups=full.shape[1])[..., -T:]).to(mt.dtype)
            else:
                padded = F.pad(mt, (self.conv_k - 1, 0))
                self.conv_state[j].copy_(padded[..., -(self.conv_k - 1):])
                conv = F.silu(F.conv1d(padded.float(), L["conv"].float().unsqueeze(1), None, padding=0, groups=padded.shape[1])).to(mt.dtype)
        else:
            full = torch.cat([self.conv_state[j], mt], -1).to(L["conv"].dtype)
            if T == 1:
                self.conv_state[j].copy_(full[..., 1:])
            else:
                self.conv_full[j, ..., :full.shape[-1]].copy_(full)
            conv = F.silu(F.conv1d(full.float(), L["conv"].float().unsqueeze(1), None, padding=0, groups=full.shape[1])[..., -T:]).to(mt.dtype)

        q, k, v = conv[0].t().split([self.lk * self.dk, self.lk * self.dk, vdim], -1)
        q, k, v = q.reshape(T, self.lk, self.dk), k.reshape(T, self.lk, self.dk), v.reshape(T, self.lv, self.dv)
        beta = b.sigmoid().float()
        g = -L["A_log"].float().exp() * F.softplus(a.float() + L["dt_bias"])

        if prefill or (self.extending and T > 1):
            if mixed.device.type == "cuda" and self.dv % 32 == 0:
                o, s = _q4_chunk_delta_prefill(
                    q, k, v, g, beta,
                    initial_state=None if prefill else self.rec_state[j],
                )
            else:
                from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
                o, s = torch_chunk_gated_delta_rule(
                    q[None], k[None], v[None], g=g[None], beta=beta[None],
                    initial_state=None if prefill else self.rec_state[j],
                    output_final_state=True, use_qk_l2norm_in_kernel=True,
                )
                o = o[0]
            self.rec_state[j].copy_(s)
        else:
            r = self.lv // self.lk
            qa = q.repeat_interleave(r, 1).float()
            ka = k.repeat_interleave(r, 1).float()
            qa = qa * torch.rsqrt((qa * qa).sum(-1, keepdim=True) + 1e-6) / (self.dk ** 0.5)
            ka = ka * torch.rsqrt((ka * ka).sum(-1, keepdim=True) + 1e-6)
            S = self.rec_state[j][0]
            vf = v.float()
            hist, outs = [], []
            for t in range(T):
                S = S * g[t].exp()[:, None, None]
                delta = (vf[t] - (S * ka[t][..., None]).sum(-2)) * beta[t][:, None]
                S = S + ka[t][..., None] * delta[:, None, :]
                if T > 1:
                    hist.append(S)
                outs.append((S * qa[t][..., None]).sum(-2))
            if T == 1:
                self.rec_state[j][0].copy_(S)
            else:
                self.rec_hist[j, :T].copy_(torch.stack(hist))
            o = torch.stack(outs).to(self.dtype)

        of = o.reshape(-1, self.dv).float()
        on = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + self.eps)).to(self.dtype)
        on = (L["norm"] * on).float() * torch.sigmoid(z.reshape(-1, self.dv).float())
        return _qlinear(on.to(self.dtype).reshape(T, vdim), L["out"])

    def _run_qsa(self, i: int, x: torch.Tensor, pos_idx: torch.Tensor, mask: torch.Tensor | None, prefill: bool) -> torch.Tensor:
        L, j = self.layers[i], self.slot[i]
        T = x.shape[0]
        qkvi = _qlinear(x, L["qkvi"])
        q_tot = 2 * self.nh * self.hd
        k_tot = self.nkv * self.hd
        v_tot = self.nkv * self.hd
        qg_raw, k_raw, v_raw, idx_qk = qkvi.split([q_tot, k_tot, v_tot, (self.idx_nh + self.idx_nkv) * self.idx_hd], dim=-1)

        qg = qg_raw.view(T, self.nh, 2 * self.hd)
        q, gate = qg.chunk(2, dim=-1)
        gate = gate.reshape(T, -1)
        k = k_raw.view(T, self.nkv, self.hd)
        v = v_raw.view(T, self.nkv, self.hd)

        q = self._rope(_zc_norm(q, L["qn"], self.eps), pos_idx).transpose(0, 1)  # (nh, T, hd)
        k = self._rope(_zc_norm(k, L["kn"], self.eps), pos_idx)                   # (T, nkv, hd)

        # Write KVStore
        self.kv.write(j, pos_idx, k, v)

        # QSA Indexer projections + group update
        q_idx_raw, k_idx_raw = idx_qk.split([self.idx_nh * self.idx_hd, self.idx_nkv * self.idx_hd], dim=-1)
        q_idx = self._rope(_zc_norm(q_idx_raw.view(T, self.idx_nh, self.idx_hd), L["idx_qn"], self.eps), pos_idx)
        k_idx_raw = k_idx_raw.view(T, self.idx_hd)

        p0 = int(pos_idx[0])
        cos_p = self.cos[pos_idx]
        sin_p = self.sin[pos_idx]
        is_verify = (not prefill) and (not self.extending) and T > 1
        if is_verify:
            tail0_len = p0 % self.idx_cr
            fk = torch.cat([self.idx_state.tail_k[j, :tail0_len], k_idx_raw], dim=0) if tail0_len > 0 else k_idx_raw
            fcos = torch.cat([self.idx_state.tail_cos[j, :tail0_len], cos_p], dim=0) if tail0_len > 0 else cos_p
            fsin = torch.cat([self.idx_state.tail_sin[j, :tail0_len], sin_p], dim=0) if tail0_len > 0 else sin_p
            self._idx_verify_raw.append((fk, fcos, fsin, tail0_len, p0))

        self.idx_state.update(j, k_idx_raw, cos_p, sin_p, L["idx_kn"], self.eps, p0, commit_state=not is_verify)

        end_pos = int(pos_idx[-1]) + 1
        scale = self.hd ** -0.5
        if end_pos <= self.idx_budget:
            if prefill or self.extending:
                kd, vd = self.kv.dense(j, end_pos)
                m = mask[..., :end_pos] if mask is not None else None
                out = F.scaled_dot_product_attention(q[None], kd[None], vd[None], attn_mask=m, is_causal=(m is None), enable_gqa=True, scale=scale)[0]
            else:
                out = self.kv.attend(j, q, pos_idx[:1], scale)
        else:
            # Vectorized batched top-512 groups + tail selection across all T query rows
            sel_idx = select_qsa_indices(q_idx, self.idx_state.k_comp[j], pos_idx, self.idx_budget, self.idx_cr)
            out = qsa_attend_sparse(self.kv, j, q, sel_idx, scale)

        out = out.transpose(0, 1).reshape(T, -1).float() * torch.sigmoid(gate.float())
        return _qlinear(out.to(self.dtype), L["o"])

    def _run_qsa_step(
        self,
        i: int,
        x: torch.Tensor,
        pos_idx: torch.Tensor,
        g_idx: torch.Tensor,
        tail_slot: torch.Tensor,
        max_cg_cap: int,
        commit_group: bool,
        is_sparse: bool,
    ) -> torch.Tensor:
        """CUDA-graph-safe T=1 QSA layer step."""
        L, j = self.layers[i], self.slot[i]
        qkvi = _qlinear(x, L["qkvi"])
        q_tot = 2 * self.nh * self.hd
        k_tot = self.nkv * self.hd
        v_tot = self.nkv * self.hd
        qg_raw, k_raw, v_raw, idx_qk = qkvi.split([q_tot, k_tot, v_tot, (self.idx_nh + self.idx_nkv) * self.idx_hd], dim=-1)

        q, gate = qg_raw.view(1, self.nh, 2 * self.hd).chunk(2, dim=-1)
        gate = gate.reshape(1, -1)
        k = k_raw.view(1, self.nkv, self.hd)
        v = v_raw.view(1, self.nkv, self.hd)

        q = self._rope(_zc_norm(q, L["qn"], self.eps), pos_idx).transpose(0, 1)
        k = self._rope(_zc_norm(k, L["kn"], self.eps), pos_idx)
        self.kv.write(j, pos_idx, k, v)

        q_idx_raw, k_idx_raw = idx_qk.split([self.idx_nh * self.idx_hd, self.idx_nkv * self.idx_hd], dim=-1)
        q_idx = self._rope(_zc_norm(q_idx_raw.view(1, self.idx_nh, self.idx_hd), L["idx_qn"], self.eps), pos_idx)
        k_idx_raw = k_idx_raw.view(1, self.idx_hd)

        if commit_group:
            gk = torch.cat([self.idx_state.tail_k[j, :self.idx_cr - 1], k_idx_raw], dim=0)
            km = _zc_norm(gk.float().mean(dim=0, keepdim=True).to(k_idx_raw.dtype), L["idx_kn"], self.eps)
            c0 = self.idx_state.tail_cos[j, 0:1]
            s0 = self.idx_state.tail_sin[j, 0:1]
            r, p = km[..., :self.rot], km[..., self.rot:]
            h = self.rot // 2
            kr = torch.cat([r * c0 + torch.cat([-r[..., h:], r[..., :h]], -1) * s0, p], -1)
            self.idx_state.k_comp[j].index_copy_(0, g_idx, kr)
        else:
            self.idx_state.tail_k[j].index_copy_(0, tail_slot, k_idx_raw)
            self.idx_state.tail_cos[j].index_copy_(0, tail_slot, self.cos[pos_idx])
            self.idx_state.tail_sin[j].index_copy_(0, tail_slot, self.sin[pos_idx])

        scale = self.hd ** -0.5
        if is_sparse:
            sel_idx = select_qsa_indices_static(
                q_idx, self.idx_state.k_comp[j, :max_cg_cap], pos_idx, self.idx_budget, self.idx_cr
            )
            out = qsa_attend_sparse(self.kv, j, q, sel_idx, scale)
        else:
            out = self.kv.attend(j, q, pos_idx, scale)

        out = out.transpose(0, 1).reshape(1, -1).float() * torch.sigmoid(gate.float())
        return _qlinear(out.to(self.dtype), L["o"])

    def _run_qsa_verify_graph(
        self,
        i: int,
        x: torch.Tensor,
        pos_idx: torch.Tensor,
        g_base: torch.Tensor,
        tail0_len: int,
        max_cg_cap: int,
        is_sparse: bool,
    ) -> torch.Tensor:
        """CUDA-graph-safe T=k+1 QSA verify step (records indexer keys cleanly for commit)."""
        L, j = self.layers[i], self.slot[i]
        T = x.shape[0]
        qkvi = _qlinear(x, L["qkvi"])
        q_tot = 2 * self.nh * self.hd
        k_tot = self.nkv * self.hd
        v_tot = self.nkv * self.hd
        qg_raw, k_raw, v_raw, idx_qk = qkvi.split([q_tot, k_tot, v_tot, (self.idx_nh + self.idx_nkv) * self.idx_hd], dim=-1)

        q, gate = qg_raw.view(T, self.nh, 2 * self.hd).chunk(2, dim=-1)
        gate = gate.reshape(T, -1)
        k = k_raw.view(T, self.nkv, self.hd)
        v = v_raw.view(T, self.nkv, self.hd)

        q = self._rope(_zc_norm(q, L["qn"], self.eps), pos_idx).transpose(0, 1)
        k = self._rope(_zc_norm(k, L["kn"], self.eps), pos_idx)
        self.kv.write(j, pos_idx, k, v)

        q_idx_raw, k_idx_raw = idx_qk.split([self.idx_nh * self.idx_hd, self.idx_nkv * self.idx_hd], dim=-1)
        q_idx = self._rope(_zc_norm(q_idx_raw.view(T, self.idx_nh, self.idx_hd), L["idx_qn"], self.eps), pos_idx)
        k_idx_flat = k_idx_raw.view(T, self.idx_hd)
        cos_p, sin_p = self.cos[pos_idx], self.sin[pos_idx]
        self._v_idx_k[j, :T].copy_(k_idx_flat)
        self._v_idx_cos[j, :T].copy_(cos_p)
        self._v_idx_sin[j, :T].copy_(sin_p)

        scale = self.hd ** -0.5
        if is_sparse:
            n_new = (tail0_len + T) // self.idx_cr
            kr_new = None
            if n_new > 0:
                fk = torch.cat([self.idx_state.tail_k[j, :tail0_len], k_idx_flat], dim=0) if tail0_len > 0 else k_idx_flat
                fcos = torch.cat([self.idx_state.tail_cos[j, :tail0_len], cos_p], dim=0) if tail0_len > 0 else cos_p
                fsin = torch.cat([self.idx_state.tail_sin[j, :tail0_len], sin_p], dim=0) if tail0_len > 0 else sin_p
                gk = fk[:n_new * self.idx_cr].view(n_new, self.idx_cr, self.idx_hd)
                km = _zc_norm(gk.float().mean(dim=1).to(k_idx_flat.dtype), L["idx_kn"], self.eps)
                c0 = fcos[:n_new * self.idx_cr:self.idx_cr]
                s0 = fsin[:n_new * self.idx_cr:self.idx_cr]
                r, p_tail = km[..., :self.rot], km[..., self.rot:]
                h = self.rot // 2
                kr_new = torch.cat([r * c0 + torch.cat([-r[..., h:], r[..., :h]], -1) * s0, p_tail], -1)
            sel_idx = select_qsa_indices_verify_static(
                q_idx, self.idx_state.k_comp[j, :max_cg_cap], kr_new, pos_idx, g_base, self.idx_budget, self.idx_cr, T
            )
            out = qsa_attend_sparse(self.kv, j, q, sel_idx, scale)
        else:
            out = self.kv.attend(j, q, pos_idx[:1], scale)

        out = out.transpose(0, 1).reshape(T, -1).float() * torch.sigmoid(gate.float())
        return _qlinear(out.to(self.dtype), L["o"])

    def forward_gpu_verify(
        self,
        emb: torch.Tensor,
        ple_emb: torch.Tensor | None,
        pos_idx: torch.Tensor,
        g_base: torch.Tensor,
        tail0_len: int,
        max_cg_cap: int,
        is_sparse: bool,
    ) -> torch.Tensor:
        """CUDA-graph-safe T=k+1 verify pass writing `_v_hc_out[:T]` and returning logits."""
        T = emb.shape[0]
        hyper = emb.unsqueeze(1).expand(-1, self.hc, -1).reshape(T, self.hc_dim).contiguous()
        for i, L in enumerate(self.layers):
            if i in self.ple_layers:
                hyper = self._run_ple(L, hyper, ple_emb, prefill=False)
            mixed, inj = _hc_mix(
                hyper, L["attn_hc"]["norm"], L["attn_hc"]["down_inj"], L["attn_hc"]["up"],
                self.hc, self.d, self.hc_lr, self.eps,
            )
            if L["type"] == "delta":
                attn_out = self._run_delta(i, mixed, prefill=False)
            else:
                attn_out = self._run_qsa_verify_graph(i, mixed, pos_idx, g_base, tail0_len, max_cg_cap, is_sparse)
            hyper = _hc_combine(hyper, attn_out, inj, self.hc, self.d)

            mixed, inj = _hc_mix(
                hyper, L["mlp_hc"]["norm"], L["mlp_hc"]["down_inj"], L["mlp_hc"]["up"],
                self.hc, self.d, self.hc_lr, self.eps,
            )
            mlp_out = self._run_moe(L, mixed)
            hyper = _hc_combine(hyper, mlp_out, inj, self.hc, self.d)

        self._v_hc_out[:T].copy_(hyper)
        y = _hc_mix_only(
            hyper, self.hc_mixer["norm"], self.hc_mixer["down"], self.hc_mixer["up"],
            self.hc, self.d, self.eps,
        )
        return _qlinear(y, self.lm_head)

    def _run_moe(self, L: dict, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[0]
        # Shared expert fused [gate, up, gate_scalar]
        sh = _qlinear(x, L["sh_gu_g"])
        sg, su, sgate = sh.split([self.moe_i, self.moe_i, 1], dim=-1)
        sh_act = (F.silu(sg.float()) * su.float()).to(self.dtype)
        sh_out = (_qlinear(sh_act, L["sh_down"]).float() * torch.sigmoid(sgate.float())).to(self.dtype)

        # Routed experts (softmax -> topk -> renormalize)
        r_logits = F.linear(x, L["router"])
        r_probs = F.softmax(r_logits.float(), dim=-1)
        top_w, top_ids = torch.topk(r_probs, self.moe_topk, dim=-1)
        if self.norm_topk_prob:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        top_w = top_w.to(self.dtype)

        w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2 = L["experts"]
        exp_out = moe_nvfp4_modelopt(x, top_ids, top_w, w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2)
        return (exp_out.float() + sh_out.float()).to(self.dtype)

    def forward(
        self,
        ids: torch.Tensor,
        pos_idx: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_logits: bool | str = True,
    ):
        T = ids.shape[0]
        prefill = T > 1 and not self.extending and (T > self.verify_rows or self.verify_rows == 0)
        is_verify = (not prefill) and (not self.extending) and T > 1
        if is_verify:
            self._idx_pos_start = int(pos_idx[0])
            self._idx_verify_raw = []

        ids_cpu = ids.cpu() if ids.device.type != "cpu" else ids
        emb = self.embed_cpu[ids_cpu].to(self.dev, non_blocking=False)
        hyper = emb.unsqueeze(1).expand(-1, self.hc, -1).reshape(T, self.hc_dim).contiguous()

        ple_emb = None
        if self.ple_layers:
            ple_emb = self._ple_embed(ids_cpu, commit_state=not is_verify)

        for i, L in enumerate(self.layers):
            if i in self.ple_layers:
                hyper = self._run_ple(L, hyper, ple_emb, prefill)
            mixed, inj = _hc_mix(
                hyper, L["attn_hc"]["norm"], L["attn_hc"]["down_inj"], L["attn_hc"]["up"],
                self.hc, self.d, self.hc_lr, self.eps,
            )
            if L["type"] == "delta":
                attn_out = self._run_delta(i, mixed, prefill)
            else:
                attn_out = self._run_qsa(i, mixed, pos_idx, mask, prefill)
            hyper = _hc_combine(hyper, attn_out, inj, self.hc, self.d)

            mixed, inj = _hc_mix(
                hyper, L["mlp_hc"]["norm"], L["mlp_hc"]["down_inj"], L["mlp_hc"]["up"],
                self.hc, self.d, self.hc_lr, self.eps,
            )
            mlp_out = self._run_moe(L, mixed)
            hyper = _hc_combine(hyper, mlp_out, inj, self.hc, self.d)

        self.last_hc_hidden = hyper
        if not return_logits:
            return None
        if return_logits == "last":
            hyper = hyper[-1:]
        y = _hc_mix_only(
            hyper, self.hc_mixer["norm"], self.hc_mixer["down"], self.hc_mixer["up"],
            self.hc, self.d, self.eps,
        )
        return _qlinear(y, self.lm_head)

    def prefill_chunked(self, ids: torch.Tensor, start: int = 0, chunk: int = 512, logits_rows: int = 1):
        T = ids.shape[0]
        if start == 0:
            self.conv_state.zero_()
            self.rec_state.zero_()
            self.ple_conv_state.zero_()
            self.ple_token_hist.fill_(self.ple_eos_id)
            self.idx_state.zero_()
        keep = []
        ar = torch.arange(self.max_len, device=self.dev)
        self.extending = True
        try:
            first_kept = T - logits_rows
            for s0 in range(0, T, chunk):
                s1 = min(T, s0 + chunk)
                end_pos = start + s1
                pos = torch.arange(start + s0, end_pos, device=self.dev)
                if end_pos > self.idx_budget or (start == 0 and s0 == 0 and T > 1):
                    mask = None
                else:
                    mask = torch.where(ar[:end_pos][None, :] <= pos[:, None], 0.0, float("-inf")).to(self.dtype)[None, None]
                if s1 <= first_kept:
                    self.forward(ids[s0:s1], pos, mask, return_logits=False)
                elif logits_rows == 1 and s1 == T:
                    keep.append(self.forward(ids[s0:s1], pos, mask, return_logits="last"))
                else:
                    lg = self.forward(ids[s0:s1], pos, mask, return_logits=True)
                    keep.append(lg[max(0, first_kept - s0):])
                    del lg
                del mask
        finally:
            self.extending = False
        return torch.cat(keep)

    def greedy(self, logits: torch.Tensor) -> torch.Tensor:
        if self._eos_idx is not None:
            logits = logits.clone()
            logits[..., self._eos_idx] = float("-inf")
        return logits.argmax(-1)

    def forward_gpu_step(
        self,
        emb: torch.Tensor,
        ple_emb: torch.Tensor | None,
        pos_idx: torch.Tensor,
        g_idx: torch.Tensor,
        tail_slot: torch.Tensor,
        max_cg_cap: int,
        commit_group: bool,
        is_sparse: bool,
    ) -> torch.Tensor:
        """1-token CUDA-graph-safe forward pass taking GPU `emb` & `ple_emb` -> greedy logits (1, V)."""
        hyper = emb.unsqueeze(1).expand(-1, self.hc, -1).reshape(1, self.hc_dim).contiguous()
        for i, L in enumerate(self.layers):
            if i in self.ple_layers:
                hyper = self._run_ple(L, hyper, ple_emb, prefill=False)
            mixed, inj = _hc_mix(
                hyper, L["attn_hc"]["norm"], L["attn_hc"]["down_inj"], L["attn_hc"]["up"],
                self.hc, self.d, self.hc_lr, self.eps,
            )
            if L["type"] == "delta":
                attn_out = self._run_delta(i, mixed, prefill=False)
            else:
                attn_out = self._run_qsa_step(
                    i, mixed, pos_idx, g_idx, tail_slot, max_cg_cap, commit_group, is_sparse
                )
            hyper = _hc_combine(hyper, attn_out, inj, self.hc, self.d)

            mixed, inj = _hc_mix(
                hyper, L["mlp_hc"]["norm"], L["mlp_hc"]["down_inj"], L["mlp_hc"]["up"],
                self.hc, self.d, self.hc_lr, self.eps,
            )
            mlp_out = self._run_moe(L, mixed)
            hyper = _hc_combine(hyper, mlp_out, inj, self.hc, self.d)

        if getattr(self, "_v_hc_out", None) is not None:
            self._v_hc_out[:1].copy_(hyper)
        y = _hc_mix_only(
            hyper, self.hc_mixer["norm"], self.hc_mixer["down"], self.hc_mixer["up"],
            self.hc, self.d, self.eps,
        )
        return _qlinear(y, self.lm_head)

    def make_step(self, prompt_len: int, first_token: int, cuda_graph: bool = True):
        """Return (step_fn, reset_fn, buf) compatible with Engine._gen_plain (with optional CUDA Graphs)."""
        buf = {
            "tok": torch.tensor([first_token], dtype=torch.long, device=self.dev),
            "pos": torch.tensor([prompt_len], dtype=torch.long, device=self.dev),
            "emb": torch.empty((1, self.d), dtype=self.dtype, device=self.dev),
            "ple_emb": torch.empty((1, self.d), dtype=self.dtype, device=self.dev) if self.ple_layers else None,
            "g_idx": torch.tensor([prompt_len // self.idx_cr], dtype=torch.long, device=self.dev),
            "tail_slot": torch.tensor([prompt_len % self.idx_cr], dtype=torch.long, device=self.dev),
        }
        state = {"pos": prompt_len, "tok": int(first_token), "graphs": {}, "pool": None}
        ar = torch.arange(self.max_len, device=self.dev)

        def reset():
            state["pos"] = prompt_len
            state["tok"] = int(first_token)
            buf["tok"].fill_(first_token)
            buf["pos"].fill_(prompt_len)

        def _get_graph(commit_group: bool, is_sparse: bool, cap: int):
            key = (commit_group, is_sparse, cap)
            if key not in state["graphs"]:
                snap = self.snapshot()
                warm = torch.cuda.Stream()
                warm.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warm):
                    for _ in range(2):
                        self.restore(snap)
                        lg = self.forward_gpu_step(
                            buf["emb"], buf["ple_emb"], buf["pos"], buf["g_idx"], buf["tail_slot"],
                            cap, commit_group, is_sparse,
                        )
                        buf["tok"].copy_(self.greedy(lg[-1:]))
                torch.cuda.current_stream().wait_stream(warm)
                self.restore(snap)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=state["pool"]):
                    lg = self.forward_gpu_step(
                        buf["emb"], buf["ple_emb"], buf["pos"], buf["g_idx"], buf["tail_slot"],
                        cap, commit_group, is_sparse,
                    )
                    buf["tok"].copy_(self.greedy(lg[-1:]))
                if state["pool"] is None:
                    state["pool"] = g.pool()
                state["graphs"][key] = g
                self.restore(snap)
            return state["graphs"][key]

        def step():
            p = state["pos"]
            t_id = state["tok"]
            tok_cpu = torch.tensor([t_id], dtype=torch.long)
            if cuda_graph and self.dev.type == "cuda":
                buf["emb"].copy_(self.embed_cpu[t_id:t_id + 1].to(self.dev, non_blocking=False))
                if self.ple_layers:
                    buf["ple_emb"].copy_(self._ple_embed(tok_cpu, commit_state=True))
                buf["pos"].fill_(p)
                buf["g_idx"].fill_(p // self.idx_cr)
                buf["tail_slot"].fill_(p % self.idx_cr)
                is_sparse = (p + 1) > self.idx_budget
                commit_group = (p % self.idx_cr) == (self.idx_cr - 1)
                cap = min(
                    self.idx_state.max_groups,
                    triton.next_power_of_2(max(self.idx_budget // self.idx_cr, p // self.idx_cr + 64)),
                ) if is_sparse else (self.idx_budget // self.idx_cr)
                g = _get_graph(commit_group, is_sparse, cap)
                g.replay()
                state["tok"] = int(buf["tok"].item())
                state["pos"] = p + 1
                return

            buf["pos"].fill_(p)
            mask = torch.where(ar[None, :] <= buf["pos"][:, None], 0.0, float("-inf")).to(self.dtype)[None, None]
            lg = self.forward(buf["tok"], buf["pos"], mask, return_logits=True)
            nxt = self.greedy(lg[-1:])
            buf["tok"].copy_(nxt)
            state["tok"] = int(nxt.item())
            state["pos"] = p + 1

        return step, reset, buf


# ==================================================================================================
# 6. Qwen4MTPHead & Speculative Runner
# ==================================================================================================

class Qwen4MTPHead:
    """1-layer MTP speculative draft head for Qwen4-35B-A3B (BF16 experts quantized to NVFP4 on load)."""

    def __init__(self, dec: Qwen4MoeDecoder, raw_mtp: dict[str, torch.Tensor], dense_quant: str = "bf16"):
        self.dec = dec
        def take(key: str) -> torch.Tensor:
            return raw_mtp.pop(key).to(device=dec.dev, dtype=dec.dtype).contiguous()

        self.pre_e_norm = take("pre_fc_norm_embedding.weight")
        self.pre_h_norm = take("pre_fc_norm_hidden.weight")
        self.fc_emb = _pack_dense(take("fc_embedding.weight"), dense_quant)
        self.fc_hid = _pack_dense(take("fc_hidden.weight"), dense_quant)

        self.hc_mixer = {
            "norm": take("hyper_connection_mixer.hc_norm.weight"),
            "down": _pack_dense(take("hyper_connection_mixer.input_mix_weight_down.weight"), dense_quant),
            "up": _pack_dense(take("hyper_connection_mixer.input_mix_weight_up.weight"), dense_quant),
        }

        def pop_hc(prefix: str):
            norm = take(f"{prefix}.hc_norm.weight")
            down = raw_mtp.pop(f"{prefix}.input_mix_weight_down.weight").to(device=dec.dev, dtype=dec.dtype)
            inj = raw_mtp.pop(f"{prefix}.block_inject_weight.weight").to(device=dec.dev, dtype=dec.dtype)
            up = take(f"{prefix}.input_mix_weight_up.weight")
            return {"norm": norm, "down_inj": _pack_dense(torch.cat([down, inj], dim=0), dense_quant), "up": _pack_dense(up, dense_quant)}

        p = "layers.0"
        self.attn_hc = pop_hc(f"{p}.attn_hyper_connection")
        self.mlp_hc = pop_hc(f"{p}.mlp_hyper_connection")

        sa = f"{p}.self_attn"
        self.qkvi = _pack_dense(torch.cat([
            raw_mtp.pop(f"{sa}.q_proj.weight").to(device=dec.dev, dtype=dec.dtype),
            raw_mtp.pop(f"{sa}.k_proj.weight").to(device=dec.dev, dtype=dec.dtype),
            raw_mtp.pop(f"{sa}.v_proj.weight").to(device=dec.dev, dtype=dec.dtype),
            raw_mtp.pop(f"{sa}.indexer.index_qk_proj.weight").to(device=dec.dev, dtype=dec.dtype),
        ], dim=0), dense_quant)
        self.o_proj = _pack_dense(take(f"{sa}.o_proj.weight"), dense_quant)
        self.qn = take(f"{sa}.q_norm.weight")
        self.kn = take(f"{sa}.k_norm.weight")
        self.idx_qn = take(f"{sa}.indexer.q_layernorm.weight")
        self.idx_kn = take(f"{sa}.indexer.k_layernorm.weight")

        self.router = take(f"{p}.mlp.gate.weight")
        self.sh_gu_g = _pack_dense(torch.cat([
            raw_mtp.pop(f"{p}.mlp.shared_expert.gate_proj.weight").to(device=dec.dev, dtype=dec.dtype),
            raw_mtp.pop(f"{p}.mlp.shared_expert.up_proj.weight").to(device=dec.dev, dtype=dec.dtype),
            raw_mtp.pop(f"{p}.mlp.shared_expert_gate.weight").to(device=dec.dev, dtype=dec.dtype),
        ], dim=0), dense_quant)
        self.sh_down = _pack_dense(take(f"{p}.mlp.shared_expert.down_proj.weight"), dense_quant)

        gu_bf16 = raw_mtp.pop(f"{p}.mlp.experts.gate_up_proj")
        dn_bf16 = raw_mtp.pop(f"{p}.mlp.experts.down_proj")
        self.experts = quantize_bf16_experts_to_nvfp4(gu_bf16, dn_bf16, device=dec.dev)
        del gu_bf16, dn_bf16

        self.kv = KVStore(1, dec.nkv, dec.max_len, dec.hd, dec.kv_mode, dec.dev)
        self.idx_state = QSAIndexerState(1, dec.max_len, dec.idx_hd, dec.rot, dec.idx_cr, dec.dev, dec.dtype)
        self._ar_pos = torch.arange(dec.max_len, device=dec.dev, dtype=torch.long)
        self._g_emb = torch.empty((8, dec.d), dtype=dec.dtype, device=dec.dev)
        self._g_h = torch.empty((8, dec.hc_dim), dtype=dec.dtype, device=dec.dev)
        self._g_pos = torch.empty((8,), dtype=torch.long, device=dec.dev)
        self._g_idx = torch.empty((1,), dtype=torch.long, device=dec.dev)
        self._g_tail = torch.empty((1,), dtype=torch.long, device=dec.dev)
        self._g_base = torch.empty((1,), dtype=torch.long, device=dec.dev)
        self._g_out_tok = torch.empty((1,), dtype=torch.long, device=dec.dev)
        self._g_out_h = torch.empty((1, dec.hc_dim), dtype=dec.dtype, device=dec.dev)
        self._v_idx_k = torch.empty((8, dec.idx_hd), dtype=dec.dtype, device=dec.dev)
        self._v_idx_cos = torch.empty((8, dec.rot), dtype=dec.dtype, device=dec.dev)
        self._v_idx_sin = torch.empty((8, dec.rot), dtype=dec.dtype, device=dec.dev)
        self._d_graphs: dict = {}
        self._d_pool = None

    @classmethod
    def from_gguf(cls, dec: Qwen4MoeDecoder, gf: GGUFFile, block_idx: int, dense_quant: str = "fp8_row") -> "Qwen4MTPHead":
        """Load built-in Qwen4 MTP layer from GGUF blk.<block_idx>.* tensors."""
        self = cls.__new__(cls)
        self.dec = dec
        p = f"blk.{block_idx}"

        def r_gpu(name: str) -> torch.Tensor:
            return gf.read_tensor(name, device=dec.dev, dtype=dec.dtype).contiguous()

        def r_zc_norm(name: str) -> torch.Tensor:
            return (gf.read_tensor(name, device=dec.dev, dtype=torch.float32) - 1.0).to(dec.dtype).contiguous()

        def r_hc(prefix: str) -> dict:
            return {
                "norm": r_zc_norm(f"{prefix}_norm.weight"),
                "down_inj": _pack_dense(r_gpu(f"{prefix}_down_inject.weight"), dense_quant),
                "up": _pack_dense(r_gpu(f"{prefix}_up.weight"), dense_quant),
            }

        self.pre_e_norm = r_zc_norm(f"{p}.nextn.enorm.weight")
        self.pre_h_norm = r_zc_norm(f"{p}.nextn.hnorm.weight")
        eh = r_gpu(f"{p}.nextn.eh_proj.weight")
        self.fc_emb = _pack_dense(eh[:, :dec.d], dense_quant)
        self.fc_hid = _pack_dense(eh[:, dec.d:], dense_quant)
        del eh

        self.hc_mixer = {
            "norm": r_zc_norm(f"{p}.nextn.hc_head_norm.weight"),
            "down": _pack_dense(r_gpu(f"{p}.nextn.hc_head_down.weight"), dense_quant),
            "up": _pack_dense(r_gpu(f"{p}.nextn.hc_head_up.weight"), dense_quant),
        }

        self.attn_hc = r_hc(f"{p}.hc_attn")
        self.mlp_hc = r_hc(f"{p}.hc_ffn")

        self.qkvi = _pack_dense(torch.cat([
            r_gpu(f"{p}.attn_q.weight"),
            r_gpu(f"{p}.attn_k.weight"),
            r_gpu(f"{p}.attn_v.weight"),
            r_gpu(f"{p}.indexer.q_proj.weight"),
            r_gpu(f"{p}.indexer.k_proj.weight"),
        ], dim=0), dense_quant)
        self.o_proj = _pack_dense(r_gpu(f"{p}.attn_output.weight"), dense_quant)
        self.qn = r_zc_norm(f"{p}.attn_q_norm.weight")
        self.kn = r_zc_norm(f"{p}.attn_k_norm.weight")
        self.idx_qn = r_zc_norm(f"{p}.indexer.q_norm.weight")
        self.idx_kn = r_zc_norm(f"{p}.indexer.k_norm.weight")

        self.router = r_gpu(f"{p}.ffn_gate_inp.weight")
        self.sh_gu_g = _pack_dense(torch.cat([
            r_gpu(f"{p}.ffn_gate_shexp.weight"),
            r_gpu(f"{p}.ffn_up_shexp.weight"),
            r_gpu(f"{p}.ffn_gate_inp_shexp.weight").view(1, -1),
        ], dim=0), dense_quant)
        self.sh_down = _pack_dense(r_gpu(f"{p}.ffn_down_shexp.weight"), dense_quant)

        self.experts = quantize_gguf_experts_to_nvfp4(
            gf, f"{p}.ffn_gate_exps.weight", f"{p}.ffn_up_exps.weight", f"{p}.ffn_down_exps.weight",
            device=dec.dev, chunk_size=16,
        )

        self.kv = KVStore(1, dec.nkv, dec.max_len, dec.hd, dec.kv_mode, dec.dev)
        self.idx_state = QSAIndexerState(1, dec.max_len, dec.idx_hd, dec.rot, dec.idx_cr, dec.dev, dec.dtype)
        self._ar_pos = torch.arange(dec.max_len, device=dec.dev, dtype=torch.long)
        self._g_emb = torch.empty((8, dec.d), dtype=dec.dtype, device=dec.dev)
        self._g_h = torch.empty((8, dec.hc_dim), dtype=dec.dtype, device=dec.dev)
        self._g_pos = torch.empty((8,), dtype=torch.long, device=dec.dev)
        self._g_idx = torch.empty((1,), dtype=torch.long, device=dec.dev)
        self._g_tail = torch.empty((1,), dtype=torch.long, device=dec.dev)
        self._g_base = torch.empty((1,), dtype=torch.long, device=dec.dev)
        self._g_out_tok = torch.empty((1,), dtype=torch.long, device=dec.dev)
        self._g_out_h = torch.empty((1, dec.hc_dim), dtype=dec.dtype, device=dec.dev)
        self._v_idx_k = torch.empty((8, dec.idx_hd), dtype=dec.dtype, device=dec.dev)
        self._v_idx_cos = torch.empty((8, dec.rot), dtype=dec.dtype, device=dec.dev)
        self._v_idx_sin = torch.empty((8, dec.rot), dtype=dec.dtype, device=dec.dev)
        self._d_graphs = {}
        self._d_pool = None
        return self

    def ensure_len(self):
        d = self.dec
        if self.kv.L != d.max_len or self.kv.mode != d.kv_mode:
            self.kv = None
            self.idx_state = None
            self._d_graphs.clear()
            torch.cuda.empty_cache()
            self.kv = KVStore(1, d.nkv, d.max_len, d.hd, d.kv_mode, d.dev)
            self.idx_state = QSAIndexerState(1, d.max_len, d.idx_hd, d.rot, d.idx_cr, d.dev, d.dtype)
            self._ar_pos = torch.arange(d.max_len, device=d.dev, dtype=torch.long)

    def _forward_core(self, emb: torch.Tensor, h_hc: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor | None = None, return_logits: bool = True, last_logit_only: bool = False):
        d = self.dec
        T = emb.shape[0]
        e_norm = _zc_norm(emb, self.pre_e_norm, d.eps)
        h_norm = _zc_norm_grouped(h_hc, self.pre_h_norm, d.hc, d.d, d.eps).view(T, d.hc, d.d)
        hyper = (_qlinear(h_norm, self.fc_hid) + _qlinear(e_norm, self.fc_emb).unsqueeze(1)).reshape(T, d.hc_dim).contiguous()

        mixed, inj = _hc_mix(hyper, self.attn_hc["norm"], self.attn_hc["down_inj"], self.attn_hc["up"], d.hc, d.d, d.hc_lr, d.eps)

        qkvi = _qlinear(mixed, self.qkvi)
        q_tot, k_tot, v_tot = 2 * d.nh * d.hd, d.nkv * d.hd, d.nkv * d.hd
        qg_raw, k_raw, v_raw, idx_qk = qkvi.split([q_tot, k_tot, v_tot, (d.idx_nh + d.idx_nkv) * d.idx_hd], dim=-1)
        q, gate = qg_raw.view(T, d.nh, 2 * d.hd).chunk(2, dim=-1)
        gate = gate.reshape(T, -1)
        k = k_raw.view(T, d.nkv, d.hd)
        v = v_raw.view(T, d.nkv, d.hd)

        q = d._rope(_zc_norm(q, self.qn, d.eps), pos).transpose(0, 1)
        k = d._rope(_zc_norm(k, self.kn, d.eps), pos)
        self.kv.write(0, pos, k, v)

        q_idx_raw, k_idx_raw = idx_qk.split([d.idx_nh * d.idx_hd, d.idx_nkv * d.idx_hd], dim=-1)
        q_idx = d._rope(_zc_norm(q_idx_raw.view(T, d.idx_nh, d.idx_hd), self.idx_qn, d.eps), pos)
        self.idx_state.update(0, k_idx_raw.view(T, d.idx_hd), d.cos[pos], d.sin[pos], self.idx_kn, d.eps, int(pos[0]), commit_state=True)

        end_pos = int(pos[-1]) + 1
        scale = d.hd ** -0.5
        if end_pos <= d.idx_budget:
            if T > 16:
                kd, vd = self.kv.dense(0, end_pos)
                m = mask[..., :end_pos] if mask is not None else None
                out = F.scaled_dot_product_attention(q[None], kd[None], vd[None], attn_mask=m, is_causal=(m is None), enable_gqa=True, scale=scale)[0]
            else:
                out = self.kv.attend(0, q, pos[:1], scale)
        else:
            sel_idx = select_qsa_indices(q_idx, self.idx_state.k_comp[0], pos, d.idx_budget, d.idx_cr)
            out = qsa_attend_sparse(self.kv, 0, q, sel_idx, scale)

        attn_out = _qlinear((out.transpose(0, 1).reshape(T, -1).float() * torch.sigmoid(gate.float())).to(d.dtype), self.o_proj)
        hyper = _hc_combine(hyper, attn_out, inj, d.hc, d.d)

        mixed, inj = _hc_mix(hyper, self.mlp_hc["norm"], self.mlp_hc["down_inj"], self.mlp_hc["up"], d.hc, d.d, d.hc_lr, d.eps)
        sh = _qlinear(mixed, self.sh_gu_g)
        sg, su, sgate = sh.split([d.moe_i, d.moe_i, 1], dim=-1)
        sh_out = (_qlinear((F.silu(sg.float()) * su.float()).to(d.dtype), self.sh_down).float() * torch.sigmoid(sgate.float())).to(d.dtype)
        r_probs = F.softmax(F.linear(mixed, self.router).float(), dim=-1)
        top_w, top_ids = torch.topk(r_probs, d.moe_topk, dim=-1)
        if d.norm_topk_prob:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2 = self.experts
        exp_out = moe_nvfp4_modelopt(mixed, top_ids, top_w.to(d.dtype), w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2)
        hyper = _hc_combine(hyper, (exp_out.float() + sh_out.float()).to(d.dtype), inj, d.hc, d.d)

        if not return_logits:
            return None, hyper
        ht = hyper[-1:] if last_logit_only else hyper
        y = _hc_mix_only(ht, self.hc_mixer["norm"], self.hc_mixer["down"], self.hc_mixer["up"], d.hc, d.d, d.eps)
        return _qlinear(y, d.lm_head), hyper

    def forward(self, tok: torch.Tensor, h_hc: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor | None = None, return_logits: bool = True):
        return self._forward_core(self.dec._embed(tok), h_hc, pos, mask=mask, return_logits=return_logits)

    def _forward_gpu(self, T: int, commit_group: bool, tail0_len: int, max_cg_cap: int, is_sparse: bool):
        d = self.dec
        emb = self._g_emb[:T]
        h_hc = self._g_h[:T]
        pos = self._g_pos[:T]
        e_norm = _zc_norm(emb, self.pre_e_norm, d.eps)
        h_norm = _zc_norm_grouped(h_hc, self.pre_h_norm, d.hc, d.d, d.eps).view(T, d.hc, d.d)
        hyper = (_qlinear(h_norm, self.fc_hid) + _qlinear(e_norm, self.fc_emb).unsqueeze(1)).reshape(T, d.hc_dim).contiguous()

        mixed, inj = _hc_mix(hyper, self.attn_hc["norm"], self.attn_hc["down_inj"], self.attn_hc["up"], d.hc, d.d, d.hc_lr, d.eps)
        qkvi = _qlinear(mixed, self.qkvi)
        q_tot, k_tot, v_tot = 2 * d.nh * d.hd, d.nkv * d.hd, d.nkv * d.hd
        qg_raw, k_raw, v_raw, idx_qk = qkvi.split([q_tot, k_tot, v_tot, (d.idx_nh + d.idx_nkv) * d.idx_hd], dim=-1)
        q, gate = qg_raw.view(T, d.nh, 2 * d.hd).chunk(2, dim=-1)
        gate = gate.reshape(T, -1)
        k = k_raw.view(T, d.nkv, d.hd)
        v = v_raw.view(T, d.nkv, d.hd)

        q = d._rope(_zc_norm(q, self.qn, d.eps), pos).transpose(0, 1)
        k = d._rope(_zc_norm(k, self.kn, d.eps), pos)
        self.kv.write(0, pos, k, v)

        q_idx_raw, k_idx_raw = idx_qk.split([d.idx_nh * d.idx_hd, d.idx_nkv * d.idx_hd], dim=-1)
        q_idx = d._rope(_zc_norm(q_idx_raw.view(T, d.idx_nh, d.idx_hd), self.idx_qn, d.eps), pos)
        k_idx_flat = k_idx_raw.view(T, d.idx_hd)

        scale = d.hd ** -0.5
        if T == 1:
            if commit_group:
                gk = torch.cat([self.idx_state.tail_k[0, :d.idx_cr - 1], k_idx_flat], dim=0)
                km = _zc_norm(gk.float().mean(dim=0, keepdim=True).to(k_idx_flat.dtype), self.idx_kn, d.eps)
                c0 = self.idx_state.tail_cos[0, 0:1]
                s0 = self.idx_state.tail_sin[0, 0:1]
                r, p_tail = km[..., :d.rot], km[..., d.rot:]
                h = d.rot // 2
                kr = torch.cat([r * c0 + torch.cat([-r[..., h:], r[..., :h]], -1) * s0, p_tail], -1)
                self.idx_state.k_comp[0].index_copy_(0, self._g_idx, kr)
            else:
                self.idx_state.tail_k[0].index_copy_(0, self._g_tail, k_idx_flat)
                self.idx_state.tail_cos[0].index_copy_(0, self._g_tail, d.cos[pos])
                self.idx_state.tail_sin[0].index_copy_(0, self._g_tail, d.sin[pos])
            if is_sparse:
                sel_idx = select_qsa_indices_static(q_idx, self.idx_state.k_comp[0, :max_cg_cap], pos, d.idx_budget, d.idx_cr)
                out = qsa_attend_sparse(self.kv, 0, q, sel_idx, scale)
            else:
                out = self.kv.attend(0, q, pos, scale)
        else:
            cos_p, sin_p = d.cos[pos], d.sin[pos]
            self._v_idx_k[:T].copy_(k_idx_flat)
            self._v_idx_cos[:T].copy_(cos_p)
            self._v_idx_sin[:T].copy_(sin_p)
            if is_sparse:
                n_new = (tail0_len + T) // d.idx_cr
                kr_new = None
                if n_new > 0:
                    fk = torch.cat([self.idx_state.tail_k[0, :tail0_len], k_idx_flat], dim=0) if tail0_len > 0 else k_idx_flat
                    fcos = torch.cat([self.idx_state.tail_cos[0, :tail0_len], cos_p], dim=0) if tail0_len > 0 else cos_p
                    fsin = torch.cat([self.idx_state.tail_sin[0, :tail0_len], sin_p], dim=0) if tail0_len > 0 else sin_p
                    gk = fk[:n_new * d.idx_cr].view(n_new, d.idx_cr, d.idx_hd)
                    km = _zc_norm(gk.float().mean(dim=1).to(k_idx_flat.dtype), self.idx_kn, d.eps)
                    c0 = fcos[:n_new * d.idx_cr:d.idx_cr]
                    s0 = fsin[:n_new * d.idx_cr:d.idx_cr]
                    r, p_tail = km[..., :d.rot], km[..., d.rot:]
                    h = d.rot // 2
                    kr_new = torch.cat([r * c0 + torch.cat([-r[..., h:], r[..., :h]], -1) * s0, p_tail], -1)
                sel_idx = select_qsa_indices_verify_static(
                    q_idx, self.idx_state.k_comp[0, :max_cg_cap], kr_new, pos, self._g_base, d.idx_budget, d.idx_cr, T
                )
                out = qsa_attend_sparse(self.kv, 0, q, sel_idx, scale)
            else:
                out = self.kv.attend(0, q, pos[:1], scale)

        attn_out = _qlinear((out.transpose(0, 1).reshape(T, -1).float() * torch.sigmoid(gate.float())).to(d.dtype), self.o_proj)
        hyper = _hc_combine(hyper, attn_out, inj, d.hc, d.d)

        mixed, inj = _hc_mix(hyper, self.mlp_hc["norm"], self.mlp_hc["down_inj"], self.mlp_hc["up"], d.hc, d.d, d.hc_lr, d.eps)
        sh = _qlinear(mixed, self.sh_gu_g)
        sg, su, sgate = sh.split([d.moe_i, d.moe_i, 1], dim=-1)
        sh_out = (_qlinear((F.silu(sg.float()) * su.float()).to(d.dtype), self.sh_down).float() * torch.sigmoid(sgate.float())).to(d.dtype)
        r_probs = F.softmax(F.linear(mixed, self.router).float(), dim=-1)
        top_w, top_ids = torch.topk(r_probs, d.moe_topk, dim=-1)
        if d.norm_topk_prob:
            top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2 = self.experts
        exp_out = moe_nvfp4_modelopt(mixed, top_ids, top_w.to(d.dtype), w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2)
        hyper = _hc_combine(hyper, (exp_out.float() + sh_out.float()).to(d.dtype), inj, d.hc, d.d)

        self._g_out_h.copy_(hyper[-1:])
        y = _hc_mix_only(self._g_out_h, self.hc_mixer["norm"], self.hc_mixer["down"], self.hc_mixer["up"], d.hc, d.d, d.eps)
        self._g_out_tok.copy_(d.greedy(_qlinear(y, d.lm_head)))

    def _evict_stale_sparse_graphs(self, cap: int) -> None:
        stale = [k for k in self._d_graphs if k[2] and k[3] != cap]
        if stale:
            for k in stale:
                del self._d_graphs[k]
            if self.dec.dev.type == "cuda":
                torch.cuda.empty_cache()

    def _get_d_graph(self, T: int, commit_grp: bool, tail0: int, is_sparse: bool, cap: int):
        key = (1, commit_grp, is_sparse, cap if is_sparse else 0) if T == 1 else (T, tail0 if is_sparse else 0, is_sparse, cap if is_sparse else 0)
        if key not in self._d_graphs:
            if is_sparse:
                self._evict_stale_sparse_graphs(cap)
            dev_idx = self.dec.dev.index if self.dec.dev.index is not None else 0
            if self.dec.dev.type == "cuda" and vram_stats(dev_idx)["free_gb"] < 1.0:
                return None
            snap = self.idx_state.snapshot()
            warm = torch.cuda.Stream()
            warm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warm):
                for _ in range(2):
                    self.idx_state.restore(snap)
                    self._forward_gpu(T, commit_grp, tail0, cap, is_sparse)
            torch.cuda.current_stream().wait_stream(warm)
            self.idx_state.restore(snap)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._d_pool):
                self._forward_gpu(T, commit_grp, tail0, cap, is_sparse)
            if self._d_pool is None:
                self._d_pool = g.pool()
            self._d_graphs[key] = g
            self.idx_state.restore(snap)
        return self._d_graphs[key]

    def warmup_graphs(self, p0: int, k: int = 3):
        """Pre-capture all T=1..k+1 MTP CUDA graph variants for context length p0."""
        d = self.dec
        if d.dev.type != "cuda":
            return
        is_sparse = (p0 + k + 2) > d.idx_budget
        cap = min(
            self.idx_state.max_groups,
            triton.next_power_of_2(max(d.idx_budget // d.idx_cr, (p0 + k + 2) // d.idx_cr + 64)),
        ) if is_sparse else (d.idx_budget // d.idx_cr)
        self._g_emb.zero_()
        self._g_h.zero_()
        self._g_pos[:k + 1].copy_(self._ar_pos[p0:p0 + k + 1])
        self._g_idx.fill_(p0 // d.idx_cr)
        self._g_tail.fill_(0)
        self._g_base.fill_(p0 // d.idx_cr)
        for cg in (False, True):
            self._get_d_graph(1, cg, 0, is_sparse, cap)
        for T in range(2, k + 2):
            for t0 in (range(d.idx_cr) if is_sparse else (0,)):
                self._get_d_graph(T, False, t0, is_sparse, cap)

    def step_graphed(self, tok: torch.Tensor | None, tok_id_prev: int | None, h_hc: torch.Tensor | None, p0: int) -> tuple[int, torch.Tensor]:
        """CUDA-graphed MTP step. Pass (tok, h_hc) on first call, or (None, tok_id_prev, None) when chaining T=1."""
        d = self.dec
        if tok is None:
            T = 1
            self._g_emb[:1].copy_(d.embed_cpu[tok_id_prev:tok_id_prev + 1].to(d.dev, non_blocking=False))
            self._g_h[:1].copy_(self._g_out_h)
        else:
            T = tok.shape[0]
            tok_cpu = tok.cpu() if tok.device.type != "cpu" else tok
            self._g_emb[:T].copy_(d.embed_cpu[tok_cpu].to(d.dev, non_blocking=False))
            self._g_h[:T].copy_(h_hc)

        is_sparse = (p0 + T) > d.idx_budget
        cap = min(
            self.idx_state.max_groups,
            triton.next_power_of_2(max(d.idx_budget // d.idx_cr, (p0 + T) // d.idx_cr + 64)),
        ) if is_sparse else (d.idx_budget // d.idx_cr)

        if T == 1:
            self._g_pos[:1].fill_(p0)
            tail0 = p0 % d.idx_cr
            commit_grp = tail0 == (d.idx_cr - 1)
            self._g_idx.fill_(p0 // d.idx_cr)
            self._g_tail.fill_(tail0)
        else:
            self._g_pos[:T].copy_(self._ar_pos[p0:p0 + T])
            tail0 = p0 % d.idx_cr
            commit_grp = False
            self._g_base.fill_(p0 // d.idx_cr)

        g = self._get_d_graph(T, commit_grp, tail0, is_sparse, cap)
        if g is not None:
            g.replay()
        else:
            self._forward_gpu(T, commit_grp, tail0, cap, is_sparse)
        if T > 1:
            self.idx_state.update(
                0, self._v_idx_k[:T], self._v_idx_cos[:T], self._v_idx_sin[:T],
                self.idx_kn, d.eps, p0, commit_state=True,
            )
        return int(self._g_out_tok.item()), self._g_out_h


def _snap_to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, tuple):
        return tuple(_snap_to_cpu(x) for x in obj)
    if isinstance(obj, list):
        return [_snap_to_cpu(x) for x in obj]
    return obj


class Qwen4MTPSpecRunner:
    """Speculative decoder with Qwen4's built-in MTP head, Prompt N-Gram Lookup, and Prefix KV/Recurrent Cache."""

    def __init__(self, dec: Qwen4MoeDecoder, mtp: Qwen4MTPHead | None = None, k_max: int = 4):
        self.dec = dec
        self.mtp = mtp
        self.k_max = max(1, int(k_max))
        if dec.verify_rows < self.k_max + 1:
            dec.enable_verify(self.k_max + 1)
        self.ar = torch.arange(dec.max_len, device=dec.dev)
        self._v_graphs: dict = {}
        self._v_pool = None
        self._v_bufs: dict = {}
        self._s_graphs: dict = {}
        self._s_buf: dict | None = None
        self._prefix_ckpts: list[dict] = []
        self._last_prefill_logits: torch.Tensor | None = None

    def clear_prefix_cache(self):
        """Drop any cached prefix KV/recurrent/indexer snapshots."""
        self._prefix_ckpts.clear()

    def _ensure_step_buf(self, keep_logits: bool = False) -> dict:
        if self._s_buf is None:
            dec = self.dec
            self._s_buf = {
                "emb": torch.zeros((1, dec.d), dtype=dec.dtype, device=dec.dev),
                "ple_emb": torch.zeros((1, dec.d), dtype=dec.dtype, device=dec.dev) if dec.ple_layers else None,
                "pos": torch.zeros((1,), dtype=torch.long, device=dec.dev),
                "g_idx": torch.zeros((1,), dtype=torch.long, device=dec.dev),
                "tail_slot": torch.zeros((1,), dtype=torch.long, device=dec.dev),
                "greedy": torch.zeros((1,), dtype=torch.long, device=dec.dev),
            }
        if keep_logits and "logits" not in self._s_buf:
            dec = self.dec
            self._s_buf["logits"] = torch.zeros((1, dec.vocab), dtype=dec.dtype, device=dec.dev)
        return self._s_buf

    def _evict_stale_sparse_graphs(self, cap: int) -> None:
        evicted = False
        stale_v = [k for k in self._v_graphs if k[2] and k[3] != cap]
        for k in stale_v:
            del self._v_graphs[k]
            evicted = True
        stale_s = [k for k in self._s_graphs if k[1] and k[2] != cap]
        for k in stale_s:
            del self._s_graphs[k]
            evicted = True
        if evicted and self.dec.dev.type == "cuda":
            torch.cuda.empty_cache()

    def _get_step_graph(self, commit_grp: bool, is_sparse: bool, cap: int, keep_logits: bool = False):
        key = (commit_grp, is_sparse, cap if is_sparse else 0, bool(keep_logits))
        sb = self._ensure_step_buf(keep_logits=keep_logits)
        if key not in self._s_graphs:
            dec = self.dec
            if is_sparse:
                self._evict_stale_sparse_graphs(cap)
            dev_idx = dec.dev.index if dec.dev.index is not None else 0
            if dec.dev.type == "cuda" and vram_stats(dev_idx)["free_gb"] < 1.0:
                return None, sb
            snap = dec.snapshot()
            warm = torch.cuda.Stream()
            warm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warm):
                for _ in range(2):
                    dec.restore(snap)
                    lg = dec.forward_gpu_step(
                        sb["emb"], sb["ple_emb"], sb["pos"], sb["g_idx"], sb["tail_slot"],
                        cap, commit_grp, is_sparse,
                    )
                    if keep_logits:
                        sb["logits"].copy_(lg[-1:])
                    sb["greedy"].copy_(dec.greedy(lg[-1:]))
            torch.cuda.current_stream().wait_stream(warm)
            dec.restore(snap)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._v_pool):
                lg = dec.forward_gpu_step(
                    sb["emb"], sb["ple_emb"], sb["pos"], sb["g_idx"], sb["tail_slot"],
                    cap, commit_grp, is_sparse,
                )
                if keep_logits:
                    sb["logits"].copy_(lg[-1:])
                sb["greedy"].copy_(dec.greedy(lg[-1:]))
            if self._v_pool is None:
                self._v_pool = g.pool()
            self._s_graphs[key] = g
            dec.restore(snap)
        return self._s_graphs[key], sb

    def warmup_graphs(self, p0: int, k: int = 3, n_new: int = 64):
        """Pre-capture MTP draft + Target verify + T=1 fallback CUDA graphs across tail0 % idx_cr."""
        dec = self.dec
        if dec.dev.type != "cuda":
            return
        if self.mtp is not None and k > 0:
            self.mtp.warmup_graphs(p0, k=k)
        T_max = min(max(k, 1), self.k_max) + 1
        is_sparse = (p0 + n_new + T_max) > dec.idx_budget
        cap = min(
            dec.idx_state.max_groups,
            triton.next_power_of_2(max(dec.idx_budget // dec.idx_cr, (p0 + n_new + T_max) // dec.idx_cr + 64)),
        ) if is_sparse else (dec.idx_budget // dec.idx_cr)
        for T_v in range(2, T_max + 1):
            for t0 in (range(dec.idx_cr) if is_sparse else (0,)):
                self._get_verify_graph(T_v, t0, is_sparse, cap)
        self._ensure_step_buf()
        for cg in (False, True):
            self._get_step_graph(cg, is_sparse, cap)
        self.clear_prefix_cache()

    def _ensure_verify_buf(self, T: int) -> dict:
        if T not in self._v_bufs:
            dec = self.dec
            self._v_bufs[T] = {
                "emb": torch.zeros((T, dec.d), dtype=dec.dtype, device=dec.dev),
                "ple_emb": torch.zeros((T, dec.d), dtype=dec.dtype, device=dec.dev) if dec.ple_layers else None,
                "pos": torch.zeros((T,), dtype=torch.long, device=dec.dev),
                "g_base": torch.zeros((1,), dtype=torch.long, device=dec.dev),
                "greedy": torch.zeros((T,), dtype=torch.long, device=dec.dev),
            }
        return self._v_bufs[T]

    def _get_verify_graph(self, T: int, tail0_len: int, is_sparse: bool, cap: int):
        key = (T, tail0_len if is_sparse else 0, is_sparse, cap)
        b = self._ensure_verify_buf(T)
        if key not in self._v_graphs:
            dec = self.dec
            if is_sparse:
                self._evict_stale_sparse_graphs(cap)
            dev_idx = dec.dev.index if dec.dev.index is not None else 0
            if dec.dev.type == "cuda" and vram_stats(dev_idx)["free_gb"] < 1.0:
                return None, b
            snap = dec.snapshot()
            warm = torch.cuda.Stream()
            warm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warm):
                for _ in range(2):
                    dec.restore(snap)
                    lg = dec.forward_gpu_verify(b["emb"], b["ple_emb"], b["pos"], b["g_base"], tail0_len, cap, is_sparse)
                    b["greedy"].copy_(dec.greedy(lg))
            torch.cuda.current_stream().wait_stream(warm)
            dec.restore(snap)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._v_pool):
                lg = dec.forward_gpu_verify(b["emb"], b["ple_emb"], b["pos"], b["g_base"], tail0_len, cap, is_sparse)
                b["greedy"].copy_(dec.greedy(lg))
            if self._v_pool is None:
                self._v_pool = g.pool()
            self._v_graphs[key] = g
            dec.restore(snap)
        return self._v_graphs[key], b

    def _mask(self, positions: torch.Tensor) -> torch.Tensor | None:
        end_pos = int(positions[-1]) + 1
        if end_pos > self.dec.idx_budget:
            return None
        allowed = self.ar[:end_pos][None, :] <= positions[:, None]
        return torch.where(allowed, 0.0, float("-inf")).to(self.dec.dtype)[None, None]

    def prefill_long(
        self,
        prompt: torch.Tensor,
        chunk: int = 512,
        start: int = 0,
        prev_last_hc: torch.Tensor | None = None,
    ) -> tuple[int, torch.Tensor]:
        """Chunked prefill of main model + optional MTP KV & indexer caches; supports resuming from `start`."""
        dec, mtp = self.dec, self.mtp
        P = prompt.shape[0]
        if start == 0:
            dec.conv_state.zero_()
            dec.rec_state.zero_()
            dec.ple_conv_state.zero_()
            dec.ple_token_hist.fill_(dec.ple_eos_id)
            dec.idx_state.zero_()
            if mtp is not None:
                mtp.idx_state.zero_()

        dec.extending = True
        last_hc = None
        first_id = 0
        carry_hc = prev_last_hc
        try:
            for s0 in range(start, P, chunk):
                s1 = min(P, s0 + chunk)
                pos = torch.arange(s0, s1, device=dec.dev)
                lg = dec.forward(prompt[s0:s1], pos, self._mask(pos), return_logits="last" if s1 == P else False)
                hp = dec.last_hc_hidden
                if mtp is not None:
                    n_chunk = s1 - s0
                    if carry_hc is None:
                        m_len = n_chunk - 1
                        if m_len > 0:
                            mp = torch.arange(s0 + 1, s1, device=dec.dev)
                            mtp.forward(prompt[s0 + 1 : s1], hp[:m_len], mp, self._mask(mp), return_logits=False)
                    else:
                        hc_in = carry_hc if n_chunk == 1 else torch.cat([carry_hc, hp[: n_chunk - 1]], dim=0)
                        mp = torch.arange(s0, s1, device=dec.dev)
                        mtp.forward(prompt[s0:s1], hc_in, mp, self._mask(mp), return_logits=False)
                    carry_hc = hp[-1:].clone()
                if s1 == P:
                    self._last_prefill_logits = lg[-1:].float().detach()
                    first_id = int(dec.greedy(lg[-1:]))
                    last_hc = hp[-1:].clone()
        finally:
            dec.extending = False
        return first_id, last_hc

    def _save_prefix_ckpt(
        self,
        tokens: list[int],
        last_hc: torch.Tensor,
        first_id: int,
        last_logits: torch.Tensor | None = None,
    ):
        dec, mtp = self.dec, self.mtp
        ckpt = {
            "tokens": list(tokens),
            "dec_snap": _snap_to_cpu(dec.snapshot()),
            "mtp_snap": _snap_to_cpu(mtp.idx_state.snapshot()) if mtp is not None else None,
            "last_hc": last_hc.detach().cpu().clone(),
            "first_id": int(first_id),
            "last_logits": last_logits.detach().cpu().clone() if last_logits is not None else None,
        }
        # Keep existing shorter prefix checkpoints (e.g. prompt-end) plus this checkpoint (at most 2 total)
        kept = [c for c in self._prefix_ckpts if len(c["tokens"]) < len(tokens)]
        kept.append(ckpt)
        self._prefix_ckpts = kept[-2:]

    def prefill_with_cache(
        self,
        prompt: torch.Tensor,
        chunk: int = 512,
        prefix_cache: bool = True,
    ) -> tuple[int, torch.Tensor, int]:
        """Prefill `prompt`, reusing longest cached KV + recurrent/indexer prefix if aligned."""
        P = int(prompt.shape[0])
        if not prefix_cache or P < 8 or P > self.dec.max_len:
            self._prefix_ckpts.clear()
            first_id, last_hc = self.prefill_long(prompt, chunk=chunk, start=0)
            return first_id, last_hc, 0

        prompt_list = prompt.tolist()
        best_ckpt = None
        for ck in self._prefix_ckpts:
            clen = len(ck["tokens"])
            if 8 <= clen <= P and prompt_list[:clen] == ck["tokens"]:
                if best_ckpt is None or clen > len(best_ckpt["tokens"]):
                    best_ckpt = ck

        if best_ckpt is not None:
            L = len(best_ckpt["tokens"])
            if self.mtp is not None and best_ckpt["mtp_snap"] is None:
                best_ckpt = None
            else:
                self.dec.restore(best_ckpt["dec_snap"])
                if self.mtp is not None and best_ckpt["mtp_snap"] is not None:
                    self.mtp.idx_state.restore(best_ckpt["mtp_snap"])
                self._prefix_ckpts = [c for c in self._prefix_ckpts if len(c["tokens"]) <= L]
                if L == P:
                    if best_ckpt["last_logits"] is not None:
                        self._last_prefill_logits = best_ckpt["last_logits"].to(self.dec.dev)
                    return int(best_ckpt["first_id"]), best_ckpt["last_hc"].to(self.dec.dev), L
                last_hc_prev = best_ckpt["last_hc"].to(self.dec.dev)
                first_id, last_hc = self.prefill_long(prompt, chunk=chunk, start=L, prev_last_hc=last_hc_prev)
                self._save_prefix_ckpt(prompt_list, last_hc, first_id, self._last_prefill_logits)
                return first_id, last_hc, L

        self._prefix_ckpts.clear()
        first_id, last_hc = self.prefill_long(prompt, chunk=chunk, start=0)
        self._save_prefix_ckpt(prompt_list, last_hc, first_id, self._last_prefill_logits)
        return first_id, last_hc, 0

    def _flush_mtp_backlog(
        self,
        mtp_backlog: list[tuple[torch.Tensor, torch.Tensor, int]],
        tail_tok: torch.Tensor | None,
        tail_h: torch.Tensor | None,
        tail_p0: int | None,
        return_logits: bool,
        use_cuda_graph: bool = True,
    ):
        """Synchronize deferred MTP forward steps skipped during Prompt N-Gram Lookup rounds."""
        if self.mtp is None:
            return None, None
        parts_tok: list[torch.Tensor] = []
        parts_h: list[torch.Tensor] = []
        p_start: int | None = None
        for bt, bh, bp in mtp_backlog:
            if bt.numel() == 0:
                continue
            if p_start is None:
                p_start = bp
            parts_tok.append(bt)
            parts_h.append(bh)
        if tail_tok is not None and tail_h is not None and tail_tok.numel() > 0:
            if p_start is None:
                p_start = tail_p0
            parts_tok.append(tail_tok)
            parts_h.append(tail_h)
        mtp_backlog.clear()
        if not parts_tok or p_start is None:
            return None, None

        cat_tok = parts_tok[0] if len(parts_tok) == 1 else torch.cat(parts_tok, dim=0)
        cat_h = parts_h[0] if len(parts_h) == 1 else torch.cat(parts_h, dim=0)
        total = int(cat_tok.shape[0])

        if use_cuda_graph and self.dec.dev.type == "cuda":
            step_max = self.k_max + 1
            d_last = 0
            h_last = self.mtp._g_out_h
            for off in range(0, total, step_max):
                end = min(total, off + step_max)
                d_last, h_last = self.mtp.step_graphed(cat_tok[off:end], None, cat_h[off:end], p_start + off)
            return (d_last, h_last) if return_logits else (None, None)

        mlg, mhid = None, None
        for off in range(0, total, 256):
            end = min(total, off + 256)
            want_lg = return_logits and (end == total)
            mp = torch.arange(p_start + off, p_start + end, device=self.dec.dev, dtype=torch.long)
            mlg, mhid = self.mtp.forward(cat_tok[off:end], cat_h[off:end], mp, self._mask(mp), return_logits=want_lg)
        if not return_logits or mlg is None or mhid is None:
            return None, None
        return int(self.dec.greedy(mlg[-1:])), mhid[-1:]

    def generate(
        self,
        prompt: torch.Tensor,
        max_new_tokens: int,
        k: int = 3,
        adaptive: bool = True,
        chunk: int = 512,
        stop_tokens: set[int] | None = None,
        use_cuda_graph: bool = True,
        prefix_cache: bool = False,
        prompt_lookup: bool = False,
        on_tokens=None,
        stop_event=None,
        sampling=None,
    ) -> dict:
        """Exact greedy (or sampled/penalized) generation with Prefix KV Cache, Lookup, and MTP."""
        import time

        use_sample = sampling is not None and not sampling.is_greedy_unpenalized
        P = prompt.shape[0]
        prompt_tokens = prompt.tolist() if (prompt_lookup or prefix_cache or use_sample) else None
        t0 = time.perf_counter()
        if prefix_cache:
            first_id, last_hc, prefix_hit_tokens = self.prefill_with_cache(prompt, chunk=chunk, prefix_cache=True)
        else:
            self._prefix_ckpts.clear()
            first_id, last_hc = self.prefill_long(prompt, chunk=chunk, start=0)
            prefix_hit_tokens = 0
        seen = None
        rng = None
        if use_sample:
            from radan_engine.stability import init_seen_counts
            seen = init_seen_counts(prompt_tokens if prompt_tokens is not None else prompt)
            rng = sampling.make_generator(self.dec.dev)
            if self._last_prefill_logits is not None:
                first_id = sampling.sample_token(self._last_prefill_logits, seen, rng)
            seen[first_id] = seen.get(first_id, 0) + 1
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        return self.generate_from_prefill(
            first_id,
            last_hc,
            P,
            max_new_tokens=max_new_tokens,
            k=(0 if use_sample else k),
            adaptive=(False if use_sample else adaptive),
            stop_tokens=stop_tokens,
            use_cuda_graph=use_cuda_graph,
            prefill_s=prefill_s,
            prefix_cache=prefix_cache,
            prompt_lookup=(False if use_sample else prompt_lookup),
            prompt_tokens=prompt_tokens,
            prefix_hit_tokens=prefix_hit_tokens,
            on_tokens=on_tokens,
            stop_event=stop_event,
            sampling=(sampling if use_sample else None),
            _seen=seen,
            _rng=rng,
        )

    def generate_from_prefill(
        self,
        first_id: int,
        last_hc: torch.Tensor,
        prompt_len: int,
        max_new_tokens: int,
        k: int = 3,
        adaptive: bool = True,
        stop_tokens: set[int] | None = None,
        use_cuda_graph: bool = True,
        prefill_s: float = 0.0,
        prefix_cache: bool = False,
        prompt_lookup: bool = False,
        prompt_tokens: list[int] | None = None,
        prefix_hit_tokens: int = 0,
        on_tokens=None,
        stop_event=None,
        sampling=None,
        _seen: dict[int, int] | None = None,
        _rng=None,
    ) -> dict:
        """Exact greedy (or sampled/penalized) generation starting directly from a completed prefill."""
        import time

        dec, mtp = self.dec, self.mtp
        P = prompt_len
        use_sample = sampling is not None and not sampling.is_greedy_unpenalized
        seen = _seen
        rng = _rng
        if use_sample and seen is None:
            from radan_engine.stability import init_seen_counts
            seen = init_seen_counts(prompt_tokens or [])
            seen[first_id] = seen.get(first_id, 0) + 1
            rng = sampling.make_generator(dec.dev)
        if use_sample:
            k = 0
            adaptive = False
            prompt_lookup = False

        if max_new_tokens <= 1:
            if on_tokens is not None and max_new_tokens == 1:
                on_tokens([first_id])
            return {
                "tokens": [first_id] if max_new_tokens >= 1 else [],
                "prefill_s": prefill_s,
                "decode_s": 0.0,
                "accept_rate": 0.0,
                "tokens_per_s": 0.0,
                "prefix_hit_tokens": prefix_hit_tokens,
                "lookup_drafted": 0,
                "lookup_accepted": 0,
            }

        out_tokens = [first_id]
        if on_tokens is not None:
            on_tokens([first_id])
        if (stop_tokens and first_id in stop_tokens) or (stop_event is not None and stop_event.is_set()):
            return {
                "tokens": out_tokens,
                "prefill_s": prefill_s,
                "decode_s": 0.0,
                "accept_rate": 0.0,
                "tokens_per_s": 0.0,
                "prefix_hit_tokens": prefix_hit_tokens,
                "lookup_drafted": 0,
                "lookup_accepted": 0,
            }

        prev_h_buf = torch.empty((self.k_max + 1, dec.hc_dim), device=dec.dev, dtype=dec.dtype)
        prev_h_buf[:1].copy_(last_hc)
        prev_h = prev_h_buf[:1]
        prev_tok_buf = torch.empty((self.k_max + 1,), device=dec.dev, dtype=torch.long)
        prev_tok_buf[0] = first_id
        prev_tok = prev_tok_buf[:1]
        cur_cpu_buf = torch.empty((1,), dtype=torch.long)
        pt_cpu_buf = torch.empty((self.k_max + 1,), dtype=torch.long)
        prev_n = 0
        prev_p0 = P - 1
        p = P
        cur_tok = first_id

        cur_k = max(0, min(k, self.k_max))
        k_lookup_max = max(1, min(k if k > 0 else 3, self.k_max))
        ema_acc = 0.85
        rounds = 0
        drafted = 0
        accepted = 0
        lookup_drafted = 0
        lookup_accepted = 0
        zero_streak = 0
        cut_early = False
        cancelled = False

        use_lookup = bool(prompt_lookup and prompt_tokens is not None)
        seq: list[int] = (list(prompt_tokens[-16384:]) + [first_id]) if use_lookup else []
        ngram_next: dict[tuple[int, int, int], int] = {}
        indexed_up_to = 0
        if use_lookup and len(seq) >= 4:
            limit_init = len(seq) - 3
            for idx_i in range(limit_init):
                ngram_next[(seq[idx_i], seq[idx_i + 1], seq[idx_i + 2])] = idx_i + 3
            indexed_up_to = limit_init

        mtp_backlog: list[tuple[torch.Tensor, torch.Tensor, int]] = []

        torch.cuda.synchronize()
        td0 = time.perf_counter()
        while len(out_tokens) < max_new_tokens:
            if stop_event is not None and stop_event.is_set():
                cancelled = True
                break
            rem = max_new_tokens - len(out_tokens)
            if mtp is None or cur_k == 0:
                use_k = 0
            elif adaptive and (zero_streak >= 8 or ema_acc < 0.18):
                use_k = 0
            elif adaptive and ema_acc < 0.36:
                use_k = min(1, cur_k, rem)
            elif adaptive and ema_acc < 0.56:
                use_k = min(2, cur_k, rem)
            else:
                use_k = min(cur_k, rem)

            # Zero-cost Prompt N-Gram Lookup check (Basalt style): proposes exact repeats straight to verify
            lookup_cand: list[int] | None = None
            if use_lookup and rem >= 1 and len(seq) >= 4:
                m_pos = ngram_next.get((seq[-3], seq[-2], seq[-1]))
                if m_pos is not None and m_pos < len(seq):
                    k_cap = min(k_lookup_max, rem)
                    cand = seq[m_pos : min(len(seq), m_pos + k_cap)]
                    min_match = 1 if use_k == 0 else 2
                    if len(cand) >= min_match:
                        lookup_cand = cand

            if lookup_cand is None and use_k == 0:
                n_feed = prev_n + 1
                if use_cuda_graph and dec.dev.type == "cuda" and (mtp is None or n_feed <= self.k_max + 1):
                    if mtp is not None:
                        if mtp_backlog:
                            self._flush_mtp_backlog(
                                mtp_backlog, prev_tok[:n_feed], prev_h[:n_feed], prev_p0 + 1,
                                return_logits=False, use_cuda_graph=True,
                            )
                        else:
                            mtp.step_graphed(prev_tok[:n_feed], None, prev_h[:n_feed], prev_p0 + 1)
                    is_sparse = (p + 1) > dec.idx_budget
                    commit_grp = (p % dec.idx_cr) == (dec.idx_cr - 1)
                    cap = min(
                        dec.idx_state.max_groups,
                        triton.next_power_of_2(max(dec.idx_budget // dec.idx_cr, p // dec.idx_cr + 64)),
                    ) if is_sparse else (dec.idx_budget // dec.idx_cr)
                    sb = self._ensure_step_buf(keep_logits=use_sample)
                    cur_cpu_buf[0] = cur_tok
                    sb["emb"].copy_(dec.embed_cpu[cur_cpu_buf].to(dec.dev, non_blocking=True))
                    if dec.ple_layers:
                        sb["ple_emb"].copy_(dec._ple_embed(cur_cpu_buf, commit_state=True))
                    sb["pos"].fill_(p)
                    sb["g_idx"].fill_(p // dec.idx_cr)
                    sb["tail_slot"].fill_(p % dec.idx_cr)
                    sg, _ = self._get_step_graph(commit_grp, is_sparse, cap, keep_logits=use_sample)
                    if sg is not None:
                        sg.replay()
                    else:
                        lg = dec.forward_gpu_step(
                            sb["emb"], sb["ple_emb"], sb["pos"], sb["g_idx"], sb["tail_slot"],
                            cap, commit_grp, is_sparse,
                        )
                        if use_sample:
                            sb["logits"].copy_(lg[-1:])
                        sb["greedy"].copy_(dec.greedy(lg[-1:]))
                    dec.idx_state.cur_len = p + 1
                    if use_sample:
                        nxt = sampling.sample_token(sb["logits"], seen, rng)
                        seen[nxt] = seen.get(nxt, 0) + 1
                    else:
                        nxt = int(sb["greedy"].item())
                    prev_h_buf[:1].copy_(dec._v_hc_out[:1])
                    prev_h = prev_h_buf[:1]
                else:
                    if mtp is not None:
                        if mtp_backlog:
                            self._flush_mtp_backlog(
                                mtp_backlog, prev_tok[:n_feed], prev_h[:n_feed], prev_p0 + 1,
                                return_logits=False, use_cuda_graph=False,
                            )
                        else:
                            mpos = torch.arange(prev_p0 + 1, prev_p0 + 1 + n_feed, device=dec.dev, dtype=torch.long)
                            mtp.forward(prev_tok[:n_feed], prev_h[:n_feed], mpos, self._mask(mpos), return_logits=False)
                    pos = torch.tensor([p], device=dec.dev, dtype=torch.long)
                    tok_t = torch.tensor([cur_tok], device=dec.dev, dtype=torch.long)
                    lg = dec.forward(tok_t, pos, self._mask(pos), return_logits=True)
                    if use_sample:
                        nxt = sampling.sample_token(lg[-1:], seen, rng)
                        seen[nxt] = seen.get(nxt, 0) + 1
                    else:
                        nxt = int(dec.greedy(lg[-1:]))
                    prev_h_buf[:1].copy_(dec.last_hc_hidden[-1:])
                    prev_h = prev_h_buf[:1]
                out_tokens.append(nxt)
                if on_tokens is not None:
                    on_tokens([nxt])
                if use_lookup:
                    seq.append(nxt)
                    if len(seq) >= 4:
                        new_limit = len(seq) - 3
                        for idx_i in range(indexed_up_to, new_limit):
                            ngram_next[(seq[idx_i], seq[idx_i + 1], seq[idx_i + 2])] = idx_i + 3
                        indexed_up_to = new_limit
                prev_tok_buf[0] = nxt
                prev_tok = prev_tok_buf[:1]
                prev_n = 0
                prev_p0 = p
                p += 1
                cur_tok = nxt
                rounds += 1
                if stop_tokens and nxt in stop_tokens:
                    break
                if stop_event is not None and stop_event.is_set():
                    cancelled = True
                    break
                if adaptive and (rounds % 16 == 0):
                    ema_acc = max(ema_acc, 0.55)
                    zero_streak = 0
                continue

            used_lookup_this_round = lookup_cand is not None
            if used_lookup_this_round:
                assert lookup_cand is not None
                round_k = len(lookup_cand)
                draft_ids = [cur_tok] + lookup_cand
                if mtp is not None:
                    mtp_backlog.append((prev_tok[: prev_n + 1].clone(), prev_h[: prev_n + 1].clone(), prev_p0 + 1))
            else:
                assert mtp is not None
                round_k = use_k
                n_feed = prev_n + 1
                if mtp_backlog:
                    d1, mhid = self._flush_mtp_backlog(
                        mtp_backlog, prev_tok[:n_feed], prev_h[:n_feed], prev_p0 + 1,
                        return_logits=True, use_cuda_graph=use_cuda_graph,
                    )
                    draft_ids = [cur_tok, d1]
                    if round_k >= 2:
                        mtp_idx_snap = mtp.idx_state.snapshot()
                        if use_cuda_graph and dec.dev.type == "cuda":
                            for j in range(2, round_k + 1):
                                dj, _ = mtp.step_graphed(None, draft_ids[-1], None, p + j - 1)
                                draft_ids.append(dj)
                        else:
                            h = mhid
                            for j in range(2, round_k + 1):
                                pj = torch.tensor([p + j - 1], device=dec.dev, dtype=torch.long)
                                dt = torch.tensor([draft_ids[-1]], device=dec.dev, dtype=torch.long)
                                mlg, h = mtp.forward(dt, h, pj, self._mask(pj), return_logits=True)
                                draft_ids.append(int(dec.greedy(mlg[-1:])))
                        mtp.idx_state.restore(mtp_idx_snap)
                elif use_cuda_graph and dec.dev.type == "cuda":
                    d1, _ = mtp.step_graphed(prev_tok[:n_feed], None, prev_h[:n_feed], prev_p0 + 1)
                    draft_ids = [cur_tok, d1]
                    if round_k >= 2:
                        mtp_idx_snap = mtp.idx_state.snapshot()
                        for j in range(2, round_k + 1):
                            dj, _ = mtp.step_graphed(None, draft_ids[-1], None, p + j - 1)
                            draft_ids.append(dj)
                        mtp.idx_state.restore(mtp_idx_snap)
                else:
                    mpos = torch.arange(prev_p0 + 1, prev_p0 + 1 + n_feed, device=dec.dev, dtype=torch.long)
                    mlg, mhid = mtp.forward(prev_tok[:n_feed], prev_h[:n_feed], mpos, self._mask(mpos), return_logits=True)
                    d1 = int(dec.greedy(mlg[-1:]))
                    h = mhid[-1:]
                    draft_ids = [cur_tok, d1]
                    if round_k >= 2:
                        mtp_idx_snap = mtp.idx_state.snapshot()
                        for j in range(2, round_k + 1):
                            pj = torch.tensor([p + j - 1], device=dec.dev, dtype=torch.long)
                            dt = torch.tensor([draft_ids[-1]], device=dec.dev, dtype=torch.long)
                            mlg, h = mtp.forward(dt, h, pj, self._mask(pj), return_logits=True)
                            draft_ids.append(int(dec.greedy(mlg[-1:])))
                        mtp.idx_state.restore(mtp_idx_snap)

            # Target parallel verify of [cur_tok, d_1 .. d_k]
            T_v = round_k + 1
            if use_cuda_graph and dec.dev.type == "cuda":
                for idx_t, val_t in enumerate(draft_ids):
                    pt_cpu_buf[idx_t] = val_t
                v_ids_cpu = pt_cpu_buf[:T_v]
                is_sparse = (p + T_v) > dec.idx_budget
                cap = min(
                    dec.idx_state.max_groups,
                    triton.next_power_of_2(max(dec.idx_budget // dec.idx_cr, (p + T_v) // dec.idx_cr + 64)),
                ) if is_sparse else (dec.idx_budget // dec.idx_cr)
                vb = self._ensure_verify_buf(T_v)
                vb["emb"].copy_(dec.embed_cpu[v_ids_cpu].to(dec.dev, non_blocking=True))
                if dec.ple_layers:
                    vb["ple_emb"].copy_(dec._ple_embed(v_ids_cpu, commit_state=False))
                vb["pos"].copy_(self.ar[p:p + T_v])
                vb["g_base"].fill_(p // dec.idx_cr)
                vg, _ = self._get_verify_graph(T_v, p % dec.idx_cr, is_sparse, cap)
                dec._graph_verify_pos0 = p
                if vg is not None:
                    vg.replay()
                else:
                    lg = dec.forward_gpu_verify(vb["emb"], vb["ple_emb"], vb["pos"], vb["g_base"], p % dec.idx_cr, cap, is_sparse)
                    vb["greedy"].copy_(dec.greedy(lg))
                g = vb["greedy"].tolist()
                vhc = dec._v_hc_out[:T_v]
            else:
                v_ids = torch.tensor(draft_ids, device=dec.dev, dtype=torch.long)
                v_pos = torch.arange(p, p + T_v, device=dec.dev, dtype=torch.long)
                v_lg = dec.forward(v_ids, v_pos, self._mask(v_pos), return_logits=True)
                g = dec.greedy(v_lg).tolist()
                vhc = dec.last_hc_hidden

            n_acc = 0
            for j in range(round_k):
                if draft_ids[j + 1] == g[j]:
                    n_acc += 1
                else:
                    break
            dec.commit(n_acc)

            emitted = g[: n_acc + 1]
            if stop_tokens:
                cut = next((i for i, t in enumerate(emitted) if t in stop_tokens), None)
                if cut is not None:
                    if cut < n_acc:
                        cut_early = True
                    emitted = emitted[: cut + 1]
            out_tokens.extend(emitted)
            if on_tokens is not None and emitted:
                on_tokens(emitted)
            if use_lookup and emitted:
                seq.extend(emitted)
                if len(seq) >= 4:
                    new_limit = len(seq) - 3
                    for idx_i in range(indexed_up_to, new_limit):
                        ngram_next[(seq[idx_i], seq[idx_i + 1], seq[idx_i + 2])] = idx_i + 3
                    indexed_up_to = new_limit

            rounds += 1
            drafted += round_k
            accepted += n_acc
            if used_lookup_this_round:
                lookup_drafted += round_k
                lookup_accepted += n_acc
            elif adaptive and round_k > 0:
                obs = n_acc / round_k
                ema_acc = 0.7 * ema_acc + 0.3 * obs
                zero_streak = (zero_streak + 1) if n_acc == 0 else 0

            last_emitted = emitted[-1]
            if not cut_early:
                n_next = n_acc + 1
                prev_h_buf[:n_next].copy_(vhc[:n_next])
                prev_h = prev_h_buf[:n_next]
                for j_tok in range(n_acc):
                    pt_cpu_buf[j_tok] = draft_ids[j_tok + 1]
                pt_cpu_buf[n_acc] = last_emitted
                prev_tok_buf[:n_next].copy_(pt_cpu_buf[:n_next].to(dec.dev, non_blocking=True))
                prev_tok = prev_tok_buf[:n_next]
                prev_n = n_acc
                prev_p0 = p
                p += n_acc + 1
                cur_tok = last_emitted

            if stop_tokens and any(t in stop_tokens for t in emitted):
                break
            if stop_event is not None and stop_event.is_set():
                cancelled = True
                break

        torch.cuda.synchronize()
        decode_s = time.perf_counter() - td0

        if (
            prefix_cache
            and prompt_tokens is not None
            and not cancelled
            and not cut_early
            and len(out_tokens) >= 8
            and (P + len(out_tokens) - 1) <= dec.max_len
        ):
            if mtp is not None and (mtp_backlog or prev_n > 0):
                t_tail = prev_tok[:prev_n] if prev_n > 0 else None
                h_tail = prev_h[:prev_n] if prev_n > 0 else None
                self._flush_mtp_backlog(
                    mtp_backlog, t_tail, h_tail, prev_p0 + 1,
                    return_logits=False, use_cuda_graph=use_cuda_graph,
                )
            if mtp is None or not mtp_backlog:
                cached_seq = list(prompt_tokens) + out_tokens[:-1]
                self._save_prefix_ckpt(cached_seq, prev_h[prev_n : prev_n + 1], cur_tok, last_logits=None)

        made = max(0, len(out_tokens) - 1)
        return {
            "tokens": out_tokens[:max_new_tokens],
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "tokens_per_s": (made / decode_s) if decode_s > 0 else 0.0,
            "accept_rate": (accepted / drafted) if drafted > 0 else 0.0,
            "rounds": rounds,
            "accepted": accepted,
            "drafted": drafted,
            "prefix_hit_tokens": prefix_hit_tokens,
            "lookup_drafted": lookup_drafted,
            "lookup_accepted": lookup_accepted,
        }

