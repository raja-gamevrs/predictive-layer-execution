"""Hyper-optimized Blackwell sm_120 decoder for Meta Muse Glimmer 1.5 30B (ModelOpt NVFP4).

Architecture (verified against transformers.models.muse_glimmer.modeling_muse_glimmer & SGLang PR #59492):
  - 52 dense layers, hidden_size=6656, intermediate_size=19968 (SwiGLU), vocab_size=202048.
  - 32 Q heads / 2 KV heads (16:1 GQA), head_dim=128, output sigmoid gate on attention.
  - Hybrid attention: [local, local, local, global] x 13:
      * 39 sliding_attention layers: sliding_window=2048, NeoX RoPE (theta=500000.0).
      * 13 full_attention layers: NoPE (no positional embedding).
  - Input embedding: NVFP4 embed_tokens + scaleless RMSNorm(eps=1e-5) for target.
    Exposes raw_embed() WITHOUT norm for DFlash-2.
  - Centered sandwich RMSNorms: weight_eff = 1.0 + weight (FP32);
    pre-norms use rms_norm_eps=1e-5, post-norms use post_norm_eps=1e-8.
  - Scaleless QK-Norm (eps=1e-5) with q *= qk_scale_factor (3.87), attention scale = head_dim**-0.5.
  - Final norm: standard MuseGlimmerRMSNorm (weight, NOT 1+weight, eps=1e-5).
  - Output head: NVFP4 lm_head + output_multiplier (0.19611613513818404) + softcap (20.0).
  - DFlash-2 aux capture: captures hidden_states BEFORE layers [1, 13, 25, 37, 49].
  - Vision tower weights are skipped on load for text-only inference (~14.6 GiB text weights).
"""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from radan_engine.kernels import (
    nvfp4_embed_lookup,
    qk_norm_rope_f32,
    quantize_nvfp4_act_swizzled,
    rms_norm_f32,
    sandwich_add_rms_norm_f32,
    swiglu_quant_nvfp4_swizzled,
    swizzle_nvfp4_scales_32_4_4,
    w4_nvfp4,
    w4_nvfp4_row_s2,
    w4_nvfp4_swiglu,
    w4a4_nvfp4,
    w4a4_nvfp4_prequant,
)
from radan_engine.kv import KVStore
from radan_engine.vram import LoadCancelledError, VRAMGuard, release_gpu_objects

LOG2E = 1.4426950408889634
DEFAULT_CAPTURE_LAYERS = (1, 13, 25, 37, 49)


def _dequant_nvfp4_ref(w_u8: torch.Tensor, sc_f8: torch.Tensor, s2: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """Reference NVFP4 dequantization for unit tests / debugging."""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=w_u8.device,
        dtype=torch.float32,
    )
    n, half_k = w_u8.shape
    k = half_k * 2
    lo = lut[(w_u8 & 0x0F).to(torch.long)]
    hi = lut[(w_u8 >> 4).to(torch.long)]
    vals = torch.stack([lo, hi], dim=-1).view(n, k // 16, 16)
    sc = sc_f8.to(torch.float32).view(n, k // 16, 1) * s2.to(torch.float32).reshape(())
    return (vals * sc).view(n, k).to(dtype)


@triton.jit
def _ring_swa_write_kern(
    k_ptr, v_ptr, pos_ptr, k_ring_ptr, v_ring_ptr,
    T, NKV, RING_CAP, sk_t, sk_kv, sv_t, sv_kv,
    HD: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid // NKV
    kv = pid % NKV
    pos = tl.load(pos_ptr + t)
    slot = pos % RING_CAP
    d = tl.arange(0, HD)
    dst = (kv * RING_CAP + slot) * HD + d
    tl.store(k_ring_ptr + dst, tl.load(k_ptr + t * sk_t + kv * sk_kv + d))
    tl.store(v_ring_ptr + dst, tl.load(v_ptr + t * sv_t + kv * sv_kv + d))


@triton.jit
def _ring_swa_attn_kern(
    q_ptr, k_ring_ptr, v_ring_ptr, pos0_ptr, out_ptr,
    T, G, ROWS_TOTAL, RING_CAP, WINDOW, qk_scale,
    sq_kv, sq_r, sk_kv, sk_n, sout_kv, sout_r,
    HD: tl.constexpr, ROWS: tl.constexpr, BLOCK_N: tl.constexpr,
):
    kv = tl.program_id(0)
    rb = tl.program_id(1)
    pos0 = tl.load(pos0_ptr)
    rows = rb * ROWS + tl.arange(0, ROWS)
    rmask = rows < ROWS_TOTAL
    t = rows % T
    limit = pos0 + t  # inclusive max position visible to row
    # Smallest start across all rows in this block, largest end across all rows in this block
    win_start = tl.maximum(0, pos0 - (WINDOW - 1))
    win_end = pos0 + T  # exclusive

    d = tl.arange(0, HD)
    q = tl.load(q_ptr + kv * sq_kv + rows[:, None] * sq_r + d[None, :], mask=rmask[:, None], other=0.0)
    m_i = tl.full([ROWS], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([ROWS], dtype=tl.float32)
    acc = tl.zeros([ROWS, HD], dtype=tl.float32)

    for n0 in range(win_start, win_end, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        nmask = n < win_end
        slot = n % RING_CAP
        k = tl.load(k_ring_ptr + kv * sk_kv + slot[:, None] * sk_n + d[None, :], mask=nmask[:, None], other=0.0)
        v = tl.load(v_ring_ptr + kv * sk_kv + slot[:, None] * sk_n + d[None, :], mask=nmask[:, None], other=0.0)
        # Per-row causal + sliding window mask: (pos_row - (WINDOW - 1)) <= n <= pos_row
        ok = nmask[None, :] & (n[None, :] <= limit[:, None]) & (n[None, :] >= (limit[:, None] - (WINDOW - 1)))
        s = tl.dot(q, tl.trans(k)) * qk_scale
        s = tl.where(ok, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    out = acc / tl.maximum(l_i[:, None], 1e-12)
    tl.store(out_ptr + kv * sout_kv + rows[:, None] * sout_r + d[None, :], out.to(tl.bfloat16), mask=rmask[:, None])


@triton.jit
def _ring_swa_attn_tree_kern(
    q_ptr, k_ring_ptr, v_ring_ptr, pos0_ptr, pos_idx_ptr, tm_ptr, out_ptr,
    T, G, ROWS_TOTAL, RING_CAP, WINDOW, qk_scale,
    sq_kv, sq_r, sk_kv, sk_n, tm_s0, tm_s1, sout_kv, sout_r,
    HD: tl.constexpr, ROWS: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Tree-masked sliding-window ring attention: context [win_start, pos0) + ancestor mask over [pos0, pos0+T)."""
    kv = tl.program_id(0)
    rb = tl.program_id(1)
    pos0 = tl.load(pos0_ptr)
    rows = rb * ROWS + tl.arange(0, ROWS)
    rmask = rows < ROWS_TOTAL
    t = rows % T
    node_pos = tl.load(pos_idx_ptr + t, mask=rmask, other=pos0)
    win_start = tl.maximum(0, pos0 - (WINDOW - 1))
    win_end = pos0 + T

    d = tl.arange(0, HD)
    q = tl.load(q_ptr + kv * sq_kv + rows[:, None] * sq_r + d[None, :], mask=rmask[:, None], other=0.0)
    m_i = tl.full([ROWS], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([ROWS], dtype=tl.float32)
    acc = tl.zeros([ROWS, HD], dtype=tl.float32)

    for n0 in range(win_start, win_end, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        nmask = n < win_end
        slot = n % RING_CAP
        k = tl.load(k_ring_ptr + kv * sk_kv + slot[:, None] * sk_n + d[None, :], mask=nmask[:, None], other=0.0)
        v = tl.load(v_ring_ptr + kv * sk_kv + slot[:, None] * sk_n + d[None, :], mask=nmask[:, None], other=0.0)
        in_tree = (n[None, :] >= pos0) & (n[None, :] < win_end) & rmask[:, None]
        rel_n = tl.where(in_tree, n[None, :] - pos0, 0)
        tm_val = tl.load(tm_ptr + t[:, None] * tm_s0 + rel_n * tm_s1, mask=in_tree, other=0)
        in_win = n[None, :] >= (node_pos[:, None] - (WINDOW - 1))
        ok = nmask[None, :] & in_win & ((n[None, :] < pos0) | (tm_val != 0))
        s = tl.dot(q, tl.trans(k)) * qk_scale
        s = tl.where(ok, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    out = acc / tl.maximum(l_i[:, None], 1e-12)
    tl.store(out_ptr + kv * sout_kv + rows[:, None] * sout_r + d[None, :], out.to(tl.bfloat16), mask=rmask[:, None])


@triton.jit
def _ring_compact_slots_kern(
    k_ring_ptr, v_ring_ptr, pos0_ptr, kept_ptr, n_kept,
    N_LOCAL, NKV, RING_CAP,
    HD: tl.constexpr, MAX_KEEP: tl.constexpr,
):
    """Compact kept tree KV slots [pos0 + kept[i]] -> contiguous [pos0 + i] across ALL local ring layers in 1 launch."""
    pid = tl.program_id(0)
    l_idx = pid // NKV
    kv = pid % NKV
    pos0 = tl.load(pos0_ptr)
    d = tl.arange(0, HD)
    base = (l_idx * NKV + kv) * RING_CAP
    # Stage into registers via sequential reads (k=0 is already at pos0, and kept[i] >= i always for best-first tree!)
    for i in range(1, n_kept):
        src_rel = tl.load(kept_ptr + i)
        if src_rel != i:
            s_slot = (pos0 + src_rel) % RING_CAP
            d_slot = (pos0 + i) % RING_CAP
            tl.store(k_ring_ptr + (base + d_slot) * HD + d, tl.load(k_ring_ptr + (base + s_slot) * HD + d))
            tl.store(v_ring_ptr + (base + d_slot) * HD + d, tl.load(v_ring_ptr + (base + s_slot) * HD + d))


@triton.jit
def _prefill_ring_swa_flash_kern(
    q_ptr, k_ring_ptr, v_ring_ptr, out_ptr,
    T, p0, RING_CAP, WINDOW, G, qk_scale,
    sq_h, sq_t, sk_kv, sk_n, sout_h, sout_t,
    HD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Zero-copy GQA FlashAttention for sliding-window prefill reading directly from ring buffer."""
    h = tl.program_id(0)
    mb = tl.program_id(1)
    kv = h // G
    rm = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    mmask = rm < T
    q_pos = p0 + rm
    d = tl.arange(0, HD)
    q = tl.load(q_ptr + h * sq_h + rm[:, None] * sq_t + d[None, :], mask=mmask[:, None], other=0.0)

    # Tightest window covering this BLOCK_M tile of queries
    tile_start = tl.maximum(0, p0 + mb * BLOCK_M - (WINDOW - 1))
    tile_end = tl.minimum(p0 + T, p0 + (mb + 1) * BLOCK_M)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HD], dtype=tl.float32)

    for n0 in range(tile_start, tile_end, BLOCK_N):
        rn = n0 + tl.arange(0, BLOCK_N)
        nmask = rn < tile_end
        slot = rn % RING_CAP
        k = tl.load(k_ring_ptr + kv * sk_kv + slot[:, None] * sk_n + d[None, :], mask=nmask[:, None], other=0.0)
        v = tl.load(v_ring_ptr + kv * sk_kv + slot[:, None] * sk_n + d[None, :], mask=nmask[:, None], other=0.0)
        ok = nmask[None, :] & (rn[None, :] <= q_pos[:, None]) & (rn[None, :] >= (q_pos[:, None] - (WINDOW - 1)))
        s = tl.dot(q, tl.trans(k)) * qk_scale
        s = tl.where(ok, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    out = acc / tl.maximum(l_i[:, None], 1e-12)
    tl.store(out_ptr + h * sout_h + rm[:, None] * sout_t + d[None, :], out.to(tl.bfloat16), mask=mmask[:, None])


@triton.jit
def _prefill_global_flash_kern(
    q_ptr, k_ptr, v_ptr, ks_ptr, vs_ptr, out_ptr,
    T, p0, G, qk_scale,
    sq_h, sq_t, sk_kv, sk_n, ss_kv, ss_n, sout_h, sout_t,
    HD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, IS_INT8: tl.constexpr, GS: tl.constexpr,
):
    """Zero-copy GQA FlashAttention for global NoPE prefill reading INT8 or BF16 KVStore directly."""
    h = tl.program_id(0)
    mb = tl.program_id(1)
    kv = h // G
    rm = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    mmask = rm < T
    q_pos = p0 + rm
    d = tl.arange(0, HD)
    q = tl.load(q_ptr + h * sq_h + rm[:, None] * sq_t + d[None, :], mask=mmask[:, None], other=0.0)
    tile_end = tl.minimum(p0 + T, p0 + (mb + 1) * BLOCK_M)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HD], dtype=tl.float32)

    for n0 in range(0, tile_end, BLOCK_N):
        rn = n0 + tl.arange(0, BLOCK_N)
        nmask = rn < tile_end
        if IS_INT8:
            gg = tl.arange(0, HD // GS)
            ks = tl.reshape(tl.broadcast_to(tl.load(ks_ptr + kv * ss_kv + rn[:, None] * ss_n + gg[None, :], mask=nmask[:, None], other=0.0).to(tl.float32)[:, :, None], (BLOCK_N, HD // GS, GS)), (BLOCK_N, HD))
            vs = tl.reshape(tl.broadcast_to(tl.load(vs_ptr + kv * ss_kv + rn[:, None] * ss_n + gg[None, :], mask=nmask[:, None], other=0.0).to(tl.float32)[:, :, None], (BLOCK_N, HD // GS, GS)), (BLOCK_N, HD))
            k = (tl.load(k_ptr + kv * sk_kv + rn[:, None] * sk_n + d[None, :], mask=nmask[:, None], other=0).to(tl.float32) * ks).to(tl.bfloat16)
            v = (tl.load(v_ptr + kv * sk_kv + rn[:, None] * sk_n + d[None, :], mask=nmask[:, None], other=0).to(tl.float32) * vs).to(tl.bfloat16)
        else:
            k = tl.load(k_ptr + kv * sk_kv + rn[:, None] * sk_n + d[None, :], mask=nmask[:, None], other=0.0)
            v = tl.load(v_ptr + kv * sk_kv + rn[:, None] * sk_n + d[None, :], mask=nmask[:, None], other=0.0)
        ok = nmask[None, :] & (rn[None, :] <= q_pos[:, None])
        s = tl.dot(q, tl.trans(k)) * qk_scale
        s = tl.where(ok, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    out = acc / tl.maximum(l_i[:, None], 1e-12)
    tl.store(out_ptr + h * sout_h + rm[:, None] * sout_t + d[None, :], out.to(tl.bfloat16), mask=mmask[:, None])


@triton.jit
def _swiglu_mul_kern(g_ptr, u_ptr, o_ptr, n_elems, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elems
    g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(o_ptr + offs, (g * tl.sigmoid(g) * u).to(tl.bfloat16), mask=m)


def _fused_swiglu(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    gc = g.contiguous()
    uc = u.contiguous()
    out = torch.empty_like(gc)
    n = gc.numel()
    _swiglu_mul_kern[(triton.cdiv(n, 1024),)](gc, uc, out, n, BLOCK=1024, num_warps=4)
    return out


@triton.jit
def _sigmoid_gate_kern(a_ptr, g_ptr, o_ptr, n_cols, sa0, sg0, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    offs = col_blk * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_cols
    a = tl.load(a_ptr + row * sa0 + offs, mask=m, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * sg0 + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(o_ptr + row * n_cols + offs, (a * tl.sigmoid(g)).to(tl.bfloat16), mask=m)


@triton.jit
def _transpose_sigmoid_gate_kern(
    a_ptr, g_ptr, o_ptr, NH, T, sa_h, sa_t, sg_t,
    HD: tl.constexpr,
):
    """Zero-copy fuse a_out (NH, T, HD) transpose + strided gate (T, NH*HD) sigmoid -> (T, NH*HD)."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, HD)
    a = tl.load(a_ptr + h * sa_h + t * sa_t + d).to(tl.float32)
    g = tl.load(g_ptr + t * sg_t + h * HD + d).to(tl.float32)
    tl.store(o_ptr + t * (NH * HD) + h * HD + d, (a * tl.sigmoid(g)).to(tl.bfloat16))


def _fused_sigmoid_gate_nhtd(a_nhtd: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Zero-copy transpose + sigmoid gate directly from a_out (NH, T, HD) and strided gate (T, NH*HD)."""
    NH, T, HD = a_nhtd.shape
    out = torch.empty((T, NH * HD), device=a_nhtd.device, dtype=torch.bfloat16)
    _transpose_sigmoid_gate_kern[(T, NH)](
        a_nhtd, g, out, NH, T, a_nhtd.stride(0), a_nhtd.stride(1), g.stride(0),
        HD=HD, num_warps=2,
    )
    return out


def _fused_sigmoid_gate(a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Zero-copy strided sigmoid gate: handles sliced non-contiguous gate from fused QKVG."""
    T, C = a.shape
    out = torch.empty((T, C), device=a.device, dtype=torch.bfloat16)
    _sigmoid_gate_kern[(T, triton.cdiv(C, 1024))](
        a, g, out, C, a.stride(0), g.stride(0), BLOCK=1024, num_warps=4
    )
    return out


class MuseGlimmerDecoder:
    """Native Blackwell sm_120 NVFP4 decoder for Muse Glimmer 1.5 30B (text-only)."""

    def __init__(
        self,
        layers: list[dict],
        embed: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        lm_head: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        final_norm: torch.Tensor,
        cfg: dict,
        max_len: int = 131072,
        kv_mode: str = "int8",
        prefill_w4a4: bool = True,
        device: str | torch.device = "cuda",
        capture_layers: tuple[int, ...] = DEFAULT_CAPTURE_LAYERS,
    ):
        self.layers = layers
        self.embed_w, self.embed_s, self.embed_s2 = embed
        self.lm_head_w, self.lm_head_s, self.lm_head_s2 = lm_head
        self.final_norm = final_norm
        self.cfg = cfg
        self.dev = torch.device(device)
        self.dtype = torch.bfloat16

        self.n_layers = int(cfg["num_hidden_layers"])
        self.d = int(cfg["hidden_size"])
        self.ff = int(cfg["intermediate_size"])
        self.nh = int(cfg["num_attention_heads"])
        self.nkv = int(cfg["num_key_value_heads"])
        self.hd = int(cfg["head_dim"])
        self.vocab = int(cfg["vocab_size"])
        self.window = int(cfg.get("sliding_window", 2048))
        self.rms_eps = float(cfg.get("rms_norm_eps", 1e-5))
        self.post_eps = float(cfg.get("post_norm_eps", 1e-8))
        self.qk_scale_factor = float(cfg.get("qk_scale_factor", 3.87))
        self.attn_scale = self.hd ** -0.5
        self.output_multiplier = float(cfg.get("output_multiplier", 0.19611613513818404))
        self.softcap = float(cfg.get("final_logit_softcapping", 20.0))
        self.prefill_w4a4 = bool(prefill_w4a4)
        self.max_len = int(max_len)
        self.kv_mode = kv_mode

        self.layer_types: list[str] = list(cfg["layer_types"])
        self.rope_thetas: list[float] = list(cfg.get("layer_rope_theta", [500000.0 if t == "sliding_attention" else 0.0 for t in self.layer_types]))
        self.local_map: list[int] = []
        self.global_map: list[int] = []
        n_local = 0
        n_global = 0
        for i, lt in enumerate(self.layer_types):
            if lt == "full_attention":
                self.local_map.append(-1)
                self.global_map.append(n_global)
                n_global += 1
            else:
                self.local_map.append(n_local)
                self.global_map.append(-1)
                n_local += 1
        self.n_local = n_local
        self.n_global = n_global

        # Fixed sliding-window ring buffer (4096 slots >= 2048 window + 2048 chunk)
        self.ring_cap = max(4096, self.window + 2048)
        self.k_ring = torch.zeros((self.n_local, self.nkv, self.ring_cap, self.hd), device=self.dev, dtype=torch.bfloat16)
        self.v_ring = torch.zeros((self.n_local, self.nkv, self.ring_cap, self.hd), device=self.dev, dtype=torch.bfloat16)

        # Global NoPE KVStore (BF16 / INT8 / INT4) — tuned splits_target avoids empty splits at short/medium ctx
        self.global_kv = KVStore(self.n_global, self.nkv, self.max_len, self.hd, kv_mode, self.dev, splits_target=256)

        # RoPE cos/sin table for sliding layers (theta = 500000.0)
        self._build_rope(self.max_len)

        # DFlash-2 aux capture setup (captures hidden_states BEFORE layer i)
        self.capture_layers = tuple(capture_layers)
        self._capture_slot = {li: idx for idx, li in enumerate(self.capture_layers)}
        self.capture_enabled = False
        self._aux_buf: torch.Tensor | None = None
        # Optional pre-sliced DFlash-2 fc weights for 5x smaller streamed context projection
        self._fc_slices: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None

        # Pre-allocated static buffers for CUDA-graphed step/verify (M=1, M=16, etc.)
        self._step_graphs: dict[int, tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor]]] = {}
        self._ar16 = torch.arange(16, device=self.dev, dtype=torch.long)
        self._eos_idx: torch.Tensor | None = None
        self._prefix_cache: OrderedDict[tuple[int, ...], dict] = OrderedDict()
        self._prefix_cache_max = 4

        # Reuse buffers for ring attention
        self._ring_bufs: dict[int, torch.Tensor] = {}

    def _build_rope(self, max_len: int):
        theta = 500000.0
        for th in self.rope_thetas:
            if th > 0.0:
                theta = float(th)
                break
        inv = 1.0 / (theta ** (torch.arange(0, self.hd, 2, device=self.dev, dtype=torch.float32) / self.hd))
        pos = torch.arange(max_len, device=self.dev, dtype=torch.float32)
        freqs = pos[:, None] * inv[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        self.cos = emb.cos().to(torch.bfloat16)
        self.sin = emb.sin().to(torch.bfloat16)

    def set_eos_mask(self, eos_ids):
        if not eos_ids:
            self._eos_idx = None
        else:
            self._eos_idx = torch.tensor(list(eos_ids), device=self.dev, dtype=torch.long)

    def clear_kv(self):
        self.k_ring.zero_()
        self.v_ring.zero_()
        self.global_kv.k.zero_()
        self.global_kv.v.zero_()
        if self.global_kv.mode != "bf16":
            self.global_kv.ks.zero_()
            self.global_kv.vs.zero_()

    def clear_prefix_cache(self):
        self._prefix_cache.clear()

    def raw_embed(self, tok_ids: torch.Tensor) -> torch.Tensor:
        """Un-normed NVFP4 token embedding lookup for DFlash-2 drafter."""
        return nvfp4_embed_lookup(tok_ids, self.embed_w, self.embed_s, self.embed_s2, apply_norm=False)

    def normed_embed(self, tok_ids: torch.Tensor) -> torch.Tensor:
        """Scaleless-RMSNorm'd NVFP4 token embedding lookup for Muse Glimmer target."""
        return nvfp4_embed_lookup(
            tok_ids, self.embed_w, self.embed_s, self.embed_s2, apply_norm=True, eps=self.rms_eps
        )

    def apply_lm_head(self, h: torch.Tensor, apply_softcap: bool = True) -> torch.Tensor:
        logits = w4_nvfp4(h, self.lm_head_w, self.lm_head_s, self.lm_head_s2)
        if apply_softcap:
            lf = logits.float() * (self.output_multiplier / self.softcap)
            logits = (torch.tanh(lf) * self.softcap).to(torch.bfloat16)
        return logits

    def greedy(self, logits: torch.Tensor) -> torch.Tensor:
        if self._eos_idx is not None:
            logits = logits.clone()
            logits.index_fill_(-1, self._eos_idx, float("-inf"))
        return logits.argmax(dim=-1)

    @classmethod
    def from_nvfp4(
        cls,
        model_dir: str | Path,
        max_len: int = 131072,
        kv_mode: str = "int8",
        prefill_w4a4: bool = True,
        device: str | torch.device = "cuda",
        vram_guard: VRAMGuard | None = None,
        progress_cb: Callable[[str, float, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> "MuseGlimmerDecoder":
        from safetensors import safe_open

        guard = vram_guard or VRAMGuard()
        p = Path(model_dir)
        raw_cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        tc = raw_cfg.get("text_config", raw_cfg)
        dev = torch.device(device)

        idx_path = p / "model.safetensors.index.json"
        if not idx_path.exists():
            raise FileNotFoundError(f"missing model.safetensors.index.json in {p}")
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        # Filter out vision encoder / projector shards for text-only inference
        needed_shards = sorted({
            sh for k, sh in wmap.items()
            if not k.startswith("model.vision_tower") and not k.startswith("model.multi_modal_projector")
        })

        def _check_cancel():
            if cancel_check is not None and cancel_check():
                raise LoadCancelledError("Muse Glimmer load cancelled")

        handles: dict[str, object] = {}
        layers: list[dict] = []
        embed = None
        lm_head = None
        final_norm = None

        try:
            for sh in needed_shards:
                handles[sh] = safe_open(str(p / sh), framework="pt", device=str(dev))

            def _get(name: str) -> torch.Tensor:
                sh = wmap[name]
                return handles[sh].get_tensor(name)

            def _get_opt(name: str) -> torch.Tensor | None:
                sh = wmap.get(name)
                if sh is None:
                    return None
                return handles[sh].get_tensor(name)

            _check_cancel()
            if progress_cb:
                progress_cb("weights", 0.05, "Loading NVFP4 embeddings & LM head")

            embed = (
                _get("model.language_model.embed_tokens.weight").contiguous(),
                _get("model.language_model.embed_tokens.weight_scale").contiguous(),
                _get("model.language_model.embed_tokens.weight_scale_2").to(torch.float32).reshape(()).contiguous(),
            )
            lm_head = (
                _get("lm_head.weight").contiguous(),
                _get("lm_head.weight_scale").contiguous(),
                _get("lm_head.weight_scale_2").to(torch.float32).reshape(()).contiguous(),
            )
            final_norm = _get("model.language_model.norm.weight").to(torch.float32).contiguous()

            n_layers = int(tc["num_hidden_layers"])
            for i in range(n_layers):
                _check_cancel()
                if progress_cb and (i % 4 == 0 or i == n_layers - 1):
                    progress_cb("weights", 0.10 + 0.78 * ((i + 1) / n_layers), f"Loading layer {i + 1}/{n_layers}")

                lp = f"model.language_model.layers.{i}"
                # Fuse q_proj (4096), k_proj (256), v_proj (256), gate_proj (4096) -> 8704 rows
                q_w, q_s, q_s2 = _get(f"{lp}.self_attn.q_proj.weight"), _get(f"{lp}.self_attn.q_proj.weight_scale"), _get(f"{lp}.self_attn.q_proj.weight_scale_2").to(torch.float32).reshape(())
                k_w, k_s, k_s2 = _get(f"{lp}.self_attn.k_proj.weight"), _get(f"{lp}.self_attn.k_proj.weight_scale"), _get(f"{lp}.self_attn.k_proj.weight_scale_2").to(torch.float32).reshape(())
                v_w, v_s, v_s2 = _get(f"{lp}.self_attn.v_proj.weight"), _get(f"{lp}.self_attn.v_proj.weight_scale"), _get(f"{lp}.self_attn.v_proj.weight_scale_2").to(torch.float32).reshape(())
                g_w, g_s, g_s2 = _get(f"{lp}.self_attn.gate_proj.weight"), _get(f"{lp}.self_attn.gate_proj.weight_scale"), _get(f"{lp}.self_attn.gate_proj.weight_scale_2").to(torch.float32).reshape(())

                qkvg_w = torch.cat([q_w, k_w, v_w, g_w], dim=0).contiguous()
                qkvg_s = torch.cat([q_s, k_s, v_s, g_s], dim=0).contiguous()
                qkvg_row_s2 = torch.cat([
                    q_s2.expand(q_w.shape[0]),
                    k_s2.expand(k_w.shape[0]),
                    v_s2.expand(v_w.shape[0]),
                    g_s2.expand(g_w.shape[0]),
                ], dim=0).contiguous()
                shared_qkvg_s2 = (
                    float(q_s2.item()) == float(k_s2.item()) == float(v_s2.item()) == float(g_s2.item())
                )
                qkvg_s2_scalar = q_s2.contiguous() if shared_qkvg_s2 else None
                del q_w, q_s, k_w, k_s, v_w, v_s, g_w, g_s

                o_w = _get(f"{lp}.self_attn.o_proj.weight").contiguous()
                o_s = _get(f"{lp}.self_attn.o_proj.weight_scale").contiguous()
                o_s2 = _get(f"{lp}.self_attn.o_proj.weight_scale_2").to(torch.float32).reshape(()).contiguous()

                mg_w = _get(f"{lp}.mlp.gate_proj.weight").contiguous()
                mg_s = _get(f"{lp}.mlp.gate_proj.weight_scale").contiguous()
                mg_s2 = _get(f"{lp}.mlp.gate_proj.weight_scale_2").to(torch.float32).reshape(()).contiguous()
                mg_in = _get_opt(f"{lp}.mlp.gate_proj.input_scale")
                if mg_in is not None:
                    mg_in = mg_in.to(torch.float32).reshape(()).contiguous()

                mu_w = _get(f"{lp}.mlp.up_proj.weight").contiguous()
                mu_s = _get(f"{lp}.mlp.up_proj.weight_scale").contiguous()
                mu_s2 = _get(f"{lp}.mlp.up_proj.weight_scale_2").to(torch.float32).reshape(()).contiguous()
                mu_in = _get_opt(f"{lp}.mlp.up_proj.input_scale")
                if mu_in is not None:
                    mu_in = mu_in.to(torch.float32).reshape(()).contiguous()

                md_w = _get(f"{lp}.mlp.down_proj.weight").contiguous()
                md_s = _get(f"{lp}.mlp.down_proj.weight_scale").contiguous()
                md_s2 = _get(f"{lp}.mlp.down_proj.weight_scale_2").to(torch.float32).reshape(()).contiguous()
                md_in = _get_opt(f"{lp}.mlp.down_proj.input_scale")
                if md_in is not None:
                    md_in = md_in.to(torch.float32).reshape(()).contiguous()

                # Centered RMSNorm weights: pre-add 1.0 in FP32
                # Precompute cuBLASLt SWIZZLE_32_4_4 scales for 910-TFLOPS W4A4 prefill (~1.6 GiB total)
                qkvg_swiz = swizzle_nvfp4_scales_32_4_4(qkvg_s) if (shared_qkvg_s2 and qkvg_w.shape[0] % 128 == 0 and qkvg_s.shape[1] % 4 == 0) else None
                o_swiz = swizzle_nvfp4_scales_32_4_4(o_s) if (o_w.shape[0] % 128 == 0 and o_s.shape[1] % 4 == 0) else None
                mg_swiz = swizzle_nvfp4_scales_32_4_4(mg_s) if (mg_w.shape[0] % 128 == 0 and mg_s.shape[1] % 4 == 0) else None
                mu_swiz = swizzle_nvfp4_scales_32_4_4(mu_s) if (mu_w.shape[0] % 128 == 0 and mu_s.shape[1] % 4 == 0) else None
                md_swiz = swizzle_nvfp4_scales_32_4_4(md_s) if (md_w.shape[0] % 128 == 0 and md_s.shape[1] % 4 == 0) else None
                layers.append({
                    "qkvg_w": qkvg_w,
                    "qkvg_s": qkvg_s,
                    "qkvg_swiz": qkvg_swiz,
                    "qkvg_row_s2": qkvg_row_s2,
                    "qkvg_s2_scalar": qkvg_s2_scalar,
                    "o_w": o_w,
                    "o_s": o_s,
                    "o_swiz": o_swiz,
                    "o_s2": o_s2,
                    "mg_w": mg_w,
                    "mg_s": mg_s,
                    "mg_swiz": mg_swiz,
                    "mg_s2": mg_s2,
                    "mg_in": mg_in,
                    "mu_w": mu_w,
                    "mu_s": mu_s,
                    "mu_swiz": mu_swiz,
                    "mu_s2": mu_s2,
                    "mu_in": mu_in,
                    "md_w": md_w,
                    "md_s": md_s,
                    "md_swiz": md_swiz,
                    "md_s2": md_s2,
                    "md_in": md_in,
                    "ln_in": (_get(f"{lp}.input_layernorm.weight").to(torch.float32) + 1.0).contiguous(),
                    "ln_post_attn": (_get(f"{lp}.post_attention_layernorm.weight").to(torch.float32) + 1.0).contiguous(),
                    "ln_pre_ff": (_get(f"{lp}.pre_feedforward_layernorm.weight").to(torch.float32) + 1.0).contiguous(),
                    "ln_post_ff": (_get(f"{lp}.post_feedforward_layernorm.weight").to(torch.float32) + 1.0).contiguous(),
                })

            handles.clear()
            if progress_cb:
                progress_cb("kv_cache", 0.90, f"Allocating hybrid KV cache ({kv_mode}, {max_len} ctx)")
            dec = cls(
                layers=layers,
                embed=embed,
                lm_head=lm_head,
                final_norm=final_norm,
                cfg=tc,
                max_len=max_len,
                kv_mode=kv_mode,
                prefill_w4a4=prefill_w4a4,
                device=dev,
            )
            guard.assert_no_spill("muse_glimmer")
            return dec
        except Exception:
            handles.clear()
            release_gpu_objects(layers, embed, lm_head, final_norm)
            raise

    def _ring_attend(
        self,
        loc_idx: int,
        q: torch.Tensor,
        pos0: torch.Tensor,
        tree_mask: torch.Tensor | None = None,
        pos_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """q (NH, T, HD) -> (NH, T, HD) attending causally (or via tree_mask) within sliding window over ring buffer."""
        H, T, D = q.shape
        g = H // self.nkv
        rows = g * T
        qr = q.reshape(self.nkv, rows, D).contiguous()
        out = self._ring_bufs.get(rows)
        if out is None:
            out = torch.empty((self.nkv, rows, D), device=self.dev, dtype=torch.bfloat16)
            self._ring_bufs[rows] = out
        kr = self.k_ring[loc_idx]
        vr = self.v_ring[loc_idx]
        R = 16 if rows <= 16 else 32
        rb = triton.cdiv(rows, R)
        if tree_mask is not None:
            tm = tree_mask
            pidx = pos_idx if pos_idx is not None else (pos0 + torch.arange(T, device=self.dev, dtype=torch.long))
            pidx_c = pidx if pidx.is_contiguous() else pidx.contiguous()
            _ring_swa_attn_tree_kern[(self.nkv, rb)](
                qr, kr, vr, pos0, pidx_c, tm, out,
                T, g, rows, self.ring_cap, self.window, self.attn_scale * LOG2E,
                qr.stride(0), qr.stride(1), kr.stride(0), kr.stride(1),
                tm.stride(0), tm.stride(1), out.stride(0), out.stride(1),
                HD=D, ROWS=R, BLOCK_N=64, num_warps=4, num_stages=2,
            )
        else:
            _ring_swa_attn_kern[(self.nkv, rb)](
                qr, kr, vr, pos0, out,
                T, g, rows, self.ring_cap, self.window, self.attn_scale * LOG2E,
                qr.stride(0), qr.stride(1), kr.stride(0), kr.stride(1),
                out.stride(0), out.stride(1),
                HD=D, ROWS=R, BLOCK_N=64, num_warps=4, num_stages=2,
            )
        return out.view(H, T, D)

    def compact_tree_kv(self, pos0: torch.Tensor, kept_nodes: torch.Tensor):
        """Compact kept tree slots [pos0 + kept_nodes[i]] -> [pos0 + i] across ALL local & global KV layers."""
        n_kept = int(kept_nodes.shape[0])
        if n_kept <= 1:
            return
        kc = kept_nodes.to(self.dev, dtype=torch.long).contiguous()
        _ring_compact_slots_kern[(self.n_local * self.nkv,)](
            self.k_ring, self.v_ring, pos0, kc, n_kept,
            self.n_local, self.nkv, self.ring_cap, HD=self.hd, MAX_KEEP=64, num_warps=4,
        )
        for g_idx in range(self.n_global):
            self.global_kv.compact_slots(g_idx, pos0, kc)

    def _forward_hidden(
        self,
        tok_ids: torch.Tensor,
        pos_idx: torch.Tensor,
        pos0: torch.Tensor | None = None,
        is_prefill: bool = False,
        aux_out: torch.Tensor | None = None,
        ctx_h_out: torch.Tensor | None = None,
        tree_mask: torch.Tensor | None = None,
        kv_pos_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass for T tokens; returns normed last hidden state (T, D) BF16.

        If `kv_pos_idx` is provided, RoPE uses `pos_idx` (e.g. `pos0 + tree_depth`) while
        KV cache writes use `kv_pos_idx` (e.g. `pos0 + arange(T)`) to prevent sibling aliasing.
        """
        T = tok_ids.shape[0]
        h = self.normed_embed(tok_ids)
        q_dim = self.nh * self.hd
        kv_dim = self.nkv * self.hd
        if pos0 is None:
            pos0 = pos_idx[0:1]
        kv_pos = pos_idx if kv_pos_idx is None else kv_pos_idx
        kv_pos_c = kv_pos if kv_pos.is_contiguous() else kv_pos.contiguous()

        x = rms_norm_f32(h, self.layers[0]["ln_in"], self.rms_eps)
        use_w4a4 = is_prefill and self.prefill_w4a4 and T >= 64
        fc_slices = self._fc_slices if ctx_h_out is not None else None
        ctx_started = False

        for i, L in enumerate(self.layers):
            if i in self._capture_slot:
                slot = self._capture_slot[i]
                if fc_slices is not None:
                    fw, fs, fs2 = fc_slices[slot]
                    proj = w4a4_nvfp4(h, fw, fs, fs2) if use_w4a4 else w4_nvfp4(h, fw, fs, fs2)
                    if not ctx_started:
                        ctx_h_out[:T].copy_(proj)
                        ctx_started = True
                    else:
                        ctx_h_out[:T].add_(proj)
                elif aux_out is not None:
                    aux_out[:T, slot * self.d : (slot + 1) * self.d].copy_(h)

            # 1. Fused Q, K, V, Gate projection (cuBLASLt FP4 for prefill when scalar s2 shared; fast 1-launch W4A16 for decode)
            qs2 = L.get("qkvg_s2_scalar")
            if use_w4a4 and qs2 is not None:
                qkvg = w4a4_nvfp4(x, L["qkvg_w"], L["qkvg_s"], qs2, w_swiz=L.get("qkvg_swiz"))
            elif qs2 is not None:
                qkvg = w4_nvfp4(x, L["qkvg_w"], L["qkvg_s"], qs2)
            else:
                qkvg = w4_nvfp4_row_s2(x, L["qkvg_w"], L["qkvg_s"], L["qkvg_row_s2"])
            q_raw = qkvg[:, :q_dim].view(T, self.nh, self.hd)
            k_raw = qkvg[:, q_dim : q_dim + kv_dim].view(T, self.nkv, self.hd)
            v = qkvg[:, q_dim + kv_dim : q_dim + 2 * kv_dim].view(T, self.nkv, self.hd)
            gate = qkvg[:, q_dim + 2 * kv_dim :]

            loc_idx = self.local_map[i]
            is_local = loc_idx >= 0

            # 2. Fused scaleless QK-Norm (* 3.87 on Q) + NeoX RoPE (sliding only)
            q, k = qk_norm_rope_f32(
                q_raw, k_raw, pos_idx,
                self.cos if is_local else None,
                self.sin if is_local else None,
                q_scale=self.qk_scale_factor,
                eps=self.rms_eps,
            )

            # 3. KV write + attention
            if is_local:
                kc = k if k.stride(2) == 1 else k.contiguous()
                vc = v if v.stride(2) == 1 else v.contiguous()
                _ring_swa_write_kern[(T * self.nkv,)](
                    kc, vc, kv_pos_c,
                    self.k_ring[loc_idx], self.v_ring[loc_idx],
                    T, self.nkv, self.ring_cap, kc.stride(0), kc.stride(1), vc.stride(0), vc.stride(1),
                    HD=self.hd, num_warps=4,
                )
                if not is_prefill and T <= 64:
                    a_out = self._ring_attend(loc_idx, q, pos0, tree_mask=tree_mask, pos_idx=pos_idx)
                else:
                    p0 = int(pos0[0].item())
                    if p0 == 0 and T <= self.window:
                        # Fast path for first chunk (covers pp2048!): native GQA FlashAttention, zero copies!
                        a_out = F.scaled_dot_product_attention(
                            q.unsqueeze(0),
                            k.transpose(0, 1).unsqueeze(0),
                            v.transpose(0, 1).unsqueeze(0),
                            is_causal=True, scale=self.attn_scale, enable_gqa=True,
                        ).squeeze(0)
                    else:
                        # Zero-copy Triton GQA sliding-window FlashAttention reading ring buffer directly!
                        a_out = torch.empty_like(q)
                        BM = 64
                        _prefill_ring_swa_flash_kern[(self.nh, triton.cdiv(T, BM))](
                            q, self.k_ring[loc_idx], self.v_ring[loc_idx], a_out,
                            T, p0, self.ring_cap, self.window, self.nh // self.nkv, self.attn_scale * LOG2E,
                            q.stride(0), q.stride(1),
                            self.k_ring[loc_idx].stride(0), self.k_ring[loc_idx].stride(1),
                            a_out.stride(0), a_out.stride(1),
                            HD=self.hd, BLOCK_M=BM, BLOCK_N=64, num_warps=4, num_stages=2,
                        )
            else:
                g_idx = self.global_map[i]
                self.global_kv.write(g_idx, kv_pos_c, k, v)
                if not is_prefill and T <= 64:
                    if tree_mask is not None:
                        a_out = self.global_kv.attend_tree(g_idx, q, pos0, tree_mask, self.attn_scale)
                    else:
                        a_out = self.global_kv.attend(g_idx, q, pos0, self.attn_scale)
                else:
                    p0 = int(pos0[0].item())
                    if p0 == 0:
                        # Fast path for first chunk (covers pp2048!): native GQA FlashAttention, zero dense()!
                        a_out = F.scaled_dot_product_attention(
                            q.unsqueeze(0),
                            k.transpose(0, 1).unsqueeze(0),
                            v.transpose(0, 1).unsqueeze(0),
                            is_causal=True, scale=self.attn_scale, enable_gqa=True,
                        ).squeeze(0)
                    elif self.global_kv.mode in ("int8", "bf16"):
                        # Zero-copy Triton GQA FlashAttention reading INT8/BF16 KVStore directly!
                        a_out = torch.empty_like(q)
                        BM = 64
                        K_g, V_g = self.global_kv.k[g_idx], self.global_kv.v[g_idx]
                        KS_g, VS_g = self.global_kv.ks[g_idx], self.global_kv.vs[g_idx]
                        _prefill_global_flash_kern[(self.nh, triton.cdiv(T, BM))](
                            q, K_g, V_g, KS_g, VS_g, a_out,
                            T, p0, self.nh // self.nkv, self.attn_scale * LOG2E,
                            q.stride(0), q.stride(1),
                            K_g.stride(0), K_g.stride(1),
                            KS_g.stride(0), KS_g.stride(1),
                            a_out.stride(0), a_out.stride(1),
                            HD=self.hd, BLOCK_M=BM, BLOCK_N=64,
                            IS_INT8=(self.global_kv.mode == "int8"), GS=self.global_kv.GS,
                            num_warps=4, num_stages=2,
                        )
                    else:
                        end = p0 + T
                        k_ctx, v_ctx = self.global_kv.dense(g_idx, end)
                        q_pos = torch.arange(p0, end, device=self.dev)[:, None]
                        k_pos = torch.arange(0, end, device=self.dev)[None, :]
                        mask = k_pos <= q_pos
                        a_out = F.scaled_dot_product_attention(
                            q.unsqueeze(0), k_ctx.unsqueeze(0), v_ctx.unsqueeze(0),
                            attn_mask=mask[None, None], scale=self.attn_scale, enable_gqa=True,
                        ).squeeze(0)

            # 4. Zero-copy transpose + sigmoid output gate + o_proj (W4A4 for prefill!)
            gated = _fused_sigmoid_gate_nhtd(a_out, gate)
            if use_w4a4:
                o_out = w4a4_nvfp4(gated, L["o_w"], L["o_s"], L["o_s2"], w_swiz=L.get("o_swiz"))
            else:
                o_out = w4_nvfp4(gated, L["o_w"], L["o_s"], L["o_s2"])

            # 5. Sandwich post_attn_norm (eps=1e-8) + residual + pre_ff_norm (eps=1e-5)
            h, xm = sandwich_add_rms_norm_f32(
                h, o_out, L["ln_post_attn"], L["ln_pre_ff"],
                eps_post=self.post_eps, eps_next=self.rms_eps,
            )

            # 6. SwiGLU MLP (fused W4A16 for decode/verify, single-quant cuBLASLt W4A4 for prefill)
            if use_w4a4 and L.get("mg_swiz") is not None and L.get("mu_swiz") is not None and L.get("md_swiz") is not None:
                xq, xs, xs2 = quantize_nvfp4_act_swizzled(xm)
                mg = w4a4_nvfp4_prequant(xq, xs, xs2, L["mg_w"], L["mg_swiz"], L["mg_s2"])
                mu = w4a4_nvfp4_prequant(xq, xs, xs2, L["mu_w"], L["mu_swiz"], L["mu_s2"])
                aq, asw, as2 = swiglu_quant_nvfp4_swizzled(mg, mu)
                md = w4a4_nvfp4_prequant(aq, asw, as2, L["md_w"], L["md_swiz"], L["md_s2"])
            elif use_w4a4:
                mg = w4a4_nvfp4(xm, L["mg_w"], L["mg_s"], L["mg_s2"])
                mu = w4a4_nvfp4(xm, L["mu_w"], L["mu_s"], L["mu_s2"])
                act = _fused_swiglu(mg, mu)
                md = w4a4_nvfp4(act, L["md_w"], L["md_s"], L["md_s2"])
            else:
                mg = w4_nvfp4(xm, L["mg_w"], L["mg_s"], L["mg_s2"])
                mu = w4_nvfp4(xm, L["mu_w"], L["mu_s"], L["mu_s2"])
                act = _fused_swiglu(mg, mu)
                md = w4_nvfp4(act, L["md_w"], L["md_s"], L["md_s2"])

            # 7. Sandwich post_ff_norm (eps=1e-8) + residual + next layer input_norm (or final_norm)
            nxt_w = self.layers[i + 1]["ln_in"] if i + 1 < self.n_layers else self.final_norm
            h, x = sandwich_add_rms_norm_f32(
                h, md, L["ln_post_ff"], nxt_w,
                eps_post=self.post_eps, eps_next=self.rms_eps,
            )

        return x

    def forward_tokens(
        self,
        tok_ids: torch.Tensor,
        pos_idx: torch.Tensor,
        pos0: torch.Tensor | None = None,
        is_prefill: bool = False,
        aux_out: torch.Tensor | None = None,
        ctx_h_out: torch.Tensor | None = None,
        logits_rows: int = 0,
        apply_softcap: bool = True,
    ) -> torch.Tensor:
        """Forward tokens and return logits (T, V) or (logits_rows, V) BF16."""
        hn = self._forward_hidden(
            tok_ids, pos_idx, pos0=pos0, is_prefill=is_prefill,
            aux_out=aux_out, ctx_h_out=ctx_h_out,
        )
        if logits_rows > 0:
            hn = hn[-logits_rows:]
        return self.apply_lm_head(hn, apply_softcap=apply_softcap)

    def prefill_chunked(
        self,
        prompt_ids: torch.Tensor,
        chunk: int = 2048,
        capture_aux: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Prefill prompt (P,) in chunks, returning (last_logits (1, V), aux/ctx_h or None)."""
        P = int(prompt_ids.shape[0])
        if P > self.max_len:
            raise ValueError(f"Prompt length {P} exceeds max_len {self.max_len}")
        use_ctx = capture_aux and self._fc_slices is not None
        aux_all = None
        if capture_aux:
            width = self.d if use_ctx else (len(self.capture_layers) * self.d)
            aux_all = torch.empty((P, width), device=self.dev, dtype=torch.bfloat16)
        last_logits = None
        for p0 in range(0, P, chunk):
            p1 = min(P, p0 + chunk)
            t_ids = prompt_ids[p0:p1]
            pos = torch.arange(p0, p1, device=self.dev, dtype=torch.long)
            pos0_t = pos[0:1]
            a_slice = None if (not capture_aux or use_ctx) else aux_all[p0:p1]
            c_slice = aux_all[p0:p1] if use_ctx else None
            if p1 == P:
                last_logits = self.forward_tokens(
                    t_ids, pos, pos0=pos0_t, is_prefill=True,
                    aux_out=a_slice, ctx_h_out=c_slice, logits_rows=1,
                )
            else:
                self._forward_hidden(
                    t_ids, pos, pos0=pos0_t, is_prefill=True,
                    aux_out=a_slice, ctx_h_out=c_slice,
                )
        return last_logits, aux_all

    def get_step_graph(self, M: int = 1, capture_aux: bool = False, keep_logits: bool = False):
        """Capture or retrieve a CUDA graph for exact static batch width M (1..16)."""
        key = (M, int(capture_aux), int(keep_logits))
        if key in self._step_graphs:
            return self._step_graphs[key]

        toks = torch.zeros(M, device=self.dev, dtype=torch.long)
        pos0 = torch.zeros(1, device=self.dev, dtype=torch.long)
        pos = torch.arange(M, device=self.dev, dtype=torch.long)
        ar = torch.arange(M, device=self.dev, dtype=torch.long)
        aux = (
            torch.zeros((M, len(self.capture_layers) * self.d), device=self.dev, dtype=torch.bfloat16)
            if capture_aux else None
        )
        out_tok = torch.zeros(M, device=self.dev, dtype=torch.long)
        out_logits = (
            torch.zeros((M, self.vocab), device=self.dev, dtype=torch.bfloat16)
            if keep_logits else None
        )

        def _body():
            torch.add(pos0, ar, out=pos)
            hn = self._forward_hidden(toks, pos, pos0=pos0, is_prefill=False, aux_out=aux)
            lg = self.apply_lm_head(hn, apply_softcap=False)
            if out_logits is not None:
                out_logits.copy_(lg)
            out_tok.copy_(self.greedy(lg))

        # Warmup on side stream (required for CUDA graph capture with Triton autotune)
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(3):
                _body()
        torch.cuda.current_stream().wait_stream(warm)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _body()
        bufs = {
            "toks": toks,
            "pos0": pos0,
            "pos": pos,
            "ar": ar,
            "aux": aux,
            "out_logits": out_logits,
            "out_tok": out_tok,
        }
        self._step_graphs[key] = (g, bufs)
        return g, bufs

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: list[int] | torch.Tensor,
        max_new_tokens: int = 128,
        use_cuda_graphs: bool = True,
        on_token: Callable[[int], None] | None = None,
        stop_tokens: set[int] | None = None,
        stop_event: Any | None = None,
        sampling: Any | None = None,
    ) -> list[int]:
        if isinstance(prompt_ids, list):
            p_ids = torch.tensor(prompt_ids, device=self.dev, dtype=torch.long)
        else:
            p_ids = prompt_ids.to(self.dev, dtype=torch.long)
        P = int(p_ids.shape[0])
        use_sample = sampling is not None and not sampling.is_greedy_unpenalized
        if use_cuda_graphs:
            # Capture step graph BEFORE prefill so warmup replays cannot clobber KV slot 0!
            g, bufs = self.get_step_graph(M=1, capture_aux=False, keep_logits=use_sample)
        self.clear_kv()
        lg, _ = self.prefill_chunked(p_ids, capture_aux=False)
        if use_sample:
            from radan_engine.stability import init_seen_counts
            seen = init_seen_counts(p_ids)
            rng = sampling.make_generator(self.dev)
            first = sampling.sample_token(lg[-1:], seen, rng)
            seen[first] = seen.get(first, 0) + 1
        else:
            seen = None
            rng = None
            first = int(self.greedy(lg[-1:]).item())
        out = [first]
        if on_token is not None:
            on_token(first)
        if (
            max_new_tokens <= 1
            or (stop_tokens and first in stop_tokens)
            or (stop_event is not None and stop_event.is_set())
        ):
            return out

        if use_cuda_graphs:
            bufs["toks"][0] = first
            bufs["pos0"][0] = P
            for step in range(1, max_new_tokens):
                if (stop_event is not None and stop_event.is_set()) or (P + step >= self.max_len):
                    break
                g.replay()
                if use_sample:
                    nxt = sampling.sample_token(bufs["out_logits"][0], seen, rng)
                    seen[nxt] = seen.get(nxt, 0) + 1
                else:
                    nxt = int(bufs["out_tok"][0].item())
                out.append(nxt)
                if on_token is not None:
                    on_token(nxt)
                if stop_tokens and nxt in stop_tokens:
                    break
                bufs["toks"][0] = nxt
                bufs["pos0"][0] = P + step
        else:
            cur = torch.tensor([first], device=self.dev, dtype=torch.long)
            for step in range(1, max_new_tokens):
                if (stop_event is not None and stop_event.is_set()) or (P + step >= self.max_len):
                    break
                pos = torch.tensor([P + step - 1], device=self.dev, dtype=torch.long)
                lg = self.forward_tokens(cur, pos, pos0=pos, is_prefill=False, apply_softcap=False)
                if use_sample:
                    nxt = sampling.sample_token(lg[-1:], seen, rng)
                    seen[nxt] = seen.get(nxt, 0) + 1
                    nxt_t = torch.tensor([nxt], device=self.dev, dtype=torch.long)
                else:
                    nxt_t = self.greedy(lg[-1:])
                    nxt = int(nxt_t.item())
                out.append(nxt)
                if on_token is not None:
                    on_token(nxt)
                if stop_tokens and nxt in stop_tokens:
                    break
                cur = nxt_t
        return out
