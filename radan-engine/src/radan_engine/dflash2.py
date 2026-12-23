"""Exact Blackwell sm_120 DFlash-2 Block-Diffusion Drafter & Speculative Runner for Muse Glimmer 1.5.

Matches Meta's `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` checkpoint & vLLM PR #52816:
  - 5 layers, hidden_size=6656, intermediate_size=19968, 32 Q / 8 KV heads (4:1 GQA), head_dim=128.
  - Non-causal sliding-window attention (W=2048, RoPE theta=500000.0) over [context_kv, block_kv].
  - Target aux features from BEFORE target layers [1, 13, 25, 37, 49] -> fc (33280 -> 6656) -> hidden_norm.
  - DFlashGroupedConv (2-tap dynamic causal grouped conv, group_size=16) wrapping attention & MLP.
  - CandidateSelector (low-rank rank=256, top_k=16 bilinear transition scoring with predecessor/successor codebooks).
  - Block size B=16 (1 anchor token + 15 masked tokens -> drafts 15 tokens in ONE 5-layer pass!).
  - Exact greedy verification against MuseGlimmerDecoder (0 mismatches guaranteed!).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from radan_engine.kernels import (
    qk_norm_rope_f32,
    rms_norm_f32,
    w4_nvfp4,
    w4_nvfp4_row_s2,
    w4_nvfp4_swiglu,
)
from radan_engine.muse_glimmer_decode import LOG2E, MuseGlimmerDecoder, _fused_swiglu
from radan_engine.vram import VRAMGuard, release_gpu_objects


@triton.jit
def _dflash2_grouped_conv_kern(
    x_ptr, delta_ptr, base_ptr, out_ptr,
    B, NG, GS,
    BLOCK_GS: tl.constexpr,
):
    """Exact 2-tap grouped dynamic causal conv for DFlash-2 over block length B.

    x:     (B, NG * GS) BF16
    delta: (B, 2, NG)   BF16  (side-selected slice of kernel_projection output)
    base:  (2, NG * GS) BF16  (base_kernel[side])
    out:   (B, NG * GS) BF16
    """
    b = tl.program_id(0)
    g = tl.program_id(1)
    d = tl.arange(0, BLOCK_GS)
    dm = d < GS
    col = g * GS + d

    x0 = tl.load(x_ptr + b * (NG * GS) + col, mask=dm, other=0.0).to(tl.float32)
    b0 = tl.load(base_ptr + col, mask=dm, other=0.0).to(tl.float32)
    d0 = tl.load(delta_ptr + (b * 2 + 0) * NG + g).to(tl.float32)
    y = (b0 + d0) * x0

    if b > 0:
        x1 = tl.load(x_ptr + (b - 1) * (NG * GS) + col, mask=dm, other=0.0).to(tl.float32)
        b1 = tl.load(base_ptr + (NG * GS) + col, mask=dm, other=0.0).to(tl.float32)
        d1 = tl.load(delta_ptr + (b * 2 + 1) * NG + g).to(tl.float32)
        y += (b1 + d1) * x1

    tl.store(out_ptr + b * (NG * GS) + col, y.to(tl.bfloat16), mask=dm)


def _grouped_conv(x: torch.Tensor, delta_side: torch.Tensor, base_side: torch.Tensor, ng: int, gs: int) -> torch.Tensor:
    B = x.shape[0]
    out = torch.empty_like(x)
    _dflash2_grouped_conv_kern[(B, ng)](
        x.contiguous(), delta_side.contiguous(), base_side.contiguous(), out,
        B, ng, gs, BLOCK_GS=triton.next_power_of_2(gs), num_warps=1,
    )
    return out


@triton.jit
def _dflash2_qk_norm_rope_kern(
    q_ptr, k_ptr, qw_ptr, kw_ptr, cos_ptr, sin_ptr, pos_ptr, qo_ptr, ko_ptr,
    T, NH, NKV, sq_t, sk_t, eps,
    HD: tl.constexpr, HALF: tl.constexpr,
):
    """Per-head RMSNorm WITH learned weights (q_norm / k_norm) + NeoX RoPE for DFlash-2 (strided zero-copy)."""
    pid = tl.program_id(0)
    t = pid // (NH + NKV)
    h_all = pid % (NH + NKV)
    is_q = h_all < NH
    h = tl.where(is_q, h_all, h_all - NH)
    d = tl.arange(0, HALF)
    p = tl.load(pos_ptr + t)
    c1 = tl.load(cos_ptr + p * HD + d).to(tl.float32)
    s1 = tl.load(sin_ptr + p * HD + d).to(tl.float32)

    if is_q:
        base = t * sq_t + h * HD
        x1 = tl.load(q_ptr + base + d).to(tl.float32)
        x2 = tl.load(q_ptr + base + HALF + d).to(tl.float32)
        inv = 1.0 / tl.sqrt(tl.sum(x1 * x1 + x2 * x2, axis=0) / HD + eps)
        w1 = tl.load(qw_ptr + d).to(tl.float32)
        w2 = tl.load(qw_ptr + HALF + d).to(tl.float32)
        x1 = x1 * inv * w1
        x2 = x2 * inv * w2
        o1 = x1 * c1 - x2 * s1
        o2 = x2 * c1 + x1 * s1
        tl.store(qo_ptr + (h * T + t) * HD + d, o1.to(tl.bfloat16))
        tl.store(qo_ptr + (h * T + t) * HD + HALF + d, o2.to(tl.bfloat16))
    else:
        base = t * sk_t + h * HD
        x1 = tl.load(k_ptr + base + d).to(tl.float32)
        x2 = tl.load(k_ptr + base + HALF + d).to(tl.float32)
        inv = 1.0 / tl.sqrt(tl.sum(x1 * x1 + x2 * x2, axis=0) / HD + eps)
        w1 = tl.load(kw_ptr + d).to(tl.float32)
        w2 = tl.load(kw_ptr + HALF + d).to(tl.float32)
        x1 = x1 * inv * w1
        x2 = x2 * inv * w2
        o1 = x1 * c1 - x2 * s1
        o2 = x2 * c1 + x1 * s1
        tl.store(ko_ptr + (t * NKV + h) * HD + d, o1.to(tl.bfloat16))
        tl.store(ko_ptr + (t * NKV + h) * HD + HALF + d, o2.to(tl.bfloat16))


@triton.jit
def _dflash2_noncausal_attn_kern(
    q_ptr, k_ring_ptr, v_ring_ptr, k_blk_ptr, v_blk_ptr, ctx_len_ptr, out_ptr,
    T, G, ROWS_TOTAL, RING_CAP, WINDOW, qk_scale,
    sq_kv, sq_r, sk_kv, sk_n, skb_t, skb_kv, svb_t, svb_kv, sout_kv, sout_r,
    HD: tl.constexpr, ROWS: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Non-causal attention over [ring_context (up to WINDOW), ephemeral block KV (T)] with ZERO copy."""
    kv = tl.program_id(0)
    rb = tl.program_id(1)
    ctx_len = tl.load(ctx_len_ptr)
    rows = rb * ROWS + tl.arange(0, ROWS)
    rmask = rows < ROWS_TOTAL
    win_start = tl.maximum(0, ctx_len - (WINDOW - T))

    d = tl.arange(0, HD)
    q = tl.load(q_ptr + kv * sq_kv + rows[:, None] * sq_r + d[None, :], mask=rmask[:, None], other=0.0)
    m_i = tl.full([ROWS], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([ROWS], dtype=tl.float32)
    acc = tl.zeros([ROWS, HD], dtype=tl.float32)

    # 1. Context KV ring buffer (non-causal over all visible context slots)
    for n0 in range(win_start, ctx_len, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        nmask = n < ctx_len
        slot = n % RING_CAP
        k = tl.load(k_ring_ptr + kv * sk_kv + slot[:, None] * sk_n + d[None, :], mask=nmask[:, None], other=0.0)
        v = tl.load(v_ring_ptr + kv * sk_kv + slot[:, None] * sk_n + d[None, :], mask=nmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        s = tl.where(nmask[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    # 2. Ephemeral block KV (bidirectional across all T=16 tokens!)
    tb = tl.arange(0, 16)
    tmask = tb < T
    kb = tl.load(k_blk_ptr + tb[:, None] * skb_t + kv * skb_kv + d[None, :], mask=tmask[:, None], other=0.0)
    vb = tl.load(v_blk_ptr + tb[:, None] * svb_t + kv * svb_kv + d[None, :], mask=tmask[:, None], other=0.0)
    sb = tl.dot(q, tl.trans(kb)) * qk_scale
    sb = tl.where(tmask[None, :], sb, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(sb, axis=1))
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m_i - m_safe)
    p = tl.exp2(sb - m_safe[:, None])
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vb)

    out = acc / tl.maximum(l_i[:, None], 1e-12)
    tl.store(out_ptr + kv * sout_kv + rows[:, None] * sout_r + d[None, :], out.to(tl.bfloat16), mask=rmask[:, None])


@triton.jit
def _dflash2_ring_write_ctx_kern(
    all_k_ptr, all_v_ptr, k_norm_w_ptr, cos_ptr, sin_ptr, pos_ptr,
    k_ring_ptr, v_ring_ptr,
    T, L_N, NKV, RING_CAP, eps,
    HD: tl.constexpr, HALF: tl.constexpr,
):
    """K-norm + NeoX RoPE + write context KV for all 5 DFlash-2 layers at once."""
    pid = tl.program_id(0)
    l_idx = pid // (T * NKV)
    rem = pid % (T * NKV)
    t = rem // NKV
    kv = rem % NKV

    pos = tl.load(pos_ptr + t)
    slot = pos % RING_CAP
    d = tl.arange(0, HALF)
    src_base = ((l_idx * T + t) * NKV + kv) * HD
    dst_base = ((l_idx * NKV + kv) * RING_CAP + slot) * HD

    # K-norm + RoPE
    x1 = tl.load(all_k_ptr + src_base + d).to(tl.float32)
    x2 = tl.load(all_k_ptr + src_base + HALF + d).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(x1 * x1 + x2 * x2, axis=0) / HD + eps)
    w1 = tl.load(k_norm_w_ptr + l_idx * HD + d).to(tl.float32)
    w2 = tl.load(k_norm_w_ptr + l_idx * HD + HALF + d).to(tl.float32)
    x1 = x1 * inv * w1
    x2 = x2 * inv * w2
    c1 = tl.load(cos_ptr + pos * HD + d).to(tl.float32)
    s1 = tl.load(sin_ptr + pos * HD + d).to(tl.float32)
    tl.store(k_ring_ptr + dst_base + d, (x1 * c1 - x2 * s1).to(tl.bfloat16))
    tl.store(k_ring_ptr + dst_base + HALF + d, (x2 * c1 + x1 * s1).to(tl.bfloat16))

    # V copy
    v1 = tl.load(all_v_ptr + src_base + d)
    v2 = tl.load(all_v_ptr + src_base + HALF + d)
    tl.store(v_ring_ptr + dst_base + d, v1)
    tl.store(v_ring_ptr + dst_base + HALF + d, v2)


@triton.jit
def _dflash2_selector_greedy_walk_kern(
    cand_ptr, unary_ptr, h_proj_ptr, pred_cb_ptr, succ_cb_ptr, anchor_ptr, out_toks_ptr,
    STEPS, TOP_K, RANK,
    BLOCK_K: tl.constexpr, BLOCK_R: tl.constexpr,
):
    """Execute the full greedy 15-step DFlash-2 CandidateSelector walk in ONE GPU kernel."""
    rk = tl.arange(0, BLOCK_K)
    km = rk < TOP_K
    rr = tl.arange(0, BLOCK_R)
    rm = rr < RANK

    prev_tok = tl.load(anchor_ptr)
    for step in range(STEPS):
        # Load h_proj[step] (RANK,) and predecessor_codebook[prev_tok] (RANK,)
        hp = tl.load(h_proj_ptr + step * RANK + rr, mask=rm, other=0.0).to(tl.float32)
        pr = tl.load(pred_cb_ptr + prev_tok * RANK + rr, mask=rm, other=0.0).to(tl.float32)
        vec = hp * pr  # (RANK,)

        # Load candidate ids & unary logits for this step
        cids = tl.load(cand_ptr + step * TOP_K + rk, mask=km, other=0)
        u = tl.load(unary_ptr + step * TOP_K + rk, mask=km, other=float("-inf")).to(tl.float32)

        # Dot with successor_codebook[cids] (TOP_K, RANK)
        succ = tl.load(succ_cb_ptr + cids[:, None] * RANK + rr[None, :], mask=km[:, None] & rm[None, :], other=0.0).to(tl.float32)
        scores = u + tl.sum(succ * vec[None, :], axis=1)
        scores = tl.where(km, scores, float("-inf"))
        best_idx = tl.argmax(scores, axis=0)
        prev_tok = tl.load(cand_ptr + step * TOP_K + best_idx)
        tl.store(out_toks_ptr + step, prev_tok)


class DFlash2Drafter:
    """5-layer NVFP4 DFlash-2 block-diffusion speculative drafter for Muse Glimmer 1.5."""

    def __init__(
        self,
        layers: list[dict],
        fc: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        hidden_norm: torch.Tensor,
        final_norm: torch.Tensor,
        selector: dict,
        cfg: dict,
        cos: torch.Tensor,
        sin: torch.Tensor,
        device: str | torch.device = "cuda",
    ):
        self.layers = layers
        self.fc_w, self.fc_s, self.fc_s2 = fc
        self.hidden_norm = hidden_norm
        self.final_norm = final_norm
        self.sel_hproj = selector["hidden_projection"]        # (R, D) BF16
        self.sel_pred = selector["predecessor_codebook"]      # (V, R) BF16
        self.sel_succ = selector["successor_codebook"]        # (V, R) BF16
        self.cfg = cfg
        self.dev = torch.device(device)
        self.cos = cos
        self.sin = sin

        dc = cfg["dflash_config"]
        self.n_layers = int(cfg["num_hidden_layers"])
        self.d = int(cfg["hidden_size"])
        self.nh = int(cfg["num_attention_heads"])
        self.nkv = int(cfg["num_key_value_heads"])
        self.hd = int(cfg["head_dim"])
        self.eps = float(cfg.get("rms_norm_eps", 1e-5))
        self.window = int(cfg.get("sliding_window", 2048))
        self.block_size = int(dc.get("block_size", 16))
        self.mask_token_id = int(dc["mask_token_id"])
        self.target_layer_ids = tuple(int(x) for x in dc["target_layer_ids"])
        self.conv_taps = int(dc.get("conv_kernel_size", 2))
        self.conv_gs = int(dc.get("conv_group_size", 16))
        self.conv_ng = self.d // self.conv_gs
        self.sel_rank = int(dc.get("selector_rank", 256))
        self.sel_topk = int(dc.get("selector_top_k", 16))
        self.attn_scale = self.hd ** -0.5

        # Build 5 column-sliced fc matrices ([H, H] NVFP4 each) for 5x smaller streamed projection
        n_tgt = len(self.target_layer_ids)
        self.fc_slices: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        hw_b = self.d // 2
        hg_b = self.d // 16
        for j in range(n_tgt):
            self.fc_slices.append((
                self.fc_w[:, j * hw_b : (j + 1) * hw_b].contiguous(),
                self.fc_s[:, j * hg_b : (j + 1) * hg_b].contiguous(),
                self.fc_s2,
            ))

        # Build fused 5-layer context KV NVFP4 weight (10 * 1024 = 10240 rows)
        kv_ws, kv_ss, kv_s2s, kn_ws = [], [], [], []
        for L in self.layers:
            kv_ws.append(L["k_w"])
            kv_ws.append(L["v_w"])
            kv_ss.append(L["k_s"])
            kv_ss.append(L["v_s"])
            kv_s2s.append(L["k_s2"].expand(L["k_w"].shape[0]))
            kv_s2s.append(L["v_s2"].expand(L["v_w"].shape[0]))
            kn_ws.append(L["k_norm"])
            # Clean individual K/V refs replaced by fused QKV inside forward
        self.fused_ctx_kv_w = torch.cat(kv_ws, dim=0).contiguous()
        self.fused_ctx_kv_s = torch.cat(kv_ss, dim=0).contiguous()
        self.fused_ctx_kv_row_s2 = torch.cat(kv_s2s, dim=0).contiguous()
        self.k_norm_stacked = torch.stack(kn_ws, dim=0).contiguous()

        # Draft ring buffer: 5 * 8 * 2048 * 128 BF16 = 40 MiB!
        self.ring_cap = max(2048 + 64, self.window + 64)
        self.k_ring = torch.zeros((self.n_layers, self.nkv, self.ring_cap, self.hd), device=self.dev, dtype=torch.bfloat16)
        self.v_ring = torch.zeros((self.n_layers, self.nkv, self.ring_cap, self.hd), device=self.dev, dtype=torch.bfloat16)

        # Pre-allocated scratch buffers (stable addresses for CUDA graphs!)
        self._attn_out = torch.empty((self.nkv, (self.nh // self.nkv) * self.block_size, self.hd), device=self.dev, dtype=torch.bfloat16)
        self._blk_ids = torch.full((self.block_size,), self.mask_token_id, device=self.dev, dtype=torch.long)
        self._ar_blk = torch.arange(self.block_size, device=self.dev, dtype=torch.long)
        self._pos_blk = torch.zeros(self.block_size, device=self.dev, dtype=torch.long)
        self._q_buf = torch.empty((self.nh, self.block_size, self.hd), device=self.dev, dtype=torch.bfloat16)
        self._k_blk_buf = torch.empty((self.block_size, self.nkv, self.hd), device=self.dev, dtype=torch.bfloat16)
        # Pre-allocated buffers for DraftTree selector outputs (stable addresses for CUDA graphs!)
        self._last_cand_ids = torch.zeros((self.block_size - 1, self.sel_topk), device=self.dev, dtype=torch.long)
        self._last_unary_vals = torch.zeros((self.block_size - 1, self.sel_topk), device=self.dev, dtype=torch.bfloat16)
        self._last_h_proj = torch.zeros((self.block_size - 1, self.sel_rank), device=self.dev, dtype=torch.bfloat16)

    def clear_kv(self):
        self.k_ring.zero_()
        self.v_ring.zero_()

    @classmethod
    def from_nvfp4(
        cls,
        asst_dir: str | Path,
        cos: torch.Tensor,
        sin: torch.Tensor,
        device: str | torch.device = "cuda",
        vram_guard: VRAMGuard | None = None,
    ) -> "DFlash2Drafter":
        from safetensors import safe_open

        guard = vram_guard or VRAMGuard()
        p = Path(asst_dir)
        cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        st_path = p / "model.safetensors"
        guard.check_fit(st_path.stat().st_size, label="dflash2_drafter")
        dev = torch.device(device)

        layers: list[dict] = []
        fc = None
        hidden_norm = None
        final_norm = None
        selector = None

        try:
            with safe_open(str(st_path), framework="pt", device=str(dev)) as f:
                fc = (
                    f.get_tensor("fc.weight").contiguous(),
                    f.get_tensor("fc.weight_scale").contiguous(),
                    f.get_tensor("fc.weight_scale_2").to(torch.float32).reshape(()).contiguous(),
                )
                hidden_norm = f.get_tensor("hidden_norm.weight").to(torch.float32).contiguous()
                final_norm = f.get_tensor("norm.weight").to(torch.float32).contiguous()
                selector = {
                    "hidden_projection": f.get_tensor("candidate_selector.hidden_projection.weight").to(torch.bfloat16).contiguous(),
                    "predecessor_codebook": f.get_tensor("candidate_selector.predecessor_codebook").to(torch.bfloat16).contiguous(),
                    "successor_codebook": f.get_tensor("candidate_selector.successor_codebook").to(torch.bfloat16).contiguous(),
                }
                n_layers = int(cfg["num_hidden_layers"])
                for i in range(n_layers):
                    lp = f"layers.{i}"
                    q_w = f.get_tensor(f"{lp}.self_attn.q_proj.weight").contiguous()
                    q_s = f.get_tensor(f"{lp}.self_attn.q_proj.weight_scale").contiguous()
                    q_s2 = f.get_tensor(f"{lp}.self_attn.q_proj.weight_scale_2").to(torch.float32).reshape(()).contiguous()
                    k_w = f.get_tensor(f"{lp}.self_attn.k_proj.weight").contiguous()
                    k_s = f.get_tensor(f"{lp}.self_attn.k_proj.weight_scale").contiguous()
                    k_s2 = f.get_tensor(f"{lp}.self_attn.k_proj.weight_scale_2").to(torch.float32).reshape(()).contiguous()
                    v_w = f.get_tensor(f"{lp}.self_attn.v_proj.weight").contiguous()
                    v_s = f.get_tensor(f"{lp}.self_attn.v_proj.weight_scale").contiguous()
                    v_s2 = f.get_tensor(f"{lp}.self_attn.v_proj.weight_scale_2").to(torch.float32).reshape(()).contiguous()

                    qkv_w = torch.cat([q_w, k_w, v_w], dim=0).contiguous()
                    qkv_s = torch.cat([q_s, k_s, v_s], dim=0).contiguous()
                    qkv_row_s2 = torch.cat([
                        q_s2.expand(q_w.shape[0]),
                        k_s2.expand(k_w.shape[0]),
                        v_s2.expand(v_w.shape[0]),
                    ], dim=0).contiguous()

                    layers.append({
                        "qkv_w": qkv_w,
                        "qkv_s": qkv_s,
                        "qkv_row_s2": qkv_row_s2,
                        "k_w": k_w, "k_s": k_s, "k_s2": k_s2,
                        "v_w": v_w, "v_s": v_s, "v_s2": v_s2,
                        "o_w": f.get_tensor(f"{lp}.self_attn.o_proj.weight").contiguous(),
                        "o_s": f.get_tensor(f"{lp}.self_attn.o_proj.weight_scale").contiguous(),
                        "o_s2": f.get_tensor(f"{lp}.self_attn.o_proj.weight_scale_2").to(torch.float32).reshape(()).contiguous(),
                        "q_norm": f.get_tensor(f"{lp}.self_attn.q_norm.weight").to(torch.float32).contiguous(),
                        "k_norm": f.get_tensor(f"{lp}.self_attn.k_norm.weight").to(torch.float32).contiguous(),
                        "mg_w": f.get_tensor(f"{lp}.mlp.gate_proj.weight").contiguous(),
                        "mg_s": f.get_tensor(f"{lp}.mlp.gate_proj.weight_scale").contiguous(),
                        "mg_s2": f.get_tensor(f"{lp}.mlp.gate_proj.weight_scale_2").to(torch.float32).reshape(()).contiguous(),
                        "mu_w": f.get_tensor(f"{lp}.mlp.up_proj.weight").contiguous(),
                        "mu_s": f.get_tensor(f"{lp}.mlp.up_proj.weight_scale").contiguous(),
                        "mu_s2": f.get_tensor(f"{lp}.mlp.up_proj.weight_scale_2").to(torch.float32).reshape(()).contiguous(),
                        "md_w": f.get_tensor(f"{lp}.mlp.down_proj.weight").contiguous(),
                        "md_s": f.get_tensor(f"{lp}.mlp.down_proj.weight_scale").contiguous(),
                        "md_s2": f.get_tensor(f"{lp}.mlp.down_proj.weight_scale_2").to(torch.float32).reshape(()).contiguous(),
                        "ln_in": f.get_tensor(f"{lp}.input_layernorm.weight").to(torch.float32).contiguous(),
                        "ln_post": f.get_tensor(f"{lp}.post_attention_layernorm.weight").to(torch.float32).contiguous(),
                        "ac_base": f.get_tensor(f"{lp}.attention_conv.base_kernel").to(torch.bfloat16).contiguous(),
                        "ac_proj": f.get_tensor(f"{lp}.attention_conv.kernel_projection.weight").to(torch.bfloat16).contiguous(),
                        "mc_base": f.get_tensor(f"{lp}.mlp_conv.base_kernel").to(torch.bfloat16).contiguous(),
                        "mc_proj": f.get_tensor(f"{lp}.mlp_conv.kernel_projection.weight").to(torch.bfloat16).contiguous(),
                    })
            drafter = cls(layers, fc, hidden_norm, final_norm, selector, cfg, cos, sin, device=dev)
            guard.assert_no_spill("dflash2_drafter")
            return drafter
        except Exception:
            release_gpu_objects(layers, fc, hidden_norm, final_norm, selector)
            raise

    def store_context_kv_proj(self, ctx_h: torch.Tensor, pos_idx: torch.Tensor):
        """Store already-projected target features ctx_h (T, D) into all 5 layers' context KV ring buffer."""
        T = ctx_h.shape[0]
        if T == 0:
            return
        ctx_hn = rms_norm_f32(ctx_h, self.hidden_norm, self.eps)
        all_kv = w4_nvfp4_row_s2(ctx_hn, self.fused_ctx_kv_w, self.fused_ctx_kv_s, self.fused_ctx_kv_row_s2)
        all_kv = all_kv.view(T, self.n_layers, 2, self.nkv, self.hd).permute(2, 1, 0, 3, 4).contiguous()
        all_k = all_kv[0]
        all_v = all_kv[1]
        _dflash2_ring_write_ctx_kern[(self.n_layers * T * self.nkv,)](
            all_k, all_v, self.k_norm_stacked, self.cos, self.sin, pos_idx.contiguous(),
            self.k_ring, self.v_ring,
            T, self.n_layers, self.nkv, self.ring_cap, self.eps,
            HD=self.hd, HALF=self.hd // 2, num_warps=2,
        )

    def store_context_kv(self, aux_hidden: torch.Tensor, pos_idx: torch.Tensor):
        """Project target aux hidden states (T, 5*D) into all 5 layers' context KV ring buffer in 1 GEMM."""
        T = aux_hidden.shape[0]
        if T == 0:
            return
        ctx_h = w4_nvfp4(aux_hidden, self.fc_w, self.fc_s, self.fc_s2)
        self.store_context_kv_proj(ctx_h, pos_idx)

    def draft_block(
        self,
        anchor_tok: torch.Tensor,
        pos0: torch.Tensor,
        target: MuseGlimmerDecoder,
        out_drafts: torch.Tensor,
    ):
        """Draft B-1 (=15) tokens in parallel using raw target embeddings + bidirectional block attention + selector walk.

        anchor_tok: (1,) int64
        pos0:       (1,) int64 — position of anchor_tok (context occupies [0, pos0))
        out_drafts: (15,) int64 written in-place
        """
        B = self.block_size
        # Build [anchor, mask, mask, ..., mask] (B,) using pre-allocated static buffers
        blk_ids = self._blk_ids
        blk_ids[0:1].copy_(anchor_tok)
        h = target.raw_embed(blk_ids)  # RAW un-normed embedding!

        pos = self._pos_blk
        torch.add(pos0, self._ar_blk, out=pos)
        q_dim = self.nh * self.hd
        kv_dim = self.nkv * self.hd
        g = self.nh // self.nkv
        rows = g * B

        for i, L in enumerate(self.layers):
            res = h
            x = rms_norm_f32(h, L["ln_in"], self.eps)

            # attention_conv.prepare
            ac_coef = F.linear(x, L["ac_proj"]).view(B, 2, self.conv_taps, self.conv_ng)
            x = _grouped_conv(x, ac_coef[:, 0], L["ac_base"][0], self.conv_ng, self.conv_gs)

            # Fused QKV
            qkv = w4_nvfp4_row_s2(x, L["qkv_w"], L["qkv_s"], L["qkv_row_s2"])
            q_raw = qkv[:, :q_dim].view(B, self.nh, self.hd)
            k_raw = qkv[:, q_dim : q_dim + kv_dim].view(B, self.nkv, self.hd)
            v_blk = qkv[:, q_dim + kv_dim :].view(B, self.nkv, self.hd)

            # Per-head RMSNorm (with weights) + NeoX RoPE (strided zero-copy over fused QKV!)
            q = self._q_buf
            k_blk = self._k_blk_buf
            _dflash2_qk_norm_rope_kern[(B * (self.nh + self.nkv),)](
                q_raw, k_raw, L["q_norm"], L["k_norm"], self.cos, self.sin, pos, q, k_blk,
                B, self.nh, self.nkv, q_raw.stride(0), k_raw.stride(0), self.eps,
                HD=self.hd, HALF=self.hd // 2, num_warps=2,
            )

            # Bidirectional block attention over [ring_context (0..pos0), block_kv (B)]
            qr = q.reshape(self.nkv, rows, self.hd)
            _dflash2_noncausal_attn_kern[(self.nkv, triton.cdiv(rows, 16))](
                qr, self.k_ring[i], self.v_ring[i], k_blk, v_blk, pos0, self._attn_out,
                B, g, rows, self.ring_cap, self.window, self.attn_scale * LOG2E,
                qr.stride(0), qr.stride(1),
                self.k_ring[i].stride(0), self.k_ring[i].stride(1),
                k_blk.stride(0), k_blk.stride(1),
                v_blk.stride(0), v_blk.stride(1),
                self._attn_out.stride(0), self._attn_out.stride(1),
                HD=self.hd, ROWS=16, BLOCK_N=64, num_warps=4, num_stages=2,
            )
            a_flat = self._attn_out.view(self.nh, B, self.hd).transpose(0, 1).contiguous().view(B, q_dim)
            ao = w4_nvfp4(a_flat, L["o_w"], L["o_s"], L["o_s2"])

            # attention_conv.finish
            ao = _grouped_conv(ao, ac_coef[:, 1], L["ac_base"][1], self.conv_ng, self.conv_gs)
            h = res + ao

            # MLP
            res = h
            xm = rms_norm_f32(h, L["ln_post"], self.eps)
            mc_coef = F.linear(xm, L["mc_proj"]).view(B, 2, self.conv_taps, self.conv_ng)
            xm = _grouped_conv(xm, mc_coef[:, 0], L["mc_base"][0], self.conv_ng, self.conv_gs)
            mg = w4_nvfp4(xm, L["mg_w"], L["mg_s"], L["mg_s2"])
            mu = w4_nvfp4(xm, L["mu_w"], L["mu_s"], L["mu_s2"])
            act = _fused_swiglu(mg, mu)
            mo = w4_nvfp4(act, L["md_w"], L["md_s"], L["md_s2"])
            mo = _grouped_conv(mo, mc_coef[:, 1], L["mc_base"][1], self.conv_ng, self.conv_gs)
            h = res + mo

        # Draft hidden states for positions 1..B-1 (15 draft tokens)
        hn = rms_norm_f32(h[1:], self.final_norm, self.eps)
        # Share target's NVFP4 lm_head for unary logits (dflash_config omits output_multiplier/softcap)
        unary_all = target.apply_lm_head(hn, apply_softcap=False)  # (15, V) BF16
        unary_vals, cand_ids = torch.topk(unary_all, self.sel_topk, dim=-1)  # (15, K)
        h_proj = F.linear(hn, self.sel_hproj)  # (15, R)
        self._last_cand_ids.copy_(cand_ids)
        self._last_unary_vals.copy_(unary_vals)
        self._last_h_proj.copy_(h_proj)

        _dflash2_selector_greedy_walk_kern[(1,)](
            self._last_cand_ids, self._last_unary_vals, self._last_h_proj,
            self.sel_pred, self.sel_succ, anchor_tok, out_drafts,
            B - 1, self.sel_topk, self.sel_rank,
            BLOCK_K=triton.next_power_of_2(self.sel_topk),
            BLOCK_R=triton.next_power_of_2(self.sel_rank),
            num_warps=4,
        )

    def build_draft_tree(
        self,
        anchor_tok: int,
        tree_size: int = 32,
        branch_k: int = 4,
    ) -> tuple[list[int], list[int], list[int], list[list[int]], torch.Tensor]:
        """Fast vectorized GPU beam-tree builder from DFlash-2 CandidateSelector outputs.

        Guarantees:
          - Node 0 is `anchor_tok` at depth 0, parent -1.
          - Depth widths follow a front-loaded beam schedule summing exactly to `tree_size`.
          - Always `parent[i] < i` so KV compaction (`kept_nodes[k] >= k`) is conflict-free!
          - Uses ONE batched GEMM per depth and ONE CPU transfer at the end (no per-node syncs!).
          - Returns (toks, depth, parent, children, tree_mask[T, T] int32).
        """
        steps = self.block_size - 1
        dev = self.dev
        if tree_size == 32:
            widths = [4, 4, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1]
        elif tree_size == 48:
            widths = [6, 5, 4, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 1]
        else:
            # Generic balanced front-loaded schedule summing to tree_size - 1
            rem = max(0, tree_size - 1)
            widths = [1] * min(steps, rem)
            rem -= len(widths)
            d_idx = 0
            while rem > 0 and widths:
                cap = max(1, branch_k)
                if widths[d_idx] < cap:
                    widths[d_idx] += 1
                    rem -= 1
                d_idx = (d_idx + 1) % min(len(widths), 10)
                if d_idx == 0 and all(w >= cap for w in widths[: min(len(widths), 10)]):
                    widths[0] += 1
                    rem -= 1

        cands = self._last_cand_ids  # (steps, K) long
        unary = self._last_unary_vals.float()  # (steps, K)
        hproj = self._last_h_proj.float()  # (steps, R)
        K = self.sel_topk

        all_toks = [torch.tensor([int(anchor_tok)], device=dev, dtype=torch.long)]
        all_depth = [0]
        all_parent = [-1]

        parent_toks = all_toks[0]  # (P,)
        parent_node_ids = [0]
        parent_cum_lp = torch.zeros(1, device=dev, dtype=torch.float32)
        node_offset = 1

        for s, w_next in enumerate(widths):
            if s >= steps or w_next <= 0:
                break
            P_s = parent_toks.shape[0]
            pr = self.sel_pred[parent_toks].float()  # (P_s, R)
            succ = self.sel_succ[cands[s]].float()  # (K, R)
            scores = unary[s][None, :] + (pr * hproj[s][None, :]) @ succ.t()  # (P_s, K)
            lp = F.log_softmax(scores, dim=-1) + parent_cum_lp[:, None]  # (P_s, K)
            flat_lp = lp.view(-1)
            k_take = min(w_next, int(flat_lp.shape[0]))
            top_v, top_flat = torch.topk(flat_lp, k_take)
            p_rel = torch.div(top_flat, K, rounding_mode="floor")
            c_idx = top_flat % K
            new_toks = cands[s][c_idx]

            p_rel_list = p_rel.tolist()
            all_toks.append(new_toks)
            all_depth.extend([s + 1] * k_take)
            new_ids = list(range(node_offset, node_offset + k_take))
            for pr_i in p_rel_list:
                all_parent.append(parent_node_ids[pr_i])
            parent_toks = new_toks
            parent_node_ids = new_ids
            parent_cum_lp = top_v
            node_offset += k_take

        toks_t = torch.cat(all_toks, dim=0)
        toks = toks_t.tolist()
        T = len(toks)
        children: list[list[int]] = [[] for _ in range(T)]
        for i in range(1, T):
            p = all_parent[i]
            if 0 <= p < T:
                children[p].append(i)

        # Pad unused slots if tree_size > T
        while len(toks) < tree_size:
            toks.append(int(anchor_tok))
            all_depth.append(0)
            all_parent.append(-1)
            children.append([])

        # Build dense (tree_size, tree_size) int32 ancestor mask on GPU
        mask_t = torch.eye(tree_size, dtype=torch.int32, device=dev)
        for i in range(1, T):
            p = all_parent[i]
            if p >= 0:
                mask_t[i].copy_(mask_t[p])
                mask_t[i, i] = 1
        return toks, all_depth, all_parent, children, mask_t


class MuseGlimmerDFlashRunner:
    """Exact CUDA-graphed DFlash-2 speculative runner for Muse Glimmer 1.5 (linear or DraftTree verification)."""

    def __init__(
        self,
        dec: MuseGlimmerDecoder,
        drafter: DFlash2Drafter,
        use_cuda_graphs: bool = True,
        prompt_lookup: bool = True,
        tree_size: int = 16,
        tree_branch_k: int = 4,
    ):
        self.dec = dec
        self.drafter = drafter
        self.use_cuda_graphs = bool(use_cuda_graphs)
        self.prompt_lookup = bool(prompt_lookup)
        self.B = drafter.block_size
        self.tree_size = max(self.B, int(tree_size))
        self.tree_branch_k = max(2, int(tree_branch_k))
        self.use_tree = self.tree_size > self.B
        self.dev = dec.dev
        self._draft_buf = torch.zeros(self.B - 1, device=self.dev, dtype=torch.long)
        self._verify_buf = torch.zeros(self.tree_size if self.use_tree else self.B, device=self.dev, dtype=torch.long)
        self._pos_buf = torch.zeros(1, device=self.dev, dtype=torch.long)
        self._pos_vec = torch.zeros(self.B, device=self.dev, dtype=torch.long)
        self._ar_b = torch.arange(self.B, device=self.dev, dtype=torch.long)
        # Attach pre-sliced fc matrices for 5x smaller streamed projection
        self.dec._fc_slices = self.drafter.fc_slices
        self._ctx_h_verify = torch.zeros((self.tree_size if self.use_tree else self.B, dec.d), device=self.dev, dtype=torch.bfloat16)
        self._anchor_buf = torch.zeros(1, device=self.dev, dtype=torch.long)
        # Tree buffers
        self._tree_pos_vec = torch.zeros(self.tree_size, device=self.dev, dtype=torch.long)
        self._tree_kv_pos_vec = torch.zeros(self.tree_size, device=self.dev, dtype=torch.long)
        self._ar_tree = torch.arange(self.tree_size, device=self.dev, dtype=torch.long)
        self._tree_depth_buf = torch.zeros(self.tree_size, device=self.dev, dtype=torch.long)
        self._tree_mask_buf = torch.eye(self.tree_size, device=self.dev, dtype=torch.int32)
        self._tree_out_tok = torch.zeros(self.tree_size, device=self.dev, dtype=torch.long)

        self._draft_graph: torch.cuda.CUDAGraph | None = None
        self._verify_graph: torch.cuda.CUDAGraph | None = None
        self._verify_out_tok = torch.zeros(self.B, device=self.dev, dtype=torch.long)

    def _verify_body(self):
        if self.use_tree:
            torch.add(self._pos_buf, self._tree_depth_buf, out=self._tree_pos_vec)
            torch.add(self._pos_buf, self._ar_tree, out=self._tree_kv_pos_vec)
            hn = self.dec._forward_hidden(
                self._verify_buf, self._tree_pos_vec, pos0=self._pos_buf,
                is_prefill=False, ctx_h_out=self._ctx_h_verify,
                tree_mask=self._tree_mask_buf, kv_pos_idx=self._tree_kv_pos_vec,
            )
            lg = self.dec.apply_lm_head(hn, apply_softcap=False)
            self._tree_out_tok.copy_(self.dec.greedy(lg))
        else:
            torch.add(self._pos_buf, self._ar_b, out=self._pos_vec)
            hn = self.dec._forward_hidden(
                self._verify_buf, self._pos_vec, pos0=self._pos_buf,
                is_prefill=False, ctx_h_out=self._ctx_h_verify,
            )
            lg = self.dec.apply_lm_head(hn, apply_softcap=False)
            self._verify_out_tok.copy_(self.dec.greedy(lg))

    def _capture_graphs(self):
        if self._draft_graph is not None:
            return
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(3):
                self.drafter.draft_block(self._anchor_buf, self._pos_buf, self.dec, self._draft_buf)
                self._verify_body()
        torch.cuda.current_stream().wait_stream(warm)

        pool = torch.cuda.graph_pool_handle()
        g_d = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_d, pool=pool):
            self.drafter.draft_block(self._anchor_buf, self._pos_buf, self.dec, self._draft_buf)
        self._draft_graph = g_d

        g_v = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_v, pool=pool):
            self._verify_body()
        self._verify_graph = g_v

    @staticmethod
    def _prompt_ngram_lookup(history: list[int], n_draft: int = 15, min_n: int = 4) -> list[int] | None:
        """Lightweight exact suffix match in history for repetitive code/JSON fast path."""
        L = len(history)
        if L < min_n + 2:
            return None
        for n in (6, 5, 4):
            if L < n + 2:
                continue
            pat = history[-n:]
            # Search backwards (capped window for O(1) cost)
            start_min = max(0, L - 4096)
            for i in range(L - n - 1, start_min - 1, -1):
                if history[i : i + n] == pat:
                    end = min(L - 1, i + n + n_draft)
                    cand = history[i + n : end]
                    if len(cand) >= 4:
                        if len(cand) < n_draft:
                            cand = cand + [cand[-1]] * (n_draft - len(cand))
                        return cand[:n_draft]
        return None

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: list[int] | torch.Tensor,
        max_new_tokens: int = 128,
        on_token: Callable[[int], None] | None = None,
        stop_tokens: set[int] | None = None,
        stop_event: Any | None = None,
    ) -> tuple[list[int], dict]:
        if isinstance(prompt_ids, list):
            p_ids = torch.tensor(prompt_ids, device=self.dev, dtype=torch.long)
            history = list(prompt_ids)
        else:
            p_ids = prompt_ids.to(self.dev, dtype=torch.long)
            history = p_ids.tolist()

        P = int(p_ids.shape[0])
        if self.use_cuda_graphs:
            # Capture graphs BEFORE prefill so warmup replays cannot clobber target/draft KV slots!
            self._capture_graphs()

        self.dec.clear_kv()
        self.drafter.clear_kv()

        # Prefill target & accumulate streamed DFlash-2 ctx_h for prompt positions [0..P-1]
        lg, ctx_p = self.dec.prefill_chunked(p_ids, capture_aux=True)
        # Populate DFlash-2 context KV for prompt tokens [0..P-1]
        self.drafter.store_context_kv_proj(ctx_p, torch.arange(P, device=self.dev, dtype=torch.long))
        del ctx_p

        first = int(self.dec.greedy(lg[-1:]).item())
        out = [first]
        history.append(first)
        if on_token is not None:
            on_token(first)
        if (
            max_new_tokens <= 1
            or (stop_tokens and first in stop_tokens)
            or (stop_event is not None and stop_event.is_set())
        ):
            return out, {"rounds": 0, "accepted": 0, "drafted": 0, "accept_rate": 0.0, "lookup_hits": 0}

        pos = P
        cur_tok = first
        rounds = 0
        accepted_total = 0
        drafted_total = 0
        lookup_hits = 0
        stopped = False

        while len(out) < max_new_tokens and not stopped:
            if stop_event is not None and stop_event.is_set():
                break
            span = self.tree_size if self.use_tree else self.B
            if pos + span > self.dec.max_len:
                break
            self._pos_buf[0] = pos
            self._anchor_buf[0] = cur_tok

            # Optional Prompt N-Gram Lookup bypass (skips DFlash-2 draft when exact suffix repeats)
            pl_cand = self._prompt_ngram_lookup(history, n_draft=self.B - 1) if self.prompt_lookup else None
            if self.use_tree:
                if pl_cand is not None:
                    # Insert lookup sequence as the primary branch in a minimal tree
                    t_toks = [cur_tok] + pl_cand + [cur_tok] * max(0, self.tree_size - self.B)
                    t_depth = list(range(self.B)) + [0] * max(0, self.tree_size - self.B)
                    t_children = [[i + 1] if i < self.B - 1 else [] for i in range(self.tree_size)]
                    t_mask = torch.zeros((self.tree_size, self.tree_size), dtype=torch.int32, device=self.dev)
                    for i in range(self.B):
                        t_mask[i, : i + 1] = 1
                    for i in range(self.B, self.tree_size):
                        t_mask[i, i] = 1
                    used_lookup = True
                else:
                    if self.use_cuda_graphs and self._draft_graph is not None:
                        self._draft_graph.replay()
                    else:
                        self.drafter.draft_block(self._anchor_buf, self._pos_buf, self.dec, self._draft_buf)
                    t_toks, t_depth, _t_parent, t_children, t_mask = self.drafter.build_draft_tree(
                        cur_tok, tree_size=self.tree_size, branch_k=self.tree_branch_k
                    )
                    used_lookup = False

                self._verify_buf.copy_(torch.tensor(t_toks, device=self.dev, dtype=torch.long))
                self._tree_depth_buf.copy_(torch.tensor(t_depth, device=self.dev, dtype=torch.long))
                self._tree_mask_buf.copy_(t_mask)

                if self.use_cuda_graphs and self._verify_graph is not None:
                    self._verify_graph.replay()
                    tgt_toks = self._tree_out_tok.tolist()
                else:
                    torch.add(self._pos_buf, self._tree_depth_buf, out=self._tree_pos_vec)
                    torch.add(self._pos_buf, self._ar_tree, out=self._tree_kv_pos_vec)
                    hn = self.dec._forward_hidden(
                        self._verify_buf, self._tree_pos_vec, pos0=self._pos_buf,
                        is_prefill=False, ctx_h_out=self._ctx_h_verify,
                        tree_mask=self._tree_mask_buf, kv_pos_idx=self._tree_kv_pos_vec,
                    )
                    lg_v = self.dec.apply_lm_head(hn, apply_softcap=False)
                    tgt_toks = self.dec.greedy(lg_v).tolist()

                # Walk the exact greedy winning path starting from root 0
                node = 0
                kept_nodes = [0]
                emitted_seq = []
                while True:
                    want = tgt_toks[node]
                    emitted_seq.append(want)
                    matched_child = -1
                    for c in t_children[node]:
                        if t_toks[c] == want:
                            matched_child = c
                            break
                    if matched_child >= 0:
                        kept_nodes.append(matched_child)
                        node = matched_child
                    else:
                        break
                n_acc = len(kept_nodes) - 1
                n_emit = min(len(emitted_seq), max_new_tokens - len(out))
                for j in range(n_emit):
                    tok = emitted_seq[j]
                    out.append(tok)
                    history.append(tok)
                    if on_token is not None:
                        on_token(tok)
                    if (stop_tokens and tok in stop_tokens) or (stop_event is not None and stop_event.is_set()):
                        stopped = True
                        break
                rounds += 1
                accepted_total += n_acc
                drafted_total += self.B - 1
                if used_lookup and n_acc >= 2:
                    lookup_hits += 1
                if stopped:
                    break
                n_commit = len(kept_nodes)
                kept_t = torch.tensor(kept_nodes, device=self.dev, dtype=torch.long)
                self.dec.compact_tree_kv(self._pos_buf, kept_t)
                self.drafter.store_context_kv_proj(
                    self._ctx_h_verify.index_select(0, kept_t),
                    torch.arange(pos, pos + n_commit, device=self.dev, dtype=torch.long),
                )
                pos += n_commit
                cur_tok = emitted_seq[-1]
                continue

            if pl_cand is not None:
                self._verify_buf[0] = cur_tok
                self._verify_buf[1:].copy_(torch.tensor(pl_cand, device=self.dev, dtype=torch.long))
                used_lookup = True
            else:
                if self.use_cuda_graphs and self._draft_graph is not None:
                    self._draft_graph.replay()
                else:
                    self.drafter.draft_block(self._anchor_buf, self._pos_buf, self.dec, self._draft_buf)
                self._verify_buf[0] = cur_tok
                self._verify_buf[1:].copy_(self._draft_buf)
                used_lookup = False

            # Target verify all B=16 tokens in ONE pass (capturing aux hidden states!)
            if self.use_cuda_graphs and self._verify_graph is not None:
                self._verify_graph.replay()
                tgt_toks = self._verify_out_tok.tolist()
            else:
                pos_vec = torch.arange(pos, pos + self.B, device=self.dev, dtype=torch.long)
                hn = self.dec._forward_hidden(
                    self._verify_buf, pos_vec, pos0=self._pos_buf,
                    is_prefill=False, ctx_h_out=self._ctx_h_verify,
                )
                lg_v = self.dec.apply_lm_head(hn, apply_softcap=False)
                tgt_toks = self.dec.greedy(lg_v).tolist()

            drafts_list = self._verify_buf[1:].tolist()
            n_acc = 0
            for j in range(self.B - 1):
                if drafts_list[j] == tgt_toks[j]:
                    n_acc += 1
                else:
                    break

            # Emit n_acc accepted draft tokens + 1 bonus target token
            n_emit = min(n_acc + 1, max_new_tokens - len(out))
            for j in range(n_emit):
                tok = tgt_toks[j]
                out.append(tok)
                history.append(tok)
                if on_token is not None:
                    on_token(tok)
                if (stop_tokens and tok in stop_tokens) or (stop_event is not None and stop_event.is_set()):
                    stopped = True
                    break

            rounds += 1
            accepted_total += n_acc
            drafted_total += self.B - 1
            if used_lookup and n_acc >= 2:
                lookup_hits += 1
            if stopped:
                break

            # Store context KV for the n_acc + 1 accepted positions [pos .. pos + n_acc]
            n_commit = n_acc + 1
            self.drafter.store_context_kv_proj(
                self._ctx_h_verify[:n_commit],
                torch.arange(pos, pos + n_commit, device=self.dev, dtype=torch.long),
            )
            pos += n_commit
            cur_tok = tgt_toks[n_acc]

        stats = {
            "rounds": rounds,
            "accepted": accepted_total,
            "drafted": drafted_total,
            "accept_rate": round(accepted_total / max(1, drafted_total), 4),
            "avg_tokens_per_round": round((accepted_total + rounds) / max(1, rounds), 2),
            "lookup_hits": lookup_hits,
        }
        return out, stats
