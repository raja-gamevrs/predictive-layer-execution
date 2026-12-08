"""Batched Qwen4-35B-A3B decode engine with BoxedKVStore + ArkValeBoxPool CPU offload and CUDA-graph TidalDecode."""

from __future__ import annotations

import ctypes
import math
import time

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .kv import LOG2E, MODES, _attn_merge, _kv_step, _rotation
from .moe import moe_nvfp4_modelopt
from .qwen4_decode import (
    Qwen4MoeDecoder,
    _hc_combine,
    _hc_mix,
    _hc_mix_only,
    _q4_chunk_delta_prefill,
    _q4_norm_sigmoid_kernel,
    _qlinear,
    _zc_norm,
    _zc_norm_grouped,
    ple_hash_indices,
)


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def host_ram_stats() -> dict[str, float]:
    """Return host physical RAM {total_gb, avail_gb, used_gb} in GiB."""
    if hasattr(ctypes, "windll"):
        st = _MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            gib = float(1024**3)
            tot = st.ullTotalPhys / gib
            avail = st.ullAvailPhys / gib
            return {"total_gb": round(tot, 2), "avail_gb": round(avail, 2), "used_gb": round(tot - avail, 2)}
    return {"total_gb": 0.0, "avail_gb": 0.0, "used_gb": 0.0}


# --------------------------------------------------------------------------------------------------
# 1. Batched Triton DeltaNet Kernels (CUDA-Graph-Safe, Bit-Exact with T=1 Single-Stream)
# --------------------------------------------------------------------------------------------------

@triton.jit
def _q4_conv_silu_batched_kernel(
    cs_ptr,
    mix_ptr,
    cw_ptr,
    conv_out_ptr,
    CDIM,
    stride_cs_b,
    stride_m,
    K: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Batched depthwise K=4 causal conv1d + SiLU updating conv_state (B, CDIM, 3) in place."""
    b = tl.program_id(0)
    pid_c = tl.program_id(1)
    rc = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = rc < CDIM

    cs_b = cs_ptr + b * stride_cs_b + rc * (K - 1)
    c0 = tl.load(cs_b + 0, mask=mask, other=0.0).to(tl.float32)
    c1 = tl.load(cs_b + 1, mask=mask, other=0.0).to(tl.float32)
    c2 = tl.load(cs_b + 2, mask=mask, other=0.0).to(tl.float32)

    w0 = tl.load(cw_ptr + rc * K + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(cw_ptr + rc * K + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(cw_ptr + rc * K + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(cw_ptr + rc * K + 3, mask=mask, other=0.0).to(tl.float32)

    x0 = tl.load(mix_ptr + b * stride_m + rc, mask=mask, other=0.0).to(tl.bfloat16)
    xf = x0.to(tl.float32)
    acc = c0 * w0 + c1 * w1 + c2 * w2 + xf * w3
    sig = tl.sigmoid(acc)
    tl.store(conv_out_ptr + b * CDIM + rc, (acc * sig).to(tl.bfloat16), mask=mask)
    tl.store(cs_b + 0, c1.to(tl.bfloat16), mask=mask)
    tl.store(cs_b + 1, c2.to(tl.bfloat16), mask=mask)
    tl.store(cs_b + 2, x0, mask=mask)


@triton.jit
def _q4_delta_rec_batched_kernel(
    conv_ptr,
    S_ptr,
    out_ptr,
    b_ptr,
    a_ptr,
    Alog_ptr,
    dt_ptr,
    stride_ba,
    LK: tl.constexpr,
    DK: tl.constexpr,
    LV: tl.constexpr,
    DV: tl.constexpr,
    BV: tl.constexpr,
):
    """Batched 1-token Gated DeltaNet recurrent step updating S (B, LV, DK, DV) in place."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    vt = tl.program_id(2)
    kh = h // (LV // LK)
    rk = tl.arange(0, DK)
    rv = vt * BV + tl.arange(0, BV)
    cdim = 2 * LK * DK + LV * DV

    s_off = b * (LV * DK * DV) + h * DK * DV + rk[:, None] * DV + rv[None, :]
    S = tl.load(S_ptr + s_off).to(tl.float32)

    alog = tl.load(Alog_ptr + h).to(tl.float32)
    dt_b = tl.load(dt_ptr + h).to(tl.float32)
    inv_sqrt_dk: tl.constexpr = 1.0 / (DK ** 0.5)

    c_row = conv_ptr + b * cdim
    q_raw = tl.load(c_row + kh * DK + rk).to(tl.float32)
    k_raw = tl.load(c_row + LK * DK + kh * DK + rk).to(tl.float32)
    v_raw = tl.load(c_row + 2 * LK * DK + h * DV + rv).to(tl.float32)
    qa = q_raw * tl.rsqrt(tl.sum(q_raw * q_raw) + 1e-6) * inv_sqrt_dk
    ka = k_raw * tl.rsqrt(tl.sum(k_raw * k_raw) + 1e-6)

    bt = tl.sigmoid(tl.load(b_ptr + b * stride_ba + h).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    at_val = tl.load(a_ptr + b * stride_ba + h).to(tl.float32) + dt_b
    sp = tl.where(at_val > 20.0, at_val, tl.log(1.0 + tl.exp(at_val)))
    gt = -tl.exp(alog) * sp

    S = S * tl.exp(gt)
    pred_v = tl.sum(S * ka[:, None], axis=0)
    delta = (v_raw - pred_v) * bt
    S = S + ka[:, None] * delta[None, :]
    o_v = tl.sum(S * qa[:, None], axis=0)

    tl.store(out_ptr + b * LV * DV + h * DV + rv, o_v.to(tl.bfloat16))
    tl.store(S_ptr + s_off, S)


# --------------------------------------------------------------------------------------------------
# 2. Batched BoxedKV + ArkVale CPU Pool & Triton Kernels
# --------------------------------------------------------------------------------------------------

@triton.jit
def _batched_kv_write_digest_kernel(
    K_BASIS,
    KC,
    VC,
    KSC,
    VSC,
    POS_IDX,
    LOCAL_SLOT,
    GPU_K,
    GPU_V,
    GPU_KS,
    GPU_VS,
    K_MIN,
    K_MAX,
    N_KV,
    MAX_BOXES,
    D: tl.constexpr,
    WIDTH: tl.constexpr,
    G: tl.constexpr,
    BOX_SIZE: tl.constexpr,
    GPU_CAP: tl.constexpr,
    MODE: tl.constexpr,
):
    """Write 1 token per stream/kv-head into active GPU box slot and update GPU Quest min/max digests."""
    bk = tl.program_id(0)
    b = bk // N_KV
    kv = bk % N_KV
    pos = tl.load(POS_IDX + b).to(tl.int64)
    box_id = pos // BOX_SIZE
    tok_off = pos % BOX_SIZE
    slot = tl.load(LOCAL_SLOT + bk).to(tl.int64)

    rd = tl.arange(0, D)
    rw = tl.arange(0, WIDTH)
    dst_tok = bk * GPU_CAP * BOX_SIZE * WIDTH + slot * BOX_SIZE * WIDTH + tok_off * WIDTH + rw
    src_tok = bk * WIDTH + rw
    tl.store(GPU_K + dst_tok, tl.load(KC + src_tok))
    tl.store(GPU_V + dst_tok, tl.load(VC + src_tok))

    if MODE != 0:
        rg = tl.arange(0, G)
        dst_s = bk * GPU_CAP * BOX_SIZE * G + slot * BOX_SIZE * G + tok_off * G + rg
        src_s = bk * G + rg
        tl.store(GPU_KS + dst_s, tl.load(KSC + src_s))
        tl.store(GPU_VS + dst_s, tl.load(VSC + src_s))

    dig_off = bk * MAX_BOXES * D + box_id * D + rd
    kb = tl.load(K_BASIS + bk * D + rd).to(tl.bfloat16)
    cur_min = tl.load(K_MIN + dig_off).to(tl.bfloat16)
    cur_max = tl.load(K_MAX + dig_off).to(tl.bfloat16)
    tl.store(K_MIN + dig_off, tl.minimum(kb, cur_min))
    tl.store(K_MAX + dig_off, tl.maximum(kb, cur_max))


@triton.jit
def _score_boxes_batched_kernel(
    Q,
    K_MIN,
    K_MAX,
    SCORES,
    ROWS,
    MAX_BOXES,
    sq_bk,
    sq_r,
    sk_bk,
    sk_b,
    ss_bk,
    D: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Batched Quest upper-bound scoring: grid=(B * n_kv, cdiv(max_boxes, BLOCK_B))."""
    bk = tl.program_id(0)
    pb = tl.program_id(1)
    b = pb * BLOCK_B + tl.arange(0, BLOCK_B)
    bmask = b < MAX_BOXES

    best = tl.full([BLOCK_B], float("-inf"), tl.float32)
    for r0 in range(0, ROWS, BLOCK_R):
        r = r0 + tl.arange(0, BLOCK_R)
        rmask = r < ROWS
        acc = tl.zeros([BLOCK_R, BLOCK_B], tl.float32)
        for d0 in range(0, D, BLOCK_D):
            d = d0 + tl.arange(0, BLOCK_D)
            dmask = d < D
            q_tile = tl.load(
                Q + bk * sq_bk + r[:, None] * sq_r + d[None, :],
                mask=rmask[:, None] & dmask[None, :],
                other=0.0,
            )
            q_pos = tl.maximum(q_tile, 0.0).to(tl.bfloat16)
            q_neg = tl.minimum(q_tile, 0.0).to(tl.bfloat16)
            k_min_tile = tl.load(
                K_MIN + bk * sk_bk + b[:, None] * sk_b + d[None, :],
                mask=bmask[:, None] & dmask[None, :],
                other=0.0,
            )
            k_max_tile = tl.load(
                K_MAX + bk * sk_bk + b[:, None] * sk_b + d[None, :],
                mask=bmask[:, None] & dmask[None, :],
                other=0.0,
            )
            acc += tl.dot(q_pos, tl.trans(k_max_tile)) + tl.dot(q_neg, tl.trans(k_min_tile))
        acc = tl.where(rmask[:, None], acc, float("-inf"))
        best = tl.maximum(best, tl.max(acc, axis=0))

    tl.store(SCORES + bk * ss_bk + b, best, mask=bmask)


@triton.jit
def _attn_boxed_batched_split(
    Q,
    K,
    V,
    KS,
    VS,
    POS0,
    BOX_IDS,
    SLOT_IDS,
    O,
    MX,
    LS,
    N_KV,
    TOTAL_BOXES,
    qk_scale,
    sq_bk,
    sq_r,
    sk_bk,
    sk_n,
    ss_bk,
    ss_n,
    sb_bk,
    sb_s,
    so_bk,
    so_s,
    so_r,
    sm_bk,
    sm_s,
    HALF: tl.constexpr,
    ROWS: tl.constexpr,
    G: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MODE: tl.constexpr,
    GS: tl.constexpr,
    SP_BOXES: tl.constexpr,
):
    """Batched 1-token-per-stream Split-K attention over GPU slots; grid=(B*N_KV, ns_b, 1)."""
    bk = tl.program_id(0)
    sp = tl.program_id(1)
    b = bk // N_KV
    pos0 = tl.load(POS0 + b).to(tl.int64)
    rows = tl.arange(0, ROWS)
    rmask = rows < G
    limit = pos0
    hi_lim = pos0 + 1

    start_b = sp * SP_BOXES
    end_b = tl.minimum(start_b + SP_BOXES, TOTAL_BOXES)

    d = tl.arange(0, HALF)
    q_lo = tl.load(Q + bk * sq_bk + rows[:, None] * sq_r + d[None, :], mask=rmask[:, None], other=0.0)
    q_hi = tl.load(Q + bk * sq_bk + rows[:, None] * sq_r + HALF + d[None, :], mask=rmask[:, None], other=0.0)

    m_i = tl.full([ROWS], float("-inf"), tl.float32)
    l_i = tl.zeros([ROWS], tl.float32)
    acc_lo = tl.zeros([ROWS, HALF], tl.float32)
    acc_hi = tl.zeros([ROWS, HALF], tl.float32)

    for sb in range(start_b, end_b):
        box_idx = tl.load(BOX_IDS + bk * sb_bk + sb * sb_s).to(tl.int64)
        slot_idx = tl.load(SLOT_IDS + bk * sb_bk + sb * sb_s).to(tl.int64)
        if (box_idx >= 0) & (slot_idx >= 0):
            pos_n = box_idx * BLOCK_N + tl.arange(0, BLOCK_N)
            mem_n = slot_idx * BLOCK_N + tl.arange(0, BLOCK_N)
            nmask = pos_n < hi_lim
            ok = (pos_n <= limit) & nmask
            m_i, l_i, acc_lo, acc_hi = _kv_step(
                q_lo,
                q_hi,
                K,
                V,
                KS,
                VS,
                mem_n,
                nmask,
                ok[None, :],
                bk,
                sk_bk,
                sk_n,
                ss_bk,
                ss_n,
                d,
                m_i,
                l_i,
                acc_lo,
                acc_hi,
                qk_scale,
                HALF=HALF,
                BLOCK_N=BLOCK_N,
                MODE=MODE,
                GS=GS,
            )

    tl.store(O + bk * so_bk + sp * so_s + rows[:, None] * so_r + d[None, :], acc_lo, mask=rmask[:, None])
    tl.store(O + bk * so_bk + sp * so_s + rows[:, None] * so_r + HALF + d[None, :], acc_hi, mask=rmask[:, None])
    tl.store(MX + bk * sm_bk + sp * sm_s + rows, m_i, mask=rmask)
    tl.store(LS + bk * sm_bk + sp * sm_s + rows, l_i, mask=rmask)


def ple_hash_indices_batched(
    prev_ctx: torch.Tensor,
    input_ids_cpu: torch.Tensor,
    layer_multipliers: torch.Tensor,
    head_vocab_sizes: torch.Tensor,
    head_offsets: torch.Tensor,
    ngram_size: int,
    heads_per_ngram: int,
    eos_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched 1-step (B, 2*H_ngram) PLE row index lookup; matches `ple_hash_indices` bit-for-bit."""
    B = input_ids_cpu.shape[0]
    if ngram_size != 3 or prev_ctx.shape[1] != 2:
        outs, ctxs = [], []
        for b in range(B):
            ob, cb = ple_hash_indices(
                prev_ctx[b], input_ids_cpu[b : b + 1], layer_multipliers,
                head_vocab_sizes, head_offsets, ngram_size, heads_per_ngram, eos_token_id,
            )
            outs.append(ob)
            ctxs.append(cb)
        return torch.cat(outs, dim=0), torch.stack(ctxs, dim=0)

    c0 = prev_ctx[:, 0].long()
    c1 = prev_ctx[:, 1].long()
    t0 = input_ids_cpu.long()
    new_ctx = torch.stack([c1, t0], dim=-1)

    m0, m1, m2 = (int(x) for x in layer_multipliers.tolist()[:3])
    hv = head_vocab_sizes.tolist()
    ho = head_offsets.tolist()
    cols = []
    # Exact 64-bit modular arithmetic matching single-stream ple_hash_indices bit-for-bit
    p0_l = c1.tolist()
    p1_l = c0.tolist()
    t0_l = t0.tolist()
    rows = []
    MASK64 = 0xFFFFFFFFFFFFFFFF
    SIGN64 = 0x8000000000000000
    for b in range(B):
        tb, a1, a2 = t0_l[b], p0_l[b], p1_l[b]
        x1 = (tb * m0) ^ (a1 * m1)
        x2 = x1 ^ (a2 * m2)
        h1 = (x1 & MASK64) - SIGN64 if (x1 & SIGN64) else (x1 & MASK64)
        h2 = (x2 & MASK64) - SIGN64 if (x2 & SIGN64) else (x2 & MASK64)
        row = []
        for s_idx, h in enumerate((h1, h2)):
            for j in range(heads_per_ngram):
                hj = s_idx * heads_per_ngram + j
                vs = hv[hj]
                row.append((abs(h) % vs if h < 0 else h % vs) + ho[hj])
        rows.append(row)
    return torch.tensor(rows, dtype=torch.long), new_ctx


class BatchedBoxedKVPool:
    """Batched BoxedKVStore + ArkValeBoxPool with pageable CPU cold storage, pinned DMA staging, and GPU Tidal slots."""

    GS = 32
    SP_BOXES = 4

    def __init__(
        self,
        n_layers: int,
        batch_size: int,
        n_kv: int,
        n_q_per_kv: int,
        max_len: int,
        head_dim: int,
        mode: str,
        device: torch.device | str,
        box_size: int = 64,
        gpu_cap_boxes: int = 48,
        sink_boxes: int = 2,
        local_boxes: int = 16,
        topk_boxes: int = 16,
    ):
        if mode not in MODES:
            raise ValueError(f"Unsupported kv_mode: {mode}")
        self.n = n_layers
        self.B = batch_size
        self.kv = n_kv
        self.g = n_q_per_kv
        self.L = max_len
        self.D = head_dim
        self.mode = mode
        self.code = MODES[mode]
        self.dev = torch.device(device)
        self.box_size = box_size
        self.max_boxes = (max_len + box_size - 1) // box_size
        self.sink_boxes = sink_boxes
        self.local_boxes = local_boxes
        self.topk_boxes = topk_boxes
        self.total_boxes = sink_boxes + local_boxes + topk_boxes
        self.gpu_cap_boxes = max(gpu_cap_boxes, min(self.max_boxes, self.total_boxes + 2))
        if self.max_boxes >= gpu_cap_boxes:
            self.gpu_cap_boxes = gpu_cap_boxes

        self.width = head_dim if mode in ("bf16", "int8") else head_dim // 2
        self.G = head_dim // self.GS
        self.q_dt = {"bf16": torch.bfloat16, "int8": torch.int8, "int4": torch.uint8}[mode]
        self.R = _rotation(head_dim, self.dev) if mode == "int4" else None

        # Cold storage in regular pageable CPU RAM (avoids Windows WDDM cudaHostAlloc limits > 25 GiB)
        self.cpu_k = torch.zeros((n_layers, batch_size, n_kv, self.max_boxes, box_size, self.width), dtype=self.q_dt, pin_memory=False)
        self.cpu_v = torch.zeros_like(self.cpu_k)
        if mode != "bf16":
            self.cpu_ks = torch.zeros((n_layers, batch_size, n_kv, self.max_boxes, box_size, self.G), dtype=torch.float16, pin_memory=False)
            self.cpu_vs = torch.zeros_like(self.cpu_ks)
        else:
            self.cpu_ks = self.cpu_vs = None

        # GPU hot box pool
        self.gpu_k = torch.zeros((n_layers, batch_size, n_kv, self.gpu_cap_boxes, box_size, self.width), device=self.dev, dtype=self.q_dt)
        self.gpu_v = torch.zeros_like(self.gpu_k)
        if mode != "bf16":
            self.gpu_ks = torch.zeros((n_layers, batch_size, n_kv, self.gpu_cap_boxes, box_size, self.G), device=self.dev, dtype=torch.float16)
            self.gpu_vs = torch.zeros_like(self.gpu_ks)
        else:
            self.gpu_ks = self.gpu_vs = self.gpu_k

        # GPU box digests + lookup table
        self.k_min = torch.full((n_layers, batch_size, n_kv, self.max_boxes, head_dim), float("inf"), device=self.dev, dtype=torch.bfloat16)
        self.k_max = torch.full((n_layers, batch_size, n_kv, self.max_boxes, head_dim), float("-inf"), device=self.dev, dtype=torch.bfloat16)
        self.filled = torch.zeros((n_layers, batch_size, self.max_boxes), device=self.dev, dtype=torch.bool)
        self.box_to_slot_gpu = torch.full((n_layers, batch_size, n_kv, self.max_boxes), -1, device=self.dev, dtype=torch.int16)

        # Active write slot for each (layer, batch, kv) — slot 0 initially holds box 0
        self.local_slot_gpu = torch.zeros((n_layers, batch_size, n_kv), device=self.dev, dtype=torch.int32)
        self.box_to_slot_gpu[..., 0] = 0

        # Static selection & attention scratch buffers for CUDA graph replay
        self.box_ids_buf = torch.full((n_layers, batch_size, n_kv, self.total_boxes), -1, device=self.dev, dtype=torch.int32)
        self.slot_ids_buf = torch.full((n_layers, batch_size, n_kv, self.total_boxes), -1, device=self.dev, dtype=torch.int32)
        self._scores_buf = torch.empty((batch_size, n_kv, self.max_boxes), device=self.dev, dtype=torch.float32)
        self._b_idx = torch.arange(self.max_boxes, device=self.dev, dtype=torch.int64)
        self.ns_b = triton.cdiv(self.total_boxes, self.SP_BOXES)
        self.bs_b = triton.next_power_of_2(self.ns_b)
        self.rows_pad = max(16, triton.next_power_of_2(n_q_per_kv))
        self._O = torch.zeros((batch_size * n_kv, self.ns_b, self.rows_pad, head_dim), device=self.dev, dtype=torch.float32)
        self._MX = torch.zeros((batch_size * n_kv, self.ns_b, self.rows_pad), device=self.dev, dtype=torch.float32)
        self._LS = torch.zeros((batch_size * n_kv, self.ns_b, self.rows_pad), device=self.dev, dtype=torch.float32)
        self._OUT = torch.empty((batch_size * n_kv, self.rows_pad, head_dim), device=self.dev, dtype=torch.bfloat16)
        self._miss_flag_gpu = torch.zeros((), device=self.dev, dtype=torch.bool)
        self._valid_count_gpu = torch.zeros((), device=self.dev, dtype=torch.int64)

        # Small pinned CPU+GPU staging buffers for non-blocking cold DMA misses & rollover flushes
        max_stage = max(64, batch_size * n_kv * max(self.total_boxes, 8))
        pin = self.dev.type == "cuda"
        self._cpu_stage_k = torch.empty((max_stage, box_size, self.width), dtype=self.q_dt, pin_memory=pin)
        self._cpu_stage_v = torch.empty_like(self._cpu_stage_k)
        self._gpu_stage_k = torch.empty((max_stage, box_size, self.width), device=self.dev, dtype=self.q_dt)
        self._gpu_stage_v = torch.empty_like(self._gpu_stage_k)
        if mode != "bf16":
            self._cpu_stage_ks = torch.empty((max_stage, box_size, self.G), dtype=torch.float16, pin_memory=pin)
            self._cpu_stage_vs = torch.empty_like(self._cpu_stage_ks)
            self._gpu_stage_ks = torch.empty((max_stage, box_size, self.G), device=self.dev, dtype=torch.float16)
            self._gpu_stage_vs = torch.empty_like(self._gpu_stage_ks)

        # Host-side LRU metadata per (layer, batch, kv)
        self._slot_to_box = []
        self._box_to_slot = []
        self._slot_lru = []
        self._cur_box_host = []
        self._tick = 2
        self.hits = 0
        self.misses = 0
        self._miss_flag_gpu.zero_()
        self._valid_count_gpu.zero_()
        self.reset()

    def reset(self):
        """Reset GPU digests/slots and host LRU tables across all layers and batch slots."""
        self.filled.zero_()
        self.k_min.fill_(float("inf"))
        self.k_max.fill_(float("-inf"))
        self.box_to_slot_gpu.fill_(-1)
        self.box_to_slot_gpu[..., 0] = 0
        self.local_slot_gpu.zero_()
        self.box_ids_buf.fill_(-1)
        self.slot_ids_buf.fill_(-1)
        self._slot_to_box = [[[-1] * self.gpu_cap_boxes for _ in range(self.kv)] for _ in range(self.n * self.B)]
        self._box_to_slot = [[{} for _ in range(self.kv)] for _ in range(self.n * self.B)]
        self._slot_lru = [[[0] * self.gpu_cap_boxes for _ in range(self.kv)] for _ in range(self.n * self.B)]
        self._cur_box_host = [[0] * self.B for _ in range(self.n)]
        for j in range(self.n):
            for b in range(self.B):
                jb = j * self.B + b
                for kv in range(self.kv):
                    self._slot_to_box[jb][kv][0] = 0
                    self._box_to_slot[jb][kv][0] = 0
                    self._slot_lru[jb][kv][0] = 1
        self._tick = 2
        self.hits = 0
        self.misses = 0
        self._miss_flag_gpu.zero_()
        self._valid_count_gpu.zero_()

    def cpu_kv_bytes(self) -> int:
        tot = self.cpu_k.numel() * self.cpu_k.element_size() * 2
        if self.cpu_ks is not None:
            tot += self.cpu_ks.numel() * self.cpu_ks.element_size() * 2
        return tot

    def gpu_kv_bytes(self) -> int:
        tot = (
            self.gpu_k.numel() * self.gpu_k.element_size() * 2
            + self.k_min.numel() * self.k_min.element_size() * 2
            + self.filled.numel() * self.filled.element_size()
            + self.box_to_slot_gpu.numel() * self.box_to_slot_gpu.element_size()
            + self.box_ids_buf.numel() * self.box_ids_buf.element_size() * 2
        )
        if self.mode != "bf16":
            tot += self.gpu_ks.numel() * self.gpu_ks.element_size() * 2
        return tot

    def _alloc_slot(self, j: int, b: int, kv: int, box_id: int, protected: set[int]) -> int:
        jb = j * self.B + b
        b2s = self._box_to_slot[jb][kv]
        lru = self._slot_lru[jb][kv]
        s2b = self._slot_to_box[jb][kv]
        if box_id in b2s:
            slot = b2s[box_id]
            self._tick += 1
            lru[slot] = self._tick
            return slot

        best_slot = -1
        best_tick = 1 << 62
        pinned_cur = self._cur_box_host[j][b]
        for s_idx in range(self.gpu_cap_boxes):
            cur = s2b[s_idx]
            if cur == -1:
                best_slot = s_idx
                break
            if (cur not in protected) and (cur != pinned_cur) and lru[s_idx] < best_tick:
                best_tick = lru[s_idx]
                best_slot = s_idx
        if best_slot == -1:
            for s_idx in range(self.gpu_cap_boxes):
                cur = s2b[s_idx]
                if cur != pinned_cur and lru[s_idx] < best_tick:
                    best_tick = lru[s_idx]
                    best_slot = s_idx
        if best_slot == -1:
            best_slot = 0

        old_box = s2b[best_slot]
        if old_box != -1:
            b2s.pop(old_box, None)
            self.box_to_slot_gpu[j, b, kv, old_box] = -1
        s2b[best_slot] = box_id
        b2s[box_id] = best_slot
        self.box_to_slot_gpu[j, b, kv, box_id] = best_slot
        self._tick += 1
        lru[best_slot] = self._tick
        return best_slot

    def _quant_vectors(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Quantize `(B, n_kv, D)` -> `(x_basis, codes, scales)` with zero host syncs."""
        xf = x.float()
        if self.mode == "int4":
            xf = xf @ self.R
        x_basis = xf.to(torch.bfloat16).contiguous()
        if self.mode == "bf16":
            return x_basis, x_basis, None
        bg = xf.view(self.B, self.kv, self.G, self.GS)
        amax = bg.abs().amax(-1, keepdim=True)
        qmax = 127.0 if self.mode == "int8" else 7.0
        s = (amax / qmax).clamp_min(1e-12)
        c = torch.round(bg / s).clamp(-qmax - (0 if self.mode == "int8" else 1), qmax).view(self.B, self.kv, self.D)
        sc = s.squeeze(-1).to(torch.float16).contiguous()
        if self.mode == "int8":
            return x_basis, c.to(torch.int8).contiguous(), sc
        c_u8 = (c + 8).to(torch.uint8)
        h = self.D // 2
        return x_basis, (c_u8[..., :h] | (c_u8[..., h:] << 4)).contiguous(), sc

    def write_step_gpu(self, j: int, pos_idx: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        """CUDA-graph-safe 1-token-per-stream write into active GPU slots + GPU digest update."""
        k_basis, kc, ksc = self._quant_vectors(k)
        _, vc, vsc = self._quant_vectors(v)
        ks_arg = ksc if ksc is not None else kc
        vs_arg = vsc if vsc is not None else vc
        _batched_kv_write_digest_kernel[(self.B * self.kv,)](
            k_basis,
            kc,
            vc,
            ks_arg,
            vs_arg,
            pos_idx,
            self.local_slot_gpu[j],
            self.gpu_k[j],
            self.gpu_v[j],
            self.gpu_ks[j],
            self.gpu_vs[j],
            self.k_min[j],
            self.k_max[j],
            self.kv,
            self.max_boxes,
            D=self.D,
            WIDTH=self.width,
            G=self.G,
            BOX_SIZE=self.box_size,
            GPU_CAP=self.gpu_cap_boxes,
            MODE=self.code,
            num_warps=4,
        )

    def mark_filled_step(self, pos_idx: torch.Tensor):
        """Mark active boxes `(pos_idx // box_size)` filled across all layers outside CUDA graph."""
        boxes = (pos_idx // self.box_size).to(torch.long)
        self.filled[:, torch.arange(self.B, device=self.dev), boxes] = True

    def on_box_rollover(self, pos_cpu: torch.Tensor):
        """Flush completed boxes to CPU RAM and pin GPU write slots when any stream crosses a box boundary."""
        for b in range(self.B):
            p = int(pos_cpu[b])
            new_box = p // self.box_size
            for j in range(self.n):
                old_box = self._cur_box_host[j][b]
                if new_box == old_box:
                    continue
                if old_box < new_box:
                    jb = j * self.B + b
                    for kv in range(self.kv):
                        old_slot = self._box_to_slot[jb][kv].get(old_box)
                        if old_slot is not None:
                            self.cpu_k[j, b, kv, old_box].copy_(self.gpu_k[j, b, kv, old_slot].cpu())
                            self.cpu_v[j, b, kv, old_box].copy_(self.gpu_v[j, b, kv, old_slot].cpu())
                            if self.mode != "bf16":
                                self.cpu_ks[j, b, kv, old_box].copy_(self.gpu_ks[j, b, kv, old_slot].cpu())
                                self.cpu_vs[j, b, kv, old_box].copy_(self.gpu_vs[j, b, kv, old_slot].cpu())
                self._cur_box_host[j][b] = new_box
                jb = j * self.B + b
                for kv in range(self.kv):
                    slot = self._alloc_slot(j, b, kv, new_box, {new_box})
                    self.local_slot_gpu[j, b, kv] = slot

    def _select_box_and_slot_candidates(self, j: int, q_basis: torch.Tensor, pos_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute Quest top-K box IDs `(B, n_kv, total_boxes)` and GPU slot IDs on GPU with zero host syncs."""
        _score_boxes_batched_kernel[(self.B * self.kv, triton.cdiv(self.max_boxes, 64))](
            q_basis.contiguous(),
            self.k_min[j],
            self.k_max[j],
            self._scores_buf,
            self.g,
            self.max_boxes,
            self.g * self.D,
            self.D,
            self.max_boxes * self.D,
            self.D,
            self.max_boxes,
            D=self.D,
            BLOCK_B=64,
            BLOCK_R=16,
            BLOCK_D=min(128, self.D),
        )

        cur_box = pos_idx.to(torch.int64) // self.box_size
        parts = []
        if self.sink_boxes > 0:
            s_offs = torch.arange(self.sink_boxes, device=self.dev, dtype=torch.int64)[None, :]
            sink_ok = s_offs <= (cur_box[:, None] - self.local_boxes)
            parts.append(torch.where(sink_ok, s_offs.to(torch.int32), -1)[:, None, :].expand(self.B, self.kv, -1))
        if self.local_boxes > 0:
            l_offs = torch.arange(self.local_boxes, device=self.dev, dtype=torch.int64)[None, :]
            cand_l = (cur_box[:, None] - self.local_boxes + 1) + l_offs
            parts.append(torch.where(cand_l >= 0, cand_l.to(torch.int32), -1)[:, None, :].expand(self.B, self.kv, -1))
        if self.topk_boxes > 0:
            cand = (
                (self._b_idx[None, :] >= self.sink_boxes)
                & (self._b_idx[None, :] <= (cur_box[:, None] - self.local_boxes))
                & self.filled[j]
            )
            masked = torch.where(cand[:, None, :], self._scores_buf, -1e30)
            k_eff = min(self.topk_boxes, self.max_boxes)
            vals, top_idx = torch.topk(masked, k=k_eff, dim=-1, sorted=True)
            top_ids = torch.where(vals > -1e29, top_idx.to(torch.int32), -1)
            if k_eff < self.topk_boxes:
                pad = torch.full((self.B, self.kv, self.topk_boxes - k_eff), -1, device=self.dev, dtype=torch.int32)
                top_ids = torch.cat([top_ids, pad], dim=-1)
            parts.append(top_ids)

        box_ids = torch.cat(parts, dim=-1).contiguous()
        safe = box_ids.clamp_min(0).to(torch.long)
        slot_ids = self.box_to_slot_gpu[j].gather(-1, safe).to(torch.int32)
        slot_ids = torch.where(box_ids >= 0, slot_ids, -1)
        return box_ids, slot_ids

    def _resolve_layer_misses(
        self, j: int, box_ids: torch.Tensor, slot_ids: torch.Tensor, miss_coords: list[list[int]]
    ) -> torch.Tensor:
        """LRU-allocate GPU slots and DMA cold CPU boxes for one layer."""
        box_cpu = box_ids.cpu().tolist()
        slot_cpu = slot_ids.cpu().tolist()
        miss_b_src: list[tuple[int, int, int, int]] = []
        protected_cache: dict[tuple[int, int], set[int]] = {}
        for b_i, kv_i, c_i in miss_coords:
            box_id = box_cpu[b_i][kv_i][c_i]
            key = (b_i, kv_i)
            prot = protected_cache.get(key)
            if prot is None:
                prot = {x for x in box_cpu[b_i][kv_i] if x >= 0}
                protected_cache[key] = prot
            jb = j * self.B + b_i
            was_in = box_id in self._box_to_slot[jb][kv_i]
            slot = self._alloc_slot(j, b_i, kv_i, box_id, prot)
            slot_cpu[b_i][kv_i][c_i] = slot
            if not was_in:
                miss_b_src.append((b_i, kv_i, box_id, slot))

        if miss_b_src:
            m_tot = len(miss_b_src)
            for idx_m, (b_i, kv_i, box_id, _) in enumerate(miss_b_src):
                self._cpu_stage_k[idx_m].copy_(self.cpu_k[j, b_i, kv_i, box_id])
                self._cpu_stage_v[idx_m].copy_(self.cpu_v[j, b_i, kv_i, box_id])
                if self.mode != "bf16":
                    self._cpu_stage_ks[idx_m].copy_(self.cpu_ks[j, b_i, kv_i, box_id])
                    self._cpu_stage_vs[idx_m].copy_(self.cpu_vs[j, b_i, kv_i, box_id])

            self._gpu_stage_k[:m_tot].copy_(self._cpu_stage_k[:m_tot], non_blocking=True)
            self._gpu_stage_v[:m_tot].copy_(self._cpu_stage_v[:m_tot], non_blocking=True)
            dst_idx = torch.tensor(
                [(b_i * self.kv + kv_i) * self.gpu_cap_boxes + sl for b_i, kv_i, _, sl in miss_b_src],
                device=self.dev,
                dtype=torch.long,
            )
            self.gpu_k[j].view(-1, self.box_size, self.width).index_copy_(0, dst_idx, self._gpu_stage_k[:m_tot])
            self.gpu_v[j].view(-1, self.box_size, self.width).index_copy_(0, dst_idx, self._gpu_stage_v[:m_tot])
            if self.mode != "bf16":
                self._gpu_stage_ks[:m_tot].copy_(self._cpu_stage_ks[:m_tot], non_blocking=True)
                self._gpu_stage_vs[:m_tot].copy_(self._cpu_stage_vs[:m_tot], non_blocking=True)
                self.gpu_ks[j].view(-1, self.box_size, self.G).index_copy_(0, dst_idx, self._gpu_stage_ks[:m_tot])
                self.gpu_vs[j].view(-1, self.box_size, self.G).index_copy_(0, dst_idx, self._gpu_stage_vs[:m_tot])

        return torch.tensor(slot_cpu, device=self.dev, dtype=torch.int32)

    def select_boxes_gpu_graph(self, j: int, q_basis: torch.Tensor, pos_idx: torch.Tensor):
        """CUDA-graph-safe Quest selection & GPU slot lookup (defers cold misses via `_miss_flag_gpu`)."""
        box_ids, slot_ids = self._select_box_and_slot_candidates(j, q_basis, pos_idx)
        self.box_ids_buf[j].copy_(box_ids)
        self.slot_ids_buf[j].copy_(slot_ids)
        valid_mask = box_ids >= 0
        self._miss_flag_gpu |= (valid_mask & (slot_ids < 0)).any()
        self._valid_count_gpu += valid_mask.sum()

    def resolve_deferred_misses(self):
        """Populate GPU slots after a `_graph_select` step when `_miss_flag_gpu` fired."""
        valid = self.box_ids_buf >= 0
        miss = valid & (self.slot_ids_buf < 0)
        tot_valid = int(valid.sum())
        tot_miss = int(miss.sum())
        self.misses += tot_miss
        self.hits += tot_valid - tot_miss
        for j in range(self.n):
            mj = miss[j]
            if bool(mj.any()):
                coords = mj.nonzero(as_tuple=False).tolist()
                resolved = self._resolve_layer_misses(j, self.box_ids_buf[j], self.slot_ids_buf[j], coords)
                self.slot_ids_buf[j].copy_(resolved)

    def select_and_resolve_boxes(self, j: int, q_basis: torch.Tensor, pos_idx: torch.Tensor):
        """Score GPU box digests for all B streams, DMA-recall any cold CPU misses, and update static buffers."""
        box_ids, slot_ids = self._select_box_and_slot_candidates(j, q_basis, pos_idx)
        valid_mask = box_ids >= 0
        miss_mask = valid_mask & (slot_ids < 0)
        if not bool(miss_mask.any()):
            self.hits += int(valid_mask.sum())
            self.box_ids_buf[j].copy_(box_ids)
            self.slot_ids_buf[j].copy_(slot_ids)
            return

        n_valid = int(valid_mask.sum())
        miss_coords = miss_mask.nonzero(as_tuple=False).tolist()
        self.misses += len(miss_coords)
        self.hits += n_valid - len(miss_coords)
        resolved = self._resolve_layer_misses(j, box_ids, slot_ids, miss_coords)
        self.box_ids_buf[j].copy_(box_ids)
        self.slot_ids_buf[j].copy_(resolved)

    def attend_slots(
        self, j: int, q: torch.Tensor, pos_idx: torch.Tensor, scale: float, select: bool = False, graph_mode: bool = False
    ) -> torch.Tensor:
        """Batched attention for `(B, H, D)` -> `(B, H, D)` over BoxedKV GPU slots (100% CUDA-graph safe)."""
        q_basis = ((q.float() @ self.R).to(torch.bfloat16) if self.mode == "int4" else q.to(torch.bfloat16)).view(
            self.B, self.kv, self.g, self.D
        )
        if select:
            if graph_mode:
                self.select_boxes_gpu_graph(j, q_basis, pos_idx)
            else:
                self.select_and_resolve_boxes(j, q_basis, pos_idx)

        qr = q_basis.view(self.B * self.kv, self.g, self.D).contiguous()
        flat_n = self.gpu_cap_boxes * self.box_size
        K = self.gpu_k[j].view(self.B * self.kv, flat_n, self.width)
        V = self.gpu_v[j].view(self.B * self.kv, flat_n, self.width)
        KS = K if self.mode == "bf16" else self.gpu_ks[j].view(self.B * self.kv, flat_n, self.G)
        VS = V if self.mode == "bf16" else self.gpu_vs[j].view(self.B * self.kv, flat_n, self.G)
        box_v = self.box_ids_buf[j].view(self.B * self.kv, self.total_boxes)
        slot_v = self.slot_ids_buf[j].view(self.B * self.kv, self.total_boxes)

        _attn_boxed_batched_split[(self.B * self.kv, self.ns_b, 1)](
            qr,
            K,
            V,
            KS,
            VS,
            pos_idx,
            box_v,
            slot_v,
            self._O,
            self._MX,
            self._LS,
            self.kv,
            self.total_boxes,
            scale * LOG2E,
            qr.stride(0),
            qr.stride(1),
            K.stride(0),
            K.stride(1),
            KS.stride(0),
            KS.stride(1),
            box_v.stride(0),
            box_v.stride(1),
            self._O.stride(0),
            self._O.stride(1),
            self._O.stride(2),
            self._MX.stride(0),
            self._MX.stride(1),
            HALF=self.D // 2,
            ROWS=self.rows_pad,
            G=self.g,
            BLOCK_N=self.box_size,
            MODE=self.code,
            GS=self.GS,
            SP_BOXES=self.SP_BOXES,
            num_warps=4,
            num_stages=2,
        )
        _attn_merge[(self.B * self.kv, self.rows_pad)](
            self._O,
            self._MX,
            self._LS,
            self._OUT,
            self.ns_b,
            self._O.stride(0),
            self._O.stride(1),
            self._O.stride(2),
            self._MX.stride(0),
            self._MX.stride(1),
            self._OUT.stride(0),
            self._OUT.stride(1),
            D=self.D,
            BS=self.bs_b,
            CH=8,
            num_warps=4,
        )
        out = self._OUT[:, : self.g, :]
        if self.mode == "int4":
            out = (out.float() @ self.R.T).to(torch.bfloat16)
        return out.reshape(self.B, self.kv * self.g, self.D)

    def write_prefill_stream(self, j: int, b: int, pos_idx: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        """Write prefill chunk `(T, n_kv, D)` for stream `b` into CPU boxes + GPU digests + hot slots."""
        T = k.shape[0]
        if T == 0:
            return
        xf_k = (k.float() @ self.R) if self.mode == "int4" else k.float()
        k_basis = xf_k.to(torch.bfloat16)
        pos_l = pos_idx.to("cpu", dtype=torch.long)
        boxes_l = pos_l // self.box_size
        offs_l = pos_l % self.box_size

        if self.mode == "bf16":
            kc_cpu = k.transpose(0, 1).to(torch.bfloat16).cpu()
            vc_cpu = v.transpose(0, 1).to(torch.bfloat16).cpu()
            kss_cpu = vss_cpu = None
        else:
            def _q_pref(t):
                tf = (t.float() @ self.R) if self.mode == "int4" else t.float()
                bg = tf.view(T, self.kv, self.G, self.GS)
                amax = bg.abs().amax(-1, keepdim=True)
                qmax = 127.0 if self.mode == "int8" else 7.0
                sc = (amax / qmax).clamp_min(1e-12)
                c = torch.round(bg / sc).clamp(-qmax - (0 if self.mode == "int8" else 1), qmax).view(T, self.kv, self.D)
                sc_h = sc.squeeze(-1).to(torch.float16).transpose(0, 1).cpu()
                if self.mode == "int8":
                    return c.to(torch.int8).transpose(0, 1).cpu(), sc_h
                cu = (c + 8).to(torch.uint8)
                h = self.D // 2
                return (cu[..., :h] | (cu[..., h:] << 4)).transpose(0, 1).cpu(), sc_h

            kc_cpu, kss_cpu = _q_pref(k)
            vc_cpu, vss_cpu = _q_pref(v)

        self.cpu_k[j, b, :, boxes_l, offs_l] = kc_cpu
        self.cpu_v[j, b, :, boxes_l, offs_l] = vc_cpu
        if self.mode != "bf16":
            self.cpu_ks[j, b, :, boxes_l, offs_l] = kss_cpu
            self.cpu_vs[j, b, :, boxes_l, offs_l] = vss_cpu

        # GPU digest scatter reduction per touched box
        b_gpu = (pos_idx // self.box_size).to(torch.long)
        idx = b_gpu.view(1, -1, 1).expand(self.kv, -1, self.D)
        kb_t = k_basis.transpose(0, 1).contiguous()
        self.k_min[j, b].scatter_reduce_(1, idx, kb_t, reduce="amin", include_self=True)
        self.k_max[j, b].scatter_reduce_(1, idx, kb_t, reduce="amax", include_self=True)
        self.filled[j, b].index_fill_(0, b_gpu, True)

        # Ensure sink + recent boxes are resident on GPU and track cur_box
        last_box = int(boxes_l[-1])
        self._cur_box_host[j][b] = last_box
        uniq = sorted(set(boxes_l.tolist()))
        keep = uniq[-min(self.gpu_cap_boxes, len(uniq)) :]
        prot = set(keep)
        jb = j * self.B + b
        for kv in range(self.kv):
            for box_id in keep:
                sl = self._alloc_slot(j, b, kv, box_id, prot)
                self.gpu_k[j, b, kv, sl].copy_(self.cpu_k[j, b, kv, box_id].to(self.dev))
                self.gpu_v[j, b, kv, sl].copy_(self.cpu_v[j, b, kv, box_id].to(self.dev))
                if self.mode != "bf16":
                    self.gpu_ks[j, b, kv, sl].copy_(self.cpu_ks[j, b, kv, box_id].to(self.dev))
                    self.gpu_vs[j, b, kv, sl].copy_(self.cpu_vs[j, b, kv, box_id].to(self.dev))
            self.local_slot_gpu[j, b, kv] = self._box_to_slot[jb][kv][last_box]

    def populate_synthetic_context(self, seq_len: int, cold_needle_boxes: list[int] | None = None):
        """Populate `seq_len` filled tokens across all `B` streams using authentic non-zero quantized KV + digests.

        Allocates/touches real CPU RAM pages across all boxes `[0 .. seq_len // box_size]`, seeds GPU digests
        and hot GPU sink+local boxes, and leaves cold middle boxes strictly in CPU RAM for recall stress tests.
        """
        cur_box = seq_len // self.box_size
        n_fill = min(self.max_boxes, cur_box + 1)

        gen = torch.Generator().manual_seed(42)
        if self.mode == "bf16":
            tmpl_k = (torch.randn((2, self.box_size, self.width), generator=gen) * 0.25).to(torch.bfloat16)
            tmpl_v = (torch.randn((2, self.box_size, self.width), generator=gen) * 0.25).to(torch.bfloat16)
            tmpl_s = None
        elif self.mode == "int8":
            tmpl_k = torch.randint(-64, 64, (2, self.box_size, self.width), generator=gen, dtype=torch.int8)
            tmpl_v = torch.randint(-64, 64, (2, self.box_size, self.width), generator=gen, dtype=torch.int8)
            tmpl_s = torch.full((2, self.box_size, self.G), 0.015, dtype=torch.float16)
        else:
            tmpl_k = torch.randint(0, 256, (2, self.box_size, self.width), generator=gen, dtype=torch.uint8)
            tmpl_v = torch.randint(0, 256, (2, self.box_size, self.width), generator=gen, dtype=torch.uint8)
            tmpl_s = torch.full((2, self.box_size, self.G), 0.08, dtype=torch.float16)

        for j in range(self.n):
            for b in range(self.B):
                idx_t = (b + j) % 2
                self.cpu_k[j, b, :, :n_fill].copy_(tmpl_k[idx_t][None, None].expand(self.kv, n_fill, -1, -1))
                self.cpu_v[j, b, :, :n_fill].copy_(tmpl_v[idx_t][None, None].expand(self.kv, n_fill, -1, -1))
                if tmpl_s is not None:
                    self.cpu_ks[j, b, :, :n_fill].copy_(tmpl_s[0][None, None].expand(self.kv, n_fill, -1, -1))
                    self.cpu_vs[j, b, :, :n_fill].copy_(tmpl_s[1][None, None].expand(self.kv, n_fill, -1, -1))

        # Initialize GPU digests & filled mask across all active boxes
        self.filled.zero_()
        self.filled[:, :, :n_fill] = True
        self.k_min[:, :, :, :n_fill].copy_(torch.tensor(-0.05, device=self.dev, dtype=torch.bfloat16))
        self.k_max[:, :, :, :n_fill].copy_(torch.tensor(0.05, device=self.dev, dtype=torch.bfloat16))
        if n_fill < self.max_boxes:
            self.k_min[:, :, :, n_fill:].fill_(float("inf"))
            self.k_max[:, :, :, n_fill:].fill_(float("-inf"))

        # Plant hot sink + local + topk boxes on GPU so warm steps have 100% cache hit, or test cold recalls
        self.box_to_slot_gpu.fill_(-1)
        cold_set = set(cold_needle_boxes or []) - {cur_box}
        sink_ids = list(range(min(self.sink_boxes, cur_box)))
        local_ids = list(range(max(len(sink_ids), cur_box - self.local_boxes + 1), cur_box + 1))
        cand_start = max(len(sink_ids), 8)
        seeded_topk = [bx for bx in range(cand_start, min(cand_start + self.topk_boxes, max(cand_start, cur_box - self.local_boxes))) if bx not in cold_set]
        if cold_needle_boxes:
            for c_bx in cold_needle_boxes:
                if 0 <= c_bx < n_fill:
                    self.k_min[:, :, :, c_bx].fill_(-1.5)
                    self.k_max[:, :, :, c_bx].fill_(1.5)
        else:
            for s_bx in seeded_topk:
                self.k_min[:, :, :, s_bx].fill_(-0.5)
                self.k_max[:, :, :, s_bx].fill_(0.5)

        hot_boxes = []
        seen = set()
        for bx in [cur_box] + sink_ids + local_ids + seeded_topk:
            if bx not in seen and 0 <= bx < n_fill and bx not in cold_set:
                seen.add(bx)
                hot_boxes.append(bx)
        hot_boxes = hot_boxes[: self.gpu_cap_boxes]
        prot = set(hot_boxes)
        self._tick = 10
        for j in range(self.n):
            for b in range(self.B):
                self._cur_box_host[j][b] = cur_box
                jb = j * self.B + b
                for kv in range(self.kv):
                    self._slot_to_box[jb][kv] = [-1] * self.gpu_cap_boxes
                    self._box_to_slot[jb][kv].clear()
                    self._slot_lru[jb][kv] = [0] * self.gpu_cap_boxes
                    for bx in hot_boxes:
                        sl = self._alloc_slot(j, b, kv, bx, prot)
                        self.gpu_k[j, b, kv, sl].copy_(self.cpu_k[j, b, kv, bx].to(self.dev))
                        self.gpu_v[j, b, kv, sl].copy_(self.cpu_v[j, b, kv, bx].to(self.dev))
                        if self.mode != "bf16":
                            self.gpu_ks[j, b, kv, sl].copy_(self.cpu_ks[j, b, kv, bx].to(self.dev))
                            self.gpu_vs[j, b, kv, sl].copy_(self.cpu_vs[j, b, kv, bx].to(self.dev))
                    self.local_slot_gpu[j, b, kv] = self._box_to_slot[jb][kv][cur_box]


# --------------------------------------------------------------------------------------------------
# 3. Batched Qwen4-35B-A3B Decode Engine
# --------------------------------------------------------------------------------------------------

class Qwen4BatchedBoxedEngine:
    """Wraps a shared `Qwen4MoeDecoder` for batched `(B,)` decode with BoxedKV + CUDA-graphed TidalDecode."""

    def __init__(
        self,
        dec: Qwen4MoeDecoder,
        batch_size: int,
        max_len: int,
        kv_mode: str = "int4",
        box_size: int = 64,
        gpu_cap_boxes: int = 48,
        sink_boxes: int = 2,
        local_boxes: int = 16,
        topk_boxes: int = 16,
    ):
        self.dec = dec
        self.B = batch_size
        self.max_len = max_len
        self.kv_mode = kv_mode
        self.dev = dec.dev
        self.dtype = dec.dtype

        if max_len > dec.cos.shape[0]:
            inv = 1.0 / (dec.theta ** (torch.arange(0, dec.rot, 2, dtype=torch.float32, device=self.dev) / dec.rot))
            ang = torch.arange(max_len, device=self.dev, dtype=torch.float32)[:, None] * inv[None]
            emb = torch.cat([ang, ang], -1)
            self.cos = emb.cos().to(self.dtype)
            self.sin = emb.sin().to(self.dtype)
        else:
            self.cos = dec.cos
            self.sin = dec.sin

        self.kv_pool = BatchedBoxedKVPool(
            n_layers=dec.n_attn,
            batch_size=batch_size,
            n_kv=dec.nkv,
            n_q_per_kv=dec.nh // dec.nkv,
            max_len=max_len,
            head_dim=dec.hd,
            mode=kv_mode,
            device=self.dev,
            box_size=box_size,
            gpu_cap_boxes=gpu_cap_boxes,
            sink_boxes=sink_boxes,
            local_boxes=local_boxes,
            topk_boxes=topk_boxes,
        )

        cdim = 2 * dec.lk * dec.dk + dec.lv * dec.dv
        self.conv_state = torch.zeros((dec.n_delta, batch_size, cdim, dec.conv_k - 1), device=self.dev, dtype=self.dtype)
        self.rec_state = torch.zeros((dec.n_delta, batch_size, dec.lv, dec.dk, dec.dv), device=self.dev, dtype=torch.float32)
        self._delta_conv = torch.empty((batch_size, cdim), device=self.dev, dtype=self.dtype)
        self._delta_obuf = torch.empty((batch_size, dec.lv, dec.dv), device=self.dev, dtype=self.dtype)
        self._delta_on = torch.empty((batch_size, dec.lv * dec.dv), device=self.dev, dtype=self.dtype)

        self.ple_conv_state = torch.zeros((batch_size, dec.hc_dim, dec.ple_conv_state_len), device=self.dev, dtype=self.dtype)
        self.ple_token_hist = torch.full((batch_size, dec.ngram_size - 1), dec.ple_eos_id, dtype=torch.long)

        pin = self.dev.type == "cuda"
        self._emb_cpu = torch.empty((batch_size, dec.d), dtype=self.dtype, pin_memory=pin)
        self._emb_gpu = torch.empty((batch_size, dec.d), device=self.dev, dtype=self.dtype)
        self._pos_gpu = torch.zeros((batch_size,), device=self.dev, dtype=torch.long)
        if dec.ple_layers:
            n_ple_cols = (dec.ngram_size - 1) * dec.heads_per_ngram
            ple_row_dim = dec.ple_table_cpu.shape[1]
            ple_dt = dec.ple_table_cpu.dtype
            self._ple_cpu = torch.empty((batch_size * n_ple_cols, ple_row_dim), dtype=ple_dt, pin_memory=pin)
            self._ple_gpu = torch.empty((batch_size * n_ple_cols, ple_row_dim), device=self.dev, dtype=ple_dt)
        self._out_tok_gpu = torch.empty((batch_size,), device=self.dev, dtype=torch.long)

        self._graph_tidal: torch.cuda.CUDAGraph | None = None
        self._graph_select: torch.cuda.CUDAGraph | None = None
        self._graph_pos_offset = 0

    def reset_states(self):
        self.conv_state.zero_()
        self.rec_state.zero_()
        self.ple_conv_state.zero_()
        self.ple_token_hist.fill_(self.dec.ple_eos_id)
        self._graph_tidal = None
        self._graph_select = None

    def _stage_inputs(self, tok_ids_cpu: torch.Tensor, pos_idx_cpu: torch.Tensor):
        dec = self.dec
        self._emb_cpu.copy_(dec.embed_cpu[tok_ids_cpu.cpu()])
        self._emb_gpu.copy_(self._emb_cpu, non_blocking=True)
        self._pos_gpu.copy_(pos_idx_cpu.to(self.dev, non_blocking=True))
        if dec.ple_layers:
            out_ids, new_ctx = ple_hash_indices_batched(
                self.ple_token_hist, tok_ids_cpu.cpu(), dec.ple_layer_multipliers,
                dec.ple_head_vocab_sizes, dec.ple_head_offsets,
                dec.ngram_size, dec.heads_per_ngram, dec.ple_eos_id,
            )
            self.ple_token_hist.copy_(new_ctx)
            self._ple_cpu.copy_(dec.ple_table_cpu[out_ids.view(-1)])
            self._ple_gpu.copy_(self._ple_cpu, non_blocking=True)

    def _rope_b(self, x: torch.Tensor, pos_idx: torch.Tensor) -> torch.Tensor:
        cos = self.cos[pos_idx][:, None]
        sin = self.sin[pos_idx][:, None]
        r, p = x[..., : self.dec.rot], x[..., self.dec.rot :]
        h = self.dec.rot // 2
        rot_r = torch.cat([r[..., :h] * cos[..., :h] - r[..., h:] * sin[..., :h],
                           r[..., h:] * cos[..., h:] + r[..., :h] * sin[..., h:]], -1)
        return torch.cat([rot_r, p], -1)

    def _run_ple_b(self, L: dict, hyper: torch.Tensor, ple_emb: torch.Tensor) -> torch.Tensor:
        dec = self.dec
        p = L["ple"]
        key_n = _zc_norm_grouped(_qlinear(ple_emb, p["key_proj"]), p["norm_key"], dec.hc, dec.d, dec.eps).view(self.B, dec.hc, dec.d)
        val = _qlinear(ple_emb, p["value_proj"])
        q_n = _zc_norm_grouped(hyper, p["norm_query"], dec.hc, dec.d, dec.eps).view(self.B, dec.hc, dec.d)
        gate = (key_n.float() * q_n.float()).sum(dim=-1, keepdim=True) / math.sqrt(dec.d)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate) * val.float().unsqueeze(-2)).flatten(-2).to(self.dtype)
        gated_n = _zc_norm_grouped(gated, p["norm_conv"], dec.hc, dec.d, dec.eps)

        cw = p["conv1d"].float()  # (hc_dim, 4)
        full = torch.cat([self.ple_conv_state, gated_n.unsqueeze(-1)], dim=-1)  # (B, hc_dim, 10)
        cs = (
            full[:, :, 0].float() * cw[:, 0]
            + full[:, :, 3].float() * cw[:, 1]
            + full[:, :, 6].float() * cw[:, 2]
            + full[:, :, 9].float() * cw[:, 3]
        )
        self.ple_conv_state.copy_(full[..., 1:])
        conv_out = F.silu(cs).to(self.dtype)
        return (hyper.float() + gated.float() + conv_out.float()).to(self.dtype)

    def _run_delta_b(self, i: int, x: torch.Tensor) -> torch.Tensor:
        dec = self.dec
        L, j = dec.layers[i], dec.slot[i]
        qkvzb_a = _qlinear(x, L["qkvzb_a"])
        cdim = 2 * dec.lk * dec.dk + dec.lv * dec.dv
        vdim = dec.lv * dec.dv
        mixed, z_flat, b, a = qkvzb_a.split([cdim, vdim, dec.lv, dec.lv], dim=-1)
        _q4_conv_silu_batched_kernel[(self.B, triton.cdiv(cdim, 128))](
            self.conv_state[j], mixed, L["conv"], self._delta_conv,
            cdim, cdim * (dec.conv_k - 1), mixed.stride(0), K=4, BLOCK_C=128,
        )
        _q4_delta_rec_batched_kernel[(self.B, dec.lv, dec.dv // 32)](
            self._delta_conv, self.rec_state[j], self._delta_obuf, b, a, L["A_log"], L["dt_bias"],
            b.stride(0), LK=dec.lk, DK=dec.dk, LV=dec.lv, DV=dec.dv, BV=32, num_warps=4,
        )
        _q4_norm_sigmoid_kernel[(self.B * dec.lv,)](
            self._delta_obuf, L["norm"], z_flat, self._delta_on, z_flat.stride(0),
            T=self.B, LV=dec.lv, DV=dec.dv, eps=dec.eps, num_warps=2,
        )
        return _qlinear(self._delta_on, L["out"])

    def _run_qsa_b(
        self, i: int, x: torch.Tensor, pos_idx: torch.Tensor, select_boxes: bool, graph_mode: bool = False
    ) -> torch.Tensor:
        dec = self.dec
        L, j = dec.layers[i], dec.slot[i]
        qkvi = _qlinear(x, L["qkvi"])
        q_tot = 2 * dec.nh * dec.hd
        kv_tot = dec.nkv * dec.hd
        qg_raw, k_raw, v_raw, _ = qkvi.split([q_tot, kv_tot, kv_tot, (dec.idx_nh + dec.idx_nkv) * dec.idx_hd], dim=-1)

        qg = qg_raw.view(self.B, dec.nh, 2 * dec.hd)
        q, gate = qg.chunk(2, dim=-1)
        gate = gate.reshape(self.B, -1)
        k = k_raw.view(self.B, dec.nkv, dec.hd)
        v = v_raw.view(self.B, dec.nkv, dec.hd)

        q = self._rope_b(_zc_norm(q, L["qn"], dec.eps), pos_idx)
        k = self._rope_b(_zc_norm(k, L["kn"], dec.eps), pos_idx)

        self.kv_pool.write_step_gpu(j, pos_idx, k, v)
        out = self.kv_pool.attend_slots(j, q, pos_idx, dec.hd ** -0.5, select=select_boxes, graph_mode=graph_mode)
        out = out.reshape(self.B, -1).float() * torch.sigmoid(gate.float())
        return _qlinear(out.to(self.dtype), L["o"])

    def _forward_gpu(self, select_boxes: bool, graph_mode: bool = False) -> torch.Tensor:
        dec = self.dec
        if select_boxes and graph_mode:
            self.kv_pool._miss_flag_gpu.zero_()
            self.kv_pool._valid_count_gpu.zero_()
        hyper = self._emb_gpu.unsqueeze(1).expand(-1, dec.hc, -1).reshape(self.B, dec.hc_dim).contiguous()
        ple_emb = (self._ple_gpu.float() * dec.ple_weight_scale).to(self.dtype).view(self.B, dec.d) if dec.ple_layers else None

        for i, L in enumerate(dec.layers):
            if i in dec.ple_layers:
                hyper = self._run_ple_b(L, hyper, ple_emb)
            mixed, inj = _hc_mix(hyper, L["attn_hc"]["norm"], L["attn_hc"]["down_inj"], L["attn_hc"]["up"], dec.hc, dec.d, dec.hc_lr, dec.eps)
            if L["type"] == "delta":
                attn_out = self._run_delta_b(i, mixed)
            else:
                attn_out = self._run_qsa_b(i, mixed, self._pos_gpu, select_boxes=select_boxes, graph_mode=graph_mode)
            hyper = _hc_combine(hyper, attn_out, inj, dec.hc, dec.d)

            mixed, inj = _hc_mix(hyper, L["mlp_hc"]["norm"], L["mlp_hc"]["down_inj"], L["mlp_hc"]["up"], dec.hc, dec.d, dec.hc_lr, dec.eps)
            mlp_out = dec._run_moe(L, mixed)
            hyper = _hc_combine(hyper, mlp_out, inj, dec.hc, dec.d)

        final_in = _hc_mix_only(hyper, dec.hc_mixer["norm"], dec.hc_mixer["down"], dec.hc_mixer["up"], dec.hc, dec.d, dec.eps)
        lg = _qlinear(final_in, dec.lm_head)
        if dec._eos_idx is not None:
            lg = lg.clone()
            lg[..., dec._eos_idx] = float("-inf")
        self._out_tok_gpu.copy_(lg.argmax(-1))
        return self._out_tok_gpu

    def _capture_graph(self, select_boxes: bool) -> torch.cuda.CUDAGraph:
        """Warmup and capture `_forward_gpu` cleanly while preserving recurrent & digest state identically."""
        ar_b = torch.arange(self.B, device=self.dev, dtype=torch.long)
        cur_boxes = (self._pos_gpu // self.kv_pool.box_size).to(torch.long)
        s_conv = self.conv_state.clone()
        s_rec = self.rec_state.clone()
        s_ple = self.ple_conv_state.clone()
        s_kmin = self.kv_pool.k_min[:, ar_b, :, cur_boxes].clone()
        s_kmax = self.kv_pool.k_max[:, ar_b, :, cur_boxes].clone()
        s_box_ids = self.kv_pool.box_ids_buf.clone()
        s_slot_ids = self.kv_pool.slot_ids_buf.clone()

        def _restore():
            self.conv_state.copy_(s_conv)
            self.rec_state.copy_(s_rec)
            self.ple_conv_state.copy_(s_ple)
            self.kv_pool.k_min[:, ar_b, :, cur_boxes] = s_kmin
            self.kv_pool.k_max[:, ar_b, :, cur_boxes] = s_kmax
            self.kv_pool.box_ids_buf.copy_(s_box_ids)
            self.kv_pool.slot_ids_buf.copy_(s_slot_ids)
            self.kv_pool._miss_flag_gpu.zero_()
            self.kv_pool._valid_count_gpu.zero_()

        _ = self._forward_gpu(select_boxes=select_boxes, graph_mode=True)
        torch.cuda.synchronize()
        _restore()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _ = self._forward_gpu(select_boxes=select_boxes, graph_mode=True)
        torch.cuda.synchronize()
        _restore()
        return g

    def step(self, tok_ids_cpu: torch.Tensor, pos_idx_cpu: torch.Tensor, use_cuda_graph: bool = True, select_boxes: bool = True) -> torch.Tensor:
        """Advance all `B` streams by 1 token, returning next greedy tokens `(B,)` on CPU."""
        if int(((pos_idx_cpu % self.kv_pool.box_size) == 0).any()):
            self.kv_pool.on_box_rollover(pos_idx_cpu)
            select_boxes = True
        self._stage_inputs(tok_ids_cpu, pos_idx_cpu)
        self.kv_pool.mark_filled_step(self._pos_gpu)

        if use_cuda_graph and self.dev.type == "cuda":
            if select_boxes:
                if self._graph_select is None:
                    self._graph_select = self._capture_graph(select_boxes=True)
                self._graph_select.replay()
                out = self._out_tok_gpu.cpu()
                if bool(self.kv_pool._miss_flag_gpu.item()):
                    self.kv_pool.resolve_deferred_misses()
                else:
                    self.kv_pool.hits += int(self.kv_pool._valid_count_gpu.item())
                return out
            else:
                if self._graph_tidal is None:
                    self._graph_tidal = self._capture_graph(select_boxes=False)
                self._graph_tidal.replay()
                return self._out_tok_gpu.cpu()

        _ = self._forward_gpu(select_boxes=select_boxes, graph_mode=False)
        return self._out_tok_gpu.cpu()

    def prefill_stream(self, b: int, prompt_ids: torch.Tensor, chunk: int = 512) -> int:
        """Prefill one real prompt into batch slot `b` matching `Qwen4MoeDecoder.prefill_chunked`."""
        dec = self.dec
        T = prompt_ids.shape[0]
        self.conv_state[:, b].zero_()
        self.rec_state[:, b].zero_()
        self.ple_conv_state[b].zero_()
        self.ple_token_hist[b].fill_(dec.ple_eos_id)

        last_logit = None
        for s0 in range(0, T, chunk):
            s1 = min(T, s0 + chunk)
            pos = torch.arange(s0, s1, device=self.dev)
            ids_c = prompt_ids[s0:s1]
            tk = s1 - s0
            hyper = dec._embed(ids_c).unsqueeze(1).expand(-1, dec.hc, -1).reshape(tk, dec.hc_dim).contiguous()
            if dec.ple_layers:
                out_ids, new_ctx = ple_hash_indices(
                    self.ple_token_hist[b], ids_c.cpu(), dec.ple_layer_multipliers,
                    dec.ple_head_vocab_sizes, dec.ple_head_offsets,
                    dec.ngram_size, dec.heads_per_ngram, dec.ple_eos_id,
                )
                self.ple_token_hist[b].copy_(new_ctx)
                raw = dec.ple_table_cpu[out_ids.view(-1)].to(self.dev)
                ple_emb = (raw.float() * dec.ple_weight_scale).to(self.dtype).view(tk, dec.d)
            else:
                ple_emb = None

            for i, L in enumerate(dec.layers):
                if i in dec.ple_layers:
                    p = L["ple"]
                    key_n = _zc_norm_grouped(_qlinear(ple_emb, p["key_proj"]), p["norm_key"], dec.hc, dec.d, dec.eps).view(tk, dec.hc, dec.d)
                    val = _qlinear(ple_emb, p["value_proj"])
                    q_n = _zc_norm_grouped(hyper, p["norm_query"], dec.hc, dec.d, dec.eps).view(tk, dec.hc, dec.d)
                    gate = (key_n.float() * q_n.float()).sum(dim=-1, keepdim=True) / math.sqrt(dec.d)
                    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                    gated = (torch.sigmoid(gate) * val.float().unsqueeze(-2)).flatten(-2).to(self.dtype)
                    gated_n = _zc_norm_grouped(gated, p["norm_conv"], dec.hc, dec.d, dec.eps)
                    full = torch.cat([self.ple_conv_state[b : b + 1], gated_n.t().unsqueeze(0)], dim=-1)
                    self.ple_conv_state[b : b + 1].copy_(full[..., -dec.ple_conv_state_len :])
                    cout = F.silu(
                        F.conv1d(full.float(), p["conv1d"].float().unsqueeze(1), None, padding=0, dilation=dec.ngram_size, groups=dec.hc_dim)[..., -tk:]
                    ).to(self.dtype)[0].t()
                    hyper = (hyper.float() + gated.float() + cout.float()).to(self.dtype)

                mixed, inj = _hc_mix(hyper, L["attn_hc"]["norm"], L["attn_hc"]["down_inj"], L["attn_hc"]["up"], dec.hc, dec.d, dec.hc_lr, dec.eps)
                if L["type"] == "delta":
                    j = dec.slot[i]
                    qkvzb_a = _qlinear(mixed, L["qkvzb_a"])
                    cdim = 2 * dec.lk * dec.dk + dec.lv * dec.dv
                    vdim = dec.lv * dec.dv
                    mx, zf, bv, av = qkvzb_a.split([cdim, vdim, dec.lv, dec.lv], dim=-1)
                    mt = mx.t()[None]
                    full_c = torch.cat([self.conv_state[j, b : b + 1], mt], -1).to(L["conv"].dtype)
                    self.conv_state[j, b : b + 1].copy_(full_c[..., -(dec.conv_k - 1) :])
                    conv = F.silu(F.conv1d(full_c.float(), L["conv"].float().unsqueeze(1), None, padding=0, groups=cdim)[..., -tk:]).to(mt.dtype)
                    q, k, v = conv[0].t().split([dec.lk * dec.dk, dec.lk * dec.dk, vdim], -1)
                    q, k, v = q.reshape(tk, dec.lk, dec.dk), k.reshape(tk, dec.lk, dec.dk), v.reshape(tk, dec.lv, dec.dv)
                    beta = bv.sigmoid().float()
                    g = -L["A_log"].float().exp() * F.softplus(av.float() + L["dt_bias"])
                    o, s = _q4_chunk_delta_prefill(q, k, v, g, beta, initial_state=None if s0 == 0 else self.rec_state[j, b : b + 1])
                    self.rec_state[j, b : b + 1].copy_(s)
                    of = o.reshape(-1, dec.dv).float()
                    on = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + dec.eps)).to(self.dtype)
                    on = (L["norm"] * on).float() * torch.sigmoid(zf.reshape(-1, dec.dv).float())
                    attn_out = _qlinear(on.to(self.dtype).reshape(tk, vdim), L["out"])
                else:
                    j = dec.slot[i]
                    qkvi = _qlinear(mixed, L["qkvi"])
                    q_tot = 2 * dec.nh * dec.hd
                    kv_tot = dec.nkv * dec.hd
                    qg_raw, k_raw, v_raw, _ = qkvi.split([q_tot, kv_tot, kv_tot, (dec.idx_nh + dec.idx_nkv) * dec.idx_hd], dim=-1)
                    q, gate = qg_raw.view(tk, dec.nh, 2 * dec.hd).chunk(2, dim=-1)
                    gate = gate.reshape(tk, -1)
                    cos_p, sin_p = self.cos[pos][:, None], self.sin[pos][:, None]
                    h_r = dec.rot // 2
                    def _rp(t):
                        r, p2 = t[..., : dec.rot], t[..., dec.rot :]
                        return torch.cat([torch.cat([r[..., :h_r] * cos_p[..., :h_r] - r[..., h_r:] * sin_p[..., :h_r],
                                                     r[..., h_r:] * cos_p[..., h_r:] + r[..., :h_r] * sin_p[..., h_r:]], -1), p2], -1)
                    q = _rp(_zc_norm(q, L["qn"], dec.eps))
                    k = _rp(_zc_norm(k_raw.view(tk, dec.nkv, dec.hd), L["kn"], dec.eps))
                    v = v_raw.view(tk, dec.nkv, dec.hd)
                    self.kv_pool.write_prefill_stream(j, b, pos, k, v)
                    # Build dense up to s1 from CPU boxes (or chunked <= total_boxes): exact SDPA for prefill verification
                    end_box = s1 // self.kv_pool.box_size + (1 if s1 % self.kv_pool.box_size else 0)
                    kd_c = self.kv_pool.cpu_k[j, b, :, :end_box].reshape(dec.nkv, end_box * self.kv_pool.box_size, self.kv_pool.width)[:, :s1]
                    vd_c = self.kv_pool.cpu_v[j, b, :, :end_box].reshape(dec.nkv, end_box * self.kv_pool.box_size, self.kv_pool.width)[:, :s1]
                    if self.kv_mode == "bf16":
                        kd, vd = kd_c.to(self.dev), vd_c.to(self.dev)
                    else:
                        ksc_c = self.kv_pool.cpu_ks[j, b, :, :end_box].reshape(dec.nkv, end_box * self.kv_pool.box_size, self.kv_pool.G)[:, :s1]
                        vsc_c = self.kv_pool.cpu_vs[j, b, :, :end_box].reshape(dec.nkv, end_box * self.kv_pool.box_size, self.kv_pool.G)[:, :s1]
                        def _deq_chunk(c_c, s_c):
                            c_g, s_g = c_c.to(self.dev), s_c.to(self.dev)
                            xf = c_g.float() if self.kv_mode == "int8" else torch.cat([(c_g & 15).float() - 8, (c_g >> 4).float() - 8], -1)
                            xf = (xf.view(dec.nkv, s1, self.kv_pool.G, self.kv_pool.GS) * s_g.float()[..., None]).view(dec.nkv, s1, dec.hd)
                            if self.kv_mode == "int4":
                                xf = xf @ self.kv_pool.R.T
                            return xf.to(self.dtype)
                        kd, vd = _deq_chunk(kd_c, ksc_c), _deq_chunk(vd_c, vsc_c)
                    ar_s = torch.arange(s1, device=self.dev)
                    m_pref = torch.where(ar_s[None, :] <= pos[:, None], 0.0, float("-inf")).to(self.dtype)[None, None]
                    out_q = F.scaled_dot_product_attention(q.transpose(0, 1)[None], kd[None], vd[None], attn_mask=m_pref, enable_gqa=True, scale=dec.hd ** -0.5)[0]
                    attn_out = _qlinear((out_q.transpose(0, 1).reshape(tk, -1).float() * torch.sigmoid(gate.float())).to(self.dtype), L["o"])

                hyper = _hc_combine(hyper, attn_out, inj, dec.hc, dec.d)
                mixed, inj = _hc_mix(hyper, L["mlp_hc"]["norm"], L["mlp_hc"]["down_inj"], L["mlp_hc"]["up"], dec.hc, dec.d, dec.hc_lr, dec.eps)
                mlp_out = dec._run_moe(L, mixed)
                hyper = _hc_combine(hyper, mlp_out, inj, dec.hc, dec.d)

            if s1 == T:
                final_in = _hc_mix_only(hyper[-1:], dec.hc_mixer["norm"], dec.hc_mixer["down"], dec.hc_mixer["up"], dec.hc, dec.d, dec.eps)
                last_logit = _qlinear(final_in, dec.lm_head)
        return int(dec.greedy(last_logit).item())

    def benchmark_decode(
        self,
        start_pos: int,
        n_steps: int = 64,
        warmup: int = 8,
        reselect_every: int = 4,
        use_cuda_graph: bool = True,
    ) -> dict:
        """Warm up and measure batched decode throughput across `B` concurrent streams."""
        pos_cpu = torch.full((self.B,), start_pos, dtype=torch.long)
        toks_cpu = torch.randint(100, 5000, (self.B,), dtype=torch.long)

        # Initial selection + warmup steps (never allow pos >= max_len)
        for w in range(warmup):
            cur_pos = pos_cpu + w
            if int(cur_pos.max()) >= self.max_len - n_steps - 2:
                break
            sel = (w % reselect_every == 0) or (not use_cuda_graph)
            toks_cpu = self.step(toks_cpu, cur_pos, use_cuda_graph=use_cuda_graph, select_boxes=sel)

        # Re-capture CUDA graph cleanly on first non-select step if needed
        if use_cuda_graph and reselect_every > 1:
            self.kv_pool.hits = 0
            self.kv_pool.misses = 0
        else:
            self.kv_pool.hits = 0
            self.kv_pool.misses = 0

        base_pos = pos_cpu + warmup
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for s in range(n_steps):
            sel = (s % reselect_every == 0) or (reselect_every == 1)
            toks_cpu = self.step(toks_cpu, base_pos + s, use_cuda_graph=use_cuda_graph, select_boxes=sel)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        tot_tokens = n_steps * self.B
        tot_lookups = self.kv_pool.hits + self.kv_pool.misses
        return {
            "batch_size": self.B,
            "context_pos": start_pos,
            "n_steps": n_steps,
            "reselect_every": reselect_every,
            "use_cuda_graph": use_cuda_graph,
            "elapsed_s": round(dt, 4),
            "step_ms": round(1000.0 * dt / n_steps, 3),
            "agg_tps": round(tot_tokens / dt, 2),
            "per_stream_tps": round(n_steps / dt, 2),
            "hits": self.kv_pool.hits,
            "misses": self.kv_pool.misses,
            "hit_rate": round(self.kv_pool.hits / tot_lookups, 6) if tot_lookups > 0 else 1.0,
        }
