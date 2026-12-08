"""TriAttention (arXiv:2604.04921) trigonometric pre-RoPE KV compression & batched GPU KV store for radan_engine."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .kv import LOG2E, MODES, _attn_merge, _kv_step, _rotation
from .qwen4_batched import (
    _q4_conv_silu_batched_kernel,
    _q4_delta_rec_batched_kernel,
    ple_hash_indices_batched,
)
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

DEFAULT_TRIG_OFFSETS: tuple[int, ...] = (64, 256, 1024, 4096, 16384, 65536)


def _apply_rope_offset(q: torch.Tensor, delta: float, rot: int, theta: float) -> torch.Tensor:
    """Rotate `q (..., D)` by relative offset `+delta` on `[:rot]` preserving `[rot:]` static channels."""
    dev = q.device
    inv = 1.0 / (theta ** (torch.arange(0, rot, 2, dtype=torch.float32, device=dev) / rot))
    ang = float(delta) * inv
    cos = torch.cat([ang, ang], dim=-1).cos()
    sin = torch.cat([ang, ang], dim=-1).sin()
    r, tail = q[..., :rot].float(), q[..., rot:].float()
    h = rot // 2
    rot_r = torch.cat(
        [
            r[..., :h] * cos[..., :h] - r[..., h:] * sin[..., :h],
            r[..., h:] * cos[..., h:] + r[..., :h] * sin[..., h:],
        ],
        dim=-1,
    )
    return torch.cat([rot_r, tail], dim=-1)


@dataclass
class TriCalibrationStats:
    """Calibrated pre-RoPE Q/K concentration centers for TriAttention scoring."""

    q_center: torch.Tensor          # (n_layers, nh, D) float32
    k_center: torch.Tensor          # (n_layers, nkv, D) float32
    q_concentration: torch.Tensor   # (n_layers, nh) float32 Mean Resultant Length R in [0, 1]
    q_disp: torch.Tensor            # (n_layers, nh) float32 RMS dispersion tau
    rot: int
    theta: float
    offsets: tuple[int, ...] = DEFAULT_TRIG_OFFSETS

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "q_center": self.q_center.cpu(),
                "k_center": self.k_center.cpu(),
                "q_concentration": self.q_concentration.cpu(),
                "q_disp": self.q_disp.cpu(),
                "rot": int(self.rot),
                "theta": float(self.theta),
                "offsets": tuple(int(x) for x in self.offsets),
            },
            p,
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> TriCalibrationStats:
        d = torch.load(path, map_location="cpu", weights_only=True)
        return cls(
            q_center=d["q_center"].float(),
            k_center=d["k_center"].float(),
            q_concentration=d["q_concentration"].float(),
            q_disp=d["q_disp"].float(),
            rot=int(d["rot"]),
            theta=float(d["theta"]),
            offsets=tuple(int(x) for x in d.get("offsets", DEFAULT_TRIG_OFFSETS)),
        )

    @classmethod
    def default_uncalibrated(
        cls, n_layers: int, nh: int, nkv: int, D: int, rot: int, theta: float, offsets: tuple[int, ...] = DEFAULT_TRIG_OFFSETS
    ) -> TriCalibrationStats:
        """Fallback uncalibrated stats (zero Q/K centers, uniform norm weight) for unit tests."""
        return cls(
            q_center=torch.zeros((n_layers, nh, D), dtype=torch.float32),
            k_center=torch.zeros((n_layers, nkv, D), dtype=torch.float32),
            q_concentration=torch.zeros((n_layers, nh), dtype=torch.float32),
            q_disp=torch.ones((n_layers, nh), dtype=torch.float32) * math.sqrt(D),
            rot=rot,
            theta=theta,
            offsets=offsets,
        )

    def build_trig_probes(self, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute GPU trigonometric probe matrix `Q_trig (n_layers, nkv, g * len(offsets), D)` BF16 and `norm_w (n_layers, nkv)` fp32."""
        dev = torch.device(device)
        n_layers, nh, D = self.q_center.shape
        nkv = self.k_center.shape[1]
        g = nh // nkv
        qc = self.q_center.to(dev)
        probes = []
        for delta in self.offsets:
            probes.append(_apply_rope_offset(qc, delta, self.rot, self.theta))  # (n_layers, nh, D)
        # Stack as (n_layers, nh, L_off, D) -> reshape (n_layers, nkv, g * L_off, D)
        q_trig = torch.stack(probes, dim=2).view(n_layers, nkv, g * len(self.offsets), D).to(torch.bfloat16).contiguous()

        conc = self.q_concentration.to(dev).view(n_layers, nkv, g)
        disp = self.q_disp.to(dev).view(n_layers, nkv, g)
        norm_w = ((1.0 - conc).clamp_min(0.0) * disp / math.sqrt(D)).amax(dim=-1).to(torch.float32).contiguous()
        return q_trig, norm_w


@torch.inference_mode()
def calibrate_qwen4_tri_centers(
    dec: Qwen4MoeDecoder,
    prompt_ids: torch.Tensor,
    chunk: int = 512,
    offsets: tuple[int, ...] = DEFAULT_TRIG_OFFSETS,
) -> TriCalibrationStats:
    """Run one prefill pass over `prompt_ids` on `dec` to capture per-head pre-RoPE Q/K concentration centers."""
    T_tot = prompt_ids.shape[0]
    n_attn, nh, nkv, D = dec.n_attn, dec.nh, dec.nkv, dec.hd

    q_sum = torch.zeros((n_attn, nh, D), device=dec.dev, dtype=torch.float64)
    q_dir_sum = torch.zeros((n_attn, nh, D), device=dec.dev, dtype=torch.float64)
    q_sq_sum = torch.zeros((n_attn, nh), device=dec.dev, dtype=torch.float64)
    k_sum = torch.zeros((n_attn, nkv, D), device=dec.dev, dtype=torch.float64)

    dec.conv_state.zero_()
    dec.rec_state.zero_()
    dec.ple_conv_state.zero_()
    dec.ple_token_hist.fill_(dec.ple_eos_id)
    dec.kv = None  # We run exact chunked SDPA during calibration

    # Hold temporary KV across chunks on GPU (small calibration prompts <= 8K)
    k_hist: list[list[torch.Tensor]] = [[] for _ in range(n_attn)]
    v_hist: list[list[torch.Tensor]] = [[] for _ in range(n_attn)]

    inv = 1.0 / (dec.theta ** (torch.arange(0, dec.rot, 2, dtype=torch.float32, device=dec.dev) / dec.rot))
    ang = torch.arange(T_tot, device=dec.dev, dtype=torch.float32)[:, None] * inv[None]
    emb = torch.cat([ang, ang], -1)
    cos_all = emb.cos().to(dec.dtype)
    sin_all = emb.sin().to(dec.dtype)
    h_r = dec.rot // 2

    def _rope_cal(t: torch.Tensor, pos_idx: torch.Tensor) -> torch.Tensor:
        c = cos_all[pos_idx][:, None]
        s = sin_all[pos_idx][:, None]
        r, p2 = t[..., : dec.rot], t[..., dec.rot :]
        return torch.cat(
            [torch.cat([r[..., :h_r] * c[..., :h_r] - r[..., h_r:] * s[..., :h_r],
                        r[..., h_r:] * c[..., h_r:] + r[..., :h_r] * s[..., h_r:]], -1), p2],
            -1,
        )

    for s0 in range(0, T_tot, chunk):
        s1 = min(T_tot, s0 + chunk)
        pos = torch.arange(s0, s1, device=dec.dev)
        ids_c = prompt_ids[s0:s1]
        tk = s1 - s0
        is_first = s0 == 0
        dec.extending = not is_first
        hyper = dec._embed(ids_c).unsqueeze(1).expand(-1, dec.hc, -1).reshape(tk, dec.hc_dim).contiguous()
        ple_emb = dec._ple_embed(ids_c.cpu(), commit_state=True) if dec.ple_layers else None

        for i, L in enumerate(dec.layers):
            if i in dec.ple_layers:
                hyper = dec._run_ple(L, hyper, ple_emb, prefill=is_first)
            mixed, inj = _hc_mix(hyper, L["attn_hc"]["norm"], L["attn_hc"]["down_inj"], L["attn_hc"]["up"], dec.hc, dec.d, dec.hc_lr, dec.eps)
            j = dec.slot[i]
            if L["type"] == "delta":
                attn_out = dec._run_delta(i, mixed, prefill=is_first)
            else:
                qkvi = _qlinear(mixed, L["qkvi"])
                q_tot = 2 * nh * D
                kv_tot = nkv * D
                qg_raw, k_raw, v_raw, _ = qkvi.split([q_tot, kv_tot, kv_tot, (dec.idx_nh + dec.idx_nkv) * dec.idx_hd], dim=-1)
                q_raw, gate = qg_raw.view(tk, nh, 2 * D).chunk(2, dim=-1)
                gate = gate.reshape(tk, -1)
                q_pre = _zc_norm(q_raw, L["qn"], dec.eps)
                k_pre = _zc_norm(k_raw.view(tk, nkv, D), L["kn"], dec.eps)
                v = v_raw.view(tk, nkv, D)

                # Accumulate pre-RoPE Q/K concentration stats
                qf = q_pre.double()
                kf = k_pre.double()
                q_sum[j].add_(qf.sum(dim=0))
                q_dir_sum[j].add_((qf / qf.norm(dim=-1, keepdim=True).clamp_min(1e-8)).sum(dim=0))
                q_sq_sum[j].add_(qf.pow(2).sum(dim=(0, 2)))
                k_sum[j].add_(kf.sum(dim=0))

                q = _rope_cal(q_pre, pos).transpose(0, 1)
                k = _rope_cal(k_pre, pos).transpose(0, 1)
                k_hist[j].append(k)
                v_hist[j].append(v.transpose(0, 1))
                kd = torch.cat(k_hist[j], dim=1)
                vd = torch.cat(v_hist[j], dim=1)
                ar_s = torch.arange(s1, device=dec.dev)
                m = torch.where(ar_s[None, :] <= pos[:, None], 0.0, float("-inf")).to(dec.dtype)[None, None]
                out = F.scaled_dot_product_attention(q[None], kd[None], vd[None], attn_mask=m, enable_gqa=True, scale=D ** -0.5)[0]
                attn_out = _qlinear((out.transpose(0, 1).reshape(tk, -1).float() * torch.sigmoid(gate.float())).to(dec.dtype), L["o"])
            hyper = _hc_combine(hyper, attn_out, inj, dec.hc, dec.d)
            mixed, inj = _hc_mix(hyper, L["mlp_hc"]["norm"], L["mlp_hc"]["down_inj"], L["mlp_hc"]["up"], dec.hc, dec.d, dec.hc_lr, dec.eps)
            mlp_out = dec._run_moe(L, mixed)
            hyper = _hc_combine(hyper, mlp_out, inj, dec.hc, dec.d)

    dec.extending = False
    del k_hist, v_hist
    q_mean = (q_sum / float(T_tot)).float()
    k_mean = (k_sum / float(T_tot)).float()
    q_conc = (q_dir_sum / float(T_tot)).norm(dim=-1).float().clamp(0.0, 1.0)
    var = (q_sq_sum / float(T_tot) - q_mean.double().pow(2).sum(dim=-1)).clamp_min(1e-6)
    q_disp = var.sqrt().float()

    # Restore dec.kv to minimal state so dec remains usable cleanly
    dec.set_max_len(256)
    return TriCalibrationStats(
        q_center=q_mean.cpu(),
        k_center=k_mean.cpu(),
        q_concentration=q_conc.cpu(),
        q_disp=q_disp.cpu(),
        rot=dec.rot,
        theta=dec.theta,
        offsets=offsets,
    )


# --------------------------------------------------------------------------------------------------
# 1. Triton Kernels for CUDA-Graph-Safe Contiguous TriAttention KV Store
# --------------------------------------------------------------------------------------------------

@triton.jit
def _batched_tri_kv_write_kernel(
    KC,
    VC,
    KSC,
    VSC,
    K_SCORES,
    POS_IDX,
    CUR_LEN,
    GPU_K,
    GPU_V,
    GPU_KS,
    GPU_VS,
    SCORES,
    SLOT_POS,
    N_KV,
    CAP,
    WIDTH: tl.constexpr,
    G: tl.constexpr,
    MODE: tl.constexpr,
):
    """Write 1 quantized token + TriAttention score per `(b, kv)` at contiguous `slot = CUR_LEN[b]`."""
    bk = tl.program_id(0)
    b = bk // N_KV
    kv = bk % N_KV
    slot = tl.load(CUR_LEN + b).to(tl.int64)
    pos = tl.load(POS_IDX + b).to(tl.int32)

    rw = tl.arange(0, WIDTH)
    dst_tok = bk * CAP * WIDTH + slot * WIDTH + rw
    src_tok = bk * WIDTH + rw
    tl.store(GPU_K + dst_tok, tl.load(KC + src_tok))
    tl.store(GPU_V + dst_tok, tl.load(VC + src_tok))

    if MODE != 0:
        rg = tl.arange(0, G)
        dst_s = bk * CAP * G + slot * G + rg
        src_s = bk * G + rg
        tl.store(GPU_KS + dst_s, tl.load(KSC + src_s))
        tl.store(GPU_VS + dst_s, tl.load(VSC + src_s))

    tl.store(SCORES + bk * CAP + slot, tl.load(K_SCORES + bk))
    tl.store(SLOT_POS + bk * CAP + slot, pos)


@triton.jit
def _attn_tri_batched_split(
    Q,
    K,
    V,
    KS,
    VS,
    CUR_LEN,
    O,
    MX,
    LS,
    N_KV,
    qk_scale,
    sq_bk,
    sq_r,
    sk_bk,
    sk_n,
    ss_bk,
    ss_n,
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
    SP_TOKS: tl.constexpr,
):
    """Batched contiguous Split-K attention over retained TriKV slots `0 .. CUR_LEN[b]` (inclusive)."""
    bk = tl.program_id(0)
    sp = tl.program_id(1)
    b = bk // N_KV
    hi_lim = tl.load(CUR_LEN + b).to(tl.int64) + 1
    start = sp * SP_TOKS
    end = tl.minimum(start + SP_TOKS, hi_lim)

    rows = tl.arange(0, ROWS)
    rmask = rows < G
    d = tl.arange(0, HALF)
    q_lo = tl.load(Q + bk * sq_bk + rows[:, None] * sq_r + d[None, :], mask=rmask[:, None], other=0.0)
    q_hi = tl.load(Q + bk * sq_bk + rows[:, None] * sq_r + HALF + d[None, :], mask=rmask[:, None], other=0.0)

    m_i = tl.full([ROWS], float("-inf"), tl.float32)
    l_i = tl.zeros([ROWS], tl.float32)
    acc_lo = tl.zeros([ROWS, HALF], tl.float32)
    acc_hi = tl.zeros([ROWS, HALF], tl.float32)

    for n0 in range(start, end, BLOCK_N):
        n = n0 + tl.arange(0, BLOCK_N)
        nmask = n < end
        m_i, l_i, acc_lo, acc_hi = _kv_step(
            q_lo,
            q_hi,
            K,
            V,
            KS,
            VS,
            n,
            nmask,
            nmask[None, :],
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


# --------------------------------------------------------------------------------------------------
# 2. Batched GPU-Resident TriKVPool (Zero CPU KV Cache)
# --------------------------------------------------------------------------------------------------

class BatchedTriKVPool:
    """Budgeted GPU-only KV pool using TriAttention pre-RoPE trigonometric + norm scoring & periodic compaction."""

    GS = 32
    SP_TOKS = 256
    BLOCK_N = 64

    def __init__(
        self,
        n_layers: int,
        batch_size: int,
        n_kv: int,
        n_q_per_kv: int,
        budget: int,
        head_dim: int,
        rot: int,
        theta: float,
        mode: str,
        device: torch.device | str,
        compress_stride: int = 256,
        sink_tokens: int = 64,
        recent_tokens: int = 512,
        calib: TriCalibrationStats | None = None,
    ):
        if mode not in MODES:
            raise ValueError(f"Unsupported kv_mode: {mode}")
        if budget < sink_tokens + recent_tokens:
            sink_tokens = min(sink_tokens, budget // 8)
            recent_tokens = min(recent_tokens, budget // 2)
        self.n = n_layers
        self.B = batch_size
        self.kv = n_kv
        self.g = n_q_per_kv
        self.budget = budget
        self.compress_stride = compress_stride
        self.cap = budget + compress_stride
        self.sink_tokens = sink_tokens
        self.recent_tokens = recent_tokens
        self.D = head_dim
        self.rot = rot
        self.theta = theta
        self.mode = mode
        self.code = MODES[mode]
        self.dev = torch.device(device)

        self.width = head_dim if mode in ("bf16", "int8") else head_dim // 2
        self.G = head_dim // self.GS
        self.q_dt = {"bf16": torch.bfloat16, "int8": torch.int8, "int4": torch.uint8}[mode]
        self.R = _rotation(head_dim, self.dev) if mode == "int4" else None

        if calib is None:
            calib = TriCalibrationStats.default_uncalibrated(n_layers, n_kv * n_q_per_kv, n_kv, head_dim, rot, theta)
        self.q_trig, self.norm_w = calib.build_trig_probes(self.dev)  # (n, nkv, g*L, D), (n, nkv)

        # 100% GPU-resident contiguous KV pool + per-slot TriAttention importance scores
        self.gpu_k = torch.zeros((n_layers, batch_size, n_kv, self.cap, self.width), device=self.dev, dtype=self.q_dt)
        self.gpu_v = torch.zeros_like(self.gpu_k)
        if mode != "bf16":
            self.gpu_ks = torch.zeros((n_layers, batch_size, n_kv, self.cap, self.G), device=self.dev, dtype=torch.float16)
            self.gpu_vs = torch.zeros_like(self.gpu_ks)
        else:
            self.gpu_ks = self.gpu_vs = self.gpu_k

        self.scores = torch.full((n_layers, batch_size, n_kv, self.cap), -1e30, device=self.dev, dtype=torch.float32)
        self.slot_pos = torch.full((n_layers, batch_size, n_kv, self.cap), -1, device=self.dev, dtype=torch.int32)
        self.cur_len_gpu = torch.zeros((batch_size,), device=self.dev, dtype=torch.int32)
        self.cur_len_host = torch.zeros((batch_size,), dtype=torch.int64)

        self.ns = triton.cdiv(self.cap, self.SP_TOKS)
        self.bs = triton.next_power_of_2(self.ns)
        self.rows_pad = max(16, triton.next_power_of_2(n_q_per_kv))
        self._O = torch.zeros((batch_size * n_kv, self.ns, self.rows_pad, head_dim), device=self.dev, dtype=torch.float32)
        self._MX = torch.zeros((batch_size * n_kv, self.ns, self.rows_pad), device=self.dev, dtype=torch.float32)
        self._LS = torch.zeros((batch_size * n_kv, self.ns, self.rows_pad), device=self.dev, dtype=torch.float32)
        self._OUT = torch.empty((batch_size * n_kv, self.rows_pad, head_dim), device=self.dev, dtype=torch.bfloat16)

        self.compactions = 0
        self.evicted_tokens = 0

    def reset(self):
        self.gpu_k.zero_()
        self.gpu_v.zero_()
        if self.mode != "bf16":
            self.gpu_ks.zero_()
            self.gpu_vs.zero_()
        self.scores.fill_(-1e30)
        self.slot_pos.fill_(-1)
        self.cur_len_gpu.zero_()
        self.cur_len_host.zero_()
        self.compactions = 0
        self.evicted_tokens = 0

    def gpu_kv_bytes(self) -> int:
        tot = (
            self.gpu_k.numel() * self.gpu_k.element_size() * 2
            + self.scores.numel() * self.scores.element_size()
            + self.slot_pos.numel() * self.slot_pos.element_size()
            + self._O.numel() * self._O.element_size()
            + self._MX.numel() * self._MX.element_size() * 2
            + self._OUT.numel() * self._OUT.element_size()
        )
        if self.mode != "bf16":
            tot += self.gpu_ks.numel() * self.gpu_ks.element_size() * 2
        return tot

    def score_keys_pre_rope(self, j: int, k_pre: torch.Tensor) -> torch.Tensor:
        """Compute TriAttention dual-signal score `(..., n_kv)` float32 from pre-RoPE keys `k_pre (..., n_kv, D)`."""
        trig_dots = torch.einsum("...kd,kld->...kl", k_pre.to(torch.bfloat16), self.q_trig[j]).float()
        trig_score = trig_dots.amax(dim=-1)
        norm_sig = k_pre.float().norm(dim=-1) * self.norm_w[j]
        return trig_score + norm_sig

    def _quant_vectors(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Quantize `(M, n_kv, D)` -> `(codes, scales)` in `self.mode` layout."""
        M = x.shape[0]
        xf = x.float()
        if self.mode == "int4":
            xf = xf @ self.R
        if self.mode == "bf16":
            return xf.to(torch.bfloat16).contiguous(), None
        bg = xf.view(M, self.kv, self.G, self.GS)
        amax = bg.abs().amax(-1, keepdim=True)
        qmax = 127.0 if self.mode == "int8" else 7.0
        s = (amax / qmax).clamp_min(1e-12)
        c = torch.round(bg / s).clamp(-qmax - (0 if self.mode == "int8" else 1), qmax).view(M, self.kv, self.D)
        sc = s.squeeze(-1).to(torch.float16).contiguous()
        if self.mode == "int8":
            return c.to(torch.int8).contiguous(), sc
        cu = (c + 8).to(torch.uint8)
        h = self.D // 2
        return (cu[..., :h] | (cu[..., h:] << 4)).contiguous(), sc

    def write_step_gpu(self, j: int, pos_idx: torch.Tensor, k_pre: torch.Tensor, k_rope: torch.Tensor, v: torch.Tensor):
        """CUDA-graph-safe 1-token-per-stream write + pre-RoPE TriAttention scoring at slot `CUR_LEN[b]`."""
        k_scores = self.score_keys_pre_rope(j, k_pre).contiguous()
        kc, ksc = self._quant_vectors(k_rope)
        vc, vsc = self._quant_vectors(v)
        ks_arg = ksc if ksc is not None else kc
        vs_arg = vsc if vsc is not None else vc
        _batched_tri_kv_write_kernel[(self.B * self.kv,)](
            kc,
            vc,
            ks_arg,
            vs_arg,
            k_scores,
            pos_idx,
            self.cur_len_gpu,
            self.gpu_k[j],
            self.gpu_v[j],
            self.gpu_ks[j],
            self.gpu_vs[j],
            self.scores[j],
            self.slot_pos[j],
            self.kv,
            self.cap,
            WIDTH=self.width,
            G=self.G,
            MODE=self.code,
            num_warps=4,
        )

    def attend(self, j: int, q: torch.Tensor, scale: float) -> torch.Tensor:
        """CUDA-graph-safe Split-K attention for `q (B, nh, D)` over retained TriKV slots `0 .. CUR_LEN[b]`."""
        q_basis = ((q.float() @ self.R).to(torch.bfloat16) if self.mode == "int4" else q.to(torch.bfloat16)).view(
            self.B * self.kv, self.g, self.D
        ).contiguous()
        K = self.gpu_k[j].view(self.B * self.kv, self.cap, self.width)
        V = self.gpu_v[j].view(self.B * self.kv, self.cap, self.width)
        KS = K if self.mode == "bf16" else self.gpu_ks[j].view(self.B * self.kv, self.cap, self.G)
        VS = V if self.mode == "bf16" else self.gpu_vs[j].view(self.B * self.kv, self.cap, self.G)

        _attn_tri_batched_split[(self.B * self.kv, self.ns, 1)](
            q_basis,
            K,
            V,
            KS,
            VS,
            self.cur_len_gpu,
            self._O,
            self._MX,
            self._LS,
            self.kv,
            scale * LOG2E,
            q_basis.stride(0),
            q_basis.stride(1),
            K.stride(0),
            K.stride(1),
            KS.stride(0),
            KS.stride(1),
            self._O.stride(0),
            self._O.stride(1),
            self._O.stride(2),
            self._MX.stride(0),
            self._MX.stride(1),
            HALF=self.D // 2,
            ROWS=self.rows_pad,
            G=self.g,
            BLOCK_N=self.BLOCK_N,
            MODE=self.code,
            GS=self.GS,
            SP_TOKS=self.SP_TOKS,
            num_warps=4,
            num_stages=2,
        )
        _attn_merge[(self.B * self.kv, self.rows_pad)](
            self._O,
            self._MX,
            self._LS,
            self._OUT,
            self.ns,
            self._O.stride(0),
            self._O.stride(1),
            self._O.stride(2),
            self._MX.stride(0),
            self._MX.stride(1),
            self._OUT.stride(0),
            self._OUT.stride(1),
            D=self.D,
            BS=self.bs,
            CH=8,
            num_warps=4,
        )
        out = self._OUT[:, : self.g, :]
        if self.mode == "int4":
            out = (out.float() @ self.R.T).to(torch.bfloat16)
        return out.reshape(self.B, self.kv * self.g, self.D)

    def _compact_range(self, b_indices: list[int], cur_len: int):
        """Compact one uniform-length group of batch slots `b_indices` from `cur_len -> self.budget`."""
        k_keep = min(self.budget, cur_len)
        if cur_len <= k_keep:
            return
        bs_t = torch.tensor(b_indices, device=self.dev, dtype=torch.long)
        sc = self.scores[:, bs_t, :, :cur_len].clone()
        s_keep = min(self.sink_tokens, cur_len)
        r_keep = min(self.recent_tokens, max(0, cur_len - s_keep))
        if s_keep > 0:
            sc[:, :, :, :s_keep] = float("inf")
        if r_keep > 0:
            sc[:, :, :, cur_len - r_keep : cur_len] = float("inf")

        _, top_idx = torch.topk(sc, k=k_keep, dim=-1, sorted=False)  # (n, nb, nkv, k_keep)
        keep_idx, _ = torch.sort(top_idx, dim=-1)  # preserve chronological slot ordering

        k_idx_w = keep_idx.unsqueeze(-1).expand(-1, -1, -1, -1, self.width)
        new_k = self.gpu_k[:, bs_t, :, :cur_len].gather(3, k_idx_w)
        new_v = self.gpu_v[:, bs_t, :, :cur_len].gather(3, k_idx_w)
        self.gpu_k[:, bs_t, :, :k_keep] = new_k
        self.gpu_v[:, bs_t, :, :k_keep] = new_v

        if self.mode != "bf16":
            k_idx_g = keep_idx.unsqueeze(-1).expand(-1, -1, -1, -1, self.G)
            self.gpu_ks[:, bs_t, :, :k_keep] = self.gpu_ks[:, bs_t, :, :cur_len].gather(3, k_idx_g)
            self.gpu_vs[:, bs_t, :, :k_keep] = self.gpu_vs[:, bs_t, :, :cur_len].gather(3, k_idx_g)

        self.scores[:, bs_t, :, :k_keep] = self.scores[:, bs_t, :, :cur_len].gather(3, keep_idx)
        self.scores[:, bs_t, :, k_keep:cur_len] = -1e30
        self.slot_pos[:, bs_t, :, :k_keep] = self.slot_pos[:, bs_t, :, :cur_len].gather(3, keep_idx)
        self.slot_pos[:, bs_t, :, k_keep:cur_len] = -1

        self.cur_len_gpu[bs_t] = k_keep
        for bi in b_indices:
            self.cur_len_host[bi] = k_keep
        self.evicted_tokens += len(b_indices) * (cur_len - k_keep)
        self.compactions += 1

    def compact_if_needed(self) -> bool:
        """Evict low-scoring middle keys in-place when any stream reaches `self.cap`."""
        need = (self.cur_len_host >= self.cap).nonzero(as_tuple=False).flatten().tolist()
        if not need:
            return False
        by_len: dict[int, list[int]] = {}
        for bi in need:
            L = int(self.cur_len_host[bi])
            by_len.setdefault(L, []).append(bi)
        for L, grp in by_len.items():
            self._compact_range(grp, L)
        return True

    def write_prefill_chunk(self, j: int, b: int, pos_idx: torch.Tensor, k_pre: torch.Tensor, k_rope: torch.Tensor, v: torch.Tensor, start_slot: int) -> int:
        """Append `(tk, n_kv, D)` prefill chunk for stream `b` starting at `start_slot` (must fit `< self.cap`)."""
        tk = k_rope.shape[0]
        if tk == 0:
            return start_slot
        end_slot = start_slot + tk
        if end_slot > self.cap:
            raise ValueError(f"write_prefill_chunk overflow: {end_slot} > cap={self.cap}")
        sc = self.score_keys_pre_rope(j, k_pre)  # (tk, n_kv)
        kc, ksc = self._quant_vectors(k_rope)
        vc, vsc = self._quant_vectors(v)
        self.gpu_k[j, b, :, start_slot:end_slot].copy_(kc.transpose(0, 1))
        self.gpu_v[j, b, :, start_slot:end_slot].copy_(vc.transpose(0, 1))
        if self.mode != "bf16":
            self.gpu_ks[j, b, :, start_slot:end_slot].copy_(ksc.transpose(0, 1))
            self.gpu_vs[j, b, :, start_slot:end_slot].copy_(vsc.transpose(0, 1))
        self.scores[j, b, :, start_slot:end_slot].copy_(sc.transpose(0, 1))
        self.slot_pos[j, b, :, start_slot:end_slot].copy_(pos_idx[None, :].to(torch.int32))
        return end_slot

    def populate_compressed_256k(self, logical_pos: int = 262080):
        """Populate all `B` streams to full `budget` retained tokens representing compressed 256K state."""
        gen = torch.Generator().manual_seed(2604)
        fill = self.budget
        if self.mode == "bf16":
            tk = (torch.randn((2, fill, self.width), generator=gen) * 0.25).to(torch.bfloat16).to(self.dev)
            tv = (torch.randn((2, fill, self.width), generator=gen) * 0.25).to(torch.bfloat16).to(self.dev)
            ts = None
        elif self.mode == "int8":
            tk = torch.randint(-64, 64, (2, fill, self.width), generator=gen, dtype=torch.int8).to(self.dev)
            tv = torch.randint(-64, 64, (2, fill, self.width), generator=gen, dtype=torch.int8).to(self.dev)
            ts = torch.full((2, fill, self.G), 0.015, device=self.dev, dtype=torch.float16)
        else:
            tk = torch.randint(0, 256, (2, fill, self.width), generator=gen, dtype=torch.uint8).to(self.dev)
            tv = torch.randint(0, 256, (2, fill, self.width), generator=gen, dtype=torch.uint8).to(self.dev)
            ts = torch.full((2, fill, self.G), 0.08, device=self.dev, dtype=torch.float16)

        for j in range(self.n):
            for b in range(self.B):
                idx = (j + b) % 2
                self.gpu_k[j, b, :, :fill].copy_(tk[idx].unsqueeze(0).expand(self.kv, -1, -1))
                self.gpu_v[j, b, :, :fill].copy_(tv[idx].unsqueeze(0).expand(self.kv, -1, -1))
                if ts is not None:
                    self.gpu_ks[j, b, :, :fill].copy_(ts[0].unsqueeze(0).expand(self.kv, -1, -1))
                    self.gpu_vs[j, b, :, :fill].copy_(ts[1].unsqueeze(0).expand(self.kv, -1, -1))

        self.scores[:, :, :, :fill].uniform_(0.1, 2.0)
        pos_lin = torch.linspace(0, max(fill - 1, logical_pos - 1), steps=fill, device=self.dev).to(torch.int32)
        self.slot_pos[:, :, :, :fill] = pos_lin[None, None, None, :]
        self.cur_len_gpu.fill_(fill)
        self.cur_len_host.fill_(fill)


# --------------------------------------------------------------------------------------------------
# 3. Batched Qwen4-35B-A3B Decode Engine with TriKVPool
# --------------------------------------------------------------------------------------------------

class Qwen4BatchedTriEngine:
    """Wraps a shared `Qwen4MoeDecoder` for batched GPU-resident decode with TriAttention KV eviction."""

    def __init__(
        self,
        dec: Qwen4MoeDecoder,
        batch_size: int,
        budget: int = 2048,
        max_rope_len: int = 262272,
        kv_mode: str = "int4",
        compress_stride: int = 256,
        sink_tokens: int = 64,
        recent_tokens: int = 512,
        calib: TriCalibrationStats | None = None,
    ):
        self.dec = dec
        self.B = batch_size
        self.budget = budget
        self.max_rope_len = max_rope_len
        self.kv_mode = kv_mode
        self.dev = dec.dev
        self.dtype = dec.dtype

        if max_rope_len > dec.cos.shape[0]:
            inv = 1.0 / (dec.theta ** (torch.arange(0, dec.rot, 2, dtype=torch.float32, device=self.dev) / dec.rot))
            ang = torch.arange(max_rope_len, device=self.dev, dtype=torch.float32)[:, None] * inv[None]
            emb = torch.cat([ang, ang], -1)
            self.cos = emb.cos().to(self.dtype)
            self.sin = emb.sin().to(self.dtype)
        else:
            self.cos = dec.cos
            self.sin = dec.sin

        self.kv_pool = BatchedTriKVPool(
            n_layers=dec.n_attn,
            batch_size=batch_size,
            n_kv=dec.nkv,
            n_q_per_kv=dec.nh // dec.nkv,
            budget=budget,
            head_dim=dec.hd,
            rot=dec.rot,
            theta=dec.theta,
            mode=kv_mode,
            device=self.dev,
            compress_stride=compress_stride,
            sink_tokens=sink_tokens,
            recent_tokens=recent_tokens,
            calib=calib,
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

        self._graph: torch.cuda.CUDAGraph | None = None

    def reset_states(self):
        self.conv_state.zero_()
        self.rec_state.zero_()
        self.ple_conv_state.zero_()
        self.ple_token_hist.fill_(self.dec.ple_eos_id)
        self.kv_pool.reset()
        self._graph = None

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
        rot_r = torch.cat(
            [
                r[..., :h] * cos[..., :h] - r[..., h:] * sin[..., :h],
                r[..., h:] * cos[..., h:] + r[..., :h] * sin[..., h:],
            ],
            dim=-1,
        )
        return torch.cat([rot_r, p], dim=-1)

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

        cw = p["conv1d"].float()
        full = torch.cat([self.ple_conv_state, gated_n.unsqueeze(-1)], dim=-1)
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

    def _run_qsa_b(self, i: int, x: torch.Tensor, pos_idx: torch.Tensor) -> torch.Tensor:
        dec = self.dec
        L, j = dec.layers[i], dec.slot[i]
        qkvi = _qlinear(x, L["qkvi"])
        q_tot = 2 * dec.nh * dec.hd
        kv_tot = dec.nkv * dec.hd
        qg_raw, k_raw, v_raw, _ = qkvi.split([q_tot, kv_tot, kv_tot, (dec.idx_nh + dec.idx_nkv) * dec.idx_hd], dim=-1)

        qg = qg_raw.view(self.B, dec.nh, 2 * dec.hd)
        q, gate = qg.chunk(2, dim=-1)
        gate = gate.reshape(self.B, -1)
        q = self._rope_b(_zc_norm(q, L["qn"], dec.eps), pos_idx)
        k_pre = _zc_norm(k_raw.view(self.B, dec.nkv, dec.hd), L["kn"], dec.eps)
        k_rope = self._rope_b(k_pre, pos_idx)
        v = v_raw.view(self.B, dec.nkv, dec.hd)

        self.kv_pool.write_step_gpu(j, pos_idx, k_pre, k_rope, v)
        out = self.kv_pool.attend(j, q, dec.hd ** -0.5)
        out = out.reshape(self.B, -1).float() * torch.sigmoid(gate.float())
        return _qlinear(out.to(self.dtype), L["o"])

    def _forward_gpu(self) -> torch.Tensor:
        dec = self.dec
        hyper = self._emb_gpu.unsqueeze(1).expand(-1, dec.hc, -1).reshape(self.B, dec.hc_dim).contiguous()
        ple_emb = (self._ple_gpu.float() * dec.ple_weight_scale).to(self.dtype).view(self.B, dec.d) if dec.ple_layers else None

        for i, L in enumerate(dec.layers):
            if i in dec.ple_layers:
                hyper = self._run_ple_b(L, hyper, ple_emb)
            mixed, inj = _hc_mix(hyper, L["attn_hc"]["norm"], L["attn_hc"]["down_inj"], L["attn_hc"]["up"], dec.hc, dec.d, dec.hc_lr, dec.eps)
            if L["type"] == "delta":
                attn_out = self._run_delta_b(i, mixed)
            else:
                attn_out = self._run_qsa_b(i, mixed, self._pos_gpu)
            hyper = _hc_combine(hyper, attn_out, inj, dec.hc, dec.d)

            mixed, inj = _hc_mix(hyper, L["mlp_hc"]["norm"], L["mlp_hc"]["down_inj"], L["mlp_hc"]["up"], dec.hc, dec.d, dec.hc_lr, dec.eps)
            mlp_out = dec._run_moe(L, mixed)
            hyper = _hc_combine(hyper, mlp_out, inj, dec.hc, dec.d)

        self.kv_pool.cur_len_gpu.add_(1)
        final_in = _hc_mix_only(hyper, dec.hc_mixer["norm"], dec.hc_mixer["down"], dec.hc_mixer["up"], dec.hc, dec.d, dec.eps)
        lg = _qlinear(final_in, dec.lm_head)
        if dec._eos_idx is not None:
            lg = lg.clone()
            lg[..., dec._eos_idx] = float("-inf")
        self._out_tok_gpu.copy_(lg.argmax(-1))
        return self._out_tok_gpu

    def _capture_graph(self) -> torch.cuda.CUDAGraph:
        s_conv = self.conv_state.cpu()
        s_rec = self.rec_state.cpu()
        s_ple = self.ple_conv_state.cpu()
        s_len = self.kv_pool.cur_len_gpu.clone()

        def _restore():
            self.conv_state.copy_(s_conv.to(self.dev))
            self.rec_state.copy_(s_rec.to(self.dev))
            self.ple_conv_state.copy_(s_ple.to(self.dev))
            self.kv_pool.cur_len_gpu.copy_(s_len)

        _ = self._forward_gpu()
        torch.cuda.synchronize()
        _restore()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _ = self._forward_gpu()
        torch.cuda.synchronize()
        _restore()
        return g

    def step(self, tok_ids_cpu: torch.Tensor, pos_idx_cpu: torch.Tensor, use_cuda_graph: bool = True) -> torch.Tensor:
        """Advance all `B` streams by 1 token, running TriAttention eviction outside graph every `compress_stride` tokens."""
        self.kv_pool.compact_if_needed()
        self._stage_inputs(tok_ids_cpu, pos_idx_cpu)
        if use_cuda_graph and self.dev.type == "cuda":
            if self._graph is None:
                self._graph = self._capture_graph()
            self._graph.replay()
        else:
            _ = self._forward_gpu()
        self.kv_pool.cur_len_host.add_(1)
        return self._out_tok_gpu.cpu()

    def prefill_stream(self, b: int, prompt_ids: torch.Tensor, chunk: int = 256, return_logits: bool = False):
        """Prefill `prompt_ids` into batch slot `b` with streaming TriAttention compaction above `budget`."""
        dec = self.dec
        T = prompt_ids.shape[0]
        self.conv_state[:, b].zero_()
        self.rec_state[:, b].zero_()
        self.ple_conv_state[b].zero_()
        self.ple_token_hist[b].fill_(dec.ple_eos_id)
        self.kv_pool.scores[:, b].fill_(-1e30)
        self.kv_pool.slot_pos[:, b].fill_(-1)
        self.kv_pool.cur_len_gpu[b] = 0
        self.kv_pool.cur_len_host[b] = 0

        eff_chunk = min(chunk, self.kv_pool.compress_stride)
        cur_slot = 0
        last_logit = None
        for s0 in range(0, T, eff_chunk):
            s1 = min(T, s0 + eff_chunk)
            pos = torch.arange(s0, s1, device=self.dev)
            tk = s1 - s0
            if cur_slot + tk > self.kv_pool.cap:
                self.kv_pool._compact_range([b], cur_slot)
                cur_slot = int(self.kv_pool.cur_len_host[b])

            ids_c = prompt_ids[s0:s1]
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

            next_slot = cur_slot + tk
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
                j = dec.slot[i]
                if L["type"] == "delta":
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
                    qkvi = _qlinear(mixed, L["qkvi"])
                    q_tot = 2 * dec.nh * dec.hd
                    kv_tot = dec.nkv * dec.hd
                    qg_raw, k_raw, v_raw, _ = qkvi.split([q_tot, kv_tot, kv_tot, (dec.idx_nh + dec.idx_nkv) * dec.idx_hd], dim=-1)
                    q_r, gate = qg_raw.view(tk, dec.nh, 2 * dec.hd).chunk(2, dim=-1)
                    gate = gate.reshape(tk, -1)
                    cos_p, sin_p = self.cos[pos][:, None], self.sin[pos][:, None]
                    h_r = dec.rot // 2
                    def _rp(t):
                        r, p2 = t[..., : dec.rot], t[..., dec.rot :]
                        return torch.cat(
                            [
                                torch.cat(
                                    [
                                        r[..., :h_r] * cos_p[..., :h_r] - r[..., h_r:] * sin_p[..., :h_r],
                                        r[..., h_r:] * cos_p[..., h_r:] + r[..., :h_r] * sin_p[..., h_r:],
                                    ],
                                    dim=-1,
                                ),
                                p2,
                            ],
                            dim=-1,
                        )
                    q = _rp(_zc_norm(q_r, L["qn"], dec.eps))
                    k_pre = _zc_norm(k_raw.view(tk, dec.nkv, dec.hd), L["kn"], dec.eps)
                    k_rope = _rp(k_pre)
                    v = v_raw.view(tk, dec.nkv, dec.hd)
                    next_slot = self.kv_pool.write_prefill_chunk(j, b, pos, k_pre, k_rope, v, cur_slot)

                    # Reconstruct physical retained KV [0..next_slot) for exact chunked SDPA
                    if self.kv_mode == "bf16":
                        kd = self.kv_pool.gpu_k[j, b, :, :next_slot]
                        vd = self.kv_pool.gpu_v[j, b, :, :next_slot]
                    else:
                        def _deq(c, s):
                            xf = c.float() if self.kv_mode == "int8" else torch.cat([(c & 15).float() - 8, (c >> 4).float() - 8], -1)
                            xf = (xf.view(dec.nkv, next_slot, self.kv_pool.G, self.kv_pool.GS) * s.float()[..., None]).view(dec.nkv, next_slot, dec.hd)
                            if self.kv_mode == "int4":
                                xf = xf @ self.kv_pool.R.T
                            return xf.to(self.dtype)
                        kd = _deq(self.kv_pool.gpu_k[j, b, :, :next_slot], self.kv_pool.gpu_ks[j, b, :, :next_slot])
                        vd = _deq(self.kv_pool.gpu_v[j, b, :, :next_slot], self.kv_pool.gpu_vs[j, b, :, :next_slot])
                    k_pos = self.kv_pool.slot_pos[j, b, :, :next_slot].to(torch.long)
                    m_kv = k_pos[:, None, :] <= pos[None, :, None]
                    m_pref = torch.where(m_kv.repeat_interleave(self.kv_pool.g, dim=0), 0.0, float("-inf")).to(self.dtype)[None]
                    out_q = F.scaled_dot_product_attention(q.transpose(0, 1)[None], kd[None], vd[None], attn_mask=m_pref, enable_gqa=True, scale=dec.hd ** -0.5)[0]
                    attn_out = _qlinear((out_q.transpose(0, 1).reshape(tk, -1).float() * torch.sigmoid(gate.float())).to(self.dtype), L["o"])

                hyper = _hc_combine(hyper, attn_out, inj, dec.hc, dec.d)
                mixed, inj = _hc_mix(hyper, L["mlp_hc"]["norm"], L["mlp_hc"]["down_inj"], L["mlp_hc"]["up"], dec.hc, dec.d, dec.hc_lr, dec.eps)
                mlp_out = dec._run_moe(L, mixed)
                hyper = _hc_combine(hyper, mlp_out, inj, dec.hc, dec.d)

            cur_slot = next_slot
            self.kv_pool.cur_len_gpu[b] = cur_slot
            self.kv_pool.cur_len_host[b] = cur_slot

            if s1 == T:
                final_in = _hc_mix_only(hyper[-1:], dec.hc_mixer["norm"], dec.hc_mixer["down"], dec.hc_mixer["up"], dec.hc, dec.d, dec.eps)
                last_logit = _qlinear(final_in, dec.lm_head)

        if cur_slot > self.kv_pool.budget:
            self.kv_pool._compact_range([b], cur_slot)
        tok = int(dec.greedy(last_logit).item())
        return (tok, last_logit[-1:].float()) if return_logits else tok

    def benchmark_decode(self, logical_pos: int = 262080, n_steps: int = 48, warmup: int = 8, use_cuda_graph: bool = True) -> dict:
        """Warm up and time steady-state GPU-resident decode at full `budget` retained KV slots."""
        pos_cpu = torch.full((self.B,), logical_pos, dtype=torch.long)
        toks_cpu = torch.randint(100, 5000, (self.B,), dtype=torch.long)

        for w in range(warmup):
            cur_pos = pos_cpu + w
            if int(cur_pos.max()) >= self.max_rope_len - n_steps - 2:
                break
            toks_cpu = self.step(toks_cpu, cur_pos, use_cuda_graph=use_cuda_graph)

        # Ensure full budget won't compact mid-steady-window unless testing compaction separately
        base_pos = pos_cpu + warmup
        self.kv_pool.compactions = 0
        self.kv_pool.evicted_tokens = 0
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for s in range(n_steps):
            toks_cpu = self.step(toks_cpu, base_pos + s, use_cuda_graph=use_cuda_graph)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        return {
            "batch_size": self.B,
            "budget": self.budget,
            "cap": self.kv_pool.cap,
            "logical_pos": logical_pos,
            "n_steps": n_steps,
            "use_cuda_graph": use_cuda_graph,
            "elapsed_s": round(dt, 4),
            "step_ms": round(1000.0 * dt / n_steps, 3),
            "agg_tps": round((n_steps * self.B) / dt, 2),
            "per_stream_tps": round(n_steps / dt, 2),
            "compactions_during_run": self.kv_pool.compactions,
            "evicted_tokens_during_run": self.kv_pool.evicted_tokens,
        }
