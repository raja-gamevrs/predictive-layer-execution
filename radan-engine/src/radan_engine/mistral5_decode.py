"""Native Blackwell sm_120 decoder for Mistral 5 Nano 95B (`mistralai/NemoChonk-Nano-95B-A7B-Preview`).

Exact architecture (verified against Basalt v0.10.0 `streams.cu`, `ops.cu`, `sdsa.cu`, `session_forward.cpp`,
`session_mtp.cpp`, and `params.json`):
  - 95.2B total / ~6.7B active params, 1M context, built-in MTP-3 block.
  - 3-stream wide residual (`streams` shape `[3, T, D]`):
      * write:  `wr[s] = 2 * sigmoid(write_logit[s])`
      * retain: `ret[s] = 1 - max_forget * sigmoid(-retain_logit[s])`
      * update: `streams[s] = streams[s] * ret[s] + u * wr[s]`
      * read:   `RMSNorm(sum_s sigmoid(read_logit[s]) * streams[s], norm_weight, eps)`
  - 72 sublayers (`hybrid_layer_pattern`):
      * `M`: Gated DeltaProduct (GDP) linear attention — 24 heads, qk_dim=128, v_dim=64,
             3 Householder steps/token, 4-tap causal conv + SiLU, softplus decay, Mamba2 output gate + group norm.
      * `*`: Sparse MQA Attention (SDSA) — 16 Q / 1 KV head of 256, NoPE, with 4-head×128 ReLU indexer
             selecting top-2048 causal keys (`6.4 KB/token` KV!).
      * `-`: Dense MLP — MXFP8 `w1` -> `relu(16 * tanh(x / 16)) ** 2` -> MXFP8 `w2` (no gate!).
      * `E`: Shortcut Latent MoE (reads alongside preceding mixer) — 512 routed MXFP4 experts (top-10,
             normalized sigmoid + score-space bias, `routed_scale=3.16`), 768-dim latent, plus shared MXFP8 expert.
  - Tiered VRAM + pinned System RAM expert cache (`TieredExpertStore`) so all 512 experts fit cleanly
    on a single 32 GB RTX 5090 + 64 GB System RAM with zero exactness loss!
"""

from __future__ import annotations

import json
import math
import struct
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from radan_engine.kernels import rms_norm_f32
from radan_engine.mx_kernels import (
    capped_relu2,
    dequant_mxfp4_ref,
    pack_bf16_to_mxfp8,
    w4_mxfp4,
    w8_mxfp8,
)
from radan_engine.vram import LoadCancelledError, VRAMGuard, release_gpu_objects


def _sigmoid_f32(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x.float())


def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    if x.is_cuda and x.dtype == torch.bfloat16:
        return rms_norm_f32(x, w, eps)
    xf = x.float()
    inv = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * w.float()).to(x.dtype)


def _layer_norm(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = ((xf - mean) ** 2).mean(dim=-1, keepdim=True)
    y = (xf - mean) * torch.rsqrt(var + eps) * w.float() + b.float()
    return y.to(x.dtype)


def _wide_step(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retain_logit: torch.Tensor | None,
    max_forget: float,
    reads: list[tuple[torch.Tensor, torch.Tensor]],
    eps: float,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Exact 3-stream wide residual write + normed reads (matches Basalt `streams.cu`)."""
    st = streams.float()
    if update is not None and write_logit is not None and retain_logit is not None:
        wr = 2.0 * torch.sigmoid(write_logit.float())[:, None, None]
        ret = (1.0 - max_forget * torch.sigmoid(-retain_logit.float()))[:, None, None]
        st = st * ret + update.float()[None, :, :] * wr
    outs: list[torch.Tensor] = []
    for r_logit, norm_w in reads:
        rf = torch.sigmoid(r_logit.float())[:, None, None]
        mix = (st * rf).sum(dim=0)
        inv = torch.rsqrt((mix * mix).mean(dim=-1, keepdim=True) + eps)
        outs.append((mix * inv * norm_w.float()).to(torch.bfloat16))
    return st, outs


_ST_DTYPES = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
}


class _RawSafetensorsReader:
    """Zero-mmap direct-file safetensors reader (avoids faulting 60 GB into Windows working set)."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._fp = open(self.path, "rb")
        hdr_len = struct.unpack("<Q", self._fp.read(8))[0]
        hdr_json = self._fp.read(hdr_len)
        self._header: dict = json.loads(hdr_json)
        self._data_start = 8 + hdr_len

    def keys(self):
        return [k for k in self._header.keys() if k != "__metadata__"]

    def read_into(self, key: str, dst: torch.Tensor) -> None:
        meta = self._header[key]
        start, end = meta["data_offsets"]
        nbytes = end - start
        self._fp.seek(self._data_start + start)
        mv = memoryview(dst.view(torch.uint8).reshape(-1).numpy())
        got = 0
        while got < nbytes:
            r = self._fp.readinto(mv[got:nbytes])
            if not r:
                raise EOFError(f"Short read for {key} in {self.path}: {got}/{nbytes}")
            got += r

    def get_tensor(self, key: str) -> torch.Tensor:
        meta = self._header[key]
        dtype = _ST_DTYPES[meta["dtype"]]
        shape = tuple(meta["shape"])
        t = torch.empty(shape, dtype=dtype, device="cpu")
        if t.numel() > 0:
            self.read_into(key, t)
        return t

    def close(self) -> None:
        try:
            self._fp.close()
        except Exception:
            pass


class TieredExpertStore:
    """Tiered RTX 5090 VRAM + System RAM cache for Mistral 5 MXFP4 routed experts.

    Each expert holds:
      - `w1_u8`: (ff_exp, latent//2) uint8, `w1_s`: (ff_exp, latent//32) uint8
      - `w2_u8`: (latent, ff_exp//2) uint8, `w2_s`: (latent, ff_exp//32) uint8

    All experts reside in CPU host RAM (pinned when CUDA is available). A fixed pool of
    `slots_per_layer` experts per layer stays resident on GPU VRAM; cache misses are
    served cleanly from the host tier via staging buffers (exact output parity guaranteed!)
    and promoted into LRU slots between windows.
    """

    def __init__(
        self,
        n_moe_layers: int,
        n_experts: int,
        ff_exp: int,
        latent: int,
        slots_per_layer: int | None = None,
        device: str | torch.device = "cuda",
    ):
        self.n_layers = int(n_moe_layers)
        self.n_experts = int(n_experts)
        self.ff_exp = int(ff_exp)
        self.latent = int(latent)
        self.dev = torch.device(device)
        self.is_cuda = self.dev.type == "cuda"
        self.slots_per_layer = min(self.n_experts, self.n_experts if slots_per_layer is None else max(0, int(slots_per_layer)))
        self.all_on_gpu = (not self.is_cuda) or (self.slots_per_layer >= self.n_experts)

        # Host storage: lists of per-layer tensors [n_experts, ...]
        self.host_w1: list[torch.Tensor] = []
        self.host_w1_s: list[torch.Tensor] = []
        self.host_w2: list[torch.Tensor] = []
        self.host_w2_s: list[torch.Tensor] = []

        # GPU resident cache buffers (allocated lazily once populated or via allocate_gpu_cache)
        self.gpu_w1: list[torch.Tensor] = []
        self.gpu_w1_s: list[torch.Tensor] = []
        self.gpu_w2: list[torch.Tensor] = []
        self.gpu_w2_s: list[torch.Tensor] = []

        # Optional zero-copy mmap backing (used for real 95B checkpoints to avoid 48 GB RAM copy spikes!)
        self._mmap_handles: dict[str, object] = {}
        self._mmap_wmap: dict[str, str] = {}
        self._mmap_prefixes: list[str] = [""] * self.n_layers

        # Per-layer LRU map: expert_id -> gpu_slot (ordered least -> most recently used)
        self._lru: list[OrderedDict[int, int]] = [OrderedDict() for _ in range(self.n_layers)]
        self._slot_to_exp: list[list[int]] = [[-1] * self.slots_per_layer for _ in range(self.n_layers)]
        # Optional pinned-RAM UVA tier + GPU 64-bit pointer tables for zero-sync sm_120a fused MoE
        self._pinned_blobs: list[torch.Tensor] = []
        self._pinned_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._in_vram: list[dict[int, int]] = [{} for _ in range(self.n_layers)]
        self._in_pinned: list[dict[int, int]] = [{} for _ in range(self.n_layers)]
        self.w1_ptrs: list[torch.Tensor | None] = [None] * self.n_layers
        self.w1s_ptrs: list[torch.Tensor | None] = [None] * self.n_layers
        self.w2_ptrs: list[torch.Tensor | None] = [None] * self.n_layers
        self.w2s_ptrs: list[torch.Tensor | None] = [None] * self.n_layers
        self.layer_uva_ready: list[bool] = [False] * self.n_layers
        self.uva_pinned_count = 0
        self.uva_pinned_bytes = 0
        self.uva_fallback_count = 0
        self.hits = 0
        self.misses = 0

    @classmethod
    def bytes_per_expert(cls, ff_exp: int, latent: int) -> int:
        # w1 + w2 packed E2M1 nibbles + UE8M0 block-32 scales
        return 2 * (ff_exp * (latent // 2) + ff_exp * (latent // 32))

    def set_layer_experts(
        self,
        layer_idx: int,
        w1_u8: torch.Tensor,
        w1_s: torch.Tensor,
        w2_u8: torch.Tensor,
        w2_s: torch.Tensor,
        pin_host: bool = False,
    ):
        """Register all `n_experts` packed MXFP4 blobs for `layer_idx`."""
        def _prep(t: torch.Tensor) -> torch.Tensor:
            tc = t.detach().contiguous().cpu()
            if pin_host and torch.cuda.is_available():
                try:
                    tc = tc.pin_memory()
                except Exception:
                    pass
            return tc

        if self.all_on_gpu and not self.is_cuda:
            # Pure CPU mode (synthetic tests)
            self._ensure_len(layer_idx)
            self.host_w1[layer_idx] = w1_u8.detach().contiguous()
            self.host_w1_s[layer_idx] = w1_s.detach().contiguous()
            self.host_w2[layer_idx] = w2_u8.detach().contiguous()
            self.host_w2_s[layer_idx] = w2_s.detach().contiguous()
            return

        self._ensure_len(layer_idx)
        hw1, hw1s = _prep(w1_u8), _prep(w1_s)
        hw2, hw2s = _prep(w2_u8), _prep(w2_s)
        self.host_w1[layer_idx] = hw1
        self.host_w1_s[layer_idx] = hw1s
        self.host_w2[layer_idx] = hw2
        self.host_w2_s[layer_idx] = hw2s

        if self.slots_per_layer > 0 and self.is_cuda:
            S = self.slots_per_layer
            gw1 = hw1[:S].to(self.dev, non_blocking=False)
            gw1s = hw1s[:S].to(self.dev, non_blocking=False)
            gw2 = hw2[:S].to(self.dev, non_blocking=False)
            gw2s = hw2s[:S].to(self.dev, non_blocking=False)
            self.gpu_w1[layer_idx] = gw1
            self.gpu_w1_s[layer_idx] = gw1s
            self.gpu_w2[layer_idx] = gw2
            self.gpu_w2_s[layer_idx] = gw2s
            self._lru[layer_idx].clear()
            for slot in range(S):
                self._lru[layer_idx][slot] = slot
                self._slot_to_exp[layer_idx][slot] = slot
            self._build_ptr_tables_from_host(layer_idx)

    def _ensure_len(self, layer_idx: int):
        while len(self.host_w1) <= layer_idx:
            self.host_w1.append(torch.empty(0))
            self.host_w1_s.append(torch.empty(0))
            self.host_w2.append(torch.empty(0))
            self.host_w2_s.append(torch.empty(0))
            self.gpu_w1.append(torch.empty(0))
            self.gpu_w1_s.append(torch.empty(0))
            self.gpu_w2.append(torch.empty(0))
            self.gpu_w2_s.append(torch.empty(0))

    def _build_ptr_tables_from_host(self, layer_idx: int) -> None:
        if not self.is_cuda:
            return
        from radan_engine.cuda_jit import get_uva_device_ptr, has_sm120_jit
        if not has_sm120_jit():
            return
        S = self.slots_per_layer
        N = self.n_experts
        hw1, hw1s, hw2, hw2s = (
            self.host_w1[layer_idx], self.host_w1_s[layer_idx],
            self.host_w2[layer_idx], self.host_w2_s[layer_idx],
        )
        # Need pinned host memory for non-VRAM experts to be GPU-accessible via UVA
        if S < N and not hw1.is_pinned():
            return
        p1, p1s, p2, p2s = [], [], [], []
        b1 = hw1.data_ptr() if S < N else 0
        d1 = get_uva_device_ptr(hw1) if S < N else 0
        d1s = get_uva_device_ptr(hw1s) if S < N else 0
        d2 = get_uva_device_ptr(hw2) if S < N else 0
        d2s = get_uva_device_ptr(hw2s) if S < N else 0
        s1_e = hw1[0].numel() * hw1.element_size()
        s1s_e = hw1s[0].numel() * hw1s.element_size()
        s2_e = hw2[0].numel() * hw2.element_size()
        s2s_e = hw2s[0].numel() * hw2s.element_size()
        for e in range(N):
            if e < S:
                p1.append(self.gpu_w1[layer_idx][e].data_ptr())
                p1s.append(self.gpu_w1_s[layer_idx][e].data_ptr())
                p2.append(self.gpu_w2[layer_idx][e].data_ptr())
                p2s.append(self.gpu_w2_s[layer_idx][e].data_ptr())
            else:
                p1.append(d1 + e * s1_e)
                p1s.append(d1s + e * s1s_e)
                p2.append(d2 + e * s2_e)
                p2s.append(d2s + e * s2s_e)
        self.w1_ptrs[layer_idx] = torch.tensor(p1, device=self.dev, dtype=torch.int64)
        self.w1s_ptrs[layer_idx] = torch.tensor(p1s, device=self.dev, dtype=torch.int64)
        self.w2_ptrs[layer_idx] = torch.tensor(p2, device=self.dev, dtype=torch.int64)
        self.w2s_ptrs[layer_idx] = torch.tensor(p2s, device=self.dev, dtype=torch.int64)
        self.layer_uva_ready[layer_idx] = True

    def bind_mmap_layer(
        self,
        layer_idx: int,
        prefix: str,
        handles: dict[str, object],
        wmap: dict[str, str],
        pin_remaining: bool = True,
        min_free_ram_gb: float = 8.0,
    ):
        """Bind layer `layer_idx` to safetensors mmap, staging S experts in VRAM & rest in pinned UVA RAM."""
        self._ensure_len(layer_idx)
        self._mmap_handles = handles
        self._mmap_wmap = wmap
        self._mmap_prefixes[layer_idx] = prefix
        S = self.slots_per_layer
        N = self.n_experts

        def _fetch(e: int, key_suffix: str) -> torch.Tensor:
            k = f"{prefix}experts.{e}.{key_suffix}"
            return handles[wmap[k]].get_tensor(k)

        if S > 0 and self.is_cuda:
            gw1 = torch.stack([_fetch(e, "w1.weight") for e in range(S)], dim=0).to(self.dev, non_blocking=False)
            gw1s = torch.stack([_fetch(e, "w1.weight_scale") for e in range(S)], dim=0).to(self.dev, non_blocking=False)
            gw2 = torch.stack([_fetch(e, "w2.weight") for e in range(S)], dim=0).to(self.dev, non_blocking=False)
            gw2s = torch.stack([_fetch(e, "w2.weight_scale") for e in range(S)], dim=0).to(self.dev, non_blocking=False)
            self.gpu_w1[layer_idx] = gw1
            self.gpu_w1_s[layer_idx] = gw1s
            self.gpu_w2[layer_idx] = gw2
            self.gpu_w2_s[layer_idx] = gw2s
            self._lru[layer_idx].clear()
            for slot in range(S):
                self._lru[layer_idx][slot] = slot
                self._slot_to_exp[layer_idx][slot] = slot

        if not self.is_cuda:
            return
        from radan_engine.cuda_jit import get_uva_device_ptr, has_sm120_jit
        if not has_sm120_jit():
            return

        rem = N - S
        if rem > 0 and pin_remaining:
            import psutil
            b_rem = rem * self.bytes_per_expert(self.ff_exp, self.latent)
            avail = psutil.virtual_memory().available
            if avail - b_rem >= int(min_free_ram_gb * (1024**3)):
                try:
                    pw1 = torch.empty((rem, self.ff_exp, self.latent // 2), dtype=torch.uint8, pin_memory=True)
                    pw1s = torch.empty((rem, self.ff_exp, self.latent // 32), dtype=torch.uint8, pin_memory=True)
                    pw2 = torch.empty((rem, self.latent, self.ff_exp // 2), dtype=torch.uint8, pin_memory=True)
                    pw2s = torch.empty((rem, self.latent, self.ff_exp // 32), dtype=torch.uint8, pin_memory=True)
                    for j in range(rem):
                        e = S + j
                        pw1[j].copy_(_fetch(e, "w1.weight"))
                        pw1s[j].copy_(_fetch(e, "w1.weight_scale"))
                        pw2[j].copy_(_fetch(e, "w2.weight"))
                        pw2s[j].copy_(_fetch(e, "w2.weight_scale"))
                    self._pinned_blobs.extend([pw1, pw1s, pw2, pw2s])
                    self._pinned_by_layer[layer_idx] = (pw1, pw1s, pw2, pw2s)
                    d1 = get_uva_device_ptr(pw1)
                    d1s = get_uva_device_ptr(pw1s)
                    d2 = get_uva_device_ptr(pw2)
                    d2s = get_uva_device_ptr(pw2s)
                    s1_e = pw1[0].numel()
                    s1s_e = pw1s[0].numel()
                    s2_e = pw2[0].numel()
                    s2s_e = pw2s[0].numel()
                    p1, p1s, p2, p2s = [], [], [], []
                    for e in range(N):
                        if e < S:
                            p1.append(self.gpu_w1[layer_idx][e].data_ptr())
                            p1s.append(self.gpu_w1_s[layer_idx][e].data_ptr())
                            p2.append(self.gpu_w2[layer_idx][e].data_ptr())
                            p2s.append(self.gpu_w2_s[layer_idx][e].data_ptr())
                        else:
                            j = e - S
                            p1.append(d1 + j * s1_e)
                            p1s.append(d1s + j * s1s_e)
                            p2.append(d2 + j * s2_e)
                            p2s.append(d2s + j * s2s_e)
                    self.w1_ptrs[layer_idx] = torch.tensor(p1, device=self.dev, dtype=torch.int64)
                    self.w1s_ptrs[layer_idx] = torch.tensor(p1s, device=self.dev, dtype=torch.int64)
                    self.w2_ptrs[layer_idx] = torch.tensor(p2, device=self.dev, dtype=torch.int64)
                    self.w2s_ptrs[layer_idx] = torch.tensor(p2s, device=self.dev, dtype=torch.int64)
                    self._in_vram[layer_idx] = {e: e for e in range(S)}
                    self._in_pinned[layer_idx] = {e: (e - S) for e in range(S, N)}
                    self.layer_uva_ready[layer_idx] = True
                    self.uva_pinned_count += rem
                    self.uva_pinned_bytes += b_rem
                    return
                except Exception as exc:
                    print(f"[TieredExpertStore] Pinning layer {layer_idx} ({rem} experts) failed: {exc}")
                    self.uva_fallback_count += rem
            else:
                self.uva_fallback_count += rem
        elif rem == 0:
            p1 = [self.gpu_w1[layer_idx][e].data_ptr() for e in range(N)]
            p1s = [self.gpu_w1_s[layer_idx][e].data_ptr() for e in range(N)]
            p2 = [self.gpu_w2[layer_idx][e].data_ptr() for e in range(N)]
            p2s = [self.gpu_w2_s[layer_idx][e].data_ptr() for e in range(N)]
            self.w1_ptrs[layer_idx] = torch.tensor(p1, device=self.dev, dtype=torch.int64)
            self.w1s_ptrs[layer_idx] = torch.tensor(p1s, device=self.dev, dtype=torch.int64)
            self.w2_ptrs[layer_idx] = torch.tensor(p2, device=self.dev, dtype=torch.int64)
            self.w2s_ptrs[layer_idx] = torch.tensor(p2s, device=self.dev, dtype=torch.int64)
            self.layer_uva_ready[layer_idx] = True

    def bind_raw_layer(
        self,
        layer_idx: int,
        prefix: str,
        readers: dict[str, _RawSafetensorsReader],
        wmap: dict[str, str],
        pin_remaining: bool = True,
        min_free_ram_gb: float = 8.0,
    ):
        """Zero-mmap load: read S experts to VRAM & remaining experts directly into pinned UVA RAM."""
        self._ensure_len(layer_idx)
        self._mmap_prefixes[layer_idx] = prefix
        S = self.slots_per_layer
        N = self.n_experts

        def _read_into(e: int, suf: str, dst: torch.Tensor) -> None:
            k = f"{prefix}experts.{e}.{suf}"
            readers[wmap[k]].read_into(k, dst)

        if S > 0 and self.is_cuda:
            sw1 = torch.empty((S, self.ff_exp, self.latent // 2), dtype=torch.uint8)
            sw1s = torch.empty((S, self.ff_exp, self.latent // 32), dtype=torch.uint8)
            sw2 = torch.empty((S, self.latent, self.ff_exp // 2), dtype=torch.uint8)
            sw2s = torch.empty((S, self.latent, self.ff_exp // 32), dtype=torch.uint8)
            for e in range(S):
                _read_into(e, "w1.weight", sw1[e])
                _read_into(e, "w1.weight_scale", sw1s[e])
                _read_into(e, "w2.weight", sw2[e])
                _read_into(e, "w2.weight_scale", sw2s[e])
            self.gpu_w1[layer_idx] = sw1.to(self.dev, non_blocking=False)
            self.gpu_w1_s[layer_idx] = sw1s.to(self.dev, non_blocking=False)
            self.gpu_w2[layer_idx] = sw2.to(self.dev, non_blocking=False)
            self.gpu_w2_s[layer_idx] = sw2s.to(self.dev, non_blocking=False)
            del sw1, sw1s, sw2, sw2s
            self._lru[layer_idx].clear()
            for slot in range(S):
                self._lru[layer_idx][slot] = slot
                self._slot_to_exp[layer_idx][slot] = slot

        if not self.is_cuda:
            return
        from radan_engine.cuda_jit import get_uva_device_ptr, has_sm120_jit
        if not has_sm120_jit():
            return

        rem = N - S
        if rem > 0 and pin_remaining:
            import psutil
            b_rem = rem * self.bytes_per_expert(self.ff_exp, self.latent)
            avail = psutil.virtual_memory().available
            if avail - b_rem >= int(min_free_ram_gb * (1024**3)):
                try:
                    pw1 = torch.empty((rem, self.ff_exp, self.latent // 2), dtype=torch.uint8, pin_memory=True)
                    pw1s = torch.empty((rem, self.ff_exp, self.latent // 32), dtype=torch.uint8, pin_memory=True)
                    pw2 = torch.empty((rem, self.latent, self.ff_exp // 2), dtype=torch.uint8, pin_memory=True)
                    pw2s = torch.empty((rem, self.latent, self.ff_exp // 32), dtype=torch.uint8, pin_memory=True)
                    for j in range(rem):
                        e = S + j
                        _read_into(e, "w1.weight", pw1[j])
                        _read_into(e, "w1.weight_scale", pw1s[j])
                        _read_into(e, "w2.weight", pw2[j])
                        _read_into(e, "w2.weight_scale", pw2s[j])
                    self._pinned_blobs.extend([pw1, pw1s, pw2, pw2s])
                    self._pinned_by_layer[layer_idx] = (pw1, pw1s, pw2, pw2s)
                    d1 = get_uva_device_ptr(pw1)
                    d1s = get_uva_device_ptr(pw1s)
                    d2 = get_uva_device_ptr(pw2)
                    d2s = get_uva_device_ptr(pw2s)
                    s1_e, s1s_e = pw1[0].numel(), pw1s[0].numel()
                    s2_e, s2s_e = pw2[0].numel(), pw2s[0].numel()
                    p1, p1s, p2, p2s = [], [], [], []
                    for e in range(N):
                        if e < S:
                            p1.append(self.gpu_w1[layer_idx][e].data_ptr())
                            p1s.append(self.gpu_w1_s[layer_idx][e].data_ptr())
                            p2.append(self.gpu_w2[layer_idx][e].data_ptr())
                            p2s.append(self.gpu_w2_s[layer_idx][e].data_ptr())
                        else:
                            j = e - S
                            p1.append(d1 + j * s1_e)
                            p1s.append(d1s + j * s1s_e)
                            p2.append(d2 + j * s2_e)
                            p2s.append(d2s + j * s2s_e)
                    self.w1_ptrs[layer_idx] = torch.tensor(p1, device=self.dev, dtype=torch.int64)
                    self.w1s_ptrs[layer_idx] = torch.tensor(p1s, device=self.dev, dtype=torch.int64)
                    self.w2_ptrs[layer_idx] = torch.tensor(p2, device=self.dev, dtype=torch.int64)
                    self.w2s_ptrs[layer_idx] = torch.tensor(p2s, device=self.dev, dtype=torch.int64)
                    self._in_vram[layer_idx] = {e: e for e in range(S)}
                    self._in_pinned[layer_idx] = {e: (e - S) for e in range(S, N)}
                    self.layer_uva_ready[layer_idx] = True
                    self.uva_pinned_count += rem
                    self.uva_pinned_bytes += b_rem
                    return
                except Exception as exc:
                    print(f"[TieredExpertStore] Pinning layer {layer_idx} ({rem} experts) failed: {exc}")
                    self.uva_fallback_count += rem
            else:
                self.uva_fallback_count += rem
        elif rem == 0:
            p1 = [self.gpu_w1[layer_idx][e].data_ptr() for e in range(N)]
            p1s = [self.gpu_w1_s[layer_idx][e].data_ptr() for e in range(N)]
            p2 = [self.gpu_w2[layer_idx][e].data_ptr() for e in range(N)]
            p2s = [self.gpu_w2_s[layer_idx][e].data_ptr() for e in range(N)]
            self.w1_ptrs[layer_idx] = torch.tensor(p1, device=self.dev, dtype=torch.int64)
            self.w1s_ptrs[layer_idx] = torch.tensor(p1s, device=self.dev, dtype=torch.int64)
            self.w2_ptrs[layer_idx] = torch.tensor(p2, device=self.dev, dtype=torch.int64)
            self.w2s_ptrs[layer_idx] = torch.tensor(p2s, device=self.dev, dtype=torch.int64)
            self.layer_uva_ready[layer_idx] = True

    def all_uva_ready(self) -> bool:
        return self.is_cuda and all(self.layer_uva_ready)

    def promote_hot_experts(self, freq_gpu: torch.Tensor, max_swaps_per_layer: int | None = None) -> int:
        """Swap hot pinned-RAM experts with cold VRAM experts in-place (ZERO CUDA graph re-capture!)."""
        if not self.is_cuda:
            return 0
        from radan_engine.cuda_jit import get_uva_device_ptr
        torch.cuda.synchronize()
        freq_cpu = freq_gpu.detach().cpu().tolist()
        swaps = 0
        tmp_w1 = torch.empty((self.ff_exp, self.latent // 2), dtype=torch.uint8)
        tmp_w1s = torch.empty((self.ff_exp, self.latent // 32), dtype=torch.uint8)
        tmp_w2 = torch.empty((self.latent, self.ff_exp // 2), dtype=torch.uint8)
        tmp_w2s = torch.empty((self.latent, self.ff_exp // 32), dtype=torch.uint8)

        for li in range(self.n_layers):
            if not self.layer_uva_ready[li] or li not in self._pinned_by_layer:
                continue
            in_v = self._in_vram[li]
            in_p = self._in_pinned[li]
            if not in_v or not in_p:
                continue
            fl = freq_cpu[li]
            hot_p = sorted((e for e in in_p if fl[e] > 0), key=lambda e: fl[e], reverse=True)
            if not hot_p:
                continue
            cold_v = sorted(in_v.keys(), key=lambda e: fl[e])
            pw1, pw1s, pw2, pw2s = self._pinned_by_layer[li]
            gw1, gw1s, gw2, gw2s = self.gpu_w1[li], self.gpu_w1_s[li], self.gpu_w2[li], self.gpu_w2_s[li]
            p1_t, p1s_t, p2_t, p2s_t = self.w1_ptrs[li], self.w1s_ptrs[li], self.w2_ptrs[li], self.w2s_ptrs[li]
            d1_base = get_uva_device_ptr(pw1)
            d1s_base = get_uva_device_ptr(pw1s)
            d2_base = get_uva_device_ptr(pw2)
            d2s_base = get_uva_device_ptr(pw2s)
            s1_e, s1s_e = pw1[0].numel(), pw1s[0].numel()
            s2_e, s2s_e = pw2[0].numel(), pw2s[0].numel()

            changed: list[tuple[int, int, int, int]] = []
            for h_eid, c_eid in zip(hot_p, cold_v):
                if max_swaps_per_layer is not None and len(changed) >= max_swaps_per_layer:
                    break
                if fl[h_eid] <= fl[c_eid]:
                    break
                p_slot = in_p[h_eid]
                v_slot = in_v[c_eid]
                # Swap weights: VRAM -> tmp -> pinned, pinned -> VRAM
                tmp_w1.copy_(gw1[v_slot]); tmp_w1s.copy_(gw1s[v_slot])
                tmp_w2.copy_(gw2[v_slot]); tmp_w2s.copy_(gw2s[v_slot])
                gw1[v_slot].copy_(pw1[p_slot]); gw1s[v_slot].copy_(pw1s[p_slot])
                gw2[v_slot].copy_(pw2[p_slot]); gw2s[v_slot].copy_(pw2s[p_slot])
                pw1[p_slot].copy_(tmp_w1); pw1s[p_slot].copy_(tmp_w1s)
                pw2[p_slot].copy_(tmp_w2); pw2s[p_slot].copy_(tmp_w2s)
                del in_p[h_eid], in_v[c_eid]
                in_v[h_eid] = v_slot
                in_p[c_eid] = p_slot
                changed.append((h_eid, v_slot, c_eid, p_slot))
                swaps += 1

            if changed:
                # Patch 64-bit GPU pointer tables in-place (existing CUDA graphs pick up new pointers automatically!)
                p1_cpu = p1_t.cpu(); p1s_cpu = p1s_t.cpu(); p2_cpu = p2_t.cpu(); p2s_cpu = p2s_t.cpu()
                for h_eid, v_slot, c_eid, p_slot in changed:
                    p1_cpu[h_eid] = gw1[v_slot].data_ptr()
                    p1s_cpu[h_eid] = gw1s[v_slot].data_ptr()
                    p2_cpu[h_eid] = gw2[v_slot].data_ptr()
                    p2s_cpu[h_eid] = gw2s[v_slot].data_ptr()
                    p1_cpu[c_eid] = d1_base + p_slot * s1_e
                    p1s_cpu[c_eid] = d1s_base + p_slot * s1s_e
                    p2_cpu[c_eid] = d2_base + p_slot * s2_e
                    p2s_cpu[c_eid] = d2s_base + p_slot * s2s_e
                p1_t.copy_(p1_cpu); p1s_t.copy_(p1s_cpu); p2_t.copy_(p2_cpu); p2s_t.copy_(p2s_cpu)
        torch.cuda.synchronize()
        return swaps

    def vram_hit_rate_from_freq(self, freq_gpu: torch.Tensor) -> float:
        freq_cpu = freq_gpu.detach().cpu().tolist()
        hit = 0
        tot = 0
        for li in range(self.n_layers):
            fl = freq_cpu[li]
            in_v = self._in_vram[li]
            tot += sum(fl)
            hit += sum(fl[e] for e in in_v)
        return hit / tot if tot > 0 else 1.0

    def _read_host_expert(self, layer_idx: int, eid: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.host_w1[layer_idx].numel() > 0:
            return (
                self.host_w1[layer_idx][eid],
                self.host_w1_s[layer_idx][eid],
                self.host_w2[layer_idx][eid],
                self.host_w2_s[layer_idx][eid],
            )
        pb = self._pinned_by_layer.get(layer_idx)
        if pb is not None and eid >= self.slots_per_layer:
            j = eid - self.slots_per_layer
            return pb[0][j], pb[1][j], pb[2][j], pb[3][j]
        p = self._mmap_prefixes[layer_idx]
        wm = self._mmap_wmap
        hs = self._mmap_handles
        def _g(suf: str) -> torch.Tensor:
            k = f"{p}experts.{eid}.{suf}"
            return hs[wm[k]].get_tensor(k)
        return _g("w1.weight"), _g("w1.weight_scale"), _g("w2.weight"), _g("w2.weight_scale")

    def get_expert(self, layer_idx: int, expert_id: int, promote: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (w1_u8, w1_s, w2_u8, w2_s) on `self.dev` for `(layer_idx, expert_id)`."""
        eid = int(expert_id)
        if not self.is_cuda:
            self.hits += 1
            return self._read_host_expert(layer_idx, eid)
        lru = self._lru[layer_idx]
        slot = lru.get(eid)
        if slot is not None:
            self.hits += 1
            lru.move_to_end(eid)
            return (
                self.gpu_w1[layer_idx][slot],
                self.gpu_w1_s[layer_idx][slot],
                self.gpu_w2[layer_idx][slot],
                self.gpu_w2_s[layer_idx][slot],
            )
        self.misses += 1
        # Stage from host RAM / OS page-cached mmap onto GPU (and optionally promote into LRU slot)
        hw1, hw1s, hw2, hw2s = self._read_host_expert(layer_idx, eid)
        w1 = hw1.to(self.dev, non_blocking=False)
        w1s = hw1s.to(self.dev, non_blocking=False)
        w2 = hw2.to(self.dev, non_blocking=False)
        w2s = hw2s.to(self.dev, non_blocking=False)
        if promote and self.slots_per_layer > 0:
            old_eid, evict_slot = lru.popitem(last=False)
            self.gpu_w1[layer_idx][evict_slot].copy_(w1)
            self.gpu_w1_s[layer_idx][evict_slot].copy_(w1s)
            self.gpu_w2[layer_idx][evict_slot].copy_(w2)
            self.gpu_w2_s[layer_idx][evict_slot].copy_(w2s)
            lru[eid] = evict_slot
            self._slot_to_exp[layer_idx][evict_slot] = eid
        return w1, w1s, w2, w2s

    def reset_stats(self):
        self.hits = 0
        self.misses = 0

    def cache_hit_rate(self) -> float:
        tot = self.hits + self.misses
        return self.hits / tot if tot > 0 else 1.0

    def close(self) -> None:
        """Release open file handles, pinned UVA RAM slabs, and GPU expert caches."""
        for rr in list(self._mmap_handles.values()):
            if hasattr(rr, "close"):
                try:
                    rr.close()
                except Exception:
                    pass
        self._mmap_handles.clear()
        self._mmap_wmap.clear()
        self._pinned_by_layer.clear()
        self._pinned_blobs.clear()
        self.gpu_w1.clear()
        self.gpu_w1_s.clear()
        self.gpu_w2.clear()
        self.gpu_w2_s.clear()
        self.w1_ptrs.clear()
        self.w1s_ptrs.clear()
        self.w2_ptrs.clear()
        self.w2s_ptrs.clear()
        self.host_w1.clear()
        self.host_w1_s.clear()
        self.host_w2.clear()
        self.host_w2_s.clear()
        self._in_vram.clear()
        self._in_pinned.clear()
        self._lru.clear()


class Mistral5Decoder:
    """Exact decoder for Mistral 5 Nano 95B (text-only, MXFP8 dense + tiered MXFP4 MoE)."""

    def __init__(
        self,
        blocks: list[dict],
        expert_store: TieredExpertStore,
        embed: torch.Tensor,
        output_head: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
        output_norm: torch.Tensor,
        readout_logit: torch.Tensor,
        cfg: dict,
        mtp_block: dict | None = None,
        max_len: int = 32768,
        device: str | torch.device = "cuda",
    ):
        self.blocks = blocks
        self.expert_store = expert_store
        self.embed = embed  # (V, D) BF16
        self.lm_w, self.lm_s, self.lm_swiz = output_head
        self.output_norm = output_norm  # (D,) F32
        self.readout_logit = readout_logit  # (3,) F32
        self.cfg = cfg
        self.mtp_block = mtp_block
        self.dev = torch.device(device)
        self.max_len = int(max_len)

        self.d = int(cfg["dim"])
        self.n_head = int(cfg["n_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.rms_eps = float(cfg.get("norm_eps", 1e-5))
        self.clamp = float(cfg.get("squared_relu_tanh_clamp_scale", 16.0))
        self.vocab = int(cfg["vocab_size"])

        moe = cfg["moe"]
        self.n_expert = int(moe["num_experts"])
        self.top_k = int(moe["num_experts_per_tok"])
        self.routed_scale = float(moe.get("routed_scale", 3.16))
        self.latent = int(moe["expert_latent_dim"])
        self.ff_exp = int(moe["expert_hidden_dim"])

        gdp = cfg["gdp"]
        self.gdp_heads = int(gdp["n_v_heads"])
        self.gdp_k = int(gdp["qk_head_dim"])
        self.gdp_v = int(gdp["v_head_dim"])
        self.gdp_n = int(gdp["num_householder"])
        self.gdp_conv = int(gdp["conv_kernel_size"])

        dsa = cfg["dsa"]
        self.idx_heads = int(dsa["n_heads"])
        self.idx_dim = int(dsa["head_dim"])
        self.idx_topk = int(dsa.get("topk", 2048))
        self.idx_eps = float(dsa.get("norm_eps", 1e-6))

        wr = cfg["residual"]["wide_residual"]
        self.n_streams = int(wr.get("num_residuals", 3))
        self.max_forget = float(wr["retention"].get("max_forget", 0.1))

        # Count GDP & SDSA states
        self.n_gdp = sum(1 for b in self.blocks if b["kind"] == "gdp")
        self.n_sdsa = sum(1 for b in self.blocks if b["kind"] == "sdsa")
        self.clear_kv()
        self._eos_idx: torch.Tensor | None = None
        # Static GPU scratch + CUDA graph handles for T <= 4 decode/verify on sm_120a
        from radan_engine.cuda_jit import has_sm120_jit
        self._use_sm120 = (self.dev.type == "cuda") and has_sm120_jit()
        self._use_uva_graphs = self._use_sm120 and self.expert_store.all_uva_ready() and (self.head_dim == 256)
        if self._use_sm120:
            conv_cols = self.gdp_heads * self.gdp_k + self.gdp_heads * self.gdp_n * self.gdp_k + self.gdp_heads * self.gdp_n * self.gdp_v
            self._streams_m1 = torch.zeros((self.n_streams, 1, self.d), device=self.dev, dtype=torch.float32)
            self._streams_m4 = torch.zeros((self.n_streams, 4, self.d), device=self.dev, dtype=torch.float32)
            self._moe_h_buf = torch.empty((4 * self.top_k, self.ff_exp), device=self.dev, dtype=torch.bfloat16)
            self._moe_out_buf = torch.empty((4, self.latent), device=self.dev, dtype=torch.float32)
            self._emb_buf = torch.empty((4, self.d), device=self.dev, dtype=torch.bfloat16)
            self._pos_buf = torch.zeros(4, device=self.dev, dtype=torch.long)
            self._out_tok_buf = torch.zeros(4, device=self.dev, dtype=torch.long)
            self._out_h_buf = torch.empty((4, self.d), device=self.dev, dtype=torch.bfloat16)
            self._out_logits_buf = torch.empty((1, self.vocab), device=self.dev, dtype=torch.bfloat16)
            self._gdp_hist = torch.empty((self.n_gdp, 4, self.gdp_heads, self.gdp_v, self.gdp_k), device=self.dev, dtype=torch.float32)
            self._conv_hist = torch.empty((self.n_gdp, 4, max(1, self.gdp_conv - 1), conv_cols), device=self.dev, dtype=torch.float32)
            self._expert_freq = torch.zeros((self.expert_store.n_layers, self.n_expert), device=self.dev, dtype=torch.int32)
            self._ones_freq = torch.ones((64 * self.top_k,), device=self.dev, dtype=torch.int32)
        self._save_gdp_hist = False
        self._last_promote_toks = 0
        self._m1_graph: torch.cuda.CUDAGraph | None = None
        self._m4_graph: torch.cuda.CUDAGraph | None = None

    def _lookup_embed(self, tok_ids: torch.Tensor) -> torch.Tensor:
        if self.embed.device == tok_ids.device:
            return F.embedding(tok_ids, self.embed)
        # CPU-resident embedding table saves 1.61 GiB VRAM -> ~48 extra VRAM expert slots/layer!
        ids_cpu = tok_ids.detach().cpu() if tok_ids.device.type != "cpu" else tok_ids
        return F.embedding(ids_cpu, self.embed).to(self.dev, non_blocking=False)

    def clear_kv(self):
        conv_cols = self.gdp_heads * self.gdp_k + self.gdp_heads * self.gdp_n * self.gdp_k + self.gdp_heads * self.gdp_n * self.gdp_v
        if hasattr(self, "gdp_state") and self.gdp_state is not None:
            # Zero in-place so CUDA-graphed static tensor addresses stay valid!
            self.gdp_state.zero_()
            self.gdp_conv_state.zero_()
            self.sdsa_k.zero_()
            self.sdsa_v.zero_()
            self.sdsa_ik.zero_()
            if self.mtp_block is not None:
                self.mtp_k.zero_()
                self.mtp_v.zero_()
                self.mtp_ik.zero_()
            return
        self.gdp_state = torch.zeros(
            (self.n_gdp, self.gdp_heads, self.gdp_v, self.gdp_k), device=self.dev, dtype=torch.float32
        )
        self.gdp_conv_state = torch.zeros(
            (self.n_gdp, self.gdp_conv - 1, conv_cols), device=self.dev, dtype=torch.float32
        )
        # Compact MQA KV cache (1 KV head!) — only 6.4 KB/tok across 8 SDSA layers!
        self.sdsa_k = torch.zeros((self.n_sdsa, self.max_len, self.head_dim), device=self.dev, dtype=torch.bfloat16)
        self.sdsa_v = torch.zeros((self.n_sdsa, self.max_len, self.head_dim), device=self.dev, dtype=torch.bfloat16)
        self.sdsa_ik = torch.zeros((self.n_sdsa, self.max_len, self.idx_dim), device=self.dev, dtype=torch.bfloat16)
        if self.mtp_block is not None:
            self.mtp_k = torch.zeros((self.max_len, self.head_dim), device=self.dev, dtype=torch.bfloat16)
            self.mtp_v = torch.zeros((self.max_len, self.head_dim), device=self.dev, dtype=torch.bfloat16)
            self.mtp_ik = torch.zeros((self.max_len, self.idx_dim), device=self.dev, dtype=torch.bfloat16)

    def set_eos_mask(self, eos_ids):
        self._eos_idx = torch.tensor(list(eos_ids), device=self.dev, dtype=torch.long) if eos_ids else None

    def greedy(self, logits: torch.Tensor) -> torch.Tensor:
        if self._eos_idx is not None:
            logits = logits.clone()
            logits.index_fill_(-1, self._eos_idx, float("-inf"))
        return logits.argmax(dim=-1)

    def apply_lm_head(self, h: torch.Tensor) -> torch.Tensor:
        return w8_mxfp8(h, self.lm_w, self.lm_s, self.lm_swiz, out_dtype=torch.float32)

    def _run_gdp(self, b: dict, x: torch.Tensor, state_idx: int) -> torch.Tensor:
        T = x.shape[0]
        H, K, V, N, taps = self.gdp_heads, self.gdp_k, self.gdp_v, self.gdp_n, self.gdp_conv
        qc = H * K
        kc = H * N * K
        vc = H * N * V
        conv_cols = qc + kc + vc

        proj = w8_mxfp8(x, b["gdp_in_w"], b["gdp_in_s"], b.get("gdp_in_swiz"), out_dtype=torch.float32)
        ab_raw = F.linear(x.to(b["gdp_ab"].dtype), b["gdp_ab"]).float()
        qkv_in = proj[:, :conv_cols]
        gate = proj[:, conv_cols:]  # (T, H*V)

        # Exact 3-step Householder recurrence per token (fused 1-launch sm_120a register kernel for T <= 16!)
        if self._use_sm120 and T <= 16 and H == 24 and K == 128 and V == 64 and N == 3:
            from radan_engine.sm120_mistral5 import gdp_step_sm120
            sh = self._gdp_hist[state_idx, :T] if (self._save_gdp_hist and T <= 4) else None
            ch = self._conv_hist[state_idx, :T] if (self._save_gdp_hist and T <= 4) else None
            gn = gdp_step_sm120(
                proj, ab_raw, b["gdp_conv"], b["gdp_a_log"], b["gdp_dt_bias"], b["gdp_norm"],
                self.gdp_state[state_idx], self.gdp_conv_state[state_idx],
                T, H, K, V, N, taps, 1.0 / math.sqrt(float(K)), self.rms_eps,
                state_hist=sh, conv_hist=ch,
            )
            return w8_mxfp8(gn, b["gdp_out_w"], b["gdp_out_s"], b.get("gdp_out_swiz"), out_dtype=torch.bfloat16)

        # Causal depthwise conv + SiLU
        cst = self.gdp_conv_state[state_idx]  # (taps-1, conv_cols)
        full_in = torch.cat([cst, qkv_in], dim=0)  # (taps-1+T, conv_cols)
        cw = b["gdp_conv"].float()  # (conv_cols, taps)
        conv_acc = torch.zeros((T, conv_cols), device=self.dev, dtype=torch.float32)
        for j in range(taps):
            conv_acc = conv_acc + full_in[j : j + T] * cw[:, j][None, :]
        # Save new conv state
        if taps > 1:
            self.gdp_conv_state[state_idx].copy_(full_in[-(taps - 1) :])
        conv_y = F.silu(conv_acc)

        # Split q, k, v and L2-norm q and each Householder k_j (eps=1e-6)
        q = conv_y[:, :qc].view(T, H, K)
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
        k = conv_y[:, qc : qc + kc].view(T, H, N, K)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        v = conv_y[:, qc + kc : conv_cols].view(T, H, N, V)

        # Softplus decay & sigmoid betas
        d_in = ab_raw[:, :H]
        b_in = ab_raw[:, H:]
        decay = torch.exp(-torch.exp(b["gdp_a_log"].float())[None, :] * F.softplus(d_in + b["gdp_dt_bias"].float()[None, :]))
        beta = torch.sigmoid(b_in).view(T, H, N)

        # Exact 3-step Householder recurrence per token
        S = self.gdp_state[state_idx].clone()  # (H, V, K)
        outs = torch.empty((T, H, V), device=self.dev, dtype=torch.float32)
        qscale = 1.0 / math.sqrt(float(K))
        for t in range(T):
            S = S * decay[t][:, None, None]
            for j in range(N):
                kj = k[t, :, j, :]  # (H, K)
                vj = v[t, :, j, :]  # (H, V)
                bj = beta[t, :, j]  # (H,)
                sk = (S * kj[:, None, :]).sum(dim=-1)  # (H, V)
                delta = bj[:, None] * (vj - sk)
                S = S + delta[:, :, None] * kj[:, None, :]
            outs[t] = (S * q[t, :, None, :]).sum(dim=-1) * qscale
        self.gdp_state[state_idx].copy_(S)

        # Mamba2 output gate + per-head RMSNorm
        gated = outs * F.silu(gate.view(T, H, V))
        inv = torch.rsqrt((gated * gated).mean(dim=-1, keepdim=True) + self.rms_eps)
        nw = b["gdp_norm"].float().view(1, H, V)
        gn = (gated * inv * nw).reshape(T, H * V).to(torch.bfloat16)
        return w8_mxfp8(gn, b["gdp_out_w"], b["gdp_out_s"], b.get("gdp_out_swiz"), out_dtype=torch.bfloat16)

    def _run_sdsa(
        self,
        s: dict,
        x: torch.Tensor,
        pos_idx: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        ik_cache: torch.Tensor,
        use_fast_causal: bool = False,
    ) -> torch.Tensor:
        T = x.shape[0]
        qd = self.n_head * self.head_dim
        qkv = w8_mxfp8(x, s["qkv_w"], s["qkv_s"], s.get("qkv_swiz"), out_dtype=torch.float32)
        q = qkv[:, :qd].view(T, self.n_head, self.head_dim)
        k = qkv[:, qd : qd + self.head_dim]
        v = qkv[:, qd + self.head_dim : qd + 2 * self.head_dim]

        # Update MQA KV cache & indexer keys
        kw = F.linear(x.to(s["idx_kw"].dtype), s["idx_kw"]).float()
        ik = _layer_norm(kw[:, : self.idx_dim], s["idx_k_norm"], s["idx_k_norm_b"], self.idx_eps)
        if self._use_sm120 and use_fast_causal and T <= 16 and self.head_dim == 256:
            from radan_engine.sm120_mistral5 import sdsa_write_kv_sm120, sdsa_causal_attend_sm120
            sdsa_write_kv_sm120(k, v, ik, pos_idx, k_cache, v_cache, ik_cache)
            att_out = sdsa_causal_attend_sm120(
                q, k_cache, v_cache, pos_idx, self.n_head, self.head_dim, 1.0 / math.sqrt(float(self.head_dim))
            )
            return w8_mxfp8(att_out.view(T, qd), s["out_w"], s["out_s"], s.get("out_swiz"), out_dtype=torch.bfloat16)

        k_cache.index_copy_(0, pos_idx, k.to(torch.bfloat16))
        v_cache.index_copy_(0, pos_idx, v.to(torch.bfloat16))

        # Indexer keys & queries
        ik_cache.index_copy_(0, pos_idx, ik.to(torch.bfloat16))

        x_ln = _layer_norm(x, s["idx_q_norm"], s["idx_q_norm_b"], self.idx_eps)
        iq = w8_mxfp8(x_ln, s["idx_q_w"], s["idx_q_s"], s.get("idx_q_swiz"), out_dtype=torch.float32).view(
            T, self.idx_heads, self.idx_dim
        )
        head_scale = 1.0 / (math.sqrt(float(self.idx_dim)) * math.sqrt(float(self.idx_heads)))
        qw = kw[:, self.idx_dim : self.idx_dim + self.idx_heads] * head_scale  # (T, H_idx)

        # Sparse causal attention per row over top-k selected keys
        attn_scale = 1.0 / math.sqrt(float(self.head_dim))
        att_out = torch.empty((T, self.n_head, self.head_dim), device=self.dev, dtype=torch.bfloat16)
        pos_list = pos_idx.tolist()
        for t in range(T):
            n_avail = int(pos_list[t]) + 1
            if n_avail <= self.idx_topk:
                sel_k = k_cache[:n_avail].float()
                sel_v = v_cache[:n_avail].float()
            else:
                ik_all = ik_cache[:n_avail].float()  # (N, D_idx)
                dots = iq[t] @ ik_all.t()  # (H_idx, N)
                scores = (F.relu(dots) * qw[t, :, None]).sum(dim=0)  # (N,)
                _, top_idx = torch.topk(scores, self.idx_topk, largest=True, sorted=False)
                sel_k = k_cache.index_select(0, top_idx).float()
                sel_v = v_cache.index_select(0, top_idx).float()
            sc = (q[t] @ sel_k.t()) * attn_scale  # (n_head, K_sel)
            p = F.softmax(sc, dim=-1)
            att_out[t] = (p @ sel_v).to(torch.bfloat16)

        return w8_mxfp8(att_out.view(T, qd), s["out_w"], s["out_s"], s.get("out_swiz"), out_dtype=torch.bfloat16)

    def _run_moe(self, mw: dict, x_routed: torch.Tensor, x_shared: torch.Tensor, promote: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (shared_out, routed_out) BF16."""
        T = x_routed.shape[0]
        # 1. Shared expert (MXFP8, no gate, capped squared ReLU)
        sh_h = capped_relu2(w8_mxfp8(x_shared, mw["sh_up_w"], mw["sh_up_s"], mw.get("sh_up_swiz")), cap=self.clamp)
        shared_out = w8_mxfp8(sh_h, mw["sh_down_w"], mw["sh_down_s"], mw.get("sh_down_swiz"))

        # 2. Router: normalized sigmoid + score-space bias * routed_scale
        logits = F.linear(x_routed.to(mw["router"].dtype), mw["router"]).float()
        scores = torch.sigmoid(logits)
        biased = scores + mw["router_bias"].float()[None, :]
        _, top_idx = torch.topk(biased, self.top_k, dim=-1)  # (T, K)
        raw_w = torch.gather(scores, -1, top_idx)
        rw = (raw_w / raw_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)) * self.routed_scale  # (T, K)

        # 3. Latent down projection (D -> latent)
        lat = F.linear(x_routed.to(mw["lat_down"].dtype), mw["lat_down"]).to(torch.bfloat16)  # (T, latent)

        # 4. Routed MXFP4 experts (2-launch sm_120a UVA kernel — chunked by 4 for prefill, zero-alloc for T<=4!)
        layer_id = mw["expert_layer_idx"]
        if self._use_sm120 and self.expert_store.layer_uva_ready[layer_id]:
            from radan_engine.sm120_mistral5 import moe_mxfp4_fused_sm120
            flat_idx = top_idx.view(-1)
            n_idx = flat_idx.numel()
            if n_idx <= self._ones_freq.numel():
                self._expert_freq[layer_id].scatter_add_(0, flat_idx, self._ones_freq[:n_idx])
            if T <= 4:
                combined = moe_mxfp4_fused_sm120(
                    lat, top_idx, rw,
                    self.expert_store.w1_ptrs[layer_id], self.expert_store.w1s_ptrs[layer_id],
                    self.expert_store.w2_ptrs[layer_id], self.expert_store.w2s_ptrs[layer_id],
                    self._moe_h_buf, self._moe_out_buf,
                    self.ff_exp, self.latent, self.top_k, cap=self.clamp,
                )
            else:
                combined = torch.empty((T, self.latent), device=self.dev, dtype=torch.float32)
                for t0 in range(0, T, 4):
                    t1 = min(T, t0 + 4)
                    moe_mxfp4_fused_sm120(
                        lat[t0:t1], top_idx[t0:t1].contiguous(), rw[t0:t1].contiguous(),
                        self.expert_store.w1_ptrs[layer_id], self.expert_store.w1s_ptrs[layer_id],
                        self.expert_store.w2_ptrs[layer_id], self.expert_store.w2s_ptrs[layer_id],
                        self._moe_h_buf, combined[t0:t1],
                        self.ff_exp, self.latent, self.top_k, cap=self.clamp,
                    )
            combined_n = _rms_norm(combined, mw["lat_norm"], self.rms_eps).to(mw["lat_up"].dtype)
            routed_out = F.linear(combined_n, mw["lat_up"]).to(torch.bfloat16)
            return shared_out, routed_out

        e_rows = torch.zeros((T, self.top_k, self.latent), device=self.dev, dtype=torch.float32)
        for t in range(T):
            lt = lat[t : t + 1]
            eids = top_idx[t].tolist()
            for j, eid in enumerate(eids):
                w1, w1s, w2, w2s = self.expert_store.get_expert(layer_id, eid, promote=promote)
                h = capped_relu2(w4_mxfp4(lt, w1, w1s, out_dtype=torch.bfloat16), cap=self.clamp)
                e_rows[t, j] = w4_mxfp4(h, w2, w2s, out_dtype=torch.float32)[0]

        # 5. Weighted combine + RMSNorm + latent up projection (latent -> D)
        combined = (e_rows * rw[:, :, None]).sum(dim=1)  # (T, latent)
        combined_n = _rms_norm(combined, mw["lat_norm"], self.rms_eps).to(mw["lat_up"].dtype)
        routed_out = F.linear(combined_n, mw["lat_up"]).to(torch.bfloat16)
        return shared_out, routed_out

    def _forward_hidden_from_emb(self, emb: torch.Tensor, pos_idx: torch.Tensor, use_fast_causal: bool = False) -> torch.Tensor:
        T = emb.shape[0]
        if self._use_sm120 and T <= 4:
            from radan_engine.sm120_mistral5 import wide_step_sm120
            streams = self._streams_m1 if T == 1 else self._streams_m4[:, :T, :]
            streams.copy_(emb.float().unsqueeze(0).expand(self.n_streams, T, self.d))
            pend_u: torch.Tensor | None = None
            pend_w: torch.Tensor | None = None
            pend_r: torch.Tensor | None = None
            for b in self.blocks:
                kind = b["kind"]
                if kind == "mlp":
                    [xf] = wide_step_sm120(streams, pend_u, pend_w, pend_r, self.max_forget, [(b["ffn_read"], b["ffn_norm"])], self.rms_eps)
                    h = capped_relu2(w8_mxfp8(xf, b["up_w"], b["up_s"], b.get("up_swiz")), cap=self.clamp)
                    pend_u = w8_mxfp8(h, b["down_w"], b["down_s"], b.get("down_swiz"))
                    pend_w, pend_r = b["ffn_write"], b["ffn_retain"]
                    continue
                has_moe = "moe" in b
                if has_moe:
                    xr, xa = wide_step_sm120(
                        streams, pend_u, pend_w, pend_r, self.max_forget,
                        [(b["moe"]["moe_read"], b["moe"]["moe_norm"]), (b["attn_read"], b["attn_norm"])],
                        self.rms_eps,
                    )
                else:
                    [xa] = wide_step_sm120(
                        streams, pend_u, pend_w, pend_r, self.max_forget, [(b["attn_read"], b["attn_norm"])], self.rms_eps
                    )
                if kind == "gdp":
                    mixer_out = self._run_gdp(b, xa, b["state_idx"])
                else:
                    si = b["state_idx"]
                    mixer_out = self._run_sdsa(
                        b["sdsa"], xa, pos_idx, self.sdsa_k[si], self.sdsa_v[si], self.sdsa_ik[si],
                        use_fast_causal=use_fast_causal,
                    )
                pend_u, pend_w, pend_r = mixer_out, b["attn_write"], b["attn_retain"]
                if not has_moe:
                    continue
                [xf] = wide_step_sm120(streams, pend_u, pend_w, pend_r, self.max_forget, [(b["ffn_read"], b["ffn_norm"])], self.rms_eps)
                sh_out, rt_out = self._run_moe(b["moe"], xr, xf)
                pend_u = sh_out + rt_out
                pend_w, pend_r = b["ffn_write"], b["ffn_retain"]
            [hn] = wide_step_sm120(streams, pend_u, pend_w, pend_r, self.max_forget, [(self.readout_logit, self.output_norm)], self.rms_eps)
            return hn

        # Replicate token embedding across all 3 residual streams
        streams = emb.float().unsqueeze(0).expand(self.n_streams, T, self.d).clone()

        pend_u = None
        pend_w = None
        pend_r = None

        for b in self.blocks:
            kind = b["kind"]
            if kind == "mlp":
                streams, [xf] = _wide_step(
                    streams, pend_u, pend_w, pend_r, self.max_forget, [(b["ffn_read"], b["ffn_norm"])], self.rms_eps
                )
                h = capped_relu2(w8_mxfp8(xf, b["up_w"], b["up_s"], b.get("up_swiz")), cap=self.clamp)
                pend_u = w8_mxfp8(h, b["down_w"], b["down_s"], b.get("down_swiz"))
                pend_w, pend_r = b["ffn_write"], b["ffn_retain"]
                continue

            has_moe = "moe" in b
            if has_moe:
                streams, [xr, xa] = _wide_step(
                    streams, pend_u, pend_w, pend_r, self.max_forget,
                    [(b["moe"]["moe_read"], b["moe"]["moe_norm"]), (b["attn_read"], b["attn_norm"])],
                    self.rms_eps,
                )
            else:
                streams, [xa] = _wide_step(
                    streams, pend_u, pend_w, pend_r, self.max_forget, [(b["attn_read"], b["attn_norm"])], self.rms_eps
                )

            if kind == "gdp":
                mixer_out = self._run_gdp(b, xa, b["state_idx"])
            else:
                si = b["state_idx"]
                mixer_out = self._run_sdsa(
                    b["sdsa"], xa, pos_idx, self.sdsa_k[si], self.sdsa_v[si], self.sdsa_ik[si],
                    use_fast_causal=use_fast_causal,
                )

            pend_u, pend_w, pend_r = mixer_out, b["attn_write"], b["attn_retain"]
            if not has_moe:
                continue

            streams, [xf] = _wide_step(
                streams, pend_u, pend_w, pend_r, self.max_forget, [(b["ffn_read"], b["ffn_norm"])], self.rms_eps
            )
            sh_out, rt_out = self._run_moe(b["moe"], xr, xf)
            pend_u = sh_out + rt_out
            pend_w, pend_r = b["ffn_write"], b["ffn_retain"]

        streams, [hn] = _wide_step(
            streams, pend_u, pend_w, pend_r, self.max_forget, [(self.readout_logit, self.output_norm)], self.rms_eps
        )
        return hn

    def _forward_hidden(self, tok_ids: torch.Tensor, pos_idx: torch.Tensor, use_fast_causal: bool = False) -> torch.Tensor:
        return self._forward_hidden_from_emb(self._lookup_embed(tok_ids), pos_idx, use_fast_causal=use_fast_causal)

    def _capture_step_graph(self, T: int):
        assert T in (1, 4)
        if T == 1 and self._m1_graph is not None:
            return
        if T == 4 and self._m4_graph is not None:
            return
        # Save live state across warmup + capture so caller KV/GDP states remain spotless!
        sg = self.gdp_state.clone()
        sc = self.gdp_conv_state.clone()
        self._pos_buf.zero_()
        self._emb_buf.zero_()
        def _body():
            prev_sh = self._save_gdp_hist
            self._save_gdp_hist = (T == 4)
            try:
                hn = self._forward_hidden_from_emb(self._emb_buf[:T], self._pos_buf[:T], use_fast_causal=True)
                lg = self.apply_lm_head(hn)
                if T == 1:
                    self._out_logits_buf.copy_(lg.to(torch.bfloat16))
                self._out_tok_buf[:T].copy_(self.greedy(lg))
                self._out_h_buf[:T].copy_(hn)
            finally:
                self._save_gdp_hist = prev_sh
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(2):
                _body()
        torch.cuda.current_stream().wait_stream(warm)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _body()
        self.gdp_state.copy_(sg)
        self.gdp_conv_state.copy_(sc)
        if T == 1:
            self._m1_graph = g
        else:
            self._m4_graph = g

    def maybe_promote_hot_experts(self, min_hit_rate: float = 0.88) -> int:
        """Promote hot pinned-RAM experts to VRAM in-place when hit rate drops below `min_hit_rate`."""
        if not self._use_uva_graphs:
            return 0
        hit = self.expert_store.vram_hit_rate_from_freq(self._expert_freq)
        if hit < min_hit_rate:
            return self.expert_store.promote_hot_experts(self._expert_freq)
        return 0

    def warmup_graphs(self, include_m4: bool = False) -> None:
        """Capture M=1 (and optionally M=4) CUDA graphs for low-latency decode."""
        if not self._use_uva_graphs:
            return
        self._capture_step_graph(1)
        if include_m4:
            self._capture_step_graph(4)

    def forward_tokens(self, tok_ids: torch.Tensor, pos_idx: torch.Tensor, use_fast_causal: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits [T, V] FP32, last_hidden [T, D] BF16)."""
        hn = self._forward_hidden(tok_ids, pos_idx, use_fast_causal=use_fast_causal)
        return self.apply_lm_head(hn), hn

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: list[int] | torch.Tensor,
        max_new_tokens: int = 128,
        on_token: Callable[[int], None] | None = None,
        use_cuda_graphs: bool = True,
        auto_promote: bool = True,
        stop_tokens: set[int] | None = None,
        stop_event: threading.Event | None = None,
        sampling: object | None = None,
    ) -> list[int]:
        p_ids = torch.tensor(prompt_ids, device=self.dev, dtype=torch.long) if isinstance(prompt_ids, list) else prompt_ids.to(self.dev, dtype=torch.long)
        P = int(p_ids.shape[0])
        use_sample = sampling is not None and not sampling.is_greedy_unpenalized
        use_g = bool(use_cuda_graphs and self._use_uva_graphs)
        if use_g:
            self._capture_step_graph(1)
        self.clear_kv()
        pos = torch.arange(P, device=self.dev, dtype=torch.long)
        logits, _ = self.forward_tokens(p_ids, pos)
        if auto_promote and self._use_uva_graphs:
            self.maybe_promote_hot_experts(min_hit_rate=0.88)
        if use_sample:
            from radan_engine.stability import init_seen_counts
            seen = init_seen_counts(p_ids)
            rng = sampling.make_generator(self.dev)
            first = sampling.sample_token(logits[-1:], seen, rng)
            seen[first] = seen.get(first, 0) + 1
        else:
            seen = None
            rng = None
            first = int(self.greedy(logits[-1:]).item())
        out = [first]
        if on_token is not None:
            on_token(first)
        if (stop_tokens and first in stop_tokens) or (stop_event is not None and stop_event.is_set()):
            return out
        cur = first
        for step in range(1, max_new_tokens):
            if stop_event is not None and stop_event.is_set():
                break
            cur_pos = P + step - 1
            if cur_pos >= self.max_len:
                break
            if use_g and (cur_pos + 1) <= self.idx_topk:
                self._emb_buf[:1].copy_(self._lookup_embed(torch.tensor([cur], dtype=torch.long)))
                self._pos_buf[0] = cur_pos
                self._m1_graph.replay()
                if use_sample:
                    nxt = sampling.sample_token(self._out_logits_buf[0], seen, rng)
                    seen[nxt] = seen.get(nxt, 0) + 1
                else:
                    nxt = int(self._out_tok_buf[0].item())
            else:
                cur_t = torch.tensor([cur], device=self.dev, dtype=torch.long)
                pos_t = torch.tensor([cur_pos], device=self.dev, dtype=torch.long)
                lg, _ = self.forward_tokens(cur_t, pos_t, use_fast_causal=(cur_pos + 1 <= self.idx_topk))
                if use_sample:
                    nxt = sampling.sample_token(lg[-1:], seen, rng)
                    seen[nxt] = seen.get(nxt, 0) + 1
                else:
                    nxt = int(self.greedy(lg[-1:]).item())
            out.append(nxt)
            if on_token is not None:
                on_token(nxt)
            if stop_tokens and nxt in stop_tokens:
                break
            cur = nxt
        return out

    @classmethod
    def from_mistral_dir(
        cls,
        model_dir: str | Path,
        max_len: int = 32768,
        expert_vram_gb: float | None = None,
        device: str | torch.device = "cuda",
        vram_guard: VRAMGuard | None = None,
        progress_cb: Callable[[str, float, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> "Mistral5Decoder":
        """Load Mistral 5 Nano 95B directly from consolidated HF safetensors (skips Pixtral vision tower)."""
        from safetensors import safe_open

        guard = vram_guard or VRAMGuard()
        p = Path(model_dir)
        cfg = json.loads((p / "params.json").read_text(encoding="utf-8"))
        dev = torch.device(device)
        idx_path = p / "consolidated.safetensors.index.json"
        if not idx_path.exists():
            idx_path = p / "model.safetensors.index.json"
        if idx_path.exists():
            wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
            shards = sorted({sh for k, sh in wmap.items() if not k.startswith("vision_encoder")})
        else:
            shards = sorted(f.name for f in p.glob("consolidated*.safetensors"))
            wmap = {}
            for sh in shards:
                rr = _RawSafetensorsReader(p / sh)
                try:
                    for k in rr.keys():
                        if not k.startswith("vision_encoder"):
                            wmap[k] = sh
                finally:
                    rr.close()

        def _check_cancel():
            if cancel_check is not None and cancel_check():
                raise LoadCancelledError("Mistral 5 load cancelled")

        handles = {sh: _RawSafetensorsReader(p / sh) for sh in shards}

        def _get(name: str) -> torch.Tensor:
            return handles[wmap[name]].get_tensor(name)

        def _mx(names: list[str], own: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            ws = [_get(n).to(dev) for n in names]
            if not own:
                qs = [_get(n.replace(".weight", ".qscale_weight")).to(dev) for n in names]
                qcat = torch.cat(qs, dim=0)
            else:
                qcat = None
            wcat = torch.cat(ws, dim=0)
            return pack_bf16_to_mxfp8(wcat, qcat, build_swiz=(dev.type == "cuda"))

        def _sdsa_dict(prefix: str) -> dict:
            a = prefix + "attention."
            qkv_w, qkv_s, qkv_sw = _mx([a + "wq.weight", a + "wk.weight", a + "wv.weight"])
            out_w, out_s, out_sw = _mx([a + "wo.weight"])
            iq_w, iq_s, iq_sw = _mx([a + "indexer.wq_b.weight"])
            ikw = torch.cat([_get(a + "indexer.wk.weight"), _get(a + "indexer.weights_proj.weight")], dim=0).to(dev, dtype=torch.bfloat16)
            return {
                "qkv_w": qkv_w, "qkv_s": qkv_s, "qkv_swiz": qkv_sw,
                "out_w": out_w, "out_s": out_s, "out_swiz": out_sw,
                "idx_q_w": iq_w, "idx_q_s": iq_s, "idx_q_swiz": iq_sw,
                "idx_kw": ikw,
                "idx_q_norm": _get(a + "indexer.q_input_norm.weight").to(dev, dtype=torch.float32),
                "idx_q_norm_b": _get(a + "indexer.q_input_norm.bias").to(dev, dtype=torch.float32),
                "idx_k_norm": _get(a + "indexer.k_norm.weight").to(dev, dtype=torch.float32),
                "idx_k_norm_b": _get(a + "indexer.k_norm.bias").to(dev, dtype=torch.float32),
            }

        def _moe_dict(prefix: str, exp_layer_idx: int, wide: bool) -> dict:
            sh_u_w, sh_u_s, sh_u_sw = _mx([prefix + "shared_experts.w1.weight"])
            sh_d_w, sh_d_s, sh_d_sw = _mx([prefix + "shared_experts.w2.weight"])
            d = {
                "expert_layer_idx": exp_layer_idx,
                "moe_norm": _get(prefix + "shortcut_moe_pre_norm.weight").to(dev, dtype=torch.float32),
                "router": _get(prefix + "gate.weight").to(dev, dtype=torch.bfloat16),
                "router_bias": _get(prefix + "router_biases").to(dev, dtype=torch.float32),
                "lat_down": _get(prefix + "routed_expert_down_proj.weight").to(dev, dtype=torch.bfloat16),
                "lat_norm": _get(prefix + "routed_expert_norm.weight").to(dev, dtype=torch.float32),
                "lat_up": _get(prefix + "routed_expert_up_proj.weight").to(dev, dtype=torch.bfloat16),
                "sh_up_w": sh_u_w, "sh_up_s": sh_u_s, "sh_up_swiz": sh_u_sw,
                "sh_down_w": sh_d_w, "sh_down_s": sh_d_s, "sh_down_swiz": sh_d_sw,
            }
            if wide:
                d["moe_read"] = _get(prefix + "shortcut_moe_reader.read_logit").to(dev, dtype=torch.float32)
            return d

        pattern = str(cfg["hybrid_layer_pattern"])
        moe_cfg = cfg["moe"]
        n_expert = int(moe_cfg["num_experts"])
        ff_exp = int(moe_cfg["expert_hidden_dim"])
        latent = int(moe_cfg["expert_latent_dim"])
        moe_sublayers = [i - 1 for i, c in enumerate(pattern) if c == "E"]
        has_mtp = bool(cfg.get("mtp"))
        n_exp_layers = len(moe_sublayers) + (1 if has_mtp else 0)
        blocks: list[dict] = []
        expert_bindings: list[tuple[int, str]] = []
        store = None
        embed = None
        lm_head = None
        out_norm = None
        readout = None
        mtp_blk = None
        gdp_idx = 0
        sdsa_idx = 0
        moe_idx = 0

        try:
            for i, ch in enumerate(pattern):
                if ch == "E":
                    continue
                _check_cancel()
                if progress_cb and (i % 6 == 0):
                    progress_cb("weights", 0.05 + 0.70 * (i / len(pattern)), f"Loading sublayer {i}/{len(pattern)}")
                lp = f"layers.{i}."
                if ch == "-":
                    up_w, up_s, up_sw = _mx([lp + "ffn.ffn.w1.weight"])
                    dn_w, dn_s, dn_sw = _mx([lp + "ffn.ffn.w2.weight"])
                    blocks.append({
                        "kind": "mlp",
                        "ffn_norm": _get(lp + "ffn_norm.weight").to(dev, dtype=torch.float32),
                        "ffn_read": _get(lp + "ffn_connection.reader.read_logit").to(dev, dtype=torch.float32),
                        "ffn_write": _get(lp + "ffn_connection.writer.write_logit").to(dev, dtype=torch.float32),
                        "ffn_retain": _get(lp + "ffn_connection.writer.discount.retention_logit").to(dev, dtype=torch.float32),
                        "up_w": up_w, "up_s": up_s, "up_swiz": up_sw,
                        "down_w": dn_w, "down_s": dn_s, "down_swiz": dn_sw,
                    })
                    continue

                blk: dict = {
                    "kind": "gdp" if ch == "M" else "sdsa",
                    "attn_norm": _get(lp + "attention_norm.weight").to(dev, dtype=torch.float32),
                    "attn_read": _get(lp + "attention_connection.reader.read_logit").to(dev, dtype=torch.float32),
                    "attn_write": _get(lp + "attention_connection.writer.write_logit").to(dev, dtype=torch.float32),
                    "attn_retain": _get(lp + "attention_connection.writer.discount.retention_logit").to(dev, dtype=torch.float32),
                }
                if ch == "M":
                    blk["state_idx"] = gdp_idx
                    gdp_idx += 1
                    gi_w, gi_s, gi_sw = _mx([
                        lp + "attention.wq.weight", lp + "attention.wk.weight",
                        lp + "attention.wv.weight", lp + "attention.wo_gate.weight",
                    ], own=True)
                    go_w, go_s, go_sw = _mx([lp + "attention.wo.weight"], own=True)
                    blk.update({
                        "gdp_in_w": gi_w, "gdp_in_s": gi_s, "gdp_in_swiz": gi_sw,
                        "gdp_out_w": go_w, "gdp_out_s": go_s, "gdp_out_swiz": go_sw,
                        "gdp_ab": torch.cat([_get(lp + "attention.w_decay.weight"), _get(lp + "attention.w_beta.weight")], dim=0).to(dev, dtype=torch.bfloat16),
                        "gdp_conv": torch.cat([
                            _get(lp + "attention.q_conv1d.weight"),
                            _get(lp + "attention.k_conv1d.weight"),
                            _get(lp + "attention.v_conv1d.weight"),
                        ], dim=0).to(dev, dtype=torch.float32),
                        "gdp_a_log": _get(lp + "attention.decay.A_log").to(dev, dtype=torch.float32),
                        "gdp_dt_bias": _get(lp + "attention.decay.dt_bias").to(dev, dtype=torch.float32),
                        "gdp_norm": _get(lp + "attention.o_norm.weight").to(dev, dtype=torch.float32),
                    })
                else:
                    blk["state_idx"] = sdsa_idx
                    sdsa_idx += 1
                    blk["sdsa"] = _sdsa_dict(lp)

                if i in moe_sublayers:
                    blk["ffn_norm"] = _get(lp + "ffn_norm.weight").to(dev, dtype=torch.float32)
                    blk["ffn_read"] = _get(lp + "ffn_connection.reader.read_logit").to(dev, dtype=torch.float32)
                    blk["ffn_write"] = _get(lp + "ffn_connection.writer.write_logit").to(dev, dtype=torch.float32)
                    blk["ffn_retain"] = _get(lp + "ffn_connection.writer.discount.retention_logit").to(dev, dtype=torch.float32)
                    blk["moe"] = _moe_dict(lp, moe_idx, wide=True)
                    expert_bindings.append((moe_idx, lp))
                    moe_idx += 1
                blocks.append(blk)

            # Keep tok_embeddings.weight on CPU RAM (saves 1.61 GiB VRAM -> ~48 extra GPU expert slots/layer!)
            embed = _get("tok_embeddings.weight").to(dtype=torch.bfloat16).contiguous()
            lm_head = _mx(["output.weight"], own=True)
            out_norm = _get("norm.weight").to(dev, dtype=torch.float32)
            readout = _get("wide_residual_readout.read_logit").to(dev, dtype=torch.float32)

            if has_mtp:
                _check_cancel()
                if progress_cb:
                    progress_cb("weights", 0.85, "Loading MTP-3 dense block")
                eh_w, eh_s, eh_sw = _mx(["mtp_linear.weight"])
                mtp_blk = {
                    "enorm": _get("mtp_norm_e.weight").to(dev, dtype=torch.float32),
                    "hnorm": _get("mtp_norm_h.weight").to(dev, dtype=torch.float32),
                    "norm": _get("mtp_norm.weight").to(dev, dtype=torch.float32),
                    "eh_w": eh_w, "eh_s": eh_s, "eh_swiz": eh_sw,
                    "attn_norm": _get("mtp_layers.0.attention_norm.weight").to(dev, dtype=torch.float32),
                    "ffn_norm": _get("mtp_layers.0.ffn_norm.weight").to(dev, dtype=torch.float32),
                    "sdsa": _sdsa_dict("mtp_layers.0."),
                    "moe": _moe_dict("mtp_layers.0.", moe_idx, wide=False),
                }
                expert_bindings.append((moe_idx, "mtp_layers.0."))

            # Auto-size VRAM expert cache slots AFTER dense weights, embed, lm_head & MTP are resident!
            if dev.type == "cuda":
                torch.cuda.empty_cache()
                free_b, total_b = torch.cuda.mem_get_info(dev)
                used_b = total_b - free_b
                eff_ceil_b = int(min(guard.ceiling_gb, total_b / (1024**3) - guard.safety_gb) * 1024**3)
                room_b = max(0, min(free_b, eff_ceil_b - used_b) - int(3.0 * 1024**3))
                if expert_vram_gb is not None:
                    budget_b = min(room_b, int(expert_vram_gb * 1024**3))
                else:
                    budget_b = room_b
            else:
                budget_b = 0
            bpe = TieredExpertStore.bytes_per_expert(ff_exp, latent)
            slots = min(n_expert, budget_b // max(1, n_exp_layers * bpe)) if dev.type == "cuda" else n_expert
            if progress_cb:
                progress_cb("kv_cache", 0.92, f"Allocating TieredExpertStore ({slots}/{n_expert} slots/layer)")
            store = TieredExpertStore(n_exp_layers, n_expert, ff_exp, latent, slots_per_layer=slots, device=dev)
            # Zero-mmap direct-file load: S experts to VRAM, rest directly into pinned UVA RAM!
            for el_idx, el_prefix in expert_bindings:
                store.bind_raw_layer(el_idx, el_prefix, handles, wmap)

            if store.all_uva_ready():
                for rr in handles.values():
                    rr.close()
                handles.clear()
            else:
                # Re-open safetensors mmap handles only if some experts fell back from pinned UVA
                for rr in handles.values():
                    rr.close()
                handles = {sh: safe_open(str(p / sh), framework="pt", device="cpu") for sh in shards}
                store._mmap_handles = handles
                store._mmap_wmap = wmap
            dec = cls(blocks, store, embed, lm_head, out_norm, readout, cfg, mtp_block=mtp_blk, max_len=max_len, device=dev)
            guard.assert_no_spill("mistral5")
            return dec
        except Exception:
            for rr in handles.values():
                if hasattr(rr, "close"):
                    rr.close()
            handles.clear()
            release_gpu_objects(blocks, store, embed, lm_head, out_norm, readout, mtp_blk)
            raise


class Mistral5MTPRunner:
    """Exact MTP-3 speculative runner for Mistral 5 Nano 95B (0 mismatches vs plain decode)."""

    def __init__(self, dec: Mistral5Decoder, mtp_depth: int = 3):
        self.dec = dec
        self.mtp_depth = max(1, min(3, int(mtp_depth)))
        if dec.mtp_block is None:
            raise ValueError("Mistral5Decoder has no MTP block loaded")
        self._mtp_graph: torch.cuda.CUDAGraph | None = None
        if dec._use_uva_graphs:
            self._mtp_emb_buf: torch.Tensor | None = torch.zeros((1, dec.d), device=dec.dev, dtype=torch.bfloat16)
            self._mtp_h_in_buf: torch.Tensor | None = torch.zeros((1, dec.d), device=dec.dev, dtype=torch.bfloat16)
            self._mtp_pos_buf: torch.Tensor | None = torch.zeros((1,), device=dec.dev, dtype=torch.long)
            self._mtp_out_tok_buf: torch.Tensor | None = torch.zeros((1,), device=dec.dev, dtype=torch.long)
            self._mtp_out_h_buf: torch.Tensor | None = torch.zeros((1, dec.d), device=dec.dev, dtype=torch.bfloat16)
        else:
            self._mtp_emb_buf = None
            self._mtp_h_in_buf = None
            self._mtp_pos_buf = None
            self._mtp_out_tok_buf = None
            self._mtp_out_h_buf = None

    def _mtp_forward_from_emb(
        self,
        e: torch.Tensor,
        h_prev: torch.Tensor,
        pos_t: torch.Tensor,
        use_fast_causal: bool,
    ) -> torch.Tensor:
        """Run Mistral 5's built-in MTP SDSA+MoE block for any `T >= 1`."""
        dec = self.dec
        mt = dec.mtp_block
        T = e.shape[0]
        en = _rms_norm(e, mt["enorm"], dec.rms_eps)
        hn = _rms_norm(h_prev.view(T, dec.d), mt["hnorm"], dec.rms_eps)
        cat = torch.cat([en, hn], dim=-1)  # (T, 2D)
        x = w8_mxfp8(cat, mt["eh_w"], mt["eh_s"], mt.get("eh_swiz"))
        # SDSA attention with standard residual
        xa = _rms_norm(x, mt["attn_norm"], dec.rms_eps)
        ao = dec._run_sdsa(
            mt["sdsa"], xa, pos_t, dec.mtp_k, dec.mtp_v, dec.mtp_ik,
            use_fast_causal=use_fast_causal,
        )
        x = x + ao
        # MoE with standard residual
        xm = _rms_norm(x, mt["ffn_norm"], dec.rms_eps)
        sh_out, rt_out = dec._run_moe(mt["moe"], xm, xm, promote=False)
        x = x + sh_out + rt_out
        return _rms_norm(x, mt["norm"], dec.rms_eps)

    def _mtp_step(self, tok_id: int, h_prev: torch.Tensor, pos: int) -> tuple[int, torch.Tensor]:
        """Run 1 step of Mistral 5's built-in MTP SDSA+MoE block."""
        dev = self.dec.dev
        tok_t = torch.tensor([tok_id], device=dev, dtype=torch.long)
        pos_t = torch.tensor([pos], device=dev, dtype=torch.long)
        e = self.dec._lookup_embed(tok_t)  # (1, D)
        out_h = self._mtp_forward_from_emb(
            e, h_prev, pos_t, use_fast_causal=(pos + 1 <= self.dec.idx_topk),
        )
        lg = self.dec.apply_lm_head(out_h)
        nxt = int(self.dec.greedy(lg).item())
        return nxt, out_h

    def _mtp_prefill(self, p_ids: torch.Tensor, h_p: torch.Tensor) -> None:
        """Populate MTP KV cache for prompt positions `0 .. P-2` in a single batched pass."""
        P = int(p_ids.shape[0])
        if P <= 1:
            return
        dec = self.dec
        e = dec._lookup_embed(p_ids[1:])
        pos_m = torch.arange(P - 1, device=dec.dev, dtype=torch.long)
        self._mtp_forward_from_emb(e, h_p[:-1], pos_m, use_fast_causal=False)

    def _capture_mtp_graph(self) -> None:
        """CUDA-graph the 1-token MTP draft step (static buffers, zero Python/allocator overhead)."""
        dec = self.dec
        if self._mtp_graph is not None or not dec._use_uva_graphs:
            return
        # Save live slot-0 KV & expert freq row across warmup + capture
        sk = dec.mtp_k[0:1].clone()
        sv = dec.mtp_v[0:1].clone()
        sik = dec.mtp_ik[0:1].clone()
        el_idx = dec.mtp_block["moe"]["expert_layer_idx"]
        sfreq = dec._expert_freq[el_idx].clone()
        self._mtp_emb_buf.zero_()
        self._mtp_h_in_buf.zero_()
        self._mtp_pos_buf.zero_()

        def _body():
            out_h = self._mtp_forward_from_emb(
                self._mtp_emb_buf, self._mtp_h_in_buf, self._mtp_pos_buf, use_fast_causal=True,
            )
            lg = dec.apply_lm_head(out_h)
            self._mtp_out_tok_buf.copy_(dec.greedy(lg))
            self._mtp_out_h_buf.copy_(out_h)

        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(2):
                _body()
        torch.cuda.current_stream().wait_stream(warm)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _body()
        dec.mtp_k[0:1].copy_(sk)
        dec.mtp_v[0:1].copy_(sv)
        dec.mtp_ik[0:1].copy_(sik)
        dec._expert_freq[el_idx].copy_(sfreq)
        self._mtp_graph = g

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: list[int] | torch.Tensor,
        max_new_tokens: int = 128,
        on_token: Callable[[int], None] | None = None,
        use_cuda_graphs: bool = True,
        auto_promote: bool = True,
        stop_tokens: set[int] | None = None,
        stop_event: threading.Event | None = None,
    ) -> tuple[list[int], dict]:
        import time as _time

        dec = self.dec
        use_g = bool(use_cuda_graphs and dec._use_uva_graphs and self.mtp_depth == 3)
        use_mtp_g = bool(use_cuda_graphs and dec._use_uva_graphs)
        if use_g:
            dec._capture_step_graph(4)
        if use_mtp_g:
            self._capture_mtp_graph()
        p_ids = torch.tensor(prompt_ids, device=dec.dev, dtype=torch.long) if isinstance(prompt_ids, list) else prompt_ids.to(dec.dev, dtype=torch.long)
        P = int(p_ids.shape[0])
        dec.clear_kv()
        t_pre0 = _time.perf_counter()
        pos_p = torch.arange(P, device=dec.dev, dtype=torch.long)
        logits, h_p = dec.forward_tokens(p_ids, pos_p)
        if P > 1:
            self._mtp_prefill(p_ids, h_p)
        swaps = dec.maybe_promote_hot_experts(min_hit_rate=0.88) if (auto_promote and dec._use_uva_graphs) else 0
        first = int(dec.greedy(logits[-1:]).item())
        prefill_s = _time.perf_counter() - t_pre0
        out = [first]
        if on_token is not None:
            on_token(first)
        if max_new_tokens <= 1 or (stop_tokens and first in stop_tokens) or (stop_event is not None and stop_event.is_set()):
            return out, {
                "rounds": 0, "accepted": 0, "drafted": 0, "accept_rate": 0.0,
                "prefill_s": prefill_s, "decode_s": 0.0,
                "draft_graphed": bool(self._mtp_graph is not None and use_mtp_g),
                "promoted_swaps": swaps,
            }

        t_dec0 = _time.perf_counter()
        pos = P
        cur_tok = first
        cur_h = h_p[-1:]  # (1, D)
        rounds = 0
        accepted_total = 0
        drafted_total = 0
        stopped = False

        while len(out) < max_new_tokens and not stopped:
            if (stop_event is not None and stop_event.is_set()) or (pos + self.mtp_depth + 1 > dec.max_len):
                break
            # 1. Draft `mtp_depth` tokens (CUDA-graphed when pos+j <= idx_topk!)
            drafts: list[int] = []
            d_tok = cur_tok
            d_h = cur_h
            for j in range(self.mtp_depth):
                m_pos = pos + j - 1
                if use_mtp_g and self._mtp_graph is not None and (m_pos + 1) <= dec.idx_topk:
                    self._mtp_emb_buf.copy_(dec._lookup_embed(torch.tensor([d_tok], dtype=torch.long)))
                    self._mtp_h_in_buf.copy_(d_h)
                    self._mtp_pos_buf[0] = m_pos
                    self._mtp_graph.replay()
                    nxt_d = int(self._mtp_out_tok_buf[0].item())
                    d_h = self._mtp_out_h_buf
                else:
                    nxt_d, d_h = self._mtp_step(d_tok, d_h, m_pos)
                drafts.append(nxt_d)
                d_tok = nxt_d

            # 2. Save GDP state before verify only for eager fallback (graph path uses O(1) _gdp_hist!)
            saved_gdp = None if use_g else dec.gdp_state.clone()
            saved_conv = None if use_g else dec.gdp_conv_state.clone()

            # 3. Verify [cur_tok, drafts...] in ONE target pass (CUDA-graphed when pos+4 <= topk!)
            k = len(drafts)
            v_list = [cur_tok] + drafts
            if use_g and (pos + k + 1) <= dec.idx_topk:
                dec._emb_buf[: k + 1].copy_(dec._lookup_embed(torch.tensor(v_list, dtype=torch.long)))
                dec._pos_buf[: k + 1].copy_(torch.arange(pos, pos + k + 1, device=dec.dev, dtype=torch.long))
                dec._m4_graph.replay()
                tgt_toks = dec._out_tok_buf[: k + 1].tolist()
                h_v = dec._out_h_buf[: k + 1].clone()
            else:
                v_toks = torch.tensor(v_list, device=dec.dev, dtype=torch.long)
                v_pos = torch.arange(pos, pos + k + 1, device=dec.dev, dtype=torch.long)
                lg_v, h_v = dec.forward_tokens(v_toks, v_pos, use_fast_causal=(pos + k + 1 <= dec.idx_topk))
                tgt_toks = dec.greedy(lg_v).tolist()

            n_acc = 0
            for j in range(k):
                if drafts[j] == tgt_toks[j]:
                    n_acc += 1
                else:
                    break

            n_emit = min(n_acc + 1, max_new_tokens - len(out))
            for j in range(n_emit):
                tok = tgt_toks[j]
                out.append(tok)
                if on_token is not None:
                    on_token(tok)
                if stop_tokens and tok in stop_tokens:
                    stopped = True
                    break

            rounds += 1
            accepted_total += n_acc
            drafted_total += k
            if stopped:
                break

            # Roll back GDP/conv state in O(1) from _gdp_hist snapshot when using M=4 graph!
            if n_acc < k:
                if use_g and (pos + k + 1) <= dec.idx_topk:
                    dec.gdp_state.copy_(dec._gdp_hist[:, n_acc])
                    dec.gdp_conv_state.copy_(dec._conv_hist[:, n_acc])
                    cur_h = h_v[n_acc : n_acc + 1]
                else:
                    dec.gdp_state.copy_(saved_gdp)
                    dec.gdp_conv_state.copy_(saved_conv)
                    acc_toks = torch.tensor([cur_tok] + drafts[:n_acc], device=dec.dev, dtype=torch.long)
                    acc_pos = torch.arange(pos, pos + n_acc + 1, device=dec.dev, dtype=torch.long)
                    _, h_acc = dec.forward_tokens(acc_toks, acc_pos, use_fast_causal=(pos + n_acc + 1 <= dec.idx_topk))
                    cur_h = h_acc[-1:]
            else:
                cur_h = h_v[-1:]

            pos += n_acc + 1
            cur_tok = tgt_toks[n_acc]

        decode_s = _time.perf_counter() - t_dec0
        hit_rate = dec.expert_store.vram_hit_rate_from_freq(dec._expert_freq) if dec._use_uva_graphs else 1.0
        stats = {
            "rounds": rounds,
            "accepted": accepted_total,
            "drafted": drafted_total,
            "accept_rate": round(accepted_total / max(1, drafted_total), 4),
            "avg_tokens_per_round": round((accepted_total + rounds) / max(1, rounds), 2),
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "draft_graphed": bool(self._mtp_graph is not None and use_mtp_g),
            "promoted_swaps": swaps,
            "vram_hit_rate": round(hit_rate, 4),
        }
        return out, stats
