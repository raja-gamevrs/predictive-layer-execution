"""Native Blackwell (NVFP4 + MXFP8) CUDA-graph-safe decoder for Thinking Machines Inkling 2 Mini.

Supports:
  - Native checkpoints (NVFP4 layers 0..19, MXFP8 layers 20..23) OR unquantized/synthetic HF models for tests
  - 3x unrolled looped core (layers 6..17 x 3 passes = 48 effective layers) with Attention Residuals
  - Speculative multi-token verification (2 <= M <= 16) with rollback-safe 4-tap static/dynamic SConv & sliding rings
  - Hybrid 40 sliding ring caches (W=1024) + 8 full KVStore layers (bf16 / int8 / int4) with fast long prefill
  - Zero-copy target hidden-state taps at `target_layer_ids` ([5, 23, 41, 48]) for DSpark Markov drafting
  - VRAMGuard hard 30.0 GiB ceiling on RTX 5090 (vision weights skipped by default for text-only inference)
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F

from radan_engine.inkling2_kernels import (
    dynamic_sconv_forward,
    inkling_attn_res,
    inkling_full_kvstore_attn,
    inkling_k_l2_clip,
    inkling_scaled_l2_clip,
    inkling_sliding_attn,
    static_sconv_forward,
    unweighted_rms_norm_f32,
)
from radan_engine.kernels import rms_norm_f32
from radan_engine.kv import KVStore
from radan_engine.moe import moe_mxfp8, moe_nvfp4
from radan_engine.vram import VRAMGuard, estimate_kv_bytes


# ---- Direct safetensors selective loader (avoids loading model.visual.*) ---------------------------

_ST_DTYPE = {
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "I32": torch.int32,
    "I64": torch.int64,
    "U8": torch.uint8,
    "I8": torch.int8,
    "F8_E4M3": torch.float8_e4m3fn,
}


def _iter_safetensors_filtered(path: Path, prefix: str = "model.llm.", device: str = "cuda"):
    """Stream tensors matching `prefix` from safetensors without materializing excluded vision tensors."""
    raw_file = path
    with open(raw_file, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len))
        data_start = 8 + hdr_len
        for key, info in header.items():
            if key == "__metadata__" or not key.startswith(prefix):
                continue
            off0, off1 = info["data_offsets"]
            dtype = _ST_DTYPE[info["dtype"]]
            shape = info["shape"]
            f.seek(data_start + off0)
            buf = bytearray(off1 - off0)
            mv = memoryview(buf)
            read_total = 0
            while read_total < len(buf):
                n = f.readinto(mv[read_total:])
                if not n:
                    break
                read_total += n
            t = torch.frombuffer(buf, dtype=dtype).reshape(shape).to(device)
            yield key, t


@dataclass
class _LayerWeights:
    layer_idx: int
    is_sliding: bool
    is_loop: bool
    is_boundary: bool
    # Attention projections: fused [Q, R, Gate, Sink] (+ [K, V] when single-norm non-loop sliding)
    w_qrgs: torch.Tensor
    w_qkrvgs: torch.Tensor | None
    w_k_dyn: torch.Tensor | None      # fused [wk_dv; k_sconv.weight_proj] for full layers
    w_v_dyn: torch.Tensor | None      # fused [wv_dv; v_sconv.weight_proj] for full layers
    w_k: torch.Tensor | None          # standalone wk_dv for loop sliding layers
    w_v: torch.Tensor | None          # standalone wv_dv for loop sliding layers
    wo_ud: torch.Tensor
    q_clip_scale: torch.Tensor        # (H, HD)
    rel_clip_scale: torch.Tensor      # (H, D_REL)
    rel_proj: torch.Tensor            # (D_REL, rel_extent)
    # Norms (BF16)
    attn_norm: torch.Tensor | None
    q_in_norm: torch.Tensor | None
    k_in_norm: torch.Tensor | None
    v_in_norm: torch.Tensor | None
    mlp_norm: torch.Tensor
    # SConv weights (FP32)
    k_sconv_w: torch.Tensor           # (4, C_kv) static ordered [t-3..t] OR dyn [4, C_kv] lag0..3
    v_sconv_w: torch.Tensor
    attn_sconv_w: torch.Tensor        # (4, H) static ordered [t-3..t]
    mlp_sconv_w: torch.Tensor         # (4, H) static ordered [t-3..t]
    # AttnRes queries (FP32)
    attn_res_q: torch.Tensor | None   # (H,) or (3, H)
    mlp_res_q: torch.Tensor           # (H,)
    # Loop controllers (optional, 4 gates: q, k, v, mlp)
    ctrl_down: list[torch.Tensor] | None     # 4 x BF16 (64, 4608)
    ctrl_forget: list[torch.Tensor] | None   # 4 x F32 (2304, 64)
    ctrl_gain: list[torch.Tensor] | None     # 4 x F32 (2304, 64)
    # MoE router + experts
    router_w: torch.Tensor            # F32 (E, H)
    router_b: torch.Tensor            # F32 (E,)
    moe_fmt: str                      # "nvfp4" | "mxfp8" | "bf16"
    w13_w: torch.Tensor
    w13_s: torch.Tensor | None = None
    w13_amax: torch.Tensor | None = None
    w13_denom: torch.Tensor | None = None
    w2_w: torch.Tensor | None = None
    w2_s: torch.Tensor | None = None
    w2_amax: torch.Tensor | None = None
    w2_denom: torch.Tensor | None = None


class Inkling2LoopedDecoder:
    """Fast native Blackwell NVFP4/MXFP8 decoder for Inkling 2 Mini."""

    def __init__(self, config: dict, device: str = "cuda", max_context: int = 4096,
                 kv_mode: str = "bf16", ring_extra: int = 32,
                 guard: VRAMGuard | None = None):
        self.dev = torch.device(device)
        self.config = config
        tc = config.get("text_config", config)
        self.tc = tc
        self.H = int(tc["hidden_size"])
        self.n_layers = int(tc["num_hidden_layers"])
        self.n_heads = int(tc["num_attention_heads"])
        self.n_kv_heads = int(tc["num_key_value_heads"])
        self.hd = int(tc["head_dim"])
        self.d_rel = int(tc.get("d_rel", 16))
        self.rel_extent = int(tc.get("rel_extent", 1024))
        self.window = int(tc.get("sliding_window_size", 1024))
        self.ring_cap = self.window + ring_extra
        self.eps = float(tc.get("rms_norm_eps", 1e-6))
        self.qk_clip = float(tc.get("qk_l2_clip_threshold", 22.627416997969522))
        self.rel_clip = float(tc.get("rel_l2_clip_threshold", 8.0))
        self.log_floor = float(tc.get("log_scaling_n_floor", 8192))
        self.log_alpha = float(tc.get("log_scaling_alpha", 0.1))
        self.bsize = int(tc.get("n_layers_per_attn_res_block", 6))
        self.n_experts = int(tc.get("n_routed_experts", 128))
        self.topk = int(tc.get("num_experts_per_tok", 8))
        self.I = int(tc.get("intermediate_size", tc.get("moe_intermediate_size", 1152)))
        self.gate_cap = float(tc.get("mlp_gate_softcap", 4.0))
        self.up_cap = float(tc.get("mlp_up_softcap", 25.0))
        self.route_scale = float(tc.get("route_scale", 8.0))
        self.logit_cap = float(tc.get("final_logit_softcapping", 30.0))
        self.vocab_padded = int(tc["vocab_size"])
        self.vocab_unpadded = int(tc.get("unpadded_vocab_size", self.vocab_padded))
        self.eos_token_id = int(config.get("eos_token_id", tc.get("eos_token_id", 200006)))

        lc = tc.get("loop_config", {})
        self.core_start = int(lc.get("core_start", tc.get("loop_layer_index_start", 6)))
        self.core_end = int(lc.get("core_end", tc.get("loop_layer_index_end", 18)))
        self.num_passes = int(lc.get("num_passes", tc.get("loop_num_passes", 3)))
        self.num_loop = self.core_end - self.core_start
        self.total_eff_layers = self.n_layers + (self.num_passes - 1) * self.num_loop

        local_ids = tc.get("local_layer_ids")
        if local_ids is not None:
            local_set = set(int(i) for i in local_ids)
            self.is_sliding_layer = [i in local_set for i in range(self.n_layers)]
        else:
            ltypes = tc.get("layer_types") or [
                "hybrid" if (i + 1) % self.bsize == 0 else "hybrid_sliding" for i in range(self.n_layers)
            ]
            self.is_sliding_layer = [t == "hybrid_sliding" for t in ltypes]

        # Schedule of (phys_layer, eff_idx, pass_idx, loop_rel_idx)
        self.schedule: list[tuple[int, int, int, int]] = []
        eff = 0
        for lid in range(self.core_start):
            self.schedule.append((lid, eff, -1, -1))
            eff += 1
        for p in range(self.num_passes):
            for idx_in_loop, lid in enumerate(range(self.core_start, self.core_end)):
                self.schedule.append((lid, eff, p, idx_in_loop))
                eff += 1
        for lid in range(self.core_end, self.n_layers):
            self.schedule.append((lid, eff, -1, -1))
            eff += 1
        assert eff == self.total_eff_layers

        # Map physical+pass to sliding ring slot vs full KVStore slot
        self.is_sliding_eff = [self.is_sliding_layer[s[0]] for s in self.schedule]
        self.sliding_slots: dict[int, int] = {}
        self.full_slots: dict[int, int] = {}
        ns, nf = 0, 0
        for e_idx, is_s in enumerate(self.is_sliding_eff):
            if is_s:
                self.sliding_slots[e_idx] = ns
                ns += 1
            else:
                self.full_slots[e_idx] = nf
                nf += 1
        self.n_sliding_eff = ns
        self.n_full_eff = nf

        self.kv_mode = kv_mode
        self.max_len = int(max_context)
        self.guard = guard or VRAMGuard()

        # Model parameters populated by loader
        self.embed_w: torch.Tensor
        self.embed_norm_w: torch.Tensor
        self.norm_w: torch.Tensor
        self.lm_head_w: torch.Tensor
        self.final_res_q: torch.Tensor
        self.msg_queries: torch.Tensor   # F32 (num_loop, 4, H)
        self.layers: list[_LayerWeights] = []

        # Taps for DSpark (`mtp.safetensors` target_layer_ids = [5, 23, 41, 48] = 1-based layer outputs;
        # `tap_steps` holds 0-based effective layer step indices `(tap_id - 1)` after mlp+conv+res!)
        mtp_cfg = config.get("mtp_config", {})
        self.tap_layer_ids = list(mtp_cfg.get("target_layer_ids", [5, 23, 41, 48]))
        self.tap_max_tokens = 16
        self.tap_buf = torch.zeros((self.tap_max_tokens, len(self.tap_layer_ids), self.H),
                                   device=self.dev, dtype=torch.bfloat16)
        self._capture_taps_next = False

        # Runtime caches
        self._alloc_caches(max_context, kv_mode)
        self.pos = 0
        self._pos_gpu = torch.zeros((), dtype=torch.long, device=self.dev)
        self._prefill_full_k: list[torch.Tensor] | None = None
        self._prefill_full_v: list[torch.Tensor] | None = None
        self._step_cache: dict = {}

    def _alloc_caches(self, max_context: int, kv_mode: str):
        kv_dim = self.n_kv_heads * self.hd
        need_kv = estimate_kv_bytes(self.n_full_eff, self.n_kv_heads, self.hd, max_context, kv_mode)
        need_ring = self.n_sliding_eff * 2 * self.ring_cap * kv_dim * 2
        need_conv = self.total_eff_layers * (2 * kv_dim + 2 * self.H) * 3 * 4
        self.guard.check_fit(need_kv + need_ring + need_conv, label=f"inkling2 kv max_len={max_context} ({kv_mode})")

        self.kv_store = KVStore(self.n_full_eff, self.n_kv_heads, max_context, self.hd, kv_mode, self.dev)
        self.ring_k = torch.zeros((self.n_sliding_eff, self.ring_cap, self.n_kv_heads, self.hd),
                                  device=self.dev, dtype=torch.bfloat16)
        self.ring_v = torch.zeros((self.n_sliding_eff, self.ring_cap, self.n_kv_heads, self.hd),
                                  device=self.dev, dtype=torch.bfloat16)
        # Conv states: 0=k_sconv (C=kv_dim), 1=v_sconv (C=kv_dim), 2=attn_sconv (C=H), 3=mlp_sconv (C=H)
        self.conv_kv = torch.zeros((self.total_eff_layers, 2, 3, kv_dim), device=self.dev, dtype=torch.float32)
        self.conv_hid = torch.zeros((self.total_eff_layers, 2, 3, self.H), device=self.dev, dtype=torch.float32)
        # Candidate buffers for speculative verify rollback (M_max = 16)
        self._cand_kv = torch.zeros((self.total_eff_layers, 2, 16, kv_dim), device=self.dev, dtype=torch.float32)
        self._cand_hid = torch.zeros((self.total_eff_layers, 2, 16, self.H), device=self.dev, dtype=torch.float32)
        self._cand_M = 0

    def set_max_len(self, max_context: int, kv_mode: str | None = None):
        mode = self.kv_mode if kv_mode is None else kv_mode
        if max_context == self.max_len and mode == self.kv_mode:
            return
        cur_b = estimate_kv_bytes(self.n_full_eff, self.n_kv_heads, self.hd, self.max_len, self.kv_mode)
        new_b = estimate_kv_bytes(self.n_full_eff, self.n_kv_heads, self.hd, max_context, mode)
        self.guard.check_fit(max(0, new_b - cur_b), label=f"inkling2 resize={max_context}")
        self.kv_store = None
        torch.cuda.empty_cache()
        self.kv_store = KVStore(self.n_full_eff, self.n_kv_heads, max_context, self.hd, mode, self.dev)
        self.max_len = max_context
        self.kv_mode = mode
        self._step_cache.clear()
        self.reset()

    def reset(self):
        self.pos = 0
        self._pos_gpu.zero_()
        self.ring_k.zero_()
        self.ring_v.zero_()
        self.conv_kv.zero_()
        self.conv_hid.zero_()
        self._cand_M = 0

    def snapshot(self):
        return {
            "pos": int(self.pos),
            "conv_kv": self.conv_kv.clone(),
            "conv_hid": self.conv_hid.clone(),
        }

    def restore(self, snap):
        self.pos = int(snap["pos"])
        self._pos_gpu.fill_(self.pos)
        self.conv_kv.copy_(snap["conv_kv"])
        self.conv_hid.copy_(snap["conv_hid"])

    def commit_linear(self, n_accept: int | torch.Tensor):
        """Advance committed position and shift conv_kv / conv_hid states after `n_accept` verified tokens."""
        # Full & sliding KV caches were written at [pos .. pos+M) without overwriting committed history
        # (sliding ring_cap >= window + 32 preserves [pos-window+1 .. pos)). Only conv states + pos advance!
        n = n_accept
        if isinstance(n, int):
            self.pos += n
            self._pos_gpu.fill_(self.pos)
            if n <= 0:
                return
            if n >= 3:
                self.conv_kv.copy_(self._cand_kv[:, :, n - 3 : n])
                self.conv_hid.copy_(self._cand_hid[:, :, n - 3 : n])
            else:
                k = 3 - n
                self.conv_kv[:, :, :k].copy_(self.conv_kv[:, :, n:].clone())
                self.conv_kv[:, :, k:].copy_(self._cand_kv[:, :, :n])
                self.conv_hid[:, :, :k].copy_(self.conv_hid[:, :, n:].clone())
                self.conv_hid[:, :, k:].copy_(self._cand_hid[:, :, :n])
        else:
            # Tensor `n_accept` for CUDA-graph-safe runner
            self._pos_gpu.add_(n)
            cat_kv = torch.cat([self.conv_kv, self._cand_kv], dim=2)    # (L, 2, 19, C)
            cat_hid = torch.cat([self.conv_hid, self._cand_hid], dim=2) # (L, 2, 19, H)
            idx = n.to(torch.long).view(1, 1, 1, 1) + torch.arange(3, device=self.dev, dtype=torch.long).view(1, 1, 3, 1)
            self.conv_kv.copy_(cat_kv.gather(2, idx.expand(cat_kv.shape[0], 2, 3, cat_kv.shape[-1])))
            self.conv_hid.copy_(cat_hid.gather(2, idx.expand(cat_hid.shape[0], 2, 3, cat_hid.shape[-1])))

    # ---- Construction from pretrained directory & from synthetic HF model --------------------------

    @classmethod
    def from_pretrained(
        cls,
        path: str,
        max_context: int = 4096,
        kv_mode: str = "bf16",
        device: str = "cuda",
        vram_ceiling_gb: float = 30.0,
    ) -> "Inkling2LoopedDecoder":
        root = Path(path)
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        guard = VRAMGuard(ceiling_gb=vram_ceiling_gb)
        guard.snapshot("inkling2_load")
        dec = cls(config, device=device, max_context=max_context, kv_mode=kv_mode, guard=guard)

        # Stream safetensors skipping model.visual.* to save 0.64 GB VRAM
        raw: dict[str, torch.Tensor] = {}
        st_files = sorted(root.glob("model*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"no model*.safetensors found in {path}")
        for st in st_files:
            for k, v in _iter_safetensors_filtered(st, prefix="model.llm.", device=device):
                raw[k] = v

        def take(key: str) -> torch.Tensor:
            return raw.pop(f"model.llm.{key}")

        dec.embed_w = take("embed.weight").to(torch.bfloat16)
        dec.embed_norm_w = take("embed_norm.weight").to(torch.bfloat16)
        dec.norm_w = take("norm.weight").to(torch.bfloat16)
        dec.lm_head_w = take("unembed.weight")[:dec.vocab_unpadded].to(torch.bfloat16).contiguous()
        dec.final_res_q = take("attn_res.output_query").float()

        # Message queries: merge middle_cycle_cross_pass_queries (2*num_loop, H) & *_kv_queries (2*num_loop, H)
        mq = take("middle_cycle_cross_pass_queries").float().unflatten(0, (dec.num_loop, 2))
        mkvq = take("middle_cycle_cross_pass_kv_queries").float().unflatten(0, (dec.num_loop, 2))
        dec.msg_queries = torch.cat([mq[:, :1], mkvq, mq[:, 1:]], dim=1).contiguous()  # (num_loop, 4, H)

        dec.layers = []
        for lid in range(dec.n_layers):
            p = f"layers.{lid}"
            is_s = dec.is_sliding_layer[lid]
            is_loop = dec.core_start <= lid < dec.core_end
            is_b = (lid % dec.bsize) == 0

            wq = take(f"{p}.attn.wq_du.weight").to(torch.bfloat16)
            wk = take(f"{p}.attn.wk_dv.weight").to(torch.bfloat16)
            wv = take(f"{p}.attn.wv_dv.weight").to(torch.bfloat16)
            wr = take(f"{p}.attn.wr_du.weight").to(torch.bfloat16)
            wgate = take(f"{p}.attn.gate_attn.weight").to(torch.bfloat16)
            wsink = take(f"{p}.attn.attn_sink_proj.weight").to(torch.bfloat16)
            wo = take(f"{p}.attn.wo_ud.weight").to(torch.bfloat16)

            w_qrgs = torch.cat([wq, wr, wgate, wsink], dim=0).contiguous()
            w_qkrvgs = None
            w_k_dyn = None
            w_v_dyn = None
            w_k = None
            w_v = None
            if is_s:
                if not is_loop:
                    w_qkrvgs = torch.cat([wq, wk, wv, wr, wgate, wsink], dim=0).contiguous()
                else:
                    w_k = wk.contiguous()
                    w_v = wv.contiguous()
                k_sw = take(f"{p}.attn.k_sconv.weight").squeeze(1).T.float().contiguous()  # (4, C_kv) [t-3..t]
                v_sw = take(f"{p}.attn.v_sconv.weight").squeeze(1).T.float().contiguous()
                attn_norm = take(f"{p}.attn_norm.weight").to(torch.bfloat16)
                q_in_norm = k_in_norm = v_in_norm = None
            else:
                k_sw = take(f"{p}.attn.k_sconv.static_w").float().contiguous()   # (4, C_kv) [lag0..lag3]
                v_sw = take(f"{p}.attn.v_sconv.static_w").float().contiguous()
                kp = take(f"{p}.attn.k_sconv.weight_proj.weight").to(torch.bfloat16) if f"model.llm.{p}.attn.k_sconv.weight_proj.weight" in raw else take(f"{p}.attn.k_sconv.weight_proj").to(torch.bfloat16)
                vp = take(f"{p}.attn.v_sconv.weight_proj.weight").to(torch.bfloat16) if f"model.llm.{p}.attn.v_sconv.weight_proj.weight" in raw else take(f"{p}.attn.v_sconv.weight_proj").to(torch.bfloat16)
                w_k_dyn = torch.cat([wk, kp], dim=0).contiguous()
                w_v_dyn = torch.cat([wv, vp], dim=0).contiguous()
                q_in_norm = take(f"{p}.q_input_norm.weight").to(torch.bfloat16)
                k_in_norm = take(f"{p}.k_input_norm.weight").to(torch.bfloat16)
                v_in_norm = take(f"{p}.v_input_norm.weight").to(torch.bfloat16)
                attn_norm = None

            q_clip = take(f"{p}.attn.q_l2_clip.scale").float().contiguous()
            rel_clip = take(f"{p}.attn.rel_l2_clip.scale").float().contiguous()
            rel_proj = take(f"{p}.attn.rel_logits_proj.proj").to(torch.bfloat16).contiguous()

            attn_sw = take(f"{p}.attn_sconv.weight").squeeze(1).T.float().contiguous()
            mlp_sw = take(f"{p}.mlp_sconv.weight").squeeze(1).T.float().contiguous()
            mlp_norm = take(f"{p}.mlp_norm.weight").to(torch.bfloat16)

            attn_res_q = take(f"attn_res.attn_queries.{lid - 1}").float() if lid > 0 else None
            mlp_res_q = take(f"attn_res.mlp_queries.{lid}").float()

            ctrl_down = ctrl_forget = ctrl_gain = None
            if is_loop:
                ctrl_down, ctrl_forget, ctrl_gain = [], [], []
                for name in ("attn", "k", "v", "mlp"):
                    ctrl_down.append(take(f"{p}.controllers.{name}.down_weight").to(torch.bfloat16).contiguous())
                    ctrl_forget.append(take(f"{p}.controllers.{name}.forget_weight").float().contiguous())
                    ctrl_gain.append(take(f"{p}.controllers.{name}.gain_weight").float().contiguous())

            router_w = take(f"{p}.mlp.gate.weight").float().contiguous()
            router_b = take(f"{p}.mlp.gate.bias").float().contiguous()

            w13_w = take(f"{p}.mlp.experts.w13_weight").contiguous()
            w13_s = take(f"{p}.mlp.experts.w13_weight_scale").contiguous()
            w2_w = take(f"{p}.mlp.experts.w2_weight").contiguous()
            w2_s = take(f"{p}.mlp.experts.w2_weight_scale").contiguous()
            amax_k = f"model.llm.{p}.mlp.experts.w13_weight_amax"
            if amax_k in raw:
                moe_fmt = "nvfp4"
                w13_am = take(f"{p}.mlp.experts.w13_weight_amax").float().contiguous()
                w13_dn = take(f"{p}.mlp.experts.w13_weight_outer_scale_denominator").float().contiguous()
                w2_am = take(f"{p}.mlp.experts.w2_weight_amax").float().contiguous()
                w2_dn = take(f"{p}.mlp.experts.w2_weight_outer_scale_denominator").float().contiguous()
            else:
                moe_fmt = "mxfp8"
                w13_am = w13_dn = w2_am = w2_dn = None

            dec.layers.append(_LayerWeights(
                layer_idx=lid, is_sliding=is_s, is_loop=is_loop, is_boundary=is_b,
                w_qrgs=w_qrgs, w_qkrvgs=w_qkrvgs, w_k_dyn=w_k_dyn, w_v_dyn=w_v_dyn,
                w_k=w_k, w_v=w_v, wo_ud=wo,
                q_clip_scale=q_clip, rel_clip_scale=rel_clip, rel_proj=rel_proj,
                attn_norm=attn_norm, q_in_norm=q_in_norm, k_in_norm=k_in_norm, v_in_norm=v_in_norm,
                mlp_norm=mlp_norm,
                k_sconv_w=k_sw, v_sconv_w=v_sw, attn_sconv_w=attn_sw, mlp_sconv_w=mlp_sw,
                attn_res_q=attn_res_q, mlp_res_q=mlp_res_q,
                ctrl_down=ctrl_down, ctrl_forget=ctrl_forget, ctrl_gain=ctrl_gain,
                router_w=router_w, router_b=router_b, moe_fmt=moe_fmt,
                w13_w=w13_w, w13_s=w13_s, w13_amax=w13_am, w13_denom=w13_dn,
                w2_w=w2_w, w2_s=w2_s, w2_amax=w2_am, w2_denom=w2_dn,
            ))

        guard.assert_no_spill("inkling2_load")
        return dec

    @classmethod
    def from_hf(
        cls,
        hf_model,
        max_context: int = 512,
        kv_mode: str = "bf16",
        device: str = "cuda",
        expert_quant: str | None = None,
    ) -> "Inkling2LoopedDecoder":
        """Build `Inkling2LoopedDecoder` directly from an in-memory HF `Inkling2LoopForCausalLM` (for tests)."""
        cfg_dict = hf_model.config.to_dict() if hasattr(hf_model.config, "to_dict") else dict(hf_model.config)
        dec = cls(cfg_dict, device=device, max_context=max_context, kv_mode=kv_mode, guard=VRAMGuard(ceiling_gb=31.0))
        m = hf_model.model if hasattr(hf_model, "model") else hf_model

        dec.embed_w = m.embed_tokens.weight.detach().to(device, torch.bfloat16)
        dec.embed_norm_w = m.embed_tokens.embed_norm.weight.detach().to(device, torch.bfloat16)
        dec.norm_w = m.norm.weight.detach().to(device, torch.bfloat16)
        dec.lm_head_w = hf_model.lm_head.weight.detach()[:dec.vocab_unpadded].to(device, torch.bfloat16).contiguous()
        dec.final_res_q = m.final_input.query.detach().to(device, torch.float32)
        dec.msg_queries = m.message_input.query.detach().to(device, torch.float32).contiguous()

        dec.layers = []
        for lid, lyr in enumerate(m.layers):
            is_s = dec.is_sliding_layer[lid]
            is_loop = dec.core_start <= lid < dec.core_end
            is_b = (lid % dec.bsize) == 0

            attn = lyr.self_attn
            wq = attn.q_proj.linear.weight.detach().to(device, torch.bfloat16)
            wk = attn.k_proj.linear.weight.detach().to(device, torch.bfloat16)
            wv = attn.v_proj.linear.weight.detach().to(device, torch.bfloat16)
            wr = attn.relative_position_bias.linear.weight.detach().to(device, torch.bfloat16)
            wgate = attn.o_proj.gate_proj.weight.detach().to(device, torch.bfloat16)
            wsink = attn.sink_proj.weight.detach().to(device, torch.bfloat16)
            wo = attn.o_proj.linear.weight.detach().to(device, torch.bfloat16)

            w_qrgs = torch.cat([wq, wr, wgate, wsink], dim=0).contiguous()
            w_qkrvgs = w_k_dyn = w_v_dyn = w_k = w_v = None
            if is_s:
                if not is_loop:
                    w_qkrvgs = torch.cat([wq, wk, wv, wr, wgate, wsink], dim=0).contiguous()
                else:
                    w_k = wk.contiguous()
                    w_v = wv.contiguous()
                k_sw = attn.k_proj.sconv.conv1d.weight.detach().squeeze(1).T.to(device, torch.float32).contiguous()
                v_sw = attn.v_proj.sconv.conv1d.weight.detach().squeeze(1).T.to(device, torch.float32).contiguous()
                attn_norm = lyr.input_layernorm.weight.detach().to(device, torch.bfloat16)
                q_in_norm = k_in_norm = v_in_norm = None
            else:
                k_sw = attn.k_proj.sconv.static_weight.detach().to(device, torch.float32).contiguous()
                v_sw = attn.v_proj.sconv.static_weight.detach().to(device, torch.float32).contiguous()
                kp = attn.k_proj.sconv.weight_proj.weight.detach().to(device, torch.bfloat16)
                vp = attn.v_proj.sconv.weight_proj.weight.detach().to(device, torch.bfloat16)
                w_k_dyn = torch.cat([wk, kp], dim=0).contiguous()
                w_v_dyn = torch.cat([wv, vp], dim=0).contiguous()
                q_in_norm = lyr.q_input_layernorm.weight.detach().to(device, torch.bfloat16)
                k_in_norm = lyr.k_input_layernorm.weight.detach().to(device, torch.bfloat16)
                v_in_norm = lyr.v_input_layernorm.weight.detach().to(device, torch.bfloat16)
                attn_norm = None

            q_clip = attn.q_proj.norm.scale.detach().to(device, torch.float32).contiguous()
            rel_clip = attn.relative_position_bias.norm.scale.detach().to(device, torch.float32).contiguous()
            rel_proj = attn.relative_position_bias.proj.detach().to(device, torch.bfloat16).contiguous()

            attn_sw = lyr.post_attention_convolution.conv1d.weight.detach().squeeze(1).T.to(device, torch.float32).contiguous()
            mlp_sw = lyr.post_mlp_convolution.conv1d.weight.detach().squeeze(1).T.to(device, torch.float32).contiguous()
            mlp_norm = lyr.post_attention_layernorm.weight.detach().to(device, torch.bfloat16)

            attn_res_q = lyr.attention_input.query.detach().to(device, torch.float32) if lid > 0 else None
            mlp_res_q = lyr.mlp_input.query.detach().to(device, torch.float32)

            ctrl_down = ctrl_forget = ctrl_gain = None
            if is_loop:
                ctrl_down, ctrl_forget, ctrl_gain = [], [], []
                for gmod in (lyr.q_message_gate, lyr.k_message_gate, lyr.v_message_gate, lyr.mlp_message_gate):
                    ctrl_down.append(gmod.down_proj.weight.detach().to(device, torch.bfloat16).contiguous())
                    ctrl_forget.append(gmod.forget_gate_proj.weight.detach().to(device, torch.float32).contiguous())
                    ctrl_gain.append(gmod.message_gate_proj.weight.detach().to(device, torch.float32).contiguous())

            router_w = lyr.mlp.gate.weight.detach().to(device, torch.float32).contiguous()
            router_b = lyr.mlp.gate.e_score_correction_bias.detach().to(device, torch.float32).contiguous()

            # HF gate_up_proj is concat([gate, up]); moe_nvfp4/mxfp8 use interleaved [gate, up]
            gu_hf = lyr.mlp.experts.gate_up_proj.detach().to(device, torch.bfloat16)  # (E, 2I, H)
            dn_hf = lyr.mlp.experts.down_proj.detach().to(device, torch.bfloat16)     # (E, H, I)
            g, u = gu_hf.chunk(2, dim=1)
            gu_int = torch.stack([g, u], dim=2).reshape(dec.n_experts, 2 * dec.I, dec.H).contiguous()

            if expert_quant == "mxfp8":
                w13_w, w13_s = _quantize_mxfp8(gu_int)
                w2_w, w2_s = _quantize_mxfp8(dn_hf)
                dec.layers.append(_LayerWeights(
                    layer_idx=lid, is_sliding=is_s, is_loop=is_loop, is_boundary=is_b,
                    w_qrgs=w_qrgs, w_qkrvgs=w_qkrvgs, w_k_dyn=w_k_dyn, w_v_dyn=w_v_dyn,
                    w_k=w_k, w_v=w_v, wo_ud=wo, q_clip_scale=q_clip, rel_clip_scale=rel_clip, rel_proj=rel_proj,
                    attn_norm=attn_norm, q_in_norm=q_in_norm, k_in_norm=k_in_norm, v_in_norm=v_in_norm,
                    mlp_norm=mlp_norm, k_sconv_w=k_sw, v_sconv_w=v_sw, attn_sconv_w=attn_sw, mlp_sconv_w=mlp_sw,
                    attn_res_q=attn_res_q, mlp_res_q=mlp_res_q,
                    ctrl_down=ctrl_down, ctrl_forget=ctrl_forget, ctrl_gain=ctrl_gain,
                    router_w=router_w, router_b=router_b, moe_fmt="mxfp8",
                    w13_w=w13_w, w13_s=w13_s, w2_w=w2_w, w2_s=w2_s,
                ))
            elif expert_quant == "nvfp4":
                w13_w, w13_s, w13_am, w13_dn = _quantize_nvfp4(gu_int)
                w2_w, w2_s, w2_am, w2_dn = _quantize_nvfp4(dn_hf)
                dec.layers.append(_LayerWeights(
                    layer_idx=lid, is_sliding=is_s, is_loop=is_loop, is_boundary=is_b,
                    w_qrgs=w_qrgs, w_qkrvgs=w_qkrvgs, w_k_dyn=w_k_dyn, w_v_dyn=w_v_dyn,
                    w_k=w_k, w_v=w_v, wo_ud=wo, q_clip_scale=q_clip, rel_clip_scale=rel_clip, rel_proj=rel_proj,
                    attn_norm=attn_norm, q_in_norm=q_in_norm, k_in_norm=k_in_norm, v_in_norm=v_in_norm,
                    mlp_norm=mlp_norm, k_sconv_w=k_sw, v_sconv_w=v_sw, attn_sconv_w=attn_sw, mlp_sconv_w=mlp_sw,
                    attn_res_q=attn_res_q, mlp_res_q=mlp_res_q,
                    ctrl_down=ctrl_down, ctrl_forget=ctrl_forget, ctrl_gain=ctrl_gain,
                    router_w=router_w, router_b=router_b, moe_fmt="nvfp4",
                    w13_w=w13_w, w13_s=w13_s, w13_amax=w13_am, w13_denom=w13_dn,
                    w2_w=w2_w, w2_s=w2_s, w2_amax=w2_am, w2_denom=w2_dn,
                ))
            else:
                dec.layers.append(_LayerWeights(
                    layer_idx=lid, is_sliding=is_s, is_loop=is_loop, is_boundary=is_b,
                    w_qrgs=w_qrgs, w_qkrvgs=w_qkrvgs, w_k_dyn=w_k_dyn, w_v_dyn=w_v_dyn,
                    w_k=w_k, w_v=w_v, wo_ud=wo, q_clip_scale=q_clip, rel_clip_scale=rel_clip, rel_proj=rel_proj,
                    attn_norm=attn_norm, q_in_norm=q_in_norm, k_in_norm=k_in_norm, v_in_norm=v_in_norm,
                    mlp_norm=mlp_norm, k_sconv_w=k_sw, v_sconv_w=v_sw, attn_sconv_w=attn_sw, mlp_sconv_w=mlp_sw,
                    attn_res_q=attn_res_q, mlp_res_q=mlp_res_q,
                    ctrl_down=ctrl_down, ctrl_forget=ctrl_forget, ctrl_gain=ctrl_gain,
                    router_w=router_w, router_b=router_b, moe_fmt="bf16",
                    w13_w=gu_int, w2_w=dn_hf.contiguous(),
                ))
        return dec

    # ---- Forward building blocks -----------------------------------------------------------------

    @staticmethod
    def _message_gate(h: torch.Tensor, msg: torch.Tensor, w_down: torch.Tensor, w_forget: torch.Tensor, w_gain: torch.Tensor, eps: float) -> torch.Tensor:
        hn = unweighted_rms_norm_f32(h, eps=eps, out_dtype=torch.bfloat16)
        mn = unweighted_rms_norm_f32(msg, eps=eps, out_dtype=torch.bfloat16)
        g = F.linear(torch.cat([hn, mn], dim=-1), w_down).float()
        fg = torch.tanh(F.linear(g, w_forget))
        mg = torch.tanh(F.linear(g, w_gain))
        return (1.0 - fg) * h.float() + mg * msg.float()

    def _run_moe(self, x: torch.Tensor, lw: _LayerWeights) -> torch.Tensor:
        logits = F.linear(x.float(), lw.router_w)
        scores = torch.sigmoid(logits)
        idx = torch.topk(scores + lw.router_b, self.topk, dim=-1, sorted=False).indices
        wts = scores.gather(-1, idx)
        wts = ((wts / (wts.sum(dim=-1, keepdim=True) + 1e-20)) * self.route_scale).to(torch.bfloat16)
        if lw.moe_fmt == "nvfp4":
            return moe_nvfp4(x, idx, wts, lw.w13_w, lw.w13_s, lw.w13_amax, lw.w13_denom,
                             lw.w2_w, lw.w2_s, lw.w2_amax, lw.w2_denom, self.gate_cap, self.up_cap)
        if lw.moe_fmt == "mxfp8":
            return moe_mxfp8(x, idx, wts, lw.w13_w, lw.w13_s, lw.w2_w, lw.w2_s, self.gate_cap, self.up_cap)
        # BF16 batched reference (used in unit tests; graph-safe with zero host syncs)
        M = x.shape[0]
        ids_flat = idx.reshape(-1)
        x_exp = x[:, None, :].expand(M, self.topk, self.H).reshape(-1, 1, self.H)
        gu = torch.bmm(x_exp, lw.w13_w[ids_flat].transpose(1, 2)).squeeze(1).float()
        g, u = gu[:, 0::2], gu[:, 1::2]
        h = (torch.tanh(g / self.gate_cap) * self.gate_cap * torch.sigmoid(g) * torch.tanh(u / self.up_cap) * self.up_cap).to(x.dtype)
        y = torch.bmm(h.unsqueeze(1), lw.w2_w[ids_flat].transpose(1, 2)).squeeze(1)
        return (y.view(M, self.topk, self.H).float() * wts.float()[..., None]).sum(dim=1).to(x.dtype)

    def _run_layer(
        self,
        lw: _LayerWeights,
        eff_idx: int,
        hidden: torch.Tensor,          # BF16 (M, H)
        block_states: torch.Tensor,    # BF16 or FP32 (M, NB, H)
        messages: torch.Tensor | None, # FP32 (M, 4, H) or None
        pos_start: int | torch.Tensor,
        pos_ids: torch.Tensor,         # (M,)
        update_state: bool,
        record_cand: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        M = hidden.shape[0]
        is_s = lw.is_sliding
        q_dim = self.n_heads * self.hd
        kv_dim = self.n_kv_heads * self.hd
        r_dim = self.n_heads * self.d_rel
        block_residual = hidden.float()

        cand_k = self._cand_kv[eff_idx, 0] if record_cand else None
        cand_v = self._cand_kv[eff_idx, 1] if record_cand else None
        cand_a = self._cand_hid[eff_idx, 0] if record_cand else None
        cand_m = self._cand_hid[eff_idx, 1] if record_cand else None

        # 1. Attention Input + Projections + ShortConv + L2/RMS Clip
        if lw.attn_res_q is not None:
            attn_in = inkling_attn_res(block_states, block_residual, lw.attn_res_q, eps=self.eps)  # (M, H) or (M, 3, H)
        else:
            attn_in = block_residual

        if is_s:
            if messages is None:
                qin_bf = rms_norm_f32(attn_in.to(torch.bfloat16), lw.attn_norm, self.eps)
                if lw.w_qkrvgs is not None:
                    proj = F.linear(qin_bf, lw.w_qkrvgs)
                    q_raw, k_lin, v_lin, r_raw, g_raw, s_raw = proj.split(
                        [q_dim, kv_dim, kv_dim, r_dim, q_dim, self.n_heads], dim=-1,
                    )
                else:
                    proj = F.linear(qin_bf, lw.w_qrgs)
                    q_raw, r_raw, g_raw, s_raw = proj.split([q_dim, r_dim, q_dim, self.n_heads], dim=-1)
                    k_lin = F.linear(qin_bf, lw.w_k)
                    v_lin = F.linear(qin_bf, lw.w_v)
            else:
                mq, mk, mv, m_mlp = messages.unbind(1)
                qh_bf = rms_norm_f32(self._message_gate(attn_in, mq, lw.ctrl_down[0], lw.ctrl_forget[0], lw.ctrl_gain[0], self.eps).to(torch.bfloat16), lw.attn_norm, self.eps)
                kh_bf = rms_norm_f32(self._message_gate(attn_in, mk, lw.ctrl_down[1], lw.ctrl_forget[1], lw.ctrl_gain[1], self.eps).to(torch.bfloat16), lw.attn_norm, self.eps)
                vh_bf = rms_norm_f32(self._message_gate(attn_in, mv, lw.ctrl_down[2], lw.ctrl_forget[2], lw.ctrl_gain[2], self.eps).to(torch.bfloat16), lw.attn_norm, self.eps)
                qin_bf = qh_bf
                proj = F.linear(qh_bf, lw.w_qrgs)
                q_raw, r_raw, g_raw, s_raw = proj.split([q_dim, r_dim, q_dim, self.n_heads], dim=-1)
                k_lin = F.linear(kh_bf, lw.w_k)
                v_lin = F.linear(vh_bf, lw.w_v)

            k_conv = static_sconv_forward(k_lin, self.conv_kv[eff_idx, 0], lw.k_sconv_w, update_state=update_state, cand_buf=cand_k)
            v_conv = static_sconv_forward(v_lin, self.conv_kv[eff_idx, 1], lw.v_sconv_w, update_state=update_state, cand_buf=cand_v)
            q_st = inkling_scaled_l2_clip(q_raw.view(M, self.n_heads, self.hd), lw.q_clip_scale, self.qk_clip, log_scaling=False)
            r_st = inkling_scaled_l2_clip(r_raw.view(M, self.n_heads, self.d_rel), lw.rel_clip_scale, self.rel_clip, log_scaling=False)
        else:
            if lw.attn_res_q is not None:
                qh, kh, vh = attn_in.unbind(1)
            else:
                qh = kh = vh = attn_in
            if messages is not None:
                mq, mk, mv, m_mlp = messages.unbind(1)
                qh = self._message_gate(qh, mq, lw.ctrl_down[0], lw.ctrl_forget[0], lw.ctrl_gain[0], self.eps)
                kh = self._message_gate(kh, mk, lw.ctrl_down[1], lw.ctrl_forget[1], lw.ctrl_gain[1], self.eps)
                vh = self._message_gate(vh, mv, lw.ctrl_down[2], lw.ctrl_forget[2], lw.ctrl_gain[2], self.eps)

            qin_bf = rms_norm_f32(qh.to(torch.bfloat16), lw.q_in_norm, self.eps)
            kin_bf = rms_norm_f32(kh.to(torch.bfloat16), lw.k_in_norm, self.eps)
            vin_bf = rms_norm_f32(vh.to(torch.bfloat16), lw.v_in_norm, self.eps)

            proj_q = F.linear(qin_bf, lw.w_qrgs)
            q_raw, r_raw, g_raw, s_raw = proj_q.split([q_dim, r_dim, q_dim, self.n_heads], dim=-1)
            proj_k = F.linear(kin_bf, lw.w_k_dyn)
            k_lin, k_dw = proj_k.split([kv_dim, self.n_kv_heads * 4], dim=-1)
            proj_v = F.linear(vin_bf, lw.w_v_dyn)
            v_lin, v_dw = proj_v.split([kv_dim, self.n_kv_heads * 4], dim=-1)

            k_conv = dynamic_sconv_forward(k_lin, k_dw, self.conv_kv[eff_idx, 0], lw.k_sconv_w, self.n_kv_heads, self.hd, update_state=update_state, cand_buf=cand_k)
            v_conv = dynamic_sconv_forward(v_lin, v_dw, self.conv_kv[eff_idx, 1], lw.v_sconv_w, self.n_kv_heads, self.hd, update_state=update_state, cand_buf=cand_v)
            q_st = inkling_scaled_l2_clip(q_raw.view(M, self.n_heads, self.hd), lw.q_clip_scale, self.qk_clip, pos_ids=pos_ids, log_scaling=True, n_floor=self.log_floor, log_alpha=self.log_alpha)
            r_st = inkling_scaled_l2_clip(r_raw.view(M, self.n_heads, self.d_rel), lw.rel_clip_scale, self.rel_clip, pos_ids=pos_ids, log_scaling=True, n_floor=self.log_floor, log_alpha=self.log_alpha)

        k_st = inkling_k_l2_clip(k_conv.view(M, self.n_kv_heads, self.hd), self.qk_clip)
        v_st = unweighted_rms_norm_f32(v_conv.view(M, self.n_kv_heads, self.hd), eps=self.eps, out_dtype=torch.bfloat16)
        rel_logits = torch.matmul(r_st, lw.rel_proj)  # (M, H, rel_extent)

        # 2. Write K/V to cache + Attend (prefill batched vs decode/verify Triton FlashDecode)
        pos0_t = pos_start if isinstance(pos_start, torch.Tensor) else self._pos_gpu
        if is_s:
            s_slot = self.sliding_slots[eff_idx]
            rk = self.ring_k[s_slot]
            rv = self.ring_v[s_slot]
            slots = pos_ids % self.ring_cap
            rk.index_copy_(0, slots, k_st)
            rv.index_copy_(0, slots, v_st)

            if M <= 16:
                attn_out = inkling_sliding_attn(q_st, rk, rv, rel_logits, s_raw, pos0_t, window=self.window)
            else:
                attn_out = self._prefill_sliding_attn(q_st, rk, rv, rel_logits, s_raw, int(pos_start))
        else:
            f_slot = self.full_slots[eff_idx]
            if self._prefill_full_k is not None:
                p_end = int(pos_start) + M
                self._prefill_full_k[f_slot][int(pos_start) : p_end].copy_(k_st)
                self._prefill_full_v[f_slot][int(pos_start) : p_end].copy_(v_st)
            self.kv_store.write(f_slot, pos_ids, k_st, v_st)

            if M <= 16:
                attn_out = inkling_full_kvstore_attn(q_st, self.kv_store, f_slot, rel_logits, s_raw, pos0_t)
            else:
                if self._prefill_full_k is not None:
                    kf = self._prefill_full_k[f_slot][: int(pos_start) + M]
                    vf = self._prefill_full_v[f_slot][: int(pos_start) + M]
                else:
                    kd, vd = self.kv_store.dense(f_slot, int(pos_start) + M)
                    kf, vf = kd.transpose(0, 1), vd.transpose(0, 1)
                attn_out = self._prefill_full_attn(q_st, kf, vf, rel_logits, s_raw, int(pos_start))

        # Gated output projection & post-attention short convolution
        gated = (attn_out.reshape(M, q_dim).float() * torch.sigmoid(g_raw.float())).to(torch.bfloat16)
        o_out = F.linear(gated, lw.wo_ud)
        a_conv = static_sconv_forward(o_out, self.conv_hid[eff_idx, 0], lw.attn_sconv_w, update_state=update_state, cand_buf=cand_a).float()

        # Block boundary update before MLP
        if lw.is_boundary:
            block_states = torch.cat([block_states, block_residual.unsqueeze(1).to(block_states.dtype)], dim=1)
            residual = a_conv
        else:
            residual = block_residual + a_conv

        # 3. MLP Input + Router + MoE + Post-MLP ShortConv
        mlp_in = inkling_attn_res(block_states, residual, lw.mlp_res_q, eps=self.eps)
        if messages is not None:
            mlp_in = self._message_gate(mlp_in, messages[:, 3], lw.ctrl_down[3], lw.ctrl_forget[3], lw.ctrl_gain[3], self.eps)
        mlp_in_bf = rms_norm_f32(mlp_in.to(torch.bfloat16), lw.mlp_norm, self.eps)
        mlp_raw = self._run_moe(mlp_in_bf, lw)
        mlp_conv = static_sconv_forward(mlp_raw, self.conv_hid[eff_idx, 1], lw.mlp_sconv_w, update_state=update_state, cand_buf=cand_m).float()
        return (residual + mlp_conv).to(torch.bfloat16), block_states

    def _prefill_full_attn(self, q, k_all, v_all, rel_logits, sink, pos_start: int) -> torch.Tensor:
        """Exact causal KV-tiled online-softmax prefill attention with relative bias and zero-value sink."""
        M, H, HD = q.shape
        L = k_all.shape[0]
        g = H // self.n_kv_heads
        qf = q.transpose(0, 1).float() * (HD ** -0.5)  # (H, M, HD)
        m_i = sink.transpose(0, 1).float()              # (H, M)
        l_i = torch.ones((H, M), device=self.dev, dtype=torch.float32)
        acc = torch.zeros((H, M, HD), device=self.dev, dtype=torch.float32)
        qp = torch.arange(pos_start, pos_start + M, device=self.dev)[:, None]
        rel_dim = rel_logits.shape[-1]
        rel_t = rel_logits.transpose(0, 1).float() if rel_dim > 0 else None

        kv_tile = 2048
        for k0 in range(0, L, kv_tile):
            if k0 >= pos_start + M:
                break
            k1 = min(L, k0 + kv_tile)
            lt = k1 - k0
            kt = k_all[k0:k1].transpose(0, 1).unsqueeze(1).expand(self.n_kv_heads, g, lt, HD).reshape(H, lt, HD)
            vt = v_all[k0:k1].transpose(0, 1).unsqueeze(1).expand(self.n_kv_heads, g, lt, HD).reshape(H, lt, HD)
            scores = torch.matmul(qf, kt.transpose(1, 2).float())  # (H, M, lt)

            need_rel = rel_t is not None and (pos_start + M - 1 >= k0) and (pos_start - (k1 - 1) < rel_dim)
            kp = None
            if need_rel:
                kp = torch.arange(k0, k1, device=self.dev)[None, :]
                dist = qp - kp
                valid_rel = (dist >= 0) & (dist < rel_dim)
                g_idx = dist.clamp(0, rel_dim - 1).unsqueeze(0).expand(H, M, lt)
                rb = rel_t.gather(-1, g_idx)
                scores = scores + rb.masked_fill(~valid_rel.unsqueeze(0), 0.0)
            if k1 > pos_start:
                if kp is None:
                    kp = torch.arange(k0, k1, device=self.dev)[None, :]
                scores = scores.masked_fill((qp < kp).unsqueeze(0), float("-inf"))

            tile_max = scores.max(dim=-1).values
            new_m = torch.maximum(m_i, tile_max)
            alpha = torch.exp(m_i - new_m)
            p = torch.exp(scores - new_m.unsqueeze(-1))
            l_i = l_i * alpha + p.sum(dim=-1)
            acc = acc * alpha.unsqueeze(-1) + torch.matmul(p, vt.float())
            m_i = new_m

        out = (acc / l_i.unsqueeze(-1)).to(torch.bfloat16)  # (H, M, HD)
        return out.transpose(0, 1).contiguous()

    def _prefill_sliding_attn(self, q, rk, rv, rel_logits, sink, pos_start: int) -> torch.Tensor:
        M, H, HD = q.shape
        end = pos_start + M
        start_k = max(0, pos_start - (self.window - 1))
        kp = torch.arange(start_k, end, device=self.dev)
        slots = kp % self.ring_cap
        k_vis = rk[slots]
        v_vis = rv[slots]
        L = k_vis.shape[0]
        g = H // self.n_kv_heads
        ke = k_vis.transpose(0, 1).unsqueeze(1).expand(self.n_kv_heads, g, L, HD).reshape(H, L, HD)
        ve = v_vis.transpose(0, 1).unsqueeze(1).expand(self.n_kv_heads, g, L, HD).reshape(H, L, HD)
        logits = torch.matmul(q.transpose(0, 1).float(), ke.transpose(1, 2).float()) * (HD ** -0.5)
        qp = torch.arange(pos_start, end, device=self.dev)[:, None]
        dist = qp - kp[None, :]
        rel_dim = rel_logits.shape[-1]
        valid_rel = (dist >= 0) & (dist < min(self.window, rel_dim))
        g_idx = dist.clamp(0, rel_dim - 1).unsqueeze(0).expand(H, M, L)
        rb = rel_logits.transpose(0, 1).float().gather(-1, g_idx)
        logits = logits + rb.masked_fill(~valid_rel.unsqueeze(0), 0.0)
        logits = logits.masked_fill((~valid_rel).unsqueeze(0), float("-inf"))
        s_l = sink.transpose(0, 1).float().unsqueeze(-1)
        probs = F.softmax(torch.cat([logits, s_l], dim=-1), dim=-1)[..., :-1].to(torch.bfloat16)
        return torch.matmul(probs, ve).transpose(0, 1).contiguous()

    def _forward_tokens(
        self,
        input_ids: torch.Tensor,         # (M,)
        pos_start: int | torch.Tensor,
        pos_ids: torch.Tensor,           # (M,)
        update_state: bool,
        record_cand: bool,
        capture_taps: bool = False,
        tap_out: torch.Tensor | None = None,  # (M, 4, H)
    ) -> torch.Tensor:
        M = input_ids.shape[0]
        h = rms_norm_f32(F.embedding(input_ids, self.embed_w), self.embed_norm_w, self.eps)
        block_states = h.new_zeros((M, 0, self.H), dtype=torch.bfloat16)

        # 1-based HF hidden_states indexing: tap_id < total_eff_layers -> eff_idx = tap_id - 1;
        # tap_id >= total_eff_layers (e.g. 48) -> final post-norm hidden state h_norm.
        tap_map = {lid - 1: i for i, lid in enumerate(self.tap_layer_ids) if lid < self.total_eff_layers}
        tap_final_slots = [i for i, lid in enumerate(self.tap_layer_ids) if lid >= self.total_eff_layers]
        num_pre_blocks = self.core_start // self.bsize
        pre_hidden = None
        pre_blocks = None
        prev_hidden = None
        prev_blocks = None
        cur_pass = -1

        for phys_lid, eff_idx, p_idx, loop_rel in self.schedule:
            if p_idx != cur_pass:
                if cur_pass == -1 and p_idx == 0:
                    pre_hidden = h
                    pre_blocks = block_states
                elif p_idx > 0:
                    prev_blocks = block_states[:, num_pre_blocks + 1 :, :]
                    prev_hidden = h
                    h = pre_hidden
                    block_states = pre_blocks
                cur_pass = p_idx

            msgs = None
            if p_idx >= 1:
                msgs = inkling_attn_res(prev_blocks.float(), prev_hidden.float(), self.msg_queries[loop_rel], eps=self.eps)

            h, block_states = self._run_layer(
                self.layers[phys_lid], eff_idx, h, block_states, msgs,
                pos_start, pos_ids, update_state=update_state, record_cand=record_cand,
            )

            t_slot = tap_map.get(eff_idx)
            if capture_taps and t_slot is not None:
                if tap_out is not None:
                    tap_out[:, t_slot].copy_(h)

        # Output AttentionResidual + Final Norm + LM Head + Softcap
        h_fin = inkling_attn_res(block_states.float(), h.float(), self.final_res_q, eps=self.eps)
        h_norm = rms_norm_f32(h_fin.to(torch.bfloat16), self.norm_w, self.eps)
        if capture_taps and tap_final_slots and tap_out is not None:
            for t_final in tap_final_slots:
                tap_out[:, t_final].copy_(h_norm)
        logits = F.linear(h_norm, self.lm_head_w).float()
        return torch.tanh(logits / self.logit_cap) * self.logit_cap

    # ---- Public API matching Engine / bench scripts ----------------------------------------------

    @torch.inference_mode()
    def prefill_chunked(
        self,
        ids: torch.Tensor,
        chunk: int = 512,
        tap_context_fn=None,
    ) -> torch.Tensor:
        """Prefill `ids` (1D on GPU) in chunks of `chunk`; optionally passes target taps `[c_len, 4, H]` to `tap_context_fn(start, taps)`."""
        self.reset()
        N = ids.shape[0]
        last_logits = None
        use_fast_kv = self.kv_mode in ("int8", "int4") and 128 < N <= 16384
        if use_fast_kv:
            self._prefill_full_k = [
                torch.empty((N + 16, self.n_kv_heads, self.hd), device=self.dev, dtype=torch.bfloat16)
                for _ in range(self.n_full_eff)
            ]
            self._prefill_full_v = [
                torch.empty((N + 16, self.n_kv_heads, self.hd), device=self.dev, dtype=torch.bfloat16)
                for _ in range(self.n_full_eff)
            ]
        try:
            for start in range(0, N, chunk):
                end = min(N, start + chunk)
                sub = ids[start:end]
                pids = torch.arange(start, end, device=self.dev, dtype=torch.long)
                self._pos_gpu.fill_(start)
                capture = tap_context_fn is not None
                taps = torch.empty((end - start, len(self.tap_layer_ids), self.H), device=self.dev, dtype=torch.bfloat16) if capture else None
                logits = self._forward_tokens(
                    sub, pos_start=start, pos_ids=pids,
                    update_state=True, record_cand=False,
                    capture_taps=capture, tap_out=taps,
                )
                if capture:
                    tap_context_fn(start, taps)
                last_logits = logits[-1:]
                self.pos = end
                self._pos_gpu.fill_(end)
        finally:
            self._prefill_full_k = None
            self._prefill_full_v = None
            if N > 8192:
                torch.cuda.empty_cache()
        return last_logits

    @torch.inference_mode()
    def step_decode(self, token_id: int | torch.Tensor, capture_taps: bool = False) -> torch.Tensor:
        """Single-token decode (M=1). Returns `[1, vocab_unpadded]` float32 logits."""
        tok = token_id.view(1) if isinstance(token_id, torch.Tensor) else torch.tensor([int(token_id)], device=self.dev, dtype=torch.long)
        pids = torch.tensor([self.pos], device=self.dev, dtype=torch.long)
        logits = self._forward_tokens(
            tok, pos_start=self.pos, pos_ids=pids,
            update_state=True, record_cand=False,
            capture_taps=capture_taps, tap_out=self.tap_buf[:1] if capture_taps else None,
        )
        self.pos += 1
        self._pos_gpu.fill_(self.pos)
        return logits

    @torch.inference_mode()
    def forward_verify(self, cand_ids: torch.Tensor, capture_taps: bool = True) -> torch.Tensor:
        """Speculative verification over `M` candidate tokens (`2 <= M <= 16`) without advancing committed state."""
        M = cand_ids.shape[0]
        pids = self._pos_gpu.unsqueeze(0) + torch.arange(M, device=self.dev, dtype=torch.long)
        self._cand_M = M
        return self._forward_tokens(
            cand_ids, pos_start=self._pos_gpu, pos_ids=pids,
            update_state=False, record_cand=True,
            capture_taps=capture_taps, tap_out=self.tap_buf[:M] if capture_taps else None,
        )

    @torch.inference_mode()
    def make_step(self, start_pos: int, first_token: int):
        """Capture M=1 plain decode in a CUDA Graph; returns `(replay_fn, reset_fn, buf)`."""
        tok_buf = torch.tensor([int(first_token)], device=self.dev, dtype=torch.long)
        out_logits = torch.empty((1, self.vocab_unpadded), device=self.dev, dtype=torch.float32)

        def step_fn():
            pids = self._pos_gpu.unsqueeze(0)
            lg = self._forward_tokens(
                tok_buf, pos_start=self._pos_gpu, pos_ids=pids,
                update_state=True, record_cand=False, capture_taps=False,
            )
            out_logits.copy_(lg)
            tok_buf.copy_(lg.argmax(dim=-1))
            self._pos_gpu.add_(1)

        snap = self.snapshot()
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(3):
                step_fn()
        torch.cuda.current_stream().wait_stream(warm)
        self.restore(snap)
        tok_buf.fill_(int(first_token))

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            step_fn()

        def reset():
            self.restore(snap)
            self._pos_gpu.fill_(start_pos)
            self.pos = start_pos
            tok_buf.fill_(int(first_token))

        buf = {"tok": tok_buf, "logits": out_logits}
        return g.replay, reset, buf


# ---- Test quantization helpers -------------------------------------------------------------------

def _quantize_mxfp8(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `(..., K)` tensor to OCP MXFP8 (`float8_e4m3fn` + block-32 `uint8` UE8M0 scales)."""
    shape = w_bf16.shape
    w_blocks = w_bf16.float().view(*shape[:-1], shape[-1] // 32, 32)
    amax = w_blocks.abs().amax(dim=-1).clamp_min(1e-12)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 127).to(torch.int32)
    sc_u8 = (exp + 127).to(torch.uint8)
    sc_f = torch.ldexp(torch.ones_like(amax), exp)
    q = (w_blocks / sc_f[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(*shape).contiguous(), sc_u8.contiguous()


def _quantize_nvfp4(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `(E, R, K)` expert tensor to ModelOpt-style packed NVFP4 + E4M3FN block-16 scales."""
    E, R, K = w_bf16.shape
    wf = w_bf16.float()
    amax = wf.abs().amax(dim=(1, 2)).clamp_min(1e-6)  # (E,)
    denom = torch.tensor([6.0 * 448.0], device=w_bf16.device, dtype=torch.float32)
    outer = amax / denom
    wn = wf / outer[:, None, None]
    w_blocks = wn.view(E, R, K // 16, 16)
    bmax = (w_blocks.abs().amax(dim=-1) / 6.0).clamp(1e-6, 448.0)
    sc_f8 = bmax.to(torch.float8_e4m3fn)
    sc_f = sc_f8.float().clamp_min(1e-6)
    u = w_blocks / sc_f[..., None]
    vals = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                        device=w_bf16.device, dtype=torch.float32)
    idx = (u[..., None] - vals).abs().argmin(dim=-1).to(torch.uint8)
    lo, hi = idx[..., 0::2], idx[..., 1::2]
    packed = (lo | (hi << 4)).reshape(E, R, K // 2).contiguous()
    return packed, sc_f8.contiguous(), amax.contiguous(), denom.contiguous()
