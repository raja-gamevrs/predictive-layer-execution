"""Native RTX 5090 Gemma 4 26B-A4B QAT MoE decoder for radan_engine.

Loads GGUF Q4_0 weights + Q6_K tied token_embd/lm_head directly with zero-copy mmap
(via radan_engine.gguf_loader.GGUFFile) under VRAMGuard (30.0 GiB hard ceiling).

Architecture (matching llama.cpp gemma4.cpp & Transformers Gemma4Text):
  - d=2816, 30 layers: 5 sliding (hd=256, nkv=8, v_proj, W=1024, RoPE 1e4)
    : 1 full (hd=512, nkv=2, kv_eq, proportional RoPE 1e6 factor=0.25)
  - Shared dense GeGLU MLP (ffn=2112) in parallel with E=128 top-8 Q4_0 MoE (exp_ffn=704)
  - Router operates on UNNORMED post-attention residual attn_out:
      rms_norm_no_scale(attn_out) * (1 / sqrt(d)) * ffn_gate_inp.scale -> router_w -> softmax -> top8 (renorm)
  - Attention scale = 1.0 throughout; V gets parameterless rms_norm.
  - Full-layer KV stored in KVStore ("bf16" | "int8" | "int4"); sliding layers use a W=1024 ring buffer.
  - Supports CUDA-graphed 1-token decode, k-row linear verify, and T<=16 shared-KV tree verification.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from radan_engine.gguf_loader import GGML_Q4_0, GGUFFile
from radan_engine.kernels import (
    _dequant_q6_k_tensor,
    add_rms_norm_f32,
    add_rms_norm_scale_f32,
    add_rms_norm_triple_f32,
    embed_q6_k,
    rms_norm_f32,
    w4_q40,
    w6_q6k,
)
from radan_engine.kv import KVStore
from radan_engine.moe import moe_q4_0
from radan_engine.vram import VRAMGuard, estimate_kv_bytes, vram_stats


def _norm_ref(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    y = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if w is not None:
        y = y * w.float()
    return y.type_as(x)


def _rot(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def _f_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return _norm_ref(x, w, eps)


def _f_add_norm(h: torch.Tensor, a: torch.Tensor, w_post: torch.Tensor, w_next: torch.Tensor, eps: float):
    h2 = h + _norm_ref(a, w_post, eps)
    return h2, _norm_ref(h2, w_next, eps)


def _f_add_norm_pair(
    h: torch.Tensor,
    a: torch.Tensor,
    w_post: torch.Tensor,
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    w_c: torch.Tensor,
    eps: float,
):
    """Post-attention residual + two FFN input norms + unnormed/unit router feature."""
    h2 = h + _norm_ref(a, w_post, eps)
    return h2, _norm_ref(h2, w_a, eps), _norm_ref(h2, w_b, eps), _norm_ref(h2, w_c, eps)


def _f_add_norm_scale(
    h: torch.Tensor,
    a: torch.Tensor,
    w_post: torch.Tensor,
    scalar: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return (h + _norm_ref(a, w_post, eps)) * scalar.type_as(h)


def _f_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qn: torch.Tensor,
    kn: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
):
    q = _norm_ref(q, qn, eps)
    k = _norm_ref(k, kn, eps)
    q = (q * cos + _rot(q) * sin).transpose(0, 1)
    k = (k * cos + _rot(k) * sin).transpose(0, 1)
    return q, k, _norm_ref(v, None, eps).transpose(0, 1)


def _f_gelu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return F.gelu(g, approximate="tanh") * u


def _f_softcap(logits: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(logits / cap) * cap


_FUSED: dict[str, object] = {}


def fused(name: str):
    if name not in _FUSED:
        import torch._dynamo

        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        _FUSED[name] = torch.compile(globals()[name], dynamic=False, options={"triton.cudagraphs": False})
    return _FUSED[name]


def bmm_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, scale: float) -> torch.Tensor:
    """q (1, H, T, D), k/v (1, KV, L, D), mask (1, 1, T, L) additive -> (1, H, T, D)."""
    _, H, T, D = q.shape
    KV = k.shape[1]
    g = H // KV
    s = torch.baddbmm(mask[0].expand(KV, T, -1).repeat(1, g, 1), q.reshape(KV, g * T, D), k[0].transpose(1, 2), alpha=scale)
    return torch.bmm(torch.softmax(s.float(), -1).to(q.dtype), v[0]).view(1, H, T, D)


def _load_lin(gf: GGUFFile, name: str, device: str | torch.device):
    info = gf.tensors[name]
    if info.ggml_type == GGML_Q4_0:
        qp, d = gf.load_q4_0(name, device=device)
        return ("q4_0", qp, d)
    return ("bf16", gf.read_tensor(name, device=device, dtype=torch.bfloat16))


def _lin(x: torch.Tensor, w) -> torch.Tensor:
    if w[0] == "q4_0":
        return w4_q40(x, w[1], w[2])
    return F.linear(x, w[1])


class Gemma4MoEDecoder:
    """Native Gemma 4 26B-A4B MoE decoder with Q4_0/Q6_K Triton kernels and KVStore/ring caches."""

    def __init__(
        self,
        layers: list[dict],
        emb_q6k: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
        final_norm: torch.Tensor,
        cfg: dict,
        max_len: int = 2048,
        kv_mode: str | None = "int8",
        device: str | torch.device = "cuda",
        embed_bf16: torch.Tensor | None = None,
    ):
        self.layers = layers
        self.emb_q6k = emb_q6k
        self.embed_bf16 = embed_bf16
        self.final_norm = final_norm
        self.cfg = cfg
        self.dev = torch.device(device)
        self.dtype = torch.bfloat16
        self.d = int(cfg["d"])
        self.nh = int(cfg["nh"])
        self.eps = float(cfg["eps"])
        self.softcap = cfg.get("softcap", 30.0)
        self.window = int(cfg["window"])
        self.E = int(cfg["E"])
        self.topk = int(cfg["topk"])
        self.geom = cfg["geom"]
        self.rope_params = cfg["rope_params"]
        self.inv_d_sqrt = 1.0 / math.sqrt(self.d)
        self.embed_scale = math.sqrt(self.d)
        self.kv_mode = kv_mode
        self.fuse = False
        self.verify_rows = 16
        self.extending = False
        self.last_hidden: torch.Tensor | None = None
        self._eos_idx: torch.Tensor | None = None
        self._prefill_full_k: torch.Tensor | None = None
        self._prefill_full_v: torch.Tensor | None = None

        self.slot: list[int] = []
        self.count = {"sliding": 0, "full": 0}
        for L in self.layers:
            t = L["type"]
            self.slot.append(self.count[t])
            self.count[t] += 1
            if L.get("is_moe") and "router_s_scaled" not in L:
                L["router_s_scaled"] = (L["router_s"] * self.inv_d_sqrt).contiguous()

        self.k_cache: dict[str, torch.Tensor] = {}
        self.v_cache: dict[str, torch.Tensor] = {}
        self.kv: KVStore | None = None
        self.set_max_len(max_len)

    @classmethod
    def from_gguf(
        cls,
        gguf_path: str | Path,
        max_len: int = 2048,
        kv_mode: str | None = "int8",
        device: str | torch.device = "cuda",
        vram_guard: VRAMGuard | None = None,
    ) -> "Gemma4MoEDecoder":
        guard = vram_guard or VRAMGuard()
        gf = GGUFFile(gguf_path)
        try:
            m = gf.meta
            n_layers = int(m["gemma4.block_count"])
            d = int(m["gemma4.embedding_length"])
            nh = int(m["gemma4.attention.head_count"])
            head_count_kv = [int(x) for x in m["gemma4.attention.head_count_kv"]]
            hd_full = int(m["gemma4.attention.key_length"])
            hd_swa = int(m["gemma4.attention.key_length_swa"])
            eps = float(m["gemma4.attention.layer_norm_rms_epsilon"])
            window = int(m["gemma4.attention.sliding_window"])
            swa_pattern = [bool(x) for x in m["gemma4.attention.sliding_window_pattern"]]
            softcap = float(m.get("gemma4.final_logit_softcapping", 30.0))
            E = int(m["gemma4.expert_count"])
            topk = int(m["gemma4.expert_used_count"])
            rope_full = float(m["gemma4.rope.freq_base"])
            rope_swa = float(m["gemma4.rope.freq_base_swa"])

            # Estimate weights + KV bytes before GPU allocation
            weight_bytes = sum(t.nbytes for t in gf.tensors.values())
            n_full = sum(1 for x in swa_pattern if not x)
            n_swa = sum(1 for x in swa_pattern if x)
            nkv_full = head_count_kv[swa_pattern.index(False)]
            nkv_swa = head_count_kv[swa_pattern.index(True)]
            kv_full_b = estimate_kv_bytes(n_full, nkv_full, max_len, hd_full, kv_mode or "bf16")
            kv_swa_b = 2 * n_swa * nkv_swa * min(max_len, window) * hd_swa * 2
            guard.check_fit(weight_bytes + kv_full_b + kv_swa_b, label="gemma4_moe_gguf")

            emb_q6k = gf.load_q6_k("token_embd.weight", device=device)
            final_norm = gf.read_tensor("output_norm.weight", device=device, dtype=torch.float32)
            rope_freqs = gf.read_tensor("rope_freqs.weight", device=device, dtype=torch.float32) if "rope_freqs.weight" in gf.tensors else None

            geom = {
                "sliding": (hd_swa, nkv_swa),
                "full": (hd_full, nkv_full),
            }
            rope_params = {
                "sliding": {"base": rope_swa, "rope_freqs": None, "partial_rotary_factor": 1.0},
                "full": {"base": rope_full, "rope_freqs": rope_freqs, "partial_rotary_factor": 0.25},
            }

            layers: list[dict] = []
            for i in range(n_layers):
                p = f"blk.{i}"
                is_swa = swa_pattern[i]
                t = "sliding" if is_swa else "full"
                hd = hd_swa if is_swa else hd_full
                nkv = head_count_kv[i]
                kv_eq = f"{p}.attn_v.weight" not in gf.tensors

                L: dict = {
                    "type": t,
                    "hd": hd,
                    "nkv": nkv,
                    "kv_eq": kv_eq,
                    "ln1": gf.read_tensor(f"{p}.attn_norm.weight", device=device, dtype=torch.float32),
                    "post_attn": gf.read_tensor(f"{p}.post_attention_norm.weight", device=device, dtype=torch.float32),
                    "qn": gf.read_tensor(f"{p}.attn_q_norm.weight", device=device, dtype=torch.float32),
                    "kn": gf.read_tensor(f"{p}.attn_k_norm.weight", device=device, dtype=torch.float32),
                    "q": _load_lin(gf, f"{p}.attn_q.weight", device),
                    "k": _load_lin(gf, f"{p}.attn_k.weight", device),
                    "v": None if kv_eq else _load_lin(gf, f"{p}.attn_v.weight", device),
                    "o": _load_lin(gf, f"{p}.attn_output.weight", device),
                    "ffn_norm": gf.read_tensor(f"{p}.ffn_norm.weight", device=device, dtype=torch.float32),
                    "g": _load_lin(gf, f"{p}.ffn_gate.weight", device),
                    "u": _load_lin(gf, f"{p}.ffn_up.weight", device),
                    "down": _load_lin(gf, f"{p}.ffn_down.weight", device),
                    "post_ff": gf.read_tensor(f"{p}.post_ffw_norm.weight", device=device, dtype=torch.float32),
                    "scalar": gf.read_tensor(f"{p}.layer_output_scale.weight", device=device, dtype=torch.bfloat16)
                    if f"{p}.layer_output_scale.weight" in gf.tensors
                    else torch.ones(1, device=device, dtype=torch.bfloat16),
                }
                if f"{p}.ffn_gate_inp.weight" in gf.tensors:
                    w13_q, w13_d = gf.load_q4_0(f"{p}.ffn_gate_up_exps.weight", device=device)
                    w2_q, w2_d = gf.load_q4_0(f"{p}.ffn_down_exps.weight", device=device)
                    L.update({
                        "is_moe": True,
                        "pre_ff_2": gf.read_tensor(f"{p}.pre_ffw_norm_2.weight", device=device, dtype=torch.float32),
                        "post_ff_1": gf.read_tensor(f"{p}.post_ffw_norm_1.weight", device=device, dtype=torch.float32),
                        "post_ff_2": gf.read_tensor(f"{p}.post_ffw_norm_2.weight", device=device, dtype=torch.float32),
                        "router_w": gf.read_tensor(f"{p}.ffn_gate_inp.weight", device=device, dtype=torch.bfloat16),
                        "router_s": gf.read_tensor(f"{p}.ffn_gate_inp.scale", device=device, dtype=torch.float32),
                        "w13_q": w13_q,
                        "w13_d": w13_d,
                        "w2_q": w2_q,
                        "w2_d": w2_d,
                        "down_s": gf.read_tensor(f"{p}.ffn_down_exps.scale", device=device, dtype=torch.float32)
                        if f"{p}.ffn_down_exps.scale" in gf.tensors
                        else None,
                    })
                else:
                    L["is_moe"] = False
                layers.append(L)

            cfg = {
                "d": d,
                "nh": nh,
                "eps": eps,
                "softcap": softcap,
                "window": window,
                "E": E,
                "topk": topk,
                "geom": geom,
                "rope_params": rope_params,
            }
            dec = cls(layers, emb_q6k, final_norm, cfg, max_len=max_len, kv_mode=kv_mode, device=device)
            guard.assert_no_spill("gemma4_moe_gguf")
            return dec
        finally:
            gf.close()

    def set_eos_mask(self, eos_ids):
        if not eos_ids:
            self._eos_idx = None
        else:
            self._eos_idx = torch.tensor(list(eos_ids), device=self.dev, dtype=torch.long)

    def _build_rope(self, max_len: int):
        self.cos, self.sin = {}, {}
        pos = torch.arange(max_len, device=self.dev, dtype=torch.float32)
        for t in ("sliding", "full"):
            hd = self.geom[t][0]
            rp = self.rope_params[t]
            base = float(rp["base"])
            rf = rp.get("rope_freqs")
            if rf is not None:
                inv = 1.0 / (base ** (torch.arange(0, hd, 2, dtype=torch.int64, device=self.dev).float() / hd))
                inv = torch.where(rf.float() > 1e10, torch.zeros_like(inv), inv / rf.float())
            elif t == "full":
                ang = int(rp.get("partial_rotary_factor", 0.25) * hd // 2)
                inv = 1.0 / (base ** (torch.arange(0, 2 * ang, 2, dtype=torch.int64, device=self.dev).float() / hd))
                inv = torch.cat([inv, torch.zeros(hd // 2 - ang, device=self.dev)])
            else:
                inv = 1.0 / (base ** (torch.arange(0, hd, 2, dtype=torch.int64, device=self.dev).float() / hd))
            emb = torch.cat([pos[:, None] * inv[None]] * 2, dim=-1)
            self.cos[t] = emb.cos().to(self.dtype)
            self.sin[t] = emb.sin().to(self.dtype)

    def set_max_len(self, max_len: int, vram_guard: VRAMGuard | None = None):
        self.max_len = max_len
        self.ring = max_len > self.window
        self.k_cache, self.v_cache = {}, {}
        self.kv = None
        torch.cuda.empty_cache()
        if vram_guard is not None and self.count["full"] > 0:
            hd_f, nkv_f = self.geom["full"]
            kv_b = estimate_kv_bytes(self.count["full"], nkv_f, max_len, hd_f, self.kv_mode or "bf16")
            vram_guard.check_fit(kv_b, label=f"gemma4_moe_kv_{max_len}")

        self._build_rope(max_len)

        if self.count["sliding"] > 0:
            hd_s, nkv_s = self.geom["sliding"]
            slots = self.window if self.ring else max_len
            self.k_cache["sliding"] = torch.zeros(self.count["sliding"], 1, nkv_s, slots, hd_s, device=self.dev, dtype=self.dtype)
            self.v_cache["sliding"] = torch.zeros_like(self.k_cache["sliding"])
            self._tree_k_s = torch.zeros(self.count["sliding"], 1, nkv_s, self.verify_rows, hd_s, device=self.dev, dtype=self.dtype)
            self._tree_v_s = torch.zeros_like(self._tree_k_s)
        self.ring_pos = torch.full((self.window,), -1, dtype=torch.long, device=self.dev)
        self._ring_mask = None

        if self.count["full"] > 0:
            hd_f, nkv_f = self.geom["full"]
            if self.kv_mode:
                self.kv = KVStore(self.count["full"], nkv_f, max_len, hd_f, self.kv_mode, self.dev)
                self.k_cache["full"] = self.v_cache["full"] = torch.zeros(self.count["full"], 1, 1, 1, 1, device=self.dev, dtype=self.dtype)
            else:
                self.k_cache["full"] = torch.zeros(self.count["full"], 1, nkv_f, max_len, hd_f, device=self.dev, dtype=self.dtype)
                self.v_cache["full"] = torch.zeros_like(self.k_cache["full"])

    def set_kv(self, mode: str | None, vram_guard: VRAMGuard | None = None):
        self.kv_mode = mode
        self.set_max_len(self.max_len, vram_guard=vram_guard)

    def enable_verify(self, rows: int):
        if rows > self.verify_rows and self.count["sliding"] > 0:
            hd_s, nkv_s = self.geom["sliding"]
            self._tree_k_s = torch.zeros(self.count["sliding"], 1, nkv_s, rows, hd_s, device=self.dev, dtype=self.dtype)
            self._tree_v_s = torch.zeros_like(self._tree_k_s)
        self.verify_rows = max(self.verify_rows, rows)

    def reset_caches(self):
        for kc in self.k_cache.values():
            kc.zero_()
        for vc in self.v_cache.values():
            vc.zero_()
        self.ring_pos.fill_(-1)
        if self.kv is not None:
            self.kv.k.zero_()
            self.kv.v.zero_()
            if self.kv.ks is not None:
                self.kv.ks.zero_()
                self.kv.vs.zero_()

    def snapshot(self):
        if not self.ring and self.count["sliding"] == 0:
            return None
        if self.count["sliding"] == 0:
            return None
        return (
            self.k_cache["sliding"].clone(),
            self.v_cache["sliding"].clone(),
            self.ring_pos.clone(),
        )

    def restore(self, snap):
        if snap is not None:
            self.k_cache["sliding"].copy_(snap[0])
            self.v_cache["sliding"].copy_(snap[1])
            self.ring_pos.copy_(snap[2])

    def norm(self, x: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
        return _norm_ref(x, w, self.eps)

    def embed_scaled(self, ids: torch.Tensor) -> torch.Tensor:
        if self.emb_q6k is not None:
            return embed_q6_k(ids, *self.emb_q6k, scale=self.embed_scale, dtype=self.dtype)
        return (self.embed_bf16[ids].float() * self.embed_scale).to(self.dtype)

    def _head(self, x: torch.Tensor) -> torch.Tensor:
        if self.emb_q6k is not None:
            logits = w6_q6k(x, *self.emb_q6k)
        else:
            logits = F.linear(x, self.embed_bf16)
        if self.softcap is not None:
            logits = fused("_f_softcap")(logits, self.softcap) if (self.fuse and x.shape[0] <= 16) else torch.tanh(logits / self.softcap) * self.softcap
        if self._eos_idx is not None:
            logits = logits.clone()
            logits.index_fill_(-1, self._eos_idx, float("-inf"))
        return logits

    def _ring_prepare(self, pos_idx: torch.Tensor, defer_ring_write: bool = False):
        W = self.window
        T = pos_idx.shape[0]
        p = pos_idx[:, None]
        if T == 1 and not defer_ring_write:
            self.ring_pos.index_copy_(0, pos_idx % W, pos_idx)
            keys = self.ring_pos[None]
        else:
            keys = torch.cat([self.ring_pos, pos_idx])[None]
        ok = (keys >= 0) & (keys <= p) & (keys > p - W)
        self._ring_mask = torch.where(ok, 0.0, float("-inf")).to(self.dtype)[None, None]

    def _qkv_prep(self, L: dict, x: torch.Tensor, pos_idx: torch.Tensor, prefill: bool):
        T, t, hd, nkv = x.shape[0], L["type"], L["hd"], L["nkv"]
        q_raw = _lin(x, L["q"]).view(T, self.nh, hd)
        k_raw = _lin(x, L["k"]).view(T, nkv, hd)
        v_raw = k_raw if L["kv_eq"] else _lin(x, L["v"]).view(T, nkv, hd)
        cos, sin = self.cos[t][pos_idx][:, None], self.sin[t][pos_idx][:, None]
        if T <= 16 and not prefill and not self.extending:
            q = rms_norm_f32(q_raw, L["qn"], self.eps)
            k = rms_norm_f32(k_raw, L["kn"], self.eps)
            q = (q * cos + _rot(q) * sin).transpose(0, 1)
            k = (k * cos + _rot(k) * sin).transpose(0, 1)
            v = rms_norm_f32(v_raw, None, self.eps).transpose(0, 1)
            return q, k, v
        q = _norm_ref(q_raw, L["qn"], self.eps)
        k = _norm_ref(k_raw, L["kn"], self.eps)
        q = (q * cos + _rot(q) * sin).transpose(0, 1)
        k = (k * cos + _rot(k) * sin).transpose(0, 1)
        v = _norm_ref(v_raw, None, self.eps).transpose(0, 1)
        return q, k, v

    def _attend(self, i: int, x: torch.Tensor, pos_idx: torch.Tensor, mask: torch.Tensor, prefill: bool, defer_ring: bool = False) -> torch.Tensor:
        L = self.layers[i]
        t, hd, nkv, j = L["type"], L["hd"], L["nkv"], self.slot[i]
        T = x.shape[0]
        q, k, v = self._qkv_prep(L, x, pos_idx, prefill)
        if t == "sliding":
            kc, vc = self.k_cache["sliding"][j], self.v_cache["sliding"][j]
            if self.ring:
                W, m = self.window, self._ring_mask
                if T == 1 and not defer_ring:
                    kc[0].index_copy_(1, pos_idx % W, k)
                    vc[0].index_copy_(1, pos_idx % W, v)
                    keys, vals = kc, vc
                else:
                    keys, vals = torch.cat([kc, k[None]], 2), torch.cat([vc, v[None]], 2)
                if T <= 16 and not prefill and not self.extending:
                    out = bmm_attention(q[None], keys, vals, m, 1.0)
                else:
                    out = F.scaled_dot_product_attention(q[None], keys, vals, attn_mask=m, enable_gqa=True, scale=1.0)
                if defer_ring:
                    self._tree_k_s[j, 0, :, :T].copy_(k)
                    self._tree_v_s[j, 0, :, :T].copy_(v)
                elif T > 1:
                    kc[0].index_copy_(1, pos_idx % W, k)
                    vc[0].index_copy_(1, pos_idx % W, v)
                out = out[0].transpose(0, 1).reshape(T, self.nh * hd)
                return _lin(out, L["o"])
            # Non-ring (max_len <= window)
            if defer_ring:
                keys = kc.clone()
                vals = vc.clone()
                keys[0].index_copy_(1, pos_idx, k)
                vals[0].index_copy_(1, pos_idx, v)
                self._tree_k_s[j, 0, :, :T].copy_(k)
                self._tree_v_s[j, 0, :, :T].copy_(v)
            else:
                kc[0].index_copy_(1, pos_idx, k)
                vc[0].index_copy_(1, pos_idx, v)
                keys, vals = kc, vc
            if prefill:
                with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                    out = F.scaled_dot_product_attention(q[None], keys[:, :, :T], vals[:, :, :T], is_causal=True, enable_gqa=True, scale=1.0)
            elif T <= 16 and not self.extending:
                out = bmm_attention(q[None], keys, vals, mask, 1.0)
            else:
                out = F.scaled_dot_product_attention(q[None], keys, vals, attn_mask=mask, enable_gqa=True, scale=1.0)
            out = out[0].transpose(0, 1).reshape(T, self.nh * hd)
            return _lin(out, L["o"])

        # Full layer
        if self.kv is not None:
            self.kv.write(j, pos_idx, k.transpose(0, 1), v.transpose(0, 1))
            if T <= 16 and not prefill and not self.extending:
                o = self.kv.attend(j, q, pos_idx[:1], 1.0)
            else:
                end = int(pos_idx[-1]) + 1
                if self._prefill_full_k is not None:
                    self._prefill_full_k[j].index_copy_(1, pos_idx, k)
                    self._prefill_full_v[j].index_copy_(1, pos_idx, v)
                    kd, vd = self._prefill_full_k[j, :, :end], self._prefill_full_v[j, :, :end]
                else:
                    kd, vd = self.kv.dense(j, end)
                with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                    if prefill:
                        o = F.scaled_dot_product_attention(q[None], kd[None], vd[None], is_causal=True, enable_gqa=True, scale=1.0)[0]
                    else:
                        o = F.scaled_dot_product_attention(q[None], kd[None], vd[None], attn_mask=mask[..., :end], enable_gqa=True, scale=1.0)[0]
            return _lin(o.transpose(0, 1).reshape(T, self.nh * hd), L["o"])

        kc, vc = self.k_cache["full"][j], self.v_cache["full"][j]
        kc[0].index_copy_(1, pos_idx, k)
        vc[0].index_copy_(1, pos_idx, v)
        if prefill:
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                out = F.scaled_dot_product_attention(q[None], kc[:, :, :T], vc[:, :, :T], is_causal=True, enable_gqa=True, scale=1.0)
        elif T <= 16 and not self.extending:
            out = bmm_attention(q[None], kc, vc, mask, 1.0)
        else:
            out = F.scaled_dot_product_attention(q[None], kc, vc, attn_mask=mask, enable_gqa=True, scale=1.0)
        return _lin(out[0].transpose(0, 1).reshape(T, self.nh * hd), L["o"])

    def _mlp_dense(self, L: dict, x: torch.Tensor) -> torch.Tensor:
        g = _lin(x, L["g"])
        u = _lin(x, L["u"])
        act = fused("_f_gelu_mul")(g, u) if (self.fuse and x.shape[0] <= 16 and not self.extending) else (F.gelu(g, approximate="tanh") * u)
        return _lin(act, L["down"])

    def _moe_block(self, L: dict, attn_out: torch.Tensor, x_dense: torch.Tensor, x_moe: torch.Tensor, x_unit: torch.Tensor) -> torch.Tensor:
        h1_raw = self._mlp_dense(L, x_dense)
        r = x_unit.float() * L["router_s_scaled"]
        router_logits = F.linear(r.to(self.dtype), L["router_w"])
        probs = F.softmax(router_logits.float(), dim=-1)
        top_w, top_idx = torch.topk(probs, self.topk, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        h2_raw = moe_q4_0(x_moe, top_idx, top_w, L["w13_q"], L["w13_d"], L["w2_q"], L["w2_d"], down_scale=L["down_s"])
        if attn_out.shape[0] <= 16 and not self.extending:
            h1 = rms_norm_f32(h1_raw, L["post_ff_1"], self.eps)
            h2 = rms_norm_f32(h2_raw, L["post_ff_2"], self.eps)
        else:
            h1 = _norm_ref(h1_raw, L["post_ff_1"], self.eps)
            h2 = _norm_ref(h2_raw, L["post_ff_2"], self.eps)
        return h1 + h2

    def forward(
        self,
        ids: torch.Tensor,
        pos_idx: torch.Tensor,
        mask: torch.Tensor,
        prefill: bool = False,
        return_logits: str | bool = True,
        defer_ring: bool = False,
    ) -> torch.Tensor | None:
        h = self.embed_scaled(ids)
        if self.ring and self.count["sliding"] > 0:
            self._ring_prepare(pos_idx, defer_ring_write=defer_ring)
        T = ids.shape[0]
        e = self.eps
        if T <= 16 and not prefill and not self.extending:
            x = rms_norm_f32(h, self.layers[0]["ln1"], e)
            for i, L in enumerate(self.layers):
                a = self._attend(i, x, pos_idx, mask, prefill=False, defer_ring=defer_ring)
                if L["is_moe"]:
                    h, xd, xm, xu = add_rms_norm_triple_f32(h, a, L["post_attn"], L["ffn_norm"], L["pre_ff_2"], e)
                    ffn = self._moe_block(L, h, xd, xm, xu)
                else:
                    h, xd = add_rms_norm_f32(h, a, L["post_attn"], L["ffn_norm"], e)
                    ffn = self._mlp_dense(L, xd)
                h = add_rms_norm_scale_f32(h, ffn, L["post_ff"], L["scalar"], e)
                nxt = self.layers[i + 1]["ln1"] if i + 1 < len(self.layers) else self.final_norm
                x = rms_norm_f32(h, nxt, e)
            if self.ring and self.count["sliding"] > 0 and T > 1 and not defer_ring:
                self.ring_pos.index_copy_(0, pos_idx % self.window, pos_idx)
            self.last_hidden = h
            if not return_logits:
                return None
            return self._head(x[-1:] if return_logits == "last" else x)

        for i, L in enumerate(self.layers):
            x = self.norm(h, L["ln1"])
            a = self._attend(i, x, pos_idx, mask, prefill=prefill, defer_ring=defer_ring)
            h = h + self.norm(a, L["post_attn"])
            if L["is_moe"]:
                xd = self.norm(h, L["ffn_norm"])
                xm = self.norm(h, L["pre_ff_2"])
                xu = _norm_ref(h, None, e)
                ffn = self._moe_block(L, h, xd, xm, xu)
            else:
                ffn = self._mlp_dense(L, self.norm(h, L["ffn_norm"]))
            h = (h + self.norm(ffn, L["post_ff"])) * L["scalar"]
        if self.ring and self.count["sliding"] > 0 and T > 1 and not defer_ring:
            self.ring_pos.index_copy_(0, pos_idx % self.window, pos_idx)
        self.last_hidden = h
        if not return_logits:
            return None
        xn = self.norm(h[-1:] if return_logits == "last" else h, self.final_norm)
        return self._head(xn)

    def commit_linear(self, pos0: torch.Tensor, n: torch.Tensor, k_max: int):
        """Commit accepted rows 0..n from deferred sliding ring verification (graph-safe)."""
        if self.count["sliding"] == 0:
            return
        kk = torch.arange(k_max, device=self.dev, dtype=torch.long)
        pos_dst = pos0 + kk
        slots = (pos_dst % self.window) if self.ring else pos_dst
        # Zero/invalidate ring_pos for rejected entries > n
        if self.ring:
            self.ring_pos.index_copy_(0, slots, torch.where(kk <= n, pos_dst, -1))
        self.k_cache["sliding"].index_copy_(3, slots, self._tree_k_s[:, :, :, :k_max])
        self.v_cache["sliding"].index_copy_(3, slots, self._tree_v_s[:, :, :, :k_max])

    def _attend_tree(self, i: int, x: torch.Tensor, pos0: torch.Tensor, pos_idx: torch.Tensor, slot_idx: torch.Tensor, tree_mask: torch.Tensor) -> torch.Tensor:
        L = self.layers[i]
        t, hd, j = L["type"], L["hd"], self.slot[i]
        T = x.shape[0]
        q, k, v = self._qkv_prep(L, x, pos_idx, prefill=False)
        if t == "sliding":
            kc, vc = self.k_cache["sliding"][j], self.v_cache["sliding"][j]
            self._tree_k_s[j, 0, :, :T].copy_(k)
            self._tree_v_s[j, 0, :, :T].copy_(v)
            if self.ring:
                keys = torch.cat([kc, k[None]], 2)
                vals = torch.cat([vc, v[None]], 2)
                p = pos_idx[:, None]
                old_ok = (self.ring_pos[None, :] >= 0) & (self.ring_pos[None, :] <= p) & (self.ring_pos[None, :] > p - self.window)
                comb = torch.cat([old_ok, tree_mask.bool()], dim=-1)
                mask = torch.where(comb, 0.0, float("-inf")).to(self.dtype)[None, None]
                out = bmm_attention(q[None], keys, vals, mask, 1.0)
            else:
                ar = torch.arange(self.max_len, device=self.dev)
                old_ok = (ar[None, :] < pos0) & (ar[None, :] > pos_idx[:, None] - self.window)
                comb = torch.cat([old_ok, tree_mask.bool()], dim=-1)
                keys = torch.cat([kc, k[None]], 2)
                vals = torch.cat([vc, v[None]], 2)
                mask = torch.where(comb, 0.0, float("-inf")).to(self.dtype)[None, None]
                out = bmm_attention(q[None], keys, vals, mask, 1.0)
            return _lin(out[0].transpose(0, 1).reshape(T, self.nh * hd), L["o"])

        # Full layer tree attention
        if self.kv is not None:
            self.kv.write(j, slot_idx, k.transpose(0, 1), v.transpose(0, 1))
            out = self.kv.attend_tree(j, q, pos0, tree_mask, 1.0)
            return _lin(out.transpose(0, 1).reshape(T, self.nh * hd), L["o"])
        kc, vc = self.k_cache["full"][j], self.v_cache["full"][j]
        kc[0].index_copy_(1, slot_idx, k)
        vc[0].index_copy_(1, slot_idx, v)
        ar = torch.arange(self.max_len, device=self.dev)
        pref = (ar[None, :] < pos0).expand(T, -1)
        tm_bool = pref.clone()
        tm_bool.index_copy_(1, slot_idx, tree_mask.bool())
        mask = torch.where(tm_bool, 0.0, float("-inf")).to(self.dtype)[None, None]
        out = bmm_attention(q[None], kc, vc, mask, 1.0)
        return _lin(out[0].transpose(0, 1).reshape(T, self.nh * hd), L["o"])

    def forward_tree(
        self,
        ids: torch.Tensor,
        pos0: torch.Tensor,
        pos_idx: torch.Tensor,
        slot_idx: torch.Tensor,
        tree_mask: torch.Tensor,
        return_logits: str | bool = True,
    ) -> torch.Tensor:
        """Tree verification forward for T<=16 nodes; defers sliding ring write until commit_tree."""
        T = ids.shape[0]
        assert T <= self.verify_rows, "forward_tree exceeded verify_rows"
        h = self.embed_scaled(ids)
        e = self.eps
        x = rms_norm_f32(h, self.layers[0]["ln1"], e)
        for i, L in enumerate(self.layers):
            a = self._attend_tree(i, x, pos0, pos_idx, slot_idx, tree_mask)
            if L["is_moe"]:
                h, xd, xm, xu = add_rms_norm_triple_f32(h, a, L["post_attn"], L["ffn_norm"], L["pre_ff_2"], e)
                ffn = self._moe_block(L, h, xd, xm, xu)
            else:
                h, xd = add_rms_norm_f32(h, a, L["post_attn"], L["ffn_norm"], e)
                ffn = self._mlp_dense(L, xd)
            h = add_rms_norm_scale_f32(h, ffn, L["post_ff"], L["scalar"], e)
            nxt = self.layers[i + 1]["ln1"] if i + 1 < len(self.layers) else self.final_norm
            x = rms_norm_f32(h, nxt, e)
        self.last_hidden = h
        return self._head(x)

    def commit_tree(self, pos0: torch.Tensor, win_nodes: torch.Tensor, n: torch.Tensor):
        """Compact full KVStore & write only accepted winning branch (<= n) into sliding cache (graph-safe)."""
        k_len = win_nodes.shape[0]
        if self.count["sliding"] > 0:
            kk = torch.arange(k_len, device=self.dev, dtype=torch.long)
            dst_pos = pos0 + kk
            dst_slots = (dst_pos % self.window) if self.ring else dst_pos
            if self.ring:
                self.ring_pos.index_copy_(0, dst_slots, torch.where(kk <= n, dst_pos, -1))
            sk = self._tree_k_s.index_select(3, win_nodes)
            sv = self._tree_v_s.index_select(3, win_nodes)
            self.k_cache["sliding"].index_copy_(3, dst_slots, sk)
            self.v_cache["sliding"].index_copy_(3, dst_slots, sv)
        if self.kv is not None:
            for j in range(self.count["full"]):
                self.kv.compact_slots(j, pos0, win_nodes)
        elif self.count["full"] > 0:
            src = pos0 + win_nodes
            dst = pos0 + torch.arange(k_len, device=self.dev, dtype=torch.long)
            self.k_cache["full"].index_copy_(3, dst, self.k_cache["full"].index_select(3, src))
            self.v_cache["full"].index_copy_(3, dst, self.v_cache["full"].index_select(3, src))

    # ---- Shared KV hooks for Gemma4Assistant (reads last sliding & last full backbone layer) ----

    def attend_shared_sliding(self, q: torch.Tensor, pos_shared: torch.Tensor) -> torch.Tensor:
        """q (1, nh, 1, hd) or (nh, 1, hd) -> (1, nh, 1, hd) reading last sliding layer up to pos_shared."""
        q4 = q[None] if q.dim() == 3 else q
        j = self.count["sliding"] - 1
        kc, vc = self.k_cache["sliding"][j], self.v_cache["sliding"][j]
        if self.ring:
            ok = (self.ring_pos >= 0) & (self.ring_pos <= pos_shared) & (self.ring_pos > pos_shared - self.window)
            mask = torch.where(ok, 0.0, float("-inf")).to(self.dtype)[None, None, None, :]
        else:
            ar = torch.arange(self.max_len, device=self.dev)
            ok = (ar <= pos_shared) & (ar > pos_shared - self.window)
            mask = torch.where(ok, 0.0, float("-inf")).to(self.dtype)[None, None, None, :]
        return bmm_attention(q4, kc, vc, mask, 1.0)

    def attend_shared_full(
        self,
        q: torch.Tensor,
        pos_shared: torch.Tensor,
        sink: int | None = None,
        window: int | None = None,
    ) -> torch.Tensor:
        """q (1, nh, 1, hd) or (nh, 1, hd) -> (1, nh, 1, hd) reading last full layer up to pos_shared."""
        q3 = q[0] if q.dim() == 4 else q
        j = self.count["full"] - 1
        if self.kv is not None:
            if sink is not None and window is not None:
                o = self.kv.attend_window(j, q3, pos_shared.view(1), 1.0, sink=sink, window=window)
            else:
                o = self.kv.attend(j, q3, pos_shared.view(1), 1.0)
            return o[None]
        ar = torch.arange(self.max_len, device=self.dev)
        if sink is not None and window is not None:
            ok = ((ar < sink) | (ar > pos_shared - window)) & (ar <= pos_shared)
        else:
            ok = ar <= pos_shared
        mask = torch.where(ok, 0.0, float("-inf")).to(self.dtype)[None, None, None, :]
        return bmm_attention(q3[None], self.k_cache["full"][j], self.v_cache["full"][j], mask, 1.0)

    def prefill_chunked(
        self,
        ids: torch.Tensor,
        start: int = 0,
        chunk: int = 1024,
        logits_rows: int = 1,
        return_logits: str | bool = True,
    ) -> torch.Tensor:
        chunk = min(chunk, self.window) if self.count["sliding"] > 0 else chunk
        T = ids.shape[0]
        if start == 0:
            self.reset_caches()
        keep, ar = [], torch.arange(self.max_len, device=self.dev)
        self.extending = True
        try:
            if start == 0 and T > chunk and self.kv is not None and self.kv.mode != "bf16" and self.count["full"] > 0:
                hd_f, nkv_f = self.geom["full"]
                need_b = 2 * self.count["full"] * nkv_f * T * hd_f * 2
                st = vram_stats(self.dev.index or 0)
                if st["total_gb"] == 0.0 or (st["free_gb"] - need_b / (1024 ** 3)) > 2.0:
                    self._prefill_full_k = torch.empty((self.count["full"], nkv_f, T, hd_f), device=self.dev, dtype=self.dtype)
                    self._prefill_full_v = torch.empty_like(self._prefill_full_k)
            first_kept = T - logits_rows
            for s0 in range(0, T, chunk):
                s1 = min(T, s0 + chunk)
                pos = torch.arange(start + s0, start + s1, device=self.dev)
                mask = torch.where(ar[None, :] <= pos[:, None], 0.0, float("-inf")).to(self.dtype)[None, None]
                if not return_logits or s1 <= first_kept:
                    self.forward(ids[s0:s1], pos, mask, return_logits=False)
                elif logits_rows == 1 and s1 == T:
                    keep.append(self.forward(ids[s0:s1], pos, mask, return_logits="last"))
                else:
                    lg = self.forward(ids[s0:s1], pos, mask)
                    keep.append(lg[max(0, first_kept - s0):])
                    del lg
                del mask
        finally:
            self.extending = False
            if self._prefill_full_k is not None:
                self._prefill_full_k = None
                self._prefill_full_v = None
                torch.cuda.empty_cache()
        return torch.cat(keep) if keep else torch.empty(0, device=self.dev, dtype=self.dtype)

    def prefill(self, ids: torch.Tensor) -> torch.Tensor:
        T = ids.shape[0]
        if self.ring:
            return self.prefill_chunked(ids, logits_rows=T)
        self.reset_caches()
        pos = torch.arange(T, device=self.dev)
        mask = torch.full((T, self.max_len), float("-inf"), device=self.dev, dtype=self.dtype)
        mask[:, :T] = torch.triu(torch.full((T, T), float("-inf"), device=self.dev, dtype=self.dtype), 1)
        return self.forward(ids, pos, mask[None, None], prefill=True)

    def greedy(self, logits: torch.Tensor, w4: bool = False) -> torch.Tensor:
        if self._eos_idx is not None:
            logits = logits.clone()
            logits.index_fill_(-1, self._eos_idx, float("-inf"))
        return logits.argmax(-1)

    def compile_step(self, on: bool = True):
        self.fuse = on

    def make_step(self, prompt_len: int, first_token: int, w4: bool = False):
        from radan_engine.decode import Qwen3Decoder

        return Qwen3Decoder.make_step(self, prompt_len, first_token, w4)
