"""Qwen3.5-architecture decoder (Qwen3.8-27B, INT4 W4A16) for the decode-lever harness
(docs/decode_levers.md, follow-up G).

Same interface as radan_engine.decode.Qwen3Decoder (prefill, forward, make_step, greedy, attn_impl / rope_impl /
step_attn), so lever_bench.py and the reference benchmarks run unchanged. It reimplements Transformers'
Qwen3_5 text model, with the checkpoint's symmetric INT4 group-128 weights repacked for torch's
tinygemm kernel (codes + 8, zero 0, so each weight dequantises to the checkpoint's q * scale):

  Gated DeltaNet layers (48 of 64):
      mixed = x W_qkv, z = x W_z, b = x W_b, a = x W_a        (W_b, W_a in BF16)
      mixed = silu(depthwise causal conv1d(mixed), kernel 4)  -> q, k (16 heads x 128), v (48 x 128)
      beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias)
      per value head (q, k shared by groups of 3): S = S * exp(g); S += k (beta (v - S^T k))^T;
      o = S^T (l2norm(q) / sqrt(128))  with l2norm(k)        (fp32 state)
      out = (norm(o) * w_norm) * silu(z), then W_out
  Gated attention layers (16 of 64): q and a sigmoid output gate from W_q, zero-centred q/k norms,
      RoPE on the first 64 of 256 dims (text positions make the multi-axis RoPE plain RoPE), GQA 24 / 4
  MLP: SwiGLU. Norms: zero-centred RMSNorm, x * (1 + w). LM head and embeddings in BF16.

attn "sdpa" / rope "ref" follow Transformers' operation order (the original decoder). Prefill uses
Transformers' own chunked delta rule and causal conv, so the recurrent and conv states after the
prompt are the ones Transformers would hold. Steps of more than one row after prefill (a self-spec
verify pass) are not implemented yet.
"""

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from radan_engine.decode import SpecPlan, int4_linear, int4_pack_codes
from radan_engine.gemma4_decode import bmm_attention
from radan_engine.gguf_loader import GGML_Q2_0, GGML_Q4_0, GGUFFile
from radan_engine.kernels import dequant_q2_0_rows, fwht_1024, w2_bonsai, w4_nvfp4, w4_nvfp4_swiglu, w4_q40, w8_fp8
from radan_engine.vram import VRAMGuard, estimate_kv_bytes


# ---- fused helpers (follow-up F3a): pure functions, compiled once; caches and states are written outside
def _zc_norm(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())).type_as(x)


def _f_norm(x, w, eps):
    return _zc_norm(x, w, eps)


def _f_add_norm(h, a, w_next, eps):
    h2 = h + a
    return h2, _zc_norm(h2, w_next, eps)


def _f_silu_mul(g, u):
    return F.silu(g) * u


def _f_delta_step(conv_state, mixed, conv_w, S, b, a, A_log, dt_bias, z, norm_w, eps: float, lk: int, dk: int, lv: int, dv: int):
    """One-token Gated DeltaNet step (as Qwen35Decoder._delta for T = 1), conv as a 4-term sum:
    returns the new conv state, the new recurrent state and the gated-norm output (1, lv * dv)."""
    full = torch.cat([conv_state[0], mixed.t()], -1).to(conv_w.dtype)                 # (C, 4)
    cw = conv_w.float()
    cs = full[:, 0].float() * cw[:, 0]
    for i in range(1, conv_w.shape[-1]):
        cs = cs + full[:, i].float() * cw[:, i]
    conv = F.silu(cs).to(mixed.dtype)                                                  # (C,)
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
    o = (S2 * qa[..., None]).sum(-2).to(mixed.dtype)                                   # (lv, dv)
    of = o.float()
    on = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps)).to(mixed.dtype)
    on = (norm_w * on) * F.silu(z.view(lv, dv).float())
    return full[None, :, 1:], S2, on.to(mixed.dtype).reshape(1, lv * dv)


def _f_delta_verify(conv_state, mixed, conv_w, S, b, a, A_log, dt_bias, z, norm_w, eps: float, lk: int, dk: int, lv: int, dv: int):
    """T-row verify pass of the Gated DeltaNet (as Qwen35Decoder._delta's verify branch, follow-up H), fused:
    the conv as a K-term sum per row, the recurrent rule row by row from S (unrolled, T is static).
    Returns the conv inputs (1, C, K - 1 + T), the state after every row (T, lv, dk, dv), the output (T, lv * dv)."""
    T, K = mixed.shape[0], conv_w.shape[-1]
    full = torch.cat([conv_state[0], mixed.t()], -1).to(conv_w.dtype)                 # (C, K - 1 + T)
    cw = conv_w.float()
    conv = full[:, 0:T].float() * cw[:, 0:1]
    for i in range(1, K):
        conv = conv + full[:, i:i + T].float() * cw[:, i:i + 1]
    conv = F.silu(conv).to(mixed.dtype).t()                                            # (T, C)
    q, k, v = conv.split([lk * dk, lk * dk, lv * dv], -1)
    r = lv // lk
    qa = q.reshape(T, lk, dk).repeat_interleave(r, 1).float()
    ka = k.reshape(T, lk, dk).repeat_interleave(r, 1).float()
    qa = qa * torch.rsqrt((qa * qa).sum(-1, keepdim=True) + 1e-6) / (dk ** 0.5)
    ka = ka * torch.rsqrt((ka * ka).sum(-1, keepdim=True) + 1e-6)
    beta = b.sigmoid().float()                                                         # (T, lv)
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)                         # (T, lv)
    vf = v.reshape(T, lv, dv).float()
    hist, outs = [], []
    for t in range(T):
        S = S * g[t].exp()[:, None, None]
        delta = (vf[t] - (S * ka[t][..., None]).sum(-2)) * beta[t][:, None]
        S = S + ka[t][..., None] * delta[:, None, :]
        hist.append(S)
        outs.append((S * qa[t][..., None]).sum(-2))
    o = torch.stack(outs).to(mixed.dtype)                                              # (T, lv, dv)
    of = o.reshape(-1, dv).float()
    on = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps)).to(mixed.dtype)
    on = (norm_w * on) * F.silu(z.reshape(-1, dv).float())
    return full[None], torch.stack(hist), on.to(mixed.dtype).reshape(T, lv * dv)


def _f_delta_verify_tree(conv_state, mixed, conv_w, S0, b, a, A_log, dt_bias, z, norm_w,
                         eps: float, lk: int, dk: int, lv: int, dv: int,
                         win_idx: torch.Tensor, parents: tuple[int, ...]):
    """Tree-topology Gated DeltaNet verification pass (T <= 16 nodes in topological order)."""
    T, C = len(parents), conv_w.shape[0]
    full = torch.cat([conv_state[0], mixed.t()], -1).to(conv_w.dtype)                 # (C, K - 1 + T)
    gathered = full.index_select(1, win_idx.view(-1)).view(C, T, conv_w.shape[-1]).float()
    conv = F.silu((gathered * conv_w[:, None, :].float()).sum(-1)).to(mixed.dtype).t()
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
        p = parents[t]
        S_prev = S0 if p < 0 else hist[p]
        S = S_prev * g[t].exp()[:, None, None]
        delta = (vf[t] - (S * ka[t][..., None]).sum(-2)) * beta[t][:, None]
        S = S + ka[t][..., None] * delta[:, None, :]
        hist.append(S)
        outs.append((S * qa[t][..., None]).sum(-2))
    o = torch.stack(outs).to(mixed.dtype)
    of = o.reshape(-1, dv).float()
    on = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps)).to(mixed.dtype)
    on = (norm_w * on) * F.silu(z.reshape(-1, dv).float())
    return full[None], torch.stack(hist), on.to(mixed.dtype).reshape(T, lv * dv)


def _f_qk_rope(q, k, qn, kn, cos, sin, rot: int, eps: float):
    def rope(x):
        r, pz = x[..., :rot], x[..., rot:]
        h = rot // 2
        return torch.cat([r * cos + torch.cat([-r[..., h:], r[..., :h]], -1) * sin, pz], -1)
    return rope(_zc_norm(q, qn, eps)).transpose(0, 1), rope(_zc_norm(k, kn, eps)).transpose(0, 1)


def _f_gate(out, gate):
    return out * torch.sigmoid(gate)


_FUSED = {}


def fused(name):
    if name not in _FUSED:
        import torch._dynamo
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        _FUSED[name] = torch.compile(globals()[name], dynamic=False, options={"triton.cudagraphs": False})
    return _FUSED[name]


def is_qwen35(hf_model) -> bool:
    mt = getattr(hf_model.config, "model_type", "")
    return mt.startswith("qwen3_5")


def _tinygemm_from_packed(mod):
    """PackedLinear (compressed-tensors symmetric INT4, group g) -> tinygemm operands, exactly q * scale."""
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
    q = unpack_from_int32(mod.weight_packed, 4, torch.Size((mod.out_features, mod.in_features))).to(torch.int32)
    scale = mod.weight_scale.float()
    return int4_pack_codes(q + 8, scale, -8 * scale, mod.group_size)


class Qwen35Decoder:
    def __init__(self, hf_model, max_len: int, attn: str = "sdpa", rope: str = "ref"):
        self.attn_impl, self.rope_impl, self.step_attn = attn, rope, "cudnn"
        cfg = hf_model.config.get_text_config()
        lm = hf_model.model.language_model if hasattr(hf_model.model, "language_model") else hf_model.model
        self.cfg = cfg
        self.d = cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        self.dev, self.dtype, self.max_len = hf_model.device, torch.bfloat16, max_len
        self.nh, self.nkv, self.hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.lk, self.lv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        self.dk, self.dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        self.conv_k = cfg.linear_conv_kernel_dim
        self.embed = lm.embed_tokens.weight
        self.embed_q2 = None
        self.embed_hdmd = None
        self.final_norm = lm.norm.weight
        self.lm_head = hf_model.lm_head.weight
        self.head_q2 = None
        self.hdmd_signs = {}
        self.types = ["delta" if t == "linear_attention" else "attn" for t in cfg.layer_types]
        self.layers, self.slot = [], []
        count = {"delta": 0, "attn": 0}

        def take(mod):
            """tinygemm operands for a packed layer, freeing the checkpoint's packed buffers."""
            w = _tinygemm_from_packed(mod)
            for b in ("weight_packed", "weight_scale"):
                delattr(mod, b)
            return w

        with torch.no_grad():
            for i, layer in enumerate(lm.layers):
                t = self.types[i]
                L = {"type": t, "ln1": layer.input_layernorm.weight, "ln2": layer.post_attention_layernorm.weight,
                     "g": take(layer.mlp.gate_proj), "u": take(layer.mlp.up_proj), "down": take(layer.mlp.down_proj)}
                if t == "delta":
                    la = layer.linear_attn
                    L.update({"qkv": take(la.in_proj_qkv), "z": take(la.in_proj_z), "out": take(la.out_proj),
                              "b": la.in_proj_b.weight, "a": la.in_proj_a.weight, "conv": la.conv1d.weight.squeeze(1),
                              "A_log": la.A_log, "dt_bias": la.dt_bias, "norm": la.norm.weight})
                else:
                    a = layer.self_attn
                    L.update({"q": take(a.q_proj), "k": take(a.k_proj), "v": take(a.v_proj), "o": take(a.o_proj),
                              "qn": a.q_norm.weight, "kn": a.k_norm.weight})
                self.layers.append(L)
                self.slot.append(count[t])
                count[t] += 1
                torch.cuda.empty_cache()
        rp = cfg.rope_parameters
        rot = int(self.hd * rp.get("partial_rotary_factor", 1.0))
        self._finish_init(max_len, rot, float(rp["rope_theta"]), count)

    def _finish_init(self, max_len: int, rot: int, theta: float, count: dict[str, int]):
        self.rot = rot
        self.theta = theta
        self.n_attn = count["attn"]
        self.n_delta = count["delta"]
        for L in self.layers:
            if L["type"] == "delta" and "ba" not in L and L["b"].dtype == L["a"].dtype:
                L["ba"] = torch.cat([L["b"], L["a"]], dim=0).contiguous()
        # fused q/k norm weights (L1): per attention layer, (nh + nkv, hd) of (1 + norm weight)
        ws = [torch.cat([(1 + l["qn"].float()).expand(self.nh, -1), (1 + l["kn"].float()).expand(self.nkv, -1)])
              for l in self.layers if l["type"] == "attn"]
        self.qk_w = torch.stack(ws).to(self.dtype).contiguous()                       # (n_attn, nh + nkv, hd)
        self.set_max_len(max_len)
        conv_dim = 2 * self.lk * self.dk + self.lv * self.dv
        self.conv_state = torch.zeros(count["delta"], 1, conv_dim, self.conv_k - 1, device=self.dev, dtype=self.dtype)
        self.rec_state = torch.zeros(count["delta"], 1, self.lv, self.dk, self.dv, device=self.dev, dtype=torch.float32)
        self.verify_rows = 0          # > 0 after enable_verify(rows): multi-row steps keep per-row states (follow-up H)
        self.extending = False        # prefill_chunked: multi-row chunks continue the recurrent / conv state (follow-up I)
        self.fuse = False             # F3a: fused helpers for one-token steps (compile_step)
        self.last_hidden = None       # pre-final-norm hidden states of the last forward (T, d)
        self.w4, self.w4_head, self.draft_vocab = None, None, None
        self.eos_ids: tuple[int, ...] = ()
        self._eos_idx: torch.Tensor | None = None
        self.plan = SpecPlan()

    def set_eos_mask(self, eos_ids: tuple[int, ...] = ()):
        """Mask token IDs during greedy selection (e.g. matching llama-server ignore_eos=True)."""
        self.eos_ids = tuple(int(e) for e in eos_ids)
        self._eos_idx = torch.tensor(self.eos_ids, device=self.dev, dtype=torch.long) if self.eos_ids else None

    @classmethod
    def from_gguf(
        cls,
        gguf_path: str,
        max_len: int = 2048,
        device: str = "cuda",
        attn: str = "fast",
        rope: str = "ref",
        kv_mode: str | None = None,
        vram_guard: VRAMGuard | None = None,
    ) -> "Qwen35Decoder":
        """Load a Qwen3.5 / Ternary Bonsai 2.5 GGUF checkpoint (Q2_0 + prism.hadamard)."""
        self = cls.__new__(cls)
        self.attn_impl, self.rope_impl, self.step_attn = attn, rope, "cudnn"
        self.cfg = None
        self.dev = torch.device(device)
        self.dtype = torch.bfloat16
        self.max_len = max_len
        self.kv_mode = kv_mode
        guard = vram_guard or VRAMGuard(device=self.dev.index or 0)
        guard.snapshot("qwen35_gguf_before")

        with GGUFFile(gguf_path) as gf:
            m = gf.meta
            self.d = int(m["qwen35.embedding_length"])
            self.eps = float(m["qwen35.attention.layer_norm_rms_epsilon"])
            self.nh = int(m["qwen35.attention.head_count"])
            self.nkv = int(m["qwen35.attention.head_count_kv"])
            self.hd = int(m["qwen35.attention.key_length"])
            self.lk = int(m["qwen35.ssm.group_count"])
            self.lv = int(m["qwen35.ssm.time_step_rank"])
            self.dk = int(m["qwen35.ssm.state_size"])
            self.dv = int(m["qwen35.ssm.inner_size"]) // self.lv
            self.conv_k = int(m["qwen35.ssm.conv_kernel"])
            rot = int(m["qwen35.rope.dimension_count"])
            theta = float(m["qwen35.rope.freq_base"])
            full_iv = int(m.get("qwen35.full_attention_interval", 4))
            n_nextn = int(m.get("qwen35.nextn_predict_layers", 0))
            n_layers = int(m["qwen35.block_count"]) - n_nextn
            self.types = ["attn" if (i + 1) % full_iv == 0 else "delta" for i in range(n_layers)]
            n_attn = sum(1 for t in self.types if t == "attn")
            n_delta = n_layers - n_attn
            conv_dim = 2 * self.lk * self.dk + self.lv * self.dv

            trunk_bytes = sum(
                info.nbytes for k, info in gf.tensors.items()
                if not any(k.startswith(f"blk.{n_layers + j}.") for j in range(max(n_nextn, 1)))
            )
            kv_bytes = estimate_kv_bytes(n_attn, self.nkv, self.hd, max_len, mode=kv_mode)
            delta_bytes = n_delta * (conv_dim * (self.conv_k - 1) * 2 + self.lv * self.dk * self.dv * 4)
            guard.check_fit(trunk_bytes + kv_bytes + delta_bytes + 512 * 1024 * 1024, f"Qwen35Decoder.from_gguf(max_len={max_len})")

            # Hadamard signs (prism.hadamard.*)
            self.hdmd_signs = {}
            hdmd_names = set(m.get("prism.hadamard.weight_names", []))
            hdmd_inv = set(m.get("prism.hadamard.inverse_weight_names", []))
            if hdmd_names or hdmd_inv:
                assert int(m.get("prism.hadamard.block_size", 1024)) == 1024, "only block_size=1024 is supported"
                widths = [int(w) for w in m["prism.hadamard.sign_widths"]]
                vals = m["prism.hadamard.sign_values"]
                off = 0
                for w in widths:
                    self.hdmd_signs[w] = torch.tensor(vals[off:off + w], device=self.dev, dtype=torch.float32)
                    off += w

            # GDN V-head untiling permutation: (nvk, nk) -> (nk, nvk)
            r = self.lv // self.lk
            idx_v = torch.arange(self.lv, device=self.dev).view(r, self.lk).t().reshape(-1)
            idx_vd = (idx_v[:, None] * self.dv + torch.arange(self.dv, device=self.dev)[None, :]).reshape(-1)

            def load_proj(name: str, row_perm: torch.Tensor | None = None, slice_off: int = 0):
                info = gf.tensors[name]
                signs = self.hdmd_signs.get(info.shape[1]) if name in hdmd_names else None
                if info.ggml_type == GGML_Q2_0:
                    qp, d_sc = gf.load_q2_0(name, device=self.dev)
                    if row_perm is not None:
                        if slice_off == 0:
                            qp, d_sc = qp[row_perm].contiguous(), d_sc[row_perm].contiguous()
                        else:
                            qp[slice_off:] = qp[slice_off + row_perm]
                            d_sc[slice_off:] = d_sc[slice_off + row_perm]
                    return ("q2_0", qp, d_sc, signs)
                if info.ggml_type == GGML_Q4_0:
                    qp, d_sc = gf.load_q4_0(name, device=self.dev)
                    if row_perm is not None:
                        if slice_off == 0:
                            qp, d_sc = qp[row_perm].contiguous(), d_sc[row_perm].contiguous()
                        else:
                            qp[slice_off:] = qp[slice_off + row_perm]
                            d_sc[slice_off:] = d_sc[slice_off + row_perm]
                    return ("q4_0", qp, d_sc, signs)
                w = gf.read_tensor(name, device=self.dev, dtype=self.dtype)
                if row_perm is not None:
                    if slice_off == 0:
                        w = w[row_perm].contiguous()
                    else:
                        w[slice_off:] = w[slice_off + row_perm]
                return ("dense", w, None, signs)

            def load_norm(name: str) -> torch.Tensor:
                # llama.cpp stores (1 + w) directly; subtract 1.0 to match _zc_norm
                return (gf.read_tensor(name, device=self.dev, dtype=torch.float32) - 1.0).to(self.dtype)

            emb_info = gf.tensors["token_embd.weight"]
            if emb_info.ggml_type == GGML_Q2_0:
                self.embed_q2 = gf.load_q2_0("token_embd.weight", device=self.dev)
                self.embed = None
            else:
                self.embed_q2 = None
                self.embed = gf.read_tensor("token_embd.weight", device=self.dev, dtype=self.dtype)
            self.embed_hdmd = self.hdmd_signs.get(self.d) if "token_embd.weight" in hdmd_inv else None
            self.final_norm = load_norm("output_norm.weight")

            out_name = "output.weight" if "output.weight" in gf else "token_embd.weight"
            head_proj = load_proj(out_name)
            if head_proj[0] == "dense" and head_proj[3] is None:
                self.lm_head = head_proj[1]
                self.head_q2 = None
            else:
                self.lm_head = None
                self.head_q2 = head_proj

            self.layers, self.slot = [], []
            count = {"delta": 0, "attn": 0}
            qkv_v_off = 2 * self.lk * self.dk
            with torch.no_grad():
                for i in range(n_layers):
                    t = self.types[i]
                    p = f"blk.{i}"
                    g = load_proj(f"{p}.ffn_gate.weight")
                    u = load_proj(f"{p}.ffn_up.weight")
                    down = load_proj(f"{p}.ffn_down.weight")
                    L = {
                        "type": t,
                        "ln1": load_norm(f"{p}.attn_norm.weight"),
                        "ln2": load_norm(f"{p}.post_attention_norm.weight"),
                        "g": g,
                        "u": u,
                        "down": down,
                        "mlp_x_hdmd": g[3] if (g[3] is u[3]) else None,
                    }
                    if t == "delta":
                        qkv = load_proj(f"{p}.attn_qkv.weight", row_perm=idx_vd, slice_off=qkv_v_off)
                        z = load_proj(f"{p}.attn_gate.weight", row_perm=idx_vd)
                        conv = gf.read_tensor(f"{p}.ssm_conv1d.weight", device=self.dev, dtype=self.dtype)
                        conv[qkv_v_off:] = conv[qkv_v_off + idx_vd]
                        b = gf.read_tensor(f"{p}.ssm_beta.weight", device=self.dev, dtype=self.dtype)[idx_v].contiguous()
                        a = gf.read_tensor(f"{p}.ssm_alpha.weight", device=self.dev, dtype=self.dtype)[idx_v].contiguous()
                        ssm_a = gf.read_tensor(f"{p}.ssm_a", device=self.dev, dtype=torch.float32)[idx_v]
                        A_log = torch.log(-ssm_a.clamp_max(-1e-30)).contiguous()
                        dt_bias = gf.read_tensor(f"{p}.ssm_dt.bias", device=self.dev, dtype=torch.float32)[idx_v].contiguous()
                        L.update({
                            "qkv": qkv,
                            "z": z,
                            "out": load_proj(f"{p}.ssm_out.weight"),
                            "b": b,
                            "a": a,
                            "conv": conv,
                            "A_log": A_log,
                            "dt_bias": dt_bias,
                            "norm": gf.read_tensor(f"{p}.ssm_norm.weight", device=self.dev, dtype=self.dtype),
                            "x_hdmd": qkv[3] if (qkv[3] is z[3]) else None,
                        })
                    else:
                        q = load_proj(f"{p}.attn_q.weight")
                        k = load_proj(f"{p}.attn_k.weight")
                        v = load_proj(f"{p}.attn_v.weight")
                        L.update({
                            "q": q,
                            "k": k,
                            "v": v,
                            "o": load_proj(f"{p}.attn_output.weight"),
                            "qn": load_norm(f"{p}.attn_q_norm.weight"),
                            "kn": load_norm(f"{p}.attn_k_norm.weight"),
                            "x_hdmd": q[3] if (q[3] is k[3] and k[3] is v[3]) else None,
                        })
                    self.layers.append(L)
                    self.slot.append(count[t])
                    count[t] += 1

        self._finish_init(max_len, rot, theta, count)
        guard.assert_no_spill("qwen35_gguf")
        return self

    @classmethod
    def from_nvfp4(
        cls,
        model_dir: str,
        max_len: int = 2048,
        device: str = "cuda",
        attn: str = "fast",
        rope: str = "fused",
        kv_mode: str | None = None,
        vram_guard: VRAMGuard | None = None,
    ) -> "Qwen35Decoder":
        """Load a ModelOpt mixed NVFP4 (MLP / lm_head) + FP8 (attn / linear_attn) Qwen3.5/3.8 checkpoint."""
        import json
        from pathlib import Path
        from safetensors import safe_open

        self = cls.__new__(cls)
        self.attn_impl, self.rope_impl, self.step_attn = attn, rope, "cudnn"
        root = Path(model_dir)
        raw_cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        tc = raw_cfg.get("text_config", raw_cfg)
        self.cfg = tc
        self.dev = torch.device(device)
        self.dtype = torch.bfloat16
        self.max_len = max_len
        self.kv_mode = kv_mode
        guard = vram_guard or VRAMGuard(device=self.dev.index or 0)
        guard.snapshot("qwen35_nvfp4_before")

        self.d = int(tc["hidden_size"])
        self.eps = float(tc["rms_norm_eps"])
        self.nh, self.nkv, self.hd = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"])
        self.lk, self.lv = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"])
        self.dk, self.dv = int(tc["linear_key_head_dim"]), int(tc["linear_value_head_dim"])
        self.conv_k = int(tc["linear_conv_kernel_dim"])
        self.types = ["delta" if t == "linear_attention" else "attn" for t in tc["layer_types"]]
        n_layers = len(self.types)
        n_attn = sum(1 for t in self.types if t == "attn")
        n_delta = n_layers - n_attn
        conv_dim = 2 * self.lk * self.dk + self.lv * self.dv

        idx_file = root / "model.safetensors.index.json"
        if idx_file.exists():
            weight_map = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
            shard_files = sorted({root / fname for fname in weight_map.values()})
        else:
            shard_files = sorted(root.glob("model*.safetensors"))
        raw: dict[str, torch.Tensor] = {}
        total_wbytes = 0
        for sf_path in shard_files:
            with safe_open(str(sf_path), framework="pt", device=device) as sf:
                for k in sf.keys():
                    if k.startswith("model.visual.") or k.startswith("mtp.") or k.endswith(".input_scale"):
                        continue
                    t = sf.get_tensor(k)
                    total_wbytes += t.numel() * t.element_size()
                    raw[k] = t

        kv_bytes = estimate_kv_bytes(n_attn, self.nkv, self.hd, max_len, mode=kv_mode)
        delta_bytes = n_delta * (conv_dim * (self.conv_k - 1) * 2 + self.lv * self.dk * self.dv * 4)
        guard.check_fit(total_wbytes + kv_bytes + delta_bytes + 512 * 1024 * 1024 - total_wbytes, f"Qwen35Decoder.from_nvfp4(max_len={max_len})")

        lm_prefix = "model.language_model." if "model.language_model.embed_tokens.weight" in raw else "model."
        self.embed = raw.pop(f"{lm_prefix}embed_tokens.weight").to(self.dtype)
        self.embed_q2 = None
        self.embed_hdmd = None
        self.hdmd_signs = {}
        self.final_norm = raw.pop(f"{lm_prefix}norm.weight").to(self.dtype)

        def take_proj(prefix: str):
            w = raw.pop(f"{prefix}.weight")
            s2 = raw.pop(f"{prefix}.weight_scale_2", None)
            sc = raw.pop(f"{prefix}.weight_scale", None)
            if s2 is not None:
                return ("nvfp4", w.contiguous(), sc.contiguous(), s2.float())
            if sc is not None and w.dtype == torch.float8_e4m3fn:
                return ("fp8", w.contiguous(), sc.float(), None)
            return ("dense", w.to(self.dtype).contiguous(), None, None)

        if "lm_head.weight" in raw:
            self.head_q2 = take_proj("lm_head")
            self.lm_head = None
        else:
            self.head_q2 = None
            self.lm_head = self.embed

        self.layers, self.slot = [], []
        count = {"delta": 0, "attn": 0}
        with torch.no_grad():
            for i in range(n_layers):
                t = self.types[i]
                p = f"{lm_prefix}layers.{i}"
                L = {
                    "type": t,
                    "ln1": raw.pop(f"{p}.input_layernorm.weight").to(self.dtype),
                    "ln2": raw.pop(f"{p}.post_attention_layernorm.weight").to(self.dtype),
                    "g": take_proj(f"{p}.mlp.gate_proj"),
                    "u": take_proj(f"{p}.mlp.up_proj"),
                    "down": take_proj(f"{p}.mlp.down_proj"),
                }
                if t == "delta":
                    la = f"{p}.linear_attn"
                    L.update({
                        "qkv": take_proj(f"{la}.in_proj_qkv"),
                        "z": take_proj(f"{la}.in_proj_z"),
                        "out": take_proj(f"{la}.out_proj"),
                        "b": raw.pop(f"{la}.in_proj_b.weight").to(self.dtype).contiguous(),
                        "a": raw.pop(f"{la}.in_proj_a.weight").to(self.dtype).contiguous(),
                        "conv": raw.pop(f"{la}.conv1d.weight").squeeze(1).to(self.dtype).contiguous(),
                        "A_log": raw.pop(f"{la}.A_log").contiguous(),
                        "dt_bias": raw.pop(f"{la}.dt_bias").contiguous(),
                        "norm": raw.pop(f"{la}.norm.weight").to(self.dtype).contiguous(),
                    })
                else:
                    sa = f"{p}.self_attn"
                    L.update({
                        "q": take_proj(f"{sa}.q_proj"),
                        "k": take_proj(f"{sa}.k_proj"),
                        "v": take_proj(f"{sa}.v_proj"),
                        "o": take_proj(f"{sa}.o_proj"),
                        "qn": raw.pop(f"{sa}.q_norm.weight").to(self.dtype),
                        "kn": raw.pop(f"{sa}.k_norm.weight").to(self.dtype),
                    })
                self.layers.append(L)
                self.slot.append(count[t])
                count[t] += 1
        raw.clear()
        rp = tc.get("rope_parameters") or {}
        rot = int(self.hd * rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 1.0)))
        theta = float(rp.get("rope_theta", tc.get("rope_theta", 10000.0)))
        self._finish_init(max_len, rot, theta, count)
        guard.assert_no_spill("qwen35_nvfp4")
        return self

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        if self.embed_q2 is not None:
            e = dequant_q2_0_rows(self.embed_q2[0], self.embed_q2[1], ids, dtype=self.dtype)
            if self.embed_hdmd is not None:
                return fwht_1024(e, self.embed_hdmd, inverse=True)
            return e
        return self.embed[ids]

    @staticmethod
    def _hdmd(x: torch.Tensor, signs: torch.Tensor | None) -> torch.Tensor:
        return fwht_1024(x, signs, inverse=False) if signs is not None else x

    @staticmethod
    def _lin(x: torch.Tensor, w, apply_hdmd: bool = True) -> torch.Tensor:
        if isinstance(w, tuple) and len(w) >= 3 and isinstance(w[0], str):
            kind = w[0]
            if kind == "nvfp4":
                return w4_nvfp4(x, w[1], w[2], w[3])
            if kind == "fp8":
                return w8_fp8(x, w[1], w[2])
            _, qp, d_sc, signs = w
            if apply_hdmd and signs is not None:
                x = fwht_1024(x, signs, inverse=False)
            if kind == "q2_0":
                return w2_bonsai(x, qp, d_sc)
            if kind == "q4_0":
                return w4_q40(x, qp, d_sc)
            return F.linear(x, qp)
        return int4_linear(x, w)

    def _head(self, x: torch.Tensor) -> torch.Tensor:
        if self.head_q2 is not None:
            return self._lin(x, self.head_q2)
        return F.linear(x, self.lm_head)

    def set_max_len(self, max_len: int):
        """(Re)allocate the attention layers' KV cache and the RoPE tables for max_len positions."""
        self.max_len = max_len
        self.k_cache = self.v_cache = None
        torch.cuda.empty_cache()
        inv = 1.0 / (self.theta ** (torch.arange(0, self.rot, 2, dtype=torch.float, device=self.dev) / self.rot))
        ang = torch.arange(max_len, device=self.dev, dtype=torch.float32)[:, None] * inv[None]
        emb = torch.cat([ang, ang], -1)
        self.cos, self.sin = emb.cos().to(self.dtype), emb.sin().to(self.dtype)
        sign = torch.cat([-torch.ones(self.rot // 2), torch.ones(self.rot // 2)]).to(self.dev, self.dtype)
        self.sin_signed = self.sin * sign
        self.kv = None
        if getattr(self, "kv_mode", None):        # follow-up L: KVStore (Triton decode attention, optional int8 / int4)
            from radan_engine.kv import KVStore
            self.kv = KVStore(self.n_attn, self.nkv, max_len, self.hd, self.kv_mode, self.dev)
            self.k_cache = self.v_cache = torch.zeros(1, 1, 1, 1, 1, device=self.dev, dtype=self.dtype)
            return
        self.k_cache = torch.zeros(self.n_attn, 1, self.nkv, max_len, self.hd, device=self.dev, dtype=self.dtype)
        self.v_cache = torch.zeros_like(self.k_cache)

    def set_kv(self, mode):
        """Follow-up L: None (BF16 cache, batched-matmul attention), "bf16" (Triton split-KV attention), "int8", "int4"."""
        self.kv_mode = mode
        self.set_max_len(self.max_len)

    def prefill_chunked(self, ids: torch.Tensor, start: int = 0, chunk: int = 2048, logits_rows: int = 1, w4: bool = False):
        """As Qwen3Decoder.prefill_chunked; the DeltaNet layers run each chunk with Transformers' chunked delta
        rule from the current recurrent state, and the conv from the current conv state."""
        T = ids.shape[0]
        if start == 0:
            self.k_cache.zero_()
            self.v_cache.zero_()
            self.conv_state.zero_()
            self.rec_state.zero_()
        keep, ar = [], torch.arange(self.max_len, device=self.dev)
        self.extending = True
        try:
            first_kept = T - logits_rows
            for s0 in range(0, T, chunk):
                s1 = min(T, s0 + chunk)
                pos = torch.arange(start + s0, start + s1, device=self.dev)
                mask = torch.where(ar[None, :] <= pos[:, None], 0.0, float("-inf")).to(self.dtype)[None, None]
                if s1 <= first_kept:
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
        return torch.cat(keep)

    def snapshot(self):
        """The recurrent and conv states change on every step; the attention KV cache only past the prompt."""
        return self.rec_state.clone(), self.conv_state.clone()

    def restore(self, snap):
        self.rec_state.copy_(snap[0])
        self.conv_state.copy_(snap[1])

    # ---- building blocks -------------------------------------------------------------------------
    def norm(self, x, w):
        """Qwen3_5RMSNorm: fp32, rsqrt(mean + eps), times (1 + w) in fp32."""
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * (1.0 + w.float())).type_as(x)

    @staticmethod
    def _rot_half(x):
        h = x.shape[-1] // 2
        return torch.cat([-x[..., h:], x[..., :h]], dim=-1)

    def _rope(self, x, pos_idx):
        cos, sin = self.cos[pos_idx][:, None], self.sin[pos_idx][:, None]           # (T, 1, rot)
        r, p = x[..., :self.rot], x[..., self.rot:]
        return torch.cat([r * cos + self._rot_half(r) * sin, p], -1)

    def _mlp(self, i, x):
        L = self.layers[i]
        mlp_hdmd = L.get("mlp_x_hdmd")
        g_w, u_w = L["g"], L["u"]
        if isinstance(g_w, tuple) and g_w[0] == "nvfp4" and isinstance(u_w, tuple) and u_w[0] == "nvfp4":
            return self._lin(w4_nvfp4_swiglu(x, g_w[1], g_w[2], g_w[3], u_w[1], u_w[2], u_w[3]), L["down"])
        xh = self._hdmd(x, mlp_hdmd)
        apply_each = mlp_hdmd is None
        g = self._lin(xh, g_w, apply_hdmd=apply_each)
        u = self._lin(xh, u_w, apply_hdmd=apply_each)
        if self.fuse and x.shape[0] <= 16:
            return self._lin(fused("_f_silu_mul")(g, u), L["down"])
        return self._lin(F.silu(g) * u, L["down"])

    def _attention(self, i, x, pos_idx, mask, prefill):
        L, j = self.layers[i], self.slot[i]
        T = x.shape[0]
        x_hdmd = L.get("x_hdmd")
        xh = self._hdmd(x, x_hdmd)
        apply_each = x_hdmd is None
        qg = self._lin(xh, L["q"], apply_hdmd=apply_each).view(T, self.nh, 2 * self.hd)
        q, gate = qg.chunk(2, dim=-1)
        gate = gate.reshape(T, -1)
        k = self._lin(xh, L["k"], apply_hdmd=apply_each).view(T, self.nkv, self.hd)
        v = self._lin(xh, L["v"], apply_hdmd=apply_each).view(T, self.nkv, self.hd)
        if self.kv is not None:
            return self._attention_kv(L, j, T, q, k, v, gate, pos_idx, mask, prefill)
        if self.fuse and T <= 16 and not prefill and not self.extending:   # one-token steps and verify passes
            cos, sin = self.cos[pos_idx][:, None], self.sin[pos_idx][:, None]
            q, k = fused("_f_qk_rope")(q, k, L["qn"], L["kn"], cos, sin, self.rot, self.eps)
            v = v.transpose(0, 1)
            kc, vc = self.k_cache[j], self.v_cache[j]
            kc[0].index_copy_(1, pos_idx, k)
            vc[0].index_copy_(1, pos_idx, v)
            out = bmm_attention(q[None], kc, vc, mask, self.hd ** -0.5)
            return self._lin(fused("_f_gate")(out[0].transpose(0, 1).reshape(T, -1), gate), L["o"])
        if self.rope_impl == "fused":
            # zero-centred q/k norm with (1 + w) folded into the RoPE tables on the rotated dims
            qk = F.rms_norm(torch.cat([q, k], 1), (self.hd,), None, self.eps) * self.qk_w[j]   # weight before RoPE
            cos, sin = self.cos[pos_idx][:, None], self.sin_signed[pos_idx][:, None]
            r = qk[..., :self.rot]
            qk = torch.cat([torch.addcmul(r * cos, torch.roll(r, self.rot // 2, -1), sin), qk[..., self.rot:]], -1)
            q, k = qk[:, :self.nh], qk[:, self.nh:]
        else:
            q, k = self.norm(q, L["qn"]), self.norm(k, L["kn"])
            q, k = self._rope(q, pos_idx), self._rope(k, pos_idx)
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        kc, vc = self.k_cache[j], self.v_cache[j]
        kc[0].index_copy_(1, pos_idx, k)
        vc[0].index_copy_(1, pos_idx, v)
        scale = self.hd ** -0.5
        if self.attn_impl == "fast" and prefill:
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                out = F.scaled_dot_product_attention(q[None], kc[:, :, :T], vc[:, :, :T], is_causal=True, enable_gqa=True, scale=scale)
        elif self.attn_impl == "fast" and T <= 16:
            out = bmm_attention(q[None], kc, vc, mask, scale)
        else:
            out = F.scaled_dot_product_attention(q[None], kc, vc, attn_mask=mask, enable_gqa=True, scale=scale)
        out = out[0].transpose(0, 1).reshape(T, -1) * torch.sigmoid(gate)
        return self._lin(out, L["o"])

    def _delta(self, i, x, prefill):
        from transformers.models.qwen3_5.modeling_qwen3_5 import causal_conv1d_fn, torch_chunk_gated_delta_rule
        L, j = self.layers[i], self.slot[i]
        T = x.shape[0]
        x_hdmd = L.get("x_hdmd")
        xh = self._hdmd(x, x_hdmd)
        apply_each = x_hdmd is None
        mixed = self._lin(xh, L["qkv"], apply_hdmd=apply_each)                        # (T, conv_dim)
        z = self._lin(xh, L["z"], apply_hdmd=apply_each).view(T, self.lv, self.dv)
        if T <= 16 and not prefill and not self.extending:
            xp = F.pad(x, (0, 0, 0, 16 - T)) if T < 16 else x
            if "ba" in L:
                b, a = F.linear(xp, L["ba"])[:T].chunk(2, dim=-1)
            else:
                b, a = F.linear(xp, L["b"])[:T], F.linear(xp, L["a"])[:T]
        else:
            b, a = F.linear(x, L["b"]), F.linear(x, L["a"])
        if self.fuse and T == 1 and not prefill and not self.extending:
            nc, S2, on = fused("_f_delta_step")(self.conv_state[j], mixed, L["conv"], self.rec_state[j][0], b, a, L["A_log"],
                                                L["dt_bias"], z, L["norm"], self.eps, self.lk, self.dk, self.lv, self.dv)
            self.conv_state[j].copy_(nc)
            self.rec_state[j][0].copy_(S2)
            return self._lin(on, L["out"])
        if self.fuse and 1 < T <= self.verify_rows and not prefill and not self.extending:   # fused verify pass (H + F3a)
            full, hist, on = fused("_f_delta_verify")(self.conv_state[j], mixed, L["conv"], self.rec_state[j][0], b, a, L["A_log"],
                                                      L["dt_bias"], z, L["norm"], self.eps, self.lk, self.dk, self.lv, self.dv)
            self.conv_full[j, ..., :full.shape[-1]].copy_(full)
            self.rec_hist[j, :T].copy_(hist)
            return self._lin(on, L["out"])
        mt = mixed.t()[None]                                                          # (1, C, T)
        if self.extending and T > 1:
            full = torch.cat([self.conv_state[j], mt], -1).to(L["conv"].dtype)
            self.conv_state[j].copy_(full[..., -(self.conv_k - 1):])
            conv = F.silu(F.conv1d(full, L["conv"].unsqueeze(1), None, padding=0, groups=full.shape[1])[..., -T:]).to(mt.dtype)
        elif prefill:
            self.conv_state[j].copy_(F.pad(mt, (self.conv_k - 1 - T, 0))[..., -(self.conv_k - 1):] if T < self.conv_k - 1
                                     else mt[..., -(self.conv_k - 1):])
            conv = causal_conv1d_fn(mt, L["conv"], None, activation="silu")
        else:
            assert T == 1 or T <= self.verify_rows, "multi-row steps need enable_verify(rows) first"
            full = torch.cat([self.conv_state[j], mt], -1).to(L["conv"].dtype)
            if T == 1:
                self.conv_state[j].copy_(full[..., 1:])
            else:
                self.conv_full[j, ..., :full.shape[-1]].copy_(full)      # commit() re-cuts the conv state from it
            conv = F.silu(F.conv1d(full, L["conv"].unsqueeze(1), None, padding=0, groups=full.shape[1])[..., -T:]).to(mt.dtype)
        q, k, v = conv[0].t().split([self.lk * self.dk, self.lk * self.dk, self.lv * self.dv], -1)
        q, k, v = q.reshape(T, self.lk, self.dk), k.reshape(T, self.lk, self.dk), v.reshape(T, self.lv, self.dv)
        beta = b.sigmoid()
        g = -L["A_log"].float().exp() * F.softplus(a.float() + L["dt_bias"])
        if prefill or (self.extending and T > 1):
            o, s = torch_chunk_gated_delta_rule(q[None], k[None], v[None], g=g[None], beta=beta[None],
                                                initial_state=None if prefill else self.rec_state[j],
                                                output_final_state=True, use_qk_l2norm_in_kernel=True)
            self.rec_state[j].copy_(s)
            o = o[0]                                                                  # (T, lv, dv)
        else:
            r = self.lv // self.lk
            qa = q.repeat_interleave(r, 1).float()                                    # (T, lv, dk)
            ka = k.repeat_interleave(r, 1).float()
            qa = qa * torch.rsqrt((qa * qa).sum(-1, keepdim=True) + 1e-6)
            ka = ka * torch.rsqrt((ka * ka).sum(-1, keepdim=True) + 1e-6)
            qa = qa / (self.dk ** 0.5)
            outs = []
            for t in range(T):  # the recurrent rule, one row at a time (Transformers' torch_recurrent_gated_delta_rule)
                S = self.rec_state[j][0] if T == 1 else (self.rec_state[j][0] if t == 0 else self.rec_hist[j, t - 1]).clone()
                qf, kf = qa[t], ka[t]
                S.mul_(g[t].exp()[:, None, None])
                kv_mem = (S * kf[..., None]).sum(-2)                                  # (lv, dv)
                delta = (v[t].float() - kv_mem) * beta[t].float()[:, None]
                S.add_(kf[..., None] * delta[:, None, :])
                if T > 1:
                    self.rec_hist[j, t].copy_(S)                                       # commit() picks the kept row's state
                outs.append((S * qf[..., None]).sum(-2))
            o = torch.stack(outs).to(x.dtype)                                         # (T, lv, dv)
        of = o.reshape(-1, self.dv).float()
        on = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)
        on = (L["norm"] * on) * F.silu(z.reshape(-1, self.dv).float())
        return self._lin(on.to(x.dtype).reshape(T, -1), L["out"])

    # ---- forward -----------------------------------------------------------------------------------
    def _attention_kv(self, L, j, T, q, k, v, gate, pos_idx, mask, prefill):
        """Follow-up L: K / V go to the KVStore (quantised there for int8 / int4); one-token steps and verify passes
        use its split-KV kernel, prefill chunks dense attention over its (dequantised) prefix."""
        if T <= 16:
            cos, sin = self.cos[pos_idx][:, None], self.sin[pos_idx][:, None]
            q, k = fused("_f_qk_rope")(q, k, L["qn"], L["kn"], cos, sin, self.rot, self.eps)   # (nh, T, hd), (nkv, T, hd)
        else:                                                   # prefill chunks: the reference norm + RoPE
            q, k = self.norm(q, L["qn"]), self.norm(k, L["kn"])
            q, k = self._rope(q, pos_idx).transpose(0, 1), self._rope(k, pos_idx).transpose(0, 1)
        self.kv.write(j, pos_idx, k.transpose(0, 1), v)
        scale = self.hd ** -0.5
        if T <= 16 and not prefill and not self.extending:
            out = self.kv.attend(j, q, pos_idx[:1], scale)                      # (nh, T, hd)
            return self._lin(fused("_f_gate")(out.transpose(0, 1).reshape(T, -1), gate), L["o"])
        end = int(pos_idx[-1]) + 1
        kd, vd = self.kv.dense(j, end)
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            if prefill:
                out = F.scaled_dot_product_attention(q[None], kd[None], vd[None], is_causal=True, enable_gqa=True, scale=scale)
            else:
                out = F.scaled_dot_product_attention(q[None], kd[None], vd[None], attn_mask=mask[..., :end], enable_gqa=True, scale=scale)
        out = out[0].transpose(0, 1).reshape(T, -1) * torch.sigmoid(gate)
        return self._lin(out, L["o"])

    def forward(self, ids, pos_idx, mask, exact_first: bool = False, skip_attn=(), skip_mlp=(), w4: bool = False,
                prefill: bool = False, return_logits: str | bool = True):
        assert not w4 and self.plan.mode == "none" and not skip_attn and not skip_mlp, "not implemented for Qwen3.5 blocks"
        h = self._embed(ids)
        if self.fuse and (ids.shape[0] == 1 or ids.shape[0] <= self.verify_rows) and not prefill and not self.extending:
            e = self.eps
            x = fused("_f_norm")(h, self.layers[0]["ln1"], e)
            for i, L in enumerate(self.layers):
                a = self._delta(i, x, prefill) if L["type"] == "delta" else self._attention(i, x, pos_idx, mask, prefill)
                h, xm = fused("_f_add_norm")(h, a, L["ln2"], e)
                nxt = self.layers[i + 1]["ln1"] if i + 1 < len(self.layers) else self.final_norm
                h, x = fused("_f_add_norm")(h, self._mlp(i, xm), nxt, e)
            self.last_hidden = h
            if not return_logits:
                return None
            return self._head(x[-1:] if return_logits == "last" else x)
        for i, L in enumerate(self.layers):
            x = self.norm(h, L["ln1"])
            h = h + (self._delta(i, x, prefill) if L["type"] == "delta" else self._attention(i, x, pos_idx, mask, prefill))
            h = h + self._mlp(i, self.norm(h, L["ln2"]))
        self.last_hidden = h
        if not return_logits:
            return None
        xn = self.norm(h[-1:] if return_logits == "last" else h, self.final_norm)
        return self._head(xn)

    # ---- multi-row verify (follow-up H) -----------------------------------------------------------------
    def enable_verify(self, rows: int):
        """Allow forward() steps of up to `rows` rows after prefill (a self-spec verify pass): the DeltaNet
        layers keep the recurrent state after every row and the conv inputs, for commit()."""
        self.verify_rows = rows
        conv_dim = self.conv_state.shape[2]
        self.rec_hist = torch.zeros(self.n_delta, rows, self.lv, self.dk, self.dv, device=self.dev, dtype=torch.float32)
        self.conv_full = torch.zeros(self.n_delta, 1, conv_dim, self.conv_k - 1 + rows, device=self.dev, dtype=self.dtype)

    def commit(self, n):
        """After a verify pass, keep rows 0..n (n a 0-dim long tensor, graph-safe): the recurrent state becomes
        row n's and the conv state the conv_k - 1 inputs ending at row n."""
        self.rec_state.copy_(self.rec_hist.index_select(1, n.view(1)))
        idx = n + 1 + torch.arange(self.conv_k - 1, device=self.dev)
        self.conv_state.copy_(self.conv_full.index_select(3, idx))

    def _attention_tree(self, i: int, x: torch.Tensor, pos0: torch.Tensor, pos_idx: torch.Tensor,
                        slot_idx: torch.Tensor, tree_mask: torch.Tensor, dense_mask=None):
        L, j = self.layers[i], self.slot[i]
        T = x.shape[0]
        x_hdmd = L.get("x_hdmd")
        xh = self._hdmd(x, x_hdmd)
        apply_each = x_hdmd is None
        qg = self._lin(xh, L["q"], apply_hdmd=apply_each).view(T, self.nh, 2 * self.hd)
        q, gate = qg.chunk(2, dim=-1)
        gate = gate.reshape(T, -1)
        k = self._lin(xh, L["k"], apply_hdmd=apply_each).view(T, self.nkv, self.hd)
        v = self._lin(xh, L["v"], apply_hdmd=apply_each).view(T, self.nkv, self.hd)
        cos, sin = self.cos[pos_idx][:, None], self.sin[pos_idx][:, None]
        q, k = fused("_f_qk_rope")(q, k, L["qn"], L["kn"], cos, sin, self.rot, self.eps)
        scale = self.hd ** -0.5
        if self.kv is not None:
            self.kv.write(j, slot_idx, k.transpose(0, 1), v)
            out = self.kv.attend_tree(j, q, pos0, tree_mask, scale)
        else:
            kc, vc = self.k_cache[j], self.v_cache[j]
            kc[0].index_copy_(1, slot_idx, k)
            vc[0].index_copy_(1, slot_idx, v.transpose(0, 1))
            out = bmm_attention(q[None], kc, vc, dense_mask, scale)
        return self._lin(fused("_f_gate")(out[0].transpose(0, 1).reshape(T, -1), gate)
                         if self.kv is None else fused("_f_gate")(out.transpose(0, 1).reshape(T, -1), gate), L["o"])

    def _delta_tree(self, i: int, x: torch.Tensor, parents: tuple[int, ...], win_idx: torch.Tensor):
        L, j = self.layers[i], self.slot[i]
        x_hdmd = L.get("x_hdmd")
        xh = self._hdmd(x, x_hdmd)
        apply_each = x_hdmd is None
        mixed = self._lin(xh, L["qkv"], apply_hdmd=apply_each)
        z = self._lin(xh, L["z"], apply_hdmd=apply_each).view(x.shape[0], self.lv, self.dv)
        b, a = F.linear(x, L["b"]), F.linear(x, L["a"])
        full, hist, on = fused("_f_delta_verify_tree")(
            self.conv_state[j], mixed, L["conv"], self.rec_state[j][0], b, a, L["A_log"],
            L["dt_bias"], z, L["norm"], self.eps, self.lk, self.dk, self.lv, self.dv, win_idx, parents,
        )
        self.conv_full[j, ..., :full.shape[-1]].copy_(full)
        self.rec_hist[j, :len(parents)].copy_(hist)
        return self._lin(on, L["out"])

    def forward_tree(self, ids: torch.Tensor, pos0: torch.Tensor, pos_idx: torch.Tensor,
                     slot_idx: torch.Tensor, tree_mask: torch.Tensor, parents: tuple[int, ...],
                     win_idx: torch.Tensor, dense_mask=None) -> torch.Tensor:
        """Tree verification forward for T <= 16 nodes; stores per-node DeltaNet/KV states for commit_tree."""
        assert ids.shape[0] <= self.verify_rows, "forward_tree needs enable_verify(len(parents)) first"
        h = self._embed(ids)
        e = self.eps
        x = fused("_f_norm")(h, self.layers[0]["ln1"], e)
        for i, L in enumerate(self.layers):
            a = (
                self._delta_tree(i, x, parents, win_idx)
                if L["type"] == "delta"
                else self._attention_tree(i, x, pos0, pos_idx, slot_idx, tree_mask, dense_mask)
            )
            h, xm = fused("_f_add_norm")(h, a, L["ln2"], e)
            nxt = self.layers[i + 1]["ln1"] if i + 1 < len(self.layers) else self.final_norm
            h, x = fused("_f_add_norm")(h, self._mlp(i, xm), nxt, e)
        self.last_hidden = h
        return self._head(x)

    def commit_tree(self, pos0: torch.Tensor, win_leaf: torch.Tensor, win_path_nodes: torch.Tensor, post_conv_idx: torch.Tensor):
        """Compact DeltaNet + Attention KV states to match the winning branch of forward_tree. Graph-safe."""
        self.rec_state.copy_(self.rec_hist.index_select(1, win_leaf.view(1)))
        self.conv_state.copy_(self.conv_full.index_select(3, post_conv_idx))
        if self.kv is not None:
            for j in range(self.n_attn):
                self.kv.compact_slots(j, pos0, win_path_nodes)
        else:
            src = pos0 + win_path_nodes
            dst = pos0 + torch.arange(win_path_nodes.shape[0], device=self.dev, dtype=torch.long)
            self.k_cache.index_copy_(3, dst, self.k_cache.index_select(3, src))
            self.v_cache.index_copy_(3, dst, self.v_cache.index_select(3, src))

    def prefill(self, ids: torch.Tensor, w4: bool = False) -> torch.Tensor:
        T = ids.shape[0]
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.conv_state.zero_()
        self.rec_state.zero_()
        pos = torch.arange(T, device=self.dev)
        mask = torch.full((T, self.max_len), float("-inf"), device=self.dev, dtype=self.dtype)
        mask[:, :T] = torch.triu(torch.full((T, T), float("-inf"), device=self.dev, dtype=self.dtype), 1)
        return self.forward(ids, pos, mask[None, None], prefill=True)

    def greedy(self, logits, w4=False):
        if getattr(self, "_eos_idx", None) is not None:
            logits = logits.clone()
            logits.index_fill_(-1, self._eos_idx, float("-inf"))
        return logits.argmax(-1)

    def compile_step(self, on: bool = True):
        """Follow-up F3a: one-token steps use the fused (torch.compile'd) pure helpers: the whole DeltaNet update
        (conv, gates, recurrent rule, gated norm), q/k norm + RoPE, the output gate, SiLU-mul, norms + residuals."""
        self.fuse = on

    def quantize_int4(self, *a, **k):
        raise RuntimeError("out of memory: the Qwen3.5 decoder's weights are already INT4; no separate INT4 copy")

    def make_step(self, prompt_len: int, first_token: int, w4: bool = False):
        from radan_engine.decode import Qwen3Decoder
        return Qwen3Decoder.make_step(self, prompt_len, first_token, w4)
