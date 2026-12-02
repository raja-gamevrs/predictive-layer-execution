"""Native Gemma 4 26B-A4B Shared-KV Assistant drafter & speculative runners.

Architecture (matching Transformers Gemma4AssistantForCausalLM & llama.cpp gemma4-assistant.cpp):
  - Zero own KV cache! All attention layers cross-attend to the backbone's last sliding
    layer (layer 28, nkv=8, hd=256) and last full layer (layer 29, nkv=2, hd=512).
  - pre_projection(cat([backbone_embed_scaled(tok_id), h_in])) -> 4 GeGLU layers (d=1024, ff=8192)
    -> norm(h, model.norm) -> tied lm_head (no softcap) + post_projection -> next recurrent h_in.
  - All draft steps within one speculative round attend at pos_kv = p - 1 with RoPE pos = p.
  - Provides CUDA-graphed Gemma4AssistantLadder (k=0,2,3,4 for AdaptiveSpecRunner) and
    Gemma4AssistantTreeSpec (T=7 binary-root shared-KV tree verification).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from radan_engine.adaptive_spec import SpecGraphHandle
from radan_engine.gemma4_moe_decode import Gemma4MoEDecoder, _rot
from radan_engine.kernels import (
    add_rms_norm_f32,
    add_rms_norm_scale_f32,
    q8_0_quantize,
    rms_norm_f32,
    w8a16,
)
from radan_engine.vram import VRAMGuard


class Gemma4Assistant:
    """Zero-KV 0.80 GB Gemma 4 Assistant drafter reading backbone's last sliding + full KV layers."""

    def __init__(
        self,
        layers: list[dict],
        pre_proj: torch.Tensor,
        post_proj: torch.Tensor,
        final_norm: torch.Tensor,
        lm_head: torch.Tensor,
        cfg: dict,
        device: str | torch.device = "cuda",
        quant_head: str | None = None,
    ):
        self.layers = layers
        self.pre_proj = pre_proj
        self.post_proj = post_proj
        self.final_norm = final_norm
        self.lm_head = lm_head
        self.q8_head = q8_0_quantize(lm_head) if quant_head == "q8_0" else None
        if self.q8_head is not None:
            self.lm_head = None
        self.cfg = cfg
        self.dev = torch.device(device)
        self.dtype = torch.bfloat16
        self.d = int(cfg["d"])
        self.nh = int(cfg["nh"])
        self.eps = float(cfg["eps"])
        self.fuse = False
        self._eos_idx: torch.Tensor | None = None

        self.cos, self.sin = {}, {}
        max_len = int(cfg.get("max_len", 2048))
        self.set_max_len(max_len)

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        max_len: int = 2048,
        device: str | torch.device = "cuda",
        quant_head: str | None = None,
        vram_guard: VRAMGuard | None = None,
    ) -> "Gemma4Assistant":
        from safetensors import safe_open

        guard = vram_guard or VRAMGuard()
        p = Path(model_dir)
        raw_cfg = json.loads((p / "config.json").read_text())
        tc = raw_cfg["text_config"]
        st_path = p / "model.safetensors"
        guard.check_fit(st_path.stat().st_size, label="gemma4_assistant")

        with safe_open(str(st_path), framework="pt", device=str(device)) as f:
            embed = f.get_tensor("model.embed_tokens.weight").to(torch.bfloat16)
            pre_proj = f.get_tensor("pre_projection.weight").to(torch.bfloat16)
            post_proj = f.get_tensor("post_projection.weight").to(torch.bfloat16)
            final_norm = f.get_tensor("model.norm.weight").to(torch.float32)

            layers: list[dict] = []
            for i, lt in enumerate(tc["layer_types"]):
                t = "sliding" if lt == "sliding_attention" else "full"
                hd = int(tc["head_dim"] if t == "sliding" else tc["global_head_dim"])
                lp = f"model.layers.{i}"
                layers.append({
                    "type": t,
                    "hd": hd,
                    "ln1": f.get_tensor(f"{lp}.input_layernorm.weight").to(torch.float32),
                    "qn": f.get_tensor(f"{lp}.self_attn.q_norm.weight").to(torch.float32),
                    "q": f.get_tensor(f"{lp}.self_attn.q_proj.weight").to(torch.bfloat16),
                    "o": f.get_tensor(f"{lp}.self_attn.o_proj.weight").to(torch.bfloat16),
                    "post_attn": f.get_tensor(f"{lp}.post_attention_layernorm.weight").to(torch.float32),
                    "pre_ff": f.get_tensor(f"{lp}.pre_feedforward_layernorm.weight").to(torch.float32),
                    "g": f.get_tensor(f"{lp}.mlp.gate_proj.weight").to(torch.bfloat16),
                    "u": f.get_tensor(f"{lp}.mlp.up_proj.weight").to(torch.bfloat16),
                    "down": f.get_tensor(f"{lp}.mlp.down_proj.weight").to(torch.bfloat16),
                    "post_ff": f.get_tensor(f"{lp}.post_feedforward_layernorm.weight").to(torch.float32),
                    "scalar": f.get_tensor(f"{lp}.layer_scalar").to(torch.bfloat16),
                })

        cfg = {
            "d": int(tc["hidden_size"]),
            "nh": int(tc["num_attention_heads"]),
            "eps": float(tc["rms_norm_eps"]),
            "hd_swa": int(tc["head_dim"]),
            "hd_full": int(tc["global_head_dim"]),
            "rope_params": tc["rope_parameters"],
            "max_len": max_len,
        }
        asst = cls(layers, pre_proj, post_proj, final_norm, embed, cfg, device=device, quant_head=quant_head)
        guard.assert_no_spill("gemma4_assistant")
        return asst

    def set_max_len(self, max_len: int):
        self.max_len = max_len
        pos = torch.arange(max_len, device=self.dev, dtype=torch.float32)
        rp_all = self.cfg["rope_params"]
        geom = {"sliding": int(self.cfg["hd_swa"]), "full": int(self.cfg["hd_full"])}
        self.cos, self.sin = {}, {}
        for t, lt in (("sliding", "sliding_attention"), ("full", "full_attention")):
            hd = geom[t]
            rp = rp_all[lt]
            base = float(rp["rope_theta"])
            if rp.get("rope_type", "default") == "proportional":
                ang = int(rp.get("partial_rotary_factor", 0.25) * hd // 2)
                inv = 1.0 / (base ** (torch.arange(0, 2 * ang, 2, dtype=torch.int64, device=self.dev).float() / hd))
                inv = torch.cat([inv, torch.zeros(hd // 2 - ang, device=self.dev)])
            else:
                inv = 1.0 / (base ** (torch.arange(0, hd, 2, dtype=torch.int64, device=self.dev).float() / hd))
            emb = torch.cat([pos[:, None] * inv[None]] * 2, dim=-1)
            self.cos[t] = emb.cos().to(self.dtype)
            self.sin[t] = emb.sin().to(self.dtype)

    def set_eos_mask(self, eos_ids):
        if not eos_ids:
            self._eos_idx = None
        else:
            self._eos_idx = torch.tensor(list(eos_ids), device=self.dev, dtype=torch.long)

    def compile_step(self, on: bool = True):
        self.fuse = on

    def step(
        self,
        tok_id: torch.Tensor,
        h_in: torch.Tensor,
        pos_q: torch.Tensor,
        pos_kv: torch.Tensor,
        backbone: Gemma4MoEDecoder,
        sink: int | None = None,
        window: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single draft step: (tok_id (1,), h_in (1, d_bb)) -> (logits (1, V), h_next (1, d_bb))."""
        emb = backbone.embed_scaled(tok_id)
        h = F.linear(torch.cat([emb, h_in], dim=-1), self.pre_proj)
        e = self.eps
        x = rms_norm_f32(h, self.layers[0]["ln1"], e)
        for i, L in enumerate(self.layers):
            t, hd = L["type"], L["hd"]
            q_raw = F.linear(x, L["q"]).view(1, self.nh, hd)
            q = rms_norm_f32(q_raw, L["qn"], e)
            cos, sin = self.cos[t][pos_q][:, None], self.sin[t][pos_q][:, None]
            q = (q * cos + _rot(q) * sin).transpose(0, 1)  # (nh, 1, hd)
            if t == "sliding":
                out = backbone.attend_shared_sliding(q, pos_kv)
            else:
                out = backbone.attend_shared_full(q, pos_kv, sink=sink, window=window)
            a = F.linear(out[0].transpose(0, 1).reshape(1, self.nh * hd), L["o"])
            h, xm = add_rms_norm_f32(h, a, L["post_attn"], L["pre_ff"], e)
            act = F.gelu(F.linear(xm, L["g"]), approximate="tanh") * F.linear(xm, L["u"])
            h = add_rms_norm_scale_f32(h, F.linear(act, L["down"]), L["post_ff"], L["scalar"], e)
            nxt = self.layers[i + 1]["ln1"] if i + 1 < len(self.layers) else self.final_norm
            x = rms_norm_f32(h, nxt, e)
        hn = x
        logits = F.linear(hn, self.lm_head) if self.q8_head is None else w8a16(hn, *self.q8_head)
        if self._eos_idx is not None:
            logits = logits.clone()
            logits.index_fill_(-1, self._eos_idx, float("-inf"))
        h_next = F.linear(hn, self.post_proj)
        return logits, h_next


class Gemma4AssistantLadder:
    """CUDA-graph ladder over k in ks (including k=0) for Gemma4MoEDecoder + Gemma4Assistant."""

    def __init__(
        self,
        dec: Gemma4MoEDecoder,
        asst: Gemma4Assistant,
        ks: tuple[int, ...] = (0, 2, 3, 4),
        sink: int | None = None,
        window: int | None = None,
        max_new: int = 512,
    ):
        assert 0 in ks, "Gemma4AssistantLadder requires k=0 in ks"
        self.dec = dec
        self.asst = asst
        self.ks = tuple(sorted(set(ks)))
        self.k_max = max(self.ks)
        self.sink = sink
        self.window = window
        dev = dec.dev
        dec.enable_verify(self.k_max + 1)
        self.ar = torch.arange(dec.max_len, device=dev)
        self.kk = {k: torch.arange(k + 1, device=dev) for k in self.ks}
        self.buf = {
            "p": torch.zeros(1, dtype=torch.long, device=dev),
            "drafts": torch.zeros(self.k_max + 1, dtype=torch.long, device=dev),
            "prev_h": torch.zeros(1, dec.d, device=dev, dtype=dec.dtype),
            "out": torch.zeros(max_new + 8 * (self.k_max + 1), dtype=torch.long, device=dev),
            "n_out": torch.zeros(1, dtype=torch.long, device=dev),
            "rounds": torch.zeros(1, dtype=torch.long, device=dev),
            "accepted": torch.zeros(1, dtype=torch.long, device=dev),
        }
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}

    def _mask(self, positions: torch.Tensor) -> torch.Tensor:
        allowed = self.ar[None, :] <= positions[:, None]
        return torch.where(allowed, 0.0, float("-inf")).to(self.dec.dtype)[None, None]

    def prefill_long(self, prompt: torch.Tensor, chunk: int = 1024) -> tuple[int, torch.Tensor]:
        dec = self.dec
        lg = dec.prefill_chunked(prompt, chunk=chunk, logits_rows=1)
        hp = dec.norm(dec.last_hidden[-1:], dec.final_norm)
        first_id = int(dec.greedy(lg[-1:]))
        return first_id, hp.clone()

    def reset(self, P: int, first: int, h_last: torch.Tensor):
        b = self.buf
        b["p"].fill_(P)
        b["drafts"].zero_()
        b["drafts"][0] = first
        b["prev_h"].copy_(h_last.view(1, self.dec.d))
        b["out"].zero_()
        b["out"][0] = first
        b["n_out"].fill_(1)
        b["rounds"].zero_()
        b["accepted"].zero_()

    def _round_k(self, k: int):
        b, dec, asst = self.buf, self.dec, self.asst
        if k == 0:
            pos = b["p"]
            g = dec.greedy(dec.forward(b["drafts"][:1], pos, self._mask(pos)))
            hv = dec.norm(dec.last_hidden, dec.final_norm)
            b["out"].index_copy_(0, b["n_out"], g)
            b["prev_h"].copy_(hv)
            b["drafts"][0:1].copy_(g)
            b["p"].add_(1)
            b["n_out"].add_(1)
            b["rounds"].add_(1)
            return

        cur_tok = b["drafts"][:1]
        cur_h = b["prev_h"]
        pos_q = b["p"]
        pos_kv = b["p"] - 1
        for j in range(1, k + 1):
            lg, cur_h = asst.step(cur_tok, cur_h, pos_q, pos_kv, dec, sink=self.sink, window=self.window)
            cur_tok = dec.greedy(lg)
            b["drafts"][j:j + 1].copy_(cur_tok)

        kk = self.kk[k]
        positions = b["p"] + kk
        lg_v = dec.forward(b["drafts"][:k + 1], positions, self._mask(positions), defer_ring=True)
        hv_v = dec.norm(dec.last_hidden, dec.final_norm)
        g = dec.greedy(lg_v)
        match = (b["drafts"][1:k + 1] == g[:-1]).long()
        n = match.cumprod(0).sum()
        dec.commit_linear(b["p"], n, k + 1)

        b["out"].index_copy_(0, b["n_out"] + kk, g)
        b["n_out"].add_(n + 1)
        b["prev_h"].copy_(hv_v.index_select(0, n.view(1)))
        b["drafts"][0:1].copy_(g.index_select(0, n.view(1)))
        b["p"].add_(n + 1)
        b["rounds"].add_(1)
        b["accepted"].add_(n)

    def capture(self, reset_fn):
        if self.dec.verify_rows < self.k_max + 1:
            self.dec.enable_verify(self.k_max + 1)
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for k in self.ks:
                for _ in range(2):
                    reset_fn()
                    self._round_k(k)
        torch.cuda.current_stream().wait_stream(warm)
        self.graphs.clear()
        pool = torch.cuda.graph_pool_handle()
        for k in self.ks:
            reset_fn()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                self._round_k(k)
            self.graphs[k] = g
        reset_fn()

    def spec_handles(self) -> dict[int, SpecGraphHandle]:
        b = self.buf
        return {
            k: SpecGraphHandle(
                k=k,
                replay=self.graphs[k].replay if k in self.graphs else (lambda kk=k: self._round_k(kk)),
                n_out=b["n_out"],
                accepted=b["accepted"],
                rounds=b["rounds"],
                out=b["out"],
            )
            for k in self.ks
        }

    def generate_fixed(self, k: int, n_new: int, check_every: int = 1):
        b = self.buf
        fn = self.graphs[k].replay if k in self.graphs else (lambda: self._round_k(k))
        while True:
            for _ in range(check_every):
                fn()
            if int(b["n_out"]) >= n_new:
                break
        return b["out"][:n_new].clone(), int(b["rounds"]), int(b["accepted"])


class Gemma4AssistantTreeSpec:
    """CUDA-graphed T=7 binary-root tree speculation with Gemma4Assistant + Gemma4MoEDecoder."""

    PARENTS = (-1, 0, 0, 1, 2, 3, 4)
    DEPTHS = (0, 1, 1, 2, 2, 3, 3)

    def __init__(
        self,
        dec: Gemma4MoEDecoder,
        asst: Gemma4Assistant,
        sink: int | None = None,
        window: int | None = None,
        max_new: int = 512,
    ):
        self.dec = dec
        self.asst = asst
        self.sink = sink
        self.window = window
        dev = dec.dev
        T = len(self.PARENTS)
        D = 4
        dec.enable_verify(T)
        self.ar = torch.arange(dec.max_len, device=dev)
        self.kk4 = torch.arange(D, device=dev)
        self.kk7 = torch.arange(T, device=dev)
        self.depths = torch.tensor(self.DEPTHS, device=dev, dtype=torch.long)
        self.path_a = torch.tensor([0, 1, 3, 5], device=dev, dtype=torch.long)
        self.path_b = torch.tensor([0, 2, 4, 6], device=dev, dtype=torch.long)
        tm = torch.zeros((T, T), device=dev, dtype=torch.int32)
        for node in range(T):
            cur = node
            while cur >= 0:
                tm[node, cur] = 1
                cur = self.PARENTS[cur]
        self.tree_mask = tm
        self.buf = {
            "p": torch.zeros(1, dtype=torch.long, device=dev),
            "nodes": torch.zeros(T, dtype=torch.long, device=dev),
            "drafts": torch.zeros(1, dtype=torch.long, device=dev),
            "prev_h": torch.zeros(1, dec.d, device=dev, dtype=dec.dtype),
            "out": torch.zeros(max_new + 8 * T, dtype=torch.long, device=dev),
            "n_out": torch.zeros(1, dtype=torch.long, device=dev),
            "rounds": torch.zeros(1, dtype=torch.long, device=dev),
            "accepted": torch.zeros(1, dtype=torch.long, device=dev),
        }
        self.graph: torch.cuda.CUDAGraph | None = None

    def prefill_long(self, prompt: torch.Tensor, chunk: int = 1024) -> tuple[int, torch.Tensor]:
        dec = self.dec
        lg = dec.prefill_chunked(prompt, chunk=chunk, logits_rows=1)
        hp = dec.norm(dec.last_hidden[-1:], dec.final_norm)
        first_id = int(dec.greedy(lg[-1:]))
        return first_id, hp.clone()

    def reset(self, P: int, first: int, h_last: torch.Tensor):
        b = self.buf
        b["p"].fill_(P)
        b["nodes"].zero_()
        b["drafts"][0] = first
        b["prev_h"].copy_(h_last.view(1, self.dec.d))
        b["out"].zero_()
        b["out"][0] = first
        b["n_out"].fill_(1)
        b["rounds"].zero_()
        b["accepted"].zero_()

    def _topk2(self, logits: torch.Tensor) -> torch.Tensor:
        eos = self.dec._eos_idx
        if eos is not None:
            logits = logits.clone()
            logits.index_fill_(-1, eos, float("-inf"))
        return logits.topk(2, dim=-1).indices[0]

    def _round(self):
        b, dec, asst = self.buf, self.dec, self.asst
        nodes = b["nodes"]
        nodes[0:1].copy_(b["drafts"][0:1])
        pos_q = b["p"]
        pos_kv = b["p"] - 1

        lg0, h0 = asst.step(nodes[0:1], b["prev_h"], pos_q, pos_kv, dec, sink=self.sink, window=self.window)
        nodes[1:3].copy_(self._topk2(lg0))

        # Branch A: 1 -> 3 -> 5
        lg3, h1 = asst.step(nodes[1:2], h0, pos_q, pos_kv, dec, sink=self.sink, window=self.window)
        nodes[3:4].copy_(dec.greedy(lg3))
        lg5, _ = asst.step(nodes[3:4], h1, pos_q, pos_kv, dec, sink=self.sink, window=self.window)
        nodes[5:6].copy_(dec.greedy(lg5))

        # Branch B: 2 -> 4 -> 6
        lg4, h2 = asst.step(nodes[2:3], h0, pos_q, pos_kv, dec, sink=self.sink, window=self.window)
        nodes[4:5].copy_(dec.greedy(lg4))
        lg6, _ = asst.step(nodes[4:5], h2, pos_q, pos_kv, dec, sink=self.sink, window=self.window)
        nodes[6:7].copy_(dec.greedy(lg6))

        pos_rope = b["p"] + self.depths
        slot_idx = b["p"] + self.kk7
        lg_v = dec.forward_tree(nodes, b["p"], pos_rope, slot_idx, self.tree_mask)
        hv_v = dec.norm(dec.last_hidden, dec.final_norm)
        g = dec.greedy(lg_v)

        ma = torch.stack([nodes[1] == g[0], nodes[3] == g[1], nodes[5] == g[3]]).long()
        mb = torch.stack([nodes[2] == g[0], nodes[4] == g[2], nodes[6] == g[4]]).long()
        na = ma.cumprod(0).sum()
        nb = mb.cumprod(0).sum()
        use_b = nb > na
        n = torch.maximum(na, nb)
        win_nodes = torch.where(use_b, self.path_b, self.path_a)
        dec.commit_tree(b["p"], win_nodes, n)

        g_branch = g.index_select(0, win_nodes)
        win_node = win_nodes.index_select(0, n.view(1))
        b["out"].index_copy_(0, b["n_out"] + self.kk4, g_branch)
        b["n_out"].add_(n + 1)
        b["prev_h"].copy_(hv_v.index_select(0, win_node))
        b["drafts"][0:1].copy_(g.index_select(0, win_node))
        b["p"].add_(n + 1)
        b["rounds"].add_(1)
        b["accepted"].add_(n)

    def capture(self, reset_fn):
        self.dec.enable_verify(len(self.PARENTS))
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(2):
                reset_fn()
                self._round()
        torch.cuda.current_stream().wait_stream(warm)
        reset_fn()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._round()
        reset_fn()

    def generate(self, n_new: int, check_every: int = 1):
        b = self.buf
        fn = self.graph.replay if self.graph is not None else self._round
        while True:
            for _ in range(check_every):
                fn()
            if int(b["n_out"]) >= n_new:
                break
        return b["out"][:n_new].clone(), int(b["rounds"]), int(b["accepted"])
