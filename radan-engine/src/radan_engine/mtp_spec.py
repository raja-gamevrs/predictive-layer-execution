"""Self-speculative greedy decoding with Qwen3.5 / 3.8's own MTP layer (docs/decode_levers.md, follow-up H).

MTP (from the checkpoint's model_mtp.safetensors, BF16):
    x = fc([norm_e(embed(t_(i+1))), norm_h(h_i)])          h_i: main model's hidden at position i AFTER its final norm
    x = x + gated_attn(norm(x));  x = x + mlp(norm(x))     its own KV cache, RoPE at position i + 1
    y = norm_mtp(x); logits = lm_head(y)                   predicts t_(i+2); y (normed) is the hidden for chaining
(as llama.cpp's qwen35 MTP graph and vLLM feed it; the first run, 2026-11-25, used the pre-norm h and x:
results/processed/decode_levers/Qwen3.8-27B-INT4_tps_mtp_prenorm.json)

One round, entirely on the GPU and captured in one CUDA graph (state: `last` at position p, and the
previous verify pass's hidden rows with the tokens that follow them, n_prev + 1 of them valid):
  1  MTP over the previous verify rows (true main hidden states): refreshes the MTP KV cache at those
     positions; the last valid row gives d_1 (rows past n_prev write KV that is overwritten before use)
  2  d_2 .. d_k: MTP on its own output hidden, one row each
  3  the full model verifies [last, d_1 .. d_k] at p .. p + k; n = agreeing prefix; keep g_0 .. g_n;
     the DeltaNet states roll back to row n (Qwen35Decoder.commit)
Kept tokens are the full model's greedy choices given the kept prefix.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from radan_engine.gemma4_decode import bmm_attention
from radan_engine.gguf_loader import GGML_Q4_0, GGUFFile
from radan_engine.kernels import w4_q40


class MTPLayer:
    def __init__(self, dec, path: str, head: str = "bf16",
                 draft_window: int = 0, draft_sink: int = 64, kv_mode: str = "int8"):
        """head="int4": the draft's logits come from an INT4 copy of the shared LM head (groups of 32, clipping
        search; follow-up H2). draft_window > 0 enables O(1) Sink+Window sparse KV via KVStore."""
        self.dec = dec
        self.head_w4 = None
        self.use_dec_head = head == "dec" or getattr(dec, "lm_head", None) is None
        self.draft_window = draft_window
        self.draft_sink = draft_sink
        self.kv_mode = kv_mode
        w = {}
        root = Path(path)
        mtp_file = root / "model_mtp.safetensors"
        if mtp_file.exists():
            with safe_open(str(mtp_file), framework="pt", device=str(dec.dev)) as st:
                for k in st.keys():
                    w[k[len("mtp."):]] = st.get_tensor(k).to(dec.dtype)
        else:
            import json

            idx_file = root / "model.safetensors.index.json"
            if idx_file.exists():
                wmap = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
                shards = sorted({root / v for k, v in wmap.items() if k.startswith("mtp.")})
            else:
                shards = sorted(root.glob("model*.safetensors"))
            for sf_path in shards:
                with safe_open(str(sf_path), framework="pt", device=str(dec.dev)) as st:
                    for k in st.keys():
                        if k.startswith("mtp."):
                            w[k[len("mtp."):]] = st.get_tensor(k).to(dec.dtype)
        self.w = w
        self.k_cache = self.v_cache = None
        self.kv = None
        self.ensure_len()
        if head == "int4" and not self.use_dec_head:
            from radan_engine.decode import int4_pack_chunked
            self.head_w4 = int4_pack_chunked(dec.lm_head, 32, clip=True)

    @classmethod
    def from_gguf(cls, dec, gguf_path: str, draft_window: int = 0, draft_sink: int = 64, kv_mode: str = "int8") -> "MTPLayer":
        """Load the GGUF blk.<nextn> MTP block (Q4_0 projections + zero-centered F32 norms)."""
        self = cls.__new__(cls)
        self.dec = dec
        self.head_w4 = None
        self.use_dec_head = True
        self.draft_window = draft_window
        self.draft_sink = draft_sink
        self.kv_mode = kv_mode
        w = {}
        with GGUFFile(gguf_path) as gf:
            bid = int(gf.meta["qwen35.block_count"]) - 1
            proj_map = {
                "fc.weight": f"blk.{bid}.nextn.eh_proj.weight",
                "layers.0.self_attn.q_proj.weight": f"blk.{bid}.attn_q.weight",
                "layers.0.self_attn.k_proj.weight": f"blk.{bid}.attn_k.weight",
                "layers.0.self_attn.v_proj.weight": f"blk.{bid}.attn_v.weight",
                "layers.0.self_attn.o_proj.weight": f"blk.{bid}.attn_output.weight",
                "layers.0.mlp.gate_proj.weight": f"blk.{bid}.ffn_gate.weight",
                "layers.0.mlp.up_proj.weight": f"blk.{bid}.ffn_up.weight",
                "layers.0.mlp.down_proj.weight": f"blk.{bid}.ffn_down.weight",
            }
            norm_map = {
                "pre_fc_norm_embedding.weight": f"blk.{bid}.nextn.enorm.weight",
                "pre_fc_norm_hidden.weight": f"blk.{bid}.nextn.hnorm.weight",
                "layers.0.input_layernorm.weight": f"blk.{bid}.attn_norm.weight",
                "layers.0.self_attn.q_norm.weight": f"blk.{bid}.attn_q_norm.weight",
                "layers.0.self_attn.k_norm.weight": f"blk.{bid}.attn_k_norm.weight",
                "layers.0.post_attention_layernorm.weight": f"blk.{bid}.post_attention_norm.weight",
                "norm.weight": f"blk.{bid}.nextn.shared_head_norm.weight",
            }
            for k_hf, k_gg in proj_map.items():
                if gf.tensors[k_gg].ggml_type == GGML_Q4_0:
                    w[k_hf] = ("q4_0", *gf.load_q4_0(k_gg, device=dec.dev))
                else:
                    w[k_hf] = gf.read_tensor(k_gg, device=dec.dev, dtype=dec.dtype)
            for k_hf, k_gg in norm_map.items():
                w[k_hf] = (gf.read_tensor(k_gg, device=dec.dev, dtype=torch.float32) - 1.0).to(dec.dtype)
        self.w = w
        self.k_cache = self.v_cache = None
        self.kv = None
        self.ensure_len()
        return self

    @staticmethod
    def _lin(x: torch.Tensor, wt) -> torch.Tensor:
        if isinstance(wt, tuple) and wt[0] == "q4_0":
            return w4_q40(x, wt[1], wt[2])
        return F.linear(x, wt)

    def ensure_len(self):
        """(Re)allocate the MTP KV cache (dense BF16 or sparse KVStore) to dec.max_len."""
        d = self.dec
        if self.draft_window > 0:
            if self.kv is None or self.kv.L != d.max_len or self.kv.mode != self.kv_mode:
                from radan_engine.kv import KVStore

                self.k_cache = self.v_cache = None
                self.kv = None
                torch.cuda.empty_cache()
                self.kv = KVStore(1, d.nkv, d.max_len, d.hd, self.kv_mode, d.dev)
            return
        self.kv = None
        if self.k_cache is None or self.k_cache.shape[2] != d.max_len:
            self.k_cache = self.v_cache = None
            torch.cuda.empty_cache()
            self.k_cache = torch.zeros(1, d.nkv, d.max_len, d.hd, device=d.dev, dtype=d.dtype)
            self.v_cache = torch.zeros_like(self.k_cache)

    def set_window(self, draft_window: int = 0, draft_sink: int = 64, kv_mode: str = "int8"):
        self.draft_window = draft_window
        self.draft_sink = draft_sink
        self.kv_mode = kv_mode
        self.ensure_len()

    def forward(self, tok, h, pos, mask, return_logits: bool = True):
        """tok (T,) tokens t_(i+1), h (T, d) main (or chained) hidden at i, pos (T,) = i + 1 -> (logits, hidden)."""
        d, w = self.dec, self.w
        T = tok.shape[0]
        emb = d._embed(tok) if hasattr(d, "_embed") else d.embed[tok]
        e = d.norm(emb, w["pre_fc_norm_embedding.weight"])
        hh = d.norm(h, w["pre_fc_norm_hidden.weight"])
        x = self._lin(torch.cat([e, hh], -1), w["fc.weight"])
        y = d.norm(x, w["layers.0.input_layernorm.weight"])
        qg = self._lin(y, w["layers.0.self_attn.q_proj.weight"]).view(T, d.nh, 2 * d.hd)
        q, gate = qg.chunk(2, dim=-1)
        gate = gate.reshape(T, -1)
        k = self._lin(y, w["layers.0.self_attn.k_proj.weight"]).view(T, d.nkv, d.hd)
        v = self._lin(y, w["layers.0.self_attn.v_proj.weight"]).view(T, d.nkv, d.hd)
        q = d._rope(d.norm(q, w["layers.0.self_attn.q_norm.weight"]), pos).transpose(0, 1)
        k = d._rope(d.norm(k, w["layers.0.self_attn.k_norm.weight"]), pos).transpose(0, 1)
        if self.kv is not None:
            self.kv.write(0, pos, k.transpose(0, 1), v)
            scale = d.hd ** -0.5
            if T <= 16:
                o = self.kv.attend_window(0, q, pos[:1], scale, sink=self.draft_sink, window=self.draft_window)
                o = o.transpose(0, 1).reshape(T, -1) * torch.sigmoid(gate)
            else:
                end = int(pos[-1]) + 1
                kd, vd = self.kv.dense(0, end)
                o = F.scaled_dot_product_attention(q[None], kd[None], vd[None], attn_mask=mask[..., :end], enable_gqa=True, scale=scale)
                o = o[0].transpose(0, 1).reshape(T, -1) * torch.sigmoid(gate)
        else:
            self.k_cache[0].index_copy_(1, pos, k)
            self.v_cache[0].index_copy_(1, pos, v.transpose(0, 1))
            if T <= 16:
                o = bmm_attention(q[None], self.k_cache, self.v_cache, mask, d.hd ** -0.5)
            else:  # prompt chunks: a memory-efficient kernel (batched matmuls would build T x max_len scores per head)
                o = F.scaled_dot_product_attention(q[None], self.k_cache, self.v_cache, attn_mask=mask, enable_gqa=True, scale=d.hd ** -0.5)
            o = o[0].transpose(0, 1).reshape(T, -1) * torch.sigmoid(gate)
        x = x + self._lin(o, w["layers.0.self_attn.o_proj.weight"])
        y = d.norm(x, w["layers.0.post_attention_layernorm.weight"])
        x = x + self._lin(F.silu(self._lin(y, w["layers.0.mlp.gate_proj.weight"])) * self._lin(y, w["layers.0.mlp.up_proj.weight"]),
                          w["layers.0.mlp.down_proj.weight"])
        y = d.norm(x, w["norm.weight"])
        if not return_logits:
            return None, y
        if self.use_dec_head:
            return d._head(y), y
        if self.head_w4 is not None:
            from radan_engine.decode import int4_linear
            return int4_linear(y, self.head_w4), y
        return F.linear(y, d.lm_head), y


class MTPSelfSpec:
    def __init__(self, dec, mtp: MTPLayer, k: int, max_new: int = 512):
        self.dec, self.mtp, self.k = dec, mtp, k
        dev = dec.dev
        dec.enable_verify(k + 1)
        self.ar = torch.arange(dec.max_len, device=dev)
        self.kk = torch.arange(k + 1, device=dev)
        hidden_dim = getattr(dec, "d", None) or dec.embed.shape[1]
        self.buf = {"p": torch.zeros(1, dtype=torch.long, device=dev),           # position of `last`
                    "drafts": torch.zeros(k + 1, dtype=torch.long, device=dev),   # [last, d_1 .. d_k]
                    "prev_h": torch.zeros(k + 1, hidden_dim, device=dev, dtype=dec.dtype),
                    "prev_tok": torch.zeros(k + 1, dtype=torch.long, device=dev),
                    "prev_n": torch.zeros(1, dtype=torch.long, device=dev),
                    "prev_p0": torch.zeros(1, dtype=torch.long, device=dev),      # position of the previous verify's row 0
                    "out": torch.zeros(max_new + 8 * (k + 1), dtype=torch.long, device=dev),
                    "n_out": torch.zeros(1, dtype=torch.long, device=dev),
                    "rounds": torch.zeros(1, dtype=torch.long, device=dev),
                    "accepted": torch.zeros(1, dtype=torch.long, device=dev)}
        self.graph = None

    def _mask(self, positions):
        allowed = self.ar[None, :] <= positions[:, None]
        return torch.where(allowed, 0.0, float("-inf")).to(self.dec.dtype)[None, None]

    def _greedy(self, logits: torch.Tensor) -> torch.Tensor:
        return self.dec.greedy(logits) if hasattr(self.dec, "greedy") else logits.argmax(-1)

    def _round(self):
        b, dec, mtp, k = self.buf, self.dec, self.mtp, self.k
        # 1: MTP over the previous verify rows (MTP positions prev_p0 + 1 + r); d_1 from row prev_n
        pos = b["prev_p0"] + 1 + self.kk
        logits, hm = mtp.forward(b["prev_tok"], b["prev_h"], pos, self._mask(pos))
        n0 = b["prev_n"]
        b["drafts"][1:2].copy_(self._greedy(logits.index_select(0, n0)))
        h = hm.index_select(0, n0)
        # 2: chained drafts; d_j at MTP position p + j - 1
        for j in range(2, k + 1):
            pj = b["p"] + j - 1
            logits, h = mtp.forward(b["drafts"][j - 1:j], h, pj, self._mask(pj))
            b["drafts"][j:j + 1].copy_(self._greedy(logits))
        # 3: verify [last, d_1 .. d_k] at p .. p + k
        positions = b["p"] + self.kk
        g = self._greedy(dec.forward(b["drafts"], positions, self._mask(positions)))
        hv = dec.norm(dec.last_hidden, dec.final_norm)      # the MTP takes the main model's post-norm hidden
        match = (b["drafts"][1:] == g[:-1]).long()
        n = match.cumprod(0).sum()
        dec.commit(n)
        b["out"].index_copy_(0, b["n_out"] + self.kk, g)
        b["n_out"].add_(n + 1)
        # next round's MTP inputs: verify rows with the tokens that follow them (drafts for r < n, g_n at r = n)
        b["prev_h"].copy_(hv)
        b["prev_tok"][:-1].copy_(b["drafts"][1:])
        b["prev_tok"].index_copy_(0, n.view(1), g.index_select(0, n.view(1)))
        b["prev_n"].copy_(n.view(1))
        b["prev_p0"].copy_(b["p"])
        b["p"].add_(n + 1)
        b["drafts"][0:1].copy_(g.index_select(0, n.view(1)))
        b["rounds"].add_(1)
        b["accepted"].add_(n)

    def prefill_long(self, prompt: torch.Tensor, chunk: int = 2048):
        """Chunked prefill of the main model (Qwen35Decoder.prefill_chunked semantics) and of the MTP KV cache,
        chunk by chunk, so a long prompt never needs all its hidden states at once. Returns the first token and
        the last prompt row's hidden state, for reset() (follow-up H at long contexts)."""
        dec, mtp = self.dec, self.mtp
        P = prompt.shape[0]
        for t in ("k_cache", "v_cache"):
            getattr(dec, t).zero_()
        dec.conv_state.zero_()
        dec.rec_state.zero_()
        if mtp.k_cache is not None:
            mtp.k_cache.zero_()
            mtp.v_cache.zero_()
        dec.extending = True
        try:
            for s0 in range(0, P, chunk):
                s1 = min(P, s0 + chunk)
                pos = torch.arange(s0, s1, device=dec.dev)
                lg = dec.forward(prompt[s0:s1], pos, self._mask(pos), return_logits="last" if s1 == P else False)
                hp = dec.norm(dec.last_hidden, dec.final_norm)
                n = min(s1, P - 1) - s0          # MTP rows i = s0 .. min(s1, P - 1) - 1: (h_i, t_(i+1)) at position i + 1
                if n > 0:
                    mp = torch.arange(s0 + 1, s0 + 1 + n, device=dec.dev)
                    mtp.forward(prompt[s0 + 1:s0 + 1 + n], hp[:n], mp, self._mask(mp), return_logits=False)
        finally:
            dec.extending = False
        first_id = int(self._greedy(lg[-1:])) if hasattr(self, "_greedy") else int(dec.greedy(lg[-1:]))
        return first_id, hp[-1].clone()

    def reset(self, P: int, first: int, h_last: torch.Tensor):
        """Round buffers for a prompt already in the caches (restore the decoder's snapshot first)."""
        b = self.buf
        b["p"].fill_(P)
        b["drafts"].zero_()
        b["drafts"][0] = first
        b["prev_h"].zero_()
        b["prev_h"][0].copy_(h_last)
        b["prev_tok"].zero_()
        b["prev_tok"][0] = first
        b["prev_n"].zero_()
        b["prev_p0"].fill_(P - 1)
        b["out"].zero_()
        b["out"][0] = first
        b["n_out"].fill_(1)
        b["rounds"].zero_()
        b["accepted"].zero_()

    def start(self, prompt: torch.Tensor):
        """Prefill the main model and the MTP KV cache over the prompt; the first new token is the model's."""
        dec, mtp, b = self.dec, self.mtp, self.buf
        P = prompt.shape[0]
        logits = dec.prefill(prompt)
        hp = dec.norm(dec.last_hidden, dec.final_norm)
        first = self._greedy(logits[-1:])
        if mtp.k_cache is not None:
            mtp.k_cache.zero_()
            mtp.v_cache.zero_()
        if P > 1:  # MTP rows i = 0 .. P - 2: (h_i, t_(i+1)) at positions 1 .. P - 1
            pos = torch.arange(1, P, device=dec.dev)
            mtp.forward(prompt[1:], hp[:-1], pos, self._mask(pos), return_logits=False)
        b["p"].fill_(P)
        b["drafts"].zero_()
        b["drafts"][0] = first
        b["prev_h"].zero_()
        b["prev_h"][0].copy_(hp[-1])
        b["prev_tok"].zero_()
        b["prev_tok"][0] = first
        b["prev_n"].zero_()
        b["prev_p0"].fill_(P - 1)
        b["out"].zero_()
        b["out"][0] = first
        b["n_out"].fill_(1)
        b["rounds"].zero_()
        b["accepted"].zero_()

    def capture(self, prompt: torch.Tensor, reset_fn=None):
        """reset_fn (optional): puts the caches and buffers back to the prompt's state instead of start()."""
        again = reset_fn or (lambda: self.start(prompt))
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(2):
                again()
                self._round()
        torch.cuda.current_stream().wait_stream(warm)
        again()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._round()

    def generate(self, prompt: torch.Tensor, n_new: int, check_every: int = 1):
        self.start(prompt)
        b = self.buf
        while True:
            for _ in range(check_every):
                self.graph.replay() if self.graph is not None else self._round()
            if int(b["n_out"]) >= n_new:
                break
        return b["out"][:n_new].clone(), int(b["rounds"]), int(b["accepted"])


class MTPSpecLadder:
    """CUDA-graph ladder over k in `ks` (including k=0) sharing buffers for AdaptiveSpecRunner."""

    def __init__(self, dec, mtp: MTPLayer, ks: tuple[int, ...] = (0, 2, 3, 4), max_new: int = 512):
        assert 0 in ks, "MTPSpecLadder requires k=0 in ks"
        self.dec, self.mtp = dec, mtp
        self.ks = tuple(sorted(set(ks)))
        self.k_max = max(self.ks)
        dev = dec.dev
        dec.enable_verify(self.k_max + 1)
        self.ar = torch.arange(dec.max_len, device=dev)
        self.kk_max = torch.arange(self.k_max + 1, device=dev)
        self.kk = {k: torch.arange(k + 1, device=dev) for k in self.ks}
        hidden_dim = getattr(dec, "d", None) or dec.embed.shape[1]
        self.buf = {
            "p": torch.zeros(1, dtype=torch.long, device=dev),
            "drafts": torch.zeros(self.k_max + 1, dtype=torch.long, device=dev),
            "prev_h": torch.zeros(self.k_max + 1, hidden_dim, device=dev, dtype=dec.dtype),
            "prev_tok": torch.zeros(self.k_max + 1, dtype=torch.long, device=dev),
            "prev_n": torch.zeros(1, dtype=torch.long, device=dev),
            "prev_p0": torch.zeros(1, dtype=torch.long, device=dev),
            "out": torch.zeros(max_new + 8 * (self.k_max + 1), dtype=torch.long, device=dev),
            "n_out": torch.zeros(1, dtype=torch.long, device=dev),
            "rounds": torch.zeros(1, dtype=torch.long, device=dev),
            "accepted": torch.zeros(1, dtype=torch.long, device=dev),
        }
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}

    def _mask(self, positions: torch.Tensor) -> torch.Tensor:
        allowed = self.ar[None, :] <= positions[:, None]
        return torch.where(allowed, 0.0, float("-inf")).to(self.dec.dtype)[None, None]

    def _greedy(self, logits: torch.Tensor) -> torch.Tensor:
        return self.dec.greedy(logits) if hasattr(self.dec, "greedy") else logits.argmax(-1)

    def _round_k(self, k: int):
        b, dec, mtp = self.buf, self.dec, self.mtp
        if k == 0:
            # Flush any pending verify rows into MTP KV cache (no LM head logits needed) so future probes see full KV.
            pos_mtp = b["prev_p0"] + 1 + self.kk_max
            mtp.forward(b["prev_tok"], b["prev_h"], pos_mtp, self._mask(pos_mtp), return_logits=False)
            pos = b["p"]
            g = self._greedy(dec.forward(b["drafts"][:1], pos, self._mask(pos)))
            hv = dec.norm(dec.last_hidden, dec.final_norm)
            b["out"].index_copy_(0, b["n_out"], g)
            b["prev_h"][0:1].copy_(hv)
            b["prev_tok"][0:1].copy_(g)
            b["prev_n"].zero_()
            b["prev_p0"].copy_(b["p"])
            b["p"].add_(1)
            b["drafts"][0:1].copy_(g)
            b["n_out"].add_(1)
            b["rounds"].add_(1)
            return

        # 1: MTP over all (k_max + 1) verify rows so n0 up to k_max is always valid and MTP KV is refreshed
        pos = b["prev_p0"] + 1 + self.kk_max
        logits, hm = mtp.forward(b["prev_tok"], b["prev_h"], pos, self._mask(pos))
        n0 = b["prev_n"]
        b["drafts"][1:2].copy_(self._greedy(logits.index_select(0, n0)))
        h = hm.index_select(0, n0)
        # 2: chained drafts
        for j in range(2, k + 1):
            pj = b["p"] + j - 1
            lg, h = mtp.forward(b["drafts"][j - 1:j], h, pj, self._mask(pj))
            b["drafts"][j:j + 1].copy_(self._greedy(lg))
        # 3: verify [last, d_1 .. d_k]
        kk = self.kk[k]
        positions = b["p"] + kk
        g = self._greedy(dec.forward(b["drafts"][:k + 1], positions, self._mask(positions)))
        hv = dec.norm(dec.last_hidden, dec.final_norm)
        match = (b["drafts"][1:k + 1] == g[:-1]).long()
        n = match.cumprod(0).sum()
        dec.commit(n)
        b["out"].index_copy_(0, b["n_out"] + kk, g)
        b["n_out"].add_(n + 1)
        b["prev_h"][:k + 1].copy_(hv)
        b["prev_tok"][:k].copy_(b["drafts"][1:k + 1])
        b["prev_tok"].index_copy_(0, n.view(1), g.index_select(0, n.view(1)))
        b["prev_n"].copy_(n.view(1))
        b["prev_p0"].copy_(b["p"])
        b["p"].add_(n + 1)
        b["drafts"][0:1].copy_(g.index_select(0, n.view(1)))
        b["rounds"].add_(1)
        b["accepted"].add_(n)

    def prefill_long(self, prompt: torch.Tensor, chunk: int = 2048):
        return MTPSelfSpec.prefill_long(self, prompt, chunk=chunk)

    def reset(self, P: int, first: int, h_last: torch.Tensor):
        MTPSelfSpec.reset(self, P, first, h_last)

    def capture(self, reset_fn):
        """Capture one CUDA graph per k in ks sharing static KV/state/output buffers."""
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

    def handles(self) -> dict[int, "SpecGraphHandle"]:
        from radan_engine.adaptive_spec import SpecGraphHandle

        b = self.buf
        return {
            k: SpecGraphHandle(
                k=k,
                replay=self.graphs[k].replay,
                n_out=b["n_out"],
                accepted=b["accepted"],
                rounds=b["rounds"],
                out=b["out"],
            )
            for k in self.ks
        }


def _tree_conv_indices(parents: tuple[int, ...], conv_k: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute per-node conv_k-tap gather indices and post-commit (conv_k - 1) state indices."""
    T = len(parents)
    hist_prefix = list(range(conv_k - 1))
    win_rows, post_rows = [], []
    for t in range(T):
        chain = []
        cur = t
        while cur >= 0:
            chain.append((conv_k - 1) + cur)
            cur = parents[cur]
        seq = hist_prefix + list(reversed(chain))
        win_rows.append(seq[-conv_k:])
        post_rows.append(seq[-(conv_k - 1):])
    return (
        torch.tensor(win_rows, device=device, dtype=torch.long),
        torch.tensor(post_rows, device=device, dtype=torch.long),
    )


class MTPTreeSpec:
    """2-branch depth-3 binary-root speculative tree (T=7 verify nodes) verified in one shared-KV pass.

    Topology (parents = (-1, 0, 0, 1, 2, 3, 4)):
      depth 0: node 0 (`last`)
      depth 1: node 1 (top-1), node 2 (top-2)
      depth 2: node 3 (child of 1), node 4 (child of 2)
      depth 3: node 5 (child of 3), node 6 (child of 4)
    """

    PARENTS = (-1, 0, 0, 1, 2, 3, 4)
    DEPTHS = (0, 1, 1, 2, 2, 3, 3)

    def __init__(self, dec, mtp: MTPLayer, max_new: int = 512):
        self.dec, self.mtp = dec, mtp
        dev = dec.dev
        T = len(self.PARENTS)
        D = max(self.DEPTHS) + 1  # 4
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
        self.win_idx, self.post_conv_table = _tree_conv_indices(self.PARENTS, dec.conv_k, dev)

        hidden_dim = getattr(dec, "d", None) or dec.embed.shape[1]
        self.buf = {
            "p": torch.zeros(1, dtype=torch.long, device=dev),
            "nodes": torch.zeros(T, dtype=torch.long, device=dev),
            "drafts": torch.zeros(D, dtype=torch.long, device=dev),  # kept for reset() compatibility
            "prev_h": torch.zeros(D, hidden_dim, device=dev, dtype=dec.dtype),
            "prev_tok": torch.zeros(D, dtype=torch.long, device=dev),
            "prev_n": torch.zeros(1, dtype=torch.long, device=dev),
            "prev_p0": torch.zeros(1, dtype=torch.long, device=dev),
            "out": torch.zeros(max_new + 8 * T, dtype=torch.long, device=dev),
            "n_out": torch.zeros(1, dtype=torch.long, device=dev),
            "rounds": torch.zeros(1, dtype=torch.long, device=dev),
            "accepted": torch.zeros(1, dtype=torch.long, device=dev),
        }
        self.graph = None

    def _mask(self, positions: torch.Tensor) -> torch.Tensor:
        allowed = self.ar[None, :] <= positions[:, None]
        return torch.where(allowed, 0.0, float("-inf")).to(self.dec.dtype)[None, None]

    def _greedy(self, logits: torch.Tensor) -> torch.Tensor:
        return self.dec.greedy(logits) if hasattr(self.dec, "greedy") else logits.argmax(-1)

    def _topk2(self, logits: torch.Tensor) -> torch.Tensor:
        eos = getattr(self.dec, "_eos_idx", None)
        if eos is not None:
            logits = logits.clone()
            logits.index_fill_(-1, eos, float("-inf"))
        return logits.topk(2, dim=-1).indices[0]

    def _round(self):
        b, dec, mtp = self.buf, self.dec, self.mtp
        nodes = b["nodes"]
        nodes[0:1].copy_(b["drafts"][0:1])

        # 1: MTP over previous winning branch's D=4 verify rows -> top-2 root candidates
        pos = b["prev_p0"] + 1 + self.kk4
        logits, hm = mtp.forward(b["prev_tok"], b["prev_h"], pos, self._mask(pos))
        n0 = b["prev_n"]
        top2 = self._topk2(logits.index_select(0, n0))
        nodes[1:3].copy_(top2)
        h_root = hm.index_select(0, n0)

        # 2a: Branch A (node 1 -> 3 -> 5)
        p1 = b["p"] + 1
        lg3, h1 = mtp.forward(nodes[1:2], h_root, p1, self._mask(p1))
        nodes[3:4].copy_(self._greedy(lg3))
        p2 = b["p"] + 2
        lg5, _ = mtp.forward(nodes[3:4], h1, p2, self._mask(p2))
        nodes[5:6].copy_(self._greedy(lg5))

        # 2b: Branch B (node 2 -> 4 -> 6) overwrites temporary draft slots p+1, p+2 cleanly
        lg4, h2 = mtp.forward(nodes[2:3], h_root, p1, self._mask(p1))
        nodes[4:5].copy_(self._greedy(lg4))
        lg6, _ = mtp.forward(nodes[4:5], h2, p2, self._mask(p2))
        nodes[6:7].copy_(self._greedy(lg6))

        # 3: Single shared-KV tree verify over all T=7 nodes
        pos_rope = b["p"] + self.depths
        slot_idx = b["p"] + self.kk7
        dense_mask = None
        if dec.kv is None:
            pref = (self.ar[None, :] < b["p"]).expand(len(self.PARENTS), -1)
            tm_bool = torch.zeros((len(self.PARENTS), dec.max_len), device=dec.dev, dtype=torch.bool)
            tm_bool |= pref
            tm_bool.index_copy_(1, slot_idx, self.tree_mask.bool())
            dense_mask = torch.where(tm_bool, 0.0, float("-inf")).to(dec.dtype)[None, None]
        lg = dec.forward_tree(nodes, b["p"], pos_rope, slot_idx, self.tree_mask, self.PARENTS, self.win_idx, dense_mask=dense_mask)
        g = self._greedy(lg)
        hv = dec.norm(dec.last_hidden, dec.final_norm)

        # Longest accepted prefix along Branch A vs Branch B
        ma = torch.stack([nodes[1] == g[0], nodes[3] == g[1], nodes[5] == g[3]]).long()
        mb = torch.stack([nodes[2] == g[0], nodes[4] == g[2], nodes[6] == g[4]]).long()
        na = ma.cumprod(0).sum()
        nb = mb.cumprod(0).sum()
        use_b = nb > na
        n = torch.maximum(na, nb)
        win_nodes = torch.where(use_b, self.path_b, self.path_a)
        win_leaf = win_nodes.index_select(0, n.view(1))[0]
        g_branch = g.index_select(0, win_nodes)
        post_conv = self.post_conv_table.index_select(0, win_leaf.view(1))[0]
        dec.commit_tree(b["p"], win_leaf, win_nodes, post_conv)

        b["out"].index_copy_(0, b["n_out"] + self.kk4, g_branch)
        b["n_out"].add_(n + 1)

        g_next = g_branch.index_select(0, n.view(1))
        b["prev_h"].copy_(hv.index_select(0, win_nodes))
        b["prev_tok"][:3].copy_(nodes.index_select(0, win_nodes[1:]))
        b["prev_tok"].index_copy_(0, n.view(1), g_next)
        b["prev_n"].copy_(n.view(1))
        b["prev_p0"].copy_(b["p"])
        b["p"].add_(n + 1)
        b["drafts"][0:1].copy_(g_next)
        b["rounds"].add_(1)
        b["accepted"].add_(n)

    def prefill_long(self, prompt: torch.Tensor, chunk: int = 2048):
        return MTPSelfSpec.prefill_long(self, prompt, chunk=chunk)

    def reset(self, P: int, first: int, h_last: torch.Tensor):
        MTPSelfSpec.reset(self, P, first, h_last)
        self.buf["nodes"].zero_()

    def capture(self, reset_fn):
        if self.dec.verify_rows < len(self.PARENTS):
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

    def generate(self, prompt: torch.Tensor, n_new: int, check_every: int = 1):
        first, hl = self.prefill_long(prompt)
        self.reset(prompt.shape[0], first, hl)
        b = self.buf
        while True:
            for _ in range(check_every):
                self.graph.replay() if self.graph is not None else self._round()
            if int(b["n_out"]) >= n_new:
                break
        return b["out"][:n_new].clone(), int(b["rounds"]), int(b["accepted"])
