"""Inkling 2 Mini DSpark + Markov RNN_hidden speculative drafter and CUDA-graph runner."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from safetensors import safe_open

from radan_engine.inkling2_decode import Inkling2LoopedDecoder
from radan_engine.inkling2_kernels import (
    dspark_full_joint_attn,
    dspark_sliding_joint_attn,
)
from radan_engine.kernels import q8_0_quantize, rms_norm_f32, w8a16
from radan_engine.kv import KVStore
from radan_engine.vram import VRAMGuard, estimate_kv_bytes


@dataclass
class _DSparkLayerWeights:
    layer_idx: int
    is_sliding: bool
    slot: int
    dflare_norm: torch.Tensor
    kv_ctx_proj: torch.Tensor     # fused (2 * kv_dim, H)
    k_norm_ctx: torch.Tensor
    input_norm: torch.Tensor
    qkv_proj: torch.Tensor        # fused (q_dim + 2 * kv_dim, H)
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    o_proj: torch.Tensor
    post_norm: torch.Tensor
    gate_up_proj: torch.Tensor    # fused (2 * I, H)
    down_proj: torch.Tensor


class Inkling2DSparkDrafter:
    """3-layer DSpark parallel draft backbone with RNN_hidden Markov head for Inkling 2."""

    def __init__(
        self,
        dec: Inkling2LoopedDecoder,
        mtp_tensors: dict[str, torch.Tensor],
        max_context: int | None = None,
        kv_mode: str = "auto",
        head_mode: str = "bf16",
        draft_sink: int = 64,
        draft_window: int | None = None,
        vram_guard: VRAMGuard | None = None,
        mtp_config: dict | None = None,
    ):
        self.dec = dec
        self.dev = dec.dev
        self.guard = vram_guard or dec.guard
        mc = mtp_config if mtp_config is not None else getattr(dec, "config", {}).get("mtp_config", {})
        self.H = int(mc.get("hidden_size", dec.H))
        self.n_layers = int(mc.get("num_hidden_layers", 3))
        self.n_heads = int(mc.get("num_attention_heads", dec.n_heads))
        self.n_kv = int(mc.get("num_key_value_heads", dec.n_kv_heads))
        self.hd = int(mc.get("head_dim", dec.hd))
        self.I = int(mc.get("intermediate_size", self.H * 4))
        self.theta = float(mc.get("rope_theta", 1_000_000.0))
        self.eps = float(mc.get("rms_norm_eps", dec.eps))
        self.local_layer_ids = set(mc.get("local_layer_ids", [0, 2]))
        self.window = int(mc.get("sliding_window_size", 1024))
        self.block_size = int(mc.get("block_size", 8))
        self.markov_rank = int(mc.get("markov_rank", 256))
        self.head_mode = head_mode

        max_ctx = int(max_context if max_context is not None else dec.max_context)
        self.max_context = max_ctx
        self.draft_sink = int(draft_sink)
        self.draft_window = (2048 if max_ctx >= 16384 else 0) if draft_window is None else int(draft_window)

        n_sl = sum(1 for lid in range(self.n_layers) if lid in self.local_layer_ids)
        n_fu = self.n_layers - n_sl
        self.n_sliding = n_sl
        self.n_full = n_fu
        self.ring_cap = self.window + 32

        if kv_mode == "auto":
            kv_mode = "bf16" if max_ctx <= 32768 else "int8"
        if kv_mode not in ("bf16", "int8"):
            kv_mode = "int8"
        self.kv_mode = kv_mode

        def take(k: str, dtype=torch.bfloat16) -> torch.Tensor:
            return mtp_tensors[k].detach().to(device=self.dev, dtype=dtype).contiguous()

        self.fuse_alpha = F.softmax(take("fuse_weight", torch.float32), dim=-1).contiguous()  # (L+1, n_taps)
        self.mask_embed = take("mask_embed")  # (H,)
        self.mask_embed_rows = self.mask_embed.unsqueeze(0).expand(self.block_size - 1, self.H).contiguous()
        self.final_norm_w = take("norm.weight")

        self.layers: list[_DSparkLayerWeights] = []
        s_slot = f_slot = 0
        for lid in range(self.n_layers):
            pre, sa = f"layers.{lid}.", f"layers.{lid}.self_attn."
            is_s = lid in self.local_layer_ids
            slot = s_slot if is_s else f_slot
            if is_s:
                s_slot += 1
            else:
                f_slot += 1
            kc_w = take(sa + "k_proj_ctx.weight")
            vc_w = take(sa + "v_proj_ctx.weight")
            qw = take(sa + "q_proj.weight")
            kw = take(sa + "k_proj.weight")
            vw = take(sa + "v_proj.weight")
            gw = take(pre + "mlp.gate_proj.weight")
            uw = take(pre + "mlp.up_proj.weight")
            self.layers.append(_DSparkLayerWeights(
                layer_idx=lid,
                is_sliding=is_s,
                slot=slot,
                dflare_norm=take(pre + "dflare_norm.weight"),
                kv_ctx_proj=torch.cat([kc_w, vc_w], dim=0).contiguous(),
                k_norm_ctx=take(sa + "k_norm_ctx.weight"),
                input_norm=take(pre + "input_layernorm.weight"),
                qkv_proj=torch.cat([qw, kw, vw], dim=0).contiguous(),
                q_norm=take(sa + "q_norm.weight"),
                k_norm=take(sa + "k_norm.weight"),
                o_proj=take(sa + "o_proj.weight"),
                post_norm=take(pre + "post_attention_layernorm.weight"),
                gate_up_proj=torch.cat([gw, uw], dim=0).contiguous(),
                down_proj=take(pre + "mlp.down_proj.weight"),
            ))

        # Markov RNN_hidden head + FP64-folded LM head projection
        self.markov_dflare_norm = take("markov_head.dflare_norm.weight")
        self.markov_w1 = take("markov_head.markov_w1.weight")  # (V_mtp, R)
        self.rnn_proj_w = take("markov_head.rnn_proj.weight")   # (3*R, 2*R + 2*H)
        self.rnn_proj_b = take("markov_head.rnn_proj.bias", torch.float32)  # (3*R,)

        hw_d = mtp_tensors["markov_head.hidden_out.weight"].detach().to(self.dev, torch.float64)
        hb_d = mtp_tensors["markov_head.hidden_out.bias"].detach().to(self.dev, torch.float64)
        lmw_d = dec.lm_head_w.double()
        fold_w = (lmw_d @ hw_d).to(torch.bfloat16).contiguous()  # (V, R)
        self.fold_b = (lmw_d @ hb_d).to(torch.float32).contiguous()  # (V,)
        if head_mode == "q8" and (self.markov_rank % 32 == 0):
            self.fold_q, self.fold_d = q8_0_quantize(fold_w)
            self.fold_w = None
        else:
            self.fold_w = fold_w
            self.fold_q = self.fold_d = None

        self._zero_state = torch.zeros((self.markov_rank,), device=self.dev, dtype=torch.float32)
        self._blk_offs = torch.arange(self.block_size, device=self.dev, dtype=torch.long)

        self._alloc_caches(max_ctx, kv_mode)

    def _alloc_caches(self, max_context: int, kv_mode: str):
        kv_dim = self.n_kv * self.hd
        cap = max_context + self.block_size + 16
        need_ring = self.n_sliding * 2 * self.ring_cap * kv_dim * 2
        need_full = estimate_kv_bytes(self.n_full, self.n_kv, self.hd, cap, kv_mode) if self.n_full > 0 else 0
        need_rope = cap * self.hd * 4 * 2
        self.guard.check_fit(need_ring + need_full + need_rope, label=f"dspark kv max_len={max_context} ({kv_mode})")

        inv = 1.0 / (self.theta ** (torch.arange(0, self.hd, 2, device=self.dev, dtype=torch.float32) / self.hd))
        pos = torch.arange(cap, device=self.dev, dtype=torch.float32)
        ang = pos.unsqueeze(-1) * inv.unsqueeze(0)
        emb = torch.cat([ang, ang], dim=-1)
        self.cos_tab = emb.cos().contiguous()  # FP32 (cap, hd)
        self.sin_tab = emb.sin().contiguous()

        self.ring_k = torch.zeros((self.n_sliding, self.ring_cap, self.n_kv, self.hd), device=self.dev, dtype=torch.bfloat16) if self.n_sliding > 0 else None
        self.ring_v = torch.zeros((self.n_sliding, self.ring_cap, self.n_kv, self.hd), device=self.dev, dtype=torch.bfloat16) if self.n_sliding > 0 else None
        self.kv_store = KVStore(self.n_full, self.n_kv, cap, self.hd, kv_mode, self.dev) if self.n_full > 0 else None

    def set_max_len(self, max_context: int, kv_mode: str | None = None, draft_window: int | None = None):
        mode = kv_mode or self.kv_mode
        if mode == "auto":
            mode = "bf16" if max_context <= 32768 else "int8"
        self.max_context = int(max_context)
        self.kv_mode = mode
        if draft_window is not None:
            self.draft_window = int(draft_window)
        else:
            self.draft_window = 2048 if max_context >= 16384 else 0
        self.ring_k = self.ring_v = self.kv_store = None
        torch.cuda.empty_cache()
        self._alloc_caches(self.max_context, self.kv_mode)

    @classmethod
    def from_pretrained(cls, dec: Inkling2LoopedDecoder, model_dir: str, **kwargs) -> "Inkling2DSparkDrafter":
        mtp_path = os.path.join(model_dir, "mtp.safetensors")
        st: dict[str, torch.Tensor] = {}
        with safe_open(mtp_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                st[k] = f.get_tensor(k)
        return cls(dec, st, **kwargs)

    def _apply_rope(self, x: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
        cos = self.cos_tab.index_select(0, pos_ids).unsqueeze(-2)  # (M, 1, hd)
        sin = self.sin_tab.index_select(0, pos_ids).unsqueeze(-2)
        xf = x.float()
        half = xf.shape[-1] // 2
        rot = torch.cat([-xf[..., half:], xf[..., :half]], dim=-1)
        return (xf * cos + rot * sin).to(x.dtype)

    @torch.inference_mode()
    def append_context_tensor(self, taps: torch.Tensor, pos_start_t: torch.Tensor):
        """Graph-safe write of `taps (M, n_taps, H)` at `pos_start_t + [0..M)` into DSpark context caches."""
        M = taps.shape[0]
        pos_ids = pos_start_t.unsqueeze(0) + torch.arange(M, device=self.dev, dtype=torch.long)
        kv_dim = self.n_kv * self.hd
        taps_t = taps.transpose(1, 2).float()  # (M, H, n_taps)
        for lw in self.layers:
            fused = torch.matmul(taps_t, self.fuse_alpha[lw.layer_idx]).to(torch.bfloat16)  # (M, H)
            ctx_n = rms_norm_f32(fused, lw.dflare_norm, self.eps)
            kc, vc = F.linear(ctx_n, lw.kv_ctx_proj).split([kv_dim, kv_dim], dim=-1)
            kc = self._apply_rope(rms_norm_f32(kc.view(M, self.n_kv, self.hd), lw.k_norm_ctx, self.eps), pos_ids)
            vc = vc.view(M, self.n_kv, self.hd)
            if lw.is_sliding:
                slots = pos_ids % self.ring_cap
                self.ring_k[lw.slot].index_copy_(0, slots, kc)
                self.ring_v[lw.slot].index_copy_(0, slots, vc)
            else:
                self.kv_store.write(lw.slot, pos_ids, kc, vc)

    @torch.inference_mode()
    def prefill_context(self, start: int, taps: torch.Tensor, chunk: int = 256):
        """Write prompt chunk `taps (M, n_taps, H)` starting at `start` (safe up to 128k contexts)."""
        M = taps.shape[0]
        for off in range(0, M, chunk):
            sub = taps[off : off + chunk]
            p_t = torch.tensor(start + off, device=self.dev, dtype=torch.long)
            self.append_context_tensor(sub, p_t)

    @torch.inference_mode()
    def draft_block(
        self,
        cur_tok: torch.Tensor,          # 0-D or (1,) int64
        f_ctx_taps: torch.Tensor,       # (n_taps, H) BF16 from last committed target pos
        ctx_len_ptr: torch.Tensor,      # 0-D int64 tensor = number of committed context tokens
        cand_ids_out: torch.Tensor,     # (B,) int64 output buffer (slot 0 updated or preserved)
        n_draft: int | None = None,
    ) -> torch.Tensor:
        """Draft `n_draft` (<= B-1) tokens via DSpark 3-layer backbone + RNN_hidden Markov head."""
        B = self.block_size
        n_d = (B - 1) if n_draft is None else int(n_draft)
        q_dim = self.n_heads * self.hd
        kv_dim = self.n_kv * self.hd

        tok0_v = cur_tok.view(1)
        cand_ids_out[:1].copy_(tok0_v)
        t0 = rms_norm_f32(F.embedding(tok0_v, self.dec.embed_w), self.dec.embed_norm_w, self.eps)
        h_blk = torch.cat([t0, self.mask_embed_rows], dim=0)  # (B, H)
        blk_pos = ctx_len_ptr.unsqueeze(0) + self._blk_offs  # (B,)

        for lw in self.layers:
            hn = rms_norm_f32(h_blk, lw.input_norm, self.eps)
            qb, kb, vb = F.linear(hn, lw.qkv_proj).split([q_dim, kv_dim, kv_dim], dim=-1)
            qb = self._apply_rope(rms_norm_f32(qb.view(B, self.n_heads, self.hd), lw.q_norm, self.eps), blk_pos)
            kb = self._apply_rope(rms_norm_f32(kb.view(B, self.n_kv, self.hd), lw.k_norm, self.eps), blk_pos)
            vb = vb.view(B, self.n_kv, self.hd)

            if lw.is_sliding:
                attn = dspark_sliding_joint_attn(
                    qb, self.ring_k[lw.slot], self.ring_v[lw.slot], kb, vb, ctx_len_ptr, window=self.window,
                )
            else:
                attn = dspark_full_joint_attn(
                    qb, self.kv_store, lw.slot, kb, vb, ctx_len_ptr,
                    nsplit=16, draft_sink=self.draft_sink, draft_window=self.draft_window,
                )
            h_blk = h_blk + F.linear(attn.reshape(B, q_dim), lw.o_proj)

            hn2 = rms_norm_f32(h_blk, lw.post_norm, self.eps)
            gate, up = F.linear(hn2, lw.gate_up_proj).split([self.I, self.I], dim=-1)
            h_blk = h_blk + F.linear(F.silu(gate) * up, lw.down_proj)

        h_blk = rms_norm_f32(h_blk, self.final_norm_w, self.eps)  # (B, H) BF16
        # Batched Tensor-Core GEMM over all B=8 block rows (reads lm_head_w once!)
        base_logits = F.linear(h_blk, self.dec.lm_head_w).float()  # (B, V)

        f_ctx_fused = torch.matmul(f_ctx_taps.t().float(), self.fuse_alpha[-1]).to(torch.bfloat16)
        f_ctx = rms_norm_f32(f_ctx_fused, self.markov_dflare_norm, self.eps)  # (H,) BF16

        state = self._zero_state
        prev_tok = cur_tok.view(())
        R = self.markov_rank
        for si in range(n_d):
            prev_emb = self.markov_w1.index_select(0, prev_tok.view(1)).squeeze(0)
            inp = torch.cat([state.to(torch.bfloat16), prev_emb, h_blk[1 + si], f_ctx], dim=0)
            raw = F.linear(inp, self.rnn_proj_w).float() + self.rnn_proj_b
            c0, c1, c2 = raw.split(R, dim=-1)
            gt_v = torch.sigmoid(c0)
            state = gt_v * state + (1.0 - gt_v) * torch.tanh(c1)
            lat_bf = torch.tanh(c2).to(torch.bfloat16)
            if self.fold_q is not None:
                corr = w8a16(lat_bf.unsqueeze(0), self.fold_q, self.fold_d).squeeze(0).float()
            else:
                corr = F.linear(lat_bf, self.fold_w).float()
            logits_k = base_logits[1 + si] + corr + self.fold_b
            pred = logits_k.argmax(dim=-1)
            cand_ids_out[1 + si].copy_(pred)
            prev_tok = pred
        return cand_ids_out[: 1 + n_d]


class Inkling2DSparkRunner:
    """CUDA-graphed DSpark + Inkling2 exact greedy speculative decoding runner."""

    def __init__(self, dec: Inkling2LoopedDecoder, drafter: Inkling2DSparkDrafter):
        self.dec = dec
        self.drafter = drafter
        self.dev = dec.dev
        self._round_cache: dict[int, tuple] = {}
        self._step_cache: dict = {}

    def _build_round_graph(self, n_draft: int):
        M = n_draft + 1
        cand_ids = torch.zeros((self.drafter.block_size,), device=self.dev, dtype=torch.long)
        f_ctx_taps = torch.zeros((len(self.dec.tap_layer_ids), self.dec.H), device=self.dev, dtype=torch.bfloat16)
        out_tokens = torch.zeros((M,), device=self.dev, dtype=torch.long)
        out_n = torch.zeros((), device=self.dev, dtype=torch.long)
        out_matches = torch.zeros((), device=self.dev, dtype=torch.long)

        def round_step():
            # 1. Draft n_draft tokens conditioned on cand_ids[0] and f_ctx_taps
            self.drafter.draft_block(cand_ids[0], f_ctx_taps, self.dec._pos_gpu, cand_ids, n_draft=n_draft)
            # 2. Verify M = n_draft + 1 tokens in one batched target forward pass
            v_logits = self.dec.forward_verify(cand_ids[:M], capture_taps=True)
            t_next = v_logits.argmax(dim=-1)  # (M,)
            matches = (cand_ids[1:M] == t_next[:-1]).to(torch.int64)
            n_match = matches.cumprod(dim=0).sum()  # 0..n_draft
            n_acc = n_match + 1
            # 3. Append target taps [0..M) into DSpark context KV before _pos_gpu advances
            self.drafter.append_context_tensor(self.dec.tap_buf[:M], self.dec._pos_gpu)
            idx_m = n_match.view(1)
            f_ctx_taps.copy_(self.dec.tap_buf[:M].index_select(0, idx_m).squeeze(0))
            self.dec.commit_linear(n_acc)
            bonus_tok = t_next.index_select(0, idx_m).squeeze(0)
            cand_ids[0].copy_(bonus_tok)
            out_tokens.copy_(t_next)
            out_n.copy_(n_acc)
            out_matches.copy_(n_match)

        snap = self.dec.snapshot()
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(3):
                round_step()
                self.dec.restore(snap)
        torch.cuda.current_stream().wait_stream(warm)
        self.dec.restore(snap)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            round_step()
        self.dec.restore(snap)

        state = {
            "cand_ids": cand_ids,
            "f_ctx_taps": f_ctx_taps,
            "out_tokens": out_tokens,
            "out_n": out_n,
            "out_matches": out_matches,
        }
        return g.replay, round_step, state

    def clear_graphs(self):
        """Release captured CUDA graphs (call after resizing KV caches)."""
        self._round_cache.clear()
        self._step_cache.clear()

    def _build_plain_step_graph(self):
        tok_buf = torch.zeros((1,), device=self.dev, dtype=torch.long)
        last_tap = torch.zeros((len(self.dec.tap_layer_ids), self.dec.H), device=self.dev, dtype=torch.bfloat16)

        def plain_step():
            pids = self.dec._pos_gpu.unsqueeze(0)
            lg = self.dec._forward_tokens(
                tok_buf, pos_start=self.dec._pos_gpu, pos_ids=pids,
                update_state=True, record_cand=False,
                capture_taps=True, tap_out=self.dec.tap_buf[:1],
            )
            self.drafter.append_context_tensor(self.dec.tap_buf[:1], self.dec._pos_gpu)
            last_tap.copy_(self.dec.tap_buf[0])
            self.dec._pos_gpu.add_(1)
            tok_buf.copy_(lg.argmax(dim=-1))

        snap = self.dec.snapshot()
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(3):
                plain_step()
                self.dec.restore(snap)
        torch.cuda.current_stream().wait_stream(warm)
        self.dec.restore(snap)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            plain_step()
        self.dec.restore(snap)
        return g.replay, tok_buf, last_tap

    @torch.inference_mode()
    def prefill_with_snapshot(
        self,
        prompt_ids: torch.Tensor,
        prefill_chunk: int = 256,
    ) -> dict:
        """Prefill `prompt_ids` into target & DSpark caches and snapshot sliding rings + conv state (~182 MB)."""
        last_taps = torch.zeros((len(self.dec.tap_layer_ids), self.dec.H), device=self.dev, dtype=torch.bfloat16)

        def on_ctx(start: int, taps: torch.Tensor):
            self.drafter.prefill_context(start, taps)
            last_taps.copy_(taps[-1])

        t_pre0 = time.perf_counter()
        first_lg = self.dec.prefill_chunked(prompt_ids, chunk=prefill_chunk, tap_context_fn=on_ctx)
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t_pre0
        first_tok = int(first_lg[0].argmax())
        snap = {
            "dec_snap": self.dec.snapshot(),
            "dec_rk": self.dec.ring_k.clone(),
            "dec_rv": self.dec.ring_v.clone(),
            "dr_rk": self.drafter.ring_k.clone() if self.drafter.ring_k is not None else None,
            "dr_rv": self.drafter.ring_v.clone() if self.drafter.ring_v is not None else None,
            "last_taps": last_taps,
            "first_tok": first_tok,
            "prefill_s": prefill_s,
        }
        if prompt_ids.numel() > 8192:
            torch.cuda.empty_cache()
        return snap

    @torch.inference_mode()
    def restore_snapshot(self, psnap: dict):
        self.dec.restore(psnap["dec_snap"])
        self.dec.ring_k.copy_(psnap["dec_rk"])
        self.dec.ring_v.copy_(psnap["dec_rv"])
        if psnap["dr_rk"] is not None:
            self.drafter.ring_k.copy_(psnap["dr_rk"])
            self.drafter.ring_v.copy_(psnap["dr_rv"])

    @torch.inference_mode()
    def decode_from_snapshot(
        self,
        psnap: dict,
        max_new: int = 128,
        n_draft: int = 7,
        use_cuda_graph: bool = True,
        stop_tokens: set[int] | None = None,
        adaptive: bool = False,
        probe_every: int = 32,
        min_round_tokens: float = 2.1,
    ) -> dict:
        """Restore a prefill snapshot and run exact greedy DSpark decode (`max_new` tokens)."""
        self.restore_snapshot(psnap)
        return self._run_decode_loop(
            first_tok=psnap["first_tok"],
            last_taps=psnap["last_taps"],
            prefill_s=psnap["prefill_s"],
            max_new=max_new,
            n_draft=n_draft,
            use_cuda_graph=use_cuda_graph,
            stop_tokens=stop_tokens,
            adaptive=adaptive,
            probe_every=probe_every,
            min_round_tokens=min_round_tokens,
        )

    @torch.inference_mode()
    def spec_decode_exact(
        self,
        prompt_ids: torch.Tensor,
        max_new: int = 128,
        n_draft: int = 7,
        use_cuda_graph: bool = True,
        prefill_chunk: int = 256,
        stop_tokens: set[int] | None = None,
        adaptive: bool = False,
        probe_every: int = 32,
        min_round_tokens: float = 2.1,
        on_tokens=None,
        stop_event=None,
    ) -> dict:
        """Prefill `prompt_ids` and generate `max_new` exact greedy tokens using DSpark + Inkling2."""
        assert 1 <= n_draft < self.drafter.block_size
        last_taps = torch.zeros((len(self.dec.tap_layer_ids), self.dec.H), device=self.dev, dtype=torch.bfloat16)

        def on_ctx(start: int, taps: torch.Tensor):
            self.drafter.prefill_context(start, taps)
            last_taps.copy_(taps[-1])

        t_pre0 = time.perf_counter()
        first_lg = self.dec.prefill_chunked(prompt_ids, chunk=prefill_chunk, tap_context_fn=on_ctx)
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t_pre0
        first_tok = int(first_lg[0].argmax())
        return self._run_decode_loop(
            first_tok=first_tok,
            last_taps=last_taps,
            prefill_s=prefill_s,
            max_new=max_new,
            n_draft=n_draft,
            use_cuda_graph=use_cuda_graph,
            stop_tokens=stop_tokens,
            adaptive=adaptive,
            probe_every=probe_every,
            min_round_tokens=min_round_tokens,
            on_tokens=on_tokens,
            stop_event=stop_event,
        )

    def _run_decode_loop(
        self,
        first_tok: int,
        last_taps: torch.Tensor,
        prefill_s: float,
        max_new: int,
        n_draft: int,
        use_cuda_graph: bool,
        stop_tokens: set[int] | None,
        adaptive: bool,
        probe_every: int,
        min_round_tokens: float,
        on_tokens=None,
        stop_event=None,
    ) -> dict:
        assert 1 <= n_draft < self.drafter.block_size

        generated = [first_tok]
        if on_tokens is not None and max_new >= 1:
            on_tokens([first_tok])
        if max_new <= 1 or (stop_tokens and first_tok in stop_tokens) or (stop_event is not None and stop_event.is_set()):
            return {
                "tokens": generated,
                "rounds": 0,
                "drafted": 0,
                "accepted": 0,
                "accept_rate": 0.0,
                "mean_accept": 0.0,
                "mean_tokens_per_round": 1.0,
                "prefill_s": prefill_s,
                "decode_s": 0.0,
                "tokens_per_s": 0.0,
            }

        if n_draft not in self._round_cache:
            self._round_cache[n_draft] = self._build_round_graph(n_draft)
        replay_fn, eager_fn, st = self._round_cache[n_draft]
        step_fn = replay_fn if use_cuda_graph else eager_fn

        if adaptive and "plain" not in self._step_cache:
            self._step_cache["plain"] = self._build_plain_step_graph()

        st["cand_ids"][0] = first_tok
        st["f_ctx_taps"].copy_(last_taps)

        rounds = drafted = accepted = plain_steps = 0
        ema_tpr = 3.0
        plain_streak = 0
        torch.cuda.synchronize()
        t_dec0 = time.perf_counter()
        while len(generated) < max_new:
            if stop_event is not None and stop_event.is_set():
                break
            if adaptive and plain_streak > 0 and plain_streak <= probe_every:
                p_replay, p_tok, p_tap = self._step_cache["plain"]
                p_tok.copy_(st["cand_ids"][:1])
                p_replay()
                nxt = int(p_tok[0].item())
                st["cand_ids"][0].copy_(p_tok[0])
                st["f_ctx_taps"].copy_(p_tap)
                plain_steps += 1
                plain_streak += 1
                generated.append(nxt)
                if on_tokens is not None:
                    on_tokens([nxt])
                if plain_streak > probe_every:
                    plain_streak = 0
                if stop_tokens and nxt in stop_tokens:
                    break
                continue

            step_fn()
            n_acc = int(st["out_n"].item())
            n_m = int(st["out_matches"].item())
            toks = st["out_tokens"][:n_acc].tolist()
            rounds += 1
            drafted += n_draft
            accepted += n_m
            ema_tpr = 0.7 * ema_tpr + 0.3 * n_acc
            if adaptive and ema_tpr < min_round_tokens:
                plain_streak = 1

            hit_stop = False
            need = max_new - len(generated)
            emitted_slice: list[int] = []
            for t in toks[:need]:
                generated.append(t)
                emitted_slice.append(t)
                if stop_tokens and t in stop_tokens:
                    hit_stop = True
                    break
            if on_tokens is not None and emitted_slice:
                on_tokens(emitted_slice)
            if hit_stop:
                break
        torch.cuda.synchronize()
        decode_s = time.perf_counter() - t_dec0
        self.dec.pos = int(self.dec._pos_gpu.item())

        return {
            "tokens": generated,
            "rounds": rounds,
            "plain_steps": plain_steps,
            "drafted": drafted,
            "accepted": accepted,
            "accept_rate": accepted / max(1, drafted),
            "mean_accept": accepted / max(1, rounds),
            "mean_tokens_per_round": (len(generated) - 1) / max(1, rounds + plain_steps),
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "tokens_per_s": (len(generated) - 1) / max(1e-6, decode_s),
        }
