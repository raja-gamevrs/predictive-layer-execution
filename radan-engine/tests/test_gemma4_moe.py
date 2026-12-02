"""Unit tests for native Gemma4MoEDecoder and Gemma4Assistant speculative runners."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from radan_engine.adaptive_spec import AdaptiveSpecRunner
from radan_engine.gemma4_assistant import (
    Gemma4Assistant,
    Gemma4AssistantLadder,
    Gemma4AssistantTreeSpec,
)
from radan_engine.gemma4_moe_decode import Gemma4MoEDecoder, _norm_ref, _rot, bmm_attention
from radan_engine.gguf_loader import (
    dequant_q4_0,
    dequant_q6_k,
    unpack_q4_0_blocks,
    unpack_q6_k_blocks,
)


def _make_q4_0_pair(rng: np.random.Generator, shape: tuple[int, ...], scale_hi: float = 0.05, device: str = "cuda"):
    *lead, K = shape
    assert K % 32 == 0
    d_f16 = rng.uniform(0.005, scale_hi, size=(*lead, K // 32, 1)).astype(np.float16).view(np.uint8)
    qs = rng.integers(0, 256, size=(*lead, K // 32, 16), dtype=np.uint8)
    raw = np.concatenate([d_f16, qs], axis=-1).reshape(-1)
    qp, d = unpack_q4_0_blocks(raw, shape, device=device)
    w_ref = dequant_q4_0(raw, shape, device=device, dtype=torch.float32)
    return ("q4_0", qp, d), w_ref


def _make_q6_k_table(rng: np.random.Generator, V: int, K: int, device: str = "cuda"):
    assert K % 256 == 0
    nb = K // 256
    ql = rng.integers(0, 256, size=(V, nb, 128), dtype=np.uint8)
    qh = rng.integers(0, 256, size=(V, nb, 64), dtype=np.uint8)
    sc = rng.integers(-32, 32, size=(V, nb, 16), dtype=np.int8).view(np.uint8)
    d_f16 = rng.uniform(0.0002, 0.001, size=(V, nb, 1)).astype(np.float16).view(np.uint8)
    raw = np.concatenate([ql, qh, sc, d_f16], axis=-1).reshape(-1)
    q6k = unpack_q6_k_blocks(raw, (V, K), device=device)
    w_ref = dequant_q6_k(raw, (V, K), device=device, dtype=torch.float32)
    return q6k, w_ref


def _build_tiny_gemma4_moe(max_len: int = 128, kv_mode: str = "bf16", seed: int = 42):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = "cuda"
    d, nh, eps, window = 256, 4, 1e-6, 32
    V = 512
    E, topk, exp_ffn, dense_ffn = 8, 2, 64, 128
    geom = {"sliding": (64, 2), "full": (128, 1)}
    rope_params = {
        "sliding": {"base": 10000.0, "rope_freqs": None, "partial_rotary_factor": 1.0},
        "full": {"base": 1000000.0, "rope_freqs": None, "partial_rotary_factor": 0.25},
    }

    emb_q6k, emb_ref = _make_q6_k_table(rng, V, d, device=dev)
    final_norm = torch.rand(d, device=dev, dtype=torch.float32) * 0.4 + 0.8

    layers, ref_layers = [], []
    for li, (t, hd, nkv, kv_eq) in enumerate([("sliding", 64, 2, False), ("full", 128, 1, True)]):
        q_t, q_r = _make_q4_0_pair(rng, (nh * hd, d), device=dev)
        k_t, k_r = _make_q4_0_pair(rng, (nkv * hd, d), device=dev)
        v_t, v_r = (None, None) if kv_eq else _make_q4_0_pair(rng, (nkv * hd, d), device=dev)
        o_t, o_r = _make_q4_0_pair(rng, (d, nh * hd), device=dev)
        g_t, g_r = _make_q4_0_pair(rng, (dense_ffn, d), device=dev)
        u_t, u_r = _make_q4_0_pair(rng, (dense_ffn, d), device=dev)
        down_t, down_r = _make_q4_0_pair(rng, (d, dense_ffn), device=dev)

        w13_t, w13_r = _make_q4_0_pair(rng, (E, 2 * exp_ffn, d), device=dev)
        w2_t, w2_r = _make_q4_0_pair(rng, (E, d, exp_ffn), device=dev)

        ln1 = torch.rand(d, device=dev, dtype=torch.float32) * 0.4 + 0.8
        post_attn = torch.rand(d, device=dev, dtype=torch.float32) * 0.4 + 0.8
        qn = torch.rand(hd, device=dev, dtype=torch.float32) * 0.4 + 0.8
        kn = torch.rand(hd, device=dev, dtype=torch.float32) * 0.4 + 0.8
        ffn_norm = torch.rand(d, device=dev, dtype=torch.float32) * 0.4 + 0.8
        pre_ff_2 = torch.rand(d, device=dev, dtype=torch.float32) * 0.4 + 0.8
        post_ff_1 = torch.rand(d, device=dev, dtype=torch.float32) * 0.4 + 0.8
        post_ff_2 = torch.rand(d, device=dev, dtype=torch.float32) * 0.4 + 0.8
        post_ff = torch.rand(d, device=dev, dtype=torch.float32) * 0.4 + 0.8
        scalar = torch.tensor([0.5], device=dev, dtype=torch.bfloat16)

        router_w = (torch.randn(E, d, device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16)
        router_w[:, :E] += torch.eye(E, device=dev, dtype=torch.bfloat16) * 4.0
        router_s = torch.ones(d, device=dev, dtype=torch.float32) * 1.2
        down_s = torch.rand(E, device=dev, dtype=torch.float32) * 0.2 + 0.9

        layers.append({
            "type": t, "hd": hd, "nkv": nkv, "kv_eq": kv_eq,
            "ln1": ln1, "post_attn": post_attn, "qn": qn, "kn": kn,
            "q": q_t, "k": k_t, "v": v_t, "o": o_t,
            "ffn_norm": ffn_norm, "g": g_t, "u": u_t, "down": down_t, "post_ff": post_ff,
            "scalar": scalar, "is_moe": True,
            "pre_ff_2": pre_ff_2, "post_ff_1": post_ff_1, "post_ff_2": post_ff_2,
            "router_w": router_w, "router_s": router_s,
            "w13_q": w13_t[1], "w13_d": w13_t[2], "w2_q": w2_t[1], "w2_d": w2_t[2],
            "down_s": down_s,
        })
        ref_layers.append({
            "type": t, "hd": hd, "nkv": nkv, "kv_eq": kv_eq,
            "ln1": ln1, "post_attn": post_attn, "qn": qn, "kn": kn,
            "q": q_r, "k": k_r, "v": v_r, "o": o_r,
            "ffn_norm": ffn_norm, "g": g_r, "u": u_r, "down": down_r, "post_ff": post_ff,
            "scalar": scalar.float(), "pre_ff_2": pre_ff_2, "post_ff_1": post_ff_1, "post_ff_2": post_ff_2,
            "router_w": router_w.float(), "router_s": router_s,
            "w13": w13_r, "w2": w2_r, "down_s": down_s,
        })

    cfg = {
        "d": d, "nh": nh, "eps": eps, "softcap": 30.0, "window": window,
        "E": E, "topk": topk, "geom": geom, "rope_params": rope_params,
    }
    dec = Gemma4MoEDecoder(layers, emb_q6k, final_norm, cfg, max_len=max_len, kv_mode=kv_mode, device=dev)
    ref_cfg = {"d": d, "nh": nh, "eps": eps, "softcap": 30.0, "window": window, "topk": topk, "geom": geom, "rope_params": rope_params}
    return dec, (emb_ref, final_norm, ref_layers, ref_cfg)


def _build_tiny_assistant(dec: Gemma4MoEDecoder, seed: int = 99, quant_head: str | None = None):
    torch.manual_seed(seed)
    dev = "cuda"
    d_bb, d, ff, nh, eps, V = dec.d, 128, 256, dec.nh, dec.eps, dec.emb_q6k[0].shape[0]
    geom = dec.geom
    pre_proj = (torch.randn(d, 2 * d_bb, device=dev, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    post_proj = (torch.randn(d_bb, d, device=dev, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    final_norm = torch.rand(d, device=dev, dtype=torch.float32) * 0.4 + 0.8
    lm_head = (torch.randn(V, d, device=dev, dtype=torch.float32) * 0.08).to(torch.bfloat16)
    layers = []
    for t in ("sliding", "full"):
        hd = geom[t][0]
        layers.append({
            "type": t, "hd": hd,
            "ln1": torch.ones(d, device=dev, dtype=torch.float32),
            "qn": torch.ones(hd, device=dev, dtype=torch.float32),
            "q": (torch.randn(nh * hd, d, device=dev, dtype=torch.float32) * 0.05).to(torch.bfloat16),
            "o": (torch.randn(d, nh * hd, device=dev, dtype=torch.float32) * 0.05).to(torch.bfloat16),
            "post_attn": torch.ones(d, device=dev, dtype=torch.float32),
            "pre_ff": torch.ones(d, device=dev, dtype=torch.float32),
            "g": (torch.randn(ff, d, device=dev, dtype=torch.float32) * 0.05).to(torch.bfloat16),
            "u": (torch.randn(ff, d, device=dev, dtype=torch.float32) * 0.05).to(torch.bfloat16),
            "down": (torch.randn(d, ff, device=dev, dtype=torch.float32) * 0.05).to(torch.bfloat16),
            "post_ff": torch.ones(d, device=dev, dtype=torch.float32),
            "scalar": torch.tensor([0.5], device=dev, dtype=torch.bfloat16),
        })
    cfg = {
        "d": d, "nh": nh, "eps": eps,
        "hd_swa": geom["sliding"][0], "hd_full": geom["full"][0],
        "rope_params": {
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            "full_attention": {"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25},
        },
        "max_len": dec.max_len,
    }
    return Gemma4Assistant(layers, pre_proj, post_proj, final_norm, lm_head, cfg, device=dev, quant_head=quant_head)


def _ref_forward(ids: torch.Tensor, emb_ref, final_norm, ref_layers, cfg) -> torch.Tensor:
    T = ids.shape[0]
    d, nh, eps, window, topk = cfg["d"], cfg["nh"], cfg["eps"], cfg["window"], cfg["topk"]
    h = emb_ref[ids] * math.sqrt(d)
    pos = torch.arange(T, device=ids.device, dtype=torch.float32)
    cos_t, sin_t = {}, {}
    for t in ("sliding", "full"):
        hd = cfg["geom"][t][0]
        base = cfg["rope_params"][t]["base"]
        if t == "full":
            ang = int(0.25 * hd // 2)
            inv = 1.0 / (base ** (torch.arange(0, 2 * ang, 2, device=ids.device, dtype=torch.float32) / hd))
            inv = torch.cat([inv, torch.zeros(hd // 2 - ang, device=ids.device)])
        else:
            inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=ids.device, dtype=torch.float32) / hd))
        emb = torch.cat([pos[:, None] * inv[None]] * 2, dim=-1)
        cos_t[t], sin_t[t] = emb.cos()[:, None], emb.sin()[:, None]

    for L in ref_layers:
        t, hd, nkv = L["type"], L["hd"], L["nkv"]
        x = _norm_ref(h, L["ln1"], eps)
        q = _norm_ref(F.linear(x, L["q"]).view(T, nh, hd), L["qn"], eps)
        k_raw = F.linear(x, L["k"]).view(T, nkv, hd)
        v_raw = k_raw if L["kv_eq"] else F.linear(x, L["v"]).view(T, nkv, hd)
        k = _norm_ref(k_raw, L["kn"], eps)
        q = (q * cos_t[t] + _rot(q) * sin_t[t]).transpose(0, 1)
        k = (k * cos_t[t] + _rot(k) * sin_t[t]).transpose(0, 1)
        v = _norm_ref(v_raw, None, eps).transpose(0, 1)
        ar = torch.arange(T, device=ids.device)
        ok = (ar[None, :] <= ar[:, None])
        if t == "sliding":
            ok = ok & (ar[None, :] > ar[:, None] - window)
        mask = torch.where(ok, 0.0, float("-inf"))[None, None]
        attn = bmm_attention(q[None], k[None], v[None], mask, 1.0)[0].transpose(0, 1).reshape(T, nh * hd)
        h = h + _norm_ref(F.linear(attn, L["o"]), L["post_attn"], eps)

        xd = _norm_ref(h, L["ffn_norm"], eps)
        h1 = _norm_ref(F.linear(F.gelu(F.linear(xd, L["g"]), approximate="tanh") * F.linear(xd, L["u"]), L["down"]), L["post_ff_1"], eps)

        r = _norm_ref(h, None, eps) * (L["router_s"] / math.sqrt(d))
        probs = F.softmax(F.linear(r, L["router_w"]), dim=-1)
        tw, tidx = torch.topk(probs, topk, dim=-1)
        tw = tw / tw.sum(dim=-1, keepdim=True)
        xm = _norm_ref(h, L["pre_ff_2"], eps)
        moe_out = torch.zeros_like(h)
        for ti in range(T):
            for ki in range(topk):
                e = int(tidx[ti, ki])
                gu = F.linear(xm[ti:ti+1], L["w13"][e])
                g, u = gu.chunk(2, dim=-1)
                act = F.gelu(g, approximate="tanh") * u
                moe_out[ti] += F.linear(act, L["w2"][e])[0] * L["down_s"][e] * tw[ti, ki]
        h2 = _norm_ref(moe_out, L["post_ff_2"], eps)
        h = (h + _norm_ref(h1 + h2, L["post_ff"], eps)) * L["scalar"]

    logits = F.linear(_norm_ref(h, final_norm, eps), emb_ref)
    return 30.0 * torch.tanh(logits / 30.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gemma4_moe_matches_fp32_reference_across_window():
    dec, ref = _build_tiny_gemma4_moe(max_len=128, kv_mode="bf16", seed=123)
    emb_ref, final_norm, ref_layers, ref_cfg = ref
    torch.manual_seed(7)
    prompt = torch.randint(0, 512, (48,), device="cuda", dtype=torch.long)  # > window=32

    lg_ref = _ref_forward(prompt, emb_ref, final_norm, ref_layers, ref_cfg)
    lg_dec = dec.prefill_chunked(prompt, chunk=32, logits_rows=1)

    rel_err = (lg_dec[-1].float() - lg_ref[-1].float()).norm() / lg_ref[-1].float().norm()
    max_err = (lg_dec[-1].float() - lg_ref[-1].float()).abs().max().item()
    assert rel_err < 0.025, f"logits rel_err too high: {rel_err.item()}"
    assert max_err < 0.50, f"logits max error too high: {max_err}"
    assert int(lg_dec[-1].argmax()) == int(lg_ref[-1].argmax())

    # Decode 6 more tokens step-by-step and compare against full-sequence ref
    seq = prompt.clone()
    cur_tok = lg_dec[-1:].argmax(-1)
    for _ in range(6):
        seq = torch.cat([seq, cur_tok])
        pos = torch.tensor([seq.shape[0] - 1], device="cuda", dtype=torch.long)
        mask = torch.zeros(1, 1, 1, dec.max_len, device="cuda", dtype=dec.dtype)
        lg_step = dec.forward(cur_tok, pos, mask)
        lg_step_ref = _ref_forward(seq, emb_ref, final_norm, ref_layers, ref_cfg)[-1:]
        assert int(lg_step[-1].argmax()) == int(lg_step_ref[-1].argmax())
        cur_tok = lg_step[-1:].argmax(-1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kv_mode", ["bf16", "int8", "int4"])
def test_gemma4_assistant_ladder_adaptive_and_tree_exact_match(kv_mode):
    dec, _ = _build_tiny_gemma4_moe(max_len=128, kv_mode=kv_mode, seed=55)
    asst = _build_tiny_assistant(dec, seed=101, quant_head="q8_0" if kv_mode == "int4" else None)
    prompt = torch.randint(0, 512, (44,), device="cuda", dtype=torch.long)  # crosses window=32 during decode too
    n_new = 24

    # 1. Plain eager baseline
    dec.compile_step(True)
    asst.compile_step(True)
    snap = None
    first_id_p, _ = dec.prefill_chunked(prompt, chunk=32, logits_rows=1), None
    first_tok = int(dec.greedy(first_id_p[-1:]))
    plain_toks = [first_tok]
    cur = torch.tensor([first_tok], device="cuda", dtype=torch.long)
    ar = torch.arange(dec.max_len, device="cuda")
    for s in range(n_new - 1):
        pos = torch.tensor([prompt.shape[0] + s], device="cuda", dtype=torch.long)
        mask = torch.where(ar[None, :] <= pos[:, None], 0.0, float("-inf")).to(dec.dtype)[None, None]
        nxt = dec.greedy(dec.forward(cur, pos, mask))
        plain_toks.append(int(nxt.item()))
        cur = nxt

    # 2. CUDA-graphed Gemma4AssistantLadder (k=2) + AdaptiveSpecRunner
    sink_w = (8, 24) if kv_mode == "int8" else None
    ladder = Gemma4AssistantLadder(
        dec, asst, ks=(0, 2, 3),
        sink=sink_w[0] if sink_w else None,
        window=sink_w[1] if sink_w else None,
        max_new=n_new + 16,
    )
    first_id, hl = ladder.prefill_long(prompt, chunk=32)
    snap = dec.snapshot()

    def reset_l():
        dec.restore(snap)
        ladder.reset(prompt.shape[0], first_id, hl)

    ladder.capture(reset_l)
    reset_l()
    fixed_toks, _, _ = ladder.generate_fixed(2, n_new)
    assert fixed_toks.tolist() == plain_toks, f"{kv_mode} k=2 mismatch vs plain"

    runner = AdaptiveSpecRunner(ladder.spec_handles(), init_accept=0.5)
    runner.calibrate(reset_l, warmup=1, iters=3)
    reset_l()
    stats = runner.run(n_new)
    assert stats.total_tokens >= n_new
    assert ladder.buf["out"][:n_new].tolist() == plain_toks, f"{kv_mode} adaptive mismatch vs plain"

    # 3. CUDA-graphed Gemma4AssistantTreeSpec (T=7)
    tree = Gemma4AssistantTreeSpec(dec, asst, sink=sink_w[0] if sink_w else None, window=sink_w[1] if sink_w else None, max_new=n_new + 16)
    first_t, hl_t = tree.prefill_long(prompt, chunk=32)
    snap_t = dec.snapshot()

    def reset_t():
        dec.restore(snap_t)
        tree.reset(prompt.shape[0], first_t, hl_t)

    tree.capture(reset_t)
    reset_t()
    tree_toks, _, _ = tree.generate(n_new)
    assert tree_toks.tolist() == plain_toks, f"{kv_mode} tree7 mismatch vs plain"
