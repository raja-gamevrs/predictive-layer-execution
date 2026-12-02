"""Tests for Sink+Window sparse-KV attention (attend_window), shared-KV tree attention (attend_tree), and compact_slots."""

import pytest
import torch

from radan_engine.kv import KVStore


def _dense_causal_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, scale: float) -> torch.Tensor:
    """q (H, T, D), k/v (KV, L_end, D), mask (T, L_end) additive -> (H, T, D)."""
    H, T, D = q.shape
    KV = k.shape[0]
    g = H // KV
    kr = k.repeat_interleave(g, dim=0)
    vr = v.repeat_interleave(g, dim=0)
    scores = torch.matmul(q.float(), kr.transpose(-2, -1).float()) * scale + mask[None].float()
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vr.float()).to(q.dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["bf16", "int8", "int4"])
@pytest.mark.parametrize("T", [1, 5])
def test_attend_window_matches_sparse_reference(mode, T):
    torch.manual_seed(0)
    H, KV, D = 24, 4, 256
    L, fill_end = 4096, 3500
    sink, window = 64, 512
    kv = KVStore(1, KV, L, D, mode, device="cuda")

    k_all = torch.randn(fill_end, KV, D, device="cuda", dtype=torch.bfloat16)
    v_all = torch.randn(fill_end, KV, D, device="cuda", dtype=torch.bfloat16)
    kv.write(0, torch.arange(fill_end, device="cuda"), k_all, v_all)

    pos0_val = fill_end - T
    pos0 = torch.tensor([pos0_val], device="cuda", dtype=torch.long)
    q = torch.randn(H, T, D, device="cuda", dtype=torch.bfloat16)
    scale = D ** -0.5

    out = kv.attend_window(0, q, pos0, scale, sink=sink, window=window)

    # Compare against KVStore dense dequantized prefix restricted to [0..sink) U [fill_end-window..fill_end)
    kd, vd = kv.dense(0, fill_end)
    tail_start = max(sink, fill_end - window)
    mask = torch.full((T, fill_end), float("-inf"), device="cuda", dtype=torch.float32)
    allowed_cols = torch.cat([torch.arange(0, sink, device="cuda"), torch.arange(tail_start, fill_end, device="cuda")])
    for t in range(T):
        c = allowed_cols[allowed_cols <= pos0_val + t]
        mask[t, c] = 0.0
    ref = _dense_causal_ref(q, kd, vd, mask, scale)
    rel = (out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    tol = 0.015 if mode != "int4" else 0.08
    assert rel < tol, f"mode={mode} T={T} rel={rel.item():.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["bf16", "int8", "int4"])
def test_attend_tree_and_compact_slots_with_cuda_graph(mode):
    torch.manual_seed(1)
    H, KV, D = 24, 4, 256
    L, pos0_val, T = 1024, 300, 7
    # Static depth-3 binary-root tree: 0 -> (1->3->5, 2->4->6)
    parents = (-1, 0, 0, 1, 2, 3, 4)
    tree_mask = torch.zeros((T, T), device="cuda", dtype=torch.int32)
    for node in range(T):
        cur = node
        while cur >= 0:
            tree_mask[node, cur] = 1
            cur = parents[cur]

    kv = KVStore(1, KV, L, D, mode, device="cuda")
    k_pref = torch.randn(pos0_val, KV, D, device="cuda", dtype=torch.bfloat16)
    v_pref = torch.randn(pos0_val, KV, D, device="cuda", dtype=torch.bfloat16)
    kv.write(0, torch.arange(pos0_val, device="cuda"), k_pref, v_pref)

    k_tree = torch.randn(T, KV, D, device="cuda", dtype=torch.bfloat16)
    v_tree = torch.randn(T, KV, D, device="cuda", dtype=torch.bfloat16)
    pos_tree = torch.arange(pos0_val, pos0_val + T, device="cuda")
    kv.write(0, pos_tree, k_tree, v_tree)

    pos0 = torch.tensor([pos0_val], device="cuda", dtype=torch.long)
    q = torch.randn(H, T, D, device="cuda", dtype=torch.bfloat16)
    scale = D ** -0.5

    # Warmup + capture in CUDA graph
    _ = kv.attend_tree(0, q, pos0, tree_mask, scale)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = kv.attend_tree(0, q, pos0, tree_mask, scale)
    g.replay()
    torch.cuda.synchronize()

    kd, vd = kv.dense(0, pos0_val + T)
    kd, vd = kd.clone(), vd.clone()
    full_mask = torch.zeros((T, pos0_val + T), device="cuda", dtype=torch.float32)
    full_mask[:, pos0_val:] = torch.where(tree_mask.bool(), 0.0, float("-inf"))
    ref = _dense_causal_ref(q, kd, vd, full_mask, scale)
    rel = (out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    tol = 0.015 if mode != "int4" else 0.08
    assert rel < tol, f"tree mode={mode} rel={rel.item():.4f}"

    # Verify compact_slots compacts branch B [0, 2, 4, 6] into [pos0 .. pos0 + 3]
    win_offsets = torch.tensor([0, 2, 4, 6], device="cuda", dtype=torch.long)
    kv.compact_slots(0, pos0, win_offsets)
    kd2, vd2 = kv.dense(0, pos0_val + 4)
    for d_idx, node in enumerate([0, 2, 4, 6]):
        assert torch.allclose(kd2[:, pos0_val + d_idx], kd[:, pos0_val + node], atol=1e-4, rtol=1e-4)
        assert torch.allclose(vd2[:, pos0_val + d_idx], vd[:, pos0_val + node], atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qwen35_forward_tree_and_mtp_tree_spec_exactness():
    """Verify Qwen35Decoder.forward_tree + commit_tree + MTPTreeSpec match sequential T=1 forward (0 divergence)."""
    from radan_engine.decode import int4_pack_codes
    from radan_engine.kv import KVStore
    from radan_engine.mtp_spec import MTPLayer, MTPTreeSpec
    from radan_engine.qwen35_decode import Qwen35Decoder

    torch.manual_seed(42)
    dev, dtype = torch.device("cuda"), torch.bfloat16
    V, d, nh, nkv, hd = 256, 256, 4, 2, 128
    lk, lv, dk, dv, conv_k, I = 2, 4, 64, 64, 4, 256

    def fake_int4(out_f, in_f, gs=32):
        q = torch.randint(0, 16, (out_f, in_f), device=dev, dtype=torch.int32)
        s = (torch.rand((out_f, in_f // gs), device=dev, dtype=torch.float32) * 0.04 + 0.01)
        return int4_pack_codes(q, s, -8.0 * s, gs)

    dec = Qwen35Decoder.__new__(Qwen35Decoder)
    dec.attn_impl, dec.rope_impl, dec.step_attn = "fast", "ref", "cudnn"
    dec.cfg = None
    dec.d, dec.eps, dec.dev, dec.dtype, dec.max_len = d, 1e-6, dev, dtype, 256
    dec.nh, dec.nkv, dec.hd = nh, nkv, hd
    dec.lk, dec.lv, dec.dk, dec.dv, dec.conv_k = lk, lv, dk, dv, conv_k
    dec.embed = torch.randn(V, d, device=dev, dtype=dtype) * 0.1
    dec.embed_q2 = dec.embed_hdmd = dec.head_q2 = None
    dec.hdmd_signs = {}
    dec.final_norm = torch.zeros(d, device=dev, dtype=dtype)
    dec.lm_head = torch.randn(V, d, device=dev, dtype=dtype) * 0.1
    dec.types = ["delta", "attn"]
    dec.slot = [0, 0]
    dec.kv_mode = "int8"
    dec.layers = [
        {
            "type": "delta",
            "ln1": torch.zeros(d, device=dev, dtype=dtype),
            "ln2": torch.zeros(d, device=dev, dtype=dtype),
            "g": fake_int4(I, d),
            "u": fake_int4(I, d),
            "down": fake_int4(d, I),
            "qkv": fake_int4(2 * lk * dk + lv * dv, d),
            "z": fake_int4(lv * dv, d),
            "out": fake_int4(d, lv * dv),
            "b": torch.randn(lv, d, device=dev, dtype=dtype) * 0.05,
            "a": torch.randn(lv, d, device=dev, dtype=dtype) * 0.05,
            "conv": torch.randn(2 * lk * dk + lv * dv, conv_k, device=dev, dtype=dtype) * 0.1,
            "A_log": torch.full((lv,), -1.5, device=dev, dtype=torch.float32),
            "dt_bias": torch.zeros(lv, device=dev, dtype=torch.float32),
            "norm": torch.ones(dv, device=dev, dtype=dtype),
        },
        {
            "type": "attn",
            "ln1": torch.zeros(d, device=dev, dtype=dtype),
            "ln2": torch.zeros(d, device=dev, dtype=dtype),
            "g": fake_int4(I, d),
            "u": fake_int4(I, d),
            "down": fake_int4(d, I),
            "q": fake_int4(nh * 2 * hd, d),
            "k": fake_int4(nkv * hd, d),
            "v": fake_int4(nkv * hd, d),
            "o": fake_int4(d, nh * hd),
            "qn": torch.zeros(hd, device=dev, dtype=dtype),
            "kn": torch.zeros(hd, device=dev, dtype=dtype),
        },
    ]
    dec._finish_init(256, 64, 10000.0, {"delta": 1, "attn": 1})
    dec.compile_step(True)

    # Synthetic tiny MTPLayer with windowed int8 KVStore
    mtp = MTPLayer.__new__(MTPLayer)
    mtp.dec = dec
    mtp.head_w4 = None
    mtp.use_dec_head = False
    mtp.draft_window, mtp.draft_sink, mtp.kv_mode = 64, 16, "int8"
    mtp.w = {
        "pre_fc_norm_embedding.weight": torch.zeros(d, device=dev, dtype=dtype),
        "pre_fc_norm_hidden.weight": torch.zeros(d, device=dev, dtype=dtype),
        "fc.weight": torch.randn(d, 2 * d, device=dev, dtype=dtype) * 0.05,
        "layers.0.input_layernorm.weight": torch.zeros(d, device=dev, dtype=dtype),
        "layers.0.self_attn.q_proj.weight": torch.randn(nh * 2 * hd, d, device=dev, dtype=dtype) * 0.05,
        "layers.0.self_attn.k_proj.weight": torch.randn(nkv * hd, d, device=dev, dtype=dtype) * 0.05,
        "layers.0.self_attn.v_proj.weight": torch.randn(nkv * hd, d, device=dev, dtype=dtype) * 0.05,
        "layers.0.self_attn.q_norm.weight": torch.zeros(hd, device=dev, dtype=dtype),
        "layers.0.self_attn.k_norm.weight": torch.zeros(hd, device=dev, dtype=dtype),
        "layers.0.self_attn.o_proj.weight": torch.randn(d, nh * hd, device=dev, dtype=dtype) * 0.05,
        "layers.0.post_attention_layernorm.weight": torch.zeros(d, device=dev, dtype=dtype),
        "layers.0.mlp.gate_proj.weight": torch.randn(I, d, device=dev, dtype=dtype) * 0.05,
        "layers.0.mlp.up_proj.weight": torch.randn(I, d, device=dev, dtype=dtype) * 0.05,
        "layers.0.mlp.down_proj.weight": torch.randn(d, I, device=dev, dtype=dtype) * 0.05,
        "norm.weight": torch.zeros(d, device=dev, dtype=dtype),
    }
    mtp.k_cache = mtp.v_cache = None
    mtp.kv = KVStore(1, nkv, dec.max_len, hd, "int8", dev)

    prompt = torch.randint(0, V, (32,), device=dev, dtype=torch.long)
    with torch.inference_mode():
        tree = MTPTreeSpec(dec, mtp, max_new=32)
        f1, hl = tree.prefill_long(prompt, chunk=32)
        sm = dec.snapshot()

        # Generate 24 tokens using CUDA-graphed MTPTreeSpec
        reset_t = lambda: (dec.restore(sm), tree.reset(32, f1, hl))
        tree.capture(reset_t)
        reset_t()
        while int(tree.buf["n_out"]) < 24:
            tree.graph.replay()
        out_tree = tree.buf["out"][:24].tolist()

        # Verify against plain 1-token sequential decode from exact same prompt state
        dec.restore(sm)
        rep, rst, sbuf = dec.make_step(32, f1)
        dec.restore(sm)
        rst()
        out_seq = [f1]
        for _ in range(23):
            rep()
            out_seq.append(int(sbuf["tok"]))

    assert out_tree == out_seq, f"MTPTreeSpec diverged from sequential T=1: tree={out_tree} seq={out_seq}"
