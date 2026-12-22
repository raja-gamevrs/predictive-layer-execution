"""Unit tests for Qwen4-35B-A3B primitives: ModelOpt NVFP4 MoE, Hyper-Connections, PLE hash, DeltaNet sigmoid gate, and QSA sparse attention."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F
import pytest

from radan_engine.kv import KVStore
from radan_engine.moe import _dequant_nvfp4_mo_expert, moe_nvfp4_modelopt
from radan_engine.qwen4_decode import (
    QSAIndexerState,
    Qwen4MoeDecoder,
    Qwen4MTPHead,
    Qwen4MTPSpecRunner,
    _hc_combine,
    _hc_mix,
    _hc_mix_only,
    _qwen4_delta_step,
    _qwen4_delta_verify,
    _zc_norm,
    _zc_norm_grouped,
    ple_hash_indices,
    quantize_bf16_experts_to_nvfp4,
    qsa_attend_sparse,
    select_qsa_indices,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _make_random_nvfp4_experts(E: int, I: int, K: int, device="cuda"):
    rng = torch.Generator(device=device).manual_seed(42)
    w13_w = torch.randint(0, 256, (E, 2 * I, K // 2), generator=rng, device=device, dtype=torch.uint8)
    w13_s = torch.rand((E, 2 * I, K // 16), generator=rng, device=device, dtype=torch.float32).add(0.25).to(torch.float8_e4m3fn)
    w13_s2 = torch.rand((E, 2), generator=rng, device=device, dtype=torch.float32) * 0.05 + 0.01
    w2_w = torch.randint(0, 256, (E, K, I // 2), generator=rng, device=device, dtype=torch.uint8)
    w2_s = torch.rand((E, K, I // 16), generator=rng, device=device, dtype=torch.float32).add(0.25).to(torch.float8_e4m3fn)
    w2_s2 = torch.rand((E,), generator=rng, device=device, dtype=torch.float32) * 0.05 + 0.01
    return w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2


@pytest.mark.parametrize("M", [1, 5, 64])
def test_moe_nvfp4_modelopt_matches_dequant_ref(M):
    E, I, K, topk = 16, 128, 256, 4
    w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2 = _make_random_nvfp4_experts(E, I, K)
    x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.5
    topk_ids = torch.stack([torch.randperm(E, device="cuda")[:topk] for _ in range(M)])
    topk_w = F.softmax(torch.randn((M, topk), device="cuda", dtype=torch.float32), dim=-1).to(torch.bfloat16)

    got = moe_nvfp4_modelopt(x, topk_ids, topk_w, w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2)

    ref = torch.zeros_like(x)
    for m in range(M):
        acc = torch.zeros((K,), device="cuda", dtype=torch.float32)
        for s in range(topk):
            e = int(topk_ids[m, s])
            wg = _dequant_nvfp4_mo_expert(w13_w[e, 0::2], w13_s[e, 0::2], w13_s2[e, 0])
            wu = _dequant_nvfp4_mo_expert(w13_w[e, 1::2], w13_s[e, 1::2], w13_s2[e, 1])
            wd = _dequant_nvfp4_mo_expert(w2_w[e], w2_s[e], w2_s2[e])
            g = x[m].float() @ wg.float().T
            u = x[m].float() @ wu.float().T
            act = F.silu(g) * u
            acc += (act @ wd.float().T) * topk_w[m, s].float()
        ref[m] = acc.to(torch.bfloat16)

    max_diff = (got.float() - ref.float()).abs().max().item()
    assert max_diff < 0.08, f"M={M} max_diff={max_diff}"


def test_moe_nvfp4_modelopt_m1_vs_m5_consistency():
    E, I, K, topk = 16, 128, 256, 4
    w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2 = _make_random_nvfp4_experts(E, I, K)
    x = torch.randn((5, K), device="cuda", dtype=torch.bfloat16) * 0.3
    topk_ids = torch.stack([torch.randperm(E, device="cuda")[:topk] for _ in range(5)])
    topk_w = F.softmax(torch.randn((5, topk), device="cuda"), dim=-1).to(torch.bfloat16)

    out_batch = moe_nvfp4_modelopt(x, topk_ids, topk_w, w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2)
    out_single = torch.cat([
        moe_nvfp4_modelopt(x[i:i + 1], topk_ids[i:i + 1], topk_w[i:i + 1], w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2)
        for i in range(5)
    ], dim=0)
    cos = F.cosine_similarity(out_batch.float().flatten(), out_single.float().flatten(), dim=0).item()
    assert cos > 0.9999, f"cos={cos}"


def test_quantize_bf16_experts_roundtrip():
    torch.manual_seed(0)
    E, I, K, topk = 8, 128, 256, 4
    gu = torch.randn((E, 2 * I, K), device="cuda", dtype=torch.bfloat16) * 0.2
    dn = torch.randn((E, K, I), device="cuda", dtype=torch.bfloat16) * 0.2
    w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2 = quantize_bf16_experts_to_nvfp4(gu, dn)
    x = torch.randn((3, K), device="cuda", dtype=torch.bfloat16) * 0.3
    ids = torch.stack([torch.randperm(E, device="cuda")[:topk] for _ in range(3)])
    w = F.softmax(torch.randn((3, topk), device="cuda"), dim=-1).to(torch.bfloat16)
    got = moe_nvfp4_modelopt(x, ids, w, w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2)

    ref = torch.zeros_like(x)
    for m in range(3):
        for s in range(topk):
            e = int(ids[m, s])
            g = x[m].float() @ gu[e, :I].float().T
            u = x[m].float() @ gu[e, I:].float().T
            out_e = (F.silu(g) * u) @ dn[e].float().T
            ref[m] += (out_e * w[m, s].float()).to(torch.bfloat16)
    cos = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.98, f"NVFP4 quant roundtrip cos={cos}"


def test_hyper_connection_matches_eager_ref():
    T, hc, d, lr, eps = 4, 4, 256, 64, 1e-6
    hyper = torch.randn((T, hc * d), device="cuda", dtype=torch.bfloat16)
    hc_norm = torch.randn((hc * d,), device="cuda", dtype=torch.bfloat16) * 0.1
    w_down = torch.randn((lr, hc * d), device="cuda", dtype=torch.bfloat16) * 0.05
    w_up = torch.randn((hc * d, lr), device="cuda", dtype=torch.bfloat16) * 0.05
    w_inj = torch.randn((hc, hc * d), device="cuda", dtype=torch.bfloat16) * 0.05
    block_out = torch.randn((T, d), device="cuda", dtype=torch.bfloat16)

    mixed, inj = _hc_mix(hyper, hc_norm, torch.cat([w_down, w_inj], dim=0), w_up, hc, d, lr, eps)
    res = _hc_combine(hyper, block_out, inj, hc, d)
    final = _hc_mix_only(res, hc_norm, w_down, w_up, hc, d, eps)

    # Eager HF reference
    h_n = _zc_norm_grouped(hyper, hc_norm, hc, d, eps)
    mw = F.silu(F.linear(h_n, w_down) / hc)
    mw = torch.sigmoid(F.linear(mw, w_up)).view(T, hc, d)
    ref_mixed = (mw * h_n.view(T, hc, d)).mean(dim=-2)
    ref_inj = 2.0 * torch.sigmoid(F.linear(h_n, w_inj) / hc)
    ref_res = hyper + (block_out.unsqueeze(-2) * ref_inj.unsqueeze(-1)).flatten(-2)
    h_n2 = _zc_norm_grouped(ref_res, hc_norm, hc, d, eps)
    mw2 = torch.sigmoid(F.linear(F.silu(F.linear(h_n2, w_down) / hc), w_up)).view(T, hc, d)
    ref_final = (mw2 * h_n2.view(T, hc, d)).mean(dim=-2)

    assert (mixed.float() - ref_mixed.float()).abs().max().item() < 2e-2
    assert (final.float() - ref_final.float()).abs().max().item() < 2e-2


def test_ple_hash_eos_boundary():
    mult = torch.tensor([101, 203, 307], dtype=torch.long)
    vsz = torch.tensor([997, 991, 983, 977], dtype=torch.long)
    offs = torch.tensor([0, 997, 1988, 2971], dtype=torch.long)
    eos = 99
    prev = torch.tensor([eos, eos], dtype=torch.long)
    seq = torch.tensor([10, 20, eos, 30, 40], dtype=torch.long)

    # One shot vs step-by-step streaming must produce identical hash IDs!
    all_ids, ctx_all = ple_hash_indices(prev, seq, mult, vsz, offs, 3, 2, eos)
    step_ids = []
    ctx = prev.clone()
    for t in range(seq.shape[0]):
        ids_t, ctx = ple_hash_indices(ctx, seq[t:t + 1], mult, vsz, offs, 3, 2, eos)
        step_ids.append(ids_t)
    assert torch.equal(all_ids, torch.cat(step_ids, dim=0))
    assert torch.equal(ctx_all, ctx)
    # Token right after EOS (30 at idx 3) sees [eos, eos, 30] identically to idx 0 ([eos, eos, 10]) if token equal:
    ids_reset1, _ = ple_hash_indices(torch.tensor([eos, eos]), torch.tensor([30]), mult, vsz, offs, 3, 2, eos)
    assert torch.equal(all_ids[3:4], ids_reset1)


def test_qwen4_deltanet_sigmoid_step_vs_verify():
    lk, dk, lv, dv, conv_k, eps = 4, 32, 8, 32, 4, 1e-6
    cdim = 2 * lk * dk + lv * dv
    T = 5
    conv_s0 = torch.randn((1, cdim, conv_k - 1), device="cuda", dtype=torch.bfloat16) * 0.2
    S0 = torch.randn((1, lv, dk, dv), device="cuda", dtype=torch.float32) * 0.1
    mixed = torch.randn((T, cdim), device="cuda", dtype=torch.bfloat16) * 0.2
    conv_w = torch.randn((cdim, conv_k), device="cuda", dtype=torch.bfloat16) * 0.2
    b = torch.randn((T, lv), device="cuda", dtype=torch.bfloat16) * 0.2
    a = torch.randn((T, lv), device="cuda", dtype=torch.bfloat16) * 0.2
    A_log = torch.randn((lv,), device="cuda", dtype=torch.float32) * 0.2
    dt_bias = torch.randn((lv,), device="cuda", dtype=torch.float32) * 0.2
    z = torch.randn((T, lv, dv), device="cuda", dtype=torch.bfloat16) * 0.2
    norm_w = torch.ones((dv,), device="cuda", dtype=torch.bfloat16) + torch.randn((dv,), device="cuda", dtype=torch.bfloat16) * 0.1

    full, hist, out_v = _qwen4_delta_verify(conv_s0, mixed, conv_w, S0[0], b, a, A_log, dt_bias, z, norm_w, eps, lk, dk, lv, dv)
    cs, S = conv_s0.clone(), S0[0].clone()
    outs = []
    for t in range(T):
        cs, S, o_t = _qwen4_delta_step(cs, mixed[t:t + 1], conv_w, S, b[t:t + 1], a[t:t + 1], A_log, dt_bias, z[t:t + 1], norm_w, eps, lk, dk, lv, dv)
        outs.append(o_t)
    out_s = torch.cat(outs, dim=0)
    assert (out_v.float() - out_s.float()).abs().max().item() < 1e-3
    assert (hist[-1] - S).abs().max().item() < 1e-5


@pytest.mark.parametrize("kv_mode", ["bf16", "int8", "int4"])
def test_qsa_sparse_attend_matches_dense(kv_mode):
    H, nkv, D, L = 16, 2, 256, 3000
    g = H // nkv
    kv = KVStore(1, nkv, L, D, kv_mode, "cuda")
    k_all = torch.randn((2600, nkv, D), device="cuda", dtype=torch.bfloat16) * 0.3
    v_all = torch.randn((2600, nkv, D), device="cuda", dtype=torch.bfloat16) * 0.3
    kv.write(0, torch.arange(2600, device="cuda"), k_all, v_all)

    T = 5
    S_sel = 512 * 4 + 3
    q = torch.randn((H, T, D), device="cuda", dtype=torch.bfloat16) * 0.3
    sel = torch.full((T, S_sel), -1, device="cuda", dtype=torch.int32)
    for t in range(T):
        perm = torch.randperm(2550, device="cuda", dtype=torch.int32)[:2048]
        sel[t, :2048] = perm
        sel[t, 2048:2050] = torch.tensor([2550, 2551], device="cuda", dtype=torch.int32)

    scale = D ** -0.5
    got = qsa_attend_sparse(kv, 0, q, sel, scale)

    kd, vd = kv.dense(0, 2600)
    mask = torch.full((T, 2600), float("-inf"), device="cuda", dtype=torch.bfloat16)
    for t in range(T):
        valid = sel[t][sel[t] >= 0].long()
        mask[t, valid] = 0.0
    ref = F.scaled_dot_product_attention(q[None], kd[None], vd[None], attn_mask=mask[None, None], enable_gqa=True, scale=scale)[0]
    tol = 0.02 if kv_mode == "bf16" else 0.05
    max_diff = (got.float() - ref.float()).abs().max().item()
    assert max_diff < tol, f"kv_mode={kv_mode} max_diff={max_diff}"

    # Verify M=1 matches M=5 identically
    got_m1 = qsa_attend_sparse(kv, 0, q[:, :1, :], sel[:1], scale)
    assert (got[:, :1, :].float() - got_m1.float()).abs().max().item() < 1e-4


def test_qsa_indexer_group_compression():
    st = QSAIndexerState(1, 64, 128, 32, 4, "cuda", torch.bfloat16)
    kn = torch.randn((128,), device="cuda", dtype=torch.bfloat16) * 0.1
    cos = torch.ones((10, 32), device="cuda", dtype=torch.bfloat16)
    sin = torch.zeros((10, 32), device="cuda", dtype=torch.bfloat16)
    keys = torch.randn((10, 128), device="cuda", dtype=torch.bfloat16)

    # Update all 10 vs 3 + 5 + 2 must yield identical k_comp[0, :2]
    st.update(0, keys, cos, sin, kn, 1e-6, 0, commit_state=True)
    ref_comp = st.k_comp[0, :2].clone()

    st.zero_()
    st.update(0, keys[:3], cos[:3], sin[:3], kn, 1e-6, 0, commit_state=True)
    st.update(0, keys[3:8], cos[3:8], sin[3:8], kn, 1e-6, 3, commit_state=True)
    st.update(0, keys[8:10], cos[8:10], sin[8:10], kn, 1e-6, 8, commit_state=True)
    assert (st.k_comp[0, :2].float() - ref_comp.float()).abs().max().item() < 1e-4


def test_select_qsa_indices_vectorized():
    dev = "cuda"
    budget, cr = 32, 4  # 8 groups
    max_len = 96
    max_cg = max_len // cr
    k_comp = torch.randn((max_cg, 128), device=dev, dtype=torch.bfloat16)
    pos_idx = torch.tensor([29, 45, 73, 74], device=dev, dtype=torch.long)  # crosses budget=32 cleanly!
    T = pos_idx.shape[0]
    q_idx = torch.randn((T, 4, 128), device=dev, dtype=torch.bfloat16)

    sel = select_qsa_indices(q_idx, k_comp, pos_idx, budget, cr)
    assert sel.shape == (T, budget + cr - 1)
    # Row 0 (pos=29 -> pt=30 <= budget): cg=7 <= 8, tail=[28, 29] -> exact 30 valid unique tokens [0..29]
    row0_valid = sorted(sel[0][sel[0] >= 0].tolist())
    assert row0_valid == list(range(30)), row0_valid
    # Row 2 (pos=73 -> pt=74 > budget): cg=18 > 8 -> exact 8*4=32 + 2 tail ([72, 73]) = 34 tokens, all <= 73
    row2_valid = sel[2][sel[2] >= 0].tolist()
    assert len(row2_valid) == 34 and max(row2_valid) == 73 and sorted(row2_valid[-2:]) == [72, 73]


def _make_tiny_qwen4_decoder(max_len: int = 128, idx_budget: int = 16) -> Qwen4MoeDecoder:
    """Synthetic 4-layer (3 DeltaNet + 1 QSA) Qwen4MoeDecoder for end-to-end CUDA-graph parity tests."""
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    dec = Qwen4MoeDecoder.__new__(Qwen4MoeDecoder)
    dec.dev, dec.dtype, dec.max_len, dec.kv_mode = dev, dtype, max_len, "bf16"
    dec.d, dec.hc, dec.hc_lr, dec.hc_dim, dec.eps = 128, 4, 32, 512, 1e-6
    dec.nh, dec.nkv, dec.hd = 4, 2, 64
    dec.lk, dec.lv, dec.dk, dec.dv, dec.conv_k = 2, 4, 32, 32, 4
    dec.moe_e, dec.moe_topk, dec.moe_i, dec.norm_topk_prob = 8, 2, 64, True
    dec.idx_nh, dec.idx_nkv, dec.idx_hd, dec.idx_budget, dec.idx_cr = 2, 1, 64, idx_budget, 4
    dec.ple_eos_id, dec.ple_layers = 99, {1}
    dec.ngram_size, dec.heads_per_ngram, dec.ple_conv_k = 3, 2, 4
    dec.ple_conv_state_len = (dec.ple_conv_k - 1) * dec.ngram_size
    dec.types = ["delta", "delta", "delta", "attn"]
    dec.n_delta, dec.n_attn = 3, 1
    dec.slot = [0, 1, 2, 0]
    dec.rot, dec.theta = 16, 10000.0
    dec.verify_rows, dec.extending, dec.fuse = 0, False, True
    dec.last_hc_hidden = None
    dec.eos_ids, dec._eos_idx = (), None

    V = 128
    dec.embed_cpu = torch.randn((V, dec.d), dtype=dtype) * 0.1
    dec.lm_head = torch.randn((V, dec.d), device=dev, dtype=dtype) * 0.1
    dec.hc_mixer = {
        "norm": torch.zeros((dec.hc_dim,), device=dev, dtype=dtype),
        "down": torch.randn((dec.hc_lr, dec.hc_dim), device=dev, dtype=dtype) * 0.05,
        "up": torch.randn((dec.hc_dim, dec.hc_lr), device=dev, dtype=dtype) * 0.05,
    }
    dec.ple_layer_multipliers = torch.tensor([101, 203, 307], dtype=torch.long)
    dec.ple_head_vocab_sizes = torch.tensor([61, 59, 53, 47], dtype=torch.long)
    dec.ple_head_offsets = torch.tensor([0, 61, 120, 173], dtype=torch.long)
    dec.ple_weight_scale = 0.05
    dec.ple_table_cpu = torch.randn((256, 32), dtype=torch.float32).to(torch.float8_e4m3fn)

    def mk_hc():
        return {
            "norm": torch.zeros((dec.hc_dim,), device=dev, dtype=dtype),
            "down_inj": torch.randn((dec.hc_lr + dec.hc, dec.hc_dim), device=dev, dtype=dtype) * 0.05,
            "up": torch.randn((dec.hc_dim, dec.hc_lr), device=dev, dtype=dtype) * 0.05,
        }

    dec.layers = []
    cdim = 2 * dec.lk * dec.dk + dec.lv * dec.dv
    vdim = dec.lv * dec.dv
    for i, t in enumerate(dec.types):
        L = {
            "type": t,
            "attn_hc": mk_hc(),
            "mlp_hc": mk_hc(),
            "router": torch.randn((dec.moe_e, dec.d), device=dev, dtype=dtype) * 0.1,
            "sh_gu_g": torch.randn((2 * dec.moe_i + 1, dec.d), device=dev, dtype=dtype) * 0.05,
            "sh_down": torch.randn((dec.d, dec.moe_i), device=dev, dtype=dtype) * 0.05,
            "experts": _make_random_nvfp4_experts(dec.moe_e, dec.moe_i, dec.d),
        }
        if i in dec.ple_layers:
            L["ple"] = {
                "key_proj": torch.randn((dec.hc_dim, dec.d), device=dev, dtype=dtype) * 0.05,
                "value_proj": torch.randn((dec.d, dec.d), device=dev, dtype=dtype) * 0.05,
                "norm_key": torch.zeros((dec.hc_dim,), device=dev, dtype=dtype),
                "norm_query": torch.zeros((dec.hc_dim,), device=dev, dtype=dtype),
                "norm_conv": torch.zeros((dec.hc_dim,), device=dev, dtype=dtype),
                "conv1d": torch.randn((dec.hc_dim, dec.ple_conv_k), device=dev, dtype=dtype) * 0.05,
            }
        if t == "delta":
            L.update({
                "qkvzb_a": torch.randn((cdim + vdim + 2 * dec.lv, dec.d), device=dev, dtype=dtype) * 0.05,
                "out": torch.randn((dec.d, vdim), device=dev, dtype=dtype) * 0.05,
                "conv": torch.randn((cdim, dec.conv_k), device=dev, dtype=dtype) * 0.05,
                "A_log": torch.randn((dec.lv,), device=dev, dtype=dtype) * 0.1,
                "dt_bias": torch.randn((dec.lv,), device=dev, dtype=dtype) * 0.1,
                "norm": torch.ones((dec.dv,), device=dev, dtype=dtype),
            })
        else:
            L.update({
                "qkvi": torch.randn((2 * dec.nh * dec.hd + 2 * dec.nkv * dec.hd + (dec.idx_nh + dec.idx_nkv) * dec.idx_hd, dec.d), device=dev, dtype=dtype) * 0.05,
                "o": torch.randn((dec.d, dec.nh * dec.hd), device=dev, dtype=dtype) * 0.05,
                "qn": torch.zeros((dec.hd,), device=dev, dtype=dtype),
                "kn": torch.zeros((dec.hd,), device=dev, dtype=dtype),
                "idx_qn": torch.zeros((dec.idx_hd,), device=dev, dtype=dtype),
                "idx_kn": torch.zeros((dec.idx_hd,), device=dev, dtype=dtype),
            })
        dec.layers.append(L)

    dec.set_max_len(max_len)
    dec.conv_state = torch.zeros(dec.n_delta, 1, cdim, dec.conv_k - 1, device=dev, dtype=dtype)
    dec.rec_state = torch.zeros(dec.n_delta, 1, dec.lv, dec.dk, dec.dv, device=dev, dtype=torch.float32)
    dec.ple_conv_state = torch.zeros(1, dec.hc_dim, dec.ple_conv_state_len, device=dev, dtype=dtype)
    dec.ple_token_hist = torch.full((dec.ngram_size - 1,), dec.ple_eos_id, dtype=torch.long)
    return dec


def test_cuda_graph_make_step_matches_eager():
    torch.manual_seed(7)
    dec = _make_tiny_qwen4_decoder(max_len=64, idx_budget=16)
    prompt = torch.randint(0, 90, (10,), device="cuda", dtype=torch.long)

    # Eager tokens across the dense -> sparse QSA transition (pos 10..24)
    first_e = int(dec.greedy(dec.prefill_chunked(prompt, chunk=16, logits_rows=1)[-1:]))
    step_e, rst_e, buf_e = dec.make_step(10, first_e, cuda_graph=False)
    toks_eager = [first_e]
    for _ in range(14):
        step_e()
        toks_eager.append(int(buf_e["tok"].item()))

    # Graphed tokens over identical prompt
    first_g = int(dec.greedy(dec.prefill_chunked(prompt, chunk=16, logits_rows=1)[-1:]))
    assert first_g == first_e
    step_g, rst_g, buf_g = dec.make_step(10, first_g, cuda_graph=True)
    toks_graph = [first_g]
    for _ in range(14):
        step_g()
        toks_graph.append(int(buf_g["tok"].item()))

    assert toks_graph == toks_eager, f"Graph mismatch:\n  graph={toks_graph}\n  eager={toks_eager}"


def test_mtp_spec_runner_zero_mismatches():
    torch.manual_seed(11)
    dec = _make_tiny_qwen4_decoder(max_len=64, idx_budget=16)
    dev, dtype = dec.dev, dec.dtype
    raw_mtp = {
        "pre_fc_norm_embedding.weight": torch.zeros((dec.d,), device=dev, dtype=dtype),
        "pre_fc_norm_hidden.weight": torch.zeros((dec.hc_dim,), device=dev, dtype=dtype),
        "fc_embedding.weight": torch.randn((dec.d, dec.d), device=dev, dtype=dtype) * 0.05,
        "fc_hidden.weight": torch.randn((dec.d, dec.d), device=dev, dtype=dtype) * 0.05,
        "hyper_connection_mixer.hc_norm.weight": torch.zeros((dec.hc_dim,), device=dev, dtype=dtype),
        "hyper_connection_mixer.input_mix_weight_down.weight": torch.randn((dec.hc_lr, dec.hc_dim), device=dev, dtype=dtype) * 0.05,
        "hyper_connection_mixer.input_mix_weight_up.weight": torch.randn((dec.hc_dim, dec.hc_lr), device=dev, dtype=dtype) * 0.05,
        "layers.0.attn_hyper_connection.hc_norm.weight": torch.zeros((dec.hc_dim,), device=dev, dtype=dtype),
        "layers.0.attn_hyper_connection.input_mix_weight_down.weight": torch.randn((dec.hc_lr, dec.hc_dim), device=dev, dtype=dtype) * 0.05,
        "layers.0.attn_hyper_connection.block_inject_weight.weight": torch.randn((dec.hc, dec.hc_dim), device=dev, dtype=dtype) * 0.05,
        "layers.0.attn_hyper_connection.input_mix_weight_up.weight": torch.randn((dec.hc_dim, dec.hc_lr), device=dev, dtype=dtype) * 0.05,
        "layers.0.mlp_hyper_connection.hc_norm.weight": torch.zeros((dec.hc_dim,), device=dev, dtype=dtype),
        "layers.0.mlp_hyper_connection.input_mix_weight_down.weight": torch.randn((dec.hc_lr, dec.hc_dim), device=dev, dtype=dtype) * 0.05,
        "layers.0.mlp_hyper_connection.block_inject_weight.weight": torch.randn((dec.hc, dec.hc_dim), device=dev, dtype=dtype) * 0.05,
        "layers.0.mlp_hyper_connection.input_mix_weight_up.weight": torch.randn((dec.hc_dim, dec.hc_lr), device=dev, dtype=dtype) * 0.05,
        "layers.0.self_attn.q_proj.weight": torch.randn((2 * dec.nh * dec.hd, dec.d), device=dev, dtype=dtype) * 0.05,
        "layers.0.self_attn.k_proj.weight": torch.randn((dec.nkv * dec.hd, dec.d), device=dev, dtype=dtype) * 0.05,
        "layers.0.self_attn.v_proj.weight": torch.randn((dec.nkv * dec.hd, dec.d), device=dev, dtype=dtype) * 0.05,
        "layers.0.self_attn.indexer.index_qk_proj.weight": torch.randn(((dec.idx_nh + dec.idx_nkv) * dec.idx_hd, dec.d), device=dev, dtype=dtype) * 0.05,
        "layers.0.self_attn.o_proj.weight": torch.randn((dec.d, dec.nh * dec.hd), device=dev, dtype=dtype) * 0.05,
        "layers.0.self_attn.q_norm.weight": torch.zeros((dec.hd,), device=dev, dtype=dtype),
        "layers.0.self_attn.k_norm.weight": torch.zeros((dec.hd,), device=dev, dtype=dtype),
        "layers.0.self_attn.indexer.q_layernorm.weight": torch.zeros((dec.idx_hd,), device=dev, dtype=dtype),
        "layers.0.self_attn.indexer.k_layernorm.weight": torch.zeros((dec.idx_hd,), device=dev, dtype=dtype),
        "layers.0.mlp.gate.weight": torch.randn((dec.moe_e, dec.d), device=dev, dtype=dtype) * 0.1,
        "layers.0.mlp.shared_expert.gate_proj.weight": torch.randn((dec.moe_i, dec.d), device=dev, dtype=dtype) * 0.05,
        "layers.0.mlp.shared_expert.up_proj.weight": torch.randn((dec.moe_i, dec.d), device=dev, dtype=dtype) * 0.05,
        "layers.0.mlp.shared_expert_gate.weight": torch.randn((1, dec.d), device=dev, dtype=dtype) * 0.05,
        "layers.0.mlp.shared_expert.down_proj.weight": torch.randn((dec.d, dec.moe_i), device=dev, dtype=dtype) * 0.05,
        "layers.0.mlp.experts.gate_up_proj": torch.randn((dec.moe_e, 2 * dec.moe_i, dec.d), device=dev, dtype=dtype) * 0.05,
        "layers.0.mlp.experts.down_proj": torch.randn((dec.moe_e, dec.d, dec.moe_i), device=dev, dtype=dtype) * 0.05,
    }
    mtp = Qwen4MTPHead(dec, raw_mtp)
    runner = Qwen4MTPSpecRunner(dec, mtp, k_max=3)

    prompt = torch.randint(0, 90, (12,), device=dev, dtype=torch.long)
    first = int(dec.greedy(dec.prefill_chunked(prompt, chunk=16, logits_rows=1)[-1:]))
    step, rst, buf = dec.make_step(12, first, cuda_graph=True)
    plain_toks = [first]
    for _ in range(15):
        step()
        plain_toks.append(int(buf["tok"].item()))

    res = runner.generate(prompt, max_new_tokens=16, k=3, adaptive=False, chunk=16)
    assert res["tokens"] == plain_toks, f"MTP spec mismatch:\n  spec={res['tokens']}\n  plain={plain_toks}"

    # Verify warmup_graphs + cached _get_step_graph() + adaptive fallback produce zero mismatches
    runner.warmup_graphs(p0=12, k=3)
    res_adapt = runner.generate(prompt, max_new_tokens=16, k=3, adaptive=True, chunk=16)
    assert res_adapt["tokens"] == plain_toks, f"Adaptive+warmed mismatch:\n  adapt={res_adapt['tokens']}\n  plain={plain_toks}"
    res_step = runner.generate(prompt, max_new_tokens=16, k=0, adaptive=False, chunk=16)
    assert res_step["tokens"] == plain_toks, f"Step-graph mismatch:\n  step={res_step['tokens']}\n  plain={plain_toks}"


def test_prefix_cache_and_prompt_lookup_zero_mismatch():
    torch.manual_seed(19)
    dec = _make_tiny_qwen4_decoder(max_len=96, idx_budget=16)
    dev, dtype = dec.dev, dec.dtype
    raw_mtp = {
        "pre_fc_norm_embedding.weight": torch.zeros((dec.d,), device=dev, dtype=dtype),
        "pre_fc_norm_hidden.weight": torch.zeros((dec.hc_dim,), device=dev, dtype=dtype),
        "fc_embedding.weight": torch.randn((dec.d, dec.d), device=dev, dtype=dtype) * 0.05,
        "fc_hidden.weight": torch.randn((dec.d, dec.d), device=dev, dtype=dtype) * 0.05,
        "hyper_connection_mixer.hc_norm.weight": torch.zeros((dec.hc_dim,), device=dev, dtype=dtype),
        "hyper_connection_mixer.input_mix_weight_down.weight": torch.randn((dec.hc_lr, dec.hc_dim), device=dev, dtype=dtype) * 0.05,
        "hyper_connection_mixer.input_mix_weight_up.weight": torch.randn((dec.hc_dim, dec.hc_lr), device=dev, dtype=dtype) * 0.05,
        "layers.0.attn_hyper_connection.hc_norm.weight": torch.zeros((dec.hc_dim,), device=dev, dtype=dtype),
        "layers.0.attn_hyper_connection.input_mix_weight_down.weight": torch.randn((dec.hc_lr, dec.hc_dim), device=dev, dtype=dtype) * 0.05,
        "layers.0.attn_hyper_connection.block_inject_weight.weight": torch.randn((dec.hc, dec.hc_dim), device=dev, dtype=dtype) * 0.05,
        "layers.0.attn_hyper_connection.input_mix_weight_up.weight": torch.randn((dec.hc_dim, dec.hc_lr), device=dev, dtype=dtype) * 0.05,
        "layers.0.mlp_hyper_connection.hc_norm.weight": torch.zeros((dec.hc_dim,), device=dev, dtype=dtype),
        "layers.0.mlp_hyper_connection.input_mix_weight_down.weight": torch.randn((dec.hc_lr, dec.hc_dim), device=dev, dtype=dtype) * 0.05,
        "layers.0.mlp_hyper_connection.block_inject_weight.weight": torch.randn((dec.hc, dec.hc_dim), device=dev, dtype=dtype) * 0.05,
        "layers.0.mlp_hyper_connection.input_mix_weight_up.weight": torch.randn((dec.hc_dim, dec.hc_lr), device=dev, dtype=dtype) * 0.05,
        "layers.0.self_attn.q_proj.weight": torch.randn((2 * dec.nh * dec.hd, dec.d), device=dev, dtype=dtype) * 0.05,
        "layers.0.self_attn.k_proj.weight": torch.randn((dec.nkv * dec.hd, dec.d), device=dev, dtype=dtype) * 0.05,
        "layers.0.self_attn.v_proj.weight": torch.randn((dec.nkv * dec.hd, dec.d), device=dev, dtype=dtype) * 0.05,
        "layers.0.self_attn.indexer.index_qk_proj.weight": torch.randn(((dec.idx_nh + dec.idx_nkv) * dec.idx_hd, dec.d), device=dev, dtype=dtype) * 0.05,
        "layers.0.self_attn.o_proj.weight": torch.randn((dec.d, dec.nh * dec.hd), device=dev, dtype=dtype) * 0.05,
        "layers.0.self_attn.q_norm.weight": torch.zeros((dec.hd,), device=dev, dtype=dtype),
        "layers.0.self_attn.k_norm.weight": torch.zeros((dec.hd,), device=dev, dtype=dtype),
        "layers.0.self_attn.indexer.q_layernorm.weight": torch.zeros((dec.idx_hd,), device=dev, dtype=dtype),
        "layers.0.self_attn.indexer.k_layernorm.weight": torch.zeros((dec.idx_hd,), device=dev, dtype=dtype),
        "layers.0.mlp.gate.weight": torch.randn((dec.moe_e, dec.d), device=dev, dtype=dtype) * 0.1,
        "layers.0.mlp.shared_expert.gate_proj.weight": torch.randn((dec.moe_i, dec.d), device=dev, dtype=dtype) * 0.05,
        "layers.0.mlp.shared_expert.up_proj.weight": torch.randn((dec.moe_i, dec.d), device=dev, dtype=dtype) * 0.05,
        "layers.0.mlp.shared_expert_gate.weight": torch.randn((1, dec.d), device=dev, dtype=dtype) * 0.05,
        "layers.0.mlp.shared_expert.down_proj.weight": torch.randn((dec.d, dec.moe_i), device=dev, dtype=dtype) * 0.05,
        "layers.0.mlp.experts.gate_up_proj": torch.randn((dec.moe_e, 2 * dec.moe_i, dec.d), device=dev, dtype=dtype) * 0.05,
        "layers.0.mlp.experts.down_proj": torch.randn((dec.moe_e, dec.d, dec.moe_i), device=dev, dtype=dtype) * 0.05,
    }
    mtp = Qwen4MTPHead(dec, raw_mtp)
    runner = Qwen4MTPSpecRunner(dec, mtp, k_max=3)

    # Non-multiple of idx_cr (13) transitioning into sparse QSA (>16)
    p_base = torch.randint(0, 90, (13,), device=dev, dtype=torch.long)
    p_ext = torch.cat([p_base, torch.randint(0, 90, (9,), device=dev, dtype=torch.long)])  # len=22

    ref_base = runner.generate(p_base, max_new_tokens=16, k=3, adaptive=True, chunk=8, prefix_cache=False, prompt_lookup=False)
    # Cold unsplit baseline logits for numerical cosine similarity check
    runner.prefill_long(p_ext, chunk=512)
    cold_logits = runner._last_prefill_logits.clone()
    cold_rec = dec.rec_state.clone()
    # Clean same-split reference (0..13 then 13..22) for exact bit-identical restore/overwrite verification
    _, hc_mid = runner.prefill_long(p_base, chunk=8)
    f_split, hc_split = runner.prefill_long(p_ext, chunk=8, start=13, prev_last_hc=hc_mid)
    ref_ext_split = runner.generate_from_prefill(f_split, hc_split, int(p_ext.shape[0]), max_new_tokens=16, k=3, adaptive=True)

    # 1. Populate cache on p_base -> 0 prefix hit, exact output
    r1 = runner.generate(p_base, max_new_tokens=16, k=3, adaptive=True, chunk=8, prefix_cache=True, prompt_lookup=True)
    assert r1["prefix_hit_tokens"] == 0
    assert r1["tokens"] == ref_base["tokens"]

    # 2. Exact repeat -> full 13-token prefix cache hit
    r2 = runner.generate(p_base, max_new_tokens=16, k=3, adaptive=True, chunk=8, prefix_cache=True, prompt_lookup=True)
    assert r2["prefix_hit_tokens"] == 13
    assert r2["tokens"] == ref_base["tokens"]

    # 3. Continuation extending past p_base (after r1/r2 overwrote >=13) -> matches same-split bit-identically + >0.999 cos vs unsplit
    r3 = runner.generate(p_ext, max_new_tokens=16, k=3, adaptive=True, chunk=8, prefix_cache=True, prompt_lookup=True)
    assert r3["prefix_hit_tokens"] == 13
    assert r3["tokens"] == ref_ext_split["tokens"]
    assert F.cosine_similarity(runner._last_prefill_logits.float(), cold_logits.float(), dim=-1).item() > 0.999
    assert cold_rec.shape == dec.rec_state.shape

    # 4. Target-only runner (mtp=None) with prefix_cache + prompt_lookup matches k=0 exact parity
    _, hc_mid0 = runner.prefill_long(p_base, chunk=8)
    f_sp0, hc_sp0 = runner.prefill_long(p_ext, chunk=8, start=13, prev_last_hc=hc_mid0)
    ref_ext_k0_split = runner.generate_from_prefill(f_sp0, hc_sp0, int(p_ext.shape[0]), max_new_tokens=16, k=0, adaptive=False)
    runner_no_mtp = Qwen4MTPSpecRunner(dec, None, k_max=3)
    r_nomtp_base = runner_no_mtp.generate(p_base, max_new_tokens=16, k=0, adaptive=False, chunk=8, prefix_cache=True, prompt_lookup=True)
    assert r_nomtp_base["tokens"] == ref_base["tokens"]
    r_nomtp = runner_no_mtp.generate(p_ext, max_new_tokens=16, k=0, adaptive=False, chunk=8, prefix_cache=True, prompt_lookup=True)
    assert r_nomtp["prefix_hit_tokens"] == 13
    assert r_nomtp["tokens"] == ref_ext_k0_split["tokens"]

    # 5. Explicitly trigger Prompt N-Gram Lookup (>=3 tokens accepted) + mtp_backlog synchronization in sparse regime
    t1, t2, t3 = ref_ext_k0_split["tokens"][1:4]
    _, hc_mid1 = runner.prefill_long(p_base, chunk=8)
    first_id, last_hc = runner.prefill_long(p_ext, chunk=8, start=13, prev_last_hc=hc_mid1)
    assert first_id == ref_ext_k0_split["tokens"][0]
    snap_dec = dec.snapshot()
    snap_mtp = mtp.idx_state.snapshot()
    synth_prompt_toks = [77, 78, first_id, t1, t2, t3] + p_ext.tolist()[6:-2] + [77, 78]

    res_lkp = runner.generate_from_prefill(
        first_id, last_hc, prompt_len=int(p_ext.shape[0]), max_new_tokens=16, k=3,
        adaptive=True, use_cuda_graph=True, prompt_lookup=True, prompt_tokens=synth_prompt_toks,
    )
    assert res_lkp["lookup_accepted"] >= 3, res_lkp
    assert res_lkp["tokens"][:9] == ref_ext_split["tokens"][:9]

    dec.restore(snap_dec)
    mtp.idx_state.restore(snap_mtp)
    res_lkp_eg = runner.generate_from_prefill(
        first_id, last_hc, prompt_len=int(p_ext.shape[0]), max_new_tokens=16, k=3,
        adaptive=True, use_cuda_graph=False, prompt_lookup=True, prompt_tokens=synth_prompt_toks,
    )
    assert res_lkp["tokens"] == res_lkp_eg["tokens"], "Lookup + backlog flush + CUDA graph deviated from eager!"

    dec.restore(snap_dec)
    mtp.idx_state.restore(snap_mtp)
    res_nomtp_lkp = runner_no_mtp.generate_from_prefill(
        first_id, last_hc, prompt_len=int(p_ext.shape[0]), max_new_tokens=16, k=0,
        adaptive=False, use_cuda_graph=True, prompt_lookup=True, prompt_tokens=synth_prompt_toks,
    )
    assert res_nomtp_lkp["lookup_accepted"] >= 3, res_nomtp_lkp
    assert res_nomtp_lkp["tokens"][:15] == ref_ext_k0_split["tokens"][:15]

    dec.restore(snap_dec)
    mtp.idx_state.restore(snap_mtp)
    res_nomtp_lkp_eg = runner_no_mtp.generate_from_prefill(
        first_id, last_hc, prompt_len=int(p_ext.shape[0]), max_new_tokens=16, k=0,
        adaptive=False, use_cuda_graph=False, prompt_lookup=True, prompt_tokens=synth_prompt_toks,
    )
    assert res_nomtp_lkp["tokens"] == res_nomtp_lkp_eg["tokens"], "Target-only Prompt N-Gram Lookup deviated from eager!"


def test_sparse_graph_cache_evicts_stale_caps():
    from types import SimpleNamespace
    from radan_engine.qwen4_decode import Qwen4MTPHead, Qwen4MTPSpecRunner

    dummy_dec = SimpleNamespace(dev=torch.device("cpu"))

    head = Qwen4MTPHead.__new__(Qwen4MTPHead)
    head.dec = dummy_dec
    head._d_graphs = {
        (1, False, False, 512): "dense_step",
        (2, 0, False, 512): "dense_t2",
        (2, 0, True, 1024): "sparse_old_t2",
        (1, True, True, 1024): "sparse_old_t1",
        (2, 0, True, 2048): "sparse_cur_t2",
    }
    head._evict_stale_sparse_graphs(2048)
    assert (2, 0, False, 512) in head._d_graphs
    assert (1, False, False, 512) in head._d_graphs
    assert (2, 0, True, 2048) in head._d_graphs
    assert (2, 0, True, 1024) not in head._d_graphs
    assert (1, True, True, 1024) not in head._d_graphs

    runner = Qwen4MTPSpecRunner.__new__(Qwen4MTPSpecRunner)
    runner.dec = dummy_dec
    runner._v_graphs = {
        (2, 0, False, 512): "v_dense",
        (3, 1, True, 1024): "v_old",
        (3, 1, True, 2048): "v_cur",
    }
    runner._s_graphs = {
        (False, False, 0): "s_dense",
        (True, True, 1024): "s_old",
        (True, True, 2048): "s_cur",
    }
    runner._evict_stale_sparse_graphs(2048)
    assert (2, 0, False, 512) in runner._v_graphs
    assert (3, 1, True, 2048) in runner._v_graphs
    assert (3, 1, True, 1024) not in runner._v_graphs
    assert (False, False, 0) in runner._s_graphs
    assert (True, True, 2048) in runner._s_graphs
    assert (True, True, 1024) not in runner._s_graphs






