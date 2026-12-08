"""Unit tests for batched Qwen4 DeltaNet, BoxedKV/ArkVale pool, CUDA-graphed MoE M>16, and PLE hashing."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radan_engine.moe import moe_nvfp4_modelopt
from radan_engine.qwen4_batched import (
    BatchedBoxedKVPool,
    _q4_conv_silu_batched_kernel,
    _q4_delta_rec_batched_kernel,
    ple_hash_indices_batched,
)
from radan_engine.qwen4_decode import _q4_norm_sigmoid_kernel, _qwen4_delta_step, ple_hash_indices


def _need_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


@pytest.mark.parametrize("B", [1, 4, 16, 20])
def test_batched_deltanet_matches_single_stream(B: int):
    _need_cuda()
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    rng = torch.Generator(device=dev).manual_seed(123 + B)

    lk, dk, lv, dv = 16, 128, 32, 128
    cdim = 2 * lk * dk + lv * dv
    cs_init = torch.randn((B, cdim, 3), generator=rng, device=dev, dtype=dtype) * 0.1
    S_init = torch.randn((B, lv, dk, dv), generator=rng, device=dev, dtype=torch.float32) * 0.05
    mixed = torch.randn((B, cdim), generator=rng, device=dev, dtype=dtype) * 0.2
    cw = torch.randn((cdim, 4), generator=rng, device=dev, dtype=dtype) * 0.1
    b_in = torch.randn((B, lv), generator=rng, device=dev, dtype=dtype)
    a_in = torch.randn((B, lv), generator=rng, device=dev, dtype=dtype)
    A_log = torch.randn((lv,), generator=rng, device=dev, dtype=torch.float32) * 0.2
    dt_bias = torch.randn((lv,), generator=rng, device=dev, dtype=torch.float32) * 0.1
    z_in = torch.randn((B, lv, dv), generator=rng, device=dev, dtype=dtype)
    norm_w = torch.randn((dv,), generator=rng, device=dev, dtype=dtype)

    # Single-stream reference per batch item
    ref_outs, ref_cs, ref_S = [], [], []
    for i in range(B):
        nc_i, S2_i, on_i = _qwen4_delta_step(
            cs_init[i : i + 1].clone(),
            mixed[i : i + 1],
            cw,
            S_init[i].clone(),
            b_in[i : i + 1],
            a_in[i : i + 1],
            A_log,
            dt_bias,
            z_in[i : i + 1],
            norm_w,
            1e-6,
            lk,
            dk,
            lv,
            dv,
        )
        ref_outs.append(on_i)
        ref_cs.append(nc_i)
        ref_S.append(S2_i)
    ref_out = torch.cat(ref_outs, dim=0)
    ref_cs_all = torch.cat(ref_cs, dim=0)
    ref_S_all = torch.stack(ref_S, dim=0)

    # Batched Triton implementation
    cs_b = cs_init.clone()
    S_b = S_init.clone()
    conv_buf = torch.empty((B, cdim), device=dev, dtype=dtype)
    obuf = torch.empty((B, lv, dv), device=dev, dtype=dtype)
    on_buf = torch.empty((B, lv * dv), device=dev, dtype=dtype)
    z_flat = z_in.reshape(B, lv * dv).contiguous()

    _q4_conv_silu_batched_kernel[(B, triton.cdiv(cdim, 128))](
        cs_b, mixed, cw, conv_buf, cdim, cdim * 3, mixed.stride(0), K=4, BLOCK_C=128
    )
    _q4_delta_rec_batched_kernel[(B, lv, dv // 32)](
        conv_buf, S_b, obuf, b_in, a_in, A_log, dt_bias, b_in.stride(0), LK=lk, DK=dk, LV=lv, DV=dv, BV=32
    )
    _q4_norm_sigmoid_kernel[(B * lv,)](
        obuf, norm_w, z_flat, on_buf, z_flat.stride(0), T=B, LV=lv, DV=dv, eps=1e-6
    )

    cos = F.cosine_similarity(on_buf.float().flatten(), ref_out.float().flatten(), dim=0).item()
    assert cos >= 0.99999, f"B={B} DeltaNet output cos={cos}"
    assert (cs_b - ref_cs_all).abs().max().item() == 0.0
    s_cos = F.cosine_similarity(S_b.flatten(), ref_S_all.flatten(), dim=0).item()
    assert s_cos >= 0.99999, f"B={B} state cos={s_cos}"


@pytest.mark.parametrize("M", [1, 4, 16, 20])
def test_moe_nvfp4_modelopt_cuda_graph_safe(M: int):
    _need_cuda()
    dev = torch.device("cuda")
    rng = torch.Generator(device=dev).manual_seed(77 + M)
    E, topk, K, I = 32, 8, 256, 128
    w13_w = torch.randint(0, 256, (E, 2 * I, K // 2), generator=rng, device=dev, dtype=torch.uint8)
    w13_s = torch.ones((E, 2 * I, K // 16), device=dev, dtype=torch.float8_e4m3fn)
    w13_s2 = torch.ones((E,), device=dev, dtype=torch.float32)
    w2_w = torch.randint(0, 256, (E, K, I // 2), generator=rng, device=dev, dtype=torch.uint8)
    w2_s = torch.ones((E, K, I // 16), device=dev, dtype=torch.float8_e4m3fn)
    w2_s2 = torch.ones((E,), device=dev, dtype=torch.float32)

    x_buf = torch.randn((M, K), generator=rng, device=dev, dtype=torch.bfloat16)
    ids_buf = torch.randint(0, E, (M, topk), generator=rng, device=dev, dtype=torch.int32)
    w_buf = torch.softmax(torch.randn((M, topk), generator=rng, device=dev, dtype=torch.float32), dim=-1)

    eager = moe_nvfp4_modelopt(x_buf, ids_buf, w_buf, w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2).clone()

    # Capture CUDA graph (proves M > 16 has zero host syncs / bincount failures)
    out_buf = torch.empty_like(eager)
    _ = moe_nvfp4_modelopt(x_buf, ids_buf, w_buf, w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_buf.copy_(moe_nvfp4_modelopt(x_buf, ids_buf, w_buf, w13_w, w13_s, w13_s2, w2_w, w2_s, w2_s2))
    g.replay()
    torch.cuda.synchronize()

    assert torch.equal(eager, out_buf)


@pytest.mark.parametrize("mode", ["bf16", "int8", "int4"])
def test_batched_boxed_kv_dense_and_cold_recall(mode: str):
    _need_cuda()
    dev = torch.device("cuda")
    rng = torch.Generator(device=dev).manual_seed(999)
    B, n_kv, nh, D = 4, 2, 16, 256
    g_h = nh // n_kv
    max_len = 512

    # 1. Exact dense match over 256 tokens across all 4 streams (gpu_cap=48 covers all 8 boxes)
    pool = BatchedBoxedKVPool(
        n_layers=1, batch_size=B, n_kv=n_kv, n_q_per_kv=g_h,
        max_len=max_len, head_dim=D, mode=mode, device=dev,
        box_size=64, gpu_cap_boxes=48, sink_boxes=2, local_boxes=4, topk_boxes=4,
    )
    P = 192  # 3 full boxes
    ks = torch.randn((B, P, n_kv, D), generator=rng, device=dev, dtype=torch.bfloat16) * 0.2
    vs = torch.randn((B, P, n_kv, D), generator=rng, device=dev, dtype=torch.bfloat16) * 0.2
    pos_pre = torch.arange(P, device=dev, dtype=torch.long)
    for b in range(B):
        pool.write_prefill_stream(0, b, pos_pre, ks[b], vs[b])

    # Step 1 token in box 3 (pos=P) via write_step_gpu
    k_new = torch.randn((B, n_kv, D), generator=rng, device=dev, dtype=torch.bfloat16) * 0.2
    v_new = torch.randn((B, n_kv, D), generator=rng, device=dev, dtype=torch.bfloat16) * 0.2
    pos_cur = torch.full((B,), P, device=dev, dtype=torch.long)
    pool.on_box_rollover(pos_cur.cpu())
    pool.write_step_gpu(0, pos_cur, k_new, v_new)
    pool.mark_filled_step(pos_cur)

    q = torch.randn((B, nh, D), generator=rng, device=dev, dtype=torch.bfloat16) * 0.2
    scale = D ** -0.5
    got = pool.attend_slots(0, q, pos_cur, scale, select=True)

    # Exact reference SDPA per stream against unquantized K, V
    k_all = torch.cat([ks, k_new[:, None]], dim=1)  # (B, P+1, n_kv, D)
    v_all = torch.cat([vs, v_new[:, None]], dim=1)
    ref = F.scaled_dot_product_attention(
        q[:, :, None, :],
        k_all.transpose(1, 2),
        v_all.transpose(1, 2),
        enable_gqa=True,
        scale=scale,
    ).squeeze(2)
    cos = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
    min_cos = {"bf16": 0.99999, "int8": 0.9995, "int4": 0.985}[mode]
    assert cos >= min_cos, f"mode={mode} dense boxed attention cos={cos}"

    # 2. Cold CPU needle recall test (gpu_cap_boxes=8 < 32 boxes total, needle planted in cold box 5)
    pool_c = BatchedBoxedKVPool(
        n_layers=1, batch_size=2, n_kv=n_kv, n_q_per_kv=g_h,
        max_len=2048, head_dim=D, mode=mode, device=dev,
        box_size=64, gpu_cap_boxes=8, sink_boxes=1, local_boxes=2, topk_boxes=2,
    )
    pool_c.populate_synthetic_context(seq_len=1984, cold_needle_boxes=[5])
    pos_c = torch.full((2,), 1984, device=dev, dtype=torch.long)
    q_c = torch.ones((2, nh, D), device=dev, dtype=torch.bfloat16) * 0.3
    pool_c.hits = 0
    pool_c.misses = 0
    _ = pool_c.attend_slots(0, q_c, pos_c, scale, select=True)
    assert pool_c.misses > 0, "Expected cold CPU box recall miss"
    prev_misses = pool_c.misses
    _ = pool_c.attend_slots(0, q_c, pos_c, scale, select=True)
    assert pool_c.misses == prev_misses and pool_c.hits > 0, "Expected warm GPU cache hit on second call"


def test_ple_hash_indices_batched_exact():
    B = 4
    prev_ctx = torch.tensor([[10, 20], [30, 40], [50, 60], [70, 80]], dtype=torch.long)
    toks = torch.tensor([101, 202, 303, 404], dtype=torch.long)
    mult = torch.tensor([1111111111111, 2222222222223, 3333333333335], dtype=torch.long)
    hv = torch.tensor([10007] * 16, dtype=torch.long)
    ho = torch.arange(16, dtype=torch.long) * 10007

    got_ids, got_ctx = ple_hash_indices_batched(prev_ctx, toks, mult, hv, ho, 3, 8, 248044)
    for b in range(B):
        r_ids, r_ctx = ple_hash_indices(prev_ctx[b], toks[b : b + 1], mult, hv, ho, 3, 8, 248044)
        assert torch.equal(got_ids[b], r_ids[0])
        assert torch.equal(got_ctx[b], r_ctx)


def test_batched_boxed_kv_cuda_graph_select_and_deferred_miss():
    _need_cuda()
    dev = torch.device("cuda")
    B, n_kv, nh, D = 2, 2, 16, 256
    g_h = nh // n_kv
    pool = BatchedBoxedKVPool(
        n_layers=1, batch_size=B, n_kv=n_kv, n_q_per_kv=g_h,
        max_len=2048, head_dim=D, mode="int4", device=dev,
        box_size=64, gpu_cap_boxes=8, sink_boxes=1, local_boxes=2, topk_boxes=2,
    )
    pool.populate_synthetic_context(seq_len=1984, cold_needle_boxes=[5])
    pos = torch.full((B,), 1984, device=dev, dtype=torch.long)
    q = torch.ones((B, nh, D), device=dev, dtype=torch.bfloat16) * 0.3
    out_buf = torch.empty((B, nh, D), device=dev, dtype=torch.bfloat16)
    scale = D ** -0.5

    # Warmup outside graph with select=False to JIT kernels, then capture graph_mode=True select step
    _ = pool.attend_slots(0, q, pos, scale, select=False, graph_mode=True)
    torch.cuda.synchronize()
    pool._miss_flag_gpu.zero_()
    pool._valid_count_gpu.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        pool._miss_flag_gpu.zero_()
        pool._valid_count_gpu.zero_()
        out_buf.copy_(pool.attend_slots(0, q, pos, scale, select=True, graph_mode=True))
    torch.cuda.synchronize()

    # 1st replay discovers cold box 5 miss via _miss_flag_gpu, resolves deferred misses cleanly
    g.replay()
    assert bool(pool._miss_flag_gpu.item()) is True
    pool.resolve_deferred_misses()
    assert pool.misses > 0

    # 2nd replay hits 100% warm in GPU hot cache with zero misses
    prev_misses = pool.misses
    g.replay()
    assert bool(pool._miss_flag_gpu.item()) is False
    assert int(pool._valid_count_gpu.item()) > 0
    assert pool.misses == prev_misses
