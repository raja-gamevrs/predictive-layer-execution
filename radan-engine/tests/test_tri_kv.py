"""Unit tests for TriAttention (arXiv:2604.04921) trigonometric pre-RoPE scoring, compaction, and CUDA graphs."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radan_engine.tri_kv import BatchedTriKVPool, TriCalibrationStats, _apply_rope_offset


def _need_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


def test_tri_trigonometric_score_math():
    _need_cuda()
    dev = torch.device("cuda")
    n_layers, nh, nkv, D, rot, theta = 1, 4, 2, 256, 64, 10_000_000.0
    g = nh // nkv
    rng = torch.Generator().manual_seed(11)
    q_center = torch.randn((n_layers, nh, D), generator=rng) * 0.4
    k_center = torch.zeros((n_layers, nkv, D))
    conc = torch.tensor([[0.9, 0.7, 0.5, 0.3]])
    disp = torch.full((n_layers, nh), 1.5)
    offsets = (64, 1024)

    stats = TriCalibrationStats(q_center, k_center, conc, disp, rot=rot, theta=theta, offsets=offsets)
    pool = BatchedTriKVPool(
        n_layers=1, batch_size=2, n_kv=nkv, n_q_per_kv=g,
        budget=64, head_dim=D, rot=rot, theta=theta, mode="bf16",
        device=dev, compress_stride=32, sink_tokens=8, recent_tokens=16, calib=stats,
    )

    k_pre = torch.randn((2, nkv, D), device=dev, dtype=torch.bfloat16) * 0.3
    got = pool.score_keys_pre_rope(0, k_pre)

    # Explicit reference formula per KV head: max over grouped query heads & offsets of RoPE(q_bar, +delta).k + norm_w * ||k||
    ref = torch.zeros((2, nkv), device=dev, dtype=torch.float32)
    qc_dev = q_center.to(dev)
    for kv_i in range(nkv):
        best_trig = torch.full((2,), float("-inf"), device=dev)
        max_nw = 0.0
        for h_i in range(kv_i * g, (kv_i + 1) * g):
            nw = float((1.0 - conc[0, h_i]) * disp[0, h_i] / math.sqrt(D))
            max_nw = max(max_nw, nw)
            for delta in offsets:
                qp = _apply_rope_offset(qc_dev[0, h_i], delta, rot, theta).to(torch.bfloat16).float()
                dot = (k_pre[:, kv_i].float() * qp[None, :]).sum(dim=-1)
                best_trig = torch.maximum(best_trig, dot)
        ref[:, kv_i] = best_trig + max_nw * k_pre[:, kv_i].float().norm(dim=-1)

    assert (got - ref).abs().max().item() < 2e-2


@pytest.mark.parametrize("mode", ["bf16", "int8", "int4"])
@pytest.mark.parametrize("B", [1, 4, 16])
def test_tri_kv_dense_exact_below_budget(mode: str, B: int):
    _need_cuda()
    dev = torch.device("cuda")
    rng = torch.Generator(device=dev).manual_seed(2026 + B)
    n_kv, nh, D, rot, theta = 2, 16, 256, 64, 10_000_000.0
    g_h = nh // n_kv

    pool = BatchedTriKVPool(
        n_layers=1, batch_size=B, n_kv=n_kv, n_q_per_kv=g_h,
        budget=256, head_dim=D, rot=rot, theta=theta, mode=mode,
        device=dev, compress_stride=64, sink_tokens=16, recent_tokens=32,
    )
    P = 64
    k_pre = torch.randn((B, P, n_kv, D), generator=rng, device=dev, dtype=torch.bfloat16) * 0.2
    k_rope = torch.randn((B, P, n_kv, D), generator=rng, device=dev, dtype=torch.bfloat16) * 0.2
    v = torch.randn((B, P, n_kv, D), generator=rng, device=dev, dtype=torch.bfloat16) * 0.2
    pos_pre = torch.arange(P, device=dev, dtype=torch.long)
    for b in range(B):
        pool.write_prefill_chunk(0, b, pos_pre, k_pre[b], k_rope[b], v[b], start_slot=0)
    pool.cur_len_gpu.fill_(P)
    pool.cur_len_host.fill_(P)

    # Append 1 token per stream via GPU kernel
    kp1 = torch.randn((B, n_kv, D), generator=rng, device=dev, dtype=torch.bfloat16) * 0.2
    kr1 = torch.randn((B, n_kv, D), generator=rng, device=dev, dtype=torch.bfloat16) * 0.2
    v1 = torch.randn((B, n_kv, D), generator=rng, device=dev, dtype=torch.bfloat16) * 0.2
    pos1 = torch.full((B,), P, device=dev, dtype=torch.long)
    pool.write_step_gpu(0, pos1, kp1, kr1, v1)

    q = torch.randn((B, nh, D), generator=rng, device=dev, dtype=torch.bfloat16) * 0.2
    scale = D ** -0.5
    got = pool.attend(0, q, scale)

    k_all = torch.cat([k_rope, kr1[:, None]], dim=1)
    v_all = torch.cat([v, v1[:, None]], dim=1)
    ref = F.scaled_dot_product_attention(
        q[:, :, None, :], k_all.transpose(1, 2), v_all.transpose(1, 2), enable_gqa=True, scale=scale
    ).squeeze(2)

    cos = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
    min_cos = {"bf16": 0.99999, "int8": 0.9995, "int4": 0.985}[mode]
    assert cos >= min_cos, f"mode={mode} B={B} cos={cos}"


def test_tri_kv_compaction_retains_sink_recent_and_topk():
    _need_cuda()
    dev = torch.device("cuda")
    B, n_kv, nh, D = 2, 2, 16, 256
    budget, stride, sink, recent = 64, 32, 8, 16
    pool = BatchedTriKVPool(
        n_layers=1, batch_size=B, n_kv=n_kv, n_q_per_kv=nh // n_kv,
        budget=budget, head_dim=D, rot=64, theta=10_000_000.0, mode="bf16",
        device=dev, compress_stride=stride, sink_tokens=sink, recent_tokens=recent,
    )
    cap = pool.cap  # 96
    rng = torch.Generator(device=dev).manual_seed(55)
    k = torch.randn((B, cap, n_kv, D), generator=rng, device=dev, dtype=torch.bfloat16) * 0.2
    v = torch.randn((B, cap, n_kv, D), generator=rng, device=dev, dtype=torch.bfloat16) * 0.2
    pool.gpu_k[0, :, :, :cap].copy_(k.transpose(1, 2))
    pool.gpu_v[0, :, :, :cap].copy_(v.transpose(1, 2))
    pos_ar = torch.arange(cap, device=dev, dtype=torch.int32)
    pool.slot_pos[0] = pos_ar[None, None, :].expand(B, n_kv, cap)
    pool.scores[0].fill_(0.1)
    # Plant 40 top-scoring middle tokens at specific positions (including 20, 35, 50)
    planted = [15, 20, 35, 50, 60]
    pool.scores[0, :, :, 12:52] = 2.0
    pool.scores[0, :, :, planted] = 10.0
    pool.cur_len_gpu.fill_(cap)
    pool.cur_len_host.fill_(cap)

    assert pool.compact_if_needed() is True
    assert int(pool.cur_len_gpu[0].item()) == budget
    assert int(pool.cur_len_host[0].item()) == budget

    kept_pos = pool.slot_pos[0, 0, 0, :budget].cpu().tolist()
    assert kept_pos == sorted(kept_pos), "Compacted positions must remain chronologically sorted"
    for p in list(range(sink)) + planted + list(range(cap - recent, cap)):
        assert p in kept_pos, f"Expected protected/high-score position {p} in compacted cache"


@pytest.mark.parametrize("B", [4, 24])
def test_tri_kv_cuda_graph_capture_and_parity(B: int):
    _need_cuda()
    dev = torch.device("cuda")
    n_kv, nh, D = 2, 16, 256
    pool = BatchedTriKVPool(
        n_layers=1, batch_size=B, n_kv=n_kv, n_q_per_kv=nh // n_kv,
        budget=256, head_dim=D, rot=64, theta=10_000_000.0, mode="int4",
        device=dev, compress_stride=64, sink_tokens=16, recent_tokens=32,
    )
    pool.populate_compressed_256k(logical_pos=16384)
    rng = torch.Generator(device=dev).manual_seed(777 + B)
    kp = torch.randn((B, n_kv, D), generator=rng, device=dev, dtype=torch.bfloat16) * 0.2
    kr = torch.randn((B, n_kv, D), generator=rng, device=dev, dtype=torch.bfloat16) * 0.2
    v = torch.randn((B, n_kv, D), generator=rng, device=dev, dtype=torch.bfloat16) * 0.2
    q = torch.randn((B, nh, D), generator=rng, device=dev, dtype=torch.bfloat16) * 0.2
    pos = torch.full((B,), 16384, device=dev, dtype=torch.long)
    out_buf = torch.empty((B, nh, D), device=dev, dtype=torch.bfloat16)
    scale = D ** -0.5

    def _run_step():
        pool.write_step_gpu(0, pos, kp, kr, v)
        out_buf.copy_(pool.attend(0, q, scale))

    _run_step()
    torch.cuda.synchronize()
    ref = out_buf.clone()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run_step()
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()

    assert torch.equal(ref, out_buf)
