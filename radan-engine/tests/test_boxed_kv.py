"""Tests for BoxedKVStore (Quest + TidalDecode + CUDA-graph safety) and ArkValeBoxPool (CPU offload)."""

import pytest
import torch
import torch.nn.functional as F

from radan_engine.boxed_kv import ArkValeBoxPool, BoxedKVStore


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
def test_boxed_kv_exact_when_budget_covers_all(mode, T):
    torch.manual_seed(0)
    H, KV, D = 24, 4, 256
    L, fill_end, box_size = 1024, 700, 64
    store = BoxedKVStore(
        1, KV, L, D, mode, device="cuda",
        box_size=box_size, sink_boxes=2, local_boxes=4, topk_boxes=8,
    )

    k_all = torch.randn(fill_end, KV, D, device="cuda", dtype=torch.bfloat16)
    v_all = torch.randn(fill_end, KV, D, device="cuda", dtype=torch.bfloat16)

    # Exercise both unaligned prefill chunks (T > 16) and decode/verify write (T <= 16)
    p1 = 200
    p2 = fill_end - T
    store.write(0, torch.arange(0, p1, device="cuda"), k_all[:p1], v_all[:p1])
    store.write(0, torch.arange(p1, p2, device="cuda"), k_all[p1:p2], v_all[p1:p2])
    store.write(0, torch.arange(p2, fill_end, device="cuda"), k_all[p2:fill_end], v_all[p2:fill_end])

    # Verify per-box digests match exact elementwise min/max in the native key basis
    k_basis = (k_all.float() @ store.R).to(torch.bfloat16) if mode == "int4" else k_all
    n_boxes = (fill_end + box_size - 1) // box_size
    for b in range(n_boxes):
        s, e = b * box_size, min(fill_end, (b + 1) * box_size)
        ref_min = k_basis[s:e].amin(dim=0)
        ref_max = k_basis[s:e].amax(dim=0)
        assert torch.equal(store.k_min[0, :, b], ref_min)
        assert torch.equal(store.k_max[0, :, b], ref_max)

    pos0_val = fill_end - T
    pos0 = torch.tensor([pos0_val], device="cuda", dtype=torch.long)
    q = torch.randn(H, T, D, device="cuda", dtype=torch.bfloat16)
    scale = D ** -0.5

    out_boxed, box_ids = store.attend_boxed(0, q, pos0, scale, return_box_ids=True)
    out_full = store.attend(0, q, pos0, scale)

    # Zero duplicates and exact coverage of [0 .. cur_box]
    cur_box = (pos0_val + T - 1) // box_size
    for kv in range(KV):
        valid = [x for x in box_ids[kv].tolist() if x >= 0]
        assert len(valid) == len(set(valid)), f"Duplicate box IDs: {box_ids[kv].tolist()}"
        assert set(valid) == set(range(cur_box + 1))

    rel_vs_full = (out_boxed.float() - out_full.float()).norm() / out_full.float().norm().clamp_min(1e-6)
    assert rel_vs_full < 5e-3, f"mode={mode} T={T} rel_vs_full={rel_vs_full.item():.5f}"

    kd, vd = store.dense(0, fill_end)
    mask = torch.full((T, fill_end), float("-inf"), device="cuda", dtype=torch.float32)
    for t in range(T):
        mask[t, : pos0_val + t + 1] = 0.0
    ref = _dense_causal_ref(q, kd, vd, mask, scale)
    rel_ref = (out_boxed.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)
    tol = 0.015 if mode != "int4" else 0.08
    assert rel_ref < tol, f"mode={mode} T={T} rel_ref={rel_ref.item():.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["bf16", "int8", "int4"])
def test_boxed_kv_needle_recall_32k(mode):
    torch.manual_seed(7)
    H, KV, D = 24, 4, 256
    L, fill_end, box_size = 32768, 32700, 64
    store = BoxedKVStore(
        1, KV, L, D, mode, device="cuda",
        box_size=box_size, sink_boxes=2, local_boxes=16, topk_boxes=16,
    )

    k_all = (torch.randn(fill_end, KV, D, device="cuda", dtype=torch.float32) * 0.15).to(torch.bfloat16)
    v_all = (torch.randn(fill_end, KV, D, device="cuda", dtype=torch.float32) * 0.05).to(torch.bfloat16)

    # Plant strong needle in a cold mid-range box (outside sink [0..128) and local [31680..32700))
    needle_pos = 12345
    needle_box = needle_pos // box_size
    needle_dir = F.normalize(torch.randn(KV, D, device="cuda", dtype=torch.float32), dim=-1)
    k_all[needle_pos] = (needle_dir * 16.0).to(torch.bfloat16)
    v_needle = F.normalize(torch.randn(KV, D, device="cuda", dtype=torch.float32), dim=-1) * 10.0
    v_all[needle_pos] = v_needle.to(torch.bfloat16)

    for s in range(0, fill_end, 4096):
        e = min(fill_end, s + 4096)
        store.write(0, torch.arange(s, e, device="cuda"), k_all[s:e], v_all[s:e])

    g = H // KV
    q = (needle_dir.unsqueeze(1).expand(KV, g, D).reshape(H, 1, D) * 16.0).to(torch.bfloat16)
    pos0 = torch.tensor([fill_end - 1], device="cuda", dtype=torch.long)
    scale = D ** -0.5

    out_boxed, box_ids = store.attend_boxed(0, q, pos0, scale, return_box_ids=True)
    out_full = store.attend(0, q, pos0, scale)
    out_win = store.attend_window(0, q, pos0, scale, sink=128, window=1024)

    for kv in range(KV):
        assert needle_box in box_ids[kv].tolist(), f"KV head {kv} missed needle box {needle_box}"

    cos_boxed = F.cosine_similarity(out_boxed.float().flatten(), out_full.float().flatten(), dim=0).item()
    cos_win = F.cosine_similarity(out_win.float().flatten(), out_full.float().flatten(), dim=0).item()
    min_cos = 0.99 if mode != "int4" else 0.92
    assert cos_boxed > min_cos, f"mode={mode} cos_boxed={cos_boxed:.4f}"
    assert cos_win < 0.35, f"expected window baseline to miss needle, got cos_win={cos_win:.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["bf16", "int8", "int4"])
def test_boxed_kv_cuda_graph_and_tidal_reuse(mode):
    torch.manual_seed(13)
    n_layers, H, KV, D = 4, 24, 4, 256
    L, fill_end, box_size, T = 2048, 1500, 64, 5
    store = BoxedKVStore(
        n_layers, KV, L, D, mode, device="cuda",
        box_size=box_size, sink_boxes=2, local_boxes=4, topk_boxes=4,
    )

    for layer in range(n_layers):
        k_pref = torch.randn(fill_end, KV, D, device="cuda", dtype=torch.bfloat16)
        v_pref = torch.randn(fill_end, KV, D, device="cuda", dtype=torch.bfloat16)
        store.write(layer, torch.arange(fill_end, device="cuda"), k_pref, v_pref)

    pos0_buf = torch.tensor([fill_end], device="cuda", dtype=torch.long)
    pos_step = torch.arange(T, device="cuda", dtype=torch.long)
    k_step = torch.randn(T, KV, D, device="cuda", dtype=torch.bfloat16)
    v_step = torch.randn(T, KV, D, device="cuda", dtype=torch.bfloat16)
    qs = [torch.randn(H, T, D, device="cuda", dtype=torch.bfloat16) for _ in range(n_layers)]
    scale = D ** -0.5

    def step_fn():
        for layer in range(n_layers):
            store.write(layer, pos0_buf + pos_step, k_step, v_step)
        out0, box_ids = store.attend_boxed(0, qs[0], pos0_buf, scale, return_box_ids=True)
        outs = [out0]
        for layer in range(1, n_layers):
            outs.append(store.attend_boxed(layer, qs[layer], pos0_buf, scale, box_ids=box_ids))
        return outs, box_ids

    # Warmup
    _ = step_fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_outs, g_box_ids = step_fn()

    # Replay at a new position with fresh inputs
    pos0_buf.fill_(fill_end + T)
    k_step.copy_(torch.randn(T, KV, D, device="cuda", dtype=torch.bfloat16))
    v_step.copy_(torch.randn(T, KV, D, device="cuda", dtype=torch.bfloat16))
    for q in qs:
        q.copy_(torch.randn(H, T, D, device="cuda", dtype=torch.bfloat16))
    g.replay()
    torch.cuda.synchronize()
    g_outs_cloned = [o.clone() for o in g_outs]
    g_ids_cloned = g_box_ids.clone()

    # Compare against eager execution on the now-identical cache state
    eager_outs, eager_ids = step_fn()
    assert torch.equal(g_ids_cloned, eager_ids)
    for layer in range(n_layers):
        rel = (g_outs_cloned[layer].float() - eager_outs[layer].float()).norm() / eager_outs[layer].float().norm().clamp_min(1e-6)
        assert rel < 1e-4, f"layer={layer} rel={rel.item():.6f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["bf16", "int8", "int4"])
def test_boxed_kv_batch_invariant_m1_vs_m5(mode):
    torch.manual_seed(21)
    H, KV, D = 24, 4, 256
    # Cross box boundary: 700..703 in box 10, 704 in box 11
    L, pos0_val, T, box_size = 1024, 700, 5, 64
    store = BoxedKVStore(
        1, KV, L, D, mode, device="cuda",
        box_size=box_size, sink_boxes=2, local_boxes=4, topk_boxes=8,
    )
    k_all = torch.randn(pos0_val + T, KV, D, device="cuda", dtype=torch.bfloat16)
    v_all = torch.randn(pos0_val + T, KV, D, device="cuda", dtype=torch.bfloat16)
    store.write(0, torch.arange(pos0_val, device="cuda"), k_all[:pos0_val], v_all[:pos0_val])
    store.write(0, torch.arange(pos0_val, pos0_val + T, device="cuda"), k_all[pos0_val:], v_all[pos0_val:])

    q = torch.randn(H, T, D, device="cuda", dtype=torch.bfloat16)
    pos0 = torch.tensor([pos0_val], device="cuda", dtype=torch.long)
    scale = D ** -0.5

    # 1. Full budget: M=5 verify rows match M=1 sequential attend_boxed (within BF16 rounding across box orderings)
    tol = 5e-3 if mode != "int4" else 8e-3
    out_m5 = store.attend_boxed(0, q, pos0, scale)
    for t in range(T):
        out_m1 = store.attend_boxed(0, q[:, t : t + 1], pos0 + t, scale)
        rel = (out_m5[:, t : t + 1].float() - out_m1.float()).norm() / out_m1.float().norm().clamp_min(1e-6)
        assert rel < tol, f"full budget mode={mode} t={t} rel={rel.item():.5f}"

    # 2. Sparse budget with shared box_ids: M=5 causal masking per row matches M=1
    out_m5_sp, shared_ids = store.attend_boxed(0, q, pos0, scale, sink_boxes=2, local_boxes=4, topk_boxes=2, return_box_ids=True)
    for t in range(T):
        out_m1_sp = store.attend_boxed(0, q[:, t : t + 1], pos0 + t, scale, box_ids=shared_ids)
        rel = (out_m5_sp[:, t : t + 1].float() - out_m1_sp.float()).norm() / out_m1_sp.float().norm().clamp_min(1e-6)
        assert rel < tol, f"sparse shared mode={mode} t={t} rel={rel.item():.5f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["bf16", "int8", "int4"])
def test_arkvale_cpu_offload_recall(mode):
    torch.manual_seed(99)
    H, KV, D = 24, 4, 256
    L, fill_end, box_size = 32768, 32700, 64
    gpu_cap = 48
    end_box = (fill_end + box_size - 1) // box_size

    store = BoxedKVStore(
        1, KV, L, D, mode, device="cuda",
        box_size=box_size, sink_boxes=2, local_boxes=16, topk_boxes=16,
    )
    k_all = (torch.randn(fill_end, KV, D, device="cuda", dtype=torch.float32) * 0.15).to(torch.bfloat16)
    v_all = (torch.randn(fill_end, KV, D, device="cuda", dtype=torch.float32) * 0.05).to(torch.bfloat16)

    needle_pos = 150 * box_size + 17  # Cold box 150, well outside gpu_cap tail and sink
    needle_dir = F.normalize(torch.randn(KV, D, device="cuda", dtype=torch.float32), dim=-1)
    k_all[needle_pos] = (needle_dir * 16.0).to(torch.bfloat16)
    v_all[needle_pos] = (F.normalize(torch.randn(KV, D, device="cuda", dtype=torch.float32), dim=-1) * 10.0).to(torch.bfloat16)

    for s in range(0, fill_end, 4096):
        e = min(fill_end, s + 4096)
        store.write(0, torch.arange(s, e, device="cuda"), k_all[s:e], v_all[s:e])

    pool = ArkValeBoxPool(
        1, KV, L, D, mode, device="cuda",
        gpu_cap_boxes=gpu_cap, box_size=box_size, sink_boxes=2, local_boxes=16, topk_boxes=16,
    )
    pool.offload_layer(0, end_box, store=store)

    g = H // KV
    q = (needle_dir.unsqueeze(1).expand(KV, g, D).reshape(H, 1, D) * 16.0).to(torch.bfloat16)
    pos0 = torch.tensor([fill_end - 1], device="cuda", dtype=torch.long)
    scale = D ** -0.5

    out_pool, box_ids = pool.recall_and_attend(0, q, pos0, scale, return_box_ids=True)
    misses_1 = pool.misses
    hits_1 = pool.hits
    assert misses_1 > 0, "Expected cold needle box recall from pinned CPU RAM"
    for kv in range(KV):
        assert 150 in box_ids[kv].tolist()

    # Second call with same query must hit GPU cache with zero additional misses
    out_pool_2 = pool.recall_and_attend(0, q, pos0, scale)
    assert pool.misses == misses_1
    assert pool.hits > hits_1
    assert torch.equal(out_pool, out_pool_2)

    out_boxed = store.attend_boxed(0, q, pos0, scale)
    out_full = store.attend(0, q, pos0, scale)
    rel_boxed = (out_pool.float() - out_boxed.float()).norm() / out_boxed.float().norm().clamp_min(1e-6)
    cos_full = F.cosine_similarity(out_pool.float().flatten(), out_full.float().flatten(), dim=0).item()
    assert rel_boxed < 2e-3, f"mode={mode} rel_boxed={rel_boxed.item():.5f}"
    assert cos_full > (0.99 if mode != "int4" else 0.92), f"mode={mode} cos_full={cos_full:.4f}"
