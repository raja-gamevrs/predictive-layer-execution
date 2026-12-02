"""Tests for radan_engine.moe (Q4_0, NVFP4, MXFP8, INT4 MoE kernels + CUDA graph capture)."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from radan_engine.gguf_loader import dequant_q4_0, unpack_q4_0_blocks
from radan_engine.moe import (
    _dequant_mxfp8_expert,
    _dequant_nvfp4_expert,
    moe_int4,
    moe_mxfp8,
    moe_nvfp4,
    moe_q4_0,
)


def _rand_topk(M: int, E: int, topk: int, device="cuda"):
    scores = torch.randn(M, E, device=device)
    vals, ids = torch.topk(scores, topk, dim=-1)
    weights = torch.softmax(vals, dim=-1).to(torch.bfloat16)
    return ids, weights


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("M", [1, 5, 9, 20])
def test_moe_q4_0_gemma_shapes(M):
    torch.manual_seed(0)
    rng = np.random.default_rng(10)
    E, K, I, topk = 16, 512, 704, 4  # I=704 tests non-multiple-of-128 K/I tail masking
    d13 = rng.uniform(0.01, 0.15, size=(E, 2 * I, K // 32)).astype(np.float16)
    q13 = rng.integers(0, 256, size=(E, 2 * I, K // 32, 16), dtype=np.uint8)
    raw13 = np.concatenate([d13.view(np.uint8).reshape(E, 2 * I, K // 32, 2), q13], axis=-1).reshape(-1)
    w13_q, w13_d = unpack_q4_0_blocks(raw13, (E, 2 * I, K), device="cuda")
    w13_ref = dequant_q4_0(raw13, (E, 2 * I, K), device="cuda", dtype=torch.float32)

    d2 = rng.uniform(0.01, 0.15, size=(E, K, I // 32)).astype(np.float16)
    q2 = rng.integers(0, 256, size=(E, K, I // 32, 16), dtype=np.uint8)
    raw2 = np.concatenate([d2.view(np.uint8).reshape(E, K, I // 32, 2), q2], axis=-1).reshape(-1)
    w2_q, w2_d = unpack_q4_0_blocks(raw2, (E, K, I), device="cuda")
    w2_ref = dequant_q4_0(raw2, (E, K, I), device="cuda", dtype=torch.float32)

    down_scale = torch.rand(E, device="cuda", dtype=torch.float32) + 0.5
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    ids, wts = _rand_topk(M, E, topk)

    # Reference
    y_ref = torch.zeros(M, K, device="cuda", dtype=torch.float32)
    for m in range(M):
        for s in range(topk):
            e = int(ids[m, s])
            gu = F.linear(x[m:m+1].float(), w13_ref[e])
            g, u = gu.chunk(2, dim=-1)
            h = F.gelu(g, approximate="tanh") * u
            y = F.linear(h, w2_ref[e]) * down_scale[e]
            y_ref[m] += y[0] * wts[m, s].float()

    y_tri = moe_q4_0(x, ids, wts, w13_q, w13_d, w2_q, w2_d, down_scale)
    rel = (y_tri.float() - y_ref).norm() / y_ref.norm().clamp_min(1e-6)
    assert rel < 1e-2, f"moe_q4_0 M={M} rel={rel.item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("M", [1, 5, 20])
def test_moe_nvfp4_inkling_shapes(M):
    torch.manual_seed(1)
    E, K, I, topk = 16, 512, 256, 4
    w13_w = torch.randint(0, 256, (E, 2 * I, K // 2), device="cuda", dtype=torch.uint8)
    w13_s = torch.randn(E, 2 * I, K // 16, device="cuda").clamp(-4, 4).to(torch.float8_e4m3fn)
    w13_amax = torch.rand(E, device="cuda", dtype=torch.float32) * 2.0 + 0.1
    w13_denom = torch.tensor([6.0], device="cuda", dtype=torch.float32)

    w2_w = torch.randint(0, 256, (E, K, I // 2), device="cuda", dtype=torch.uint8)
    w2_s = torch.randn(E, K, I // 16, device="cuda").clamp(-4, 4).to(torch.float8_e4m3fn)
    w2_amax = torch.rand(E, device="cuda", dtype=torch.float32) * 2.0 + 0.1
    w2_denom = torch.tensor([6.0], device="cuda", dtype=torch.float32)

    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    ids, wts = _rand_topk(M, E, topk)

    y_ref = torch.zeros(M, K, device="cuda", dtype=torch.float32)
    for m in range(M):
        for s in range(topk):
            e = int(ids[m, s])
            w13 = _dequant_nvfp4_expert(w13_w[e], w13_s[e], w13_amax[e], w13_denom).float()
            w2 = _dequant_nvfp4_expert(w2_w[e], w2_s[e], w2_amax[e], w2_denom).float()
            gu = F.linear(x[m:m+1].float(), w13)
            g, u = gu[:, 0::2], gu[:, 1::2]
            h = torch.tanh(g / 4.0) * 4.0 * torch.sigmoid(g) * torch.tanh(u / 25.0) * 25.0
            y = F.linear(h, w2)
            y_ref[m] += y[0] * wts[m, s].float()

    y_tri = moe_nvfp4(x, ids, wts, w13_w, w13_s, w13_amax, w13_denom, w2_w, w2_s, w2_amax, w2_denom)
    rel = (y_tri.float() - y_ref).norm() / y_ref.norm().clamp_min(1e-6)
    assert rel < 1e-2, f"moe_nvfp4 M={M} rel={rel.item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("M", [1, 5, 20])
def test_moe_mxfp8_inkling_shapes(M):
    torch.manual_seed(2)
    E, K, I, topk = 16, 512, 256, 4
    w13_w = torch.randn(E, 2 * I, K, device="cuda").clamp(-4, 4).to(torch.float8_e4m3fn)
    w13_s = torch.randint(120, 130, (E, 2 * I, K // 32), device="cuda", dtype=torch.uint8)
    w2_w = torch.randn(E, K, I, device="cuda").clamp(-4, 4).to(torch.float8_e4m3fn)
    w2_s = torch.randint(120, 130, (E, K, I // 32), device="cuda", dtype=torch.uint8)

    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    ids, wts = _rand_topk(M, E, topk)

    y_ref = torch.zeros(M, K, device="cuda", dtype=torch.float32)
    for m in range(M):
        for s in range(topk):
            e = int(ids[m, s])
            w13 = _dequant_mxfp8_expert(w13_w[e], w13_s[e]).float()
            w2 = _dequant_mxfp8_expert(w2_w[e], w2_s[e]).float()
            gu = F.linear(x[m:m+1].float(), w13)
            g, u = gu[:, 0::2], gu[:, 1::2]
            h = torch.tanh(g / 4.0) * 4.0 * torch.sigmoid(g) * torch.tanh(u / 25.0) * 25.0
            y = F.linear(h, w2)
            y_ref[m] += y[0] * wts[m, s].float()

    y_tri = moe_mxfp8(x, ids, wts, w13_w, w13_s, w2_w, w2_s)
    rel = (y_tri.float() - y_ref).norm() / y_ref.norm().clamp_min(1e-6)
    assert rel < 1e-2, f"moe_mxfp8 M={M} rel={rel.item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("M", [1, 5, 20])
def test_moe_int4_qwen_shapes(M):
    torch.manual_seed(3)
    E, K, I, topk, gs = 16, 512, 256, 4, 128
    w13_q = torch.randint(0, 256, (E, 2 * I, K // 2), device="cuda", dtype=torch.uint8)
    w13_s = (torch.rand(E, 2 * I, K // gs, device="cuda", dtype=torch.float16) * 0.1 + 0.01)
    w2_q = torch.randint(0, 256, (E, K, I // 2), device="cuda", dtype=torch.uint8)
    w2_s = (torch.rand(E, K, I // gs, device="cuda", dtype=torch.float16) * 0.1 + 0.01)

    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    ids, wts = _rand_topk(M, E, topk)

    def _deq(wq, ws):
        r, hc = wq.shape
        w = torch.empty((r, hc * 2), device=wq.device, dtype=torch.float32)
        w[:, 0::2] = (wq & 15).float() - 8.0
        w[:, 1::2] = (wq >> 4).float() - 8.0
        return (w.view(r, (hc * 2) // gs, gs) * ws.float()[..., None]).view(r, hc * 2)

    y_ref = torch.zeros(M, K, device="cuda", dtype=torch.float32)
    for m in range(M):
        for s in range(topk):
            e = int(ids[m, s])
            g, u = F.linear(x[m:m+1].float(), _deq(w13_q[e], w13_s[e])).chunk(2, dim=-1)
            y = F.linear(F.silu(g) * u, _deq(w2_q[e], w2_s[e]))
            y_ref[m] += y[0] * wts[m, s].float()

    y_tri = moe_int4(x, ids, wts, w13_q, w13_s, w2_q, w2_s, group_size=gs)
    rel = (y_tri.float() - y_ref).norm() / y_ref.norm().clamp_min(1e-6)
    assert rel < 1e-2, f"moe_int4 M={M} rel={rel.item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("M", [1, 5])
def test_moe_cuda_graph_safe(M):
    torch.manual_seed(4)
    E, K, I, topk = 16, 512, 256, 4
    w13_q = torch.randint(0, 256, (E, 2 * I, K // 2), device="cuda", dtype=torch.uint8)
    w13_s = torch.ones(E, 2 * I, K // 32, device="cuda", dtype=torch.float16) * 0.05
    w2_q = torch.randint(0, 256, (E, K, I // 2), device="cuda", dtype=torch.uint8)
    w2_s = torch.ones(E, K, I // 32, device="cuda", dtype=torch.float16) * 0.05
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    ids, wts = _rand_topk(M, E, topk)
    out = torch.empty_like(x)

    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(2):
            out.copy_(moe_q4_0(x, ids, wts, w13_q, w13_s, w2_q, w2_s))
    torch.cuda.current_stream().wait_stream(warm)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out.copy_(moe_q4_0(x, ids, wts, w13_q, w13_s, w2_q, w2_s))

    x.copy_(torch.randn_like(x))
    ids2, wts2 = _rand_topk(M, E, topk)
    ids.copy_(ids2)
    wts.copy_(wts2)
    g.replay()
    ref = moe_q4_0(x, ids, wts, w13_q, w13_s, w2_q, w2_s)
    assert torch.allclose(out, ref, atol=1e-2, rtol=1e-2)
