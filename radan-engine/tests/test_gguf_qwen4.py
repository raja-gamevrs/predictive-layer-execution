"""Unit tests for Qwen4 GGUF block dequantizers, per-row FP8 linear, and fast chunked DeltaNet prefill."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from radan_engine.gguf_loader import (
    GGML_IQ4_XS,
    GGML_Q4_K,
    GGML_Q5_K,
    GGML_Q6_K,
    KVALUES_IQ4NL,
    dequant_iq4_nl,
    dequant_iq4_xs,
    dequant_q4_k,
    dequant_q5_k,
    dequant_q6_k,
    dequant_raw_gpu,
)
from radan_engine.kernels import fp8_row_quantize, w8_fp8_row
from radan_engine.qwen4_decode import _q4_chunk_delta_prefill


def test_dequant_q4_k_exact_block():
    blk = np.zeros((1, 144), dtype=np.uint8)
    blk[0, 0:2] = np.array([1.0], dtype=np.float16).view(np.uint8)
    blk[0, 2:4] = np.array([0.5], dtype=np.float16).view(np.uint8)
    # 8 6-bit scales/mins packed in 12 bytes: sc=1..8, mn=0..7
    sc = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.uint8)
    mn = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.uint8)
    blk[0, 4:8] = (sc[0:4] & 63) | ((sc[4:8] >> 4) << 6)
    blk[0, 8:12] = (mn[0:4] & 63) | ((mn[4:8] >> 4) << 6)
    blk[0, 12:16] = (sc[4:8] & 0x0F) | ((mn[4:8] & 0x0F) << 4)
    # Set nibbles: lo=3, hi=5 -> byte = (5 << 4) | 3 = 0x53
    blk[0, 16:144] = 0x53

    got = dequant_q4_k(blk.reshape(-1), (1, 256), device="cpu", dtype=torch.float32)[0].numpy()
    for chunk in range(4):
        s_lo, m_lo = sc[2 * chunk], mn[2 * chunk]
        s_hi, m_hi = sc[2 * chunk + 1], mn[2 * chunk + 1]
        base = chunk * 64
        np.testing.assert_allclose(got[base:base + 32], 1.0 * s_lo * 3 - 0.5 * m_lo, atol=1e-5)
        np.testing.assert_allclose(got[base + 32:base + 64], 1.0 * s_hi * 5 - 0.5 * m_hi, atol=1e-5)


def test_dequant_q5_k_exact_block():
    blk = np.zeros((1, 176), dtype=np.uint8)
    blk[0, 0:2] = np.array([0.25], dtype=np.float16).view(np.uint8)
    blk[0, 2:4] = np.array([0.125], dtype=np.float16).view(np.uint8)
    blk[0, 4:8] = 2      # sc[0..3]=2
    blk[0, 8:12] = 1     # mn[0..3]=1
    blk[0, 12:16] = 0x12 # sc[4..7]=2, mn[4..7]=1
    # High bits qh: set bit 0 (chunk 0 lo) and bit 3 (chunk 1 hi) on all 32 positions
    blk[0, 16:48] = (1 << 0) | (1 << 3)
    blk[0, 48:176] = 0x42  # lo=2, hi=4

    got = dequant_q5_k(blk.reshape(-1), (1, 256), device="cpu", dtype=torch.float32)[0].numpy()
    # Chunk 0: lo has high bit -> 2+16=18, hi has no high bit -> 4
    np.testing.assert_allclose(got[0:32], 0.25 * 2 * 18 - 0.125 * 1, atol=1e-5)
    np.testing.assert_allclose(got[32:64], 0.25 * 2 * 4 - 0.125 * 1, atol=1e-5)
    # Chunk 1: lo has no high bit -> 2, hi has high bit -> 4+16=20
    np.testing.assert_allclose(got[64:96], 0.25 * 2 * 2 - 0.125 * 1, atol=1e-5)
    np.testing.assert_allclose(got[96:128], 0.25 * 2 * 20 - 0.125 * 1, atol=1e-5)


def test_dequant_iq4_nl_and_xs_exact_blocks():
    blk_nl = np.zeros((1, 18), dtype=np.uint8)
    blk_nl[0, 0:2] = np.array([0.5], dtype=np.float16).view(np.uint8)
    blk_nl[0, 2:18] = 0xE1  # lo=1 -> -104, hi=14 -> 89
    got_nl = dequant_iq4_nl(blk_nl.reshape(-1), (1, 32), device="cpu", dtype=torch.float32)[0].numpy()
    np.testing.assert_allclose(got_nl[:16], 0.5 * KVALUES_IQ4NL[1], atol=1e-5)
    np.testing.assert_allclose(got_nl[16:32], 0.5 * KVALUES_IQ4NL[14], atol=1e-5)

    blk_xs = np.zeros((1, 136), dtype=np.uint8)
    blk_xs[0, 0:2] = np.array([0.5], dtype=np.float16).view(np.uint8)
    # Sub-block 0 ls=34 (ls-32=+2): low nib=2, high2=2 -> 2 | (2<<4) = 34
    # Sub-block 3 ls=30 (ls-32=-2): low nib=14, high2=1 -> 14 | (1<<4) = 30
    scales_h = (2 << 0) | (1 << 6)
    blk_xs[0, 2:4] = np.array([scales_h], dtype=np.uint16).view(np.uint8)
    blk_xs[0, 4] = 2
    blk_xs[0, 5] = 14 << 4
    blk_xs[0, 8:136] = 0xF0  # lo=0 (-127), hi=15 (113)
    got_xs = dequant_iq4_xs(blk_xs.reshape(-1), (1, 256), device="cpu", dtype=torch.float32)[0].numpy()
    np.testing.assert_allclose(got_xs[0:16], 0.5 * 2 * KVALUES_IQ4NL[0], atol=1e-5)
    np.testing.assert_allclose(got_xs[16:32], 0.5 * 2 * KVALUES_IQ4NL[15], atol=1e-5)
    np.testing.assert_allclose(got_xs[96:112], 0.5 * (-2) * KVALUES_IQ4NL[0], atol=1e-5)
    np.testing.assert_allclose(got_xs[112:128], 0.5 * (-2) * KVALUES_IQ4NL[15], atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_w8_fp8_row_accuracy_and_batch_invariance():
    torch.manual_seed(0)
    w = torch.randn((512, 2048), device="cuda", dtype=torch.bfloat16) * 0.05
    w_f8, rs = fp8_row_quantize(w)
    x = torch.randn((4, 2048), device="cuda", dtype=torch.bfloat16)
    y_m4 = w8_fp8_row(x, w_f8, rs)
    y_m1 = w8_fp8_row(x[:1], w_f8, rs)
    ref = F.linear(x, w)
    cos = F.cosine_similarity(y_m4.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.999, f"cos={cos}"
    assert (y_m4[:1] - y_m1).abs().max().item() == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("T", [300, 512])
def test_q4_chunk_delta_prefill_matches_hf_ref(T):
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

    torch.manual_seed(3)
    dev = "cuda"
    q = torch.randn(T, 16, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(T, 16, 128, device=dev, dtype=torch.bfloat16)
    v = torch.randn(T, 32, 128, device=dev, dtype=torch.bfloat16)
    beta = torch.sigmoid(torch.randn(T, 32, device=dev))
    g = -F.softplus(torch.randn(T, 32, device=dev))
    s0 = torch.randn(1, 32, 128, 128, device=dev) * 0.05

    o_ref, s_ref = torch_chunk_gated_delta_rule(
        q[None], k[None], v[None], g=g[None], beta=beta[None],
        initial_state=s0, output_final_state=True, use_qk_l2norm_in_kernel=True,
    )
    o_fast, s_fast = _q4_chunk_delta_prefill(q, k, v, g, beta, s0)
    assert (o_ref[0].float() - o_fast.float()).abs().max().item() < 2e-3
    assert (s_ref.float() - s_fast.float()).abs().max().item() < 5e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "ggml_type,block_bytes,cpu_fn",
    [
        (GGML_Q4_K, 144, dequant_q4_k),
        (GGML_Q5_K, 176, dequant_q5_k),
        (GGML_Q6_K, 210, dequant_q6_k),
        (GGML_IQ4_XS, 136, dequant_iq4_xs),
    ],
)
def test_dequant_raw_gpu_matches_cpu(ggml_type, block_bytes, cpu_fn):
    rng = np.random.default_rng(123)
    shape = (4, 512)
    raw = rng.integers(0, 256, size=(4 * 2 * block_bytes,), dtype=np.uint8)
    # Force valid fp16 scales (avoid NaN/Inf bit patterns in random headers)
    blk = raw.reshape(-1, block_bytes)
    if ggml_type == GGML_Q6_K:
        blk[:, -2:] = np.array([0.25], dtype=np.float16).view(np.uint8)
    else:
        blk[:, 0:2] = np.array([0.25], dtype=np.float16).view(np.uint8)
        if ggml_type in (GGML_Q4_K, GGML_Q5_K):
            blk[:, 2:4] = np.array([0.125], dtype=np.float16).view(np.uint8)
    cpu_t = cpu_fn(raw, shape, device="cpu", dtype=torch.bfloat16)
    gpu_t = dequant_raw_gpu(raw, ggml_type, shape, device="cuda", dtype=torch.bfloat16).cpu()
    assert (cpu_t.float() - gpu_t.float()).abs().max().item() <= 1e-2
