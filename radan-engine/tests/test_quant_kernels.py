"""Tests for radan_engine.gguf_loader and Triton quantized linear kernels (w4_q40, w2_bonsai)."""

import struct
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from radan_engine.gguf_loader import (
    GGML_BF16,
    GGML_F32,
    GGML_Q2_0,
    GGML_Q4_0,
    GGML_Q6_K,
    GGUFFile,
    dequant_q2_0,
    dequant_q4_0,
    dequant_q6_k,
    dequant_q6_k_rows,
    unpack_q2_0_blocks,
    unpack_q4_0_blocks,
    unpack_q6_k_blocks,
)
from radan_engine.kernels import (
    add_rms_norm_f32,
    add_rms_norm_scale_f32,
    add_rms_norm_triple_f32,
    dequant_q2_0_rows,
    embed_q6_k,
    fwht_1024,
    q2_0_dequantize,
    q4_0_dequantize,
    rms_norm_f32,
    w2_bonsai,
    w4_q40,
    w6_q6k,
)
from radan_engine.kv import _rotation


def _write_test_gguf(path: Path, tensors: list[tuple[str, tuple[int, ...], int, bytes]], meta: dict):
    """Write a minimal GGUF v3 file with given tensors (shape in PyTorch order)."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, v in meta.items():
        kb = k.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        if isinstance(v, int):
            buf += struct.pack("<II", 4, v)
        elif isinstance(v, str):
            vb = v.encode("utf-8")
            buf += struct.pack("<IQ", 8, len(vb)) + vb
    data_chunks = []
    offset = 0
    for name, shape, gtype, raw in tensors:
        nb = name.encode("utf-8")
        dims = tuple(reversed(shape))
        buf += struct.pack("<Q", len(nb)) + nb
        buf += struct.pack("<I", len(dims))
        buf += struct.pack(f"<{len(dims)}Q", *dims)
        buf += struct.pack("<IQ", gtype, offset)
        pad = (-len(raw)) % 32
        data_chunks.append(raw + b"\x00" * pad)
        offset += len(raw) + pad
    pad_hdr = (-len(buf)) % 32
    buf += b"\x00" * pad_hdr
    path.write_bytes(bytes(buf) + b"".join(data_chunks))


def test_gguf_roundtrip_and_q6k():
    rng = np.random.default_rng(42)
    f32 = rng.standard_normal((16, 64), dtype=np.float32)
    bf16_u16 = (f32.view(np.uint32) >> 16).astype(np.uint16)

    # Synthetic Q6_K: 4 rows x 256 cols -> 4 blocks x 210 bytes
    q6_raw = rng.integers(0, 256, size=(4, 210), dtype=np.uint8)
    # set valid fp16 scales at bytes 208:210
    q6_raw[:, 208:210] = np.array([0.05], dtype=np.float16).view(np.uint8)
    q6_bytes = q6_raw.tobytes()

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test.gguf"
        _write_test_gguf(
            p,
            [
                ("w_f32", (16, 64), GGML_F32, f32.tobytes()),
                ("w_bf16", (16, 64), GGML_BF16, bf16_u16.tobytes()),
                ("emb_q6k", (4, 256), GGML_Q6_K, q6_bytes),
            ],
            {"general.architecture": "qwen35", "general.alignment": 32},
        )
        with GGUFFile(p) as gf:
            assert gf.meta["general.architecture"] == "qwen35"
            assert torch.allclose(gf.read_tensor("w_f32"), torch.from_numpy(f32))
            assert gf.read_tensor("w_bf16").dtype == torch.bfloat16
            full = dequant_q6_k(gf.read_raw("emb_q6k"), (4, 256), dtype=torch.float32)
            rows = dequant_q6_k_rows(gf, "emb_q6k", torch.tensor([3, 1]), dtype=torch.float32)
            assert torch.allclose(rows[0], full[3])
            assert torch.allclose(rows[1], full[1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("M", [1, 4, 9])
@pytest.mark.parametrize("N,K", [(256, 704), (512, 2816)])
def test_w4_q40_matches_reference(M, N, K):
    torch.manual_seed(0)
    rng = np.random.default_rng(1)
    nb = N * (K // 32)
    d_f16 = (rng.uniform(0.01, 0.2, size=(N, K // 32))).astype(np.float16)
    qs = rng.integers(0, 256, size=(N, K // 32, 16), dtype=np.uint8)
    raw = np.concatenate([d_f16.view(np.uint8).reshape(N, K // 32, 2), qs], axis=-1).reshape(-1)

    w_ref = dequant_q4_0(raw, (N, K), device="cuda", dtype=torch.float32)
    qp, sc = unpack_q4_0_blocks(raw, (N, K), device="cuda")
    assert torch.allclose(q4_0_dequantize(qp, sc, torch.float32), w_ref)

    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    y_ref = (x.float() @ w_ref.t()).to(torch.bfloat16)
    y_tri = w4_q40(x, qp, sc)
    rel = (y_tri.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6)
    assert rel < 5e-3, f"w4_q40 M={M} N={N} K={K} rel={rel.item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("M", [1, 4, 9])
@pytest.mark.parametrize("N,K", [(256, 704 + 64), (512, 5120)])
def test_w2_bonsai_matches_reference(M, N, K):
    torch.manual_seed(0)
    rng = np.random.default_rng(2)
    d_f16 = (rng.uniform(0.01, 0.2, size=(N, K // 64))).astype(np.float16)
    qs = rng.integers(0, 256, size=(N, K // 64, 16), dtype=np.uint8)
    raw = np.concatenate([d_f16.view(np.uint8).reshape(N, K // 64, 2), qs], axis=-1).reshape(-1)

    w_ref = dequant_q2_0(raw, (N, K), device="cuda", dtype=torch.float32)
    qp, sc = unpack_q2_0_blocks(raw, (N, K), device="cuda")
    assert torch.allclose(q2_0_dequantize(qp, sc, torch.float32), w_ref)

    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    y_ref = (x.float() @ w_ref.t()).to(torch.bfloat16)
    y_tri = w2_bonsai(x, qp, sc)
    rel = (y_tri.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6)
    assert rel < 5e-3, f"w2_bonsai M={M} N={N} K={K} rel={rel.item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("inverse", [False, True])
def test_fwht_1024_matches_sylvester(inverse):
    torch.manual_seed(7)
    # _rotation(1024) generates diag(s) @ H / sqrt(1024), so H / sqrt(1024) is _rotation with signs=1
    h = torch.ones(1, 1, device="cuda", dtype=torch.float32)
    while h.shape[0] < 1024:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    h = h / 32.0
    signs = (torch.randint(0, 2, (5120,), device="cuda") * 2 - 1).float()
    x = torch.randn(3, 5120, device="cuda", dtype=torch.bfloat16)
    y_tri = fwht_1024(x, signs=signs, inverse=inverse)

    xf = x.float()
    if not inverse:
        xf = xf * signs
    y_ref = (xf.view(3, 5, 1024) @ h).view(3, 5120)
    if inverse:
        y_ref = y_ref * signs
    rel = (y_tri.float() - y_ref).norm() / y_ref.norm()
    assert rel < 5e-3, f"fwht_1024 inverse={inverse} rel={rel.item()}"
    # Round-trip check: forward then inverse recovers x
    rt = fwht_1024(fwht_1024(x, signs=signs, inverse=False), signs=signs, inverse=True)
    assert (rt.float() - x.float()).norm() / x.float().norm() < 5e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dequant_q2_0_rows():
    rng = np.random.default_rng(9)
    V, K = 32, 512
    d_f16 = rng.uniform(0.01, 0.2, size=(V, K // 64)).astype(np.float16)
    qs = rng.integers(0, 256, size=(V, K // 64, 16), dtype=np.uint8)
    raw = np.concatenate([d_f16.view(np.uint8).reshape(V, K // 64, 2), qs], axis=-1).reshape(-1)
    w_ref = dequant_q2_0(raw, (V, K), device="cuda", dtype=torch.bfloat16)
    qp, sc = unpack_q2_0_blocks(raw, (V, K), device="cuda")
    ids = torch.tensor([5, 0, 31, 12], device="cuda", dtype=torch.long)
    assert torch.allclose(dequant_q2_0_rows(qp, sc, ids), w_ref[ids])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("M", [1, 4, 7, 16, 20])
def test_embed_q6_k_and_w6_q6k_exactness(M):
    rng = np.random.default_rng(17 + M)
    N, K = 512, 2816
    nb = K // 256
    ql = rng.integers(0, 256, size=(N, nb, 128), dtype=np.uint8)
    qh = rng.integers(0, 256, size=(N, nb, 64), dtype=np.uint8)
    sc = rng.integers(-64, 64, size=(N, nb, 16), dtype=np.int8).view(np.uint8)
    d_f16 = rng.uniform(0.005, 0.05, size=(N, nb, 1)).astype(np.float16).view(np.uint8)
    raw = np.concatenate([ql, qh, sc, d_f16], axis=-1).reshape(-1)

    w_ref_f32 = dequant_q6_k(raw, (N, K), device="cuda", dtype=torch.float32)
    w_ref = w_ref_f32.to(torch.bfloat16)
    ql_t, qh_t, sc_t, d_t = unpack_q6_k_blocks(raw, (N, K), device="cuda")

    ids = torch.tensor([3, 127, 0, 511], device="cuda", dtype=torch.long)
    emb_tri = embed_q6_k(ids, ql_t, qh_t, sc_t, d_t, scale=K ** 0.5)
    emb_ref = (w_ref_f32[ids] * (K ** 0.5)).to(torch.bfloat16)
    rel_emb = (emb_tri.float() - emb_ref.float()).norm() / emb_ref.float().norm()
    assert rel_emb < 1e-2, f"embed_q6_k rel={rel_emb.item()}"

    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    y_tri = w6_q6k(x, ql_t, qh_t, sc_t, d_t)
    y_ref = torch.nn.functional.linear(x, w_ref)
    rel = (y_tri.float() - y_ref.float()).norm() / y_ref.float().norm()
    assert rel < 1e-2, f"w6_q6k M={M} rel={rel.item()}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("D", [256, 1024, 2816])
@pytest.mark.parametrize("M", [1, 5, 7])
def test_triton_rms_norm_f32_exactness(D, M):
    torch.manual_seed(42 + D + M)
    eps = 1e-6
    h = torch.randn(M, D, device="cuda", dtype=torch.bfloat16) * 2.0
    a = torch.randn(M, D, device="cuda", dtype=torch.bfloat16) * 2.0
    wp = torch.rand(D, device="cuda", dtype=torch.float32) * 3.0 + 0.5
    wa = torch.rand(D, device="cuda", dtype=torch.float32) * 3.0 + 0.5
    wb = torch.rand(D, device="cuda", dtype=torch.float32) * 3.0 + 0.5
    sc = torch.tensor([0.125], device="cuda", dtype=torch.bfloat16)

    def _ref(x, w):
        xf = x.float()
        y = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)
        if w is not None:
            y = y * w.float()
        return y.type_as(x)

    y_rn = rms_norm_f32(h, wp, eps)
    assert (y_rn.float() - _ref(h, wp).float()).abs().max() <= 2e-2

    h2_t, xn_t = add_rms_norm_f32(h, a, wp, wa, eps)
    h2_r = h + _ref(a, wp)
    xn_r = _ref(h2_r, wa)
    assert (h2_t.float() - h2_r.float()).abs().max() <= 2e-2
    assert (xn_t.float() - xn_r.float()).abs().max() <= 2e-2

    h2_3, xa_3, xb_3, xu_3 = add_rms_norm_triple_f32(h, a, wp, wa, wb, eps)
    assert (h2_3.float() - h2_r.float()).abs().max() <= 2e-2
    assert (xa_3.float() - _ref(h2_r, wa).float()).abs().max() <= 2e-2
    assert (xb_3.float() - _ref(h2_r, wb).float()).abs().max() <= 2e-2
    assert (xu_3.float() - _ref(h2_r, None).float()).abs().max() <= 2e-2

    hs_t = add_rms_norm_scale_f32(h, a, wp, sc, eps)
    hs_r = (h + _ref(a, wp)) * sc
    assert (hs_t.float() - hs_r.float()).abs().max() <= 2e-2


def _pack_e2m1_ref(vals: torch.Tensor) -> torch.Tensor:
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=vals.device)
    mag = (vals.abs()[..., None] == grid).float().argmax(-1)
    codes = (mag | ((vals < 0).long() << 3)).to(torch.uint8)
    return codes[:, 0::2] | (codes[:, 1::2] << 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("M", [1, 5, 64])
def test_w4_nvfp4_swiglu_and_w8_fp8(M):
    from radan_engine.kernels import w4_nvfp4, w4_nvfp4_swiglu, w8_fp8

    torch.manual_seed(11 + M)
    N, K = 64, 256
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.25

    def make_nvfp4(rows):
        vals = grid[torch.randint(0, 8, (rows, K), device="cuda")] * torch.where(
            torch.rand(rows, K, device="cuda") < 0.5, -1.0, 1.0
        )
        vals[vals == 0] = 0.0
        w_u8 = _pack_e2m1_ref(vals).contiguous()
        sc = (torch.rand((rows, K // 16), device="cuda") * 2.0 + 0.25).to(torch.float8_e4m3fn)
        s2 = torch.tensor(0.015, device="cuda", dtype=torch.float32)
        w_ref = (vals.view(rows, K // 16, 16) * sc.float()[..., None]).view(rows, K) * s2
        return w_u8, sc, s2, w_ref.to(torch.bfloat16)

    gw, gs, gs2, g_ref = make_nvfp4(N)
    uw, us, us2, u_ref = make_nvfp4(N)

    y_nv = w4_nvfp4(x, gw, gs, gs2)
    ref_nv = torch.nn.functional.linear(x, g_ref)
    assert (y_nv.float() - ref_nv.float()).norm() / ref_nv.float().norm() < 5e-3

    y_sw = w4_nvfp4_swiglu(x, gw, gs, gs2, uw, us, us2)
    ref_sw = torch.nn.functional.silu(torch.nn.functional.linear(x, g_ref)) * torch.nn.functional.linear(x, u_ref)
    assert (y_sw.float() - ref_sw.float()).norm() / ref_sw.float().norm() < 1e-2

    wf8 = (torch.randn((N, K), device="cuda") * 4.0).to(torch.float8_e4m3fn)
    ws = torch.tensor(0.02, device="cuda", dtype=torch.float32)
    y_fp8 = w8_fp8(x, wf8, ws)
    ref_fp8 = torch.nn.functional.linear(x, (wf8.float() * ws).to(torch.bfloat16))
    tol_fp8 = 5e-3 if M <= 16 else 5e-2
    assert (y_fp8.float() - ref_fp8.float()).norm() / ref_fp8.float().norm() < tol_fp8
    if M == 5:
        assert (y_fp8[0] - w8_fp8(x[:1], wf8, ws)[0]).abs().max() <= 1e-3
        assert (y_nv[0] - w4_nvfp4(x[:1], gw, gs, gs2)[0]).abs().max() <= 1e-3
        assert (y_sw[0] - w4_nvfp4_swiglu(x[:1], gw, gs, gs2, uw, us, us2)[0]).abs().max() <= 1e-3
