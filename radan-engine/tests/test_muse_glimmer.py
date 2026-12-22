"""Unit tests for Muse Glimmer 1.5 kernels, DFlash-2 modules, model discovery, and planner integration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radan_engine.dflash2 import _dflash2_selector_greedy_walk_kern, _grouped_conv
from radan_engine.kernels import (
    _quantize_row_e2m1_block16,
    nvfp4_embed_lookup,
    qk_norm_rope_f32,
    sandwich_add_rms_norm_f32,
    w4_nvfp4,
    w4_nvfp4_row_s2,
    w4a4_nvfp4,
)
from radan_engine.models import ModelEntry, _pair_assistants
from radan_engine.muse_glimmer_decode import _dequant_nvfp4_ref
from radan_engine.planner import get_optimal_profile, get_supported_levers, plan_model_run


def _make_nvfp4(n: int, k: int, seed: int = 0, device: str = "cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((n, k), generator=g, device=device, dtype=torch.bfloat16) * 0.2
    s2_scalar = torch.clamp(x.abs().amax().to(torch.float32) / (6.0 * 448.0), min=1e-12)
    w_u8, sc_f8, _ = _quantize_row_e2m1_block16(x, static_s2=s2_scalar)
    return w_u8, sc_f8, s2_scalar


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_w4_nvfp4_splitk_parity():
    w, sc, s2 = _make_nvfp4(6656, 4096, seed=1)
    w_ref = _dequant_nvfp4_ref(w, sc, s2, dtype=torch.float32)
    for m in (1, 8, 16):
        x = torch.randn((m, 4096), device="cuda", dtype=torch.bfloat16)
        y = w4_nvfp4(x, w, sc, s2).float()
        y_ref = x.float() @ w_ref.T
        diff = (y - y_ref).abs().max().item()
        rel = diff / (y_ref.abs().max().item() + 1e-6)
        assert rel < 0.02, f"m={m} max diff={diff:.4f} rel={rel:.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_w4_nvfp4_row_s2_multi_segment():
    segs = [128, 64, 64, 128]
    K = 4096
    ws, scs, s2s = [], [], []
    refs = []
    for i, n in enumerate(segs):
        w, sc, s2 = _make_nvfp4(n, K, seed=10 + i)
        ws.append(w)
        scs.append(sc)
        s2s.append(s2.expand(n))
        refs.append(_dequant_nvfp4_ref(w, sc, s2, dtype=torch.float32))
    w_cat = torch.cat(ws, dim=0).contiguous()
    sc_cat = torch.cat(scs, dim=0).contiguous()
    row_s2 = torch.cat(s2s, dim=0).contiguous()
    w_ref = torch.cat(refs, dim=0)

    for m in (1, 16, 64):
        x = torch.randn((m, K), device="cuda", dtype=torch.bfloat16)
        y = w4_nvfp4_row_s2(x, w_cat, sc_cat, row_s2).float()
        y_ref = x.float() @ w_ref.T
        rel = (y - y_ref).abs().max().item() / (y_ref.abs().max().item() + 1e-6)
        assert rel < 0.025, f"m={m} rel={rel:.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_w4a4_nvfp4_prefill_accuracy():
    w, sc, s2 = _make_nvfp4(256, 1024, seed=42)
    w_ref = _dequant_nvfp4_ref(w, sc, s2, dtype=torch.float32)
    x = torch.randn((128, 1024), device="cuda", dtype=torch.bfloat16)
    y = w4a4_nvfp4(x, w, sc, s2).float()
    y_ref = x.float() @ w_ref.T
    cos = F.cosine_similarity(y.flatten(), y_ref.flatten(), dim=0).item()
    assert cos > 0.99, f"W4A4 cosine similarity too low: {cos:.5f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nvfp4_embed_lookup_norm():
    w, sc, s2 = _make_nvfp4(128, 512, seed=7)
    w_ref = _dequant_nvfp4_ref(w, sc, s2, dtype=torch.float32)
    ids = torch.tensor([0, 5, 17, 127], device="cuda", dtype=torch.long)

    raw = nvfp4_embed_lookup(ids, w, sc, s2, apply_norm=False).float()
    ref_raw = w_ref[ids]
    assert (raw - ref_raw).abs().max().item() < 0.02

    nrm = nvfp4_embed_lookup(ids, w, sc, s2, apply_norm=True, eps=1e-5).float()
    ref_nrm = ref_raw * torch.rsqrt(ref_raw.pow(2).mean(-1, keepdim=True) + 1e-5)
    assert (nrm - ref_nrm).abs().max().item() < 0.02


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_sandwich_norm_dual_eps():
    D = 512
    h = torch.randn((4, D), device="cuda", dtype=torch.bfloat16)
    a = torch.randn((4, D), device="cuda", dtype=torch.bfloat16)
    wp = (torch.randn(D, device="cuda", dtype=torch.float32) * 0.1) + 1.0
    wn = (torch.randn(D, device="cuda", dtype=torch.float32) * 0.1) + 1.0
    h2, xn = sandwich_add_rms_norm_f32(h, a, wp, wn, eps_post=1e-8, eps_next=1e-5)

    af = a.float()
    an = (af * torch.rsqrt(af.pow(2).mean(-1, keepdim=True) + 1e-8) * wp).to(torch.bfloat16)
    h2_ref = (h.float() + an.float()).to(torch.bfloat16)
    h2f = h2_ref.float()
    xn_ref = (h2f * torch.rsqrt(h2f.pow(2).mean(-1, keepdim=True) + 1e-5) * wn).to(torch.bfloat16)

    assert (h2.float() - h2_ref.float()).abs().max().item() < 0.02
    assert (xn.float() - xn_ref.float()).abs().max().item() < 0.02


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_qk_norm_rope_f32_parity():
    T, NH, NKV, HD = 4, 8, 2, 128
    q = torch.randn((T, NH, HD), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((T, NKV, HD), device="cuda", dtype=torch.bfloat16)
    pos = torch.tensor([10, 11, 12, 13], device="cuda", dtype=torch.long)
    freqs = torch.randn((32, HD // 2), device="cuda", dtype=torch.float32)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = torch.cos(emb).to(torch.bfloat16)
    sin = torch.sin(emb).to(torch.bfloat16)

    qo, ko = qk_norm_rope_f32(q, k, pos, cos, sin, q_scale=3.87, eps=1e-5)
    # Reference
    qf = q.float()
    qf = qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + 1e-5) * 3.87
    c = cos[pos].float()[:, None, :]
    s = sin[pos].float()[:, None, :]
    q_rot = qf * c + torch.cat([-qf[..., HD // 2:], qf[..., : HD // 2]], dim=-1) * s
    q_ref = q_rot.transpose(0, 1)
    assert (qo.float() - q_ref).abs().max().item() < 0.05


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dflash2_grouped_conv_parity():
    B, NG, GS = 16, 8, 16
    D = NG * GS
    x = torch.randn((B, D), device="cuda", dtype=torch.bfloat16)
    delta = torch.randn((B, 2, NG), device="cuda", dtype=torch.bfloat16)
    base = torch.randn((2, D), device="cuda", dtype=torch.bfloat16)
    out = _grouped_conv(x, delta, base, NG, GS).float()

    blocks = x.float().view(B, NG, GS)
    coeff = base.float().view(1, 2, NG, GS) + delta.float().unsqueeze(-1)
    ref = coeff[:, 0] * blocks
    shifted = F.pad(blocks[:-1], (0, 0, 0, 0, 1, 0))
    ref += coeff[:, 1] * shifted
    ref = ref.view(B, D)
    assert (out - ref.to(torch.bfloat16).float()).abs().max().item() < 0.02


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dflash2_selector_walk_parity():
    STEPS, TOP_K, RANK, V = 15, 16, 256, 512
    cand_ids = torch.randint(0, V, (STEPS, TOP_K), device="cuda", dtype=torch.long)
    unary = torch.randn((STEPS, TOP_K), device="cuda", dtype=torch.bfloat16)
    h_proj = torch.randn((STEPS, RANK), device="cuda", dtype=torch.bfloat16)
    pred_cb = torch.randn((V, RANK), device="cuda", dtype=torch.bfloat16) * 0.1
    succ_cb = torch.randn((V, RANK), device="cuda", dtype=torch.bfloat16) * 0.1
    anchor = torch.tensor([7], device="cuda", dtype=torch.long)
    out = torch.empty(STEPS, device="cuda", dtype=torch.long)

    _dflash2_selector_greedy_walk_kern[(1,)](
        cand_ids, unary, h_proj, pred_cb, succ_cb, anchor, out,
        STEPS, TOP_K, RANK, BLOCK_K=16, BLOCK_R=256, num_warps=4,
    )

    # Reference sequential greedy walk
    prev = int(anchor.item())
    ref = []
    for s in range(STEPS):
        vec = h_proj[s].float() * pred_cb[prev].float()
        scores = unary[s].float() + (succ_cb[cand_ids[s]].float() @ vec)
        idx = int(scores.argmax().item())
        prev = int(cand_ids[s, idx].item())
        ref.append(prev)
    assert out.tolist() == ref


def test_models_assistant_pairing_and_planner():
    ent = ModelEntry(
        id="meta-models/Muse-Glimmer-1.5-30B-NVFP4",
        name="Muse-Glimmer-1.5-30B-NVFP4",
        path=r"G:\models\meta-models\Muse-Glimmer-1.5-30B-NVFP4",
        family="muse_glimmer",
        format="nvfp4",
        size_gb=17.43,
    )
    asst = Path(r"G:\models\meta-models\Muse-Glimmer-1.5-30B-NVFP4-assistant")
    _pair_assistants([ent], [asst])
    assert ent.assistant_path == str(asst)

    levers = get_supported_levers(ent)
    assert "dflash2" in levers["draft_options"]
    assert levers["k_max"] == 15

    prof = get_optimal_profile(ent, hardware={"vram_total_gb": 31.8, "ram_total_gb": 64.0, "ram_available_gb": 48.0})
    assert prof["config"]["draft"] == "dflash2"
    assert prof["config"]["max_context"] == 131072

    plan = plan_model_run(
        ent,
        prof["config"],
        hardware={"vram_total_gb": 31.8, "vram_other_gb": 0.5, "ram_total_gb": 64.0, "ram_available_gb": 48.0},
    )
    assert plan["fit"]["level"] == "fits"
    assert plan["memory"]["weights_vram_gb"] == 16.2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sm120_nvfp4_gemv_parity():
    from radan_engine.cuda_jit import has_sm120_jit
    if not has_sm120_jit():
        pytest.skip("requires sm_120a NVRTC JIT")
    from radan_engine.sm120_nvfp4 import nvfp4_gemv_sm120

    torch.manual_seed(0)
    N, K = 512, 1024
    w = torch.randint(0, 256, (N, K // 2), device="cuda", dtype=torch.uint8)
    sc = (torch.rand((N, K // 16), device="cuda") * 0.4 + 0.05).to(torch.float8_e4m3fn)
    s2 = torch.tensor(0.25, device="cuda", dtype=torch.float32)
    w_ref = _dequant_nvfp4_ref(w, sc, s2, dtype=torch.float32)
    x = torch.randn((1, K), device="cuda", dtype=torch.bfloat16)
    y_ref = (x.float() @ w_ref.t()).to(torch.bfloat16)
    for var in ("t16", "t64", "v2"):
        y = nvfp4_gemv_sm120(x, w, sc, s2, variant=var)
        assert (y.float() - y_ref.float()).abs().max().item() <= 0.125, f"sm120 {var} parity failed"

