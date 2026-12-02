"""Unit tests for radan_engine.vram."""

import pytest
import torch

from radan_engine.vram import GIB, VRAMBudgetError, VRAMGuard, estimate_kv_bytes, vram_stats


def test_estimate_kv_bytes():
    # 16 layers, 4 KV heads, head_dim=256, 1024 tokens
    b_bf16 = estimate_kv_bytes(16, 4, 256, 1024, "bf16")
    assert b_bf16 == 2 * 16 * 4 * 1024 * 512
    b_int8 = estimate_kv_bytes(16, 4, 256, 1024, "int8")
    assert b_int8 == int(2 * 16 * 4 * 1024 * (256 + 16))
    b_int4 = estimate_kv_bytes(16, 4, 256, 1024, "int4")
    assert b_int4 == int(2 * 16 * 4 * 1024 * (128 + 16))
    assert estimate_kv_bytes(8, 2, 512, 1024, "bf16", k_eq_v=True) == 8 * 2 * 1024 * 1024


def test_estimate_kv_bytes_invalid():
    with pytest.raises(ValueError):
        estimate_kv_bytes(1, 1, 128, 64, "fp4_unknown")


def test_vram_guard_check_fit_blocks_oversize(monkeypatch):
    monkeypatch.setattr(
        "radan_engine.vram.vram_stats",
        lambda device=0: {
            "free_gb": 20.0,
            "total_gb": 32.0,
            "used_gb": 12.0,
            "torch_alloc_gb": 10.0,
            "torch_reserved_gb": 11.0,
        },
    )
    g = VRAMGuard(ceiling_gb=30.0, safety_gb=1.5)
    # 17 GiB fits (12 + 17 = 29 <= 30; 17 <= 20 - 1.5 = 18.5)
    g.check_fit(int(17.0 * GIB), "ok")
    # 19 GiB fails (exceeds free - safety_gb and ceiling)
    with pytest.raises(VRAMBudgetError):
        g.check_fit(int(19.0 * GIB), "too_big")


def test_vram_guard_assert_no_spill(monkeypatch):
    monkeypatch.setattr(
        "radan_engine.vram.vram_stats",
        lambda device=0: {
            "free_gb": 1.0,
            "total_gb": 32.0,
            "used_gb": 31.0,
            "torch_alloc_gb": 30.0,
            "torch_reserved_gb": 30.5,
        },
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    g = VRAMGuard(ceiling_gb=30.0, safety_gb=1.5)
    with pytest.raises(VRAMBudgetError):
        g.assert_no_spill("overshoot", quiet=True)


def test_live_vram_stats():
    st = vram_stats(0)
    assert set(st.keys()) == {"free_gb", "total_gb", "used_gb", "torch_alloc_gb", "torch_reserved_gb"}
    if torch.cuda.is_available():
        assert st["total_gb"] > 0
        assert st["free_gb"] <= st["total_gb"]
