"""Unified radan_engine API, Basalt auto-config, and GPU exactness smoke tests."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
import torch

from radan_engine.engine import Engine, Generation, _choose_kv_mode, _detect_family
from radan_engine.vram import VRAMBudgetError, VRAMGuard


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_minimal_gguf(path: Path, kvs: list[tuple[str, str | int]], tensors: list[tuple[str, tuple[int, ...], int]] | None = None):
    """Write a valid GGUF v3 binary header for family detection without multi-GB weights."""
    tensors = tensors or []
    parts = [b"GGUF", struct.pack("<IQQ", 3, len(tensors), len(kvs))]
    for k, v in kvs:
        parts.append(_pack_gguf_str(k))
        if isinstance(v, str):
            parts.append(struct.pack("<I", 8))
            parts.append(_pack_gguf_str(v))
        else:
            parts.append(struct.pack("<II", 4, int(v)))
    offset = 0
    for name, dims, gtype in tensors:
        parts.append(_pack_gguf_str(name))
        parts.append(struct.pack("<I", len(dims)))
        parts.append(struct.pack(f"<{len(dims)}Q", *dims))
        parts.append(struct.pack("<IQ", gtype, offset))
    raw = b"".join(parts)
    pad = (-len(raw)) % 32
    path.write_bytes(raw + b"\x00" * (pad + 64))


def test_detect_family_all_6(tmp_path: Path):
    # Directory HF families
    hf_cases = [
        ("qwen3_dir", {"model_type": "qwen3"}, "qwen3"),
        ("llama_dir", {"model_type": "llama"}, "qwen3"),
        ("gemma_dir", {"model_type": "gemma4", "text_config": {"model_type": "gemma4_text"}}, "gemma"),
        ("qwen35_dir", {"model_type": "qwen3_5"}, "qwen35"),
        ("inkling2_dir", {"model_type": "inkling2_loop", "loop_config": {"loop_count": 3}}, "inkling2"),
        ("inkling2_cfg_dir", {"model_type": "custom", "loop_config": {"loop_count": 3}}, "inkling2"),
    ]
    for sub, cfg, expected in hf_cases:
        d = tmp_path / sub
        d.mkdir()
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        fam, parsed = _detect_family(d)
        assert fam == expected
        assert parsed == cfg

    # GGUF families: Gemma 4 MoE, Ternary Bonsai 2.5 (Q2_0 / prism.hadamard), Qwen3.5 dense/Q4 GGUF
    g4 = tmp_path / "gemma4_26b.gguf"
    _write_minimal_gguf(g4, [("general.architecture", "gemma4"), ("gemma4.expert_count", 128)])
    fam_g4, meta_g4 = _detect_family(g4)
    assert fam_g4 == "gemma4_moe"
    assert meta_g4["gemma4.expert_count"] == 128

    bonsai = tmp_path / "bonsai25.gguf"
    _write_minimal_gguf(
        bonsai,
        [("general.architecture", "qwen35")],
        tensors=[("blk.0.ffn_gate.weight", (64,), 42)],  # GGML_Q2_0 = 42
    )
    fam_b, _ = _detect_family(bonsai)
    assert fam_b == "bonsai25"

    q35_gguf = tmp_path / "qwen35.gguf"
    _write_minimal_gguf(q35_gguf, [("general.architecture", "qwen35")])
    fam_q35, _ = _detect_family(q35_gguf)
    assert fam_q35 == "qwen35"


def test_choose_kv_mode_auto_and_vram(monkeypatch):
    guard = VRAMGuard(ceiling_gb=30.0, safety_gb=1.5)
    # Explicit override is always respected
    assert _choose_kv_mode("inkling2", 131072, "bf16", guard) == "bf16"
    # Dense qwen3 / gemma use BF16 dense cache
    assert _choose_kv_mode("qwen3", 32768, "auto", guard) == "bf16"
    assert _choose_kv_mode("gemma", 32768, "auto", guard) == "bf16"

    # Simulate RTX 5090 free headroom across contexts
    monkeypatch.setattr(
        "radan_engine.engine.vram_stats",
        lambda _dev=0: {"free_gb": 11.5, "total_gb": 31.82, "used_gb": 20.32, "torch_alloc_gb": 18.0, "torch_reserved_gb": 19.0},
    )
    assert _choose_kv_mode("inkling2", 4096, "auto", guard) == "bf16"
    assert _choose_kv_mode("inkling2", 32768, "auto", guard) == "bf16"
    # At 64k with 20.32 GiB used (~8.18 GiB to 28.5 ceiling) -> inkling2 fits int8 cleanly
    assert _choose_kv_mode("inkling2", 65536, "auto", guard) == "int8"
    # At 128k with only ~3.5 GiB left under 30.0 GiB ceiling -> falls back to int4
    monkeypatch.setattr(
        "radan_engine.engine.vram_stats",
        lambda _dev=0: {"free_gb": 5.32, "total_gb": 31.82, "used_gb": 26.5, "torch_alloc_gb": 24.5, "torch_reserved_gb": 25.5},
    )
    assert _choose_kv_mode("inkling2", 131072, "auto", guard) == "int4"
    assert _choose_kv_mode("bonsai25", 131072, "auto", guard) == "int4"
    assert _choose_kv_mode("gemma4_moe", 131072, "auto", guard) == "int4"


def test_vram_guard_raises_when_budget_exceeded(monkeypatch):
    monkeypatch.setattr(
        "radan_engine.vram.vram_stats",
        lambda _dev=0: {"free_gb": 2.0, "total_gb": 31.82, "used_gb": 29.82, "torch_alloc_gb": 28.0, "torch_reserved_gb": 29.0},
    )
    guard = VRAMGuard(ceiling_gb=30.0, safety_gb=1.5)
    with pytest.raises(VRAMBudgetError):
        guard.check_fit(int(1.0 * (1024 ** 3)), label="too_big")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_engine_generate_inkling2_exactness_smoke():
    """End-to-end Engine.generate exactness across draft='none', 'dspark', and 'adaptive' on synthetic Inkling2."""
    import sys

    tests_dir = str(Path(__file__).resolve().parent)
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from test_inkling2 import _make_tiny_hf_inkling, _make_tiny_mtp
    from radan_engine.dspark_mtp import Inkling2DSparkDrafter, Inkling2DSparkRunner
    from radan_engine.inkling2_decode import Inkling2LoopedDecoder

    hf = _make_tiny_hf_inkling("cuda")
    dec = Inkling2LoopedDecoder.from_hf(hf, max_context=128, kv_mode="bf16", device="cuda")
    mtp_t = _make_tiny_mtp(dec, block_size=4, markov_rank=64)
    drafter = Inkling2DSparkDrafter(dec, mtp_t, max_context=128, kv_mode="bf16", head_mode="q8", draft_sink=2, draft_window=0)
    runner = Inkling2DSparkRunner(dec, drafter)

    eng = Engine(
        model=None,
        tokenizer=None,
        dec=dec,
        family="inkling2",
        path="synthetic-inkling2",
        weights="nvfp4_mxfp8",
        draft="adaptive",
        k=3,
        native_positions=None,
        vram_guard=VRAMGuard(ceiling_gb=30.0),
        kv_mode="bf16",
    )
    eng._dspark_drafter = drafter
    eng._dspark = runner

    prompt_ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    with torch.inference_mode():
        g_plain = eng.generate(prompt_ids, max_new_tokens=16, draft="none", stop_at_eos=False)
        g_dspark = eng.generate(prompt_ids, max_new_tokens=16, draft="dspark", stop_at_eos=False)
        g_adapt = eng.generate(prompt_ids, max_new_tokens=16, draft="adaptive", stop_at_eos=False)

    assert isinstance(g_plain, Generation)
    assert len(g_plain.tokens) == 16
    assert g_dspark.tokens == g_plain.tokens
    assert g_adapt.tokens == g_plain.tokens
    assert g_adapt.info["family"] == "inkling2"
    assert g_adapt.info["kv_mode"] == "bf16"
    assert g_adapt.info["draft_mode"] == "adaptive"
    assert "vram_used_gb" in g_adapt.info and "vram_headroom_gb" in g_adapt.info
