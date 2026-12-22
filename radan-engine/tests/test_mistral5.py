"""Unit & parity tests for Mistral 5 Nano 95B support in radan_engine.

Covers:
  1. MXFP8 (`pack_bf16_to_mxfp8` + `w8_mxfp8` Triton decode & cuBLASLt BlockWise1x32 prefill) parity.
  2. MXFP4 (`pack_bf16_to_mxfp4` + `w4_mxfp4`) parity.
  3. Zero-dependency `TekkenTokenizer` encode/decode/special-tokens/chat-template.
  4. Synthetic full-architecture `Mistral5Decoder` (pattern `"M-*E"`, 3-stream wide residual,
     GDP 3-step Householder, SDSA 4-head indexer with both `topk < seq_len` and `topk >= seq_len`,
     Shortcut Latent MoE + shared expert, dense MLP, MTP-3 block):
       - `TieredExpertStore` all-VRAM vs 50%-VRAM (forced LRU cache misses) exact parity.
       - `Mistral5MTPRunner(mtp_depth=3)` vs plain `Mistral5Decoder.generate()` 0 mismatches.
  5. `scan_models` + `recommend_config` + `plan_config` recognition of Mistral 5 Nano 95B.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest
import torch

from radan_engine.mistral5_decode import (
    Mistral5Decoder,
    Mistral5MTPRunner,
    TieredExpertStore,
)
from radan_engine.models import scan_models
from radan_engine.mx_kernels import (
    dequant_mxfp4_ref,
    dequant_mxfp8_ref,
    pack_bf16_to_mxfp4,
    pack_bf16_to_mxfp8,
    w4_mxfp4,
    w8_mxfp8,
)
from radan_engine.planner import plan_model_run, recommend_config
from radan_engine.tekken import TekkenTokenizer


def _build_synthetic_mistral5(
    device: str = "cpu",
    slots_per_layer: int | None = None,
    idx_topk: int = 4,
    seed: int = 42,
) -> Mistral5Decoder:
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = torch.device(device)

    def _randn(*shape, scale=0.05, dtype=torch.bfloat16):
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(device=dev, dtype=dtype)

    D = 128
    FF = 128
    V = 256
    N_HEAD = 4
    HD = 128
    GDP_H = 2
    GDP_K = 128
    GDP_V = 64
    GDP_N = 3
    GDP_CONV = 4
    IDX_H = 4
    IDX_D = 128
    N_EXP = 8
    TOP_K = 2
    LAT = 64
    FF_EXP = 128

    cfg = {
        "dim": D,
        "n_heads": N_HEAD,
        "head_dim": HD,
        "hidden_dim": FF,
        "norm_eps": 1e-5,
        "vocab_size": V,
        "squared_relu_tanh_clamp_scale": 16.0,
        "hybrid_layer_pattern": "M-*E",
        "moe": {
            "num_experts": N_EXP,
            "num_experts_per_tok": TOP_K,
            "routed_scale": 3.16,
            "expert_latent_dim": LAT,
            "expert_hidden_dim": FF_EXP,
        },
        "gdp": {
            "n_qk_heads": GDP_H,
            "n_v_heads": GDP_H,
            "qk_head_dim": GDP_K,
            "v_head_dim": GDP_V,
            "num_householder": GDP_N,
            "conv_kernel_size": GDP_CONV,
        },
        "dsa": {
            "n_heads": IDX_H,
            "head_dim": IDX_D,
            "topk": idx_topk,
            "norm_eps": 1e-6,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"init": 0.999, "max_forget": 0.1},
            }
        },
        "mtp": {"n_layers": 1, "depth": 3},
    }

    def _mx(rows, cols):
        return pack_bf16_to_mxfp8(_randn(rows, cols), build_swiz=(dev.type == "cuda"))

    def _sdsa():
        qkv_w, qkv_s, qkv_sw = _mx(N_HEAD * HD + 2 * HD, D)
        out_w, out_s, out_sw = _mx(D, N_HEAD * HD)
        iq_w, iq_s, iq_sw = _mx(IDX_H * IDX_D, D)
        return {
            "qkv_w": qkv_w, "qkv_s": qkv_s, "qkv_swiz": qkv_sw,
            "out_w": out_w, "out_s": out_s, "out_swiz": out_sw,
            "idx_q_w": iq_w, "idx_q_s": iq_s, "idx_q_swiz": iq_sw,
            "idx_kw": _randn(IDX_D + IDX_H, D),
            "idx_q_norm": torch.ones(D, device=dev, dtype=torch.float32),
            "idx_q_norm_b": torch.zeros(D, device=dev, dtype=torch.float32),
            "idx_k_norm": torch.ones(IDX_D, device=dev, dtype=torch.float32),
            "idx_k_norm_b": torch.zeros(IDX_D, device=dev, dtype=torch.float32),
        }

    def _moe(exp_layer_idx: int, wide: bool):
        su_w, su_s, su_sw = _mx(FF_EXP, D)
        sd_w, sd_s, sd_sw = _mx(D, FF_EXP)
        d = {
            "expert_layer_idx": exp_layer_idx,
            "moe_norm": torch.ones(D, device=dev, dtype=torch.float32),
            "router": _randn(N_EXP, D, scale=0.2),
            "router_bias": torch.zeros(N_EXP, device=dev, dtype=torch.float32),
            "lat_down": _randn(LAT, D),
            "lat_norm": torch.ones(LAT, device=dev, dtype=torch.float32),
            "lat_up": _randn(D, LAT),
            "sh_up_w": su_w, "sh_up_s": su_s, "sh_up_swiz": su_sw,
            "sh_down_w": sd_w, "sh_down_s": sd_s, "sh_down_swiz": sd_sw,
        }
        if wide:
            d["moe_read"] = torch.zeros(3, device=dev, dtype=torch.float32)
        return d

    def _pack_experts():
        w1s, w1sc, w2s, w2sc = [], [], [], []
        for _ in range(N_EXP):
            a, a_s = pack_bf16_to_mxfp4(_randn(FF_EXP, LAT, dtype=torch.float32))
            b, b_s = pack_bf16_to_mxfp4(_randn(LAT, FF_EXP, dtype=torch.float32))
            w1s.append(a)
            w1sc.append(a_s)
            w2s.append(b)
            w2sc.append(b_s)
        return torch.stack(w1s), torch.stack(w1sc), torch.stack(w2s), torch.stack(w2sc)

    store = TieredExpertStore(2, N_EXP, FF_EXP, LAT, slots_per_layer=slots_per_layer, device=dev)

    conv_cols = GDP_H * GDP_K + GDP_H * GDP_N * GDP_K + GDP_H * GDP_N * GDP_V
    gi_w, gi_s, gi_sw = _mx(conv_cols + GDP_H * GDP_V, D)
    go_w, go_s, go_sw = _mx(D, GDP_H * GDP_V)
    b_gdp = {
        "kind": "gdp",
        "state_idx": 0,
        "attn_norm": torch.ones(D, device=dev, dtype=torch.float32),
        "attn_read": torch.zeros(3, device=dev, dtype=torch.float32),
        "attn_write": torch.zeros(3, device=dev, dtype=torch.float32),
        "attn_retain": torch.full((3,), 2.0, device=dev, dtype=torch.float32),
        "gdp_in_w": gi_w, "gdp_in_s": gi_s, "gdp_in_swiz": gi_sw,
        "gdp_out_w": go_w, "gdp_out_s": go_s, "gdp_out_swiz": go_sw,
        "gdp_ab": _randn(GDP_H * (1 + GDP_N), D, scale=0.1),
        "gdp_conv": _randn(conv_cols, GDP_CONV, scale=0.1, dtype=torch.float32),
        "gdp_a_log": torch.full((GDP_H,), -1.0, device=dev, dtype=torch.float32),
        "gdp_dt_bias": torch.zeros(GDP_H, device=dev, dtype=torch.float32),
        "gdp_norm": torch.ones(GDP_H * GDP_V, device=dev, dtype=torch.float32),
    }

    up_w, up_s, up_sw = _mx(FF, D)
    dn_w, dn_s, dn_sw = _mx(D, FF)
    b_mlp = {
        "kind": "mlp",
        "ffn_norm": torch.ones(D, device=dev, dtype=torch.float32),
        "ffn_read": torch.zeros(3, device=dev, dtype=torch.float32),
        "ffn_write": torch.zeros(3, device=dev, dtype=torch.float32),
        "ffn_retain": torch.full((3,), 2.0, device=dev, dtype=torch.float32),
        "up_w": up_w, "up_s": up_s, "up_swiz": up_sw,
        "down_w": dn_w, "down_s": dn_s, "down_swiz": dn_sw,
    }

    b_sdsa = {
        "kind": "sdsa",
        "state_idx": 0,
        "attn_norm": torch.ones(D, device=dev, dtype=torch.float32),
        "attn_read": torch.zeros(3, device=dev, dtype=torch.float32),
        "attn_write": torch.zeros(3, device=dev, dtype=torch.float32),
        "attn_retain": torch.full((3,), 2.0, device=dev, dtype=torch.float32),
        "ffn_norm": torch.ones(D, device=dev, dtype=torch.float32),
        "ffn_read": torch.zeros(3, device=dev, dtype=torch.float32),
        "ffn_write": torch.zeros(3, device=dev, dtype=torch.float32),
        "ffn_retain": torch.full((3,), 2.0, device=dev, dtype=torch.float32),
        "sdsa": _sdsa(),
        "moe": _moe(0, wide=True),
    }
    store.set_layer_experts(0, *_pack_experts())

    eh_w, eh_s, eh_sw = _mx(D, 2 * D)
    mtp_blk = {
        "enorm": torch.ones(D, device=dev, dtype=torch.float32),
        "hnorm": torch.ones(D, device=dev, dtype=torch.float32),
        "norm": torch.ones(D, device=dev, dtype=torch.float32),
        "eh_w": eh_w, "eh_s": eh_s, "eh_swiz": eh_sw,
        "attn_norm": torch.ones(D, device=dev, dtype=torch.float32),
        "ffn_norm": torch.ones(D, device=dev, dtype=torch.float32),
        "sdsa": _sdsa(),
        "moe": _moe(1, wide=False),
    }
    store.set_layer_experts(1, *_pack_experts())

    embed = _randn(V, D, scale=0.2)
    lm_head = _mx(V, D)
    out_norm = torch.ones(D, device=dev, dtype=torch.float32)
    readout = torch.zeros(3, device=dev, dtype=torch.float32)
    return Mistral5Decoder(
        [b_gdp, b_mlp, b_sdsa], store, embed, lm_head, out_norm, readout, cfg,
        mtp_block=mtp_blk, max_len=256, device=dev,
    )


def test_mxfp8_and_mxfp4_kernel_parity():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    w = torch.randn((256, 256), device=device, dtype=torch.bfloat16) * 0.2

    w_f8, sc_f8, sw_f8 = pack_bf16_to_mxfp8(w, build_swiz=(device == "cuda"))
    w8_ref = dequant_mxfp8_ref(w_f8, sc_f8, dtype=torch.float32)
    for m in (1, 8, 32, 64):
        x = torch.randn((m, 256), device=device, dtype=torch.bfloat16)
        y = w8_mxfp8(x, w_f8, sc_f8, sw_f8, out_dtype=torch.float32)
        y_ref = x.float() @ w8_ref.t()
        rel = (y - y_ref).abs().max() / y_ref.abs().max().clamp_min(1e-6)
        assert rel.item() < (0.08 if m >= 32 else 0.02), f"MXFP8 mismatch at M={m}: rel={rel.item()}"

    w_u8, sc_u8 = pack_bf16_to_mxfp4(w)
    w4_ref = dequant_mxfp4_ref(w_u8, sc_u8, dtype=torch.float32)
    for m in (1, 16):
        x = torch.randn((m, 256), device=device, dtype=torch.bfloat16)
        y = w4_mxfp4(x, w_u8, sc_u8, out_dtype=torch.float32)
        y_ref = x.float() @ w4_ref.t()
        rel = (y - y_ref).abs().max() / y_ref.abs().max().clamp_min(1e-6)
        assert rel.item() < 0.02, f"MXFP4 mismatch at M={m}: rel={rel.item()}"


def test_tekken_tokenizer_roundtrip(tmp_path: Path):
    vocab_bytes = [b"h", b"e", b"l", b"o", b" ", b"w", b"r", b"d", b"he", b"ll", b"lo", b"hello"]
    tok_json = {
        "config": {"default_vocab_size": 1024, "default_num_special_tokens": 100, "pattern": ""},
        "special_tokens": [
            {"rank": 0, "token_str": "<unk>"},
            {"rank": 1, "token_str": "<s>"},
            {"rank": 2, "token_str": "</s>"},
            {"rank": 3, "token_str": "[INST]"},
            {"rank": 4, "token_str": "[/INST]"},
        ],
        "vocab": [{"rank": i, "token_bytes": base64.b64encode(b).decode("ascii")} for i, b in enumerate(vocab_bytes)],
    }
    p = tmp_path / "tekken.json"
    p.write_text(json.dumps(tok_json), encoding="utf-8")
    tok = TekkenTokenizer(p)
    ids = tok.encode("[INST]hello world[/INST]")
    assert ids[0] == 3 and ids[-1] == 4
    assert tok.decode(ids, skip_special_tokens=False) == "[INST]hello world[/INST]"
    assert tok.decode(ids, skip_special_tokens=True) == "hello world"
    chat_ids = tok.apply_chat_template([{"role": "user", "content": "hello"}], tokenize=True)
    assert chat_ids[0] == 1 and 3 in chat_ids and 4 in chat_ids


def test_mistral5_tiered_expert_parity_and_mtp3_exactness():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prompt = [5, 12, 33, 47, 9, 18, 22, 61, 7]

    # Full-VRAM vs 50%-VRAM (forces LRU cache misses + promotions!)
    dec_full = _build_synthetic_mistral5(device=device, slots_per_layer=None, idx_topk=4, seed=7)
    dec_tier = _build_synthetic_mistral5(device=device, slots_per_layer=4, idx_topk=4, seed=7)

    out_full = dec_full.generate(prompt, max_new_tokens=20)
    out_tier = dec_tier.generate(prompt, max_new_tokens=20)
    assert out_full == out_tier, f"Tiered cache mismatch: {out_full} vs {out_tier}"
    if device == "cuda":
        assert dec_tier.expert_store.misses > 0 or dec_tier.expert_store.hits > 0

    # MTP-3 speculative decoding exactness (0 mismatches vs plain!)
    mtp = Mistral5MTPRunner(dec_full, mtp_depth=3)
    out_mtp, stats = mtp.generate(prompt, max_new_tokens=20)
    assert out_mtp == out_full, f"MTP-3 mismatch: {out_mtp} vs {out_full}"
    assert stats["rounds"] > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sm120_mistral5_kernels_strided_and_save_hist():
    from radan_engine.cuda_jit import has_sm120_jit
    if not has_sm120_jit():
        pytest.skip("requires sm_120a NVRTC JIT")
    from radan_engine.sm120_mistral5 import gdp_step_sm120, mxfp8_gemv_sm120, wide_step_sm120
    from radan_engine.mistral5_decode import _wide_step

    torch.manual_seed(0)
    dev = "cuda"

    # 1. MXFP8 M=1 vs M=4 parity
    w_bf = torch.randn((512, 512), device=dev, dtype=torch.bfloat16) * 0.1
    wq, ws, _ = pack_bf16_to_mxfp8(w_bf)
    x4 = torch.randn((4, 512), device=dev, dtype=torch.bfloat16)
    y1 = mxfp8_gemv_sm120(x4[:1], wq, ws, out_dtype=torch.float32)
    y4 = mxfp8_gemv_sm120(x4, wq, ws, out_dtype=torch.float32)
    assert (y1[0] - y4[0]).abs().max().item() == 0.0

    # 2. Non-contiguous wide_step_sm120 (stride_s = 4*D while T=1!)
    buf = torch.randn((3, 4, 256), device=dev, dtype=torch.float32)
    st_slice = buf[:, :1, :]
    st_ref = st_slice.clone()
    upd = torch.randn((1, 256), device=dev, dtype=torch.bfloat16)
    wl, rl = torch.randn(3, device=dev), torch.randn(3, device=dev)
    r0, nw0 = torch.randn(3, device=dev), torch.randn(256, device=dev)
    st_ref, [o0r] = _wide_step(st_ref, upd, wl, rl, 0.1, [(r0, nw0)], 1e-5)
    [o0s] = wide_step_sm120(st_slice, upd, wl, rl, 0.1, [(r0, nw0)], 1e-5)
    assert (st_slice - st_ref).abs().max().item() < 1e-5
    assert (o0s.float() - o0r.float()).abs().max().item() < 1e-2

    # 3. gdp_step_sm120 save_hist exact match vs sequential 1-by-1
    H, K, V, N_HH, taps, T = 24, 128, 64, 3, 4, 4
    conv_cols = H * K + H * N_HH * K + H * N_HH * V
    proj = torch.randn((T, conv_cols + H * V), device=dev) * 0.2
    ab = torch.randn((T, H + H * N_HH), device=dev) * 0.2
    cw = torch.randn((conv_cols, taps), device=dev) * 0.2
    a_log = torch.randn(H, device=dev) * 0.1
    dt_b = torch.randn(H, device=dev) * 0.1
    nw = torch.randn(H * V, device=dev)
    s0 = torch.randn((H, V, K), device=dev) * 0.05
    cs0 = torch.randn((taps - 1, conv_cols), device=dev) * 0.1
    sh = torch.empty((T, H, V, K), device=dev)
    ch = torch.empty((T, taps - 1, conv_cols), device=dev)
    s_bat, cs_bat = s0.clone(), cs0.clone()
    _ = gdp_step_sm120(proj, ab, cw, a_log, dt_b, nw, s_bat, cs_bat, T, H, K, V, N_HH, taps, K**-0.5, 1e-5, state_hist=sh, conv_hist=ch)
    s_seq, cs_seq = s0.clone(), cs0.clone()
    for t in range(T):
        _ = gdp_step_sm120(proj[t : t + 1], ab[t : t + 1], cw, a_log, dt_b, nw, s_seq, cs_seq, 1, H, K, V, N_HH, taps, K**-0.5, 1e-5)
        assert (sh[t] - s_seq).abs().max().item() == 0.0
        assert (ch[t] - cs_seq).abs().max().item() == 0.0


def test_mistral5_discovery_and_planner(tmp_path: Path):
    mdir = tmp_path / "mistralai" / "NemoChonk-Nano-95B-A7B-Preview"
    mdir.mkdir(parents=True)
    params = {
        "dim": 3072,
        "n_layers": 72,
        "head_dim": 256,
        "hidden_dim": 12288,
        "n_heads": 16,
        "n_kv_heads": 1,
        "vocab_size": 262144,
        "hybrid_layer_pattern": "M-*E",
        "gdp": {"n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "num_householder": 3, "conv_kernel_size": 4},
        "dsa": {"n_heads": 4, "head_dim": 128, "topk": 2048},
        "moe": {"num_experts": 512, "num_experts_per_tok": 10, "expert_latent_dim": 768, "expert_hidden_dim": 4096},
        "mtp": {"n_layers": 1, "depth": 3},
    }
    (mdir / "params.json").write_text(json.dumps(params), encoding="utf-8")
    (mdir / "tekken.json").write_text("{}", encoding="utf-8")
    (mdir / "consolidated-00001.safetensors").write_bytes(b"0" * 16)

    entries = scan_models(tmp_path)
    assert len(entries) == 1
    ent = entries[0]
    assert ent.family == "mistral5"
    assert ent.format == "mxfp4_mxfp8"
    assert ent.has_mtp is True
    assert ent.has_tokenizer is True

    hw = {
        "has_cuda": True,
        "gpu_name": "NVIDIA GeForce RTX 5090",
        "compute_cap": "sm_120",
        "cuda_version": "13.0",
        "vram_total_gb": 31.8,
        "vram_used_gb": 1.5,
        "vram_free_gb": 30.3,
        "vram_torch_reserved_gb": 0.0,
        "vram_other_gb": 1.5,
        "ram_total_gb": 64.0,
        "ram_available_gb": 56.0,
        "cpu_cores": 24,
        "platform": "Windows AMD64",
    }
    rec = recommend_config(ent, hardware=hw, goal="speed")
    assert rec["config"]["draft"] == "none"
    assert rec["config"]["k"] == 0
    assert rec["config"]["warmup"] is True
    plan = plan_model_run(ent, rec["config"], hardware=hw)
    assert plan["fit"]["level"] in ("fits", "tight")
    assert plan["memory"]["total_ram_gb"] >= 45.0


def test_mistral5_stop_tokens_and_mtp_prefill():
    import threading

    device = "cuda" if torch.cuda.is_available() else "cpu"
    prompt = [5, 12, 33, 47, 9, 18, 22, 61, 7]
    dec = _build_synthetic_mistral5(device=device, slots_per_layer=None, idx_topk=4, seed=13)
    mtp = Mistral5MTPRunner(dec, mtp_depth=3)

    plain_full = dec.generate(prompt, max_new_tokens=16)
    mtp_full, st = mtp.generate(prompt, max_new_tokens=16)
    assert mtp_full == plain_full, f"MTP-3 prefill mismatch: {mtp_full} vs {plain_full}"
    assert st["rounds"] > 0

    stop_tok = plain_full[3]
    plain_stop = dec.generate(prompt, max_new_tokens=16, stop_tokens={stop_tok})
    mtp_stop, _ = mtp.generate(prompt, max_new_tokens=16, stop_tokens={stop_tok})
    assert plain_stop == plain_full[:4]
    assert mtp_stop == plain_full[:4]

    ev = threading.Event()
    ev.set()
    plain_cancel = dec.generate(prompt, max_new_tokens=16, stop_event=ev)
    mtp_cancel, _ = mtp.generate(prompt, max_new_tokens=16, stop_event=ev)
    assert plain_cancel == plain_full[:1]
    assert mtp_cancel == plain_full[:1]
