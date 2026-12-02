"""Tests for native Inkling2LoopedDecoder against HuggingFace Inkling2LoopForCausalLM."""

from __future__ import annotations

import pytest
import torch
from transformers import Inkling2LoopForCausalLM
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from radan_engine.inkling2_decode import Inkling2LoopedDecoder


def _make_tiny_hf_inkling(device: str = "cuda"):
    torch.manual_seed(42)
    cfg = Inkling2LoopTextConfig(
        vocab_size=256,
        unpadded_vocab_size=200,
        hidden_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=64,
        sliding_window_size=8,
        d_rel=8,
        rel_extent=16,
        log_scaling_n_floor=12,
        log_scaling_alpha=0.1,
        n_layers_per_attn_res_block=2,
        moe_intermediate_size=64,
        n_routed_experts=8,
        num_experts_per_tok=2,
        loop_layer_index_start=2,
        loop_layer_index_end=6,
        loop_num_passes=3,
        loop_gate_rank=16,
        conv_kernel_size=4,
        eos_token_id=199,
        layer_types=[
            "hybrid_sliding", "hybrid",
            "hybrid_sliding", "hybrid",
            "hybrid_sliding", "hybrid",
            "hybrid_sliding", "hybrid",
        ],
    )
    model = Inkling2LoopForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
    fp32_keys = tuple(getattr(model, "_keep_in_fp32_modules_strict", ()))
    # Non-zero init for buffers/params that default to zero in HF _init_weights & restore FP32-strict modules
    with torch.no_grad():
        for name, m_sub in model.named_modules():
            if any(k in name for k in fp32_keys):
                m_sub.float()
        for name, p in model.named_parameters():
            if any(k in name for k in fp32_keys):
                p.data = p.data.float()
            if p.abs().max() == 0:
                p.normal_(0.0, 0.15)
        for name, b in model.named_buffers():
            if any(k in name for k in fp32_keys):
                b.data = b.data.float()
            if "e_score_correction_bias" in name:
                b.normal_(0.0, 0.2)
    return model


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("expert_quant", [None, "mxfp8", "nvfp4"])
@pytest.mark.parametrize("kv_mode", ["bf16", "int8", "int4"])
def test_inkling2_matches_hf_reference(expert_quant, kv_mode):
    if expert_quant is not None and kv_mode != "bf16":
        pytest.skip("Quantized expert check on bf16 KV; KV quantization checked on bf16 experts")

    hf = _make_tiny_hf_inkling("cuda")
    dec = Inkling2LoopedDecoder.from_hf(hf, max_context=128, kv_mode=kv_mode, device="cuda", expert_quant=expert_quant)

    prompt = torch.tensor([11, 22, 33, 44, 55, 66, 77, 88, 99, 10, 12, 13], device="cuda", dtype=torch.long)

    with torch.inference_mode():
        # HF reference prefill + 6 autoregressive steps
        hf_out = hf(prompt.unsqueeze(0), use_cache=True)
        hf_cache = hf_out.cache
        hf_logits = [hf_out.logits[0, -1].float()]
        tok = int(hf_logits[0].argmax())
        ref_toks = [tok]
        for _ in range(5):
            step_out = hf(torch.tensor([[tok]], device="cuda"), cache=hf_cache, use_cache=True)
            lg = step_out.logits[0, -1].float()
            hf_logits.append(lg)
            tok = int(lg.argmax())
            ref_toks.append(tok)

        # Native decoder prefill + 6 steps (using chunk=5 to test multi-chunk prefill + conv state!)
        dec_lg0 = dec.prefill_chunked(prompt, chunk=5)[0].float()
        dec_logits = [dec_lg0]
        dtok = int(dec_lg0.argmax())
        dec_toks = [dtok]
        for s_idx in range(5):
            # Feed same reference token so lossy kv/expert checks measure kernel error rather than token divergence
            nxt = dtok if (expert_quant is None and kv_mode == "bf16") else ref_toks[s_idx]
            lg = dec.step_decode(nxt, capture_taps=True)[0].float()
            dec_logits.append(lg)
            dtok = int(lg.argmax())
            dec_toks.append(dtok)

    # Check closeness across all 6 steps (which span > window=8 and > log_scaling_n_floor=12!)
    for step_idx, (rl, dl) in enumerate(zip(hf_logits, dec_logits)):
        rel = (dl - rl).norm() / rl.norm().clamp_min(1e-6)
        tol = 0.02 if (expert_quant is None and kv_mode != "int4") else (0.12 if expert_quant in (None, "mxfp8") and kv_mode != "int4" else 0.22)
        assert rel < tol, f"step {step_idx} ({expert_quant}/{kv_mode}) rel_err={rel.item():.4f}"
        if expert_quant is None and kv_mode == "bf16":
            assert dec_toks[step_idx] == ref_toks[step_idx], f"argmax mismatch step {step_idx}: {dec_toks} vs {ref_toks}"

    # Verify speculative forward_verify(M=4) + partial commit_linear(2) rollback matches clean step_decode
    if expert_quant is None and kv_mode == "bf16":
        with torch.inference_mode():
            dec.prefill_chunked(prompt, chunk=12)
            # Clean 3 steps: ref_toks[0], ref_toks[1], 17 -> check logits at pos+2 and pos+3
            c0 = dec.step_decode(ref_toks[0])[0].float()
            c1 = dec.step_decode(ref_toks[1])[0].float()
            c2_after_miss = dec.step_decode(17)[0].float()

            # Reset and run speculative verify [ref_toks[0], ref_toks[1], 99, 100], accept 2, commit(2), then step_decode(17)
            dec.prefill_chunked(prompt, chunk=12)
            cand = torch.tensor([ref_toks[0], ref_toks[1], 99, 100], device="cuda", dtype=torch.long)
            vlg = dec.forward_verify(cand).float()
            assert torch.allclose(vlg[0], c0, atol=0.05, rtol=0.02)
            assert torch.allclose(vlg[1], c1, atol=0.05, rtol=0.02)
            dec.commit_linear(2)
            after_rb = dec.step_decode(17)[0].float()
            assert torch.allclose(after_rb, c2_after_miss, atol=0.05, rtol=0.02), (
                f"Speculative SConv rollback diverged: max_diff={(after_rb - c2_after_miss).abs().max().item():.4f}"
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("expert_quant", [None, "nvfp4", "mxfp8"])
def test_inkling2_cuda_graph_step(expert_quant):
    hf = _make_tiny_hf_inkling("cuda")
    dec = Inkling2LoopedDecoder.from_hf(hf, max_context=128, kv_mode="bf16", device="cuda", expert_quant=expert_quant)
    prompt = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], device="cuda", dtype=torch.long)

    with torch.inference_mode():
        first = int(dec.prefill_chunked(prompt, chunk=10)[-1].argmax())
        snap = dec.snapshot()
        ref = [first]
        t = first
        for _ in range(5):
            t = int(dec.step_decode(t)[-1].argmax())
            ref.append(t)

        dec.restore(snap)
        rep, rst, buf = dec.make_step(prompt.shape[0], first)
        rst()
        got = [first]
        for _ in range(5):
            rep()
            got.append(int(buf["tok"][0]))
        assert got == ref, f"CUDA Graph step mismatch: {got} vs {ref}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("expert_quant", [None, "mxfp8", "nvfp4"])
def test_inkling2_prefill_gt16_matches_hf(expert_quant):
    """Verify M > 16 batched prefill (sliding, full, static/dynamic SConv, MoE) against HF reference."""
    hf = _make_tiny_hf_inkling("cuda")
    dec = Inkling2LoopedDecoder.from_hf(hf, max_context=128, kv_mode="bf16", device="cuda", expert_quant=expert_quant)
    prompt = torch.arange(10, 34, device="cuda", dtype=torch.long)  # length 24 > 16

    with torch.inference_mode():
        hf_lg = hf(prompt.unsqueeze(0), use_cache=True).logits[0, -1].float()
        dec_lg = dec.prefill_chunked(prompt, chunk=24)[0].float()
        rel = (dec_lg - hf_lg).norm() / hf_lg.norm().clamp_min(1e-6)
        tol = 0.02 if expert_quant is None else (0.10 if expert_quant == "mxfp8" else 0.16)
        assert rel < tol, f"M=24 ({expert_quant}) rel_err={rel.item():.4f}"
        if expert_quant is None:
            assert int(dec_lg.argmax()) == int(hf_lg.argmax())


def _make_tiny_mtp(dec: Inkling2LoopedDecoder, block_size: int = 4, markov_rank: int = 64):
    torch.manual_seed(123)
    H, n_heads, n_kv, hd, I, V = dec.H, dec.n_heads, dec.n_kv_heads, dec.hd, 256, dec.vocab_unpadded
    mc = {
        "hidden_size": H,
        "num_hidden_layers": 3,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": hd,
        "intermediate_size": I,
        "rms_norm_eps": dec.eps,
        "rope_theta": 1_000_000.0,
        "local_layer_ids": [0, 2],
        "sliding_window_size": dec.window,
        "block_size": block_size,
        "markov_rank": markov_rank,
        "target_layer_ids": [2, 6, 12, dec.total_eff_layers],
    }
    dec.config["mtp_config"] = mc
    dec.tap_layer_ids = list(mc["target_layer_ids"])

    def rand_w(*shape):
        return (torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.05)

    def ones(*shape):
        return torch.ones(*shape, device="cuda", dtype=torch.bfloat16)

    t = {
        "fuse_weight": rand_w(4, 4),
        "mask_embed": rand_w(H),
        "norm.weight": ones(H),
        "markov_head.dflare_norm.weight": ones(H),
        "markov_head.hidden_out.weight": rand_w(H, markov_rank),
        "markov_head.hidden_out.bias": rand_w(H),
        "markov_head.markov_w1.weight": rand_w(V, markov_rank),
        "markov_head.rnn_proj.weight": rand_w(3 * markov_rank, 2 * markov_rank + 2 * H),
        "markov_head.rnn_proj.bias": rand_w(3 * markov_rank),
    }
    for lid in range(3):
        pre, sa = f"layers.{lid}.", f"layers.{lid}.self_attn."
        t[pre + "dflare_norm.weight"] = ones(H)
        t[pre + "input_layernorm.weight"] = ones(H)
        t[pre + "post_attention_layernorm.weight"] = ones(H)
        t[sa + "k_proj_ctx.weight"] = rand_w(n_kv * hd, H)
        t[sa + "v_proj_ctx.weight"] = rand_w(n_kv * hd, H)
        t[sa + "k_norm_ctx.weight"] = ones(hd)
        t[sa + "q_proj.weight"] = rand_w(n_heads * hd, H)
        t[sa + "k_proj.weight"] = rand_w(n_kv * hd, H)
        t[sa + "v_proj.weight"] = rand_w(n_kv * hd, H)
        t[sa + "o_proj.weight"] = rand_w(H, n_heads * hd)
        t[sa + "q_norm.weight"] = ones(hd)
        t[sa + "k_norm.weight"] = ones(hd)
        t[pre + "mlp.gate_proj.weight"] = rand_w(I, H)
        t[pre + "mlp.up_proj.weight"] = rand_w(I, H)
        t[pre + "mlp.down_proj.weight"] = rand_w(H, I)
    return t


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dspark_kv,head_mode,draft_window,use_graph", [
    ("bf16", "bf16", 0, False),
    ("bf16", "bf16", 0, True),
    ("int8", "q8", 4, True),
])
def test_inkling2_dspark_spec_exactness(dspark_kv, head_mode, draft_window, use_graph):
    """Verify exact greedy parity of DSpark+RNN_hidden speculative decoding (eager & CUDA-graphed, sparse KV, Q8 head)."""
    from radan_engine.dspark_mtp import Inkling2DSparkDrafter, Inkling2DSparkRunner

    hf = _make_tiny_hf_inkling("cuda")
    dec = Inkling2LoopedDecoder.from_hf(hf, max_context=128, kv_mode="bf16", device="cuda")
    prompt = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], device="cuda", dtype=torch.long)

    with torch.inference_mode():
        # Plain reference greedy tokens (18 tokens, crossing W=8 and log_floor=12)
        t0 = int(dec.prefill_chunked(prompt, chunk=8)[0].argmax())
        ref = [t0]
        cur = t0
        for _ in range(17):
            cur = int(dec.step_decode(cur)[0].argmax())
            ref.append(cur)

        mtp_t = _make_tiny_mtp(dec, block_size=4, markov_rank=64)
        drafter = Inkling2DSparkDrafter(
            dec, mtp_t, max_context=128, kv_mode=dspark_kv,
            head_mode=head_mode, draft_sink=2, draft_window=draft_window,
        )
        runner = Inkling2DSparkRunner(dec, drafter)
        res = runner.spec_decode_exact(prompt, max_new=18, n_draft=3, use_cuda_graph=use_graph, prefill_chunk=8)
        assert res["tokens"] == ref, f"DSpark spec mismatch: {res['tokens']} vs {ref}"
        assert res["rounds"] >= 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("pos_start", [0, 150])
def test_inkling_prefill_flash_matches_reference(pos_start):
    """Verify fused Triton FlashPrefill full & sliding kernels match exact PyTorch online-softmax & reference."""
    import torch.nn.functional as F
    from radan_engine.inkling2_kernels import inkling_prefill_full_attn, inkling_prefill_sliding_attn

    torch.manual_seed(123 + pos_start)
    M, H, HKV, HD = 130, 8, 2, 64
    window, ring_cap, rel_dim = 64, 200, 128
    end = pos_start + M

    q = torch.randn((M, H, HD), device="cuda", dtype=torch.bfloat16) * 0.5
    k_all = torch.randn((end, HKV, HD), device="cuda", dtype=torch.bfloat16) * 0.5
    v_all = torch.randn((end, HKV, HD), device="cuda", dtype=torch.bfloat16) * 0.5
    rel = torch.randn((M, H, rel_dim), device="cuda", dtype=torch.bfloat16) * 0.25
    sink = torch.randn((M, H), device="cuda", dtype=torch.bfloat16) * 0.5

    # Exact PyTorch reference for full causal + relative bias + zero-value sink
    g = H // HKV
    ke = k_all.transpose(0, 1).unsqueeze(1).expand(HKV, g, end, HD).reshape(H, end, HD)
    ve = v_all.transpose(0, 1).unsqueeze(1).expand(HKV, g, end, HD).reshape(H, end, HD)
    logits = torch.matmul(q.transpose(0, 1).float(), ke.transpose(1, 2).float()) * (HD ** -0.5)
    qp = torch.arange(pos_start, end, device="cuda")[:, None]
    kp = torch.arange(0, end, device="cuda")[None, :]
    dist = qp - kp
    vrel = (dist >= 0) & (dist < rel_dim)
    rb = rel.transpose(0, 1).float().gather(-1, dist.clamp(0, rel_dim - 1).unsqueeze(0).expand(H, M, end))
    logits = (logits + rb.masked_fill(~vrel.unsqueeze(0), 0.0)).masked_fill((dist < 0).unsqueeze(0), float("-inf"))
    probs = F.softmax(torch.cat([logits, sink.transpose(0, 1).float().unsqueeze(-1)], dim=-1), dim=-1)[..., :-1]
    ref_full = torch.matmul(probs, ve.float()).transpose(0, 1).to(torch.bfloat16)

    tri_full = inkling_prefill_full_attn(q, k_all, v_all, rel, sink, pos_start)
    assert (tri_full.float() - ref_full.float()).abs().max().item() <= 2e-2

    # Ring-buffered sliding window reference (covering wrap-around across ring_cap=72)
    rk = torch.zeros((ring_cap, HKV, HD), device="cuda", dtype=torch.bfloat16)
    rv = torch.zeros((ring_cap, HKV, HD), device="cuda", dtype=torch.bfloat16)
    start_k = max(0, pos_start - (window - 1))
    kp_s = torch.arange(start_k, end, device="cuda")
    rk[kp_s % ring_cap] = k_all[kp_s]
    rv[kp_s % ring_cap] = v_all[kp_s]
    L = kp_s.numel()
    kes = k_all[kp_s].transpose(0, 1).unsqueeze(1).expand(HKV, g, L, HD).reshape(H, L, HD)
    ves = v_all[kp_s].transpose(0, 1).unsqueeze(1).expand(HKV, g, L, HD).reshape(H, L, HD)
    l_s = torch.matmul(q.transpose(0, 1).float(), kes.transpose(1, 2).float()) * (HD ** -0.5)
    dist_s = qp - kp_s[None, :]
    valid_s = (dist_s >= 0) & (dist_s < min(window, rel_dim))
    rb_s = rel.transpose(0, 1).float().gather(-1, dist_s.clamp(0, rel_dim - 1).unsqueeze(0).expand(H, M, L))
    l_s = (l_s + rb_s.masked_fill(~valid_s.unsqueeze(0), 0.0)).masked_fill(~valid_s.unsqueeze(0), float("-inf"))
    p_s = F.softmax(torch.cat([l_s, sink.transpose(0, 1).float().unsqueeze(-1)], dim=-1), dim=-1)[..., :-1]
    ref_slide = torch.matmul(p_s, ves.float()).transpose(0, 1).to(torch.bfloat16)

    tri_slide = inkling_prefill_sliding_attn(q, rk, rv, rel, sink, pos_start, window)
    assert (tri_slide.float() - ref_slide.float()).abs().max().item() <= 2e-2
