"""Exactness verification, profiling, and 2K / 32K / 128K throughput benchmark for Qwen4-35B-A3B-NVFP4."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "radan-engine" / "src"))

from radan_engine.qwen4_decode import Qwen4MoeDecoder, Qwen4MTPSpecRunner
from radan_engine.vram import vram_stats

DEFAULT_MODEL = r"G:\models\RadixArk\Qwen4-35B-A3B-NVFP4"
OUT_PATH = Path(__file__).resolve().parents[1] / "results" / "processed" / "decode_levers" / "qwen4_35b_a3b" / "qwen4_35b_a3b_tps.json"


def load_tokenizer(model_dir: str):
    from transformers import AutoTokenizer

    p = Path(model_dir)
    if p.is_file() or p.suffix.lower() == ".gguf":
        if (p.parent / "tokenizer.json").exists() or (p.parent / "tokenizer_config.json").exists():
            return AutoTokenizer.from_pretrained(str(p.parent))
        compat_fb = Path(r"G:\models\RadixArk\Qwen4-35B-A3B-NVFP4\tokenizer-compat")
        if compat_fb.is_dir():
            return AutoTokenizer.from_pretrained(str(compat_fb))
        return AutoTokenizer.from_pretrained(r"G:\models\RadixArk\Qwen4-35B-A3B-NVFP4")
    compat = p / "tokenizer-compat"
    return AutoTokenizer.from_pretrained(str(compat if compat.is_dir() else p))


NEAR_TIE = 0.25


def judge(logits: torch.Tensor, toks: list[int], near_tie: float = NEAR_TIE) -> tuple[int, int]:
    """Count greedy violations (gap > near_tie) and near-ties (gap <= near_tie) against reference logits."""
    tok_t = torch.tensor(toks, device=logits.device, dtype=torch.long)
    top = logits.float().topk(2, dim=-1)
    gap = top.values[:, 0] - top.values[:, 1]
    wrong = top.indices[:, 0] != tok_t
    return int((wrong & (gap > near_tie)).sum()), int((wrong & (gap <= near_tie)).sum())


def judge_from_snapshot(
    dec: Qwen4MoeDecoder,
    sm_ref,
    first_logits: torch.Tensor,
    gen_toks: list[int],
    start_pos: int,
    near_tie: float = NEAR_TIE,
) -> tuple[int, int]:
    """Judge gen_toks using M=1 chunk=1 reference from post-prefill snapshot sm_ref."""
    dec.restore(sm_ref)
    tk = torch.tensor(gen_toks[:-1], device=dec.dev, dtype=torch.long)
    ext = dec.prefill_chunked(tk, start=start_pos, chunk=1, logits_rows=len(gen_toks) - 1).float()
    ref_logits = torch.cat([first_logits.float(), ext], dim=0)
    return judge(ref_logits, gen_toks, near_tie=near_tie)


def run_exactness_check(dec: Qwen4MoeDecoder, runner: Qwen4MTPSpecRunner, prompt_ids: torch.Tensor, n_new: int = 32, ks=(2, 3, 4)):
    """Verify M=1 eager == CUDA-graph, MTP eager == CUDA-graph, and 0 violations (gap > 0.25) across modes."""
    ar = torch.arange(dec.max_len, device=dec.dev)
    first_logits = dec.prefill_chunked(prompt_ids, chunk=512, logits_rows=1)[-1:].float()
    sm_ref = dec.snapshot()
    first = int(dec.greedy(first_logits))
    plain_eager = [first]
    cur = first
    P = prompt_ids.shape[0]
    for step_i in range(n_new - 1):
        pos = torch.tensor([P + step_i], device=dec.dev, dtype=torch.long)
        mask = torch.where(ar[None, :] <= pos[:, None], 0.0, float("-inf")).to(dec.dtype)[None, None]
        lg = dec.forward(torch.tensor([cur], device=dec.dev, dtype=torch.long), pos, mask, return_logits=True)
        cur = int(dec.greedy(lg[-1:]))
        plain_eager.append(cur)

    # Verify plain CUDA-graphed make_step == plain eager bit-for-bit
    plain_graph_res = run_plain_bench(dec, prompt_ids, n_new=n_new, cuda_graph=True)
    plain_graph_mm = sum(a != b for a, b in zip(plain_eager, plain_graph_res["tokens"]))
    assert plain_graph_mm == 0, f"Plain CUDA-graph != plain eager: {plain_graph_mm} mismatches"

    p_viol, p_nt = judge_from_snapshot(dec, sm_ref, first_logits, plain_eager, P)
    assert p_viol == 0, f"Plain self-judge had {p_viol} violations!"

    # Verify batch-invariant M-aligned parity (pad F.linear M=1 -> M=3 under compile_step(False))
    import torch.nn.functional as F
    import radan_engine.moe as moe_mod
    import radan_engine.qwen4_decode as q4_mod
    was_fuse = dec.fuse
    orig_linear = F.linear
    orig_qlinear = q4_mod._qlinear
    orig_moe = moe_mod.moe_nvfp4_modelopt
    def _linear_m3(inp, weight, bias=None):
        if inp.dim() == 2 and inp.shape[0] == 1:
            return orig_linear(inp.expand(3, -1).contiguous(), weight, bias)[:1]
        return orig_linear(inp, weight, bias)
    def _qlinear_m3(inp, weight):
        if inp.dim() == 2 and inp.shape[0] == 1:
            return orig_qlinear(inp.expand(3, -1).contiguous(), weight)[:1]
        return orig_qlinear(inp, weight)
    def _moe_m3(x, tid, tw, w13w, w13s, w13s2, w2w, w2s, w2s2):
        if x.shape[0] == 1:
            return orig_moe(x.expand(3, -1).contiguous(), tid.expand(3, -1).contiguous(), tw.expand(3, -1).contiguous(), w13w, w13s, w13s2, w2w, w2s, w2s2)[:1]
        return orig_moe(x, tid, tw, w13w, w13s, w13s2, w2w, w2s, w2s2)
    try:
        dec.compile_step(False)
        F.linear = _linear_m3
        q4_mod._qlinear = _qlinear_m3
        q4_mod.moe_nvfp4_modelopt = _moe_m3
        n_bi = min(16, n_new)
        f_bi = int(dec.greedy(dec.prefill_chunked(prompt_ids, chunk=512, logits_rows=1)[-1:]))
        bi_plain = [f_bi]
        c_bi = f_bi
        for step_i in range(n_bi - 1):
            pos = torch.tensor([P + step_i], device=dec.dev, dtype=torch.long)
            mask = torch.where(ar[None, :] <= pos[:, None], 0.0, float("-inf")).to(dec.dtype)[None, None]
            lg = dec.forward(torch.tensor([c_bi], device=dec.dev, dtype=torch.long), pos, mask, return_logits=True)
            c_bi = int(dec.greedy(lg[-1:]))
            bi_plain.append(c_bi)
        bi_spec = runner.generate(prompt_ids, max_new_tokens=n_bi, k=2, adaptive=False, chunk=512, use_cuda_graph=False)
        bi_mm = sum(a != b for a, b in zip(bi_plain, bi_spec["tokens"]))
        assert bi_mm == 0, f"Batch-invariant (M=3 padded) parity failed: {bi_mm}/{n_bi} mismatches!\nplain={bi_plain}\nspec={bi_spec['tokens']}"
    finally:
        F.linear = orig_linear
        q4_mod._qlinear = orig_qlinear
        q4_mod.moe_nvfp4_modelopt = orig_moe
        dec.compile_step(was_fuse)

    # Verify MTP eager == MTP CUDA-graph bit-for-bit at k=2
    res_k2_eager = runner.generate(prompt_ids, max_new_tokens=n_new, k=2, adaptive=False, chunk=512, use_cuda_graph=False)

    violations = {
        "batch_invariant_k2_mismatches": bi_mm,
        "plain": {
            "violations": p_viol,
            "near_ties": p_nt,
            "graph_mismatches": plain_graph_mm,
            "tokens_per_s": plain_graph_res["tokens_per_s"],
        },
    }
    for k in ks:
        res = runner.generate(prompt_ids, max_new_tokens=n_new, k=k, adaptive=False, chunk=512, use_cuda_graph=True)
        if k == 2:
            eg_mm = sum(a != b for a, b in zip(res_k2_eager["tokens"], res["tokens"]))
            assert eg_mm == 0, f"Spec k=2 CUDA-graph != eager: {eg_mm} mismatches"
            violations["spec_k2_graph_mismatches"] = eg_mm
        viol, nt = judge_from_snapshot(dec, sm_ref, first_logits, res["tokens"], P)
        match_plain = sum(1 for a, b in zip(plain_eager, res["tokens"]) if a == b)
        violations[f"k={k}"] = {
            "violations": viol,
            "near_ties": nt,
            "match_plain": f"{match_plain}/{n_new}",
            "accept_rate": round(float(res["accept_rate"]), 4),
            "tokens_per_s": round(float(res["tokens_per_s"]), 2),
        }

    res_ad = runner.generate(prompt_ids, max_new_tokens=n_new, k=3, adaptive=True, chunk=512, use_cuda_graph=True)
    ad_viol, ad_nt = judge_from_snapshot(dec, sm_ref, first_logits, res_ad["tokens"], P)
    violations["adaptive"] = {
        "violations": ad_viol,
        "near_ties": ad_nt,
        "match_plain": f"{sum(a == b for a, b in zip(plain_eager, res_ad['tokens']))}/{n_new}",
        "accept_rate": round(float(res_ad["accept_rate"]), 4),
        "tokens_per_s": round(float(res_ad["tokens_per_s"]), 2),
    }
    return plain_eager, violations


def run_plain_bench(dec: Qwen4MoeDecoder, prompt_ids: torch.Tensor, n_new: int = 64, cuda_graph: bool = True, prefilled=None) -> dict:
    ar = torch.arange(dec.max_len, device=dec.dev)
    if prefilled is not None:
        first, first_logits, sm_ref, prefill_s = prefilled
        dec.restore(sm_ref)
    else:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        first_logits = dec.prefill_chunked(prompt_ids, chunk=512, logits_rows=1)[-1:].float()
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        sm_ref = dec.snapshot()
        first = int(dec.greedy(first_logits))

    toks = [first]
    P = prompt_ids.shape[0]
    if cuda_graph:
        snap = dec.snapshot()
        step_fn, rst_fn, buf = dec.make_step(P, first, cuda_graph=True)
        # Warm capture, commit_group branches, and any cap boundary across n_new steps
        for _ in range(10):
            step_fn()
        dec.restore(snap)
        rst_fn()
        torch.cuda.synchronize()
        td0 = time.perf_counter()
        for _ in range(n_new - 1):
            step_fn()
            toks.append(int(buf["tok"].item()))
    else:
        cur = first
        torch.cuda.synchronize()
        td0 = time.perf_counter()
        for step_i in range(n_new - 1):
            pos = torch.tensor([P + step_i], device=dec.dev, dtype=torch.long)
            mask = torch.where(ar[None, :] <= pos[:, None], 0.0, float("-inf")).to(dec.dtype)[None, None]
            lg = dec.forward(torch.tensor([cur], device=dec.dev, dtype=torch.long), pos, mask, return_logits=True)
            cur = int(dec.greedy(lg[-1:]))
            toks.append(cur)
    torch.cuda.synchronize()
    decode_s = time.perf_counter() - td0
    return {
        "prefill_s": round(prefill_s, 3),
        "decode_s": round(decode_s, 3),
        "tokens_per_s": round((n_new - 1) / decode_s, 2),
        "tokens": toks,
        "sm_ref": sm_ref,
        "first_logits": first_logits,
    }


def make_prompt(tok, target_len: int, mode: str = "code") -> torch.Tensor:
    if mode == "code":
        seed_text = (
            "def quicksort(arr):\n"
            "    if len(arr) <= 1:\n"
            "        return arr\n"
            "    pivot = arr[len(arr) // 2]\n"
            "    left = [x for x in arr if x < pivot]\n"
            "    middle = [x for x in arr if x == pivot]\n"
            "    right = [x for x in arr if x > pivot]\n"
            "    return quicksort(left) + middle + quicksort(right)\n\n"
        )
    else:
        seed_text = "Write a clear summary of how attention mechanisms work in modern transformers.\n"
    ids = tok(seed_text, add_special_tokens=False)["input_ids"]
    if len(ids) < target_len:
        reps = (target_len // len(ids)) + 1
        ids = (ids * reps)[:target_len]
    else:
        ids = ids[:target_len]
    return torch.tensor(ids, dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-len", type=int, default=132096)
    ap.add_argument("--kv-mode", default="int8")
    ap.add_argument("--dense-quant", default=None, choices=["bf16", "fp8_row"])
    ap.add_argument("--contexts", default="2048,32768,131072")
    ap.add_argument("--n-new", type=int, default=64)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    is_gguf = Path(args.model).suffix.lower() == ".gguf"
    dense_q = args.dense_quant or ("fp8_row" if is_gguf else "bf16")
    out_path = Path(args.out) if args.out else (
        OUT_PATH.with_name("qwen4_35b_a3b_unsloth_gguf_tps.json") if is_gguf else OUT_PATH
    )

    tok = load_tokenizer(args.model)
    with torch.inference_mode():
        if is_gguf:
            dec = Qwen4MoeDecoder.from_gguf(
                args.model, max_len=args.max_len, kv_mode=args.kv_mode, load_mtp=True, dense_quant=dense_q
            )
        else:
            dec = Qwen4MoeDecoder.from_nvfp4(
                args.model, max_len=args.max_len, kv_mode=args.kv_mode, load_mtp=True, dense_quant=dense_q
            )
        dec.compile_step(True)
        runner = Qwen4MTPSpecRunner(dec, dec._mtp_head, k_max=4)

        # Warmup & coherence check on short prompt
        short_text = "Explain how Gated DeltaNet combines with sparse attention in 3 concise sentences:\n"
        short_ids = torch.tensor(tok(short_text, add_special_tokens=False)["input_ids"], dtype=torch.long)
        plain_toks, exact_info = run_exactness_check(dec, runner, short_ids, n_new=32, ks=(2, 3, 4))
        sample_out = tok.decode(plain_toks, skip_special_tokens=True)
        print("COHERENCE SAMPLE:", repr(sample_out[:220]))
        print("EXACTNESS CHECK:", exact_info)

        ctxs = [int(c.strip()) for c in args.contexts.split(",") if c.strip()]
        if ctxs and max(ctxs) >= 512:
            # Pre-warm chunk=512 Triton prefill kernels before timing contexts
            _ = runner.prefill_long(make_prompt(tok, 512, mode="code"), chunk=512)
            torch.cuda.synchronize()
        results = {
            "model": args.model,
            "kv_mode": args.kv_mode,
            "dense_quant": dense_q,
            "vram_stats": vram_stats(0),
            "sample": sample_out,
            "exactness": exact_info,
            "contexts": {},
        }
        for ctx in ctxs:
            if ctx + args.n_new + 64 > dec.max_len:
                continue
            p_ids = make_prompt(tok, ctx, mode="code")
            torch.cuda.synchronize()
            tp0 = time.perf_counter()
            first_id, last_hc = runner.prefill_long(p_ids, chunk=512)
            torch.cuda.synchronize()
            prefill_s = time.perf_counter() - tp0
            snap_dec = dec.snapshot()
            snap_mtp = runner.mtp.idx_state.snapshot()
            first_lg = runner._last_prefill_logits

            # Pre-capture and warm-replay MTP draft + verify graphs across tail0 in 0..3 before timing
            runner.warmup_graphs(ctx, k=3, n_new=args.n_new)
            dec.restore(snap_dec)
            runner.mtp.idx_state.restore(snap_mtp)
            _ = runner.generate_from_prefill(
                first_id, last_hc, ctx, max_new_tokens=16, k=3, adaptive=True, use_cuda_graph=True
            )
            dec.restore(snap_dec)
            runner.mtp.idx_state.restore(snap_mtp)
            spec_ad = runner.generate_from_prefill(
                first_id, last_hc, ctx, max_new_tokens=args.n_new, k=3, adaptive=True, use_cuda_graph=True, prefill_s=prefill_s
            )
            plain = run_plain_bench(dec, p_ids, n_new=args.n_new, prefilled=(first_id, first_lg, snap_dec, prefill_s))

            mism = sum(1 for a, b in zip(plain["tokens"], spec_ad["tokens"]) if a != b)
            if mism == 0:
                viol, nt = 0, 0
            else:
                viol, nt = judge_from_snapshot(dec, snap_dec, first_lg, spec_ad["tokens"], ctx)
            results["contexts"][str(ctx)] = {
                "plain_tps": plain["tokens_per_s"],
                "plain_prefill_s": plain["prefill_s"],
                "prefill_tps": round(ctx / prefill_s, 1) if prefill_s > 0 else 0.0,
                "adaptive_mtp_tps": round(float(spec_ad["tokens_per_s"]), 2),
                "adaptive_accept_rate": round(float(spec_ad["accept_rate"]), 4),
                "adaptive_prefill_s": round(float(spec_ad["prefill_s"]), 3),
                "violations": viol,
                "near_ties": nt,
                "match_plain": f"{args.n_new - mism}/{args.n_new}",
            }
            print(f"CTX {ctx}: {results['contexts'][str(ctx)]}", flush=True)

        if 2048 + args.n_new + 64 <= dec.max_len and 2048 in ctxs:
            prose_ids = make_prompt(tok, 2048, mode="prose")
            f_p, hc_p = runner.prefill_long(prose_ids, chunk=512)
            snap_pd, snap_pm = dec.snapshot(), runner.mtp.idx_state.snapshot()
            runner.warmup_graphs(2048, k=3, n_new=args.n_new)
            dec.restore(snap_pd); runner.mtp.idx_state.restore(snap_pm)
            _ = runner.generate_from_prefill(f_p, hc_p, 2048, max_new_tokens=16, k=3, adaptive=True, use_cuda_graph=True)
            dec.restore(snap_pd); runner.mtp.idx_state.restore(snap_pm)
            sp_prose = runner.generate_from_prefill(f_p, hc_p, 2048, max_new_tokens=args.n_new, k=3, adaptive=True, use_cuda_graph=True)
            results["prose_2048"] = {
                "adaptive_mtp_tps": round(float(sp_prose["tokens_per_s"]), 2),
                "adaptive_accept_rate": round(float(sp_prose["accept_rate"]), 4),
            }
            print("PROSE 2048:", results["prose_2048"], flush=True)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("Saved:", out_path)


if __name__ == "__main__":
    main()
