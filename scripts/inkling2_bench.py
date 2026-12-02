"""Inkling-2-Mini NVFP4 + DSpark correctness gate, stage profiling, and 2k-128k RTX 5090 benchmark."""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "radan-engine" / "src"))
sys.path.insert(0, str(ROOT / "src"))

from ple.data import wikitext_chunks  # noqa: E402
from radan_engine.dspark_mtp import Inkling2DSparkDrafter, Inkling2DSparkRunner  # noqa: E402
from radan_engine.inkling2_decode import Inkling2LoopedDecoder  # noqa: E402
from radan_engine.vram import VRAMBudgetError, vram_stats  # noqa: E402

# 48-layer looped MoE M=1 scalar FP32 vs M=8 tl.dot_scaled TensorCore reduction-order near-tie bound
NEAR_TIE_GAP = 0.30


def _judge_logits(ref_logits: torch.Tensor, toks: list[int]) -> tuple[int, int, float]:
    """Return (violations with top2_gap > NEAR_TIE_GAP, near_ties with gap <= NEAR_TIE_GAP, max_flip_gap)."""
    t_toks = torch.tensor(toks, device=ref_logits.device, dtype=torch.long)
    top = ref_logits.topk(2, dim=-1)
    gap = top.values[:, 0] - top.values[:, 1]
    wrong = top.indices[:, 0] != t_toks
    max_flip = float(gap[wrong].max()) if wrong.any() else 0.0
    return int((wrong & (gap > NEAR_TIE_GAP)).sum()), int((wrong & (gap <= NEAR_TIE_GAP)).sum()), max_flip


@torch.inference_mode()
def _judge_spec_tokens(
    dec: Inkling2LoopedDecoder,
    runner: Inkling2DSparkRunner,
    psnap: dict,
    plain_tokens: list[int],
    plain_logits: torch.Tensor,
    spec_tokens: list[int],
) -> tuple[int, int]:
    """Verify speculative tokens against M=1 reference logits (teacher-forcing on branch if a tie flipped)."""
    if spec_tokens == plain_tokens:
        return 0, 0
    runner.restore_snapshot(psnap)
    lgs = []
    for tok_in in spec_tokens[:-1]:
        lgs.append(dec.step_decode(tok_in)[0].float())
    tf_logits = torch.stack(lgs, dim=0)
    viol, ties, max_gap = _judge_logits(tf_logits, spec_tokens[1:])
    if ties > 0 or viol > 0:
        print(f"    [judge] viol={viol}, near_ties={ties}, max_flip_gap={max_gap:.4f}", flush=True)
    return viol, ties

MODEL_DIR = r"G:\models\thinkingmachines\Inkling-2-Mini"
OUT_JSON = ROOT / "results" / "processed" / "decode_levers" / "inkling2" / "inkling2_tps.json"
LLAMACPP_JSON = ROOT / "results" / "processed" / "decode_levers" / "Inkling-2-Mini_llamacpp_ctx1728_kvbf16.json"


def _ev_ms(fn) -> float:
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    a.record()
    fn()
    b.record()
    torch.cuda.synchronize()
    return float(a.elapsed_time(b))


def _make_code_prompt(tok, target_len: int) -> torch.Tensor:
    chat_body = (
        "Write a clean, well-typed Python implementation of an LRU cache using a doubly linked list "
        "and hash map supporting get(key) and put(key, value) in O(1) time, plus unit tests."
    )
    prefix = tok.apply_chat_template([{"role": "user", "content": chat_body}], tokenize=False) + "<|message_model|><|content_text|>"
    pids = tok.encode(prefix, add_special_tokens=False)
    if target_len <= len(pids):
        return torch.tensor(pids[-target_len:], dtype=torch.long)
    pad_need = target_len - len(pids)
    pad_ids = wikitext_chunks(tok, "train", pad_need, 1, skip=0)[0].tolist()
    return torch.tensor(pad_ids + pids, dtype=torch.long)


@torch.inference_mode()
def bench_plain_m1(dec: Inkling2LoopedDecoder, runner: Inkling2DSparkRunner, psnap: dict, prompt_len: int, n_gen: int = 128, reps: int = 3) -> dict:
    runner.restore_snapshot(psnap)
    t0 = psnap["first_tok"]
    rep, rst, buf = dec.make_step(prompt_len, t0)
    times, tokens, ref_logits = [], [], []
    for r in range(reps + 1):
        runner.restore_snapshot(psnap)
        rst()
        if r == 0:
            cur_toks = [t0]
            for _ in range(n_gen - 1):
                rep()
                ref_logits.append(buf["logits"][0].clone())
                cur_toks.append(int(buf["tok"][0]))
            tokens = cur_toks
        else:
            def run_steps():
                for _ in range(n_gen - 1):
                    rep()
            ms = _ev_ms(run_steps)
            times.append((n_gen - 1) / (ms / 1000.0))
    return {
        "tokens": tokens,
        "logits": torch.stack(ref_logits, dim=0) if ref_logits else None,
        "tokens_per_s": statistics.median(times),
        "ms_per_token": 1000.0 / statistics.median(times),
        "vram": vram_stats(),
    }


@torch.inference_mode()
def profile_stages(dec: Inkling2LoopedDecoder, runner: Inkling2DSparkRunner, psnap: dict, n_draft: int = 7) -> dict:
    drafter = runner.drafter
    M = n_draft + 1
    cand = torch.zeros((drafter.block_size,), device=dec.dev, dtype=torch.long)
    cand[0] = psnap["first_tok"]
    last_taps = psnap["last_taps"]

    for _ in range(3):
        runner.restore_snapshot(psnap)
        drafter.draft_block(cand[0], last_taps, dec._pos_gpu, cand, n_draft=n_draft)
        dec.forward_verify(cand[:M], capture_taps=True)
        drafter.append_context_tensor(dec.tap_buf[:M], dec._pos_gpu)
        dec.commit_linear(torch.tensor(4, device=dec.dev, dtype=torch.long))

    def measure(fn, iters: int = 8) -> float:
        vals = []
        for _ in range(iters):
            runner.restore_snapshot(psnap)
            vals.append(_ev_ms(fn))
        return statistics.median(vals)

    t_draft = measure(lambda: drafter.draft_block(cand[0], last_taps, dec._pos_gpu, cand, n_draft=n_draft))
    t_verify = measure(lambda: dec.forward_verify(cand[:M], capture_taps=True))
    t_append = measure(lambda: drafter.append_context_tensor(dec.tap_buf[:M], dec._pos_gpu))
    n_t = torch.tensor(4, device=dec.dev, dtype=torch.long)
    t_commit = measure(lambda: dec.commit_linear(n_t))
    runner.restore_snapshot(psnap)
    return {
        "n_draft": n_draft,
        "draft_block_ms": round(t_draft, 3),
        "target_verify_ms": round(t_verify, 3),
        "append_ctx_ms": round(t_append, 3),
        "commit_linear_ms": round(t_commit, 3),
        "sum_parts_ms": round(t_draft + t_verify + t_append + t_commit, 3),
    }


def _run_short_sections(dec, tok, drafter, runner, guard, hold_pr, code_pr, llamacpp_ref, C, args):
    hold_results: dict[tuple[str, int], dict] = {}
    code_results: dict[tuple[str, int], dict] = {}
    draft_ks = [3, 4, 5, 6, 7]

    # ---- HOLD ----
    print("\n=== 1A. HOLD Prompt (C=1728, n=128) ===", flush=True)
    psnap_hold = runner.prefill_with_snapshot(hold_pr, prefill_chunk=512)
    hold_prefill_s = round(psnap_hold["prefill_s"], 2)
    print(f"HOLD prefill_s={psnap_hold['prefill_s']:.2f}s", flush=True)
    plain_hold = bench_plain_m1(dec, runner, psnap_hold, C, n_gen=args.n_gen, reps=args.reps)
    print(f"Plain M=1 hold: {plain_hold['tokens_per_s']:.2f} tok/s ({plain_hold['ms_per_token']:.2f} ms/tok)", flush=True)
    prof_bf16 = profile_stages(dec, runner, psnap_hold, n_draft=7)
    print("Stage profile (BF16 fold_w, n_draft=7):", prof_bf16, flush=True)

    for head_mode in ["bf16", "q8"]:
        if head_mode != drafter.head_mode:
            runner.clear_graphs()
            del drafter
            gc.collect()
            torch.cuda.empty_cache()
            drafter = Inkling2DSparkDrafter.from_pretrained(dec, MODEL_DIR, max_context=4096, kv_mode="bf16", head_mode=head_mode, vram_guard=guard)
            runner = Inkling2DSparkRunner(dec, drafter)
            psnap_hold = runner.prefill_with_snapshot(hold_pr, prefill_chunk=512)
        for nd in draft_ks:
            res_h = runner.decode_from_snapshot(psnap_hold, max_new=args.n_gen, n_draft=nd, use_cuda_graph=True)
            viol, ties = _judge_spec_tokens(dec, runner, psnap_hold, plain_hold["tokens"], plain_hold["logits"], res_h["tokens"])
            assert viol == 0, f"HOLD VIOLATIONS={viol} ({head_mode}, nd={nd})"
            tps_h = [runner.decode_from_snapshot(psnap_hold, max_new=args.n_gen, n_draft=nd, use_cuda_graph=True)["tokens_per_s"] for _ in range(args.reps)]
            hold_results[(head_mode, nd)] = {
                "hold_tps": round(statistics.median(tps_h), 2),
                "hold_accept_rate": round(res_h["accept_rate"], 4),
                "hold_mean_accept": round(res_h["mean_accept"], 3),
                "hold_tpr": round(res_h["mean_tokens_per_round"], 3),
                "hold_violations": viol,
                "hold_near_ties": ties,
            }
            print(f"  HOLD head={head_mode} k={nd}: {hold_results[(head_mode, nd)]['hold_tps']:.1f} t/s (acc={res_h['mean_accept']:.2f}, tpr={res_h['mean_tokens_per_round']:.2f}, viol={viol}, ties={ties})", flush=True)

    del psnap_hold
    gc.collect()
    torch.cuda.empty_cache()

    # ---- CODE ----
    print("\n=== 1B. CODE Prompt (C=1728, n=128) ===", flush=True)
    psnap_code = runner.prefill_with_snapshot(code_pr, prefill_chunk=512)
    print(f"CODE prefill_s={psnap_code['prefill_s']:.2f}s", flush=True)
    plain_code = bench_plain_m1(dec, runner, psnap_code, C, n_gen=args.n_gen, reps=args.reps)
    print(f"Plain M=1 code: {plain_code['tokens_per_s']:.2f} tok/s ({plain_code['ms_per_token']:.2f} ms/tok)", flush=True)

    for head_mode in ["q8", "bf16"]:
        if head_mode != drafter.head_mode:
            runner.clear_graphs()
            del drafter
            gc.collect()
            torch.cuda.empty_cache()
            drafter = Inkling2DSparkDrafter.from_pretrained(dec, MODEL_DIR, max_context=4096, kv_mode="bf16", head_mode=head_mode, vram_guard=guard)
            runner = Inkling2DSparkRunner(dec, drafter)
            psnap_code = runner.prefill_with_snapshot(code_pr, prefill_chunk=512)
        for nd in draft_ks:
            res_c = runner.decode_from_snapshot(psnap_code, max_new=args.n_gen, n_draft=nd, use_cuda_graph=True)
            viol_c, ties_c = _judge_spec_tokens(dec, runner, psnap_code, plain_code["tokens"], plain_code["logits"], res_c["tokens"])
            assert viol_c == 0, f"CODE VIOLATIONS={viol_c} ({head_mode}, nd={nd})"
            tps_c = [runner.decode_from_snapshot(psnap_code, max_new=args.n_gen, n_draft=nd, use_cuda_graph=True)["tokens_per_s"] for _ in range(args.reps)]
            code_results[(head_mode, nd)] = {
                "code_tps": round(statistics.median(tps_c), 2),
                "code_accept_rate": round(res_c["accept_rate"], 4),
                "code_mean_accept": round(res_c["mean_accept"], 3),
                "code_tpr": round(res_c["mean_tokens_per_round"], 3),
                "code_violations": viol_c,
                "code_near_ties": ties_c,
                "vram": vram_stats(),
            }
            print(f"  CODE head={head_mode} k={nd}: {code_results[(head_mode, nd)]['code_tps']:.1f} t/s (acc={res_c['mean_accept']:.2f}, tpr={res_c['mean_tokens_per_round']:.2f}, viol={viol_c}, ties={ties_c})", flush=True)

    tuning_rows = []
    for head_mode in ["bf16", "q8"]:
        for nd in draft_ks:
            row = {"head_mode": head_mode, "n_draft": nd}
            row.update(hold_results[(head_mode, nd)])
            row.update(code_results[(head_mode, nd)])
            tuning_rows.append(row)

    best_tune = max(tuning_rows, key=lambda r: 0.5 * (r["hold_tps"] + r["code_tps"]))
    best_head, best_k = best_tune["head_mode"], best_tune["n_draft"]
    print(f"\nBest tuning: head={best_head}, n_draft={best_k} -> HOLD {best_tune['hold_tps']} t/s, CODE {best_tune['code_tps']} t/s", flush=True)

    # ---- Clean Unpadded Chat & LRU Code ----
    print("\n=== 1C. Clean Unpadded Chat & LRU Code (n=128) ===", flush=True)
    if drafter.head_mode != best_head:
        runner.clear_graphs()
        del drafter
        gc.collect()
        torch.cuda.empty_cache()
        drafter = Inkling2DSparkDrafter.from_pretrained(dec, MODEL_DIR, max_context=4096, kv_mode="bf16", head_mode=best_head, vram_guard=guard)
        runner = Inkling2DSparkRunner(dec, drafter)

    clean_prompts = {
        "clean_lru_code": _make_code_prompt(tok, 1024)[-len(tok.encode(tok.apply_chat_template([{"role": "user", "content": "Write a clean, well-typed Python implementation of an LRU cache using a doubly linked list and hash map supporting get(key) and put(key, value) in O(1) time, plus unit tests."}], tokenize=False) + "<|message_model|><|content_text|>", add_special_tokens=False)):].to("cuda"),
        "clean_structured_code": torch.tensor(
            tok.encode(
                tok.apply_chat_template(
                    [{"role": "user", "content": "Write Python dataclasses for TaskConfig, TaskResult, and a JSONL serializer/deserializer with strict schema validation and pytest unit tests."}],
                    tokenize=False,
                ) + "<|message_model|><|content_text|>",
                add_special_tokens=False,
            ),
            dtype=torch.long,
            device="cuda",
        ),
        "clean_chat": torch.tensor(
            tok.encode(
                tok.apply_chat_template(
                    [{"role": "user", "content": "Explain why modern CPUs use branch predictors and multi-level caches in clear technical detail."}],
                    tokenize=False,
                ) + "<|message_model|><|content_text|>",
                add_special_tokens=False,
            ),
            dtype=torch.long,
            device="cuda",
        ),
    }
    clean_results = {}
    for cname, cpr in clean_prompts.items():
        ps_cl = runner.prefill_with_snapshot(cpr, prefill_chunk=512)
        p_cl = bench_plain_m1(dec, runner, ps_cl, int(cpr.numel()), n_gen=args.n_gen, reps=args.reps)
        rcl = runner.decode_from_snapshot(ps_cl, max_new=args.n_gen, n_draft=best_k, use_cuda_graph=True)
        viol_cl, ties_cl = _judge_spec_tokens(dec, runner, ps_cl, p_cl["tokens"], p_cl["logits"], rcl["tokens"])
        assert viol_cl == 0, f"{cname} VIOLATIONS={viol_cl}"
        tps_cl = [runner.decode_from_snapshot(ps_cl, max_new=args.n_gen, n_draft=best_k, use_cuda_graph=True)["tokens_per_s"] for _ in range(args.reps)]
        clean_results[cname] = {
            "prompt_len": int(cpr.numel()),
            "head_mode": best_head,
            "n_draft": best_k,
            "plain_tps": round(p_cl["tokens_per_s"], 2),
            "dspark_tps": round(statistics.median(tps_cl), 2),
            "accept_rate": round(rcl["accept_rate"], 4),
            "mean_accept": round(rcl["mean_accept"], 3),
            "tpr": round(rcl["mean_tokens_per_round"], 3),
            "violations": viol_cl,
            "near_ties": ties_cl,
        }
        print(
            f"  {cname} (len={int(cpr.numel())}): plain={clean_results[cname]['plain_tps']:.1f} t/s | "
            f"DSpark={clean_results[cname]['dspark_tps']:.1f} t/s (acc={clean_results[cname]['mean_accept']:.2f}, tpr={clean_results[cname]['tpr']:.2f}, viol={viol_cl})",
            flush=True,
        )
        del ps_cl

    code_prefill_s = round(psnap_code["prefill_s"], 2)
    del psnap_code
    out_data = {
        "model": "thinkingmachines/Inkling-2-Mini",
        "gpu": torch.cuda.get_device_name(0),
        "llamacpp_ref": llamacpp_ref,
        "plain_m1_c1728": {
            "hold_tps": round(plain_hold["tokens_per_s"], 2),
            "code_tps": round(plain_code["tokens_per_s"], 2),
            "hold_prefill_s": hold_prefill_s,
            "code_prefill_s": code_prefill_s,
            "vram_gb": round(plain_hold["vram"]["used_gb"], 2),
        },
        "stage_profile_bf16_k7": prof_bf16,
        "tuning_c1728": tuning_rows,
        "best_config": {"head_mode": best_head, "n_draft": best_k},
        "clean_chat_code": clean_results,
        "context_sweep": [],
    }
    return out_data, drafter, runner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--contexts", nargs="+", type=int, default=[2048, 8192, 32768, 65536, 131072])
    ap.add_argument("--n-gen", type=int, default=128)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()

    if args.resume and OUT_JSON.exists():
        out_data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        best_head = out_data["best_config"]["head_mode"]
        best_k = int(out_data["best_config"]["n_draft"])
        done_pairs = {(int(r["context"]), r["kv_mode"]) for r in out_data.get("context_sweep", []) if not r.get("skipped")}
        # Remove any stale skipped entries for contexts we are about to re-run
        out_data["context_sweep"] = [r for r in out_data.get("context_sweep", []) if (int(r["context"]), r["kv_mode"]) in done_pairs or int(r["context"]) not in args.contexts]
        dec = Inkling2LoopedDecoder.from_pretrained(MODEL_DIR, max_context=4096, kv_mode="bf16", device="cuda", vram_ceiling_gb=30.0)
        guard = dec.guard
        tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
        drafter = Inkling2DSparkDrafter.from_pretrained(dec, MODEL_DIR, max_context=4096, kv_mode="bf16", head_mode=best_head, vram_guard=guard)
        runner = Inkling2DSparkRunner(dec, drafter)
        print(f"Resuming from {OUT_JSON} (best={best_head}, k={best_k}, done={len(done_pairs)} pairs)", flush=True)
    else:
        done_pairs = set()
        dec = Inkling2LoopedDecoder.from_pretrained(MODEL_DIR, max_context=4096, kv_mode="bf16", device="cuda", vram_ceiling_gb=30.0)
        guard = dec.guard
        tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
        drafter = Inkling2DSparkDrafter.from_pretrained(dec, MODEL_DIR, max_context=4096, kv_mode="bf16", head_mode="bf16", vram_guard=guard)
        runner = Inkling2DSparkRunner(dec, drafter)

        C = 1728
        print("Preparing C=1728 prompts...", flush=True)
        hold_pr = wikitext_chunks(tok, "train", C, 1, skip=math.ceil(1228800 / C))[0].to("cuda")
        code_pr = _make_code_prompt(tok, C).to("cuda")

        llamacpp_ref = {}
        if LLAMACPP_JSON.exists():
            raw_lc = json.loads(LLAMACPP_JSON.read_text(encoding="utf-8"))
            row0 = raw_lc["rows"][0]
            llamacpp_ref = {
                "config": row0["config"],
                "ms_per_token": row0["ms_per_token"],
                "tokens_per_s": 1000.0 / row0["ms_per_token"],
            }
            print(f"llama.cpp Q4_K_M ref: {llamacpp_ref['tokens_per_s']:.2f} tok/s ({llamacpp_ref['ms_per_token']:.2f} ms/tok)", flush=True)

        out_data, drafter, runner = _run_short_sections(dec, tok, drafter, runner, guard, hold_pr, code_pr, llamacpp_ref, C, args)
        best_head = out_data["best_config"]["head_mode"]
        best_k = int(out_data["best_config"]["n_draft"])
        if args.profile_only:
            OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
            OUT_JSON.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
            print(f"Wrote profile JSON to {OUT_JSON}", flush=True)
            return

    print(f"\n=== 3. Long-Context Sweep ({args.contexts}) ===", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    if drafter.head_mode != best_head:
        runner.clear_graphs()
        del drafter
        gc.collect()
        torch.cuda.empty_cache()
        drafter = Inkling2DSparkDrafter.from_pretrained(dec, MODEL_DIR, max_context=4096, kv_mode="bf16", head_mode=best_head, vram_guard=guard)
        runner = Inkling2DSparkRunner(dec, drafter)

    for ctx in args.contexts:
        prompt_len = ctx - 320 if ctx >= 2048 else ctx - 128
        need = prompt_len + args.n_gen + 64
        pr_hold = wikitext_chunks(tok, "train", prompt_len, 1, skip=math.ceil(1228800 / prompt_len))[0].to("cuda")
        pr_code = _make_code_prompt(tok, prompt_len).to("cuda")

        kv_modes = ["bf16", "int8", "int4"] if ctx <= 32768 else ["int4", "int8", "bf16"]
        if ctx == 131072:
            kv_modes = ["int4", "int8"]
        for kvm in kv_modes:
            if (ctx, kvm) in done_pairs:
                print(f"  ctx={ctx:6d} kv={kvm:4s} -> already recorded, skipping", flush=True)
                continue
            dspark_kv = "bf16" if ctx <= 32768 else "int8"
            draft_win = 2048 if ctx >= 16384 else 0
            try:
                runner.clear_graphs()
                dec._step_cache.clear()
                gc.collect()
                torch.cuda.empty_cache()
                dec.set_max_len(need, kv_mode=kvm)
                drafter.set_max_len(need, kv_mode=dspark_kv, draft_window=draft_win)
                gc.collect()
                torch.cuda.empty_cache()

                pf_chunk = 512 if ctx <= 32768 else 256
                ps_h = runner.prefill_with_snapshot(pr_hold, prefill_chunk=pf_chunk)
                p_h = bench_plain_m1(dec, runner, ps_h, prompt_len, n_gen=args.n_gen, reps=min(2, args.reps))

                rh0 = runner.decode_from_snapshot(ps_h, max_new=args.n_gen, n_draft=best_k, use_cuda_graph=True)
                viol_h, ties_h = _judge_spec_tokens(dec, runner, ps_h, p_h["tokens"], p_h["logits"], rh0["tokens"])
                assert viol_h == 0, f"EXACTNESS FAIL ctx={ctx} kv={kvm} viol={viol_h}"
                tps_h = [runner.decode_from_snapshot(ps_h, max_new=args.n_gen, n_draft=best_k, use_cuda_graph=True)["tokens_per_s"] for _ in range(args.reps)]
                hold_adapt_tps = None
                if ctx >= 32768:
                    rha0 = runner.decode_from_snapshot(ps_h, max_new=args.n_gen, n_draft=best_k, use_cuda_graph=True, adaptive=True, min_round_tokens=2.1)
                    viol_ha, _ = _judge_spec_tokens(dec, runner, ps_h, p_h["tokens"], p_h["logits"], rha0["tokens"])
                    assert viol_ha == 0, f"ADAPTIVE EXACTNESS FAIL ctx={ctx} kv={kvm} viol={viol_ha}"
                    tps_ha = [runner.decode_from_snapshot(ps_h, max_new=args.n_gen, n_draft=best_k, use_cuda_graph=True, adaptive=True, min_round_tokens=2.1)["tokens_per_s"] for _ in range(args.reps)]
                    hold_adapt_tps = round(statistics.median(tps_ha), 2)
                del ps_h

                ps_c = runner.prefill_with_snapshot(pr_code, prefill_chunk=pf_chunk)
                rc0 = runner.decode_from_snapshot(ps_c, max_new=args.n_gen, n_draft=best_k, use_cuda_graph=True)
                tps_c = [runner.decode_from_snapshot(ps_c, max_new=args.n_gen, n_draft=best_k, use_cuda_graph=True)["tokens_per_s"] for _ in range(args.reps)]
                del ps_c

                vs = vram_stats()
                rec = {
                    "context": ctx,
                    "prompt_len": prompt_len,
                    "kv_mode": kvm,
                    "dspark_kv": dspark_kv,
                    "draft_window": draft_win,
                    "plain_hold_tps": round(p_h["tokens_per_s"], 2),
                    "dspark_hold_tps": round(statistics.median(tps_h), 2),
                    "dspark_hold_adaptive_tps": hold_adapt_tps,
                    "hold_accept_rate": round(rh0["accept_rate"], 4),
                    "hold_mean_accept": round(rh0["mean_accept"], 3),
                    "hold_violations": viol_h,
                    "hold_near_ties": ties_h,
                    "dspark_code_tps": round(statistics.median(tps_c), 2),
                    "code_accept_rate": round(rc0["accept_rate"], 4),
                    "code_mean_accept": round(rc0["mean_accept"], 3),
                    "prefill_hold_s": round(rh0["prefill_s"], 2),
                    "vram_used_gb": round(vs["used_gb"], 2),
                    "exact_0_viol": True,
                }
                out_data["context_sweep"].append(rec)
                adapt_str = f" adapt={hold_adapt_tps:5.1f}" if hold_adapt_tps is not None else ""
                print(
                    f"  ctx={ctx:6d} kv={kvm:4s} win={draft_win:4d} | plain={rec['plain_hold_tps']:6.1f} | "
                    f"DSpark hold={rec['dspark_hold_tps']:6.1f}{adapt_str} (acc={rec['hold_mean_accept']:.2f}) | "
                    f"code={rec['dspark_code_tps']:6.1f} (acc={rec['code_mean_accept']:.2f}) | VRAM={rec['vram_used_gb']:.2f} GiB",
                    flush=True,
                )
            except (torch.OutOfMemoryError, VRAMBudgetError) as e:
                print(f"  ctx={ctx:6d} kv={kvm:4s} -> SKIPPED (VRAM ceiling: {e})", flush=True)
                out_data["context_sweep"].append({"context": ctx, "kv_mode": kvm, "skipped": str(e)})
                torch.cuda.empty_cache()
            OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
            OUT_JSON.write_text(json.dumps(out_data, indent=2), encoding="utf-8")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\nSaved complete Inkling-2-Mini results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
