"""Gemma 4 26B-A4B QAT MoE + 0.80 GB Assistant correctness gate and 2k-128k throughput sweep."""

import argparse
import gc
import json
import math
import statistics
import sys
from pathlib import Path

import torch
import yaml
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "radan-engine" / "src"))
sys.path.insert(0, str(ROOT / "src"))

from decoder_gate import judge  # noqa: E402
from lever_bench import ev_ms  # noqa: E402
from ple.data import wikitext_chunks  # noqa: E402
from radan_engine.adaptive_spec import AdaptiveSpecRunner  # noqa: E402
from radan_engine.gemma4_assistant import (  # noqa: E402
    Gemma4Assistant,
    Gemma4AssistantLadder,
    Gemma4AssistantTreeSpec,
)
from radan_engine.gemma4_moe_decode import Gemma4MoEDecoder  # noqa: E402
from radan_engine.vram import VRAMBudgetError, VRAMGuard, vram_stats  # noqa: E402

GIB = float(1024 ** 3)


def _oom(exc: Exception) -> bool:
    return isinstance(exc, (torch.OutOfMemoryError, VRAMBudgetError)) or "out of memory" in str(exc).lower()


def _judge_masked(dec: Gemma4MoEDecoder, logits: torch.Tensor, toks: torch.Tensor) -> tuple[int, int]:
    if dec._eos_idx is not None:
        logits = logits.clone()
        logits.index_fill_(-1, dec._eos_idx, float("-inf"))
    return judge(logits, toks)


def _time_replay(fn, reset_fn, reps: int, n_out_tensor: torch.Tensor, acc_tensor: torch.Tensor, rounds_tensor: torch.Tensor, k_div: int):
    ts, accs, tprs = [], [], []
    for _ in range(reps + 1):
        reset_fn()
        ms, ntok = ev_ms(lambda: fn())
        ts.append(ms / ntok)
        rnds = max(1, int(rounds_tensor))
        acc = int(acc_tensor)
        accs.append(acc / max(1, rnds * k_div))
        tprs.append((acc + rnds) / rnds)
    return statistics.median(ts[1:]), statistics.mean(accs[1:]), statistics.mean(tprs[1:])


def run_correctness_gate(
    dec: Gemma4MoEDecoder,
    asst: Gemma4Assistant,
    tok,
    guard: VRAMGuard,
    llamacpp_json: Path,
    prefill_chunk: int = 1024,
    n_check: int = 128,
) -> dict:
    """Verify Q4_0 MoE + Q6_K embed/head + Shared-KV Assistant against unfused ref & llama.cpp."""
    Cn, C = 2048, 2048 - 320
    need = C + n_check + 64 + 8 * 7
    dec.set_kv("bf16", vram_guard=guard)
    dec.set_max_len(need, vram_guard=guard)
    asst.set_max_len(need)
    pr = wikitext_chunks(tok, "train", C, 1, skip=math.ceil(1228800 / C))[0].to(dec.dev)

    dec.compile_step(False)
    asst.compile_step(False)

    ladder = Gemma4AssistantLadder(dec, asst, ks=(0, 2, 4), max_new=n_check)
    f1, hl = ladder.prefill_long(pr, chunk=prefill_chunk)
    sm = dec.snapshot()

    def reset_l():
        dec.restore(sm)
        ladder.reset(C, f1, hl)

    ladder.capture(reset_l)

    reset_l()
    toks_plain, _, _ = ladder.generate_fixed(0, n_check)

    reset_l()
    toks_asst4, rnd4, acc4 = ladder.generate_fixed(4, n_check)
    asst4_accept = acc4 / max(1, rnd4 * 4)

    runner = AdaptiveSpecRunner(ladder.spec_handles())
    runner.calibrate(reset_l, warmup=1, iters=3)
    reset_l()
    stats_ad = runner.run(n_check)
    toks_adapt = ladder.buf["out"][:n_check].clone()
    del ladder, runner

    tree = Gemma4AssistantTreeSpec(dec, asst, max_new=n_check)

    def reset_t():
        dec.restore(sm)
        tree.reset(C, f1, hl)

    tree.capture(reset_t)
    reset_t()
    toks_tree, rnd_t, acc_t = tree.generate(n_check)
    tree_tpr = (acc_t + rnd_t) / max(1, rnd_t)
    del tree
    torch.cuda.empty_cache()

    # Unfused pure PyTorch SDPA/no-KVStore reference judge
    dec.compile_step(False)
    dec.set_kv(None, vram_guard=guard)
    dec.set_max_len(need, vram_guard=guard)

    fl = dec.prefill_chunked(pr, chunk=prefill_chunk, logits_rows=1)[-1:].float()
    sm_ref = dec.snapshot()

    checks = {}
    plain_list = toks_plain.tolist()
    for name, tk in [
        ("plain", toks_plain),
        ("asst4", toks_asst4),
        ("adaptive", toks_adapt),
        ("tree7", toks_tree),
    ]:
        dec.restore(sm_ref)
        ext = dec.prefill_chunked(tk[:-1], start=C, chunk=prefill_chunk, logits_rows=n_check - 1).float()
        v, nt = _judge_masked(dec, torch.cat([fl, ext]), tk)
        match_plain = sum(int(a == b) for a, b in zip(tk.tolist(), plain_list))
        checks[name] = {"violations": v, "near_ties": nt, "match_plain": match_plain, "n": n_check}
        extra = ""
        if name == "asst4":
            checks[name]["accept"] = asst4_accept
            extra = f" accept={asst4_accept:.2f}"
        elif name == "adaptive":
            checks[name]["accept"] = stats_ad.accept_rate
            extra = f" accept={stats_ad.accept_rate:.2f}"
        elif name == "tree7":
            checks[name]["tpr"] = tree_tpr
            extra = f" tpr={tree_tpr:.2f}"
        print(f"[gate] {name:10s}: violations={v} near_ties={nt} match_plain={match_plain}/{n_check}{extra}", flush=True)

    if llamacpp_json.exists():
        lcpp_data = json.loads(llamacpp_json.read_text(encoding="utf-8"))
        lcpp_row = next((r for r in lcpp_data["rows"] if r.get("config") == "it"), lcpp_data["rows"][0])
        lcpp_toks = lcpp_row["tokens"][:n_check]
        dec.restore(sm_ref)
        tl = torch.tensor(lcpp_toks, device=dec.dev, dtype=torch.long)
        ext = dec.prefill_chunked(tl[:-1], start=C, chunk=prefill_chunk, logits_rows=len(lcpp_toks) - 1).float()
        v_lc, nt_lc = _judge_masked(dec, torch.cat([fl, ext]), tl)
        prefix = 0
        for a, b in zip(plain_list, lcpp_toks):
            if a != b:
                break
            prefix += 1
        agree = sum(int(a == b) for a, b in zip(plain_list, lcpp_toks))
        checks["llamacpp_vs_radan"] = {
            "violations_under_radan_ref": v_lc,
            "near_ties": nt_lc,
            "prefix_exact_match": prefix,
            "token_agree": agree,
            "n": len(lcpp_toks),
            "first_10_radan": plain_list[:10],
            "first_10_llamacpp": lcpp_toks[:10],
        }
        print(
            f"[gate] llamacpp  : violations={v_lc} near_ties={nt_lc} prefix={prefix}/{len(lcpp_toks)} "
            f"agree={agree}/{len(lcpp_toks)}",
            flush=True,
        )

    dec.set_kv("bf16", vram_guard=guard)
    guard.assert_no_spill("gemma4_26b_gate", quiet=True)
    return {"context": Cn, "prompt_len": C, "n": n_check, "checks": checks}


def bench_context(
    dec: Gemma4MoEDecoder,
    asst: Gemma4Assistant,
    tok,
    guard: VRAMGuard,
    Cn: int,
    kv_mode: str,
    n_new: int,
    reps: int,
    prefill_chunk: int,
    asst_ks: list[int],
    draft_sink: int,
    draft_window: int,
) -> dict:
    """Measure plain, asst k=2..4, AdaptiveSpecRunner, windowed Asst4 (>=32k), and Tree7."""
    C = Cn - 320
    k_max = max(asst_ks + [6])
    need = C + n_new + 64 + 8 * (k_max + 1)
    row: dict = {"context": Cn, "prompt_len": C, "kv_mode": kv_mode}

    try:
        torch.cuda.reset_peak_memory_stats(dec.dev)
        dec.set_kv(kv_mode, vram_guard=guard)
        dec.set_max_len(need, vram_guard=guard)
        asst.set_max_len(need)

        pr = wikitext_chunks(tok, "train", C, 1, skip=math.ceil(1228800 / C))[0].to(dec.dev)
        dec.compile_step(False)
        asst.compile_step(False)

        ks_ladder = tuple(sorted(set([0] + asst_ks)))
        ladder = Gemma4AssistantLadder(dec, asst, ks=ks_ladder, max_new=n_new)
        f1, hl = ladder.prefill_long(pr, chunk=prefill_chunk)
        sm = dec.snapshot()
        guard.assert_no_spill(f"prefill_{kv_mode}_C={Cn}", quiet=True)
    except Exception as exc:  # noqa: BLE001
        if not _oom(exc):
            raise
        row["error"] = f"does not fit ({exc})"
        st = vram_stats()
        row["used_vram_gb"] = round(st["used_gb"], 3)
        row["free_vram_gb"] = round(st["free_gb"], 3)
        print(f"C={Cn} kv={kv_mode}: {row['error']}", flush=True)
        return row

    def reset_ladder():
        dec.restore(sm)
        ladder.reset(C, f1, hl)

    ladder.capture(reset_ladder)

    # 1. Plain (k=0) and fixed Assistant k=2,3,4
    for k in ks_ladder:
        cfg_name = "plain" if k == 0 else f"asst{k}"
        fn = ladder.graphs[k].replay
        ts, accs = [], []
        for _ in range(reps + 1):
            reset_ladder()

            def _run_fixed():
                while int(ladder.buf["n_out"]) < n_new:
                    fn()
                return int(ladder.buf["n_out"]) - 1

            ms, ntok = ev_ms(_run_fixed)
            ts.append(ms / ntok)
            if k > 0:
                accs.append(int(ladder.buf["accepted"]) / max(1, int(ladder.buf["rounds"]) * k))
        row[f"{cfg_name}_ms"] = statistics.median(ts[1:])
        row[f"{cfg_name}_tps"] = 1000.0 / row[f"{cfg_name}_ms"]
        if k > 0:
            row[f"{cfg_name}_accept"] = statistics.mean(accs[1:])

    # 2. AdaptiveSpecRunner over (0, 2, 3, 4)
    runner = AdaptiveSpecRunner(ladder.spec_handles())
    costs = runner.calibrate(reset_ladder, warmup=2, iters=6)
    ts, accs = [], []
    last_stats = None
    for _ in range(reps + 1):
        reset_ladder()
        ms, stats = ev_ms(lambda: runner.run(n_new))
        ntok = int(ladder.buf["n_out"]) - 1
        ts.append(ms / ntok)
        accs.append(stats.accept_rate)
        last_stats = stats
    row["adaptive_ms"] = statistics.median(ts[1:])
    row["adaptive_tps"] = 1000.0 / row["adaptive_ms"]
    row["adaptive_accept"] = statistics.mean(accs[1:])
    row["adaptive_rounds_by_k"] = {str(k): v for k, v in last_stats.rounds_by_k.items()}
    row["adaptive_probes"] = last_stats.probes
    row["adaptive_cost_ms"] = {str(k): round(v, 3) for k, v in costs.items()}
    del ladder, runner
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Sink+Window Assistant ladder + Adaptive (for >= 32k on full layer 29)
    if Cn >= 32768 and dec.kv is not None:
        try:
            lad_w = Gemma4AssistantLadder(
                dec, asst, ks=ks_ladder, sink=draft_sink, window=draft_window, max_new=n_new
            )
            reset_lw = lambda: (dec.restore(sm), lad_w.reset(C, f1, hl))  # noqa: E731
            lad_w.capture(reset_lw)
            for mk in asst_ks:
                ts, accs = [], []
                for _ in range(reps + 1):
                    reset_lw()

                    def _run_w(kk=mk):
                        while int(lad_w.buf["n_out"]) < n_new:
                            lad_w.graphs[kk].replay()
                        return int(lad_w.buf["n_out"]) - 1

                    ms, ntok = ev_ms(_run_w)
                    ts.append(ms / ntok)
                    accs.append(int(lad_w.buf["accepted"]) / max(1, int(lad_w.buf["rounds"]) * mk))
                row[f"asst{mk}_win_ms"] = statistics.median(ts[1:])
                row[f"asst{mk}_win_tps"] = 1000.0 / row[f"asst{mk}_win_ms"]
                row[f"asst{mk}_win_accept"] = statistics.mean(accs[1:])

            run_w = AdaptiveSpecRunner(lad_w.spec_handles())
            costs_w = run_w.calibrate(reset_lw, warmup=2, iters=6)
            ts, accs = [], []
            last_sw = None
            for _ in range(reps + 1):
                reset_lw()
                ms, stats_w = ev_ms(lambda: run_w.run(n_new))
                ntok = int(lad_w.buf["n_out"]) - 1
                ts.append(ms / ntok)
                accs.append(stats_w.accept_rate)
                last_sw = stats_w
            row["adaptive_win_ms"] = statistics.median(ts[1:])
            row["adaptive_win_tps"] = 1000.0 / row["adaptive_win_ms"]
            row["adaptive_win_accept"] = statistics.mean(accs[1:])
            row["adaptive_win_rounds_by_k"] = {str(k): v for k, v in last_sw.rounds_by_k.items()}
            row["adaptive_win_cost_ms"] = {str(k): round(v, 3) for k, v in costs_w.items()}
            del lad_w, run_w
        except Exception as exc:  # noqa: BLE001
            if not _oom(exc):
                raise
            row["asst_win_error"] = "does not fit"
        gc.collect()
        torch.cuda.empty_cache()

    # 4. Tree7 (T=7 binary-root shared-KV tree)
    try:
        sw_s = draft_sink if Cn >= 32768 else None
        sw_w = draft_window if Cn >= 32768 else None
        tree = Gemma4AssistantTreeSpec(dec, asst, sink=sw_s, window=sw_w, max_new=n_new)
        reset_tr = lambda: (dec.restore(sm), tree.reset(C, f1, hl))  # noqa: E731
        tree.capture(reset_tr)
        ts, tprs, accs = [], [], []
        for _ in range(reps + 1):
            reset_tr()

            def _run_tree():
                while int(tree.buf["n_out"]) < n_new:
                    tree.graph.replay()
                return int(tree.buf["n_out"]) - 1

            ms, ntok = ev_ms(_run_tree)
            ts.append(ms / ntok)
            rnds = max(1, int(tree.buf["rounds"]))
            acc = int(tree.buf["accepted"])
            tprs.append((acc + rnds) / rnds)
            accs.append(acc / (rnds * 3))
        row["tree7_ms"] = statistics.median(ts[1:])
        row["tree7_tps"] = 1000.0 / row["tree7_ms"]
        row["tree7_tpr"] = statistics.mean(tprs[1:])
        row["tree7_accept"] = statistics.mean(accs[1:])
        del tree
    except Exception as exc:  # noqa: BLE001
        if not _oom(exc):
            raise
        row["tree7_error"] = "does not fit"
    gc.collect()
    torch.cuda.empty_cache()

    st_vram = vram_stats()
    row["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(dec.dev) / GIB, 3)
    row["used_vram_gb"] = round(st_vram["used_gb"], 3)
    row["free_vram_gb"] = round(st_vram["free_gb"], 3)
    summary = "  ".join(
        f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v}"
        for k, v in row.items()
        if k.endswith(("tps", "accept", "tpr", "error", "vram_gb"))
    )
    print(f"C={Cn} kv={kv_mode}: {summary}", flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/gemma4_26b_qat.yaml")
    ap.add_argument("--bf16-contexts", type=int, nargs="*", default=[2048, 8192, 32768, 65536, 131072])
    ap.add_argument("--int8-contexts", type=int, nargs="*", default=[32768, 65536, 131072])
    ap.add_argument("--int4-contexts", type=int, nargs="*", default=[32768, 131072])
    ap.add_argument("--asst-ks", type=int, nargs="*", default=[2, 3, 4])
    ap.add_argument("--asst-head", choices=["bf16", "q8_0"], default="q8_0")
    ap.add_argument("--draft-window", type=int, default=2048)
    ap.add_argument("--draft-sink", type=int, default=64)
    ap.add_argument("--ignore-eos", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--prefill-chunk", type=int, default=1024)
    ap.add_argument("--vram-ceiling", type=float, default=30.0)
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--gate-only", action="store_true")
    ap.add_argument("--out", default="results/processed/decode_levers/gemma4_26b/gemma4_26b_tps.json")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    gguf_path = cfg["model"]["gguf"]
    asst_path = cfg["model"]["path"]
    tok = AutoTokenizer.from_pretrained(asst_path, local_files_only=True)

    guard = VRAMGuard(ceiling_gb=args.vram_ceiling)
    guard.snapshot("gemma4_26b_init")

    dec = Gemma4MoEDecoder.from_gguf(gguf_path, max_len=2048, kv_mode="bf16", vram_guard=guard)
    asst = Gemma4Assistant.from_pretrained(
        asst_path,
        max_len=2048,
        quant_head=(None if args.asst_head == "bf16" else "q8_0"),
        vram_guard=guard,
    )
    if args.ignore_eos:
        eos_ids = (1, 106)
        dec.set_eos_mask(eos_ids)
        asst.set_eos_mask(eos_ids)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: dict = {
        "model": cfg["model"]["id"],
        "revision": cfg["model"]["revision"],
        "gguf": gguf_path,
        "assistant": asst_path,
        "args": vars(args),
        "gate": None,
        "rows": [],
    }

    with torch.inference_mode():
        if not args.no_gate:
            lcpp_ref = ROOT / "results/processed/decode_levers/llamacpp_b12720/kv/gemma-4-26B-A4B-it-qat-q4_0_llamacpp_ctx1728_kvbf16.json"
            results["gate"] = run_correctness_gate(
                dec, asst, tok, guard, lcpp_ref, prefill_chunk=args.prefill_chunk, n_check=128
            )
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

        if not args.gate_only:
            schedule = (
                [("bf16", c) for c in args.bf16_contexts]
                + [("int8", c) for c in args.int8_contexts]
                + [("int4", c) for c in args.int4_contexts]
            )
            for kv_mode, Cn in schedule:
                row = bench_context(
                    dec, asst, tok, guard, Cn, kv_mode, args.n, args.reps,
                    args.prefill_chunk, args.asst_ks, args.draft_sink, args.draft_window,
                )
                results["rows"].append(row)
                out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
                gc.collect()
                torch.cuda.empty_cache()

    dec.compile_step(False)
    asst.compile_step(False)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
