"""Bonsai 2.5 27B GGUF correctness gate and throughput sweep (radan_engine vs llama.cpp)."""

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
from lever_bench import ev_ms, mode, spec_loop  # noqa: E402
from ple.data import wikitext_chunks  # noqa: E402
from radan_engine.adaptive_spec import AdaptiveSpecRunner  # noqa: E402
from radan_engine.mtp_spec import MTPLayer, MTPSelfSpec, MTPSpecLadder, MTPTreeSpec  # noqa: E402
from radan_engine.qwen35_decode import Qwen35Decoder  # noqa: E402
from radan_engine.vram import VRAMBudgetError, VRAMGuard, estimate_kv_bytes, vram_stats  # noqa: E402

GIB = float(1024 ** 3)


def _oom(exc: Exception) -> bool:
    return isinstance(exc, (torch.OutOfMemoryError, VRAMBudgetError)) or "out of memory" in str(exc).lower()


def _kv_bytes_total(dec: Qwen35Decoder, mtp: MTPLayer, max_len: int, kv_mode: str | None) -> int:
    # Main model has n_attn KV layers + 1 MTP layer (int8 when windowed, else bf16)
    main_kv = estimate_kv_bytes(dec.n_attn, dec.nkv, dec.hd, max_len, mode=kv_mode)
    mtp_m = mtp.kv_mode if mtp.draft_window > 0 else "bf16"
    mtp_kv = estimate_kv_bytes(1, dec.nkv, dec.hd, max_len, mode=mtp_m)
    return main_kv + mtp_kv


def _judge_masked(dec: Qwen35Decoder, logits: torch.Tensor, toks: torch.Tensor) -> tuple[int, int]:
    if getattr(dec, "_eos_idx", None) is not None:
        logits = logits.clone()
        logits.index_fill_(-1, dec._eos_idx, float("-inf"))
    return judge(logits, toks)


def run_correctness_gate(
    dec: Qwen35Decoder,
    mtp: MTPLayer,
    tok,
    guard: VRAMGuard,
    llamacpp_json: Path,
    prefill_chunk: int = 2048,
    n_check: int = 128,
) -> dict:
    """Verify exactness of fused KVStore('bf16') l12c / mtp3 / adaptive / tree7 vs unfused SDPA/ref and llama.cpp."""
    Cn, C = 2048, 2048 - 320
    need = C + n_check + 64 + 8 * 7
    dec.set_kv("bf16")
    dec.set_max_len(need)
    mtp.ensure_len()
    pr = wikitext_chunks(tok, "train", C, 1, skip=math.ceil(1228800 / C))[0].to(dec.dev)

    mode(dec, "fast", "fused")
    dec.compile_step(True)

    # Prefill main + MTP caches cleanly
    ss3 = MTPSelfSpec(dec, mtp, 3, max_new=n_check)
    f1, hl = ss3.prefill_long(pr, chunk=prefill_chunk)
    sm = dec.snapshot()

    # 1. l12c plain 1-token CUDA graph
    dec.restore(sm)
    rep, rst, buf = dec.make_step(C, f1)
    dec.restore(sm)
    rst()
    toks_l12c = [f1]
    for _ in range(n_check - 1):
        rep()
        toks_l12c.append(int(buf["tok"]))
    del rep, rst, buf

    # 2. mtp3
    reset_ss3 = lambda: (dec.restore(sm), ss3.reset(C, f1, hl))  # noqa: E731
    ss3.capture(pr, reset_ss3)
    reset_ss3()
    spec_loop(ss3, 1, n_check)
    toks_mtp3 = ss3.buf["out"][:n_check].tolist()
    del ss3

    # 3. adaptive(0, 2, 3, 4)
    ladder = MTPSpecLadder(dec, mtp, ks=(0, 2, 3, 4), max_new=n_check)

    def reset_ladder():
        dec.restore(sm)
        ladder.reset(C, f1, hl)

    ladder.capture(reset_ladder)
    runner = AdaptiveSpecRunner(ladder.handles())
    runner.calibrate(reset_ladder, warmup=1, iters=3)
    reset_ladder()
    runner.run(n_check)
    toks_adapt = ladder.buf["out"][:n_check].tolist()
    del ladder, runner

    # 4. tree7 (T=7 2-branch depth-3 tree)
    tree = MTPTreeSpec(dec, mtp, max_new=n_check)
    reset_tree = lambda: (dec.restore(sm), tree.reset(C, f1, hl))  # noqa: E731
    tree.capture(reset_tree)
    reset_tree()
    while int(tree.buf["n_out"]) < n_check:
        tree.graph.replay()
    toks_tree = tree.buf["out"][:n_check].tolist()
    del tree
    torch.cuda.empty_cache()

    # Unfused pure PyTorch reference teacher-forced judge (attn='sdpa', rope='ref', no KVStore, compile_step=False)
    dec.compile_step(False)
    dec.set_kv(None)
    dec.set_max_len(need)
    mode(dec, "sdpa", "ref")

    fl = dec.prefill_chunked(pr, chunk=prefill_chunk, logits_rows=1)[-1:].float()
    sm_ref = dec.snapshot()

    checks = {}
    for name, tk in [("l12c", toks_l12c), ("mtp3", toks_mtp3), ("adaptive", toks_adapt), ("tree7", toks_tree)]:
        dec.restore(sm_ref)
        t = torch.tensor(tk, device=dec.dev, dtype=torch.long)
        ext = dec.prefill_chunked(t[:-1], start=C, chunk=prefill_chunk, logits_rows=n_check - 1).float()
        v, nt = _judge_masked(dec, torch.cat([fl, ext]), t)
        match_l12c = sum(int(a == b) for a, b in zip(tk, toks_l12c))
        checks[name] = {"violations": v, "near_ties": nt, "match_l12c": match_l12c, "n": n_check}
        print(f"[gate] {name:10s}: violations={v} near_ties={nt} match_l12c={match_l12c}/{n_check}", flush=True)

    if llamacpp_json.exists():
        lcpp_data = json.loads(llamacpp_json.read_text(encoding="utf-8"))
        lcpp_row = next((r for r in lcpp_data["rows"] if r.get("config") == "mtp" and r.get("k") == 0), lcpp_data["rows"][0])
        lcpp_toks = lcpp_row["tokens"][:n_check]
        dec.restore(sm_ref)
        tl = torch.tensor(lcpp_toks, device=dec.dev, dtype=torch.long)
        ext = dec.prefill_chunked(tl[:-1], start=C, chunk=prefill_chunk, logits_rows=len(lcpp_toks) - 1).float()
        v_lc, nt_lc = _judge_masked(dec, torch.cat([fl, ext]), tl)
        prefix = 0
        for a, b in zip(toks_l12c, lcpp_toks):
            if a != b:
                break
            prefix += 1
        agree = sum(int(a == b) for a, b in zip(toks_l12c, lcpp_toks))
        checks["llamacpp_vs_radan"] = {
            "violations_under_radan_ref": v_lc,
            "near_ties": nt_lc,
            "prefix_exact_match": prefix,
            "token_agree": agree,
            "n": len(lcpp_toks),
            "first_10_radan": toks_l12c[:10],
            "first_10_llamacpp": lcpp_toks[:10],
        }
        print(
            f"[gate] llamacpp  : violations={v_lc} near_ties={nt_lc} prefix={prefix}/{len(lcpp_toks)} "
            f"agree={agree}/{len(lcpp_toks)}",
            flush=True,
        )

    dec.set_kv("bf16")
    guard.assert_no_spill("correctness_gate", quiet=True)
    return {"context": Cn, "prompt_len": C, "n": n_check, "checks": checks}


def bench_context(
    dec: Qwen35Decoder,
    mtp: MTPLayer,
    tok,
    guard: VRAMGuard,
    Cn: int,
    kv_mode: str,
    n_new: int,
    reps: int,
    prefill_chunk: int,
    mtp_ks: list[int],
) -> dict:
    """Measure l12c, mtp k=2..4, and AdaptiveSpecRunner(0,2,3,4) for one (context, kv_mode)."""
    C = Cn - 320
    k_max = max(mtp_ks + [6])
    slack = 64 + 8 * (k_max + 1)
    need = C + n_new + slack
    row: dict = {"context": Cn, "prompt_len": C, "kv_mode": kv_mode}

    try:
        dec.set_kv(kv_mode)
        cur_need = _kv_bytes_total(dec, mtp, dec.max_len, kv_mode)
        tgt_need = _kv_bytes_total(dec, mtp, need, kv_mode)
        guard.check_fit(max(0, tgt_need - cur_need) + 512 * 1024 * 1024, label=f"{kv_mode}_C={Cn}")
        torch.cuda.reset_peak_memory_stats(dec.dev)
        dec.set_max_len(need)
        mtp.ensure_len()

        pr = wikitext_chunks(tok, "train", C, 1, skip=math.ceil(1228800 / C))[0].to(dec.dev)
        mode(dec, "fast", "fused")
        dec.compile_step(True)

        # Chunked prefill of trunk + MTP KV cache
        probe_ss = MTPSelfSpec(dec, mtp, max(mtp_ks) if mtp_ks else 3, max_new=n_new)
        f1, hl = probe_ss.prefill_long(pr, chunk=prefill_chunk)
        del probe_ss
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

    # 1. Plain fused CUDA graph (l12c)
    try:
        dec.restore(sm)
        rep, rst, buf = dec.make_step(C, f1)
        ts = []
        for _ in range(reps + 1):
            dec.restore(sm)
            rst()
            ms, _ = ev_ms(lambda: [rep() for _ in range(n_new - 1)])
            ts.append(ms / (n_new - 1))
        row["l12c_ms"] = statistics.median(ts[1:])
        row["l12c_tps"] = 1000.0 / row["l12c_ms"]
        del rep, rst, buf
    except Exception as exc:  # noqa: BLE001
        if not _oom(exc):
            raise
        row["l12c_error"] = "does not fit"
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Fixed MTP k in mtp_ks
    for mk in mtp_ks:
        st_name = f"mtp{mk}"
        try:
            ss = MTPSelfSpec(dec, mtp, mk, max_new=n_new)
            reset_ss = lambda: (dec.restore(sm), ss.reset(C, f1, hl))  # noqa: E731
            ss.capture(pr, reset_ss)
            ts, accs = [], []
            for _ in range(reps + 1):
                reset_ss()
                ms, ntok = ev_ms(lambda: spec_loop(ss, 1, n_new))
                ts.append(ms / ntok)
                accs.append(int(ss.buf["accepted"]) / (int(ss.buf["rounds"]) * mk))
            row[f"{st_name}_ms"] = statistics.median(ts[1:])
            row[f"{st_name}_tps"] = 1000.0 / row[f"{st_name}_ms"]
            row[f"{st_name}_accept"] = statistics.mean(accs[1:])
            del ss
        except Exception as exc:  # noqa: BLE001
            if not _oom(exc):
                raise
            row[f"{st_name}_error"] = "does not fit"
        gc.collect()
        torch.cuda.empty_cache()

    # 3. AdaptiveSpecRunner over (0, 2, 3, 4)
    try:
        ladder = MTPSpecLadder(dec, mtp, ks=(0, 2, 3, 4), max_new=n_new)
        reset_ad = lambda: (dec.restore(sm), ladder.reset(C, f1, hl))  # noqa: E731
        ladder.capture(reset_ad)
        runner = AdaptiveSpecRunner(ladder.handles())
        costs = runner.calibrate(reset_ad, warmup=2, iters=6)
        ts, accs = [], []
        last_stats = None
        for _ in range(reps + 1):
            reset_ad()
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
    except Exception as exc:  # noqa: BLE001
        if not _oom(exc):
            raise
        row["adaptive_error"] = "does not fit"
    gc.collect()
    torch.cuda.empty_cache()

    # 4. MTPTreeSpec (T=7 2-branch depth-3 tree)
    try:
        tree = MTPTreeSpec(dec, mtp, max_new=n_new)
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
    ap.add_argument("--config", default="configs/bonsai25_27b.yaml")
    ap.add_argument("--bf16-contexts", type=int, nargs="*", default=[2048, 8192, 32768, 65536, 131072])
    ap.add_argument("--int8-contexts", type=int, nargs="*", default=[32768, 65536, 131072])
    ap.add_argument("--int4-contexts", type=int, nargs="*", default=[32768, 131072])
    ap.add_argument("--mtp-ks", type=int, nargs="*", default=[2, 3, 4])
    ap.add_argument("--draft-window", type=int, default=2048)
    ap.add_argument("--draft-sink", type=int, default=64)
    ap.add_argument("--mtp-kv", choices=["bf16", "int8", "int4"], default="int8")
    ap.add_argument("--ignore-eos", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--prefill-chunk", type=int, default=2048)
    ap.add_argument("--vram-ceiling", type=float, default=30.0)
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--out", default="results/processed/decode_levers/bonsai25/bonsai25_tps.json")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    gguf_path = cfg["model"]["gguf"]
    tok = AutoTokenizer.from_pretrained(cfg["model"]["path"], local_files_only=True)

    guard = VRAMGuard(ceiling_gb=args.vram_ceiling)
    guard.snapshot("bonsai_init")

    dec = Qwen35Decoder.from_gguf(gguf_path, max_len=2048, kv_mode="bf16", vram_guard=guard)
    if args.ignore_eos:
        dec.set_eos_mask((248044, 248046))
    mtp = MTPLayer.from_gguf(dec, gguf_path, draft_window=args.draft_window, draft_sink=args.draft_sink, kv_mode=args.mtp_kv)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: dict = {
        "model": cfg["model"]["id"],
        "revision": cfg["model"]["revision"],
        "gguf": gguf_path,
        "args": vars(args),
        "gate": None,
        "rows": [],
    }

    with torch.inference_mode():
        if not args.no_gate:
            lcpp_ref = out_path.parent / "Ternary-Bonsai-2.5-27B-GGUF_llamacpp_ctx1728_kvbf16.json"
            results["gate"] = run_correctness_gate(
                dec, mtp, tok, guard, lcpp_ref, prefill_chunk=args.prefill_chunk, n_check=128
            )
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

        schedule = (
            [("bf16", c) for c in args.bf16_contexts]
            + [("int8", c) for c in args.int8_contexts]
            + [("int4", c) for c in args.int4_contexts]
        )
        for kv_mode, Cn in schedule:
            row = bench_context(
                dec, mtp, tok, guard, Cn, kv_mode, args.n, args.reps, args.prefill_chunk, args.mtp_ks
            )
            results["rows"].append(row)
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
            gc.collect()
            torch.cuda.empty_cache()

    dec.compile_step(False)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
