"""128k Windowed-MTP + MTPTreeSpec benchmark on Qwen3.8-27B-INT4 (INT8 & INT4 KV)."""

import argparse
import gc
import json
import math
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "radan-engine" / "src"))
sys.path.insert(0, str(ROOT / "src"))

from lever_bench import ev_ms, mode, spec_loop  # noqa: E402
from ple.data import wikitext_chunks  # noqa: E402
from ple.gemma4_decode import make_decoder  # noqa: E402
from ple.model_loader import load, load_config  # noqa: E402
from radan_engine.adaptive_spec import AdaptiveSpecRunner  # noqa: E402
from radan_engine.mtp_spec import MTPLayer, MTPSelfSpec, MTPSpecLadder, MTPTreeSpec  # noqa: E402
from radan_engine.vram import VRAMBudgetError, VRAMGuard, estimate_kv_bytes, vram_stats  # noqa: E402

GIB = float(1024 ** 3)


def _oom(exc: Exception) -> bool:
    return isinstance(exc, (torch.OutOfMemoryError, VRAMBudgetError)) or "out of memory" in str(exc).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/qwen38_27b_int4.yaml")
    ap.add_argument("--context", type=int, default=131072)
    ap.add_argument("--kv-modes", nargs="+", default=["int8", "int4"])
    ap.add_argument("--draft-window", type=int, default=2048)
    ap.add_argument("--draft-sink", type=int, default=64)
    ap.add_argument("--mtp-kv", choices=["bf16", "int8", "int4"], default="int8")
    ap.add_argument("--mtp-head", choices=["bf16", "int4"], default="int4")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--prefill-chunk", type=int, default=1024)
    ap.add_argument("--vram-ceiling", type=float, default=30.0)
    ap.add_argument("--out", default="results/processed/decode_levers/qwen38_128k_tree.json")
    args = ap.parse_args()

    guard = VRAMGuard(ceiling_gb=args.vram_ceiling)
    guard.snapshot("qwen38_init")
    cfg = load_config(args.config)
    model, tok = load(cfg)
    Cn = args.context
    C = Cn - 320
    need = C + args.n + 64 + 8 * 7
    dec = make_decoder(model, 1024)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = {"model": cfg["model"]["id"], "revision": cfg["model"]["revision"], "args": vars(args), "rows": []}

    with torch.inference_mode():
        dec.set_kv(args.kv_modes[0])
        mtp = MTPLayer(
            dec, cfg["model"]["path"], head=args.mtp_head,
            draft_window=args.draft_window, draft_sink=args.draft_sink, kv_mode=args.mtp_kv,
        )
        pr = wikitext_chunks(tok, "train", C, 1, skip=math.ceil(1228800 / C))[0].to(dec.dev)
        for kv_mode in args.kv_modes:
            row: dict = {"context": Cn, "prompt_len": C, "kv_mode": kv_mode}
            try:
                cur_b = (
                    estimate_kv_bytes(dec.n_attn, dec.nkv, dec.hd, dec.max_len, getattr(dec, "kv_mode", None))
                    + estimate_kv_bytes(1, dec.nkv, dec.hd, dec.max_len, mtp.kv_mode)
                )
                tgt_b = (
                    estimate_kv_bytes(dec.n_attn, dec.nkv, dec.hd, need, kv_mode)
                    + estimate_kv_bytes(1, dec.nkv, dec.hd, need, args.mtp_kv)
                )
                guard.check_fit(max(0, tgt_b - cur_b) + 512 * 1024 * 1024, label=f"qwen38_{kv_mode}_{Cn}")
                torch.cuda.reset_peak_memory_stats(dec.dev)
                dec.set_kv(kv_mode)
                dec.set_max_len(need)
                mtp.ensure_len()
                mode(dec, "fast", "fused")
                dec.compile_step(True)

                probe = MTPSelfSpec(dec, mtp, 4, max_new=args.n)
                f1, hl = probe.prefill_long(pr, chunk=args.prefill_chunk)
                del probe
                sm = dec.snapshot()
                guard.assert_no_spill(f"prefill_{kv_mode}_{Cn}", quiet=True)
            except Exception as exc:  # noqa: BLE001
                if not _oom(exc):
                    raise
                row["error"] = str(exc)
                results["rows"].append(row)
                out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
                continue

            # 1. l12c
            try:
                dec.restore(sm)
                rep, rst, _ = dec.make_step(C, f1)
                ts = []
                for _ in range(args.reps + 1):
                    dec.restore(sm)
                    rst()
                    ms, _ = ev_ms(lambda: [rep() for _ in range(args.n - 1)])
                    ts.append(ms / (args.n - 1))
                row["l12c_ms"] = statistics.median(ts[1:])
                row["l12c_tps"] = 1000.0 / row["l12c_ms"]
                del rep, rst
            except Exception as exc:  # noqa: BLE001
                if not _oom(exc):
                    raise
                row["l12c_error"] = "does not fit"
            gc.collect()
            torch.cuda.empty_cache()

            # 2. windowed mtp4
            try:
                ss = MTPSelfSpec(dec, mtp, 4, max_new=args.n)
                rst4 = lambda: (dec.restore(sm), ss.reset(C, f1, hl))  # noqa: E731
                ss.capture(pr, rst4)
                ts, accs = [], []
                for _ in range(args.reps + 1):
                    rst4()
                    ms, ntok = ev_ms(lambda: spec_loop(ss, 1, args.n))
                    ts.append(ms / ntok)
                    accs.append(int(ss.buf["accepted"]) / (int(ss.buf["rounds"]) * 4))
                row["mtp4_win_ms"] = statistics.median(ts[1:])
                row["mtp4_win_tps"] = 1000.0 / row["mtp4_win_ms"]
                row["mtp4_win_accept"] = statistics.mean(accs[1:])
                del ss
            except Exception as exc:  # noqa: BLE001
                if not _oom(exc):
                    raise
                row["mtp4_win_error"] = "does not fit"
            gc.collect()
            torch.cuda.empty_cache()

            # 3. adaptive (0, 2, 3, 4)
            try:
                ladder = MTPSpecLadder(dec, mtp, ks=(0, 2, 3, 4), max_new=args.n)
                rsta = lambda: (dec.restore(sm), ladder.reset(C, f1, hl))  # noqa: E731
                ladder.capture(rsta)
                runner = AdaptiveSpecRunner(ladder.handles())
                costs = runner.calibrate(rsta, warmup=2, iters=6)
                ts, accs, st_last = [], [], None
                for _ in range(args.reps + 1):
                    rsta()
                    ms, st_last = ev_ms(lambda: runner.run(args.n))
                    ts.append(ms / (int(ladder.buf["n_out"]) - 1))
                    accs.append(st_last.accept_rate)
                row["adaptive_win_ms"] = statistics.median(ts[1:])
                row["adaptive_win_tps"] = 1000.0 / row["adaptive_win_ms"]
                row["adaptive_win_accept"] = statistics.mean(accs[1:])
                row["adaptive_rounds_by_k"] = {str(k): v for k, v in st_last.rounds_by_k.items()}
                row["adaptive_cost_ms"] = {str(k): round(v, 3) for k, v in costs.items()}
                del ladder, runner
            except Exception as exc:  # noqa: BLE001
                if not _oom(exc):
                    raise
                row["adaptive_win_error"] = "does not fit"
            gc.collect()
            torch.cuda.empty_cache()

            # 4. tree7
            try:
                tree = MTPTreeSpec(dec, mtp, max_new=args.n)
                rstt = lambda: (dec.restore(sm), tree.reset(C, f1, hl))  # noqa: E731
                tree.capture(rstt)
                ts, tprs, accs = [], [], []
                for _ in range(args.reps + 1):
                    rstt()
                    def _run_t():
                        while int(tree.buf["n_out"]) < args.n:
                            tree.graph.replay()
                        return int(tree.buf["n_out"]) - 1
                    ms, ntok = ev_ms(_run_t)
                    ts.append(ms / ntok)
                    rnds = max(1, int(tree.buf["rounds"]))
                    acc = int(tree.buf["accepted"])
                    tprs.append((acc + rnds) / rnds)
                    accs.append(acc / (rnds * 3))
                row["tree7_win_ms"] = statistics.median(ts[1:])
                row["tree7_win_tps"] = 1000.0 / row["tree7_win_ms"]
                row["tree7_win_tpr"] = statistics.mean(tprs[1:])
                row["tree7_win_accept"] = statistics.mean(accs[1:])
                del tree
            except Exception as exc:  # noqa: BLE001
                if not _oom(exc):
                    raise
                row["tree7_win_error"] = "does not fit"
            gc.collect()
            torch.cuda.empty_cache()

            vs = vram_stats()
            row["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(dec.dev) / GIB, 3)
            row["used_vram_gb"] = round(vs["used_gb"], 3)
            row["free_vram_gb"] = round(vs["free_gb"], 3)
            results["rows"].append(row)
            out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(
                f"Qwen3.8 C={Cn} kv={kv_mode}: l12c={row.get('l12c_tps', 0):.1f} "
                f"mtp4_win={row.get('mtp4_win_tps', 0):.1f} adapt={row.get('adaptive_win_tps', 0):.1f} "
                f"tree7={row.get('tree7_win_tps', 0):.1f} (tpr={row.get('tree7_win_tpr', 0):.2f}) "
                f"used={row['used_vram_gb']}G",
                flush=True,
            )

    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
