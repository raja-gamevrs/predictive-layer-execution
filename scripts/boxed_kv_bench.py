"""Benchmark BoxedKVStore (Quest + ArkVale + TidalDecode) vs KVStore and Qwen3.8-27B-NVFP4 Mode A."""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "radan-engine" / "src"))
sys.path.insert(0, str(ROOT / "src"))

from radan_engine.boxed_kv import ArkValeBoxPool, BoxedKVStore  # noqa: E402
from radan_engine.vram import VRAMBudgetError, VRAMGuard, estimate_kv_bytes, vram_stats  # noqa: E402

MODEL_DIR = r"G:\models\nvidia\Qwen3.8-27B-NVFP4"
OUT_JSON = ROOT / "results" / "processed" / "decode_levers" / "boxed_kv" / "boxed_kv_bench.json"
NEAR_TIE_GAP = 0.25


def _ev_ms(fn) -> float:
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    a.record()
    fn()
    b.record()
    torch.cuda.synchronize()
    return float(a.elapsed_time(b))


def _time_us(fn, warmup: int = 10, reps: int = 5, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(reps):
        ms = _ev_ms(lambda: [fn() for _ in range(iters)])
        samples.append((ms * 1000.0) / iters)
    return statistics.median(samples)


@torch.inference_mode()
def bench_kernels(args, guard: VRAMGuard) -> tuple[list[dict], dict | None]:
    H, KV, D = 24, 4, 256
    scale = D ** -0.5
    rows = []
    arkvale_row = None

    for ctx in args.contexts:
        fill_end = ctx - 16
        needle_pos = fill_end // 3
        for mode in args.modes:
            kv_bytes = estimate_kv_bytes(1, KV, D, ctx, mode)
            max_boxes = (ctx + args.box_size - 1) // args.box_size
            digest_bytes = 2 * 1 * KV * max_boxes * D * 2 + 1 * max_boxes
            try:
                guard.check_fit(kv_bytes + digest_bytes + 256 * 1024 * 1024, label=f"boxed_{mode}_{ctx}")
                store = BoxedKVStore(
                    1, KV, ctx, D, mode, device="cuda",
                    box_size=args.box_size,
                    sink_boxes=args.sink_boxes,
                    local_boxes=args.local_boxes,
                    topk_boxes=args.topk_boxes,
                )
            except (torch.OutOfMemoryError, VRAMBudgetError) as exc:
                rows.append({"ctx": ctx, "mode": mode, "skipped": str(exc)})
                continue

            torch.manual_seed(42)
            needle_dir = F.normalize(torch.randn(KV, D, device="cuda", dtype=torch.float32), dim=-1)
            needle_val = (F.normalize(torch.randn(KV, D, device="cuda", dtype=torch.float32), dim=-1) * 10.0).to(torch.bfloat16)

            for s in range(0, fill_end, 4096):
                e = min(fill_end, s + 4096)
                k_chunk = (torch.randn(e - s, KV, D, device="cuda", dtype=torch.float32) * 0.15).to(torch.bfloat16)
                v_chunk = (torch.randn(e - s, KV, D, device="cuda", dtype=torch.float32) * 0.05).to(torch.bfloat16)
                if s <= needle_pos < e:
                    k_chunk[needle_pos - s] = (needle_dir * 16.0).to(torch.bfloat16)
                    v_chunk[needle_pos - s] = needle_val
                store.write(0, torch.arange(s, e, device="cuda"), k_chunk, v_chunk)

            g = H // KV
            for T in args.Ts:
                pos0 = torch.tensor([fill_end - T], device="cuda", dtype=torch.long)
                q = torch.randn(H, T, D, device="cuda", dtype=torch.bfloat16) * 0.15
                q[:, 0, :] = (needle_dir.unsqueeze(1).expand(KV, g, D).reshape(H, D) * 16.0).to(torch.bfloat16)

                out_full = store.attend(0, q, pos0, scale)
                out_boxed, cached_ids = store.attend_boxed(0, q, pos0, scale, return_box_ids=True)
                out_tidal = store.attend_boxed(0, q, pos0, scale, box_ids=cached_ids)
                out_win = store.attend_window(0, q, pos0, scale, sink=128, window=1024)

                cos_boxed = F.cosine_similarity(out_boxed[:, 0].float().flatten(), out_full[:, 0].float().flatten(), dim=0).item()
                cos_win = F.cosine_similarity(out_win[:, 0].float().flatten(), out_full[:, 0].float().flatten(), dim=0).item()
                cos_tidal = F.cosine_similarity(out_tidal[:, 0].float().flatten(), out_full[:, 0].float().flatten(), dim=0).item()

                us_full = _time_us(lambda: store.attend(0, q, pos0, scale), warmup=args.warmup, reps=args.reps, iters=args.iters)
                us_win = _time_us(lambda: store.attend_window(0, q, pos0, scale, sink=128, window=1024), warmup=args.warmup, reps=args.reps, iters=args.iters)
                us_boxed = _time_us(lambda: store.attend_boxed(0, q, pos0, scale), warmup=args.warmup, reps=args.reps, iters=args.iters)
                us_tidal = _time_us(lambda: store.attend_boxed(0, q, pos0, scale, box_ids=cached_ids), warmup=args.warmup, reps=args.reps, iters=args.iters)

                needle_box = needle_pos // args.box_size
                needle_hit = all(needle_box in cached_ids[kv_i].tolist() for kv_i in range(KV))

                entry = {
                    "ctx": ctx,
                    "mode": mode,
                    "T": T,
                    "attend_us": round(us_full, 2),
                    "attend_window_us": round(us_win, 2),
                    "attend_boxed_us": round(us_boxed, 2),
                    "attend_tidal_us": round(us_tidal, 2),
                    "speedup_boxed": round(us_full / max(us_boxed, 1e-6), 2),
                    "speedup_tidal": round(us_full / max(us_tidal, 1e-6), 2),
                    "needle_hit": needle_hit,
                    "needle_cos_boxed": round(cos_boxed, 5),
                    "needle_cos_tidal": round(cos_tidal, 5),
                    "needle_cos_window": round(cos_win, 5),
                    "kv_bytes": kv_bytes,
                    "digest_bytes": digest_bytes,
                    "digest_overhead_pct": round(100.0 * digest_bytes / max(kv_bytes, 1), 3),
                }
                rows.append(entry)
                print(
                    f"  [Kernel] ctx={ctx:6d} mode={mode:4s} T={T} | full={us_full:7.1f}us | "
                    f"boxed={us_boxed:6.1f}us ({entry['speedup_boxed']:5.2f}x) | "
                    f"tidal={us_tidal:6.1f}us ({entry['speedup_tidal']:5.2f}x) | "
                    f"cos={cos_boxed:.4f} (win={cos_win:.4f}) | digest={entry['digest_overhead_pct']:.2f}%",
                    flush=True,
                )

            # ArkVale CPU offload + recall microbench at 32k in int8
            if ctx == 32768 and mode == "int8":
                gpu_cap = args.sink_boxes + args.local_boxes + args.topk_boxes + 14
                end_box = (fill_end + args.box_size - 1) // args.box_size
                pool = ArkValeBoxPool(
                    1, KV, ctx, D, mode, device="cuda",
                    gpu_cap_boxes=gpu_cap,
                    box_size=args.box_size,
                    sink_boxes=args.sink_boxes,
                    local_boxes=args.local_boxes,
                    topk_boxes=args.topk_boxes,
                )
                pool.offload_layer(0, end_box, store=store)
                pos0 = torch.tensor([fill_end - 1], device="cuda", dtype=torch.long)
                q1 = (needle_dir.unsqueeze(1).expand(KV, g, D).reshape(H, 1, D) * 16.0).to(torch.bfloat16)
                out_full1 = store.attend(0, q1, pos0, scale)

                cold_ms = _ev_ms(lambda: pool.recall_and_attend(0, q1, pos0, scale))
                out_pool = pool.recall_and_attend(0, q1, pos0, scale)
                warm_us = _time_us(lambda: pool.recall_and_attend(0, q1, pos0, scale), warmup=5, reps=5, iters=30)
                cos_ark = F.cosine_similarity(out_pool.float().flatten(), out_full1.float().flatten(), dim=0).item()
                arkvale_row = {
                    "ctx": ctx,
                    "mode": mode,
                    "gpu_cap_boxes": gpu_cap,
                    "total_boxes": end_box,
                    "cold_recall_us": round(cold_ms * 1000.0, 2),
                    "warm_hit_us": round(warm_us, 2),
                    "needle_cos": round(cos_ark, 5),
                    "misses": pool.misses,
                    "hits": pool.hits,
                }
                print(
                    f"  [ArkVale] ctx={ctx} mode={mode} cap={gpu_cap}/{end_box} | "
                    f"cold={arkvale_row['cold_recall_us']:.1f}us | warm={warm_us:.1f}us | cos={cos_ark:.4f}",
                    flush=True,
                )
                del pool

            del store
            gc.collect()
            torch.cuda.empty_cache()

    return rows, arkvale_row


def _judge_spec(dec, prompt: torch.Tensor, spec_tokens: list[int], plain_tokens: list[int]) -> tuple[int, int]:
    if spec_tokens == plain_tokens:
        return 0, 0
    P = prompt.shape[0]
    ar = torch.arange(dec.max_len, device=dec.dev)
    dec.prefill_chunked(prompt, chunk=min(1024, P), logits_rows=1)
    lgs = []
    for i, tok_in in enumerate(spec_tokens[:-1]):
        pos = torch.tensor([P + i], device=dec.dev, dtype=torch.long)
        mask = torch.where(ar[None, :] <= pos[:, None], 0.0, float("-inf")).to(dec.dtype)[None, None]
        lgs.append(dec.forward(torch.tensor([tok_in], device=dec.dev), pos, mask)[0].float())
    tf_logits = torch.stack(lgs, dim=0)
    t_toks = torch.tensor(spec_tokens[1:], device=dec.dev, dtype=torch.long)
    top = tf_logits.topk(2, dim=-1)
    gap = top.values[:, 0] - top.values[:, 1]
    wrong = top.indices[:, 0] != t_toks
    return int((wrong & (gap > NEAR_TIE_GAP)).sum()), int((wrong & (gap <= NEAR_TIE_GAP)).sum())


@torch.inference_mode()
def _run_mtp_mode_a(dec, mtp, prompt: torch.Tensor, plain_toks: list[int], n_gen: int, reps: int = 2) -> dict:
    from radan_engine.adaptive_spec import AdaptiveSpecRunner
    from radan_engine.mtp_spec import MTPSelfSpec, MTPSpecLadder

    P = int(prompt.shape[0])
    chunk = 2048 if P < 65536 else 1024

    if isinstance(mtp.kv, BoxedKVStore):
        mtp.kv.reset()
    ss = MTPSelfSpec(dec, mtp, k=4, max_new=n_gen)
    f1, hl = ss.prefill_long(prompt, chunk=chunk)
    sm = dec.snapshot()

    def reset_ss():
        dec.restore(sm)
        ss.reset(P, f1, hl)

    ss.capture(prompt, reset_ss)
    reset_ss()
    while int(ss.buf["n_out"]) < n_gen:
        ss.graph.replay()
    spec_toks = ss.buf["out"][:n_gen].tolist()
    mtp_acc = int(ss.buf["accepted"]) / max(1, int(ss.buf["rounds"]) * 4)
    def _run_ss():
        while int(ss.buf["n_out"]) < n_gen:
            ss.graph.replay()

    mtp_times = []
    for _ in range(reps):
        reset_ss()
        ms = _ev_ms(_run_ss)
        mtp_times.append((int(ss.buf["n_out"]) - 1) / (ms / 1000.0))
    mtp_tps = statistics.median(mtp_times)
    del ss
    gc.collect()
    torch.cuda.empty_cache()

    if isinstance(mtp.kv, BoxedKVStore):
        mtp.kv.reset()
    lad = MTPSpecLadder(dec, mtp, ks=(0, 2, 3, 4), max_new=n_gen)
    f1a, hla = lad.prefill_long(prompt, chunk=chunk)
    sma = dec.snapshot()

    def reset_lad():
        dec.restore(sma)
        lad.reset(P, f1a, hla)

    lad.capture(reset_lad)
    ar = AdaptiveSpecRunner(lad.handles())
    ar.calibrate(reset_lad)
    reset_lad()
    st0 = ar.run(n_gen)
    adapt_toks = lad.buf["out"][:n_gen].tolist()
    adapt_acc = st0.accept_rate
    adapt_times = []
    for _ in range(reps):
        reset_lad()
        ms = _ev_ms(lambda: ar.run(n_gen))
        adapt_times.append((n_gen - 1) / (ms / 1000.0))
    adapt_tps = statistics.median(adapt_times)
    del lad
    gc.collect()
    torch.cuda.empty_cache()

    viol_mtp, ties_mtp = _judge_spec(dec, prompt, spec_toks, plain_toks)
    viol_ad, ties_ad = _judge_spec(dec, prompt, adapt_toks, plain_toks)
    return {
        "mtp4_tps": round(mtp_tps, 2),
        "mtp4_accept": round(mtp_acc, 4),
        "adaptive_tps": round(adapt_tps, 2),
        "adaptive_accept": round(adapt_acc, 4),
        "violations": max(viol_mtp, viol_ad),
        "near_ties": max(ties_mtp, ties_ad),
        "vram_used_gb": round(vram_stats()["used_gb"], 2),
    }


@torch.inference_mode()
def bench_model_mode_a(args, guard: VRAMGuard) -> dict:
    from transformers import AutoTokenizer

    from ple.data import wikitext_chunks
    from radan_engine.mtp_spec import MTPLayer
    from radan_engine.qwen35_decode import Qwen35Decoder

    ctx = args.model_ctx
    plen = ctx - 320
    need = plen + args.n_gen + 64
    try:
        tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        dec = Qwen35Decoder.from_nvfp4(
            args.model_dir,
            max_len=need,
            device="cuda",
            attn="fast",
            rope="fused",
            kv_mode="bf16",
            vram_guard=guard,
        )
        dec.compile_step(True)
        mtp = MTPLayer(dec, args.model_dir, head="dec")
        pr = wikitext_chunks(tok, "train", plen, 1, skip=math.ceil(1228800 / plen))[0].to("cuda")

        # Plain M=1 baseline
        first = int(dec.prefill_chunked(pr, chunk=2048, logits_rows=1)[-1].argmax())
        snap = dec.snapshot()
        rep, rst, buf = dec.make_step(plen, first)
        dec.restore(snap)
        rst()
        plain_toks = [first]
        for _ in range(args.n_gen - 1):
            rep()
            plain_toks.append(int(buf["tok"][0]))
        plain_times = []
        for _ in range(2):
            dec.restore(snap)
            rst()
            ms = _ev_ms(lambda: [rep() for _ in range(args.n_gen - 1)])
            plain_times.append((args.n_gen - 1) / (ms / 1000.0))
        plain_tps = round(statistics.median(plain_times), 2)
        del rep, rst, buf
        gc.collect()
        torch.cuda.empty_cache()

        # 1. Static Sink+Window Mode A
        mtp.set_window(draft_window=2048, draft_sink=64, kv_mode="int8")
        res_win = _run_mtp_mode_a(dec, mtp, pr, plain_toks, args.n_gen)
        print(
            f"  [Qwen3.8 Mode A Sink+Win ctx={ctx}] plain={plain_tps:.1f} | "
            f"mtp4={res_win['mtp4_tps']:.1f} (acc={res_win['mtp4_accept']:.2f}) | "
            f"adap={res_win['adaptive_tps']:.1f} | viol={res_win['violations']}",
            flush=True,
        )

        # 2. BoxedKVStore Mode A
        mtp.k_cache = mtp.v_cache = None
        mtp.kv = None
        torch.cuda.empty_cache()
        mtp.draft_window = 2048
        mtp.draft_sink = 64
        mtp.kv_mode = "int8"
        mtp.kv = BoxedKVStore(
            1,
            dec.nkv,
            dec.max_len,
            dec.hd,
            "int8",
            dec.dev,
            box_size=args.box_size,
            sink_boxes=args.sink_boxes,
            local_boxes=args.local_boxes,
            topk_boxes=args.topk_boxes,
            route_window_to_boxed=True,
        )
        res_box = _run_mtp_mode_a(dec, mtp, pr, plain_toks, args.n_gen)
        print(
            f"  [Qwen3.8 Mode A BoxedKV  ctx={ctx}] plain={plain_tps:.1f} | "
            f"mtp4={res_box['mtp4_tps']:.1f} (acc={res_box['mtp4_accept']:.2f}) | "
            f"adap={res_box['adaptive_tps']:.1f} | viol={res_box['violations']}",
            flush=True,
        )
        guard.assert_no_spill("boxed_kv_mode_a", quiet=True)
        return {
            "model": "nvidia/Qwen3.8-27B-NVFP4",
            "context": ctx,
            "prompt_len": plen,
            "n_gen": args.n_gen,
            "plain_tps": plain_tps,
            "sink_window": res_win,
            "boxed_kv": res_box,
        }
    except (FileNotFoundError, OSError, torch.OutOfMemoryError, VRAMBudgetError) as exc:
        print(f"  [Qwen3.8 Mode A skipped] {exc}", flush=True)
        return {"skipped": str(exc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", nargs="+", type=int, default=[2048, 32768, 131072])
    ap.add_argument("--modes", nargs="+", default=["bf16", "int8", "int4"])
    ap.add_argument("--Ts", nargs="+", type=int, default=[1, 5])
    ap.add_argument("--box-size", type=int, default=64)
    ap.add_argument("--sink-boxes", type=int, default=2)
    ap.add_argument("--local-boxes", type=int, default=16)
    ap.add_argument("--topk-boxes", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--skip-model", action="store_true")
    ap.add_argument("--model-dir", default=MODEL_DIR)
    ap.add_argument("--model-ctx", type=int, default=32768)
    ap.add_argument("--n-gen", type=int, default=128)
    ap.add_argument("--vram-ceiling", type=float, default=30.0)
    ap.add_argument("--out", default=str(OUT_JSON))
    args = ap.parse_args()

    guard = VRAMGuard(ceiling_gb=args.vram_ceiling)
    kernel_rows, arkvale_row = bench_kernels(args, guard)

    out = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "args": vars(args),
        "kernel_bench": kernel_rows,
        "arkvale_offload": arkvale_row,
        "model_mode_a": {"skipped": "skip-model set"} if args.skip_model else bench_model_mode_a(args, guard),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved BoxedKV benchmark results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
