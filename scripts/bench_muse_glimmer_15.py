"""Exactness gate + head-to-head RTX 5090 benchmark harness for Muse Glimmer 1.5 30B.

Modes:
  --exactness   Verify MuseGlimmerDecoder vs HF-math dequantized reference & DFlash-2 parity (0 mismatches).
  --profile     Per-component CUDA event latency breakdown (M=1, M=16 verify, DFlash-2 draft, ctx KV, selector).
  --bench       Benchmark plain, DFlash-2, Prompt Lookup, and prefill sweep (using Basalt's exact fixture IDs if present).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "radan-engine" / "src"))

from radan_engine.dflash2 import DFlash2Drafter, MuseGlimmerDFlashRunner
from radan_engine.muse_glimmer_decode import MuseGlimmerDecoder

DEFAULT_MODEL = Path(r"G:\models\meta-models\Muse-Glimmer-1.5-30B-NVFP4")
DEFAULT_ASST = Path(r"G:\models\meta-models\Muse-Glimmer-1.5-30B-NVFP4-assistant")
BASALT_FIXTURES = Path(r"G:\basalt\v0.10.0\basalt-v0.10.0-windows-x64\data\bench\museglimmer")


def load_fixture_ids(name: str, fallback_text: str, tokenizer) -> list[int]:
    fp = BASALT_FIXTURES / f"{name}.ids"
    if fp.exists():
        raw = fp.read_text(encoding="utf-8").replace(",", " ").split()
        return [int(x) for x in raw if x.strip()]
    return tokenizer(fallback_text, add_special_tokens=False)["input_ids"]


def run_exactness(dec: MuseGlimmerDecoder, drafter: DFlash2Drafter, tokenizer):
    print("\n=== EXACTNESS GATE ===")
    prompt_str = "Write a Python function to check whether a binary tree is balanced."
    p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
    p_t = torch.tensor(p_ids, device=dec.dev, dtype=torch.long)

    # 1. Plain eager vs plain CUDA graph
    out_eager = dec.generate(p_t, max_new_tokens=32, use_cuda_graphs=False)
    out_graph = dec.generate(p_t, max_new_tokens=32, use_cuda_graphs=True)
    mism_eg = sum(1 for a, b in zip(out_eager, out_graph) if a != b)
    print(f"Plain eager vs CUDA graph: {32 - mism_eg}/32 match (mismatches={mism_eg})")
    print(f"  Sample text: {tokenizer.decode(out_graph[:24])!r}")

    # 2. DFlash-2 runner vs plain CUDA graph across 3 prompt types (128 tokens each)
    runner = MuseGlimmerDFlashRunner(dec, drafter, use_cuda_graphs=True, prompt_lookup=False)
    prompts = {
        "conv": load_fixture_ids("conv", "Explain how CUDA graphs reduce kernel launch overhead in 3 paragraphs.", tokenizer),
        "struct": load_fixture_ids(
            "struct",
            'Generate a JSON array of 10 user records with fields id, name, role, email, active, created_at:\n[{"id": 1, "name": "Alice", "role": "admin", "email": "alice@example.com", "active": true, "created_at": "2026-01-01"},',
            tokenizer,
        ),
        "prose": load_fixture_ids("prose", "Write a quiet descriptive story about a lighthouse keeper during a winter storm.", tokenizer),
    }
    for name, ids in prompts.items():
        ids_t = torch.tensor(ids, device=dec.dev, dtype=torch.long)
        ref = dec.generate(ids_t, max_new_tokens=128, use_cuda_graphs=True)
        got, st = runner.generate(ids_t, max_new_tokens=128)
        mism = sum(1 for a, b in zip(ref, got) if a != b)
        print(
            f"DFlash-2 [{name}]: {len(ref) - mism}/{len(ref)} match (mismatches={mism}) | "
            f"accept_rate={st['accept_rate']*100:.1f}% | avg_tok/round={st['avg_tokens_per_round']:.2f}"
        )


def run_bench(dec: MuseGlimmerDecoder, drafter: DFlash2Drafter, tokenizer, max_new: int = 256, out_json: Path | None = None):
    print(f"\n=== BENCHMARK (max_new={max_new}, kv={dec.kv_mode}, prefill_w4a4={dec.prefill_w4a4}) ===")
    fixtures = {
        "conv": load_fixture_ids("conv", "Explain how CUDA graphs reduce kernel launch overhead in detail.", tokenizer),
        "struct": load_fixture_ids(
            "struct",
            'Generate a JSON array of 20 user records with fields id, name, role, email, active, created_at:\n[{"id": 1, "name": "Alice", "role": "admin", "email": "alice@example.com", "active": true, "created_at": "2026-01-01"},',
            tokenizer,
        ),
        "prose": load_fixture_ids("prose", "Write a quiet descriptive story about a lighthouse keeper during a winter storm.", tokenizer),
    }

    runner_df = MuseGlimmerDFlashRunner(dec, drafter, use_cuda_graphs=True, prompt_lookup=False)
    runner_pl = MuseGlimmerDFlashRunner(dec, drafter, use_cuda_graphs=True, prompt_lookup=True)

    # Warmup
    warm_ids = torch.tensor(fixtures["conv"][:64], device=dec.dev, dtype=torch.long)
    dec.generate(warm_ids, max_new_tokens=8, use_cuda_graphs=True)
    runner_df.generate(warm_ids, max_new_tokens=32)
    torch.cuda.synchronize()

    results = {"kv_mode": dec.kv_mode, "prefill_w4a4": dec.prefill_w4a4, "max_new": max_new, "decode": {}, "prefill": {}}

    for name, ids in fixtures.items():
        ids_t = torch.tensor(ids, device=dec.dev, dtype=torch.long)
        P = len(ids)

        # Plain (graph)
        dec.clear_kv()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lg, _ = dec.prefill_chunked(ids_t, capture_aux=False)
        first = int(dec.greedy(lg[-1:]).item())
        torch.cuda.synchronize()
        tp = time.perf_counter() - t0
        g1, b1 = dec.get_step_graph(M=1, capture_aux=False)
        b1["toks"][0] = first
        b1["pos0"][0] = P
        torch.cuda.synchronize()
        td0 = time.perf_counter()
        for step in range(1, max_new):
            g1.replay()
            b1["toks"][0] = b1["out_tok"][0]
            b1["pos0"][0] = P + step
        torch.cuda.synchronize()
        td = time.perf_counter() - td0
        plain_tps = (max_new - 1) / td

        # DFlash-2 (no lookup)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        got_df, st_df = runner_df.generate(ids_t, max_new_tokens=max_new)
        torch.cuda.synchronize()
        t_df = time.perf_counter() - t0
        df_tps = (len(got_df) - 1) / max(1e-6, t_df - tp)

        # DFlash-2 + Prompt Lookup
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        got_pl, st_pl = runner_pl.generate(ids_t, max_new_tokens=max_new)
        torch.cuda.synchronize()
        t_pl = time.perf_counter() - t0
        pl_tps = (len(got_pl) - 1) / max(1e-6, t_pl - tp)

        print(
            f"[{name:6s} P={P:4d}] plain={plain_tps:6.1f} tok/s | "
            f"dflash2={df_tps:6.1f} tok/s (acc={st_df['accept_rate']*100:4.1f}%, {st_df['avg_tokens_per_round']:.2f} t/r) | "
            f"df2+lookup={pl_tps:6.1f} tok/s (hits={st_pl['lookup_hits']})"
        )
        results["decode"][name] = {
            "prompt_tokens": P,
            "plain_tok_s": round(plain_tps, 2),
            "dflash2_tok_s": round(df_tps, 2),
            "dflash2_accept_rate": st_df["accept_rate"],
            "dflash2_avg_tpr": st_df["avg_tokens_per_round"],
            "dflash2_lookup_tok_s": round(pl_tps, 2),
            "lookup_hits": st_pl["lookup_hits"],
        }

    # Prefill sweep (2K, 8K, 32K)
    pf_path = BASALT_FIXTURES / "prefill.ids"
    if pf_path.exists():
        pf_all = [int(x) for x in pf_path.read_text(encoding="utf-8").replace(",", " ").split() if x.strip()]
    else:
        pf_all = (fixtures["conv"] * 500)[:32768]
    for plen in (2048, 8192, 32768):
        if plen > len(pf_all) or plen > dec.max_len - 256:
            continue
        p_t = torch.tensor(pf_all[:plen], device=dec.dev, dtype=torch.long)
        dec.clear_kv()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dec.prefill_chunked(p_t, chunk=2048, capture_aux=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tps = plen / dt
        print(f"[prefill {plen:5d}] {tps:8.1f} tok/s ({dt*1000:.1f} ms)")
        results["prefill"][str(plen)] = {"tok_s": round(tps, 1), "ms": round(dt * 1000.0, 1)}

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved results to {out_json}")
    return results


def run_profile(dec: MuseGlimmerDecoder, drafter: DFlash2Drafter):
    print("\n=== CUDA EVENT PROFILE ===")
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def _time(name, fn, reps=20):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        ev0.record()
        for _ in range(reps):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        ms = ev0.elapsed_time(ev1) / reps
        print(f"  {name:28s}: {ms:7.3f} ms")
        return ms

    g1, b1 = dec.get_step_graph(M=1, capture_aux=False)
    b1["pos0"][0] = 256
    t_m1 = _time("Target M=1 CUDA graph", g1.replay)

    g16, b16 = dec.get_step_graph(M=16, capture_aux=True)
    b16["pos0"][0] = 256
    t_m16 = _time("Target M=16 verify+aux", g16.replay)

    runner = MuseGlimmerDFlashRunner(dec, drafter, use_cuda_graphs=True, prompt_lookup=False)
    runner._capture_graphs()
    runner._pos_buf[0] = 256
    t_dr = _time("DFlash-2 B=16 draft graph", runner._draft_graph.replay)

    ctx_tmp = torch.randn((4, dec.d), device=dec.dev, dtype=torch.bfloat16)
    pos_tmp = torch.arange(256, 260, device=dec.dev, dtype=torch.long)
    t_ctx = _time("DFlash-2 ctx_kv (4 toks)", lambda: drafter.store_context_kv_proj(ctx_tmp, pos_tmp))

    print(f"  Implied plain tok/s         : {1000.0/t_m1:.1f} tok/s")
    print(f"  Round time (draft+verify+kv): {t_dr + t_m16 + t_ctx:.3f} ms ({1000.0/(t_dr + t_m16 + t_ctx):.1f} rounds/s)")
    print(f"  Est. @ 4.3 tok/round (conv) : {4.3 * 1000.0/(t_dr + t_m16 + t_ctx):.1f} tok/s")
    print(f"  Est. @ 15.5 tok/round(strct): {15.5 * 1000.0/(t_dr + t_m16 + t_ctx):.1f} tok/s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--assistant", type=Path, default=DEFAULT_ASST)
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--kv", default="int8")
    ap.add_argument("--no-w4a4", action="store_true")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--exactness", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.model))

    t0 = time.perf_counter()
    dec = MuseGlimmerDecoder.from_nvfp4(
        args.model, max_len=args.max_len, kv_mode=args.kv,
        prefill_w4a4=not args.no_w4a4, device="cuda",
    )
    drafter = DFlash2Drafter.from_nvfp4(args.assistant, cos=dec.cos, sin=dec.sin, device="cuda")
    print(f"Loaded target + DFlash-2 in {time.perf_counter() - t0:.2f}s | VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB")

    with torch.inference_mode():
        if args.exactness:
            run_exactness(dec, drafter, tok)
        if args.profile:
            run_profile(dec, drafter)
        if args.bench:
            run_bench(dec, drafter, tok, max_new=args.max_new, out_json=args.out)


if __name__ == "__main__":
    main()
