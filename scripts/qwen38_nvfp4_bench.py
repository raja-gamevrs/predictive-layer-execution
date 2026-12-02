"""Benchmark nvidia/Qwen3.8-27B-NVFP4 (ModelOpt NVFP4+FP8 + BF16 MTP) on RTX 5090."""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "radan-engine" / "src"))
sys.path.insert(0, str(ROOT / "src"))

from ple.data import wikitext_chunks  # noqa: E402
from radan_engine.adaptive_spec import AdaptiveSpecRunner  # noqa: E402
from radan_engine.mtp_spec import MTPLayer, MTPSelfSpec, MTPSpecLadder  # noqa: E402
from radan_engine.qwen35_decode import Qwen35Decoder  # noqa: E402
from radan_engine.vram import VRAMBudgetError, VRAMGuard, vram_stats  # noqa: E402

MODEL_DIR = r"G:\models\nvidia\Qwen3.8-27B-NVFP4"
OUT_JSON = ROOT / "results" / "processed" / "decode_levers" / "qwen38_nvfp4" / "qwen38_nvfp4_tps.json"
NEAR_TIE_GAP = 0.25


def _ev_ms(fn) -> float:
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    a.record()
    fn()
    b.record()
    torch.cuda.synchronize()
    return float(a.elapsed_time(b))


def _chat_ids(tok, content: str) -> torch.Tensor:
    txt = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    return torch.tensor(tok.encode(txt, add_special_tokens=False), dtype=torch.long, device="cuda")


def _judge_spec(dec: Qwen35Decoder, mtp: MTPLayer, prompt: torch.Tensor, spec_tokens: list[int], plain_tokens: list[int]) -> tuple[int, int]:
    """Verify every speculative token against M=1 teacher-forced reference logits."""
    if spec_tokens == plain_tokens:
        return 0, 0
    if hasattr(dec, "kv") and dec.kv is not None:
        pass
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
def bench_prompt(
    dec: Qwen35Decoder,
    mtp: MTPLayer,
    tok,
    prompt: torch.Tensor,
    max_new: int = 128,
    reps: int = 3,
    k: int = 4,
    draft_win: int = 0,
) -> dict:
    P = int(prompt.shape[0])
    if draft_win > 0:
        mtp.set_window(draft_window=draft_win, draft_sink=64, kv_mode="int8")
    elif mtp.kv is not None:
        mtp.set_window(draft_window=0)

    chunk = 2048 if P < 65536 else 1024
    # 1. Plain M=1 CUDA graph + prefill speed
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    first = int(dec.prefill_chunked(prompt, chunk=chunk, logits_rows=1)[-1].argmax())
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0
    prefill_tps = P / prefill_s if prefill_s > 0 else 0.0

    snap = dec.snapshot()
    rep, rst, buf = dec.make_step(P, first)
    dec.restore(snap)
    rst()
    plain_toks = [first]
    for _ in range(max_new - 1):
        rep()
        plain_toks.append(int(buf["tok"][0]))
    plain_times = []
    for _ in range(reps):
        dec.restore(snap)
        rst()
        ms = _ev_ms(lambda: [rep() for _ in range(max_new - 1)])
        plain_times.append((max_new - 1) / (ms / 1000.0))
    plain_tps = statistics.median(plain_times)
    del rep, rst, buf
    gc.collect()
    torch.cuda.empty_cache()

    # 2. MTP fixed k
    ss = MTPSelfSpec(dec, mtp, k=k, max_new=max_new)
    f1, hl = ss.prefill_long(prompt, chunk=chunk)
    sm = dec.snapshot()

    def reset_ss():
        dec.restore(sm)
        ss.reset(P, f1, hl)

    ss.capture(prompt, reset_ss)
    reset_ss()
    while int(ss.buf["n_out"]) < max_new:
        ss.graph.replay()
    spec_toks = ss.buf["out"][:max_new].tolist()
    mtp_acc = int(ss.buf["accepted"]) / max(1, int(ss.buf["rounds"]) * k)
    mtp_times = []
    for _ in range(reps):
        reset_ss()
        def run_ss():
            while int(ss.buf["n_out"]) < max_new:
                ss.graph.replay()
        ms = _ev_ms(run_ss)
        made = int(ss.buf["n_out"]) - 1
        mtp_times.append(made / (ms / 1000.0))
    mtp_tps = statistics.median(mtp_times)
    del ss
    gc.collect()
    torch.cuda.empty_cache()

    # 3. MTP Adaptive ladder (0, 2, 3, 4)
    lad = MTPSpecLadder(dec, mtp, ks=(0, 2, 3, 4), max_new=max_new)
    f1a, hla = lad.prefill_long(prompt, chunk=chunk)
    sma = dec.snapshot()

    def reset_lad():
        dec.restore(sma)
        lad.reset(P, f1a, hla)

    lad.capture(reset_lad)
    ar = AdaptiveSpecRunner(lad.handles())
    ar.calibrate(reset_lad)
    reset_lad()
    st0 = ar.run(max_new)
    adapt_toks = lad.buf["out"][:max_new].tolist()
    adapt_acc = st0.accept_rate
    adapt_times = []
    for _ in range(reps):
        reset_lad()
        ms = _ev_ms(lambda: ar.run(max_new))
        adapt_times.append((max_new - 1) / (ms / 1000.0))
    adapt_tps = statistics.median(adapt_times)
    del lad
    gc.collect()
    torch.cuda.empty_cache()

    viol_mtp, ties_mtp = _judge_spec(dec, mtp, prompt, spec_toks, plain_toks)
    viol_ad, ties_ad = _judge_spec(dec, mtp, prompt, adapt_toks, plain_toks)
    assert viol_mtp == 0 and viol_ad == 0, f"EXACTNESS FAIL viol_mtp={viol_mtp} viol_ad={viol_ad}"

    vs = vram_stats()
    return {
        "prompt_len": P,
        "prefill_s": round(prefill_s, 3),
        "prefill_tps": round(prefill_tps, 1),
        "plain_tps": round(plain_tps, 2),
        f"mtp{k}_tps": round(mtp_tps, 2),
        f"mtp{k}_accept": round(mtp_acc, 4),
        "adaptive_tps": round(adapt_tps, 2),
        "adaptive_accept": round(adapt_acc, 4),
        "violations": 0,
        "near_ties": max(ties_mtp, ties_ad),
        "vram_used_gb": round(vs["used_gb"], 2),
        "preview": tok.decode(plain_toks[:32], skip_special_tokens=True).replace("\n", " "),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", nargs="+", type=int, default=[2048, 32768, 131072])
    ap.add_argument("--n-gen", type=int, default=128)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()

    guard = VRAMGuard(ceiling_gb=30.0)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    dec = Qwen35Decoder.from_nvfp4(MODEL_DIR, max_len=4096, device="cuda", attn="fast", rope="fused", kv_mode="bf16", vram_guard=guard)
    dec.compile_step(True)
    mtp = MTPLayer(dec, MODEL_DIR, head="dec")
    print(f"Loaded Qwen3.8-27B-NVFP4: VRAM={vram_stats()['used_gb']:.2f} GiB", flush=True)

    clean_prompts = {
        "clean_lru_code": _chat_ids(
            tok,
            "Write a clean, well-typed Python implementation of an LRU cache using a doubly linked list and hash map supporting get(key) and put(key, value) in O(1) time.",
        ),
        "clean_json": _chat_ids(
            tok,
            "Return ONLY a JSON array of 10 structured server config objects each with id, host, port, region, tls_enabled, and max_connections fields.",
        ),
        "clean_chat": _chat_ids(
            tok,
            "Explain why modern CPUs use branch predictors and multi-level caches in clear technical detail.",
        ),
    }

    out = {
        "model": "nvidia/Qwen3.8-27B-NVFP4",
        "gpu": torch.cuda.get_device_name(0),
        "load_vram_gb": round(vram_stats()["used_gb"], 2),
        "clean_prompts": {},
        "context_sweep": [],
    }
    print("\n=== Clean Unpadded Prompts (BF16 KV) ===", flush=True)
    for name, pr in clean_prompts.items():
        r = bench_prompt(dec, mtp, tok, pr, max_new=args.n_gen, reps=args.reps, k=4, draft_win=0)
        out["clean_prompts"][name] = r
        print(
            f"  {name:16s} | pp={r['prefill_tps']:6.0f} t/s | plain={r['plain_tps']:6.1f} | "
            f"mtp4={r['mtp4_tps']:6.1f} (acc={r['mtp4_accept']:.2f}) | adap={r['adaptive_tps']:6.1f} | {r['preview'][:50]}",
            flush=True,
        )

    print(f"\n=== Long-Context Sweep ({args.contexts}) ===", flush=True)
    for ctx in args.contexts:
        plen = ctx - 320
        need = plen + args.n_gen + 64
        pr = wikitext_chunks(tok, "train", plen, 1, skip=math.ceil(1228800 / plen))[0].to("cuda")
        kvm = "bf16" if ctx <= 32768 else "int4"
        win = 2048 if ctx >= 16384 else 0
        try:
            gc.collect()
            torch.cuda.empty_cache()
            dec.kv_mode = kvm
            dec.set_max_len(need)
            mtp.set_window(draft_window=win, draft_sink=64, kv_mode="int8")
            r = bench_prompt(dec, mtp, tok, pr, max_new=args.n_gen, reps=min(2, args.reps), k=4, draft_win=win)
            r["context"] = ctx
            r["kv_mode"] = kvm
            r["draft_window"] = win
            out["context_sweep"].append(r)
            print(
                f"  ctx={ctx:6d} kv={kvm:4s} win={win:4d} | pp={r['prefill_tps']:6.0f} t/s | plain={r['plain_tps']:6.1f} | "
                f"mtp4={r['mtp4_tps']:6.1f} (acc={r['mtp4_accept']:.2f}) | adap={r['adaptive_tps']:6.1f} | VRAM={r['vram_used_gb']:.2f} GiB",
                flush=True,
            )
        except (torch.OutOfMemoryError, VRAMBudgetError) as e:
            print(f"  ctx={ctx:6d} kv={kvm:4s} -> SKIPPED ({e})", flush=True)
            out["context_sweep"].append({"context": ctx, "kv_mode": kvm, "skipped": str(e)})
            torch.cuda.empty_cache()
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\nSaved Qwen3.8-27B-NVFP4 results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
