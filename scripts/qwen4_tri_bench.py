"""Calibrate TriAttention pre-RoPE Q/K centers on Qwen4-35B-A3B and benchmark max 256K concurrency & throughput."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "radan-engine" / "src"))

from radan_engine.qwen4_batched import host_ram_stats
from radan_engine.qwen4_decode import Qwen4MoeDecoder
from radan_engine.tri_kv import (
    Qwen4BatchedTriEngine,
    TriCalibrationStats,
    calibrate_qwen4_tri_centers,
)
from radan_engine.vram import vram_stats

DEFAULT_MODEL = r"G:\models\unsloth\Qwen4-35B-A3B-GGUF\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "processed" / "decode_levers" / "qwen4_35b_a3b"
OUT_JSON = OUT_DIR / "qwen4_35b_a3b_tri_concurrency_256k.json"
CALIB_PT = OUT_DIR / "qwen4_triattention_calib.pt"


def load_tokenizer(model_path: str):
    from transformers import AutoTokenizer

    p = Path(model_path)
    if (p.parent / "tokenizer.json").exists() or (p.parent / "tokenizer_config.json").exists():
        return AutoTokenizer.from_pretrained(str(p.parent))
    compat_fb = Path(r"G:\models\RadixArk\Qwen4-35B-A3B-NVFP4\tokenizer-compat")
    if compat_fb.is_dir():
        return AutoTokenizer.from_pretrained(str(compat_fb))
    return AutoTokenizer.from_pretrained(r"G:\models\RadixArk\Qwen4-35B-A3B-NVFP4")


def make_calib_tokens(tok, n_toks: int = 2048) -> torch.Tensor:
    text = (
        "Let us analyze Gated DeltaNet recurrent attention combined with sparse top-k QSA layers in modern MoE LLMs.\n"
        "For any vector x in R^d, RMSNorm scales x by rsqrt(mean(x^2) + eps). "
        "Consider the recurrence S_t = exp(g_t) * S_{t-1} + k_t (beta_t * (v_t - S_{t-1} k_t)^T).\n"
        "def binary_search(nums: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(nums) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        if nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n"
        "Question: Let p be a prime dividing 2025! + 1. Prove that p > 2025 and compute its smallest possible residue mod 4.\n"
        "Solution: Any integer 1 <= k <= 2025 divides 2025!, so gcd(2025! + 1, k) = 1. Hence every prime factor exceeds 2025.\n"
    )
    ids = tok(text, add_special_tokens=False)["input_ids"]
    reps = (n_toks // len(ids)) + 1
    return torch.tensor((ids * reps)[:n_toks], dtype=torch.long)


def check_parity_and_compression(dec: Qwen4MoeDecoder, tok, calib: TriCalibrationStats) -> dict:
    """Verify CUDA-graph exact parity below budget and 4x compression logit quality vs sliding window."""
    prompts_txt = [
        "Write a concise Python function implementing binary search on a sorted list:\n```python\n",
        "Explain how Gated DeltaNet differs from standard softmax attention in 3 clear sentences:\n",
        "Given the SQL schema users(id, name, signup_date), write a query counting signups per month:\n```sql\n",
        "Solve step by step: A GPU transfers 32 MiB over PCIe Gen5 x16 at 50 GB/s effective bandwidth. How long does it take?\n",
    ]
    p_ids = [torch.tensor(tok(t, add_special_tokens=False)["input_ids"], dtype=torch.long) for t in prompts_txt]
    L_p = min(len(x) for x in p_ids)
    pa = [x[:L_p] for x in p_ids]
    n_gen = 32

    def _run_b4(use_graph: bool):
        eng = Qwen4BatchedTriEngine(dec, batch_size=4, budget=2048, max_rope_len=512, kv_mode="int8", calib=calib)
        f = [eng.prefill_stream(b, pa[b]) for b in range(4)]
        seqs = [[f[b]] for b in range(4)]
        ct = torch.tensor(f, dtype=torch.long)
        for s in range(n_gen - 1):
            ct = eng.step(ct, torch.full((4,), L_p + s, dtype=torch.long), use_cuda_graph=use_graph)
            for b in range(4):
                seqs[b].append(int(ct[b]))
        samp = [tok.decode(seqs[b], skip_special_tokens=True) for b in range(4)]
        del eng
        gc.collect()
        torch.cuda.empty_cache()
        return seqs, samp

    eager_seqs, _ = _run_b4(False)
    graph_seqs, samples = _run_b4(True)
    graph_mm = sum(sum(1 for a, b in zip(eager_seqs[i], graph_seqs[i]) if a != b) for i in range(4))

    # 4x Compression Quality Test on 4096-token prompt (budget=1024 vs full 4096 vs naive sliding window)
    p4k = make_calib_tokens(tok, 4096)
    e_full = Qwen4BatchedTriEngine(dec, batch_size=1, budget=8192, max_rope_len=8192, kv_mode="int8", calib=calib)
    t_full, lg_full = e_full.prefill_stream(0, p4k, chunk=512, return_logits=True)
    del e_full; gc.collect(); torch.cuda.empty_cache()

    e_tri = Qwen4BatchedTriEngine(dec, batch_size=1, budget=1024, max_rope_len=8192, kv_mode="int8",
                                  compress_stride=256, sink_tokens=64, recent_tokens=256, calib=calib)
    t_tri, lg_tri = e_tri.prefill_stream(0, p4k, chunk=256, return_logits=True)
    # Generate 24 tokens from compressed 4x TriKV cache to verify coherence
    tri_cont = [t_tri]
    ct = torch.tensor([t_tri], dtype=torch.long)
    for s in range(23):
        ct = e_tri.step(ct, torch.tensor([4096 + s], dtype=torch.long), use_cuda_graph=True)
        tri_cont.append(int(ct[0]))
    tri_text = tok.decode(tri_cont, skip_special_tokens=True)
    compactions_4k = e_tri.kv_pool.compactions
    evicted_4k = e_tri.kv_pool.evicted_tokens
    del e_tri; gc.collect(); torch.cuda.empty_cache()

    # Pure sliding window (sink=64, recent=960 -> budget=1024, zero middle tokens kept)
    e_win = Qwen4BatchedTriEngine(dec, batch_size=1, budget=1024, max_rope_len=8192, kv_mode="int8",
                                  compress_stride=256, sink_tokens=64, recent_tokens=960, calib=calib)
    t_win, lg_win = e_win.prefill_stream(0, p4k, chunk=256, return_logits=True)
    del e_win; gc.collect(); torch.cuda.empty_cache()

    cos_tri = float(F.cosine_similarity(lg_tri.flatten(), lg_full.flatten(), dim=0).item())
    cos_win = float(F.cosine_similarity(lg_win.flatten(), lg_full.flatten(), dim=0).item())

    return {
        "b4_eager_vs_graph_mismatches": graph_mm,
        "total_tokens": 4 * n_gen,
        "samples": [s[:110] for s in samples],
        "compress_4x_4096_to_1024": {
            "tri_logit_cos_vs_full": round(cos_tri, 5),
            "win_logit_cos_vs_full": round(cos_win, 5),
            "tri_top1_matches_full": (t_tri == t_full),
            "win_top1_matches_full": (t_win == t_full),
            "compactions": compactions_4k,
            "evicted_tokens": evicted_4k,
            "tri_continuation": tri_text[:120],
        },
    }


def est_gpu_gb_tri(dec: Qwen4MoeDecoder, B: int, budget: int, compress_stride: int, kv_mode: str) -> float:
    cap = budget + compress_stride
    width = dec.hd if kv_mode in ("bf16", "int8") else dec.hd // 2
    elem_b = 2 if kv_mode == "bf16" else 1
    G = dec.hd // 32
    kv_b = 2 * dec.n_attn * B * dec.nkv * cap * width * elem_b
    if kv_mode != "bf16":
        kv_b += 2 * dec.n_attn * B * dec.nkv * cap * G * 2
    meta_b = dec.n_attn * B * dec.nkv * cap * 8
    cdim = 2 * dec.lk * dec.dk + dec.lv * dec.dv
    delta_b = dec.n_delta * B * (dec.lv * dec.dk * dec.dv * 4 + cdim * (dec.conv_k - 1) * 2)
    ns = (cap + 255) // 256
    scratch_b = B * dec.nkv * ns * 16 * (dec.hd * 4 + 12) + B * 248320 * 2
    return (kv_b + meta_b + delta_b + scratch_b) / (1024**3) + 0.15


def run_tri_sweep(
    dec: Qwen4MoeDecoder,
    calib: TriCalibrationStats,
    kv_mode: str,
    budget: int,
    batch_candidates: list[int],
    compress_stride: int = 256,
    max_vram_gb: float = 29.4,
) -> dict:
    runs = []
    stop_reason = None
    for B in batch_candidates:
        gc.collect()
        torch.cuda.empty_cache()
        vs = vram_stats(0)
        hs = host_ram_stats()
        need_gpu = est_gpu_gb_tri(dec, B, budget, compress_stride, kv_mode)
        srec_gb = (dec.n_delta * B * dec.lv * dec.dk * dec.dv * 4) / (1024**3)
        if vs["used_gb"] + need_gpu > max_vram_gb:
            stop_reason = f"VRAM ceiling at B={B}: {vs['used_gb']:.2f}G + est {need_gpu:.2f}G > {max_vram_gb:.2f}G"
            print("STOP:", stop_reason, flush=True)
            break
        if hs["avail_gb"] - srec_gb < 3.0:
            stop_reason = f"Host RAM temp snapshot margin at B={B}: avail {hs['avail_gb']:.2f}G"
            print("STOP:", stop_reason, flush=True)
            break

        try:
            eng = Qwen4BatchedTriEngine(
                dec, batch_size=B, budget=budget, max_rope_len=262272,
                kv_mode=kv_mode, compress_stride=compress_stride, sink_tokens=64, recent_tokens=512, calib=calib,
            )
            eng.kv_pool.populate_compressed_256k(logical_pos=262080)
            torch.cuda.synchronize()
            res = eng.benchmark_decode(logical_pos=262080, n_steps=48, warmup=8, use_cuda_graph=True)

            # Time 1 periodic compaction event (budget + stride -> budget)
            eng.kv_pool.cur_len_gpu.fill_(eng.kv_pool.cap)
            eng.kv_pool.cur_len_host.fill_(eng.kv_pool.cap)
            torch.cuda.synchronize()
            tc0 = time.perf_counter()
            eng.kv_pool.compact_if_needed()
            torch.cuda.synchronize()
            compact_ms = 1000.0 * (time.perf_counter() - tc0)
            res["compact_ms"] = round(compact_ms, 2)
            res["amortized_step_ms"] = round(res["step_ms"] + compact_ms / compress_stride, 3)
            res["amortized_agg_tps"] = round((1000.0 * B) / res["amortized_step_ms"], 2)

            vs_run = vram_stats(0)
            row = {
                "batch_size": B,
                "gpu_kv_gb": round(eng.kv_pool.gpu_kv_bytes() / (1024**3), 3),
                "vram": vs_run,
                "bench": res,
            }
            runs.append(row)
            print(
                f"[{kv_mode.upper()} b={budget}] B={B}: agg={res['agg_tps']} t/s ({res['per_stream_tps']}/str, "
                f"{res['step_ms']}ms | amort {res['amortized_agg_tps']} t/s, compact={compact_ms:.2f}ms) | "
                f"VRAM={vs_run['used_gb']:.2f}G (free={vs_run['free_gb']:.2f}G)",
                flush=True,
            )
            del eng
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            stop_reason = f"Failed at B={B}: {type(e).__name__}: {e}"
            print("STOP:", stop_reason, flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            break

    return {"kv_mode": kv_mode, "budget": budget, "runs": runs, "stop_reason": stop_reason}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=str(OUT_JSON))
    args = ap.parse_args()

    tok = load_tokenizer(args.model)
    with torch.inference_mode():
        dec = Qwen4MoeDecoder.from_gguf(
            args.model, max_len=256, kv_mode="bf16", load_mtp=False, dense_quant="fp8_row"
        )
        print("Loaded shared Qwen4 weights:", vram_stats(0), host_ram_stats(), flush=True)

        # 1. Calibrate pre-RoPE Q/K concentration centers on 2048 tokens
        t_c0 = time.perf_counter()
        calib_ids = make_calib_tokens(tok, 2048)
        calib = calibrate_qwen4_tri_centers(dec, calib_ids, chunk=512)
        calib.save(CALIB_PT)
        calib_s = time.perf_counter() - t_c0
        r_vals = calib.q_concentration
        calib_summary = {
            "calib_tokens": int(calib_ids.shape[0]),
            "calib_s": round(calib_s, 2),
            "q_conc_min": round(float(r_vals.min()), 4),
            "q_conc_mean": round(float(r_vals.mean()), 4),
            "q_conc_max": round(float(r_vals.max()), 4),
            "calib_path": str(CALIB_PT),
        }
        print("CALIBRATION:", calib_summary, flush=True)

        # 2. Parity & 4x compression check
        quality = check_parity_and_compression(dec, tok, calib)
        print("QUALITY & PARITY:", {k: v for k, v in quality.items() if k != "samples"}, flush=True)

        # 3. 256K-equivalent Concurrency & Throughput Sweeps (GPU-only KV!)
        s_int4_2k = run_tri_sweep(dec, calib, "int4", 2048, [1, 4, 8, 16, 24, 32, 48, 64, 72, 80, 88, 96, 104, 112])
        s_int8_2k = run_tri_sweep(dec, calib, "int8", 2048, [1, 4, 8, 16, 24, 32, 48, 64, 72, 80, 88, 96])
        s_int4_4k = run_tri_sweep(dec, calib, "int4", 4096, [1, 4, 16, 32, 48, 64, 72, 80])

        def _best(sw):
            if not sw["runs"]:
                return None
            r = max(sw["runs"], key=lambda x: x["bench"]["agg_tps"])
            return {
                "max_batch": sw["runs"][-1]["batch_size"],
                "best_agg_batch": r["batch_size"],
                "best_agg_tps": r["bench"]["agg_tps"],
                "best_agg_per_stream": r["bench"]["per_stream_tps"],
                "amortized_agg_tps": r["bench"]["amortized_agg_tps"],
                "b1_tps": sw["runs"][0]["bench"]["agg_tps"],
            }

        report = {
            "model": args.model,
            "gpu": torch.cuda.get_device_name(0),
            "calibration": calib_summary,
            "parity_and_4x_compression": quality,
            "sweep_int4_b2048": s_int4_2k,
            "sweep_int8_b2048": s_int8_2k,
            "sweep_int4_b4096": s_int4_4k,
            "summary": {
                "int4_b2048": _best(s_int4_2k),
                "int8_b2048": _best(s_int8_2k),
                "int4_b4096": _best(s_int4_4k),
            },
        }
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("\nSaved report:", out_p, flush=True)
        print("SUMMARY:", json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
