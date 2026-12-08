"""Benchmark batched Qwen4-35B-A3B + BoxedKV/ArkVale max concurrency, aggregate tok/s, and per-stream tok/s at 256K."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "radan-engine" / "src"))

from radan_engine.qwen4_batched import Qwen4BatchedBoxedEngine, host_ram_stats
from radan_engine.qwen4_decode import Qwen4MoeDecoder
from radan_engine.vram import vram_stats

DEFAULT_MODEL = r"G:\models\unsloth\Qwen4-35B-A3B-GGUF\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
OUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "processed"
    / "decode_levers"
    / "qwen4_35b_a3b"
    / "qwen4_35b_a3b_boxed_concurrency_256k.json"
)


def load_tokenizer(model_path: str):
    from transformers import AutoTokenizer

    p = Path(model_path)
    if (p.parent / "tokenizer.json").exists() or (p.parent / "tokenizer_config.json").exists():
        return AutoTokenizer.from_pretrained(str(p.parent))
    compat_fb = Path(r"G:\models\RadixArk\Qwen4-35B-A3B-NVFP4\tokenizer-compat")
    if compat_fb.is_dir():
        return AutoTokenizer.from_pretrained(str(compat_fb))
    return AutoTokenizer.from_pretrained(r"G:\models\RadixArk\Qwen4-35B-A3B-NVFP4")


def check_parity_b1_vs_b4(dec: Qwen4MoeDecoder, tok, kv_mode: str = "int8") -> dict:
    """Prefill 4 distinct prompts in B=1 and B=4 engines and verify identical greedy tokens."""
    prompts_txt = [
        "Write a concise Python function implementing binary search on a sorted list:\n```python\n",
        "Explain how Gated DeltaNet differs from standard softmax attention in 3 clear sentences:\n",
        "Given the SQL schema users(id, name, signup_date), write a query counting signups per month:\n```sql\n",
        "Solve step by step: A GPU transfers 32 MiB over PCIe Gen5 x16 at 50 GB/s effective bandwidth. How long does it take?\n",
    ]
    p_ids = [torch.tensor(tok(t, add_special_tokens=False)["input_ids"], dtype=torch.long) for t in prompts_txt]
    max_p = max(len(x) for x in p_ids)
    # Pad prompts to common length P_common with EOS on left? No—run exact same length per prompt or compare aligned steps
    # Align all 4 prompts to same token length L_p for clean batched decoding from common position P
    L_p = min(len(x) for x in p_ids)
    p_aligned = [x[:L_p] for x in p_ids]

    n_gen = 32
    # B=1 references
    b1_gens: list[list[int]] = []
    eng1 = Qwen4BatchedBoxedEngine(dec, batch_size=1, max_len=512, kv_mode=kv_mode, gpu_cap_boxes=48)
    for b in range(4):
        eng1.reset_states()
        eng1.kv_pool.reset()
        first_t = eng1.prefill_stream(0, p_aligned[b])
        seq = [first_t]
        cur_t = torch.tensor([first_t], dtype=torch.long)
        for s in range(n_gen - 1):
            cur_t = eng1.step(cur_t, torch.tensor([L_p + s], dtype=torch.long), use_cuda_graph=False, select_boxes=True)
            seq.append(int(cur_t[0]))
        b1_gens.append(seq)
    del eng1
    gc.collect()
    torch.cuda.empty_cache()

    # B=4 CUDA-graphed runs: (a) _graph_select on every step; (b) _graph_tidal after initial select
    def _run_b4_graph(always_select: bool) -> tuple[int, list[str]]:
        eng4 = Qwen4BatchedBoxedEngine(dec, batch_size=4, max_len=512, kv_mode=kv_mode, gpu_cap_boxes=48)
        firsts = [eng4.prefill_stream(b, p_aligned[b]) for b in range(4)]
        b4_seqs = [[firsts[b]] for b in range(4)]
        cur_t = torch.tensor(firsts, dtype=torch.long)
        for s in range(n_gen - 1):
            cur_t = eng4.step(cur_t, torch.full((4,), L_p + s, dtype=torch.long), use_cuda_graph=True, select_boxes=(True if always_select else s == 0))
            for b in range(4):
                b4_seqs[b].append(int(cur_t[b]))
        mm = sum(sum(1 for a, c in zip(b1_gens[b], b4_seqs[b]) if a != c) for b in range(4))
        samp = [tok.decode(b4_seqs[b], skip_special_tokens=True) for b in range(4)]
        del eng4
        gc.collect()
        torch.cuda.empty_cache()
        return mm, samp

    mm_sel, samples = _run_b4_graph(always_select=True)
    mm_tidal, _ = _run_b4_graph(always_select=False)
    return {
        "kv_mode": kv_mode,
        "prompt_len": L_p,
        "n_gen_per_stream": n_gen,
        "total_tokens": 4 * n_gen,
        "b1_vs_b4_graph_select_mismatches": mm_sel,
        "b1_vs_b4_graph_tidal_mismatches": mm_tidal,
        "b1_vs_b4_mismatches": max(mm_sel, mm_tidal),
        "samples": [s[:120] for s in samples],
    }


def est_cpu_gb_for_batch(dec: Qwen4MoeDecoder, B: int, max_len: int, kv_mode: str, box_size: int = 64) -> float:
    max_boxes = (max_len + box_size - 1) // box_size
    width = dec.hd if kv_mode in ("bf16", "int8") else dec.hd // 2
    elem_b = 2 if kv_mode == "bf16" else 1
    tot = 2 * dec.n_attn * B * dec.nkv * max_boxes * box_size * width * elem_b
    if kv_mode != "bf16":
        G = dec.hd // 32
        tot += 2 * dec.n_attn * B * dec.nkv * max_boxes * box_size * G * 2
    return tot / (1024**3)


def est_gpu_gb_for_batch(dec: Qwen4MoeDecoder, B: int, max_len: int, kv_mode: str, gpu_cap_boxes: int = 48, box_size: int = 64) -> float:
    max_boxes = (max_len + box_size - 1) // box_size
    width = dec.hd if kv_mode in ("bf16", "int8") else dec.hd // 2
    elem_b = 2 if kv_mode == "bf16" else 1
    G = dec.hd // 32
    kv_hot = 2 * dec.n_attn * B * dec.nkv * gpu_cap_boxes * box_size * width * elem_b
    if kv_mode != "bf16":
        kv_hot += 2 * dec.n_attn * B * dec.nkv * gpu_cap_boxes * box_size * G * 2
    digests = 2 * dec.n_attn * B * dec.nkv * max_boxes * dec.hd * 2
    cdim = 2 * dec.lk * dec.dk + dec.lv * dec.dv
    delta = dec.n_delta * B * (dec.lv * dec.dk * dec.dv * 4 + cdim * (dec.conv_k - 1) * 2)
    return (kv_hot + digests + delta) / (1024**3) + 0.08


def run_mode_sweep(
    dec: Qwen4MoeDecoder,
    kv_mode: str,
    batch_candidates: list[int],
    max_len: int = 262272,
    start_pos: int = 262080,
    gpu_cap_boxes: int = 48,
    min_free_ram_gb: float = 3.5,
    max_vram_gb: float = 29.5,
) -> dict:
    """Sweep B up to RAM/VRAM hardware limits and benchmark both CUDA-graphed TidalDecode and every-step BoxedKV."""
    results = []
    stop_reason = None
    for B in batch_candidates:
        gc.collect()
        torch.cuda.empty_cache()
        vs = vram_stats(0)
        hs = host_ram_stats()
        need_cpu = est_cpu_gb_for_batch(dec, B, max_len, kv_mode)
        need_gpu = est_gpu_gb_for_batch(dec, B, max_len, kv_mode, gpu_cap_boxes=gpu_cap_boxes)
        if vs["used_gb"] + need_gpu > max_vram_gb:
            stop_reason = f"VRAM ceiling at B={B}: current {vs['used_gb']:.2f}G + est {need_gpu:.2f}G > {max_vram_gb:.2f}G"
            print("STOP:", stop_reason, flush=True)
            break
        if hs["avail_gb"] - need_cpu < min_free_ram_gb:
            stop_reason = f"Host RAM ceiling at B={B}: avail {hs['avail_gb']:.2f}G - est {need_cpu:.2f}G < {min_free_ram_gb:.2f}G"
            print("STOP:", stop_reason, flush=True)
            break

        print(f"\n=== [{kv_mode.upper()} 256K] Testing B={B} (est +{need_gpu:.2f}G VRAM, +{need_cpu:.2f}G RAM) ===", flush=True)
        try:
            eng = Qwen4BatchedBoxedEngine(dec, batch_size=B, max_len=max_len, kv_mode=kv_mode, gpu_cap_boxes=gpu_cap_boxes)
            eng.kv_pool.populate_synthetic_context(seq_len=start_pos)
            torch.cuda.synchronize()
            vs_after = vram_stats(0)
            hs_after = host_ram_stats()
            if vs_after["used_gb"] > 30.2:
                stop_reason = f"Post-alloc VRAM exceeded ceiling at B={B}: {vs_after['used_gb']:.2f} GiB"
                del eng
                gc.collect()
                torch.cuda.empty_cache()
                break

            tidal = eng.benchmark_decode(start_pos=start_pos, n_steps=48, warmup=8, reselect_every=4, use_cuda_graph=True)
            exact = eng.benchmark_decode(start_pos=start_pos, n_steps=48, warmup=8, reselect_every=1, use_cuda_graph=True)
            vs_run = vram_stats(0)
            hs_run = host_ram_stats()
            row = {
                "batch_size": B,
                "cpu_kv_gb": round(eng.kv_pool.cpu_kv_bytes() / (1024**3), 3),
                "gpu_kv_gb": round(eng.kv_pool.gpu_kv_bytes() / (1024**3), 3),
                "vram": vs_run,
                "host_ram": hs_run,
                "tidal_graph_r4": tidal,
                "boxed_exact_r1": exact,
            }
            results.append(row)
            print(
                f"B={B}: TidalGraph agg={tidal['agg_tps']} t/s ({tidal['per_stream_tps']}/str, {tidal['step_ms']}ms, hit={tidal['hit_rate']}) | "
                f"ExactR1 agg={exact['agg_tps']} t/s ({exact['per_stream_tps']}/str) | VRAM={vs_run['used_gb']:.2f}G RAM_avail={hs_run['avail_gb']:.2f}G",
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

    return {"kv_mode": kv_mode, "runs": results, "stop_reason": stop_reason}


def run_cold_recall_stress(dec: Qwen4MoeDecoder, batch_sizes: list[int], kv_mode: str = "int4", max_len: int = 262272, start_pos: int = 262080) -> list[dict]:
    """Measure cold PCIe box recall latency vs subsequent warm step at 256K across representative batch sizes."""
    out = []
    for B in batch_sizes:
        gc.collect()
        torch.cuda.empty_cache()
        need_cpu = est_cpu_gb_for_batch(dec, B, max_len, kv_mode)
        if host_ram_stats()["avail_gb"] - need_cpu < 3.5:
            continue
        eng = Qwen4BatchedBoxedEngine(dec, batch_size=B, max_len=max_len, kv_mode=kv_mode, gpu_cap_boxes=48)
        # Put 4 high-scoring boxes strictly in cold CPU RAM
        eng.kv_pool.populate_synthetic_context(seq_len=start_pos, cold_needle_boxes=[500, 1500, 2500, 3500])
        toks = torch.randint(100, 5000, (B,), dtype=torch.long)
        pos = torch.full((B,), start_pos, dtype=torch.long)

        # Warm Triton kernels once on warm box_ids=False? Do clean cold step directly after warm kernel JIT:
        eng.kv_pool.hits = 0
        eng.kv_pool.misses = 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        toks = eng.step(toks, pos, use_cuda_graph=False, select_boxes=True)
        torch.cuda.synchronize()
        cold_ms = 1000.0 * (time.perf_counter() - t0)
        cold_misses = eng.kv_pool.misses
        cold_hits = eng.kv_pool.hits

        eng.kv_pool.hits = 0
        eng.kv_pool.misses = 0
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        toks = eng.step(toks, pos + 1, use_cuda_graph=False, select_boxes=True)
        torch.cuda.synchronize()
        warm_ms = 1000.0 * (time.perf_counter() - t1)

        row = {
            "batch_size": B,
            "kv_mode": kv_mode,
            "cold_step_ms": round(cold_ms, 2),
            "cold_agg_tps": round(1000.0 * B / cold_ms, 2),
            "cold_misses": cold_misses,
            "cold_hits": cold_hits,
            "warm_next_step_ms": round(warm_ms, 2),
            "warm_next_agg_tps": round(1000.0 * B / warm_ms, 2),
            "warm_next_misses": eng.kv_pool.misses,
        }
        out.append(row)
        print("COLD STRESS:", row, flush=True)
        del eng
        gc.collect()
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args()

    tok = load_tokenizer(args.model)
    with torch.inference_mode():
        dec = Qwen4MoeDecoder.from_gguf(
            args.model, max_len=256, kv_mode="bf16", load_mtp=False, dense_quant="fp8_row"
        )
        print("Loaded shared Qwen4 weights:", vram_stats(0), host_ram_stats(), flush=True)

        parity_int8 = check_parity_b1_vs_b4(dec, tok, kv_mode="int8")
        print("PARITY INT8 B=1 vs B=4:", {k: v for k, v in parity_int8.items() if k != "samples"}, flush=True)
        for idx_s, s in enumerate(parity_int8["samples"]):
            print(f"  Stream {idx_s}: {repr(s)}", flush=True)

        sweep_int4 = run_mode_sweep(dec, "int4", [1, 2, 4, 8, 12, 14, 15, 16, 18])
        sweep_int8 = run_mode_sweep(dec, "int8", [1, 2, 4, 6, 7, 8, 9, 10])

        max_b_int4 = sweep_int4["runs"][-1]["batch_size"] if sweep_int4["runs"] else 4
        stress_bs = sorted(set([b for b in (4, min(12, max_b_int4), max_b_int4) if b <= max_b_int4]))
        cold_stress = run_cold_recall_stress(dec, stress_bs, kv_mode="int4")

        all_int4 = sweep_int4["runs"]
        all_int8 = sweep_int8["runs"]
        best_agg_int4 = max(all_int4, key=lambda r: r["tidal_graph_r4"]["agg_tps"]) if all_int4 else None
        best_agg_int8 = max(all_int8, key=lambda r: r["tidal_graph_r4"]["agg_tps"]) if all_int8 else None

        report = {
            "model": args.model,
            "gpu": torch.cuda.get_device_name(0),
            "base_vram": vram_stats(0),
            "host_ram": host_ram_stats(),
            "parity_b1_vs_b4_int8": parity_int8,
            "sweep_256k_int4": sweep_int4,
            "sweep_256k_int8": sweep_int8,
            "cold_recall_stress_256k": cold_stress,
            "summary": {
                "max_batch_256k_int4": max_b_int4,
                "max_batch_256k_int8": sweep_int8["runs"][-1]["batch_size"] if all_int8 else 0,
                "best_agg_int4": {
                    "batch_size": best_agg_int4["batch_size"],
                    "agg_tps": best_agg_int4["tidal_graph_r4"]["agg_tps"],
                    "per_stream_tps": best_agg_int4["tidal_graph_r4"]["per_stream_tps"],
                } if best_agg_int4 else None,
                "best_agg_int8": {
                    "batch_size": best_agg_int8["batch_size"],
                    "agg_tps": best_agg_int8["tidal_graph_r4"]["agg_tps"],
                    "per_stream_tps": best_agg_int8["tidal_graph_r4"]["per_stream_tps"],
                } if best_agg_int8 else None,
            },
        }
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("\nSaved report:", out_p, flush=True)
        print("SUMMARY:", json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
