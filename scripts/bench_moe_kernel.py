"""Microbenchmark for Triton MoE kernels (moe_q4_0 and moe_nvfp4) at M = 1, 2, 4, 6, 9."""

import argparse
import json
from pathlib import Path

import torch

from radan_engine.moe import moe_nvfp4, moe_q4_0
from radan_engine.vram import VRAMGuard


def _bench(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(warm)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    a.record()
    for _ in range(iters):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", type=int, nargs="+", default=[1, 2, 4, 6, 9])
    ap.add_argument("--out", default="results/processed/decode_levers/moe_kernel_bench.json")
    args = ap.parse_args()

    guard = VRAMGuard()
    guard.snapshot("moe_bench")
    results = {"q4_0": [], "nvfp4": []}

    # Gemma 4 26B-A4B shape: E=128, topk=8, K=2816, I=704
    E, topk, K, I = 128, 8, 2816, 704
    w13_q = torch.randint(0, 256, (E, 2 * I, K // 2), device="cuda", dtype=torch.uint8)
    w13_d = torch.ones(E, 2 * I, K // 32, device="cuda", dtype=torch.float16) * 0.05
    w2_q = torch.randint(0, 256, (E, K, I // 2), device="cuda", dtype=torch.uint8)
    w2_d = torch.ones(E, K, I // 32, device="cuda", dtype=torch.float16) * 0.05
    ds = torch.ones(E, device="cuda", dtype=torch.float32)

    for M in args.ms:
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        ids = torch.stack([torch.randperm(E, device="cuda")[:topk] for _ in range(M)])
        wts = torch.full((M, topk), 1.0 / topk, device="cuda", dtype=torch.bfloat16)
        ms = _bench(lambda: moe_q4_0(x, ids, wts, w13_q, w13_d, w2_q, w2_d, ds))
        uniq = int(ids.unique().numel())
        results["q4_0"].append({"M": M, "unique_experts": uniq, "ms": ms, "ms_per_tok": ms / M})
        print(f"moe_q4_0 (E=128,K=2816,I=704) M={M}: {ms*1000:.1f} us ({ms/M*1000:.1f} us/tok, {uniq} uniq exp)", flush=True)

    del w13_q, w13_d, w2_q, w2_d, ds
    torch.cuda.empty_cache()

    # Inkling 2 Mini shape: E=128, topk=8, K=2304, I=1152
    E, topk, K, I = 128, 8, 2304, 1152
    w13_w = torch.randint(0, 256, (E, 2 * I, K // 2), device="cuda", dtype=torch.uint8)
    w13_s = torch.ones(E, 2 * I, K // 16, device="cuda", dtype=torch.float8_e4m3fn)
    w13_amax = torch.ones(E, device="cuda", dtype=torch.float32)
    w13_denom = torch.tensor([6.0], device="cuda", dtype=torch.float32)
    w2_w = torch.randint(0, 256, (E, K, I // 2), device="cuda", dtype=torch.uint8)
    w2_s = torch.ones(E, K, I // 16, device="cuda", dtype=torch.float8_e4m3fn)
    w2_amax = torch.ones(E, device="cuda", dtype=torch.float32)
    w2_denom = torch.tensor([6.0], device="cuda", dtype=torch.float32)

    for M in args.ms:
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        ids = torch.stack([torch.randperm(E, device="cuda")[:topk] for _ in range(M)])
        wts = torch.full((M, topk), 1.0 / topk, device="cuda", dtype=torch.bfloat16)
        ms = _bench(lambda: moe_nvfp4(x, ids, wts, w13_w, w13_s, w13_amax, w13_denom, w2_w, w2_s, w2_amax, w2_denom))
        uniq = int(ids.unique().numel())
        results["nvfp4"].append({"M": M, "unique_experts": uniq, "ms": ms, "ms_per_tok": ms / M})
        print(f"moe_nvfp4 (E=128,K=2304,I=1152) M={M}: {ms*1000:.1f} us ({ms/M*1000:.1f} us/tok, {uniq} uniq exp)", flush=True)

    guard.assert_no_spill("moe_bench")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
