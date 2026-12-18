# Predictive Layer Execution (PLE)

A falsifiable investigation into speculating downstream transformer projections from
*predicted* intermediate activations, then reconciling that speculative work against the
exact computation.

> PLE is an unproven hypothesis. The goal is reproducible evidence — including negative
> results. A valid outcome of this project is GO, PIVOT, or STOP.

## Outcome so far: the Radan engine

The original PLE idea failed its pre-registered tests. Profiling the decode step instead led to exact
speed-ups that became the **[Radan engine](radan-engine/)** (`radan_engine`), our open-source local inference
and multi-user serving engine with OpenAI/Anthropic APIs and the Meta Astryx **Radan Studio** web UI. On one
RTX 5090 (32 GB), measured results include:

- **Qwen4-35B-A3B (`NVFP4` + `FP8-row` dense + Adaptive MTP-3 + Prefix Cache + Prompt Lookup):** **188.0 tok/s**
  on Turn 1 (`0.199s` prefill after `M=32` warmup) and **242.2 tok/s** on multi-turn Turn 2 (`0.173s` prefill,
  88.4% prefix hit, 91 lookup accepted), peaking at **255.8 tok/s** on 2k prose (`bf16` KV), and **174.2 → 145.9 → 140.0 tok/s**
  across 2k → 32k → 128k (`int8` KV, 0 violations).
- **Multi-user serving (Qwen4-35B-A3B at 256K logical context):** **975.8 agg tok/s** at `b=64` with TriKV
  (`int4`, budget 4096, max `b=72`), **655.0 agg tok/s** at `b=16` (`40.9 tok/s`/stream), and **581.0 agg tok/s**
  (`int4`, `b=15`) / **517.6 agg tok/s** (`int8`, `b=8`) with lossless exact BoxedKV.
- **Qwen3-4B / Gemma 4 12B / Qwen3.8-27B (matched weights vs llama.cpp):** 1.19–1.43× faster than llama.cpp on
  Qwen3-4B (`Q8_0`: 280 → 67 tok/s), level to 1.17× on Gemma 4 12B (`Q8_0`: 96 → 80 tok/s), and 176 vs 158 tok/s on
  Qwen3.8-27B INT4 with MTP at 2k context, always with greedy output parity.

The whole story, failures included, in plain language: [`docs/STORY.md`](docs/STORY.md). See [`radan-engine/README.md`](radan-engine/README.md) for the full benchmark tables. The research code imports the engine through the old `ple.*` module names, so install it first: `pip install -e radan-engine`.

## Idea

```
Exact:      h_(l+1) = F_l(h_l)
Predict:    ĥ_(l+1) = h_l + P_l(h_l)
Speculate:  ŷ = W ĥ_(l+1) + b
Error:      e = h_(l+1) − ĥ_(l+1)
Correct:    y = ŷ + W e          (exact, but W e can cost as much as recomputing)
```

The research problem is finding corrections that are cheaper than recomputation
(low-rank, block, sparse), or enough real overlap on the GPU to cut critical-path latency
at matched output quality.

The five ways PLE manipulates a frozen model — residual prediction, speculative branches,
QKV/MLP operation-level speculation, lightweight adapters and CUDA scheduling — are in
[`docs/techniques.md`](docs/techniques.md).

## Starting stack

| Component | Choice |
|---|---|
| Primary model | [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base) |
| Secondary model | [Qwen2.5-3B](https://huggingface.co/Qwen/Qwen2.5-3B) (base) |
| Debug model | TinyLlama-1.1B class |
| Model execution | PyTorch + Hugging Face Transformers |
| Initial precision | BF16 (metric accumulators in FP32) |
| Quantization experiments | INT4/NF4 later, as an ablation only |
| Baseline GPU | RTX 5090 32 GB (changed from the RTX 3090 on 2026-11-23: it is the GPU available now) |
| Comparative GPU | RTX 3090 24 GB, when available |
| First experiment | Hidden-state prediction + projection correction economics |
| First workload | Prefill |
| Paper decision | After novelty review + experimental gate |

## Stage plan

| Stage | Work | Gate |
|---|---|---|
| A | Literature, prior-art ledger, novelty boundary | Written novelty boundary before coding |
| B | Pinned baseline, exact reference, activation capture | Baseline CV < 5% |
| C | Predictors: identity, linear, low-rank, tiny MLP | Beats identity / zero-delta on held-out data |
| D | Correction economics microbenchmarks | A structured correction materially cheaper than exact projection |
| E | Runtime overlap with CUDA streams/events | Trace shows real concurrency, no severe contention |
| F | Prefill sweeps, then decode | ≥ 5% stable latency gain at matched quality |

Thresholds are pre-registered in [`docs/hypothesis_preregistration.md`](docs/hypothesis_preregistration.md)
and [`configs/quality_thresholds.yaml`](configs/quality_thresholds.yaml). Changing them after
results are visible requires a dated rationale and a rerun, and is labelled exploratory.

## Layout

```
configs/          model, sweep and threshold configs
docs/             research review, novelty matrix, preregistration, protocol, results
src/ple/          library code (loader, exact reference, capture, predictors, correction, ...)
tests/            correctness tests (exact path, correction identity, commit safety, ...)
scripts/          entry points (verify_model, capture_traces, fit_predictors, bench_*)
data/             prompt manifest; traces/ is git-ignored
results/          raw/, processed/, plots/
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e radan-engine
pip install -e ".[dev]"
pytest
python scripts/verify_model.py --config configs/debug_tinyllama.yaml
```

Model weights are large; point the Hugging Face cache at a big drive with `HF_HOME`
(on the reference machine: `HF_HOME=G:\hf`).

## Rules of the road

- The exact forward path is never modified; speculative tensors are never committed unverified.
- Never report theoretical FLOP savings as measured latency.
- Keep dtype, batch, sequence and software versions matched across GPUs; 3090 vs 5090 is a
  hardware comparison, not a PLE ablation.
- Predictor training prompts and evaluation prompts are disjoint.
- Publish everything, including regressions and no-speedup cases.

## License

Code is Apache-2.0. Model weights keep their own licenses — check each model card.
