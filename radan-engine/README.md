# Radan engine

Fast, exact LLM decoding and multi-user serving engine on CUDA GPUs, plus the OpenAI/Anthropic network server and Meta Astryx **Radan Studio** web UI.

**Exact** means the engine preserves the model's own greedy output token for token for the weights it runs, verified by teacher-forced parity checks (0 violations).

## What it does

- **Basalt SM120 Native Kernels & CUDA Graphs:** One graph per verify/decode step (`sm_120` NVFP4 MoE experts, FP8-row dense projections, cuDNN/split-KV attention, fused q/k-norm + RoPE, and fused Gated DeltaNet recurrent updates in Triton) with **load-time `M=32` prefill + graph warmup** so Turn 1 never stalls on live Triton autotune.
- **Prompt N-Gram Lookup + Adaptive MTP Speculation:** Combines a <5 us CPU 3-gram lookup over context + generated tokens directly into CUDA-graphed target verification alongside the checkpoint's Multi-Token Prediction (MTP) / DSpark head with EMA hysteresis (`adaptive_k`) and graphed backlog sync.
- **Strata Multi-Turn Prefix KV & Recurrent State Reuse:** Snapshots and restores full KV cache + DeltaNet/indexer recurrent state across multi-turn conversations, skipping redundant prefill on shared conversation prefixes.
- **Multi-User Serving (TriKV & BoxedKV):** Supports high-concurrency `tri` (TriAttention evicting batch KV up to `b=72–80`) and lossless `boxed` (exact tiered CPU/GPU paged KV at 256K logical context) serving modes.
- **OpenAI `/v1/*` + Anthropic `/v1/messages` + Radan Studio UI:** Built-in CLI (`radan`), intelligent per-model hardware planner, live telemetry server, and responsive Astryx web UI (`radan serve`).

## Single-User Benchmarks (RTX 5090 32 GB)

| Model | Config / Levers | Measured (tokens/s, RTX 5090) |
|---|---|---|
| `Qwen4-35B-A3B-NVFP4` | `nvfp4_fp8`, `bf16` KV, Adaptive MTP-3 + Prefix Cache + Prompt Lookup + `M=32` warmup | **188.0** Turn 1 (`0.199s` prefill) → **242.2** Turn 2 (`0.173s` prefill, 88.4% prefix hit, 91 lookup accepted), up to **255.8** (2k prose, 92.2% acc) |
| `Qwen4-35B-A3B-NVFP4` | `int8` KV, Adaptive MTP-3 (2k → 32k → 128k) | **174.2 → 145.9 → 140.0** (0 violations; 2k prose **214.6**) |
| `Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M`) | `nvfp4_fp8`, `bf16` KV / `int8` KV, Adaptive MTP-3 | **192.8–246.8** (`bf16` 2k) · **178.9 → 138.8 → 153.7** (`int8` 2k → 32k → 128k, 0 violations) |
| `Qwen3.8-27B-INT4` | packed INT4, MTP `k=4`, `bf16` KV | **176** at 2k (1.6–2.4× plain step; llama.cpp MTP: 158 at 2k) |
| `Qwen3-4B` | Q8_0 weights, `bf16` KV, 2k → 128k | **280 → 67** (llama.cpp Q8_0: 240 → 47) |
| `Gemma 4 12B` | Q8_0 weights, `bf16` KV, 2k → 128k | **96 → 80** (llama.cpp Q8_0: 97 → 68) |

Detailed raw results live in `results/processed/decode_levers/` (including `qwen4_35b_a3b/qwen4_35b_a3b_basalt_strata_2turn.json`, `qwen4_35b_a3b_fp8dense_2k.json`, `qwen4_35b_a3b_tps.json`, and `qwen4_35b_a3b_unsloth_gguf_tps.json`).

## Multi-User Serving Benchmarks (`Qwen4-35B-A3B`, 256K Logical Context, RTX 5090 32 GB)

| Mode | KV Mode / Budget | Max Batch | Best Aggregate Throughput | Notes |
|---|---|---|---|---|
| `tri` (TriAttention Evicting) | `int4`, budget 4096 | `b=72` | **975.8 agg tok/s** at `b=64` (15.25 tok/s/stream) | 0 graph mismatches vs eager |
| `tri` (TriAttention Evicting) | `int8`, budget 2048 | `b=72` | **937.8 agg tok/s** at `b=64` (14.65 tok/s/stream) | Amortized **937.0 agg tok/s** |
| `tri` (TriAttention Balanced) | `int4`, budget 2048 | `b=80` | **655.0 agg tok/s** at `b=16` (40.94 tok/s/stream) | `b=8`: **445.9 agg** (55.73/stream) |
| `boxed` (Lossless CPU+GPU KV) | `int4`, 256K exact | `b=16` | **581.0 agg tok/s** at `b=15` (38.73 tok/s/stream) | Full lossless recall at 256K |
| `boxed` (Lossless CPU+GPU KV) | `int8`, 256K exact | `b=8` | **517.6 agg tok/s** exact `r1` (**432.3** `r4`, 64.7/stream) | Host RAM ceiling at `b=9` (64 GB) |

## Install

```bash
pip install ./radan-engine                 # torch, transformers, safetensors, numpy, fastapi, uvicorn
pip install "./radan-engine[packed]"       # + compressed-tensors, for packed INT4 checkpoints
```

## CLI, Serving & Python API

```bash
radan models --models-dir G:\models
radan plan   --model Qwen4-35B-A3B-NVFP4 --goal speed
radan serve  --host 0.0.0.0 --port 8000 --models-dir G:\models --model Qwen4-35B-A3B-NVFP4
radan bench  --url http://127.0.0.1:8000 --streams 8 --max-tokens 64
```

```python
from radan_engine import Engine

eng = Engine.load("G:/models/RadixArk/Qwen4-35B-A3B-NVFP4", weights="nvfp4_fp8")
out = eng.generate("Write a concise guide to CUDA graphs.", chat=True, max_new_tokens=256)
print(out.text)
print(out.tokens_per_s, out.accept_rate, out.prefix_hit_tokens, out.lookup_accepted)
```

`Engine.load(...)` supports `weights`, `draft`, `k`, `kv_mode`, `max_context`, `cuda_graphs`, `warmup`, `prefix_cache`, `prompt_lookup`, and `adaptive_k`, all of which can also be toggled per-model in Radan Studio's **Models & Setup** Control Deck.

## Notes

- Tested primarily on NVIDIA RTX 5090 (Blackwell `sm_120`, 32 GB VRAM, Windows, CUDA 13).
- Checkpoints exceeding single-GPU VRAM (e.g. >45 GB) require multi-GPU / >68 GB VRAM or tiered CPU offload.

## License

Apache-2.0.
