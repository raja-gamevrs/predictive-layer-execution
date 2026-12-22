"""Hardware inspection, goal-based auto-config, and memory/fit planner for radan_engine."""

from __future__ import annotations

import ctypes
import os
import platform
from typing import Any

import torch

from radan_engine.vram import GIB, estimate_kv_bytes, vram_stats

# Full-attention KV geometry per model family: (n_full_layers, n_kv_heads, head_dim)
_FAMILY_KV_GEOM: dict[str, tuple[int, int, int]] = {
    "qwen4_moe": (11, 2, 256),
    "muse_glimmer": (13, 2, 128),
    "mistral5": (8, 1, 256),
    "qwen35": (16, 4, 256),
    "bonsai25": (16, 4, 256),
    "gemma4_moe": (5, 2, 512),
    "inkling2": (8, 2, 128),
    "gemma": (32, 4, 128),
    "qwen3": (32, 4, 128),
}


def _system_ram_gb() -> tuple[float, float]:
    """Return `(total_ram_gb, available_ram_gb)` across Windows and POSIX."""
    if os.name == "nt":
        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = _MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return round(st.ullTotalPhys / GIB, 2), round(st.ullAvailPhys / GIB, 2)
    try:
        page_sz = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        avail_pages = os.sysconf("SC_AVPHYS_PAGES")
        return round((page_sz * phys_pages) / GIB, 2), round((page_sz * avail_pages) / GIB, 2)
    except (ValueError, AttributeError, OSError):
        return 0.0, 0.0


def detect_hardware(device: int = 0) -> dict[str, Any]:
    """Inspect CUDA GPU, VRAM, CPU cores, and system RAM."""
    ram_total, ram_avail = _system_ram_gb()
    has_cuda = torch.cuda.is_available()
    vs = vram_stats(device) if has_cuda else {"total_gb": 0.0, "used_gb": 0.0, "free_gb": 0.0}
    gpu_name = "CPU Only"
    compute_cap = None
    cuda_ver = None
    if has_cuda:
        try:
            gpu_name = torch.cuda.get_device_name(device)
            major, minor = torch.cuda.get_device_capability(device)
            compute_cap = f"sm_{major}{minor}"
            cuda_ver = torch.version.cuda
        except Exception:
            pass
    return {
        "has_cuda": has_cuda,
        "gpu_name": gpu_name,
        "compute_cap": compute_cap,
        "cuda_version": cuda_ver,
        "vram_total_gb": round(float(vs["total_gb"]), 2),
        "vram_used_gb": round(float(vs["used_gb"]), 2),
        "vram_free_gb": round(float(vs["free_gb"]), 2),
        "vram_torch_reserved_gb": round(float(vs.get("torch_reserved_gb", 0.0)), 2),
        "vram_other_gb": round(float(vs.get("external_vram_gb", max(0.0, vs["used_gb"] - vs.get("torch_reserved_gb", 0.0)))), 2),
        "ram_total_gb": ram_total,
        "ram_available_gb": ram_avail,
        "cpu_cores": os.cpu_count() or 1,
        "platform": f"{platform.system()} {platform.machine()}",
    }


def _mget(model: Any, key: str, default: Any = None) -> Any:
    if isinstance(model, dict):
        return model.get(key, default)
    return getattr(model, key, default)


def _compute_vram_ceiling(total_vram: float, headroom: str) -> float:
    if total_vram > 0.0:
        if headroom == "dedicated":
            return round(max(6.0, total_vram - 0.5), 1)
        if headroom == "light":
            return round(min(24.0, max(6.0, total_vram * 0.75)), 1)
        return round(min(30.0, max(6.0, total_vram - 1.8)), 1)
    if headroom == "dedicated":
        return 31.3
    if headroom == "light":
        return 24.0
    return 30.0


def get_supported_levers(model: Any) -> dict[str, Any]:
    """Return supported engine dials, valid options, and capability flags for a model."""
    family = str(_mget(model, "family", "qwen3"))
    fmt = str(_mget(model, "format", "hf"))
    size_gb = float(_mget(model, "size_gb", 0.0) or 0.0)
    has_mtp = bool(_mget(model, "has_mtp", False))
    assistant_path = _mget(model, "assistant_path", None)
    supports_batched = bool(_mget(model, "supports_batched", family == "qwen4_moe")) and size_gb <= 45.0

    modes = ["single", "tri", "boxed"] if supports_batched else ["single"]

    if family == "muse_glimmer":
        draft_options = ["auto", "dflash2", "adaptive", "none"] if assistant_path else ["none"]
        weight_options = ["auto", "nvfp4_w4a4", "nvfp4_w4a16"]
        k_max = 15 if assistant_path else 0
    elif family == "mistral5":
        draft_options = ["auto", "mtp", "none"] if has_mtp else ["none"]
        weight_options = ["auto", "mxfp4_mxfp8"]
        k_max = 3 if has_mtp else 0
    elif family == "qwen4_moe":
        draft_options = ["auto", "adaptive", "mtp", "none"] if has_mtp else ["none"]
        weight_options = ["auto", "nvfp4_fp8", "nvfp4_bf16"]
        k_max = 3 if (has_mtp or size_gb <= 45.0) else 3
    elif family == "inkling2":
        draft_options = ["auto", "adaptive", "dspark", "none"] if has_mtp else ["none"]
        weight_options = ["nvfp4_mxfp8"]
        k_max = 7
    elif family == "gemma4_moe":
        draft_options = ["auto", "adaptive", "assistant", "tree", "none"] if assistant_path else ["none"]
        weight_options = ["q4_0"]
        k_max = 7 if assistant_path else 0
    elif family in ("bonsai25", "qwen35"):
        draft_options = ["auto", "adaptive", "mtp", "tree", "none"] if has_mtp else ["none"]
        if family == "bonsai25":
            weight_options = ["q2_0"]
        elif fmt == "nvfp4":
            weight_options = ["nvfp4_fp8"]
        else:
            weight_options = ["native"]
        k_max = 4 if has_mtp else 0
    elif family == "qwen3":
        draft_options = ["none", "int4"]
        weight_options = ["auto", "q8", "native"]
        k_max = 6
    else:  # gemma dense
        draft_options = ["none"]
        weight_options = ["auto", "q8", "native"]
        k_max = 0

    return {
        "modes": modes,
        "draft_options": draft_options,
        "weight_options": weight_options,
        "kv_options": ["auto", "bf16", "int8", "int4"],
        "k_max": k_max,
        "supports_cuda_graphs": True,
        "supports_warmup": family in ("qwen4_moe", "muse_glimmer"),
        "supports_prefix_cache": family in ("qwen4_moe", "muse_glimmer"),
        "supports_prompt_lookup": family in ("qwen4_moe", "muse_glimmer"),
        "supports_adaptive_k": bool(has_mtp or assistant_path or family in ("inkling2", "muse_glimmer")),
        "supports_draft_window": family in ("inkling2", "bonsai25", "qwen35", "gemma4_moe"),
        "supports_batched": supports_batched,
    }


def _default_k_for(family: str, draft: str, max_context: int, has_spec: bool) -> int:
    if draft == "none" or not has_spec:
        return 0
    if family == "muse_glimmer":
        return 15 if draft in ("dflash2", "adaptive") else 0
    if family == "mistral5":
        return 3 if draft in ("mtp", "adaptive") else 0
    if family == "qwen4_moe":
        return 3
    if family == "inkling2":
        return 7
    if family == "gemma4_moe":
        return 7 if draft == "tree" else 4
    if family in ("bonsai25", "qwen35"):
        return 3 if max_context >= 65536 else 4
    if family == "qwen3" and draft == "int4":
        return 6
    return 0


def get_optimal_profile(
    model: Any,
    hardware: dict[str, Any] | None = None,
    headroom: str = "shared",
) -> dict[str, Any]:
    """Synthesize an independent, benchmark-backed Basalt/Strata optimal configuration per model."""
    hw = hardware or detect_hardware()
    mid = str(_mget(model, "id", "") or _mget(model, "name", "") or "model")
    low = mid.lower()
    family = str(_mget(model, "family", "qwen3"))
    fmt = str(_mget(model, "format", "hf"))
    size_gb = float(_mget(model, "size_gb", 0.0) or 0.0)
    has_mtp = bool(_mget(model, "has_mtp", False))
    assistant_path = _mget(model, "assistant_path", None)

    total_vram = float(hw.get("vram_total_gb", 0.0) or 0.0)
    vram_ceiling = _compute_vram_ceiling(total_vram, headroom)

    if family == "mistral5":
        cfg = {
            "mode": "single",
            "batch_size": 1,
            "tri_budget": 4096,
            "kv_mode": "int8",
            "max_context": 131072,
            "draft": "none",
            "k": 0,
            "weights": "mxfp4_mxfp8",
            "draft_window": None,
            "vram_ceiling_gb": vram_ceiling,
            "cuda_graphs": True,
            "warmup": True,
            "prefix_cache": False,
            "prompt_lookup": False,
            "adaptive_k": False,
        }
        return {
            "title": "Mistral 5 Nano 95B · SM120 Native + Pinned UVA + CUDA Graphs",
            "rationale": (
                "95.2B total / ~6.7B active hybrid GDP + Sparse MQA (6.4 KB/tok KV!) + Latent MoE. "
                "Native sm_120a kernels + zero-mmap pinned UVA RAM + automatic hot-expert VRAM promotion hit "
                "~109 tok/s plain warm (98.5% VRAM hit), with optional CUDA-graphed MTP-3 (draft=\"mtp\", 0/64 exact)."
            ),
            "philosophy_tags": [
                "Tiered VRAM+RAM MoE",
                "MXFP4 + MXFP8",
                "sm_120a Pinned UVA",
                "SDSA 6.4KB/tok KV",
                "Auto Hot-Expert",
            ],
            "benchmark_range": "108–110 tok/s plain warm · 51–55 tok/s MTP-3 graphed (0/64 exact · sm_120a + pinned UVA)",
            "config": cfg,
        }

    if family == "muse_glimmer":
        has_spec = bool(assistant_path)
        cfg = {
            "mode": "single",
            "batch_size": 1,
            "tri_budget": 4096,
            "kv_mode": "int8",
            "max_context": 131072,
            "draft": "dflash2" if has_spec else "none",
            "k": 15 if has_spec else 0,
            "weights": "nvfp4_w4a4",
            "draft_window": None,
            "vram_ceiling_gb": vram_ceiling,
            "cuda_graphs": True,
            "warmup": True,
            "prefix_cache": True,
            "prompt_lookup": True,
            "adaptive_k": has_spec,
        }
        return {
            "title": "Muse Glimmer 1.5 · Blackwell NVFP4 + DFlash-2 (B=16)",
            "rationale": (
                "Text-only NVFP4 weights (~14.6 GiB, vision tower skipped) with fused QKVG/SwiGLU, split-K SM120 kernels, "
                "W4A4 prefill, ring-buffer sliding KV (39 layers) + INT8 global KV (13 NoPE layers), and DFlash-2 block-diffusion drafting."
            ),
            "philosophy_tags": [
                "Blackwell NVFP4",
                "DFlash-2 B=16",
                "W4A4 Prefill",
                "Hybrid Ring+INT8 KV",
                "Prompt Lookup",
            ],
            "benchmark_range": "83 tok/s plain · 128–141 conv/prose · 592 struct · 11.1K pp2048 (sm_120a + DFlash-2 B=16)",
            "config": cfg,
        }

    if family == "qwen4_moe" and size_gb > 45.0:
        cfg = {
            "mode": "single",
            "batch_size": 1,
            "tri_budget": 4096,
            "kv_mode": "int4",
            "max_context": 32768,
            "draft": "adaptive" if has_mtp else "none",
            "k": 3 if has_mtp else 0,
            "weights": "nvfp4_fp8",
            "draft_window": None,
            "vram_ceiling_gb": vram_ceiling,
            "cuda_graphs": True,
            "warmup": True,
            "prefix_cache": True,
            "prompt_lookup": True,
            "adaptive_k": has_mtp,
        }
        return {
            "title": "Ultra-Large MoE · Strata Tiered + Prefix/Lookup",
            "rationale": (
                f"At {size_gb:.1f} GB (~66 GB active weights + CPU PLE), this 125B+ MoE checkpoint exceeds a single "
                "32 GB GPU. Uses INT4 QSA KV cache + Prompt N-Gram Lookup + Prefix KV Reuse to cut redundant prefill."
            ),
            "philosophy_tags": ["Strata Tiered Footprint", "INT4 QSA KV", "Prompt N-Gram Lookup", "Prefix KV Reuse"],
            "benchmark_range": "Exceeds 32 GB VRAM (requires >68 GB GPU or tiered offload)",
            "config": cfg,
        }

    if family == "qwen4_moe":
        is_nvfp4 = fmt == "nvfp4" or "nvfp4" in low
        cfg = {
            "mode": "single",
            "batch_size": 1,
            "tri_budget": 4096,
            "kv_mode": "bf16",
            "max_context": 32768,
            "draft": "adaptive" if has_mtp else "none",
            "k": 3 if has_mtp else 0,
            "weights": "nvfp4_fp8",
            "draft_window": None,
            "vram_ceiling_gb": vram_ceiling,
            "cuda_graphs": True,
            "warmup": True,
            "prefix_cache": True,
            "prompt_lookup": True,
            "adaptive_k": has_mtp,
        }
        return {
            "title": "Basalt SM120 Native · NVFP4 + FP8-Row + Prefix/Lookup",
            "rationale": (
                f"{'ModelOpt NVFP4' if is_nvfp4 else 'Quantized Q4_K_M/NVFP4'} MoE experts with native FP8-row dense "
                "projections, load-time CUDA graph warmup, adaptive MTP-3, Prefix KV/DeltaNet Reuse, and zero-cost Prompt N-Gram Lookup."
            ),
            "philosophy_tags": [
                "Basalt SM120 NVFP4",
                "FP8-Row Dense",
                "Prefix KV Reuse",
                "Prompt N-Gram Lookup",
                "CUDA Graph Warmup",
            ],
            "benchmark_range": "188–256 tok/s single · 655–976 agg (TriKV)",
            "config": cfg,
        }

    if family == "gemma4_moe":
        has_spec = bool(assistant_path)
        cfg = {
            "mode": "single",
            "batch_size": 1,
            "tri_budget": 4096,
            "kv_mode": "bf16",
            "max_context": 32768,
            "draft": "adaptive" if has_spec else "none",
            "k": 4 if has_spec else 0,
            "weights": "q4_0",
            "draft_window": 2048,
            "vram_ceiling_gb": vram_ceiling,
            "cuda_graphs": True,
            "warmup": True,
            "prefix_cache": False,
            "prompt_lookup": False,
            "adaptive_k": has_spec,
        }
        return {
            "title": "Gemma 4 MoE · Q4_0 + Q8 Assistant Ladder",
            "rationale": (
                "Pairs the Q4_0 MoE target with the paired Q8_0 Assistant drafter under an adaptive k=4 ladder "
                "and 2048-token sparse assistant window for peak single-user generation speed."
            ),
            "philosophy_tags": ["Basalt Q4_0 MoE", "Q8 Assistant Draft", "Adaptive Ladder", "2K Draft Window"],
            "benchmark_range": "240–277 tok/s single" if has_spec else "125–140 tok/s single",
            "config": cfg,
        }

    if family == "inkling2":
        cfg = {
            "mode": "single",
            "batch_size": 1,
            "tri_budget": 4096,
            "kv_mode": "bf16",
            "max_context": 32768,
            "draft": "adaptive" if has_mtp else "none",
            "k": 7 if has_mtp else 0,
            "weights": "nvfp4_mxfp8",
            "draft_window": 2048,
            "vram_ceiling_gb": vram_ceiling,
            "cuda_graphs": True,
            "warmup": True,
            "prefix_cache": False,
            "prompt_lookup": False,
            "adaptive_k": has_mtp,
        }
        return {
            "title": "Inkling-2 · NVFP4/MXFP8 + DSpark k=7 Adaptive",
            "rationale": (
                "Runs native Blackwell NVFP4/MXFP8 looped target weights with the 1-layer DSpark drafter at depth k=7, "
                "adaptive CUDA-graph gating, and a 2048-token sparse draft KV window."
            ),
            "philosophy_tags": ["Basalt NVFP4/MXFP8", "DSpark k=7 Draft", "CUDA Graphs", "2K Draft Window"],
            "benchmark_range": "220–266 tok/s single",
            "config": cfg,
        }

    if family == "bonsai25":
        is_ptq1 = "ptq1" in low or size_gb < 6.5
        cfg = {
            "mode": "single",
            "batch_size": 1,
            "tri_budget": 4096,
            "kv_mode": "bf16",
            "max_context": 131072 if (vram_ceiling >= 18.0) else 32768,
            "draft": "adaptive" if has_mtp else "none",
            "k": 3 if (has_mtp and vram_ceiling >= 18.0) else (4 if has_mtp else 0),
            "weights": "q2_0",
            "draft_window": 2048,
            "vram_ceiling_gb": vram_ceiling,
            "cuda_graphs": True,
            "warmup": True,
            "prefix_cache": False,
            "prompt_lookup": False,
            "adaptive_k": has_mtp,
        }
        return {
            "title": f"Ternary Bonsai 2.5 · {'Ultra-Compact 1-Bit' if is_ptq1 else 'Q2_0'} + Windowed MTP",
            "rationale": (
                f"Hybrid DeltaNet + tiny {size_gb:.1f} GB weights allow massive 128K context with full BF16 KV and "
                "an INT8 2048-token windowed MTP drafter for sustained >125 tok/s long-context decoding."
            ),
            "philosophy_tags": ["Strata Compact Weights", "128K Hybrid DeltaNet", "2K Windowed MTP", "Adaptive k"],
            "benchmark_range": "128–188 tok/s single (2K–128K)",
            "config": cfg,
        }

    if family == "qwen35":
        is_27b = "27b" in low or size_gb >= 15.0
        if fmt == "nvfp4":
            w_mode = "nvfp4_fp8"
        else:
            w_mode = "native"
        # Preserve BF16 KV on compact checkpoints and INT8 KV on 27B checkpoints so 32K+ fits with margin
        kv = "int8" if (is_27b and vram_ceiling < 29.0) else ("bf16" if size_gb <= 21.0 else "int4")
        if is_27b and size_gb >= 19.5 and kv == "bf16" and total_vram > 0 and total_vram <= 32.5:
            kv = "int8"
        cfg = {
            "mode": "single",
            "batch_size": 1,
            "tri_budget": 4096,
            "kv_mode": kv,
            "max_context": 32768 if is_27b else 65536,
            "draft": "adaptive" if has_mtp else "none",
            "k": (4 if has_mtp else 0),
            "weights": w_mode,
            "draft_window": 2048 if has_mtp else None,
            "vram_ceiling_gb": vram_ceiling,
            "cuda_graphs": True,
            "warmup": True,
            "prefix_cache": False,
            "prompt_lookup": False,
            "adaptive_k": has_mtp,
        }
        return {
            "title": f"Qwen3.5/3.8 Hybrid · {w_mode.upper()} + {'MTP-4' if has_mtp else 'CUDA Graphs'}",
            "rationale": (
                f"Uses {kv.upper()} KV cache tailored to {size_gb:.1f} GB weights + DeltaNet linear recurrence, "
                + ("adaptive MTP-4 with 2K sparse draft window." if has_mtp else "CUDA-graphed fused steps.")
            ),
            "philosophy_tags": [f"{w_mode.upper()} Weights", f"{kv.upper()} KV", "MTP-4 Adaptive" if has_mtp else "CUDA Graphs"],
            "benchmark_range": "139–186 tok/s" if (is_27b and has_mtp) else "160–240+ tok/s",
            "config": cfg,
        }

    if family == "gemma":
        cfg = {
            "mode": "single",
            "batch_size": 1,
            "tri_budget": 4096,
            "kv_mode": "bf16",
            "max_context": 32768,
            "draft": "none",
            "k": 0,
            "weights": "q8",
            "draft_window": None,
            "vram_ceiling_gb": vram_ceiling,
            "cuda_graphs": True,
            "warmup": True,
            "prefix_cache": False,
            "prompt_lookup": False,
            "adaptive_k": False,
        }
        return {
            "title": "Gemma 4 Dense · On-the-Fly Q8 + CUDA Graphs",
            "rationale": (
                f"Compresses {size_gb:.1f} GB BF16 weights on-the-fly to lossless-parity W8A16 Q8_0 (~45% VRAM savings) "
                "for exact CUDA-graphed decoding (Gemma 4 dense skips INT4 self-draft to prevent token flips)."
            ),
            "philosophy_tags": ["Strata Q8_0 Compression", "Exact Target Decode", "CUDA Graphs", "BF16 KV"],
            "benchmark_range": "120–165 tok/s single",
            "config": cfg,
        }

    # qwen3 (e.g., MiniCPM5-2B)
    cfg = {
        "mode": "single",
        "batch_size": 1,
        "tri_budget": 4096,
        "kv_mode": "bf16",
        "max_context": 32768,
        "draft": "none",
        "k": 0,
        "weights": "q8",
        "draft_window": None,
        "vram_ceiling_gb": vram_ceiling,
        "cuda_graphs": True,
        "warmup": True,
        "prefix_cache": False,
        "prompt_lookup": False,
        "adaptive_k": False,
    }
    return {
        "title": "Compact Dense · W8A16 Q8_0 + CUDA Graphs",
        "rationale": (
            f"Compact {size_gb:.1f} GB dense checkpoint runs effortlessly with W8A16 Q8_0 weights, BF16 KV up to 32K+, "
            "and full CUDA-graphed single-stream execution."
        ),
        "philosophy_tags": ["Q8_0 Native Speed", "BF16 Exact KV", "CUDA Graphs"],
        "benchmark_range": "180–250+ tok/s single",
        "config": cfg,
    }


def recommend_config(
    model: Any,
    hardware: dict[str, Any] | None = None,
    goal: str = "speed",
    context: int | None = None,
    headroom: str = "shared",
) -> dict[str, Any]:
    """Compute an intelligent default engine config for `(model, hardware, goal)`."""
    hw = hardware or detect_hardware()
    family = str(_mget(model, "family", "qwen3"))
    fmt = str(_mget(model, "format", "hf"))
    size_gb = float(_mget(model, "size_gb", 0.0) or 0.0)
    has_mtp = bool(_mget(model, "has_mtp", False))
    assistant_path = _mget(model, "assistant_path", None)
    supports_batched = bool(_mget(model, "supports_batched", family == "qwen4_moe")) and size_gb <= 45.0

    total_vram = float(hw.get("vram_total_gb", 0.0) or 0.0)
    avail_ram = float(hw.get("ram_available_gb", 0.0) or 0.0)
    vram_ceiling = _compute_vram_ceiling(total_vram, headroom)

    optimal = get_optimal_profile(model, hardware=hw, headroom=headroom)
    opt_cfg = dict(optimal["config"])

    goal_norm = goal if goal in ("speed", "balanced", "throughput", "lossless") else "speed"
    effective_goal = goal_norm
    reasons: list[str] = []

    if goal_norm in ("balanced", "throughput", "lossless") and not supports_batched:
        effective_goal = "speed"
        reasons.append(
            f"Batched modes ({goal_norm}) require a <=45 GB qwen4_moe checkpoint; selected optimal single-stream mode for {family}."
        )

    if effective_goal == "speed":
        cfg = dict(opt_cfg)
        if context is not None:
            ctx = int(context)
            cfg["max_context"] = ctx
            if family == "qwen4_moe":
                cfg["kv_mode"] = "bf16" if ctx <= 32768 else ("int8" if ctx <= 65536 else "int4")
            elif ctx > 65536:
                cfg["kv_mode"] = "int4"
            elif ctx > 32768 and cfg["kv_mode"] == "bf16" and size_gb > 12.0:
                cfg["kv_mode"] = "int8"
            cfg["k"] = _default_k_for(family, cfg["draft"], ctx, bool(has_mtp or assistant_path or family == "inkling2"))
        reasons.append(optimal["rationale"])
    elif effective_goal == "balanced":
        ctx = int(context or 262144)
        batch_sz = 16 if (total_vram == 0.0 or vram_ceiling >= 23.0) else 8
        cfg = {
            "mode": "tri",
            "batch_size": batch_sz,
            "tri_budget": 4096,
            "kv_mode": "int4",
            "max_context": ctx,
            "draft": "none",
            "k": 0,
            "weights": "nvfp4_fp8",
            "draft_window": None,
            "vram_ceiling_gb": vram_ceiling,
            "cuda_graphs": True,
            "warmup": False,
            "prefix_cache": False,
            "prompt_lookup": False,
            "adaptive_k": False,
        }
        reasons.append(
            f"TriKV B={batch_sz} fills the 16-row Split-K MMA tile (~812 tok/s agg, ~51 tok/s per stream) with ~8 GiB VRAM headroom."
        )
    elif effective_goal == "throughput":
        ctx = int(context or 262144)
        if total_vram == 0.0 or total_vram >= 31.0:
            batch_sz = 64
        elif vram_ceiling >= 28.0:
            batch_sz = 48
        elif vram_ceiling >= 23.0:
            batch_sz = 16
        else:
            batch_sz = 8
        cfg = {
            "mode": "tri",
            "batch_size": batch_sz,
            "tri_budget": 4096,
            "kv_mode": "int4",
            "max_context": ctx,
            "draft": "none",
            "k": 0,
            "weights": "nvfp4_fp8",
            "draft_window": None,
            "vram_ceiling_gb": vram_ceiling,
            "cuda_graphs": True,
            "warmup": False,
            "prefix_cache": False,
            "prompt_lookup": False,
            "adaptive_k": False,
        }
        reasons.append(
            f"TriKV B={batch_sz} fills the BM=64 tile for peak aggregate throughput (~976 tok/s at 256K-eq)."
        )
        if headroom in ("shared", "comfortable") and batch_sz == 64:
            reasons.append("Note: B=64 runs near the 31.8 GiB physical ceiling; switch PC Headroom to Dedicated or use B=16 for extra safety margin.")
    else:  # lossless
        ctx = int(context or 262144)
        if avail_ram == 0.0 or avail_ram >= 28.0:
            batch_sz = 14
        elif avail_ram >= 18.0:
            batch_sz = 8
        else:
            batch_sz = 4
        cfg = {
            "mode": "boxed",
            "batch_size": batch_sz,
            "tri_budget": 4096,
            "kv_mode": "int4",
            "max_context": ctx,
            "draft": "none",
            "k": 0,
            "weights": "nvfp4_fp8",
            "draft_window": None,
            "vram_ceiling_gb": vram_ceiling,
            "cuda_graphs": True,
            "warmup": False,
            "prefix_cache": False,
            "prompt_lookup": False,
            "adaptive_k": False,
        }
        reasons.append(
            f"BoxedKV B={batch_sz} keeps lossless full 256K KV in system RAM (~19.7 GiB CPU KV + ~26.5 GiB GPU) with DMA box recall."
        )

    return {
        "goal": goal_norm,
        "effective_goal": effective_goal,
        "headroom": headroom,
        "config": cfg,
        "reasons": reasons,
        "optimal_profile": optimal,
    }


def _estimate_weights_footprint(family: str, fmt: str, size_gb: float, weights: str) -> tuple[float, float]:
    """Return `(weights_vram_gb, weights_ram_gb)` for a loaded model."""
    wlow = (weights or "auto").lower()
    if family == "qwen4_moe":
        # Ultra-large 125B+ checkpoints (e.g. Flash-Next 77.88 GB) cannot fit in 21 GB!
        if size_gb > 45.0:
            return round(size_gb * 0.85, 2), round(size_gb * 0.15, 2)
        # PLE embedding table (~5.8 GiB) stays in pinned/CPU RAM; experts + dense sit in GPU VRAM.
        extra_bf16 = 2.9 if wlow in ("nvfp4_bf16", "gguf_nvfp4_bf16", "bf16") else 0.0
        if fmt == "nvfp4":
            return round(21.2 + extra_bf16, 2), 5.8
        return round(19.5 + extra_bf16, 2), 5.8
    if family == "muse_glimmer":
        # Text-only NVFP4 weights ~14.6 GiB + ~1.6 GiB swizzled scales (vision tower ~1.6 GiB skipped)
        return 16.2, 0.4
    if family == "mistral5":
        # ~4.5 GiB dense MXFP8 + ~20 GiB VRAM expert cache; ~48 GiB full 512 MXFP4 experts in System RAM
        return 24.5, 48.0
    if family == "gemma4_moe":
        return (size_gb if size_gb > 0 else 13.5), 0.5
    if family == "bonsai25":
        return (round(size_gb + 0.5, 2) if size_gb > 0 else 7.8), 0.3
    if family == "inkling2":
        return (size_gb if size_gb > 0 else 18.8), 0.4
    if family == "qwen35":
        return (size_gb if size_gb > 0 else 18.0), 0.5
    # Dense HF models quantized on-the-fly to Q8 unless weights="native"
    scale = 1.0 if wlow == "native" else 0.55
    base = size_gb if size_gb > 0 else 8.0
    return round(base * scale, 2), 0.4


def _estimate_speed(
    family: str,
    mode: str,
    batch_size: int,
    kv_mode: str,
    draft: str,
    size_gb: float = 0.0,
    config: dict[str, Any] | None = None,
) -> tuple[float, float, str]:
    """Return `(aggregate_tps, per_stream_tps, note)` reflecting active engine levers."""
    c = config or {}
    cuda_graphs = bool(c.get("cuda_graphs", True))
    prefix_cache = bool(c.get("prefix_cache", family == "qwen4_moe"))
    prompt_lookup = bool(c.get("prompt_lookup", family == "qwen4_moe"))
    adaptive_k = bool(c.get("adaptive_k", draft == "adaptive"))
    weights = str(c.get("weights", "auto")).lower()
    raw_k = c.get("k")
    eff_k = int(raw_k) if raw_k is not None else (0 if draft == "none" else 3)

    graph_mult = 1.0 if cuda_graphs else 0.68
    notes: list[str] = []

    if family == "qwen4_moe":
        if size_gb > 45.0:
            base = 42.0 * graph_mult
            return round(base, 1), round(base, 1), "Exceeds 32 GB single-GPU VRAM; throughput requires multi-GPU or tiered RAM weights."
        if mode == "tri":
            curve = {1: 112.0, 4: 297.0, 8: 572.0, 16: 812.4, 24: 543.0, 32: 629.0, 48: 782.3, 64: 975.8}
            keys = sorted(curve)
            if batch_size in curve:
                agg = curve[batch_size]
            elif batch_size < keys[0]:
                agg = curve[keys[0]] * (batch_size / keys[0])
            elif batch_size > keys[-1]:
                agg = curve[keys[-1]] * 0.5
            else:
                lo = max(k for k in keys if k < batch_size)
                hi = min(k for k in keys if k > batch_size)
                agg = curve[lo] + ((batch_size - lo) / (hi - lo)) * (curve[hi] - curve[lo])
            agg *= graph_mult
            return round(agg, 1), round(agg / max(1, batch_size), 1), "RTX 5090 70%-PL TriKV sweep" + (" (eager graph off)" if not cuda_graphs else "")
        if mode == "boxed":
            curve = {1: 117.3, 4: 340.0, 8: 517.6 if kv_mode == "int8" else 560.0, 12: 640.0, 14: 674.3, 16: 626.7}
            keys = sorted(curve)
            if batch_size in curve:
                agg = curve[batch_size]
            elif batch_size > keys[-1]:
                agg = 520.0
            else:
                lo = max((k for k in keys if k < batch_size), default=keys[0])
                hi = min((k for k in keys if k > batch_size), default=keys[-1])
                agg = curve[lo] if lo == hi else curve[lo] + ((batch_size - lo) / (hi - lo)) * (curve[hi] - curve[lo])
            agg *= graph_mult
            return round(agg, 1), round(agg / max(1, batch_size), 1), "RTX 5090 70%-PL BoxedKV sweep"
        has_mtp_active = draft != "none" and eff_k > 0
        if has_mtp_active:
            k_scale = 0.85 if eff_k == 1 else (0.94 if eff_k == 2 else 1.0)
            base = 175.0 * k_scale
        elif prompt_lookup:
            base = 136.0
        else:
            base = 122.0
        if weights in ("nvfp4_bf16", "gguf_nvfp4_bf16", "bf16"):
            base *= 0.88
            notes.append("BF16 dense")
        else:
            notes.append("FP8-row dense")
        if prompt_lookup:
            notes.append("Prompt N-Gram Lookup")
        if prefix_cache:
            notes.append("Prefix KV/DeltaNet Cache")
        if not cuda_graphs:
            base *= graph_mult
            notes.append("CUDA Graphs OFF")
        if not adaptive_k and has_mtp_active:
            notes.append("Fixed-k (no EMA hysteresis)")
        return round(base, 1), round(base, 1), " · ".join(notes) + " (up to ~255 tok/s on high-accept code/prose)"

    if family == "muse_glimmer":
        has_df = draft in ("dflash2", "adaptive") and eff_k > 0
        spd = (141.0 if has_df else 83.2) * graph_mult
        note = "Muse Glimmer 1.5 sm_120a NVFP4" + (" + DFlash-2 (B=16, up to 592 tok/s struct, 11.1K pp2048)" if has_df else " plain (83 tok/s, 11.1K pp2048)")
        return round(spd, 1), round(spd, 1), note
    if family == "mistral5":
        has_m = draft in ("mtp", "adaptive") and eff_k > 0
        spd = (36.6 if has_m else 104.6) * graph_mult
        note = "Mistral 5 Nano 95B sm_120a + UVA" + (" + MTP-3 (0/64 exact)" if has_m else " plain (97.4% VRAM hit, 105 tok/s)")
        return round(spd, 1), round(spd, 1), note
    if family == "gemma4_moe":
        spd = (276.9 if (draft != "none" and eff_k > 0) else 135.0) * graph_mult
        return round(spd, 1), round(spd, 1), "Single-stream Gemma4 MoE" + (" (CUDA Graphs OFF)" if not cuda_graphs else "")
    if family == "inkling2":
        spd = (266.0 if (draft != "none" and eff_k > 0) else 130.0) * graph_mult
        return round(spd, 1), round(spd, 1), "Single-stream DSpark MTP" + (" (CUDA Graphs OFF)" if not cuda_graphs else "")
    if family == "bonsai25":
        ctx = int(c.get("max_context", 32768) or 32768)
        base = 187.8 if ctx <= 16384 else 128.5
        spd = (base if (draft != "none" and eff_k > 0) else 78.0) * graph_mult
        return round(spd, 1), round(spd, 1), "Ternary Bonsai 2.5 MTP" + (" (CUDA Graphs OFF)" if not cuda_graphs else "")
    if family == "qwen35":
        base = 186.0 if size_gb < 15.0 else 142.0
        spd = (base if (draft != "none" and eff_k > 0) else 76.0) * graph_mult
        return round(spd, 1), round(spd, 1), "Qwen3.5/3.8 MTP/adaptive" + (" (CUDA Graphs OFF)" if not cuda_graphs else "")
    spd = (190.0 if draft != "none" else 145.0) * (1.0 if weights != "native" else 0.72) * graph_mult
    return round(spd, 1), round(spd, 1), f"Single-stream {'Q8_0' if weights != 'native' else 'BF16'} decode"


def plan_model_run(
    model: Any,
    config: dict[str, Any],
    hardware: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Estimate VRAM/RAM usage, fit status, tile-alignment warnings, and expected tok/s."""
    hw = hardware or detect_hardware()
    family = str(_mget(model, "family", "qwen3"))
    fmt = str(_mget(model, "format", "hf"))
    size_gb = float(_mget(model, "size_gb", 0.0) or 0.0)
    has_mtp = bool(_mget(model, "has_mtp", False))
    assistant_path = _mget(model, "assistant_path", None)

    mode = str(config.get("mode", "single"))
    batch_size = max(1, int(config.get("batch_size", 1) or 1))
    tri_budget = max(256, int(config.get("tri_budget", 4096) or 4096))
    kv_mode = str(config.get("kv_mode", "auto"))
    max_context = max(512, int(config.get("max_context", 32768) or 32768))
    draft = str(config.get("draft", "auto"))
    weights = str(config.get("weights", "auto"))
    vram_ceiling = float(config.get("vram_ceiling_gb", 30.0) or 30.0)

    eff_kv = kv_mode
    if eff_kv == "auto":
        if mode in ("tri", "boxed"):
            eff_kv = "int4"
        elif family in ("qwen3", "gemma"):
            eff_kv = "bf16"
        elif max_context <= 32768 and size_gb <= 45.0:
            eff_kv = "bf16"
        elif max_context <= 65536 and size_gb <= 45.0:
            eff_kv = "int8"
        else:
            eff_kv = "int4"

    n_l, nkv, hd = _FAMILY_KV_GEOM.get(family, (16, 4, 128))
    weights_vram, weights_ram = _estimate_weights_footprint(family, fmt, size_gb, weights)

    drafter_vram = 0.0
    if mode == "single" and draft != "none":
        if family == "muse_glimmer" and assistant_path:
            drafter_vram = 1.8
        elif family == "gemma4_moe" and assistant_path:
            drafter_vram = 1.8
        elif family == "inkling2" and has_mtp:
            drafter_vram = 0.9
        elif has_mtp:
            drafter_vram = 1.05
        elif draft == "int4":
            drafter_vram = round(weights_vram * 0.5, 2)

    kv_vram = 0.0
    kv_ram = 0.0
    if mode == "single":
        kv_vram = estimate_kv_bytes(n_l, nkv, hd, max_context, eff_kv) / GIB
        if family == "muse_glimmer":
            kv_vram += 0.08  # 39 sliding-window ring buffers (4096 slots BF16)
        elif family in ("qwen4_moe", "qwen35", "bonsai25"):
            kv_vram += 0.06  # DeltaNet recurrent state for 1 stream
        overhead_vram = 1.4
    elif mode == "tri":
        cap = tri_budget + 256
        kv_per_stream_vram = estimate_kv_bytes(n_l, nkv, hd, cap, eff_kv) / GIB + 0.060
        kv_vram = batch_size * kv_per_stream_vram
        overhead_vram = 1.8 + 0.045 * batch_size
    else:  # boxed
        hot_slots = min(max_context, 2048)
        kv_vram = batch_size * (estimate_kv_bytes(n_l, nkv, hd, hot_slots, eff_kv) / GIB + 0.060)
        kv_ram = batch_size * (estimate_kv_bytes(n_l, nkv, hd, max_context, eff_kv) / GIB)
        overhead_vram = 2.1 + 0.05 * batch_size

    live_other_vram = round(max(0.8, float(hw.get("vram_other_gb", 0.0) or 0.0)), 2)
    total_vram_est = round(weights_vram + drafter_vram + kv_vram + overhead_vram + live_other_vram, 2)
    total_ram_est = round(weights_ram + kv_ram + 1.5, 2)

    vram_total = float(hw.get("vram_total_gb", 0.0) or 0.0)
    ram_total = float(hw.get("ram_total_gb", 0.0) or 0.0)
    ram_avail = float(hw.get("ram_available_gb", 0.0) or 0.0)
    missing_shards = int(_mget(model, "missing_shards", 0) or 0)

    vram_headroom = round(vram_ceiling - total_vram_est, 2)
    ram_headroom = round((ram_avail if ram_avail > 0 else ram_total) - total_ram_est, 2) if ram_total > 0 else 0.0

    warnings: list[str] = []
    recommended_fix: dict[str, Any] | None = None

    if missing_shards > 0:
        warnings.append(f"Incomplete multi-shard checkpoint: missing {missing_shards} shard(s) on disk.")

    if family == "qwen4_moe" and mode in ("tri", "boxed") and 24 <= batch_size <= 48:
        warnings.append(
            f"Tile-alignment cliff at B={batch_size}: w8_fp8_row and MoE switch to BM=64 tiles above B=16, leaving B={batch_size} underfilled (543-782 tok/s). Use B=16 (812 tok/s, 8.3 GiB free) or B=64 (976 tok/s)."
        )
        recommended_fix = {"batch_size": 16}

    if size_gb > 45.0 and vram_total > 0 and weights_vram > vram_total:
        warnings.append(
            f"Checkpoint footprint ({size_gb:.1f} GB) requires ~{weights_vram:.1f} GiB GPU VRAM even in compressed form, exceeding a single {vram_total:.1f} GiB GPU."
        )

    if missing_shards > 0:
        level = "exceeds"
        summary = f"Incomplete multi-shard checkpoint: missing {missing_shards} shard(s) on disk."
    elif mode != "single" and (family != "qwen4_moe" or size_gb > 45.0):
        level = "exceeds"
        summary = f"Batched {mode} mode is unsupported for {family} ({size_gb:.1f} GB); use mode='single'."
        recommended_fix = {"mode": "single", "batch_size": 1}
    elif (vram_total > 0 and total_vram_est > vram_total - 0.15) or (ram_total > 0 and total_ram_est > ram_total - 2.0):
        level = "exceeds"
        if total_ram_est > ram_total - 2.0:
            summary = f"Needs ~{total_ram_est:.1f} GiB RAM (exceeds {ram_total:.1f} GiB system RAM)."
            recommended_fix = {"batch_size": max(1, batch_size // 2)}
        else:
            summary = f"Estimated {total_vram_est:.1f} GiB VRAM ({total_vram_est - live_other_vram:.1f} GiB model + {live_other_vram:.1f} GiB other GPU apps) exceeds {vram_total:.1f} GiB GPU."
            if mode == "tri" and batch_size > 16:
                recommended_fix = {"batch_size": 16, "kv_mode": "int4"}
            elif weights in ("native", "nvfp4_bf16", "bf16") and family in ("qwen3", "gemma", "qwen4_moe"):
                recommended_fix = {"weights": "nvfp4_fp8" if family == "qwen4_moe" else "q8"}
            elif eff_kv != "int4":
                recommended_fix = {"kv_mode": "int4"}
            else:
                recommended_fix = {"max_context": min(max_context, 32768), "draft": "none"}
    elif total_vram_est > vram_ceiling or vram_headroom < 1.5 or (ram_total > 0 and ram_headroom < 1.5):
        level = "tight"
        summary = f"Tight fit: ~{total_vram_est:.1f} GiB VRAM (ceiling {vram_ceiling:.1f} GiB), {total_ram_est:.1f} GiB RAM."
        if recommended_fix is None and mode == "tri" and batch_size > 16:
            recommended_fix = {"batch_size": 16}
        elif recommended_fix is None and eff_kv == "bf16":
            recommended_fix = {"kv_mode": "int8"}
    else:
        level = "fits"
        summary = f"Fits cleanly: ~{total_vram_est:.1f} GiB VRAM ({vram_headroom:+.1f} GiB vs ceiling) and ~{total_ram_est:.1f} GiB RAM."

    if live_other_vram >= 2.0 and (level != "fits" or vram_headroom < 2.0):
        avail_for_radan = max(0.0, vram_total - live_other_vram) if vram_total > 0 else 0.0
        warnings.append(
            f"External GPU apps/desktop are currently using {live_other_vram:.1f} GiB VRAM (leaving ~{avail_for_radan:.1f} GiB for Radan). Close or unload other GPU apps (e.g. ComfyUI) to reclaim VRAM."
        )

    agg_tps, str_tps, est_note = _estimate_speed(
        family, mode, batch_size, eff_kv, draft, size_gb=size_gb, config=config
    )

    return {
        "effective_kv_mode": eff_kv,
        "supported_levers": get_supported_levers(model),
        "optimal_profile": get_optimal_profile(model, hardware=hw),
        "memory": {
            "weights_vram_gb": round(weights_vram, 2),
            "drafter_vram_gb": round(drafter_vram, 2),
            "kv_vram_gb": round(kv_vram, 2),
            "overhead_vram_gb": round(overhead_vram, 2),
            "other_vram_gb": live_other_vram,
            "total_vram_gb": total_vram_est,
            "vram_ceiling_gb": round(vram_ceiling, 2),
            "vram_total_gb": round(vram_total, 2),
            "vram_headroom_gb": vram_headroom,
            "weights_ram_gb": round(weights_ram, 2),
            "kv_ram_gb": round(kv_ram, 2),
            "total_ram_gb": total_ram_est,
            "ram_total_gb": round(ram_total, 2),
            "ram_headroom_gb": ram_headroom,
        },
        "fit": {
            "level": level,
            "summary": summary,
            "warnings": warnings,
            "recommended_fix": recommended_fix,
        },
        "estimate": {
            "aggregate_tps": agg_tps,
            "per_stream_tps": str_tps,
            "note": est_note,
        },
    }
