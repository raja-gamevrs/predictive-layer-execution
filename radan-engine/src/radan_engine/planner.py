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
        "ram_total_gb": ram_total,
        "ram_available_gb": ram_avail,
        "cpu_cores": os.cpu_count() or 1,
        "platform": f"{platform.system()} {platform.machine()}",
    }


def _mget(model: Any, key: str, default: Any = None) -> Any:
    if isinstance(model, dict):
        return model.get(key, default)
    return getattr(model, key, default)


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
    supports_batched = bool(_mget(model, "supports_batched", family == "qwen4_moe"))

    total_vram = float(hw.get("vram_total_gb", 0.0) or 0.0)
    avail_ram = float(hw.get("ram_available_gb", 0.0) or 0.0)

    if total_vram > 0.0:
        if headroom == "dedicated":
            vram_ceiling = round(max(6.0, total_vram - 0.5), 1)
        else:
            vram_ceiling = round(min(30.0, max(6.0, total_vram - 1.8)), 1)
    else:
        vram_ceiling = 30.0 if headroom == "shared" else 31.3

    goal_norm = goal if goal in ("speed", "balanced", "throughput", "lossless") else "speed"
    effective_goal = goal_norm
    reasons: list[str] = []

    if goal_norm in ("balanced", "throughput", "lossless") and not supports_batched:
        effective_goal = "speed"
        reasons.append(
            f"Batched modes ({goal_norm}) require qwen4_moe; selected single-stream max-speed mode for {family}."
        )

    if effective_goal == "speed":
        ctx = int(context or 32768)
        draft = "adaptive" if (has_mtp or assistant_path or family == "inkling2") else "none"
        if ctx <= 32768 and (vram_ceiling >= 24.0 or size_gb <= 16.0 or fmt in ("gguf", "nvfp4")):
            kv_mode = "bf16"
        elif ctx <= 65536:
            kv_mode = "int8"
        else:
            kv_mode = "int4"
        cfg = {
            "mode": "single",
            "batch_size": 1,
            "tri_budget": 4096,
            "kv_mode": kv_mode,
            "max_context": ctx,
            "draft": draft,
            "weights": "auto",
            "vram_ceiling_gb": vram_ceiling,
        }
        reasons.append(
            f"Single-stream CUDA-graphed decode with draft={draft} and kv={kv_mode} at {ctx:,} context."
        )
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
            "weights": "auto",
            "vram_ceiling_gb": vram_ceiling,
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
            "weights": "auto",
            "vram_ceiling_gb": vram_ceiling,
        }
        reasons.append(
            f"TriKV B={batch_sz} fills the BM=64 tile for peak aggregate throughput (~976 tok/s at 256K-eq)."
        )
        if headroom == "shared" and batch_sz == 64:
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
            "weights": "auto",
            "vram_ceiling_gb": vram_ceiling,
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
    }


def _estimate_weights_footprint(family: str, fmt: str, size_gb: float, weights: str) -> tuple[float, float]:
    """Return `(weights_vram_gb, weights_ram_gb)` for a loaded model."""
    if family == "qwen4_moe":
        # PLE embedding table (~5.8 GiB) stays in pinned/CPU RAM; experts + dense sit in GPU VRAM.
        if fmt == "nvfp4":
            return 21.2, 5.8
        return 19.5, 5.8
    if family == "gemma4_moe":
        return (size_gb if size_gb > 0 else 13.5), 0.5
    if family == "bonsai25":
        return (size_gb + 0.5 if size_gb > 0 else 7.8), 0.3
    if family == "inkling2":
        return (size_gb if size_gb > 0 else 18.8), 0.4
    if family == "qwen35":
        return (size_gb if size_gb > 0 else 18.0), 0.5
    # Dense HF models quantized on-the-fly to Q8 unless weights="native"
    scale = 1.0 if weights == "native" else 0.55
    base = size_gb if size_gb > 0 else 8.0
    return round(base * scale, 2), 0.4


def _estimate_speed(family: str, mode: str, batch_size: int, kv_mode: str, draft: str) -> tuple[float, float, str]:
    """Return `(aggregate_tps, per_stream_tps, note)` based on RTX 5090 measurements."""
    if family == "qwen4_moe":
        if mode == "tri":
            # Measured TriKV INT4 b=4096 curve on 70% PL RTX 5090
            curve = {1: 112.0, 4: 297.0, 8: 572.0, 16: 812.4, 24: 543.0, 32: 629.0, 48: 782.3, 64: 975.8}
            keys = sorted(curve)
            if batch_size in curve:
                agg = curve[batch_size]
            elif batch_size < keys[0]:
                agg = curve[keys[0]] * (batch_size / keys[0])
            elif batch_size > keys[-1]:
                agg = curve[keys[-1]] * 0.5  # WDDM spill zone
            else:
                lo = max(k for k in keys if k < batch_size)
                hi = min(k for k in keys if k > batch_size)
                frac = (batch_size - lo) / (hi - lo)
                agg = curve[lo] + frac * (curve[hi] - curve[lo])
            return round(agg, 1), round(agg / max(1, batch_size), 1), "Based on RTX 5090 70%-PL TriKV sweep"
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
            return round(agg, 1), round(agg / max(1, batch_size), 1), "Based on RTX 5090 70%-PL BoxedKV sweep"
        base = 175.0 if draft != "none" else 122.0
        return base, base, "Typical chat ~140–190 tok/s (MTP 35–65%); up to 255 tok/s on high-accept prose/code w/ FP8 dense"
    if family == "gemma4_moe":
        spd = 276.9 if draft != "none" else 135.0
        return spd, spd, "Single-stream Gemma4 MoE"
    if family == "inkling2":
        spd = 266.0 if draft != "none" else 130.0
        return spd, spd, "Single-stream DSpark MTP"
    if family in ("qwen35", "bonsai25"):
        spd = 132.0 if draft != "none" else 68.0
        return spd, spd, "Single-stream MTP/adaptive"
    spd = 180.0 if draft != "none" else 120.0
    return spd, spd, "Single-stream Q8_0 CUDA-graphed decode"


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
        elif max_context <= 32768:
            eff_kv = "bf16"
        elif max_context <= 65536:
            eff_kv = "int8"
        else:
            eff_kv = "int4"

    n_l, nkv, hd = _FAMILY_KV_GEOM.get(family, (16, 4, 128))
    weights_vram, weights_ram = _estimate_weights_footprint(family, fmt, size_gb, weights)

    drafter_vram = 0.0
    if mode == "single" and draft != "none":
        if family == "gemma4_moe" and assistant_path:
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
        if family in ("qwen4_moe", "qwen35", "bonsai25"):
            kv_vram += 0.06  # DeltaNet recurrent state for 1 stream
        overhead_vram = 1.4
    elif mode == "tri":
        cap = tri_budget + 256
        kv_per_stream_vram = estimate_kv_bytes(n_l, nkv, hd, cap, eff_kv) / GIB + 0.060
        kv_vram = batch_size * kv_per_stream_vram
        overhead_vram = 1.8 + 0.045 * batch_size
    else:  # boxed
        # GPU holds hot boxes (~32 boxes * 64 = 2048 tokens/stream); CPU holds full max_context boxes
        hot_slots = min(max_context, 2048)
        kv_vram = batch_size * (estimate_kv_bytes(n_l, nkv, hd, hot_slots, eff_kv) / GIB + 0.060)
        kv_ram = batch_size * (estimate_kv_bytes(n_l, nkv, hd, max_context, eff_kv) / GIB)
        overhead_vram = 2.1 + 0.05 * batch_size

    desktop_vram = 0.8
    total_vram_est = round(weights_vram + drafter_vram + kv_vram + overhead_vram + desktop_vram, 2)
    total_ram_est = round(weights_ram + kv_ram + 1.5, 2)

    vram_total = float(hw.get("vram_total_gb", 0.0) or 0.0)
    ram_total = float(hw.get("ram_total_gb", 0.0) or 0.0)
    ram_avail = float(hw.get("ram_available_gb", 0.0) or 0.0)

    vram_headroom = round(vram_ceiling - total_vram_est, 2)
    ram_headroom = round((ram_avail if ram_avail > 0 else ram_total) - total_ram_est, 2) if ram_total > 0 else 0.0

    warnings: list[str] = []
    recommended_fix: dict[str, Any] | None = None

    if family == "qwen4_moe" and mode in ("tri", "boxed") and 24 <= batch_size <= 48:
        warnings.append(
            f"Tile-alignment cliff at B={batch_size}: w8_fp8_row and MoE switch to BM=64 tiles above B=16, leaving B={batch_size} underfilled (543-782 tok/s). Use B=16 (812 tok/s, 8.3 GiB free) or B=64 (976 tok/s)."
        )
        recommended_fix = {"batch_size": 16}

    if mode != "single" and family != "qwen4_moe":
        level = "exceeds"
        summary = f"Batched {mode} mode is unsupported for {family}; use mode='single'."
        recommended_fix = {"mode": "single", "batch_size": 1}
    elif (vram_total > 0 and total_vram_est > vram_total - 0.15) or (ram_total > 0 and total_ram_est > ram_total - 2.0):
        level = "exceeds"
        if total_ram_est > ram_total - 2.0:
            summary = f"Needs ~{total_ram_est:.1f} GiB RAM (exceeds {ram_total:.1f} GiB system RAM)."
            recommended_fix = {"batch_size": max(1, batch_size // 2)}
        else:
            summary = f"Estimated {total_vram_est:.1f} GiB VRAM exceeds GPU capacity ({vram_total:.1f} GiB) and will spill over WDDM."
            if mode == "tri" and batch_size > 16:
                recommended_fix = {"batch_size": 16, "kv_mode": "int4"}
            elif eff_kv != "int4":
                recommended_fix = {"kv_mode": "int4"}
            else:
                recommended_fix = {"max_context": min(max_context, 65536), "draft": "none"}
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

    agg_tps, str_tps, est_note = _estimate_speed(family, mode, batch_size, eff_kv, draft)

    return {
        "effective_kv_mode": eff_kv,
        "memory": {
            "weights_vram_gb": round(weights_vram, 2),
            "drafter_vram_gb": round(drafter_vram, 2),
            "kv_vram_gb": round(kv_vram, 2),
            "overhead_vram_gb": round(overhead_vram + desktop_vram, 2),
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
