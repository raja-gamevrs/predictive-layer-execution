"""VRAM budget accounting and WDDM spill protection for single-GPU RTX 5090 execution.

Windows WDDM silently pages overcommitted GPU allocations to system RAM instead of raising OOM,
destroying decode timing validity. VRAMGuard checks live dedicated VRAM via torch.cuda.mem_get_info()
against a conservative ceiling and safety margin before large allocations (model load, KV resize,
CUDA graph capture).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

GIB = float(1024 ** 3)


class VRAMBudgetError(RuntimeError):
    """Raised when a requested allocation would exceed the safe dedicated VRAM budget."""


def vram_stats(device: int = 0) -> dict[str, float]:
    """Return live GPU memory stats in GiB for `device`."""
    if not torch.cuda.is_available():
        return {
            "free_gb": 0.0,
            "total_gb": 0.0,
            "used_gb": 0.0,
            "torch_alloc_gb": 0.0,
            "torch_reserved_gb": 0.0,
        }
    free_b, total_b = torch.cuda.mem_get_info(device)
    used_b = total_b - free_b
    return {
        "free_gb": free_b / GIB,
        "total_gb": total_b / GIB,
        "used_gb": used_b / GIB,
        "torch_alloc_gb": torch.cuda.memory_allocated(device) / GIB,
        "torch_reserved_gb": torch.cuda.memory_reserved(device) / GIB,
    }


def estimate_kv_bytes(
    n_kv_layers: int,
    n_kv_heads: int,
    head_dim: int,
    max_len: int,
    mode: str | None = "bf16",
    k_eq_v: bool = False,
    group_size: int = 32,
) -> int:
    """Exact KV cache byte footprint for `max_len` slots across `n_kv_layers`."""
    m = "bf16" if mode is None else mode
    if m == "bf16":
        per_vec = 2.0 * head_dim
    elif m == "int8":
        per_vec = head_dim + 2.0 * (head_dim / group_size)
    elif m == "int4":
        per_vec = (head_dim / 2.0) + 2.0 * (head_dim / group_size)
    else:
        raise ValueError(f"unsupported KV mode {mode!r}")
    factor = 1 if k_eq_v else 2
    return int(factor * n_kv_layers * n_kv_heads * max_len * per_vec)


@dataclass
class VRAMGuard:
    """Pre-flight and post-allocation dedicated VRAM guard."""

    ceiling_gb: float = 30.0
    safety_gb: float = 1.5
    device: int = 0
    _snapshots: dict[str, dict[str, float]] = field(default_factory=dict)

    def check_fit(self, needed_bytes: int, label: str = "") -> dict[str, float]:
        """Verify `needed_bytes` fits inside `min(ceiling_gb, total - safety_gb)` and `free - safety_gb`."""
        stats = vram_stats(self.device)
        if stats["total_gb"] == 0.0:
            return stats
        needed_gb = needed_bytes / GIB
        effective_ceiling = min(self.ceiling_gb, stats["total_gb"] - self.safety_gb)
        projected_used = stats["used_gb"] + needed_gb
        avail_free = stats["free_gb"] - self.safety_gb
        tag = f" ({label})" if label else ""
        if needed_gb > avail_free or projected_used > effective_ceiling:
            raise VRAMBudgetError(
                f"VRAM budget exceeded{tag}: need {needed_gb:.2f} GiB, "
                f"used={stats['used_gb']:.2f} GiB, free={stats['free_gb']:.2f} GiB "
                f"(ceiling={effective_ceiling:.2f} GiB, safety={self.safety_gb:.2f} GiB)"
            )
        return stats

    def snapshot(self, label: str) -> dict[str, float]:
        """Record live VRAM stats and reset PyTorch peak allocation tracker."""
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        st = vram_stats(self.device)
        self._snapshots[label] = st
        return st

    def assert_no_spill(
        self,
        label: str,
        breakdown_gb: dict[str, float] | None = None,
        quiet: bool = False,
    ) -> dict[str, float]:
        """Check after allocation that dedicated VRAM did not exceed ceiling/safety; print summary."""
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        after = vram_stats(self.device)
        if after["total_gb"] > 0.0:
            effective_ceiling = min(self.ceiling_gb, after["total_gb"] - self.safety_gb)
            if after["used_gb"] > effective_ceiling or after["free_gb"] < 0.25:
                raise VRAMBudgetError(
                    f"VRAM ceiling breached after {label}: used={after['used_gb']:.2f} GiB "
                    f"> {effective_ceiling:.2f} GiB (free={after['free_gb']:.2f} GiB)"
                )
        peak_alloc_gb = (
            torch.cuda.max_memory_allocated(self.device) / GIB if torch.cuda.is_available() else 0.0
        )
        headroom = min(self.ceiling_gb, after["total_gb"] - self.safety_gb) - after["used_gb"]
        report = {
            "label": label,
            "used_gb": after["used_gb"],
            "free_gb": after["free_gb"],
            "peak_torch_gb": peak_alloc_gb,
            "headroom_gb": headroom,
        }
        if not quiet:
            parts = [f"[VRAM:{label}] used={after['used_gb']:.2f} GiB", f"free={after['free_gb']:.2f} GiB", f"peak_torch={peak_alloc_gb:.2f} GiB", f"headroom={headroom:.2f} GiB"]
            if breakdown_gb:
                bd = ", ".join(f"{k}={v:.2f}" for k, v in breakdown_gb.items())
                parts.append(f"({bd} GiB)")
            print(" | ".join(parts), flush=True)
        return report
