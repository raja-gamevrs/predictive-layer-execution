"""Adaptive / confidence-gated speculative decoding runner over pre-captured CUDA-graph ladders.

Prevents speculative decoding regressions on low-acceptance stretches (e.g. Gemma 4 26B at 32k
or MoE verification overhead on Inkling 2 Mini) by switching dynamically across pre-captured
draft lengths ks = (0, ..., k_max) sharing the same static KV cache and token buffers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import torch


@dataclass
class SpecGraphHandle:
    """Uniform handle for a single k in a pre-captured CUDA-graph ladder."""

    k: int
    replay: Callable[[], None]
    n_out: torch.Tensor
    accepted: torch.Tensor
    rounds: torch.Tensor
    out: torch.Tensor
    reset: Callable[[], None] | None = None
    last_prob: torch.Tensor | None = None


@dataclass
class AdaptiveStats:
    total_tokens: int
    rounds_by_k: dict[int, int] = field(default_factory=dict)
    accepted_by_k: dict[int, int] = field(default_factory=dict)
    probes: int = 0

    @property
    def accept_rate(self) -> float:
        drafted = sum(k * r for k, r in self.rounds_by_k.items() if k > 0)
        acc = sum(self.accepted_by_k.values())
        return acc / max(1, drafted)


class AdaptiveSpecRunner:
    """Selects optimal draft length k in `ks` per round via acceptance EMA and measured round cost."""

    def __init__(
        self,
        handles: dict[int, SpecGraphHandle],
        ema_alpha: float = 0.30,
        init_accept: float = 0.85,
        probe_every: int = 16,
        p_min: float = 0.0,
    ):
        assert 0 in handles, "handles must include k=0 (plain 1-token step) as fallback"
        self.handles = dict(sorted(handles.items()))
        self.ks = list(self.handles.keys())
        self.ema_alpha = ema_alpha
        self.init_accept = init_accept
        self.probe_every = probe_every
        self.p_min = p_min
        self.cost_ms: dict[int, float] = {k: (1.0 + 0.35 * k) for k in self.ks}
        self.ema_accept: dict[int, float] = {k: (1.0 if k == 0 else init_accept) for k in self.ks}

    def calibrate(self, reset_fn: Callable[[], None], warmup: int = 2, iters: int = 10) -> dict[int, float]:
        """Measure per-replay latency (ms) for every k in the ladder on the shared buffers."""
        use_cuda = torch.cuda.is_available() and self.handles[0].n_out.is_cuda
        for k, h in self.handles.items():
            for _ in range(warmup):
                reset_fn()
                h.replay()
            if use_cuda:
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                reset_fn()
                torch.cuda.synchronize()
                a.record()
                for _ in range(iters):
                    h.replay()
                b.record()
                torch.cuda.synchronize()
                self.cost_ms[k] = max(1e-4, a.elapsed_time(b) / iters)
            else:
                reset_fn()
                t0 = time.perf_counter()
                for _ in range(iters):
                    h.replay()
                self.cost_ms[k] = max(1e-4, (time.perf_counter() - t0) * 1000.0 / iters)
        reset_fn()
        return dict(self.cost_ms)

    def reset_ema(self):
        for k in self.ks:
            self.ema_accept[k] = 1.0 if k == 0 else self.init_accept

    def choose_k(self, plain_streak: int, last_conf: float | None = None) -> tuple[int, bool]:
        """Pick k maximizing expected tokens/ms, or periodically probe k > 0 when stuck at k = 0."""
        if last_conf is not None and self.p_min > 0.0 and last_conf < self.p_min:
            return 0, False
        best_k = 0
        best_tps = 1.0 / self.cost_ms[0]
        for k in self.ks:
            if k == 0:
                continue
            exp_tok = 1.0 + self.ema_accept[k] * k
            tps = exp_tok / self.cost_ms[k]
            if tps > best_tps:
                best_tps = tps
                best_k = k
        if best_k == 0 and self.probe_every > 0 and plain_streak >= self.probe_every:
            probe_k = next((k for k in self.ks if k > 0), 0)
            if probe_k > 0:
                return probe_k, True
        return best_k, False

    def run(
        self,
        target_n_out: int,
        reset_ema: bool = True,
        on_tokens=None,
        stop_event=None,
        eos_set: set[int] | None = None,
    ) -> AdaptiveStats:
        """Execute rounds until `n_out >= target_n_out`. Assumes buffers were just reset."""
        if reset_ema:
            self.reset_ema()
        rounds_by_k = {k: 0 for k in self.ks}
        accepted_by_k = {k: 0 for k in self.ks if k > 0}
        plain_streak = 0
        probes = 0
        last_conf: float | None = None
        h0 = self.handles[0]
        prev_acc = int(h0.accepted)
        cur_n = int(h0.n_out)

        if on_tokens is not None and cur_n > 0:
            init_toks = h0.out[:min(cur_n, target_n_out)].tolist()
            if eos_set:
                cut = next((i for i, t in enumerate(init_toks) if t in eos_set), None)
                if cut is not None:
                    on_tokens(init_toks[:cut + 1])
                    return AdaptiveStats(
                        total_tokens=cut + 1,
                        rounds_by_k=rounds_by_k,
                        accepted_by_k=accepted_by_k,
                        probes=probes,
                    )
            if init_toks:
                on_tokens(init_toks)

        while cur_n < target_n_out:
            if stop_event is not None and stop_event.is_set():
                break
            k, is_probe = self.choose_k(plain_streak, last_conf)
            if is_probe:
                probes += 1
                plain_streak = 0
            h = self.handles[k]
            h.replay()
            new_n = int(h.n_out)
            new_acc = int(h.accepted)
            rounds_by_k[k] += 1
            if new_n > cur_n:
                step_toks = h.out[cur_n:min(new_n, target_n_out)].tolist()
                if eos_set:
                    cut = next((i for i, t in enumerate(step_toks) if t in eos_set), None)
                    if cut is not None:
                        if on_tokens is not None:
                            on_tokens(step_toks[:cut + 1])
                        cur_n = cur_n + cut + 1
                        if k > 0:
                            accepted_by_k[k] += max(0, new_acc - prev_acc)
                        break
                if on_tokens is not None and step_toks:
                    on_tokens(step_toks)
            if k == 0:
                plain_streak += 1
                last_conf = None
            else:
                plain_streak = 0
                delta_acc = max(0, new_acc - prev_acc)
                accepted_by_k[k] += delta_acc
                obs = min(1.0, delta_acc / k)
                self.ema_accept[k] = (1.0 - self.ema_alpha) * self.ema_accept[k] + self.ema_alpha * obs
                # Propagate low acceptance downward/upward and let high-acceptance probes recover higher k
                for other_k in self.ks:
                    if other_k > k:
                        if obs < self.ema_accept[other_k]:
                            self.ema_accept[other_k] = min(self.ema_accept[other_k], self.ema_accept[k])
                        elif obs >= 0.75:
                            self.ema_accept[other_k] += self.ema_alpha * (obs - self.ema_accept[other_k])
                if h.last_prob is not None:
                    last_conf = float(h.last_prob)
            prev_acc = new_acc
            cur_n = new_n
        return AdaptiveStats(
            total_tokens=cur_n,
            rounds_by_k=rounds_by_k,
            accepted_by_k=accepted_by_k,
            probes=probes,
        )
