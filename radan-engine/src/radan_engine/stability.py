"""Long-session stability, sampling, context hygiene, and loop/gibberish recovery for Radan Engine."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable

import torch

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_LEADING_THINK_CLOSE_RE = re.compile(r"^[\s\S]*?</think>", re.IGNORECASE)
_ERROR_FOOTER_RE = re.compile(r"\n\n> _Error:[\s\S]*?_$")


@dataclass
class SamplingConfig:
    """Sampling & anti-repetition controls (exact greedy fast path when all defaults)."""

    temperature: float = 0.0
    top_p: float = 1.0
    min_p: float = 0.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    seed: int | None = None

    @property
    def is_greedy_unpenalized(self) -> bool:
        return (
            self.temperature <= 0.0
            and self.repetition_penalty == 1.0
            and self.presence_penalty == 0.0
            and self.frequency_penalty == 0.0
        )

    def make_generator(self, device: torch.device) -> torch.Generator | None:
        if self.seed is None:
            return None
        gen = torch.Generator(device=device)
        gen.manual_seed(int(self.seed))
        return gen

    def sample_token(
        self,
        logits: torch.Tensor,
        seen_counts: dict[int, int] | None = None,
        generator: torch.Generator | None = None,
    ) -> int:
        flat = logits.view(-1)
        if self.is_greedy_unpenalized:
            return int(flat.argmax().item())

        lg = flat.float().clone()
        vocab = int(lg.shape[0])

        if seen_counts and (
            self.repetition_penalty != 1.0
            or self.presence_penalty != 0.0
            or self.frequency_penalty != 0.0
        ):
            valid_items = [(int(tid), int(cnt)) for tid, cnt in seen_counts.items() if 0 <= tid < vocab and cnt > 0]
            if valid_items:
                idx = torch.tensor([t for t, _ in valid_items], dtype=torch.long, device=lg.device)
                if self.repetition_penalty != 1.0:
                    rp = float(self.repetition_penalty)
                    vals = lg.index_select(0, idx)
                    vals = torch.where(vals > 0.0, vals / rp, vals * rp)
                    lg.index_copy_(0, idx, vals)
                if self.presence_penalty != 0.0:
                    pp = float(self.presence_penalty)
                    lg.index_add_(0, idx, torch.full((idx.shape[0],), -pp, dtype=torch.float32, device=lg.device))
                if self.frequency_penalty != 0.0:
                    fp = float(self.frequency_penalty)
                    cnt_t = torch.tensor([c for _, c in valid_items], dtype=torch.float32, device=lg.device)
                    lg.index_add_(0, idx, cnt_t * (-fp))

        if self.temperature <= 0.0:
            return int(lg.argmax().item())

        lg.div_(max(float(self.temperature), 1e-5))
        neg_inf = float("-inf")

        if self.top_k and 0 < int(self.top_k) < vocab:
            k_val = int(self.top_k)
            kth = torch.topk(lg, k_val).values[-1]
            lg = torch.where(lg < kth, neg_inf, lg)

        if self.min_p and float(self.min_p) > 0.0:
            mp = min(float(self.min_p), 1.0)
            max_logit = lg.max()
            thresh = max_logit + math.log(mp)
            lg = torch.where(lg < thresh, neg_inf, lg)

        if self.top_p and 0.0 < float(self.top_p) < 1.0:
            tp = float(self.top_p)
            sorted_logits, sorted_idx = torch.sort(lg, descending=True)
            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove = (cum_probs - sorted_probs) > tp
            remove[0] = False
            sorted_logits = torch.where(remove, neg_inf, sorted_logits)
            lg = torch.full_like(lg, neg_inf)
            lg.scatter_(0, sorted_idx, sorted_logits)

        probs = torch.softmax(lg, dim=-1)
        if not bool(torch.isfinite(probs).all().item()) or float(probs.sum().item()) <= 0.0:
            return int(flat.argmax().item())
        return int(torch.multinomial(probs, 1, generator=generator).item())


def init_seen_counts(prompt_ids: list[int] | torch.Tensor, window: int = 512) -> dict[int, int]:
    """Count token frequencies in the prompt tail for repetition/presence/frequency penalties."""
    if isinstance(prompt_ids, torch.Tensor):
        ids = prompt_ids.detach().view(-1)[-window:].tolist()
    else:
        ids = [int(t) for t in prompt_ids[-window:]]
    return dict(Counter(ids))


def strip_thinking_text(text: str) -> str:
    """Strip `<think>...</think>` blocks, implicit leading `... </think>`, and UI error footers."""
    if not text:
        return ""
    s = _ERROR_FOOTER_RE.sub("", text)
    s = _THINK_BLOCK_RE.sub("", s)
    if "</think>" in s.lower():
        s = _LEADING_THINK_CLOSE_RE.sub("", s)
    low = s.lower()
    open_idx = low.find("<think>")
    if open_idx != -1:
        before = s[:open_idx].strip()
        s = before
    return s.strip()


def sanitize_messages_for_prompt(
    messages: list[dict],
    strip_prior_thinking: bool = True,
) -> list[dict]:
    """Normalize OpenAI-style messages and strip prior assistant thinking/error text."""
    out: list[dict] = []
    for m in messages:
        role = str(m.get("role", "user"))
        content = m.get("content", "")
        if isinstance(content, list):
            content = "".join(
                c.get("text", "") for c in content if isinstance(c, dict) and c.get("type", "text") == "text"
            )
        text = str(content)
        if strip_prior_thinking and role == "assistant":
            text = strip_thinking_text(text)
        out.append({"role": role, "content": text})
    return out


def fit_messages_to_context(
    messages: list[dict],
    encode_fn: Callable[[list[dict]], torch.Tensor],
    max_context: int,
    min_gen_reserve: int = 256,
) -> tuple[torch.Tensor, int]:
    """Drop oldest middle turns (then head+tail clamp if needed) so prompt fits `max_context`."""
    ctx = max(1, int(max_context))
    reserve = min(max(0, int(min_gen_reserve)), max(1, ctx // 4)) if ctx > 1 else 0
    budget = max(1, ctx - reserve)

    ids = encode_fn(messages)
    if int(ids.shape[0]) <= budget:
        return ids, 0

    dropped = 0
    lead_sys: list[dict] = []
    rest_start = 0
    while rest_start < len(messages) and str(messages[rest_start].get("role", "")) == "system":
        lead_sys.append(messages[rest_start])
        rest_start += 1
    non_sys = list(messages[rest_start:])

    if len(non_sys) > 1:
        middle = non_sys[:-1]
        final_msg = [non_sys[-1]]
        while middle and int(ids.shape[0]) > budget:
            if len(middle) >= 2 and str(middle[0].get("role", "")) == "user" and str(middle[1].get("role", "")) == "assistant":
                middle = middle[2:]
                dropped += 2
            else:
                middle = middle[1:]
                dropped += 1
            ids = encode_fn(lead_sys + middle + final_msg)

    if int(ids.shape[0]) > budget:
        head = budget // 4
        tail = budget - head
        if head > 0:
            ids = torch.cat([ids[:head], ids[-tail:]], dim=0)
        else:
            ids = ids[-budget:]
        dropped = max(1, dropped)

    return ids, dropped


def detect_think_sequences(tokenizer: Any) -> tuple[list[int], list[int], list[int]]:
    """Return `(open_ids, close_ids, close_inject_ids)` for `<think>`, `</think>`, and `\\n</think>\\n`."""
    if tokenizer is None:
        return [], [], []

    def _enc(s: str) -> list[int]:
        try:
            if callable(tokenizer):
                res = tokenizer(s, add_special_tokens=False)
                ids = res["input_ids"] if isinstance(res, dict) else res
            else:
                ids = tokenizer.encode(s, add_special_tokens=False)
            return [int(t) for t in ids] if ids else []
        except Exception:
            return []

    return _enc("<think>"), _enc("</think>"), _enc("\n</think>\n")


@dataclass
class WatchdogEvent:
    """Action returned by `GenerationWatchdog.feed()`."""

    action: str  # "ok" | "close_think" | "abort"
    reason: str = ""
    trim_tokens: int = 0


def _ends_with(buf: list[int], seq: list[int]) -> bool:
    n = len(seq)
    return n > 0 and len(buf) >= n and buf[-n:] == seq


class GenerationWatchdog:
    """Zero-overhead CPU watchdog for repetition loops, UTF-8 gibberish, and runaway thinking."""

    def __init__(
        self,
        enabled: bool = True,
        max_thinking_tokens: int = 0,
        in_thinking: bool = False,
        think_open_seq: list[int] | None = None,
        think_close_seq: list[int] | None = None,
        min_ngram: int = 4,
        max_ngram: int = 64,
        max_ngram_repeats: int = 4,
        short_repeat_threshold: int = 16,
        diversity_window: int = 128,
        min_unique_tokens: int = 6,
        max_replacement_chars: int = 16,
    ):
        self.enabled = bool(enabled)
        self.max_thinking_tokens = max(0, int(max_thinking_tokens))
        self.in_thinking = bool(in_thinking)
        self.thinking_closed = False
        self.thinking_tokens = 0
        self.think_open_seq = list(think_open_seq or [])
        self.think_close_seq = list(think_close_seq or [])
        self.min_ngram = max(1, int(min_ngram))
        self.max_ngram = max(self.min_ngram, int(max_ngram))
        self.max_ngram_repeats = max(2, int(max_ngram_repeats))
        self.short_repeat_threshold = max(4, int(short_repeat_threshold))
        self.diversity_window = max(32, int(diversity_window))
        self.min_unique_tokens = max(1, int(min_unique_tokens))
        self.max_replacement_chars = max(4, int(max_replacement_chars))
        self.tokens: list[int] = []

    def _loop_event(self, trim_tokens: int) -> WatchdogEvent:
        if self.in_thinking and not self.thinking_closed:
            return WatchdogEvent("close_think", "closed_thinking_loop", trim_tokens=trim_tokens)
        return WatchdogEvent("abort", "loop_aborted", trim_tokens=trim_tokens)

    def feed(self, new_tokens: list[int], recent_text: str = "") -> WatchdogEvent:
        for raw_t in new_tokens:
            t = int(raw_t)
            self.tokens.append(t)
            if self.in_thinking:
                self.thinking_tokens += 1
            if _ends_with(self.tokens, self.think_open_seq) and not self.thinking_closed:
                self.in_thinking = True
            elif _ends_with(self.tokens, self.think_close_seq):
                self.in_thinking = False
                self.thinking_closed = True

            # 1. Thinking token budget
            if (
                self.max_thinking_tokens > 0
                and self.in_thinking
                and not self.thinking_closed
                and self.thinking_tokens >= self.max_thinking_tokens
            ):
                return WatchdogEvent("close_think", "thinking_budget_closed", trim_tokens=0)

        if not self.enabled:
            return WatchdogEvent("ok")

        # 2. UTF-8 gibberish burst
        if recent_text and recent_text[-64:].count("\ufffd") >= self.max_replacement_chars:
            return WatchdogEvent("abort", "gibberish_aborted", trim_tokens=0)

        toks = self.tokens
        n = len(toks)

        # 3. Short degenerate repeats (L=1 -> 24, L=2..3 -> short_repeat_threshold)
        for span in (1, 2, 3):
            reps = 24 if span == 1 else self.short_repeat_threshold
            need = span * reps
            if n >= need:
                unit = toks[n - span : n]
                matched = True
                for r in range(2, reps + 1):
                    if toks[n - r * span : n - (r - 1) * span] != unit:
                        matched = False
                        break
                if matched:
                    return self._loop_event(trim_tokens=span * (reps - 1))

        # 4. N-gram repetition loop (L in [min_ngram, max_ngram], >= 2 distinct tokens)
        max_l = min(self.max_ngram, n // self.max_ngram_repeats)
        reps = self.max_ngram_repeats
        for span in range(self.min_ngram, max_l + 1):
            unit = toks[n - span : n]
            if len(set(unit)) < 2:
                continue
            matched = True
            for r in range(2, reps + 1):
                if toks[n - r * span : n - (r - 1) * span] != unit:
                    matched = False
                    break
            if matched:
                return self._loop_event(trim_tokens=span * (reps - 1))

        # 5. Rolling diversity collapse
        if n >= self.diversity_window:
            if len(set(toks[-self.diversity_window :])) <= self.min_unique_tokens:
                return self._loop_event(trim_tokens=self.diversity_window // 2)

        return WatchdogEvent("ok")
