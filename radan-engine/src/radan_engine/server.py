"""Network OpenAI-compatible HTTP/SSE serving engine & slot scheduler for radan_engine."""

from __future__ import annotations

import collections
import contextlib
import gc
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
import os
from pathlib import Path
import queue
import socket
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from radan_engine.config import RadanConfigStore
from radan_engine.engine import Engine, _choose_kv_mode, _detect_family, _resolve_tokenizer
from radan_engine.models import ModelEntry, resolve_model_path, scan_models
from radan_engine.planner import detect_hardware, plan_model_run, recommend_config
from radan_engine.stability import (
    GenerationWatchdog,
    SamplingConfig,
    WatchdogEvent,
    detect_think_sequences,
    fit_messages_to_context,
    sanitize_messages_for_prompt,
)
from radan_engine.vram import LoadCancelledError, VRAMBudgetError, VRAMGuard, release_gpu_objects, vram_stats


class _CombinedEvent:
    """Stop event that reports set if either user cancel or watchdog stop fires."""

    def __init__(self, primary: threading.Event, local: threading.Event):
        self._p = primary
        self._l = local

    def is_set(self) -> bool:
        return self._p.is_set() or self._l.is_set()

    def set(self) -> None:
        self._l.set()


def _parse_sampling_fields(body: dict) -> dict[str, Any]:
    def _f(name: str, default: float) -> float:
        raw = body.get(name)
        if raw is None or raw == "":
            return default
        try:
            v = float(raw)
            return v if math.isfinite(v) else default
        except (TypeError, ValueError):
            return default

    def _i(name: str, default: int) -> int:
        raw = body.get(name)
        if raw is None or raw == "":
            return default
        try:
            return int(float(raw))
        except (TypeError, ValueError):
            return default

    raw_seed = body.get("seed")
    seed_val: int | None = None
    if raw_seed is not None and raw_seed != "":
        try:
            seed_val = int(raw_seed)
        except (TypeError, ValueError):
            seed_val = None

    return {
        "temperature": max(0.0, _f("temperature", 0.0)),
        "top_p": min(1.0, max(0.0, _f("top_p", 1.0))),
        "min_p": min(1.0, max(0.0, _f("min_p", 0.0))),
        "top_k": max(0, _i("top_k", 0)),
        "repetition_penalty": max(0.5, _f("repetition_penalty", 1.0)),
        "presence_penalty": _f("presence_penalty", 0.0),
        "frequency_penalty": _f("frequency_penalty", 0.0),
        "seed": seed_val,
        "max_thinking_tokens": max(0, _i("max_thinking_tokens", 0)),
        "loop_guard": bool(body.get("loop_guard", True)),
    }

_LOAD_STAGE_ORDER: tuple[tuple[str, str], ...] = (
    ("unload", "Reclaim VRAM"),
    ("preflight", "Pre-flight"),
    ("weights", "Load Weights"),
    ("kv_cache", "KV Cache"),
    ("drafter", "MTP / Drafter"),
    ("warmup", "CUDA Graphs"),
    ("verify", "Ready Check"),
)
_LOAD_STAGE_LABELS = dict(_LOAD_STAGE_ORDER)
_LOAD_STAGE_INDEX = {key: idx for idx, (key, _) in enumerate(_LOAD_STAGE_ORDER)}


def detect_lan_ips() -> list[str]:
    """Return non-loopback IPv4 addresses bound on this host, primary route first."""
    found: list[str] = []

    def _add(ip: str):
        if ip and not ip.startswith("127.") and not ip.startswith("169.254.") and ip != "0.0.0.0":
            if ip not in found:
                found.append(ip)

    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(0.25)
        try:
            sock.connect(("10.255.255.255", 1))
            _add(sock.getsockname()[0])
        finally:
            sock.close()
    except OSError:
        pass

    try:
        _, _, ips = socket.gethostbyname_ex(socket.gethostname())
        for ip in ips:
            _add(ip)
    except OSError:
        pass

    return found


class IncrementalTextDecoder:
    """Decode streamed token IDs safely across UTF-8 byte boundaries and stop sequences."""

    def __init__(self, tokenizer: Any, stop_strings: list[str] | None = None):
        self.tokenizer = tokenizer
        self.stop_strings = [s for s in (stop_strings or []) if s]
        self._max_stop_len = max((len(s) for s in self.stop_strings), default=0)
        self.tokens: list[int] = []
        self._emitted_len: int = 0
        self._anchor_tok: int = 0
        self._anchor_text: str = ""
        self.stopped: bool = False
        self._stop_matched: bool = False

    def _full_clean_text(self) -> str:
        if not self.tokens:
            return ""
        if self.tokenizer is None:
            return "".join(f"<{t}>" for t in self.tokens)
        if self._anchor_tok > 0 and len(self.tokens) > 96:
            ov = max(0, self._anchor_tok - 12)
            ov_prefix = self.tokenizer.decode(self.tokens[ov : self._anchor_tok], skip_special_tokens=True)
            tail = self.tokenizer.decode(self.tokens[ov:], skip_special_tokens=True)
            if tail.startswith(ov_prefix):
                if len(self.tokens) - self._anchor_tok >= 64 and not tail.endswith("\ufffd"):
                    new_anchor = len(self.tokens) - 24
                    seg = self.tokenizer.decode(self.tokens[ov:new_anchor], skip_special_tokens=True)
                    if seg.startswith(ov_prefix) and not seg.endswith("\ufffd") and tail.startswith(seg):
                        self._anchor_tok = new_anchor
                        self._anchor_text = self._anchor_text + seg[len(ov_prefix) :]
                        return self._anchor_text + tail[len(seg) :]
                return self._anchor_text + tail[len(ov_prefix) :]
        text = self.tokenizer.decode(self.tokens, skip_special_tokens=True)
        if len(self.tokens) > 96 and len(self.tokens) - self._anchor_tok >= 48 and not text.endswith("\ufffd"):
            anchor = len(self.tokens) - 24
            prefix = self.tokenizer.decode(self.tokens[:anchor], skip_special_tokens=True)
            if text.startswith(prefix) and not prefix.endswith("\ufffd"):
                self._anchor_tok = anchor
                self._anchor_text = prefix
        return text

    def feed(self, new_tokens: list[int]) -> tuple[str, bool]:
        if self.stopped or not new_tokens:
            return "", self._stop_matched
        self.tokens.extend(int(t) for t in new_tokens)
        full = self._full_clean_text()

        # Trim incomplete trailing replacement characters until valid UTF-8 arrives.
        safe_len = len(full)
        while safe_len > self._emitted_len and full[safe_len - 1] == "\ufffd":
            safe_len -= 1
        candidate = full[:safe_len]

        if self.stop_strings:
            earliest: int | None = None
            for s in self.stop_strings:
                idx = candidate.find(s)
                if idx != -1 and (earliest is None or idx < earliest):
                    earliest = idx
            if earliest is not None:
                self.stopped = True
                self._stop_matched = True
                delta = candidate[self._emitted_len : earliest] if earliest > self._emitted_len else ""
                self._emitted_len = earliest
                return delta, True

            hold_back = max(0, self._max_stop_len - 1)
            safe_end = max(self._emitted_len, len(candidate) - hold_back)
        else:
            safe_end = max(self._emitted_len, len(candidate))

        delta = candidate[self._emitted_len : safe_end]
        self._emitted_len = safe_end
        return delta, False

    def finalize(self) -> str:
        if self._stop_matched:
            return ""
        full = self._full_clean_text()
        if self.stop_strings:
            earliest: int | None = None
            for s in self.stop_strings:
                idx = full.find(s)
                if idx != -1 and (earliest is None or idx < earliest):
                    earliest = idx
            if earliest is not None:
                self._stop_matched = True
                delta = full[self._emitted_len : earliest] if earliest > self._emitted_len else ""
                self._emitted_len = earliest
                return delta
        delta = full[self._emitted_len :] if len(full) > self._emitted_len else ""
        self._emitted_len = len(full)
        return delta


def _parse_max_tokens(raw_val: object, default: int = 4096) -> int:
    """Parse API max_tokens cleanly: None -> default (4096), 'unlimited' or <=0 -> 0 (up to context ceiling)."""
    if raw_val is None or raw_val == "":
        return default
    if isinstance(raw_val, str):
        s = raw_val.strip().lower()
        if s in ("unlimited", "inf", "none", "auto"):
            return 0
        val = int(float(s))
    else:
        val = int(raw_val)  # type: ignore[arg-type]
    return 0 if val <= 0 else val


@dataclass
class InferenceRequest:
    request_id: str
    prompt: str | list[dict] | list[int]
    max_tokens: int = 4096
    stream: bool = False
    stop_strings: list[str] = field(default_factory=list)
    temperature: float = 0.0
    top_p: float = 1.0
    min_p: float = 0.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    seed: int | None = None
    max_thinking_tokens: int = 0
    loop_guard: bool = True
    endpoint: str = "/v1/chat/completions"
    reasoning_effort: str | None = None
    created_ts: float = field(default_factory=time.perf_counter)
    wall_ts: float = field(default_factory=time.time)
    token_queue: queue.Queue = field(default_factory=queue.Queue)
    stop_event: threading.Event = field(default_factory=threading.Event)
    done_event: threading.Event = field(default_factory=threading.Event)
    error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_s: float = 0.0
    decode_s: float = 0.0
    tokens_per_s: float = 0.0
    accept_rate: float | None = None
    prefix_hit_tokens: int = 0
    lookup_drafted: int = 0
    lookup_accepted: int = 0
    recovery_action: str | None = None
    context_trimmed_turns: int = 0
    finish_reason: str = "stop"
    slot_id: int | None = None
    status_label: str = "queued"


def _default_calib_path() -> Path | None:
    candidates = [
        Path("results/processed/decode_levers/qwen4_35b_a3b/qwen4_triattention_calib.pt"),
        Path(__file__).resolve().parents[3] / "results/processed/decode_levers/qwen4_35b_a3b/qwen4_triattention_calib.pt",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def _reset_idle_slot(batched_eng: Any, b: int):
    kv_pool = getattr(batched_eng, "kv_pool", None)
    if kv_pool is None:
        return
    ctx = torch.inference_mode() if torch is not None else contextlib.nullcontext()
    with ctx:
        if hasattr(kv_pool, "cur_len_gpu"):
            kv_pool.cur_len_gpu[b] = 0
        if hasattr(kv_pool, "cur_len_host"):
            kv_pool.cur_len_host[b] = 0
        if hasattr(kv_pool, "cur_box"):
            kv_pool.cur_box[:, b] = 0
        if hasattr(kv_pool, "cur_slot_in_box"):
            kv_pool.cur_slot_in_box[:, b] = 0


def _release_loaded_objects(*objs: Any):
    """Break all tensor/graph references on loaded engines/decoders and reclaim GPU VRAM."""
    release_gpu_objects(*objs)


def _collect_eos_ids(tokenizer: Any, model: Any = None) -> set[int]:
    eos: set[int] = set()
    for src in (tokenizer, getattr(model, "generation_config", None) if model is not None else None):
        if src is None:
            continue
        eid = getattr(src, "eos_token_id", None)
        if eid is not None:
            eos |= set(eid) if isinstance(eid, (list, tuple)) else {int(eid)}
    return eos


def _finite(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _encode_messages_with_tokenizer(
    tokenizer: Any,
    messages: list[dict],
    reasoning_effort: str | None = None,
) -> torch.Tensor:
    if tokenizer is None:
        raise ValueError("No tokenizer available for chat messages")
    norm_msgs = sanitize_messages_for_prompt(messages, strip_prior_thinking=True)
    tmpl = getattr(tokenizer, "chat_template", None)
    if tmpl:
        if reasoning_effort is not None:
            try:
                text = tokenizer.apply_chat_template(
                    norm_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=(reasoning_effort != "off"),
                    reasoning_effort=reasoning_effort,
                )
            except TypeError:
                text = tokenizer.apply_chat_template(norm_msgs, tokenize=False, add_generation_prompt=True)
            text = text.replace("Reasoning effort is set to high.", f"Reasoning effort is set to {reasoning_effort}.")
            if reasoning_effort == "off" and text.rstrip().endswith("<think>"):
                text = text.rstrip() + "\n</think>\n"
        else:
            text = tokenizer.apply_chat_template(norm_msgs, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    else:
        parts = [f"{str(m.get('role', 'user')).capitalize()}:\n{m['content']}" for m in norm_msgs]
        parts.append("Assistant:\n")
        ids = tokenizer("\n\n".join(parts))["input_ids"]
    return torch.tensor(ids, dtype=torch.long)


class ServingRuntime:
    """Thread-safe model lifecycle manager, scheduler, and live telemetry store."""

    def __init__(
        self,
        models_dir: str | Path | None = None,
        api_key: str | None = None,
        backend_factory: Callable[..., dict] | None = None,
        config_store: RadanConfigStore | None = None,
    ):
        if models_dir is None:
            models_dir = r"G:\models" if Path(r"G:\models").exists() else "."
        self.models_dir = str(models_dir)
        self.api_key = api_key
        self._backend_factory = backend_factory
        self.config_store = config_store or RadanConfigStore()

        self._lock = threading.RLock()
        self.state: str = "idle"  # idle | loading | ready | error
        self.error_msg: str | None = None
        self.failed_model_id: str | None = None
        self.mode: str = "single"
        self.model_id: str | None = None
        self.model_path: str | None = None
        self.family: str | None = None
        self.kv_mode: str = "auto"
        self.max_context: int = 32768
        self.batch_size: int = 1
        self.tri_budget: int = 4096
        self.vram_ceiling_gb: float = 30.0
        self.draft: str = "auto"
        self.weights: str = "auto"
        self.k: int | None = None
        self.draft_window: int | None = None
        self.cuda_graphs: bool = True
        self.warmup: bool = True
        self.prefix_cache: bool = True
        self.prompt_lookup: bool = True
        self.adaptive_k: bool = True
        self.load_elapsed_s: float = 0.0

        self._load_target_model: str | None = None
        self._load_started_ts: float = 0.0
        self._load_stage: str = "idle"
        self._load_percent: int = 0
        self._load_detail: str = ""
        self._load_cancel_event = threading.Event()

        self._engine: Engine | None = None
        self._batched_eng: Any = None
        self._batched_dec: Any = None
        self._tokenizer: Any = None
        self._eos_ids: set[int] = set()

        self._pending: queue.Queue[InferenceRequest] = queue.Queue()
        self._requests: dict[str, InferenceRequest] = {}
        self._worker_stop = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._load_thread: threading.Thread | None = None
        self._load_gen: int = 0

        self._slot_states: list[str] = ["idle"]
        self._slot_req_ids: list[str | None] = [None]
        self._slot_pos_view: list[int] = [0]
        self._slot_gen_view: list[int] = [0]

        self.total_requests: int = 0
        self.total_tokens: int = 0
        self.live_agg_tps: float = 0.0
        self.live_stream_tps: float = 0.0
        self.peak_agg_tps: float = 0.0
        self.peak_stream_tps: float = 0.0
        self._telemetry_history: collections.deque = collections.deque(maxlen=60)
        self._request_log: collections.deque = collections.deque(maxlen=60)
        self.last_benchmark: dict | None = None
        self._models_cache: list[ModelEntry] | None = None
        self.server_urls: list[str] = []

    def list_models(self, refresh: bool = False) -> list[dict]:
        with self._lock:
            if self._models_cache is None or refresh:
                self._models_cache = scan_models(self.models_dir)
            return [m.to_dict() for m in self._models_cache]

    def _stop_worker_locked(self) -> threading.Thread | None:
        self._worker_stop.set()
        for req in list(self._requests.values()):
            if not req.done_event.is_set():
                req.stop_event.set()
        while not self._pending.empty():
            try:
                r = self._pending.get_nowait()
                r.error = "Model unloaded"
                r.token_queue.put(("error", r.error))
                r.done_event.set()
            except queue.Empty:
                break
        wt = self._worker_thread
        self._worker_thread = None
        return wt

    def _set_load_progress(self, stage: str, percent: int, detail: str, expected_gen: int | None = None):
        with self._lock:
            if expected_gen is not None and expected_gen != self._load_gen:
                return
            self._load_stage = stage
            self._load_percent = max(0, min(100, int(percent)))
            self._load_detail = str(detail)

    def _build_load_progress_locked(self) -> dict:
        stage = self._load_stage
        is_loading = self.state == "loading"
        is_error = self.state == "error"
        is_ready = self.state == "ready"
        active_idx = _LOAD_STAGE_INDEX.get(stage, -1)
        stages = []
        for idx, (key, label) in enumerate(_LOAD_STAGE_ORDER):
            if is_ready or stage == "ready":
                st = "done"
            elif is_error or stage == "error":
                if idx < active_idx:
                    st = "done"
                elif idx == max(0, active_idx):
                    st = "error"
                else:
                    st = "pending"
            elif not is_loading or stage == "idle":
                st = "pending"
            else:
                if idx < active_idx:
                    st = "done"
                elif idx == active_idx:
                    st = "active"
                else:
                    st = "pending"
            stages.append({"key": key, "label": label, "status": st})

        elapsed = (
            round(max(0.0, time.perf_counter() - self._load_started_ts), 1)
            if is_loading and self._load_started_ts > 0.0
            else round(self.load_elapsed_s, 1)
        )
        return {
            "active": is_loading,
            "target_model": self._load_target_model if is_loading else (self.model_id if is_ready else None),
            "failed_model": self.failed_model_id if is_error else None,
            "stage": stage,
            "stage_label": _LOAD_STAGE_LABELS.get(stage, stage.title() if stage else "Idle"),
            "percent": 100 if is_ready else self._load_percent,
            "detail": self._load_detail,
            "elapsed_s": elapsed,
            "stages": stages,
        }

    def unload_model(self):
        with self._lock:
            self._load_cancel_event.set()
            self._load_gen += 1
            wt = self._stop_worker_locked()
            lt = self._load_thread
            old_eng = self._engine
            old_beng = self._batched_eng
            old_bdec = self._batched_dec
            self._engine = None
            self._batched_eng = None
            self._batched_dec = None
            self._tokenizer = None
            self._eos_ids = set()
            self.model_id = None
            self.model_path = None
            self.family = None
            self.failed_model_id = None
            self.batch_size = 1
            self.state = "idle"
            self.error_msg = None
            self._load_target_model = None
            self._load_started_ts = 0.0
            self._load_stage = "idle"
            self._load_percent = 0
            self._load_detail = ""
            self.live_agg_tps = 0.0
            self.live_stream_tps = 0.0
            self._slot_states = ["idle"]
            self._slot_req_ids = [None]
            self._slot_pos_view = [0]
            self._slot_gen_view = [0]
        if wt is not None and wt.is_alive() and wt is not threading.current_thread():
            wt.join(timeout=5.0)
        if lt is not None and lt.is_alive() and lt is not threading.current_thread():
            lt.join(timeout=6.0)
        release_gpu_objects(old_eng, old_beng, old_bdec)
        old_eng = None
        old_beng = None
        old_bdec = None
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def load_model(
        self,
        model_spec: str,
        mode: str = "single",
        batch_size: int = 16,
        tri_budget: int = 4096,
        kv_mode: str = "auto",
        max_context: int = 32768,
        draft: str = "auto",
        weights: str = "auto",
        k: int | None = None,
        draft_window: int | None = None,
        cuda_graphs: bool = True,
        warmup: bool = True,
        prefix_cache: bool = True,
        prompt_lookup: bool = True,
        adaptive_k: bool = True,
        vram_ceiling_gb: float = 30.0,
        calib_path: str | None = None,
        assistant_path: str | None = None,
        tokenizer_path: str | None = None,
        _expected_gen: int | None = None,
    ) -> dict:
        if mode not in ("single", "tri", "boxed"):
            raise ValueError(f"Unknown serving mode {mode!r}; expected 'single', 'tri', or 'boxed'")

        t0 = time.perf_counter()
        with self._lock:
            if _expected_gen is None:
                self._load_gen += 1
                my_gen = self._load_gen
                self._load_cancel_event.clear()
            else:
                my_gen = _expected_gen
            wt = self._stop_worker_locked()
            old_eng = self._engine
            old_beng = self._batched_eng
            old_bdec = self._batched_dec
            self._engine = None
            self._batched_eng = None
            self._batched_dec = None
            self._tokenizer = None
            self.model_path = None
            self.family = None
            self.state = "loading"
            self.error_msg = None
            self.failed_model_id = None
            self.mode = mode
            self.model_id = None
            self._load_target_model = model_spec
            self._load_started_ts = t0
            self._load_stage = "unload"
            self._load_percent = 5
            self._load_detail = "Releasing previous runtime & reclaiming GPU VRAM..."
            self.draft = draft
            self.weights = weights
            self.k = k
            self.draft_window = draft_window
            self.cuda_graphs = bool(cuda_graphs)
            self.warmup = bool(warmup)
            self.prefix_cache = bool(prefix_cache)
            self.prompt_lookup = bool(prompt_lookup)
            self.adaptive_k = bool(adaptive_k)

        if wt is not None and wt.is_alive() and wt is not threading.current_thread():
            wt.join(timeout=5.0)
        release_gpu_objects(old_eng, old_beng, old_bdec)
        old_eng = None
        old_beng = None
        old_bdec = None

        def _is_cancelled() -> bool:
            return self._load_cancel_event.is_set() or (my_gen != self._load_gen)

        def _progress(stage: str, pct: int, detail: str):
            self._set_load_progress(stage, pct, detail, expected_gen=my_gen)

        eng = None
        dec = None
        batched = None
        try:
            if _is_cancelled():
                raise LoadCancelledError("Model load cancelled by user")

            if self._backend_factory is not None:
                _progress("weights", 45, f"Initializing backend for {model_spec}...")
                res = self._backend_factory(
                    model_spec=model_spec,
                    mode=mode,
                    batch_size=batch_size,
                    tri_budget=tri_budget,
                    kv_mode=kv_mode,
                    max_context=max_context,
                    draft=draft,
                    weights=weights,
                    k=k,
                    draft_window=draft_window,
                    cuda_graphs=bool(cuda_graphs),
                    warmup=bool(warmup),
                    prefix_cache=bool(prefix_cache),
                    prompt_lookup=bool(prompt_lookup),
                    adaptive_k=bool(adaptive_k),
                    vram_ceiling_gb=vram_ceiling_gb,
                    calib_path=calib_path,
                    assistant_path=assistant_path,
                    tokenizer_path=tokenizer_path,
                )
                if _is_cancelled():
                    release_gpu_objects(res.get("engine"), res.get("batched_engine"))
                    raise LoadCancelledError("Model load cancelled by user")
                with self._lock:
                    if my_gen != self._load_gen or self._load_cancel_event.is_set():
                        _stale_eng = res.get("engine")
                        _stale_beng = res.get("batched_engine")
                    else:
                        _stale_eng = None
                        _stale_beng = None
                        self.model_path = res.get("model_path", model_spec)
                        self.model_id = res.get("model_id", model_spec)
                        self.family = res.get("family", "mock")
                        self.kv_mode = res.get("kv_mode", kv_mode)
                        self.max_context = int(res.get("max_context", max_context))
                        self.vram_ceiling_gb = float(vram_ceiling_gb)
                        self.tri_budget = int(tri_budget)
                        if mode == "single":
                            self._engine = res["engine"]
                            self._tokenizer = res.get("tokenizer", getattr(self._engine, "tokenizer", None))
                            self.batch_size = 1
                        else:
                            self._batched_eng = res["batched_engine"]
                            self._tokenizer = res.get("tokenizer")
                            self.batch_size = int(getattr(self._batched_eng, "B", batch_size))
                        self._eos_ids = _collect_eos_ids(self._tokenizer, getattr(self._engine, "model", None))
                        self._init_slots_and_worker_locked()
                        self.load_elapsed_s = round(time.perf_counter() - t0, 2)
                        self._load_target_model = self.model_id
                        self._load_stage = "ready"
                        self._load_percent = 100
                        self._load_detail = f"Ready in {self.load_elapsed_s:.2f}s"
                        self.state = "ready"
                if _stale_eng is not None or _stale_beng is not None:
                    release_gpu_objects(_stale_eng, _stale_beng)
                return self.status()

            _progress("preflight", 10, f"Scanning checkpoint & verifying live GPU VRAM for {model_spec}...")
            resolved_path, discovered_asst = resolve_model_path(model_spec, self.models_dir)
            asst = assistant_path or discovered_asst
            p = Path(resolved_path)

            # Live pre-flight check against available GPU VRAM & checkpoint completeness
            try:
                matched_entry = next(
                    (m for m in self.list_models(refresh=False) if Path(m["path"]) == p),
                    None,
                )
            except Exception:
                matched_entry = None
            if matched_entry is not None:
                miss = int(matched_entry.get("missing_shards", 0) or 0)
                if miss > 0:
                    raise FileNotFoundError(
                        f"Incomplete checkpoint {matched_entry['id']}: missing {miss} of {matched_entry.get('shards', '?')} shard(s)."
                    )
                if torch is not None and torch.cuda.is_available():
                    vs = vram_stats(0)
                    hw_live = detect_hardware(0)
                    pre_plan = plan_model_run(
                        matched_entry,
                        {
                            "mode": mode,
                            "batch_size": batch_size,
                            "tri_budget": tri_budget,
                            "kv_mode": kv_mode,
                            "max_context": max_context,
                            "draft": draft,
                            "weights": weights,
                            "vram_ceiling_gb": vram_ceiling_gb,
                        },
                        hardware=hw_live,
                    )
                    mem_est = pre_plan["memory"]
                    model_need_gb = round(
                        float(mem_est["weights_vram_gb"])
                        + float(mem_est["drafter_vram_gb"])
                        + float(mem_est["kv_vram_gb"])
                        + float(mem_est["overhead_vram_gb"]),
                        2,
                    )
                    live_free_gb = float(vs["free_gb"])
                    other_gb = float(vs.get("external_vram_gb", 0.0))
                    if live_free_gb > 0.0 and model_need_gb > live_free_gb + 0.5:
                        hint = (
                            f" Another GPU app/desktop is currently holding {other_gb:.1f} GiB VRAM — close or unload it (e.g. ComfyUI) to reclaim space."
                            if other_gb >= 1.5
                            else ""
                        )
                        raise VRAMBudgetError(
                            f"Pre-flight check failed before loading {matched_entry['id']}: needs ~{model_need_gb:.1f} GiB VRAM, "
                            f"but only {live_free_gb:.2f} GiB is free on {hw_live.get('gpu_name', 'GPU')}.{hint}"
                        )

            if _is_cancelled():
                raise LoadCancelledError("Model load cancelled by user")

            if mode == "single":
                eng = Engine.load(
                    resolved_path,
                    weights=weights,
                    draft=draft,
                    k=k,
                    max_context=max_context,
                    vram_ceiling_gb=vram_ceiling_gb,
                    kv_mode=kv_mode,
                    tokenizer_path=tokenizer_path,
                    assistant_path=asst,
                    draft_window=draft_window,
                    cuda_graphs=bool(cuda_graphs),
                    warmup=bool(warmup),
                    prefix_cache=bool(prefix_cache),
                    prompt_lookup=bool(prompt_lookup),
                    adaptive_k=bool(adaptive_k),
                    progress_cb=_progress,
                    cancel_check=_is_cancelled,
                )
                stale = False
                with self._lock:
                    if my_gen != self._load_gen or self._load_cancel_event.is_set():
                        stale = True
                    else:
                        self._engine = eng
                        self._tokenizer = eng.tokenizer
                        self._eos_ids = eng._eos_ids()
                        self.model_path = resolved_path
                        self.model_id = self._friendly_id(resolved_path, model_spec)
                        self.family = eng.family
                        self.kv_mode = eng.kv_mode
                        self.draft = eng.draft
                        self.weights = eng.weights
                        self.k = eng.k
                        self.draft_window = eng.draft_window
                        self.cuda_graphs = eng.cuda_graphs
                        self.warmup = eng.warmup
                        self.prefix_cache = eng.prefix_cache
                        self.prompt_lookup = eng.prompt_lookup
                        self.adaptive_k = eng.adaptive_k
                        self.max_context = max_context
                        self.vram_ceiling_gb = float(vram_ceiling_gb)
                        self.batch_size = 1
                        self._init_slots_and_worker_locked()
                        self.load_elapsed_s = round(time.perf_counter() - t0, 2)
                        self._load_target_model = self.model_id
                        self._load_stage = "ready"
                        self._load_percent = 100
                        self._load_detail = f"Ready in {self.load_elapsed_s:.2f}s"
                        self.state = "ready"
                if stale:
                    release_gpu_objects(eng)
                    raise LoadCancelledError("Model load cancelled by user")
                return self.status()

            # Batched modes: TriKV / BoxedKV (Qwen4-35B-A3B)
            family, cfg = _detect_family(resolved_path)
            if family != "qwen4_moe":
                raise ValueError(
                    f"Batched mode {mode!r} currently supports qwen4_moe only (got {family!r}); use mode='single'."
                )
            guard = VRAMGuard(ceiling_gb=vram_ceiling_gb)
            eff_kv = "int4" if kv_mode == "auto" else kv_mode
            dense_q = "bf16" if weights.lower() in ("nvfp4_bf16", "gguf_nvfp4_bf16", "bf16") else "fp8_row"

            from radan_engine.qwen4_decode import Qwen4MoeDecoder

            with torch.inference_mode():
                if p.is_file() or p.suffix.lower() == ".gguf":
                    dec = Qwen4MoeDecoder.from_gguf(
                        resolved_path,
                        max_len=max_context,
                        device="cuda",
                        kv_mode=eff_kv,
                        vram_guard=guard,
                        load_mtp=False,
                        dense_quant=dense_q,
                        progress_cb=_progress,
                        cancel_check=_is_cancelled,
                    )
                else:
                    dec = Qwen4MoeDecoder.from_nvfp4(
                        resolved_path,
                        max_len=max_context,
                        device="cuda",
                        kv_mode=eff_kv,
                        vram_guard=guard,
                        load_mtp=False,
                        dense_quant=dense_q,
                        progress_cb=_progress,
                        cancel_check=_is_cancelled,
                    )

                if _is_cancelled():
                    raise LoadCancelledError("Model load cancelled by user")
                fallback_tok = Path(r"G:\models\RadixArk\Qwen4-35B-A3B-NVFP4\tokenizer-compat")
                tok_dir = p / "tokenizer-compat"
                tok = _resolve_tokenizer(tok_dir if tok_dir.is_dir() else resolved_path, tokenizer_path)
                if tok is None and tokenizer_path is None and fallback_tok.is_dir():
                    tok = _resolve_tokenizer(fallback_tok, None)

                _progress("warmup", 86, f"Initializing batched {mode} KV scheduler (B={batch_size})...")
                if mode == "tri":
                    from radan_engine.tri_kv import Qwen4BatchedTriEngine, TriCalibrationStats

                    cpath = Path(calib_path) if calib_path else _default_calib_path()
                    if cpath is not None and cpath.is_file():
                        calib = TriCalibrationStats.load(cpath)
                    else:
                        calib = TriCalibrationStats.default_uncalibrated(dec.n_attn, dec.nkv, dec.hd)
                    batched = Qwen4BatchedTriEngine(
                        dec,
                        batch_size=int(batch_size),
                        budget=int(tri_budget),
                        kv_mode=eff_kv,
                        max_rope_len=max(2048, int(max_context)),
                        calib=calib,
                    )
                else:
                    from radan_engine.qwen4_batched import Qwen4BatchedBoxedEngine

                    batched = Qwen4BatchedBoxedEngine(
                        dec,
                        batch_size=int(batch_size),
                        max_seq_len=max(2048, int(max_context)),
                        kv_mode=eff_kv,
                    )

            _progress("verify", 98, "Verifying batched scheduler & VRAM headroom...")
            stale = False
            with self._lock:
                if my_gen != self._load_gen or self._load_cancel_event.is_set():
                    stale = True
                else:
                    self._batched_dec = dec
                    self._batched_eng = batched
                    self._tokenizer = tok
                    self._eos_ids = _collect_eos_ids(tok)
                    self.model_path = resolved_path
                    self.model_id = self._friendly_id(resolved_path, model_spec)
                    self.family = family
                    self.kv_mode = eff_kv
                    self.max_context = max(2048, int(max_context))
                    self.vram_ceiling_gb = float(vram_ceiling_gb)
                    self.tri_budget = int(tri_budget)
                    self.batch_size = int(batch_size)
                    self._init_slots_and_worker_locked()
                    self.load_elapsed_s = round(time.perf_counter() - t0, 2)
                    self._load_target_model = self.model_id
                    self._load_stage = "ready"
                    self._load_percent = 100
                    self._load_detail = f"Ready in {self.load_elapsed_s:.2f}s"
                    self.state = "ready"
            if stale:
                release_gpu_objects(batched, dec)
                raise LoadCancelledError("Model load cancelled by user")
            return self.status()

        except LoadCancelledError:
            release_gpu_objects(eng, batched, dec)
            eng = None
            batched = None
            dec = None
            with self._lock:
                if my_gen == self._load_gen or self._load_cancel_event.is_set():
                    self.state = "idle"
                    self.model_id = None
                    self.model_path = None
                    self.family = None
                    self.failed_model_id = None
                    self.error_msg = None
                    self._load_target_model = None
                    self._load_started_ts = 0.0
                    self._load_stage = "idle"
                    self._load_percent = 0
                    self._load_detail = "Load cancelled and VRAM reclaimed."
            if _expected_gen is None:
                raise
            return self.status()

        except Exception as exc:
            release_gpu_objects(eng, batched, dec)
            eng = None
            batched = None
            dec = None
            with self._lock:
                if my_gen == self._load_gen:
                    self.state = "error"
                    self.model_id = None
                    self.model_path = None
                    self.family = None
                    self.failed_model_id = model_spec
                    self.error_msg = str(exc)
                    self._load_stage = "error"
                    self._load_detail = str(exc)
            raise

    def load_model_async(self, **kwargs) -> bool:
        with self._lock:
            if self.state == "loading":
                return False
            self._load_cancel_event.clear()
            self._load_gen += 1
            my_gen = self._load_gen
            self.state = "loading"
            self.error_msg = None
            self.failed_model_id = None
            self.model_id = None
            self._load_target_model = str(kwargs.get("model_spec") or "")
            self._load_started_ts = time.perf_counter()
            self._load_stage = "unload"
            self._load_percent = 5
            self._load_detail = "Starting background model load..."
            if "mode" in kwargs:
                self.mode = str(kwargs["mode"])

        def _bg():
            try:
                self.load_model(_expected_gen=my_gen, **kwargs)
            except Exception:
                pass

        t = threading.Thread(target=_bg, name="radan-loader", daemon=True)
        self._load_thread = t
        t.start()
        return True

    def _friendly_id(self, resolved_path: str, fallback: str) -> str:
        try:
            for ent in scan_models(self.models_dir):
                if Path(ent.path) == Path(resolved_path):
                    return ent.id
        except Exception:
            pass
        return Path(resolved_path).name if Path(resolved_path).exists() else fallback

    def _init_slots_and_worker_locked(self):
        B = self.batch_size
        self._slot_states = ["idle"] * B
        self._slot_req_ids = [None] * B
        self._slot_pos_view = [0] * B
        self._slot_gen_view = [0] * B
        self._worker_stop = threading.Event()
        target = self._single_worker_loop if self.mode == "single" else self._batched_worker_loop
        wt = threading.Thread(target=target, name=f"radan-worker-{self.mode}", daemon=True)
        self._worker_thread = wt
        wt.start()

    def submit(self, req: InferenceRequest):
        with self._lock:
            if self.state != "ready":
                raise RuntimeError(f"Engine is not ready (state={self.state})")
            if len(self._requests) > 1000:
                stale = [k for k, v in self._requests.items() if v.done_event.is_set()][:250]
                for k in stale:
                    self._requests.pop(k, None)
            self._requests[req.request_id] = req
            self._request_log.appendleft(req)
            self.total_requests += 1
        self._pending.put(req)

    def recent_requests(self) -> list[dict]:
        with self._lock:
            rows = []
            now_pc = time.perf_counter()
            for r in self._request_log:
                dur = r.decode_s if r.done_event.is_set() else round(max(0.0, now_pc - r.created_ts), 2)
                st = r.status_label
                if r.done_event.is_set():
                    st = "error" if r.error else ("cancelled" if r.finish_reason == "cancelled" else "done")
                rows.append({
                    "id": r.request_id,
                    "endpoint": r.endpoint,
                    "model": self.model_id or "-",
                    "state": st,
                    "slot": r.slot_id,
                    "prompt_tokens": r.prompt_tokens,
                    "completion_tokens": r.completion_tokens,
                    "ttft_s": r.ttft_s,
                    "tokens_per_s": r.tokens_per_s,
                    "duration_s": dur,
                    "finish_reason": r.finish_reason if r.done_event.is_set() else None,
                    "created_at": round(r.wall_ts, 2),
                })
            return rows

    def find_model_entry(self, model_spec: str) -> dict | None:
        models = self.list_models()
        low = model_spec.strip().lower()
        for m in models:
            if str(m.get("id", "")).lower() == low or str(m.get("name", "")).lower() == low or str(m.get("path", "")).lower() == low:
                return m
        p = Path(model_spec)
        if p.exists():
            try:
                family, cfg = _detect_family(p)
                return {
                    "id": p.name,
                    "name": p.name,
                    "path": str(p),
                    "family": family,
                    "format": "gguf" if p.suffix.lower() == ".gguf" else "hf",
                    "size_gb": round(p.stat().st_size / float(1024 ** 3), 2) if p.is_file() else 0.0,
                    "has_mtp": False,
                    "supports_batched": family == "qwen4_moe",
                    "assistant_path": None,
                    "recommended_modes": ["single", "tri", "boxed"] if family == "qwen4_moe" else ["single"],
                }
            except Exception:
                return None
        return None

    def plan_model(
        self,
        model_spec: str,
        goal: str = "speed",
        context: int | None = None,
        headroom: str = "shared",
        overrides: dict | None = None,
    ) -> dict:
        entry = self.find_model_entry(model_spec)
        if entry is None:
            raise FileNotFoundError(f"Unknown model {model_spec!r}")
        hw = detect_hardware()
        rec = recommend_config(entry, hardware=hw, goal=goal, context=context, headroom=headroom)
        cfg = dict(rec["config"])
        if overrides:
            for k, v in overrides.items():
                if v is not None:
                    cfg[k] = v
        plan = plan_model_run(entry, cfg, hardware=hw)
        return {
            "model": entry,
            "recommended": rec,
            "config": cfg,
            "plan": plan,
            "hardware": hw,
        }

    def quick_benchmark(self, max_tokens: int = 24) -> dict:
        if self.state != "ready":
            raise RuntimeError(f"Engine is not ready (state={self.state})")
        n_streams = 1 if self.mode == "single" else min(4, max(1, self.batch_size))
        reqs: list[InferenceRequest] = []
        t0 = time.perf_counter()
        for i in range(n_streams):
            r = InferenceRequest(
                request_id=f"bench-{uuid.uuid4().hex[:8]}",
                prompt=[{"role": "user", "content": f"Benchmark #{i + 1}: count cleanly from 1 to 20."}],
                max_tokens=max(4, int(max_tokens)),
                stream=False,
                endpoint="/api/benchmark",
                reasoning_effort="off",
            )
            reqs.append(r)
            self.submit(r)
        for r in reqs:
            r.done_event.wait(timeout=120.0)
        wall = max(1e-6, time.perf_counter() - t0)
        tot_toks = sum(r.completion_tokens for r in reqs)
        avg_stream = sum(r.tokens_per_s for r in reqs) / max(1, len(reqs))
        avg_ttft = sum(r.ttft_s for r in reqs) / max(1, len(reqs))
        accs = [r.accept_rate for r in reqs if r.accept_rate is not None]
        st = self.status()
        res = {
            "model_id": self.model_id,
            "mode": self.mode,
            "batch_size": self.batch_size,
            "streams_tested": n_streams,
            "tokens_generated": tot_toks,
            "wall_s": round(wall, 3),
            "measured_agg_tps": round(tot_toks / wall, 2),
            "measured_stream_tps": round(avg_stream, 2),
            "ttft_s": round(avg_ttft, 4),
            "accept_rate": round(sum(accs) / len(accs), 3) if accs else None,
            "vram_used_gb": (st.get("vram") or {}).get("used_gb", 0.0),
            "timestamp": round(time.time(), 2),
        }
        with self._lock:
            self.last_benchmark = res
        return res

    def cancel(self, request_id: str) -> bool:
        with self._lock:
            req = self._requests.get(request_id)
            if req is None:
                return False
            req.stop_event.set()
            return True

    def _record_sample(self, agg_tps: float, stream_tps: float, active_slots: int):
        self.live_agg_tps = round(agg_tps, 2)
        self.live_stream_tps = round(stream_tps, 2)
        if agg_tps > self.peak_agg_tps:
            self.peak_agg_tps = round(agg_tps, 2)
        if stream_tps > self.peak_stream_tps:
            self.peak_stream_tps = round(stream_tps, 2)
        self._telemetry_history.append({
            "t": round(time.time(), 2),
            "agg_tps": self.live_agg_tps,
            "stream_tps": self.live_stream_tps,
            "active_slots": active_slots,
        })

    def status(self) -> dict:
        gpu_name = "CPU / Mock"
        vram = {
            "used_gb": 0.0,
            "total_gb": 0.0,
            "free_gb": 0.0,
            "ceiling_gb": self.vram_ceiling_gb,
            "headroom_gb": self.vram_ceiling_gb,
            "other_gb": 0.0,
            "radan_gb": 0.0,
        }
        if torch.cuda.is_available():
            try:
                gpu_name = torch.cuda.get_device_name(0)
                vs = vram_stats(0)
                eff_ceil = min(self.vram_ceiling_gb, max(0.0, vs["total_gb"] - 1.5))
                vram = {
                    "used_gb": round(vs["used_gb"], 2),
                    "total_gb": round(vs["total_gb"], 2),
                    "free_gb": round(vs["free_gb"], 2),
                    "ceiling_gb": round(self.vram_ceiling_gb, 2),
                    "headroom_gb": round(max(0.0, eff_ceil - vs["used_gb"]), 2),
                    "other_gb": round(vs.get("external_vram_gb", 0.0), 2),
                    "radan_gb": round(vs.get("torch_reserved_gb", 0.0), 2),
                }
            except Exception:
                pass

        with self._lock:
            slots = [
                {
                    "slot": i,
                    "state": self._slot_states[i],
                    "request_id": self._slot_req_ids[i],
                    "pos": self._slot_pos_view[i],
                    "generated": self._slot_gen_view[i],
                }
                for i in range(len(self._slot_states))
            ]
            active_slots = sum(1 for s in self._slot_states if s != "idle")
            return {
                "state": self.state,
                "error": self.error_msg,
                "failed_model_id": self.failed_model_id,
                "mode": self.mode,
                "model_id": self.model_id,
                "model_path": self.model_path,
                "family": self.family,
                "kv_mode": self.kv_mode,
                "max_context": self.max_context,
                "batch_size": self.batch_size,
                "tri_budget": self.tri_budget,
                "levers": {
                    "draft": self.draft,
                    "weights": self.weights,
                    "k": self.k,
                    "draft_window": self.draft_window,
                    "cuda_graphs": self.cuda_graphs,
                    "warmup": self.warmup,
                    "prefix_cache": self.prefix_cache,
                    "prompt_lookup": self.prompt_lookup,
                    "adaptive_k": self.adaptive_k,
                },
                "load_elapsed_s": self.load_elapsed_s,
                "load_progress": self._build_load_progress_locked(),
                "gpu_name": gpu_name,
                "vram": vram,
                "queue_depth": self._pending.qsize(),
                "active_slots": active_slots,
                "slots": slots,
                "total_requests": self.total_requests,
                "total_tokens": self.total_tokens,
                "live_agg_tps": self.live_agg_tps,
                "live_stream_tps": self.live_stream_tps,
                "peak_agg_tps": self.peak_agg_tps,
                "peak_stream_tps": self.peak_stream_tps,
                "history": list(self._telemetry_history),
                "models_dir": self.models_dir,
                "urls": list(self.server_urls),
                "auth_required": bool(self.api_key),
                "hardware": detect_hardware(),
                "last_benchmark": self.last_benchmark,
            }

    # ---- single-stream worker --------------------------------------------------------------------
    def _single_worker_loop(self):
        ctx = torch.inference_mode() if torch is not None else contextlib.nullcontext()
        with ctx:
            self._single_worker_body()

    def _single_worker_body(self):
        eng = self._engine
        tok = self._tokenizer
        while not self._worker_stop.is_set():
            try:
                req = self._pending.get(timeout=0.05)
            except queue.Empty:
                continue

            if req.stop_event.is_set():
                req.finish_reason = "cancelled"
                req.token_queue.put(("done", None))
                req.done_event.set()
                continue

            dec = IncrementalTextDecoder(tok, req.stop_strings)
            raw_q: queue.SimpleQueue[list[int] | None] = queue.SimpleQueue()
            gen_errored = [False]
            first_seen = [False]
            t_req0 = time.perf_counter()
            pass_stop = threading.Event()
            watchdog_ev: list[WatchdogEvent | None] = [None]
            active_watchdog: list[GenerationWatchdog | None] = [None]
            pass_tokens: list[int] = []
            detok_tail: list[str] = [""]

            def _detok_loop():
                while True:
                    chunk_ids = raw_q.get()
                    if chunk_ids is None:
                        break
                    delta, hit_stop = dec.feed(chunk_ids)
                    if delta:
                        detok_tail[0] = (detok_tail[0] + delta)[-128:]
                        if (
                            req.loop_guard
                            and watchdog_ev[0] is None
                            and detok_tail[0][-64:].count("\ufffd") >= 16
                        ):
                            watchdog_ev[0] = WatchdogEvent("abort", "gibberish_aborted", trim_tokens=0)
                            pass_stop.set()
                        req.token_queue.put(("delta", delta))
                    if hit_stop:
                        req.finish_reason = "stop"
                        req.stop_event.set()
                if not gen_errored[0]:
                    tail = dec.finalize()
                    if tail:
                        req.token_queue.put(("delta", tail))

            detok_thread = threading.Thread(target=_detok_loop, name="radan-detok", daemon=True)
            detok_thread.start()

            with self._lock:
                self._slot_states[0] = "prefill"
                self._slot_req_ids[0] = req.request_id
                self._slot_pos_view[0] = 0
                self._slot_gen_view[0] = 0
            req.status_label = "prefill"

            def _on_toks(tok_ids: list[int]):
                if not tok_ids:
                    return
                now_pc = time.perf_counter()
                if not first_seen[0]:
                    first_seen[0] = True
                    req.ttft_s = round(max(0.0, now_pc - t_req0), 4)
                    req._decode_start_ts = now_pc  # type: ignore[attr-defined]
                    req.status_label = "generating"
                    with self._lock:
                        self._slot_states[0] = "decode"
                pass_tokens.extend(int(t) for t in tok_ids)
                req.completion_tokens += len(tok_ids)
                dec_elapsed = max(1e-6, now_pc - getattr(req, "_decode_start_ts", t_req0))
                if req.completion_tokens > 1:
                    req.tokens_per_s = round((req.completion_tokens - 1) / dec_elapsed, 2)
                with self._lock:
                    self.total_tokens += len(tok_ids)
                    self._slot_gen_view[0] = req.completion_tokens
                    self._slot_pos_view[0] = req.prompt_tokens + req.completion_tokens
                wd = active_watchdog[0]
                if wd is not None and watchdog_ev[0] is None:
                    ev = wd.feed(tok_ids, recent_text=detok_tail[0])
                    if ev.action != "ok":
                        watchdog_ev[0] = ev
                        pass_stop.set()
                raw_q.put(tok_ids)

            try:
                headroom = 128 if self.max_context > 512 else 1
                min_res = min(256, max(1, self.max_context // 4)) if self.max_context > 0 else 0
                if isinstance(req.prompt, list) and (not req.prompt or isinstance(req.prompt[0], dict)):
                    def _enc_msgs(ms: list[dict]) -> torch.Tensor:
                        if req.reasoning_effort is not None:
                            return eng.encode_messages(ms, reasoning_effort=req.reasoning_effort)
                        return eng.encode_messages(ms)

                    if self.max_context > 0:
                        ids, trimmed = fit_messages_to_context(
                            req.prompt, _enc_msgs, max_context=self.max_context, min_gen_reserve=min_res
                        )
                        req.context_trimmed_turns = int(trimmed)
                    else:
                        ids = _enc_msgs(req.prompt)
                else:
                    ids = eng.encode(req.prompt, chat=False)
                    if self.max_context > 0:
                        budget = max(1, int(self.max_context) - min_res)
                        if int(ids.shape[0]) > budget:
                            h = budget // 4
                            ids = torch.cat([ids[:h], ids[-(budget - h) :]], dim=0) if h > 0 else ids[-budget:]
                            req.context_trimmed_turns = 1
                req.prompt_tokens = int(ids.shape[0])
                max_avail = max(1, int(self.max_context) - req.prompt_tokens - headroom) if self.max_context > 0 else (req.max_tokens or 4096)
                eff_max_new = max_avail if req.max_tokens <= 0 else min(req.max_tokens, max_avail)
                req._eff_max_tokens = eff_max_new  # type: ignore[attr-defined]

                sampling_cfg = SamplingConfig(
                    temperature=req.temperature,
                    top_p=req.top_p,
                    min_p=req.min_p,
                    top_k=req.top_k,
                    repetition_penalty=req.repetition_penalty,
                    presence_penalty=req.presence_penalty,
                    frequency_penalty=req.frequency_penalty,
                    seed=req.seed,
                )
                open_ids, close_ids, close_inject_ids = detect_think_sequences(tok)
                prompt_in_thinking = False
                if tok is not None and req.prompt_tokens > 0:
                    try:
                        tail_txt = tok.decode(ids[-8:].tolist(), skip_special_tokens=False)
                        prompt_in_thinking = tail_txt.rstrip().endswith("<think>")
                    except Exception:
                        prompt_in_thinking = False
                active_watchdog[0] = GenerationWatchdog(
                    enabled=req.loop_guard,
                    max_thinking_tokens=req.max_thinking_tokens,
                    in_thinking=prompt_in_thinking,
                    think_open_seq=open_ids,
                    think_close_seq=close_ids,
                )
                ids_list = ids.tolist()
                combined_stop = _CombinedEvent(req.stop_event, pass_stop)
                try:
                    gen = eng.generate(
                        ids_list,
                        max_new_tokens=eff_max_new,
                        stop_at_eos=True,
                        on_tokens=_on_toks,
                        stop_event=combined_stop,
                        sampling=sampling_cfg,
                    )
                except TypeError:
                    gen = eng.generate(
                        ids_list,
                        max_new_tokens=eff_max_new,
                        stop_at_eos=True,
                        on_tokens=_on_toks,
                        stop_event=combined_stop,
                    )
                total_dec_ms = _finite(gen.info.get("decode_ms", 0.0), 0.0) if isinstance(gen.info, dict) else 0.0

                ev1 = watchdog_ev[0]
                if (
                    ev1 is not None
                    and ev1.action == "close_think"
                    and not req.stop_event.is_set()
                    and close_inject_ids
                ):
                    trim_n = max(0, int(ev1.trim_tokens))
                    clean_p1 = pass_tokens[: max(0, len(pass_tokens) - trim_n)] if trim_n > 0 else list(pass_tokens)
                    req.recovery_action = ev1.reason
                    raw_q.put(close_inject_ids)
                    req.completion_tokens += len(close_inject_ids)
                    ids_p2 = ids_list + clean_p1 + close_inject_ids
                    if self.max_context > 0 and len(ids_p2) > max(1, self.max_context - 64):
                        ids_p2 = ids_p2[-(self.max_context - 64) :]
                    rem_new = max(1, eff_max_new - len(clean_p1) - len(close_inject_ids))
                    if self.max_context > 0:
                        rem_ctx = max(1, int(self.max_context) - len(ids_p2) - 16)
                        rem_new = min(rem_new, rem_ctx)
                    pass_stop = threading.Event()
                    watchdog_ev[0] = None
                    wd2 = GenerationWatchdog(
                        enabled=req.loop_guard,
                        max_thinking_tokens=0,
                        in_thinking=False,
                        think_open_seq=open_ids,
                        think_close_seq=close_ids,
                    )
                    wd2.thinking_closed = True
                    active_watchdog[0] = wd2
                    combined_stop2 = _CombinedEvent(req.stop_event, pass_stop)
                    try:
                        gen2 = eng.generate(
                            ids_p2,
                            max_new_tokens=rem_new,
                            stop_at_eos=True,
                            on_tokens=_on_toks,
                            stop_event=combined_stop2,
                            sampling=sampling_cfg,
                        )
                    except TypeError:
                        gen2 = eng.generate(
                            ids_p2,
                            max_new_tokens=rem_new,
                            stop_at_eos=True,
                            on_tokens=_on_toks,
                            stop_event=combined_stop2,
                        )
                    gen = gen2
                    if isinstance(gen2.info, dict):
                        total_dec_ms += _finite(gen2.info.get("decode_ms", 0.0), 0.0)

                raw_q.put(None)
                detok_thread.join()
                req.accept_rate = None if gen.accept_rate is None else round(_finite(gen.accept_rate, 0.0), 4)
                if isinstance(gen.info, dict):
                    req.prefix_hit_tokens = int(gen.info.get("prefix_hit_tokens", 0) or 0)
                    req.lookup_drafted = int(gen.info.get("lookup_drafted", 0) or 0)
                    req.lookup_accepted = int(gen.info.get("lookup_accepted", 0) or 0)
                if req.completion_tokens == 0 and gen.tokens:
                    req.completion_tokens = len(gen.tokens)
                wall_dec = max(1e-6, time.perf_counter() - getattr(req, "_decode_start_ts", t_req0))
                req.decode_s = round(total_dec_ms / 1000.0 if total_dec_ms > 0.0 else wall_dec, 4)
                raw_tps = _finite(gen.tokens_per_s, 0.0)
                if raw_tps <= 0.0 and req.completion_tokens > 0:
                    raw_tps = max(1, req.completion_tokens - (1 if req.completion_tokens > 1 else 0)) / max(1e-6, req.decode_s)
                req.tokens_per_s = round(raw_tps, 2)
                final_ev = watchdog_ev[0]
                if final_ev is not None and final_ev.action == "abort" and not req.stop_event.is_set():
                    req.recovery_action = final_ev.reason
                    req.finish_reason = "gibberish_abort" if "gibberish" in final_ev.reason else "repetition_abort"
                elif req.stop_event.is_set() and dec._stop_matched:
                    req.finish_reason = "stop"
                elif req.stop_event.is_set():
                    req.finish_reason = "cancelled"
                elif req.completion_tokens >= getattr(req, "_eff_max_tokens", req.max_tokens):
                    req.finish_reason = "length"
                else:
                    req.finish_reason = "stop"
                if req.context_trimmed_turns > 0 and req.recovery_action is None:
                    req.recovery_action = "context_trimmed"
                self._record_sample(req.tokens_per_s, req.tokens_per_s, 1)
                req.token_queue.put(("done", None))
            except Exception as exc:
                gen_errored[0] = True
                raw_q.put(None)
                detok_thread.join(timeout=1.0)
                req.error = str(exc)
                req.finish_reason = "error"
                req.token_queue.put(("error", req.error))
            finally:
                with self._lock:
                    if len(self._slot_states) > 0:
                        self._slot_states[0] = "idle"
                        self._slot_req_ids[0] = None
                req.done_event.set()

    # ---- dynamic continuous batched worker -------------------------------------------------------
    def _encode_for_batched(self, prompt: str | list[dict] | list[int], reasoning_effort: str | None = None) -> torch.Tensor:
        if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
            ids = prompt
        elif isinstance(prompt, list):
            return _encode_messages_with_tokenizer(self._tokenizer, prompt, reasoning_effort=reasoning_effort)
        else:
            if self._tokenizer is None:
                raise ValueError("No tokenizer loaded for batched serving")
            ids = self._tokenizer(str(prompt))["input_ids"]
        if not ids:
            ids = [0]
        return torch.tensor(ids, dtype=torch.long)

    def _finish_slot(
        self,
        b: int,
        slot_reqs: list[InferenceRequest | None],
        slot_decs: list[IncrementalTextDecoder | None],
        reason: str,
        batched_eng: Any,
    ):
        req = slot_reqs[b]
        dec = slot_decs[b]
        if req is not None:
            if dec is not None and reason != "error":
                tail = dec.finalize()
                if tail:
                    req.token_queue.put(("delta", tail))
            elapsed = max(1e-6, time.perf_counter() - getattr(req, "_decode_start_ts", req.created_ts))
            req.decode_s = round(elapsed, 4)
            req.tokens_per_s = round(max(1, req.completion_tokens) / elapsed, 2)
            req.finish_reason = reason
            if reason == "error":
                req.token_queue.put(("error", req.error or "Generation failed"))
            else:
                req.token_queue.put(("done", None))
            req.done_event.set()
        slot_reqs[b] = None
        slot_decs[b] = None
        try:
            _reset_idle_slot(batched_eng, b)
        except Exception:
            pass
        with self._lock:
            if b < len(self._slot_states):
                self._slot_states[b] = "idle"
                self._slot_req_ids[b] = None
                self._slot_pos_view[b] = 0
                self._slot_gen_view[b] = 0

    def _batched_worker_loop(self):
        ctx = torch.inference_mode() if torch is not None else contextlib.nullcontext()
        with ctx:
            self._batched_worker_body()

    def _batched_worker_body(self):
        eng = self._batched_eng
        B = self.batch_size
        tok = self._tokenizer
        eos_ids = self._eos_ids

        slot_reqs: list[InferenceRequest | None] = [None] * B
        slot_decs: list[IncrementalTextDecoder | None] = [None] * B
        slot_pos = torch.zeros((B,), dtype=torch.long)
        slot_tok = torch.zeros((B,), dtype=torch.long)
        slot_gen = [0] * B

        pending_buf: list[InferenceRequest] = []

        while not self._worker_stop.is_set():
            has_active = any(r is not None for r in slot_reqs)
            if not has_active and not pending_buf:
                try:
                    r0 = self._pending.get(timeout=0.05)
                    pending_buf.append(r0)
                except queue.Empty:
                    with self._lock:
                        self.live_agg_tps = 0.0
                        self.live_stream_tps = 0.0
                    continue

            # Drain pending queue into pending_buf when slots are free
            free_slots = [b for b in range(B) if slot_reqs[b] is None]
            while len(pending_buf) < len(free_slots):
                try:
                    pending_buf.append(self._pending.get_nowait())
                except queue.Empty:
                    break

            # Admit new requests into free slots
            while free_slots and pending_buf and not self._worker_stop.is_set():
                req = pending_buf.pop(0)
                if req.stop_event.is_set():
                    req.finish_reason = "cancelled"
                    req.token_queue.put(("done", None))
                    req.done_event.set()
                    continue
                b = free_slots.pop(0)
                req.status_label = "prefill"
                with self._lock:
                    self._slot_states[b] = "prefill"
                    self._slot_req_ids[b] = req.request_id
                try:
                    prompt_ids = self._encode_for_batched(req.prompt, reasoning_effort=req.reasoning_effort)
                    if prompt_ids.shape[0] > max(1, self.max_context - 2):
                        prompt_ids = prompt_ids[-(self.max_context - 2) :]
                    req.prompt_tokens = int(prompt_ids.shape[0])
                    headroom = 128 if self.max_context > 512 else 1
                    max_avail = max(1, int(self.max_context) - req.prompt_tokens - headroom) if self.max_context > 0 else (req.max_tokens or 4096)
                    req._eff_max_tokens = max_avail if req.max_tokens <= 0 else min(req.max_tokens, max_avail)  # type: ignore[attr-defined]
                    res = eng.prefill_stream(b, prompt_ids)
                    first_tok = int(res[0] if isinstance(res, tuple) else res)

                    dec = IncrementalTextDecoder(tok, req.stop_strings)
                    slot_reqs[b] = req
                    slot_decs[b] = dec
                    slot_pos[b] = req.prompt_tokens
                    slot_tok[b] = first_tok
                    slot_gen[b] = 1
                    req.slot_id = b
                    req.status_label = "generating"
                    req.completion_tokens = 1
                    now_ts = time.perf_counter()
                    req.ttft_s = round(now_ts - req.created_ts, 4)
                    req._decode_start_ts = now_ts  # type: ignore[attr-defined]

                    with self._lock:
                        self.total_tokens += 1
                        self._slot_states[b] = "decode"
                        self._slot_pos_view[b] = req.prompt_tokens + 1
                        self._slot_gen_view[b] = 1

                    delta, hit_stop = dec.feed([first_tok])
                    if delta:
                        req.token_queue.put(("delta", delta))

                    eff_lim = getattr(req, "_eff_max_tokens", req.max_tokens)
                    if req.stop_event.is_set() or hit_stop or first_tok in eos_ids or (eff_lim > 0 and eff_lim <= 1):
                        reason = "length" if (eff_lim == 1 and not hit_stop and first_tok not in eos_ids) else "stop"
                        if req.stop_event.is_set() and not hit_stop:
                            reason = "cancelled"
                        self._finish_slot(b, slot_reqs, slot_decs, reason, eng)
                except Exception as exc:
                    req.error = str(exc)
                    slot_reqs[b] = req
                    self._finish_slot(b, slot_reqs, slot_decs, "error", eng)

            active_slots = [b for b in range(B) if slot_reqs[b] is not None]
            if not active_slots:
                continue

            # Keep idle slots harmless so CUDA-graphed B-wide step runs cleanly
            for b in range(B):
                if slot_reqs[b] is None:
                    _reset_idle_slot(eng, b)
                    slot_pos[b] = 0
                    slot_tok[b] = 0

            t_s0 = time.perf_counter()
            try:
                next_toks = eng.step(slot_tok, slot_pos, use_cuda_graph=self.cuda_graphs)
            except Exception as exc:
                for b in active_slots:
                    r = slot_reqs[b]
                    if r is not None:
                        r.error = str(exc)
                    self._finish_slot(b, slot_reqs, slot_decs, "error", eng)
                continue

            step_dt = max(1e-6, time.perf_counter() - t_s0)
            n_act = len(active_slots)
            self._record_sample(n_act / step_dt, 1.0 / step_dt, n_act)

            for b in active_slots:
                req = slot_reqs[b]
                dec = slot_decs[b]
                if req is None or dec is None:
                    continue
                t = int(next_toks[b].item())
                slot_pos[b] += 1
                slot_tok[b] = t
                slot_gen[b] += 1
                req.completion_tokens = slot_gen[b]

                with self._lock:
                    self.total_tokens += 1
                    self._slot_pos_view[b] = int(slot_pos[b])
                    self._slot_gen_view[b] = slot_gen[b]

                delta, hit_stop = dec.feed([t])
                if delta:
                    req.token_queue.put(("delta", delta))

                done_reason: str | None = None
                if req.stop_event.is_set():
                    done_reason = "stop" if hit_stop else "cancelled"
                elif hit_stop or t in eos_ids:
                    done_reason = "stop"
                elif slot_gen[b] >= getattr(req, "_eff_max_tokens", req.max_tokens):
                    done_reason = "length"

                if done_reason is not None:
                    self._finish_slot(b, slot_reqs, slot_decs, done_reason, eng)


_UI_DIST_DIR = Path(__file__).with_name("ui_dist")
_MIME_OVERRIDES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".json": "application/json; charset=utf-8",
    ".woff2": "font/woff2",
}


def _resolve_ui_asset(url_path: str) -> tuple[bytes, str] | None:
    if not _UI_DIST_DIR.is_dir():
        return None
    rel = "index.html" if url_path in ("/", "/index.html") else url_path.lstrip("/")
    if not rel or ".." in Path(rel).parts:
        return None
    candidate = (_UI_DIST_DIR / rel).resolve()
    root = _UI_DIST_DIR.resolve()
    if root not in candidate.parents and candidate != root:
        return None
    if not candidate.is_file():
        return None
    ctype = _MIME_OVERRIDES.get(candidate.suffix.lower()) or mimetypes.guess_type(str(candidate))[0] or "application/octet-stream"
    return candidate.read_bytes(), ctype


def _gui_html_bytes() -> bytes:
    idx = _UI_DIST_DIR / "index.html"
    if idx.is_file():
        return idx.read_bytes()
    p = Path(__file__).with_name("gui.html")
    if p.is_file():
        return p.read_bytes()
    return b"<html><body><h1>Radan Engine GUI missing</h1></body></html>"


class _RadanRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "RadanEngine/0.1"
    disable_nagle_algorithm = True

    @property
    def runtime(self) -> ServingRuntime:
        return self.server.runtime  # type: ignore[attr-defined]

    def log_message(self, format: str, *args):
        # Suppress noisy default stderr access logs per request
        return

    def _send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, x-api-key, anthropic-version")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")

    def _send_bytes(self, status: int, body: bytes, content_type: str):
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: Any):
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(status, data, "application/json; charset=utf-8")

    def _send_error_json(self, status: int, message: str, err_type: str = "invalid_request_error"):
        self._send_json(status, {"error": {"message": message, "type": err_type}})

    def _read_json_body(self) -> dict:
        clen = int(self.headers.get("Content-Length", "0") or "0")
        if clen <= 0:
            return {}
        raw = self.rfile.read(clen)
        return json.loads(raw.decode("utf-8"))

    def _check_auth(self, path: str) -> bool:
        key = self.runtime.api_key
        if (
            not key
            or path in ("/", "/index.html", "/health", "/favicon.ico")
            or path.startswith("/assets/")
        ):
            return True
        auth = self.headers.get("Authorization", "")
        xkey = self.headers.get("x-api-key", "")
        if auth == f"Bearer {key}" or xkey == key:
            return True
        self._send_error_json(401, "Invalid or missing Bearer API key", "authentication_error")
        return False

    def do_OPTIONS(self):
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        if not self._check_auth(path):
            return

        if path in ("/", "/index.html"):
            self._send_bytes(200, _gui_html_bytes(), "text/html; charset=utf-8")
            return
        if not path.startswith("/api/") and not path.startswith("/v1/") and path != "/health":
            asset = _resolve_ui_asset(path)
            if asset is not None:
                self._send_bytes(200, asset[0], asset[1])
                return
        if path == "/health":
            st = self.runtime.status()
            self._send_json(200, {"status": "ok", "state": st["state"], "model": st["model_id"]})
            return
        if path == "/api/status":
            self._send_json(200, self.runtime.status())
            return
        if path == "/api/hardware":
            self._send_json(200, detect_hardware())
            return
        if path == "/api/requests":
            self._send_json(200, {"requests": self.runtime.recent_requests()})
            return
        if path == "/api/presets":
            cfg_data = self.runtime.config_store.load()
            self._send_json(200, {"profiles": cfg_data.get("profiles", []), "last_run": cfg_data.get("last_run")})
            return
        if path == "/api/models":
            refresh = qs.get("refresh", ["0"])[0] in ("1", "true", "yes")
            models = self.runtime.list_models(refresh=refresh)
            self._send_json(200, {"models_dir": self.runtime.models_dir, "models": models})
            return
        if path == "/v1/models":
            st = self.runtime.status()
            data = []
            if st["model_id"]:
                data.append({
                    "id": st["model_id"],
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "radan-engine",
                    "radan": {
                        "mode": st["mode"],
                        "family": st["family"],
                        "batch_size": st["batch_size"],
                        "kv_mode": st["kv_mode"],
                        "state": st["state"],
                    },
                })
            for m in self.runtime.list_models():
                if m["id"] != st["model_id"]:
                    data.append({"id": m["id"], "object": "model", "created": 0, "owned_by": "radan-local"})
            self._send_json(200, {"object": "list", "data": data})
            return

        self._send_error_json(404, f"Unknown endpoint {path}", "not_found_error")

    def do_DELETE(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if not self._check_auth(path):
            return
        if path.startswith("/api/presets/"):
            pid = path[len("/api/presets/") :].strip("/")
            ok = self.runtime.config_store.delete_profile(pid)
            self._send_json(200 if ok else 404, {"deleted": ok, "id": pid})
            return
        self._send_error_json(404, f"Unknown endpoint {path}", "not_found_error")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if not self._check_auth(path):
            return

        # Always drain any Content-Length body before handling so HTTP/1.1 keep-alive never desyncs.
        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_error_json(400, f"Invalid JSON body: {exc}")
            return

        if path.startswith("/api/cancel/"):
            rid = path[len("/api/cancel/") :].strip("/")
            ok = self.runtime.cancel(rid)
            self._send_json(200 if ok else 404, {"cancelled": ok, "request_id": rid})
            return

        if path == "/api/models/unload":
            self.runtime.unload_model()
            self._send_json(200, self.runtime.status())
            return

        if path == "/api/models/load":
            model_spec = body.get("model") or body.get("path")
            if not model_spec:
                self._send_error_json(400, "Missing 'model' field")
                return
            kwargs = {
                "model_spec": str(model_spec),
                "mode": str(body.get("mode", "single")),
                "batch_size": int(body.get("batch_size", 16)),
                "tri_budget": int(body.get("tri_budget", 4096)),
                "kv_mode": str(body.get("kv_mode", "auto")),
                "max_context": int(body.get("max_context", 32768)),
                "draft": str(body.get("draft", "auto")),
                "weights": str(body.get("weights", "auto")),
                "k": int(body["k"]) if body.get("k") is not None else None,
                "draft_window": int(body["draft_window"]) if body.get("draft_window") is not None else None,
                "cuda_graphs": bool(body.get("cuda_graphs", True)),
                "warmup": bool(body.get("warmup", True)),
                "prefix_cache": bool(body.get("prefix_cache", True)),
                "prompt_lookup": bool(body.get("prompt_lookup", True)),
                "adaptive_k": bool(body.get("adaptive_k", True)),
                "vram_ceiling_gb": float(body.get("vram_ceiling_gb", 30.0)),
                "calib_path": body.get("calib_path"),
                "assistant_path": body.get("assistant_path"),
                "tokenizer_path": body.get("tokenizer_path"),
            }
            self.runtime.config_store.set_last_run(str(model_spec), {k: v for k, v in kwargs.items() if k != "model_spec"})
            if bool(body.get("sync", False)):
                try:
                    st = self.runtime.load_model(**kwargs)
                    self._send_json(200, st)
                except Exception as exc:
                    self._send_error_json(500, str(exc), "load_error")
            else:
                started = self.runtime.load_model_async(**kwargs)
                if started:
                    self._send_json(202, self.runtime.status())
                else:
                    self._send_error_json(
                        409,
                        f"Already loading {self.runtime.model_id or 'a model'}. Wait for it to finish or click Cancel Load first.",
                        "conflict",
                    )
            return

        if path == "/api/plan":
            model_spec = body.get("model") or body.get("path")
            if not model_spec:
                self._send_error_json(400, "Missing 'model' field")
                return
            try:
                res = self.runtime.plan_model(
                    model_spec=str(model_spec),
                    goal=str(body.get("goal", "speed")),
                    context=int(body["context"]) if body.get("context") is not None else None,
                    headroom=str(body.get("headroom", "shared")),
                    overrides=body.get("config") if isinstance(body.get("config"), dict) else None,
                )
                self._send_json(200, res)
            except FileNotFoundError as exc:
                self._send_error_json(404, str(exc), "not_found_error")
            except Exception as exc:
                self._send_error_json(400, str(exc))
            return

        if path == "/api/presets":
            model_id = str(body.get("model_id") or body.get("model") or "")
            if not model_id or not isinstance(body.get("config"), dict):
                self._send_error_json(400, "Require 'model_id' and 'config'")
                return
            ent = self.runtime.config_store.save_profile(
                name=str(body.get("name") or f"{model_id}"),
                model_id=model_id,
                goal=str(body.get("goal") or "custom"),
                config=body["config"],
                measured=body.get("measured"),
            )
            self._send_json(200, {"profile": ent, "profiles": self.runtime.config_store.list_profiles()})
            return

        if path == "/api/benchmark":
            try:
                max_tok = int(body.get("max_tokens", 24))
                res = self.runtime.quick_benchmark(max_tokens=max_tok)
                self._send_json(200, res)
            except Exception as exc:
                self._send_error_json(503 if self.runtime.state != "ready" else 500, str(exc))
            return

        if path == "/v1/messages":
            self._handle_anthropic_messages(body)
            return

        if path in ("/v1/chat/completions", "/v1/completions"):
            is_chat = path == "/v1/chat/completions"
            self._handle_openai_generate(body, is_chat=is_chat)
            return

        self._send_error_json(404, f"Unknown endpoint {path}", "not_found_error")

    def _handle_openai_generate(self, body: dict, is_chat: bool):
        rt = self.runtime
        st = rt.status()
        if st["state"] != "ready":
            code = 503 if st["state"] in ("idle", "loading") else 500
            self._send_error_json(code, st["error"] or f"Engine not ready (state={st['state']})", "service_unavailable")
            return

        if is_chat:
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_error_json(400, "'messages' must be a non-empty list")
                return
            prompt: Any = messages
        else:
            p = body.get("prompt", "")
            prompt = p if isinstance(p, (str, list)) else str(p)

        stop_raw = body.get("stop")
        if isinstance(stop_raw, str):
            stop_strings = [stop_raw] if stop_raw else []
        elif isinstance(stop_raw, list):
            stop_strings = [str(s) for s in stop_raw if s]
        else:
            stop_strings = []

        raw_max = body.get("max_tokens") if body.get("max_tokens") is not None else body.get("max_completion_tokens")
        max_tokens = _parse_max_tokens(raw_max, default=4096)
        stream = bool(body.get("stream", False))
        reasoning_effort = body.get("reasoning_effort")
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}" if is_chat else f"cmpl-{uuid.uuid4().hex[:12]}"
        sp = _parse_sampling_fields(body)
        req = InferenceRequest(
            request_id=req_id,
            prompt=prompt,
            max_tokens=max_tokens,
            stream=stream,
            stop_strings=stop_strings,
            endpoint="/v1/chat/completions" if is_chat else "/v1/completions",
            reasoning_effort=str(reasoning_effort).lower() if reasoning_effort is not None else None,
            **sp,
        )

        try:
            rt.submit(req)
        except Exception as exc:
            self._send_error_json(503, str(exc), "service_unavailable")
            return

        model_name = st["model_id"] or "radan-model"
        created = int(time.time())

        if not stream:
            chunks: list[str] = []
            err: str | None = None
            while True:
                kind, val = req.token_queue.get()
                if kind == "delta":
                    chunks.append(val)
                elif kind == "error":
                    err = val
                    break
                elif kind == "done":
                    break
            if err is not None:
                self._send_error_json(500, err, "engine_error")
                return

            full_text = "".join(chunks)
            usage = {
                "prompt_tokens": req.prompt_tokens,
                "completion_tokens": req.completion_tokens,
                "total_tokens": req.prompt_tokens + req.completion_tokens,
            }
            x_radan = {
                "mode": st["mode"],
                "ttft_s": _finite(req.ttft_s),
                "decode_s": _finite(req.decode_s),
                "tokens_per_s": _finite(req.tokens_per_s),
                "accept_rate": None if req.accept_rate is None else _finite(req.accept_rate),
                "prefix_hit_tokens": req.prefix_hit_tokens,
                "lookup_drafted": req.lookup_drafted,
                "lookup_accepted": req.lookup_accepted,
                "recovery_action": req.recovery_action,
                "context_trimmed_turns": req.context_trimmed_turns,
                "slot": req.slot_id,
                "prompt_tokens": req.prompt_tokens,
                "completion_tokens": req.completion_tokens,
                "vram_used_gb": (st.get("vram") or {}).get("used_gb", 0.0),
            }
            if is_chat:
                resp = {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": full_text},
                            "finish_reason": req.finish_reason,
                        }
                    ],
                    "usage": usage,
                    "x_radan": x_radan,
                }
            else:
                resp = {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "text": full_text, "finish_reason": req.finish_reason}],
                    "usage": usage,
                    "x_radan": x_radan,
                }
            self._send_json(200, resp)
            return

        # SSE streaming
        try:
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        except OSError:
            pass
        self.send_response(200)
        self._send_cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def _emit_sse(obj: Any):
            line = (
                f"data: {json.dumps(obj, ensure_ascii=False, allow_nan=False)}\n\n"
                if isinstance(obj, dict)
                else f"data: {obj}\n\n"
            )
            self.wfile.write(line.encode("utf-8"))
            self.wfile.flush()

        last_tel_ts = 0.0
        last_tel_tok = 0

        try:
            if is_chat:
                _emit_sse({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                })

            while True:
                try:
                    kind, val = req.token_queue.get(timeout=2.0)
                except queue.Empty:
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                    continue
                if kind == "delta":
                    if not val:
                        continue
                    now_t = time.perf_counter()
                    live_meta = None
                    if (now_t - last_tel_ts) >= 0.09 or (req.completion_tokens - last_tel_tok) >= 4:
                        last_tel_ts = now_t
                        last_tel_tok = req.completion_tokens
                        dec_el = max(1e-6, now_t - getattr(req, "_decode_start_ts", req.created_ts))
                        live_tps = _finite(req.tokens_per_s)
                        if live_tps <= 0.0 and req.completion_tokens > 0:
                            live_tps = round(max(1, req.completion_tokens - 1) / dec_el, 2)
                        live_meta = {
                            "mode": st["mode"],
                            "slot": req.slot_id,
                            "ttft_s": _finite(req.ttft_s),
                            "live_tps": live_tps,
                            "tokens_per_s": live_tps,
                            "completion_tokens": req.completion_tokens,
                            "prompt_tokens": req.prompt_tokens,
                            "elapsed_s": round(dec_el, 3),
                        }
                    if is_chat:
                        chunk_obj = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {"content": val}, "finish_reason": None}],
                        }
                    else:
                        chunk_obj = {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "text": val, "finish_reason": None}],
                        }
                    if live_meta is not None:
                        chunk_obj["x_radan"] = live_meta
                    _emit_sse(chunk_obj)
                elif kind == "error":
                    _emit_sse({"error": {"message": val, "type": "engine_error"}})
                    _emit_sse("[DONE]")
                    break
                elif kind == "done":
                    usage = {
                        "prompt_tokens": req.prompt_tokens,
                        "completion_tokens": req.completion_tokens,
                        "total_tokens": req.prompt_tokens + req.completion_tokens,
                    }
                    final_vram = (rt.status().get("vram") or {}).get("used_gb", 0.0)
                    x_radan = {
                        "mode": st["mode"],
                        "ttft_s": _finite(req.ttft_s),
                        "decode_s": _finite(req.decode_s),
                        "tokens_per_s": _finite(req.tokens_per_s),
                        "accept_rate": None if req.accept_rate is None else _finite(req.accept_rate),
                        "prefix_hit_tokens": req.prefix_hit_tokens,
                        "lookup_drafted": req.lookup_drafted,
                        "lookup_accepted": req.lookup_accepted,
                        "recovery_action": req.recovery_action,
                        "context_trimmed_turns": req.context_trimmed_turns,
                        "slot": req.slot_id,
                        "prompt_tokens": req.prompt_tokens,
                        "completion_tokens": req.completion_tokens,
                        "vram_used_gb": _finite(final_vram),
                    }
                    if is_chat:
                        final_obj = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": req.finish_reason}],
                            "usage": usage,
                            "x_radan": x_radan,
                        }
                    else:
                        final_obj = {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "text": "", "finish_reason": req.finish_reason}],
                            "usage": usage,
                            "x_radan": x_radan,
                        }
                    _emit_sse(final_obj)
                    _emit_sse("[DONE]")
                    break
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            req.stop_event.set()
        finally:
            self.close_connection = True

    def _handle_anthropic_messages(self, body: dict):
        rt = self.runtime
        st = rt.status()
        if st["state"] != "ready":
            code = 503 if st["state"] in ("idle", "loading") else 500
            self._send_error_json(code, st["error"] or f"Engine not ready (state={st['state']})", "service_unavailable")
            return

        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_error_json(400, "'messages' must be a non-empty list")
            return

        full_msgs: list[dict] = []
        sys_raw = body.get("system")
        if isinstance(sys_raw, str) and sys_raw.strip():
            full_msgs.append({"role": "system", "content": sys_raw})
        elif isinstance(sys_raw, list):
            sys_txt = "".join(c.get("text", "") for c in sys_raw if isinstance(c, dict) and c.get("type", "text") == "text")
            if sys_txt.strip():
                full_msgs.append({"role": "system", "content": sys_txt})
        full_msgs.extend(messages)

        stop_raw = body.get("stop_sequences") or []
        stop_strings = [str(s) for s in stop_raw if s] if isinstance(stop_raw, list) else []
        max_tokens = _parse_max_tokens(body.get("max_tokens"), default=4096)
        stream = bool(body.get("stream", False))

        thinking = body.get("thinking")
        effort: str | None = None
        sp = _parse_sampling_fields(body)
        if isinstance(thinking, dict):
            ttype = str(thinking.get("type", "")).lower()
            effort = "off" if ttype == "disabled" else ("high" if ttype == "enabled" else None)
            if thinking.get("budget_tokens") is not None and sp["max_thinking_tokens"] == 0:
                try:
                    sp["max_thinking_tokens"] = max(0, int(thinking["budget_tokens"]))
                except (TypeError, ValueError):
                    pass

        req_id = f"msg_{uuid.uuid4().hex[:14]}"
        req = InferenceRequest(
            request_id=req_id,
            prompt=full_msgs,
            max_tokens=max_tokens,
            stream=stream,
            stop_strings=stop_strings,
            endpoint="/v1/messages",
            reasoning_effort=effort,
            **sp,
        )
        try:
            rt.submit(req)
        except Exception as exc:
            self._send_error_json(503, str(exc), "service_unavailable")
            return

        model_name = st["model_id"] or str(body.get("model") or "radan-model")

        if not stream:
            chunks: list[str] = []
            err: str | None = None
            while True:
                kind, val = req.token_queue.get()
                if kind == "delta":
                    chunks.append(val)
                elif kind == "error":
                    err = val
                    break
                elif kind == "done":
                    break
            if err is not None:
                self._send_error_json(500, err, "engine_error")
                return
            stop_reason = "max_tokens" if req.finish_reason == "length" else "end_turn"
            resp = {
                "id": req_id,
                "type": "message",
                "role": "assistant",
                "model": model_name,
                "content": [{"type": "text", "text": "".join(chunks)}],
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {"input_tokens": req.prompt_tokens, "output_tokens": req.completion_tokens},
                "x_radan": {
                    "mode": st["mode"],
                    "ttft_s": req.ttft_s,
                    "tokens_per_s": req.tokens_per_s,
                    "slot": req.slot_id,
                },
            }
            self._send_json(200, resp)
            return

        try:
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        except OSError:
            pass
        self.send_response(200)
        self._send_cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def _emit_ev(ev_name: str, obj: dict):
            payload = f"event: {ev_name}\ndata: {json.dumps(obj, ensure_ascii=False, allow_nan=False)}\n\n"
            self.wfile.write(payload.encode("utf-8"))
            self.wfile.flush()

        try:
            _emit_ev("message_start", {
                "type": "message_start",
                "message": {
                    "id": req_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model_name,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": req.prompt_tokens, "output_tokens": 0},
                },
            })
            _emit_ev("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})

            while True:
                try:
                    kind, val = req.token_queue.get(timeout=2.0)
                except queue.Empty:
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                    continue
                if kind == "delta":
                    if not val:
                        continue
                    _emit_ev("content_block_delta", {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": val},
                    })
                elif kind == "error":
                    _emit_ev("error", {"type": "error", "error": {"type": "api_error", "message": val}})
                    break
                elif kind == "done":
                    stop_reason = "max_tokens" if req.finish_reason == "length" else "end_turn"
                    _emit_ev("content_block_stop", {"type": "content_block_stop", "index": 0})
                    _emit_ev("message_delta", {
                        "type": "message_delta",
                        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                        "usage": {"output_tokens": req.completion_tokens},
                    })
                    _emit_ev("message_stop", {"type": "message_stop"})
                    break
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            req.stop_event.set()
        finally:
            self.close_connection = True


class RadanHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        import sys

        _, exc, _ = sys.exc_info()
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, OSError)):
            return
        super().handle_error(request, client_address)

    def __init__(self, server_address: tuple[str, int], runtime: ServingRuntime):
        self.runtime = runtime
        super().__init__(server_address, _RadanRequestHandler)
        host, port = self.server_address[:2]
        urls = [f"http://127.0.0.1:{port}"]
        if host in ("0.0.0.0", "::", ""):
            for ip in detect_lan_ips():
                urls.append(f"http://{ip}:{port}")
        elif host not in ("127.0.0.1", "localhost"):
            urls.append(f"http://{host}:{port}")
        runtime.server_urls = urls
