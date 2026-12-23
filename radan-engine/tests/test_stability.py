"""Tests for Radan Engine long-session stability, sampling, context hygiene, and recovery watchdog."""

from __future__ import annotations

import threading
import time
import urllib.request
import json
from types import SimpleNamespace

import pytest
import torch

from radan_engine.stability import (
    GenerationWatchdog,
    SamplingConfig,
    detect_think_sequences,
    fit_messages_to_context,
    init_seen_counts,
    sanitize_messages_for_prompt,
    strip_thinking_text,
)
from radan_engine.server import RadanHTTPServer, ServingRuntime, _encode_messages_with_tokenizer


def test_strip_thinking_and_sanitize_messages():
    assert strip_thinking_text("<think>long chain of thought</think>\nFinal answer.") == "Final answer."
    assert strip_thinking_text("implicit open thought</think>\nClean answer.") == "Clean answer."
    assert strip_thinking_text("Good reply\n\n> _Error: Connection dropped_") == "Good reply"
    assert strip_thinking_text("Partial answer\n<think>unclosed tail") == "Partial answer"

    msgs = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
        {"role": "assistant", "content": "<think>secret loop loop loop</think>\nHello there!"},
        {"role": "user", "content": "Next question"},
    ]
    out = sanitize_messages_for_prompt(msgs, strip_prior_thinking=True)
    assert out[1]["content"] == "Hi"
    assert out[2]["content"] == "Hello there!"
    assert "<think>" not in out[2]["content"]


def test_fit_messages_to_context_drops_middle_turns_and_clamps_giant_prompt():
    def _enc(ms: list[dict]) -> torch.Tensor:
        total = sum(len(m["content"]) for m in ms)
        return torch.arange(total, dtype=torch.long)

    msgs = [
        {"role": "system", "content": "S" * 10},
        {"role": "user", "content": "U1" * 20},
        {"role": "assistant", "content": "A1" * 20},
        {"role": "user", "content": "U2" * 20},
        {"role": "assistant", "content": "A2" * 20},
        {"role": "user", "content": "FINAL" * 4},
    ]
    ids, dropped = fit_messages_to_context(msgs, _enc, max_context=100, min_gen_reserve=20)
    assert ids.shape[0] <= 80
    assert dropped >= 2

    huge = [{"role": "user", "content": "X" * 500}]
    ids2, dropped2 = fit_messages_to_context(huge, _enc, max_context=120, min_gen_reserve=20)
    assert ids2.shape[0] <= 100
    assert dropped2 >= 1


def test_sampling_config_greedy_penalties_and_determinism():
    logits = torch.tensor([0.5, 4.0, 3.8, 1.0, -2.0])
    greedy = SamplingConfig()
    assert greedy.is_greedy_unpenalized
    assert greedy.sample_token(logits) == 1

    # Repetition penalty flips token 1 behind token 2 deterministically even at temp=0
    rep = SamplingConfig(temperature=0.0, repetition_penalty=1.5)
    assert not rep.is_greedy_unpenalized
    assert rep.sample_token(logits, seen_counts={1: 1}) == 2

    # Presence penalty flips token 1 behind token 2
    pres = SamplingConfig(temperature=0.0, presence_penalty=1.0)
    assert pres.sample_token(logits, seen_counts={1: 1}) == 2

    # Seeded sampling with top_k / top_p / min_p is reproducible
    samp_a = SamplingConfig(temperature=0.9, top_p=0.9, min_p=0.05, top_k=3, seed=1234)
    samp_b = SamplingConfig(temperature=0.9, top_p=0.9, min_p=0.05, top_k=3, seed=1234)
    g_a = samp_a.make_generator(logits.device)
    g_b = samp_b.make_generator(logits.device)
    seq_a = [samp_a.sample_token(logits, generator=g_a) for _ in range(12)]
    seq_b = [samp_b.sample_token(logits, generator=g_b) for _ in range(12)]
    assert seq_a == seq_b
    assert all(tok in (1, 2, 3) for tok in seq_a)

    counts = init_seen_counts([1, 2, 1, 3, 1], window=4)
    assert counts == {1: 2, 2: 1, 3: 1}


def test_watchdog_loops_thinking_budget_gibberish_and_no_false_positives():
    OPEN = [900]
    CLOSE = [901]

    # 1. Normal diverse sequence (no false positives)
    wd = GenerationWatchdog(think_open_seq=OPEN, think_close_seq=CLOSE)
    ev = wd.feed(list(range(10, 220)))
    assert ev.action == "ok"

    # 2. Short degenerate repeat (`2.2.2.2...`) outside thinking -> abort
    wd_short = GenerationWatchdog()
    for _ in range(16):
        ev = wd_short.feed([42, 7])
        if ev.action != "ok":
            break
    assert ev.action == "abort"
    assert ev.reason == "loop_aborted"
    assert ev.trim_tokens > 0

    # 3. N-gram loop inside `<think>` -> close_think
    wd_think = GenerationWatchdog(in_thinking=False, think_open_seq=OPEN, think_close_seq=CLOSE)
    assert wd_think.feed(OPEN).action == "ok"
    ev = None
    for _ in range(4):
        ev = wd_think.feed([10, 11, 12, 13, 14])
        if ev.action != "ok":
            break
    assert ev is not None and ev.action == "close_think"
    assert ev.reason == "closed_thinking_loop"

    # 4. Thinking token budget exceeded -> close_think
    wd_budget = GenerationWatchdog(max_thinking_tokens=8, in_thinking=True, think_open_seq=OPEN, think_close_seq=CLOSE)
    ev = wd_budget.feed([1, 2, 3, 4, 5, 6, 7, 8, 9])
    assert ev.action == "close_think"
    assert ev.reason == "thinking_budget_closed"

    # 5. Post-think loop -> abort
    wd_post = GenerationWatchdog(in_thinking=True, think_open_seq=OPEN, think_close_seq=CLOSE)
    wd_post.feed([10, 11] + CLOSE)
    ev = None
    for _ in range(4):
        ev = wd_post.feed([50, 51, 52, 53])
        if ev.action != "ok":
            break
    assert ev is not None and ev.action == "abort"

    # 6. UTF-8 gibberish burst -> abort
    wd_gib = GenerationWatchdog()
    ev = wd_gib.feed([1, 2, 3], recent_text="\ufffd" * 20)
    assert ev.action == "abort"
    assert ev.reason == "gibberish_aborted"

    # 7. Diversity collapse -> abort
    wd_div = GenerationWatchdog(diversity_window=64, min_unique_tokens=3, short_repeat_threshold=100, max_ngram_repeats=100)
    pattern = [1, 2, 3, 1, 1, 2, 3, 2, 3, 1, 2, 2, 3, 3, 1, 2] * 4
    ev = wd_div.feed(pattern)
    assert ev.action == "abort"


class _FakeThinkTokenizer:
    def __init__(self):
        self.eos_token_id = 999
        self._s2i = {"<think>": 900, "</think>": 901, "\n": 902, "ok": 10, "loop": 11, "end": 12, "ans": 13, "word": 14}
        self._i2s = {v: k for k, v in self._s2i.items()}

    def __call__(self, text, add_special_tokens=False):
        if text == "<think>":
            return {"input_ids": [900]}
        if text == "</think>":
            return {"input_ids": [901]}
        if text == "\n</think>\n":
            return {"input_ids": [902, 901, 902]}
        ids = []
        for ch in text.split():
            ids.append(self._s2i.get(ch, 10 + (len(ch) % 5)))
        if not ids:
            ids = [10]
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(self._i2s.get(int(i), f"t{i}") for i in ids if not (skip_special_tokens and i == 999))


def test_serving_runtime_close_think_recovery_and_param_plumbing(tmp_path):
    calls: list[dict] = []
    tok = _FakeThinkTokenizer()

    class _FakeEng:
        tokenizer = tok

        def encode_messages(self, messages, reasoning_effort=None):
            return torch.tensor([900] if reasoning_effort == "high" else [10, 11], dtype=torch.long)

        def encode(self, prompt, chat=False):
            return torch.tensor([10, 11], dtype=torch.long)

        def generate(self, ids, max_new_tokens=64, stop_at_eos=True, on_tokens=None, stop_event=None, sampling=None):
            calls.append({"ids": list(ids), "sampling": sampling})
            if len(calls) == 1:
                # Pass 1: loop inside <think> until watchdog triggers close_think
                seq = [10, 11, 12, 14] * 10
                out = []
                for t in seq:
                    if stop_event is not None and stop_event.is_set():
                        break
                    out.append(t)
                    if on_tokens:
                        on_tokens([t])
                return SimpleNamespace(tokens=out, text="", tokens_per_s=100.0, accept_rate=None, info={"decode_ms": 50.0})
            # Pass 2: after \n</think>\n injection, emit clean final answer
            out = [13, 10, 999]
            if on_tokens:
                on_tokens(out)
            return SimpleNamespace(tokens=out, text="ans ok", tokens_per_s=120.0, accept_rate=None, info={"decode_ms": 25.0})

    mdir = tmp_path / "fake-model"
    mdir.mkdir()

    def _factory(model_spec, **_kw):
        return {
            "mode": "single",
            "engine": _FakeEng(),
            "tokenizer": tok,
            "family": "qwen4_moe",
            "kv_mode": "bf16",
            "max_context": 2048,
            "batch_size": 1,
            "tri_budget": 1024,
        }

    rt = ServingRuntime(models_dir=tmp_path, backend_factory=_factory)
    rt.load_model(str(mdir), mode="single", max_context=2048)
    srv = RadanHTTPServer(("127.0.0.1", 0), rt)
    port = srv.server_address[1]
    url = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        req = urllib.request.Request(
            f"{url}/v1/chat/completions",
            data=json.dumps({
                "model": "fake-model",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.6,
                "repetition_penalty": 1.1,
                "presence_penalty": 0.2,
                "max_thinking_tokens": 50,
                "reasoning_effort": "high",
                "max_tokens": 128,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert len(calls) == 2, f"Expected two-pass close_think recovery, got {len(calls)} calls"
        assert calls[0]["sampling"].temperature == pytest.approx(0.6)
        assert calls[0]["sampling"].repetition_penalty == pytest.approx(1.1)
        assert calls[0]["sampling"].presence_penalty == pytest.approx(0.2)
        assert body["x_radan"]["recovery_action"] == "closed_thinking_loop"
        assert "</think>" in body["choices"][0]["message"]["content"]
        assert "ans" in body["choices"][0]["message"]["content"]
    finally:
        srv.shutdown()
        srv.server_close()
        rt.unload_model()


def test_mistral5_stop_tokens_and_sampling_and_detect_think():
    from test_mistral5 import _build_synthetic_mistral5

    tok = _FakeThinkTokenizer()
    assert detect_think_sequences(tok) == ([900], [901], [902, 901, 902])

    dec = _build_synthetic_mistral5(device=("cuda" if torch.cuda.is_available() else "cpu"), slots_per_layer=None, idx_topk=4, seed=21)
    prompt = [5, 12, 33, 47]
    s1 = SamplingConfig(temperature=0.8, top_p=0.9, repetition_penalty=1.1, seed=77)
    s2 = SamplingConfig(temperature=0.8, top_p=0.9, repetition_penalty=1.1, seed=77)
    out1 = dec.generate(prompt, max_new_tokens=12, sampling=s1, use_cuda_graphs=False)
    out2 = dec.generate(prompt, max_new_tokens=12, sampling=s2, use_cuda_graphs=False)
    assert out1 == out2
    assert len(out1) == 12

    # Ensure _encode_messages_with_tokenizer strips prior <think>
    class _TmplTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return "\n".join(f"{m['role']}:{m['content']}" for m in msgs)

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1, 2, 3] if "<think>" not in text else [9, 9, 9]}

    t_ids = _encode_messages_with_tokenizer(
        _TmplTok(),
        [{"role": "assistant", "content": "<think>junk</think>Answer"}, {"role": "user", "content": "next"}],
    )
    assert t_ids.tolist() == [1, 2, 3]


def test_engine_fixed_capacity_fit_does_not_crash():
    from radan_engine.engine import Engine

    eng = object.__new__(Engine)
    eng.dec = SimpleNamespace(max_len=4096)
    eng.family = "muse_glimmer"
    eng.kv_mode = "int8"
    eng.k = 15
    # Must return cleanly instead of raising AttributeError: set_max_len
    eng._fit(4096 + 200)
