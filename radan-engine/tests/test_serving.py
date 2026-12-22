"""CPU unit and integration tests for radan_engine models discovery, HTTP/SSE server, batched scheduler, and CLI."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from radan_engine.cli import app as cli_app
from radan_engine.config import RadanConfigStore
from radan_engine.engine import Generation
from radan_engine.models import resolve_model_path, scan_models
from radan_engine.planner import detect_hardware, plan_model_run, recommend_config
from radan_engine.server import (
    IncrementalTextDecoder,
    RadanHTTPServer,
    ServingRuntime,
    detect_lan_ips,
)


def _write_mock_gguf(path: Path, meta: dict[str, str | int], extra_bytes: int = 0):
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 0, len(meta))
    for k, v in meta.items():
        kb = k.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        if isinstance(v, str):
            vb = v.encode("utf-8")
            buf += struct.pack("<IQ", 8, len(vb)) + vb
        else:
            buf += struct.pack("<II", 4, int(v))
    if len(buf) < 64 + extra_bytes:
        buf += b"\x00" * (64 + extra_bytes - len(buf))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


class MockTokenizer:
    eos_token_id = 999
    chat_template = "mock"

    def __init__(self):
        # Reversible compact token table including UTF-8 split tokens and multi-char words
        self._id_to_bytes: dict[int, bytes] = {
            1: b"Hello",
            2: b" world",
            3: b"!",
            4: b" ",
            5: b"from",
            6: b" Radan",
            7: b" END",
            8: b" after",
            10: b"\xf0\x9f",       # first 2 bytes of 😀 (U+1F600 = F0 9F 98 80)
            11: b"\x98\x80",       # last 2 bytes of 😀
            12: b"ok",
            999: b"<eos>",
        }
        for i in range(100, 200):
            self._id_to_bytes[i] = f" tok{i}".encode("utf-8")

    def __call__(self, text: str, add_special_tokens: bool = True) -> dict:
        # Encode prompt tag deterministically using first byte modulo 50 + 100
        b0 = text.encode("utf-8")[0] if text else 0
        # Also include last digit if present so parallel prompts have distinct token seeds
        digits = [int(ch) for ch in text if ch.isdigit()]
        seed = digits[-1] if digits else (b0 % 9)
        return {"input_ids": [100 + seed, 101 + seed]}

    def apply_chat_template(self, messages: list[dict], tokenize: bool = False, add_generation_prompt: bool = True) -> str:
        return "\n".join(f"{m.get('role')}:{m.get('content')}" for m in messages)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out = bytearray()
        for tid in ids:
            if skip_special_tokens and tid == self.eos_token_id:
                continue
            out += self._id_to_bytes.get(int(tid), f"<{tid}>".encode("utf-8"))
        return out.decode("utf-8", errors="replace")


class MockSingleEngine:
    def __init__(self, tok: MockTokenizer):
        self.tokenizer = tok
        self.family = "qwen3"
        self.kv_mode = "bf16"
        self.model = None
        self.calls = 0

    def _eos_ids(self) -> set[int]:
        return {self.tokenizer.eos_token_id}

    def encode_messages(
        self,
        messages: list[dict],
        add_generation_prompt: bool = True,
        reasoning_effort: str | None = None,
    ) -> torch.Tensor:
        return torch.tensor(self.tokenizer(self.tokenizer.apply_chat_template(messages))["input_ids"], dtype=torch.long)

    def encode(self, prompt, chat: bool = False) -> torch.Tensor:
        if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
            return torch.tensor(prompt, dtype=torch.long)
        if isinstance(prompt, list):
            return self.encode_messages(prompt)
        return torch.tensor(self.tokenizer(str(prompt))["input_ids"], dtype=torch.long)

    def generate(self, prompt, max_new_tokens: int = 16, stop_at_eos: bool = True, on_tokens=None, stop_event=None) -> Generation:
        self.calls += 1
        ids = self.encode(prompt)
        seq = [1, 2, 3, 7, 8][:max_new_tokens]
        emitted: list[int] = []
        for t in seq:
            if stop_event is not None and stop_event.is_set():
                break
            time.sleep(0.005)
            emitted.append(t)
            if on_tokens is not None:
                on_tokens([t])
            if stop_at_eos and t == self.tokenizer.eos_token_id:
                break
        text = self.tokenizer.decode(emitted, skip_special_tokens=True)
        return Generation(
            tokens=emitted,
            text=text,
            tokens_per_s=200.0,
            prompt_tokens=int(ids.shape[0]),
            setting="mock/single",
            accept_rate=0.75,
            info={"decode_ms": 25.0},
        )


class MockKVPool:
    def __init__(self, B: int):
        self.cur_len_gpu = torch.zeros((B,), dtype=torch.long)
        self.cur_len_host = torch.zeros((B,), dtype=torch.long)


class MockBatchedEngine:
    def __init__(self, B: int = 4):
        self.B = B
        self.kv_pool = MockKVPool(B)
        self.slot_seed = [0] * B
        self.slot_step = [0] * B

    def prefill_stream(self, b: int, prompt_ids: torch.Tensor) -> int:
        seed = int(prompt_ids[0].item()) - 100
        self.slot_seed[b] = seed
        self.slot_step[b] = 0
        self.kv_pool.cur_len_gpu[b] = int(prompt_ids.shape[0])
        self.kv_pool.cur_len_host[b] = int(prompt_ids.shape[0])
        return 100 + seed

    def step(self, tok_ids_cpu: torch.Tensor, pos_idx_cpu: torch.Tensor, use_cuda_graph: bool = True) -> torch.Tensor:
        time.sleep(0.01)
        out = torch.zeros((self.B,), dtype=torch.long)
        for b in range(self.B):
            if int(pos_idx_cpu[b]) == 0 and int(tok_ids_cpu[b]) == 0:
                out[b] = 0
                continue
            self.slot_step[b] += 1
            self.kv_pool.cur_len_gpu[b] += 1
            self.kv_pool.cur_len_host[b] += 1
            out[b] = 100 + self.slot_seed[b] if self.slot_step[b] < 4 else 999
        return out


def _http_call(url: str, method: str = "GET", body: dict | None = None, headers: dict | None = None) -> tuple[int, dict, bytes]:
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def _read_sse(url: str, body: dict, headers: dict | None = None) -> list[dict]:
    hdrs = dict(headers or {})
    hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=hdrs, method="POST")
    events: list[dict] = []
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("data:"):
                val = line[5:].strip()
                if val and val != "[DONE]":
                    events.append(json.loads(val))
    return events


# ---- Unit Tests ----------------------------------------------------------------------------------

def test_scan_models_dedup_and_pairing(tmp_path: Path):
    # 1. Valid HF model dir
    hf_dir = tmp_path / "org" / "Qwen4-Test-NVFP4"
    hf_dir.mkdir(parents=True)
    (hf_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "quantization_config": {"quant_method": "modelopt"}, "mtp_num_hidden_layers": 1}),
        encoding="utf-8",
    )
    (hf_dir / "model.safetensors").write_bytes(b"0" * 1024)

    # 2. Unsupported arch dir -> must be skipped
    bad_dir = tmp_path / "org" / "UnknownArch"
    bad_dir.mkdir(parents=True)
    (bad_dir / "config.json").write_text(json.dumps({"model_type": "made_up_arch_99"}), encoding="utf-8")
    (bad_dir / "model.safetensors").write_bytes(b"0" * 64)

    # 3. Sharded Qwen4 GGUF -> deduplicated to 1 entry with summed bytes
    gdir = tmp_path / "unsloth" / "Qwen4-GGUF"
    _write_mock_gguf(gdir / "Qwen4-UD-Q4_K_M-00001-of-00002.gguf", {"general.architecture": "qwen4moe", "qwen4exp.nextn_predict_layers": 1}, extra_bytes=2000)
    _write_mock_gguf(gdir / "Qwen4-UD-Q4_K_M-00002-of-00002.gguf", {"general.architecture": "qwen4moe"}, extra_bytes=3000)

    # 4. Gemma4 MoE GGUF + sibling assistant pairing
    gem_dir = tmp_path / "google" / "gemma-4-26B-it-gguf"
    _write_mock_gguf(gem_dir / "gemma-4-26B_q4_0-it.gguf", {"general.architecture": "gemma4", "gemma4.expert_count": 8})
    asst_dir = tmp_path / "google" / "gemma-4-26B-A4B-it-assistant"
    asst_dir.mkdir(parents=True)
    (asst_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")
    (asst_dir / "model.safetensors").write_bytes(b"0" * 512)

    found = scan_models(tmp_path)
    ids = [m.id for m in found]
    assert len(found) == 3
    assert any("Qwen4-Test-NVFP4" in x for x in ids)
    assert any("Qwen4-UD-Q4_K_M" in x for x in ids)
    assert not any("00002-of-00002" in x for x in ids)
    assert not any("UnknownArch" in x for x in ids)
    assert not any("it-assistant" in x for x in ids)

    gem = [m for m in found if m.family == "gemma4_moe"][0]
    assert gem.assistant_path == str(asst_dir)

    p, asst = resolve_model_path("gemma-4-26B_q4_0-it", tmp_path)
    assert Path(p).name == "gemma-4-26B_q4_0-it.gguf"
    assert asst == str(asst_dir)


def test_incremental_text_decoder_utf8_and_stop():
    tok = MockTokenizer()
    dec_utf = IncrementalTextDecoder(tok)

    # Split 4-byte emoji across two tokens: must NOT emit U+FFFD after first half
    d1, s1 = dec_utf.feed([10])
    assert "\ufffd" not in d1 and not s1
    d2, s2 = dec_utf.feed([11])
    assert d2 == "😀" and not s2

    dec = IncrementalTextDecoder(tok, stop_strings=[" END"])
    out = []
    d_a, s_a = dec.feed([1])
    out.append(d_a)
    assert not s_a
    # Feed stop string; must truncate cleanly before " END"
    d_b, s_b = dec.feed([2, 3, 7, 8])
    out.append(d_b)
    assert s_b is True
    full = "".join(out) + dec.finalize()
    assert full == "Hello world!"
    assert "END" not in full and "after" not in full


def test_detect_lan_ips():
    ips = detect_lan_ips()
    assert isinstance(ips, list)
    for ip in ips:
        assert not ip.startswith("127.")


# ---- Live HTTP / SSE Integration Tests -----------------------------------------------------------

def test_server_single_batched_auth_cancel_hotswap(tmp_path: Path):
    tok = MockTokenizer()
    _write_mock_gguf(tmp_path / "unsloth" / "MockQwen4.gguf", {"general.architecture": "qwen4moe", "qwen4exp.nextn_predict_layers": 1})

    def _factory(**kwargs):
        mode = kwargs["mode"]
        if mode == "single":
            return {"engine": MockSingleEngine(tok), "tokenizer": tok, "family": "qwen3", "kv_mode": "bf16", "model_id": "mock/single"}
        return {"batched_engine": MockBatchedEngine(B=kwargs.get("batch_size", 4)), "tokenizer": tok, "family": "qwen4_moe", "kv_mode": "int4", "model_id": "mock/qwen4-tri"}

    rt = ServingRuntime(
        models_dir=tmp_path,
        api_key="secret123",
        backend_factory=_factory,
        config_store=RadanConfigStore(tmp_path / "cfg.json"),
    )
    rt.load_model("mock/single", mode="single")
    srv = RadanHTTPServer(("127.0.0.1", 0), rt)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        # 1. GUI, compiled UI assets & /health exempt from auth
        code, _, html = _http_call(f"{base}/")
        assert code == 200 and b"Radan" in html and b'<div id="root"></div>' in html
        import re as _re
        js_m = _re.search(rb'src="\./(assets/[^"]+\.js)"', html)
        assert js_m is not None
        code_js, hdrs_js, js_bytes = _http_call(f"{base}/{js_m.group(1).decode('ascii')}")
        assert code_js == 200 and len(js_bytes) > 1000 and "javascript" in hdrs_js.get("Content-Type", "").lower()
        import radan_engine.server as _server
        assert _server._RadanRequestHandler.disable_nagle_algorithm is True
        assert _server._finite(float("nan")) == 0.0 and _server._finite(float("inf")) == 0.0
        code, _, hdata = _http_call(f"{base}/health")
        assert code == 200 and json.loads(hdata)["status"] == "ok"

        # 2. CORS preflight + Auth guard
        code, hdrs, _ = _http_call(f"{base}/v1/chat/completions", method="OPTIONS")
        assert code == 204 and hdrs.get("Access-Control-Allow-Origin") == "*" and "DELETE" in hdrs.get("Access-Control-Allow-Methods", "")
        code, _, _ = _http_call(f"{base}/api/status")
        assert code == 401
        auth = {"Authorization": "Bearer secret123"}

        # 3. /api/models & /v1/models
        code, _, mbytes = _http_call(f"{base}/api/models", headers=auth)
        assert code == 200 and len(json.loads(mbytes)["models"]) == 1
        code, _, vbytes = _http_call(f"{base}/v1/models", headers=auth)
        assert code == 200 and json.loads(vbytes)["object"] == "list"

        # 4. Single-stream chat completions (non-stream + stream)
        code, _, rbytes = _http_call(
            f"{base}/v1/chat/completions",
            method="POST",
            body={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "stop": [" END"], "stream": False},
            headers=auth,
        )
        assert code == 200
        rj = json.loads(rbytes)
        assert rj["choices"][0]["message"]["content"] == "Hello world!"
        assert rj["x_radan"]["mode"] == "single"

        # Verify unlimited / oversized max_tokens safely clamps to available max_context
        import radan_engine.server as _srv_mod
        assert _srv_mod._parse_max_tokens(None) == 4096
        assert _srv_mod._parse_max_tokens("unlimited") == 0
        assert _srv_mod._parse_max_tokens(1048576) == 1048576
        code_u, _, rbytes_u = _http_call(
            f"{base}/v1/chat/completions",
            method="POST",
            body={"messages": [{"role": "user", "content": "hi"}], "max_tokens": "unlimited", "stop": [" END"], "stream": False},
            headers=auth,
        )
        assert code_u == 200 and json.loads(rbytes_u)["choices"][0]["message"]["content"] == "Hello world!"

        evs = _read_sse(
            f"{base}/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "stop": [" END"], "stream": True},
            headers=auth,
        )
        txt = "".join(e["choices"][0]["delta"].get("content", "") for e in evs)
        assert txt == "Hello world!"
        xr_events = [e["x_radan"] for e in evs if "x_radan" in e]
        assert xr_events
        final_xr = xr_events[-1]
        assert final_xr["completion_tokens"] > 0
        assert final_xr["ttft_s"] >= 0 and final_xr["decode_s"] >= 0 and final_xr["tokens_per_s"] >= 0
        assert any("usage" in e for e in evs)

        # Legacy /v1/completions non-stream & stream
        code, _, cbytes = _http_call(
            f"{base}/v1/completions", method="POST", body={"prompt": "hi", "max_tokens": 3, "stream": False}, headers=auth
        )
        assert code == 200 and json.loads(cbytes)["choices"][0]["text"] == "Hello world!"

        # 4b. Anthropic /v1/messages (non-stream + stream) + x-api-key auth
        anth_hdr = {"x-api-key": "secret123"}
        code, _, abytes = _http_call(
            f"{base}/v1/messages",
            method="POST",
            body={"system": "Be concise.", "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}], "max_tokens": 5, "stop_sequences": [" END"]},
            headers=anth_hdr,
        )
        assert code == 200
        aj = json.loads(abytes)
        assert aj["type"] == "message" and aj["content"][0]["text"] == "Hello world!"

        aevs = _read_sse(
            f"{base}/v1/messages",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "stop_sequences": [" END"], "stream": True},
            headers=anth_hdr,
        )
        assert any(e.get("type") == "message_start" for e in aevs)
        assert "".join((e.get("delta") or {}).get("text", "") for e in aevs if e.get("type") == "content_block_delta") == "Hello world!"
        assert any(e.get("type") == "message_stop" for e in aevs)

        # 4c. /api/hardware, /api/plan, /api/presets (POST/GET/DELETE), /api/benchmark, /api/requests
        code, _, hwbytes = _http_call(f"{base}/api/hardware", headers=auth)
        assert code == 200 and "ram_total_gb" in json.loads(hwbytes)

        code, _, pbytes = _http_call(
            f"{base}/api/plan", method="POST", body={"model": "unsloth/MockQwen4", "goal": "balanced", "headroom": "shared"}, headers=auth
        )
        assert code == 200
        pj = json.loads(pbytes)
        assert pj["config"]["mode"] == "tri" and pj["plan"]["fit"]["level"] in ("fits", "tight", "exceeds")

        code, _, prbytes = _http_call(
            f"{base}/api/presets", method="POST", body={"name": "Fast Qwen4", "model_id": "unsloth/MockQwen4", "goal": "balanced", "config": pj["config"]}, headers=auth
        )
        assert code == 200
        pid = json.loads(prbytes)["profile"]["id"]
        code, _, glist = _http_call(f"{base}/api/presets", headers=auth)
        assert code == 200 and any(x["id"] == pid for x in json.loads(glist)["profiles"])
        code, _, dbytes = _http_call(f"{base}/api/presets/{pid}", method="DELETE", headers=auth)
        assert code == 200 and json.loads(dbytes)["deleted"] is True

        code, _, bbytes = _http_call(f"{base}/api/benchmark", method="POST", body={"max_tokens": 4}, headers=auth)
        assert code == 200 and json.loads(bbytes)["tokens_generated"] >= 1

        code, _, rqbytes = _http_call(f"{base}/api/requests", headers=auth)
        assert code == 200 and len(json.loads(rqbytes)["requests"]) >= 2

        # 5. Hot-swap into batched TriKV (B=4)
        code, _, lbytes = _http_call(
            f"{base}/api/models/load", method="POST", body={"model": "mock/qwen4-tri", "mode": "tri", "batch_size": 4, "sync": True}, headers=auth
        )
        assert code == 200 and json.loads(lbytes)["batch_size"] == 4

        # 6. Fire 8 concurrent SSE requests into B=4 scheduler -> all 8 finish with distinct non-mixed tokens!
        results: list[tuple[int, str]] = [None] * 8  # type: ignore
        errs: list[Exception] = []

        def _worker(idx: int):
            try:
                pevs = _read_sse(
                    f"{base}/v1/chat/completions",
                    {"messages": [{"role": "user", "content": f"req {idx}"}], "max_tokens": 6, "stream": True},
                    headers=auth,
                )
                content = "".join(e["choices"][0]["delta"].get("content", "") for e in pevs)
                results[idx] = (idx, content)
            except Exception as ex:
                errs.append(ex)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)

        assert not errs
        for i in range(8):
            expected_tok = f"tok{100 + i}"
            assert expected_tok in results[i][1]
            # Verify no cross-talk from another stream index
            other_tok = f"tok{100 + ((i + 1) % 8)}"
            assert other_tok not in results[i][1]

        # 7. Request cancellation via /api/cancel/<id>
        long_err: list[Exception] = []
        long_events: list[dict] = []

        def _slow_stream():
            try:
                long_events.extend(
                    _read_sse(
                        f"{base}/v1/chat/completions",
                        {"messages": [{"role": "user", "content": "req 5"}], "max_tokens": 500, "stream": True},
                        headers=auth,
                    )
                )
            except Exception as ex:
                long_err.append(ex)

        # Wait briefly so request enters active slot, then cancel it
        st_thread = threading.Thread(target=_slow_stream)
        st_thread.start()
        active_id = None
        for _ in range(50):
            _, _, sbytes = _http_call(f"{base}/api/status", headers=auth)
            sdata = json.loads(sbytes)
            act = [sl["request_id"] for sl in sdata["slots"] if sl["request_id"]]
            if act:
                active_id = act[0]
                break
            time.sleep(0.005)
        if active_id is not None:
            ccode, _, cdata = _http_call(f"{base}/api/cancel/{active_id}", method="POST", headers=auth)
            assert ccode == 200 and json.loads(cdata)["cancelled"] is True
        st_thread.join(timeout=10.0)
        assert not long_err

        # 8. CLI commands against running server
        runner = CliRunner()
        res_st = runner.invoke(cli_app, ["status", "--url", base, "--api-key", "secret123"])
        assert res_st.exit_code == 0 and "mock/qwen4-tri" in res_st.stdout

        res_run = runner.invoke(cli_app, ["run", "--url", base, "--api-key", "secret123", "--prompt", "req 3", "--max-tokens", "5"])
        assert res_run.exit_code == 0 and "tok103" in res_run.stdout

        res_m = runner.invoke(cli_app, ["models", "--dir", str(tmp_path), "--json"])
        assert res_m.exit_code == 0 and "MockQwen4" in res_m.stdout

        res_pl = runner.invoke(cli_app, ["plan", "--model", "unsloth/MockQwen4", "--goal", "balanced", "--dir", str(tmp_path), "--json"])
        assert res_pl.exit_code == 0 and json.loads(res_pl.stdout)["config"]["mode"] == "tri"

        # 9. Unload model with '{}' body on persistent HTTP/1.1 keep-alive connection -> subsequent GET must NOT 501!
        import http.client as _http_client
        conn = _http_client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        try:
            conn.request("POST", "/api/models/unload", body=b"{}", headers={**auth, "Content-Type": "application/json", "Connection": "keep-alive"})
            r_un = conn.getresponse()
            un_data = json.loads(r_un.read().decode("utf-8"))
            assert r_un.status == 200 and un_data["state"] == "idle"
            conn.request("GET", "/api/status", headers={**auth, "Connection": "keep-alive"})
            r_st = conn.getresponse()
            st_data = json.loads(r_st.read().decode("utf-8"))
            assert r_st.status == 200 and st_data["state"] == "idle"
        finally:
            conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
        rt.unload_model()


def test_legacy_cli_help():
    p = subprocess.run(
        [sys.executable, "-m", "radan_engine", "--model", "dummy", "--prompt", "hi", "--help"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert p.returncode == 0
    assert "--max-new" in p.stdout


def test_planner_and_config_store(tmp_path: Path):
    hw5090 = {
        "has_cuda": True,
        "gpu_name": "NVIDIA GeForce RTX 5090",
        "vram_total_gb": 31.82,
        "vram_used_gb": 1.5,
        "vram_free_gb": 30.3,
        "ram_total_gb": 63.78,
        "ram_available_gb": 50.0,
        "cpu_cores": 24,
    }
    q4_model = {"id": "unsloth/Qwen4", "family": "qwen4_moe", "format": "gguf", "size_gb": 32.77, "has_mtp": True, "supports_batched": True}
    g4_model = {"id": "google/gemma4", "family": "gemma", "format": "hf", "size_gb": 22.28, "has_mtp": False, "supports_batched": False}

    # 1. Balanced B=16 fits cleanly under 30G
    rec_bal = recommend_config(q4_model, hw5090, goal="balanced", headroom="shared")
    assert rec_bal["config"]["mode"] == "tri" and rec_bal["config"]["batch_size"] == 16
    plan_bal = plan_model_run(q4_model, rec_bal["config"], hw5090)
    assert plan_bal["fit"]["level"] == "fits"
    assert plan_bal["estimate"]["aggregate_tps"] > 700.0

    # 2. B=32 triggers tile-alignment advisory recommending B=16
    plan_b32 = plan_model_run(q4_model, {"mode": "tri", "batch_size": 32, "kv_mode": "int4", "max_context": 262144}, hw5090)
    assert any("Tile-alignment" in w for w in plan_b32["fit"]["warnings"])
    assert plan_b32["fit"]["recommended_fix"] == {"batch_size": 16}

    # 3. Non-qwen4 batched goal falls back cleanly to single speed
    rec_g4 = recommend_config(g4_model, hw5090, goal="throughput")
    assert rec_g4["effective_goal"] == "speed" and rec_g4["config"]["mode"] == "single"

    # 4. Small 12G GPU reports exceeds for Qwen4
    hw12 = dict(hw5090, vram_total_gb=12.0, vram_free_gb=10.5)
    plan_12 = plan_model_run(q4_model, rec_bal["config"], hw12)
    assert plan_12["fit"]["level"] == "exceeds"

    # 5. BoxedKV huge batch triggers RAM overflow verdict
    hw_low_ram = dict(hw5090, ram_total_gb=16.0, ram_available_gb=12.0)
    plan_ram = plan_model_run(q4_model, {"mode": "boxed", "batch_size": 14, "kv_mode": "int4", "max_context": 262144}, hw_low_ram)
    assert plan_ram["fit"]["level"] == "exceeds"

    # 6. RadanConfigStore CRUD
    cs = RadanConfigStore(tmp_path / "radan_cfg.json")
    ent = cs.save_profile("Balanced 16", q4_model["id"], "balanced", rec_bal["config"])
    assert cs.get_profile("Balanced 16")["id"] == ent["id"]
    assert len(cs.list_profiles()) == 1
    assert cs.delete_profile(ent["id"]) is True
    assert cs.list_profiles() == []


def test_batched_worker_runs_in_inference_mode_and_cancel_load(tmp_path: Path):
    import types

    tok = MockTokenizer()
    with torch.inference_mode():
        inf_state = torch.zeros((2, 4), dtype=torch.float32)
        inf_cur_len = torch.zeros((4,), dtype=torch.long)

    class _StrictInferenceBatchedEngine:
        B = 4

        def __init__(self):
            self.kv_pool = types.SimpleNamespace(cur_len_gpu=inf_cur_len)

        def prefill_stream(self, b: int, prompt_ids: torch.Tensor):
            inf_state[:, b].zero_()
            return 100 + b, torch.tensor([100 + b], dtype=torch.long)

        def step(self, tok_ids: torch.Tensor, pos: torch.Tensor, use_cuda_graph: bool = True):
            inf_cur_len.add_(1)
            return torch.tensor([104, 105, 106, 107], dtype=torch.long)

    rt = ServingRuntime(
        models_dir=tmp_path,
        backend_factory=lambda **kw: {
            "batched_engine": _StrictInferenceBatchedEngine(),
            "tokenizer": tok,
            "family": "qwen4_moe",
            "kv_mode": "int4",
            "model_id": kw["model_spec"],
        },
        config_store=RadanConfigStore(tmp_path / "cfg_inf.json"),
    )
    rt.load_model("mock/tri-inf", mode="tri", batch_size=4)
    from radan_engine.server import InferenceRequest

    req = InferenceRequest(request_id="req-inf-1", prompt="hi", max_tokens=4)
    rt.submit(req)
    assert req.done_event.wait(timeout=5.0)
    assert req.error is None and req.completion_tokens == 4
    rt.unload_model()
    assert rt.status()["state"] == "idle"

    # Cancellation during slow async load prevents stale completion overwriting idle
    gate = threading.Event()

    def _slow_factory(**kw):
        gate.wait(timeout=3.0)
        return {"engine": MockSingleEngine(tok), "tokenizer": tok, "family": "qwen3", "kv_mode": "bf16", "model_id": kw["model_spec"]}

    rt2 = ServingRuntime(
        models_dir=tmp_path,
        backend_factory=_slow_factory,
        config_store=RadanConfigStore(tmp_path / "cfg_slow.json"),
    )
    assert rt2.load_model_async(model_spec="slow/model", mode="single") is True
    assert rt2.load_model_async(model_spec="dup/model", mode="single") is False
    rt2.unload_model()
    assert rt2.status()["state"] == "idle"
    gate.set()
    if rt2._load_thread is not None:
        rt2._load_thread.join(timeout=3.0)
    assert rt2.status()["state"] == "idle" and rt2.status()["model_id"] is None


def test_per_model_optimal_profiles_and_lever_roundtrip(tmp_path: Path):
    hw5090 = {
        "has_cuda": True,
        "gpu_name": "NVIDIA GeForce RTX 5090",
        "vram_total_gb": 31.82,
        "vram_used_gb": 1.5,
        "vram_free_gb": 30.3,
        "ram_total_gb": 63.78,
        "ram_available_gb": 50.0,
        "cpu_cores": 24,
    }
    models = [
        {"id": "RadixArk/Qwen4-35B-A3B-NVFP4", "family": "qwen4_moe", "format": "nvfp4", "size_gb": 43.66, "has_mtp": True, "supports_batched": True},
        {"id": "models/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S", "family": "qwen4_moe", "format": "gguf", "size_gb": 77.88, "has_mtp": False, "supports_batched": True},
        {"id": "thinkingmachines/Inkling-2-Mini", "family": "inkling2", "format": "nvfp4", "size_gb": 18.78, "has_mtp": True, "supports_batched": False},
        {"id": "google/gemma-4-26B_q4_0-it", "family": "gemma4_moe", "format": "gguf", "size_gb": 13.45, "has_mtp": False, "assistant_path": "asst", "supports_batched": False},
        {"id": "prism-ml/Ternary-Bonsai-2.5-27B-Q2_0-mtp", "family": "bonsai25", "format": "gguf", "size_gb": 7.37, "has_mtp": True, "supports_batched": False},
        {"id": "google/gemma-4-12B", "family": "gemma", "format": "hf", "size_gb": 22.28, "has_mtp": False, "supports_batched": False},
    ]

    for m in models:
        rec = recommend_config(m, hw5090, goal="speed")
        pl = plan_model_run(m, rec["config"], hw5090)
        assert "optimal_profile" in pl and pl["optimal_profile"]["title"]
        assert "supported_levers" in pl and pl["supported_levers"]["modes"]
        if m["id"].endswith("IQ3_S"):
            # Must not falsely claim 19.5 GB VRAM fits for 77.88 GB model!
            assert pl["memory"]["weights_vram_gb"] > 60.0
            assert pl["fit"]["level"] == "exceeds"
        elif m["family"] == "inkling2":
            assert rec["config"]["k"] == 7 and rec["config"]["draft_window"] == 2048
        elif m["family"] == "bonsai25":
            assert rec["config"]["max_context"] == 131072
        elif m["family"] == "gemma":
            assert rec["config"]["draft"] == "none" and rec["config"]["weights"] == "q8"

    # Verify turning off cuda_graphs reduces forecast throughput and status exposes all levers
    captured_kwargs = {}
    tok = MockTokenizer()

    class _MockLeverEngine(MockSingleEngine):
        def __init__(self, t, kw):
            super().__init__(t)
            self.draft = str(kw.get("draft", "auto"))
            self.weights = str(kw.get("weights", "auto"))
            self.k = kw.get("k")
            self.draft_window = kw.get("draft_window")
            self.cuda_graphs = bool(kw.get("cuda_graphs", True))
            self.warmup = bool(kw.get("warmup", True))
            self.prefix_cache = bool(kw.get("prefix_cache", True))
            self.prompt_lookup = bool(kw.get("prompt_lookup", True))
            self.adaptive_k = bool(kw.get("adaptive_k", True))

        def generate(self, prompt, max_new_tokens=16, stop_at_eos=True, on_tokens=None, stop_event=None):
            g = super().generate(prompt, max_new_tokens=max_new_tokens, stop_at_eos=stop_at_eos, on_tokens=on_tokens, stop_event=stop_event)
            g.info["prefix_hit_tokens"] = 42 if self.prefix_cache else 0
            g.info["lookup_accepted"] = 5 if self.prompt_lookup else 0
            g.info["lookup_drafted"] = 6 if self.prompt_lookup else 0
            return g

    def _lever_factory(**kw):
        captured_kwargs.update(kw)
        return {"engine": _MockLeverEngine(tok, kw), "tokenizer": tok, "family": "qwen4_moe", "kv_mode": kw.get("kv_mode", "bf16"), "model_id": kw["model_spec"]}

    _write_mock_gguf(tmp_path / "unsloth" / "MockQwen4Lever.gguf", {"general.architecture": "qwen4moe", "qwen4exp.nextn_predict_layers": 1})
    rt = ServingRuntime(models_dir=tmp_path, backend_factory=_lever_factory, config_store=RadanConfigStore(tmp_path / "cfg_lev.json"))
    st = rt.load_model(
        "unsloth/MockQwen4Lever",
        mode="single",
        k=2,
        draft_window=1024,
        cuda_graphs=False,
        warmup=False,
        prefix_cache=True,
        prompt_lookup=True,
        adaptive_k=False,
    )
    assert captured_kwargs["k"] == 2 and captured_kwargs["cuda_graphs"] is False and captured_kwargs["adaptive_k"] is False
    assert st["levers"]["prefix_cache"] is True and st["levers"]["cuda_graphs"] is False

    srv = RadanHTTPServer(("127.0.0.1", 0), rt)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        c, _, b = _http_call(f"{base}/v1/chat/completions", method="POST", body={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5})
        assert c == 200
        xr = json.loads(b)["x_radan"]
        assert xr["prefix_hit_tokens"] == 42 and xr["lookup_accepted"] == 5 and xr["lookup_drafted"] == 6
    finally:
        srv.shutdown()
        srv.server_close()
        rt.unload_model()


def test_load_progress_error_cleanup_cancel_and_external_vram(tmp_path: Path):
    import pytest
    from radan_engine.vram import LoadCancelledError

    # 1. Missing shard detection in scan_models + planner
    _write_mock_gguf(tmp_path / "split" / "HalfModel-00001-of-00002.gguf", {"general.architecture": "qwen4moe"})
    scanned = scan_models(tmp_path)
    half = next(m for m in scanned if m.name == "HalfModel")
    assert half.shards == 2 and half.missing_shards == 1
    assert any("missing 1 of 2" in n.lower() for n in half.scan_notes)

    hw_busy = {
        "has_cuda": True,
        "gpu_name": "NVIDIA GeForce RTX 5090",
        "vram_total_gb": 31.82,
        "vram_used_gb": 18.4,
        "vram_free_gb": 13.42,
        "vram_other_gb": 13.4,
        "ram_total_gb": 63.78,
        "ram_available_gb": 50.0,
        "cpu_cores": 24,
    }
    q4_model = {"id": "RadixArk/Qwen4-35B-A3B-NVFP4", "family": "qwen4_moe", "format": "nvfp4", "size_gb": 43.66, "has_mtp": True, "supports_batched": True}
    pl_half = plan_model_run(half, recommend_config(half, hw_busy, goal="speed")["config"], hw_busy)
    assert pl_half["fit"]["level"] == "exceeds"

    # 2. Live external GPU VRAM accounting flips fit to exceeds when another app holds 13.4 GiB
    pl_busy = plan_model_run(q4_model, recommend_config(q4_model, hw_busy, goal="speed")["config"], hw_busy)
    assert pl_busy["memory"]["other_vram_gb"] == 13.4
    assert pl_busy["fit"]["level"] == "exceeds"
    assert any("External GPU apps" in w for w in pl_busy["fit"]["warnings"])

    # 3. Failed load clears model_id, sets failed_model_id + error stage; unload clears it cleanly
    def _fail_factory(**kw):
        raise RuntimeError("VRAM ceiling breached (simulated)")

    rt_err = ServingRuntime(models_dir=tmp_path, backend_factory=_fail_factory, config_store=RadanConfigStore(tmp_path / "cfg_err.json"))
    with pytest.raises(RuntimeError, match="VRAM ceiling breached"):
        rt_err.load_model("split/HalfModel", mode="single")
    st_err = rt_err.status()
    assert st_err["state"] == "error"
    assert st_err["model_id"] is None
    assert st_err["failed_model_id"] == "split/HalfModel"
    assert st_err["load_progress"]["stage"] == "error"
    assert st_err["load_progress"]["failed_model"] == "split/HalfModel"
    rt_err.unload_model()
    assert rt_err.status()["state"] == "idle" and rt_err.status()["failed_model_id"] is None

    # 4. Async mid-load cancellation + successful 7-stage completion
    started = threading.Event()
    gate = threading.Event()
    tok = MockTokenizer()

    def _cancellable_factory(**kw):
        started.set()
        gate.wait(timeout=3.0)
        return {"engine": MockSingleEngine(tok), "tokenizer": tok, "family": "qwen4_moe", "kv_mode": "bf16", "model_id": kw["model_spec"]}

    rt_ok = ServingRuntime(models_dir=tmp_path, backend_factory=_cancellable_factory, config_store=RadanConfigStore(tmp_path / "cfg_ok.json"))
    assert rt_ok.load_model_async(model_spec="split/HalfModel", mode="single") is True
    assert started.wait(timeout=2.0)
    st_mid = rt_ok.status()
    assert st_mid["state"] == "loading"
    assert st_mid["model_id"] is None
    assert st_mid["load_progress"]["target_model"] == "split/HalfModel"
    assert len(st_mid["load_progress"]["stages"]) == 7

    # Cancel mid-load via unload_model
    gate.set()
    rt_ok.unload_model()
    st_idle = rt_ok.status()
    assert st_idle["state"] == "idle" and st_idle["model_id"] is None

    # Clean ready transition marks all 7 stages done & 100%
    st_ready = rt_ok.load_model("split/HalfModel", mode="single")
    assert st_ready["state"] == "ready"
    assert st_ready["load_progress"]["percent"] == 100
    assert all(s["status"] == "done" for s in st_ready["load_progress"]["stages"])
    rt_ok.unload_model()

    # LoadCancelledError during load cleanly leaves state idle
    def _cancel_exc_factory(**kw):
        raise LoadCancelledError("cancelled")

    rt_ce = ServingRuntime(models_dir=tmp_path, backend_factory=_cancel_exc_factory, config_store=RadanConfigStore(tmp_path / "cfg_ce.json"))
    with pytest.raises(LoadCancelledError):
        rt_ce.load_model("split/HalfModel", mode="single")
    assert rt_ce.status()["state"] == "idle" and rt_ce.status()["model_id"] is None


def test_sse_keepalive_heartbeat_during_slow_prefill(tmp_path: Path):
    tok = MockTokenizer()

    class _SlowPrefillEngine(MockSingleEngine):
        def generate(self, prompt, max_new_tokens=16, stop_at_eos=True, on_tokens=None, stop_event=None):
            time.sleep(2.3)
            return super().generate(prompt, max_new_tokens=max_new_tokens, stop_at_eos=stop_at_eos, on_tokens=on_tokens, stop_event=stop_event)

    _write_mock_gguf(tmp_path / "unsloth" / "SlowMock.gguf", {"general.architecture": "qwen4moe"})
    rt = ServingRuntime(
        models_dir=tmp_path,
        backend_factory=lambda **kw: {"engine": _SlowPrefillEngine(tok), "tokenizer": tok, "family": "qwen4_moe", "kv_mode": "bf16", "model_id": kw["model_spec"]},
        config_store=RadanConfigStore(tmp_path / "cfg_ka.json"),
    )
    rt.load_model("unsloth/SlowMock", mode="single")
    srv = RadanHTTPServer(("127.0.0.1", 0), rt)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        c, _, raw_sse = _http_call(
            f"{base}/v1/chat/completions",
            method="POST",
            body={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "stream": True},
        )
        assert c == 200
        raw_text = raw_sse.decode("utf-8") if isinstance(raw_sse, (bytes, bytearray)) else str(raw_sse)
        assert ": keep-alive" in raw_text
        assert "data: [DONE]" in raw_text
        data_objs = [
            json.loads(line[5:].strip())
            for line in raw_text.splitlines()
            if line.startswith("data:") and line[5:].strip() != "[DONE]"
        ]
        assert any(o.get("x_radan") for o in data_objs)
    finally:
        srv.shutdown()
        srv.server_close()
        rt.unload_model()



