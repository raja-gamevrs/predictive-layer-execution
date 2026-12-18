"""Typer + Rich CLI for radan_engine: serve, chat, run, models, status."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from radan_engine.config import RadanConfigStore
from radan_engine.models import resolve_model_path, scan_models
from radan_engine.planner import detect_hardware, plan_model_run, recommend_config
from radan_engine.server import IncrementalTextDecoder, RadanHTTPServer, ServingRuntime, detect_lan_ips

app = typer.Typer(
    name="radan",
    help="Radan Engine: exact, ultra-fast local & LAN LLM CLI, OpenAI server, and Web GUI.",
    no_args_is_help=True,
)
console = Console()


def _http_json(url: str, method: str = "GET", body: dict | None = None, api_key: str | None = None, timeout: float = 15.0) -> dict:
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _stream_remote_chat(
    base_url: str,
    messages: list[dict],
    max_tokens: int,
    model: str | None = None,
    api_key: str | None = None,
    stop: list[str] | None = None,
    on_delta=None,
) -> tuple[str, dict | None, dict | None]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict = {"messages": messages, "max_tokens": max_tokens, "stream": True}
    if model:
        payload["model"] = model
    if stop:
        payload["stop"] = stop
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")

    full_parts: list[str] = []
    x_radan: dict | None = None
    usage: dict | None = None

    with urllib.request.urlopen(req, timeout=300.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            ev = json.loads(data_str)
            if "error" in ev:
                raise RuntimeError(ev["error"].get("message", str(ev["error"])))
            choices = ev.get("choices") or []
            if choices:
                delta = (choices[0].get("delta") or {}).get("content")
                if delta:
                    full_parts.append(delta)
                    if on_delta is not None:
                        on_delta(delta)
            if "x_radan" in ev:
                x_radan = ev["x_radan"]
            if "usage" in ev:
                usage = ev["usage"]

    return "".join(full_parts), x_radan, usage


def _default_models_dir(models_dir: str | None) -> str:
    if models_dir:
        return models_dir
    return r"G:\models" if Path(r"G:\models").exists() else "."


@app.command("serve")
def cmd_serve(
    host: str = typer.Option("0.0.0.0", "--host", help="Bind address (0.0.0.0 for LAN access)."),
    port: int = typer.Option(8000, "--port", help="TCP port to listen on."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Initial model ID or path to load."),
    mode: str = typer.Option("single", "--mode", help="Serving mode: single | tri | boxed."),
    batch_size: int = typer.Option(16, "--batch-size", "-b", help="Concurrent slots for tri/boxed mode."),
    tri_budget: int = typer.Option(4096, "--tri-budget", help="TriAttention KV budget."),
    kv_mode: str = typer.Option("auto", "--kv-mode", help="KV quant: auto | bf16 | int8 | int4."),
    max_context: int = typer.Option(32768, "--max-context", help="Max context window."),
    draft: str = typer.Option("auto", "--draft", help="Single-stream draft mode: auto|adaptive|none|mtp|int4."),
    weights: str = typer.Option("auto", "--weights", help="Weights mode: auto|q8|native."),
    vram_ceiling: float = typer.Option(30.0, "--vram-ceiling", help="VRAMGuard ceiling in GiB."),
    models_dir: Optional[str] = typer.Option(None, "--models-dir", help="Root folder scanned for local models."),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="Optional Bearer token protecting API endpoints."),
    calib: Optional[str] = typer.Option(None, "--calib", help="Optional TriAttention calibration .pt path."),
    goal: Optional[str] = typer.Option(None, "--goal", help="Auto-configure engine via goal: speed|balanced|throughput|lossless."),
    profile: Optional[str] = typer.Option(None, "--profile", help="Load a saved run profile by name or ID."),
    open_gui: bool = typer.Option(False, "--open-gui", help="Open Web GUI in default browser on startup."),
):
    """Start the Radan OpenAI + Anthropic LAN HTTP/SSE server and Liquid Glass Web GUI."""
    mdir = _default_models_dir(models_dir)
    rt = ServingRuntime(models_dir=mdir, api_key=api_key)

    lever_kwargs: dict = {}
    if profile:
        prof = rt.config_store.get_profile(profile)
        if prof is None:
            raise typer.BadParameter(f"Saved profile {profile!r} not found")
        model = prof["model_id"]
        pc = prof.get("config", {})
        mode = str(pc.get("mode", mode))
        batch_size = int(pc.get("batch_size", batch_size))
        tri_budget = int(pc.get("tri_budget", tri_budget))
        kv_mode = str(pc.get("kv_mode", kv_mode))
        max_context = int(pc.get("max_context", max_context))
        draft = str(pc.get("draft", draft))
        weights = str(pc.get("weights", weights))
        vram_ceiling = float(pc.get("vram_ceiling_gb", vram_ceiling))
        for lk in ("k", "draft_window", "cuda_graphs", "warmup", "prefix_cache", "prompt_lookup", "adaptive_k"):
            if lk in pc and pc[lk] is not None:
                lever_kwargs[lk] = pc[lk]
    elif goal and model:
        planned = rt.plan_model(model, goal=goal)
        pc = planned["config"]
        mode = str(pc.get("mode", mode))
        batch_size = int(pc.get("batch_size", batch_size))
        tri_budget = int(pc.get("tri_budget", tri_budget))
        kv_mode = str(pc.get("kv_mode", kv_mode))
        max_context = int(pc.get("max_context", max_context))
        draft = str(pc.get("draft", draft))
        weights = str(pc.get("weights", weights))
        vram_ceiling = float(pc.get("vram_ceiling_gb", vram_ceiling))
        for lk in ("k", "draft_window", "cuda_graphs", "warmup", "prefix_cache", "prompt_lookup", "adaptive_k"):
            if lk in pc and pc[lk] is not None:
                lever_kwargs[lk] = pc[lk]

    if model:
        with console.status(f"[cyan]Loading {model} (mode={mode}, B={batch_size}, kv={kv_mode})...[/cyan]"):
            rt.load_model(
                model_spec=model,
                mode=mode,
                batch_size=batch_size,
                tri_budget=tri_budget,
                kv_mode=kv_mode,
                max_context=max_context,
                draft=draft,
                weights=weights,
                vram_ceiling_gb=vram_ceiling,
                calib_path=calib,
                **lever_kwargs,
            )

    srv = RadanHTTPServer((host, port), rt)
    lan_ips = detect_lan_ips()
    local_url = f"http://127.0.0.1:{port}"
    lan_url = f"http://{lan_ips[0]}:{port}" if lan_ips else local_url

    lines = [
        f"[bold cyan]Web GUI (Local):[/bold cyan]   {local_url}/",
        f"[bold green]Web GUI (LAN):[/bold green]     {lan_url}/",
        f"[bold]OpenAI Base URL:[/bold]   {lan_url}/v1",
        f"[bold]Anthropic Base URL:[/bold]{lan_url}",
        f"[bold]CLI Connect:[/bold]       radan chat --url {lan_url}",
        f"[bold]Models Dir:[/bold]        {mdir}",
        f"[bold]Active Engine:[/bold]     {rt.model_id or 'idle (pick in Studio UI)'} ({rt.mode}, B={rt.batch_size})",
    ]
    if api_key:
        lines.append("[yellow]Auth:[/yellow]             Bearer API key enabled")
    lines.append("\nPress Ctrl+C to stop server cleanly.")
    console.print(Panel("\n".join(lines), title="Radan Engine Network Server", border_style="cyan"))

    if open_gui:
        webbrowser.open(local_url)

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        console.print("\n[yellow]Shutting down Radan server...[/yellow]")
    finally:
        srv.shutdown()
        srv.server_close()
        rt.unload_model()


@app.command("plan")
def cmd_plan(
    model: str = typer.Option(..., "--model", "-m", help="Model ID or local path to plan."),
    goal: str = typer.Option("speed", "--goal", help="Optimization goal: speed | balanced | throughput | lossless."),
    context: Optional[int] = typer.Option(None, "--context", help="Target context window."),
    headroom: str = typer.Option("shared", "--headroom", help="PC headroom: shared | dedicated."),
    models_dir: Optional[str] = typer.Option(None, "--dir", "-d", help="Models root directory."),
    json_out: bool = typer.Option(False, "--json", help="Print raw JSON plan."),
):
    """Compute intelligent engine config and VRAM/RAM hardware fit for a model."""
    rt = ServingRuntime(models_dir=_default_models_dir(models_dir))
    res = rt.plan_model(model, goal=goal, context=context, headroom=headroom)
    if json_out:
        console.print_json(json.dumps(res))
        return

    cfg = res["config"]
    mem = res["plan"]["memory"]
    fit = res["plan"]["fit"]
    est = res["plan"]["estimate"]
    hw = res["hardware"]

    tbl = Table(title=f"Radan Intelligent Plan · {res['model']['id']} (goal={goal})", show_header=False)
    tbl.add_column("Item", style="bold cyan")
    tbl.add_column("Value")
    tbl.add_row("Hardware", f"{hw['gpu_name']} ({hw['vram_total_gb']} GiB VRAM) · {hw['ram_total_gb']} GiB RAM")
    tbl.add_row(
        "Recommended Config",
        f"mode={cfg['mode']} · B={cfg['batch_size']} · kv={res['plan']['effective_kv_mode']} · "
        f"ctx={cfg['max_context']:,} · draft={cfg['draft']} · ceiling={cfg['vram_ceiling_gb']} GiB",
    )
    tbl.add_row(
        "Projected VRAM",
        f"{mem['total_vram_gb']} GiB (Weights {mem['weights_vram_gb']}G + Draft {mem['drafter_vram_gb']}G + "
        f"KV {mem['kv_vram_gb']}G + Overhead {mem['overhead_vram_gb']}G)",
    )
    tbl.add_row("Projected RAM", f"{mem['total_ram_gb']} / {mem['ram_total_gb']} GiB (KV RAM {mem['kv_ram_gb']}G)")
    tbl.add_row("Fit Verdict", f"[{fit['level'].upper()}] {fit['summary']}")
    tbl.add_row("Estimated Speed", f"{est['aggregate_tps']} tok/s agg · {est['per_stream_tps']} tok/s per stream ({est['note']})")
    if fit["warnings"]:
        tbl.add_row("Advisory", "\n".join(fit["warnings"]))
    console.print(tbl)


@app.command("models")
def cmd_models(
    models_dir: Optional[str] = typer.Option(None, "--dir", "-d", help="Directory to scan for local models."),
    url: Optional[str] = typer.Option(None, "--url", help="Query models from a running Radan server."),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="Bearer API key for remote server."),
    json_out: bool = typer.Option(False, "--json", help="Print raw JSON output."),
):
    """Discover and list supported local or remote models."""
    if url:
        data = _http_json(url.rstrip("/") + "/api/models?refresh=1", api_key=api_key)
        entries = data.get("models", [])
        source = f"Server {url} ({data.get('models_dir', '')})"
    else:
        mdir = _default_models_dir(models_dir)
        entries = [m.to_dict() for m in scan_models(mdir)]
        source = mdir

    if json_out:
        console.print_json(json.dumps({"source": source, "models": entries}))
        return

    tbl = Table(title=f"Radan Models ({source})", header_style="bold cyan")
    tbl.add_column("ID", style="bold", no_wrap=True)
    tbl.add_column("Family", no_wrap=True)
    tbl.add_column("Format", no_wrap=True)
    tbl.add_column("Size", justify="right", no_wrap=True)
    tbl.add_column("MTP")
    tbl.add_column("Batched")
    tbl.add_column("Modes", no_wrap=True)
    for m in entries:
        tbl.add_row(
            str(m["id"]),
            str(m["family"]),
            str(m["format"]),
            f"{m['size_gb']:.2f} GiB",
            "yes" if m["has_mtp"] else "-",
            "yes" if m["supports_batched"] else "-",
            ", ".join(m.get("recommended_modes", ["single"])),
        )
    console.print(tbl)


@app.command("status")
def cmd_status(
    url: str = typer.Option("http://127.0.0.1:8000", "--url", help="Radan server base URL."),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="Bearer API key if enabled."),
    json_out: bool = typer.Option(False, "--json", help="Print raw JSON output."),
):
    """Show live status, GPU VRAM usage, batch slots, and throughput of a running server."""
    st = _http_json(url.rstrip("/") + "/api/status", api_key=api_key)
    if json_out:
        console.print_json(json.dumps(st))
        return

    v = st.get("vram", {})
    tbl = Table(title=f"Radan Server Status ({url})", show_header=False)
    tbl.add_column("Metric", style="bold cyan")
    tbl.add_column("Value")
    tbl.add_row("State", str(st.get("state")))
    tbl.add_row("Model", f"{st.get('model_id') or '-'} ({st.get('family') or '-'})")
    tbl.add_row("Mode", f"{st.get('mode')} | kv={st.get('kv_mode')} | B={st.get('batch_size')} | ctx={st.get('max_context')}")
    tbl.add_row("GPU", str(st.get("gpu_name")))
    tbl.add_row("VRAM", f"{v.get('used_gb', 0)} / {v.get('total_gb', 0)} GiB (ceiling {v.get('ceiling_gb', 30)} GiB)")
    tbl.add_row("Active Slots", f"{st.get('active_slots', 0)} / {st.get('batch_size', 1)} (queue {st.get('queue_depth', 0)})")
    tbl.add_row("Live Speed", f"{st.get('live_agg_tps', 0)} tok/s agg | {st.get('live_stream_tps', 0)} tok/s stream")
    tbl.add_row("Peak Speed", f"{st.get('peak_agg_tps', 0)} tok/s agg | {st.get('peak_stream_tps', 0)} tok/s stream")
    tbl.add_row("Served", f"{st.get('total_requests', 0)} requests / {st.get('total_tokens', 0)} tokens")
    console.print(tbl)


@app.command("run")
def cmd_run(
    prompt: str = typer.Option(..., "--prompt", "-p", help="Prompt text to run."),
    url: Optional[str] = typer.Option(None, "--url", help="Run against a running Radan server URL."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Local model ID or path (when --url not given)."),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="Bearer API key for remote server."),
    chat: bool = typer.Option(True, "--chat/--no-chat", help="Wrap prompt in chat messages."),
    max_tokens: int = typer.Option(512, "--max-tokens", "-n", help="Maximum generated tokens."),
    kv_mode: str = typer.Option("auto", "--kv-mode", help="Local KV quant: auto|bf16|int8|int4."),
    max_context: int = typer.Option(4096, "--max-context", help="Local max context window."),
    draft: str = typer.Option("auto", "--draft", help="Local draft mode."),
    weights: str = typer.Option("auto", "--weights", help="Local weights mode."),
    vram_ceiling: float = typer.Option(30.0, "--vram-ceiling", help="Local VRAM ceiling GiB."),
    models_dir: Optional[str] = typer.Option(None, "--models-dir", help="Root folder for resolving model IDs."),
):
    """Run a single streaming prompt against a remote server (--url) or local model (--model)."""
    if url:
        if chat:
            msgs = [{"role": "user", "content": prompt}]
            _, xr, usage = _stream_remote_chat(
                url,
                msgs,
                max_tokens=max_tokens,
                model=model,
                api_key=api_key,
                on_delta=lambda d: sys.stdout.write(d) or sys.stdout.flush(),
            )
            sys.stdout.write("\n")
            if xr:
                console.print(
                    f"[dim][{xr.get('mode')}: {xr.get('tokens_per_s')} tok/s, TTFT {xr.get('ttft_s')}s, "
                    f"{(usage or {}).get('completion_tokens', 0)} tokens][/dim]"
                )
        else:
            resp = _http_json(
                url.rstrip("/") + "/v1/completions",
                method="POST",
                body={"prompt": prompt, "max_tokens": max_tokens, "stream": False},
                api_key=api_key,
                timeout=300.0,
            )
            txt = (resp.get("choices") or [{}])[0].get("text", "")
            print(txt)
            xr = resp.get("x_radan") or {}
            if xr:
                console.print(f"[dim][{xr.get('mode')}: {xr.get('tokens_per_s')} tok/s][/dim]")
        return

    if not model:
        raise typer.BadParameter("Provide either --url or --model")

    from radan_engine.engine import Engine

    path, asst = resolve_model_path(model, _default_models_dir(models_dir))
    with console.status(f"[cyan]Loading {path}...[/cyan]"):
        eng = Engine.load(
            path,
            weights=weights,
            draft=draft,
            max_context=max_context,
            vram_ceiling_gb=vram_ceiling,
            kv_mode=kv_mode,
            assistant_path=asst,
        )
    dec = IncrementalTextDecoder(eng.tokenizer)

    def _on_t(tids: list[int]):
        delta, _ = dec.feed(tids)
        if delta:
            sys.stdout.write(delta)
            sys.stdout.flush()

    out = eng.generate(prompt, max_new_tokens=max_tokens, chat=chat, on_tokens=_on_t)
    tail = dec.finalize()
    if tail:
        sys.stdout.write(tail)
    sys.stdout.write("\n")
    sys.stdout.flush()
    acc = "" if out.accept_rate is None else f", accept {100 * out.accept_rate:.0f}%"
    console.print(f"[dim][{out.setting}: {out.tokens_per_s:.1f} tok/s{acc}, prompt {out.prompt_tokens} toks][/dim]")


@app.command("chat")
def cmd_chat(
    url: Optional[str] = typer.Option(None, "--url", help="Connect to a running Radan server (default http://127.0.0.1:8000 if --model omitted)."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Run locally on this model ID or path."),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="Bearer API key for remote server."),
    system: str = typer.Option("", "--system", help="Optional system prompt."),
    max_tokens: int = typer.Option(1024, "--max-tokens", "-n", help="Max tokens per turn."),
    kv_mode: str = typer.Option("auto", "--kv-mode", help="Local KV quant."),
    max_context: int = typer.Option(8192, "--max-context", help="Local max context."),
    draft: str = typer.Option("auto", "--draft", help="Local draft mode."),
    weights: str = typer.Option("auto", "--weights", help="Local weights mode."),
    vram_ceiling: float = typer.Option(30.0, "--vram-ceiling", help="Local VRAM ceiling GiB."),
    models_dir: Optional[str] = typer.Option(None, "--models-dir", help="Root folder for local models."),
):
    """Interactive streaming terminal chat (remote --url or local --model)."""
    local_eng = None
    remote_url = url
    if not remote_url and not model:
        remote_url = "http://127.0.0.1:8000"

    if model and not remote_url:
        from radan_engine.engine import Engine

        path, asst = resolve_model_path(model, _default_models_dir(models_dir))
        with console.status(f"[cyan]Loading {path}...[/cyan]"):
            local_eng = Engine.load(
                path,
                weights=weights,
                draft=draft,
                max_context=max_context,
                vram_ceiling_gb=vram_ceiling,
                kv_mode=kv_mode,
                assistant_path=asst,
            )
        console.print(Panel(f"Local model ready: [bold]{path}[/bold]\nCommands: /clear, /system <txt>, /max <n>, /quit", title="Radan Chat"))
    else:
        st = _http_json(remote_url.rstrip("/") + "/api/status", api_key=api_key)
        console.print(
            Panel(
                f"Connected to [bold]{remote_url}[/bold]\nModel: [cyan]{st.get('model_id')}[/cyan] ({st.get('mode')}, B={st.get('batch_size')})\n"
                "Commands: /clear, /system <txt>, /max <n>, /status, /models, /quit",
                title="Radan Network Chat",
            )
        )

    history: list[dict] = []
    cur_sys = system
    cur_max = max_tokens

    while True:
        try:
            user_in = console.input("[bold cyan]You>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not user_in:
            continue
        if user_in.startswith("/"):
            parts = user_in.split(" ", 1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""
            if cmd in ("/quit", "/exit", "/q"):
                break
            if cmd == "/clear":
                history.clear()
                console.print("[dim]History cleared.[/dim]")
            elif cmd == "/system":
                cur_sys = arg
                console.print(f"[dim]System prompt updated ({len(cur_sys)} chars).[/dim]")
            elif cmd == "/max" and arg.isdigit():
                cur_max = int(arg)
                console.print(f"[dim]max_tokens set to {cur_max}.[/dim]")
            elif cmd == "/status" and remote_url:
                cmd_status(url=remote_url, api_key=api_key, json_out=False)
            elif cmd == "/models" and remote_url:
                cmd_models(models_dir=models_dir, url=remote_url, api_key=api_key, json_out=False)
            else:
                console.print("[yellow]Unknown slash command.[/yellow]")
            continue

        history.append({"role": "user", "content": user_in})
        msgs = ([{"role": "system", "content": cur_sys}] if cur_sys else []) + history
        console.print("[bold green]Radan>[/bold green] ", end="")

        if remote_url:
            reply, xr, usage = _stream_remote_chat(
                remote_url,
                msgs,
                max_tokens=cur_max,
                model=model,
                api_key=api_key,
                on_delta=lambda d: sys.stdout.write(d) or sys.stdout.flush(),
            )
            sys.stdout.write("\n")
            history.append({"role": "assistant", "content": reply})
            if xr:
                console.print(
                    f"[dim][{xr.get('mode')}: {xr.get('tokens_per_s')} tok/s, TTFT {xr.get('ttft_s')}s, "
                    f"{(usage or {}).get('completion_tokens', 0)} toks][/dim]"
                )
        else:
            dec = IncrementalTextDecoder(local_eng.tokenizer)
            chunks: list[str] = []

            def _on_t(tids: list[int]):
                d, _ = dec.feed(tids)
                if d:
                    chunks.append(d)
                    sys.stdout.write(d)
                    sys.stdout.flush()

            out = local_eng.generate(msgs, max_new_tokens=cur_max, on_tokens=_on_t)
            tail = dec.finalize()
            if tail:
                chunks.append(tail)
                sys.stdout.write(tail)
            sys.stdout.write("\n")
            history.append({"role": "assistant", "content": "".join(chunks)})
            acc = "" if out.accept_rate is None else f", accept {100 * out.accept_rate:.0f}%"
            console.print(f"[dim][{out.setting}: {out.tokens_per_s:.1f} tok/s{acc}][/dim]")


def main():
    app()


if __name__ == "__main__":
    main()
