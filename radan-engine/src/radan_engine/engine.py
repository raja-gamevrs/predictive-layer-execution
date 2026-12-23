"""The Radan engine's public API: load a model once, then generate exactly the model's own greedy text, fast.

    from radan_engine import Engine
    eng = Engine.load("path/to/model")          # auto-detects family, KV quant, native drafter, & VRAM ceiling
    out = eng.generate("The history of", max_new_tokens=128)
    print(out.text, out.tokens_per_s, out.info)

Supported model families (auto-detected from config.json or GGUF metadata):
    - qwen3 / llama   : HF BF16 weights quantized to Q8_0 (or native), optional G32 INT4 self-draft
    - gemma           : Gemma 4 dense HF weights quantized to Q8_0
    - qwen35          : Qwen3.5 / 3.8 packed INT4 (or GGUF) + MTP layer with INT4/native draft head
    - bonsai25        : Ternary Bonsai 2.5 27B GGUF (Q2_0 + Kronecker FWHT_1024) + GGUF MTP + Sink/Window
    - gemma4_moe      : Gemma 4 26B-A4B QAT MoE GGUF (Q4_0/Q6_K) + optional Shared-KV Assistant (q8_0 head)
    - inkling2        : Inkling 2 Mini Looped NVFP4/MXFP8 (tl.dot_scaled) + DSpark Markov RNN_hidden (q8 head)

Basalt upgrades enabled by default under VRAMGuard(ceiling_gb=30.0):
    - kv_mode="auto" selects BF16 (short/medium) -> INT8 / INT4 KV (long contexts & tight VRAM)
    - draft="adaptive" runs AdaptiveSpecRunner / DSpark adaptive hysteresis (no regression at low acceptance)
    - Sink(64)+Window(2048) sparse-KV drafting enabled automatically when P + max_new_tokens >= 16384
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch

from radan_engine.vram import LoadCancelledError, VRAMGuard, estimate_kv_bytes, release_gpu_objects, vram_stats

FAMILIES = {
    "qwen3": "qwen3",
    "llama": "qwen3",
    "gemma4": "gemma",
    "gemma4_text": "gemma",
    "inkling2_loop": "inkling2",
    "qwen4_moe": "qwen4_moe",
    "qwen4_moe_text": "qwen4_moe",
    "muse_glimmer": "muse_glimmer",
    "muse_glimmer_text": "muse_glimmer",
    "mistral5": "mistral5",
}


@dataclass
class Generation:
    tokens: list[int]
    text: str | None
    tokens_per_s: float
    prompt_tokens: int
    setting: str
    accept_rate: float | None = None
    info: dict = field(default_factory=dict)


def _family(config: dict) -> str:
    mt = config.get("model_type", "")
    if mt == "inkling2_loop" or "loop_config" in config:
        return "inkling2"
    if mt.startswith("muse_glimmer") or config.get("text_config", {}).get("model_type", "").startswith("muse_glimmer"):
        return "muse_glimmer"
    if mt.startswith("qwen4_moe") or config.get("text_config", {}).get("model_type", "").startswith("qwen4_moe"):
        return "qwen4_moe"
    if mt.startswith("qwen3_5") or mt.startswith("qwen3_8"):
        return "qwen35"
    text = config.get("text_config", {}).get("model_type", "")
    if mt.startswith("gemma4") or text.startswith("gemma4"):
        return "gemma"
    for key in (mt, text):
        if key in FAMILIES:
            return FAMILIES[key]
    raise ValueError(
        f"unsupported model_type {mt!r} (Radan engine supports Qwen3/Llama, Gemma 4, Qwen3.5/3.8, Bonsai 2.5, Gemma 4 MoE, Inkling 2)"
    )


def _is_packed(config: dict) -> bool:
    q = config.get("quantization_config") or config.get("text_config", {}).get("quantization_config") or {}
    return q.get("quant_method") == "compressed-tensors" or q.get("format") == "pack-quantized"


def _is_modelopt_nvfp4(config: dict, model_dir: Path | None = None) -> bool:
    q = config.get("quantization_config") or config.get("text_config", {}).get("quantization_config") or {}
    if q.get("quant_method") == "modelopt" or q.get("quant_algo") in ("NVFP4", "MIXED_PRECISION"):
        return True
    return model_dir is not None and (model_dir / "hf_quant_config.json").exists()


def _detect_family(path: str | Path) -> tuple[str, dict]:
    """Detect model family and raw config/GGUF metadata from an HF directory or .gguf file."""
    p = Path(path)
    if p.is_file() or p.suffix.lower() == ".gguf":
        from radan_engine.gguf_loader import GGML_Q2_0, GGUFFile

        with GGUFFile(p) as gf:
            meta = dict(gf.meta)
            has_q2 = any(t.ggml_type == GGML_Q2_0 for t in gf.tensors.values())
        arch = str(meta.get("general.architecture", "")).lower()
        if arch == "gemma4" and int(meta.get("gemma4.expert_count", 0)) > 0:
            return "gemma4_moe", meta
        if arch.startswith("qwen4"):
            return "qwen4_moe", meta
        if arch.startswith("qwen35") or arch.startswith("qwen3_5") or arch.startswith("qwen3next"):
            if "prism.hadamard.weight_names" in meta or has_q2:
                return "bonsai25", meta
            return "qwen35", meta
        raise ValueError(f"unsupported GGUF architecture {arch!r} in {p}")

    cfg_path = p / "config.json"
    prm_path = p / "params.json"
    if not cfg_path.exists() and prm_path.exists():
        cfg = json.loads(prm_path.read_text(encoding="utf-8"))
        if "hybrid_layer_pattern" in cfg and "gdp" in cfg and "dsa" in cfg:
            return "mistral5", cfg
        raise ValueError(f"unsupported params.json model at {p}")
    if not cfg_path.exists():
        raise FileNotFoundError(f"no config.json, params.json, or GGUF found at {p}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return _family(cfg), cfg


def _choose_kv_mode(
    family: str,
    max_context: int,
    kv_mode: str,
    guard: VRAMGuard,
    cfg: dict | None = None,
) -> str:
    """Resolve kv_mode='auto' based on model family, context length, and RTX 5090 headroom."""
    if kv_mode != "auto":
        return kv_mode
    if family in ("qwen3", "gemma"):
        return "bf16"

    stats = vram_stats(guard.device)
    has_cuda = stats["total_gb"] > 0.0
    eff_ceil = min(guard.ceiling_gb, stats["total_gb"] - guard.safety_gb) if has_cuda else guard.ceiling_gb
    free_headroom = max(0.0, eff_ceil - stats["used_gb"]) if has_cuda else eff_ceil

    if max_context <= 16384:
        return "bf16" if free_headroom >= 2.0 else "int8"

    if max_context <= 32768:
        need_margin = 3.0 if family != "inkling2" else 2.5
        return "bf16" if free_headroom >= need_margin else "int8"

    # Long context (>= 64k): estimate full-layer KV footprint under ceiling
    if max_context <= 65536:
        est_i8 = _approx_kv_gb(family, max_context, "int8", cfg)
        return "int8" if free_headroom >= est_i8 + 2.0 else "int4"

    est_i8 = _approx_kv_gb(family, max_context, "int8", cfg)
    if family in ("bonsai25", "qwen35", "gemma4_moe", "qwen4_moe"):
        # Peak 128k throughput observed with int4 (Gemma 26B 276.9 t/s, Bonsai 128.5 t/s, Qwen3.8 99.95 t/s)
        return "int4" if (free_headroom < est_i8 + 6.0 or max_context >= 131072) else "int8"
    # inkling2 reaches 128k highest CODE throughput with int8 when >= 5.5 GiB headroom remains before prefill
    return "int8" if free_headroom >= est_i8 + 4.0 else "int4"


def _approx_kv_gb(family: str, max_len: int, mode: str, cfg: dict | None = None) -> float:
    """Conservative full-attention KV byte estimate in GiB for auto selection."""
    gib = float(1024 ** 3)
    if family == "inkling2":
        return estimate_kv_bytes(8, 2, 128, max_len, mode) / gib
    if family == "gemma4_moe":
        return estimate_kv_bytes(5, 2, 512, max_len, mode) / gib
    if family in ("bonsai25", "qwen35"):
        return estimate_kv_bytes(16, 4, 256, max_len, mode) / gib
    if family == "muse_glimmer":
        return estimate_kv_bytes(13, 2, 128, max_len, mode) / gib
    if family == "mistral5":
        return estimate_kv_bytes(8, 1, 256, max_len, mode) / gib
    if family == "qwen4_moe":
        return estimate_kv_bytes(11, 2, 256, max_len, mode) / gib
    return 0.0


def _resolve_tokenizer(path: str | Path, tokenizer_path: str | None, existing=None):
    if existing is not None and tokenizer_path is None:
        return existing
    p = Path(path)
    if tokenizer_path is None and p.is_dir() and (p / "tekken.json").is_file():
        from radan_engine.tekken import TekkenTokenizer

        return TekkenTokenizer(p / "tekken.json")
    if tokenizer_path is not None and Path(tokenizer_path).name == "tekken.json":
        from radan_engine.tekken import TekkenTokenizer

        return TekkenTokenizer(tokenizer_path)
    from transformers import AutoTokenizer

    if tokenizer_path is not None:
        return AutoTokenizer.from_pretrained(tokenizer_path)
    if p.is_dir():
        return AutoTokenizer.from_pretrained(str(p))
    parent = p.parent
    if (parent / "tokenizer.json").exists() or (parent / "tokenizer_config.json").exists():
        return AutoTokenizer.from_pretrained(str(parent))
    return None


class Engine:
    def __init__(
        self,
        model,
        tokenizer,
        dec,
        family: str,
        path: str,
        weights: str,
        draft: str,
        k: int,
        native_positions: int | None,
        vram_guard: VRAMGuard | None = None,
        kv_mode: str = "bf16",
        draft_window: int | None = None,
        cuda_graphs: bool = True,
        warmup: bool = True,
        prefix_cache: bool = True,
        prompt_lookup: bool = True,
        adaptive_k: bool = True,
    ):
        self.model, self.tokenizer, self.dec = model, tokenizer, dec
        self.family, self.path, self.weights, self.draft, self.k = family, path, weights, draft, k
        self.native_positions = native_positions
        self.vram_guard = vram_guard or VRAMGuard()
        self.kv_mode = kv_mode
        self.draft_window = draft_window
        self.cuda_graphs = bool(cuda_graphs)
        self.warmup = bool(warmup)
        self.prefix_cache = bool(prefix_cache)
        self.prompt_lookup = bool(prompt_lookup)
        self.adaptive_k = bool(adaptive_k)
        self._mtp = None
        self._assistant = None
        self._dspark = None
        self._dspark_drafter = None
        self._qwen4_runner = None
        self._dflash2 = None
        self._dflash2_runner = None
        self._mistral5_mtp = None

    def active_levers(self) -> dict:
        return {
            "weights": self.weights,
            "draft": self.draft,
            "k": self.k,
            "kv_mode": self.kv_mode,
            "draft_window": self.draft_window,
            "cuda_graphs": self.cuda_graphs,
            "warmup": self.warmup,
            "prefix_cache": self.prefix_cache,
            "prompt_lookup": self.prompt_lookup,
            "adaptive_k": self.adaptive_k,
        }

    # ---- loading ---------------------------------------------------------------------------------
    @classmethod
    def load(
        cls,
        path: str,
        weights: str = "auto",
        draft: str = "auto",
        k: int | None = None,
        max_context: int = 4096,
        device: str = "cuda",
        draft_codes: str | None = None,
        vram_ceiling_gb: float = 30.0,
        kv_mode: str = "auto",
        tokenizer_path: str | None = None,
        assistant_path: str | None = None,
        draft_window: int | None = None,
        cuda_graphs: bool = True,
        warmup: bool = True,
        prefix_cache: bool = True,
        prompt_lookup: bool = True,
        adaptive_k: bool = True,
        progress_cb: Callable[[str, int, str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> "Engine":
        """Load any supported model family with VRAMGuard protection and Basalt/Strata speed levers.

        weights: "auto" | "q8" | "native" | "nvfp4_fp8" | "nvfp4_bf16"
        draft: "auto" | "adaptive" | "none" | "int4" | "mtp" | "assistant" | "dspark" | "tree"
        kv_mode: "auto" | "bf16" | "int8" | "int4"
        """
        def _emit(stage: str, pct: int, detail: str):
            if progress_cb is not None:
                progress_cb(stage, pct, detail)

        def _chk_cancel():
            if cancel_check is not None and cancel_check():
                raise LoadCancelledError("Model load cancelled by user")

        eng = None
        dec = None
        model = None
        tokenizer = None
        mtp_obj = None
        asst_obj = None
        dspark_runner = None
        dspark_drafter = None
        dflash2_obj = None
        dflash2_runner = None
        mistral5_mtp = None
        runner = None

        try:
            _chk_cancel()
            _emit("preflight", 10, f"Checking live VRAM budget (ceiling {vram_ceiling_gb:.1f} GB)...")
            guard = VRAMGuard(ceiling_gb=vram_ceiling_gb)
            guard.snapshot("engine_load")
            family, cfg = _detect_family(path)
            eff_kv = _choose_kv_mode(family, max_context, kv_mode, guard, cfg=cfg)
            p = Path(path)
            native = None

            if family == "bonsai25":
                from radan_engine.qwen35_decode import Qwen35Decoder

                if weights in ("auto", "native", "q2_0"):
                    weights = "q2_0"
                else:
                    raise ValueError(f"Bonsai 2.5 GGUF runs native Q2_0 weights (got weights={weights!r})")
                has_mtp = int(cfg.get("qwen35.nextn_predict_layers", 0)) > 0
                if draft == "auto":
                    draft = "adaptive" if has_mtp else "none"
                if k is None:
                    k = 3 if (max_context >= 65536 and draft != "none") else (4 if draft != "none" else 0)
                _emit("weights", 25, "Loading Bonsai 2.5 GGUF weights...")
                with torch.inference_mode():
                    dec = Qwen35Decoder.from_gguf(path, max_len=max_context, device=device, kv_mode=eff_kv, vram_guard=guard)
                    _chk_cancel()
                    _emit("warmup", 88, "Compiling Bonsai CUDA graphs...")
                    dec.compile_step(bool(cuda_graphs))
                    if draft in ("adaptive", "mtp", "tree"):
                        if not has_mtp:
                            raise ValueError("Bonsai GGUF has no MTP layer (qwen35.nextn_predict_layers == 0)")
                        from radan_engine.mtp_spec import MTPLayer

                        _emit("drafter", 78, "Loading Bonsai MTP drafter...")
                        mtp_obj = MTPLayer.from_gguf(dec, path)
                tokenizer = _resolve_tokenizer(path, tokenizer_path)

            elif family == "gemma4_moe":
                from radan_engine.gemma4_moe_decode import Gemma4MoEDecoder

                if weights in ("auto", "native", "q4_0"):
                    weights = "q4_0"
                else:
                    raise ValueError(f"Gemma 4 MoE GGUF runs Q4_0/Q6_K weights (got weights={weights!r})")
                if draft == "auto":
                    draft = "adaptive" if assistant_path else "none"
                if k is None:
                    k = 4 if draft in ("adaptive", "assistant") else (7 if draft == "tree" else 0)
                _emit("weights", 25, "Loading Gemma 4 MoE GGUF weights...")
                with torch.inference_mode():
                    dec = Gemma4MoEDecoder.from_gguf(path, max_len=max_context, kv_mode=eff_kv, device=device, vram_guard=guard)
                    _chk_cancel()
                    _emit("warmup", 88, "Compiling Gemma 4 MoE CUDA graphs...")
                    dec.compile_step(bool(cuda_graphs))
                    if draft in ("adaptive", "assistant", "tree"):
                        if not assistant_path:
                            raise ValueError("Gemma 4 MoE speculative drafting requires assistant_path=...")
                        from radan_engine.gemma4_assistant import Gemma4Assistant

                        _emit("drafter", 78, "Loading Gemma 4 shared-KV assistant...")
                        asst_obj = Gemma4Assistant.from_pretrained(
                            assistant_path, max_len=max_context, device=device, quant_head="q8_0", vram_guard=guard
                        )
                tokenizer = _resolve_tokenizer(path, tokenizer_path)

            elif family == "muse_glimmer":
                from radan_engine.muse_glimmer_decode import MuseGlimmerDecoder

                prefill_w4a4 = weights not in ("nvfp4_w4a16", "w4a16", "bf16")
                weights = "nvfp4_w4a4" if prefill_w4a4 else "nvfp4_w4a16"
                if assistant_path is None:
                    sib = p.parent / f"{p.name}-assistant"
                    if sib.is_dir() and (sib / "model.safetensors").exists():
                        assistant_path = str(sib)
                if draft == "auto":
                    draft = "dflash2" if assistant_path else "none"
                if k is None:
                    k = 15 if draft in ("dflash2", "adaptive") and assistant_path else 0
                with torch.inference_mode():
                    dec = MuseGlimmerDecoder.from_nvfp4(
                        path,
                        max_len=max_context,
                        kv_mode=eff_kv,
                        prefill_w4a4=prefill_w4a4,
                        device=device,
                        vram_guard=guard,
                        progress_cb=progress_cb,
                        cancel_check=cancel_check,
                    )
                    if draft in ("dflash2", "adaptive") and assistant_path:
                        from radan_engine.dflash2 import DFlash2Drafter, MuseGlimmerDFlashRunner

                        _emit("drafter", 92, "Loading DFlash-2 block-diffusion drafter...")
                        dflash2_obj = DFlash2Drafter.from_nvfp4(
                            assistant_path, cos=dec.cos, sin=dec.sin, device=device, vram_guard=guard
                        )
                        dflash2_runner = MuseGlimmerDFlashRunner(
                            dec, dflash2_obj, use_cuda_graphs=bool(cuda_graphs), prompt_lookup=bool(prompt_lookup)
                        )
                tokenizer = _resolve_tokenizer(path, tokenizer_path)

            elif family == "mistral5":
                from radan_engine.mistral5_decode import Mistral5Decoder, Mistral5MTPRunner

                if weights in ("auto", "native", "mxfp4_mxfp8"):
                    weights = "mxfp4_mxfp8"
                else:
                    raise ValueError(f"Mistral 5 Nano runs MXFP4 experts + MXFP8 dense (got weights={weights!r})")
                has_mtp = bool(cfg.get("mtp"))
                if draft == "auto":
                    draft = "none"
                if k is None:
                    k = 3 if draft != "none" else 0
                _emit("weights", 25, "Loading Mistral 5 Nano 95B (tiered MXFP4/MXFP8)...")
                with torch.inference_mode():
                    dec = Mistral5Decoder.from_mistral_dir(
                        path, max_len=max_context, device=device,
                        vram_guard=guard, progress_cb=progress_cb, cancel_check=cancel_check,
                    )
                    if draft in ("mtp", "adaptive") and dec.mtp_block is not None:
                        _emit("drafter", 88, f"Attaching MTP-{k} speculative block...")
                        mistral5_mtp = Mistral5MTPRunner(dec, mtp_depth=k or 3)
                tokenizer = _resolve_tokenizer(path, tokenizer_path)

            elif family == "inkling2":
                from radan_engine.inkling2_decode import Inkling2LoopedDecoder

                if weights in ("auto", "native", "nvfp4", "nvfp4_mxfp8"):
                    weights = "nvfp4_mxfp8"
                else:
                    raise ValueError(f"Inkling 2 runs native NVFP4/MXFP8 weights (got weights={weights!r})")
                has_mtp = (p / "mtp.safetensors").exists()
                if draft == "auto":
                    draft = "adaptive" if has_mtp else "none"
                if k is None:
                    k = 7 if draft in ("adaptive", "dspark") else 0
                _emit("weights", 25, "Loading Inkling 2 NVFP4 weights...")
                with torch.inference_mode():
                    dec = Inkling2LoopedDecoder.from_pretrained(
                        path, max_context=max_context, kv_mode=eff_kv, device=device, vram_ceiling_gb=vram_ceiling_gb
                    )
                    _chk_cancel()
                    if draft in ("adaptive", "dspark"):
                        if not has_mtp:
                            raise FileNotFoundError(f"mtp.safetensors missing in {path} for DSpark draft={draft!r}")
                        from radan_engine.dspark_mtp import Inkling2DSparkDrafter, Inkling2DSparkRunner

                        _emit("drafter", 78, "Loading DSpark 1-layer drafter...")
                        dr_kv = "bf16" if max_context <= 32768 else "int8"
                        dspark_drafter = Inkling2DSparkDrafter.from_pretrained(
                            dec, path, max_context=max_context, kv_mode=dr_kv, head_mode="q8",
                            draft_window=draft_window, vram_guard=guard,
                        )
                        dspark_runner = Inkling2DSparkRunner(dec, dspark_drafter)
                tokenizer = _resolve_tokenizer(path, tokenizer_path)

            elif family == "qwen4_moe" and (p.is_file() or p.suffix.lower() == ".gguf"):
                from radan_engine.qwen4_decode import Qwen4MoeDecoder

                if weights in ("auto", "native", "nvfp4", "fp8_row", "nvfp4_fp8"):
                    dense_q = "fp8_row"
                    weights = "gguf_nvfp4_fp8"
                elif weights in ("nvfp4_bf16", "bf16"):
                    dense_q = "bf16"
                    weights = "gguf_nvfp4_bf16"
                else:
                    raise ValueError(f"Qwen4-35B-A3B GGUF runs NVFP4 experts + FP8/BF16 dense (got weights={weights!r})")
                has_mtp = int(cfg.get("qwen4exp.nextn_predict_layers", 0)) > 0
                if draft == "auto":
                    draft = "adaptive" if has_mtp else "none"
                if k is None:
                    k = 3 if draft != "none" else 0
                with torch.inference_mode():
                    dec = Qwen4MoeDecoder.from_gguf(
                        path, max_len=max_context, device=device, kv_mode=eff_kv,
                        vram_guard=guard, load_mtp=(draft != "none" and has_mtp), dense_quant=dense_q,
                        progress_cb=progress_cb, cancel_check=cancel_check,
                    )
                    dec.compile_step(bool(cuda_graphs))
                    mtp_obj = dec._mtp_head
                fallback_tok = Path(r"G:\models\RadixArk\Qwen4-35B-A3B-NVFP4\tokenizer-compat")
                tokenizer = _resolve_tokenizer(path, tokenizer_path)
                if tokenizer is None and tokenizer_path is None and fallback_tok.is_dir():
                    tokenizer = _resolve_tokenizer(fallback_tok, None)

            elif family == "qwen4_moe":
                from radan_engine.qwen4_decode import Qwen4MoeDecoder

                if weights in ("auto", "native", "nvfp4", "fp8_row", "nvfp4_fp8"):
                    dense_q = "fp8_row"
                    weights = "nvfp4_fp8"
                elif weights in ("nvfp4_bf16", "bf16"):
                    dense_q = "bf16"
                    weights = "nvfp4_bf16"
                else:
                    raise ValueError(f"Qwen4-35B-A3B runs native ModelOpt NVFP4 weights (got weights={weights!r})")
                tc = cfg.get("text_config", cfg)
                has_mtp = int(tc.get("mtp_num_hidden_layers", 0)) > 0
                if draft == "auto":
                    draft = "adaptive" if has_mtp else "none"
                if k is None:
                    k = 3 if draft != "none" else 0
                with torch.inference_mode():
                    dec = Qwen4MoeDecoder.from_nvfp4(
                        path, max_len=max_context, device=device, kv_mode=eff_kv,
                        vram_guard=guard, load_mtp=(draft != "none" and has_mtp), dense_quant=dense_q,
                        progress_cb=progress_cb, cancel_check=cancel_check,
                    )
                    dec.compile_step(bool(cuda_graphs))
                    mtp_obj = dec._mtp_head
                tok_dir = p / "tokenizer-compat"
                tokenizer = _resolve_tokenizer(tok_dir if tok_dir.is_dir() else path, tokenizer_path)

            elif family == "qwen35" and not (p.is_file() or p.suffix.lower() == ".gguf") and _is_modelopt_nvfp4(cfg, p):
                from radan_engine.qwen35_decode import Qwen35Decoder

                if weights in ("auto", "native", "nvfp4"):
                    weights = "nvfp4_fp8"
                else:
                    raise ValueError(f"Qwen3.5/3.8 ModelOpt NVFP4 runs native NVFP4/FP8 weights (got weights={weights!r})")
                tc = cfg.get("text_config", cfg)
                has_mtp = int(tc.get("mtp_num_hidden_layers", 0)) > 0 or (p / "model_mtp.safetensors").exists()
                if draft == "auto":
                    draft = "adaptive" if has_mtp else "none"
                if k is None:
                    k = 4 if draft != "none" else 0
                _emit("weights", 25, "Loading Qwen3.5/3.8 NVFP4 weights...")
                with torch.inference_mode():
                    dec = Qwen35Decoder.from_nvfp4(path, max_len=max_context, device=device, kv_mode=eff_kv, vram_guard=guard)
                    _chk_cancel()
                    dec.compile_step(bool(cuda_graphs))
                    if draft in ("adaptive", "mtp", "tree") and has_mtp:
                        from radan_engine.mtp_spec import MTPLayer

                        _emit("drafter", 78, "Loading MTP speculative head...")
                        mtp_obj = MTPLayer(dec, path, head="dec")
                tokenizer = _resolve_tokenizer(path, tokenizer_path)

            elif family == "qwen35" and (p.is_file() or p.suffix.lower() == ".gguf"):
                from radan_engine.qwen35_decode import Qwen35Decoder

                if weights == "auto":
                    weights = "native"
                has_mtp = int(cfg.get("qwen35.nextn_predict_layers", 0)) > 0
                if draft == "auto":
                    draft = "adaptive" if has_mtp else "none"
                if k is None:
                    k = 4 if draft != "none" else 0
                _emit("weights", 25, "Loading Qwen3.5 GGUF weights...")
                with torch.inference_mode():
                    dec = Qwen35Decoder.from_gguf(path, max_len=max_context, device=device, kv_mode=eff_kv, vram_guard=guard)
                    _chk_cancel()
                    dec.compile_step(bool(cuda_graphs))
                    if draft in ("adaptive", "mtp", "tree") and has_mtp:
                        from radan_engine.mtp_spec import MTPLayer

                        _emit("drafter", 78, "Loading MTP speculative head...")
                        mtp_obj = MTPLayer.from_gguf(dec, path)
                tokenizer = _resolve_tokenizer(path, tokenizer_path)

            else:
                # HF directory checkpoints: qwen3, gemma (dense), qwen35 (packed INT4/BF16)
                from transformers import AutoModelForCausalLM, AutoTokenizer

                from radan_engine.gemma4_decode import make_decoder

                _emit("weights", 25, f"Loading HF {family} checkpoint weights...")
                if _is_packed(cfg):
                    from radan_engine.quant.packed import load_packed

                    model, tokenizer, _ = load_packed(path, device, torch.bfloat16)
                else:
                    tokenizer = AutoTokenizer.from_pretrained(path)
                    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()
                _chk_cancel()
                tokenizer = _resolve_tokenizer(path, tokenizer_path, existing=tokenizer)
                if weights == "auto":
                    weights = "native" if family == "qwen35" else "q8"
                if draft == "auto":
                    draft = {"qwen3": "none", "gemma": "none", "qwen35": "adaptive"}[family]
                if k is None:
                    k = {"int4": 6, "mtp": 4, "adaptive": 4, "tree": 7}.get(draft, 0)
                _emit("kv_cache", 70, f"Allocating {eff_kv.upper()} KV cache & packing weights...")
                with torch.inference_mode():
                    dec = make_decoder(model, max_context)
                    dec.attn_impl, dec.rope_impl, dec.step_attn = "fast", "fused", "cudnn"
                    if family == "qwen3":
                        if draft == "int4" and draft_codes:
                            dec.load_int4_codes(draft_codes)
                        elif draft == "int4":
                            dec.quantize_int4(group=32, method="rtn", clip=True)
                        if weights == "q8":
                            dec.quantize_q8_target()
                    elif family == "gemma":
                        if draft not in ("none",):
                            raise ValueError("Gemma 4 dense: no exact draft (its INT4 self-draft flips tokens); use draft='none'")
                        if weights == "q8":
                            dec.quantize_q8_target(model, draft=False)
                    elif family == "qwen35":
                        if weights == "q8":
                            raise ValueError("Qwen3.5 / 3.8: the engine runs the checkpoint's own INT4 weights (weights='native')")
                        if eff_kv != "bf16":
                            dec.set_kv(eff_kv)
                    _emit("warmup", 88, "Capturing CUDA decode graph...")
                    dec.compile_step(bool(cuda_graphs))
                tc = cfg.get("text_config", cfg)
                native = tc.get("max_position_embeddings") if family == "qwen3" else None
                if family == "qwen35" and draft in ("adaptive", "mtp", "tree"):
                    from radan_engine.mtp_spec import MTPLayer

                    _emit("drafter", 78, "Loading MTP speculative head...")
                    with torch.inference_mode():
                        mtp_obj = MTPLayer(dec, path, head="int4")

            _chk_cancel()
            eng = cls(
                model, tokenizer, dec, family, path, weights, draft, k, native,
                vram_guard=guard, kv_mode=eff_kv, draft_window=draft_window,
                cuda_graphs=cuda_graphs, warmup=warmup,
                prefix_cache=prefix_cache, prompt_lookup=prompt_lookup, adaptive_k=adaptive_k,
            )
            eng._mtp = mtp_obj
            eng._assistant = asst_obj
            eng._dspark = dspark_runner
            eng._dspark_drafter = dspark_drafter
            eng._dflash2 = dflash2_obj
            eng._dflash2_runner = dflash2_runner
            eng._mistral5_mtp = mistral5_mtp
            if family == "qwen4_moe" and dec.dev.type == "cuda" and max_context >= 64 and (mtp_obj is not None or prefix_cache or prompt_lookup or cuda_graphs):
                from radan_engine.qwen4_decode import Qwen4MTPSpecRunner

                k_cap = max(3 if prompt_lookup else 1, k or 0)
                with torch.inference_mode():
                    runner = Qwen4MTPSpecRunner(dec, mtp_obj, k_max=k_cap)
                    eng._qwen4_runner = runner
                    if warmup and cuda_graphs:
                        _emit("warmup", 85, "Warming M=32 prefill Triton kernels...")
                        runner.prefill_long(torch.zeros((32,), dtype=torch.long, device=dec.dev), chunk=32)
                        _chk_cancel()
                        _emit("warmup", 93, f"Capturing step & verify CUDA graphs (k={k_cap})...")
                        runner.warmup_graphs(p0=32, k=k_cap)
                        dec.conv_state.zero_()
                        dec.rec_state.zero_()
                        dec.ple_conv_state.zero_()
                        dec.ple_token_hist.fill_(dec.ple_eos_id)
                        dec.idx_state.zero_()
                        if mtp_obj is not None:
                            mtp_obj.idx_state.zero_()
                        torch.cuda.synchronize()
            elif family == "mistral5" and warmup and cuda_graphs and dec._use_uva_graphs:
                with torch.inference_mode():
                    _emit("warmup", 93, "Capturing Mistral 5 CUDA graphs...")
                    dec.warmup_graphs(include_m4=(mistral5_mtp is not None and mistral5_mtp.mtp_depth == 3))
                    if mistral5_mtp is not None:
                        mistral5_mtp._capture_mtp_graph()
                    dec.clear_kv()
                    dec._expert_freq.zero_()
                    torch.cuda.synchronize()
            _chk_cancel()
            _emit("verify", 98, "Verifying VRAM ceiling & allocator headroom...")
            if dec.dev.type == "cuda":
                torch.cuda.empty_cache()
            guard.assert_no_spill("engine_load")
            return eng
        except BaseException:
            release_gpu_objects(eng, dec, mtp_obj, asst_obj, dspark_runner, dspark_drafter, dflash2_obj, dflash2_runner, mistral5_mtp, model, runner)
            eng = None
            dec = None
            model = None
            mtp_obj = None
            asst_obj = None
            dspark_runner = None
            dspark_drafter = None
            dflash2_obj = None
            dflash2_runner = None
            mistral5_mtp = None
            runner = None
            raise

    # ---- generation -------------------------------------------------------------------------------
    def encode_messages(
        self,
        messages: list[dict],
        add_generation_prompt: bool = True,
        reasoning_effort: str | None = None,
    ) -> torch.Tensor:
        """Encode OpenAI-style chat messages using the tokenizer template or a clean fallback."""
        if self.tokenizer is None:
            raise ValueError("no tokenizer loaded; pass token IDs or tokenizer_path=... to Engine.load")
        from radan_engine.stability import sanitize_messages_for_prompt

        norm_msgs = sanitize_messages_for_prompt(messages, strip_prior_thinking=True)
        tmpl = getattr(self.tokenizer, "chat_template", None)
        if tmpl:
            if reasoning_effort is not None:
                try:
                    text = self.tokenizer.apply_chat_template(
                        norm_msgs,
                        tokenize=False,
                        add_generation_prompt=add_generation_prompt,
                        enable_thinking=(reasoning_effort != "off"),
                        reasoning_effort=reasoning_effort,
                    )
                except TypeError:
                    text = self.tokenizer.apply_chat_template(
                        norm_msgs, tokenize=False, add_generation_prompt=add_generation_prompt
                    )
            else:
                text = self.tokenizer.apply_chat_template(
                    norm_msgs, tokenize=False, add_generation_prompt=add_generation_prompt
                )
            if reasoning_effort is not None:
                text = text.replace("Reasoning effort is set to high.", f"Reasoning effort is set to {reasoning_effort}.")
                if reasoning_effort == "off" and text.rstrip().endswith("<think>"):
                    text = text.rstrip() + "\n</think>\n"
            ids = self.tokenizer(text, add_special_tokens=False)["input_ids"] if callable(self.tokenizer) else self.tokenizer.encode(text, add_special_tokens=False)
        else:
            parts = [f"{str(m.get('role', 'user')).capitalize()}:\n{m['content']}" for m in norm_msgs]
            if add_generation_prompt:
                parts.append("Assistant:\n")
            joined = "\n\n".join(parts)
            ids = self.tokenizer(joined)["input_ids"] if callable(self.tokenizer) else self.tokenizer.encode(joined)
        return torch.tensor(ids, dtype=torch.long, device=self.dec.dev)

    def encode(self, prompt, chat: bool = False) -> torch.Tensor:
        if isinstance(prompt, list) and (not prompt or isinstance(prompt[0], dict)):
            return self.encode_messages(prompt)
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise ValueError("no tokenizer loaded; pass token IDs or tokenizer_path=... to Engine.load")
            if chat:
                return self.encode_messages([{"role": "user", "content": prompt}])
            ids = self.tokenizer(prompt)["input_ids"] if callable(self.tokenizer) else self.tokenizer.encode(prompt)
        else:
            ids = list(prompt)
        return torch.tensor(ids, dtype=torch.long, device=self.dec.dev)

    def _eos_ids(self) -> set[int]:
        eos: set[int] = set()
        sources = [
            getattr(self.tokenizer, "eos_token_id", None) if self.tokenizer is not None else None,
            getattr(getattr(self.model, "generation_config", None), "eos_token_id", None) if self.model is not None else None,
        ]
        for e in sources:
            if e is not None:
                eos |= set(e) if isinstance(e, (list, tuple)) else {e}
        return eos

    def _fit(self, need: int):
        d = self.dec
        if need > d.max_len:
            if not hasattr(d, "set_max_len"):
                return
            kv_mode = getattr(d, "kv_mode", None) or self.kv_mode
            if self.family == "inkling2":
                cur_b = estimate_kv_bytes(d.n_full_eff, d.n_kv_heads, d.hd, d.max_len, kv_mode)
                new_b = estimate_kv_bytes(d.n_full_eff, d.n_kv_heads, d.hd, need, kv_mode)
                self.vram_guard.check_fit(max(0, new_b - cur_b), label=f"kv max_len={need}")
                d.set_max_len(need)
            elif self.family == "gemma4_moe":
                n_l, (hd_f, nkv_f) = d.count["full"], d.geom["full"]
                cur_b = estimate_kv_bytes(n_l, nkv_f, hd_f, d.max_len, kv_mode)
                new_b = estimate_kv_bytes(n_l, nkv_f, hd_f, need, kv_mode)
                self.vram_guard.check_fit(max(0, new_b - cur_b), label=f"kv max_len={need}")
                d.set_max_len(need, vram_guard=self.vram_guard)
            elif self.family == "gemma" and hasattr(d, "count"):
                n_l, (hd, nkv) = d.count["full"], d.geom["full"]
                cur_b = estimate_kv_bytes(n_l, nkv, hd, d.max_len, kv_mode)
                new_b = estimate_kv_bytes(n_l, nkv, hd, need, kv_mode)
                self.vram_guard.check_fit(max(0, new_b - cur_b), label=f"kv max_len={need}")
                d.set_max_len(need)
            else:
                n_l = getattr(d, "n_attn", len(getattr(d, "layers", [])))
                nkv, hd = getattr(d, "nkv", 1), getattr(d, "hd", 128)
                cur_b = estimate_kv_bytes(n_l, nkv, hd, d.max_len, kv_mode)
                new_b = estimate_kv_bytes(n_l, nkv, hd, need, kv_mode)
                if self._mtp is not None:
                    mk = getattr(self._mtp, "kv_mode", "bf16")
                    cur_b += estimate_kv_bytes(1, nkv, hd, d.max_len, mk)
                    new_b += estimate_kv_bytes(1, nkv, hd, need, mk)
                self.vram_guard.check_fit(max(0, new_b - cur_b), label=f"kv max_len={need}")
                if self.family == "qwen3" and self.native_positions and need > self.native_positions:
                    d.set_max_len(need, yarn=(4.0, self.native_positions))
                else:
                    if getattr(self, "_qwen4_runner", None) is not None:
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        self._qwen4_runner = None
                    d.set_max_len(need)
            if self._assistant is not None:
                self._assistant.set_max_len(need)
            if self._dspark_drafter is not None:
                win = (2048 if need >= 16384 else 0) if self.draft_window is None else self.draft_window
                self._dspark_drafter.set_max_len(
                    need, kv_mode=("bf16" if need <= 32768 else "int8"), draft_window=win
                )
                if self._dspark is not None:
                    self._dspark.clear_graphs()
            if self._mtp is not None and hasattr(self._mtp, "ensure_len"):
                self._mtp.ensure_len()
            self.vram_guard.assert_no_spill(f"kv_fit_{need}", quiet=True)

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        max_new_tokens: int = 256,
        chat: bool = False,
        draft: str | None = None,
        stop_at_eos: bool = True,
        on_tokens=None,
        stop_event=None,
        sampling=None,
    ) -> Generation:
        """prompt: text, OpenAI messages list[dict], or token ids. draft: None uses configured default."""
        ids = self.encode(prompt, chat)
        P, n = ids.shape[0], max_new_tokens
        use_sample = sampling is not None and not sampling.is_greedy_unpenalized
        use = "none" if use_sample else (
            self.draft if draft is None else ("adaptive" if draft == "auto" and self.draft != "none" else draft)
        )
        if use == "auto":
            use = self.draft
        if use == "int4" and P + n > 8192:
            use = "none"
        if not hasattr(self.dec, "set_max_len"):
            pad = 16 if self.family == "muse_glimmer" else 8
            max_l = int(self.dec.max_len)
            if max_l > P + pad:
                n = max(1, min(n, max_l - P - pad))
            else:
                n = max(1, max_l - P)
        self._fit(P + n + 64 + 8 * (max(1, self.k) + 1))

        sparse_win = (2048 if P + n >= 16384 else 0) if self.draft_window is None else self.draft_window
        chunk = (512 if P + n <= 32768 else 256) if self.family == "inkling2" else (1024 if self.family in ("gemma", "gemma4_moe") else (2048 if P + n < 65536 else 512))
        eos_set = self._eos_ids() if stop_at_eos else set()

        prefill_s = 0.0
        streamed_live = False
        prefix_hit_tokens = 0
        lookup_drafted = 0
        lookup_accepted = 0
        if self.family == "muse_glimmer":
            t_p0 = time.perf_counter()
            t_first: list[float] = []

            def _on_mg_tok(tk: int) -> None:
                if not t_first:
                    t_first.append(time.perf_counter())
                if on_tokens is not None:
                    on_tokens([tk])

            if not use_sample and use in ("dflash2", "adaptive") and self._dflash2_runner is not None:
                self._dflash2_runner.use_cuda_graphs = self.cuda_graphs
                self._dflash2_runner.prompt_lookup = self.prompt_lookup
                toks, st = self._dflash2_runner.generate(
                    ids, max_new_tokens=n,
                    on_token=_on_mg_tok,
                    stop_tokens=eos_set or None,
                    stop_event=stop_event,
                )
                acc = float(st["accept_rate"])
                lookup_accepted = int(st.get("lookup_hits", 0))
            else:
                use = "none"
                toks = self.dec.generate(
                    ids, max_new_tokens=n, use_cuda_graphs=self.cuda_graphs,
                    on_token=_on_mg_tok,
                    stop_tokens=eos_set or None,
                    stop_event=stop_event,
                    sampling=sampling if use_sample else None,
                )
                acc = None
            streamed_live = on_tokens is not None
            t_end = time.perf_counter()
            if t_first:
                prefill_s = t_first[0] - t_p0
                ms = (t_end - t_first[0]) * 1000.0
            else:
                prefill_s = t_end - t_p0
                ms = 0.0
            made = max(0, len(toks) - 1)
            tps = (1000.0 * made / ms) if (ms > 0 and made > 0) else float("nan")
        elif self.family == "mistral5":
            t_p0 = time.perf_counter()
            t_first: list[float] = []

            def _on_tok(tk: int) -> None:
                if not t_first:
                    t_first.append(time.perf_counter())
                if on_tokens is not None:
                    on_tokens([tk])

            if not use_sample and use in ("mtp", "adaptive") and self._mistral5_mtp is not None:
                toks, st = self._mistral5_mtp.generate(
                    ids, max_new_tokens=n,
                    use_cuda_graphs=self.cuda_graphs,
                    auto_promote=True,
                    stop_tokens=eos_set or None,
                    stop_event=stop_event,
                    on_token=_on_tok,
                )
                acc = float(st["accept_rate"])
                prefill_s = float(st.get("prefill_s", 0.0))
                ms = float(st.get("decode_s", 0.0)) * 1000.0
            else:
                use = "none"
                toks = self.dec.generate(
                    ids, max_new_tokens=n,
                    use_cuda_graphs=self.cuda_graphs,
                    auto_promote=True,
                    stop_tokens=eos_set or None,
                    stop_event=stop_event,
                    on_token=_on_tok,
                    sampling=sampling if use_sample else None,
                )
                acc = None
                t_end = time.perf_counter()
                if t_first:
                    prefill_s = t_first[0] - t_p0
                    ms = (t_end - t_first[0]) * 1000.0
                else:
                    prefill_s = t_end - t_p0
                    ms = 0.0
            streamed_live = on_tokens is not None
            made = max(0, len(toks) - 1)
            tps = (1000.0 * made / ms) if (ms > 0 and made > 0) else float("nan")
        elif self.family == "inkling2" and use in ("adaptive", "dspark") and self._dspark is not None:
            if self._dspark_drafter is not None and self._dspark_drafter.draft_window != sparse_win:
                self._dspark_drafter.set_max_len(self.dec.max_len, draft_window=sparse_win)
                self._dspark.clear_graphs()
            res = self._dspark.spec_decode_exact(
                ids, max_new=n, n_draft=self.k or 7, use_cuda_graph=self.cuda_graphs, prefill_chunk=min(chunk, 512),
                stop_tokens=eos_set or None, adaptive=(use == "adaptive" and self.adaptive_k), probe_every=32, min_round_tokens=2.1,
                on_tokens=on_tokens, stop_event=stop_event,
            )
            streamed_live = on_tokens is not None
            toks = res["tokens"]
            prefill_s = float(res["prefill_s"])
            ms = float(res["decode_s"]) * 1000.0
            made = max(0, len(toks) - 1)
            tps = float(res["tokens_per_s"])
            acc = float(res["accept_rate"])
        elif self.family == "qwen4_moe" and self.dec.dev.type == "cuda":
            from radan_engine.qwen4_decode import Qwen4MTPSpecRunner

            mtp_active = self._mtp if use in ("adaptive", "mtp") else None
            eff_k = (0 if (use == "none" or use_sample) else (self.k if self.k is not None else 3))
            k_cap = max(3 if self.prompt_lookup else 1, eff_k)
            runner = getattr(self, "_qwen4_runner", None)
            if runner is None or runner.mtp is not mtp_active or runner.k_max < k_cap:
                runner = Qwen4MTPSpecRunner(self.dec, mtp_active, k_max=k_cap)
                self._qwen4_runner = runner
            elif self._mtp is not None:
                self._mtp.ensure_len()
            res = runner.generate(
                ids, max_new_tokens=n, k=eff_k,
                adaptive=(False if use_sample else (use == "adaptive" and self.adaptive_k)),
                chunk=min(chunk, 512), stop_tokens=eos_set or None,
                use_cuda_graph=self.cuda_graphs,
                prefix_cache=self.prefix_cache,
                prompt_lookup=(False if use_sample else self.prompt_lookup),
                on_tokens=on_tokens, stop_event=stop_event,
                sampling=(sampling if use_sample else None),
            )
            streamed_live = on_tokens is not None
            toks = res["tokens"]
            prefill_s = float(res["prefill_s"])
            ms = float(res["decode_s"]) * 1000.0
            made = max(0, len(toks) - 1)
            tps = float(res["tokens_per_s"])
            acc = float(res["accept_rate"]) if (eff_k > 0 or int(res.get("lookup_drafted", 0)) > 0) else None
            prefix_hit_tokens = int(res.get("prefix_hit_tokens", 0))
            lookup_drafted = int(res.get("lookup_drafted", 0))
            lookup_accepted = int(res.get("lookup_accepted", 0))
        elif self.family in ("bonsai25", "qwen35") and self._mtp is not None and use in ("adaptive", "mtp", "tree"):
            if sparse_win > 0:
                self._mtp.set_window(draft_window=sparse_win, draft_sink=64, kv_mode="int8")
            elif self._mtp.kv is not None:
                self._mtp.set_window(draft_window=0)
            if use == "adaptive" and self.adaptive_k:
                toks, ms, made, acc, prefill_s = self._gen_mtp_adaptive(ids, n, chunk, on_tokens=on_tokens, stop_event=stop_event, eos_set=eos_set)
                streamed_live = on_tokens is not None
            elif use == "tree":
                toks, ms, made, acc, prefill_s = self._gen_mtp_tree(ids, n, chunk, on_tokens=on_tokens, stop_event=stop_event, eos_set=eos_set)
                streamed_live = on_tokens is not None
            else:
                toks, ms, made, acc, prefill_s = self._gen_mtp(ids, n, chunk, on_tokens=on_tokens, stop_event=stop_event, eos_set=eos_set)
                streamed_live = on_tokens is not None
            tps = 1000.0 * made / ms if ms > 0 else float("nan")
        elif self.family == "gemma4_moe" and self._assistant is not None and use in ("adaptive", "assistant", "tree"):
            sink_arg, win_arg = (64, sparse_win) if sparse_win > 0 else (None, None)
            if use == "tree":
                toks, ms, made, acc, prefill_s = self._gen_assistant_tree(ids, n, chunk, sink_arg, win_arg)
            else:
                toks, ms, made, acc, prefill_s = self._gen_assistant(ids, n, chunk, sink_arg, win_arg, adaptive=(use == "adaptive" and self.adaptive_k), on_tokens=on_tokens, stop_event=stop_event, eos_set=eos_set)
                streamed_live = on_tokens is not None
            tps = 1000.0 * made / ms if ms > 0 else float("nan")
        elif use == "int4":
            toks, ms, made, acc, prefill_s = self._gen_selfspec(ids, n, chunk, on_tokens=on_tokens, stop_event=stop_event, eos_set=eos_set)
            streamed_live = on_tokens is not None
            tps = 1000.0 * made / ms if ms > 0 else float("nan")
        else:
            use = "none"
            toks, ms, made, acc, prefill_s = self._gen_plain(
                ids, n, chunk, on_tokens=on_tokens, stop_event=stop_event, eos_set=eos_set,
                sampling=(sampling if use_sample else None),
            )
            streamed_live = on_tokens is not None
            tps = 1000.0 * made / ms if ms > 0 else float("nan")

        if stop_at_eos and eos_set:
            cut = next((i for i, t in enumerate(toks) if t in eos_set), None)
            toks = toks if cut is None else toks[:cut + 1]
        if on_tokens is not None and not streamed_live and toks:
            on_tokens(toks)
        text = self.tokenizer.decode(toks, skip_special_tokens=True) if self.tokenizer is not None else None

        vs = vram_stats(self.vram_guard.device)
        eff_ceil = min(self.vram_guard.ceiling_gb, vs["total_gb"] - self.vram_guard.safety_gb) if vs["total_gb"] > 0 else self.vram_guard.ceiling_gb
        eff_kv = getattr(self.dec, "kv_mode", None) or self.kv_mode or "bf16"
        info = {
            "family": self.family,
            "weights": self.weights,
            "kv_mode": eff_kv,
            "draft_mode": use,
            "k": self.k if use != "none" else 0,
            "sparse_draft_window": sparse_win if use != "none" else 0,
            "cuda_graphs": self.cuda_graphs,
            "warmup": self.warmup,
            "prefix_cache": self.prefix_cache,
            "prompt_lookup": self.prompt_lookup,
            "adaptive_k": self.adaptive_k,
            "prefix_hit_tokens": prefix_hit_tokens,
            "lookup_drafted": lookup_drafted,
            "lookup_accepted": lookup_accepted,
            "prefill_s": round(prefill_s, 4),
            "decode_ms": round(ms, 3),
            "vram_used_gb": round(vs["used_gb"], 3),
            "vram_headroom_gb": round(max(0.0, eff_ceil - vs["used_gb"]), 3),
        }
        return Generation(
            toks,
            text,
            tps,
            P,
            f"{self.family}/{self.weights}/{use}" + (f"/k={self.k}" if use != "none" else ""),
            acc,
            info=info,
        )

    def _prefill_first(self, ids, chunk):
        if self.family == "inkling2":
            return int(self.dec.prefill_chunked(ids, chunk=chunk)[-1].argmax())
        if self.family == "gemma":
            chunk = min(chunk, 1024)
        return int(self.dec.prefill_chunked(ids, chunk=chunk)[-1].argmax())

    @staticmethod
    def _timed(fn):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        a.record()
        r = fn()
        b.record()
        torch.cuda.synchronize()
        return r, a.elapsed_time(b)

    def _gen_plain(self, ids, n, chunk, on_tokens=None, stop_event=None, eos_set: set[int] | None = None, sampling=None):
        d = self.dec
        use_sample = sampling is not None and not sampling.is_greedy_unpenalized
        t0 = time.perf_counter()
        if use_sample:
            from radan_engine.stability import init_seen_counts
            lg0 = d.prefill_chunked(ids, chunk=(min(chunk, 1024) if self.family == "gemma" else chunk))
            seen = init_seen_counts(ids)
            rng = sampling.make_generator(d.dev)
            first = sampling.sample_token(lg0[-1:], seen, rng)
            seen[first] = seen.get(first, 0) + 1
        else:
            seen = None
            rng = None
            first = self._prefill_first(ids, chunk)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        if n <= 1:
            if on_tokens is not None and n == 1:
                on_tokens([first])
            return ([first] if n == 1 else []), 0.0, 0, None, prefill_s
        if (use_sample or not self.cuda_graphs) and self.family != "inkling2" and hasattr(d, "forward"):
            if on_tokens is not None:
                on_tokens([first])
            if (eos_set and first in eos_set) or (stop_event is not None and stop_event.is_set()):
                return [first], 0.0, 0, None, prefill_s
            toks = [first]
            cur = first
            pos_val = int(ids.shape[0])
            mask = torch.full((1, 1, 1, d.max_len), float("-inf"), device=d.dev, dtype=d.dtype)
            mask[..., :pos_val] = 0.0
            tok_buf = torch.empty((1,), device=d.dev, dtype=torch.long)
            pos_buf = torch.empty((1,), device=d.dev, dtype=torch.long)
            t_dec0 = time.perf_counter()
            for _ in range(1, n):
                if stop_event is not None and stop_event.is_set():
                    break
                tok_buf.fill_(cur)
                pos_buf.fill_(pos_val)
                mask[..., pos_val] = 0.0
                lg = d.forward(tok_buf, pos_buf, mask)
                if use_sample:
                    cur = sampling.sample_token(lg[-1:], seen, rng)
                    seen[cur] = seen.get(cur, 0) + 1
                else:
                    cur = int(d.greedy(lg).view(-1)[0].item()) if hasattr(d, "greedy") else int(lg[-1].argmax().item())
                toks.append(cur)
                pos_val += 1
                if on_tokens is not None:
                    on_tokens([cur])
                if eos_set and cur in eos_set:
                    break
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t_dec0) * 1000.0
            return toks, ms, max(0, len(toks) - 1), None, prefill_s
        snap = d.snapshot()
        rep, rst, buf = d.make_step(ids.shape[0], first)
        d.restore(snap)
        rst()
        out = torch.empty(n, dtype=torch.long, device=d.dev)
        out[0] = first
        if on_tokens is None and stop_event is None:
            def run():
                for i in range(1, n):
                    rep()
                    out[i:i + 1].copy_(buf["tok"].view(-1)[:1])
            _, ms = self._timed(run)
            return out.tolist(), ms, n - 1, None, prefill_s

        if on_tokens is not None:
            on_tokens([first])
        if (eos_set and first in eos_set) or (stop_event is not None and stop_event.is_set()):
            return [first], 0.0, 0, None, prefill_s

        written = 1
        t_dec0 = time.perf_counter()
        for i in range(1, n):
            if stop_event is not None and stop_event.is_set():
                break
            rep()
            t = int(buf["tok"].view(-1)[0].item())
            out[i] = t
            written = i + 1
            if on_tokens is not None:
                on_tokens([t])
            if eos_set and t in eos_set:
                break
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t_dec0) * 1000.0
        return out[:written].tolist(), ms, max(0, written - 1), None, prefill_s

    @staticmethod
    def _stream_spec_loop(ss, n: int, on_tokens, stop_event, eos_set: set[int] | None) -> int:
        emitted_n = 0
        out_t = ss.buf["out"]
        if on_tokens is not None:
            cur_n = min(n, int(ss.buf["n_out"]))
            if cur_n > 0:
                init_toks = out_t[:cur_n].tolist()
                if eos_set:
                    cut = next((i for i, t in enumerate(init_toks) if t in eos_set), None)
                    if cut is not None:
                        on_tokens(init_toks[:cut + 1])
                        return cut + 1
                on_tokens(init_toks)
                emitted_n = cur_n
        while int(ss.buf["n_out"]) < n:
            if stop_event is not None and stop_event.is_set():
                break
            ss.graph.replay()
            cur_n = min(n, int(ss.buf["n_out"]))
            if cur_n > emitted_n:
                new_toks = out_t[emitted_n:cur_n].tolist()
                if eos_set:
                    cut = next((i for i, t in enumerate(new_toks) if t in eos_set), None)
                    if cut is not None:
                        if on_tokens is not None:
                            on_tokens(new_toks[:cut + 1])
                        return emitted_n + cut + 1
                if on_tokens is not None:
                    on_tokens(new_toks)
                emitted_n = cur_n
        return min(n, int(ss.buf["n_out"]))

    def _gen_selfspec(self, ids, n, chunk, on_tokens=None, stop_event=None, eos_set: set[int] | None = None):
        from radan_engine.self_spec import SelfSpecDecoder

        d = self.dec
        t0 = time.perf_counter()
        first = self._prefill_first(ids, chunk)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        snap = d.snapshot()
        ss = SelfSpecDecoder(d, self.k, (), (), max_new=n, draft_w4=True)
        ss.capture(ids, first)
        d.restore(snap)
        ss.start(ids, first)

        final_n = [n]
        def run():
            if on_tokens is None and stop_event is None:
                while int(ss.buf["n_out"]) < n:
                    ss.graph.replay()
                final_n[0] = min(n, int(ss.buf["n_out"]))
            else:
                final_n[0] = self._stream_spec_loop(ss, n, on_tokens, stop_event, eos_set)
        _, ms = self._timed(run)
        acc = int(ss.buf["accepted"]) / max(1, int(ss.buf["rounds"]) * self.k)
        made = max(0, int(ss.buf["n_out"]) - 1)
        toks = ss.buf["out"][:final_n[0]].tolist()
        del ss
        torch.cuda.empty_cache()
        return toks, ms, made, acc, prefill_s

    def _gen_mtp(self, ids, n, chunk, on_tokens=None, stop_event=None, eos_set: set[int] | None = None):
        from radan_engine.mtp_spec import MTPSelfSpec

        d = self.dec
        ss = MTPSelfSpec(d, self._mtp, self.k, max_new=n)
        P = ids.shape[0]
        t0 = time.perf_counter()
        f1, hl = ss.prefill_long(ids, chunk=chunk)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        sm = d.snapshot()

        def reset():
            d.restore(sm)
            ss.reset(P, f1, hl)
        ss.capture(ids, reset)
        reset()

        final_n = [n]
        def run():
            if on_tokens is None and stop_event is None:
                while int(ss.buf["n_out"]) < n:
                    ss.graph.replay()
                final_n[0] = min(n, int(ss.buf["n_out"]))
            else:
                final_n[0] = self._stream_spec_loop(ss, n, on_tokens, stop_event, eos_set)
        _, ms = self._timed(run)
        acc = int(ss.buf["accepted"]) / max(1, int(ss.buf["rounds"]) * self.k)
        made = max(0, int(ss.buf["n_out"]) - 1)
        toks = ss.buf["out"][:final_n[0]].tolist()
        del ss
        torch.cuda.empty_cache()
        return toks, ms, made, acc, prefill_s

    def _gen_mtp_adaptive(self, ids, n, chunk, on_tokens=None, stop_event=None, eos_set: set[int] | None = None):
        from radan_engine.adaptive_spec import AdaptiveSpecRunner
        from radan_engine.mtp_spec import MTPSpecLadder

        d = self.dec
        ladder = MTPSpecLadder(d, self._mtp, ks=(0, 2, 3, 4), max_new=n)
        P = ids.shape[0]
        t0 = time.perf_counter()
        f1, hl = ladder.prefill_long(ids, chunk=chunk)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        sm = d.snapshot()

        def reset():
            d.restore(sm)
            ladder.reset(P, f1, hl)
        ladder.capture(reset)
        ar = AdaptiveSpecRunner(ladder.handles())
        ar.calibrate(reset)
        reset()
        stats, ms = self._timed(lambda: ar.run(n, on_tokens=on_tokens, stop_event=stop_event, eos_set=eos_set))
        used_n = min(n, stats.total_tokens)
        made = max(0, used_n - 1)
        toks = ladder.buf["out"][:used_n].tolist()
        acc = stats.accept_rate
        del ladder
        torch.cuda.empty_cache()
        return toks, ms, made, acc, prefill_s

    def _gen_mtp_tree(self, ids, n, chunk, on_tokens=None, stop_event=None, eos_set: set[int] | None = None):
        from radan_engine.mtp_spec import MTPTreeSpec

        d = self.dec
        ts = MTPTreeSpec(d, self._mtp, max_new=n)
        P = ids.shape[0]
        t0 = time.perf_counter()
        f1, hl = ts.prefill_long(ids, chunk=chunk)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        sm = d.snapshot()

        def reset():
            d.restore(sm)
            ts.reset(P, f1, hl)
        ts.capture(reset)
        reset()

        final_n = [n]
        def run():
            if on_tokens is None and stop_event is None:
                while int(ts.buf["n_out"]) < n:
                    ts.graph.replay()
                final_n[0] = min(n, int(ts.buf["n_out"]))
            else:
                final_n[0] = self._stream_spec_loop(ts, n, on_tokens, stop_event, eos_set)
        _, ms = self._timed(run)
        acc = int(ts.buf["accepted"]) / max(1, int(ts.buf["rounds"]) * 3)
        made = max(0, int(ts.buf["n_out"]) - 1)
        toks = ts.buf["out"][:final_n[0]].tolist()
        del ts
        torch.cuda.empty_cache()
        return toks, ms, made, acc, prefill_s

    def _gen_assistant(self, ids, n, chunk, sink, window, adaptive: bool, on_tokens=None, stop_event=None, eos_set: set[int] | None = None):
        from radan_engine.adaptive_spec import AdaptiveSpecRunner
        from radan_engine.gemma4_assistant import Gemma4AssistantLadder

        d = self.dec
        ks = (0, 2, 3, 4) if adaptive else (0, self.k or 4)
        ladder = Gemma4AssistantLadder(d, self._assistant, ks=ks, sink=sink, window=window, max_new=n)
        P = ids.shape[0]
        t0 = time.perf_counter()
        f1, hl = ladder.prefill_long(ids, chunk=chunk)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        sm = d.snapshot()

        def reset():
            d.restore(sm)
            ladder.reset(P, f1, hl)
        ladder.capture(reset)
        if adaptive:
            ar = AdaptiveSpecRunner(ladder.spec_handles())
            ar.calibrate(reset)
            reset()
            stats, ms = self._timed(lambda: ar.run(n, on_tokens=on_tokens, stop_event=stop_event, eos_set=eos_set))
            used_n = min(n, stats.total_tokens)
            made = max(0, used_n - 1)
            acc = stats.accept_rate
            toks = ladder.buf["out"][:used_n].tolist()
        else:
            k_use = self.k or 4
            reset()
            (_, rnds, acc_n), ms = self._timed(lambda: ladder.generate_fixed(k_use, n))
            made = int(ladder.buf["n_out"]) - 1
            acc = acc_n / max(1, rnds * k_use)
            toks = ladder.buf["out"][:n].tolist()
            if on_tokens is not None and toks:
                on_tokens(toks)
        del ladder
        torch.cuda.empty_cache()
        return toks, ms, made, acc, prefill_s

    def _gen_assistant_tree(self, ids, n, chunk, sink, window):
        from radan_engine.gemma4_assistant import Gemma4AssistantTreeSpec

        d = self.dec
        ts = Gemma4AssistantTreeSpec(d, self._assistant, sink=sink, window=window, max_new=n)
        P = ids.shape[0]
        t0 = time.perf_counter()
        f1, hl = ts.prefill_long(ids, chunk=chunk)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        sm = d.snapshot()

        def reset():
            d.restore(sm)
            ts.reset(P, f1, hl)
        ts.capture(reset)
        reset()
        (_, rnds, acc_n), ms = self._timed(lambda: ts.generate(n))
        made = int(ts.buf["n_out"]) - 1
        acc = acc_n / max(1, rnds * 3)
        toks = ts.buf["out"][:n].tolist()
        del ts
        torch.cuda.empty_cache()
        return toks, ms, made, acc, prefill_s
