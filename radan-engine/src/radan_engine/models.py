"""Local model discovery, GGUF multi-shard deduplication, and resolution for radan_engine."""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from radan_engine.engine import _detect_family, _is_modelopt_nvfp4, _is_packed

_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_SKIP_DIRS = {".cache", ".git", "__pycache__", ".venv", "venv", "node_modules"}


@dataclass
class ModelEntry:
    id: str
    name: str
    path: str
    family: str
    format: str
    size_gb: float
    has_mtp: bool = False
    supports_batched: bool = False
    assistant_path: str | None = None
    recommended_modes: list[str] = field(default_factory=lambda: ["single"])
    shards: int = 1
    missing_shards: int = 0
    has_tokenizer: bool = True
    scan_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _dir_weights_size(d: Path) -> tuple[bool, int, int]:
    has_weights = False
    total = 0
    shard_count = 0
    try:
        with os.scandir(d) as it:
            for entry in it:
                if not entry.is_file():
                    continue
                low = entry.name.lower()
                if low.endswith(".safetensors") or low.endswith(".bin"):
                    has_weights = True
                    total += entry.stat().st_size
                    if "index.json" not in low:
                        shard_count += 1
    except OSError:
        return False, 0, 0
    return has_weights, total, max(1, shard_count) if has_weights else 0


def _dir_has_tokenizer(d: Path) -> bool:
    for sub in (d, d / "tokenizer-compat"):
        if (sub / "tokenizer.json").is_file() or (sub / "tokenizer_config.json").is_file() or (sub / "tekken.json").is_file():
            return True
    return False


def _make_model_id(rel_parent: Path, name: str, used: set[str]) -> str:
    parts = [p for p in rel_parent.parts if p and p != "."]
    if parts:
        candidate = f"{parts[0]}/{name}"
    else:
        candidate = name
    if candidate in used:
        candidate = f"{'/'.join(parts)}/{name}" if parts else name
    if candidate in used:
        idx = 2
        base = candidate
        while f"{base}#{idx}" in used:
            idx += 1
        candidate = f"{base}#{idx}"
    used.add(candidate)
    return candidate


def _inspect_hf_dir(d: Path, root: Path, used_ids: set[str]) -> ModelEntry | None:
    has_weights, total_bytes, shard_count = _dir_weights_size(d)
    if not has_weights:
        return None
    try:
        family, cfg = _detect_family(d)
    except Exception:
        return None

    if family == "mistral5":
        fmt = "mxfp4_mxfp8"
    elif _is_modelopt_nvfp4(cfg, d):
        fmt = "nvfp4"
    elif _is_packed(cfg):
        fmt = "packed_int4"
    else:
        fmt = "hf"

    tc = cfg.get("text_config", cfg)
    has_mtp = bool(
        int(tc.get("mtp_num_hidden_layers", 0)) > 0
        or bool(cfg.get("mtp"))
        or (d / "mtp.safetensors").exists()
        or (d / "model_mtp.safetensors").exists()
    )
    size_gb = round(total_bytes / float(1024 ** 3), 2)
    has_tok = _dir_has_tokenizer(d)
    notes: list[str] = []
    if family == "mistral5":
        notes.append("Tiered RTX 5090 VRAM + 64 GB System RAM expert caching (MXFP4 routed experts + MXFP8 dense + MTP-3).")
    elif size_gb > 45.0:
        notes.append(f"Large {size_gb:.1f} GB checkpoint exceeds a single 32 GB GPU.")
    if not has_tok:
        notes.append("Tokenizer files missing in directory.")
    supports_batched = family == "qwen4_moe"
    rec = ["single", "tri", "boxed"] if supports_batched else ["single"]
    try:
        rel_parent = d.parent.relative_to(root)
    except ValueError:
        rel_parent = Path()
    name = d.name
    mid = _make_model_id(rel_parent, name, used_ids)
    return ModelEntry(
        id=mid,
        name=name,
        path=str(d),
        family=family,
        format=fmt,
        size_gb=size_gb,
        has_mtp=has_mtp,
        supports_batched=supports_batched,
        recommended_modes=rec,
        shards=shard_count,
        missing_shards=0,
        has_tokenizer=has_tok,
        scan_notes=notes,
    )


def _inspect_gguf_file(f: Path, root: Path, used_ids: set[str]) -> ModelEntry | None:
    m = _SHARD_RE.match(f.name)
    expected_shards = 1
    found_shards = 1
    if m:
        prefix, shard_idx, shard_total = m.group(1), m.group(2), m.group(3)
        if shard_idx != "00001":
            return None
        clean_name = prefix
        expected_shards = max(1, int(shard_total))
        total_bytes = 0
        found_shards = 0
        try:
            for sib in f.parent.iterdir():
                sm = _SHARD_RE.match(sib.name)
                if sm and sm.group(1) == prefix and sm.group(3) == shard_total:
                    total_bytes += sib.stat().st_size
                    found_shards += 1
        except OSError:
            total_bytes = f.stat().st_size
            found_shards = 1
    else:
        clean_name = f.stem
        try:
            total_bytes = f.stat().st_size
        except OSError:
            total_bytes = 0

    try:
        family, meta = _detect_family(f)
    except Exception:
        return None

    has_mtp = bool(
        int(meta.get("qwen4exp.nextn_predict_layers", 0)) > 0
        or int(meta.get("qwen35.nextn_predict_layers", 0)) > 0
    )
    missing_shards = max(0, expected_shards - found_shards)
    size_gb = round(total_bytes / float(1024 ** 3), 2)
    has_tok = _dir_has_tokenizer(f.parent) or (
        family == "qwen4_moe" and _dir_has_tokenizer(Path(r"G:\models\RadixArk\Qwen4-35B-A3B-NVFP4"))
    ) or bool(meta.get("tokenizer.ggml.tokens"))
    notes: list[str] = []
    if missing_shards > 0:
        notes.append(f"Incomplete GGUF split: missing {missing_shards} of {expected_shards} shards.")
    if size_gb > 45.0:
        notes.append(f"Large {size_gb:.1f} GB checkpoint exceeds a single 32 GB GPU.")
    if not has_tok:
        notes.append("No companion tokenizer found; provide tokenizer_path when loading.")
    supports_batched = family == "qwen4_moe"
    rec = ["single", "tri", "boxed"] if supports_batched else ["single"]
    try:
        rel_parent = f.parent.relative_to(root)
    except ValueError:
        rel_parent = Path()
    mid = _make_model_id(rel_parent, clean_name, used_ids)
    return ModelEntry(
        id=mid,
        name=clean_name,
        path=str(f),
        family=family,
        format="gguf",
        size_gb=size_gb,
        has_mtp=has_mtp,
        supports_batched=supports_batched,
        recommended_modes=rec,
        shards=expected_shards,
        missing_shards=missing_shards,
        has_tokenizer=has_tok,
        scan_notes=notes,
    )


def _pair_assistants(entries: list[ModelEntry], assistants: list[Path]):
    if not assistants:
        return
    for ent in entries:
        if ent.family not in ("gemma4_moe", "muse_glimmer"):
            continue
        ent_p = Path(ent.path)
        best: Path | None = None
        for asst in assistants:
            prefix = asst.name[:-len("-assistant")].lower()
            prefix_core = prefix.replace("-it", "")
            cand_text = f"{ent.name} {ent_p.parent.name}".lower()
            if prefix_core in cand_text or ("26b" in prefix_core and "26b" in cand_text and ent.family == "gemma4_moe"):
                if asst.parent == ent_p.parent or asst.parent == ent_p.parent.parent:
                    best = asst
                    break
                if best is None:
                    best = asst
        if best is not None:
            ent.assistant_path = str(best)


def scan_models(root_dir: str | Path, max_depth: int = 4) -> list[ModelEntry]:
    """Scan `root_dir` for supported HF and GGUF models, deduplicating multi-shard GGUFs."""
    root = Path(root_dir)
    if not root.exists():
        return []

    used_ids: set[str] = set()
    entries: list[ModelEntry] = []
    assistants: list[Path] = []

    if root.is_file():
        if root.suffix.lower() == ".gguf":
            ent = _inspect_gguf_file(root, root.parent, used_ids)
            if ent is not None:
                entries.append(ent)
        return entries

    def _walk(cur: Path, depth: int):
        if depth > max_depth:
            return
        cfg = cur / "config.json"
        prm = cur / "params.json"
        if cfg.is_file() or prm.is_file():
            if cur.name.lower().endswith("-assistant"):
                has_w, _, _ = _dir_weights_size(cur)
                if has_w:
                    assistants.append(cur)
                return
            ent = _inspect_hf_dir(cur, root, used_ids)
            if ent is not None:
                entries.append(ent)
                return

        try:
            items = sorted(os.scandir(cur), key=lambda e: e.name.lower())
        except OSError:
            return

        for item in items:
            if item.is_dir():
                if item.name in _SKIP_DIRS or item.name.startswith("."):
                    continue
                _walk(Path(item.path), depth + 1)
            elif item.is_file() and item.name.lower().endswith(".gguf"):
                ent = _inspect_gguf_file(Path(item.path), root, used_ids)
                if ent is not None:
                    entries.append(ent)

    _walk(root, 0)
    _pair_assistants(entries, assistants)
    entries.sort(key=lambda e: (not e.supports_batched, e.family, e.id.lower()))
    return entries


def resolve_model_path(
    spec: str, models_dir: str | Path | None = None
) -> tuple[str, str | None]:
    """Resolve an explicit path or discovered model ID/name into `(path, assistant_path)`."""
    p = Path(spec)
    if p.exists():
        assistant: str | None = None
        if models_dir:
            for ent in scan_models(models_dir):
                if Path(ent.path) == p:
                    assistant = ent.assistant_path
                    break
        return str(p), assistant

    search_root = Path(models_dir) if models_dir else (Path(r"G:\models") if Path(r"G:\models").exists() else Path("."))
    entries = scan_models(search_root)
    low = spec.strip().lower()
    for ent in entries:
        if ent.id.lower() == low or ent.name.lower() == low:
            return ent.path, ent.assistant_path
    # Partial substring match fallback if unique
    matches = [ent for ent in entries if low in ent.id.lower() or low in ent.name.lower()]
    if len(matches) == 1:
        return matches[0].path, matches[0].assistant_path
    raise FileNotFoundError(f"Could not find model {spec!r} as path or under {search_root}")
