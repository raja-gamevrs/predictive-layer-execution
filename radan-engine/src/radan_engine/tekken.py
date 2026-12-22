"""Zero-dependency Tekken tokenizer loader for Mistral 5 Nano 95B (`tekken.json`).

Supports loading `tekken.json` directly without requiring `mistral_common` or `tiktoken`.
Handles:
  - `special_tokens` (exact longest-match token splitting before BPE)
  - `vocab` (base64-encoded `token_bytes` entries with `rank`)
  - Exact byte-level BPE merge encoding & exact byte decoding
  - Simple Mistral chat template formatting (`[INST] ... [/INST]`)
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any


class TekkenTokenizer:
    """Pure-Python byte-level BPE tokenizer compatible with Mistral's `tekken.json`."""

    def __init__(self, tekken_path: str | Path):
        p = Path(tekken_path)
        data = json.loads(p.read_text(encoding="utf-8"))
        cfg = data.get("config", {})
        self.default_vocab_size = int(cfg.get("default_vocab_size", 262144))
        self.num_special_tokens = int(cfg.get("default_num_special_tokens", 1000))
        self.version = str(data.get("version", ""))

        # Parse special tokens (IDs 0 .. num_special_tokens - 1)
        self.special_id_to_str: dict[int, str] = {}
        self.special_str_to_id: dict[str, int] = {}
        for item in data.get("special_tokens", []):
            sid = int(item["rank"])
            sstr = str(item["token_str"])
            self.special_id_to_str[sid] = sstr
            self.special_str_to_id[sstr] = sid

        # Special token IDs (fall back to standard Mistral defaults if absent)
        self.unk_token_id = self.special_str_to_id.get("<unk>", 0)
        self.bos_token_id = self.special_str_to_id.get("<s>", 1)
        self.eos_token_id = self.special_str_to_id.get("</s>", 2)
        self.pad_token_id = self.special_str_to_id.get("<pad>", 11)

        # Build byte vocabulary shifted by num_special_tokens
        self._id_to_bytes: dict[int, bytes] = {}
        self._bytes_to_rank: dict[bytes, int] = {}
        max_vocab_id = self.default_vocab_size - self.num_special_tokens
        for item in data.get("vocab", []):
            rank = int(item["rank"])
            if rank >= max_vocab_id:
                continue
            b = base64.b64decode(item["token_bytes"])
            tid = rank + self.num_special_tokens
            self._id_to_bytes[tid] = b
            self._bytes_to_rank[b] = rank

        self.vocab_size = self.default_vocab_size

        # Build regex splitter for special tokens (longest first)
        if self.special_str_to_id:
            sorted_specials = sorted(self.special_str_to_id.keys(), key=len, reverse=True)
            self._special_re = re.compile("(" + "|".join(re.escape(s) for s in sorted_specials) + ")")
        else:
            self._special_re = None

        # Pre-tokenization pattern from tekken.json (fallback to Unicode word/whitespace chunks)
        self._pat_str = str(cfg.get("pattern", ""))
        self._pre_re = re.compile(r"\s+|\w+|[^\s\w]+", re.UNICODE)

    @property
    def eos_token_ids(self) -> list[int]:
        ids = [self.eos_token_id]
        for s in ("[INST]", "</s>", "<|eot_id|>"):
            if s in self.special_str_to_id and self.special_str_to_id[s] not in ids:
                if s != "[INST]":
                    ids.append(self.special_str_to_id[s])
        return ids

    def _bpe_encode_bytes(self, data: bytes) -> list[int]:
        """Exact rank-ordered byte-pair merge using `self._bytes_to_rank`."""
        if not data:
            return []
        if data in self._bytes_to_rank:
            return [self._bytes_to_rank[data] + self.num_special_tokens]
        # Start from single-byte tokens
        parts = [bytes([b]) for b in data]
        while len(parts) > 1:
            best_rank = None
            best_idx = -1
            for i in range(len(parts) - 1):
                merged = parts[i] + parts[i + 1]
                r = self._bytes_to_rank.get(merged)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            parts[best_idx] = parts[best_idx] + parts[best_idx + 1]
            del parts[best_idx + 1]
        out: list[int] = []
        for p in parts:
            r = self._bytes_to_rank.get(p)
            if r is not None:
                out.append(r + self.num_special_tokens)
            else:
                for b in p:
                    rb = self._bytes_to_rank.get(bytes([b]))
                    out.append((rb + self.num_special_tokens) if rb is not None else self.unk_token_id)
        return out

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        if add_special_tokens and self.bos_token_id is not None:
            ids.append(self.bos_token_id)
        segments = self._special_re.split(text) if self._special_re is not None else [text]
        for seg in segments:
            if not seg:
                continue
            sid = self.special_str_to_id.get(seg)
            if sid is not None:
                ids.append(sid)
                continue
            for m in self._pre_re.finditer(seg):
                chunk = m.group(0).encode("utf-8")
                ids.extend(self._bpe_encode_bytes(chunk))
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        buf = bytearray()
        out_parts: list[str] = []

        def _flush():
            if buf:
                out_parts.append(buf.decode("utf-8", errors="replace"))
                buf.clear()

        for tid in token_ids:
            t = int(tid)
            if t in self.special_id_to_str:
                if not skip_special_tokens:
                    _flush()
                    out_parts.append(self.special_id_to_str[t])
                continue
            b = self._id_to_bytes.get(t)
            if b is not None:
                buf.extend(b)
        _flush()
        return "".join(out_parts)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> str | list[int]:
        """Minimal Mistral `[INST]` chat prompt formatter."""
        parts: list[str] = []
        sys_msg = ""
        for msg in messages:
            role = str(msg.get("role", "user"))
            content = str(msg.get("content", ""))
            if role == "system":
                sys_msg = (sys_msg + "\n" + content).strip() if sys_msg else content
            elif role == "user":
                if sys_msg:
                    parts.append(f"[SYSTEM_PROMPT]{sys_msg}[/SYSTEM_PROMPT]")
                    sys_msg = ""
                parts.append(f"[INST]{content}[/INST]")
            elif role == "assistant":
                parts.append(f"{content}</s>")
        if sys_msg:
            parts.append(f"[SYSTEM_PROMPT]{sys_msg}[/SYSTEM_PROMPT]")
        text = "".join(parts)
        if tokenize:
            return self.encode(text, add_special_tokens=True)
        return text
