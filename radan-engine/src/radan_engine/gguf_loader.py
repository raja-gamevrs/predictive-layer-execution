"""Zero-copy mmap GGUF v2/v3 reader and quantized block loaders for radan_engine.

Supports streaming tensor loads onto CUDA for GGML formats:
  F32 (0), F16 (1), BF16 (30), I8 (24), I16 (25), I32 (26)
  Q4_0 (2): 32 weights/block (2B fp16 scale + 16B lo/hi nibbles) -> (q_packed uint8, scales fp16)
  Q8_0 (8): 32 weights/block (2B fp16 scale + 32B int8) -> (q int8, scales fp16)
  Q6_K (14): 256 weights/block (210B) -> vectorized dequantizer (and row-sliced embedding lookup)
  Q4_K (12): 256 weights/block (144B) -> vectorized dequantizer
  Q5_K (13): 256 weights/block (176B) -> vectorized dequantizer (and row-sliced embedding lookup)
  IQ4_NL (20): 32 weights/block (18B) -> vectorized dequantizer (and row-sliced PLE table lookup)
  IQ4_XS (23): 256 weights/block (136B) -> vectorized dequantizer
  Q2_0 (42): 64 weights/block (2B fp16 scale + 16B packed 2-bit quants -1..+2) -> (q_packed uint8, scales fp16)
"""

from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_0 = 2
GGML_Q4_1 = 3
GGML_Q8_0 = 8
GGML_Q2_K = 10
GGML_Q3_K = 11
GGML_Q4_K = 12
GGML_Q5_K = 13
GGML_Q6_K = 14
GGML_IQ4_NL = 20
GGML_IQ4_XS = 23
GGML_I8 = 24
GGML_I16 = 25
GGML_I32 = 26
GGML_BF16 = 30
GGML_TQ1_0 = 34
GGML_TQ2_0 = 35
GGML_Q2_0 = 42

GGML_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 8: "Q8_0",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    20: "IQ4_NL", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 42: "Q2_0",
}

# (block_elements, block_bytes)
GGML_BLOCK_INFO = {
    GGML_F32: (1, 4),
    GGML_F16: (1, 2),
    GGML_Q4_0: (32, 18),
    GGML_Q4_1: (32, 20),
    GGML_Q8_0: (32, 34),
    GGML_Q2_K: (256, 84),
    GGML_Q3_K: (256, 110),
    GGML_Q4_K: (256, 144),
    GGML_Q5_K: (256, 176),
    GGML_Q6_K: (256, 210),
    GGML_IQ4_NL: (32, 18),
    GGML_IQ4_XS: (256, 136),
    GGML_I8: (1, 1),
    GGML_I16: (1, 2),
    GGML_I32: (1, 4),
    GGML_BF16: (1, 2),
    GGML_TQ1_0: (256, 54),
    GGML_TQ2_0: (256, 66),
    GGML_Q2_0: (64, 18),
}


@dataclass(frozen=True)
class GGUFTensorInfo:
    name: str
    dims: tuple[int, ...]   # GGML order (innermost first)
    shape: tuple[int, ...]  # PyTorch row-major order (reversed dims)
    ggml_type: int
    offset: int             # relative to data_offset
    nbytes: int

    @property
    def type_name(self) -> str:
        return GGML_NAMES.get(self.ggml_type, f"TYPE_{self.ggml_type}")


def _read_u32(buf, pos: int) -> tuple[int, int]:
    return struct.unpack_from("<I", buf, pos)[0], pos + 4


def _read_u64(buf, pos: int) -> tuple[int, int]:
    return struct.unpack_from("<Q", buf, pos)[0], pos + 8


def _read_str(buf, pos: int) -> tuple[str, int]:
    n, pos = _read_u64(buf, pos)
    s = bytes(buf[pos:pos + n]).decode("utf-8", errors="replace")
    return s, pos + n


_SCALAR_FMTS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h",
    4: "<I", 5: "<i", 6: "<f", 7: "<?",
    10: "<Q", 11: "<q", 12: "<d",
}


def _read_kv_val(buf, pos: int, vtype: int) -> tuple[Any, int]:
    if vtype == 8:
        return _read_str(buf, pos)
    if vtype == 9:
        etype, pos = _read_u32(buf, pos)
        cnt, pos = _read_u64(buf, pos)
        if etype in _SCALAR_FMTS:
            fmt = _SCALAR_FMTS[etype]
            sz = struct.calcsize(fmt)
            vals = list(struct.unpack_from("<" + fmt[1:] * cnt, buf, pos)) if cnt else []
            return vals, pos + sz * cnt
        arr = []
        for _ in range(cnt):
            v, pos = _read_kv_val(buf, pos, etype)
            arr.append(v)
        return arr, pos
    fmt = _SCALAR_FMTS.get(vtype)
    if fmt is None:
        raise ValueError(f"unknown GGUF metadata type {vtype}")
    return struct.unpack_from(fmt, buf, pos)[0], pos + struct.calcsize(fmt)


def tensor_nbytes(dims: tuple[int, ...], ggml_type: int) -> int:
    if ggml_type not in GGML_BLOCK_INFO:
        raise ValueError(f"unsupported GGML type {ggml_type} ({GGML_NAMES.get(ggml_type, '?')})")
    nel = 1
    for d in dims:
        nel *= d
    bs, bbytes = GGML_BLOCK_INFO[ggml_type]
    assert nel % bs == 0, f"tensor nel={nel} not divisible by block_size={bs} for type {ggml_type}"
    return (nel // bs) * bbytes


class GGUFFile:
    """Memory-mapped GGUF v2/v3 file with lazy zero-copy tensor views."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._fp = open(self.path, "rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        mm = self._mm
        if mm[:4] != b"GGUF":
            raise ValueError(f"{self.path} is not a GGUF file (magic={mm[:4]!r})")
        pos = 4
        self.version, pos = _read_u32(mm, pos)
        if self.version == 1:
            raise ValueError("GGUF v1 is not supported")
        n_tensors, pos = _read_u64(mm, pos)
        n_kv, pos = _read_u64(mm, pos)
        self.meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key, pos = _read_str(mm, pos)
            vtype, pos = _read_u32(mm, pos)
            val, pos = _read_kv_val(mm, pos, vtype)
            self.meta[key] = val
        align = int(self.meta.get("general.alignment", 32))
        raw_tensors = []
        for _ in range(n_tensors):
            name, pos = _read_str(mm, pos)
            nd, pos = _read_u32(mm, pos)
            dims = tuple(struct.unpack_from(f"<{nd}Q", mm, pos))
            pos += 8 * nd
            gtype, pos = _read_u32(mm, pos)
            offset, pos = _read_u64(mm, pos)
            raw_tensors.append((name, dims, gtype, offset))
        self.data_offset = ((pos + align - 1) // align) * align
        self.tensors: dict[str, GGUFTensorInfo] = {}
        for name, dims, gtype, offset in raw_tensors:
            nb = tensor_nbytes(dims, gtype) if gtype in GGML_BLOCK_INFO else 0
            self.tensors[name] = GGUFTensorInfo(
                name=name,
                dims=dims,
                shape=tuple(reversed(dims)),
                ggml_type=gtype,
                offset=offset,
                nbytes=nb,
            )

    def close(self):
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> "GGUFFile":
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def read_raw(self, name: str) -> np.ndarray:
        """Return a read-only uint8 numpy view over the tensor's raw bytes."""
        info = self.tensors[name]
        start = self.data_offset + info.offset
        return np.frombuffer(self._mm, dtype=np.uint8, count=info.nbytes, offset=start)

    def read_tensor(self, name: str, device: str | torch.device = "cpu", dtype: torch.dtype | None = None) -> torch.Tensor:
        """Load an unquantized tensor (F32, F16, BF16, I8, I16, I32) as a torch.Tensor."""
        info = self.tensors[name]
        raw = self.read_raw(name)
        g = info.ggml_type
        if g == GGML_F32:
            arr = raw.view(np.float32).reshape(info.shape)
            t = torch.from_numpy(arr.copy())
        elif g == GGML_F16:
            arr = raw.view(np.float16).reshape(info.shape)
            t = torch.from_numpy(arr.copy())
        elif g == GGML_BF16:
            arr = raw.view(np.uint16).reshape(info.shape)
            t = torch.from_numpy(arr.copy()).view(torch.bfloat16)
        elif g == GGML_I8:
            t = torch.from_numpy(raw.view(np.int8).reshape(info.shape).copy())
        elif g == GGML_I16:
            t = torch.from_numpy(raw.view(np.int16).reshape(info.shape).copy())
        elif g == GGML_I32:
            t = torch.from_numpy(raw.view(np.int32).reshape(info.shape).copy())
        elif g == GGML_Q6_K:
            t = dequant_q6_k(raw, info.shape, device="cpu", dtype=dtype or torch.bfloat16)
        elif g == GGML_Q4_K:
            t = dequant_q4_k(raw, info.shape, device="cpu", dtype=dtype or torch.bfloat16)
        elif g == GGML_Q5_K:
            t = dequant_q5_k(raw, info.shape, device="cpu", dtype=dtype or torch.bfloat16)
        elif g == GGML_IQ4_NL:
            t = dequant_iq4_nl(raw, info.shape, device="cpu", dtype=dtype or torch.bfloat16)
        elif g == GGML_IQ4_XS:
            t = dequant_iq4_xs(raw, info.shape, device="cpu", dtype=dtype or torch.bfloat16)
        elif g == GGML_Q4_0:
            t = dequant_q4_0(raw, info.shape, device="cpu", dtype=dtype or torch.bfloat16)
        elif g == GGML_Q8_0:
            t = dequant_q8_0(raw, info.shape, device="cpu", dtype=dtype or torch.bfloat16)
        elif g == GGML_Q2_0:
            t = dequant_q2_0(raw, info.shape, device="cpu", dtype=dtype or torch.bfloat16)
        else:
            raise ValueError(f"read_tensor unsupported GGML type {info.type_name} for {name}")
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype)
        return t.to(device)

    def load_q4_0(self, name: str, device: str | torch.device = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
        """Load a Q4_0 tensor as coalesced (q_packed uint8 (*lead, K//2), scales fp16 (*lead, K//32))."""
        info = self.tensors[name]
        assert info.ggml_type == GGML_Q4_0, f"{name} is {info.type_name}, expected Q4_0"
        return unpack_q4_0_blocks(self.read_raw(name), info.shape, device=device)

    def load_q8_0(self, name: str, device: str | torch.device = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
        """Load a Q8_0 tensor as (q int8 (*lead, K), scales fp16 (*lead, K//32))."""
        info = self.tensors[name]
        assert info.ggml_type == GGML_Q8_0, f"{name} is {info.type_name}, expected Q8_0"
        return unpack_q8_0_blocks(self.read_raw(name), info.shape, device=device)

    def load_q2_0(self, name: str, device: str | torch.device = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
        """Load a Q2_0 tensor as coalesced (q_packed uint8 (*lead, K//4), scales fp16 (*lead, K//64))."""
        info = self.tensors[name]
        assert info.ggml_type == GGML_Q2_0, f"{name} is {info.type_name}, expected Q2_0"
        return unpack_q2_0_blocks(self.read_raw(name), info.shape, device=device)

    def load_q6_k(self, name: str, device: str | torch.device = "cuda") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load a Q6_K tensor as coalesced (ql uint8, qh uint8, sc int8, d fp16)."""
        info = self.tensors[name]
        assert info.ggml_type == GGML_Q6_K, f"{name} is {info.type_name}, expected Q6_K"
        return unpack_q6_k_blocks(self.read_raw(name), info.shape, device=device)


# ---- block unpackers & reference dequantizers ----------------------------------------------------

def unpack_q4_0_blocks(raw: np.ndarray, shape: tuple[int, ...], device: str | torch.device = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    """Raw Q4_0 bytes -> (q_packed uint8 (*lead, K//2), scales fp16 (*lead, K//32)).
    Each 16-byte block holds elements 0..15 in low nibbles and 16..31 in high nibbles.
    """
    *lead, K = shape
    assert K % 32 == 0
    blk = raw.reshape(*lead, K // 32, 18)
    d = torch.from_numpy(blk[..., :2].copy()).view(torch.float16).squeeze(-1).to(device)
    qs = torch.from_numpy(np.ascontiguousarray(blk[..., 2:])).reshape(*lead, K // 2).to(device)
    return qs, d


def unpack_q8_0_blocks(raw: np.ndarray, shape: tuple[int, ...], device: str | torch.device = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    *lead, K = shape
    assert K % 32 == 0
    blk = raw.reshape(*lead, K // 32, 34)
    d = torch.from_numpy(blk[..., :2].copy()).view(torch.float16).squeeze(-1).to(device)
    qs = torch.from_numpy(np.ascontiguousarray(blk[..., 2:]).view(np.int8)).reshape(*lead, K).to(device)
    return qs, d


def unpack_q2_0_blocks(raw: np.ndarray, shape: tuple[int, ...], device: str | torch.device = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    """Raw Q2_0 bytes -> (q_packed uint8 (*lead, K//4), scales fp16 (*lead, K//64)).
    Each byte holds 4 consecutive 2-bit codes in bits [0:2], [2:4], [4:6], [6:8]; value = (q - 1) * d.
    """
    *lead, K = shape
    assert K % 64 == 0
    blk = raw.reshape(*lead, K // 64, 18)
    d = torch.from_numpy(blk[..., :2].copy()).view(torch.float16).squeeze(-1).to(device)
    qs = torch.from_numpy(np.ascontiguousarray(blk[..., 2:])).reshape(*lead, K // 4).to(device)
    return qs, d


def dequant_q4_0(raw: np.ndarray, shape: tuple[int, ...], device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    qs, d = unpack_q4_0_blocks(raw, shape, device="cpu")
    *lead, K = shape
    b = qs.view(*lead, K // 32, 16)
    lo = (b & 0x0F).to(torch.int32) - 8
    hi = (b >> 4).to(torch.int32) - 8
    w = torch.cat([lo, hi], dim=-1).float() * d.float()[..., None]
    return w.view(*shape).to(device=device, dtype=dtype)


def dequant_q8_0(raw: np.ndarray, shape: tuple[int, ...], device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    qs, d = unpack_q8_0_blocks(raw, shape, device="cpu")
    *lead, K = shape
    w = qs.view(*lead, K // 32, 32).float() * d.float()[..., None]
    return w.view(*shape).to(device=device, dtype=dtype)


def dequant_q2_0(raw: np.ndarray, shape: tuple[int, ...], device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    qs, d = unpack_q2_0_blocks(raw, shape, device="cpu")
    *lead, K = shape
    b = qs.view(*lead, K // 64, 16).to(torch.int32)
    q0 = (b & 0x03) - 1
    q1 = ((b >> 2) & 0x03) - 1
    q2 = ((b >> 4) & 0x03) - 1
    q3 = ((b >> 6) & 0x03) - 1
    w = torch.stack([q0, q1, q2, q3], dim=-1).reshape(*lead, K // 64, 64).float() * d.float()[..., None]
    return w.view(*shape).to(device=device, dtype=dtype)


def dequant_q6_k(raw: np.ndarray, shape: tuple[int, ...], device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact match to llama.cpp dequantize_row_q6_K."""
    *lead, K = shape
    assert K % 256 == 0
    nb_per_row = K // 256
    lead_n = 1
    for s in lead:
        lead_n *= s
    total_blocks = lead_n * nb_per_row
    blk = raw.reshape(total_blocks, 210)
    ql = blk[:, :128].reshape(total_blocks, 2, 64)
    qh = blk[:, 128:192].reshape(total_blocks, 2, 32)
    sc = blk[:, 192:208].view(np.int8).reshape(total_blocks, 2, 8).astype(np.float32)
    d = blk[:, 208:210].view(np.float16).astype(np.float32)  # (total_blocks, 1)

    ql_0 = ql[:, :, :32]
    ql_1 = ql[:, :, 32:64]
    q1 = ((ql_0 & 0x0F) | (((qh >> 0) & 3) << 4)).astype(np.int16) - 32
    q2 = ((ql_1 & 0x0F) | (((qh >> 2) & 3) << 4)).astype(np.int16) - 32
    q3 = ((ql_0 >> 4) | (((qh >> 4) & 3) << 4)).astype(np.int16) - 32
    q4 = ((ql_1 >> 4) | (((qh >> 6) & 3) << 4)).astype(np.int16) - 32

    is_idx = np.arange(32) // 16  # 0 for 0..15, 1 for 16..31
    s0 = sc[:, :, is_idx + 0]
    s2 = sc[:, :, is_idx + 2]
    s4 = sc[:, :, is_idx + 4]
    s6 = sc[:, :, is_idx + 6]

    out = np.empty((total_blocks, 2, 128), dtype=np.float32)
    out[:, :, 0:32] = q1 * s0
    out[:, :, 32:64] = q2 * s2
    out[:, :, 64:96] = q3 * s4
    out[:, :, 96:128] = q4 * s6
    out *= d[:, None, :]
    t = torch.from_numpy(out.reshape(*shape)).to(device=device, dtype=dtype)
    return t


def unpack_q6_k_blocks(
    raw: np.ndarray,
    shape: tuple[int, ...],
    device: str | torch.device = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Raw Q6_K bytes -> (ql uint8 (*lead, K//2), qh uint8 (*lead, K//4), sc int8 (*lead, K//16), d fp16 (*lead, K//256))."""
    *lead, K = shape
    assert K % 256 == 0, f"K={K} must be divisible by 256 for Q6_K"
    blk = raw.reshape(*lead, K // 256, 210)
    ql = torch.from_numpy(np.ascontiguousarray(blk[..., :128])).reshape(*lead, K // 2).to(device)
    qh = torch.from_numpy(np.ascontiguousarray(blk[..., 128:192])).reshape(*lead, K // 4).to(device)
    sc = torch.from_numpy(np.ascontiguousarray(blk[..., 192:208]).view(np.int8)).reshape(*lead, K // 16).to(device)
    d = torch.from_numpy(blk[..., 208:210].copy()).view(torch.float16).squeeze(-1).to(device)
    return ql, qh, sc, d


def dequant_q6_k_rows(gguf: GGUFFile, name: str, row_ids: torch.Tensor | np.ndarray, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Dequantize only selected rows of a 2D Q6_K matrix (e.g. token_embd lookup without full dequant)."""
    info = gguf.tensors[name]
    assert info.ggml_type == GGML_Q6_K and len(info.shape) == 2
    V, K = info.shape
    row_bytes = (K // 256) * 210
    raw = gguf.read_raw(name).reshape(V, row_bytes)
    ids_np = row_ids.detach().cpu().numpy() if isinstance(row_ids, torch.Tensor) else np.asarray(row_ids)
    dev = row_ids.device if isinstance(row_ids, torch.Tensor) else "cpu"
    sub = np.ascontiguousarray(raw[ids_np])
    return dequant_q6_k(sub, (*ids_np.shape, K), device=dev, dtype=dtype)


KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def _unpack_k4_scales(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack 8 6-bit (scale, min) pairs from (..., 12) uint8 k-quant scales."""
    sc = np.empty((*scales.shape[:-1], 8), dtype=np.float32)
    mn = np.empty((*scales.shape[:-1], 8), dtype=np.float32)
    sc[..., 0:4] = scales[..., 0:4] & 63
    mn[..., 0:4] = scales[..., 4:8] & 63
    sc[..., 4:8] = (scales[..., 8:12] & 0x0F) | ((scales[..., 0:4] >> 6) << 4)
    mn[..., 4:8] = (scales[..., 8:12] >> 4) | ((scales[..., 4:8] >> 6) << 4)
    return sc, mn


def dequant_q4_k(raw: np.ndarray, shape: tuple[int, ...], device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact match to llama.cpp dequantize_row_q4_K."""
    *lead, K = shape
    assert K % 256 == 0
    lead_n = 1
    for s in lead:
        lead_n *= s
    tb = lead_n * (K // 256)
    blk = raw.reshape(tb, 144)
    d = blk[:, 0:2].view(np.float16).astype(np.float32)      # (tb, 1)
    dmin = blk[:, 2:4].view(np.float16).astype(np.float32)   # (tb, 1)
    sc, mn = _unpack_k4_scales(blk[:, 4:16])                 # (tb, 8)
    qs = blk[:, 16:144].reshape(tb, 4, 32)
    q_lo = (qs & 0x0F).astype(np.float32)
    q_hi = (qs >> 4).astype(np.float32)
    dl = d * sc
    ml = dmin * mn
    out = np.empty((tb, 4, 2, 32), dtype=np.float32)
    out[:, :, 0, :] = dl[:, 0::2, None] * q_lo - ml[:, 0::2, None]
    out[:, :, 1, :] = dl[:, 1::2, None] * q_hi - ml[:, 1::2, None]
    return torch.from_numpy(out.reshape(*shape)).to(device=device, dtype=dtype)


def dequant_q5_k(raw: np.ndarray, shape: tuple[int, ...], device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact match to llama.cpp dequantize_row_q5_K."""
    *lead, K = shape
    assert K % 256 == 0
    lead_n = 1
    for s in lead:
        lead_n *= s
    tb = lead_n * (K // 256)
    blk = raw.reshape(tb, 176)
    d = blk[:, 0:2].view(np.float16).astype(np.float32)
    dmin = blk[:, 2:4].view(np.float16).astype(np.float32)
    sc, mn = _unpack_k4_scales(blk[:, 4:16])
    qh = blk[:, 16:48]                                       # (tb, 32)
    qs = blk[:, 48:176].reshape(tb, 4, 32)
    bits_lo = ((qh[:, None, :] >> (2 * np.arange(4, dtype=np.uint8)[None, :, None])) & 1).astype(np.float32) * 16.0
    bits_hi = ((qh[:, None, :] >> (2 * np.arange(4, dtype=np.uint8)[None, :, None] + 1)) & 1).astype(np.float32) * 16.0
    q_lo = (qs & 0x0F).astype(np.float32) + bits_lo
    q_hi = (qs >> 4).astype(np.float32) + bits_hi
    dl = d * sc
    ml = dmin * mn
    out = np.empty((tb, 4, 2, 32), dtype=np.float32)
    out[:, :, 0, :] = dl[:, 0::2, None] * q_lo - ml[:, 0::2, None]
    out[:, :, 1, :] = dl[:, 1::2, None] * q_hi - ml[:, 1::2, None]
    return torch.from_numpy(out.reshape(*shape)).to(device=device, dtype=dtype)


def dequant_iq4_nl(raw: np.ndarray, shape: tuple[int, ...], device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact match to llama.cpp dequantize_row_iq4_nl."""
    *lead, K = shape
    assert K % 32 == 0
    lead_n = 1
    for s in lead:
        lead_n *= s
    tb = lead_n * (K // 32)
    blk = raw.reshape(tb, 18)
    d = blk[:, 0:2].view(np.float16).astype(np.float32)      # (tb, 1)
    qs = blk[:, 2:18]
    out = np.empty((tb, 2, 16), dtype=np.float32)
    out[:, 0, :] = KVALUES_IQ4NL[qs & 0x0F] * d
    out[:, 1, :] = KVALUES_IQ4NL[qs >> 4] * d
    return torch.from_numpy(out.reshape(*shape)).to(device=device, dtype=dtype)


def dequant_iq4_xs(raw: np.ndarray, shape: tuple[int, ...], device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact match to llama.cpp dequantize_row_iq4_xs."""
    *lead, K = shape
    assert K % 256 == 0
    lead_n = 1
    for s in lead:
        lead_n *= s
    tb = lead_n * (K // 256)
    blk = raw.reshape(tb, 136)
    d = blk[:, 0:2].view(np.float16).astype(np.float32)      # (tb, 1)
    sh = blk[:, 2:4].view(np.uint16)                         # (tb, 1)
    sl = blk[:, 4:8]                                         # (tb, 4)
    ib = np.arange(8, dtype=np.uint16)[None, :]
    sl_nib = (sl[:, np.arange(8) // 2] >> (4 * (np.arange(8) & 1))[None, :]) & 0x0F
    sh_bits = ((sh >> (2 * ib)) & 3) << 4
    ls = (sl_nib.astype(np.int32) | sh_bits.astype(np.int32)) - 32
    dl = d * ls.astype(np.float32)                           # (tb, 8)
    qs = blk[:, 8:136].reshape(tb, 8, 16)
    out = np.empty((tb, 8, 2, 16), dtype=np.float32)
    out[:, :, 0, :] = KVALUES_IQ4NL[qs & 0x0F] * dl[:, :, None]
    out[:, :, 1, :] = KVALUES_IQ4NL[qs >> 4] * dl[:, :, None]
    return torch.from_numpy(out.reshape(*shape)).to(device=device, dtype=dtype)


def _dequant_rows_mmap(gguf: GGUFFile, name: str, expected_type: int, block_elems: int, block_bytes: int, dequant_fn, row_ids: torch.Tensor | np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    info = gguf.tensors[name]
    assert info.ggml_type == expected_type and len(info.shape) == 2, f"{name}: {info.type_name} {info.shape}"
    V, K = info.shape
    row_bytes = (K // block_elems) * block_bytes
    raw = gguf.read_raw(name).reshape(V, row_bytes)
    ids_np = row_ids.detach().cpu().numpy() if isinstance(row_ids, torch.Tensor) else np.asarray(row_ids)
    dev = row_ids.device if isinstance(row_ids, torch.Tensor) else "cpu"
    sub = np.ascontiguousarray(raw[ids_np])
    return dequant_fn(sub, (*ids_np.shape, K), device=dev, dtype=dtype)


def dequant_q5_k_rows(gguf: GGUFFile, name: str, row_ids: torch.Tensor | np.ndarray, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Dequantize only selected rows of a 2D Q5_K matrix (mmap zero-copy row lookup)."""
    return _dequant_rows_mmap(gguf, name, GGML_Q5_K, 256, 176, dequant_q5_k, row_ids, dtype)


def dequant_iq4_nl_rows(gguf: GGUFFile, name: str, row_ids: torch.Tensor | np.ndarray, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Dequantize only selected rows of a 2D IQ4_NL matrix (mmap zero-copy row lookup)."""
    return _dequant_rows_mmap(gguf, name, GGML_IQ4_NL, 32, 18, dequant_iq4_nl, row_ids, dtype)


def dequant_q4_k_rows(gguf: GGUFFile, name: str, row_ids: torch.Tensor | np.ndarray, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Dequantize only selected rows of a 2D Q4_K matrix (mmap zero-copy row lookup)."""
    return _dequant_rows_mmap(gguf, name, GGML_Q4_K, 256, 144, dequant_q4_k, row_ids, dtype)


_IQ4NL_TORCH_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_iq4nl_lut(device: torch.device) -> torch.Tensor:
    lut = _IQ4NL_TORCH_CACHE.get(device)
    if lut is None:
        lut = torch.tensor(KVALUES_IQ4NL, device=device, dtype=torch.float32)
        _IQ4NL_TORCH_CACHE[device] = lut
    return lut


def _unpack_k4_scales_torch(scales_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s = scales_u8.to(torch.int32)
    sc = torch.empty((*s.shape[:-1], 8), device=s.device, dtype=torch.float32)
    mn = torch.empty((*s.shape[:-1], 8), device=s.device, dtype=torch.float32)
    sc[..., 0:4] = (s[..., 0:4] & 63).float()
    mn[..., 0:4] = (s[..., 4:8] & 63).float()
    sc[..., 4:8] = ((s[..., 8:12] & 0x0F) | ((s[..., 0:4] >> 6) << 4)).float()
    mn[..., 4:8] = ((s[..., 8:12] >> 4) | ((s[..., 4:8] >> 6) << 4)).float()
    return sc, mn


def dequant_raw_gpu(
    raw_u8_np: np.ndarray,
    ggml_type: int,
    shape: tuple[int, ...],
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Fast vectorized CUDA dequantization from raw uint8 GGML blocks (Q4_K / Q5_K / Q6_K / IQ4_XS / Q8_0 / BF16 / F16 / F32)."""
    dev = torch.device(device)
    *lead, K = shape
    lead_n = 1
    for s in lead:
        lead_n *= s
    raw_t = torch.from_numpy(np.array(raw_u8_np, copy=True)).to(dev)

    if ggml_type == GGML_Q4_K:
        tb = lead_n * (K // 256)
        blk = raw_t.view(tb, 144)
        d = blk[:, 0:2].contiguous().view(torch.float16).float()
        dmin = blk[:, 2:4].contiguous().view(torch.float16).float()
        sc, mn = _unpack_k4_scales_torch(blk[:, 4:16])
        qs = blk[:, 16:144].view(tb, 4, 32).to(torch.int32)
        dl = d * sc
        ml = dmin * mn
        out = torch.empty((tb, 4, 2, 32), device=dev, dtype=torch.float32)
        out[:, :, 0, :] = dl[:, 0::2, None] * (qs & 0x0F).float() - ml[:, 0::2, None]
        out[:, :, 1, :] = dl[:, 1::2, None] * (qs >> 4).float() - ml[:, 1::2, None]
        return out.view(*shape).to(dtype)

    if ggml_type == GGML_Q5_K:
        tb = lead_n * (K // 256)
        blk = raw_t.view(tb, 176)
        d = blk[:, 0:2].contiguous().view(torch.float16).float()
        dmin = blk[:, 2:4].contiguous().view(torch.float16).float()
        sc, mn = _unpack_k4_scales_torch(blk[:, 4:16])
        qh = blk[:, 16:48].to(torch.int32)
        qs = blk[:, 48:176].view(tb, 4, 32).to(torch.int32)
        sh_idx = torch.arange(4, device=dev, dtype=torch.int32)[None, :, None]
        b_lo = ((qh[:, None, :] >> (2 * sh_idx)) & 1).float() * 16.0
        b_hi = ((qh[:, None, :] >> (2 * sh_idx + 1)) & 1).float() * 16.0
        dl = d * sc
        ml = dmin * mn
        out = torch.empty((tb, 4, 2, 32), device=dev, dtype=torch.float32)
        out[:, :, 0, :] = dl[:, 0::2, None] * ((qs & 0x0F).float() + b_lo) - ml[:, 0::2, None]
        out[:, :, 1, :] = dl[:, 1::2, None] * ((qs >> 4).float() + b_hi) - ml[:, 1::2, None]
        return out.view(*shape).to(dtype)

    if ggml_type == GGML_Q6_K:
        tb = lead_n * (K // 256)
        blk = raw_t.view(tb, 210)
        ql = blk[:, :128].view(tb, 2, 64).to(torch.int32)
        qh = blk[:, 128:192].view(tb, 2, 32).to(torch.int32)
        sc = blk[:, 192:208].contiguous().view(torch.int8).view(tb, 2, 8).float()
        d = blk[:, 208:210].contiguous().view(torch.float16).float()
        ql_0 = ql[:, :, :32]
        ql_1 = ql[:, :, 32:64]
        q1 = ((ql_0 & 0x0F) | (((qh >> 0) & 3) << 4)).float() - 32.0
        q2 = ((ql_1 & 0x0F) | (((qh >> 2) & 3) << 4)).float() - 32.0
        q3 = ((ql_0 >> 4) | (((qh >> 4) & 3) << 4)).float() - 32.0
        q4 = ((ql_1 >> 4) | (((qh >> 6) & 3) << 4)).float() - 32.0
        is_idx = torch.arange(32, device=dev, dtype=torch.long) // 16
        out = torch.empty((tb, 2, 128), device=dev, dtype=torch.float32)
        out[:, :, 0:32] = q1 * sc[:, :, is_idx + 0]
        out[:, :, 32:64] = q2 * sc[:, :, is_idx + 2]
        out[:, :, 64:96] = q3 * sc[:, :, is_idx + 4]
        out[:, :, 96:128] = q4 * sc[:, :, is_idx + 6]
        out *= d[:, None, :]
        return out.view(*shape).to(dtype)

    if ggml_type == GGML_IQ4_XS:
        tb = lead_n * (K // 256)
        blk = raw_t.view(tb, 136)
        d = blk[:, 0:2].contiguous().view(torch.float16).float()
        sh = blk[:, 2:4].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        sl = blk[:, 4:8].to(torch.int32)
        ib = torch.arange(8, device=dev, dtype=torch.int32)
        sl_nib = (sl[:, ib // 2] >> (4 * (ib & 1))[None, :]) & 0x0F
        sh_bits = ((sh >> (2 * ib[None, :])) & 3) << 4
        ls = ((sl_nib | sh_bits) - 32).float()
        dl = d * ls
        qs = blk[:, 8:136].view(tb, 8, 16).to(torch.long)
        lut = _get_iq4nl_lut(dev)
        out = torch.empty((tb, 8, 2, 16), device=dev, dtype=torch.float32)
        out[:, :, 0, :] = lut[qs & 0x0F] * dl[:, :, None]
        out[:, :, 1, :] = lut[qs >> 4] * dl[:, :, None]
        return out.view(*shape).to(dtype)

    raise ValueError(f"dequant_raw_gpu unsupported GGML type {ggml_type}")
