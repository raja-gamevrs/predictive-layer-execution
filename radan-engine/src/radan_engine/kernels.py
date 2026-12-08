"""Custom GPU kernels (Triton) for the decode harness (docs/decode_levers.md, follow-up K).

q8_0_quantize   llama.cpp's Q8_0 bit for bit (quantize_row_q8_0_ref, computed on the CPU: GPU float
                division / FMA round differently): blocks of 32 along the input dim, d = max|x| / 127,
                q = roundf(x * (1 / d)) in -127..127, d stored as FP16. The weight is q * fp16(d).
w8a16           y = x W^T for x (M, K) BF16 and Q8_0 weights (q int8 (N, K), d fp16 (N, K // 32)).
                M = 1: Triton GEMV, fp32 accumulation. 2 <= M <= 16: Triton tile kernel (weights
                dequantised to BF16 per tile, tensor-core dot, fp32 accumulation). M > 16 (prefill):
                dequantise to BF16 and cuBLAS.
"""

import torch
import triton
import triton.language as tl


def q8_0_quantize(w: torch.Tensor):
    """w (N, K) float -> (q int8 (N, K), d fp16 (N, K // 32)) on w's device, bit-for-bit llama.cpp's Q8_0."""
    N, K = w.shape
    assert K % 32 == 0
    x = w.detach().to("cpu", torch.float32).view(N, K // 32, 32)
    d = x.abs().amax(-1) / 127.0
    inv = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
    y = x * inv[..., None]
    q = torch.sign(y) * torch.floor(y.abs() + 0.5)              # roundf: half away from zero
    return q.to(torch.int8).view(N, K).contiguous().to(w.device), d.to(torch.float16).contiguous().to(w.device)


def q8_0_dequantize(q, d, dtype=torch.bfloat16):
    N, K = q.shape
    return (q.view(N, K // 32, 32).float() * d.float()[..., None]).view(N, K).to(dtype)


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (2, 4, 8) for bk in (256, 512, 1024, 2048) for w in (4, 8)],
    key=["N", "K"])
@triton.jit
def _gemv_q8(x_ptr, q_ptr, d_ptr, y_ptr, N, K, BN: tl.constexpr, BK: tl.constexpr):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    nmask = rn < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < K
        w = tl.load(q_ptr + rn[:, None] * K + rk[None, :], mask=nmask[:, None] & kmask[None, :], other=0)
        rg = k0 // 32 + tl.arange(0, BK // 32)
        s = tl.load(d_ptr + rn[:, None] * (K // 32) + rg[None, :], mask=nmask[:, None] & (rg[None, :] < K // 32), other=0)
        xv = tl.load(x_ptr + rk, mask=kmask, other=0.0).to(tl.float32)
        prod = tl.reshape(w.to(tl.float32) * xv[None, :], (BN, BK // 32, 32))
        acc += tl.sum(tl.sum(prod, axis=2) * s.to(tl.float32), axis=1)
    tl.store(y_ptr + rn, acc.to(tl.bfloat16), mask=nmask)


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (16, 32, 64) for bk in (128, 256) for w in (4,)],
    key=["N", "K"])
@triton.jit
def _gemm_q8_small(x_ptr, q_ptr, d_ptr, y_ptr, M, N, K, BN: tl.constexpr, BK: tl.constexpr):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = tl.arange(0, 16)
    nmask, mmask = rn < N, rm < M
    acc = tl.zeros((16, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < K
        xt = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=mmask[:, None] & kmask[None, :], other=0.0)
        w = tl.load(q_ptr + rn[:, None] * K + rk[None, :], mask=nmask[:, None] & kmask[None, :], other=0)
        rg = k0 // 32 + tl.arange(0, BK // 32)
        s = tl.load(d_ptr + rn[:, None] * (K // 32) + rg[None, :], mask=nmask[:, None] & (rg[None, :] < K // 32), other=0)
        wd = tl.reshape(tl.reshape(w.to(tl.float32), (BN, BK // 32, 32)) * s.to(tl.float32)[:, :, None], (BN, BK))
        acc = tl.dot(xt.to(tl.bfloat16), tl.trans(wd.to(tl.bfloat16)), acc)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=mmask[:, None] & nmask[None, :])


def w8a16(x: torch.Tensor, q: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """x (M, K) BF16 @ dequant(q, d)^T -> (M, N) BF16."""
    M, K = x.shape
    N = q.shape[0]
    if M > 16:
        return torch.nn.functional.linear(x, q8_0_dequantize(q, d, x.dtype))
    x = x.contiguous()
    y = torch.empty(M, N, device=x.device, dtype=torch.bfloat16)
    if M == 1:
        _gemv_q8[lambda meta: (triton.cdiv(N, meta["BN"]),)](x, q, d, y, N, K)
    else:
        _gemm_q8_small[lambda meta: (triton.cdiv(N, meta["BN"]),)](x, q, d, y, M, N, K)
    return y


# ---- Q4_0 (32-element blocks, 16B lo/hi nibbles + fp16 scale) ------------------------------------

def q4_0_dequantize(q_packed: torch.Tensor, d: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    N, half_k = q_packed.shape
    K = half_k * 2
    b = q_packed.view(N, K // 32, 16)
    lo = (b & 0x0F).to(torch.int32) - 8
    hi = (b >> 4).to(torch.int32) - 8
    return (torch.cat([lo, hi], dim=-1).float() * d.float()[..., None]).view(N, K).to(dtype)


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (2, 4, 8) for bk in (256, 512, 1024) for w in (4, 8)],
    key=["N", "K"])
@triton.jit
def _gemv_q4_0(x_ptr, q_ptr, d_ptr, y_ptr, N, K, BN: tl.constexpr, BK: tl.constexpr):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    nmask = rn < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    half_k = K // 2
    ng_k = K // 32
    bi = tl.arange(0, BK // 32)[:, None]
    ei = tl.arange(0, 16)[None, :]
    for k0 in range(0, K, BK):
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_k
        w = tl.load(q_ptr + rn[:, None] * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0).to(tl.int32)
        w = tl.reshape(w, (BN, BK // 32, 16))
        w_lo = ((w & 15) - 8).to(tl.float32)
        w_hi = ((w >> 4) - 8).to(tl.float32)
        rg = k0 // 32 + tl.arange(0, BK // 32)
        s = tl.load(d_ptr + rn[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & (rg[None, :] < ng_k), other=0).to(tl.float32)
        idx_lo = k0 + bi * 32 + ei
        idx_hi = idx_lo + 16
        x_lo = tl.load(x_ptr + idx_lo, mask=idx_lo < K, other=0.0).to(tl.float32)
        x_hi = tl.load(x_ptr + idx_hi, mask=idx_hi < K, other=0.0).to(tl.float32)
        blk_sum = tl.sum(w_lo * x_lo[None, :, :] + w_hi * x_hi[None, :, :], axis=2)
        acc += tl.sum(blk_sum * s, axis=1)
    tl.store(y_ptr + rn, acc.to(tl.bfloat16), mask=nmask)


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (16, 32, 64) for bk in (128, 256) for w in (4,)],
    key=["N", "K"])
@triton.jit
def _gemm_q4_0_small(x_ptr, q_ptr, d_ptr, y_ptr, M, N, K, BN: tl.constexpr, BK: tl.constexpr):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = tl.arange(0, 16)
    nmask, mmask = rn < N, rm < M
    acc = tl.zeros((16, BN), dtype=tl.float32)
    half_k = K // 2
    ng_k = K // 32
    bi = tl.arange(0, BK // 32)[:, None]
    ei = tl.arange(0, 16)[None, :]
    for k0 in range(0, K, BK):
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_k
        w = tl.load(q_ptr + rn[:, None] * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0).to(tl.int32)
        w = tl.reshape(w, (BN, BK // 32, 16))
        rg = k0 // 32 + tl.arange(0, BK // 32)
        s = tl.load(d_ptr + rn[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & (rg[None, :] < ng_k), other=0).to(tl.float32)[:, :, None]
        w_lo = (((w & 15) - 8).to(tl.float32) * s).to(tl.bfloat16)
        w_hi = (((w >> 4) - 8).to(tl.float32) * s).to(tl.bfloat16)
        wd = tl.reshape(tl.join(w_lo, w_hi), (BN, BK))
        idx_lo = k0 + bi * 32 + ei
        idx_hi = idx_lo + 16
        x_lo = tl.load(x_ptr + rm[:, None, None] * K + idx_lo[None, :, :], mask=mmask[:, None, None] & (idx_lo[None, :, :] < K), other=0.0).to(tl.bfloat16)
        x_hi = tl.load(x_ptr + rm[:, None, None] * K + idx_hi[None, :, :], mask=mmask[:, None, None] & (idx_hi[None, :, :] < K), other=0.0).to(tl.bfloat16)
        xt = tl.reshape(tl.join(x_lo, x_hi), (16, BK))
        acc = tl.dot(xt, tl.trans(wd), acc)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=mmask[:, None] & nmask[None, :])


def w4_q40(x: torch.Tensor, q_packed: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """x (M, K) BF16 @ dequant_q4_0(q_packed, d)^T -> (M, N) BF16."""
    M, K = x.shape
    N = q_packed.shape[0]
    if M > 16:
        return torch.nn.functional.linear(x, q4_0_dequantize(q_packed, d, x.dtype))
    x = x.contiguous()
    y = torch.empty(M, N, device=x.device, dtype=torch.bfloat16)
    if M == 1:
        _gemv_q4_0[lambda meta: (triton.cdiv(N, meta["BN"]),)](x, q_packed, d, y, N, K)
    else:
        _gemm_q4_0_small[lambda meta: (triton.cdiv(N, meta["BN"]),)](x, q_packed, d, y, M, N, K)
    return y


# ---- Q2_0 (64-element blocks, 16B packed 2-bit codes (-1..+2) + fp16 scale) ----------------------

def q2_0_dequantize(q_packed: torch.Tensor, d: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    N, qk4 = q_packed.shape
    K = qk4 * 4
    b = q_packed.view(N, K // 64, 16).to(torch.int32)
    q0 = (b & 0x03) - 1
    q1 = ((b >> 2) & 0x03) - 1
    q2 = ((b >> 4) & 0x03) - 1
    q3 = ((b >> 6) & 0x03) - 1
    w = torch.stack([q0, q1, q2, q3], dim=-1).reshape(N, K // 64, 64).float() * d.float()[..., None]
    return w.view(N, K).to(dtype)


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (2, 4, 8) for bk in (256, 512, 1024) for w in (4, 8)],
    key=["N", "K"])
@triton.jit
def _gemv_q2_0(x_ptr, q_ptr, d_ptr, y_ptr, N, K, BN: tl.constexpr, BK: tl.constexpr):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    nmask = rn < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    qk4 = K // 4
    ng_k = K // 64
    for k0 in range(0, K, BK):
        rkq = k0 // 4 + tl.arange(0, BK // 4)
        qmask = rkq < qk4
        w = tl.load(q_ptr + rn[:, None] * qk4 + rkq[None, :], mask=nmask[:, None] & qmask[None, :], other=0).to(tl.int32)
        q0 = ((w & 3) - 1).to(tl.float32)
        q1 = (((w >> 2) & 3) - 1).to(tl.float32)
        q2 = (((w >> 4) & 3) - 1).to(tl.float32)
        q3 = (((w >> 6) & 3) - 1).to(tl.float32)
        rkx = k0 + tl.arange(0, BK // 4) * 4
        x0 = tl.load(x_ptr + rkx + 0, mask=(rkx + 0) < K, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + rkx + 1, mask=(rkx + 1) < K, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + rkx + 2, mask=(rkx + 2) < K, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + rkx + 3, mask=(rkx + 3) < K, other=0.0).to(tl.float32)
        p = q0 * x0[None, :] + q1 * x1[None, :] + q2 * x2[None, :] + q3 * x3[None, :]
        blk_sum = tl.sum(tl.reshape(p, (BN, BK // 64, 16)), axis=2)
        rg = k0 // 64 + tl.arange(0, BK // 64)
        s = tl.load(d_ptr + rn[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & (rg[None, :] < ng_k), other=0).to(tl.float32)
        acc += tl.sum(blk_sum * s, axis=1)
    tl.store(y_ptr + rn, acc.to(tl.bfloat16), mask=nmask)


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (16, 32, 64) for bk in (128, 256) for w in (4,)],
    key=["N", "K"])
@triton.jit
def _gemm_q2_0_small(x_ptr, q_ptr, d_ptr, y_ptr, M, N, K, BN: tl.constexpr, BK: tl.constexpr):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = tl.arange(0, 16)
    nmask, mmask = rn < N, rm < M
    acc = tl.zeros((16, BN), dtype=tl.float32)
    qk4 = K // 4
    ng_k = K // 64
    for k0 in range(0, K, BK):
        rkx = k0 + tl.arange(0, BK)
        xt = tl.load(x_ptr + rm[:, None] * K + rkx[None, :], mask=mmask[:, None] & (rkx[None, :] < K), other=0.0).to(tl.bfloat16)
        rkq = k0 // 4 + tl.arange(0, BK // 4)
        qmask = rkq < qk4
        w = tl.load(q_ptr + rn[:, None] * qk4 + rkq[None, :], mask=nmask[:, None] & qmask[None, :], other=0).to(tl.int32)
        w = tl.reshape(w, (BN, BK // 64, 16))
        rg = k0 // 64 + tl.arange(0, BK // 64)
        s = tl.load(d_ptr + rn[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & (rg[None, :] < ng_k), other=0).to(tl.float32)[:, :, None]
        q0 = (((w & 3) - 1).to(tl.float32) * s).to(tl.bfloat16)
        q1 = ((((w >> 2) & 3) - 1).to(tl.float32) * s).to(tl.bfloat16)
        q2 = ((((w >> 4) & 3) - 1).to(tl.float32) * s).to(tl.bfloat16)
        q3 = ((((w >> 6) & 3) - 1).to(tl.float32) * s).to(tl.bfloat16)
        wd = tl.reshape(tl.join(tl.join(q0, q2), tl.join(q1, q3)), (BN, BK))
        acc = tl.dot(xt, tl.trans(wd), acc)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=mmask[:, None] & nmask[None, :])


def w2_bonsai(x: torch.Tensor, q_packed: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """x (M, K) BF16 @ dequant_q2_0(q_packed, d)^T -> (M, N) BF16."""
    M, K = x.shape
    N = q_packed.shape[0]
    if M > 16:
        if N <= 8192:
            return torch.nn.functional.linear(x, q2_0_dequantize(q_packed, d, x.dtype))
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        for r0 in range(0, N, 8192):
            r1 = min(N, r0 + 8192)
            y[:, r0:r1] = torch.nn.functional.linear(x, q2_0_dequantize(q_packed[r0:r1], d[r0:r1], x.dtype))
        return y
    x = x.contiguous()
    y = torch.empty(M, N, device=x.device, dtype=torch.bfloat16)
    if M == 1:
        _gemv_q2_0[lambda meta: (triton.cdiv(N, meta["BN"]),)](x, q_packed, d, y, N, K)
    else:
        _gemm_q2_0_small[lambda meta: (triton.cdiv(N, meta["BN"]),)](x, q_packed, d, y, M, N, K)
    return y


def dequant_q2_0_rows(q_packed: torch.Tensor, d: torch.Tensor, ids: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """Row lookup + dequantize for Q2_0 embedding tables: q_packed (V, K//4), d (V, K//64), ids (T,) -> (T, K)."""
    T = ids.shape[0]
    K = q_packed.shape[1] * 4
    b = q_packed[ids].view(T, K // 64, 16).to(torch.int32)
    s = d[ids].float()[..., None]
    q0 = (b & 3) - 1
    q1 = ((b >> 2) & 3) - 1
    q2 = ((b >> 4) & 3) - 1
    q3 = ((b >> 6) & 3) - 1
    w = torch.stack([q0, q1, q2, q3], dim=-1).reshape(T, K // 64, 64).float() * s
    return w.reshape(T, K).to(dtype)


# ---- Block-1024 Normalized Sylvester Walsh-Hadamard Transform (prism.hadamard) -------------------

_H32_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_h32(device: torch.device) -> torch.Tensor:
    h = _H32_CACHE.get(device)
    if h is None:
        m = torch.ones((1, 1), device=device, dtype=torch.float32)
        for _ in range(5):
            m = torch.cat([torch.cat([m, m], dim=1), torch.cat([m, -m], dim=1)], dim=0)
        _H32_CACHE[device] = m.contiguous()
        h = _H32_CACHE[device]
    return h


@triton.jit
def _fwht_1024_kernel(x_ptr, s_ptr, h32_ptr, y_ptr, n_blocks_per_row, HAS_SIGNS: tl.constexpr, INVERSE: tl.constexpr):
    pid = tl.program_id(0)
    col_blk = pid % n_blocks_per_row
    r = tl.arange(0, 32)[:, None]
    c = tl.arange(0, 32)[None, :]
    rc = r * 32 + c
    h32 = tl.load(h32_ptr + rc)
    v = tl.load(x_ptr + pid * 1024 + rc).to(tl.float32)
    if HAS_SIGNS and not INVERSE:
        s = tl.load(s_ptr + col_blk * 1024 + rc).to(tl.float32)
        v = v * s
    v = tl.dot(tl.dot(h32, v, input_precision="ieee"), h32, input_precision="ieee") * 0.03125
    if HAS_SIGNS and INVERSE:
        s = tl.load(s_ptr + col_blk * 1024 + rc).to(tl.float32)
        v = v * s
    tl.store(y_ptr + pid * 1024 + rc, v.to(x_ptr.dtype.element_ty))


def fwht_1024(x: torch.Tensor, signs: torch.Tensor | None = None, inverse: bool = False) -> torch.Tensor:
    """Block-1024 normalized Sylvester Walsh-Hadamard transform along last dimension.
    Uses Kronecker factorization H_1024 = H_32 (x) H_32 via exact IEEE FP32 tensor-core tl.dot.
    inverse=False: H @ (x * signs)   (forward transform before Hadamard-folded matmul).
    inverse=True:  (H @ x) * signs   (inverse transform after latent-table row lookup).
    """
    orig_shape = x.shape
    K = orig_shape[-1]
    assert K % 1024 == 0, f"last dim {K} must be divisible by 1024"
    x2 = x.contiguous().view(-1, K)
    n_rows = x2.shape[0]
    n_blk = K // 1024
    y = torch.empty_like(x2)
    h32 = _get_h32(x2.device)
    s_ptr = signs if signs is not None else x2
    _fwht_1024_kernel[(n_rows * n_blk,)](x2, s_ptr, h32, y, n_blk, HAS_SIGNS=signs is not None, INVERSE=inverse, num_warps=4)
    return y.view(orig_shape)


# ---- Q6_K Packed Embedding Lookup & Matmul (Gemma 4 token_embd / lm_head) ------------------------

def _dequant_q6_k_tensor(ql: torch.Tensor, qh: torch.Tensor, sc: torch.Tensor, d: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """Vectorized GPU dequantize of packed Q6_K rows: (*lead, K)."""
    *lead, half_k = ql.shape
    K = half_k * 2
    nb = K // 256
    ql_i = ql.view(*lead, nb, 2, 64).to(torch.int32)
    qh_i = qh.view(*lead, nb, 2, 32).to(torch.int32)
    sc_i = sc.view(*lead, nb, 2, 8).float()
    d_i = d.view(*lead, nb, 1).float()
    ql_0, ql_1 = ql_i[..., :32], ql_i[..., 32:64]
    q1 = ((ql_0 & 15) | ((qh_i & 3) << 4)) - 32
    q2 = ((ql_1 & 15) | (((qh_i >> 2) & 3) << 4)) - 32
    q3 = ((ql_0 >> 4) | (((qh_i >> 4) & 3) << 4)) - 32
    q4 = ((ql_1 >> 4) | (((qh_i >> 6) & 3) << 4)) - 32
    q = torch.stack([q1, q2, q3, q4], dim=-2).view(*lead, nb, 2, 8, 16).float()
    w = (q * sc_i[..., None]).view(*lead, nb, 256) * d_i
    return w.reshape(*lead, K).to(dtype)


def embed_q6_k(
    ids: torch.Tensor,
    ql: torch.Tensor,
    qh: torch.Tensor,
    sc: torch.Tensor,
    d: torch.Tensor,
    scale: float = 1.0,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """CUDA-graph-safe Q6_K embedding lookup + optional scaling."""
    flat = ids.reshape(-1)
    w = _dequant_q6_k_tensor(ql[flat], qh[flat], sc[flat], d[flat], dtype=torch.float32)
    if scale != 1.0:
        w = w * scale
    return w.to(dtype).view(*ids.shape, ql.shape[1] * 2)


@triton.autotune(configs=[triton.Config({"BN": bn}, num_warps=w) for bn in (16, 32) for w in (4, 8)], key=["N", "K"])
@triton.jit
def _gemv_q6_k(x_ptr, ql_ptr, qh_ptr, sc_ptr, d_ptr, y_ptr, N, K, BN: tl.constexpr):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    nmask = rn < N
    nb = K // 256
    half_k = K // 2
    qtr_k = K // 4
    sc_k = K // 16
    acc = tl.zeros((BN,), dtype=tl.float32)
    r32 = tl.arange(0, 32)[None, :]
    r2 = tl.arange(0, 2)[None, :]
    for b0 in range(0, nb):
        db = tl.load(d_ptr + rn * nb + b0, mask=nmask, other=0.0).to(tl.float32)
        sub_acc = tl.zeros((BN,), dtype=tl.float32)
        for h in tl.static_range(2):
            bx = b0 * 256 + h * 128
            ql_0 = tl.load(ql_ptr + rn[:, None] * half_k + b0 * 128 + h * 64 + r32, mask=nmask[:, None], other=0).to(tl.int32)
            ql_1 = tl.load(ql_ptr + rn[:, None] * half_k + b0 * 128 + h * 64 + 32 + r32, mask=nmask[:, None], other=0).to(tl.int32)
            qh_h = tl.load(qh_ptr + rn[:, None] * qtr_k + b0 * 64 + h * 32 + r32, mask=nmask[:, None], other=0).to(tl.int32)
            sc_base = sc_ptr + rn[:, None] * sc_k + b0 * 16 + h * 8

            q1 = tl.reshape((((ql_0 & 15) | ((qh_h & 3) << 4)) - 32).to(tl.float32), (BN, 2, 16))
            q2 = tl.reshape((((ql_1 & 15) | (((qh_h >> 2) & 3) << 4)) - 32).to(tl.float32), (BN, 2, 16))
            q3 = tl.reshape((((ql_0 >> 4) | (((qh_h >> 4) & 3) << 4)) - 32).to(tl.float32), (BN, 2, 16))
            q4 = tl.reshape((((ql_1 >> 4) | (((qh_h >> 6) & 3) << 4)) - 32).to(tl.float32), (BN, 2, 16))

            x1 = tl.reshape(tl.load(x_ptr + bx + tl.arange(0, 32)).to(tl.float32), (2, 16))
            x2 = tl.reshape(tl.load(x_ptr + bx + 32 + tl.arange(0, 32)).to(tl.float32), (2, 16))
            x3 = tl.reshape(tl.load(x_ptr + bx + 64 + tl.arange(0, 32)).to(tl.float32), (2, 16))
            x4 = tl.reshape(tl.load(x_ptr + bx + 96 + tl.arange(0, 32)).to(tl.float32), (2, 16))

            s0 = tl.load(sc_base + r2, mask=nmask[:, None], other=0).to(tl.float32)
            s2 = tl.load(sc_base + 2 + r2, mask=nmask[:, None], other=0).to(tl.float32)
            s4 = tl.load(sc_base + 4 + r2, mask=nmask[:, None], other=0).to(tl.float32)
            s6 = tl.load(sc_base + 6 + r2, mask=nmask[:, None], other=0).to(tl.float32)

            p = (
                tl.sum(q1 * x1[None, :, :], axis=2) * s0
                + tl.sum(q2 * x2[None, :, :], axis=2) * s2
                + tl.sum(q3 * x3[None, :, :], axis=2) * s4
                + tl.sum(q4 * x4[None, :, :], axis=2) * s6
            )
            sub_acc += tl.sum(p, axis=1)
        acc += sub_acc * db
    tl.store(y_ptr + rn, acc.to(tl.bfloat16), mask=nmask)


@triton.autotune(configs=[triton.Config({"BN": bn}, num_warps=4) for bn in (16, 32)], key=["N", "K"])
@triton.jit
def _gemm_q6_k_small(x_ptr, ql_ptr, qh_ptr, sc_ptr, d_ptr, y_ptr, M, N, K, BN: tl.constexpr):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    rm = tl.arange(0, 16)
    nmask, mmask = rn < N, rm < M
    acc = tl.zeros((16, BN), dtype=tl.float32)
    nb = K // 256
    half_k = K // 2
    qtr_k = K // 4
    sc_k = K // 16
    r32 = tl.arange(0, 32)[None, :]
    r2 = tl.arange(0, 2)[None, :]
    for b0 in range(0, nb):
        db = tl.load(d_ptr + rn * nb + b0, mask=nmask, other=0.0).to(tl.float32)[:, None, None]
        for h in tl.static_range(2):
            bx = b0 * 256 + h * 128
            ql_0 = tl.load(ql_ptr + rn[:, None] * half_k + b0 * 128 + h * 64 + r32, mask=nmask[:, None], other=0).to(tl.int32)
            ql_1 = tl.load(ql_ptr + rn[:, None] * half_k + b0 * 128 + h * 64 + 32 + r32, mask=nmask[:, None], other=0).to(tl.int32)
            qh_h = tl.load(qh_ptr + rn[:, None] * qtr_k + b0 * 64 + h * 32 + r32, mask=nmask[:, None], other=0).to(tl.int32)
            sc_base = sc_ptr + rn[:, None] * sc_k + b0 * 16 + h * 8

            w1 = tl.reshape((tl.reshape((((ql_0 & 15) | ((qh_h & 3) << 4)) - 32).to(tl.float32), (BN, 2, 16)) * (tl.load(sc_base + r2, mask=nmask[:, None], other=0).to(tl.float32)[:, :, None] * db)).to(tl.bfloat16), (BN, 32))
            w2 = tl.reshape((tl.reshape((((ql_1 & 15) | (((qh_h >> 2) & 3) << 4)) - 32).to(tl.float32), (BN, 2, 16)) * (tl.load(sc_base + 2 + r2, mask=nmask[:, None], other=0).to(tl.float32)[:, :, None] * db)).to(tl.bfloat16), (BN, 32))
            w3 = tl.reshape((tl.reshape((((ql_0 >> 4) | (((qh_h >> 4) & 3) << 4)) - 32).to(tl.float32), (BN, 2, 16)) * (tl.load(sc_base + 4 + r2, mask=nmask[:, None], other=0).to(tl.float32)[:, :, None] * db)).to(tl.bfloat16), (BN, 32))
            w4 = tl.reshape((tl.reshape((((ql_1 >> 4) | (((qh_h >> 6) & 3) << 4)) - 32).to(tl.float32), (BN, 2, 16)) * (tl.load(sc_base + 6 + r2, mask=nmask[:, None], other=0).to(tl.float32)[:, :, None] * db)).to(tl.bfloat16), (BN, 32))

            x1 = tl.load(x_ptr + rm[:, None] * K + (bx + r32), mask=mmask[:, None], other=0.0).to(tl.bfloat16)
            x2 = tl.load(x_ptr + rm[:, None] * K + (bx + 32 + r32), mask=mmask[:, None], other=0.0).to(tl.bfloat16)
            x3 = tl.load(x_ptr + rm[:, None] * K + (bx + 64 + r32), mask=mmask[:, None], other=0.0).to(tl.bfloat16)
            x4 = tl.load(x_ptr + rm[:, None] * K + (bx + 96 + r32), mask=mmask[:, None], other=0.0).to(tl.bfloat16)

            acc = tl.dot(x1, tl.trans(w1), acc)
            acc = tl.dot(x2, tl.trans(w2), acc)
            acc = tl.dot(x3, tl.trans(w3), acc)
            acc = tl.dot(x4, tl.trans(w4), acc)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=mmask[:, None] & nmask[None, :])


def w6_q6k(x: torch.Tensor, ql: torch.Tensor, qh: torch.Tensor, sc: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """x (M, K) BF16 @ dequant_q6_k(ql, qh, sc, d)^T -> (M, N) BF16."""
    M, K = x.shape
    N = ql.shape[0]
    if M > 16:
        chunk = 8192
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        for r0 in range(0, N, chunk):
            r1 = min(N, r0 + chunk)
            y[:, r0:r1] = torch.nn.functional.linear(
                x, _dequant_q6_k_tensor(ql[r0:r1], qh[r0:r1], sc[r0:r1], d[r0:r1], dtype=x.dtype)
            )
        return y
    x = x.contiguous()
    y = torch.empty(M, N, device=x.device, dtype=torch.bfloat16)
    if M == 1:
        _gemv_q6_k[lambda meta: (triton.cdiv(N, meta["BN"]),)](x, ql, qh, sc, d, y, N, K)
    else:
        _gemm_q6_k_small[lambda meta: (triton.cdiv(N, meta["BN"]),)](x, ql, qh, sc, d, y, M, N, K)
    return y


# ---- Exact IEEE FP32 Triton Fused RMSNorm & Residual Kernels (Gemma 4 / Inkling 2) ----------------

@triton.jit
def _rms_norm_f32_kernel(
    x_ptr, w_ptr, y_ptr, D, eps,
    HAS_W: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    xf = tl.load(x_ptr + row * D + offs, mask=m, other=0.0).to(tl.float32)
    mean = tl.sum(xf * xf, axis=0) / D
    inv = 1.0 / tl.sqrt(mean + eps)
    y = xf * inv
    if HAS_W:
        wf = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)
        y = y * wf
    tl.store(y_ptr + row * D + offs, y.to(tl.bfloat16), mask=m)


@triton.jit
def _add_rms_norm_f32_kernel(
    h_ptr, a_ptr, wp_ptr, wn_ptr, h2_ptr, xn_ptr, D, eps,
    HAS_WP: tl.constexpr, HAS_WN: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    base = row * D + offs
    hf = tl.load(h_ptr + base, mask=m, other=0.0).to(tl.float32)
    af = tl.load(a_ptr + base, mask=m, other=0.0).to(tl.float32)
    inv_a = 1.0 / tl.sqrt(tl.sum(af * af, axis=0) / D + eps)
    an = af * inv_a
    if HAS_WP:
        an = an * tl.load(wp_ptr + offs, mask=m, other=0.0).to(tl.float32)
    h2_bf = (hf + an.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    tl.store(h2_ptr + base, h2_bf, mask=m)
    h2f = h2_bf.to(tl.float32)
    inv_n = 1.0 / tl.sqrt(tl.sum(h2f * h2f, axis=0) / D + eps)
    xn = h2f * inv_n
    if HAS_WN:
        xn = xn * tl.load(wn_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(xn_ptr + base, xn.to(tl.bfloat16), mask=m)


@triton.jit
def _add_rms_norm_triple_f32_kernel(
    h_ptr, a_ptr, wp_ptr, wa_ptr, wb_ptr, h2_ptr, xa_ptr, xb_ptr, xu_ptr, D, eps,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    base = row * D + offs
    hf = tl.load(h_ptr + base, mask=m, other=0.0).to(tl.float32)
    af = tl.load(a_ptr + base, mask=m, other=0.0).to(tl.float32)
    inv_a = 1.0 / tl.sqrt(tl.sum(af * af, axis=0) / D + eps)
    wp = tl.load(wp_ptr + offs, mask=m, other=0.0).to(tl.float32)
    h2_bf = (hf + (af * inv_a * wp).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    tl.store(h2_ptr + base, h2_bf, mask=m)
    h2f = h2_bf.to(tl.float32)
    inv_n = 1.0 / tl.sqrt(tl.sum(h2f * h2f, axis=0) / D + eps)
    base_u = h2f * inv_n
    wa = tl.load(wa_ptr + offs, mask=m, other=0.0).to(tl.float32)
    wb = tl.load(wb_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(xa_ptr + base, (base_u * wa).to(tl.bfloat16), mask=m)
    tl.store(xb_ptr + base, (base_u * wb).to(tl.bfloat16), mask=m)
    tl.store(xu_ptr + base, base_u.to(tl.bfloat16), mask=m)


@triton.jit
def _add_rms_norm_scale_f32_kernel(
    h_ptr, a_ptr, wp_ptr, s_ptr, out_ptr, D, eps,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    base = row * D + offs
    hf = tl.load(h_ptr + base, mask=m, other=0.0).to(tl.float32)
    af = tl.load(a_ptr + base, mask=m, other=0.0).to(tl.float32)
    inv_a = 1.0 / tl.sqrt(tl.sum(af * af, axis=0) / D + eps)
    wp = tl.load(wp_ptr + offs, mask=m, other=0.0).to(tl.float32)
    sc = tl.load(s_ptr).to(tl.float32)
    h2_bf = (hf + (af * inv_a * wp).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    out = (h2_bf.to(tl.float32) * sc).to(tl.bfloat16)
    tl.store(out_ptr + base, out, mask=m)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    """Exact IEEE FP32 Triton RMSNorm returning x.dtype (BF16)."""
    orig = x.shape
    D = orig[-1]
    x2 = x.contiguous().view(-1, D)
    M = x2.shape[0]
    y = torch.empty_like(x2, dtype=torch.bfloat16)
    bd = triton.next_power_of_2(D)
    nw = 8 if bd >= 2048 else 4
    w_ptr = w if w is not None else x2
    _rms_norm_f32_kernel[(M,)](x2, w_ptr, y, D, eps, HAS_W=(w is not None), BLOCK_D=bd, num_warps=nw)
    return y.view(orig)


def add_rms_norm_f32(
    h: torch.Tensor, a: torch.Tensor, w_post: torch.Tensor | None, w_next: torch.Tensor | None, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused h2 = h + norm(a, w_post), xn = norm(h2, w_next)."""
    orig = h.shape
    D = orig[-1]
    h2 = torch.empty_like(h, dtype=torch.bfloat16)
    xn = torch.empty_like(h, dtype=torch.bfloat16)
    M = h.numel() // D
    bd = triton.next_power_of_2(D)
    nw = 8 if bd >= 2048 else 4
    wp = w_post if w_post is not None else h
    wn = w_next if w_next is not None else h
    _add_rms_norm_f32_kernel[(M,)](
        h.contiguous(), a.contiguous(), wp, wn, h2, xn, D, eps,
        HAS_WP=(w_post is not None), HAS_WN=(w_next is not None), BLOCK_D=bd, num_warps=nw,
    )
    return h2, xn


def add_rms_norm_triple_f32(
    h: torch.Tensor, a: torch.Tensor, w_post: torch.Tensor, w_a: torch.Tensor, w_b: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused post-attn residual + dense norm + MoE norm + unit router norm."""
    D = h.shape[-1]
    M = h.numel() // D
    h2 = torch.empty_like(h, dtype=torch.bfloat16)
    xa = torch.empty_like(h, dtype=torch.bfloat16)
    xb = torch.empty_like(h, dtype=torch.bfloat16)
    xu = torch.empty_like(h, dtype=torch.bfloat16)
    bd = triton.next_power_of_2(D)
    nw = 8 if bd >= 2048 else 4
    _add_rms_norm_triple_f32_kernel[(M,)](
        h.contiguous(), a.contiguous(), w_post, w_a, w_b, h2, xa, xb, xu, D, eps,
        BLOCK_D=bd, num_warps=nw,
    )
    return h2, xa, xb, xu


def add_rms_norm_scale_f32(
    h: torch.Tensor, a: torch.Tensor, w_post: torch.Tensor, scalar: torch.Tensor, eps: float
) -> torch.Tensor:
    """Fused (h + norm(a, w_post)) * scalar."""
    D = h.shape[-1]
    M = h.numel() // D
    out = torch.empty_like(h, dtype=torch.bfloat16)
    bd = triton.next_power_of_2(D)
    nw = 8 if bd >= 2048 else 4
    _add_rms_norm_scale_f32_kernel[(M,)](
        h.contiguous(), a.contiguous(), w_post, scalar, out, D, eps,
        BLOCK_D=bd, num_warps=nw,
    )
    return out


# ---- ModelOpt NVFP4 (E2M1 + block-16 E4M3FN + FP32 scale2) & FP8 (E4M3FN + FP32 weight_scale) ----

@triton.jit
def _e2m1_f32(q):
    """Branchless NVFP4 E2M1 nibble (int32 0..15) -> float32."""
    mag = q & 7
    mf = mag.to(tl.float32)
    val = tl.where(mag < 4, 0.5 * mf, tl.where(mag < 6, mf - 2.0, 2.0 * (mf - 4.0)))
    return tl.where((q & 8) != 0, -val, val)


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=4, num_stages=st) for bn in (16, 32, 64, 128) for bk in (128, 256) for st in (2, 3)],
    key=["N", "K"])
@triton.jit
def _gemm_nvfp4_small(x_ptr, w_ptr, sc_ptr, s2_ptr, y_ptr, M, N, K, BN: tl.constexpr, BK: tl.constexpr):
    rm = tl.arange(0, 16)
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    mmask, nmask = rm < M, rn < N
    half_k = K // 2
    ng_k = K // 16
    acc = tl.zeros((16, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rkx = k0 + tl.arange(0, BK)
        xt = tl.load(x_ptr + rm[:, None] * K + rkx[None, :], mask=mmask[:, None] & (rkx[None, :] < K), other=0.0).to(tl.bfloat16)
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_k
        rg = k0 // 16 + tl.arange(0, BK // 16)
        gmask = rg < ng_k
        w = tl.load(w_ptr + rn[:, None] * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0, eviction_policy="evict_first")
        s = tl.load(sc_ptr + rn[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first")
        acc = tl.dot_scaled(xt, None, "bf16", tl.trans(w), s, "e2m1", acc=acc)
    s2 = tl.load(s2_ptr).to(tl.float32)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], (acc * s2).to(tl.bfloat16), mask=mmask[:, None] & nmask[None, :])


@triton.autotune(
    configs=[triton.Config({"BM": 64, "BN": bn, "BK": bk}, num_warps=w, num_stages=st) for bn in (64, 128) for bk in (128, 256) for w in (4, 8) for st in (2, 3)],
    key=["N", "K"])
@triton.jit
def _gemm_nvfp4_prefill(x_ptr, w_ptr, sc_ptr, s2_ptr, y_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    mmask, nmask = rm < M, rn < N
    half_k = K // 2
    ng_k = K // 16
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rkx = k0 + tl.arange(0, BK)
        xt = tl.load(x_ptr + rm[:, None] * K + rkx[None, :], mask=mmask[:, None] & (rkx[None, :] < K), other=0.0).to(tl.bfloat16)
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_k
        rg = k0 // 16 + tl.arange(0, BK // 16)
        gmask = rg < ng_k
        w = tl.load(w_ptr + rn[:, None] * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0, eviction_policy="evict_first")
        s = tl.load(sc_ptr + rn[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first")
        acc = tl.dot_scaled(xt, None, "bf16", tl.trans(w), s, "e2m1", acc=acc)
    s2 = tl.load(s2_ptr).to(tl.float32)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], (acc * s2).to(tl.bfloat16), mask=mmask[:, None] & nmask[None, :])


def w4_nvfp4(x: torch.Tensor, w_u8: torch.Tensor, sc_f8: torch.Tensor, scale2: torch.Tensor) -> torch.Tensor:
    """x (..., K) BF16 @ dequant_nvfp4(w_u8, sc_f8, scale2)^T -> (..., N) BF16 via Blackwell sm_120 tl.dot_scaled."""
    orig = x.shape
    K = orig[-1]
    x2 = x.contiguous().view(-1, K)
    M = x2.shape[0]
    N = w_u8.shape[0]
    y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
    if M <= 16:
        _gemm_nvfp4_small[lambda meta: (triton.cdiv(N, meta["BN"]),)](x2, w_u8, sc_f8, scale2, y, M, N, K)
    else:
        _gemm_nvfp4_prefill[lambda meta: (triton.cdiv(M, meta["BM"]), triton.cdiv(N, meta["BN"]))](x2, w_u8, sc_f8, scale2, y, M, N, K)
    return y.view(*orig[:-1], N)


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=4, num_stages=st) for bn in (16, 32, 64) for bk in (128, 256) for st in (2, 3)],
    key=["N", "K"])
@triton.jit
def _gemm_nvfp4_swiglu_small(
    x_ptr, gw_ptr, gs_ptr, gs2_ptr, uw_ptr, us_ptr, us2_ptr, y_ptr,
    M, N, K, BN: tl.constexpr, BK: tl.constexpr,
):
    rm = tl.arange(0, 16)
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    mmask, nmask = rm < M, rn < N
    half_k = K // 2
    ng_k = K // 16
    acc_g = tl.zeros((16, BN), dtype=tl.float32)
    acc_u = tl.zeros((16, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rkx = k0 + tl.arange(0, BK)
        xt = tl.load(x_ptr + rm[:, None] * K + rkx[None, :], mask=mmask[:, None] & (rkx[None, :] < K), other=0.0).to(tl.bfloat16)
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_k
        rg = k0 // 16 + tl.arange(0, BK // 16)
        gmask = rg < ng_k
        wg = tl.load(gw_ptr + rn[:, None] * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0, eviction_policy="evict_first")
        sg = tl.load(gs_ptr + rn[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first")
        acc_g = tl.dot_scaled(xt, None, "bf16", tl.trans(wg), sg, "e2m1", acc=acc_g)
        wu = tl.load(uw_ptr + rn[:, None] * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0, eviction_policy="evict_first")
        su = tl.load(us_ptr + rn[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first")
        acc_u = tl.dot_scaled(xt, None, "bf16", tl.trans(wu), su, "e2m1", acc=acc_u)
    g = acc_g * tl.load(gs2_ptr).to(tl.float32)
    u = acc_u * tl.load(us2_ptr).to(tl.float32)
    out = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], out, mask=mmask[:, None] & nmask[None, :])


def w4_nvfp4_swiglu(
    x: torch.Tensor,
    gw: torch.Tensor, gs: torch.Tensor, gs2: torch.Tensor,
    uw: torch.Tensor, us: torch.Tensor, us2: torch.Tensor,
) -> torch.Tensor:
    """Fused silu(x W_gate^T) * (x W_up^T) with both projections in ModelOpt NVFP4."""
    orig = x.shape
    K = orig[-1]
    x2 = x.contiguous().view(-1, K)
    M = x2.shape[0]
    N = gw.shape[0]
    if M > 16:
        g = w4_nvfp4(x2, gw, gs, gs2)
        u = w4_nvfp4(x2, uw, us, us2)
        return (torch.nn.functional.silu(g) * u).view(*orig[:-1], N)
    y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
    _gemm_nvfp4_swiglu_small[lambda meta: (triton.cdiv(N, meta["BN"]),)](x2, gw, gs, gs2, uw, us, us2, y, M, N, K)
    return y.view(*orig[:-1], N)


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=4, num_stages=st) for bn in (16, 32, 64, 128) for bk in (128, 256) for st in (2, 3)],
    key=["N", "K"])
@triton.jit
def _gemm_fp8_small(x_ptr, w_ptr, s_ptr, y_ptr, M, N, K, BN: tl.constexpr, BK: tl.constexpr):
    rm = tl.arange(0, 16)
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    mmask, nmask = rm < M, rn < N
    one_sc = tl.full((BN, BK // 32), 127, dtype=tl.uint8)
    acc = tl.zeros((16, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < K
        xt = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=mmask[:, None] & kmask[None, :], other=0.0).to(tl.bfloat16)
        w = tl.load(w_ptr + rn[:, None] * K + rk[None, :], mask=nmask[:, None] & kmask[None, :], other=0.0, eviction_policy="evict_first")
        acc = tl.dot_scaled(xt, None, "bf16", tl.trans(w), one_sc, "e4m3", acc=acc)
    sc = tl.load(s_ptr).to(tl.float32)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], (acc * sc).to(tl.bfloat16), mask=mmask[:, None] & nmask[None, :])


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=w) for bn in (8, 16, 32) for bk in (256, 512, 1024) for w in (4, 8)],
    key=["N", "K"])
@triton.jit
def _gemv_fp8(x_ptr, w_ptr, s_ptr, y_ptr, N, K, BN: tl.constexpr, BK: tl.constexpr):
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    nmask = rn < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < K
        w = tl.load(w_ptr + rn[:, None] * K + rk[None, :], mask=nmask[:, None] & kmask[None, :], other=0.0, eviction_policy="evict_first").to(tl.float32)
        xv = tl.load(x_ptr + rk, mask=kmask, other=0.0).to(tl.float32)
        acc += tl.sum(w * xv[None, :], axis=1)
    sc = tl.load(s_ptr).to(tl.float32)
    tl.store(y_ptr + rn, (acc * sc).to(tl.bfloat16), mask=nmask)


def w8_fp8(x: torch.Tensor, w_f8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """x (..., K) BF16 @ (w_f8 * w_scale)^T -> (..., N) BF16 via batch-invariant sm_120 tl.dot_scaled (M<=16) or _scaled_mm (M>16)."""
    orig = x.shape
    K = orig[-1]
    x2 = x.contiguous().view(-1, K)
    M = x2.shape[0]
    N = w_f8.shape[0]
    if x2.is_cuda and M <= 16 and w_f8.is_contiguous() and (K % 32 == 0):
        y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
        _gemm_fp8_small[lambda meta: (triton.cdiv(N, meta["BN"]),)](x2, w_f8, w_scale, y, M, N, K)
        return y.view(*orig[:-1], N)
    if x2.is_cuda and M > 16 and w_f8.is_contiguous() and (K % 16 == 0) and (N % 16 == 0):
        pad = (-M) % 16
        xs = x2.float().abs().amax().clamp(min=1e-12) / 448.0
        xq = (x2.float() / xs).to(torch.float8_e4m3fn)
        if pad:
            xq = torch.nn.functional.pad(xq, (0, 0, 0, pad))
        y = torch._scaled_mm(xq, w_f8.t(), scale_a=xs.reshape(()), scale_b=w_scale.reshape(()), out_dtype=torch.bfloat16)[:M]
        return y.view(*orig[:-1], N)
    if M == 1:
        y = torch.empty((1, N), device=x.device, dtype=torch.bfloat16)
        _gemv_fp8[lambda meta: (triton.cdiv(N, meta["BN"]),)](x2, w_f8, w_scale, y, N, K)
        return y.view(*orig[:-1], N)
    w_bf = (w_f8.float() * w_scale.float()).to(x2.dtype)
    return torch.nn.functional.linear(x2, w_bf).view(*orig[:-1], N)


def fp8_row_quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D weight (N, K) -> (w_f8 float8_e4m3fn (N, K), row_scale float32 (N,)) per output row."""
    wf = w.detach().float()
    amax = wf.abs().amax(dim=1).clamp_min(1e-12)
    row_scale = (amax / 448.0).to(torch.float32).contiguous()
    w_f8 = (wf / row_scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return w_f8, row_scale


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=4, num_stages=st) for bn in (32, 64, 128) for bk in (128, 256) for st in (2, 3)],
    key=["N", "K"])
@triton.jit
def _gemm_fp8_row_small(x_ptr, w_ptr, rs_ptr, y_ptr, M, N, K, BN: tl.constexpr, BK: tl.constexpr):
    rm = tl.arange(0, 16)
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    mmask, nmask = rm < M, rn < N
    one_sc = tl.full((BN, BK // 32), 127, dtype=tl.uint8)
    acc = tl.zeros((16, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < K
        xt = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=mmask[:, None] & kmask[None, :], other=0.0).to(tl.bfloat16)
        w = tl.load(w_ptr + rn[:, None] * K + rk[None, :], mask=nmask[:, None] & kmask[None, :], other=0.0, eviction_policy="evict_first")
        acc = tl.dot_scaled(xt, None, "bf16", tl.trans(w), one_sc, "e4m3", acc=acc)
    rs = tl.load(rs_ptr + rn, mask=nmask, other=0.0).to(tl.float32)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], (acc * rs[None, :]).to(tl.bfloat16), mask=mmask[:, None] & nmask[None, :])


@triton.autotune(
    configs=[triton.Config({"BN": bn, "BK": bk}, num_warps=4, num_stages=st) for bn in (16, 32, 64) for bk in (128, 256) for st in (2, 3)],
    key=["N", "K", "SPLIT_K"])
@triton.jit
def _gemm_fp8_row_small_splitk(x_ptr, w_ptr, part_ptr, M, N, K, SPLIT_K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    sk = tl.program_id(1)
    rm = tl.arange(0, 16)
    rn = pid_n * BN + tl.arange(0, BN)
    mmask, nmask = rm < M, rn < N
    one_sc = tl.full((BN, BK // 32), 127, dtype=tl.uint8)
    acc = tl.zeros((16, BN), dtype=tl.float32)
    k_per_sk = K // SPLIT_K
    k_start = sk * k_per_sk
    for k_off in range(0, k_per_sk, BK):
        rk = k_start + k_off + tl.arange(0, BK)
        kmask = rk < (k_start + k_per_sk)
        xt = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=mmask[:, None] & kmask[None, :], other=0.0).to(tl.bfloat16)
        w = tl.load(w_ptr + rn[:, None] * K + rk[None, :], mask=nmask[:, None] & kmask[None, :], other=0.0, eviction_policy="evict_first")
        acc = tl.dot_scaled(xt, None, "bf16", tl.trans(w), one_sc, "e4m3", acc=acc)
    tl.store(part_ptr + sk * (16 * N) + rm[:, None] * N + rn[None, :], acc, mask=mmask[:, None] & nmask[None, :])


@triton.jit
def _fp8_row_splitk_reduce(part_ptr, rs_ptr, y_ptr, N, SPLIT_K: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        acc += tl.load(part_ptr + sk * (16 * N) + m * N + rn, mask=nmask, other=0.0)
    rs = tl.load(rs_ptr + rn, mask=nmask, other=0.0).to(tl.float32)
    tl.store(y_ptr + m * N + rn, (acc * rs).to(tl.bfloat16), mask=nmask)


_FP8_SPLITK_BUFS: dict[tuple[torch.device, int, int], torch.Tensor] = {}


@triton.autotune(
    configs=[triton.Config({"BM": 64, "BN": bn, "BK": bk}, num_warps=w, num_stages=st) for bn in (64, 128) for bk in (128, 256) for w in (4, 8) for st in (2, 3)],
    key=["m_bucket", "N", "K"])
@triton.jit
def _gemm_fp8_row_prefill(x_ptr, w_ptr, rs_ptr, y_ptr, M, N, K, m_bucket, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    mmask, nmask = rm < M, rn < N
    one_sc = tl.full((BN, BK // 32), 127, dtype=tl.uint8)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        kmask = rk < K
        xt = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=mmask[:, None] & kmask[None, :], other=0.0).to(tl.bfloat16)
        w = tl.load(w_ptr + rn[:, None] * K + rk[None, :], mask=nmask[:, None] & kmask[None, :], other=0.0, eviction_policy="evict_first")
        acc = tl.dot_scaled(xt, None, "bf16", tl.trans(w), one_sc, "e4m3", acc=acc)
    rs = tl.load(rs_ptr + rn, mask=nmask, other=0.0).to(tl.float32)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], (acc * rs[None, :]).to(tl.bfloat16), mask=mmask[:, None] & nmask[None, :])


def w8_fp8_row(x: torch.Tensor, w_f8: torch.Tensor, row_scale: torch.Tensor) -> torch.Tensor:
    """x (..., K) BF16 @ (w_f8 * row_scale[:, None])^T -> (..., N) BF16 via sm_120 tl.dot_scaled."""
    orig = x.shape
    K = orig[-1]
    x2 = x.contiguous().view(-1, K)
    M = x2.shape[0]
    N = w_f8.shape[0]
    if x2.is_cuda and w_f8.is_contiguous() and (K % 32 == 0):
        y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
        if M <= 16:
            split_k = 8 if (N <= 512 and K >= 2048) else (4 if (N <= 4096 and K >= 1024) else 1)
            if split_k > 1 and (K % (split_k * 128) == 0):
                bkey = (x.device, split_k, N)
                part = _FP8_SPLITK_BUFS.get(bkey)
                if part is None:
                    part = torch.empty((split_k, 16, N), device=x.device, dtype=torch.float32)
                    _FP8_SPLITK_BUFS[bkey] = part
                _gemm_fp8_row_small_splitk[lambda meta: (triton.cdiv(N, meta["BN"]), split_k)](
                    x2, w_f8, part, M, N, K, split_k
                )
                _fp8_row_splitk_reduce[(M, triton.cdiv(N, 256))](part, row_scale, y, N, SPLIT_K=split_k, BN=256, num_warps=4)
            else:
                _gemm_fp8_row_small[lambda meta: (triton.cdiv(N, meta["BN"]),)](x2, w_f8, row_scale, y, M, N, K)
        else:
            m_bucket = 64 if M <= 64 else 512
            _gemm_fp8_row_prefill[lambda meta: (triton.cdiv(M, meta["BM"]), triton.cdiv(N, meta["BN"]))](x2, w_f8, row_scale, y, M, N, K, m_bucket)
        return y.view(*orig[:-1], N)
    w_bf = (w_f8.float() * row_scale[:, None]).to(x2.dtype)
    return torch.nn.functional.linear(x2, w_bf).view(*orig[:-1], N)
