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
    configs=[
        triton.Config({"BN": 64, "BK": 256}, num_warps=4, num_stages=3),
        triton.Config({"BN": 32, "BK": 256}, num_warps=4, num_stages=3),
    ],
    key=["N", "K"])
@triton.jit
def _gemm_nvfp4_small(x_ptr, w_ptr, sc_ptr, s2_ptr, y_ptr, M, N, K, BN: tl.constexpr, BK: tl.constexpr):
    m0 = tl.program_id(1) * 16
    rm = m0 + tl.arange(0, 16)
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


@triton.jit
def _gemm_nvfp4_1pass_subm(
    x_ptr, w_ptr, sc_ptr, s2_ptr, y_ptr, M_REAL, N, K,
    SUB_M: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Single-pass W4A16 NVFP4 reading weights ONCE for SUB_M*16 rows (M <= 32 or 48)."""
    rn = tl.program_id(0) * BN + tl.arange(0, BN)
    nmask = rn < N
    half_k = K // 2
    ng_k = K // 16
    rm0 = tl.arange(0, 16)
    rm1 = 16 + tl.arange(0, 16)
    rm2 = 32 + tl.arange(0, 16)
    acc0 = tl.zeros((16, BN), dtype=tl.float32)
    acc1 = tl.zeros((16, BN), dtype=tl.float32)
    acc2 = tl.zeros((16, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        rg = k0 // 16 + tl.arange(0, BK // 16)
        w = tl.load(w_ptr + rn[:, None] * half_k + rkb[None, :], mask=nmask[:, None] & (rkb[None, :] < half_k), other=0, eviction_policy="evict_first")
        s = tl.load(sc_ptr + rn[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & (rg[None, :] < ng_k), other=0.0, eviction_policy="evict_first")
        wt = tl.trans(w)
        rkx = k0 + tl.arange(0, BK)
        km = rkx[None, :] < K
        x0 = tl.load(x_ptr + rm0[:, None] * K + rkx[None, :], mask=(rm0[:, None] < M_REAL) & km, other=0.0).to(tl.bfloat16)
        acc0 = tl.dot_scaled(x0, None, "bf16", wt, s, "e2m1", acc=acc0)
        if SUB_M >= 2:
            x1 = tl.load(x_ptr + rm1[:, None] * K + rkx[None, :], mask=(rm1[:, None] < M_REAL) & km, other=0.0).to(tl.bfloat16)
            acc1 = tl.dot_scaled(x1, None, "bf16", wt, s, "e2m1", acc=acc1)
        if SUB_M >= 3:
            x2 = tl.load(x_ptr + rm2[:, None] * K + rkx[None, :], mask=(rm2[:, None] < M_REAL) & km, other=0.0).to(tl.bfloat16)
            acc2 = tl.dot_scaled(x2, None, "bf16", wt, s, "e2m1", acc=acc2)
    s2 = tl.load(s2_ptr).to(tl.float32)
    tl.store(y_ptr + rm0[:, None] * N + rn[None, :], (acc0 * s2).to(tl.bfloat16), mask=(rm0[:, None] < M_REAL) & nmask[None, :])
    if SUB_M >= 2:
        tl.store(y_ptr + rm1[:, None] * N + rn[None, :], (acc1 * s2).to(tl.bfloat16), mask=(rm1[:, None] < M_REAL) & nmask[None, :])
    if SUB_M >= 3:
        tl.store(y_ptr + rm2[:, None] * N + rn[None, :], (acc2 * s2).to(tl.bfloat16), mask=(rm2[:, None] < M_REAL) & nmask[None, :])


def _nvfp4_splitk_policy(N: int, K: int) -> int:
    """STRICTLY batch-invariant RTX 5090 cold-DRAM split-K policy (depends ONLY on N, K — NEVER M!)."""
    if K % 512 != 0:
        return 0
    if N <= 2048 and K >= 4096:
        return 4
    if 2048 < N <= 8704 and K >= 16384:
        return 2
    return 0


def w4_nvfp4(x: torch.Tensor, w_u8: torch.Tensor, sc_f8: torch.Tensor, scale2: torch.Tensor) -> torch.Tensor:
    """x (..., K) BF16 @ dequant_nvfp4(w_u8, sc_f8, scale2)^T -> (..., N) BF16 via Blackwell sm_120 tl.dot_scaled."""
    orig = x.shape
    K = orig[-1]
    x2 = x.contiguous().view(-1, K)
    M = x2.shape[0]
    N = w_u8.shape[0]
    if M == 1 and x2.is_cuda and (K % 512 == 0):
        from radan_engine.cuda_jit import has_sm120_jit
        if has_sm120_jit():
            from radan_engine.sm120_nvfp4 import nvfp4_gemv_sm120
            return nvfp4_gemv_sm120(x2, w_u8, sc_f8, scale2, per_row_s2=False, variant="auto").view(*orig[:-1], N)
    y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
    if M <= 16:
        split_k = _nvfp4_splitk_policy(N, K) if x2.is_cuda else 0
        if split_k > 1:
            bkey = (x.device, split_k, N)
            part = _NVFP4_SPLITK_BUFS.get(bkey)
            if part is None:
                part = torch.empty((split_k, 16, N), device=x.device, dtype=torch.float32)
                _NVFP4_SPLITK_BUFS[bkey] = part
            _gemm_nvfp4_small_splitk[lambda meta: (triton.cdiv(N, meta["BN"]), split_k)](
                x2, w_u8, sc_f8, part, M, N, K, split_k
            )
            _nvfp4_splitk_reduce[(M, triton.cdiv(N, 256))](
                part, scale2, y, N, SPLIT_K=split_k, BN=256, PER_ROW_S2=False, num_warps=4
            )
        else:
            _gemm_nvfp4_small[lambda meta: (triton.cdiv(N, meta["BN"]), 1)](x2, w_u8, sc_f8, scale2, y, M, N, K)
    elif M <= 48 and x2.is_cuda and (K % 256 == 0):
        split_k = _nvfp4_splitk_policy(N, K)
        if split_k > 1:
            bkey = (x.device, split_k, N)
            part = _NVFP4_SPLITK_BUFS.get(bkey)
            if part is None:
                part = torch.empty((split_k, 16, N), device=x.device, dtype=torch.float32)
                _NVFP4_SPLITK_BUFS[bkey] = part
            for m0 in range(0, M, 16):
                m1 = min(M, m0 + 16)
                mc = m1 - m0
                _gemm_nvfp4_small_splitk[lambda meta: (triton.cdiv(N, meta["BN"]), split_k)](
                    x2[m0:m1], w_u8, sc_f8, part, mc, N, K, split_k
                )
                _nvfp4_splitk_reduce[(mc, triton.cdiv(N, 256))](
                    part, scale2, y[m0:m1], N, SPLIT_K=split_k, BN=256, PER_ROW_S2=False, num_warps=4
                )
        else:
            sub_m = 2 if M <= 32 else 3
            bn = 64 if N >= 8192 else 32
            _gemm_nvfp4_1pass_subm[(triton.cdiv(N, bn),)](
                x2, w_u8, sc_f8, scale2, y, M, N, K, SUB_M=sub_m, BN=bn, BK=256, num_warps=4, num_stages=2
            )
    elif M <= 64:
        _gemm_nvfp4_small[lambda meta: (triton.cdiv(N, meta["BN"]), triton.cdiv(M, 16))](x2, w_u8, sc_f8, scale2, y, M, N, K)
    else:
        _gemm_nvfp4_prefill[lambda meta: (triton.cdiv(M, meta["BM"]), triton.cdiv(N, meta["BN"]))](x2, w_u8, sc_f8, scale2, y, M, N, K)
    return y.view(*orig[:-1], N)


_NVFP4_SPLITK_BUFS: dict[tuple[torch.device, int, int], torch.Tensor] = {}


@triton.autotune(
    configs=[
        triton.Config({"BN": 64, "BK": 256}, num_warps=4, num_stages=3),
        triton.Config({"BN": 32, "BK": 256}, num_warps=4, num_stages=3),
    ],
    key=["N", "K", "SPLIT_K"])
@triton.jit
def _gemm_nvfp4_small_splitk(
    x_ptr, w_ptr, sc_ptr, part_ptr, M, N, K,
    SPLIT_K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    sk = tl.program_id(1)
    rm = tl.arange(0, 16)
    rn = pid_n * BN + tl.arange(0, BN)
    mmask, nmask = rm < M, rn < N
    half_k = K // 2
    ng_k = K // 16
    k_per_sk = K // SPLIT_K
    k_start = sk * k_per_sk
    k_end = k_start + k_per_sk
    acc = tl.zeros((16, BN), dtype=tl.float32)
    for k_off in range(0, k_per_sk, BK):
        k0 = k_start + k_off
        rkx = k0 + tl.arange(0, BK)
        kmask = rkx < k_end
        xt = tl.load(x_ptr + rm[:, None] * K + rkx[None, :], mask=mmask[:, None] & kmask[None, :], other=0.0).to(tl.bfloat16)
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < (k_end // 2)
        rg = k0 // 16 + tl.arange(0, BK // 16)
        gmask = rg < (k_end // 16)
        w = tl.load(w_ptr + rn[:, None] * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0, eviction_policy="evict_first")
        s = tl.load(sc_ptr + rn[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first")
        acc = tl.dot_scaled(xt, None, "bf16", tl.trans(w), s, "e2m1", acc=acc)
    tl.store(part_ptr + sk * (16 * N) + rm[:, None] * N + rn[None, :], acc, mask=mmask[:, None] & nmask[None, :])


@triton.jit
def _nvfp4_splitk_reduce(
    part_ptr, s2_ptr, y_ptr, N,
    SPLIT_K: tl.constexpr, BN: tl.constexpr, PER_ROW_S2: tl.constexpr,
):
    m = tl.program_id(0)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    nmask = rn < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    for sk in tl.static_range(SPLIT_K):
        acc += tl.load(part_ptr + sk * (16 * N) + m * N + rn, mask=nmask, other=0.0)
    if PER_ROW_S2:
        s2 = tl.load(s2_ptr + rn, mask=nmask, other=0.0).to(tl.float32)
        out = (acc * s2).to(tl.bfloat16)
    else:
        s2 = tl.load(s2_ptr).to(tl.float32)
        out = (acc * s2).to(tl.bfloat16)
    tl.store(y_ptr + m * N + rn, out, mask=nmask)


@triton.autotune(
    configs=[
        triton.Config({"BN": 64, "BK": 256}, num_warps=4, num_stages=3),
        triton.Config({"BN": 32, "BK": 256}, num_warps=4, num_stages=3),
    ],
    key=["N", "K"])
@triton.jit
def _gemm_nvfp4_row_s2_small(x_ptr, w_ptr, sc_ptr, s2_ptr, y_ptr, M, N, K, BN: tl.constexpr, BK: tl.constexpr):
    m0 = tl.program_id(1) * 16
    rm = m0 + tl.arange(0, 16)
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
    s2 = tl.load(s2_ptr + rn, mask=nmask, other=0.0).to(tl.float32)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], (acc * s2[None, :]).to(tl.bfloat16), mask=mmask[:, None] & nmask[None, :])


@triton.autotune(
    configs=[triton.Config({"BM": 64, "BN": bn, "BK": bk}, num_warps=w, num_stages=st) for bn in (64, 128) for bk in (128, 256) for w in (4, 8) for st in (2, 3)],
    key=["N", "K"])
@triton.jit
def _gemm_nvfp4_row_s2_prefill(x_ptr, w_ptr, sc_ptr, s2_ptr, y_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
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
    s2 = tl.load(s2_ptr + rn, mask=nmask, other=0.0).to(tl.float32)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], (acc * s2[None, :]).to(tl.bfloat16), mask=mmask[:, None] & nmask[None, :])


def w4_nvfp4_row_s2(
    x: torch.Tensor, w_u8: torch.Tensor, sc_f8: torch.Tensor, row_s2: torch.Tensor
) -> torch.Tensor:
    """Fused multi-segment NVFP4 GEMM with per-output-row scale2 (e.g. fused QKVGate or 5-layer context KV)."""
    orig = x.shape
    K = orig[-1]
    x2 = x.contiguous().view(-1, K)
    M = x2.shape[0]
    N = w_u8.shape[0]
    if M == 1 and x2.is_cuda and (K % 512 == 0):
        from radan_engine.cuda_jit import has_sm120_jit
        if has_sm120_jit():
            from radan_engine.sm120_nvfp4 import nvfp4_gemv_sm120
            return nvfp4_gemv_sm120(x2, w_u8, sc_f8, row_s2, per_row_s2=True, variant="auto").view(*orig[:-1], N)
    y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
    if M <= 16:
        split_k = 0
        if x2.is_cuda and N <= 2048 and K >= 4096 and (K % 256 == 0):
            split_k = 2
        if split_k > 1:
            bkey = (x.device, split_k, N)
            part = _NVFP4_SPLITK_BUFS.get(bkey)
            if part is None:
                part = torch.empty((split_k, 16, N), device=x.device, dtype=torch.float32)
                _NVFP4_SPLITK_BUFS[bkey] = part
            _gemm_nvfp4_small_splitk[lambda meta: (triton.cdiv(N, meta["BN"]), split_k)](
                x2, w_u8, sc_f8, part, M, N, K, split_k
            )
            _nvfp4_splitk_reduce[(M, triton.cdiv(N, 256))](
                part, row_s2, y, N, SPLIT_K=split_k, BN=256, PER_ROW_S2=True, num_warps=4
            )
        else:
            _gemm_nvfp4_row_s2_small[lambda meta: (triton.cdiv(N, meta["BN"]), 1)](x2, w_u8, sc_f8, row_s2, y, M, N, K)
    elif M <= 64:
        _gemm_nvfp4_row_s2_small[lambda meta: (triton.cdiv(N, meta["BN"]), triton.cdiv(M, 16))](x2, w_u8, sc_f8, row_s2, y, M, N, K)
    else:
        _gemm_nvfp4_row_s2_prefill[lambda meta: (triton.cdiv(M, meta["BM"]), triton.cdiv(N, meta["BN"]))](
            x2, w_u8, sc_f8, row_s2, y, M, N, K
        )
    return y.view(*orig[:-1], N)


def _quantize_row_e2m1_block16(x_bf16: torch.Tensor, static_s2: torch.Tensor | None = None):
    """Quantize BF16 (M, K) into packed NVFP4 E2M1 (U8 [M, K//2]), E4M3 scales (F8_E4M3 [M, K//16]), FP32 per-row s2 (M,)."""
    M, K = x_bf16.shape
    y_u8 = torch.empty((M, K // 2), device=x_bf16.device, dtype=torch.uint8)
    y_sc = torch.empty((M, K // 16), device=x_bf16.device, dtype=torch.float8_e4m3fn)
    if static_s2 is not None:
        s2_vec = static_s2.to(torch.float32).reshape(1).expand(M).contiguous()
    else:
        amax = x_bf16.abs().amax(dim=-1).to(torch.float32)
        s2_vec = torch.clamp(amax / (6.0 * 448.0), min=1e-12).contiguous()
    ng = K // 16
    _quant_nvfp4_act_kern[(M, triton.cdiv(ng, 16))](
        x_bf16.contiguous(), y_u8, y_sc, s2_vec, K, ng, BLOCK_G=16, num_warps=4
    )
    return y_u8, y_sc, s2_vec


@triton.jit
def _f32_to_e2m1_code(v):
    """Round float32 value v (assumed already scaled into [-6, 6]) to 4-bit E2M1 nibble (0..15)."""
    sign = tl.where(v < 0.0, 8, 0)
    av = tl.abs(v)
    # Midpoints between E2M1 magnitudes [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
    # [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    mag = (
        (av >= 0.25).to(tl.int32)
        + (av >= 0.75).to(tl.int32)
        + (av >= 1.25).to(tl.int32)
        + (av >= 1.75).to(tl.int32)
        + (av >= 2.5).to(tl.int32)
        + (av >= 3.5).to(tl.int32)
        + (av >= 5.0).to(tl.int32)
    )
    return (sign | mag).to(tl.uint8)


@triton.jit
def _quant_nvfp4_act_kern(x_ptr, y_u8_ptr, y_sc_ptr, s2_ptr, K, NG, BLOCK_G: tl.constexpr):
    m = tl.program_id(0)
    g0 = tl.program_id(1) * BLOCK_G
    rg = g0 + tl.arange(0, BLOCK_G)
    gmask = rg < NG
    s2 = tl.load(s2_ptr + m).to(tl.float32)
    inv_s2 = tl.where(s2 > 0.0, 1.0 / s2, 0.0)

    ev = tl.arange(0, 8)
    idx_even = rg[:, None] * 16 + ev[None, :] * 2
    idx_odd = idx_even + 1
    mask2 = gmask[:, None] & (idx_odd < K)
    x_e = tl.load(x_ptr + m * K + idx_even, mask=mask2, other=0.0).to(tl.float32)
    x_o = tl.load(x_ptr + m * K + idx_odd, mask=mask2, other=0.0).to(tl.float32)

    amax_g = tl.maximum(tl.max(tl.abs(x_e), axis=1), tl.max(tl.abs(x_o), axis=1))
    sc_raw = tl.minimum(amax_g * inv_s2 * (1.0 / 6.0), 448.0)
    sc_f8 = sc_raw.to(tl.float8e4nv)
    tl.store(y_sc_ptr + m * NG + rg, sc_f8, mask=gmask)

    sc_q = sc_f8.to(tl.float32) * s2
    inv_sc = tl.where(sc_q > 1e-12, 1.0 / sc_q, 0.0)[:, None]
    q_e = _f32_to_e2m1_code(x_e * inv_sc)
    q_o = _f32_to_e2m1_code(x_o * inv_sc)
    packed = q_e | (q_o << 4)
    out_b = rg[:, None] * 8 + ev[None, :]
    tl.store(y_u8_ptr + m * (K // 2) + out_b, packed, mask=mask2)


@triton.autotune(
    configs=[triton.Config({"BM": bm, "BN": bn, "BK": bk}, num_warps=w, num_stages=st) for bm in (64, 128) for bn in (64, 128) for bk in (128, 256) for w in (4, 8) for st in (2, 3)],
    key=["N", "K"])
@triton.jit
def _gemm_w4a4_nvfp4_prefill(
    xq_ptr, xs_ptr, xs2_ptr, w_ptr, ws_ptr, ws2_ptr, y_ptr, M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    mmask, nmask = rm < M, rn < N
    half_k = K // 2
    ng_k = K // 16
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rkb = k0 // 2 + tl.arange(0, BK // 2)
        bmask = rkb < half_k
        rg = k0 // 16 + tl.arange(0, BK // 16)
        gmask = rg < ng_k
        xa = tl.load(xq_ptr + rm[:, None] * half_k + rkb[None, :], mask=mmask[:, None] & bmask[None, :], other=0)
        sa = tl.load(xs_ptr + rm[:, None] * ng_k + rg[None, :], mask=mmask[:, None] & gmask[None, :], other=0.0)
        wb = tl.load(w_ptr + rn[:, None] * half_k + rkb[None, :], mask=nmask[:, None] & bmask[None, :], other=0, eviction_policy="evict_first")
        sb = tl.load(ws_ptr + rn[:, None] * ng_k + rg[None, :], mask=nmask[:, None] & gmask[None, :], other=0.0, eviction_policy="evict_first")
        acc = tl.dot_scaled(xa, sa, "e2m1", tl.trans(wb), sb, "e2m1", acc=acc)
    xs2_row = tl.load(xs2_ptr + rm, mask=mmask, other=0.0).to(tl.float32)
    ws2 = tl.load(ws2_ptr).to(tl.float32)
    scale = xs2_row[:, None] * ws2
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], (acc * scale).to(tl.bfloat16), mask=mmask[:, None] & nmask[None, :])


def swizzle_nvfp4_scales_32_4_4(sc_f8: torch.Tensor) -> torch.Tensor:
    """Pack (R, G) float8_e4m3fn NVFP4 block-16 scales into flat cuBLASLt SWIZZLE_32_4_4 layout."""
    R, G = sc_f8.shape
    R_pad = ((R + 127) // 128) * 128
    G_pad = ((G + 3) // 4) * 4
    if R_pad != R or G_pad != G:
        sc_p = torch.zeros((R_pad, G_pad), device=sc_f8.device, dtype=sc_f8.dtype)
        sc_p[:R, :G] = sc_f8
    else:
        sc_p = sc_f8
    return (
        sc_p.view(R_pad // 128, 4, 32, G_pad // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(-1)
    )


@triton.jit
def _quant_nvfp4_act_swiz_kern(
    x_ptr, y_u8_ptr, y_swiz_ptr, s2_ptr, K, NG, N_G4,
    BLOCK_G: tl.constexpr,
):
    """Quantize BF16 (M, K) -> packed E2M1 + SWIZZLE_32_4_4 E4M3 scales in ONE kernel."""
    m = tl.program_id(0)
    g0 = tl.program_id(1) * BLOCK_G
    rg = g0 + tl.arange(0, BLOCK_G)
    gmask = rg < NG
    s2 = tl.load(s2_ptr + m).to(tl.float32)
    inv_s2 = tl.where(s2 > 0.0, 1.0 / s2, 0.0)

    ev = tl.arange(0, 8)
    idx_even = rg[:, None] * 16 + ev[None, :] * 2
    idx_odd = idx_even + 1
    mask2 = gmask[:, None] & (idx_odd < K)
    x_e = tl.load(x_ptr + m * K + idx_even, mask=mask2, other=0.0).to(tl.float32)
    x_o = tl.load(x_ptr + m * K + idx_odd, mask=mask2, other=0.0).to(tl.float32)

    amax_g = tl.maximum(tl.max(tl.abs(x_e), axis=1), tl.max(tl.abs(x_o), axis=1))
    sc_raw = tl.minimum(amax_g * inv_s2 * (1.0 / 6.0), 448.0)
    sc_f8 = sc_raw.to(tl.float8e4nv)
    # SWIZZLE_32_4_4 destination index for (row=m, group=rg)
    s_idx = ((m // 128) * N_G4 + (rg >> 2)) * 512 + (m & 31) * 16 + ((m & 127) >> 5) * 4 + (rg & 3)
    tl.store(y_swiz_ptr + s_idx, sc_f8, mask=gmask)

    sc_q = sc_f8.to(tl.float32) * s2
    inv_sc = tl.where(sc_q > 1e-12, 1.0 / sc_q, 0.0)[:, None]
    packed = _f32_to_e2m1_code(x_e * inv_sc) | (_f32_to_e2m1_code(x_o * inv_sc) << 4)
    tl.store(y_u8_ptr + m * (K // 2) + rg[:, None] * 8 + ev[None, :], packed, mask=mask2)


@triton.jit
def _swiglu_quant_nvfp4_swiz_kern(
    g_ptr, u_ptr, y_u8_ptr, y_swiz_ptr, s2_ptr, K, NG, N_G4,
    BLOCK_G: tl.constexpr,
):
    """Fused silu(g) * u + dynamic NVFP4 E2M1 + SWIZZLE_32_4_4 quant in ONE pass."""
    m = tl.program_id(0)
    g0 = tl.program_id(1) * BLOCK_G
    rg = g0 + tl.arange(0, BLOCK_G)
    gmask = rg < NG
    s2 = tl.load(s2_ptr + m).to(tl.float32)
    inv_s2 = tl.where(s2 > 0.0, 1.0 / s2, 0.0)

    ev = tl.arange(0, 8)
    idx_even = rg[:, None] * 16 + ev[None, :] * 2
    idx_odd = idx_even + 1
    mask2 = gmask[:, None] & (idx_odd < K)
    ge = tl.load(g_ptr + m * K + idx_even, mask=mask2, other=0.0).to(tl.float32)
    ue = tl.load(u_ptr + m * K + idx_even, mask=mask2, other=0.0).to(tl.float32)
    go = tl.load(g_ptr + m * K + idx_odd, mask=mask2, other=0.0).to(tl.float32)
    uo = tl.load(u_ptr + m * K + idx_odd, mask=mask2, other=0.0).to(tl.float32)
    x_e = ge * tl.sigmoid(ge) * ue
    x_o = go * tl.sigmoid(go) * uo

    amax_g = tl.maximum(tl.max(tl.abs(x_e), axis=1), tl.max(tl.abs(x_o), axis=1))
    sc_raw = tl.minimum(amax_g * inv_s2 * (1.0 / 6.0), 448.0)
    sc_f8 = sc_raw.to(tl.float8e4nv)
    s_idx = ((m // 128) * N_G4 + (rg >> 2)) * 512 + (m & 31) * 16 + ((m & 127) >> 5) * 4 + (rg & 3)
    tl.store(y_swiz_ptr + s_idx, sc_f8, mask=gmask)

    sc_q = sc_f8.to(tl.float32) * s2
    inv_sc = tl.where(sc_q > 1e-12, 1.0 / sc_q, 0.0)[:, None]
    packed = _f32_to_e2m1_code(x_e * inv_sc) | (_f32_to_e2m1_code(x_o * inv_sc) << 4)
    tl.store(y_u8_ptr + m * (K // 2) + rg[:, None] * 8 + ev[None, :], packed, mask=mask2)


@triton.jit
def _post_scale_rows_kern(y_ptr, xs2_ptr, ws2_ptr, M, N, BLOCK: tl.constexpr):
    m = tl.program_id(0)
    cb = tl.program_id(1)
    offs = cb * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    sc = tl.load(xs2_ptr + m).to(tl.float32) * tl.load(ws2_ptr).to(tl.float32)
    v = tl.load(y_ptr + m * N + offs, mask=mask, other=0.0).to(tl.float32) * sc
    tl.store(y_ptr + m * N + offs, v.to(tl.bfloat16), mask=mask)


@triton.jit
def _quant_nvfp4_act_swiz_1pass_kern(
    x_ptr, y_u8_ptr, y_swiz_ptr, s2_out_ptr, K, NG, N_G4,
    BLOCK_G: tl.constexpr,
):
    """1-launch per-row amax + NVFP4 E2M1 + SWIZZLE_32_4_4 quant (eliminates separate amax kernel!)."""
    m = tl.program_id(0)
    ev = tl.arange(0, 8)
    row_amax = 0.0
    for g0 in range(0, NG, BLOCK_G):
        rg = g0 + tl.arange(0, BLOCK_G)
        gmask = rg < NG
        idx_even = rg[:, None] * 16 + ev[None, :] * 2
        idx_odd = idx_even + 1
        mask2 = gmask[:, None] & (idx_odd < K)
        x_e = tl.load(x_ptr + m * K + idx_even, mask=mask2, other=0.0).to(tl.float32)
        x_o = tl.load(x_ptr + m * K + idx_odd, mask=mask2, other=0.0).to(tl.float32)
        cur = tl.max(tl.maximum(tl.abs(x_e), tl.abs(x_o)))
        row_amax = tl.maximum(row_amax, cur)
    s2 = tl.maximum(row_amax * (1.0 / (6.0 * 448.0)), 1e-12)
    inv_s2 = 1.0 / s2
    tl.store(s2_out_ptr + m, s2)
    m_base = ((m // 128) * N_G4) * 512 + (m & 31) * 16 + ((m & 127) >> 5) * 4
    for g0 in range(0, NG, BLOCK_G):
        rg = g0 + tl.arange(0, BLOCK_G)
        gmask = rg < NG
        idx_even = rg[:, None] * 16 + ev[None, :] * 2
        idx_odd = idx_even + 1
        mask2 = gmask[:, None] & (idx_odd < K)
        x_e = tl.load(x_ptr + m * K + idx_even, mask=mask2, other=0.0).to(tl.float32)
        x_o = tl.load(x_ptr + m * K + idx_odd, mask=mask2, other=0.0).to(tl.float32)
        amax_g = tl.maximum(tl.max(tl.abs(x_e), axis=1), tl.max(tl.abs(x_o), axis=1))
        sc_raw = tl.minimum(amax_g * inv_s2 * (1.0 / 6.0), 448.0)
        sc_f8 = sc_raw.to(tl.float8e4nv)
        s_idx = m_base + (rg >> 2) * 512 + (rg & 3)
        tl.store(y_swiz_ptr + s_idx, sc_f8, mask=gmask)
        sc_q = sc_f8.to(tl.float32) * s2
        inv_sc = tl.where(sc_q > 1e-12, 1.0 / sc_q, 0.0)[:, None]
        packed = _f32_to_e2m1_code(x_e * inv_sc) | (_f32_to_e2m1_code(x_o * inv_sc) << 4)
        tl.store(y_u8_ptr + m * (K // 2) + rg[:, None] * 8 + ev[None, :], packed, mask=mask2)


@triton.jit
def _swiglu_quant_nvfp4_swiz_1pass_kern(
    g_ptr, u_ptr, y_u8_ptr, y_swiz_ptr, s2_out_ptr, K, NG, N_G4,
    BLOCK_G: tl.constexpr,
):
    """1-launch fused silu(g)*u + per-row amax + NVFP4 E2M1 + SWIZZLE_32_4_4 quant (zero intermediate!)."""
    m = tl.program_id(0)
    ev = tl.arange(0, 8)
    row_amax = 0.0
    for g0 in range(0, NG, BLOCK_G):
        rg = g0 + tl.arange(0, BLOCK_G)
        gmask = rg < NG
        idx_even = rg[:, None] * 16 + ev[None, :] * 2
        idx_odd = idx_even + 1
        mask2 = gmask[:, None] & (idx_odd < K)
        ge = tl.load(g_ptr + m * K + idx_even, mask=mask2, other=0.0).to(tl.float32)
        ue = tl.load(u_ptr + m * K + idx_even, mask=mask2, other=0.0).to(tl.float32)
        go = tl.load(g_ptr + m * K + idx_odd, mask=mask2, other=0.0).to(tl.float32)
        uo = tl.load(u_ptr + m * K + idx_odd, mask=mask2, other=0.0).to(tl.float32)
        x_e = ge * tl.sigmoid(ge) * ue
        x_o = go * tl.sigmoid(go) * uo
        cur = tl.max(tl.maximum(tl.abs(x_e), tl.abs(x_o)))
        row_amax = tl.maximum(row_amax, cur)
    s2 = tl.maximum(row_amax * (1.0 / (6.0 * 448.0)), 1e-12)
    inv_s2 = 1.0 / s2
    tl.store(s2_out_ptr + m, s2)
    m_base = ((m // 128) * N_G4) * 512 + (m & 31) * 16 + ((m & 127) >> 5) * 4
    for g0 in range(0, NG, BLOCK_G):
        rg = g0 + tl.arange(0, BLOCK_G)
        gmask = rg < NG
        idx_even = rg[:, None] * 16 + ev[None, :] * 2
        idx_odd = idx_even + 1
        mask2 = gmask[:, None] & (idx_odd < K)
        ge = tl.load(g_ptr + m * K + idx_even, mask=mask2, other=0.0).to(tl.float32)
        ue = tl.load(u_ptr + m * K + idx_even, mask=mask2, other=0.0).to(tl.float32)
        go = tl.load(g_ptr + m * K + idx_odd, mask=mask2, other=0.0).to(tl.float32)
        uo = tl.load(u_ptr + m * K + idx_odd, mask=mask2, other=0.0).to(tl.float32)
        x_e = ge * tl.sigmoid(ge) * ue
        x_o = go * tl.sigmoid(go) * uo
        amax_g = tl.maximum(tl.max(tl.abs(x_e), axis=1), tl.max(tl.abs(x_o), axis=1))
        sc_raw = tl.minimum(amax_g * inv_s2 * (1.0 / 6.0), 448.0)
        sc_f8 = sc_raw.to(tl.float8e4nv)
        s_idx = m_base + (rg >> 2) * 512 + (rg & 3)
        tl.store(y_swiz_ptr + s_idx, sc_f8, mask=gmask)
        sc_q = sc_f8.to(tl.float32) * s2
        inv_sc = tl.where(sc_q > 1e-12, 1.0 / sc_q, 0.0)[:, None]
        packed = _f32_to_e2m1_code(x_e * inv_sc) | (_f32_to_e2m1_code(x_o * inv_sc) << 4)
        tl.store(y_u8_ptr + m * (K // 2) + rg[:, None] * 8 + ev[None, :], packed, mask=mask2)


def quantize_nvfp4_act_swizzled(
    x_bf16: torch.Tensor, static_s2: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize BF16 (M, K) into (x_fp4 [M, K//2] float4_e2m1fn_x2, swizzled E4M3 scales, fp32 s2 [M])."""
    M, K = x_bf16.shape
    ng = K // 16
    m_pad = ((M + 127) // 128) * 128
    g_pad = ((ng + 3) // 4) * 4
    y_u8 = torch.empty((M, K // 2), device=x_bf16.device, dtype=torch.uint8)
    y_sw = torch.zeros((m_pad * g_pad,), device=x_bf16.device, dtype=torch.float8_e4m3fn)
    if static_s2 is not None:
        s2_vec = static_s2.to(torch.float32).reshape(1).expand(M).contiguous()
        _quant_nvfp4_act_swiz_kern[(M, triton.cdiv(ng, 16))](
            x_bf16.contiguous(), y_u8, y_sw, s2_vec, K, ng, g_pad // 4, BLOCK_G=16, num_warps=4
        )
    else:
        s2_vec = torch.empty((M,), device=x_bf16.device, dtype=torch.float32)
        _quant_nvfp4_act_swiz_1pass_kern[(M,)](
            x_bf16.contiguous(), y_u8, y_sw, s2_vec, K, ng, g_pad // 4, BLOCK_G=32, num_warps=4
        )
    return y_u8.view(torch.float4_e2m1fn_x2), y_sw, s2_vec


def swiglu_quant_nvfp4_swizzled(
    g: torch.Tensor, u: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-launch fused silu(g) * u + dynamic NVFP4 swizzled quant -> (fp4, swiz_scales, s2) with ZERO BF16 temp."""
    gc = g.contiguous()
    uc = u.contiguous()
    M, K = gc.shape
    ng = K // 16
    m_pad = ((M + 127) // 128) * 128
    g_pad = ((ng + 3) // 4) * 4
    y_u8 = torch.empty((M, K // 2), device=gc.device, dtype=torch.uint8)
    y_sw = torch.zeros((m_pad * g_pad,), device=gc.device, dtype=torch.float8_e4m3fn)
    s2_vec = torch.empty((M,), device=gc.device, dtype=torch.float32)
    _swiglu_quant_nvfp4_swiz_1pass_kern[(M,)](
        gc, uc, y_u8, y_sw, s2_vec, K, ng, g_pad // 4, BLOCK_G=32, num_warps=4
    )
    return y_u8.view(torch.float4_e2m1fn_x2), y_sw, s2_vec


def w4a4_nvfp4_prequant(
    xq_fp4: torch.Tensor,
    xs_swiz: torch.Tensor,
    xs2: torch.Tensor,
    w_u8: torch.Tensor,
    w_swiz: torch.Tensor,
    ws2: torch.Tensor,
) -> torch.Tensor:
    """Blackwell sm_120 cuBLASLt NVFP4 GEMM reusing pre-quantized swizzled activations (910+ TFLOPS)."""
    M = xq_fp4.shape[0]
    N = w_u8.shape[0]
    y = torch.nn.functional.scaled_mm(
        xq_fp4,
        w_u8.view(torch.float4_e2m1fn_x2).t(),
        scale_a=xs_swiz,
        scale_recipe_a=torch.nn.functional.ScalingType.BlockWise1x16,
        scale_b=w_swiz,
        scale_recipe_b=torch.nn.functional.ScalingType.BlockWise1x16,
        swizzle_a=torch.nn.functional.SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=torch.nn.functional.SwizzleType.SWIZZLE_32_4_4,
        output_dtype=torch.bfloat16,
    )
    _post_scale_rows_kern[(M, triton.cdiv(N, 512))](y, xs2, ws2, M, N, BLOCK=512, num_warps=4)
    return y


def w4a4_nvfp4_cublas(
    x: torch.Tensor,
    w_u8: torch.Tensor,
    sc_f8: torch.Tensor,
    scale2: torch.Tensor,
    w_swiz: torch.Tensor | None = None,
    input_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast Blackwell cuBLASLt FP4 W4A4 GEMM (falls back to Triton w4_nvfp4 for M < 32)."""
    orig = x.shape
    K = orig[-1]
    x2 = x.contiguous().view(-1, K)
    M = x2.shape[0]
    N = w_u8.shape[0]
    if M < 32 or (not x2.is_cuda) or (K % 64 != 0) or (N % 128 != 0) or (w_swiz is None):
        return w4_nvfp4(x2, w_u8, sc_f8, scale2).view(*orig[:-1], N)
    xq, xs, xs2 = quantize_nvfp4_act_swizzled(x2, static_s2=input_scale)
    y = w4a4_nvfp4_prequant(xq, xs, xs2, w_u8, w_swiz, scale2)
    return y.view(*orig[:-1], N)


def w4a4_nvfp4(
    x: torch.Tensor,
    w_u8: torch.Tensor,
    sc_f8: torch.Tensor,
    scale2: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    w_swiz: torch.Tensor | None = None,
) -> torch.Tensor:
    """Blackwell sm_120 W4A4 NVFP4 tensor-core prefill GEMM (cuBLASLt when w_swiz provided, else Triton)."""
    orig = x.shape
    K = orig[-1]
    x2 = x.contiguous().view(-1, K)
    M = x2.shape[0]
    N = w_u8.shape[0]
    if M < 64 or (not x2.is_cuda) or (K % 128 != 0):
        return w4_nvfp4(x2, w_u8, sc_f8, scale2).view(*orig[:-1], N)
    if w_swiz is not None and (N % 128 == 0):
        xq, xs, xs2 = quantize_nvfp4_act_swizzled(x2, static_s2=input_scale)
        return w4a4_nvfp4_prequant(xq, xs, xs2, w_u8, w_swiz, scale2).view(*orig[:-1], N)
    xq, xs, xs2 = _quantize_row_e2m1_block16(x2, static_s2=input_scale)
    y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
    _gemm_w4a4_nvfp4_prefill[lambda meta: (triton.cdiv(M, meta["BM"]), triton.cdiv(N, meta["BN"]))](
        xq, xs, xs2, w_u8, sc_f8, scale2, y, M, N, K
    )
    return y.view(*orig[:-1], N)


@triton.jit
def _nvfp4_embed_lookup_kern(
    ids_ptr, w_ptr, sc_ptr, s2_ptr, y_ptr, K, eps,
    APPLY_NORM: tl.constexpr, BLOCK_G: tl.constexpr,
):
    m = tl.program_id(0)
    tok = tl.load(ids_ptr + m)
    half_k = K // 2
    ng_k = K // 16
    s2 = tl.load(s2_ptr).to(tl.float32)

    if APPLY_NORM:
        sum_sq = tl.zeros((1,), dtype=tl.float32)
        for g0 in range(0, ng_k, BLOCK_G):
            rg = g0 + tl.arange(0, BLOCK_G)
            gmask = rg < ng_k
            sc = tl.load(sc_ptr + tok * ng_k + rg, mask=gmask, other=0.0).to(tl.float32) * s2
            bi = tl.arange(0, 8)
            wb = tl.load(w_ptr + tok * half_k + rg[:, None] * 8 + bi[None, :], mask=gmask[:, None], other=0).to(tl.int32)
            v_lo = _e2m1_f32(wb & 15) * sc[:, None]
            v_hi = _e2m1_f32(wb >> 4) * sc[:, None]
            sum_sq += tl.sum(v_lo * v_lo + v_hi * v_hi)
        inv = 1.0 / tl.sqrt(sum_sq / K + eps)
    else:
        inv = 1.0

    for g0 in range(0, ng_k, BLOCK_G):
        rg = g0 + tl.arange(0, BLOCK_G)
        gmask = rg < ng_k
        sc = tl.load(sc_ptr + tok * ng_k + rg, mask=gmask, other=0.0).to(tl.float32) * s2 * inv
        bi = tl.arange(0, 8)
        wb = tl.load(w_ptr + tok * half_k + rg[:, None] * 8 + bi[None, :], mask=gmask[:, None], other=0).to(tl.int32)
        v_lo = (_e2m1_f32(wb & 15) * sc[:, None]).to(tl.bfloat16)
        v_hi = (_e2m1_f32(wb >> 4) * sc[:, None]).to(tl.bfloat16)
        out_base = y_ptr + m * K + rg[:, None] * 16 + bi[None, :] * 2
        tl.store(out_base, v_lo, mask=gmask[:, None])
        tl.store(out_base + 1, v_hi, mask=gmask[:, None])


def nvfp4_embed_lookup(
    tok_ids: torch.Tensor,
    w_u8: torch.Tensor,
    sc_f8: torch.Tensor,
    scale2: torch.Tensor,
    apply_norm: bool = False,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Gather token embeddings directly from ModelOpt NVFP4 table with optional scaleless RMSNorm."""
    orig = tok_ids.shape
    flat = tok_ids.contiguous().view(-1)
    M = flat.shape[0]
    K = w_u8.shape[1] * 2
    y = torch.empty((M, K), device=w_u8.device, dtype=torch.bfloat16)
    _nvfp4_embed_lookup_kern[(M,)](
        flat, w_u8, sc_f8, scale2, y, K, eps, APPLY_NORM=apply_norm, BLOCK_G=64, num_warps=4
    )
    return y.view(*orig, K)


@triton.jit
def _sandwich_add_rms_norm_f32_kernel(
    h_ptr, a_ptr, wp_ptr, wn_ptr, h2_ptr, xn_ptr, D, eps_post, eps_next,
    HAS_WN: tl.constexpr, BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    base = row * D + offs
    hf = tl.load(h_ptr + base, mask=m, other=0.0).to(tl.float32)
    af = tl.load(a_ptr + base, mask=m, other=0.0).to(tl.float32)
    inv_a = 1.0 / tl.sqrt(tl.sum(af * af, axis=0) / D + eps_post)
    wp = tl.load(wp_ptr + offs, mask=m, other=0.0).to(tl.float32)
    an_bf = (af * inv_a * wp).to(tl.bfloat16)
    h2_bf = (hf + an_bf.to(tl.float32)).to(tl.bfloat16)
    tl.store(h2_ptr + base, h2_bf, mask=m)
    h2f = h2_bf.to(tl.float32)
    inv_n = 1.0 / tl.sqrt(tl.sum(h2f * h2f, axis=0) / D + eps_next)
    xn = h2f * inv_n
    if HAS_WN:
        xn = xn * tl.load(wn_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(xn_ptr + base, xn.to(tl.bfloat16), mask=m)


def sandwich_add_rms_norm_f32(
    h: torch.Tensor,
    a: torch.Tensor,
    w_post: torch.Tensor,
    w_next: torch.Tensor | None,
    eps_post: float = 1e-8,
    eps_next: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused h2 = h + rms_norm(a, w_post, eps_post), xn = rms_norm(h2, w_next, eps_next) in FP32."""
    orig = h.shape
    D = orig[-1]
    M = h.numel() // D
    h2 = torch.empty_like(h, dtype=torch.bfloat16)
    xn = torch.empty_like(h, dtype=torch.bfloat16)
    bd = triton.next_power_of_2(D)
    nw = 8 if bd >= 2048 else 4
    wn = w_next if w_next is not None else h
    _sandwich_add_rms_norm_f32_kernel[(M,)](
        h.contiguous(), a.contiguous(), w_post, wn, h2, xn, D, eps_post, eps_next,
        HAS_WN=(w_next is not None), BLOCK_D=bd, num_warps=nw,
    )
    return h2, xn


@triton.jit
def _qk_norm_rope_f32_kernel(
    q_ptr, k_ptr, cos_ptr, sin_ptr, pos_ptr, qo_ptr, ko_ptr,
    T, NH, NKV, sq_t, sq_h, sk_t, sk_h, q_scale, eps,
    HD: tl.constexpr, HALF: tl.constexpr, USE_ROPE: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid // (NH + NKV)
    h_all = pid % (NH + NKV)
    is_q = h_all < NH
    h = tl.where(is_q, h_all, h_all - NH)
    d = tl.arange(0, HALF)
    if is_q:
        base = t * sq_t + h * sq_h
        x1 = tl.load(q_ptr + base + d).to(tl.float32)
        x2 = tl.load(q_ptr + base + HALF + d).to(tl.float32)
        inv = 1.0 / tl.sqrt((tl.sum(x1 * x1 + x2 * x2, axis=0)) / HD + eps)
        x1 = x1 * inv * q_scale
        x2 = x2 * inv * q_scale
        if USE_ROPE:
            p = tl.load(pos_ptr + t)
            c1 = tl.load(cos_ptr + p * HD + d).to(tl.float32)
            s1 = tl.load(sin_ptr + p * HD + d).to(tl.float32)
            o1 = x1 * c1 - x2 * s1
            o2 = x2 * c1 + x1 * s1
        else:
            o1, o2 = x1, x2
        tl.store(qo_ptr + (h * T + t) * HD + d, o1.to(tl.bfloat16))
        tl.store(qo_ptr + (h * T + t) * HD + HALF + d, o2.to(tl.bfloat16))
    else:
        base = t * sk_t + h * sk_h
        x1 = tl.load(k_ptr + base + d).to(tl.float32)
        x2 = tl.load(k_ptr + base + HALF + d).to(tl.float32)
        inv = 1.0 / tl.sqrt((tl.sum(x1 * x1 + x2 * x2, axis=0)) / HD + eps)
        x1 = x1 * inv
        x2 = x2 * inv
        if USE_ROPE:
            p = tl.load(pos_ptr + t)
            c1 = tl.load(cos_ptr + p * HD + d).to(tl.float32)
            s1 = tl.load(sin_ptr + p * HD + d).to(tl.float32)
            o1 = x1 * c1 - x2 * s1
            o2 = x2 * c1 + x1 * s1
        else:
            o1, o2 = x1, x2
        tl.store(ko_ptr + (t * NKV + h) * HD + d, o1.to(tl.bfloat16))
        tl.store(ko_ptr + (t * NKV + h) * HD + HALF + d, o2.to(tl.bfloat16))


def qk_norm_rope_f32(
    q: torch.Tensor,
    k: torch.Tensor,
    pos_idx: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    q_scale: float = 3.87,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused zero-copy strided scaleless QK-Norm (+ q_scale) + optional NeoX RoPE.

    Input:  q (T, NH, HD), k (T, NKV, HD) BF16 (may be non-contiguous slices); pos_idx (T,) int64.
    Output: q_out (NH, T, HD), k_out (T, NKV, HD) BF16.
    """
    T, NH, HD = q.shape
    NKV = k.shape[1]
    if q.stride(2) != 1:
        q = q.contiguous()
    if k.stride(2) != 1:
        k = k.contiguous()
    qo = torch.empty((NH, T, HD), device=q.device, dtype=torch.bfloat16)
    ko = torch.empty((T, NKV, HD), device=k.device, dtype=torch.bfloat16)
    use_rope = cos is not None and sin is not None
    c = cos if use_rope else q
    s = sin if use_rope else q
    _qk_norm_rope_f32_kernel[(T * (NH + NKV),)](
        q, k, c, s, pos_idx if pos_idx.is_contiguous() else pos_idx.contiguous(), qo, ko,
        T, NH, NKV, q.stride(0), q.stride(1), k.stride(0), k.stride(1), float(q_scale), float(eps),
        HD=HD, HALF=HD // 2, USE_ROPE=use_rope, num_warps=2,
    )
    return qo, ko


@triton.autotune(
    configs=[
        triton.Config({"BN": bn, "BK": bk}, num_warps=w, num_stages=st)
        for bn in (32, 64, 128)
        for bk in (128, 256)
        for w in (4, 8)
        for st in (2, 3, 4)
    ],
    key=["N", "K"])
@triton.jit
def _gemm_nvfp4_swiglu_small(
    x_ptr, gw_ptr, gs_ptr, gs2_ptr, uw_ptr, us_ptr, us2_ptr, y_ptr,
    M, N, K, BN: tl.constexpr, BK: tl.constexpr,
):
    m0 = tl.program_id(1) * 16
    rm = m0 + tl.arange(0, 16)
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
    if M > 64:
        g = w4_nvfp4(x2, gw, gs, gs2)
        u = w4_nvfp4(x2, uw, us, us2)
        return (torch.nn.functional.silu(g) * u).view(*orig[:-1], N)
    y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
    _gemm_nvfp4_swiglu_small[lambda meta: (triton.cdiv(N, meta["BN"]), triton.cdiv(M, 16))](x2, gw, gs, gs2, uw, us, us2, y, M, N, K)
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
