"""CUDA-graph-safe Blackwell Triton kernels for Inkling 2 Mini and DSpark MTP."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


# --------------------------------------------------------------------------------------------------
# 1. Exact IEEE FP32 Unweighted RMSNorm & Attention Residuals (BlockAttentionResidual / MessageInput)
# --------------------------------------------------------------------------------------------------

@triton.jit
def _unweighted_rms_f32_kernel(x_ptr, y_ptr, D, eps, OUT_BF16: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    m = offs < D
    xf = tl.load(x_ptr + row * D + offs, mask=m, other=0.0).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(xf * xf, axis=0) / D + eps)
    yf = xf * inv
    tl.store(y_ptr + row * D + offs, yf.to(tl.bfloat16) if OUT_BF16 else yf, mask=m)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float = 1e-6, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Exact IEEE FP32 unweighted RMSNorm matching HF Inkling2LoopUnweightedRMSNorm."""
    orig = x.shape
    D = orig[-1]
    x2 = x.contiguous().view(-1, D)
    M = x2.shape[0]
    target_dtype = x.dtype if out_dtype is None else out_dtype
    out_bf16 = target_dtype == torch.bfloat16
    y = torch.empty_like(x2, dtype=torch.bfloat16 if out_bf16 else torch.float32)
    bd = triton.next_power_of_2(D)
    _unweighted_rms_f32_kernel[(M,)](
        x2, y, D, eps, OUT_BF16=out_bf16, BLOCK_D=bd, num_warps=8 if bd >= 2048 else 4,
    )
    return y.view(orig)


@triton.jit
def _inkling_attn_res_kernel(
    blk_ptr, part_ptr, q_ptr, out_ptr,
    M, NB, D, eps,
    stride_bm, stride_bn, stride_pm, stride_qq, stride_om, stride_oq,
    Q: tl.constexpr, BLOCK_D: tl.constexpr,
):
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    dmask = offs < D
    inv_sqrt_d = 1.0 / tl.sqrt(D * 1.0)

    K = NB + 1
    if Q == 1:
        qf = tl.load(q_ptr + offs, mask=dmask, other=0.0).to(tl.float32)
        m_i = -1e30
        l_i = 0.0
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for k in range(K):
            if k < NB:
                vf = tl.load(blk_ptr + m * stride_bm + k * stride_bn + offs, mask=dmask, other=0.0).to(tl.float32)
            else:
                vf = tl.load(part_ptr + m * stride_pm + offs, mask=dmask, other=0.0).to(tl.float32)
            inv = 1.0 / tl.sqrt(tl.sum(vf * vf, axis=0) / D + eps)
            vn = vf * inv
            s = tl.sum(qf * vn, axis=0) * inv_sqrt_d
            m_new = tl.maximum(m_i, s)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new)
            acc = acc * alpha + vn * p
            l_i = l_i * alpha + p
            m_i = m_new
        tl.store(out_ptr + m * stride_om + offs, acc / l_i, mask=dmask)
    else:
        rq = tl.arange(0, 4)
        qmask = rq < Q
        qf = tl.load(q_ptr + rq[:, None] * stride_qq + offs[None, :], mask=qmask[:, None] & dmask[None, :], other=0.0).to(tl.float32)
        m_i = tl.full((4,), -1e30, dtype=tl.float32)
        l_i = tl.zeros((4,), dtype=tl.float32)
        acc = tl.zeros((4, BLOCK_D), dtype=tl.float32)
        for k in range(K):
            if k < NB:
                vf = tl.load(blk_ptr + m * stride_bm + k * stride_bn + offs, mask=dmask, other=0.0).to(tl.float32)
            else:
                vf = tl.load(part_ptr + m * stride_pm + offs, mask=dmask, other=0.0).to(tl.float32)
            inv = 1.0 / tl.sqrt(tl.sum(vf * vf, axis=0) / D + eps)
            vn = vf * inv
            s = tl.sum(qf * vn[None, :], axis=1) * inv_sqrt_d
            m_new = tl.maximum(m_i, s)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new)
            acc = acc * alpha[:, None] + vn[None, :] * p[:, None]
            l_i = l_i * alpha + p
            m_i = m_new
        out = acc / l_i[:, None]
        tl.store(out_ptr + m * stride_om + rq[:, None] * stride_oq + offs[None, :], out, mask=qmask[:, None] & dmask[None, :])


def inkling_attn_res(
    block_states: torch.Tensor,
    partial: torch.Tensor,
    query: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused Attention Residual returning FP32 `(M, D)` if `query` is `(D,)` else `(M, Q, D)`."""
    block_states = block_states.contiguous()
    partial = partial.contiguous()
    M, NB, D = block_states.shape
    is_1q = query.ndim == 1
    Q = 1 if is_1q else query.shape[0]
    q2 = query.contiguous().view(Q, D)
    out = torch.empty((M, Q, D), device=partial.device, dtype=torch.float32)
    bd = triton.next_power_of_2(D)
    _inkling_attn_res_kernel[(M,)](
        block_states, partial, q2, out,
        M, NB, D, eps,
        block_states.stride(0), block_states.stride(1),
        partial.stride(0), q2.stride(0),
        out.stride(0), out.stride(1),
        Q=Q, BLOCK_D=bd, num_warps=8 if bd >= 2048 else 4,
    )
    return out[:, 0, :] if is_1q else out


# --------------------------------------------------------------------------------------------------
# 2. L2 Clip, Scaled L2 Clip, LogScale & SConv (Static & Dynamic)
# --------------------------------------------------------------------------------------------------

@triton.jit
def _inkling_k_l2_clip_kernel(x_ptr, out_ptr, n_rows, HD: tl.constexpr, thr: float):
    r = tl.program_id(0)
    offs = tl.arange(0, HD)
    xf = tl.load(x_ptr + r * HD + offs).to(tl.float32)
    norm = tl.sqrt(tl.sum(xf * xf, axis=0))
    scale = tl.minimum(thr / (norm + 1e-6), 1.0)
    tl.store(out_ptr + r * HD + offs, (xf * scale).to(tl.bfloat16))


def inkling_k_l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """Per-head L2 clip returning BF16 of same shape as `x` (`(..., HD)`)."""
    HD = x.shape[-1]
    x2 = x.contiguous().view(-1, HD)
    out = torch.empty_like(x2, dtype=torch.bfloat16)
    _inkling_k_l2_clip_kernel[(x2.shape[0],)](x2, out, x2.shape[0], HD=HD, thr=threshold, num_warps=4)
    return out.view(x.shape)


@triton.jit
def _inkling_scaled_l2_clip_kernel(
    x_ptr, sc_ptr, pos_ptr, out_ptr,
    H: tl.constexpr, HD: tl.constexpr, thr: float,
    LOG_SCALE: tl.constexpr, N_FLOOR: float, LOG_ALPHA: float,
):
    m = tl.program_id(0)
    h = tl.program_id(1)
    offs = tl.arange(0, HD)
    idx = (m * H + h) * HD + offs
    xf = tl.load(x_ptr + idx).to(tl.float32)
    sf = tl.load(sc_ptr + h * HD + offs).to(tl.float32)
    y = xf * sf
    norm = tl.sqrt(tl.sum(y * y, axis=0))
    y = y * tl.minimum(thr / (norm + 1e-6), 1.0)
    # Match HF Inkling2LoopLogScaledL2Clip: cast clipped state to bf16 before log_scale
    y = y.to(tl.bfloat16).to(tl.float32)
    if LOG_SCALE:
        pos = tl.load(pos_ptr + m).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) / N_FLOOR, 1.0)
        tau = 1.0 + LOG_ALPHA * tl.log(ratio)
        y = y * tau
    tl.store(out_ptr + idx, y.to(tl.bfloat16))


def inkling_scaled_l2_clip(
    x: torch.Tensor,
    scale: torch.Tensor,
    threshold: float,
    pos_ids: torch.Tensor | None = None,
    log_scaling: bool = False,
    n_floor: float = 8192.0,
    log_alpha: float = 0.1,
) -> torch.Tensor:
    """Fused learned scale + L2 clip + optional LogScale (`(..., H, HD)`) -> BF16."""
    orig = x.shape
    H, HD = orig[-2], orig[-1]
    x2 = x.contiguous().view(-1, H, HD)
    M = x2.shape[0]
    out = torch.empty_like(x2, dtype=torch.bfloat16)
    pp = pos_ids.contiguous() if pos_ids is not None else out
    _inkling_scaled_l2_clip_kernel[(M, H)](
        x2, scale.contiguous(), pp, out, H=H, HD=HD, thr=threshold,
        LOG_SCALE=bool(log_scaling and pos_ids is not None), N_FLOOR=n_floor, LOG_ALPHA=log_alpha,
        num_warps=4,
    )
    return out.view(orig)


@triton.jit
def _static_sconv_step_kernel(
    x_ptr, state_ptr, w_ptr, out_ptr, cand_ptr,
    M, C, INV_SQRT5: float, RECORD_CAND: tl.constexpr, UPDATE_STATE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    c0 = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    m = c0 < C
    # state_ptr holds [3, C] = [t-3, t-2, t-1] in FP32
    s0 = tl.load(state_ptr + 0 * C + c0, mask=m, other=0.0).to(tl.float32)
    s1 = tl.load(state_ptr + 1 * C + c0, mask=m, other=0.0).to(tl.float32)
    s2 = tl.load(state_ptr + 2 * C + c0, mask=m, other=0.0).to(tl.float32)
    w0 = tl.load(w_ptr + 0 * C + c0, mask=m, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + 1 * C + c0, mask=m, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + 2 * C + c0, mask=m, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + 3 * C + c0, mask=m, other=0.0).to(tl.float32)

    for t in range(M):
        xt = tl.load(x_ptr + t * C + c0, mask=m, other=0.0).to(tl.float32)
        if RECORD_CAND:
            tl.store(cand_ptr + t * C + c0, xt, mask=m)
        conv = w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt
        yt = ((conv + xt) * INV_SQRT5).to(tl.bfloat16)
        tl.store(out_ptr + t * C + c0, yt, mask=m)
        s0, s1, s2 = s1, s2, xt

    if UPDATE_STATE:
        tl.store(state_ptr + 0 * C + c0, s0, mask=m)
        tl.store(state_ptr + 1 * C + c0, s1, mask=m)
        tl.store(state_ptr + 2 * C + c0, s2, mask=m)


def static_sconv_forward(
    x: torch.Tensor,
    state: torch.Tensor,
    w_4c: torch.Tensor,
    update_state: bool = True,
    cand_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal 4-tap static short convolution `(M, C)` using `state [3, C]` and `w_4c [4, C]` (w[0]=t-3 .. w[3]=t)."""
    M, C = x.shape
    out = torch.empty((M, C), device=x.device, dtype=torch.bfloat16)
    if M <= 16:
        cb = cand_buf if cand_buf is not None else out
        bc = 256
        _static_sconv_step_kernel[(triton.cdiv(C, bc),)](
            x.contiguous(), state, w_4c, out, cb,
            M, C, 1.0 / math.sqrt(5.0),
            RECORD_CAND=(cand_buf is not None), UPDATE_STATE=update_state,
            BLOCK_C=bc, num_warps=4,
        )
        return out
    # Prefill chunk M > 16: exact PyTorch conv1d with committed 3-token prefix
    xf = x.float()
    if cand_buf is not None:
        cand_buf[:M].copy_(xf[:M])
    seq = torch.cat([state, xf], dim=0)  # (M + 3, C)
    if update_state:
        state.copy_(seq[-3:])
    w_t = w_4c.T.contiguous().unsqueeze(1)  # (C, 1, 4)
    conv = torch.nn.functional.conv1d(seq.T.unsqueeze(0), w_t, padding=0, groups=C)[0].T  # (M, C)
    return ((conv + xf) / math.sqrt(5.0)).to(x.dtype).contiguous()


@triton.jit
def _dyn_sconv_step_kernel(
    x_ptr, dyn_w_ptr, state_ptr, static_w_ptr, out_ptr, cand_ptr,
    M, C, NH: tl.constexpr, HD: tl.constexpr, INV_SQRT9: float,
    RECORD_CAND: tl.constexpr, UPDATE_STATE: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    c0 = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    m = c0 < C
    h = c0 // HD
    # state_ptr holds [3, C] = [t-3, t-2, t-1] in FP32
    s0 = tl.load(state_ptr + 0 * C + c0, mask=m, other=0.0).to(tl.float32)
    s1 = tl.load(state_ptr + 1 * C + c0, mask=m, other=0.0).to(tl.float32)
    s2 = tl.load(state_ptr + 2 * C + c0, mask=m, other=0.0).to(tl.float32)
    # Note: static_weight[lag] has lag=0 on current token t, lag=3 on t-3!
    sw0 = tl.load(static_w_ptr + 0 * C + c0, mask=m, other=0.0).to(tl.float32)
    sw1 = tl.load(static_w_ptr + 1 * C + c0, mask=m, other=0.0).to(tl.float32)
    sw2 = tl.load(static_w_ptr + 2 * C + c0, mask=m, other=0.0).to(tl.float32)
    sw3 = tl.load(static_w_ptr + 3 * C + c0, mask=m, other=0.0).to(tl.float32)

    for t in range(M):
        xt = tl.load(x_ptr + t * C + c0, mask=m, other=0.0).to(tl.float32)
        if RECORD_CAND:
            tl.store(cand_ptr + t * C + c0, xt, mask=m)
        dw_base = dyn_w_ptr + (t * NH + h) * 4
        dw0 = tl.load(dw_base + 0, mask=m, other=0.0).to(tl.float32)
        dw1 = tl.load(dw_base + 1, mask=m, other=0.0).to(tl.float32)
        dw2 = tl.load(dw_base + 2, mask=m, other=0.0).to(tl.float32)
        dw3 = tl.load(dw_base + 3, mask=m, other=0.0).to(tl.float32)
        conv = (sw0 + dw0) * xt + (sw1 + dw1) * s2 + (sw2 + dw2) * s1 + (sw3 + dw3) * s0
        yt = ((conv + xt) * INV_SQRT9).to(tl.bfloat16)
        tl.store(out_ptr + t * C + c0, yt, mask=m)
        s0, s1, s2 = s1, s2, xt

    if UPDATE_STATE:
        tl.store(state_ptr + 0 * C + c0, s0, mask=m)
        tl.store(state_ptr + 1 * C + c0, s1, mask=m)
        tl.store(state_ptr + 2 * C + c0, s2, mask=m)


def dynamic_sconv_forward(
    x: torch.Tensor,
    dyn_w: torch.Tensor,
    state: torch.Tensor,
    static_w: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    update_state: bool = True,
    cand_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal 4-tap dynamic short convolution for full-attention K/V."""
    M, C = x.shape
    out = torch.empty((M, C), device=x.device, dtype=torch.bfloat16)
    if M <= 16:
        cb = cand_buf if cand_buf is not None else out
        bc = 256
        _dyn_sconv_step_kernel[(triton.cdiv(C, bc),)](
            x.contiguous(), dyn_w.contiguous(), state, static_w, out, cb,
            M, C, NH=num_kv_heads, HD=head_dim, INV_SQRT9=1.0 / 3.0,
            RECORD_CAND=(cand_buf is not None), UPDATE_STATE=update_state,
            BLOCK_C=bc, num_warps=4,
        )
        return out
    xf = x.float()
    if cand_buf is not None:
        cand_buf[:M].copy_(xf[:M])
    seq = torch.cat([state, xf], dim=0)  # (M + 3, C)
    if update_state:
        state.copy_(seq[-3:])
    # windows[t, h, hd, lag] for lag=0..3
    win = seq.T.unfold(-1, 4, 1).flip(-1).transpose(0, 1).contiguous()  # (M, C, 4)
    win = win.view(M, num_kv_heads, head_dim, 4)
    w = static_w.T.view(1, num_kv_heads, head_dim, 4) + dyn_w.float().view(M, num_kv_heads, 1, 4)
    conv = (win * w).sum(-1).reshape(M, C)
    return ((conv + xf) / 3.0).to(x.dtype).contiguous()


# --------------------------------------------------------------------------------------------------
# 3. Fused Online-Softmax Attention with Relative Distance Bias & Per-Token Sink
# --------------------------------------------------------------------------------------------------

@triton.jit
def _inkling_sliding_attn_kernel(
    q_ptr, k_ring_ptr, v_ring_ptr, rel_ptr, sink_ptr, pos0_ptr, out_ptr,
    M,
    H: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, HD: tl.constexpr,
    W: tl.constexpr, RING_CAP: tl.constexpr, REL_EXT: tl.constexpr, SCALE: float,
    BLOCK_KV: tl.constexpr,
):
    m = tl.program_id(0)
    h = tl.program_id(1)
    h_kv = h // G
    q_pos_start = tl.load(pos0_ptr)
    q_pos = q_pos_start + m
    kv_abs_end = q_pos_start + M
    kv_abs_start = tl.maximum(0, q_pos_start - (W - 1))
    kv_len = kv_abs_end - kv_abs_start

    offs_d = tl.arange(0, HD)
    qf = tl.load(q_ptr + (m * H + h) * HD + offs_d).to(tl.float32) * SCALE
    m_i = tl.load(sink_ptr + m * H + h).to(tl.float32)
    l_i = 1.0
    acc = tl.zeros((HD,), dtype=tl.float32)

    offs_kv = tl.arange(0, BLOCK_KV)
    for j0 in range(0, kv_len, BLOCK_KV):
        j = j0 + offs_kv
        k_pos = kv_abs_start + j
        dist = q_pos - k_pos
        valid = (j < kv_len) & (dist >= 0) & (dist < W)
        slot = k_pos % RING_CAP

        kb = tl.load(
            k_ring_ptr + (slot[:, None] * HKV + h_kv) * HD + offs_d[None, :],
            mask=valid[:, None], other=0.0,
        ).to(tl.float32)
        vb = tl.load(
            v_ring_ptr + (slot[:, None] * HKV + h_kv) * HD + offs_d[None, :],
            mask=valid[:, None], other=0.0,
        ).to(tl.float32)

        scores = tl.sum(kb * qf[None, :], axis=1)
        rb_idx = tl.clamp(dist, 0, REL_EXT - 1)
        rb = tl.load(rel_ptr + (m * H + h) * REL_EXT + rb_idx, mask=valid & (dist < REL_EXT), other=0.0).to(tl.float32)
        scores = tl.where(valid, scores + rb, -1e30)

        m_blk = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(scores - m_new), 0.0)
        acc = acc * alpha + tl.sum(p[:, None] * vb, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new

    out = (acc / l_i).to(tl.bfloat16)
    tl.store(out_ptr + (m * H + h) * HD + offs_d, out)


def inkling_sliding_attn(
    q: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    rel_logits: torch.Tensor,
    sink: torch.Tensor,
    pos0_ptr: torch.Tensor,
    window: int = 1024,
) -> torch.Tensor:
    """CUDA-graph-safe sliding-window attention reading `q_pos_start` from 0-D GPU tensor `pos0_ptr`."""
    M, H, HD = q.shape
    ring_cap, HKV, _ = k_ring.shape
    REL_EXT = rel_logits.shape[-1]
    out = torch.empty((M, H, HD), device=q.device, dtype=torch.bfloat16)
    _inkling_sliding_attn_kernel[(M, H)](
        q.contiguous(), k_ring, v_ring, rel_logits.contiguous(), sink.contiguous(), pos0_ptr, out,
        M,
        H=H, HKV=HKV, G=H // HKV, HD=HD, W=window, RING_CAP=ring_cap, REL_EXT=REL_EXT, SCALE=HD ** -0.5,
        BLOCK_KV=128, num_warps=4,
    )
    return out


# ---- Full Attention Split-K FlashDecoding for KVStore (bf16 / int8 / int4) ----

@triton.jit
def _inkling_full_splitk_s1_bf16(
    q_ptr, k_ptr, v_ptr, rel_ptr, pos0_ptr, out_p, lse_p, m_p,
    M, sk_kv, sk_n,
    H: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, HD: tl.constexpr,
    REL_EXT: tl.constexpr, SCALE: float, NSPLIT: tl.constexpr, BLOCK_KV: tl.constexpr,
):
    m = tl.program_id(0)
    h = tl.program_id(1)
    sk = tl.program_id(2)
    h_kv = h // G
    q_pos_start = tl.load(pos0_ptr)
    q_pos = q_pos_start + m
    end = q_pos_start + M
    chunk = tl.maximum(64, (((end + NSPLIT - 1) // NSPLIT + 63) // 64) * 64)

    offs_d = tl.arange(0, HD)
    qf = tl.load(q_ptr + (m * H + h) * HD + offs_d).to(tl.float32) * SCALE

    s0 = sk * chunk
    s1 = tl.minimum(s0 + chunk, end)
    m_i = -1e30
    l_i = 0.0
    acc = tl.zeros((HD,), dtype=tl.float32)

    offs_kv = tl.arange(0, BLOCK_KV)
    for j0 in range(s0, s1, BLOCK_KV):
        j = j0 + offs_kv
        dist = q_pos - j
        valid = (j < s1) & (dist >= 0)
        kb = tl.load(k_ptr + h_kv * sk_kv + j[:, None] * sk_n + offs_d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        vb = tl.load(v_ptr + h_kv * sk_kv + j[:, None] * sk_n + offs_d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        scores = tl.sum(kb * qf[None, :], axis=1)
        rb_idx = tl.clamp(dist, 0, REL_EXT - 1)
        rb = tl.load(rel_ptr + (m * H + h) * REL_EXT + rb_idx, mask=valid & (dist < REL_EXT), other=0.0).to(tl.float32)
        scores = tl.where(valid, scores + rb, -1e30)
        m_blk = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(scores - m_new), 0.0)
        acc = acc * alpha + tl.sum(p[:, None] * vb, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new

    out_off = (m * H + h) * NSPLIT + sk
    tl.store(out_p + out_off * HD + offs_d, tl.where(l_i > 0.0, acc / l_i, 0.0))
    tl.store(lse_p + out_off, l_i)
    tl.store(m_p + out_off, m_i)


@triton.jit
def _inkling_full_splitk_s1_i8(
    q_ptr, k_ptr, ks_ptr, v_ptr, vs_ptr, rel_ptr, pos0_ptr, out_p, lse_p, m_p,
    M, sk_kv, sk_n, ss_kv, ss_n,
    H: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, HD: tl.constexpr,
    HALF: tl.constexpr, GS: tl.constexpr,
    REL_EXT: tl.constexpr, SCALE: float, NSPLIT: tl.constexpr, BLOCK_KV: tl.constexpr,
):
    m = tl.program_id(0)
    h = tl.program_id(1)
    sk = tl.program_id(2)
    h_kv = h // G
    q_pos_start = tl.load(pos0_ptr)
    q_pos = q_pos_start + m
    end = q_pos_start + M
    chunk = tl.maximum(64, (((end + NSPLIT - 1) // NSPLIT + 63) // 64) * 64)

    d = tl.arange(0, HALF)
    gg = tl.arange(0, HALF // GS)
    q0 = tl.load(q_ptr + (m * H + h) * HD + d).to(tl.float32) * SCALE
    q1 = tl.load(q_ptr + (m * H + h) * HD + HALF + d).to(tl.float32) * SCALE

    s0 = sk * chunk
    s1 = tl.minimum(s0 + chunk, end)
    m_i = -1e30
    l_i = 0.0
    acc0 = tl.zeros((HALF,), dtype=tl.float32)
    acc1 = tl.zeros((HALF,), dtype=tl.float32)

    offs_kv = tl.arange(0, BLOCK_KV)
    for j0 in range(s0, s1, BLOCK_KV):
        j = j0 + offs_kv
        dist = q_pos - j
        valid = (j < s1) & (dist >= 0)
        sk_lo = tl.reshape(tl.broadcast_to(tl.load(ks_ptr + h_kv * ss_kv + j[:, None] * ss_n + gg[None, :], mask=valid[:, None], other=0.0).to(tl.float32)[:, :, None], (BLOCK_KV, HALF // GS, GS)), (BLOCK_KV, HALF))
        sk_hi = tl.reshape(tl.broadcast_to(tl.load(ks_ptr + h_kv * ss_kv + j[:, None] * ss_n + HALF // GS + gg[None, :], mask=valid[:, None], other=0.0).to(tl.float32)[:, :, None], (BLOCK_KV, HALF // GS, GS)), (BLOCK_KV, HALF))
        sv_lo = tl.reshape(tl.broadcast_to(tl.load(vs_ptr + h_kv * ss_kv + j[:, None] * ss_n + gg[None, :], mask=valid[:, None], other=0.0).to(tl.float32)[:, :, None], (BLOCK_KV, HALF // GS, GS)), (BLOCK_KV, HALF))
        sv_hi = tl.reshape(tl.broadcast_to(tl.load(vs_ptr + h_kv * ss_kv + j[:, None] * ss_n + HALF // GS + gg[None, :], mask=valid[:, None], other=0.0).to(tl.float32)[:, :, None], (BLOCK_KV, HALF // GS, GS)), (BLOCK_KV, HALF))

        k0 = tl.load(k_ptr + h_kv * sk_kv + j[:, None] * sk_n + d[None, :], mask=valid[:, None], other=0).to(tl.float32) * sk_lo
        k1 = tl.load(k_ptr + h_kv * sk_kv + j[:, None] * sk_n + HALF + d[None, :], mask=valid[:, None], other=0).to(tl.float32) * sk_hi
        v0 = tl.load(v_ptr + h_kv * sk_kv + j[:, None] * sk_n + d[None, :], mask=valid[:, None], other=0).to(tl.float32) * sv_lo
        v1 = tl.load(v_ptr + h_kv * sk_kv + j[:, None] * sk_n + HALF + d[None, :], mask=valid[:, None], other=0).to(tl.float32) * sv_hi

        scores = tl.sum(k0 * q0[None, :] + k1 * q1[None, :], axis=1)
        rb_idx = tl.clamp(dist, 0, REL_EXT - 1)
        rb = tl.load(rel_ptr + (m * H + h) * REL_EXT + rb_idx, mask=valid & (dist < REL_EXT), other=0.0).to(tl.float32)
        scores = tl.where(valid, scores + rb, -1e30)
        m_blk = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(scores - m_new), 0.0)
        acc0 = acc0 * alpha + tl.sum(p[:, None] * v0, axis=0)
        acc1 = acc1 * alpha + tl.sum(p[:, None] * v1, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new

    out_off = (m * H + h) * NSPLIT + sk
    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(out_p + out_off * HD + d, acc0 * inv_l)
    tl.store(out_p + out_off * HD + HALF + d, acc1 * inv_l)
    tl.store(lse_p + out_off, l_i)
    tl.store(m_p + out_off, m_i)


@triton.jit
def _inkling_full_splitk_s1_i4(
    q_ptr, k_ptr, ks_ptr, v_ptr, vs_ptr, rel_ptr, pos0_ptr, out_p, lse_p, m_p,
    M, sk_kv, sk_n, ss_kv, ss_n,
    H: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, HD: tl.constexpr,
    HALF: tl.constexpr, GS: tl.constexpr,
    REL_EXT: tl.constexpr, SCALE: float, NSPLIT: tl.constexpr, BLOCK_KV: tl.constexpr,
):
    m = tl.program_id(0)
    h = tl.program_id(1)
    sk = tl.program_id(2)
    h_kv = h // G
    q_pos_start = tl.load(pos0_ptr)
    q_pos = q_pos_start + m
    end = q_pos_start + M
    chunk = tl.maximum(64, (((end + NSPLIT - 1) // NSPLIT + 63) // 64) * 64)

    d = tl.arange(0, HALF)
    gg = tl.arange(0, HALF // GS)
    q0 = tl.load(q_ptr + (m * H + h) * HD + d).to(tl.float32) * SCALE
    q1 = tl.load(q_ptr + (m * H + h) * HD + HALF + d).to(tl.float32) * SCALE

    s0 = sk * chunk
    s1 = tl.minimum(s0 + chunk, end)
    m_i = -1e30
    l_i = 0.0
    acc0 = tl.zeros((HALF,), dtype=tl.float32)
    acc1 = tl.zeros((HALF,), dtype=tl.float32)

    offs_kv = tl.arange(0, BLOCK_KV)
    for j0 in range(s0, s1, BLOCK_KV):
        j = j0 + offs_kv
        dist = q_pos - j
        valid = (j < s1) & (dist >= 0)
        sk_lo = tl.reshape(tl.broadcast_to(tl.load(ks_ptr + h_kv * ss_kv + j[:, None] * ss_n + gg[None, :], mask=valid[:, None], other=0.0).to(tl.float32)[:, :, None], (BLOCK_KV, HALF // GS, GS)), (BLOCK_KV, HALF))
        sk_hi = tl.reshape(tl.broadcast_to(tl.load(ks_ptr + h_kv * ss_kv + j[:, None] * ss_n + HALF // GS + gg[None, :], mask=valid[:, None], other=0.0).to(tl.float32)[:, :, None], (BLOCK_KV, HALF // GS, GS)), (BLOCK_KV, HALF))
        sv_lo = tl.reshape(tl.broadcast_to(tl.load(vs_ptr + h_kv * ss_kv + j[:, None] * ss_n + gg[None, :], mask=valid[:, None], other=0.0).to(tl.float32)[:, :, None], (BLOCK_KV, HALF // GS, GS)), (BLOCK_KV, HALF))
        sv_hi = tl.reshape(tl.broadcast_to(tl.load(vs_ptr + h_kv * ss_kv + j[:, None] * ss_n + HALF // GS + gg[None, :], mask=valid[:, None], other=0.0).to(tl.float32)[:, :, None], (BLOCK_KV, HALF // GS, GS)), (BLOCK_KV, HALF))

        kb = tl.load(k_ptr + h_kv * sk_kv + j[:, None] * sk_n + d[None, :], mask=valid[:, None], other=0).to(tl.int32)
        vb = tl.load(v_ptr + h_kv * sk_kv + j[:, None] * sk_n + d[None, :], mask=valid[:, None], other=0).to(tl.int32)
        k0 = ((kb & 15) - 8).to(tl.float32) * sk_lo
        k1 = (((kb >> 4) & 15) - 8).to(tl.float32) * sk_hi
        v0 = ((vb & 15) - 8).to(tl.float32) * sv_lo
        v1 = (((vb >> 4) & 15) - 8).to(tl.float32) * sv_hi

        scores = tl.sum(k0 * q0[None, :] + k1 * q1[None, :], axis=1)
        rb_idx = tl.clamp(dist, 0, REL_EXT - 1)
        rb = tl.load(rel_ptr + (m * H + h) * REL_EXT + rb_idx, mask=valid & (dist < REL_EXT), other=0.0).to(tl.float32)
        scores = tl.where(valid, scores + rb, -1e30)
        m_blk = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(scores - m_new), 0.0)
        acc0 = acc0 * alpha + tl.sum(p[:, None] * v0, axis=0)
        acc1 = acc1 * alpha + tl.sum(p[:, None] * v1, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new

    out_off = (m * H + h) * NSPLIT + sk
    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(out_p + out_off * HD + d, acc0 * inv_l)
    tl.store(out_p + out_off * HD + HALF + d, acc1 * inv_l)
    tl.store(lse_p + out_off, l_i)
    tl.store(m_p + out_off, m_i)


@triton.jit
def _inkling_full_splitk_s2_sink(
    out_p, lse_p, m_p, sink_ptr, final_out,
    H: tl.constexpr, HD: tl.constexpr, NSPLIT: tl.constexpr,
):
    m = tl.program_id(0)
    h = tl.program_id(1)
    offs_d = tl.arange(0, HD)
    m_i = tl.load(sink_ptr + m * H + h).to(tl.float32)
    l_i = 1.0
    acc = tl.zeros((HD,), dtype=tl.float32)
    base = (m * H + h) * NSPLIT
    for sk in range(NSPLIT):
        mi = tl.load(m_p + base + sk)
        li = tl.load(lse_p + base + sk)
        if li > 0.0:
            vi = tl.load(out_p + (base + sk) * HD + offs_d)
            m_new = tl.maximum(m_i, mi)
            a_old = tl.exp(m_i - m_new)
            a_new = li * tl.exp(mi - m_new)
            acc = acc * a_old + vi * a_new
            l_i = l_i * a_old + a_new
            m_i = m_new
    tl.store(final_out + (m * H + h) * HD + offs_d, (acc / l_i).to(tl.bfloat16))


def inkling_full_kvstore_attn(
    q: torch.Tensor,
    kv_store,
    slot: int,
    rel_logits: torch.Tensor,
    sink: torch.Tensor,
    pos0_ptr: torch.Tensor,
    nsplit: int = 16,
) -> torch.Tensor:
    """CUDA-graph-safe Split-K online softmax over `KVStore` (bf16/int8/int4) with sink and rel_bias."""
    M, H, HD = q.shape
    HKV = kv_store.nkv if hasattr(kv_store, "nkv") else kv_store.kv
    REL_EXT = rel_logits.shape[-1]
    scale = HD ** -0.5

    if kv_store.mode == "int4":
        q = (q.float() @ kv_store.R).to(torch.bfloat16)

    out_p = torch.empty((M * H * nsplit, HD), device=q.device, dtype=torch.float32)
    lse_p = torch.empty((M * H * nsplit,), device=q.device, dtype=torch.float32)
    m_p = torch.empty((M * H * nsplit,), device=q.device, dtype=torch.float32)
    out = torch.empty((M, H, HD), device=q.device, dtype=torch.bfloat16)

    k_buf, v_buf = kv_store.k[slot], kv_store.v[slot]
    if kv_store.mode == "bf16":
        _inkling_full_splitk_s1_bf16[(M, H, nsplit)](
            q.contiguous(), k_buf, v_buf, rel_logits.contiguous(), pos0_ptr, out_p, lse_p, m_p,
            M, k_buf.stride(0), k_buf.stride(1),
            H=H, HKV=HKV, G=H // HKV, HD=HD, REL_EXT=REL_EXT, SCALE=scale, NSPLIT=nsplit, BLOCK_KV=64, num_warps=4,
        )
    elif kv_store.mode == "int8":
        ks_buf, vs_buf = kv_store.ks[slot], kv_store.vs[slot]
        _inkling_full_splitk_s1_i8[(M, H, nsplit)](
            q.contiguous(), k_buf, ks_buf, v_buf, vs_buf, rel_logits.contiguous(), pos0_ptr, out_p, lse_p, m_p,
            M, k_buf.stride(0), k_buf.stride(1), ks_buf.stride(0), ks_buf.stride(1),
            H=H, HKV=HKV, G=H // HKV, HD=HD, HALF=HD // 2, GS=kv_store.GS,
            REL_EXT=REL_EXT, SCALE=scale, NSPLIT=nsplit, BLOCK_KV=64, num_warps=4,
        )
    else:  # int4
        ks_buf, vs_buf = kv_store.ks[slot], kv_store.vs[slot]
        _inkling_full_splitk_s1_i4[(M, H, nsplit)](
            q.contiguous(), k_buf, ks_buf, v_buf, vs_buf, rel_logits.contiguous(), pos0_ptr, out_p, lse_p, m_p,
            M, k_buf.stride(0), k_buf.stride(1), ks_buf.stride(0), ks_buf.stride(1),
            H=H, HKV=HKV, G=H // HKV, HD=HD, HALF=HD // 2, GS=kv_store.GS,
            REL_EXT=REL_EXT, SCALE=scale, NSPLIT=nsplit, BLOCK_KV=64, num_warps=4,
        )

    _inkling_full_splitk_s2_sink[(M, H)](
        out_p, lse_p, m_p, sink.contiguous(), out, H=H, HD=HD, NSPLIT=nsplit, num_warps=4,
    )
    if kv_store.mode == "int4":
        out = (out.float() @ kv_store.R.T).to(torch.bfloat16)
    return out


# --------------------------------------------------------------------------------------------------
# 3b. Fused TensorCore FlashPrefill Attention (Relative Bias + Zero-Value Sink)
# --------------------------------------------------------------------------------------------------

@triton.jit
def _inkling_prefill_attn_kernel(
    q_ptr, k_ptr, v_ptr, rel_ptr, sink_ptr, out_ptr,
    M, Klen, pos_start, ring_cap, window, rel_dim, scale,
    H: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, HEAD_DIM: tl.constexpr,
    HAS_REL: tl.constexpr, IS_SLIDING: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    kv_h = pid_h // G

    rm = pid_m * BM + tl.arange(0, BM)
    rmask = rm < M
    rm_safe = tl.where(rmask, rm, 0)
    offs_d = tl.arange(0, HEAD_DIM)
    q_pos = pos_start + rm

    q_blk = tl.load(
        q_ptr + (rm_safe[:, None] * H + pid_h) * HEAD_DIM + offs_d[None, :],
        mask=rmask[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    sink_m = tl.load(sink_ptr + rm_safe * H + pid_h, mask=rmask, other=0.0).to(tl.float32)

    m_i = sink_m
    l_i = tl.full((BM,), 1.0, dtype=tl.float32)
    acc = tl.zeros((BM, HEAD_DIM), dtype=tl.float32)

    if IS_SLIDING:
        k_lo = tl.maximum(0, pos_start + pid_m * BM - window + 1)
    else:
        k_lo = 0
    k_hi = tl.minimum(Klen, pos_start + (pid_m + 1) * BM)

    offs_bn = tl.arange(0, BN)
    for k0 in range(k_lo, k_hi, BN):
        k_pos = k0 + offs_bn
        kmask = k_pos < k_hi
        k_safe = tl.where(kmask, k_pos, 0)
        slot = (k_safe % ring_cap) if IS_SLIDING else k_safe
        k_blk = tl.load(
            k_ptr + (slot[:, None] * HKV + kv_h) * HEAD_DIM + offs_d[None, :],
            mask=kmask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.bfloat16)
        v_blk = tl.load(
            v_ptr + (slot[:, None] * HKV + kv_h) * HEAD_DIM + offs_d[None, :],
            mask=kmask[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.bfloat16)

        qk = tl.dot(q_blk, tl.trans(k_blk)) * scale
        dist = q_pos[:, None] - k_pos[None, :]
        if IS_SLIDING:
            valid = kmask[None, :] & (dist >= 0) & (dist < window)
        else:
            valid = kmask[None, :] & (dist >= 0)

        if HAS_REL:
            rb_valid = valid & (dist < rel_dim)
            rb_off = (rm_safe[:, None] * H + pid_h) * rel_dim + tl.where(rb_valid, dist, 0)
            rb = tl.load(rel_ptr + rb_off, mask=rmask[:, None] & rb_valid, other=0.0).to(tl.float32)
            qk = qk + tl.where(rb_valid, rb, 0.0)

        qk = tl.where(valid, qk, -1.0e38)
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(qk - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_blk)
        m_i = m_new

    out_blk = (acc / l_i[:, None]).to(tl.bfloat16)
    tl.store(out_ptr + (rm[:, None] * H + pid_h) * HEAD_DIM + offs_d[None, :], out_blk, mask=rmask[:, None])


def inkling_prefill_full_attn(
    q: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    rel_logits: torch.Tensor,
    sink: torch.Tensor,
    pos_start: int,
) -> torch.Tensor:
    """Fused FlashPrefill causal attention with per-query relative bias and zero-value sink."""
    M, H, HD = q.shape
    Klen, HKV, _ = k_all.shape
    rel_dim = rel_logits.shape[-1]
    out = torch.empty((M, H, HD), device=q.device, dtype=torch.bfloat16)
    bm = 64
    _inkling_prefill_attn_kernel[(triton.cdiv(M, bm), H)](
        q.contiguous(), k_all.contiguous(), v_all.contiguous(), rel_logits.contiguous(), sink.contiguous(), out,
        M, Klen, int(pos_start), 1, 0, rel_dim, HD ** -0.5,
        H=H, HKV=HKV, G=H // HKV, HEAD_DIM=HD, HAS_REL=rel_dim > 0, IS_SLIDING=False,
        BM=bm, BN=64, num_warps=4, num_stages=2,
    )
    return out


def inkling_prefill_sliding_attn(
    q: torch.Tensor,
    rk: torch.Tensor,
    rv: torch.Tensor,
    rel_logits: torch.Tensor,
    sink: torch.Tensor,
    pos_start: int,
    window: int,
) -> torch.Tensor:
    """Fused FlashPrefill ring-buffered sliding-window attention with relative bias and zero-value sink."""
    M, H, HD = q.shape
    ring_cap, HKV, _ = rk.shape
    rel_dim = rel_logits.shape[-1]
    eff_win = min(window, rel_dim) if rel_dim > 0 else window
    out = torch.empty((M, H, HD), device=q.device, dtype=torch.bfloat16)
    bm = 64
    _inkling_prefill_attn_kernel[(triton.cdiv(M, bm), H)](
        q.contiguous(), rk.contiguous(), rv.contiguous(), rel_logits.contiguous(), sink.contiguous(), out,
        M, int(pos_start) + M, int(pos_start), ring_cap, eff_win, rel_dim, HD ** -0.5,
        H=H, HKV=HKV, G=H // HKV, HEAD_DIM=HD, HAS_REL=rel_dim > 0, IS_SLIDING=True,
        BM=bm, BN=64, num_warps=4, num_stages=2,
    )
    return out


# --------------------------------------------------------------------------------------------------
# 4. DSpark Draft Attention (Joint [Window/Full/Sink+Window Context, Bidirectional Block])
# --------------------------------------------------------------------------------------------------

@triton.jit
def _dspark_sliding_joint_kernel(
    q_ptr, k_ring_ptr, v_ring_ptr, k_blk_ptr, v_blk_ptr, ctx_len_ptr, out_ptr,
    B: tl.constexpr, B_PAD: tl.constexpr,
    H: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, HD: tl.constexpr,
    W: tl.constexpr, RING_CAP: tl.constexpr, SCALE: float, BLOCK_KV: tl.constexpr,
):
    m = tl.program_id(0)
    h = tl.program_id(1)
    h_kv = h // G
    ctx_len = tl.load(ctx_len_ptr)
    q_pos = ctx_len + m
    kv_start = tl.maximum(0, q_pos - (W - 1))
    ctx_vis = ctx_len - kv_start

    offs_d = tl.arange(0, HD)
    qf = tl.load(q_ptr + (m * H + h) * HD + offs_d).to(tl.float32) * SCALE
    m_i = -1e30
    l_i = 0.0
    acc = tl.zeros((HD,), dtype=tl.float32)

    offs_kv = tl.arange(0, BLOCK_KV)
    for j0 in range(0, ctx_vis, BLOCK_KV):
        j = j0 + offs_kv
        k_pos = kv_start + j
        valid = j < ctx_vis
        slot = k_pos % RING_CAP
        kb = tl.load(k_ring_ptr + (slot[:, None] * HKV + h_kv) * HD + offs_d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        vb = tl.load(v_ring_ptr + (slot[:, None] * HKV + h_kv) * HD + offs_d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        scores = tl.where(valid, tl.sum(kb * qf[None, :], axis=1), -1e30)
        m_blk = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(scores - m_new), 0.0)
        acc = acc * alpha + tl.sum(p[:, None] * vb, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new

    jb = tl.arange(0, B_PAD)
    bvalid = jb < B
    kbb = tl.load(k_blk_ptr + (jb[:, None] * HKV + h_kv) * HD + offs_d[None, :], mask=bvalid[:, None], other=0.0).to(tl.float32)
    vbb = tl.load(v_blk_ptr + (jb[:, None] * HKV + h_kv) * HD + offs_d[None, :], mask=bvalid[:, None], other=0.0).to(tl.float32)
    bscores = tl.where(bvalid, tl.sum(kbb * qf[None, :], axis=1), -1e30)
    m_new = tl.maximum(m_i, tl.max(bscores, axis=0))
    alpha = tl.exp(m_i - m_new)
    bp = tl.where(bvalid, tl.exp(bscores - m_new), 0.0)
    acc = acc * alpha + tl.sum(bp[:, None] * vbb, axis=0)
    l_i = l_i * alpha + tl.sum(bp, axis=0)

    tl.store(out_ptr + (m * H + h) * HD + offs_d, (acc / l_i).to(tl.bfloat16))


def dspark_sliding_joint_attn(
    q_blk: torch.Tensor,
    k_ring: torch.Tensor,
    v_ring: torch.Tensor,
    k_blk: torch.Tensor,
    v_blk: torch.Tensor,
    ctx_len_ptr: torch.Tensor,
    window: int = 1024,
) -> torch.Tensor:
    """CUDA-graph-safe joint sliding-window context + bidirectional block attention for DSpark."""
    B, H, HD = q_blk.shape
    ring_cap, HKV, _ = k_ring.shape
    b_pad = max(1, triton.next_power_of_2(B))
    out = torch.empty((B, H, HD), device=q_blk.device, dtype=torch.bfloat16)
    _dspark_sliding_joint_kernel[(B, H)](
        q_blk.contiguous(), k_ring, v_ring, k_blk.contiguous(), v_blk.contiguous(), ctx_len_ptr, out,
        B=B, B_PAD=b_pad, H=H, HKV=HKV, G=H // HKV, HD=HD,
        W=window, RING_CAP=ring_cap, SCALE=HD ** -0.5, BLOCK_KV=128, num_warps=4,
    )
    return out


@triton.jit
def _dspark_full_splitk_s1_bf16(
    q_ptr, k_ptr, v_ptr, ctx_len_ptr, out_p, lse_p, m_p,
    sk_kv, sk_n,
    H: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, HD: tl.constexpr,
    SCALE: float, NSPLIT: tl.constexpr, BLOCK_KV: tl.constexpr,
    SPARSE: tl.constexpr, SINK: tl.constexpr, WIN: tl.constexpr,
):
    m = tl.program_id(0)
    h = tl.program_id(1)
    sk = tl.program_id(2)
    h_kv = h // G
    ctx_len = tl.load(ctx_len_ptr)
    if SPARSE:
        sink_end = tl.minimum(SINK, ctx_len)
        tail_start = tl.maximum(sink_end, ctx_len - WIN)
        total_keys = sink_end + (ctx_len - tail_start)
    else:
        sink_end = ctx_len
        tail_start = ctx_len
        total_keys = ctx_len
    chunk = tl.maximum(64, (((total_keys + NSPLIT - 1) // NSPLIT + 63) // 64) * 64)

    offs_d = tl.arange(0, HD)
    qf = tl.load(q_ptr + (m * H + h) * HD + offs_d).to(tl.float32) * SCALE
    s0 = sk * chunk
    s1 = tl.minimum(s0 + chunk, total_keys)
    m_i = -1e30
    l_i = 0.0
    acc = tl.zeros((HD,), dtype=tl.float32)

    offs_kv = tl.arange(0, BLOCK_KV)
    for u0 in range(s0, s1, BLOCK_KV):
        u = u0 + offs_kv
        valid = u < s1
        j = tl.where(u < sink_end, u, tail_start + (u - sink_end)) if SPARSE else u
        kb = tl.load(k_ptr + h_kv * sk_kv + j[:, None] * sk_n + offs_d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        vb = tl.load(v_ptr + h_kv * sk_kv + j[:, None] * sk_n + offs_d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        scores = tl.where(valid, tl.sum(kb * qf[None, :], axis=1), -1e30)
        m_blk = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(scores - m_new), 0.0)
        acc = acc * alpha + tl.sum(p[:, None] * vb, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new

    out_off = (m * H + h) * NSPLIT + sk
    tl.store(out_p + out_off * HD + offs_d, tl.where(l_i > 0.0, acc / l_i, 0.0))
    tl.store(lse_p + out_off, l_i)
    tl.store(m_p + out_off, m_i)


@triton.jit
def _dspark_full_splitk_s1_i8(
    q_ptr, k_ptr, ks_ptr, v_ptr, vs_ptr, ctx_len_ptr, out_p, lse_p, m_p,
    sk_kv, sk_n, ss_kv, ss_n,
    H: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, HD: tl.constexpr,
    HALF: tl.constexpr, GS: tl.constexpr,
    SCALE: float, NSPLIT: tl.constexpr, BLOCK_KV: tl.constexpr,
    SPARSE: tl.constexpr, SINK: tl.constexpr, WIN: tl.constexpr,
):
    m = tl.program_id(0)
    h = tl.program_id(1)
    sk = tl.program_id(2)
    h_kv = h // G
    ctx_len = tl.load(ctx_len_ptr)
    if SPARSE:
        sink_end = tl.minimum(SINK, ctx_len)
        tail_start = tl.maximum(sink_end, ctx_len - WIN)
        total_keys = sink_end + (ctx_len - tail_start)
    else:
        sink_end = ctx_len
        tail_start = ctx_len
        total_keys = ctx_len
    chunk = tl.maximum(64, (((total_keys + NSPLIT - 1) // NSPLIT + 63) // 64) * 64)

    d = tl.arange(0, HALF)
    gg = tl.arange(0, HALF // GS)
    q0 = tl.load(q_ptr + (m * H + h) * HD + d).to(tl.float32) * SCALE
    q1 = tl.load(q_ptr + (m * H + h) * HD + HALF + d).to(tl.float32) * SCALE
    s0 = sk * chunk
    s1 = tl.minimum(s0 + chunk, total_keys)
    m_i = -1e30
    l_i = 0.0
    acc0 = tl.zeros((HALF,), dtype=tl.float32)
    acc1 = tl.zeros((HALF,), dtype=tl.float32)

    offs_kv = tl.arange(0, BLOCK_KV)
    for u0 in range(s0, s1, BLOCK_KV):
        u = u0 + offs_kv
        valid = u < s1
        j = tl.where(u < sink_end, u, tail_start + (u - sink_end)) if SPARSE else u
        sk_lo = tl.reshape(tl.broadcast_to(tl.load(ks_ptr + h_kv * ss_kv + j[:, None] * ss_n + gg[None, :], mask=valid[:, None], other=0.0).to(tl.float32)[:, :, None], (BLOCK_KV, HALF // GS, GS)), (BLOCK_KV, HALF))
        sk_hi = tl.reshape(tl.broadcast_to(tl.load(ks_ptr + h_kv * ss_kv + j[:, None] * ss_n + HALF // GS + gg[None, :], mask=valid[:, None], other=0.0).to(tl.float32)[:, :, None], (BLOCK_KV, HALF // GS, GS)), (BLOCK_KV, HALF))
        sv_lo = tl.reshape(tl.broadcast_to(tl.load(vs_ptr + h_kv * ss_kv + j[:, None] * ss_n + gg[None, :], mask=valid[:, None], other=0.0).to(tl.float32)[:, :, None], (BLOCK_KV, HALF // GS, GS)), (BLOCK_KV, HALF))
        sv_hi = tl.reshape(tl.broadcast_to(tl.load(vs_ptr + h_kv * ss_kv + j[:, None] * ss_n + HALF // GS + gg[None, :], mask=valid[:, None], other=0.0).to(tl.float32)[:, :, None], (BLOCK_KV, HALF // GS, GS)), (BLOCK_KV, HALF))

        k0 = tl.load(k_ptr + h_kv * sk_kv + j[:, None] * sk_n + d[None, :], mask=valid[:, None], other=0).to(tl.float32) * sk_lo
        k1 = tl.load(k_ptr + h_kv * sk_kv + j[:, None] * sk_n + HALF + d[None, :], mask=valid[:, None], other=0).to(tl.float32) * sk_hi
        v0 = tl.load(v_ptr + h_kv * sk_kv + j[:, None] * sk_n + d[None, :], mask=valid[:, None], other=0).to(tl.float32) * sv_lo
        v1 = tl.load(v_ptr + h_kv * sk_kv + j[:, None] * sk_n + HALF + d[None, :], mask=valid[:, None], other=0).to(tl.float32) * sv_hi

        scores = tl.where(valid, tl.sum(k0 * q0[None, :] + k1 * q1[None, :], axis=1), -1e30)
        m_blk = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_blk)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(scores - m_new), 0.0)
        acc0 = acc0 * alpha + tl.sum(p[:, None] * v0, axis=0)
        acc1 = acc1 * alpha + tl.sum(p[:, None] * v1, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new

    out_off = (m * H + h) * NSPLIT + sk
    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(out_p + out_off * HD + d, acc0 * inv_l)
    tl.store(out_p + out_off * HD + HALF + d, acc1 * inv_l)
    tl.store(lse_p + out_off, l_i)
    tl.store(m_p + out_off, m_i)


@triton.jit
def _dspark_full_splitk_s2_blk(
    q_ptr, k_blk_ptr, v_blk_ptr, out_p, lse_p, m_p, final_out,
    B: tl.constexpr, B_PAD: tl.constexpr,
    H: tl.constexpr, HKV: tl.constexpr, G: tl.constexpr, HD: tl.constexpr,
    SCALE: float, NSPLIT: tl.constexpr,
):
    m = tl.program_id(0)
    h = tl.program_id(1)
    h_kv = h // G
    offs_d = tl.arange(0, HD)
    m_i = -1e30
    l_i = 0.0
    acc = tl.zeros((HD,), dtype=tl.float32)
    base = (m * H + h) * NSPLIT
    for sk in range(NSPLIT):
        mi = tl.load(m_p + base + sk)
        li = tl.load(lse_p + base + sk)
        if li > 0.0:
            vi = tl.load(out_p + (base + sk) * HD + offs_d)
            m_new = tl.maximum(m_i, mi)
            a_old = tl.exp(m_i - m_new)
            a_new = li * tl.exp(mi - m_new)
            acc = acc * a_old + vi * a_new
            l_i = l_i * a_old + a_new
            m_i = m_new

    qf = tl.load(q_ptr + (m * H + h) * HD + offs_d).to(tl.float32) * SCALE
    jb = tl.arange(0, B_PAD)
    bvalid = jb < B
    kbb = tl.load(k_blk_ptr + (jb[:, None] * HKV + h_kv) * HD + offs_d[None, :], mask=bvalid[:, None], other=0.0).to(tl.float32)
    vbb = tl.load(v_blk_ptr + (jb[:, None] * HKV + h_kv) * HD + offs_d[None, :], mask=bvalid[:, None], other=0.0).to(tl.float32)
    bscores = tl.where(bvalid, tl.sum(kbb * qf[None, :], axis=1), -1e30)
    m_new = tl.maximum(m_i, tl.max(bscores, axis=0))
    alpha = tl.exp(m_i - m_new)
    bp = tl.where(bvalid, tl.exp(bscores - m_new), 0.0)
    acc = acc * alpha + tl.sum(bp[:, None] * vbb, axis=0)
    l_i = l_i * alpha + tl.sum(bp, axis=0)

    tl.store(final_out + (m * H + h) * HD + offs_d, (acc / l_i).to(tl.bfloat16))


def dspark_full_joint_attn(
    q_blk: torch.Tensor,
    kv_store,
    slot: int,
    k_blk: torch.Tensor,
    v_blk: torch.Tensor,
    ctx_len_ptr: torch.Tensor,
    nsplit: int = 16,
    draft_sink: int = 0,
    draft_window: int = 0,
) -> torch.Tensor:
    """CUDA-graph-safe Split-K joint attention (with optional Sink+Window sparse context) for DSpark."""
    B, H, HD = q_blk.shape
    HKV = kv_store.nkv if hasattr(kv_store, "nkv") else kv_store.kv
    b_pad = max(1, triton.next_power_of_2(B))
    scale = HD ** -0.5
    sparse = bool(draft_window > 0)

    out_p = torch.empty((B * H * nsplit, HD), device=q_blk.device, dtype=torch.float32)
    lse_p = torch.empty((B * H * nsplit,), device=q_blk.device, dtype=torch.float32)
    m_p = torch.empty((B * H * nsplit,), device=q_blk.device, dtype=torch.float32)
    out = torch.empty((B, H, HD), device=q_blk.device, dtype=torch.bfloat16)

    q_c = q_blk.contiguous()
    k_c = k_blk.contiguous()
    v_c = v_blk.contiguous()
    k_buf, v_buf = kv_store.k[slot], kv_store.v[slot]
    if kv_store.mode == "bf16":
        _dspark_full_splitk_s1_bf16[(B, H, nsplit)](
            q_c, k_buf, v_buf, ctx_len_ptr, out_p, lse_p, m_p,
            k_buf.stride(0), k_buf.stride(1),
            H=H, HKV=HKV, G=H // HKV, HD=HD, SCALE=scale, NSPLIT=nsplit, BLOCK_KV=64,
            SPARSE=sparse, SINK=max(0, int(draft_sink)), WIN=max(0, int(draft_window)), num_warps=4,
        )
    elif kv_store.mode == "int8":
        ks_buf, vs_buf = kv_store.ks[slot], kv_store.vs[slot]
        _dspark_full_splitk_s1_i8[(B, H, nsplit)](
            q_c, k_buf, ks_buf, v_buf, vs_buf, ctx_len_ptr, out_p, lse_p, m_p,
            k_buf.stride(0), k_buf.stride(1), ks_buf.stride(0), ks_buf.stride(1),
            H=H, HKV=HKV, G=H // HKV, HD=HD, HALF=HD // 2, GS=kv_store.GS,
            SCALE=scale, NSPLIT=nsplit, BLOCK_KV=64,
            SPARSE=sparse, SINK=max(0, int(draft_sink)), WIN=max(0, int(draft_window)), num_warps=4,
        )
    else:
        raise ValueError(f"dspark_full_joint_attn expects bf16 or int8 KVStore, got {kv_store.mode}")

    _dspark_full_splitk_s2_blk[(B, H)](
        q_c, k_c, v_c, out_p, lse_p, m_p, out,
        B=B, B_PAD=b_pad, H=H, HKV=HKV, G=H // HKV, HD=HD, SCALE=scale, NSPLIT=nsplit, num_warps=4,
    )
    return out
