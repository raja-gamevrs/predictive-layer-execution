"""Multi-box sparse KV cache (Quest + ArkVale + TidalDecode) built on KVStore.

Implements:
- BoxedKVStore(KVStore): maintains per-box (k_min, k_max) key digests in the store's native key basis
  (raw BF16 for "bf16"/"int8", rotated K @ R for "int4"), scores boxes with an exact Quest upper-bound
  Triton kernel, partitions Sink + Local + Top-K boxes with zero duplicates and zero host syncs (100%
  CUDA-graph-safe), and attends over selected boxes via a Split-K Triton kernel reusing `_kv_step` and
  `_attn_merge` from `radan_engine.kv`. Supports TidalDecode box-ID reuse across layers via
  `return_box_ids=True` / `box_ids=...`.
- ArkValeBoxPool: manages a bounded GPU box slot cache (`gpu_cap_boxes` per KV head) backed by pinned
  CPU RAM for cold boxes and GPU-resident `(k_min, k_max)` digests. Provides `offload_layer` and
  `recall_and_attend` with non-blocking pinned CPU-to-GPU recall into LRU slots.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from radan_engine.kv import KVStore, LOG2E, MODES, _attn_merge, _kv_step, _rotation


@triton.jit
def _update_box_digests_kernel(
    K_BASIS,
    POS,
    K_MIN,
    K_MAX,
    MAX_BOXES,
    skb_t,
    skb_kv,
    skm_kv,
    skm_b,
    T: tl.constexpr,
    B: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """CUDA-graph-safe digest update for T <= 16 rows without race conditions or host syncs."""
    kv = tl.program_id(0)
    db = tl.program_id(1)
    d = db * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = d < D

    for t in range(T):
        pos = tl.load(POS + t).to(tl.int64)
        box = pos // B
        valid = (pos >= 0) & (box < MAX_BOXES)
        safe_box = tl.where(valid, box, 0)
        k_val = tl.load(
            K_BASIS + t * skb_t + kv * skb_kv + d,
            mask=dmask & valid,
            other=0.0,
        ).to(tl.float32)
        cur_min = tl.load(
            K_MIN + kv * skm_kv + safe_box * skm_b + d,
            mask=dmask & valid,
            other=65536.0,
        ).to(tl.float32)
        cur_max = tl.load(
            K_MAX + kv * skm_kv + safe_box * skm_b + d,
            mask=dmask & valid,
            other=-65536.0,
        ).to(tl.float32)
        new_min = tl.minimum(cur_min, k_val).to(tl.bfloat16)
        new_max = tl.maximum(cur_max, k_val).to(tl.bfloat16)
        tl.store(K_MIN + kv * skm_kv + safe_box * skm_b + d, new_min, mask=dmask & valid)
        tl.store(K_MAX + kv * skm_kv + safe_box * skm_b + d, new_max, mask=dmask & valid)


@triton.jit
def _reduce_contig_boxes_kernel(
    K_BASIS,
    K_MIN,
    K_MAX,
    p0,
    T,
    b0,
    skb_t,
    skb_kv,
    skm_kv,
    skm_b,
    B: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Exact box-wise min/max reduction for a contiguous prefill range [p0, p0 + T)."""
    kv = tl.program_id(0)
    box_off = tl.program_id(1)
    db = tl.program_id(2)
    box = b0 + box_off
    d = db * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = d < D

    tok_start = tl.maximum(0, box * B - p0)
    tok_end = tl.minimum(T, (box + 1) * B - p0)

    cur_min = tl.load(K_MIN + kv * skm_kv + box * skm_b + d, mask=dmask, other=65536.0).to(tl.float32)
    cur_max = tl.load(K_MAX + kv * skm_kv + box * skm_b + d, mask=dmask, other=-65536.0).to(tl.float32)

    offs = tok_start + tl.arange(0, B)
    tmask = (offs < tok_end)[:, None] & dmask[None, :]
    vals = tl.load(
        K_BASIS + offs[:, None] * skb_t + kv * skb_kv + d[None, :],
        mask=tmask,
        other=0.0,
    ).to(tl.float32)
    vals_min = tl.where(tmask, vals, float("inf"))
    vals_max = tl.where(tmask, vals, float("-inf"))
    box_min = tl.minimum(cur_min, tl.min(vals_min, axis=0))
    box_max = tl.maximum(cur_max, tl.max(vals_max, axis=0))

    tl.store(K_MIN + kv * skm_kv + box * skm_b + d, box_min.to(tl.bfloat16), mask=dmask)
    tl.store(K_MAX + kv * skm_kv + box * skm_b + d, box_max.to(tl.bfloat16), mask=dmask)


@triton.jit
def _score_boxes_kernel(
    Q,
    K_MIN,
    K_MAX,
    SCORES,
    ROWS,
    MAX_BOXES,
    sq_kv,
    sq_r,
    sk_kv,
    sk_b,
    ss_kv,
    D: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Exact Quest upper-bound score: max_{r in 0..ROWS-1} sum_d max(q[r,d]*k_min[b,d], q[r,d]*k_max[b,d])."""
    kv = tl.program_id(0)
    bb = tl.program_id(1)
    b = bb * BLOCK_B + tl.arange(0, BLOCK_B)
    bmask = b < MAX_BOXES

    best = tl.full([BLOCK_B], float("-inf"), tl.float32)
    for r0 in range(0, ROWS, BLOCK_R):
        r = r0 + tl.arange(0, BLOCK_R)
        rmask = r < ROWS
        acc = tl.zeros([BLOCK_R, BLOCK_B], tl.float32)
        for d0 in range(0, D, BLOCK_D):
            d = d0 + tl.arange(0, BLOCK_D)
            dmask = d < D
            q_tile = tl.load(
                Q + kv * sq_kv + r[:, None] * sq_r + d[None, :],
                mask=rmask[:, None] & dmask[None, :],
                other=0.0,
            )
            # For k_min <= k_max: max(q*k_min, q*k_max) = max(q,0)*k_max + min(q,0)*k_min
            q_pos = tl.maximum(q_tile, 0.0).to(tl.bfloat16)
            q_neg = tl.minimum(q_tile, 0.0).to(tl.bfloat16)
            k_min_tile = tl.load(
                K_MIN + kv * sk_kv + b[:, None] * sk_b + d[None, :],
                mask=bmask[:, None] & dmask[None, :],
                other=0.0,
            )
            k_max_tile = tl.load(
                K_MAX + kv * sk_kv + b[:, None] * sk_b + d[None, :],
                mask=bmask[:, None] & dmask[None, :],
                other=0.0,
            )
            acc += tl.dot(q_pos, tl.trans(k_max_tile)) + tl.dot(q_neg, tl.trans(k_min_tile))
        acc = tl.where(rmask[:, None], acc, float("-inf"))
        best = tl.maximum(best, tl.max(acc, axis=0))

    tl.store(SCORES + kv * ss_kv + b, best, mask=bmask)


@triton.jit
def _attn_boxed_split(
    Q,
    K,
    V,
    KS,
    VS,
    POS0,
    BOX_IDS,
    SLOT_IDS,
    O,
    MX,
    LS,
    T,
    G,
    ROWS_TOTAL,
    TOTAL_BOXES,
    qk_scale,
    sq_kv,
    sq_r,
    sk_kv,
    sk_n,
    ss_kv,
    ss_n,
    sb_kv,
    sb_s,
    so_kv,
    so_s,
    so_r,
    sm_kv,
    sm_s,
    HALF: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MODE: tl.constexpr,
    GS: tl.constexpr,
    SP_BOXES: tl.constexpr,
):
    """Split-K attention over selected boxes, decoupling logical box positions from physical slot indices."""
    kv = tl.program_id(0)
    sp = tl.program_id(1)
    rb = tl.program_id(2)
    pos0 = tl.load(POS0).to(tl.int64)
    rows = rb * ROWS + tl.arange(0, ROWS)
    rmask = rows < ROWS_TOTAL
    t = rows % T
    limit = pos0 + t
    hi_lim = pos0 + T

    start_b = sp * SP_BOXES
    end_b = tl.minimum(start_b + SP_BOXES, TOTAL_BOXES)

    d = tl.arange(0, HALF)
    q_lo = tl.load(Q + kv * sq_kv + rows[:, None] * sq_r + d[None, :], mask=rmask[:, None], other=0.0)
    q_hi = tl.load(Q + kv * sq_kv + rows[:, None] * sq_r + HALF + d[None, :], mask=rmask[:, None], other=0.0)

    m_i = tl.full([ROWS], float("-inf"), tl.float32)
    l_i = tl.zeros([ROWS], tl.float32)
    acc_lo = tl.zeros([ROWS, HALF], tl.float32)
    acc_hi = tl.zeros([ROWS, HALF], tl.float32)

    for sb in range(start_b, end_b):
        box_idx = tl.load(BOX_IDS + kv * sb_kv + sb * sb_s).to(tl.int64)
        slot_idx = tl.load(SLOT_IDS + kv * sb_kv + sb * sb_s).to(tl.int64)
        if (box_idx >= 0) & (slot_idx >= 0):
            pos_n = box_idx * BLOCK_N + tl.arange(0, BLOCK_N)
            mem_n = slot_idx * BLOCK_N + tl.arange(0, BLOCK_N)
            nmask = pos_n < hi_lim
            ok = (pos_n[None, :] <= limit[:, None]) & nmask[None, :]
            m_i, l_i, acc_lo, acc_hi = _kv_step(
                q_lo,
                q_hi,
                K,
                V,
                KS,
                VS,
                mem_n,
                nmask,
                ok,
                kv,
                sk_kv,
                sk_n,
                ss_kv,
                ss_n,
                d,
                m_i,
                l_i,
                acc_lo,
                acc_hi,
                qk_scale,
                HALF=HALF,
                BLOCK_N=BLOCK_N,
                MODE=MODE,
                GS=GS,
            )

    tl.store(O + kv * so_kv + sp * so_s + rows[:, None] * so_r + d[None, :], acc_lo, mask=rmask[:, None])
    tl.store(O + kv * so_kv + sp * so_s + rows[:, None] * so_r + HALF + d[None, :], acc_hi, mask=rmask[:, None])
    tl.store(MX + kv * sm_kv + sp * sm_s + rows, m_i, mask=rmask)
    tl.store(LS + kv * sm_kv + sp * sm_s + rows, l_i, mask=rmask)


def _update_digests_tensors(
    k_min_j: torch.Tensor,
    k_max_j: torch.Tensor,
    filled_j: torch.Tensor,
    pos_idx: torch.Tensor,
    k: torch.Tensor,
    box_size: int,
    max_boxes: int,
    mode: str,
    R: torch.Tensor | None,
):
    """Update `(k_min_j, k_max_j, filled_j)` for one layer from raw K `(T, KV, D)` at `pos_idx (T,)`."""
    T, n_kv, D = k.shape
    if T == 0:
        return
    pos_l = pos_idx.to(torch.long).contiguous()
    block_d = min(128, triton.next_power_of_2(D))
    grid_d = triton.cdiv(D, block_d)

    if T <= 16:
        k_basis = ((k.float() @ R).to(torch.bfloat16) if mode == "int4" else k.to(torch.bfloat16)).contiguous()
        _update_box_digests_kernel[(n_kv, grid_d)](
            k_basis,
            pos_l,
            k_min_j,
            k_max_j,
            max_boxes,
            k_basis.stride(0),
            k_basis.stride(1),
            k_min_j.stride(0),
            k_min_j.stride(1),
            T=T,
            B=box_size,
            D=D,
            BLOCK_D=block_d,
        )
        filled_j.index_fill_(0, pos_l // box_size, True)
        return

    # Prefill path (T > 16): chunk at 8192 to keep int4 fp32 rotation temporaries bounded.
    for a in range(0, T, 8192):
        b_end = min(T, a + 8192)
        kc = k[a:b_end]
        pc = pos_l[a:b_end]
        tc = kc.shape[0]
        k_basis = ((kc.float() @ R).to(torch.bfloat16) if mode == "int4" else kc.to(torch.bfloat16)).contiguous()
        is_contig = tc == 1 or bool((pc[1:] == (pc[:-1] + 1)).all())
        if is_contig:
            p0 = int(pc[0])
            b0 = p0 // box_size
            b1 = (p0 + tc - 1) // box_size
            n_boxes = b1 - b0 + 1
            _reduce_contig_boxes_kernel[(n_kv, n_boxes, grid_d)](
                k_basis,
                k_min_j,
                k_max_j,
                p0,
                tc,
                b0,
                k_basis.stride(0),
                k_basis.stride(1),
                k_min_j.stride(0),
                k_min_j.stride(1),
                B=box_size,
                D=D,
                BLOCK_D=block_d,
            )
            filled_j[b0 : b1 + 1] = True
        else:
            boxes = pc // box_size
            for s0 in range(0, tc, 2048):
                s1 = min(tc, s0 + 2048)
                kb_chunk = k_basis[s0:s1].transpose(0, 1)
                idx = boxes[s0:s1].view(1, -1, 1).expand(n_kv, -1, D)
                k_min_j.scatter_reduce_(1, idx, kb_chunk, reduce="amin", include_self=True)
                k_max_j.scatter_reduce_(1, idx, kb_chunk, reduce="amax", include_self=True)
            filled_j.index_fill_(0, boxes, True)


def _score_and_select_boxes(
    qr_basis: torch.Tensor,
    k_min_j: torch.Tensor,
    k_max_j: torch.Tensor,
    filled_j: torch.Tensor,
    pos0: torch.Tensor,
    T: int,
    n_kv: int,
    D: int,
    max_boxes: int,
    box_size: int,
    sink_b: int,
    local_b: int,
    topk_b: int,
    scores_buf: torch.Tensor,
    b_idx: torch.Tensor,
) -> torch.Tensor:
    """Score all boxes with Quest upper bound and return disjoint `(n_kv, total_boxes)` int32 box IDs."""
    rows = qr_basis.shape[1]
    block_b = 64
    block_r = 16
    block_d = min(128, D)
    _score_boxes_kernel[(n_kv, triton.cdiv(max_boxes, block_b))](
        qr_basis,
        k_min_j,
        k_max_j,
        scores_buf,
        rows,
        max_boxes,
        qr_basis.stride(0),
        qr_basis.stride(1),
        k_min_j.stride(0),
        k_min_j.stride(1),
        scores_buf.stride(0),
        D=D,
        BLOCK_B=block_b,
        BLOCK_R=block_r,
        BLOCK_D=block_d,
    )

    dev = qr_basis.device
    cur_box = (pos0.reshape(()).to(torch.int64) + (T - 1)) // box_size
    parts = []

    if sink_b > 0:
        s_offs = torch.arange(sink_b, device=dev, dtype=torch.int64)
        sink_valid = s_offs <= (cur_box - local_b)
        sink_ids = torch.where(sink_valid, s_offs.to(torch.int32), -1)
        parts.append(sink_ids.unsqueeze(0).expand(n_kv, sink_b))

    if local_b > 0:
        l_offs = torch.arange(local_b, device=dev, dtype=torch.int64)
        cand_local = (cur_box - local_b + 1) + l_offs
        local_ids = torch.where(cand_local >= 0, cand_local.to(torch.int32), -1)
        parts.append(local_ids.unsqueeze(0).expand(n_kv, local_b))

    if topk_b > 0:
        cand_mask = (b_idx >= sink_b) & (b_idx <= (cur_box - local_b)) & filled_j
        masked_scores = torch.where(cand_mask[None, :], scores_buf, -1e30)
        k_eff = min(topk_b, max_boxes)
        vals, topk_idx = torch.topk(masked_scores, k=k_eff, dim=-1, sorted=True)
        topk_ids = torch.where(vals > -1e29, topk_idx.to(torch.int32), -1)
        if k_eff < topk_b:
            pad = torch.full((n_kv, topk_b - k_eff), -1, device=dev, dtype=torch.int32)
            topk_ids = torch.cat([topk_ids, pad], dim=-1)
        parts.append(topk_ids)

    return torch.cat(parts, dim=-1)


class BoxedKVStore(KVStore):
    """Multi-box sparse KVStore with Quest scoring, TidalDecode box-ID reuse, and CUDA-graph safety."""

    SP_BOXES = 4

    def __init__(
        self,
        n_layers: int,
        n_kv: int,
        max_len: int,
        head_dim: int,
        mode: str,
        device,
        box_size: int = 64,
        sink_boxes: int = 2,
        local_boxes: int = 16,
        topk_boxes: int = 16,
        splits_target: int = 680,
        route_window_to_boxed: bool = False,
    ):
        if box_size not in (32, 64):
            raise ValueError(f"box_size must be 32 or 64, got {box_size}")
        super().__init__(n_layers, n_kv, max_len, head_dim, mode, device, splits_target=splits_target)
        self.box_size = box_size
        self.sink_boxes = sink_boxes
        self.local_boxes = local_boxes
        self.topk_boxes = topk_boxes
        self.route_window_to_boxed = route_window_to_boxed
        self.max_boxes = triton.cdiv(max_len, box_size)

        self.k_min = torch.full((n_layers, n_kv, self.max_boxes, head_dim), 65504.0, device=device, dtype=torch.bfloat16)
        self.k_max = torch.full((n_layers, n_kv, self.max_boxes, head_dim), -65504.0, device=device, dtype=torch.bfloat16)
        self.filled = torch.zeros(n_layers, self.max_boxes, device=device, dtype=torch.bool)
        self._scores_buf = torch.empty(n_kv, self.max_boxes, device=device, dtype=torch.float32)
        self._b_idx = torch.arange(self.max_boxes, device=device, dtype=torch.int64)

    def digest_bytes(self) -> int:
        """Total bytes consumed by box digests `(k_min, k_max, filled)`."""
        return (
            self.k_min.numel() * self.k_min.element_size()
            + self.k_max.numel() * self.k_max.element_size()
            + self.filled.numel() * self.filled.element_size()
        )

    def reset_layer(self, j: int):
        """Reset box digests for layer `j`."""
        self.k_min[j].fill_(65504.0)
        self.k_max[j].fill_(-65504.0)
        self.filled[j].zero_()

    def reset(self):
        """Reset box digests across all layers."""
        self.k_min.fill_(65504.0)
        self.k_max.fill_(-65504.0)
        self.filled.zero_()

    def write(self, j: int, pos_idx: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        """Write quantized KV slots via `KVStore.write` and maintain exact per-box min/max digests."""
        super().write(j, pos_idx, k, v)
        _update_digests_tensors(
            self.k_min[j],
            self.k_max[j],
            self.filled[j],
            pos_idx,
            k,
            self.box_size,
            self.max_boxes,
            self.mode,
            self.R,
        )

    def _select_boxes_basis(
        self,
        j: int,
        qr_basis: torch.Tensor,
        pos0: torch.Tensor,
        T: int,
        sink_boxes: int | None = None,
        local_boxes: int | None = None,
        topk_boxes: int | None = None,
    ) -> torch.Tensor:
        sink_b = self.sink_boxes if sink_boxes is None else sink_boxes
        local_b = self.local_boxes if local_boxes is None else local_boxes
        topk_b = self.topk_boxes if topk_boxes is None else topk_boxes
        return _score_and_select_boxes(
            qr_basis,
            self.k_min[j],
            self.k_max[j],
            self.filled[j],
            pos0,
            T,
            self.kv,
            self.D,
            self.max_boxes,
            self.box_size,
            sink_b,
            local_b,
            topk_b,
            self._scores_buf,
            self._b_idx,
        )

    def select_boxes(
        self,
        j: int,
        q: torch.Tensor,
        pos0: torch.Tensor,
        sink_boxes: int | None = None,
        local_boxes: int | None = None,
        topk_boxes: int | None = None,
    ) -> torch.Tensor:
        """Return `(n_kv, sink_b + local_b + topk_b)` int32 box IDs (`-1` for invalid slots). Graph-safe."""
        H, T, D = q.shape
        rows = (H // self.kv) * T
        q_basis = (q.float() @ self.R).to(torch.bfloat16) if self.mode == "int4" else q.to(torch.bfloat16)
        qr = q_basis.reshape(self.kv, rows, D).contiguous()
        return self._select_boxes_basis(
            j, qr, pos0, T, sink_boxes=sink_boxes, local_boxes=local_boxes, topk_boxes=topk_boxes
        )

    def _get_boxed_bufs(self, rows: int, total_boxes: int):
        ns_b = triton.cdiv(total_boxes, self.SP_BOXES)
        bs_b = triton.next_power_of_2(ns_b)
        key = ("boxed", rows, total_boxes)
        if key not in self._bufs:
            self._bufs[key] = (
                torch.zeros(self.kv, ns_b, rows, self.D, device=self.dev, dtype=torch.float32),
                torch.zeros(self.kv, ns_b, rows, device=self.dev, dtype=torch.float32),
                torch.zeros(self.kv, ns_b, rows, device=self.dev, dtype=torch.float32),
                torch.empty(self.kv, rows, self.D, device=self.dev, dtype=torch.bfloat16),
            )
        return self._bufs[key], ns_b, bs_b

    def attend_boxed(
        self,
        j: int,
        q: torch.Tensor,
        pos0: torch.Tensor,
        scale: float,
        box_ids: torch.Tensor | None = None,
        sink_boxes: int | None = None,
        local_boxes: int | None = None,
        topk_boxes: int | None = None,
        return_box_ids: bool = False,
    ):
        """Attend over selected boxes (`sink + local + topk`) with Split-K Triton kernel. Graph-safe."""
        H, T, D = q.shape
        g = H // self.kv
        rows = g * T
        q_basis = (q.float() @ self.R).to(torch.bfloat16) if self.mode == "int4" else q.to(torch.bfloat16)
        qr = q_basis.reshape(self.kv, rows, D).contiguous()

        if box_ids is None:
            box_ids = self._select_boxes_basis(
                j, qr, pos0, T, sink_boxes=sink_boxes, local_boxes=local_boxes, topk_boxes=topk_boxes
            )
        else:
            box_ids = box_ids.contiguous()
        total_boxes = box_ids.shape[1]
        (O, MX, LS, OUT), ns_b, bs_b = self._get_boxed_bufs(rows, total_boxes)
        K, V, KS, VS = self.k[j], self.v[j], self.ks[j], self.vs[j]
        R = 16 if T <= 16 or rows <= 16 or D > 256 else 32
        rb = -(-rows // R)
        _attn_boxed_split[(self.kv, ns_b, rb)](
            qr,
            K,
            V,
            KS,
            VS,
            pos0,
            box_ids,
            box_ids,
            O,
            MX,
            LS,
            T,
            g,
            rows,
            total_boxes,
            scale * LOG2E,
            qr.stride(0),
            qr.stride(1),
            K.stride(0),
            K.stride(1),
            KS.stride(0),
            KS.stride(1),
            box_ids.stride(0),
            box_ids.stride(1),
            O.stride(0),
            O.stride(1),
            O.stride(2),
            MX.stride(0),
            MX.stride(1),
            HALF=D // 2,
            ROWS=R,
            BLOCK_N=self.box_size,
            MODE=self.code,
            GS=self.GS,
            SP_BOXES=self.SP_BOXES,
            num_warps=4,
            num_stages=1 if D > 256 else 2,
        )
        _attn_merge[(self.kv, rows)](
            O,
            MX,
            LS,
            OUT,
            ns_b,
            O.stride(0),
            O.stride(1),
            O.stride(2),
            MX.stride(0),
            MX.stride(1),
            OUT.stride(0),
            OUT.stride(1),
            D=D,
            BS=bs_b,
            CH=8,
            num_warps=4,
        )
        out = OUT
        if self.mode == "int4":
            out = (out.float() @ self.R.T).to(torch.bfloat16)
        out = out.view(H, T, D)
        if return_box_ids:
            return out, box_ids
        return out

    def attend_window(
        self,
        j: int,
        q: torch.Tensor,
        pos0: torch.Tensor,
        scale: float,
        sink: int = 64,
        window: int = 2048,
    ) -> torch.Tensor:
        """Delegate to `attend_boxed` when `route_window_to_boxed=True`, else `KVStore.attend_window`."""
        if self.route_window_to_boxed:
            return self.attend_boxed(j, q, pos0, scale)
        return super().attend_window(j, q, pos0, scale, sink=sink, window=window)


class ArkValeBoxPool:
    """Bounded GPU box slot pool backed by pinned CPU RAM for cold boxes + GPU-resident digests."""

    GS = 32
    SP_BOXES = 4

    def __init__(
        self,
        n_layers: int,
        n_kv: int,
        max_len: int,
        head_dim: int,
        mode: str,
        device,
        gpu_cap_boxes: int,
        box_size: int = 64,
        sink_boxes: int = 2,
        local_boxes: int = 16,
        topk_boxes: int = 16,
    ):
        if box_size not in (32, 64):
            raise ValueError(f"box_size must be 32 or 64, got {box_size}")
        total_req = sink_boxes + local_boxes + topk_boxes
        if gpu_cap_boxes < total_req:
            raise ValueError(f"gpu_cap_boxes ({gpu_cap_boxes}) must be >= sink+local+topk ({total_req})")

        self.n = n_layers
        self.kv = n_kv
        self.L = max_len
        self.D = head_dim
        self.mode = mode
        self.code = MODES[mode]
        self.dev = torch.device(device)
        self.box_size = box_size
        self.max_boxes = triton.cdiv(max_len, box_size)
        self.gpu_cap_boxes = gpu_cap_boxes
        self.sink_boxes = sink_boxes
        self.local_boxes = local_boxes
        self.topk_boxes = topk_boxes

        width = head_dim if mode == "bf16" else (head_dim if mode == "int8" else head_dim // 2)
        dt = torch.bfloat16 if mode == "bf16" else (torch.int8 if mode == "int8" else torch.uint8)
        self.width = width
        self.dt = dt
        self.G = head_dim // self.GS
        pin = self.dev.type == "cuda" and torch.cuda.is_available()

        # GPU-resident slot pool
        self.gpu_k = torch.zeros(n_layers, n_kv, gpu_cap_boxes, box_size, width, device=self.dev, dtype=dt)
        self.gpu_v = torch.zeros_like(self.gpu_k)
        if mode == "bf16":
            self.gpu_ks = self.gpu_vs = self.gpu_k
        else:
            self.gpu_ks = torch.zeros(n_layers, n_kv, gpu_cap_boxes, box_size, self.G, device=self.dev, dtype=torch.float16)
            self.gpu_vs = torch.zeros_like(self.gpu_ks)

        # Cold box storage in pinned CPU RAM
        self.cpu_k = torch.zeros(n_layers, n_kv, self.max_boxes, box_size, width, device="cpu", dtype=dt, pin_memory=pin)
        self.cpu_v = torch.zeros_like(self.cpu_k)
        if mode == "bf16":
            self.cpu_ks = self.cpu_vs = self.cpu_k
        else:
            self.cpu_ks = torch.zeros(
                n_layers, n_kv, self.max_boxes, box_size, self.G, device="cpu", dtype=torch.float16, pin_memory=pin
            )
            self.cpu_vs = torch.zeros_like(self.cpu_ks)

        # GPU-resident digests
        self.k_min = torch.full((n_layers, n_kv, self.max_boxes, head_dim), 65504.0, device=self.dev, dtype=torch.bfloat16)
        self.k_max = torch.full((n_layers, n_kv, self.max_boxes, head_dim), -65504.0, device=self.dev, dtype=torch.bfloat16)
        self.filled = torch.zeros(n_layers, self.max_boxes, device=self.dev, dtype=torch.bool)

        self.R = _rotation(head_dim, self.dev) if mode == "int4" else None
        self._scores_buf = torch.empty(n_kv, self.max_boxes, device=self.dev, dtype=torch.float32)
        self._b_idx = torch.arange(self.max_boxes, device=self.dev, dtype=torch.int64)
        self._bufs: dict = {}

        # Per-(layer, kv) LRU slot tables on host
        self._slot_to_box = [[[-1] * gpu_cap_boxes for _ in range(n_kv)] for _ in range(n_layers)]
        self._box_to_slot = [[{} for _ in range(n_kv)] for _ in range(n_layers)]
        self._slot_lru = [[[0] * gpu_cap_boxes for _ in range(n_kv)] for _ in range(n_layers)]
        self._tick = 0
        self.hits = 0
        self.misses = 0

        # Pinned CPU + GPU staging buffers for batched non-blocking recall
        stage_cap = max(total_req, gpu_cap_boxes)
        self._cpu_stage_k = torch.empty(n_kv, stage_cap, box_size, width, device="cpu", dtype=dt, pin_memory=pin)
        self._cpu_stage_v = torch.empty_like(self._cpu_stage_k)
        self._gpu_stage_k = torch.empty(n_kv, stage_cap, box_size, width, device=self.dev, dtype=dt)
        self._gpu_stage_v = torch.empty_like(self._gpu_stage_k)
        if mode != "bf16":
            self._cpu_stage_ks = torch.empty(
                n_kv, stage_cap, box_size, self.G, device="cpu", dtype=torch.float16, pin_memory=pin
            )
            self._cpu_stage_vs = torch.empty_like(self._cpu_stage_ks)
            self._gpu_stage_ks = torch.empty(
                n_kv, stage_cap, box_size, self.G, device=self.dev, dtype=torch.float16
            )
            self._gpu_stage_vs = torch.empty_like(self._gpu_stage_ks)
        self._stage_ev = torch.cuda.Event() if pin else None
        self._stage_pending = False

    def reset_layer(self, j: int):
        self.k_min[j].fill_(65504.0)
        self.k_max[j].fill_(-65504.0)
        self.filled[j].zero_()
        for kv in range(self.kv):
            self._slot_to_box[j][kv] = [-1] * self.gpu_cap_boxes
            self._box_to_slot[j][kv].clear()
            self._slot_lru[j][kv] = [0] * self.gpu_cap_boxes

    def reset(self):
        for j in range(self.n):
            self.reset_layer(j)
        self.hits = 0
        self.misses = 0

    def _quant(self, x: torch.Tensor):
        T = x.shape[0]
        xf = x.float()
        if self.mode == "int4":
            xf = xf @ self.R
        b = xf.view(T, self.kv, self.D // self.GS, self.GS)
        amax = b.abs().amax(-1, keepdim=True)
        qmax = 127.0 if self.mode == "int8" else 7.0
        s = (amax / qmax).clamp_min(1e-12)
        c = torch.round(b / s).clamp(-qmax - (0 if self.mode == "int8" else 1), qmax).view(T, self.kv, self.D)
        s = s.squeeze(-1).to(torch.float16)
        if self.mode == "int8":
            return c.to(torch.int8), s
        c = (c + 8).to(torch.uint8)
        h = self.D // 2
        return c[..., :h] | (c[..., h:] << 4), s

    def _alloc_slot(self, j: int, kv: int, box_id: int, protected: set[int]) -> int:
        if box_id in self._box_to_slot[j][kv]:
            slot = self._box_to_slot[j][kv][box_id]
            self._tick += 1
            self._slot_lru[j][kv][slot] = self._tick
            return slot

        # Prefer an empty slot first, otherwise LRU slot not in `protected`
        s2b = self._slot_to_box[j][kv]
        lru = self._slot_lru[j][kv]
        best_slot = -1
        best_tick = 1 << 62
        for s in range(self.gpu_cap_boxes):
            cur_b = s2b[s]
            if cur_b < 0:
                best_slot = s
                break
            if cur_b not in protected and lru[s] < best_tick:
                best_tick = lru[s]
                best_slot = s
        if best_slot < 0:
            raise RuntimeError("ArkValeBoxPool exhausted GPU slots; increase gpu_cap_boxes")
        old_b = s2b[best_slot]
        if old_b >= 0:
            self._box_to_slot[j][kv].pop(old_b, None)
        s2b[best_slot] = box_id
        self._box_to_slot[j][kv][box_id] = best_slot
        self._tick += 1
        lru[best_slot] = self._tick
        return best_slot

    def write(self, j: int, pos_idx: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        """Quantize and write KV into cold CPU storage + update GPU digests (and GPU slots if resident)."""
        _update_digests_tensors(
            self.k_min[j],
            self.k_max[j],
            self.filled[j],
            pos_idx,
            k,
            self.box_size,
            self.max_boxes,
            self.mode,
            self.R,
        )
        if self.mode == "bf16":
            kc = k.transpose(0, 1).to(torch.bfloat16)
            vc = v.transpose(0, 1).to(torch.bfloat16)
            kss = vss = None
        else:
            kc_t, kss_t = self._quant(k)
            vc_t, vss_t = self._quant(v)
            kc, vc = kc_t.transpose(0, 1), vc_t.transpose(0, 1)
            kss, vss = kss_t.transpose(0, 1), vss_t.transpose(0, 1)

        pos_cpu = pos_idx.to("cpu", dtype=torch.long)
        boxes_cpu = pos_cpu // self.box_size
        offs_cpu = pos_cpu % self.box_size
        kc_cpu = kc.to("cpu")
        vc_cpu = vc.to("cpu")
        self.cpu_k[j, :, boxes_cpu, offs_cpu] = kc_cpu
        self.cpu_v[j, :, boxes_cpu, offs_cpu] = vc_cpu
        if self.mode != "bf16":
            kss_cpu = kss.to("cpu")
            vss_cpu = vss.to("cpu")
            self.cpu_ks[j, :, boxes_cpu, offs_cpu] = kss_cpu
            self.cpu_vs[j, :, boxes_cpu, offs_cpu] = vss_cpu

        # Mirror writes into any GPU-resident slots for touched boxes
        unique_boxes = boxes_cpu.unique().tolist()
        for b_id in unique_boxes:
            mask_b = boxes_cpu == b_id
            off_b = offs_cpu[mask_b].to(self.dev)
            idx_b = mask_b.nonzero(as_tuple=False).squeeze(-1).to(self.dev)
            for kv in range(self.kv):
                slot = self._box_to_slot[j][kv].get(b_id)
                if slot is not None:
                    self.gpu_k[j, kv, slot].index_copy_(0, off_b, kc[kv].index_select(0, idx_b))
                    self.gpu_v[j, kv, slot].index_copy_(0, off_b, vc[kv].index_select(0, idx_b))
                    if self.mode != "bf16":
                        self.gpu_ks[j, kv, slot].index_copy_(0, off_b, kss[kv].index_select(0, idx_b))
                        self.gpu_vs[j, kv, slot].index_copy_(0, off_b, vss[kv].index_select(0, idx_b))

    def offload_layer(self, j: int, end_box: int, store: BoxedKVStore | None = None):
        """Offload cold boxes `[0..end_box)` to pinned CPU RAM while retaining sink + tail hot boxes on GPU."""
        if end_box <= 0:
            return
        if store is not None:
            if store.mode != self.mode or store.box_size != self.box_size:
                raise ValueError("store mode/box_size must match ArkValeBoxPool")
            n_tok = min(self.L, end_box * self.box_size)
            pad_tok = end_box * self.box_size
            k_view = self.cpu_k[j, :, :end_box].view(self.kv, pad_tok, self.width)
            v_view = self.cpu_v[j, :, :end_box].view(self.kv, pad_tok, self.width)
            k_view[:, :n_tok].copy_(store.k[j, :, :n_tok].to("cpu"), non_blocking=False)
            v_view[:, :n_tok].copy_(store.v[j, :, :n_tok].to("cpu"), non_blocking=False)
            if self.mode != "bf16":
                ks_view = self.cpu_ks[j, :, :end_box].view(self.kv, pad_tok, self.G)
                vs_view = self.cpu_vs[j, :, :end_box].view(self.kv, pad_tok, self.G)
                ks_view[:, :n_tok].copy_(store.ks[j, :, :n_tok].to("cpu"), non_blocking=False)
                vs_view[:, :n_tok].copy_(store.vs[j, :, :n_tok].to("cpu"), non_blocking=False)
            self.k_min[j, :, :end_box].copy_(store.k_min[j, :, :end_box])
            self.k_max[j, :, :end_box].copy_(store.k_max[j, :, :end_box])
            self.filled[j, :end_box].copy_(store.filled[j, :end_box])

        # Keep only sink boxes + tail boxes (up to gpu_cap_boxes) in GPU slots; cold boxes live in CPU RAM.
        sink_keep = list(range(min(self.sink_boxes, end_box)))
        tail_cap = max(0, self.gpu_cap_boxes - len(sink_keep))
        tail_start = max(len(sink_keep), end_box - tail_cap)
        hot_boxes = sink_keep + list(range(tail_start, end_box))
        hot_set = set(hot_boxes)

        for kv in range(self.kv):
            self._slot_to_box[j][kv] = [-1] * self.gpu_cap_boxes
            self._box_to_slot[j][kv].clear()
            self._slot_lru[j][kv] = [0] * self.gpu_cap_boxes

        if hot_boxes:
            hb_cpu = torch.tensor(hot_boxes, device="cpu", dtype=torch.long)
            m = len(hot_boxes)
            for kv in range(self.kv):
                self._cpu_stage_k[kv, :m].copy_(self.cpu_k[j, kv].index_select(0, hb_cpu))
                self._cpu_stage_v[kv, :m].copy_(self.cpu_v[j, kv].index_select(0, hb_cpu))
                self.gpu_k[j, kv, :m].copy_(self._cpu_stage_k[kv, :m], non_blocking=True)
                self.gpu_v[j, kv, :m].copy_(self._cpu_stage_v[kv, :m], non_blocking=True)
                if self.mode != "bf16":
                    self._cpu_stage_ks[kv, :m].copy_(self.cpu_ks[j, kv].index_select(0, hb_cpu))
                    self._cpu_stage_vs[kv, :m].copy_(self.cpu_vs[j, kv].index_select(0, hb_cpu))
                    self.gpu_ks[j, kv, :m].copy_(self._cpu_stage_ks[kv, :m], non_blocking=True)
                    self.gpu_vs[j, kv, :m].copy_(self._cpu_stage_vs[kv, :m], non_blocking=True)
                for s_idx, b_id in enumerate(hot_boxes):
                    if b_id in hot_set:
                        self._slot_to_box[j][kv][s_idx] = b_id
                        self._box_to_slot[j][kv][b_id] = s_idx
                        self._tick += 1
                        self._slot_lru[j][kv][s_idx] = self._tick
            if self._stage_ev is not None:
                self._stage_ev.record()
                self._stage_pending = True

    def _get_bufs(self, rows: int, total_boxes: int):
        ns_b = triton.cdiv(total_boxes, self.SP_BOXES)
        bs_b = triton.next_power_of_2(ns_b)
        key = (rows, total_boxes)
        if key not in self._bufs:
            self._bufs[key] = (
                torch.zeros(self.kv, ns_b, rows, self.D, device=self.dev, dtype=torch.float32),
                torch.zeros(self.kv, ns_b, rows, device=self.dev, dtype=torch.float32),
                torch.zeros(self.kv, ns_b, rows, device=self.dev, dtype=torch.float32),
                torch.empty(self.kv, rows, self.D, device=self.dev, dtype=torch.bfloat16),
            )
        return self._bufs[key], ns_b, bs_b

    def recall_and_attend(
        self,
        j: int,
        q: torch.Tensor,
        pos0: torch.Tensor,
        scale: float,
        box_ids: torch.Tensor | None = None,
        sink_boxes: int | None = None,
        local_boxes: int | None = None,
        topk_boxes: int | None = None,
        return_box_ids: bool = False,
    ):
        """Score GPU digests, non-blocking copy missing cold boxes from pinned CPU RAM, and attend."""
        H, T, D = q.shape
        g = H // self.kv
        rows = g * T
        q_basis = (q.float() @ self.R).to(torch.bfloat16) if self.mode == "int4" else q.to(torch.bfloat16)
        qr = q_basis.reshape(self.kv, rows, D).contiguous()

        if box_ids is None:
            sink_b = self.sink_boxes if sink_boxes is None else sink_boxes
            local_b = self.local_boxes if local_boxes is None else local_boxes
            topk_b = self.topk_boxes if topk_boxes is None else topk_boxes
            box_ids = _score_and_select_boxes(
                qr,
                self.k_min[j],
                self.k_max[j],
                self.filled[j],
                pos0,
                T,
                self.kv,
                D,
                self.max_boxes,
                self.box_size,
                sink_b,
                local_b,
                topk_b,
                self._scores_buf,
                self._b_idx,
            )
        else:
            box_ids = box_ids.contiguous()
        total_boxes = box_ids.shape[1]
        box_ids_cpu = box_ids.to("cpu").tolist()
        slot_ids_cpu = [[-1] * total_boxes for _ in range(self.kv)]

        if self._stage_pending and self._stage_ev is not None:
            self._stage_ev.synchronize()
            self._stage_pending = False

        any_copied = False
        for kv in range(self.kv):
            needed = {b for b in box_ids_cpu[kv] if b >= 0}
            miss_boxes: list[int] = []
            miss_slots: list[int] = []
            for idx_col, b in enumerate(box_ids_cpu[kv]):
                if b < 0:
                    continue
                if b in self._box_to_slot[j][kv]:
                    self.hits += 1
                    slot = self._alloc_slot(j, kv, b, needed)
                else:
                    self.misses += 1
                    slot = self._alloc_slot(j, kv, b, needed)
                    miss_boxes.append(b)
                    miss_slots.append(slot)
                slot_ids_cpu[kv][idx_col] = slot

            if miss_boxes:
                any_copied = True
                m = len(miss_boxes)
                mb_cpu = torch.tensor(miss_boxes, device="cpu", dtype=torch.long)
                ms_gpu = torch.tensor(miss_slots, device=self.dev, dtype=torch.long)
                torch.index_select(self.cpu_k[j, kv], 0, mb_cpu, out=self._cpu_stage_k[kv, :m])
                torch.index_select(self.cpu_v[j, kv], 0, mb_cpu, out=self._cpu_stage_v[kv, :m])
                self._gpu_stage_k[kv, :m].copy_(self._cpu_stage_k[kv, :m], non_blocking=True)
                self._gpu_stage_v[kv, :m].copy_(self._cpu_stage_v[kv, :m], non_blocking=True)
                self.gpu_k[j, kv].index_copy_(0, ms_gpu, self._gpu_stage_k[kv, :m])
                self.gpu_v[j, kv].index_copy_(0, ms_gpu, self._gpu_stage_v[kv, :m])
                if self.mode != "bf16":
                    torch.index_select(self.cpu_ks[j, kv], 0, mb_cpu, out=self._cpu_stage_ks[kv, :m])
                    torch.index_select(self.cpu_vs[j, kv], 0, mb_cpu, out=self._cpu_stage_vs[kv, :m])
                    self._gpu_stage_ks[kv, :m].copy_(self._cpu_stage_ks[kv, :m], non_blocking=True)
                    self._gpu_stage_vs[kv, :m].copy_(self._cpu_stage_vs[kv, :m], non_blocking=True)
                    self.gpu_ks[j, kv].index_copy_(0, ms_gpu, self._gpu_stage_ks[kv, :m])
                    self.gpu_vs[j, kv].index_copy_(0, ms_gpu, self._gpu_stage_vs[kv, :m])

        if any_copied and self._stage_ev is not None:
            self._stage_ev.record()
            self._stage_pending = True

        slot_ids = torch.tensor(slot_ids_cpu, device=self.dev, dtype=torch.int32)
        flat_n = self.gpu_cap_boxes * self.box_size
        K = self.gpu_k[j].view(self.kv, flat_n, self.width)
        V = self.gpu_v[j].view(self.kv, flat_n, self.width)
        KS = K if self.mode == "bf16" else self.gpu_ks[j].view(self.kv, flat_n, self.G)
        VS = V if self.mode == "bf16" else self.gpu_vs[j].view(self.kv, flat_n, self.G)

        (O, MX, LS, OUT), ns_b, bs_b = self._get_bufs(rows, total_boxes)
        R = 16 if T <= 16 or rows <= 16 or D > 256 else 32
        rb = -(-rows // R)
        _attn_boxed_split[(self.kv, ns_b, rb)](
            qr,
            K,
            V,
            KS,
            VS,
            pos0,
            box_ids,
            slot_ids,
            O,
            MX,
            LS,
            T,
            g,
            rows,
            total_boxes,
            scale * LOG2E,
            qr.stride(0),
            qr.stride(1),
            K.stride(0),
            K.stride(1),
            KS.stride(0),
            KS.stride(1),
            box_ids.stride(0),
            box_ids.stride(1),
            O.stride(0),
            O.stride(1),
            O.stride(2),
            MX.stride(0),
            MX.stride(1),
            HALF=D // 2,
            ROWS=R,
            BLOCK_N=self.box_size,
            MODE=self.code,
            GS=self.GS,
            SP_BOXES=self.SP_BOXES,
            num_warps=4,
            num_stages=1 if D > 256 else 2,
        )
        _attn_merge[(self.kv, rows)](
            O,
            MX,
            LS,
            OUT,
            ns_b,
            O.stride(0),
            O.stride(1),
            O.stride(2),
            MX.stride(0),
            MX.stride(1),
            OUT.stride(0),
            OUT.stride(1),
            D=D,
            BS=bs_b,
            CH=8,
            num_warps=4,
        )
        out = OUT
        if self.mode == "int4":
            out = (out.float() @ self.R.T).to(torch.bfloat16)
        out = out.view(H, T, D)
        if return_box_ids:
            return out, box_ids
        return out
