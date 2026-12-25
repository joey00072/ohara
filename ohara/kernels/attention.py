"""Attention kernels for the hybrid model: sliding window, top-k selection, index-sparse, causal.

Every function takes (batch, time, heads, head_dim) tensors and shared KV heads
(GQA/MQA, ``heads % kv_heads == 0``), matching ``ohara.models.hybrid.model.attend``.
Keys may be longer than queries (``Lk >= Lq``): the queries are then the last ``Lq``
positions of the key sequence (bottom-right alignment, as FlashAttention), so query i sits
at key position ``p = Lk - Lq + i``. Context parallelism uses this for window halos and
for gathered keys (pass ``k[:, :p_last + 1]``).

- ``sliding_window_attention``: key j is visible to query p when 0 <= p - j < window.
- ``select_topk``: the HySparse oracle selection of ``select_tokens`` as int32 indices,
  computed in query chunks so memory is O(chunk * Lk), never O(Lq * Lk).
- ``sparse_index_attention``: each query attends to its forced window plus its indices;
  indices outside 0..p - window (padding, future or window keys) are ignored.
- ``causal_attention``: full causal attention (SDPA/cuDNN with enable_gqa, or FA4 with LSE).

The Triton kernels put the query heads that share a KV head on the MMA row axis, so MQA
with 14 heads reads each key once per token tile. Softmax statistics are FP32; QK and PV
products run in the input dtype with FP32 accumulation. The Triton backward passes (window,
sparse) are bitwise deterministic (no floating-point atomics). FA4's backward is deterministic
only under ``torch.use_deterministic_algorithms(True)``, which also routes window backward
passes to the Triton kernels and "auto" causal attention to FA4. CPU tensors (and
``backend="torch"``) use dense masked SDPA references.
"""

import collections
import functools
import importlib.util

import torch
import torch.nn.functional as F

from ohara.kernels._specialization import no_specialize, runtime_scalars

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installs.
    triton = None


def _reference(q, k, v, mask):
    return F.scaled_dot_product_attention(*(a.transpose(1, 2) for a in (q, k, v)), attn_mask=mask,
                                          enable_gqa=q.size(2) != k.size(2)).transpose(1, 2)


def _distance(length, keys, device):
    keys = length if keys is None else keys
    return torch.arange(keys - length, keys, device=device)[:, None] - torch.arange(keys, device=device)


def window_mask(length, window, device, keys=None):
    """(Lq, Lk) bool mask, True where 0 <= p - j < window (bottom-right aligned)."""
    distance = _distance(length, keys, device)
    return (distance >= 0) & (distance < window)


def indices_mask(indices, window, keys=None):
    """Dense (B, Lq, Lk) mask of the forced window plus valid selected indices (reference only)."""
    batch, length, _ = indices.shape
    keys = length if keys is None else keys
    distance = _distance(length, keys, indices.device)
    hit = torch.zeros(batch, length, keys + 1, dtype=torch.bool, device=indices.device)
    hit.scatter_(-1, torch.where((indices < 0) | (indices >= keys), keys, indices.long()), True)
    return ((distance >= 0) & (distance < window)) | (hit[..., :keys] & (distance >= window))


def document_starts(tokens, eos_token_id):
    """(B, T) int32 index of the first token of each token's document: a new document starts
    right after every ``eos_token_id`` (``ohara.pretrain.data.document_positions``'s rule)."""
    index = torch.arange(tokens.size(1), device=tokens.device, dtype=torch.int32).expand_as(tokens)
    starts = torch.zeros_like(index)
    starts[:, 1:] = torch.where(tokens[:, :-1] == eos_token_id, index[:, 1:], 0)
    return starts.cummax(1).values.contiguous()


def document_ends(starts):
    """(B, T) int32 index of the last token of each token's document, from ``document_starts``."""
    index = torch.arange(starts.size(1), device=starts.device, dtype=starts.dtype).expand_as(starts).contiguous()
    return (torch.searchsorted(starts.contiguous(), index, right=True, out_int32=True) - 1).contiguous()


def document_mask(starts, keys=None):
    """(B, Lq, Lk) bool mask, True where key j lies in query p's document or after its start
    (combine with a causal/window mask). ``starts`` are key indices; Lk == Lq by default."""
    keys = starts.size(1) if keys is None else keys
    return torch.arange(keys, device=starts.device)[None, None, :] >= starts[:, :, None]


def _documents(q, k, starts, ends):
    """Validate document bounds for (q, k): int32 contiguous (B, Lq), ``ends`` derived if missing."""
    if starts is None:
        return None, None
    if k.size(1) != q.size(1) or starts.shape != q.shape[:2]:
        raise ValueError("document masking needs Lk == Lq and starts of shape (B, Lq)")
    starts = starts.to(torch.int32).contiguous()
    ends = document_ends(starts) if ends is None else ends.to(torch.int32).contiguous()
    return starts, ends


def _use_triton(q, backend):
    if backend == "torch" or (backend == "auto" and not q.is_cuda):
        return False
    if triton is None or not q.is_cuda:
        raise ValueError("Triton attention kernels need CUDA tensors and triton")
    return True


if triton is not None:
    LOG2E = tl.constexpr(1.4426950408889634)

    @triton.jit(do_not_specialize=no_specialize('TQ', 'TK', 'W', 'EXT'))
    def _window_fwd(Q, K, V, O, L, S, R, TQ, TK, W, EXT, scale,
                    H: tl.constexpr, HK: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, STORE_O: tl.constexpr, DOC: tl.constexpr,
                    BIAS: tl.constexpr = False):
        """Rows are (query, head-in-group) pairs of one KV head; keys j with 0 <= p - j < W.
        DOC: also j >= S[b, query] (the query's document start), skipping blocks before it.
        BIAS: score += R[b, t, h, p - j] for p - j < EXT (relative logits, (B, TQ, H, EXT))."""
        pid, bh = tl.program_id(0), tl.program_id(1)
        b, hk = (bh // HK).to(tl.int64), bh % HK
        shift = TK - TQ
        rows = pid * BM + tl.arange(0, BM)
        t = rows // G
        live = t < TQ
        head_row = (b * TQ + t) * H + hk * G + rows % G
        d = tl.arange(0, D)
        q = tl.load(Q + head_row[:, None] * D + d[None, :], live[:, None], 0.)
        last = tl.minimum((pid * BM + BM - 1) // G, TQ - 1) + shift
        lo = tl.maximum((pid * BM) // G + shift - W + 1, 0)
        if DOC:
            first = tl.load(S + b * TQ + t, live, TK)
            lo = tl.maximum(lo, tl.min(first, 0))
        m = tl.full((BM,), -float("inf"), tl.float32)
        s_sum = tl.zeros((BM,), tl.float32)
        acc = tl.zeros((BM, D), tl.float32)
        for start in range(lo, last + 1, BN):
            n = start + tl.arange(0, BN)
            koff = ((b * TK + n) * HK + hk) * D
            k = tl.load(K + koff[:, None] + d[None, :], (n <= last)[:, None], 0.)
            s = tl.dot(q, tl.trans(k)) * (scale * LOG2E)
            dist = (t + shift)[:, None] - n[None, :]
            keep = (dist >= 0) & (dist < W)
            if DOC:
                keep = keep & (n[None, :] >= first[:, None])
            if BIAS:
                bias = tl.load(R + head_row[:, None] * EXT + dist, keep & (dist < EXT) & live[:, None], 0.)
                s = s + bias.to(tl.float32) * LOG2E
            s = tl.where(keep, s, -float("inf"))
            m_new = tl.maximum(m, tl.max(s, 1))
            m_safe = tl.where(m_new == -float("inf"), 0., m_new)
            alpha = tl.exp2(m - m_safe)
            p = tl.exp2(s - m_safe[:, None])
            s_sum = s_sum * alpha + tl.sum(p, 1)
            if STORE_O:
                v = tl.load(V + koff[:, None] + d[None, :], (n <= last)[:, None], 0.)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m = m_new
        s_sum = tl.where(live, s_sum, 1.)
        tl.store(L + head_row, (m + tl.log2(s_sum)) / LOG2E, live)
        if STORE_O:
            tl.store(O + head_row[:, None] * D + d[None, :], (acc / s_sum[:, None]).to(O.dtype.element_ty),
                     live[:, None])

    @triton.jit(do_not_specialize=no_specialize('TQ', 'TK', 'W', 'EXT'))
    def _window_dq(Q, K, V, DO, L, DELTA, DQ, S, R, DR, TQ, TK, W, EXT, scale,
                   H: tl.constexpr, HK: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, DOC: tl.constexpr, BIAS: tl.constexpr = False):
        """BIAS: also the relative logits' gradient DR[b, t, h, p - j] = dS (each entry once: plain stores)."""
        pid, bh = tl.program_id(0), tl.program_id(1)
        b, hk = (bh // HK).to(tl.int64), bh % HK
        shift = TK - TQ
        rows = pid * BM + tl.arange(0, BM)
        t = rows // G
        live = t < TQ
        head_row = (b * TQ + t) * H + hk * G + rows % G
        d = tl.arange(0, D)
        q = tl.load(Q + head_row[:, None] * D + d[None, :], live[:, None], 0.)
        do = tl.load(DO + head_row[:, None] * D + d[None, :], live[:, None], 0.)
        lse = tl.load(L + head_row, live, 0.) * LOG2E
        delta = tl.load(DELTA + head_row, live, 0.)
        last = tl.minimum((pid * BM + BM - 1) // G, TQ - 1) + shift
        lo = tl.maximum((pid * BM) // G + shift - W + 1, 0)
        if DOC:
            first = tl.load(S + b * TQ + t, live, TK)
            lo = tl.maximum(lo, tl.min(first, 0))
        dq = tl.zeros((BM, D), tl.float32)
        for start in range(lo, last + 1, BN):
            n = start + tl.arange(0, BN)
            koff = ((b * TK + n) * HK + hk) * D
            k = tl.load(K + koff[:, None] + d[None, :], (n <= last)[:, None], 0.)
            v = tl.load(V + koff[:, None] + d[None, :], (n <= last)[:, None], 0.)
            dist = (t + shift)[:, None] - n[None, :]
            s = tl.dot(q, tl.trans(k)) * (scale * LOG2E)
            keep = (dist >= 0) & (dist < W) & live[:, None]
            if DOC:
                keep = keep & (n[None, :] >= first[:, None])
            if BIAS:
                band = keep & (dist < EXT)
                s = s + tl.load(R + head_row[:, None] * EXT + dist, band, 0.).to(tl.float32) * LOG2E
            p = tl.where(keep, tl.exp2(s - lse[:, None]), 0.)
            ds = p * (tl.dot(do, tl.trans(v)) - delta[:, None])
            if BIAS:
                tl.store(DR + head_row[:, None] * EXT + dist, ds.to(DR.dtype.element_ty), band)
            dq += tl.dot(ds.to(k.dtype), k)
        tl.store(DQ + head_row[:, None] * D + d[None, :], (dq * scale).to(DQ.dtype.element_ty), live[:, None])

    @triton.jit(do_not_specialize=no_specialize('TQ', 'TK', 'W', 'EXT'))
    def _window_dkv(Q, K, V, DO, L, DELTA, DK, DV, S, E, R, TQ, TK, W, EXT, scale,
                    H: tl.constexpr, HK: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                    BM: tl.constexpr, BN: tl.constexpr, DOC: tl.constexpr, BIAS: tl.constexpr = False):
        """Key-block-centric: queries with 0 <= p - j < W, no atomics. DOC: also S[b, p] <= j,
        and queries stop at the last document end E of the block's keys."""
        pid, bh = tl.program_id(0), tl.program_id(1)
        b, hk = (bh // HK).to(tl.int64), bh % HK
        shift = TK - TQ
        n = pid * BN + tl.arange(0, BN)
        kv_live = n < TK
        koff = ((b * TK + n) * HK + hk) * D
        d = tl.arange(0, D)
        k = tl.load(K + koff[:, None] + d[None, :], kv_live[:, None], 0.)
        v = tl.load(V + koff[:, None] + d[None, :], kv_live[:, None], 0.)
        dk = tl.zeros((BN, D), tl.float32)
        dv = tl.zeros((BN, D), tl.float32)
        t_lo = tl.maximum(pid * BN - shift, 0)
        t_hi = tl.minimum(pid * BN + BN - 1 + W - 1 - shift, TQ - 1)
        if DOC:
            t_hi = tl.minimum(t_hi, tl.max(tl.load(E + b * TK + n, kv_live, -1), 0) - shift)
        for r0 in range(t_lo * G, (t_hi + 1) * G, BM):
            rows = r0 + tl.arange(0, BM)
            t = rows // G
            live = t <= t_hi
            head_row = (b * TQ + t) * H + hk * G + rows % G
            q = tl.load(Q + head_row[:, None] * D + d[None, :], live[:, None], 0.)
            do = tl.load(DO + head_row[:, None] * D + d[None, :], live[:, None], 0.)
            lse = tl.load(L + head_row, live, 0.) * LOG2E
            delta = tl.load(DELTA + head_row, live, 0.)
            dist = (t + shift)[:, None] - n[None, :]
            s = tl.dot(q, tl.trans(k)) * (scale * LOG2E)
            keep = (dist >= 0) & (dist < W) & live[:, None]
            if DOC:
                keep = keep & (n[None, :] >= tl.load(S + b * TQ + t, live, TK)[:, None])
            if BIAS:
                bias = tl.load(R + head_row[:, None] * EXT + dist, keep & (dist < EXT), 0.)
                s = s + bias.to(tl.float32) * LOG2E
            p = tl.where(keep, tl.exp2(s - lse[:, None]), 0.)
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)
            ds = p * (tl.dot(do, tl.trans(v)) - delta[:, None])
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
        tl.store(DK + koff[:, None] + d[None, :], (dk * scale).to(DK.dtype.element_ty), kv_live[:, None])
        tl.store(DV + koff[:, None] + d[None, :], dv.to(DV.dtype.element_ty), kv_live[:, None])

    @triton.jit
    def _online_step(q, k, v, keep, m, s_sum, acc, scale):
        s = tl.where(keep, tl.dot(q, tl.trans(k)) * (scale * LOG2E), -float("inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        m_safe = tl.where(m_new == -float("inf"), 0., m_new)
        alpha = tl.exp2(m - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        return m_new, s_sum * alpha + tl.sum(p, 1), acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)

    @triton.jit
    def _rows(X, rows, ok, D: tl.constexpr, TMA: tl.constexpr):
        """Rows of a (rows, D) tensor; TMA: a tensor descriptor with (1, D) blocks (Blackwell gather)."""
        if TMA:
            return X.gather(tl.where(ok, rows, 0).to(tl.int32), 0)
        else:
            return tl.load(X + rows.to(tl.int64)[:, None] * D + tl.arange(0, D)[None, :], ok[:, None], 0.)

    @triton.jit
    def _grad_step(q, do, k, v, keep, lse, delta, scale):
        """(dQ part, dK, dV) of one key tile; dQ still needs ``* scale``."""
        p = tl.where(keep, tl.exp2(tl.dot(q, tl.trans(k)) * (scale * LOG2E) - lse[:, None]), 0.)
        ds = p * (tl.dot(do, tl.trans(v)) - delta[:, None])
        return (tl.dot(ds.to(k.dtype), k), tl.dot(tl.trans(ds.to(q.dtype)), q) * scale,
                tl.dot(tl.trans(p.to(do.dtype)), do))

    @triton.jit
    def _store_records(BUF, pos, hk, ok, dk, dv, HK: tl.constexpr, D: tl.constexpr, TMA: tl.constexpr):
        """dK/dV records: rows of a (records * HK, 2D) buffer; TMA: scatter (masked rows land out of bounds)."""
        if TMA:
            row = tl.where(ok, pos * HK + hk, 2**30).to(tl.int32)
            BUF.scatter(dk.to(BUF.dtype), row, 0)
            BUF.scatter(dv.to(BUF.dtype), row, D)
        else:
            row = (pos.to(tl.int64) * HK + hk) * (2 * D)
            d = tl.arange(0, D)
            tl.store(BUF + row[:, None] + d[None, :], dk.to(BUF.dtype.element_ty), ok[:, None])
            tl.store(BUF + row[:, None] + D + d[None, :], dv.to(BUF.dtype.element_ty), ok[:, None])

    @triton.jit(do_not_specialize=no_specialize('TQ', 'TK', 'W', 'NBLK'))
    def _sparse_plan(I, UK, UB, MODE, UC, TQ, TK, W, NBLK,
                     NI: tl.constexpr, BQ: tl.constexpr, NS: tl.constexpr, RATIO4: tl.constexpr, NW: tl.constexpr,
                     S, DOC: tl.constexpr):
        """Records of one block of BQ queries. Union mode (the queries share keys): one record per
        distinct valid key with a bitmask of the queries that chose it. Pair mode: one record per
        valid (query, slot). UK maps record -> key (-1 unused); UC counts the block's records.
        DOC: keys before the query's document start S[b, query] are invalid."""
        g = tl.program_id(0)
        b = (g // NBLK).to(tl.int64)
        e = tl.arange(0, NS)
        qi = e // (NI + NW)
        t = g % NBLK * BQ + qi
        live = (e < BQ * (NI + NW)) & (t < TQ)
        slot = e % (NI + NW)
        idx = tl.load(I + (b * TQ + t) * NI + slot, live & (slot < NI), -1)
        if NW > 0:
            idx = tl.where(slot < NI, idx, t + TK - TQ - (slot - NI))
        ok = live & (idx >= 0) & tl.where(slot < NI, idx <= t + TK - TQ - W, True)
        if DOC:
            ok = ok & (idx >= tl.load(S + b * TQ + t, live, TK))
        comp = tl.sort(tl.where(ok, idx * BQ + qi, TK * BQ))
        key = comp // BQ
        first = ((e == 0) | (key != tl.gather(key, tl.maximum(e - 1, 0), 0))) & (key < TK)
        count = tl.sum(first.to(tl.int32), 0)
        pairs = tl.sum(ok.to(tl.int32), 0)
        union = 4 * pairs >= RATIO4 * count
        rec = g.to(tl.int64) * (BQ * (NI + NW))
        tl.store(MODE + g, union.to(tl.int32))
        tl.store(UC + g, tl.where(union, count, pairs))
        if union:
            slot = tl.cumsum(first.to(tl.int32), 0) - 1
            tl.store(UK + rec + slot, key, first)
            tl.atomic_or(UB + rec + slot, 1 << (comp % BQ), key < TK, sem="relaxed")
        else:
            tl.store(UK + rec + e, tl.where(ok, idx, -1), e < BQ * (NI + NW))

    @triton.jit(do_not_specialize=no_specialize('TQ', 'TK', 'W', 'NBLK'))
    def _union_fwd(Q, K, V, UK, UB, UC, MODE, O, L, TQ, TK, W, NBLK, scale,
                   H: tl.constexpr, HK: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                   NI: tl.constexpr, BQ: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                   TMA: tl.constexpr, S, DOC: tl.constexpr):
        """Union-mode block: rows are its (query, head) pairs; the block's window keys, then its
        distinct selected keys, masked per query by the bitmask. Other blocks: empty loops."""
        g, hk = tl.program_id(0), tl.program_id(1)
        mine = tl.load(MODE + g) != 0
        b = (g // NBLK).to(tl.int64)
        t0 = g % NBLK * BQ
        shift = TK - TQ
        r = tl.arange(0, BM)
        qi = r // G
        t = t0 + qi
        live = (qi < BQ) & (t < TQ) & mine
        head_row = (b * TQ + t) * H + hk * G + r % G
        d = tl.arange(0, D)
        q = tl.load(Q + head_row[:, None] * D + d[None, :], live[:, None], 0.)
        m = tl.full((BM,), -float("inf"), tl.float32)
        s_sum = tl.zeros((BM,), tl.float32)
        acc = tl.zeros((BM, D), tl.float32)
        last = tl.where(mine, tl.minimum(t0 + BQ - 1, TQ - 1) + shift, -1)
        lo = tl.maximum(t0 + shift - W + 1, 0)
        if DOC:
            first = tl.load(S + b * TQ + t, live, TK)
            lo = tl.maximum(lo, tl.min(first, 0))
        for start in range(lo, last + 1, BN):
            n = start + tl.arange(0, BN)
            rows = (b * TK + n) * HK + hk
            k = _rows(K, rows, n <= last, D, TMA)
            v = _rows(V, rows, n <= last, D, TMA)
            dist = (t + shift)[:, None] - n[None, :]
            keep = (dist >= 0) & (dist < W) & live[:, None]
            if DOC:
                keep = keep & (n[None, :] >= first[:, None])
            m, s_sum, acc = _online_step(q, k, v, keep, m, s_sum, acc, scale)
        rec = g.to(tl.int64) * (BQ * NI)
        count = tl.where(mine, tl.load(UC + g), 0)
        for u0 in range(0, count, BN):
            u = u0 + tl.arange(0, BN)
            ok = u < count
            rows = (b * TK + tl.load(UK + rec + u, ok, 0)) * HK + hk
            k = _rows(K, rows, ok, D, TMA)
            v = _rows(V, rows, ok, D, TMA)
            bits = tl.load(UB + rec + u, ok, 0)
            keep = (((bits[None, :] >> tl.minimum(qi, 31)[:, None]) & 1) != 0) & live[:, None]
            m, s_sum, acc = _online_step(q, k, v, keep, m, s_sum, acc, scale)
        s_sum = tl.where(live, s_sum, 1.)
        tl.store(O + head_row[:, None] * D + d[None, :], (acc / s_sum[:, None]).to(O.dtype.element_ty), live[:, None])
        tl.store(L + head_row, (m + tl.log2(s_sum)) / LOG2E, live)

    @triton.jit(do_not_specialize=no_specialize('TQ', 'TK', 'W', 'NBLK'))
    def _pair_fwd(Q, K, V, UK, MODE, O, L, TQ, TK, W, NBLK, scale,
                  H: tl.constexpr, HK: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                  NI: tl.constexpr, BQ: tl.constexpr, BG: tl.constexpr, BN: tl.constexpr,
                  TMA: tl.constexpr, S, DOC: tl.constexpr):
        """Pair-mode query: its window, then its own records; heads as rows."""
        pid, hk = tl.program_id(0), tl.program_id(1)
        g = pid // BQ
        t = g % NBLK * BQ + pid % BQ
        mine = (t < TQ) & (tl.load(MODE + g) == 0)
        b = (g // NBLK).to(tl.int64)
        pos = t + TK - TQ
        h = tl.arange(0, BG)
        live = (h < G) & mine
        head_row = (b * TQ + t) * H + hk * G + h
        d = tl.arange(0, D)
        q = tl.load(Q + head_row[:, None] * D + d[None, :], live[:, None], 0.)
        m = tl.full((BG,), -float("inf"), tl.float32)
        s_sum = tl.zeros((BG,), tl.float32)
        acc = tl.zeros((BG, D), tl.float32)
        lo = tl.maximum(pos - W + 1, 0)
        if DOC:
            lo = tl.maximum(lo, tl.load(S + b * TQ + t, mine, 0))
        for start in range(lo, tl.where(mine, pos + 1, 0), BN):
            n = start + tl.arange(0, BN)
            rows = (b * TK + n) * HK + hk
            k = _rows(K, rows, n <= pos, D, TMA)
            v = _rows(V, rows, n <= pos, D, TMA)
            m, s_sum, acc = _online_step(q, k, v, (n <= pos)[None, :], m, s_sum, acc, scale)
        rec = g.to(tl.int64) * (BQ * NI) + pid % BQ * NI
        for start in range(0, tl.where(mine, NI, 0), BN):
            slot = start + tl.arange(0, BN)
            key = tl.load(UK + rec + slot, slot < NI, -1)
            rows = (b * TK + key) * HK + hk
            k = _rows(K, rows, key >= 0, D, TMA)
            v = _rows(V, rows, key >= 0, D, TMA)
            m, s_sum, acc = _online_step(q, k, v, (key >= 0)[None, :], m, s_sum, acc, scale)
        s_sum = tl.where(live, s_sum, 1.)
        tl.store(O + head_row[:, None] * D + d[None, :], (acc / s_sum[:, None]).to(O.dtype.element_ty), live[:, None])
        tl.store(L + head_row, (m + tl.log2(s_sum)) / LOG2E, live)

    @triton.jit(do_not_specialize=no_specialize('TQ', 'TK', 'NBLK', 'G0', 'C0'))
    def _union_bwd(Q, K, V, DO, L, DELTA, UK, UB, UC, MODE, RANK, OFFS, DQW, DQ, BUF, TQ, TK, NBLK, G0, C0, scale,
                   H: tl.constexpr, HK: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                   NI: tl.constexpr, BQ: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                   TMA: tl.constexpr, TMA_STORE: tl.constexpr):
        """Index part of a union-mode block: dQ (+ the window's DQW) and one dK/dV record per
        distinct key, summed over the block's queries, stored at its CSR position."""
        g, hk = G0 + tl.program_id(0), tl.program_id(1)
        mine = tl.load(MODE + g) != 0
        b = (g // NBLK).to(tl.int64)
        r = tl.arange(0, BM)
        qi = r // G
        t = g % NBLK * BQ + qi
        live = (qi < BQ) & (t < TQ) & mine
        head_row = (b * TQ + t) * H + hk * G + r % G
        d = tl.arange(0, D)
        q = tl.load(Q + head_row[:, None] * D + d[None, :], live[:, None], 0.)
        do = tl.load(DO + head_row[:, None] * D + d[None, :], live[:, None], 0.)
        lse = tl.load(L + head_row, live, 0.) * LOG2E
        delta = tl.load(DELTA + head_row, live, 0.)
        dq = tl.zeros((BM, D), tl.float32)
        rec = g.to(tl.int64) * (BQ * NI)
        base = tl.load(OFFS + C0)
        count = tl.where(mine, tl.load(UC + g), 0)
        for u0 in range(0, count, BN):
            u = u0 + tl.arange(0, BN)
            ok = u < count
            rows = (b * TK + tl.load(UK + rec + u, ok, 0)) * HK + hk
            k = _rows(K, rows, ok, D, TMA)
            v = _rows(V, rows, ok, D, TMA)
            bits = tl.load(UB + rec + u, ok, 0)
            keep = (((bits[None, :] >> tl.minimum(qi, 31)[:, None]) & 1) != 0) & live[:, None]
            dq_part, dk, dv = _grad_step(q, do, k, v, keep, lse, delta, scale)
            dq += dq_part
            _store_records(BUF, tl.load(RANK + rec + u, ok, 0) - base, hk, ok, dk, dv, HK, D, TMA_STORE)
        dq = dq * scale + tl.load(DQW + head_row[:, None] * D + d[None, :], live[:, None], 0.)
        tl.store(DQ + head_row[:, None] * D + d[None, :], dq.to(DQ.dtype.element_ty), live[:, None])

    @triton.jit(do_not_specialize=no_specialize('TQ', 'TK', 'NBLK', 'G0', 'C0'))
    def _pair_bwd(Q, K, V, DO, L, DELTA, UK, UB, UC, MODE, RANK, OFFS, DQW, DQ, BUF, TQ, TK, NBLK, G0, C0, scale,
                  H: tl.constexpr, HK: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                  NI: tl.constexpr, BQ: tl.constexpr, BG: tl.constexpr, BN: tl.constexpr,
                  TMA: tl.constexpr, TMA_STORE: tl.constexpr):
        """Index part of a pair-mode query: dQ (+ DQW) and one dK/dV record per pair."""
        pid, hk = tl.program_id(0), tl.program_id(1)
        g = G0 + pid // BQ
        t = g % NBLK * BQ + pid % BQ
        mine = (t < TQ) & (tl.load(MODE + g) == 0)
        b = (g // NBLK).to(tl.int64)
        h = tl.arange(0, BG)
        live = (h < G) & mine
        head_row = (b * TQ + t) * H + hk * G + h
        d = tl.arange(0, D)
        q = tl.load(Q + head_row[:, None] * D + d[None, :], live[:, None], 0.)
        do = tl.load(DO + head_row[:, None] * D + d[None, :], live[:, None], 0.)
        lse = tl.load(L + head_row, live, 0.) * LOG2E
        delta = tl.load(DELTA + head_row, live, 0.)
        dq = tl.zeros((BG, D), tl.float32)
        rec = g.to(tl.int64) * (BQ * NI) + pid % BQ * NI
        base = tl.load(OFFS + C0)
        for start in range(0, tl.where(mine, NI, 0), BN):
            slot = start + tl.arange(0, BN)
            key = tl.load(UK + rec + slot, slot < NI, -1)
            ok = key >= 0
            rows = (b * TK + key) * HK + hk
            k = _rows(K, rows, ok, D, TMA)
            v = _rows(V, rows, ok, D, TMA)
            dq_part, dk, dv = _grad_step(q, do, k, v, ok[None, :] & live[:, None], lse, delta, scale)
            dq += dq_part
            _store_records(BUF, tl.load(RANK + rec + slot, ok, 0) - base, hk, ok, dk, dv, HK, D, TMA_STORE)
        dq = dq * scale + tl.load(DQW + head_row[:, None] * D + d[None, :], live[:, None], 0.)
        tl.store(DQ + head_row[:, None] * D + d[None, :], dq.to(DQ.dtype.element_ty), live[:, None])

    @triton.jit(do_not_specialize=no_specialize('ROWS'))
    def _row_dot(A, B, OUT, ROWS, D: tl.constexpr, BR: tl.constexpr):
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        off = r.to(tl.int64)[:, None] * D + tl.arange(0, D)[None, :]
        a = tl.load(A + off, (r < ROWS)[:, None], 0.).to(tl.float32)
        b = tl.load(B + off, (r < ROWS)[:, None], 0.).to(tl.float32)
        tl.store(OUT + r, tl.sum(a * b, 1), r < ROWS)

    @triton.jit(do_not_specialize=no_specialize('C0'))
    def _record_reduce(BUF, OFFS, DKW, DVW, DK, DV, C0,
                       HK: tl.constexpr, D: tl.constexpr, BE: tl.constexpr, LAST: tl.constexpr):
        """Key-centric, deterministic: dK/dV = window part + the key's records in CSR order."""
        pid, hk = tl.program_id(0), tl.program_id(1)
        base = tl.load(OFFS + C0)
        start = tl.load(OFFS + C0 + pid) - base
        stop = tl.load(OFFS + C0 + pid + 1) - base
        d = tl.arange(0, D)
        out = (pid.to(tl.int64) * HK + hk) * D
        acc_k = tl.load(DKW + out + d)
        acc_v = tl.load(DVW + out + d)
        for e0 in range(start, stop, BE):
            e = e0 + tl.arange(0, BE)
            row = (e.to(tl.int64) * HK + hk) * (2 * D)
            ok = (e < stop)[:, None]
            acc_k += tl.sum(tl.load(BUF + row[:, None] + d[None, :], ok, 0.).to(tl.float32), 0)
            acc_v += tl.sum(tl.load(BUF + row[:, None] + D + d[None, :], ok, 0.).to(tl.float32), 0)
        if LAST:
            tl.store(DK + out + d, acc_k.to(DK.dtype.element_ty))
            tl.store(DV + out + d, acc_v.to(DV.dtype.element_ty))
        else:
            tl.store(DKW + out + d, acc_k)
            tl.store(DVW + out + d, acc_v)

    @triton.jit(do_not_specialize=no_specialize('TQ', 'TK', 'W', 'C0', 'NK'))
    def _selection_probs(Q, K, L, P, S, TQ, TK, W, C0, NK, scale,
                         H: tl.constexpr, HK: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                         BM: tl.constexpr, BN: tl.constexpr, FILL: tl.constexpr, DOC: tl.constexpr):
        """Head-mean causal softmax probabilities of candidate keys (p - j >= W; DOC: and
        j >= S[b, p], the query's document start), else -1. Without FILL, tiles with no
        candidate are not written (the fused top-k never reads them)."""
        pid_n, pid_m, b = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
        shift = TK - TQ
        t = C0 + pid_m * BM + tl.arange(0, BM)
        n = pid_n * BN + tl.arange(0, BN)
        live = t < TQ
        rows = (b * tl.num_programs(1) * BM + pid_m * BM + tl.arange(0, BM)).to(tl.int64)
        d = tl.arange(0, D)
        has = pid_n * BN + W <= C0 + pid_m * BM + BM - 1 + shift
        if DOC:
            first = tl.load(S + b * TQ + t, live, TK)
            has = has & (pid_n * BN + BN - 1 >= tl.min(first, 0))
        if has:
            acc = tl.zeros((BM, BN), tl.float32)
            for hk in range(HK):
                k = tl.load(K + ((b * TK + n[:, None]) * HK + hk) * D + d[None, :], (n < NK)[:, None], 0.)
                for g in range(G):
                    head = hk * G + g
                    q = tl.load(Q + ((b * TQ + t[:, None]) * H + head) * D + d[None, :], live[:, None], 0.)
                    lse = tl.load(L + (b * TQ + t) * H + head, live, 0.) * LOG2E
                    acc += tl.exp2(tl.dot(q, tl.trans(k)) * (scale * LOG2E) - lse[:, None])
            cand = ((t + shift)[:, None] - n[None, :] >= W) & live[:, None] & (n < NK)[None, :]
            if DOC:
                cand = cand & (n[None, :] >= first[:, None])
            tl.store(P + rows[:, None] * NK + n[None, :], tl.where(cand, acc / H, -1.), (n < NK)[None, :])
        elif FILL:
            tl.store(P + rows[:, None] * NK + n[None, :], tl.full((BM, BN), -1., tl.float32), (n < NK)[None, :])

    @triton.jit(do_not_specialize=no_specialize('ROWS', 'STRIDE', 'BATCH', 'FIRST', 'COLS', 'SQ0', 'STQ'))
    @runtime_scalars('ROWS', 'STRIDE', 'BATCH', 'FIRST', 'COLS')
    def _selection_end(END, S, ROWS: tl.constexpr, STRIDE: tl.constexpr, BATCH: tl.constexpr,
                       FIRST: tl.constexpr, COLS: tl.constexpr, TOPK: tl.constexpr, BLOCK: tl.constexpr,
                       SQ0, STQ, DOC: tl.constexpr):
        x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        r = x % STRIDE
        count = tl.minimum(tl.maximum(FIRST + r, 0), COLS)
        many = count > TOPK
        if DOC:  # Candidates are S[b, query]..count-1.
            many = count - tl.load(S + (x // STRIDE) * STQ + SQ0 + r, (r < ROWS) & (x < BATCH * STRIDE), 0) > TOPK
        tl.store(END + x, tl.where((r < ROWS) & many, count, 0), x < BATCH * STRIDE)

    @triton.jit(do_not_specialize=no_specialize('TQ', 'TK', 'W', 'C0', 'NK', 'ROWS', 'SQ0', 'STQ'))
    def _select_rows(P, OUT, TQ, TK, W, C0, NK, ROWS,
                     KSEL: tl.constexpr, KP: tl.constexpr, BLOCK: tl.constexpr,
                     CHOSEN, THRESHOLD: tl.constexpr, S, SQ0, STQ, DOC: tl.constexpr):
        """Top-KSEL candidates of one probability row, ascending key order, -1 padded: an exact
        radix select on the FP32 bits (4 passes of 8 bits), then one compacting pass. Exact ties
        at the threshold keep the lowest keys. DOC: candidates start at S[b, SQ0 + t]."""
        r, b = tl.program_id(0), tl.program_id(1).to(tl.int64)
        t = C0 + r
        count = tl.minimum(tl.maximum(t + TK - TQ - W + 1, 0), NK)  # Candidates: keys lo..count-1.
        lo = 0
        if DOC:
            lo = tl.minimum(tl.load(S + b * STQ + SQ0 + t), count)
        out = OUT + (b * TQ + t) * KSEL
        o = tl.arange(0, KP)
        if count - lo <= KSEL:
            tl.store(out + o, tl.where(o < count - lo, lo + o, -1), o < KSEL)
        else:
            row = P + (b * ROWS + r) * NK
            if THRESHOLD:
                chosen = tl.load(CHOSEN + (b * ROWS + r) * KSEL + o, o < KSEL, 0)
                values = tl.load(row + chosen, o < KSEL, float("inf"))
                prefix = tl.min(values, 0).to(tl.int32, bitcast=True)
                above_count = 0
                for start in range(lo, count, BLOCK):
                    n = start + tl.arange(0, BLOCK)
                    x = tl.load(row + n, n < count, 0.).to(tl.int32, bitcast=True)
                    above_count += tl.sum(((n < count) & (x > prefix)).to(tl.int32), 0)
                need = KSEL - above_count
            else:
                bins = tl.arange(0, 256)
                prefix = 0
                need = KSEL
                for i in tl.static_range(4):
                    hist = tl.zeros((256,), tl.int32)
                    for start in range(lo, count, BLOCK):
                        n = start + tl.arange(0, BLOCK)
                        x = tl.load(row + n, n < count, 0.).to(tl.int32, bitcast=True)  # >= 0: monotone bits.
                        match = n < count
                        if i > 0:
                            match = match & ((x >> (32 - 8 * i)) == prefix)
                        hist += tl.histogram((x >> (24 - 8 * i)) & 255, 256, mask=match)
                    above = tl.cumsum(hist, 0, reverse=True)
                    digit = tl.max(tl.where(above >= need, bins, 0), 0)
                    need -= tl.sum(tl.where(bins > digit, hist, 0), 0)
                    prefix = (prefix << 8) | digit
            taken = 0
            ties = 0
            for start in range(lo, count, BLOCK):
                n = start + tl.arange(0, BLOCK)
                x = tl.load(row + n, n < count, 0.).to(tl.int32, bitcast=True)
                tie = (n < count) & (x == prefix)
                take = ((n < count) & (x > prefix)) | (tie & (ties + tl.cumsum(tie.to(tl.int32), 0) <= need))
                tl.store(out + taken + tl.cumsum(take.to(tl.int32), 0) - 1, n, take)
                taken += tl.sum(take.to(tl.int32), 0)
                ties += tl.sum(tie.to(tl.int32), 0)


@functools.cache
def _has_deep_select():
    return (importlib.util.find_spec("deep_select") is not None
            and torch.cuda.get_device_capability() in ((9, 0), (10, 0), (10, 3)))


@torch.library.custom_op("ohara_attention::deep_select", mutates_args=())
def _deep_select(probs: torch.Tensor, length: int, keys: int, window: int,
                 start: int, rows: int, topk: int, starts: torch.Tensor | None = None) -> torch.Tensor:
    """DeepSelect supplies the threshold; our compaction preserves ascending/lowest-key ties.
    ``starts``: document starts (B, length); keys before them hold -1 (FILL) and are skipped."""
    import deep_select

    batch, stride, cols = probs.shape
    end = torch.empty(batch * stride, device=probs.device, dtype=torch.int32)
    doc = dict(S=end if starts is None else starts, SQ0=start, STQ=length, DOC=starts is not None)
    _selection_end[(triton.cdiv(batch * stride, 256),)](
        end, doc["S"], rows, stride, batch, start + keys - length - window + 1, cols, topk,
        BLOCK=256, SQ0=start, STQ=length, DOC=doc["DOC"])
    aligned = F.pad(probs, (0, (-cols) % 256)) if cols % 256 else probs
    _, chosen = deep_select.topk(aligned.view(batch * stride, -1), topk, end=end, indices_type=torch.int32,
                                idx_oob_fill_value=0, return_value=False, abort_when_nan_found=False)
    result = torch.empty((batch, stride, topk), device=probs.device, dtype=torch.int32)
    _select_rows[(rows, batch)](probs, result, stride, keys - length + stride + start, window, 0, cols, stride,
                                KSEL=topk, KP=triton.next_power_of_2(topk), BLOCK=1024,
                                CHOSEN=chosen, THRESHOLD=True, **doc,
                                num_warps=4)
    return result


@_deep_select.register_fake
def _(probs, length, keys, window, start, rows, topk, starts=None):
    return probs.new_empty((*probs.shape[:2], topk), dtype=torch.int32)


def _check(q, k, v):
    if q.ndim != 4 or k.shape != v.shape or k.size(0) != q.size(0) or k.size(3) != q.size(3):
        raise ValueError("expected q (B,Lq,H,D) and k/v (B,Lk,HK,D)")
    if k.size(1) < q.size(1):
        raise ValueError("keys must cover the queries (Lk >= Lq, bottom-right aligned)")
    if q.size(2) % k.size(2):
        raise ValueError("query heads must be a multiple of KV heads")
    return q.contiguous(), k.contiguous(), v.contiguous()


def _check_triton(q, k, v):
    if q.size(3) not in (16, 32, 64, 128, 256):
        raise ValueError("Triton attention needs a power-of-two head_dim in [16, 256]")
    return _check(q, k, v)


def _dims(q, k):
    heads, dim = q.shape[2:]
    return dict(H=heads, HK=k.size(2), G=heads // k.size(2), D=dim)


# (BM, BN, num_warps, num_stages) of the window kernels: plain, and with relative logits (BIAS). The
# BIAS tiles are from scripts/ladder/sweep_window_tiles.py on GB300 (12 x 4096, 8 query heads / 1 KV
# head, extent 1024): fwd 2.11 -> 1.44 ms, dQ 2.24 -> 1.52, dKV 2.93 -> 1.81 vs the plain path's tiles.
_WINDOW_TILES = {"fwd": (128, 64, 8, 2), "dq": (128, 32, 8, 2), "dkv": (64, 64, 8, 2),
                 "fwd_bias": (64, 128, 4, 1), "dq_bias": (64, 128, 4, 1), "dkv_bias": (64, 128, 8, 2)}


def _window_tiles(name, bias, bm, bn, dtype=torch.bfloat16):
    """Explicit ``bm``/``bn`` win; else ``_WINDOW_TILES`` (the BIAS tiles are tuned for 16-bit inputs:
    FP32 inputs, twice the shared memory per tile, keep the plain path's tiles)."""
    biased = bias is not None and dtype in (torch.bfloat16, torch.float16)
    tile_bm, tile_bn, warps, stages = _WINDOW_TILES[name + ("_bias" if biased else "")]
    return bm or tile_bm, bn or tile_bn, warps, stages


def _bias_args(bias):
    """(pointer, extent, BIAS flag) for the window kernels' relative logits (B, Lq, H, extent)."""
    return (bias, bias.size(-1), True) if bias is not None else (None, 1, False)


def _window_forward(q, k, v, window, store_output=True, bm=None, bn=None, starts=None, bias=None):
    """``starts`` (B, Lq) int32: restrict each query to keys at or after its document start.
    ``bias`` (B, Lq, H, E) contiguous: additive relative logits by distance ``p - j < E``."""
    bm, bn, warps, stages = _window_tiles("fwd", bias, bm, bn, q.dtype)
    out = torch.empty_like(q) if store_output else q
    lse = torch.empty(q.shape[:3], device=q.device, dtype=torch.float32)
    dims = _dims(q, k)
    grid = (triton.cdiv(q.size(1) * dims["G"], bm), q.size(0) * dims["HK"])
    doc = dict(DOC=starts is not None)
    r, extent, flag = _bias_args(bias)
    _window_fwd[grid](q, k, v, out, lse, lse if starts is None else starts, lse if r is None else r,
                      q.size(1), k.size(1), window, extent, q.size(3) ** -0.5, **dims, BM=bm, BN=bn,
                      STORE_O=store_output, **doc, BIAS=flag, num_warps=warps, num_stages=stages)
    return out, lse


def _window_dq_into(q, k, v, do, lse, delta, dq, window, bm=None, bn=None, starts=None, bias=None, dbias=None):
    bm, bn, warps, stages = _window_tiles("dq", bias, bm, bn, q.dtype)
    dims = _dims(q, k)
    doc = dict(DOC=starts is not None)
    r, extent, flag = _bias_args(bias)
    _window_dq[(triton.cdiv(q.size(1) * dims["G"], bm), q.size(0) * dims["HK"])](
        q, k, v, do, lse, delta, dq, lse if starts is None else starts, lse if r is None else r,
        lse if dbias is None else dbias, q.size(1), k.size(1), window, extent,
        q.size(3) ** -0.5, **dims, BM=bm, BN=bn, **doc, BIAS=flag, num_warps=warps, num_stages=stages)


def _window_dkv_into(q, k, v, do, lse, delta, dk, dv, window, bm=None, bn=None, starts=None, ends=None, bias=None):
    """``ends`` (B, Lk) int32: each key's document end, bounding the queries that can see it."""
    bm, bn, warps, stages = _window_tiles("dkv", bias, bm, bn, q.dtype)
    dims = _dims(q, k)
    doc = dict(DOC=starts is not None)
    r, extent, flag = _bias_args(bias)
    _window_dkv[(triton.cdiv(k.size(1), bn), q.size(0) * dims["HK"])](
        q, k, v, do, lse, delta, dk, dv, lse if starts is None else starts, lse if ends is None else ends,
        lse if r is None else r, q.size(1), k.size(1), window, extent, q.size(3) ** -0.5, **dims, BM=bm, BN=bn,
        **doc, BIAS=flag, num_warps=warps, num_stages=stages)


def _delta(grad, out):
    """rowsum(dO * O) in FP32, the softmax backward's per-(query, head) correction."""
    delta = torch.empty(out.shape[:-1], device=out.device, dtype=torch.float32)
    _row_dot[(triton.cdiv(delta.numel(), 64),)](grad, out, delta, delta.numel(), D=out.size(-1), BR=64, num_warps=4)
    return delta


class _WindowAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, window):
        out, lse = _window_forward(q, k, v, window)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.window = window
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, out, lse = ctx.saved_tensors
        grad = grad.contiguous()
        delta = _delta(grad, out)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _window_dq_into(q, k, v, grad, lse, delta, dq, ctx.window)
        _window_dkv_into(q, k, v, grad, lse, delta, dk, dv, ctx.window)
        return dq, dk, dv, None


class _DocumentWindowAttention(torch.autograd.Function):
    """Window attention restricted to each query's document (window = Lk: varlen causal).
    Returns (output, (B, Lq, H) FP32 LSE); the LSE is not differentiable."""

    @staticmethod
    def forward(ctx, q, k, v, window, starts, ends):
        out, lse = _window_forward(q, k, v, window, starts=starts)
        ctx.save_for_backward(q, k, v, out, lse, starts, ends)
        ctx.window = window
        ctx.mark_non_differentiable(lse)
        return out, lse

    @staticmethod
    def backward(ctx, grad, grad_lse):
        q, k, v, out, lse, starts, ends = ctx.saved_tensors
        grad = grad.contiguous()
        delta = _delta(grad, out)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _window_dq_into(q, k, v, grad, lse, delta, dq, ctx.window, starts=starts)
        _window_dkv_into(q, k, v, grad, lse, delta, dk, dv, ctx.window, starts=starts, ends=ends)
        return dq, dk, dv, None, None, None


_FOLD_WINDOW = "auto"
_UNION_RATIO4 = 7  # Union mode when a block's valid pairs >= 7/4 x its distinct keys (tuned on GB300).
_RECORD_CAP = 1 << 21  # Records per backward chunk: the dK/dV record buffer is <= 1 GB (D=128, BF16).
_PLAN_CACHE = 4
_TMA_STORE = True
_BLOCK_ROWS = 128  # Union-mode MMA rows per block: (queries per block) x (query heads per KV head).
_SPARSE_TILES = dict(union_fwd=(64, 8, 3), pair_fwd=(32, 2, 3), union_bwd=(64, 8, 3), pair_bwd=(32, 2, 2))


class _SparsePlan:
    """Work plan of one selection, shared by every layer that attends with the same indices.

    Queries are grouped in blocks of ``bq`` (``bq * heads-per-KV <= 128`` MMA rows). A block
    whose queries share keys runs in union mode: its distinct keys once, masked per query, so
    each key's dK/dV is summed over the block before the reduction. Other blocks run per query.
    The backward writes one dK/dV record per (block, key) or (query, key) and sums each key's
    records in a fixed order (CSR from one stable sort): deterministic, no float atomics. The
    per-block record counts reach the host asynchronously (copied in the forward), so the
    backward sizes its record buffer and chunks without stalling the GPU queue.
    """

    def __init__(self, indices, window, keys, group, starts=None):
        batch, length, slots = indices.shape
        self.bq = max(1, min(32, _BLOCK_ROWS // group, 4096 // slots))
        self.fold_window = window > 0 and (
            (keys >= 8192 and window == 128 and slots <= 512) if _FOLD_WINDOW == "auto" else _FOLD_WINDOW
        )
        self.slots = slots + (window if self.fold_window else 0)
        self.nblk = triton.cdiv(length, self.bq)
        self.records = self.bq * self.slots
        blocks = batch * self.nblk
        device = indices.device
        self.keys = torch.full((blocks * self.records,), -1, dtype=torch.int32, device=device)
        self.bits = torch.zeros_like(self.keys)
        self.mode, self.count = (torch.empty(blocks, dtype=torch.int32, device=device) for _ in range(2))
        _sparse_plan[(blocks,)](indices.to(torch.int32).contiguous(), self.keys, self.bits, self.mode, self.count,
                                length, keys, window, self.nblk, NI=slots, BQ=self.bq,
                                NS=triton.next_power_of_2(self.records), RATIO4=_UNION_RATIO4,
                                NW=window if self.fold_window else 0,
                                S=indices if starts is None else starts, DOC=starts is not None, num_warps=4)
        self.totals = torch.empty(blocks, dtype=torch.int64, pin_memory=True)
        self.totals.copy_(self.count.cumsum(0), non_blocking=True)
        self.ready = torch.cuda.Event()
        self.ready.record()
        self.indices, self.starts, self.reverse = indices, starts, None

    def csr(self, batch, keys, kv_heads):
        """Chunks of blocks with <= _RECORD_CAP records, and the records sorted by (chunk, batch,
        key): each record's buffer position (rank) and the offsets of every key's records."""
        if self.reverse is None:
            self.ready.synchronize()  # Copied during the forward: normally already complete.
            blocks, cap = self.totals.numel(), max(1, _RECORD_CAP // kv_heads)
            starts = [0]
            while (done := int(self.totals[starts[-1] - 1]) if starts[-1] else 0) + cap < int(self.totals[-1]):
                starts.append(max(starts[-1] + 1, int(torch.searchsorted(self.totals, done + cap, right=True))))
            ends = [*starts[1:], blocks]
            sizes = [int(self.totals[e - 1]) - (int(self.totals[s - 1]) if s else 0) for s, e in zip(starts, ends)]
            device = self.keys.device
            block = torch.arange(blocks, device=device)
            chunk = torch.searchsorted(torch.tensor(starts).pin_memory().to(device, non_blocking=True), block,
                                       right=True) - 1
            total = len(starts) * batch * keys
            dtype = torch.int32 if total < 2**31 else torch.int64
            live = self.keys >= 0
            records = int(self.totals[-1])
            position = torch.where(live, live.cumsum(0) - 1, records)  # Live records packed in order.
            first = (chunk * batch + block // self.nblk) * keys
            order = torch.full((records + 1,), total, dtype=dtype, device=device).scatter_(
                0, position, (first[:, None] + self.keys.view(blocks, -1)).view(-1).to(dtype))[:records]
            order, permutation = order.sort(stable=True)
            rank = torch.empty(records + 1, dtype=torch.int32, device=device)
            rank[permutation] = torch.arange(records, device=device, dtype=torch.int32)
            rank = rank[position]  # Per record slot (dead slots read a junk entry, never used).
            offsets = torch.searchsorted(order, torch.arange(total + 1, device=device, dtype=dtype), out_int32=True)
            self.reverse = rank, offsets, list(zip(starts, ends, strict=True)), max(sizes)
        return self.reverse


_plans = collections.OrderedDict()


def clear_plans():
    """Drop cached sparse plans. Call once per forward pass (outside compiled code): a plan holds
    its selection tensor and backward buffers, so stale entries keep gigabytes alive."""
    _plans.clear()


def _sparse_plan_for(indices, window, keys, group, starts=None):
    """Cached per indices tensor: the P layers that reuse one selection build the plan once."""
    version = 0 if indices.is_inference() else indices._version
    key = (indices.data_ptr(), version, tuple(indices.shape), indices.device, window, keys, group)
    if starts is not None:
        key += (starts.data_ptr(), 0 if starts.is_inference() else starts._version)
    plan = _plans.pop(key, None)
    if plan is None:
        # Holds `indices` (and `starts`), so their addresses stay unique.
        plan = _SparsePlan(indices, window, keys, group, starts)
        while len(_plans) >= _PLAN_CACHE:
            _plans.popitem(last=False)
    _plans[key] = plan
    return plan


@functools.cache
def _has_tma_gather():
    return torch.cuda.get_device_capability()[0] >= 10


def _row_source(x):
    """K/V as gather sources: a TMA descriptor over (rows, D) on Blackwell, else the tensor."""
    if not _has_tma_gather():
        return x
    from triton.tools.tensor_descriptor import TensorDescriptor

    return TensorDescriptor.from_tensor(x.view(-1, x.size(-1)), [1, x.size(-1)])


def _tiles(name):
    bn, warps, stages = _SPARSE_TILES[name]
    return dict(BN=bn, num_warps=warps, num_stages=stages, TMA=_has_tma_gather())


def _sparse_launch(q, k, plan, indices):
    dims = _dims(q, k)
    tiles = dict(NI=plan.slots, BQ=plan.bq)
    union = dict(tiles, BM=max(16, triton.next_power_of_2(plan.bq * dims["G"])))
    pair = dict(tiles, BG=max(16, triton.next_power_of_2(dims["G"])))
    return dims, union, pair


@torch.library.custom_op("ohara_attention::sparse_fwd", mutates_args=())
def _sparse_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor,
                window: int, starts: torch.Tensor | None = None,
                ends: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    plan = _sparse_plan_for(indices, window, k.size(1), q.size(2) // k.size(2), starts)
    dims, union, pair = _sparse_launch(q, k, plan, indices)
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[:3], device=q.device, dtype=torch.float32)
    blocks = q.size(0) * plan.nblk
    shape = (q.size(1), k.size(1), 0 if plan.fold_window else window, plan.nblk, q.size(3) ** -0.5)
    k_rows, v_rows = _row_source(k), _row_source(v)
    doc = dict(S=out if starts is None else starts, DOC=starts is not None)
    _union_fwd[(blocks, dims["HK"])](q, k_rows, v_rows, plan.keys, plan.bits, plan.count, plan.mode, out, lse,
                                     *shape, **dims, **union, **_tiles("union_fwd"), **doc)
    _pair_fwd[(blocks * plan.bq, dims["HK"])](q, k_rows, v_rows, plan.keys, plan.mode, out, lse, *shape, **dims,
                                              **pair, **_tiles("pair_fwd"), **doc)
    return out, lse


@_sparse_fwd.register_fake
def _(q, k, v, indices, window, starts=None, ends=None):
    return torch.empty_like(q), q.new_empty(q.shape[:3], dtype=torch.float32)


@torch.library.custom_op("ohara_attention::sparse_bwd", mutates_args=())
def _sparse_bwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor, out: torch.Tensor,
                lse: torch.Tensor, grad: torch.Tensor, window: int, starts: torch.Tensor | None = None,
                ends: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, keys = q.size(0), k.size(1)
    plan = _sparse_plan_for(indices, window, keys, q.size(2) // k.size(2), starts)
    dims, union, pair = _sparse_launch(q, k, plan, indices)
    rank, offsets, chunks, most = plan.csr(batch, keys, dims["HK"])
    delta = _delta(grad, out)
    dq, dq_window = torch.empty_like(q), torch.empty_like(q, dtype=torch.float32)
    dk_window, dv_window = (torch.empty_like(a, dtype=torch.float32) for a in (k, v))
    if plan.fold_window:
        dq_window.zero_()
        dk_window.zero_()
        dv_window.zero_()
    else:
        _window_dq_into(q, k, v, grad, lse, delta, dq_window, window, starts=starts)
        _window_dkv_into(q, k, v, grad, lse, delta, dk_window, dv_window, window, starts=starts, ends=ends)
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    records = q.new_empty(max(1, most) * dims["HK"], 2 * q.size(3))
    k_rows, v_rows = _row_source(k), _row_source(v)
    store = dict(TMA_STORE=_TMA_STORE and _has_tma_gather())
    if store["TMA_STORE"]:
        from triton.tools.tensor_descriptor import TensorDescriptor

        records = TensorDescriptor.from_tensor(records, [1, q.size(3)])
    for chunk, (first, end) in enumerate(chunks):
        n = end - first
        args = (q, k_rows, v_rows, grad, lse, delta, plan.keys, plan.bits, plan.count, plan.mode, rank, offsets, dq_window,
                dq, records, q.size(1), keys, plan.nblk, first, chunk * batch * keys, q.size(3) ** -0.5)
        _union_bwd[(n, dims["HK"])](*args, **dims, **union, **_tiles("union_bwd"), **store)
        _pair_bwd[(n * plan.bq, dims["HK"])](*args, **dims, **pair, **_tiles("pair_bwd"), **store)
        _record_reduce[(batch * keys, dims["HK"])](records.base if store["TMA_STORE"] else records, offsets, dk_window, dv_window, dk, dv,
                                                   chunk * batch * keys, HK=dims["HK"], D=q.size(3), BE=16,
                                                   LAST=chunk == len(chunks) - 1, num_warps=4)
    return dq, dk, dv


@_sparse_bwd.register_fake
def _(q, k, v, indices, out, lse, grad, window, starts=None, ends=None):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _sparse_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:4], *output)
    ctx.window = inputs[4]


def _sparse_triton_setup(ctx, inputs, output):
    documents = (*inputs[5:7], None, None)[:2]  # (starts, ends); absent when not passed
    ctx.save_for_backward(*inputs[:4], *output, *documents)
    ctx.window = inputs[4]


def _sparse_backward(ctx, grad, grad_lse):
    q, k, v, indices, out, lse, starts, ends = ctx.saved_tensors
    return *_sparse_bwd(q, k, v, indices, out, lse, grad.contiguous(), ctx.window, starts, ends), None, None, None, None


_sparse_fwd.register_autograd(_sparse_backward, setup_context=_sparse_triton_setup)


def _cute_sparse_queries(slots, window):
    return min(32, 16384 // max(1, slots + window))


@functools.cache
def _has_sparse_cute(device):
    return _has_fa4() and torch.cuda.get_device_capability(device)[0] == 10


@torch.library.custom_op("ohara_attention::sparse_cute_fwd", mutates_args=())
def _sparse_cute_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor,
                     window: int) -> tuple[torch.Tensor, torch.Tensor]:
    from ohara.kernels._sparse_cute import forward

    return forward(q, k, v, indices, window)


@_sparse_cute_fwd.register_fake
def _(q, k, v, indices, window):
    bq = _cute_sparse_queries(indices.size(-1), window)
    return torch.empty_like(q), q.new_empty((q.size(0) * triton.cdiv(q.size(1), bq), 1, bq * q.size(2)),
                                           dtype=torch.float32)


@torch.library.custom_op("ohara_attention::sparse_cute_bwd", mutates_args=())
def _sparse_cute_bwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor,
                     out: torch.Tensor, lse: torch.Tensor, grad: torch.Tensor,
                     window: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from ohara.kernels._sparse_cute import backward

    return backward(q, k, v, indices, out, lse, grad, window)


@_sparse_cute_bwd.register_fake
def _(q, k, v, indices, out, lse, grad, window):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _sparse_cute_backward(ctx, grad, grad_lse):
    q, k, v, indices, out, lse = ctx.saved_tensors
    return *_sparse_cute_bwd(q, k, v, indices, out, lse, grad.contiguous(), ctx.window), None, None


_sparse_cute_fwd.register_autograd(_sparse_cute_backward, setup_context=_sparse_setup)


@functools.lru_cache(maxsize=16)
def _flex_window_mask(length, keys, window, device, block=128):
    from torch.nn.attention.flex_attention import create_block_mask

    shift = keys - length

    def mask_mod(b, h, q_idx, kv_idx):
        return (q_idx + shift >= kv_idx) & (q_idx + shift - kv_idx < window)

    return create_block_mask(mask_mod, None, None, length, keys, device=device, BLOCK_SIZE=block)


@functools.cache
def _flex_attention():
    return torch.compile(torch.nn.attention.flex_attention.flex_attention, dynamic=False)


def relative_bias_attention(q, k, v, rel_logits, window=0, block=128, backend="auto"):
    """Causal attention plus Inkling's relative logits.

    ``rel_logits`` (B, H, Lq, E): per-query logits by backward distance, ``score += rel_logits[b, h,
    i, i - j]`` for ``0 <= i - j < E`` (zero beyond); differentiable. ``window`` > 0 restricts to the
    last ``window`` keys (S layers), else full causal (F/G layers). (B, L, H, D) layout, GQA from the
    shapes, Lq == Lk; default 1/sqrt(D) scale. ``backend``: "auto"/"triton" (``relative_attention``,
    the fast path) or "flex" (FlexAttention with the logits captured in a score_mod: the reference
    fused path, ~15x slower at 4k).
    """
    if backend == "flex":
        return _relative_flex(q, k, v, rel_logits, window, block)
    return relative_attention(q, k, v, rel_logits.transpose(1, 2), window)


def _relative_flex(q, k, v, rel_logits, window=0, block=128):
    extent = rel_logits.size(-1)
    length = q.size(1)

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        bias = rel_logits[b, h, q_idx, distance.clamp(0, extent - 1)]
        return score + torch.where((distance >= 0) & (distance < extent), bias, 0.0)

    mask = _flex_window_mask(length, length, window if window > 0 else length, q.device, block)
    q_, k_, v_ = (a.transpose(1, 2) for a in (q, k, v))
    out = _flex_attention()(q_, k_, v_, score_mod=score_mod, block_mask=mask, enable_gqa=q.size(2) != k.size(2))
    return out.transpose(1, 2)


@torch.compiler.assume_constant_result
def _fa4_available():
    return _has_fa4()  # a constant for dynamo: no tracing into the import probe


def _far_fa4(q):
    return _FAR_BACKEND != "triton" and q.dtype in (torch.bfloat16, torch.float16) and _fa4_available()


_FAR_BACKEND = "auto"  # "triton" forces the Triton kernel for the unbiased far part (tests, no FA4)


def _far_forward(q, k, v):
    """Unbiased causal attention (Lq == Lk, top-left): output and (B, Lq, H) FP32 LSE."""
    if _far_fa4(q):
        out, lse = _fa4_fwd(q, k, v, 0)
        return out, lse.transpose(1, 2)
    return _window_forward(q, k, v, q.size(1))


def _far_backward(q, k, v, out, grad, lse, delta):
    """Gradients of ``_far_forward`` given the (merged) output, LSE (B, Lq, H) and delta."""
    if _far_fa4(q) and not torch.are_deterministic_algorithms_enabled():
        return _fa4_bwd(q, k, v, out, grad, lse.transpose(1, 2).contiguous(), 0)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    _window_dq_into(q, k, v, grad, lse, delta, dq, q.size(1))
    _window_dkv_into(q, k, v, grad, lse, delta, dk, dv, q.size(1))
    return dq, dk, dv


class _RelativeAttention(torch.autograd.Function):
    """Exact split of causal attention with relative logits that vanish beyond distance E:

    - near band (distance < E, or the S window): the Triton window kernels with the bias added in
      the score; the dQ kernel writes the bias gradient (each (query, distance) once: no atomics);
    - far part (full causal only, distance >= E, no bias): queries E.. against keys ..L-E is plain
      top-left causal attention (FA4 on SM100+, else the Triton kernel);

    merged by log-sum-exp. The backward runs each part with the merged output and LSE (as split-KV
    attention does), which gives the exact gradient."""

    @staticmethod
    def forward(ctx, q, k, v, bias, window):
        length, extent = q.size(1), bias.size(-1)
        near = window if window > 0 else min(extent, length)
        out, lse = _window_forward(q, k, v, near, bias=bias)
        far = window <= 0 and length > extent
        if far:
            parts = q[:, extent:].contiguous(), k[:, :length - extent].contiguous(), v[:, :length - extent].contiguous()
            out_far, lse_far = _far_forward(*parts)
            lse_near = lse[:, extent:]
            merged = torch.logaddexp(lse_near, lse_far)
            tail = (out[:, extent:].float() * (lse_near - merged).exp()[..., None]
                    + out_far.float() * (lse_far - merged).exp()[..., None])
            out[:, extent:] = tail.to(out.dtype)
            lse[:, extent:] = merged
        ctx.save_for_backward(q, k, v, bias, out, lse)
        ctx.near, ctx.far = near, far
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, bias, out, lse = ctx.saved_tensors
        grad = grad.contiguous()
        delta = _delta(grad, out)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        dbias = torch.zeros_like(bias)
        _window_dq_into(q, k, v, grad, lse, delta, dq, ctx.near, bias=bias, dbias=dbias)
        _window_dkv_into(q, k, v, grad, lse, delta, dk, dv, ctx.near, bias=bias)
        if ctx.far:
            length, extent = q.size(1), bias.size(-1)
            keys = length - extent
            dq_far, dk_far, dv_far = _far_backward(
                q[:, extent:].contiguous(), k[:, :keys].contiguous(), v[:, :keys].contiguous(),
                out[:, extent:].contiguous(), grad[:, extent:].contiguous(), lse[:, extent:].contiguous(),
                delta[:, extent:].contiguous())
            dq[:, extent:] += dq_far
            dk[:, :keys] += dk_far
            dv[:, :keys] += dv_far
        return dq, dk, dv, dbias, None


def relative_attention(q, k, v, bias, window=0):
    """``relative_bias_attention`` with the logits in (B, Lq, H, E) layout (the projection's natural
    layout: no transpose copy), on the Triton window kernels + FA4 (``_RelativeAttention``).
    ``window`` > 0: S layers (keys within the window); 0: full causal."""
    q, k, v = _check_triton(q, k, v)
    if q.size(1) != k.size(1):
        raise ValueError("relative attention needs Lq == Lk")
    if bias.shape[:3] != q.shape[:3]:
        raise ValueError(f"bias must be (B, Lq, H, E) = {tuple(q.shape[:3])} + (E,), got {tuple(bias.shape)}")
    return _RelativeAttention.apply(q, k, v, bias.contiguous(), window)


# FA4 (flash_attn.cute) as custom ops: opaque to torch.compile, so compiled attention
# modules keep one graph (calling flash_attn_func directly graph-breaks 5 times per call).
# ``window`` < 0 means full causal; the LSE output is (B, H, Lq) FP32 and not differentiable.
@torch.library.custom_op("ohara_attention::fa4_fwd", mutates_args=())
def _fa4_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int) -> tuple[torch.Tensor, torch.Tensor]:
    from flash_attn.cute.interface import _flash_attn_fwd

    left, right = (window - 1, 0) if window > 0 else (None, None)
    out, lse = _flash_attn_fwd(q, k, v, causal=True, window_size_left=left, window_size_right=right,
                               return_lse=True)[:2]
    return out, lse


@_fa4_fwd.register_fake
def _(q, k, v, window):
    return torch.empty_like(q), q.new_empty((q.size(0), q.size(2), q.size(1)), dtype=torch.float32)


@torch.library.custom_op("ohara_attention::fa4_bwd", mutates_args=())
def _fa4_bwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, grad: torch.Tensor,
             lse: torch.Tensor, window: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from flash_attn.cute.interface import _flash_attn_bwd

    # FA4 accumulates dQ with atomics. Under torch.use_deterministic_algorithms: sliding windows use
    # the Triton window kernels (+31% at 8 x 4k), causal uses FA4's deterministic mode (+27%).
    deterministic = torch.are_deterministic_algorithms_enabled()
    if deterministic and window > 0 and q.size(3) in (16, 32, 64, 128, 256):
        lse = lse.transpose(1, 2).contiguous()
        delta = _delta(grad, out)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _window_dq_into(q, k, v, grad, lse, delta, dq, window)
        _window_dkv_into(q, k, v, grad, lse, delta, dk, dv, window)
        return dq, dk, dv
    left, right = (window - 1, 0) if window > 0 else (None, None)
    dq, dk, dv = _flash_attn_bwd(q, k, v, out, grad, lse, None, True, 0.0, window_size_left=left,
                                 window_size_right=right, deterministic=deterministic)
    return dq, dk, dv


@_fa4_bwd.register_fake
def _(q, k, v, out, grad, lse, window):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _fa4_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:3], *output)
    ctx.window = inputs[3]


def _fa4_backward(ctx, grad, grad_lse):
    q, k, v, out, lse = ctx.saved_tensors
    return *_fa4_bwd(q, k, v, out, grad.contiguous(), lse, ctx.window), None


_fa4_fwd.register_autograd(_fa4_backward, setup_context=_fa4_setup)


def _fa4(q, k, v, window=0):
    """FA4 causal (window <= 0) or sliding-window attention: output and (B, Lq, H) LSE."""
    out, lse = _fa4_fwd(q, k, v, window)
    return out, lse.detach().transpose(1, 2)


@functools.cache
def _has_fa4():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        return False
    try:
        import flash_attn.cute  # noqa: F401
    except ImportError:
        return False
    return True


def sliding_window_attention(q, k, v, window, backend="auto", starts=None, ends=None):
    """Causal attention to the last ``window`` keys (self included); GQA from the shapes.

    ``k``/``v`` may carry extra history in front (CP halo: ``Lk = Lq + window - 1``).
    Backends: "fa4" (flash_attn.cute window_size; the default on SM100+ when installed),
    "triton", "flex"/"flex_flash" (FlexAttention Triton/FA4 backend, cached block mask; the
    mask build is O(Lq * Lk) memory) and "torch" (dense masked SDPA, the default on CPU).

    ``starts`` (B, L) (packed documents, Lk == Lq; see ``document_starts``) also hides keys
    before each query's document start; every CUDA backend then runs the Triton kernels.
    ``ends`` (``document_ends(starts)``) is derived when not given.
    """
    q, k, v = _check(q, k, v)
    if starts is not None:
        starts, ends = _documents(q, k, starts, ends)
        if not _use_triton(q, "torch" if backend == "torch" else "auto"):
            mask = window_mask(q.size(1), window, q.device, k.size(1)) & document_mask(starts, k.size(1))
            return _reference(q, k, v, mask[:, None])
        return _DocumentWindowAttention.apply(*_check_triton(q, k, v), window, starts, ends)[0]
    if backend == "auto":
        backend = "fa4" if q.is_cuda and _has_fa4() else "triton" if q.is_cuda else "torch"
    if backend == "fa4":
        return _fa4(q, k, v, window)[0]
    if backend in ("flex", "flex_flash"):
        q_, k_, v_ = (a.transpose(1, 2) for a in (q, k, v))
        flash = backend == "flex_flash"  # FA4 CuTe backend; needs (256, 128) blocks.
        mask = _flex_window_mask(q.size(1), k.size(1), window, q.device, (256, 128) if flash else 128)
        return _flex_attention()(q_, k_, v_, block_mask=mask, enable_gqa=q.size(2) != k.size(2),
                                 kernel_options={"BACKEND": "FLASH"} if flash else None).transpose(1, 2)
    if not _use_triton(q, backend):
        return _reference(q, k, v, window_mask(q.size(1), window, q.device, k.size(1)))
    return _WindowAttention.apply(*_check_triton(q, k, v), window)


def sparse_index_attention(q, k, v, indices, window, backend="auto", starts=None, ends=None):
    """Each query (key position p) attends to keys p-window+1..p plus ``indices`` (B, Lq, K).

    Index entries outside 0..p-window (-1 padding, future keys, keys already in the window)
    are ignored; valid entries must be unique per row (``select_topk``'s are). One index set
    is shared by all heads. The work plan (``_SparsePlan``) is cached per ``indices`` tensor,
    so layers sharing a selection build it once. Deterministic backward; memory O(Lq * K)
    plus a dK/dV record buffer of at most ~1 GB for Triton. ``backend="cute"`` is
    an opt-in FA4 CuTe backend for BF16 14x128 MQA on SM100/103. It uses additional
    gathered K/V and gradient partial buffers; see docs/pretrain/kernels_attention.md.
    ``auto`` keeps Triton on CUDA and the dense reference on CPU.

    ``starts`` (B, L) (packed documents, Lk == Lq): keys before each query's document start
    are ignored, in the forced window and the indices alike (Triton or the reference).
    """
    q, k, v = _check(q, k, v)
    if indices.shape[:2] != q.shape[:2] or indices.size(-1) < 1:
        raise ValueError("indices must be (B, Lq, K) with K >= 1")
    if starts is not None:
        starts, ends = _documents(q, k, starts, ends)
        if not _use_triton(q, "torch" if backend == "torch" else "auto"):
            mask = indices_mask(indices, window, k.size(1)) & document_mask(starts, k.size(1))
            return _reference(q, k, v, mask[:, None])
        return _sparse_fwd(*_check_triton(q, k, v), indices, window, starts, ends)[0]
    if backend == "cute":
        if (not q.is_cuda or not _has_sparse_cute(q.device) or q.shape[2:] != (14, 128) or k.size(2) != 1
                or q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype
                or window < 1 or indices.size(-1) + window > 4096):
            raise ValueError("CuTe sparse attention needs SM100/103, FA4, BF16 14x128 MQA, "
                             "window >= 1 and topk + window <= 4096")
        return _sparse_cute_fwd(q, k, v, indices, window)[0]
    if not _use_triton(q, backend):
        return _reference(q, k, v, indices_mask(indices, window, k.size(1))[:, None])
    return _sparse_fwd(*_check_triton(q, k, v), indices, window)[0]


def causal_attention(q, k, v, return_lse=False, backend="auto", starts=None, ends=None):
    """Full causal attention with shared KV heads, no KV copies; bottom-right when Lk > Lq.

    "auto" runs SDPA preferring cuDNN (traceable by torch.compile), or FA4 when
    ``return_lse`` is set, Lk > Lq or deterministic algorithms are enabled, on SM100+;
    "torch" is the dense reference (default on CPU). With ``return_lse`` also returns the
    (B, Lq, H) FP32 log-sum-exp, which ``select_topk(lse=)`` reuses instead of recomputing it.

    ``starts`` (B, L) (packed documents, Lk == Lq): attention within each query's document
    (varlen causal). On CUDA it runs the Triton window kernels with window = L, which skip key
    blocks outside the documents and return the LSE; "torch" is the dense reference.
    """
    q, k, v = _check(q, k, v)
    if starts is not None:
        starts, ends = _documents(q, k, starts, ends)
        if not _use_triton(q, "torch" if backend == "torch" else "auto"):
            out = _reference(q, k, v, (window_mask(q.size(1), k.size(1), q.device, k.size(1))
                                       & document_mask(starts, k.size(1)))[:, None])
            return (out, causal_lse(q.detach(), k.detach(), starts)) if return_lse else out
        out, lse = _DocumentWindowAttention.apply(*_check_triton(q, k, v), k.size(1), starts, ends)
        return (out, lse) if return_lse else out
    if backend == "auto":
        fa4 = return_lse or k.size(1) != q.size(1) or torch.are_deterministic_algorithms_enabled()
        fa4 = fa4 and q.is_cuda and _has_fa4()
        backend = "fa4" if fa4 else "sdpa" if q.is_cuda else "torch"
    if backend == "fa4":
        out, lse = _fa4(q, k, v)
        return (out, lse) if return_lse else out
    if backend == "torch":
        out = _reference(q, k, v, window_mask(q.size(1), k.size(1), q.device, k.size(1)))
    else:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from torch.nn.attention.bias import causal_lower_right

        order = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                 SDPBackend.MATH]
        square = q.size(1) == k.size(1)
        with sdpa_kernel(order, set_priority=True):
            out = F.scaled_dot_product_attention(
                *(a.transpose(1, 2) for a in (q, k, v)), is_causal=square,
                attn_mask=None if square else causal_lower_right(q.size(1), k.size(1)),
                enable_gqa=q.size(2) != k.size(2)).transpose(1, 2)
    return (out, causal_lse(q.detach(), k.detach())) if return_lse else out


def causal_lse(q, k, starts=None):
    """Per-(query, head) log-sum-exp of the scaled causal scores, (B, Lq, H) FP32; ``starts``
    (B, L) restricts each query to its document."""
    starts = _documents(q, k, starts, None)[0] if starts is not None else None
    if not q.is_cuda:
        scores = torch.einsum("bthd,bshd->bhts", q.float(), k.float().repeat_interleave(
            q.size(2) // k.size(2), 2)) * q.size(3) ** -0.5
        causal = window_mask(q.size(1), k.size(1), q.device, k.size(1))
        if starts is not None:
            causal = (causal & document_mask(starts, k.size(1)))[:, None]
        return scores.masked_fill(~causal, -torch.inf).logsumexp(-1).transpose(1, 2)
    q, k, _ = _check_triton(q, k, k)
    return _window_forward(q, k, k, k.size(1), store_output=False, starts=starts)[1]


@torch.no_grad()
def select_topk(q, k, window, topk, chunk=None, lse=None, head_mean=None, starts=None):
    """Indices (B, Lq, topk) int32, -1 padded, of the ``topk`` keys j <= p - window with the
    largest head-mean causal softmax probability; ``select_tokens`` minus its forced window.

    ``lse`` (B, Lq, H) may be passed from the layer's own attention (``causal_attention(...,
    return_lse=True)`` over the same keys); otherwise it is computed. Probabilities are
    materialized for ``chunk`` queries at a time (default: ~512 MB), so memory is
    O(chunk * Lk). On CUDA a fused radix select picks the top-k (indices ascending, exact
    ties keep the lowest keys). Exact ties may resolve differently from ``select_tokens``,
    whose logits are rounded to the input dtype. Under tensor parallelism (heads sharded) pass
    ``head_mean``, e.g. ``lambda p: funcol.all_reduce(p, "avg", group)``: it maps each chunk's
    (B, chunk, keys) local-head mean to the mean over all heads (non-candidates are -1 on
    every rank, so averaging keeps them -1).

    ``starts`` (B, L) (packed documents, Lk == Lq): candidates are only the keys
    starts[p] <= j <= p - window, and ``lse`` must be the document-restricted one.
    """
    q, k, _ = _check(q, k, k)
    batch, length, heads, dim = q.shape
    shift = k.size(1) - length
    if starts is not None:
        starts = _documents(q, k, starts, None)[0]
    result = torch.full((batch, length, topk), -1, dtype=torch.int32, device=q.device)
    first = max(0, window - shift)  # First query with a candidate key.
    if topk == 0 or first >= length:
        return result
    lse = (causal_lse(q, k, starts) if lse is None else lse).float().contiguous()
    if chunk is None:
        chunk = max(128, (1 << 27) // (batch * k.size(1)) // 128 * 128)
    if q.is_cuda:
        _check_triton(q, k, k)
    for start in range(first, length, chunk):
        stop = min(start + chunk, length)
        keys = stop + shift - window  # Candidates of the chunk's last query: 0..keys-1.
        if q.is_cuda:
            bm, bn = 64, 64
            vendor = head_mean is None and keys >= 65536 and topk <= 4096 and _has_deep_select()
            cols = triton.cdiv(keys, 256) * 256 if vendor else keys
            probs = torch.empty(batch, triton.cdiv(stop - start, bm) * bm, cols, device=q.device)
            grid = (triton.cdiv(keys, bn), triton.cdiv(stop - start, bm), batch)
            # Documents: DeepSelect scans keys from 0, so the skipped tiles before a start need -1s.
            fill = head_mean is not None or (vendor and starts is not None)
            doc = dict(DOC=starts is not None)
            _selection_probs[grid](q, k, lse, probs, lse if starts is None else starts, length, k.size(1), window,
                                   start, cols, dim ** -0.5, **_dims(q, k), BM=bm, BN=bn, FILL=fill, **doc,
                                   num_warps=4, num_stages=2)
            if vendor:
                result[:, start:stop] = _deep_select(probs, length, k.size(1), window, start,
                                                    stop - start, topk, starts)[:, :stop - start]
                continue
            if head_mean is None:  # Fused top-k straight into the result (ascending indices).
                _select_rows[(stop - start, batch)](probs, result, length, k.size(1), window, start, keys,
                                                    probs.size(1), KSEL=topk, KP=triton.next_power_of_2(topk),
                                                    BLOCK=1024, CHOSEN=result, THRESHOLD=False,
                                                    S=result if starts is None else starts, SQ0=0, STQ=length, **doc,
                                                    num_warps=4)
                continue
            probs = probs[:, :stop - start]
        else:
            group = heads // k.size(2)
            scores = torch.einsum("bthd,bshd->bths", q[:, start:stop].float(),
                                  k[:, :keys].float().repeat_interleave(group, 2)) * dim ** -0.5
            probs = (scores - lse[:, start:stop, :, None]).exp().mean(2)
            distance = torch.arange(start + shift, stop + shift, device=q.device)[:, None] - torch.arange(
                keys, device=q.device)
            hidden = distance < window
            if starts is not None:
                hidden = hidden | (torch.arange(keys, device=q.device) < starts[:, start:stop, None])
            probs = probs.masked_fill(hidden, -1.0)
        if head_mean is not None:
            probs = head_mean(probs)
        values, indices = probs.topk(min(topk, keys), dim=-1, sorted=False)
        result[:, start:stop, :indices.size(-1)] = torch.where(values >= 0, indices, -1).to(torch.int32)
    return result
