"""Paged decode kernel for the G layers (graph-safe: device metadata only, fixed shapes).

``global_decode`` = ``decode._dense`` + ``decode._top`` of ``Decoder.decode`` over vLLM's paged cache:
one query token per request, MQA (one KV head), causal over the request's ``seq_len`` keys. It returns
the attention output and, for selecting layers, the head-mean softmax probability of every key
``j <= p - window`` (p = seq_len - 1; others -1) for the top-k.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _global_decode(Q, KC, VC, BT, SEQ, OUT, PROBS,
                   s_qb, s_qh, s_kb, s_ks, s_vb, s_vs, s_btb, s_ob, s_oh, s_pb,
                   scale, window,
                   H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, BN: tl.constexpr,
                   SELECT: tl.constexpr):
    b = tl.program_id(0)
    length = tl.load(SEQ + b)
    heads = tl.arange(0, HP)
    dims = tl.arange(0, D)
    hmask = heads < H
    q = tl.load(Q + b * s_qb + heads[:, None] * s_qh + dims[None, :], mask=hmask[:, None], other=0.0)
    m = tl.full((HP,), float("-inf"), tl.float32)
    total = tl.zeros((HP,), tl.float32)
    acc = tl.zeros((HP, D), tl.float32)
    for start in range(0, length, BN):
        keys = start + tl.arange(0, BN)
        kmask = keys < length
        block = tl.load(BT + b * s_btb + keys // BLOCK, mask=kmask, other=0)
        inner = keys % BLOCK
        k = tl.load(KC + block[:, None] * s_kb + inner[:, None] * s_ks + dims[None, :], mask=kmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(kmask[None, :], s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m - m_new)
        total = total * alpha + tl.sum(p, 1)
        v = tl.load(VC + block[:, None] * s_vb + inner[:, None] * s_vs + dims[None, :], mask=kmask[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new
    ok = length > 0
    out = tl.where(ok, acc / tl.where(ok, total, 1.0)[:, None], 0.0)
    tl.store(OUT + b * s_ob + heads[:, None] * s_oh + dims[None, :], out.to(OUT.dtype.element_ty), mask=hmask[:, None])
    if SELECT:
        lse = m + tl.log(tl.where(ok, total, 1.0))
        limit = length - 1 - window  # candidates j <= p - window
        for start in range(0, length, BN):
            keys = start + tl.arange(0, BN)
            kmask = keys < length
            block = tl.load(BT + b * s_btb + keys // BLOCK, mask=kmask, other=0)
            inner = keys % BLOCK
            k = tl.load(KC + block[:, None] * s_kb + inner[:, None] * s_ks + dims[None, :], mask=kmask[:, None],
                        other=0.0)
            s = tl.dot(q, tl.trans(k)) * scale
            prob = tl.where(hmask[:, None], tl.exp(s - lse[:, None]), 0.0)
            mean = tl.sum(prob, 0) / H
            mean = tl.where(keys <= limit, mean, -1.0)
            tl.store(PROBS + b * s_pb + keys, mean, mask=kmask)


def global_decode(q, key_cache, value_cache, block_table, seq_lens, window, topk, max_len, select):
    """q (B, H, D) BF16; key/value_cache (blocks, block_size, 1, D) views; block_table (B, ·) int32;
    seq_lens (B,) (0 = padding row). Returns (out (B, H, D), selection (B, min(topk, max_len)) int32 or
    None), selection -1 where there is no candidate (``decode._top`` semantics)."""
    batch, heads, dim = q.shape
    out = torch.empty_like(q)
    probs = torch.full((batch, max_len), -1.0, device=q.device, dtype=torch.float32) if select else out
    _global_decode[(batch,)](
        q, key_cache, value_cache, block_table, seq_lens, out, probs,
        q.stride(0), q.stride(1), key_cache.stride(0), key_cache.stride(1), value_cache.stride(0),
        value_cache.stride(1), block_table.stride(0), out.stride(0), out.stride(1), probs.stride(0) if select else 0,
        dim ** -0.5, window,
        H=heads, HP=max(16, triton.next_power_of_2(heads)), D=dim, BLOCK=key_cache.size(1), BN=64, SELECT=select,
        num_warps=4, num_stages=2)
    if not select:
        return out, None
    values, indices = probs.topk(min(topk, max_len), dim=-1, sorted=False)
    return out, torch.where(values >= 0, indices, -1).to(torch.int32)
