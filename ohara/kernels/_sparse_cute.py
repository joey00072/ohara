"""Blackwell union attention: FA4 CuTe MMA with a per-key query membership mask.

Imported lazily: CPU and Triton-only installations do not need CuTe or flash-attn.
"""

import collections
import functools

import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from flash_attn.cute import utils
from flash_attn.cute.interface import _flash_attn_fwd


_plans = collections.OrderedDict()


@functools.cache
def _membership_mask(heads):
    @cute.jit
    def mask(batch, head, query, key, seqlen, aux):
        b = utils.ssa_to_scalar(batch)
        q = utils.ssa_to_scalar(query)
        k = utils.ssa_to_scalar(key)
        keep = ((aux[0][b, k] >> (q // heads)) & 1) != 0
        return utils.scalar_to_ssa(keep, cutlass.Boolean)

    return mask


@triton.jit
def _gather_kv(K, V, KEYS, COUNT, CU, KP, VP, NBLK: tl.constexpr, TK: tl.constexpr,
               CAP: tl.constexpr, D: tl.constexpr, BN: tl.constexpr):
    g, tile = tl.program_id(0), tl.program_id(1)
    n = tile * BN + tl.arange(0, BN)
    d = tl.arange(0, D)
    count = tl.load(COUNT + g)
    if tile * BN < count:
        idx = tl.load(KEYS + g * CAP + n, n < count, 0)
        src = (g // NBLK * TK + idx).to(tl.int64)[:, None] * D + d[None, :]
        dst = (tl.load(CU + g) + n).to(tl.int64)[:, None] * D + d[None, :]
        tl.store(KP + dst, tl.load(K + src, (n < count)[:, None], 0), (n < count)[:, None])
        tl.store(VP + dst, tl.load(V + src, (n < count)[:, None], 0), (n < count)[:, None])


@triton.jit
def _reduce_kv(PK, PV, ORDER, OFFSETS, DK, DV, D: tl.constexpr, BE: tl.constexpr):
    key = tl.program_id(0)
    first, last = tl.load(OFFSETS + key), tl.load(OFFSETS + key + 1)
    d = tl.arange(0, D)
    ak, av = tl.full((D,), 0, tl.float32), tl.full((D,), 0, tl.float32)
    for start in range(first, last, BE):
        r = start + tl.arange(0, BE)
        row = tl.load(ORDER + r, r < last, 0).to(tl.int64)
        pos = row[:, None] * D + d[None, :]
        ak += tl.sum(tl.load(PK + pos, (r < last)[:, None], 0).to(tl.float32), 0)
        av += tl.sum(tl.load(PV + pos, (r < last)[:, None], 0).to(tl.float32), 0)
    tl.store(DK + key.to(tl.int64) * D + d, ak)
    tl.store(DV + key.to(tl.int64) * D + d, av)


class _Plan:
    """Folded-window unions, page tables and a stable inverted index, reused by P layers."""

    def __init__(self, indices, window, keys, heads):
        from ohara.kernels.attention import _cute_sparse_queries, _sparse_plan

        batch, length, slots = indices.shape
        self.bq = _cute_sparse_queries(slots, window)
        self.nblk = triton.cdiv(length, self.bq)
        blocks = batch * self.nblk
        self.capacity = max(1, self.bq * (slots + window))
        self.keys = torch.full((blocks, self.capacity), -1, device=indices.device, dtype=torch.int32)
        self.bits = torch.zeros_like(self.keys)
        mode = torch.empty(blocks, device=indices.device, dtype=torch.int32)
        self.count = torch.empty_like(mode)
        _sparse_plan[(blocks,)](indices.int().contiguous(), self.keys, self.bits, mode, self.count,
                                length, keys, window, self.nblk, NI=slots, BQ=self.bq,
                                NS=triton.next_power_of_2(self.capacity), RATIO4=0, NW=window,
                                S=self.keys, DOC=False)
        self.bits = torch.nn.functional.pad(self.bits, (0, triton.cdiv(self.capacity, 256) * 256 - self.capacity))
        block_batch = torch.arange(blocks, device=indices.device, dtype=torch.int32) // self.nblk
        self.pages = (self.keys + block_batch[:, None] * keys).clamp_min_(0)
        self.cu = torch.cat((torch.zeros(1, device=indices.device, dtype=torch.int32),
                             self.count.cumsum(0).int()))
        self.tile_cu = torch.cat((self.cu.new_zeros(1), triton.cdiv(self.count, 128).cumsum(0).int()))
        self.host = torch.empty(2, dtype=torch.int32, pin_memory=True)
        self.host.copy_(torch.stack((self.cu[-1], self.count.max())), non_blocking=True)
        self.ready = torch.cuda.Event()
        self.ready.record()
        self.indices, self.reverse, self.sizes = indices, None, None
        self.mask = _membership_mask(heads)

    def pack_q(self, q):
        batch, length, heads, dim = q.shape
        padded = q if length == self.nblk * self.bq else torch.nn.functional.pad(
            q, (0, 0, 0, 0, 0, self.nblk * self.bq - length))
        return padded.view(
            batch * self.nblk, self.bq * heads, 1, dim)

    def unpack_q(self, q, shape):
        batch, length, heads, dim = shape
        return q.view(batch, self.nblk * self.bq, heads, dim)[:, :length].contiguous()

    def packed_kv(self, k, v):
        if self.sizes is None:
            self.ready.synchronize()
            self.sizes = tuple(self.host.tolist())
        total, maximum = self.sizes
        kp = k.new_empty((max(1, total), 1, k.size(-1)))
        vp = torch.empty_like(kp)
        _gather_kv[(self.count.numel(), triton.cdiv(self.capacity, 64))](
            k, v, self.keys, self.count, self.cu, kp, vp, self.nblk, k.size(1),
            self.capacity, k.size(-1), 64)
        return kp, vp, maximum

    def csr(self, batch, keys):
        if self.reverse is None:
            self.ready.synchronize()
            total = int(self.host[0])
            live = self.keys >= 0
            # Compact the union prefixes before sorting. Dead slots all write the same
            # discarded sentinel. Stable ties preserve query-block order for each key.
            slot = torch.arange(self.capacity, device=self.keys.device, dtype=torch.int32)
            position = torch.where(live, self.cu[:-1, None] + slot, total).flatten().long()
            order = torch.full((total + 1,), batch * keys, device=self.keys.device, dtype=torch.int32)
            order.scatter_(0, position, torch.where(live, self.pages, batch * keys).flatten())
            order, record = order[:total].sort(stable=True)
            offsets = torch.searchsorted(order, torch.arange(batch * keys + 1, device=order.device),
                                          out_int32=True)
            self.reverse = record.int(), offsets
        return self.reverse


def plan_for(indices, window, keys, heads):
    version = 0 if indices.is_inference() else indices._version
    cache_key = (indices.data_ptr(), version, tuple(indices.shape), indices.device, window, keys, heads)
    plan = _plans.pop(cache_key, None)
    if plan is None:
        plan = _Plan(indices, window, keys, heads)
        while len(_plans) >= 4:
            _plans.popitem(last=False)
    _plans[cache_key] = plan
    return plan


def forward(q, k, v, indices, window):
    plan = plan_for(indices, window, k.size(1), q.size(2))
    out, lse, *_ = _flash_attn_fwd(
        plan.pack_q(q), k.view(-1, 1, 1, k.size(-1)), v.view(-1, 1, 1, v.size(-1)),
        page_table=plan.pages, seqused_k=plan.count, mask_mod=plan.mask,
        aux_tensors=[plan.bits], return_lse=True)
    return plan.unpack_q(out, q.shape), lse


def backward(q, k, v, indices, out, lse, grad, window):
    plan = plan_for(indices, window, k.size(1), q.size(2))
    kp, vp, maximum = plan.packed_kv(k, v)
    dq, pk, pv = partial_backward(plan, plan.pack_q(q), kp, vp, plan.pack_q(out), plan.pack_q(grad),
                                  lse, maximum, two_cta=False)
    order, offsets = plan.csr(q.size(0), k.size(1))
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    _reduce_kv[(q.size(0) * k.size(1),)](pk, pv, order, offsets, dk, dv, k.size(-1), 16)
    return plan.unpack_q(dq, q.shape), dk, dv


@triton.jit
def _stats(O, DO, LSE, LS, DELTA, M: tl.constexpr, MR: tl.constexpr, D: tl.constexpr):
    g = tl.program_id(0)
    m = tl.program_id(1) * 16 + tl.arange(0, 16)
    d = tl.arange(0, D)
    off = (g * M + m).to(tl.int64)[:, None] * D + d[None, :]
    o = tl.load(O + off, (m < M)[:, None], 0).to(tl.float32)
    do = tl.load(DO + off, (m < M)[:, None], 0).to(tl.float32)
    lse = tl.load(LSE + g * M + m, m < M, float('inf'))
    lse = tl.where(lse == -float('inf'), 0., lse)
    tl.store(DELTA + g * MR + m, tl.sum(o * do, 1), m < MR)
    tl.store(LS + g * MR + m, lse * 1.4426950408889634, m < MR)


@triton.jit
def _reduce_q(P, COUNT, DQ, M: tl.constexpr, MR: tl.constexpr, NT: tl.constexpr,
              D: tl.constexpr, TWO: tl.constexpr, TILE: tl.constexpr):
    g = tl.program_id(0)
    m = (tl.program_id(1) * 16 + tl.arange(0, 16))[:, None]
    d = tl.arange(0, D)[None, :]
    if TWO:
        loc = m // 128 * 128 * D + m % 128 // 64 * (64 * D) + m % 64 * 4 + d % 4 + (d // 4 % 16) * 512 + d // 64 * 256
    else:
        loc = m // 128 * 128 * D + m % 128 * 4 + d % 4 + d // 4 * 512
    acc = tl.full((16, D), 0, tl.float32)
    count = tl.cdiv(tl.load(COUNT + g), TILE)
    for tile in range(count):
        off = (g.to(tl.int64) * NT + tile) * (MR * D) + loc
        acc += tl.load(P + off, m < M, 0)
    tl.store(DQ + (g.to(tl.int64) * M + m) * D + d, acc * (D ** -0.5), m < M)


_bwd_cache = {}


def partial_backward(plan, qp, kp, vp, out, grad, lse, maximum, two_cta=True, fixed=False):
    from flash_attn.cute.cute_dsl_utils import to_cute_tensor, to_cute_aux_tensor
    from flash_attn.cute.utils import AuxData
    from ohara.kernels._sparse_cute_bwd import _UnionBackward

    blocks, rows = qp.shape[:2]
    rounded = triton.cdiv(rows, 128) * 128
    tile = 256 if two_cta else 128
    nt = triton.cdiv(maximum, tile)
    # Keep the FA4 launch ABI FP32, and pack two BF16 dQ partials in each slot.
    partials = torch.empty((blocks, 1, nt * rounded * 128 // 2), device=qp.device, dtype=torch.float32)
    ls = torch.empty((blocks, 1, rounded), device=qp.device, dtype=torch.float32)
    delta = torch.empty_like(ls)
    _stats[(blocks, triton.cdiv(rounded, 16))](out, grad, lse, ls, delta, rows, rounded, 128, num_warps=4)
    dk, dv = torch.empty_like(kp), torch.empty_like(vp)
    cumsum = plan.tile_cu if not two_cta else torch.cat((
        plan.cu.new_zeros(1), triton.cdiv(plan.count, tile).cumsum(0).int()))
    nctas = 2 * (kp.numel() // 128 // 128 + 2 * blocks + 1) + 8
    workspace = torch.empty((nctas, 3, 16), device=qp.device, dtype=torch.int64)
    args = [qp, kp, vp, grad, ls, delta, partials, dk, dv, 128 ** -0.5,
            None, None if fixed else plan.cu, None, None, None, None, None, None, None,
            AuxData([plan.bits]), None, None if fixed else cumsum, None if fixed else workspace]
    cache_key = (rows, two_cta, fixed, qp.device)
    if cache_key not in _bwd_cache:
        compiled_args = [to_cute_tensor(t) if isinstance(t, torch.Tensor) else t for t in args]
        for n in (11, 21):
            compiled_args[n] = to_cute_tensor(args[n], assumed_align=4)
        compiled_args[19] = AuxData([to_cute_aux_tensor(plan.bits)])
        compiled_args[22] = to_cute_tensor(args[22], assumed_align=128, leading_dim=2)
        _bwd_cache[cache_key] = cute.compile(
            _UnionBackward(rows, plan.mask, two_cta), *compiled_args,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True), options='--enable-tvm-ffi')
    _bwd_cache[cache_key](*args)
    dq = torch.empty_like(qp)
    _reduce_q[(blocks, triton.cdiv(rows, 16))](partials.view(torch.bfloat16), plan.count, dq, rows, rounded, nt, 128, two_cta, tile, num_warps=4)
    return dq, dk, dv
