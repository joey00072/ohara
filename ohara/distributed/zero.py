"""Step-sharded data parallelism: FSDP-style sharded masters, plain unsharded weights for a step.

The fast path for ``fsdp_full`` (``parallel.fsdp_impl="step"``). FP32 master weights (and so
gradients, optimizer state and checkpoints) are ``Shard(0)`` DTensors over the data ranks,
laid out as FSDP2 lays them out. During a step the modules hold plain unsharded parameters
instead. Nothing hooks the modules inside a layer, so each compiled block is one graph.
FSDP2's nested attention / routed-expert units split every layer into ~8 graphs and left
the forward CPU-bound.

    shard = StepSharded(model, mesh)        # after build, before the optimizer
    shard.gather()                          # step start: all-gathers, prefetched from block pre-hooks
    loss.backward()                         # each bucket reduce-scatters when its gradients are in
    shard.release()                         # drain; masters back in place with .grad set

Buckets are (unit, compute dtype): the root unit (embedding, n-gram projections, readouts, LM
head) and every ``model.blocks()`` entry. Attention and routed experts compute in
``param_dtype``, the rest of a block in FP32 (the quantile router needs FP32 logits).
Gradients reduce-scatter every micro-batch in ``reduce_dtype`` and accumulate into sharded FP32
gradients. Unsharded gradients only live until their bucket is reduced. That removes FSDP2's
unsharded FP32 accumulation buffer (73 GB at d28) and its mixed-dtype accumulate kernels.
Gradients are means over the shard group. Row-sharded n-gram tables are left alone.

Limits: one shard dimension (dp_shard x cp); ep = tp = dp_replicate = 1.
"""

from __future__ import annotations

import math
from collections import deque

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor, Shard

from ohara.models.hybrid import model as hybrid

from .expert_parallel import RoutedExperts
from .fsdp import DTYPES
from .utils import RowShardedEmbedding


class _Bucket:
    """Parameters sharing one all-gather and reduce-scatter; padded rank chunks (FSDP2 layout)."""

    def __init__(self, index, entries, dtype, world, rank, device):
        self.index, self.dtype, self.world = index, dtype, world
        self.entries = [(module, name) for module, name, _ in entries]
        self.shapes = [full.shape for _, _, full in entries]
        if any(len(shape) == 0 for shape in self.shapes):
            raise ValueError("0-d parameters are not supported")
        self.rows = [math.ceil(shape[0] / world) for shape in self.shapes]
        self.chunks = [rows * math.prod(shape[1:]) for rows, shape in zip(self.rows, self.shapes)]
        self.size = sum(self.chunks)
        self.offsets = [sum(self.chunks[:i]) for i in range(len(entries))]
        self.local_rows = [max(0, min(rows, shape[0] - rank * rows)) for rows, shape in zip(self.rows, self.shapes)]
        self.grad = torch.zeros(self.size, dtype=torch.float32, device=device)
        self.ready, self.reduced = 0, False
        self.masters, self.params, self.padded = [], [], []

    def local_views(self, flat):
        """This rank's unpadded chunk of every parameter in a flat (size,) shard buffer."""
        return [flat[offset:offset + rows * math.prod(shape[1:])].view(rows, *shape[1:])
                for shape, offset, rows in zip(self.shapes, self.offsets, self.local_rows)]


class StepSharded:
    def __init__(self, model, mesh, *, param_dtype="bf16", reduce_dtype="fp32", prefetch=2, inflight_gb=8.0):
        dims = mesh.dims
        if dims.ep > 1 or dims.tp > 1 or dims.dp_replicate > 1:
            raise ValueError("fsdp_impl='step' needs one shard dimension (ep = tp = dp_replicate = 1)")
        self.reduce_dtype, low = DTYPES[reduce_dtype], DTYPES[param_dtype]
        # Bytes of reduce-scatter inputs in flight before the compute stream waits for the
        # oldest (an input is the gradient itself when dtype and layout allow).
        self.depth, self.inflight_bytes, self.pending_bytes = prefetch, inflight_gb * 2**30, 0
        shard_mesh, expert_mesh = mesh.fsdp_mesh(), mesh.fsdp_mesh(experts=True)
        self.group = shard_mesh.get_group()
        world, rank = shard_mesh.size(), shard_mesh.get_local_rank()
        skip = {id(m.weight) for m in model.modules() if isinstance(m, RowShardedEmbedding)}
        experts = {id(p) for m in model.modules() if isinstance(m, RoutedExperts) for p in m.parameters()}
        blocks = list(model.blocks())
        in_blocks = {id(m) for block in blocks for m in block.modules()}
        units = [[m for m in model.modules() if id(m) not in in_blocks]] + [list(b.modules()) for b in blocks]
        self.units = units
        self.gather_hooks, self.release_hooks = [], []
        self.buckets, self.unit_buckets = [], []
        for unit in units:
            low_ids = {id(p) for m in unit if isinstance(m, (hybrid.Attention, RoutedExperts)) for p in m.parameters()}
            groups = {}
            for module in unit:
                for name, param in module.named_parameters(recurse=False):
                    if id(param) not in skip:
                        dtype = low if id(param) in low_ids else torch.float32
                        # Expert stacks are buckets of their own: gathered straight into the
                        # unsharded tensor and reduce-scattered from the gradient itself.
                        key = (dtype, id(param)) if id(param) in experts else (dtype,)
                        groups.setdefault(key, []).append((module, name, param.detach()))
            self.unit_buckets.append([])
            for (dtype, *_), entries in groups.items():
                self.unit_buckets[-1].append(len(self.buckets))
                bucket = _Bucket(len(self.buckets), entries, dtype, world, rank, mesh.device)
                self.buckets.append(bucket)
                self._shard(bucket, [full for _, _, full in entries], rank, shard_mesh, expert_mesh, experts)
        self.block_unit = {id(b): i + 1 for i, b in enumerate(blocks)}
        for block in blocks:
            block.register_forward_pre_hook(self._pre_forward)
        self.gathers, self.pending, self.active = {}, deque(), False

    @torch.no_grad()
    def _shard(self, bucket, fulls, rank, shard_mesh, expert_mesh, experts):
        """Register FP32 master shards; keep padded unsharded copies (with hooks) for the steps."""
        world, device = bucket.world, bucket.grad.device
        for (module, name), full, rows, local_rows in zip(bucket.entries, fulls, bucket.rows, bucket.local_rows):
            local = full[rank * rows:rank * rows + local_rows].to(torch.float32, copy=True)
            device_mesh = expert_mesh if id(module._parameters[name]) in experts else shard_mesh
            master = nn.Parameter(DTensor.from_local(local, device_mesh, [Shard(0)], run_check=False,
                                                     shape=full.shape, stride=full.stride()))
            padded = torch.empty((world * rows, *full.shape[1:]), dtype=bucket.dtype, device=device)
            padded[:full.size(0)].copy_(full)
            param = nn.Parameter(padded[:full.size(0)])
            if self.reduce_dtype == torch.float32 and hasattr(param, "grad_dtype"):
                # FP32 gradients (e.g. the expert GEMMs' FP32 dW) stay FP32 instead of being
                # rounded to the weight's BF16 and cast back for the reduce-scatter.
                param.grad_dtype = torch.float32
            param.register_post_accumulate_grad_hook(self._hook(bucket))
            module._parameters[name] = master
            bucket.masters.append(master)
            bucket.params.append(param)
            bucket.padded.append(padded)

    # -- all-gather -----------------------------------------------------------------------------

    @torch.no_grad()
    def gather(self):
        """Put the unsharded parameters in place and start the all-gathers (the root's completes here)."""
        if self.active:
            return
        self.active = True
        for bucket in self.buckets:
            bucket.reduced = False
            for (module, name), param in zip(bucket.entries, bucket.params):
                module._parameters[name] = param
        self._issue(range(len(self.unit_buckets) if self.depth < 0 else 1 + self.depth))
        for unit in list(self.gathers) if self.depth < 0 else [0]:
            self._wait(unit)

    @torch.no_grad()
    def prefetch(self):
        """Issue the first all-gathers of the next step now; ``gather`` swaps the weights in later."""
        if not self.active:
            self._issue(range(len(self.unit_buckets) if self.depth < 0 else 1 + self.depth))

    def discard(self):
        for unit in list(self.gathers):
            for _, work, _ in self.gathers.pop(unit):
                work.wait()
        self.gathers.clear()

    @torch.no_grad()
    def _issue(self, units):
        for unit in units:
            if unit in self.gathers or unit >= len(self.unit_buckets):
                continue
            works = []
            for index in self.unit_buckets[unit]:
                bucket = self.buckets[index]
                send = torch.empty(bucket.size, dtype=bucket.dtype, device=bucket.grad.device)
                # Padding is never read from the unsharded copies, so it may hold anything.
                torch._foreach_copy_(bucket.local_views(send), [m.to_local() for m in bucket.masters])
                # A one-parameter bucket gathers into the unsharded tensor itself.
                out = bucket.padded[0].view(-1) if len(bucket.padded) == 1 else \
                    torch.empty(bucket.world * bucket.size, dtype=bucket.dtype, device=send.device)
                works.append((bucket, dist.all_gather_into_tensor(out, send, group=self.group, async_op=True), out))
            self.gathers[unit] = works

    def add_hooks(self, on_gather=None, on_release=None):
        """``on_gather(modules)`` runs once per step for each unit (root, then every block) as soon
        as its unsharded weights are complete, before its forward; ``on_release()`` runs when the
        step ends (masters back in place). For per-step weight transforms: FP8 copies, fused
        layouts. Anything built in ``on_gather`` must be dropped in ``on_release``: the next
        optimizer step changes the weights."""
        if on_gather is not None:
            self.gather_hooks.append(on_gather)
        if on_release is not None:
            self.release_hooks.append(on_release)

    @torch.no_grad()
    def _wait(self, unit):
        if unit not in self.gathers:
            return
        self._copy_out(unit)
        for hook in self.gather_hooks:
            hook(self.units[unit])

    def _copy_out(self, unit):
        for bucket, work, out in self.gathers.pop(unit, []):
            work.wait()
            if len(bucket.padded) == 1:
                continue
            source = out.view(bucket.world, -1)
            for padded, offset, chunk, rows in zip(bucket.padded, bucket.offsets, bucket.chunks, bucket.rows):
                shape = (bucket.world, rows, *padded.shape[1:])
                padded.view(shape).copy_(source[:, offset:offset + chunk].view(shape))

    def _pre_forward(self, module, args):
        if self.gathers:
            unit = self.block_unit[id(module)]
            self._issue(range(unit, unit + 1 + max(self.depth, 0)))
            self._wait(unit)

    # -- reduce-scatter -------------------------------------------------------------------------

    def _hook(self, bucket):
        def hook(_):
            bucket.ready += 1
            if bucket.ready == len(bucket.params):
                self._reduce(bucket)
        return hook

    @torch.no_grad()
    def _reduce(self, bucket):
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in bucket.params]
        if len(grads) > 1:
            buffer = torch.empty((bucket.world, bucket.size), dtype=self.reduce_dtype, device=grads[0].device)
            torch._chunk_cat(grads, dim=0, num_chunks=bucket.world, out=buffer)
        elif grads[0].dtype == self.reduce_dtype and grads[0].is_contiguous() \
                and grads[0].size(0) == bucket.world * bucket.rows[0]:
            buffer = grads[0]  # already in rank-chunk order
        else:
            grad = grads[0]
            buffer = grad.new_empty((bucket.world * bucket.rows[0], *grad.shape[1:]), dtype=self.reduce_dtype)
            buffer[:grad.size(0)].copy_(grad)
            buffer[grad.size(0):].zero_()
        for p in bucket.params:
            p.grad = None
        bucket.ready = 0
        out = torch.empty(bucket.size, dtype=self.reduce_dtype, device=buffer.device)
        work = dist.reduce_scatter_tensor(out, buffer.reshape(-1), group=self.group, async_op=True)
        self.pending.append((bucket, work, out, buffer))
        self.pending_bytes += buffer.numel() * buffer.element_size()
        while len(self.pending) > 1 and self.pending_bytes > self.inflight_bytes:
            self._accumulate(*self.pending.popleft())

    @torch.no_grad()
    def _accumulate(self, bucket, work, out, buffer):
        work.wait()
        self.pending_bytes -= buffer.numel() * buffer.element_size()
        if bucket.reduced:
            bucket.grad.add_(out, alpha=1 / bucket.world)
        else:
            torch.mul(out, 1 / bucket.world, out=bucket.grad)
            bucket.reduced = True

    @torch.no_grad()
    def drain(self):
        """Finish every in-flight reduce-scatter now (e.g. before a CUDA-graph generation)."""
        while self.pending:
            self._accumulate(*self.pending.popleft())

    @torch.no_grad()
    def end_micro_batch(self):
        """Reduce buckets that some parameters left incomplete (no gradient: zeros)."""
        for bucket in self.buckets:
            if bucket.ready:
                self._reduce(bucket)

    @torch.no_grad()
    def release(self):
        """Finish every reduce-scatter; masters back in place with their sharded gradients."""
        if not self.active:
            return
        self.end_micro_batch()
        self.drain()
        for bucket in self.buckets:
            grads = bucket.local_views(bucket.grad)
            for (module, name), master, grad in zip(bucket.entries, bucket.masters, grads):
                module._parameters[name] = master
                if bucket.reduced:
                    # The gradient storage is reused every step; zero_grad(set_to_none) drops this view.
                    master.grad = DTensor.from_local(grad, master.device_mesh, master.placements, run_check=False,
                                                     shape=master.shape, stride=master.stride())
        self.gathers.clear()
        self.active = False
        for hook in self.release_hooks:
            hook()
