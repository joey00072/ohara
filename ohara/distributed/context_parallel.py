"""Context parallelism (CP): each rank of a CP group holds one contiguous shard of every sequence.

Works for any CP size and any mesh with a ``"cp"`` dimension (``ContextParallel.from_mesh``);
``Local()`` is the CP=1 stand-in, so one code path serves every stage. Per-token work stays on
the contiguous shard; only attention exchanges data (see docs/pretrain/long_context.md):

- sliding window: a halo of the previous ``window - 1`` keys/values (``window_attention``);
- global MQA layers: all-gather the KV (``gather_kv``; backward reduce-scatters), then causal
  attention with the queries re-sharded into a balanced "zigzag" layout, rank r owning
  half-shards r and 2C-1-r, so causal work is even (``causal_attention``);
- token selection: exact top-k over all earlier keys, run inside ``causal_attention`` on the
  balanced queries with the flash LSE, indices returned to the contiguous layout;
- sparse layers: forced window plus selected indices into the gathered KV (``sparse_attention``).

Kernels come from ``ohara.kernels.attention`` (W8), which align queries bottom-right over
longer keys: FA4 sliding window over halo + shard, FA4/SDPA causal and the Triton top-k
selection per balanced half-shard over keys up to its end, Triton index-sparse attention.
"""

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from ohara.kernels import attention as kernels
from ohara.models.qwen38.context_parallel import ContextParallel as _GroupShards


def _kernel(backend, allowed):
    return backend if backend in allowed else "auto"


class _Exchange(torch.autograd.Function):
    """Permute half-shards between the contiguous and balanced layouts; backward inverts it."""

    @staticmethod
    def forward(ctx, x, context, to_balanced):
        ctx.context, ctx.to_balanced = context, to_balanced
        return context.exchange(x, to_balanced)

    @staticmethod
    def backward(ctx, grad):
        return ctx.context.exchange(grad.contiguous(), not ctx.to_balanced), None, None


class ContextParallel(_GroupShards):
    """Contiguous shards over ``group``. Also the qwen38 ``ContextParallel`` interface (``halo``,
    ``gather``, ``mean_loss``, ``router_loss``) that the n-gram and MoE modules take."""

    @classmethod
    def from_mesh(cls, mesh, dim="cp"):
        """From a DeviceMesh (or an object with ``.mesh``) that has a ``dim`` dimension."""
        if not isinstance(mesh, DeviceMesh):
            mesh = mesh.mesh
        if dim not in (mesh.mesh_dim_names or ()) or mesh[dim].size() == 1:
            return Local()
        return cls(mesh.get_group(dim))

    def shard(self, x, dim=1):
        """This rank's contiguous shard of a full-sequence tensor (data loading, references)."""
        return x.chunk(self.size, dim)[self.rank]

    def local_positions(self, length, device=None):
        return torch.arange(length, device=device) + self.rank * length

    # Balanced (zigzag) layout of half-shards for causal work.
    def balanced_pieces(self, rank=None):
        rank = self.rank if rank is None else rank
        return [rank, 2 * self.size - 1 - rank]

    def balanced_positions(self, length, device=None):
        half = length // 2
        return torch.cat([torch.arange(half, device=device) + p * half for p in self.balanced_pieces()])

    def exchange(self, x, to_balanced):
        """One all-to-all moving the half-shards of (B, L, ...) ``x`` between the layouts."""
        size, rank = self.size, self.rank
        if size == 1:
            return x
        contiguous = lambda r: [2 * r, 2 * r + 1]  # noqa: E731
        send, receive = ((contiguous, self.balanced_pieces) if to_balanced
                         else (self.balanced_pieces, contiguous))
        owner = {p: r for r in range(size) for p in receive(r)}
        source = {p: r for r in range(size) for p in send(r)}
        local = dict(zip(send(rank), x.movedim(1, 0).chunk(2)))
        outgoing = sorted(send(rank), key=lambda p: (owner[p], p))
        incoming = sorted(receive(rank), key=lambda p: (source[p], p))
        half = x.size(1) // 2
        buffer = torch.cat([local[p] for p in outgoing]).contiguous()
        result = torch.empty_like(buffer)
        dist.all_to_all_single(
            result, buffer, [half * sum(source[p] == r for p in incoming) for r in range(size)],
            [half * sum(owner[p] == r for p in outgoing) for r in range(size)], group=self.group)
        pieces = dict(zip(incoming, result.chunk(2)))
        return torch.cat([pieces[p] for p in receive(rank)]).movedim(0, 1)

    def balance(self, x):
        if x.size(1) % 2:
            raise ValueError("context parallelism needs an even local sequence length")
        return _Exchange.apply(x, self, True)

    def unbalance(self, x):
        return _Exchange.apply(x, self, False)

    # Attention.
    def _documents(self, starts):
        if starts is not None and self.size > 1:
            raise NotImplementedError("document masking is not wired for context parallelism (cp > 1)")

    def window_attention(self, q, k, v, window, backend="auto", starts=None, ends=None):
        """Sliding-window causal attention of the local shard; the previous ``window - 1`` keys
        arrive as a halo (the kernel aligns queries bottom-right over the longer keys).
        ``starts``/``ends``: packed-document bounds (``kernels.document_starts``), CP=1 only."""
        self._documents(starts)
        if starts is not None:
            return kernels.sliding_window_attention(q, k, v, window, backend, starts=starts, ends=ends)
        width = window - 1
        if self.size > 1 and width:
            k, v = self.halo(k, width), self.halo(v, width)
            if self.rank == 0:  # Nothing precedes; the halo only keeps the collective in the graph.
                k, v = k[:, width:], v[:, width:]
        return kernels.sliding_window_attention(q, k, v, window, backend)

    def gather_kv(self, k, v):
        """Full-sequence KV on every rank; gradients reduce-scatter back to the owners."""
        return (k, v) if self.size == 1 else (self.gather(k), self.gather(v))

    def causal_attention(self, q, k, v, select=None, backend="auto", starts=None, ends=None):
        """Causal attention of local queries over the gathered ``k``/``v``, balanced across ranks.

        ``select=(window, topk)`` also returns (B, L, topk) int32 global selection indices for
        the local queries, computed on the balanced layout from the attention's own LSE.
        """
        backend = _kernel(backend, ("fa4", "sdpa", "torch"))
        self._documents(starts)
        docs = {} if starts is None else dict(starts=starts, ends=ends)
        if self.size == 1:
            pieces = [(q, 0)]
        else:
            half = q.size(1) // 2
            balanced = self.balance(q)
            pieces = [(balanced[:, s * half:(s + 1) * half], p * half)
                      for s, p in enumerate(self.balanced_pieces())]
        outputs, chosen = [], []
        for part, offset in pieces:
            keys, values = k[:, :offset + part.size(1)], v[:, :offset + part.size(1)]
            out = kernels.causal_attention(part, keys, values, select is not None, backend, **docs)
            if select is not None:
                out, lse = out
                chosen.append(kernels.select_topk(part.detach(), keys.detach(), *select, lse=lse,
                                                  starts=docs.get("starts")))
            outputs.append(out)
        y = torch.cat(outputs, 1)
        if self.size > 1:
            y = self.unbalance(y)
        if select is None:
            return y
        return y, self.exchange(torch.cat(chosen, 1), False)

    def sparse_attention(self, q, k, v, selection, window, backend="auto", starts=None, ends=None):
        """Local queries over the gathered KV: forced window plus ``selection`` (global indices)."""
        self._documents(starts)
        stop = (self.rank + 1) * q.size(1)
        docs = {} if starts is None else dict(starts=starts, ends=ends)
        return kernels.sparse_index_attention(q, k[:, :stop], v[:, :stop], selection, window,
                                              _kernel(backend, ("triton", "torch")), **docs)


class Local(ContextParallel):
    """CP=1: no process group, no communication."""

    def __init__(self):
        super().__init__(group=None)

    size = property(lambda self: 1)
    rank = property(lambda self: 0)

    def halo(self, x, width, fill=0):
        return torch.cat((x.new_full((x.size(0), width, *x.shape[2:]), fill), x), 1) if width else x

    def gather(self, x, dim=1):
        return x

    def mean_loss(self, local_sum, local_count):
        return local_sum / local_count.clamp_min(1)

    def router_loss(self, probabilities, indices, shape):
        experts = probabilities.size(-1)
        load = torch.bincount(indices.reshape(-1), minlength=experts).float() / indices.numel()
        return experts * (load * probabilities.mean(0)).sum()


def synchronize_gradients(model, context):
    """Average replicated (non-DTensor) gradients over the CP group. Only for runs where no data
    parallel reduction spans the CP ranks; FSDP/DDP over (dp, cp) already does this."""
    if context.size == 1:
        return
    for p in model.parameters():
        if p.grad is not None and not isinstance(p.grad, DTensor):
            dist.all_reduce(p.grad, group=context.group)
            p.grad.div_(context.size)
