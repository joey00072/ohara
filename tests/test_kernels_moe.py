import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ohara.distributed.comm import (
    ExpertComm,
    PairDispatcher,
    _grouped_layout,
    moe_combine,
    moe_dispatch,
    moe_dispatch_plan,
    resolve_backend,
)
from ohara.kernels.moe import (
    _Permute,
    append_shared,
    combine,
    fuse_gate_up,
    grouped_expert_ffn,
    moe_experts,
    moe_experts_reference,
    permute,
    gate_up_cache,
    group_padding,
    quack_available,
    route_plan,
    interleave_gate_up,
    routed_experts,
    routed_experts_w13,
    scatter_rows,
    swiglu,
    swiglu_quantize,
    topk,
)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _problem(tokens, dim, hidden, experts, k, device="cpu", dtype=torch.float32, seed=0, skew=0.0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, dim, generator=g)
    logits = torch.randn(tokens, experts, generator=g)
    logits[:, : max(1, experts // 4)] += skew  # skew > 0 concentrates load, leaving some experts empty
    weights, indices = logits.softmax(-1).topk(k, dim=-1)
    w_gate, w_up = (torch.randn(experts, dim, hidden, generator=g) * dim**-0.5 for _ in range(2))
    w_down = torch.randn(experts, hidden, dim, generator=g) * hidden**-0.5
    cast = lambda t: t.to(device=device, dtype=dtype).requires_grad_()  # noqa: E731
    return (cast(x), indices.to(device), weights.to(device).requires_grad_(),
            cast(w_gate), cast(w_up), cast(w_down))


def _grads(out, seed, *tensors):
    target = torch.randn(out.shape, generator=torch.Generator().manual_seed(seed)).to(out)
    return torch.autograd.grad((out.float() * target.float()).sum(), tensors)


def test_route_plan_sorts_pairs_by_expert():
    indices = torch.tensor([[2, 0], [1, 2], [0, 3]])
    plan = route_plan(indices, 5)
    assert plan.offsets.tolist() == [2, 3, 5, 6, 6]
    assert plan.offsets.dtype == torch.int32
    experts = indices.reshape(-1)
    sorted_experts = experts[plan.position.reshape(-1).argsort()]
    assert sorted_experts.tolist() == sorted(experts.tolist())
    # position is the inverse permutation: each pair's sorted row points back at its token.
    assert torch.equal(plan.source[plan.position], torch.arange(3)[:, None].expand(3, 2))


@pytest.mark.parametrize("skew", [0.0, 6.0])
def test_moe_experts_matches_reference_cpu(skew):
    x, indices, weights, w_gate, w_up, w_down = _problem(40, 16, 8, 8, 3, skew=skew)
    out = moe_experts(x, indices, weights, fuse_gate_up(w_gate, w_up), w_down)
    ref = moe_experts_reference(x, indices, weights, w_gate, w_up, w_down)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    params = (x, weights, w_gate, w_up, w_down)
    for got, want in zip(_grads(out, 1, *params), _grads(ref, 1, *params)):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_swiglu_zeroes_padding_rows():
    h13 = torch.randn(6, 8, requires_grad=True)
    offsets = torch.tensor([2, 4], dtype=torch.int32)
    out = swiglu(h13, offsets)
    assert out[4:].abs().max() == 0
    gate, up = h13[:4].chunk(2, -1)
    torch.testing.assert_close(out[:4], torch.nn.functional.silu(gate) * up)
    out.sum().backward()
    assert h13.grad[4:].abs().max() == 0


@cuda
@pytest.mark.parametrize("skew", [0.0, 8.0])
def test_moe_experts_matches_reference_cuda(skew):
    x, indices, weights, w_gate, w_up, w_down = _problem(
        512, 256, 64, 16, 4, device="cuda", dtype=torch.bfloat16, skew=skew)
    out = moe_experts(x, indices, weights, fuse_gate_up(w_gate, w_up), w_down)
    ref = moe_experts_reference(x, indices, weights, w_gate, w_up, w_down)
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)
    params = (x, weights, w_gate, w_up, w_down)
    for got, want in zip(_grads(out, 1, *params), _grads(ref, 1, *params)):
        scale = want.float().abs().max().clamp_min(1e-6)
        assert ((got.float() - want.float()).abs().max() / scale) < 3e-2


@cuda
def test_triton_kernels_match_torch_cuda():
    rows = torch.randn(30, 1792, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    position = torch.randperm(30, device="cuda").view(10, 3)
    weights = torch.rand(10, 3, device="cuda", requires_grad=True)
    out = combine(rows, weights, position)
    ref = (rows[position].float() * weights.unsqueeze(-1)).sum(1)
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=1e-2)
    for got, want in zip(_grads(out, 2, rows, weights), _grads(ref, 2, rows, weights)):
        # The upstream gradient is BF16 for ``out`` and FP32 for ``ref``: compare against scale.
        assert (got.float() - want.float()).abs().max() < 1e-2 * want.float().abs().max()

    x = torch.randn(10, 1792, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    plan = route_plan(torch.randint(0, 4, (10, 3), device="cuda"), 4)
    permuted = permute(x, plan)
    torch.testing.assert_close(permuted, x[plan.source])
    (grad,) = _grads(permuted, 3, x)
    (want,) = _grads(x[plan.source], 3, x)
    torch.testing.assert_close(grad.float(), want.float(), rtol=1e-2, atol=1e-2)

    h13 = torch.randn(40, 2 * 448, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    offsets = torch.tensor([10, 30, 33], device="cuda", dtype=torch.int32)
    act = swiglu(h13, offsets)
    gate, up = h13.float().chunk(2, -1)
    ref = torch.nn.functional.silu(gate) * up
    torch.testing.assert_close(act[:33].float(), ref[:33], rtol=1e-2, atol=1e-2)
    assert act[33:].abs().max() == 0
    (grad,) = _grads(act[:33], 4, h13)
    (want,) = _grads(ref[:33], 4, h13)
    torch.testing.assert_close(grad.float(), want.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("skew", [0.0, 6.0])
@pytest.mark.parametrize("cached", [False, True])
def test_routed_experts_matches_reference_cpu(skew, cached):
    x, indices, weights, w_gate, w_up, w_down = _problem(40, 16, 8, 8, 3, skew=skew)
    w13 = fuse_gate_up(w_gate, w_up).detach() if cached else None
    out = routed_experts(x, indices, weights, w_gate, w_up, w_down, w13)
    ref = moe_experts_reference(x, indices, weights, w_gate, w_up, w_down)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    params = (x, weights, w_gate, w_up, w_down)
    for got, want in zip(_grads(out, 1, *params), _grads(ref, 1, *params)):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


@cuda
@pytest.mark.parametrize("skew", [0.0, 8.0])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("backend", ["torch", "quack"])
def test_routed_experts_matches_reference_cuda(skew, compiled, backend):
    if backend == "quack" and not quack_available(torch.device("cuda")):
        pytest.skip("needs quack-kernels on SM90+")
    x, indices, weights, w_gate, w_up, w_down = _problem(
        512, 256, 64, 16, 4, device="cuda", dtype=torch.bfloat16, skew=skew)
    w13 = gate_up_cache(w_gate, w_up, backend)
    fn = torch.compile(routed_experts, fullgraph=True) if compiled else routed_experts
    out = fn(x, indices, weights, w_gate, w_up, w_down, w13, backend)
    ref = moe_experts_reference(x, indices, weights, w_gate, w_up, w_down)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)
    params = (x, weights, w_gate, w_up, w_down)
    got = _grads(out, 1, *params)
    for g, want in zip(got, _grads(ref, 1, *params)):
        scale = want.float().abs().max().clamp_min(1e-6)
        assert ((g.float() - want.float()).abs().max() / scale) < 3e-2
    # Deterministic, and the uncached path (concat inside) gives the same bits.
    again = _grads(routed_experts(x, indices, weights, w_gate, w_up, w_down, backend=backend), 1, *params)
    for a, b in zip(got, again):
        assert torch.equal(a, b)
    if backend == "torch":  # the previous single-GPU path: same GEMMs and combine, same bits
        assert torch.equal(out, moe_experts(x, indices, weights, w13, w_down))


def _w13_grads(out, w13, x, weights, w_down):
    """Gradients of the interleaved parameter, split back into (gate, up) for comparison."""
    dx, dweights, dw13, dw_down = _grads(out, 1, x, weights, w13, w_down)
    return dx, dweights, dw13[..., 0::2], dw13[..., 1::2], dw_down


@pytest.mark.parametrize("skew", [0.0, 6.0])
def test_routed_experts_w13_matches_reference_cpu(skew):
    x, indices, weights, w_gate, w_up, w_down = _problem(40, 16, 8, 8, 3, skew=skew)
    w13 = interleave_gate_up(w_gate, w_up).detach().requires_grad_()
    out = routed_experts_w13(x, indices, weights, w13, w_down)
    ref = moe_experts_reference(x, indices, weights, w_gate, w_up, w_down)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    for got, want in zip(_w13_grads(out, w13, x, weights, w_down),
                         _grads(ref, 1, x, weights, w_gate, w_up, w_down)):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


@cuda
@pytest.mark.parametrize("skew", [0.0, 8.0])
@pytest.mark.parametrize("backend", ["torch", "quack"])
@pytest.mark.parametrize("hidden", [64, 448])  # 448: the pinned SM100 dSwiGLU config
def test_routed_experts_w13_matches_split_cuda(skew, backend, hidden):
    """The interleaved parameter is bit-identical to separate w_gate/w_up (cached), compiled too."""
    if backend == "quack" and not quack_available(torch.device("cuda")):
        pytest.skip("needs quack-kernels on SM90+")
    x, indices, weights, w_gate, w_up, w_down = _problem(
        512, 256, hidden, 16, 4, device="cuda", dtype=torch.bfloat16, skew=skew)
    ref = moe_experts_reference(x, indices, weights, w_gate, w_up, w_down)
    w13 = interleave_gate_up(w_gate, w_up).detach().requires_grad_()
    out = torch.compile(routed_experts_w13, fullgraph=True)(x, indices, weights, w13, w_down, backend)
    want = routed_experts(x, indices, weights, w_gate, w_up, w_down, gate_up_cache(w_gate, w_up, backend), backend)
    assert torch.equal(out, want)
    got = _w13_grads(out, w13, x, weights, w_down)
    for a, b in zip(got, _grads(want, 1, x, weights, w_gate, w_up, w_down)):
        assert torch.equal(a, b)
    again = _w13_grads(routed_experts_w13(x, indices, weights, w13, w_down, backend), w13, x, weights, w_down)
    assert all(torch.equal(a, b) for a, b in zip(got, again))
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)
    for a, b in zip(got, _grads(ref, 1, x, weights, w_gate, w_up, w_down)):
        assert ((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-6)) < 3e-2


def test_scatter_rows_matches_gather():
    indices = torch.randint(0, 6, (50, 4))
    x = torch.randn(50, 24)
    plan = route_plan(indices, 6)
    torch.testing.assert_close(scatter_rows(x, plan.position), x[plan.source])
    if torch.cuda.is_available():
        xc, position = x.cuda().bfloat16(), plan.position.cuda()
        assert torch.equal(scatter_rows(xc, position), xc[plan.source.cuda()])


@cuda
def test_swiglu_compiles_fullgraph():
    h13 = torch.randn(40, 2 * 448, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    offsets = torch.tensor([10, 30, 40], device="cuda", dtype=torch.int32)
    out = torch.compile(swiglu, fullgraph=True)(h13, offsets)
    torch.testing.assert_close(out, swiglu(h13, offsets))


@cuda
@pytest.mark.parametrize("tokens,experts,k", [(1, 8, 2), (4096, 256, 8), (3000, 32, 8), (513, 300, 4)])
def test_route_plan_kernel_matches_sort_cuda(tokens, experts, k):
    indices = torch.randint(0, experts, (tokens, k), device="cuda")
    indices[: tokens // 2] = indices[: tokens // 2] % 3  # crowded experts and empty ones
    got = route_plan(indices, experts)
    want = route_plan(indices.cpu(), experts)
    for name in ("source", "position", "counts", "offsets"):
        assert torch.equal(getattr(got, name).cpu(), getattr(want, name)), name


@cuda
@pytest.mark.parametrize("dim,dtype", [(64, torch.float32), (1792, torch.bfloat16)])
def test_combine_skips_negative_positions_cuda(dim, dtype):
    tokens, k = 300, 8
    rows = torch.randn(tokens * k, dim, device="cuda", dtype=dtype, requires_grad=True)
    position = torch.randperm(tokens * k, device="cuda").view(tokens, k)
    position[torch.rand(tokens, k, device="cuda") < 0.5] = -1
    meta = torch.rand(tokens, 2 * k, device="cuda", requires_grad=True)  # [weights | ids], strided view
    out = combine(rows, meta[:, :k], position)
    live = (position >= 0)[..., None]
    ref = (torch.where(live, rows[position.clamp_min(0)].float(), 0) * meta[:, :k, None]).sum(1)
    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)
    for got, want in zip(_grads(out, 5, rows, meta), _grads(ref, 5, rows, meta)):
        assert (got.float() - want.float()).abs().max() < 1e-2 * want.float().abs().max()
    # Permute backward is the same gather-sum without weights: dx[t] = sum of its live rows' grads.
    x = torch.randn(tokens, dim, device="cuda", dtype=dtype, requires_grad=True)
    source = torch.full((tokens * k,), 0, device="cuda").scatter_(
        0, position.clamp_min(0).reshape(-1), torch.arange(tokens, device="cuda").repeat_interleave(k))
    g = torch.randn(tokens * k, dim, device="cuda", dtype=dtype)
    (dx,) = torch.autograd.grad(_Permute.apply(x, source, position), x, g)
    want = torch.where(live, g[position.clamp_min(0)].float(), 0).sum(1)
    torch.testing.assert_close(dx.float(), want, rtol=2e-2, atol=2e-2)


@cuda
def test_grouped_expert_ffn_empty_experts_cuda():
    x = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w13 = torch.randn(4, 128, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w2 = torch.randn(4, 32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    offsets = torch.tensor([0, 40, 40, 64], device="cuda", dtype=torch.int32)
    grouped_expert_ffn(x, w13, w2, offsets).float().sum().backward()
    assert w13.grad[0].abs().max() == 0 and w2.grad[2].abs().max() == 0


# -- expert parallel (gloo, CPU) ---------------------------------------------------------------


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _ep_worker(rank, world, port, cases):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        for case in cases:
            _ep_case(rank, world, *case)
    finally:
        dist.destroy_process_group()


def _ep_case(rank, world, skew, pad, backend, capacity_factor, async_op):
    experts, k = 8, 3
    # Same expert weights everywhere (seed 0), different tokens per rank (equal counts for
    # the capacity backend, which needs the same capacity on every rank).
    _, _, _, w_gate, w_up, w_down = _problem(1, 16, 8, experts, k)
    tokens = 20 + (0 if backend == "nccl_capacity" else 7 * rank)
    x, indices, weights, *_ = _problem(tokens, 16, 8, experts, k, seed=rank + 1, skew=skew)
    ne = experts // world
    local = slice(rank * ne, (rank + 1) * ne)
    w13 = fuse_gate_up(w_gate, w_up)[local].detach().requires_grad_()
    w2 = w_down[local].detach().requires_grad_()

    comm = ExpertComm(dist.group.WORLD, experts, backend=backend, pad_multiple=pad,
                      capacity_factor=capacity_factor)
    assert comm.backend == backend and comm.local_experts == range(rank * ne, (rank + 1) * ne)
    plan = comm.plan(indices)
    result = comm.dispatch(x, weights, plan, async_op=async_op)
    rows, offsets, handle = result.wait() if async_op else result
    sizes = torch.diff(offsets, prepend=offsets.new_zeros(1))
    assert bool((sizes % pad == 0).all()) and rows.size(0) >= int(offsets[-1])
    assert rows[int(offsets[-1]):].abs().sum() == 0
    out = comm.combine(grouped_expert_ffn(rows, w13, w2, offsets), handle, async_op=async_op)
    out = out.wait() if async_op else out

    kept = weights
    if backend == "nccl_capacity":
        kept = weights * (plan.position >= 0)  # dropped pairs contribute nothing
        dropped = int(plan.dropped)
        assert dropped == int((plan.position < 0).sum())
        assert (dropped > 0) == (capacity_factor < 1)
    ref = moe_experts_reference(x, indices, kept, w_gate, w_up, w_down)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    got = _grads(out, rank, x, weights, w13, w2)
    want = list(_grads(ref, rank, x, weights, w_gate, w_up, w_down))
    for grad in want[2:]:
        dist.all_reduce(grad)  # expert grads collect every rank's tokens
    want = want[:2] + [torch.cat((want[2], want[3]), -1)[local], want[4][local]]
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)

    # The adapter for ohara.pretrain.parallel's dispatcher contract gives the same output.
    pair = PairDispatcher(dist.group.WORLD, ne, backend=backend, capacity_factor=capacity_factor)
    tokens_, ids, routed, pair_plan = pair.dispatch(x, indices, weights)
    live = int((routed > 0).sum())  # live rows are a prefix, sorted by local expert
    assert bool((routed[:live] > 0).all()) and bool((ids[:live].diff() >= 0).all())
    y = torch.zeros(tokens_.size(0), 16)
    for e in range(ne):
        mask = (ids == e) & (routed > 0)
        xe = tokens_[mask]
        y[mask] = (torch.nn.functional.silu(xe @ w_gate[local][e]) * (xe @ w_up[local][e])) @ w_down[local][e]
    y = y * routed[:, None]
    torch.testing.assert_close(pair.combine(y, pair_plan, torch.float64).float(), ref, rtol=1e-5, atol=1e-5)


# (skew, pad_multiple, backend, capacity_factor, async_op); one spawn per world size, since
# importing torch dominates a worker's run time.
EP_CASES = {
    2: [(0.0, 1, "nccl", 2.0, False), (0.0, 1, "nccl_capacity", 2.0, True), (0.0, 1, "nccl_dedup", 2.0, False)],
    4: [(0.0, 4, "nccl", 2.0, True), (8.0, 1, "nccl", 2.0, False), (8.0, 4, "nccl_dedup", 2.0, True),
        (0.0, 1, "nccl_dedup", 2.0, False),
        (8.0, 4, "nccl_capacity", 4.0, False), (8.0, 1, "nccl_capacity", 0.5, False)],
}


@pytest.mark.parametrize("world", sorted(EP_CASES))
def test_ep_dispatch_combine_matches_dense_gloo(world):
    mp.spawn(_ep_worker, args=(world, _free_port(), EP_CASES[world]), nprocs=world, join=True)


@pytest.mark.parametrize("pad", [1, 32])
def test_ep_single_rank_is_local_permutation(pad):
    x, indices, weights, w_gate, w_up, w_down = _problem(24, 16, 8, 8, 2)
    rows, offsets, handle = moe_dispatch(x, weights, moe_dispatch_plan(indices, 8, pad_multiple=pad))
    out = moe_combine(grouped_expert_ffn(rows, fuse_gate_up(w_gate, w_up), w_down, offsets), handle)
    ref = moe_experts_reference(x, indices, weights, w_gate, w_up, w_down)
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    params = (x, weights, w_gate, w_up, w_down)
    for got, want in zip(_grads(out, 1, *params), _grads(ref, 1, *params)):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_grouped_layout_strided_blocks():
    # Two source blocks of capacity 4 at rows 0 and 4; block 0 holds 2+1 rows, block 1 holds 0+2.
    counts = torch.tensor([[2, 1], [0, 2]])
    dest, offsets, total = _grouped_layout(counts, torch.tensor([0, 4]), 8, pad=2)
    assert offsets.tolist() == [2, 6] and total == 10
    # expert 0: rows 0,1 -> 0,1; expert 1: row 2 (block 0) -> 2, rows 4,5 (block 1) -> 3,4;
    # unused rows 3,6,7 go past offsets[-1].
    assert dest[[0, 1, 2, 4, 5]].tolist() == [0, 1, 2, 3, 4]
    assert sorted(dest[[3, 6, 7]].tolist()) == [6, 7, 8]


def test_append_shared_fuses_shared_expert():
    x, indices, weights, w_gate, w_up, w_down = _problem(30, 16, 8, 8, 2)
    *_, s_gate, s_up, s_down = _problem(1, 16, 8, 1, 1, seed=5)
    w_gate, w_up, w_down = (torch.cat(pair) for pair in ((w_gate, s_gate), (w_up, s_up), (w_down, s_down)))
    gate = torch.rand(30, 1)
    routed = moe_experts_reference(x, indices, weights, w_gate[:8], w_up[:8], w_down[:8])
    shared = (torch.nn.functional.silu(x @ w_gate[8]) * (x @ w_up[8])) @ w_down[8]
    ids, mix = append_shared(indices, weights, gate, 8)
    out = moe_experts(x, ids, mix, fuse_gate_up(w_gate, w_up), w_down)
    torch.testing.assert_close(out, routed + gate * shared, rtol=1e-5, atol=1e-5)


def test_backend_fallback_and_validation():
    assert resolve_backend("auto") == "nccl"
    assert resolve_backend("symm") == "symm"  # a single rank never communicates
    with pytest.raises(ValueError):
        resolve_backend("mpi")
    with pytest.raises(ValueError):
        moe_dispatch_plan(torch.zeros(4, 2, dtype=torch.long), 8, backend="nccl", pad_multiple=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_topk_matches_torch(device):
    scores = torch.randn(1000, 256, device=device, requires_grad=True)
    values, indices = topk(scores, 9)
    want_values, want_indices = torch.topk(scores, 9, dim=-1)
    assert torch.equal(values, want_values) and torch.equal(indices, want_indices)
    (values * torch.arange(9.0, device=device)).sum().backward()
    want = torch.zeros_like(scores).scatter(-1, want_indices, torch.arange(9.0, device=device).expand(1000, 9))
    assert torch.equal(scores.grad, want)
    compiled = torch.compile(lambda s: topk(s, 9), fullgraph=True)(scores.detach())
    assert torch.equal(compiled[1], want_indices)


def test_group_padding():
    ends = torch.tensor([3, 3, 130, 131], dtype=torch.int32)
    dest, padded_ends, total = group_padding(ends, 131, 128)
    assert padded_ends.tolist() == [128, 128, 256, 384] and total == 640
    assert dest.tolist() == [0, 1, 2] + list(range(128, 255)) + [256]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_swiglu_quantize(device):
    from ohara.kernels.moe_fp8 import mx_dequantize, mx_quantize, swizzle

    h13 = torch.randn(300, 2 * 448, device=device, dtype=torch.bfloat16) * 3
    ends = torch.tensor([100, 100, 250, 300], device=device, dtype=torch.int32)
    srow, _, scale_rows = group_padding(ends, 300)
    act, q, e = swiglu_quantize(h13, srow, scale_rows)
    assert torch.equal(act, torch.ops.ohara.moe_swiglu(h13))
    want_q, want_e = mx_quantize(act.cpu())
    assert torch.equal(q.cpu().view(torch.uint8), want_q.view(torch.uint8))
    dense = want_e.new_zeros(scale_rows, 14).index_copy_(0, srow.cpu().long(), want_e)
    assert torch.equal(e.cpu(), swizzle(dense).view(scale_rows, 16))
    err = (mx_dequantize(q.cpu(), want_e) - act.cpu().float()).norm() / act.cpu().float().norm()
    assert err < 0.05
