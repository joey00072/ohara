"""ohara.optim: Polar Express, per-parameter state, distributed Muon exactness (gloo), DCP, QK-clip."""

import copy
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from ohara.optim import MuonAdamW, QKClip, QKClipTarget, max_attention_logits, polar_express
from ohara.optim.muon import _polar_express_reference, polar_express_coefficients
from ohara.optim.qk_clip import qk_norm_logit_bound


def muon_group(params, **overrides):
    return {"name": "m", "kind": "muon", "params": params, "lr": 0.02, "initial_lr": 0.02, "lr_scale": 1.0,
            "momentum": 0.9, "beta2": 0.95, "ns_steps": 5, "weight_decay": 0.1, **overrides}


def adam_group(params):
    return {"name": "a", "kind": "adamw", "params": params, "lr": 1e-3, "initial_lr": 1e-3, "lr_scale": 1.0,
            "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.01}


@pytest.mark.parametrize("shape", [(3, 8, 24), (3, 24, 8), (2, 16, 16)])
@pytest.mark.parametrize("steps", [5, 8])
def test_polar_express_matches_reference(shape, steps):
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float64).float()
    torch.testing.assert_close(polar_express(x, steps), _polar_express_reference(x, steps), atol=2e-5, rtol=1e-4)


def test_polar_express_blocks_and_eight_steps():
    torch.manual_seed(0)
    x = torch.randn(2, 12, 32)
    blocks = polar_express(x, 5, block_rows=4)
    torch.testing.assert_close(blocks, polar_express(x.view(6, 4, 32), 5).view(2, 12, 32))
    singular = torch.linalg.svdvals(polar_express(torch.randn(4, 64, 256), 8))
    assert singular.min() > 0.6 and singular.max() < 1.3
    assert len(polar_express_coefficients(8)) == 8 and polar_express_coefficients(3) == polar_express_coefficients(5)[:3]
    assert polar_express(torch.zeros(2, 4, 8), 5).abs().max() == 0


def _model_and_optimizer(seed=0, momentum_dtype=None):
    torch.manual_seed(seed)
    dense = [nn.Parameter(torch.randn(16, 8) * 0.1) for _ in range(3)]
    heads = [nn.Parameter(torch.randn(8, 12) * 0.1) for _ in range(2)]
    experts = nn.Parameter(torch.randn(4, 8, 16) * 0.1)
    vector = nn.Parameter(torch.ones(8))
    groups = [muon_group(dense, momentum_dtype=momentum_dtype), muon_group(heads, block_rows=4),
              muon_group([experts]), adam_group([vector])]
    return dense + heads + [experts, vector], MuonAdamW(groups)


def _grads(params, step):
    generator = torch.Generator().manual_seed(1000 + step)
    for p in params:
        p.grad = torch.randn(p.shape, generator=generator).to(p.device)


def test_state_is_per_parameter_and_round_trips():
    params, optimizer = _model_and_optimizer()
    for step in range(2):
        _grads(params, step)
        optimizer.step()
    for p in params[:3]:
        state = optimizer.state[p]
        assert state["momentum_buffer"].shape == p.shape and state["second_momentum_buffer"].shape == (16, 1)
    assert optimizer.state[params[3]]["second_momentum_buffer"].shape == (2, 12)  # (heads, columns)
    assert optimizer.state[params[5]]["second_momentum_buffer"].shape == (4, 1, 16)
    assert set(optimizer.state[params[6]]) == {"step", "exp_avg", "exp_avg_sq"}

    saved = copy.deepcopy(optimizer.state_dict())
    clone_params, clone = _model_and_optimizer(seed=1)
    with torch.no_grad():
        for p, q in zip(clone_params, params):
            p.copy_(q)
    clone.load_state_dict(saved)
    for step in (2, 3):
        _grads(params, step)
        _grads(clone_params, step)
        optimizer.step()
        clone.step()
    for p, q in zip(params, clone_params):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
    fresh_params, fresh = _model_and_optimizer()
    fresh.init_state()

    def shapes(o):
        return {k: {key: tuple(value.shape) for key, value in v.items()} for k, v in o.state_dict()["state"].items()}

    assert shapes(fresh) == shapes(optimizer)
    # In-place loads (as DCP does) land in the stacked buffers.
    for p in params[:3]:
        optimizer.state[p]["momentum_buffer"].zero_()
    assert optimizer._stacks[id(optimizer.param_groups[0])]["stacks"]["momentum_buffer"].abs().sum() == 0


def test_bf16_momentum_and_inactive_matrices():
    params, optimizer = _model_and_optimizer(momentum_dtype="bfloat16")
    _grads(params, 0)
    params[1].grad = None
    before = params[1].detach().clone()
    optimizer.step()
    assert torch.equal(params[1], before)
    assert optimizer.state[params[0]]["momentum_buffer"].dtype == torch.bfloat16
    assert optimizer.state[params[1]]["momentum_buffer"].abs().sum() == 0


# -- distributed (gloo) ------------------------------------------------------------------


def _init(rank, world, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=rendezvous,
                            timeout=timedelta(seconds=120))


def _reference_params():
    torch.manual_seed(0)
    return {
        "dense": [torch.randn(17, 10) * 0.1 for _ in range(5)],  # uneven row shards
        "wide": [torch.randn(6, 20) * 0.1 for _ in range(3)],
        "heads": [torch.randn(12, 10) * 0.1 for _ in range(2)],  # 3 heads of 4 rows
        "experts": torch.randn(4, 10, 6) * 0.1,
    }


def _groups(params, **flags):
    return [muon_group(params["dense"], **flags), muon_group(params["wide"], **flags),
            muon_group(params["heads"], block_rows=4, **flags), muon_group([params["experts"]])]


def _flat(params):
    return params["dense"] + params["wide"] + params["heads"] + [params["experts"]]


def _reference_run(steps):
    params = {k: [nn.Parameter(t.clone()) for t in v] if isinstance(v, list) else nn.Parameter(v.clone())
              for k, v in _reference_params().items()}
    optimizer = MuonAdamW(_groups(params))
    for step in range(steps):
        _grads(_flat(params), step)
        optimizer.step()
    return [p.detach() for p in _flat(params)]


def _replicated_worker(rank, world, rendezvous):
    _init(rank, world, rendezvous)
    try:
        reference = _reference_run(2)
        params = {k: [nn.Parameter(t.clone()) for t in v] if isinstance(v, list) else nn.Parameter(v.clone())
                  for k, v in _reference_params().items()}
        groups = _groups(params, distributed=True)
        groups[-1].update(distributed=True, process_group="experts")
        optimizer = MuonAdamW(groups, process_groups={"experts": dist.new_group(list(range(world)))})
        for step in range(2):
            _grads(_flat(params), step)
            optimizer.step()
        for p, q in zip(_flat(params), reference):
            torch.testing.assert_close(p.detach(), q, atol=1e-6, rtol=1e-5)
    finally:
        dist.destroy_process_group()


def test_replicated_distributed_muon_is_exact(tmp_path):
    mp.spawn(_replicated_worker, args=(3, f"file://{tmp_path / 'pg'}"), nprocs=3)


def _sharded_worker(rank, world, rendezvous, layout):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Replicate, Shard, distribute_tensor

    _init(rank, world, rendezvous)
    try:
        reference = _reference_run(2)
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"))
        from torch.distributed.tensor.placement_types import _StridedShard

        matrix = {"fsdp": [Shard(0), Replicate()], "tp": [Replicate(), Shard(1)], "2d": [Shard(0), Shard(1)],
                  # FSDP2 over TP-sharded rows (as fully_shard after ColwiseParallel builds it).
                  "fsdp_tp": [_StridedShard(0, split_factor=2), Shard(0)]}[layout]
        # Experts: split over "dp" as the expert dimension, plus a matrix dim over "tp" for 2d.
        expert = [Shard(0), Shard(2) if layout == "2d" else Replicate()]

        def placements(t):  # strided sharding needs rows divisible by dp * tp
            return [Shard(0), Shard(1)] if layout == "fsdp_tp" and t.size(0) % 4 else matrix

        params = {k: [nn.Parameter(distribute_tensor(t.clone(), mesh, placements(t))) for t in v] if isinstance(v, list)
                  else nn.Parameter(distribute_tensor(v.clone(), mesh, expert))
                  for k, v in _reference_params().items()}
        optimizer = MuonAdamW(_groups(params))
        for step in range(2):
            generator = torch.Generator().manual_seed(1000 + step)
            for p in _flat(params):
                full = torch.randn(p.shape, generator=generator)
                p.grad = distribute_tensor(full, mesh, p.placements)
            optimizer.step()
        for p, q in zip(_flat(params), reference):
            torch.testing.assert_close(p.full_tensor(), q, atol=1e-6, rtol=1e-5)
        state = optimizer.state[params["dense"][0]]
        assert state["momentum_buffer"].placements == params["dense"][0].placements
        assert state["second_momentum_buffer"].shape == (17, 1)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("layout", ["fsdp", "tp", "2d", "fsdp_tp"])
def test_sharded_dtensor_muon_is_exact(tmp_path, layout):
    mp.spawn(_sharded_worker, args=(4, f"file://{tmp_path / 'pg'}", layout), nprocs=4)


def _dcp_worker(rank, world, rendezvous, directory):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict, set_optimizer_state_dict
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    _init(rank, world, rendezvous)
    try:
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("dp",))

        def build(seed):
            torch.manual_seed(seed)
            model = nn.Module()
            model.dense = nn.ParameterList(
                nn.Parameter(distribute_tensor(torch.randn(18, 10) * 0.1, mesh, [Shard(0)])) for _ in range(2))
            model.gain = nn.Parameter(distribute_tensor(torch.ones(10), mesh, [Shard(0)]))
            optimizer = MuonAdamW([muon_group(list(model.dense)), adam_group([model.gain])])
            return model, optimizer

        def step(model, optimizer, index):
            generator = torch.Generator().manual_seed(index)
            for p in model.parameters():
                p.grad = distribute_tensor(torch.randn(p.shape, generator=generator), mesh, p.placements)
            optimizer.step()

        model, optimizer = build(0)
        step(model, optimizer, 0)
        dcp.save({"optim": get_optimizer_state_dict(model, optimizer)}, checkpoint_id=directory)
        restored, restored_optimizer = build(0)
        step(restored, restored_optimizer, 0)  # same weights; state is overwritten by the load
        for p in restored_optimizer.state.values():
            for value in p.values():
                value.zero_() if value.ndim else None
        state = {"optim": get_optimizer_state_dict(restored, restored_optimizer)}
        dcp.load(state, checkpoint_id=directory)
        set_optimizer_state_dict(restored, restored_optimizer, state["optim"])
        step(model, optimizer, 1)
        step(restored, restored_optimizer, 1)
        for p, q in zip(model.parameters(), restored.parameters()):
            torch.testing.assert_close(p.full_tensor(), q.full_tensor(), atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


def test_dcp_round_trip_of_dtensor_state(tmp_path):
    mp.spawn(_dcp_worker, args=(2, f"file://{tmp_path / 'pg'}", str(tmp_path / "ckpt")), nprocs=2)


# -- QK-clip -----------------------------------------------------------------------------


def test_qk_clip_caps_per_head_logits_with_gqa():
    torch.manual_seed(0)
    heads, kv_heads, head_dim, width = 4, 2, 8, 16
    q_proj = torch.randn(heads * head_dim, width)
    kv_proj = torch.randn(2 * kv_heads * head_dim, width)  # K rows first, then V
    x = torch.randn(2, 10, width)
    scale = head_dim**-0.5

    def logits():
        q = (x @ q_proj.T).unflatten(-1, (heads, head_dim))
        k = (x @ kv_proj[:kv_heads * head_dim].T).unflatten(-1, (kv_heads, head_dim))
        return max_attention_logits(q, k, scale, chunk=3)

    before = logits()
    tau = before.median().item()
    value = kv_proj[kv_heads * head_dim:].clone()
    clip = QKClip([QKClipTarget(logits, q_proj, kv_proj, heads, kv_heads, head_dim)], tau=tau)
    stats = clip.step()
    after = logits()
    assert stats["qk_clip/clipped_heads"] == int((before > tau).sum())
    assert (after <= tau * (1 + 1e-4)).all()
    untouched = before <= tau
    assert (after[untouched] <= before[untouched] + 1e-5).all()
    assert torch.equal(kv_proj[kv_heads * head_dim:], value)  # V rows are never scaled


def test_max_logits_masks_and_norm_bound():
    q = torch.zeros(1, 4, 1, 2)
    k = torch.zeros(1, 4, 1, 2)
    k[0, 3, 0, 0] = 10.0  # only visible to the last query
    q[..., 0] = 1.0
    assert max_attention_logits(q, k, 1.0).item() == 10.0
    assert max_attention_logits(q, k, 1.0, window=1).item() == 10.0
    assert max_attention_logits(q[:, :3], k[:, :3], 1.0).item() == 0.0
    q_gain, k_gain = torch.full((8,), 2.0), torch.full((8,), 3.0)
    bound = qk_norm_logit_bound(q_gain, k_gain, 8, 8**-0.5)
    clip = QKClip([QKClipTarget(lambda: bound, q_gain, k_gain, 2, 2, 8, per_head=False)], tau=bound.item() / 4)
    clip.step()
    assert torch.allclose(qk_norm_logit_bound(q_gain, k_gain, 8, 8**-0.5), bound / 4)
    torch.testing.assert_close(q_gain, torch.full((8,), 1.0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_compiled_cuda_step_matches_eager():
    deltas = []
    for compile in (False, True):
        torch.manual_seed(0)
        params = [nn.Parameter(torch.randn(64, 32, device="cuda") * 0.1) for _ in range(3)]
        experts = nn.Parameter(torch.randn(4, 32, 96, device="cuda") * 0.1)
        start = [p.detach().clone() for p in params + [experts]]
        optimizer = MuonAdamW([muon_group(params), muon_group([experts], momentum_dtype="bfloat16")], compile=compile)
        for step in range(3):
            _grads(params + [experts], step)
            optimizer.param_groups[0]["lr"] = 0.02 * (step + 1)  # schedules must not recompile
            optimizer.step()
        deltas.append(torch.cat([(p - s).flatten() for p, s in zip(params + [experts], start)]))
    cosine = torch.nn.functional.cosine_similarity(deltas[0], deltas[1], dim=0)
    assert cosine > 0.999 and torch.allclose(deltas[0].norm(), deltas[1].norm(), rtol=1e-2)
