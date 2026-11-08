"""Multi-process (gloo, CPU) parity of every parallel strategy against one process.

DDP, FSDP2, HSDP, EP + DP, EP + FSDP and TP (+ FSDP + EP) must reproduce a single-process
HybridCED on the union of every rank's tokens: loss, every gradient, the clipped global norm
and the parameters after MuonAdamW steps. Checkpoints must round-trip bitwise on the same mesh
and reshard onto other meshes. The distributed quantile-balancing solver must be exact.
"""

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.tensor import DTensor

from ohara.distributed.context_parallel import ContextParallel
from ohara.distributed.expert_parallel import ExpertParallelExperts, RoutedExperts, solve_router_bias
from ohara.distributed.mesh import Mesh, ParallelConfig
from ohara.distributed.parallelize import parallelize
from ohara.distributed.utils import RowShardedEmbedding, clip_grad_norm_
from ohara.models.hybrid import Config, HybridCED
from ohara.models.qwen38.model import Experts
from ohara.modules.quantile import update_bias
from ohara.pretrain import checkpoint as ckpt
from ohara.pretrain import long_context
from ohara.pretrain.checkpoint import canonical, materialize_state
from ohara.pretrain.config import PretrainConfig, load_config
from ohara.pretrain.train import build_optimizer

SEED, GLOBAL, T = 5, 4, 12  # sequences per step (split over the data ranks), length
# The n-gram gate sign(s) sqrt(max(|s|, 1e-6)) has a gradient up to ~500x its input error near
# s = 0, so a few elements differ by ~5e-5 from summation order alone.
TOLERANCE = dict(atol=2e-4, rtol=1e-3)


def assert_matches(actual, expected, step, label):
    """Step 0 elementwise; later steps by relative norm, since step-0 rounding gets amplified."""
    if step == 0:
        torch.testing.assert_close(actual, expected, **TOLERANCE, msg=lambda m: f"{label}: {m}")
        return
    error = (actual.double() - expected.double()).norm() / expected.double().norm().clamp_min(1e-6)
    assert error < 2e-3, f"{label}: relative error {error:.2e}"


def tiny(**overrides):
    values = dict(
        vocab_size=97, hidden_size=32, layout="SFGP", encoder_layers=2, num_heads=2, head_dim=16,
        rotary_dim=8, window=4, topk=16, num_experts=4, top_k=2, expert_dim=16, quantile_balancing=True,
        ngram_layers=(1, 3), ngram_vocab=31, ngram_heads=2, ngram_dim=32, residual="mhc_identity",
        residual_rank=4, backend="torch", mtp_steps=1, optimizer_layout="qwen", gated_norm=True,
        bridge="last", global_rope=True, selection_chunk=8,
    )
    return Config(**(values | overrides))


TRAIN = load_config(overrides=["batch.batch_tokens=524288", "optim.grad_clip=0.05", "optim.ngram_weight_decay=0.001"])
SINGLE = SimpleNamespace(dims=ParallelConfig(dp_shard=1).fit(1))


def loose_eps(optimizer):
    """Adam's eps=1e-10 turns float noise in ~0 gradients into +-lr steps; compare at 1e-6."""
    for group in optimizer.param_groups:
        if group["kind"] == "adamw":
            group["eps"] = 1e-6
    return optimizer


def batch(step):
    generator = torch.Generator().manual_seed(100 + step)
    tokens = torch.randint(1, 97, (GLOBAL, T + 1), generator=generator)
    return tokens[:, :-1], tokens[:, 1:]


def init(rank, world, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=rendezvous,
                            timeout=timedelta(seconds=300))


def _owner(model, name):
    return model.get_submodule(name.rpartition(".")[0])


def local_slice(model, name, value):
    """The part of a full single-process tensor that this rank's (gathered) tensor covers."""
    owner = _owner(model, name)
    if isinstance(owner, RoutedExperts):
        experts = model.get_submodule(name.rpartition(".")[0].rpartition(".")[0])
        return value[experts.expert_start:experts.expert_start + experts.local_num_experts]
    if isinstance(owner, RowShardedEmbedding):
        return value[owner.start:owner.start + owner.rows_per_rank]
    return value


def gathered(tensor):
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


def full(model, name, tensor, mesh):
    """The whole single-process tensor, gathered from any layout."""
    tensor = gathered(tensor)
    owner = _owner(model, name)
    if isinstance(owner, RoutedExperts) and mesh.ep > 1 and tensor.ndim:
        parts = [torch.empty_like(tensor) for _ in range(mesh.ep)]
        dist.all_gather(parts, tensor.contiguous(), group=mesh.ep_group)
        return torch.cat(parts)
    if isinstance(owner, RowShardedEmbedding) and tensor.ndim:
        parts = [torch.empty_like(tensor) for _ in range(mesh.world)]
        dist.all_gather(parts, tensor.contiguous(), group=mesh.world_group)
        return torch.cat(parts)[:owner.num_embeddings]
    return tensor


class Run:
    """One parallel model + optimizer, stepping on this rank's slice of a shared batch."""

    def __init__(self, cfg, parallel, cp_forward=False):
        self.mesh = Mesh(parallel, torch.device("cpu"))
        self.run = parallelize(HybridCED, cfg, self.mesh, seed=SEED)
        self.model = self.run.model
        self.optimizer = loose_eps(build_optimizer(self.model, TRAIN, self.mesh))
        # The trainer's stage-2 path: CP shards of each sequence through long_context.forward.
        self.context = ContextParallel.from_mesh(self.mesh.mesh) if cp_forward else None

    def forward(self, inputs, targets):
        if self.context is None:
            return self.run.module(inputs, targets)
        return long_context.forward(self.run.model, self.context.shard(inputs), self.context.shard(targets),
                                    self.context, recompute="selective")

    def backward(self, step, micro=1):
        """``micro`` > 1 splits this rank's sequences into accumulated micro-batches."""
        mesh = self.mesh
        inputs, targets = batch(step)
        per_rank = GLOBAL // mesh.dims.batch
        start, size = mesh.batch_rank * per_rank, per_rank // micro
        loss = torch.zeros(())
        for index in range(micro):
            rows = slice(start + index * size, start + (index + 1) * size)
            with self.run.micro_batch(index == micro - 1):
                output = self.forward(inputs[rows], targets[rows])
                (output.loss / micro).backward()
            loss += output.loss.detach() / micro
        self.run.finish_gradients()
        dist.all_reduce(loss, group=mesh.data_group)
        return loss / mesh.dims.data

    def step(self, step):
        loss = self.backward(step)
        norm = clip_grad_norm_(self.model, TRAIN.optim.grad_clip, self.mesh.world_group)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.run.prefetch()
        solve_router_bias(self.run.moe, self.mesh.data_group)
        return loss, norm

    def state(self):
        out = {canonical(n): full(self.model, n, t, self.mesh).clone() for n, t in self.model.state_dict().items()}
        names = {id(p): n for n, p in self.model.named_parameters()}
        for parameter, values in self.optimizer.state.items():
            for key, value in values.items():
                if torch.is_tensor(value) and value.ndim:
                    name = names[id(parameter)]
                    out[f"optim.{canonical(name)}.{key}"] = full(self.model, name, value, self.mesh).clone()
        return out


def _parity_worker(rank, world, parallel, balancing, rendezvous, micro=1, model=None, cp_forward=False):
    init(rank, world, rendezvous)
    try:
        # Without balancing, the per-rank auxiliary loss is (by design) not the union's: turn it
        # off. With balancing, the solved thresholds sit exactly on some token's score, so
        # float noise flips that token's experts on later steps: compare one step only.
        cfg = tiny(quantile_balancing=balancing, router_aux_coef=0.0, **(model or {}))
        run = Run(cfg, ParallelConfig(**parallel), cp_forward)
        with torch.random.fork_rng():
            torch.manual_seed(SEED)
            reference = HybridCED(cfg)
        reference_optimizer = loose_eps(build_optimizer(reference, TRAIN, SINGLE))
        solo = [dist.new_group([r]) for r in range(world)][rank]
        # The CP forward is exact per step (loss/gradients to ~1e-6 from identical weights), but Adam amplifies
        # its different summation order in near-zero n-gram gradients: compare one step, like balancing.
        for step in range(1 if balancing or cp_forward else 2):
            loss = run.backward(step, micro)
            inputs, targets = batch(step)
            expected = reference(inputs, targets)
            expected.loss.backward()
            torch.testing.assert_close(loss, expected.loss.detach(), atol=1e-5, rtol=1e-5 if step == 0 else 1e-4)
            reference_grads = {n: p.grad for n, p in reference.named_parameters()}
            for name, parameter in run.model.named_parameters():
                assert_matches(gathered(parameter.grad), local_slice(run.model, name, reference_grads[canonical(name)]),
                               step, f"{parallel} step {step} grad {name}")
            norm = clip_grad_norm_(run.model, TRAIN.optim.grad_clip, run.mesh.world_group)
            expected_norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), TRAIN.optim.grad_clip)
            torch.testing.assert_close(norm, expected_norm, atol=1e-6, rtol=1e-5 if step == 0 else 1e-3)
            run.optimizer.step()
            run.optimizer.zero_grad(set_to_none=True)
            reference_optimizer.step()
            reference_optimizer.zero_grad(set_to_none=True)
            solve_router_bias(run.run.moe, run.mesh.data_group)
            for module in reference.modules():
                if isinstance(module, Experts):
                    update_bias(module, solo)
            reference_state = reference.state_dict()
            # The CP forward sums in another order; Adam turns that noise in near-zero n-gram gradients
            # into +-lr steps on single elements, so its updated weights compare by relative norm.
            for name, tensor in run.model.state_dict().items():
                assert_matches(gathered(tensor), local_slice(run.model, name, reference_state[canonical(name)]),
                               max(step, int(cp_forward)), f"{parallel} step {step} {name}")
        assert all(m.router_bias.abs().sum() > 0 for m in run.run.moe) == balancing
    finally:
        dist.destroy_process_group()


STRATEGIES = {
    "ddp": (2, {}),
    "fsdp": (2, {"dense": "fsdp"}),
    "fsdp_full_unshard": (2, {"dense": "fsdp", "experts": "fsdp", "reshard_after_forward": False}),
    "fsdp_step": (2, {"dense": "fsdp", "experts": "fsdp", "fsdp_impl": "step"}),
    "fsdp_step_cp": (4, {"dp_shard": 2, "cp": 2, "dense": "fsdp", "experts": "fsdp", "fsdp_impl": "step"}),
    # 6 experts over 4 ranks: padded chunks, and the last rank holds no expert rows.
    "fsdp_step_uneven": (4, {"dp_shard": 2, "cp": 2, "dense": "fsdp", "experts": "fsdp", "fsdp_impl": "step"},
                         {"num_experts": 6}),
    "hsdp": (4, {"dp_replicate": 2, "dense": "fsdp"}),
    "ep_dp": (4, {"ep": 2}),
    "ep_fsdp": (4, {"ep": 2, "dense": "fsdp", "experts": "fsdp"}),
    "tp": (2, {"tp": 2, "dense": "fsdp"}),
    "tp_fsdp_ep": (4, {"tp": 2, "ep": 2, "dense": "fsdp"}),
}


@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
def test_strategy_matches_single_process(tmp_path, strategy):
    world, parallel, *model = STRATEGIES[strategy]
    # Accumulation: FSDP keeping weights unsharded across micro-batches; DDP with replicated experts.
    micro = 2 if strategy in ("fsdp_full_unshard", "fsdp_step", "ddp") else 1
    mp.spawn(_parity_worker, args=(world, parallel, False, f"file://{tmp_path / 'pg'}", micro, *model), nprocs=world)


@pytest.mark.parametrize("parallel", [{"cp": 2}, {"dp_shard": 2, "cp": 2}])
def test_cp_forward_matches_single_process(tmp_path, parallel):
    """Stage 2 (``context.forward=cp``): each CP rank runs ``long_context.forward`` with selective
    recompute on its shard; loss, gradients, norm and updated weights match one process."""
    world = parallel.get("dp_shard", 1) * parallel["cp"]
    parallel = parallel | {"dense": "fsdp", "experts": "fsdp", "fsdp_impl": "step"}
    mp.spawn(_parity_worker, args=(world, parallel, False, f"file://{tmp_path / 'pg'}", 1, {"mtp_steps": 0}, True),
             nprocs=world)


def test_quantile_balancing_matches_single_process(tmp_path):
    mp.spawn(_parity_worker, args=(4, {"ep": 2}, True, f"file://{tmp_path / 'pg'}"), nprocs=4)


def _assert_states(a, b, exact, label):
    assert a.keys() == b.keys(), label
    for key in a:
        if exact:
            assert torch.equal(a[key], b[key]), f"{label} {key}"
        elif a[key].is_floating_point():
            # Quantile balancing puts a threshold exactly on a token's score, so another
            # summation order can flip one route: the step after a cross-mesh load is close,
            # not equal (the loaded state itself is checked bitwise).
            error = (a[key].double() - b[key].double()).norm() / b[key].double().norm().clamp_min(1e-6)
            assert error < 5e-2, f"{label} {key}: relative error {error:.2e}"


def _checkpoint_worker(rank, world, rendezvous, directory):
    init(rank, world, rendezvous)
    try:
        cfg = tiny()
        directory = Path(directory)
        # Mesh A (EP=2, DDP): one step, checkpoint (async), one more step.
        run = Run(cfg, ParallelConfig(ep=2))
        run.step(0)
        saved = run.state()
        saver = ckpt.Checkpointer(directory, run.model, run.optimizer, run.mesh, keep_last=1, milestones={1: "25pct"})
        saver.save(1, {"tokens": 1, "data": {"sequences": 4}})
        saver.wait()
        loss_a, _ = run.step(1)
        after_a = run.state()

        def resume(parallel):
            other = Run(cfg, parallel)
            materialize_state(other.optimizer)
            meta = ckpt.Checkpointer(directory, other.model, other.optimizer, other.mesh).load(ckpt.latest(directory))
            assert meta["step"] == 1 and meta["data"] == {"sequences": 4}
            return other

        # Same mesh: the resumed second step is bitwise the uninterrupted one.
        run = resume(ParallelConfig(ep=2))
        _assert_states(run.state(), saved, True, "same mesh load")
        loss_b, _ = run.step(1)
        assert torch.equal(loss_a, loss_b)
        _assert_states(run.state(), after_a, True, "same mesh step")

        # Other meshes: FSDP-sharded experts without EP, TP x FSDP, step sharding. The loaded state is the
        # same tensors; the next step matches up to float reassociation.
        for parallel in (ParallelConfig(dense="fsdp", experts="fsdp"), ParallelConfig(tp=2, dense="fsdp"),
                         ParallelConfig(dense="fsdp", experts="fsdp", fsdp_impl="step")):
            run = resume(parallel)
            _assert_states(run.state(), saved, True, f"{parallel} load")
            loss_c, _ = run.step(1)
            torch.testing.assert_close(loss_c, loss_a, atol=1e-6, rtol=2e-2)
            _assert_states(run.state(), after_a, False, f"{parallel} step")
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_checkpoint_resume_and_reshard(tmp_path):
    mp.spawn(_checkpoint_worker, args=(2, f"file://{tmp_path / 'pg'}", str(tmp_path / "ckpt")), nprocs=2)
    manifest = json.loads((tmp_path / "ckpt" / ckpt.MANIFEST).read_text())
    assert [(m["name"], m["step"]) for m in manifest["milestones"]] == [("25pct", 1)]
    meta = json.loads((tmp_path / "ckpt" / "step_00000001" / ckpt.COMPLETE).read_text())
    assert meta["parallel"]["ep"] == 2


def _balance_worker(rank, world, rendezvous):
    init(rank, world, rendezvous)
    try:
        torch.manual_seed(rank)
        experts = 16
        modules = []
        for layer in range(3):
            module = Experts(tiny(num_experts=experts, top_k=3, hidden_size=8, expert_dim=8))
            module.__class__ = ExpertParallelExperts
            module.qb_parts = [torch.randn(rank * 7 + layer + 5, experts) * 3, torch.randn(9, experts)]
            # Ties and signed zeros must resolve exactly like kthvalue.
            module.qb_parts[1][:4] = torch.tensor([0.0, -0.0, 1.5, -1.5])[:, None]
            reference = Experts(tiny(num_experts=experts, top_k=3, hidden_size=8, expert_dim=8))
            reference.qb_samples = torch.cat(module.qb_parts)
            modules.append((module, reference))
        solve_router_bias([m for m, _ in modules])
        for module, reference in modules:
            update_bias(reference)  # all-gathers every sample: the exact reference
            assert torch.equal(module.router_bias, reference.router_bias)
            assert module.qb_parts == []
    finally:
        dist.destroy_process_group()


def test_distributed_quantile_balancing_is_exact(tmp_path):
    mp.spawn(_balance_worker, args=(3, f"file://{tmp_path / 'pg'}"), nprocs=3)


def test_pretrain_config_default_is_valid():
    assert isinstance(TRAIN, PretrainConfig) and TRAIN.optim.grad_clip == 0.05


def _weight_hooks_worker(rank, world, rendezvous, parallel):
    init(rank, world, rendezvous)
    try:
        run = Run(tiny(), ParallelConfig(**parallel))
        events = []

        def on_gather(modules):
            weights = [p for m in modules for p in m.parameters(recurse=False)]
            assert weights and not any(isinstance(p, DTensor) for p in weights), "compute weights expected"
            events.append("gather")

        run.run.add_weight_hooks(on_gather, lambda: events.append("release"))
        for step in range(2):
            run.step(step)
            # Once per step (per unit with step sharding), always released before the optimizer.
            assert events[-1] == "release" and events.count("release") == step + 1
            units = len(run.run.step_sharded.units) if run.run.step_sharded else 1
            assert events.count("gather") == units * (step + 1)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("parallel", [{"dense": "fsdp", "experts": "fsdp", "fsdp_impl": "step"}, {}])
def test_weight_hooks_once_per_step(tmp_path, parallel):
    mp.spawn(_weight_hooks_worker, args=(2, f"file://{tmp_path / 'pg'}", parallel), nprocs=2)


def _uneven_checkpoint_worker(rank, world, rendezvous, directory):
    init(rank, world, rendezvous)
    try:
        # 6 experts over 4 ranks: chunks of 2, 2, 2, 0 rows (as 256 over 36 GPUs).
        cfg = tiny(num_experts=6)
        step = ParallelConfig(dense="fsdp", experts="fsdp", fsdp_impl="step")
        run = Run(cfg, step)
        run.step(0)
        saved = run.state()
        saver = ckpt.Checkpointer(directory, run.model, run.optimizer, run.mesh)
        saver.save(1, {"tokens": 1, "data": {}})
        saver.wait()
        for parallel in (step, ParallelConfig()):
            other = Run(cfg, parallel)
            materialize_state(other.optimizer)
            ckpt.Checkpointer(directory, other.model, other.optimizer, other.mesh).load(ckpt.latest(directory))
            _assert_states(other.state(), saved, True, f"{parallel} uneven load")
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_checkpoint_uneven_expert_shards(tmp_path):
    mp.spawn(_uneven_checkpoint_worker, args=(4, f"file://{tmp_path / 'pg'}", str(tmp_path / "ckpt")), nprocs=4)
