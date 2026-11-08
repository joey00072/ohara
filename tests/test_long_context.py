import math
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

from ohara.distributed import context_parallel as cp
from ohara.kernels.attention import indices_mask, select_topk
from ohara.kernels.rope import YaRN, frequencies, rope
from ohara.models.hybrid import Config, HybridCED
from ohara.models.hybrid.model import attend, select_tokens
from ohara.models.qwen38.ops import rope as qwen38_rope
from ohara.pretrain import long_context as lc


def paper_frequencies(dim, theta, s, length, alpha, beta, ramp):
    """YaRN written out per pair: HF/DeepSeek index ramp or the paper's r = L / wavelength ramp."""
    low = max(math.floor(dim * math.log(length / (beta * 2 * math.pi)) / (2 * math.log(theta))), 0)
    high = min(math.ceil(dim * math.log(length / (alpha * 2 * math.pi)) / (2 * math.log(theta))), dim - 1)
    result = []
    for i in range(dim // 2):
        omega = theta ** (-2 * i / dim)
        if ramp == "index":
            keep = 1 - min(max((i - low) / (high - low), 0), 1)
        else:
            keep = min(max((length * omega / (2 * math.pi) - alpha) / (beta - alpha), 0), 1)
        result.append((1 - keep) * omega / s + keep * omega)
    return torch.tensor(result, dtype=torch.float64)


@pytest.mark.parametrize("ramp", ["index", "ratio"])
def test_yarn_frequencies_match_reference_formula(ramp):
    scaling = YaRN(64, 4096, 1, 32, ramp)
    actual = frequencies(32, 10_000.0, scaling)
    torch.testing.assert_close(actual, paper_frequencies(32, 10_000.0, 64, 4096, 1, 32, ramp))
    base = frequencies(32, 10_000.0)
    # 16 pairs at theta 10k, L 4096: pairs 0-5 extrapolate, 12-15 interpolate by s, 6-11 ramp.
    assert scaling.correction_range(32, 10_000.0) == (5, 12)
    assert torch.equal(actual[:6], base[:6])
    if ramp == "index":
        torch.testing.assert_close(actual[12:], base[12:] / 64)
    assert ((actual[6:12] < base[6:12]) & (actual[6:12] >= base[6:12] / 64)).all()
    assert math.isclose(scaling.attention_factor, 0.1 * math.log(64) + 1)
    assert math.isclose(scaling.logit_scale, (0.1 * math.log(64) + 1) ** 2)


def test_yarn_temperature_scales_whole_logits():
    torch.manual_seed(0)
    scaling = YaRN()
    q, k = torch.randn(1, 5, 2, 128), torch.randn(1, 5, 2, 128)
    positions = torch.arange(5) + 100_000
    q, k = (rope(a, positions, 32, 1e4, scaling) for a in (q, k))
    logits = torch.einsum("bthd,bshd->bhts", q, k)
    scaled = torch.einsum("bthd,bshd->bhts", scaling.scale_query(q), k)
    # sqrt(1/t) on both q and k (paper) = (0.1 ln s + 1)^2 on the query alone, on all 128 dims.
    torch.testing.assert_close(scaled, logits * (0.1 * math.log(64) + 1) ** 2)


def test_yarn_matches_transformers():
    utils = pytest.importorskip("transformers.modeling_rope_utils")
    scaling = YaRN.from_dict({"factor": 64, "original_max_position_embeddings": 4096,
                              "beta_fast": 32, "beta_slow": 1})
    assert scaling == YaRN() and YaRN.from_dict(None) is None
    parameters = scaling.to_hf(10_000.0, 32, 128)
    config = SimpleNamespace(standardize_rope_params=lambda: None, hidden_size=1792, num_attention_heads=14,
                             head_dim=128, max_position_embeddings=262_144, rope_parameters=parameters)
    inverse, attention_factor = utils._compute_yarn_parameters(config)
    torch.testing.assert_close(frequencies(32, 10_000.0, scaling).float(), inverse.float())
    assert attention_factor == 1.0  # The temperature goes on whole queries instead.
    config.rope_parameters = parameters | {"attention_factor": None}
    del config.rope_parameters["attention_factor"]
    assert math.isclose(utils._compute_yarn_parameters(config)[1], scaling.attention_factor, rel_tol=1e-6)


def test_rope_is_a_drop_in_and_relative():
    torch.manual_seed(0)
    x = torch.randn(2, 64, 3, 16)
    positions = torch.arange(64) + 4000
    torch.testing.assert_close(rope(x, positions, 8, 10_000.0), qwen38_rope(x, positions, 8, 10_000.0),
                               atol=1e-4, rtol=0)  # qwen38 rounds FP32 angles
    assert torch.equal(rope(x, positions, 8, 10_000.0, YaRN())[..., 8:], x[..., 8:])
    q, k = torch.randn(1, 1, 1, 32), torch.randn(1, 1, 1, 32)
    dots = [(rope(q, torch.tensor([p + 37]), 32, 1e4, YaRN()) * rope(k, torch.tensor([p]), 32, 1e4, YaRN())).sum()
            for p in (0, 1000, 250_000)]
    torch.testing.assert_close(torch.stack(dots), dots[0].expand(3), atol=1e-5, rtol=1e-5)


def selection_mask(indices, length):
    rows = torch.zeros(*indices.shape[:2], length + 1, dtype=torch.bool)
    return rows.scatter_(-1, indices.long().clamp_min(-1) % (length + 1), True)[..., :length]


def small(**overrides):
    values = dict(vocab_size=300, hidden_size=64, layout="SSFSGPPGPP", encoder_layers=4, num_heads=4,
                  head_dim=16, rotary_dim=8, window=4, topk=5, ngram_dim=64, ngram_vocab=101,
                  ngram_layers=(2, 6), num_experts=8, top_k=2, expert_dim=32, backend="torch",
                  selection_chunk=8, mtp_steps=0, global_rope=True, bridge="last", residual="mhc_identity",
                  optimizer_layout="qwen", gated_norm=True, eos_token_id=0, quantile_balancing=False)
    return Config(**(values | overrides))


def _grads(model):
    return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def test_local_forward_and_selective_recompute_match_model():
    torch.manual_seed(0)
    model = HybridCED(small())
    tokens = torch.randint(1, 300, (2, 24))
    tokens[0, 7] = 0
    targets = tokens.roll(-1, 1)
    model.eval()
    torch.testing.assert_close(lc.forward(model, tokens).logits, model(tokens).logits, atol=1e-5, rtol=1e-5)
    model.train()
    expected = model(tokens, targets).loss
    expected.backward()
    reference = _grads(model)
    for recompute, offload in (("none", False), ("selective", False), ("selective", True)):
        model.zero_grad(set_to_none=True)
        loss = lc.forward(model, tokens, targets, recompute=recompute, offload=offload).loss
        torch.testing.assert_close(loss, expected, atol=1e-5, rtol=1e-5)
        loss.backward()
        actual = _grads(model)
        assert actual.keys() == reference.keys()
        for name in reference:
            torch.testing.assert_close(actual[name], reference[name], atol=1e-5, rtol=1e-4, msg=name)


def test_recipe_schedule():
    cfg = lc.LongContextConfig()
    steps = [lc.stage_steps(cfg, s) for s in cfg.stages]
    assert steps == [2861, 1907, 1907] and lc.total_steps(cfg) == sum(steps)
    assert lc.stage_at(cfg, 0) == (cfg.stages[0], 0)
    assert lc.stage_at(cfg, steps[0]) == (cfg.stages[1], 0)
    assert lc.stage_at(cfg, 10**6)[0] is cfg.stages[-1]
    rates = [lc.lr_multiplier(cfg, s) for s in range(lc.total_steps(cfg))]
    assert math.isclose(rates[0], 0.001) and math.isclose(rates[99], 0.1) and math.isclose(rates[3000], 0.1)
    decay = round(0.3 * steps[-1])
    assert math.isclose(rates[-decay - 1], 0.1) and rates[-1] == 0.0
    assert all(a >= b for a, b in zip(rates[100:], rates[101:]))
    layout = lc.batch_layout(cfg, cfg.stages[2], world=40)
    assert (layout.cp, layout.sequences, layout.data_ranks, layout.accumulation) == (4, 40, 10, 4)
    assert lc.batch_layout(cfg, cfg.stages[0], world=1).accumulation == 320
    with pytest.raises(ValueError):
        lc.batch_layout(cfg, cfg.stages[1], world=6, cp=4)


def _init(rank, world, rendezvous, device_type="cpu"):
    torch.set_num_threads(1)
    if device_type == "cuda":
        torch.cuda.set_device(rank)
        torch.set_default_device(f"cuda:{rank}")
    dist.init_process_group("nccl" if device_type == "cuda" else "gloo", rank=rank, world_size=world,
                            init_method=rendezvous, timeout=timedelta(seconds=600))


def _primitives(rank, world, rendezvous, device_type="cpu", dtype=torch.float32, backend="torch"):
    _init(rank, world, rendezvous, device_type)
    try:
        # CP over the inner mesh dim when the world is even (dp x cp), the whole world otherwise.
        shape, names = ((world // 2, 2), ("dp", "cp")) if world == 4 else ((world,), ("cp",))
        mesh = init_device_mesh(device_type, shape, mesh_dim_names=names)
        context = cp.ContextParallel.from_mesh(mesh)
        assert context.size == shape[-1]

        def close(actual, expected, name):
            if dtype == torch.float32:
                torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5, msg=name)
            else:  # BF16 kernels vs the FP32 reference on the same inputs.
                error = ((actual.float() - expected).norm() / expected.norm()).item()
                assert error <= 1e-2, (name, error)
        torch.manual_seed(0)
        size, dim = context.size, 16 if device_type == "cpu" else 64
        length, window, topk = 12 * size, 5, 7
        q, weights = (torch.randn(2, length, 4, dim, dtype=dtype) for _ in range(2))
        k, v = (torch.randn(2, length, 1, dim, dtype=dtype) for _ in range(2))
        positions = torch.arange(length)
        local = context.shard(positions, 0)
        assert torch.equal(context.local_positions(length // size), local)

        # Contiguous <-> balanced half-shard exchange round-trips, with matching positions.
        half = length // (2 * size)
        expected_positions = torch.cat([torch.arange(half) + p * half for p in (context.rank, 2 * size - 1 - context.rank)])
        assert torch.equal(context.balanced_positions(length // size), expected_positions)
        assert torch.equal(context.balance(context.shard(positions[None]))[0], expected_positions)
        assert torch.equal(context.unbalance(context.balance(context.shard(q))), context.shard(q))

        selection = select_tokens(q.float(), k.float(), positions, window=window, topk=topk, chunk=16)
        full_indices = select_topk(q, k, window, topk)
        dense_window = (positions[:, None] - positions[None] >= 0) & (positions[:, None] - positions[None] < window)
        cases = {
            "window": (lambda q, k, v: attend(q, k, v, mask=dense_window),
                       lambda q, k, v: context.window_attention(q, k, v, window, backend)),
            "global": (lambda q, k, v: attend(q, k, v, causal=True),
                       lambda q, k, v: context.causal_attention(q, *context.gather_kv(k, v), backend=backend)),
            "sparse": (lambda q, k, v: attend(q, k, v, mask=indices_mask(full_indices, window)[:, None]),
                       lambda q, k, v: context.sparse_attention(q, *context.gather_kv(k, v),
                                                                context.shard(full_indices), window, backend)),
        }
        for name, (reference, sharded) in cases.items():
            tensors = [t.detach().float().requires_grad_() for t in (q, k, v)]
            expected = reference(*tensors)
            (expected * weights.float()).sum().backward()
            pieces = [context.shard(t.detach()).requires_grad_() for t in (q, k, v)]
            actual = sharded(*pieces)
            close(actual, context.shard(expected), name)
            (actual * context.shard(weights)).sum().backward()
            for full, piece in zip(tensors, pieces):
                close(piece.grad, context.shard(full.grad), name)

        # Selection inside balanced global attention (from the attention LSE) vs the dense oracle.
        if dtype == torch.float32:
            mask = (local[:, None] - positions[None] >= 0) & (local[:, None] - positions[None] < window)
            _, chosen = context.causal_attention(context.shard(q), k, v, (window, topk), backend)
            assert torch.equal(selection_mask(chosen, length) | mask, context.shard(selection))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 3, 4])
def test_cp_primitives_match_single_process(tmp_path, world):
    mp.spawn(_primitives, args=(world, f"file://{tmp_path / 'cp'}"), nprocs=world)


def _model(rank, world, rendezvous, device_type="cpu"):
    _init(rank, world, rendezvous, device_type)
    try:
        context = cp.ContextParallel(dist.group.WORLD)
        torch.manual_seed(0)
        model = HybridCED(small())
        length = 12 * world
        tokens = torch.randint(1, 300, (2, length))
        # EOS on both sides of a rank boundary exercises the n-gram history halo.
        tokens[0, 11], tokens[1, 12] = 0, 0
        targets = tokens.roll(-1, 1)
        targets[0, 3] = -1
        local_tokens, local_targets = context.shard(tokens), context.shard(targets)
        model.eval()
        torch.testing.assert_close(lc.forward(model, local_tokens, context=context).logits,
                                   context.shard(model(tokens).logits), atol=1e-5, rtol=1e-5)
        scaling = YaRN(factor=8, original_length=8)
        torch.testing.assert_close(lc.forward(model, local_tokens, context=context, scaling=scaling).logits,
                                   context.shard(lc.forward(model, tokens, scaling=scaling).logits),
                                   atol=1e-5, rtol=1e-5)
        model.train()
        expected = model(tokens, targets).loss
        expected.backward()
        reference = _grads(model)
        for recompute in ("none", "selective"):
            model.zero_grad(set_to_none=True)
            loss = lc.forward(model, local_tokens, local_targets, context, recompute=recompute).loss
            loss.backward()
            mean = loss.detach().clone()
            dist.all_reduce(mean)
            torch.testing.assert_close(mean / world, expected, atol=1e-5, rtol=1e-5)
            cp.synchronize_gradients(model, context)
            for name, p in model.named_parameters():
                if name in reference:
                    torch.testing.assert_close(p.grad, reference[name], atol=1e-5, rtol=1e-4, msg=name)
                else:
                    assert p.grad is None or not p.grad.any(), name
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 3])
def test_cp_hybrid_forward_backward_matches_single_process(tmp_path, world):
    mp.spawn(_model, args=(world, f"file://{tmp_path / 'cp'}"), nprocs=world)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA GPUs")
def test_cp_cuda_nccl(tmp_path):
    mp.spawn(_primitives, args=(2, f"file://{tmp_path / 'p'}", "cuda"), nprocs=2)
    mp.spawn(_primitives, args=(2, f"file://{tmp_path / 'b'}", "cuda", torch.bfloat16, "auto"), nprocs=2)
    mp.spawn(_model, args=(2, f"file://{tmp_path / 'm'}", "cuda"), nprocs=2)


def test_selective_recompute_counts_routing_once():
    """The backward replay of the MoE block must not add a second copy of the routing statistics."""
    torch.manual_seed(0)
    counts, samples = [], []
    for recompute in ("none", "selective"):
        model = HybridCED(small(quantile_balancing=True))
        model.train()
        tokens = torch.randint(1, 300, (2, 17))
        out = lc.forward(model, tokens[:, :-1], tokens[:, 1:], recompute=recompute)
        out.loss.backward()
        experts = [m for m in model.modules() if hasattr(m, "expert_counts")]
        counts.append([m.expert_counts.clone() for m in experts])
        samples.append([m.qb_samples.size(0) for m in experts])
        torch.manual_seed(0)
    assert samples[0] == samples[1] and all(n > 0 for n in samples[0])
    for a, b in zip(*counts):
        assert torch.equal(a, b)


def test_lr_scale_scales_the_whole_schedule():
    from ohara.pretrain.config import load_config
    from ohara.pretrain.train import lr_schedule

    base = lr_schedule(load_config(overrides=["schedule.warmup_steps=10", "schedule.decay_fraction=0.25"]), 100)
    scaled = lr_schedule(load_config(overrides=["schedule.warmup_steps=10", "schedule.decay_fraction=0.25",
                                                "schedule.lr_scale=0.05"]), 100)
    for step in (1, 5, 10, 50, 80, 99, 100):
        assert math.isclose(scaled(step), 0.05 * base(step), rel_tol=1e-12, abs_tol=1e-15)
    assert math.isclose(scaled(50), 0.05)
