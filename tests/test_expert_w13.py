"""The interleaved gate/up expert layout (``expert_layout="w13"``) against the split layout."""

import copy

import pytest
import torch
from safetensors.torch import load_file

from ohara.models.hybrid import Config, HybridCED
from ohara.modules.moe_grouped import GroupedMoE, convert_expert_layout, interleave_gate_up, split_gate_up
from ohara.optim import MuonAdamW
from ohara.optimizer import build_muon_adamw
from ohara.pretrain.export import convert_experts, export_hf, load_hf, model_state_from_checkpoint


def tiny(**overrides):
    values = dict(vocab_size=300, hidden_size=64, layout="SSSFGPPP", encoder_layers=4, num_heads=2,
                  head_dim=32, window=8, topk=6, ngram_dim=64, ngram_vocab=101, num_experts=8, top_k=2,
                  expert_dim=32, backend="torch", selection_chunk=16, residual="mhc_identity",
                  quantile_balancing=True, ngram_layers=(2, 6), mtp_steps=1, eos_token_id=0)
    return Config(**(values | overrides))


def pair(seed=0, **overrides):
    """A split model and a w13 model with the same weights."""
    torch.manual_seed(seed)
    split = HybridCED(tiny(**overrides))
    w13 = HybridCED(tiny(expert_layout="w13", **overrides))
    w13.load_state_dict(split.state_dict())
    for module in split.modules():
        if isinstance(module, GroupedMoE):
            module.w_down.data.normal_(0, 0.05)  # nonzero expert outputs (and gate/up gradients)
    w13.load_state_dict(split.state_dict())
    return split, w13


def experts(model):
    return [m for m in model.modules() if isinstance(m, GroupedMoE)]


def test_layout_parameters_views_and_counts():
    split, w13 = pair()
    a, b = experts(split)[0], experts(w13)[0]
    assert "w13" in dict(b.named_parameters()) and "w_gate" not in dict(b.named_parameters())
    assert not hasattr(b, "gate_up_cache") and hasattr(a, "gate_up_cache")
    assert torch.equal(a.w_gate, b.w_gate) and torch.equal(a.w_up, b.w_up)
    assert b.w_gate.data_ptr() == b.w13.data_ptr()  # a view, not a copy
    assert split.num_scaling_params() == w13.num_scaling_params()
    assert split.estimate_flops(64) == w13.estimate_flops(64)
    roles = w13.optimizer_roles()
    assert [(p, k) for p, k in roles["interleave"]] == [(m.w13, 2) for m in experts(w13)]
    assert len(roles["stacked_matrix"]) == 2 * len(experts(w13))


def test_init_distribution_matches_split():
    torch.manual_seed(0)
    a = GroupedMoE(256, 128, num_experts=16)
    b = GroupedMoE(256, 128, num_experts=16, expert_layout="w13")
    bound = 0.4 * 3**0.5 * 256**-0.5
    for x, y in ((a.w_gate, b.w_gate), (a.w_up, b.w_up)):
        assert y.abs().max() <= bound and y.abs().max() > 0.99 * bound
        assert abs(x.std().item() - y.std().item()) < 0.01 * x.std().item()
    assert not b.w_down.any()
    model = HybridCED(tiny(expert_layout="w13"))
    std = torch.cat([m.w13.flatten() for m in experts(model)]).std().item()
    assert abs(std - 0.02) < 0.001


def test_forward_backward_identical_between_layouts():
    split, w13 = pair()
    split.train(), w13.train()
    tokens = torch.randint(0, 300, (2, 33), generator=torch.Generator().manual_seed(1))
    outputs = [model(tokens[:, :-1], targets=tokens[:, 1:]) for model in (split, w13)]
    assert torch.equal(outputs[0].loss, outputs[1].loss)
    for output in outputs:
        output.loss.backward()
    grads = dict(split.named_parameters())
    for name, parameter in w13.named_parameters():
        if name.endswith(".w13"):
            stem = name[:-3]
            expected = interleave_gate_up(grads[stem + "w_gate"].grad, grads[stem + "w_up"].grad)
        else:
            expected = grads[name].grad
        assert torch.equal(parameter.grad, expected), name


def test_grouped_moe_reference_and_padded_paths():
    torch.manual_seed(0)
    a = GroupedMoE(32, 16, num_experts=8, num_experts_per_tok=2)
    b = GroupedMoE(32, 16, num_experts=8, num_experts_per_tok=2, expert_layout="w13")
    a.w_down.data.normal_(0, 0.1)
    b.load_state_dict(a.state_dict())
    x = torch.randn(40, 32)
    indices, weights, _, _ = a._route(x)
    for name in ("_dispatch_reference", "_dispatch_padded"):
        ya, yb = getattr(a, name)(x, indices, weights), getattr(b, name)(x, indices, weights)
        assert torch.equal(ya, yb), name
        ga = torch.autograd.grad(ya.square().sum(), (a.w_gate, a.w_up))
        (gb,) = torch.autograd.grad(yb.square().sum(), (b.w13,))
        assert torch.equal(gb, interleave_gate_up(*ga)), name


def test_checkpoints_convert_both_ways():
    split, w13 = pair()
    state = split.state_dict()
    assert all(not k.endswith(".w13") for k in state)
    assert any(k.endswith(".w13") for k in w13.state_dict())
    back = copy.deepcopy(split)
    for p in experts(back):
        p.w_gate.data.zero_()
    back.load_state_dict(w13.state_dict())  # w13 -> split
    for x, y in zip(experts(back), experts(split)):
        assert torch.equal(x.w_gate, y.w_gate) and torch.equal(x.w_up, y.w_up)
    gate, up = torch.randn(2, 3, 4), torch.randn(2, 3, 4)
    fused = interleave_gate_up(gate, up)
    assert torch.equal(fused[..., 2], gate[..., 1]) and torch.equal(fused[..., 3], up[..., 1])
    assert all(torch.equal(a, b) for a, b in zip(split_gate_up(fused), (gate, up)))
    converted = convert_expert_layout({"m.w_gate": gate, "m.w_up": up, "x": gate}, "w13", "m.")
    assert set(converted) == {"m.w13", "x"} and torch.equal(converted["m.w13"], fused)


@pytest.mark.parametrize("scale", ["nanochat", "moonlight"])
@pytest.mark.parametrize("shape", [(3, 24, 8), (3, 8, 24)])
def test_interleaved_muon_matches_split_stacks(scale, shape):
    torch.manual_seed(0)
    gate, up = torch.randn(shape), torch.randn(shape)
    split = [torch.nn.Parameter(gate.clone()), torch.nn.Parameter(up.clone())]
    fused = torch.nn.Parameter(interleave_gate_up(gate, up))
    group = dict(kind="muon", lr=0.02, initial_lr=0.02, lr_scale=1.0, momentum=0.9, beta2=0.95, ns_steps=5,
                 weight_decay=0.1, update_scale=scale)
    a = MuonAdamW([dict(group, name="g", params=[split[0]]), dict(group, name="u", params=[split[1]])])
    b = MuonAdamW([dict(group, name="w13", params=[fused], interleave=2)])
    for step in range(3):
        g, u = torch.randn(shape), torch.randn(shape)
        split[0].grad, split[1].grad, fused.grad = g, u, interleave_gate_up(g, u)
        a.step(), b.step()
        assert torch.equal(fused.data, interleave_gate_up(split[0].data, split[1].data)), step
    second = b.state[fused]["second_momentum_buffer"]
    expected = [a.state[p]["second_momentum_buffer"] for p in split]
    assert torch.equal(second, torch.cat(expected, 1) if second.size(-1) == 1 else torch.stack(expected, 1).squeeze(2))
    with pytest.raises(ValueError):
        MuonAdamW([dict(group, name="x", params=[torch.nn.Parameter(torch.randn(2, 4, 5))], interleave=2)])
    empty = torch.nn.Parameter(torch.empty(0, *shape[1:-1], 2 * shape[-1]))  # an uneven FSDP shard
    empty.grad = torch.empty_like(empty)
    MuonAdamW([dict(group, name="e", params=[empty], interleave=2)]).step()


def test_optimizer_step_identical_between_layouts():
    split, w13 = pair()
    options = dict(muon_update_scale="moonlight", weight_decay=0.1)
    optimizers = [build_muon_adamw(model, **options) for model in (split, w13)]
    names = [g["name"] for g in optimizers[1].param_groups]
    assert any(g.get("interleave") == 2 for g in optimizers[1].param_groups), names
    tokens = torch.randint(0, 300, (2, 33), generator=torch.Generator().manual_seed(2))
    for _ in range(2):
        for model, optimizer in zip((split, w13), optimizers):
            model(tokens[:, :-1], targets=tokens[:, 1:]).loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    reference = convert_experts(split.state_dict(), "w13")
    for name, value in w13.state_dict().items():
        assert torch.equal(value, reference[name]), name


def test_export_writes_split_and_loads_either_layout(tmp_path):
    split, w13 = pair()
    w13.eval()
    out = export_hf(w13.state_dict(), w13.config, tmp_path / "w13", dtype=None)
    loaded = load_hf(out)
    assert loaded.config.expert_layout == "w13"
    stored = {k: v for f in out.glob("*.safetensors") for k, v in load_file(f).items()}
    assert not any(k.endswith(".w13") for k in stored) and any(k.endswith(".w_gate") for k in stored)
    tokens = torch.randint(0, 300, (2, 24))
    with torch.no_grad():
        assert torch.equal(w13(tokens).logits, loaded(tokens).logits)
        assert torch.equal(split.eval()(tokens).logits, loaded(tokens).logits)
    # A torch checkpoint of one layout read for a config of the other.
    torch.save({"model": w13.state_dict()}, tmp_path / "ckpt.pt")
    state = model_state_from_checkpoint(tmp_path / "ckpt.pt", split.config)
    assert torch.equal(state["layers.0.experts.w_up"], split.layers[0].experts.w_up)


def test_dcp_checkpoint_loads_into_other_layout(tmp_path):
    import torch.distributed.checkpoint as dcp

    split, w13 = pair()
    dcp.save({"model": split.state_dict()}, checkpoint_id=str(tmp_path / "split"), no_dist=True)
    state = model_state_from_checkpoint(tmp_path / "split", w13.config)
    assert torch.equal(state["layers.0.experts.w13"], w13.layers[0].experts.w13)
    dcp.save({"model": w13.state_dict()}, checkpoint_id=str(tmp_path / "w13"), no_dist=True)
    state = model_state_from_checkpoint(tmp_path / "w13", split.config)
    assert torch.equal(state["layers.0.experts.w_gate"], split.layers[0].experts.w_gate)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA routed-experts kernels")
def test_cuda_routed_path_matches_split():
    split, w13 = pair(backend="auto")
    split, w13 = split.cuda(), w13.cuda()
    a, b = experts(split)[0], experts(w13)[0]
    x = torch.randn(64, 64, device="cuda", requires_grad=True)
    indices, weights, _, _ = a._route(x)
    with torch.autocast("cuda", torch.bfloat16):
        ya = a.routed(x, indices, weights)
        yb = b.routed(x, indices, weights)
    assert torch.equal(ya, yb)
    ga = torch.autograd.grad(ya.float().square().sum(), (a.w_gate, a.w_up, a.w_down))
    gb = torch.autograd.grad(yb.float().square().sum(), (b.w13, b.w_down))
    assert torch.equal(gb[0], interleave_gate_up(ga[0], ga[1])) and torch.equal(gb[1], ga[2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiled bf16 Muon on CUDA")
def test_compiled_cuda_interleaved_muon_matches_split():
    torch.manual_seed(0)
    shape = (4, 64, 16)
    gate, up = torch.randn(shape, device="cuda"), torch.randn(shape, device="cuda")
    split = [torch.nn.Parameter(gate.clone()), torch.nn.Parameter(up.clone())]
    fused = torch.nn.Parameter(interleave_gate_up(gate, up))
    group = dict(kind="muon", lr=0.02, initial_lr=0.02, lr_scale=1.0, momentum=0.9, beta2=0.95, ns_steps=5,
                 weight_decay=0.1, update_scale="moonlight")
    a = MuonAdamW([dict(group, name="g", params=[split[0]]), dict(group, name="u", params=[split[1]])], compile=True)
    b = MuonAdamW([dict(group, name="w13", params=[fused], interleave=2)], compile=True)
    for _ in range(3):
        g, u = torch.randn(shape, device="cuda"), torch.randn(shape, device="cuda")
        split[0].grad, split[1].grad, fused.grad = g, u, interleave_gate_up(g, u)
        a.step(), b.step()
    # bf16 Newton-Schulz: fusion-order ulps in the compiled reductions get rounded differently. Each
    # step moves a weight by ~lr * 0.2 * sqrt(64) = 0.03; bf16 resolution of that is ~1e-4.
    torch.testing.assert_close(fused.data, interleave_gate_up(split[0].data, split[1].data), rtol=0, atol=2e-4)
