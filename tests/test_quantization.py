import math
import os
import types

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.multiprocessing as mp
from torch import nn

from examples.arch_search import VARIANTS, hybrid_config
from ohara.models.hybrid import HybridCED
from ohara.models.qwen38.model import Experts
from ohara.optimizer import build_muon_adamw
from ohara.quantization import fp4, fp8, recipes
from ohara.quantization import QuantLinear, apply_recipe, sqnr

SM100 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10
SM100_FUSED = SM100 and torch.cuda.get_device_capability()[0] == 10


def small_model(depth=4, **overrides):
    cfg = hybrid_config(depth, VARIANTS["final_v2"] | {"optimizer_layout": "qwen", "gated_norm": True,
                                                       "num_experts": 16, "top_k": 4, "expert_dim": 128,
                                                       "ngram_vocab": 1_001} | overrides,
                        backend="torch")
    return HybridCED(cfg)


def experts_module(dim=128, hidden=128, experts=8, k=2):
    cfg = types.SimpleNamespace(hidden_size=dim, expert_dim=hidden, num_experts=experts, top_k=k,
                                quantile_balancing=False, backend="torch")
    module = Experts(cfg)
    for w in (module.w_gate, module.w_up, module.w_down):
        nn.init.normal_(w, std=0.1)
    return module


def test_fits_and_resolve_follow_block_alignment():
    assert recipes.resolve("nvfp4", 1792, 896, grouped=True) == "nvfp4"
    assert recipes.resolve("nvfp4", 448, 1792, grouped=True) == "bf16"  # expert down projection at width 448
    assert recipes.resolve("mxfp8", 448, 1792, grouped=True) == "bf16"
    assert recipes.resolve("mxfp8", 448, 1792) == "mxfp8"  # dense MXFP8 needs only 32-blocks
    assert recipes.resolve("nvfp4", 448, 1792) == "mxfp8"
    assert recipes.resolve("fp8", 1792, 256) == "fp8"
    assert recipes.resolve("fp8", 1792, 256, grouped=True) == "bf16"
    assert recipes.resolve("mxfp8", 1800, 512) == "bf16"
    with pytest.raises(ValueError):
        recipes.Recipe(experts="fp6")
    assert {"bf16", "fp8_dense", "mxfp8_dense", "mxfp8_experts", "nvfp4_experts"} <= set(recipes.RECIPES)


@pytest.mark.parametrize("scaling,floor", [("tensorwise", 20), ("rowwise", 22), ("mxfp8", 28)])
def test_fp8_linear_emulated_close_to_bf16(scaling, floor):
    torch.manual_seed(0)
    x = torch.randn(100, 256).mul_(torch.logspace(-2, 1, 256)).requires_grad_()  # 100 rows: padded to 32
    w = torch.randn(64, 256, requires_grad=True)
    grad = torch.randn(100, 64)
    outs = []
    for fn in (lambda: recipes.linear(x, w, "bf16"), lambda: fp8.linear(x, w, scaling)):
        y = fn()
        y.backward(grad.to(y.dtype))
        outs.append((y, x.grad, w.grad))
        x.grad = w.grad = None
    for ref, approx in zip(*outs):
        assert ref.shape == approx.shape
        assert floor < sqnr(ref, approx) < 60  # really quantized, and close
    data, scale = fp8.quantize(torch.zeros(4, 64), "mxfp8")
    assert data.float().abs().sum() == 0 and torch.isfinite(scale).all()


def test_nvfp4_emulation_rounds_to_e2m1():
    x = torch.randn(8, 64)
    q = fp4.fake_quantize(x)
    assert 9 < sqnr(x, q) < 25
    block = q.reshape(8, 4, 16)
    ratios = block / block.abs().amax(-1, keepdim=True) * 6
    grid = torch.tensor(fp4._E2M1_GRID)
    assert torch.allclose(ratios.abs().unsqueeze(-1).sub(grid).abs().amin(-1), torch.zeros(()), atol=0.05)


def test_mx_scale_layout_is_a_padded_permutation():
    scales = torch.arange(1, 130 * 6 + 1, dtype=torch.float32).view(130, 6)
    blocked = fp8._blocked(scales)
    assert blocked.numel() == 256 * 8
    assert sorted(blocked[blocked > 0].tolist()) == scales.flatten().tolist()
    assert blocked[:16].tolist() == [1, 2, 3, 4, 193, 194, 195, 196, 385, 386, 387, 388, 577, 578, 579, 580]


def test_apply_recipe_leaves_parameters_and_sensitive_modules_alone():
    model = small_model()
    before = dict(model.named_parameters())
    recipe = recipes.Recipe(experts="mxfp8", shared="nvfp4", attention="fp8")
    plan = apply_recipe(model, recipe)
    assert dict(model.named_parameters()) == before  # same Parameter objects
    assert type(model.lm_head) is nn.Linear and type(model.embedding) is nn.Embedding
    for module in model.modules():
        if isinstance(module, Experts):
            assert type(module.router) is not QuantLinear
            assert type(module.shared_output_gate) is nn.Linear
            assert module.shared_up.fmt == "nvfp4"
    layer = model.layers[0]
    assert layer.attention.q.fmt == "fp8" and layer.attention.output.fmt == "fp8"
    assert type(layer.attention.kv) is nn.Linear  # attention_kv stays BF16 in this recipe
    assert all(type(m) is nn.Linear for m in layer.attention_mixer.modules() if isinstance(m, nn.Linear))
    assert recipes.summarize(plan)["mxfp8/mxfp8"] == len(model.layers)
    roles = model.optimizer_roles()  # still finds every matrix, by identity
    assert any(p is layer.attention.q.weight for p in roles["head_matrix"])
    build_muon_adamw(model, matrix_learning_rate=0.02, embedding_learning_rate=0.3,
                     unembedding_learning_rate=0.008, scalar_learning_rate=0.5, weight_decay=0.0)
    # Re-applying replaces the recipe, BF16 restores the plain modules.
    apply_recipe(model, "bf16")
    assert type(layer.attention.q) is nn.Linear and "_dispatch_grouped" not in vars(layer.experts)


def test_keep_last_layers_stay_bf16():
    model = small_model(mtp_steps=1)
    plan = apply_recipe(model, recipes.Recipe(experts="mxfp8", keep_last=0.25))
    assert plan["layers.2.experts"] == "mxfp8/mxfp8" and plan["layers.3.experts"] == "bf16/bf16"
    assert plan["mtp.experts"] == "bf16/bf16"
    assert "_dispatch_grouped" in vars(model.layers[2].experts)
    assert "_dispatch_grouped" not in vars(model.layers[3].experts)


def test_model_forward_backward_with_emulated_dense_formats():
    torch.manual_seed(0)
    model = small_model()
    tokens = torch.randint(0, model.config.vocab_size, (2, 64))
    reference = model(tokens, tokens).loss
    apply_recipe(model, "fp8_dense")
    loss = model(tokens, tokens).loss
    loss.backward()
    assert abs(loss.item() - reference.item()) < 0.05
    assert model.layers[0].attention.q.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("align", [1, 32])
def test_padded_dispatch_matches_reference(monkeypatch, align):
    torch.manual_seed(0)
    moe = experts_module(hidden=64)
    monkeypatch.setitem(recipes.GROUP_ALIGN, "bf16", align)
    moe.quant_formats, moe.quant_wgrad_hp = ("bf16", "bf16"), False
    x = torch.randn(37, moe.dim)
    indices = torch.stack([torch.randperm(moe.num_experts)[:moe.num_experts_per_tok] for _ in range(37)])
    indices[:, 0] = 0  # skew, and leave expert 7 rarely or never used
    weights = torch.rand(37, moe.num_experts_per_tok).softmax(-1)
    results = []
    for fn in (moe._dispatch_reference, lambda *a: recipes.dispatch(moe, *a)):
        x_ = x.clone().requires_grad_()
        out = fn(x_, indices, weights)
        out.square().sum().backward()
        results.append((out, [x_.grad] + [w.grad.clone() for w in (moe.w_gate, moe.w_up, moe.w_down)]))
        moe.zero_grad()
    (ref, ref_grads), (out, grads) = results
    assert sqnr(ref, out) > 35  # reference FP32, dispatch BF16
    for a, b in zip(ref_grads, grads):
        assert sqnr(a, b) > 30


def _distributed_worker(rank, world, rendezvous):
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

    from ohara.distributed.expert_parallel import shard_experts

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
    try:
        mesh = dist.device_mesh.init_device_mesh("cpu", (world,))
        torch.manual_seed(0)
        mlp = nn.Sequential(nn.Linear(64, 128, bias=False), nn.Linear(128, 64, bias=False))
        x = torch.randn(48, 64)
        apply_fmt = lambda m: [recipes._convert_linear(c, "mxfp8", False) for c in m]  # noqa: E731
        apply_fmt(mlp)
        ref = mlp(x)
        ref.square().sum().backward()
        ref_grads = [p.grad.clone() for p in mlp.parameters()]

        # TP: colwise then rowwise; quantized GEMMs on the local shards.
        tp = nn.Sequential(nn.Linear(64, 128, bias=False), nn.Linear(128, 64, bias=False))
        tp.load_state_dict(mlp.state_dict())
        apply_fmt(tp)
        parallelize_module(tp, mesh, {"0": ColwiseParallel(), "1": RowwiseParallel()})
        assert type(tp[0]) is QuantLinear and isinstance(tp[0].weight, DTensor)
        out = tp(x)
        out.square().sum().backward()
        # Each rank's local blocks see different amax: compare at quantization resolution.
        assert sqnr(ref, out) > 25
        for p, g in zip(tp.parameters(), ref_grads):
            assert sqnr(g, p.grad.full_tensor()) > 20

        # FSDP2: the forward quantizes the all-gathered weight, so it equals the unsharded run.
        fsdp = nn.Sequential(nn.Linear(64, 128, bias=False), nn.Linear(128, 64, bias=False))
        fsdp.load_state_dict(mlp.state_dict())
        apply_fmt(fsdp)
        for layer in fsdp:
            fully_shard(layer, mesh=mesh)
        fully_shard(fsdp, mesh=mesh)
        out = fsdp(x)
        torch.testing.assert_close(out, ref)
        out.square().sum().backward()
        for p, g in zip(fsdp.parameters(), ref_grads):
            torch.testing.assert_close(p.grad.full_tensor(), g, rtol=1e-5, atol=1e-5)  # mean of equal grads

        # EP: the quantized local-expert override survives shard_experts.
        torch.manual_seed(1)
        dense = experts_module()
        tokens = torch.randn(1, 24, dense.dim)  # same tokens on every rank
        expected = dense(tokens)[0]
        sharded = experts_module()
        sharded.load_state_dict(dense.state_dict())
        apply_recipe(sharded, "mxfp8_experts")
        shard_experts(sharded, rank, world, dist.group.WORLD)
        assert "_local" in vars(sharded) and sharded.quant_formats == ("mxfp8", "mxfp8")
        assert sqnr(expected, sharded(tokens)[0]) > 35
    finally:
        dist.destroy_process_group()


def test_tensor_parallel_fsdp_and_expert_parallel_gloo(tmp_path):
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    mp.spawn(_distributed_worker, args=(2, f"file://{tmp_path / 'pg'}"), nprocs=2)


def test_sqnr():
    x = torch.randn(1000)
    assert sqnr(x, x) == math.inf
    assert 19 < sqnr(x, x + 0.1 * torch.randn(1000)) < 21


def test_mx_quantize_matches_block_quantizer_and_swizzle_matches_layout():
    from ohara.kernels.moe_fp8 import mx_dequantize, mx_quantize, swizzle

    torch.manual_seed(0)
    x = torch.randn(200, 256).mul_(torch.logspace(-3, 2, 256))
    data, exponents = mx_quantize(x)
    ref, scale = fp8.quantize(x, "mxfp8")
    assert torch.equal(data.view(torch.uint8), ref.view(torch.uint8))
    assert torch.equal(torch.exp2(exponents.float() - 127), scale)
    assert sqnr(x, mx_dequantize(data, exponents)) > 28
    assert torch.equal(swizzle(exponents), fp8._blocked(exponents))
    stacked = torch.stack([exponents, exponents.flip(0)])
    assert torch.equal(swizzle(stacked)[1], fp8._blocked(exponents.flip(0)))


def test_gather_quantize_places_scales_at_group_offsets():
    from ohara.kernels import moe_fp8

    torch.manual_seed(0)
    x = torch.randn(10, 64, dtype=torch.bfloat16)
    src = torch.tensor([3, 1, 4, 1, 5, 9, 2, 6], dtype=torch.int32)
    srow = torch.tensor([0, 1, 2, 128, 129, 256, 257, 258], dtype=torch.int32)
    rows, q, scales = torch.ops.ohara.moe_gather_quantize(x, src, srow, 384)
    xq, xe = moe_fp8.mx_quantize(x)
    assert torch.equal(rows, x[src.long()])
    assert torch.equal(q.view(torch.uint8), xq.view(torch.uint8)[src.long()])
    dense = torch.zeros(384, 2, dtype=torch.uint8)
    dense[srow.long()] = xe[src.long()]
    assert torch.equal(scales.view(-1), moe_fp8.swizzle(dense))


def test_cached_weights_refresh_only_when_weights_change():
    from ohara.quantization import cache

    torch.manual_seed(0)
    model = small_model()
    plan = apply_recipe(model, "fp8_attention")
    assert "model.layers.0.attention.q" not in plan and plan["layers.0.attention.q"] == "fp8_cached"
    q = model.layers[0].attention.q
    builds = []
    build = q._fp8_build
    q._fp8_build = lambda w: builds.append(1) or build(w)
    tokens = torch.randint(0, model.config.vocab_size, (2, 64))
    model(tokens, tokens).loss.backward()
    model(tokens, tokens).loss.backward()
    assert len(builds) == 1  # micro-batches share one copy
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    optimizer.step()
    copy = q.fp8_weights[0]
    model(tokens, tokens)
    assert len(builds) == 2 and q.fp8_weights[0] is copy  # refreshed in place after the step
    with torch.no_grad():
        q.weight.mul_(2)
    model(tokens, tokens)
    assert len(builds) == 3
    cache.invalidate()
    model(tokens, tokens)
    assert len(builds) == 4


def test_cached_tensorwise_linear_close_to_bf16_and_grads_flow():
    torch.manual_seed(0)
    x = torch.randn(64, 256, requires_grad=True)
    w = torch.randn(128, 256, requires_grad=True)
    y = fp8.cached_linear(x, w, fp8.quantize_weight(w, "fp8"), "fp8")
    y.backward(torch.ones_like(y))
    assert sqnr(x.detach() @ w.detach().T, y) > 20
    assert sqnr(torch.ones(64, 128).T @ x.detach(), w.grad) > 40  # BF16 wgrad
    assert sqnr(torch.ones(64, 128) @ w.detach(), x.grad) > 20


def test_block_hook_runs_after_foreign_pre_hooks():
    from ohara.quantization import cache

    model = small_model()
    apply_recipe(model, "fp8_attention")
    order = []
    block = model.layers[1]
    block.register_forward_pre_hook(lambda *_: order.append("gather"))
    q = block.attention.q
    refresh = cache.refresh
    try:
        cache.refresh = lambda m: (order.append("quantize") if m is q else None) or refresh(m)
        tokens = torch.randint(0, model.config.vocab_size, (1, 32))
        model(tokens, tokens)
    finally:
        cache.refresh = refresh
    assert order.index("gather") < order.index("quantize")


@pytest.mark.skipif(not SM100, reason="needs an SM100 GPU")
@pytest.mark.parametrize("backend", ["quack", "torch"])
def test_gpu_fused_mxfp8_experts_match_emulation(backend):
    from ohara.kernels import moe, moe_fp8

    torch.manual_seed(0)
    t, d, h, e, k = 4096, 512, 448, 16, 4
    x = torch.randn(t, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    idx = torch.randn(t, e, device="cuda").topk(k, -1).indices
    w = torch.rand(t, k, device="cuda", requires_grad=True)
    wg, wu = (torch.randn(e, d, h, device="cuda").mul_(d**-0.5).requires_grad_() for _ in range(2))
    wd = torch.randn(e, h, d, device="cuda").mul_(h**-0.5).requires_grad_()
    grad = torch.randn(t, d, device="cuda", dtype=torch.bfloat16)
    if backend == "quack" and not moe_fp8.quack_available(x.device):
        pytest.skip("quack not installed")
    cached = moe_fp8.quantize_weights(wg, wu, wd, backend)
    outs = []
    for run in ("fp8", "fp8_repeat", "fp8_compiled", "bf16"):
        if run == "bf16":
            y = moe.routed_experts(x, idx, w, *(p.bfloat16() for p in (wg, wu, wd)), backend="torch")
        else:
            fn = moe_fp8.routed_experts_fp8 if run in ("fp8", "fp8_repeat") else torch.compile(moe_fp8.routed_experts_fp8, fullgraph=True)
            y = fn(x, idx, w, wg, wu, wd, cached, backend)
        y.backward(grad)
        outs.append((y, x.grad, w.grad, wg.grad, wu.grad, wd.grad))
        x.grad = w.grad = wg.grad = wu.grad = wd.grad = None
    for eager, repeated, compiled, ref in zip(*outs):
        assert torch.equal(eager, repeated)
        assert sqnr(eager, compiled) > 40
        assert 20 < sqnr(ref, eager) < 60  # MXFP8 everywhere but the weight gradients
    for weight in (wd, wg.mT):  # per-expert blocked scales, 448 rows padded to 512
        q, s = moe_fp8.quantize_rows(weight)
        ref_q, ref_s = moe_fp8.quantize_rows(weight.detach().cpu())
        assert torch.equal(q.view(torch.uint8).cpu(), ref_q.view(torch.uint8))
        assert torch.equal(s.view(torch.uint8).cpu(), ref_s.view(torch.uint8))
    # The kernel's quantize-in-gather equals mx_quantize of the gathered rows.
    order, _, ends = moe.sorted_pairs(idx, e)
    src = (order // k).contiguous()
    srow = torch.arange(src.numel(), device="cuda", dtype=torch.int32)
    rows, q, scales = torch.ops.ohara.moe_gather_quantize(x.detach(), src, srow, src.numel())
    ref_q, ref_e = moe_fp8.mx_quantize(x.detach()[src.long()])
    assert torch.equal(rows, x.detach()[src.long()]) and torch.equal(q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(scales.view(-1), moe_fp8.swizzle(ref_e))


@pytest.mark.skipif(not SM100, reason="needs an SM100 GPU")
@pytest.mark.parametrize("scaling,floor", [("fp8", 20), ("mxfp8", 25)])
def test_gpu_cached_linear_close_to_bf16(scaling, floor):
    torch.manual_seed(0)
    x = torch.randn(1000, 1792, device="cuda", requires_grad=True)
    w = torch.randn(512, 1792, device="cuda").mul_(1792**-0.5).requires_grad_()
    grad = torch.randn(1000, 512, device="cuda")
    outs = []
    for run in ("bf16", "eager", "compiled"):
        if run == "bf16":
            y = recipes.linear(x, w, "bf16")
        else:
            fn = fp8.cached_linear if run == "eager" else torch.compile(fp8.cached_linear)
            y = fn(x, w, fp8.quantize_weight(w, scaling), scaling)
        y.backward(grad.to(y.dtype))
        outs.append((y, x.grad, w.grad))
        x.grad = w.grad = None
    for i, (ref, eager, compiled) in enumerate(zip(*outs)):
        assert sqnr(eager, compiled) > 35
        assert sqnr(ref, eager) > 40 if i == 2 else floor < sqnr(ref, eager) < 60  # BF16 weight gradient


@pytest.mark.skipif(not SM100, reason="needs an SM100 GPU and torchao")
@pytest.mark.parametrize("fmt,floor", [("mxfp8", 25), ("nvfp4", 9)])  # SQNR floors in dB
def test_gpu_grouped_formats_close_to_bf16(fmt, floor):
    torch.manual_seed(0)
    x = torch.randn(4096, 1024, device="cuda", requires_grad=True)
    w = torch.randn(16, 1024, 512, device="cuda").mul_(1024**-0.5).requires_grad_()
    offsets = torch.arange(1, 17, device="cuda", dtype=torch.int32) * 256
    grad = torch.randn(4096, 512, device="cuda")
    outs = []
    for f in ("bf16", fmt):
        y = recipes.grouped_mm(x, w, offsets, f, wgrad_hp=True)
        y.backward(grad.to(y.dtype))
        outs.append((y, x.grad, w.grad))
        x.grad = w.grad = None
    for ref, approx in zip(*outs):
        assert sqnr(ref, approx) > floor


@pytest.mark.skipif(not SM100, reason="needs an SM100 GPU")
@pytest.mark.parametrize("fmt,floor", [("fp8", 20), ("fp8_rowwise", 25), ("mxfp8", 25), ("nvfp4", 9)])
def test_gpu_dense_formats_match_emulation(fmt, floor):
    torch.manual_seed(0)
    x = torch.randn(1000, 1792, device="cuda", requires_grad=True)
    w = torch.randn(512, 1792, device="cuda").mul_(1792**-0.5).requires_grad_()
    grad = torch.randn(1000, 512, device="cuda")
    outs = []
    for f in ("bf16", fmt, fmt):
        y = recipes.linear(x, w, f) if len(outs) < 2 else torch.compile(recipes.linear)(x, w, f)
        y.backward(grad.to(y.dtype))
        outs.append((y, x.grad, w.grad))
        x.grad = w.grad = None
    for eager, compiled, ref in zip(outs[1], outs[2], outs[0]):
        assert floor < sqnr(ref, eager) < 60 and floor < sqnr(ref, compiled) < 60
    if fmt in ("fp8", "fp8_rowwise"):  # the kernel matches the CPU emulation of the same rounding
        cpu = recipes.linear(x.detach().cpu(), w.detach().cpu(), fmt)
        assert sqnr(cpu.float(), outs[1][0].cpu().float()) > 40


@pytest.mark.skipif(not SM100, reason="needs an SM100 GPU and torchao")
@pytest.mark.parametrize("recipe", ["mxfp8", "mxfp8_hp_wgrad", "nvfp4", "fp8_dense", "fp8_moe_attention",
                                    "mxfp8_attention_cached"])
def test_gpu_model_trains_and_compiles(recipe):
    torch.manual_seed(0)
    model = small_model(depth=8, backend="cuda").cuda()
    apply_recipe(model, recipe)
    for layer in model.layers:
        layer.attention.compile()
    tokens = torch.randint(0, model.config.vocab_size, (2, 256), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(tokens, tokens).loss
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.layers[0].experts.w_gate.grad.abs().sum() > 0


def _step_cache_worker(rank, world, rendezvous, attach):
    from tests.test_pretrain_distributed import TRAIN, batch, init, tiny

    from ohara.distributed.mesh import Mesh, ParallelConfig
    from ohara.distributed.parallelize import parallelize
    from ohara.pretrain.train import build_optimizer
    from ohara.quantization import cache

    init(rank, world, rendezvous)
    try:
        mesh = Mesh(ParallelConfig(dense="fsdp", experts="fsdp", fsdp_impl="step"), torch.device("cpu"))
        run = parallelize(HybridCED, tiny(), mesh, seed=0, precision="fp8_attention")
        if attach:
            cache.attach(run)
        optimizer = build_optimizer(run.model, TRAIN, mesh)
        linears = [m for m in run.model.modules() if cache.cached(m)]
        assert linears
        for step in range(3):
            inputs, targets = batch(step)
            for micro in range(2):
                with run.micro_batch(micro == 1):
                    run.module(inputs[rank:rank + 1], targets[rank:rank + 1]).loss.backward()
                    for m in linears:  # the copy in use is this step's compute weight, quantized
                        assert torch.equal(m.fp8_weights[0].float(), fp8.quantize_weight(m.weight, "fp8")[0].float())
            run.finish_gradients()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            run.prefetch()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("attach", [False, True])
def test_cached_weights_follow_step_sharded_gathers(tmp_path, attach):
    mp.spawn(_step_cache_worker, args=(2, f"file://{tmp_path / 'pg'}", attach), nprocs=2)


@pytest.mark.skipif(not SM100_FUSED, reason="needs quack 0.6.5 and an SM100 GPU")
@pytest.mark.parametrize("contract", [448, 512, 1792])
def test_gpu_mx_gather_prologue_irregular_empty_groups(contract):
    from ohara.kernels import moe_fp8
    from ohara.kernels.quack_mx import ops

    torch.manual_seed(18)
    # Ragged groups on both sides of a 128-row scale atom, including empty experts.
    counts = [0, 1, 127, 0, 129, 7]
    cu = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], device="cuda", dtype=torch.int32)
    rows, tokens, n = sum(counts), 193, 192
    x = torch.randn(tokens, contract, device="cuda", dtype=torch.bfloat16)
    x *= torch.logspace(-2, 2, tokens, device="cuda")[:, None]
    src = torch.randint(tokens, (rows,), device="cuda", dtype=torch.int32)
    b = torch.randn(len(counts), n, contract, device="cuda", dtype=torch.bfloat16) * contract**-0.5
    xq, xs = moe_fp8.quantize_rows(x)
    bq, bs = moe_fp8.quantize_rows(b)
    out = x.new_empty(rows, n)
    scale_rows = (rows // 128 + len(counts)) * 128
    starts = cu[:-1].cpu().tolist()
    srow = torch.cat([torch.arange(c, device="cuda") + (s // 128 + e) * 128
                      for e, (s, c) in enumerate(zip(starts, counts))]).int()
    _, gq, gs = torch.ops.ohara.moe_gather_quantize(x, src, srow, scale_rows, False)
    ref = torch.ops.ohara.moe_mx_gemm_quack(gq, gs, bq, bs, cu)
    for _ in range(3):
        ops.gemm(xq, xs, bq, bs, out, cu, src)
        assert sqnr(ref, out) > 50
        if _ == 0:
            first = out.clone()
        else:
            assert torch.equal(first, out)


@pytest.mark.skipif(not SM100_FUSED, reason="needs quack 0.6.5 and an SM100 GPU")
def test_gpu_mx_swiglu_epilogue_writes_activation_and_swizzled_scales():
    from ohara.kernels import moe, moe_fp8

    torch.manual_seed(19)
    t, d, h, e, k = 193, 512, 448, 8, 2
    x = torch.randn(t, d, device="cuda", dtype=torch.bfloat16)
    g, u = (torch.randn(e, d, h, device="cuda", dtype=torch.bfloat16) * d**-0.5 for _ in range(2))
    bq, bs = moe_fp8.quantize_rows(moe.interleave_gate_up(g, u).mT)
    ids = torch.randint(e - 1, (t, k), device="cuda")  # one empty expert
    order, _, ends = moe.sorted_pairs(ids, e)
    cu = F.pad(ends, (1, 0))
    src = order // k
    scale_rows = (src.numel() // 128 + e) * 128
    h13, act, q, sf = torch.ops.ohara.moe_mx_up(x, bq, bs, src, cu, scale_rows)
    ref = (F.silu(h13[:, 0::2].float()) * h13[:, 1::2].float()).bfloat16()
    assert sqnr(ref, act) > 45
    # The down GEMM consuming the fused scale bytes is checked against independently
    # quantizing the BF16 activation (also catches expert/128-row scale placement).
    starts = cu[:-1]
    row_expert = ids.flatten()[order.long()]
    srow = (((starts // 128 + torch.arange(e, device="cuda")) * 128 - starts)[row_expert]
            + torch.arange(src.numel(), device="cuda")).int()
    qr, sr = torch.ops.ohara.moe_quantize_varlen(act, srow, scale_rows)
    wd = torch.randn(e, d, h, device="cuda", dtype=torch.bfloat16) * h**-0.5
    wq, ws = moe_fp8.quantize_rows(wd)
    a = torch.ops.ohara.moe_mx_gemm_quack(q, sf, wq, ws, cu)
    b = torch.ops.ohara.moe_mx_gemm_quack(qr, sr, wq, ws, cu)
    assert sqnr(b, a) > 45
    # Backward epilogue vs explicit grouped MX GEMM and FP32 dSwiGLU math.
    dout = torch.randn_like(x)
    score = torch.rand(t, k, device="cuda")
    bq, bs = moe_fp8.quantize_rows(wd.mT)
    dh, aw, ds = torch.ops.ohara.moe_mx_dact(dout, bq, bs, h13, score.flatten()[order.long()], src, cu)
    _, gq, gs = torch.ops.ohara.moe_gather_quantize(dout, src, srow, scale_rows, False)
    da = torch.ops.ohara.moe_mx_gemm_quack(gq, gs, bq, bs, cu)
    concat = h13.unflatten(-1, (h, 2)).transpose(-1, -2).flatten(-2)
    dh_ref, aw_ref, ds_ref = torch.ops.ohara.moe_swiglu_combine_backward(concat, da, score, order)
    dh_ref = moe.interleave_gate_up(dh_ref[:, :h], dh_ref[:, h:])
    for ref, actual in ((dh_ref, dh), (aw_ref, aw), (ds_ref.flatten()[order.long()], ds)):
        assert sqnr(ref, actual) > 40


@pytest.mark.skipif(not SM100, reason="needs an SM100 GPU")
@pytest.mark.parametrize("dim,hidden", [(160, 96), (512, 448)])
def test_gpu_mx_weight_cache_two_orientations_are_bit_exact(dim, hidden):
    from ohara.kernels import moe, moe_fp8
    from ohara.kernels.quack_mx.weights import quantize

    torch.manual_seed(20)
    # FP32 masters, transposed source views, tails in both SF dimensions.
    gate, up = (torch.randn(8, hidden, dim, device="cuda").mT for _ in range(2))
    down = torch.randn(8, dim, hidden, device="cuda").mT
    w13 = moe.interleave_gate_up(gate, up)
    ref = (*moe_fp8.quantize_rows(w13.mT), *moe_fp8.quantize_rows(w13),
           *moe_fp8.quantize_rows(down.mT), *moe_fp8.quantize_rows(down))
    for a, b in zip(ref, quantize(gate, up, down)):
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.mark.skipif(not SM100_FUSED, reason="needs an SM100 GPU")
@pytest.mark.parametrize("empty", [False, True])
def test_gpu_mx_wgrad_epilogue_splits_without_a_copy(empty):
    from ohara.kernels import moe_fp8  # noqa: F401

    torch.manual_seed(21)
    counts = [0, 0, 0, 0, 0, 0] if empty else [0, 1, 127, 0, 129, 7]
    cu = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], device="cuda", dtype=torch.int32)
    src = torch.randint(193, (sum(counts),), device="cuda", dtype=torch.int32)
    for _ in range(2):  # Warm plan reads fresh pointers/data, with empty experts.
        x = torch.randn(193, 128, device="cuda", dtype=torch.bfloat16)
        grad = torch.randn(sum(counts), 192, device="cuda", dtype=torch.bfloat16)
        ref = torch.ops.ohara.moe_quack_wgrad(x, grad, src, cu, False)
        a, b = torch.ops.ohara.moe_mx_wgrad_split(x, grad, src, cu)
        for expected, actual in ((ref[..., 0::2], a), (ref[..., 1::2], b)):
            assert actual.is_contiguous()
            if empty:
                assert torch.count_nonzero(actual) == 0
            else:
                assert sqnr(expected, actual) > 50
