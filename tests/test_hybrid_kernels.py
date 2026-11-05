import pytest
import torch
import torch._dynamo.testing
import torch.nn.functional as F

from ohara.kernels.cross_entropy import linear_cross_entropy
from ohara.models.hybrid import Config, HybridCED
from ohara.modules.moe_grouped import GroupedMoE

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def small(**overrides):
    values = dict(vocab_size=300, hidden_size=64, layout="SSSFGPPP", encoder_layers=4, num_heads=2,
                  head_dim=32, window=8, topk=6, ngram_dim=64, ngram_vocab=101, num_experts=8, top_k=2,
                  expert_dim=32, backend="torch", selection_chunk=16, residual="mhc_identity", gated_norm=True,
                  optimizer_layout="qwen", quantile_balancing=True, ngram_layers=(2, 5), global_rope=True,
                  bridge="last", mtp_steps=0)
    return Config(**(values | overrides))


def step(model, tokens, device_type="cpu", autocast=True):
    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type, dtype=torch.bfloat16, enabled=autocast):
        loss = model(tokens, tokens.roll(-1, 1), loss_chunk_size=16).loss
    loss.backward()
    return loss.detach(), {n.removeprefix("_orig_mod."): p.grad for n, p in model.named_parameters()}


def assert_grads_close(a, b, tolerance, per_parameter=True):
    """Global relative error, and per parameter wherever the gradient is not ~0.

    Mixer scalars can have near-cancelling gradients (norm ~1e-6) that BF16 summation
    order alone changes in the leading digit, so those only count globally.
    """
    flat = [torch.cat([g[n].float().flatten() for n in b]) for g in (a, b)]
    assert (flat[0] - flat[1]).norm() / flat[1].norm() < tolerance
    largest = max(g.norm() for g in b.values())
    for name in b if per_parameter else ():
        reference = b[name].float()
        if reference.norm() > 1e-3 * largest:
            error = (a[name].float() - reference).norm() / reference.norm()
            assert error < tolerance, (name, error.item())


@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("ignore", [False, True])
def test_linear_cross_entropy_matches_reference(autocast, ignore):
    torch.manual_seed(0)
    hidden = torch.randn(70, 32, requires_grad=True)
    weight = torch.randn(50, 32, requires_grad=True)
    targets = torch.randint(0, 50, (70,))
    if ignore:
        targets[::3] = -1
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        loss = linear_cross_entropy(hidden, weight, targets, min_rows=16)
        reference = F.cross_entropy(F.linear(hidden, weight).float(), targets, ignore_index=-1)
    grads = torch.autograd.grad(loss * 3, (hidden, weight))
    expected = torch.autograd.grad(reference * 3, (hidden, weight))
    tolerance = 2e-2 if autocast else 1e-5
    torch.testing.assert_close(loss, reference, atol=1e-5 if not autocast else 1e-3, rtol=0)
    for got, want in zip(grads, expected):
        assert (got - want).norm() / want.norm() < tolerance
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        torch.testing.assert_close(linear_cross_entropy(hidden, weight, targets, min_rows=16), loss.detach())


@cuda
@pytest.mark.parametrize("compiled", [False, True])
def test_linear_cross_entropy_kernel_matches_reference(compiled):
    torch.manual_seed(0)
    hidden = torch.randn(300, 64, device="cuda", requires_grad=True)
    weight = torch.randn(5000, 64, device="cuda", requires_grad=True)
    targets = torch.randint(0, 5000, (300,), device="cuda")
    targets[::7] = -1
    fn = torch.compile(linear_cross_entropy, fullgraph=True) if compiled else linear_cross_entropy
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = fn(hidden, weight, targets, min_rows=128)
        reference = F.cross_entropy(F.linear(hidden, weight).float(), targets, ignore_index=-1)
    grads = torch.autograd.grad(loss * 3, (hidden, weight))
    expected = torch.autograd.grad(reference * 3, (hidden, weight))
    torch.testing.assert_close(loss, reference, atol=1e-3, rtol=0)
    for got, want in zip(grads, expected):
        assert got.dtype == want.dtype and (got - want).norm() / want.norm() < 2e-2


def test_bf16_residual_stays_close_to_fp32_residual():
    torch.manual_seed(0)
    reference = HybridCED(small(fp32_residual=True))
    model = HybridCED(small())
    model.load_state_dict(reference.state_dict())
    tokens = torch.randint(0, 300, (2, 40))
    loss, grads = step(model, tokens)
    expected_loss, expected = step(reference, tokens)
    torch.testing.assert_close(loss, expected_loss, atol=2e-2, rtol=0)
    # A precision change, not an identity: the n-gram's sqrt(|score|) gate amplifies rounding.
    assert_grads_close(grads, expected, 0.1, per_parameter=False)


def test_quantile_samples_accumulate_under_compile_without_recompiles():
    torch.manual_seed(0)
    moe = GroupedMoE(16, 32, num_experts=4, num_experts_per_tok=2).train()
    counter = torch._dynamo.testing.CompileCounterWithBackend("aot_eager")
    compiled = torch.compile(moe._accumulate_qb, backend=counter, fullgraph=True)
    batches = [torch.randn(5, 4) for _ in range(6)]
    for scores in batches:
        compiled(scores, scores.min(-1, keepdim=True).values)
    expected = torch.cat([s - s.min(-1, keepdim=True).values for s in batches])
    torch.testing.assert_close(moe.qb_samples, expected)
    assert counter.frame_count == 1
    moe.apply_qb_update()
    assert moe.qb_samples.numel() == 0


@cuda
@pytest.mark.parametrize("residual", ["mhc_identity", "gated"])
def test_whole_model_compiles_in_one_graph_and_matches_eager(residual):
    torch.manual_seed(0)
    # One n-gram module, before layer 2: its sqrt(|score|) gate amplifies rounding differences
    # into every gradient below it, so a decoder module would make layers 0-3 noise-dominated.
    sizes = dict(hidden_size=128, expert_dim=64, ngram_dim=128, ngram_layers=(2,))
    cfg = small(residual=residual, backend="cuda", **sizes)
    reference = HybridCED(small(residual=residual, **sizes)).cuda()
    model = HybridCED(cfg).cuda()
    model.load_state_dict(reference.state_dict())
    compiled = torch.compile(model, fullgraph=True)
    tokens = torch.randint(0, 300, (2, 64), device="cuda")
    for _ in range(3):
        result = step(compiled, tokens, "cuda")
    # Compiled BF16 and eager BF16 round differently, and the n-gram's sqrt(|score|) gate
    # amplifies that; so both are scored against the FP32 reference path.
    assert_as_accurate_as_reference(result, reference, tokens)
    experts = model.layers[0].experts
    assert experts.qb_samples.shape == (3 * 2 * 64, cfg.num_experts)
    assert int(experts.expert_counts.sum()) == 3 * 2 * 64 * cfg.top_k


def test_ngram_shifted_conv_matches_depthwise_conv():
    from ohara.models.qwen38.context_parallel import causal_conv
    from ohara.models.qwen38.ngram import causal_depthwise

    torch.manual_seed(0)
    conv = torch.nn.Conv1d(12, 12, 4, groups=12, dilation=3, bias=False)
    x = torch.randn(2, 30, 12, requires_grad=True)
    expected, got = causal_conv(conv, x), causal_depthwise(conv, x)
    torch.testing.assert_close(got, expected, atol=1e-6, rtol=0)
    for a, b in zip(torch.autograd.grad(got.square().sum(), (x, conv.weight)),
                    torch.autograd.grad(expected.square().sum(), (x, conv.weight))):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-5)


@cuda
def test_swiglu_kernel_matches_torch():
    from ohara.kernels.fused import swiglu

    torch.manual_seed(0)
    h13 = torch.randn(37, 2 * 448, device="cuda").bfloat16().requires_grad_()
    upstream = torch.randn(37, 448, device="cuda").bfloat16()
    outputs = [(f(h13), torch.autograd.grad(f(h13), h13, upstream)[0])
               for f in (swiglu, lambda h: torch.nn.functional.silu(h.chunk(2, -1)[0]) * h.chunk(2, -1)[1])]
    for got, want in zip(*outputs):
        torch.testing.assert_close(got, want, atol=2e-2, rtol=1e-2)


@cuda
def test_gather_rows_matches_index_select():
    from ohara.kernels.fused import gather_rows
    from ohara.kernels.moe import route_plan

    torch.manual_seed(0)
    x = torch.randn(53, 96, device="cuda").bfloat16().requires_grad_()
    plan = route_plan(torch.randint(0, 6, (53, 3), device="cuda"), 6)
    upstream = torch.randn(53 * 3, 96, device="cuda").bfloat16()
    got = gather_rows(x, plan.source, plan.position)
    torch.testing.assert_close(got, x[plan.source], atol=0, rtol=0)
    expected = torch.autograd.grad(x[plan.source], x, upstream)[0]
    torch.testing.assert_close(torch.autograd.grad(got, x, upstream)[0], expected, atol=2e-2, rtol=1e-2)


def test_ngram_block_matches_reference_ngram():
    from ohara.models.hybrid.model import NGramBlock
    from ohara.models.qwen38.ngram import NGram

    torch.manual_seed(0)
    block = NGramBlock(small(hidden_size=48, ngram_dim=48))
    for parameter in block.parameters():
        torch.nn.init.normal_(parameter, std=0.3)
    reference = NGram(block.cfg)
    reference.load_state_dict(block.state_dict())
    residual = torch.randn(2, 23, 4, 48, requires_grad=True)
    embeddings = torch.randn(2, 23, 48, requires_grad=True)
    upstream = torch.randn(2, 23, 4, 48)
    results = []
    for module in (block, reference):
        out = module.rearranged(residual, embeddings) if module is block else module(residual, embeddings)
        weights = [p for n, p in module.named_parameters() if n != "embedding.weight"]  # The table: lookup only.
        results.append([out, *torch.autograd.grad((out * upstream).sum(), [residual, embeddings, *weights])])
    for got, want in zip(*results):  # Both FP32 internally: equal up to summation order.
        assert (got - want).norm() / want.norm() < 1e-5


@cuda
def test_ngram_kernels_match_torch_block():
    from ohara.kernels import ngram
    from ohara.models.hybrid.model import NGramBlock

    torch.manual_seed(0)
    block = NGramBlock(small(hidden_size=128, ngram_dim=128)).cuda()
    for name, parameter in block.named_parameters():
        torch.nn.init.normal_(parameter, std=0.3 if "norm" in name or "conv" in name else 0.05)
    residual = torch.randn(3, 41, 4, 128, device="cuda").bfloat16().requires_grad_()
    embeddings = torch.randn(3, 41, 128, device="cuda", requires_grad=True)
    upstream = torch.randn(3, 41, 4, 128, device="cuda")
    weights = [p for n, p in block.named_parameters() if n != "embedding.weight"]

    def run(kernel):
        assert ngram.supported(residual)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = block(residual, embeddings) if kernel else block.rearranged(residual, embeddings).bfloat16()
        return [out, *torch.autograd.grad((out.float() * upstream).sum(), [residual, embeddings, *weights])]

    for got, want in zip(run(True), run(False)):
        assert got.dtype == want.dtype and (got.float() - want.float()).norm() / want.float().norm() < 1e-2


@cuda
@pytest.mark.parametrize("identity", [True, False])
@pytest.mark.parametrize("split_mix", [False, True])
def test_fused_mhc_read_matches_autocast_reference(identity, split_mix, monkeypatch):
    from ohara.kernels import mhc
    from ohara.models.hybrid.model import HyperMixer

    monkeypatch.setattr(mhc, "SPLIT_MIX", split_mix)
    torch.manual_seed(0)
    mixer = HyperMixer(small(hidden_size=128, residual="mhc_identity" if identity else "mhc"), identity).cuda()
    mixer.reset_parameters()  # Built alone, not through HybridCED.init_weights: fn/base/scale are empty.
    residual = torch.randn(3, 37, 4, 128, device="cuda").bfloat16().requires_grad_()
    upstream = torch.randn(3, 37, 128, device="cuda")

    def run():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x, (post, comb) = mixer.read(residual)
            loss = (x.float() * upstream).sum() + post.sum() + (0 if comb is None else comb.square().sum())
        return [loss, *torch.autograd.grad(loss, [residual, *mixer.parameters()])]

    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert mhc.supported(residual)
    fused = run()
    monkeypatch.setattr(mhc, "supported", lambda residual: False)
    for index, (got, want) in enumerate(zip(fused, run())):
        error = (got.float() - want.float()).norm() / want.float().norm().clamp_min(1e-12)
        assert error < 2e-2, (index, error.item(), want.float().norm().item())


@cuda
@pytest.mark.parametrize("split_mix", [False, True])
def test_fused_mhc_write_read_matches_write_then_read(split_mix, monkeypatch):
    from ohara.kernels import mhc

    monkeypatch.setattr(mhc, "SPLIT_MIX", split_mix)
    torch.manual_seed(0)
    residual = torch.randn(3, 37, 4, 128, device="cuda").bfloat16().requires_grad_()
    output = torch.randn(3, 37, 128, device="cuda").bfloat16().requires_grad_()
    post = (2 * torch.rand(3, 37, 4, device="cuda")).requires_grad_()
    fn = (torch.randn(8, 512, device="cuda") * 0.05).requires_grad_()
    scale = torch.tensor(0.7, device="cuda", requires_grad=True)
    base = (torch.randn(4, device="cuda") * 0.1).requires_grad_()
    upstream = [torch.randn(3, 37, 4, 128, device="cuda"), torch.randn(3, 37, 128, device="cuda"),
                torch.randn(3, 37, 8, device="cuda")]

    def run(fused):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if fused:
                outputs = mhc.mhc_write_read(residual, output, post, fn, scale, base, 1e-6)
            else:
                new = (residual.float() + post.unsqueeze(-1) * output.unsqueeze(-2).float()).bfloat16()
                outputs = (new, *mhc.mhc_read(new, fn, scale, base, 1e-6))
            loss = sum((a.float() * u).sum() for a, u in zip(outputs, upstream))
        return [*outputs, *torch.autograd.grad(loss, [residual, output, post, fn, scale, base])]

    for got, want in zip(run(True), run(False)):
        assert got.shape == want.shape and got.dtype == want.dtype
        assert (got.float() - want.float()).norm() / want.float().norm().clamp_min(1e-12) < 1e-2


@cuda
def test_fused_ops_compile_like_eager():
    """Chained mHC write+read kernels and the n-gram kernels inside torch.compile: same numbers."""
    from ohara.kernels import mhc
    from ohara.models.hybrid.model import NGramBlock

    torch.manual_seed(0)
    residual = torch.randn(2, 64, 4, 128, device="cuda").bfloat16().requires_grad_()
    output = torch.randn(2, 64, 128, device="cuda").bfloat16().requires_grad_()
    post = (2 * torch.rand(2, 64, 4, device="cuda")).requires_grad_()
    fn = (torch.randn(8, 512, device="cuda") * 0.05).requires_grad_()
    scale, base = torch.tensor(0.7, device="cuda", requires_grad=True), torch.zeros(4, device="cuda", requires_grad=True)
    block = NGramBlock(small(hidden_size=128, ngram_dim=128)).cuda()
    embeddings = torch.randn(2, 64, 128, device="cuda", requires_grad=True)
    inputs = [residual, output, post, fn, scale, base, embeddings]
    inputs += [p for n, p in block.named_parameters() if n != "embedding.weight"]

    def chain():
        new, x, mixes = mhc.mhc_write_read(residual, output, post, fn, scale, base, 1e-6)
        new, x, mixes = mhc.mhc_write_read(new, x, 2 * torch.sigmoid(mixes[..., 4:]), fn, scale, base, 1e-6)
        new = block(new, embeddings)
        return new, x + mhc.mhc_read(new, fn, scale, base, 1e-6)[0]

    def run(fn_):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = fn_()
            loss = sum(o.float().square().sum() for o in outputs)
        return [*outputs, *torch.autograd.grad(loss, inputs)]

    for got, want in zip(run(torch.compile(chain, fullgraph=True)), run(chain)):
        assert (got.float() - want.float()).norm() <= 1e-2 * want.float().norm()  # BF16 rounding of grads


def test_meta_device_build_initializes_like_a_regular_build():
    cfg = small(ngram_vocab=1000)
    model = HybridCED(cfg)
    with torch.device("meta"):
        meta = HybridCED(cfg)
    meta.to_empty(device="cpu")
    for m in (model, meta):
        torch.manual_seed(3)
        m.init_weights()
    expected, got = model.state_dict(), meta.state_dict()
    assert expected.keys() == got.keys()
    for name in expected:
        assert torch.equal(got[name], expected[name]), name
    assert [n for n, b in meta.named_buffers() if b.is_meta] == []


def gated(name):
    """N-gram keys and table rows: behind the sqrt(|score|) gate, BF16 vs FP32 is O(1) there."""
    return name.startswith("ngrams.") and (".key." in name or ".embedding." in name)


def relative_errors(grads, oracle):
    """Global relative gradient error (gate-amplified n-gram parameters excluded) and the
    per-parameter ones of non-negligible gradients."""
    flat = [torch.cat([g[n].float().flatten() for n in oracle if not gated(n)]) for g in (grads, oracle)]
    largest = max(g.norm() for g in oracle.values())
    each = {n: ((grads[n].float() - g.float()).norm() / g.float().norm()).item()
            for n, g in oracle.items() if g.norm() > 1e-2 * largest}
    return ((flat[0] - flat[1]).norm() / flat[1].norm()).item(), each


def assert_as_accurate_as_reference(result, reference, tokens):
    """``result`` (loss, grads) of a BF16 kernel run may not be further from the FP32 reference
    path than the BF16 reference path is: the "within BF16 tolerance" criterion."""
    loss, grads = result
    oracle_loss, oracle = step(reference, tokens, "cuda", autocast=False)
    reference_loss, reference_grads = step(reference, tokens, "cuda")
    assert abs(loss - oracle_loss) <= 2 * abs(reference_loss - oracle_loss) + 2e-3
    total, each = relative_errors(grads, oracle)
    reference_total, reference_each = relative_errors(reference_grads, oracle)
    assert total < 1.5 * reference_total + 5e-3, (total, reference_total)
    # Per parameter only a gross-error guard (a wrong gradient is ~100% off): at this size one
    # routing or selection flip moves a whole token between experts or keys, so single
    # parameters scatter by several x around the BF16 reference. N-gram keys and rows sit behind
    # the sqrt(|score|) gate, which makes even BF16 vs FP32 O(1); they count only globally.
    assert all(torch.isfinite(g).all() for g in grads.values())
    for name, error in each.items():
        if not name.startswith("ngrams."):
            assert error < max(3 * reference_each[name], 0.3), (name, error, reference_each[name])


@cuda
@pytest.mark.parametrize("residual", ["mhc_identity", "gated"])
def test_attention_and_expert_kernels_match_reference_path(residual):
    """Kernels (window, causal, index-sparse attention; permuted grouped experts; fused mHC read)
    vs the dense masked SDPA and per-expert loop. Both run under BF16 autocast and are scored
    against the reference path in FP32: the kernels may not be less accurate than BF16 itself."""
    torch.manual_seed(0)
    overrides = dict(residual=residual, hidden_size=256, num_heads=2, head_dim=128, rotary_dim=32, window=16,
                     topk=24, expert_dim=64, ngram_dim=128, num_experts=8, top_k=2, ngram_layers=(2,))
    reference = HybridCED(small(**overrides)).cuda()
    model = HybridCED(small(**overrides, backend="cuda")).cuda()
    model.load_state_dict(reference.state_dict())
    tokens = torch.randint(0, 300, (2, 200), device="cuda")
    assert_as_accurate_as_reference(step(model, tokens, "cuda"), reference, tokens)


@cuda
def test_kernel_path_is_causal():
    torch.manual_seed(0)
    cfg = small(backend="cuda", hidden_size=256, num_heads=2, head_dim=128, rotary_dim=32, window=16, topk=24,
                ngram_dim=128, expert_dim=64)
    model = HybridCED(cfg).cuda().eval()
    a = torch.randint(1, 300, (1, 160), device="cuda")
    b = a.clone()
    b[0, 120] = (b[0, 120] + 7) % 300
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x, y = model(a).logits[0, :120], model(b).logits[0, :120]
    torch.testing.assert_close(x, y, atol=0, rtol=0)


def test_rope_table_matches_float64_table():
    from ohara.kernels.rope import frequencies, rotary_table
    from ohara.models.hybrid.model import rope_table

    for length in (4096, 300_000):
        positions = torch.arange(length)
        table = rope_table(positions, frequencies(32, 10_000.0).tolist())
        for got, want in zip(table, rotary_table(positions, 32, 10_000.0)):
            assert (got - want).abs().max() < 1e-3


@cuda
@pytest.mark.parametrize("bf16", [False, True])
def test_experts_routed_experts_path_matches_reference(bf16):
    """Experts.routed (W18 routed_experts, with and without the gate/up cache) and its router top-k
    against the per-expert reference loop and the pre-W18 dispatch."""
    from ohara.kernels import moe
    from ohara.models.qwen38.model import Experts

    torch.manual_seed(0)
    experts = Experts(small(hidden_size=128, expert_dim=64, num_experts=16, top_k=4, backend="cuda")).cuda()
    for p in (experts.w_gate, experts.w_up, experts.w_down):
        torch.nn.init.normal_(p, std=0.1)
        if bf16:
            p.data = p.data.bfloat16()
    flat = torch.randn(300, 128, device="cuda")
    indices, weights, _, alpha = experts._route(flat)
    want = torch.topk(experts.router(flat) + experts.router_bias, experts.num_experts_per_tok + 1, dim=-1)
    assert torch.equal(indices, want.indices[:, :-1]) and torch.equal(alpha, want.values[:, -1:])
    upstream = torch.randn(300, 128, device="cuda")
    params = (experts.w_gate, experts.w_up, experts.w_down)

    def run(fn):
        x = flat.clone().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = fn(x, indices, weights)
        return out.float(), *torch.autograd.grad(out.float(), (x, *params), upstream)

    reference = run(experts._dispatch_reference)
    uncached = run(experts.routed)
    experts.gate_up_cache = moe.gate_up_cache(experts.w_gate.bfloat16(), experts.w_up.bfloat16())
    cached = run(experts.routed)
    experts.gate_up_cache = moe.gate_up_cache(experts.w_gate, experts.w_up)  # FP32 masters: cast per call
    master_cached = run(experts.routed)
    previous = run(experts._dispatch_grouped)
    for got in (uncached, cached, previous):
        for a, b in zip(got, reference):
            assert (a.float() - b.float()).norm() / b.float().norm() < 2e-2
    for got in (cached, master_cached):
        for a, b in zip(got, uncached):
            torch.testing.assert_close(a, b, atol=0, rtol=0)


@cuda
@pytest.mark.parametrize("mixes_count", [8, 24])
@pytest.mark.parametrize("write", [False, True])
def test_split_mhc_target_width_and_token_tail(mixes_count, write, monkeypatch):
    from ohara.kernels import mhc

    torch.manual_seed(19)
    residual = torch.randn(79, 4, 1792, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    output = torch.randn(79, 1792, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    post = torch.rand(79, 4, device="cuda", requires_grad=True)
    fn = (0.02 * torch.randn(mixes_count, 4 * 1792, device="cuda")).requires_grad_()
    scale = torch.tensor(0.7, device="cuda", requires_grad=True)
    base = torch.randn(4, device="cuda", requires_grad=True)
    inputs = (residual, output, post, fn, scale, base) if write else (residual, fn, scale, base)
    kernel = mhc.mhc_write_read if write else mhc.mhc_read

    def run(split, compiled):
        monkeypatch.setattr(mhc, "SPLIT_MIX", split)
        call = torch.compile(kernel, fullgraph=True) if compiled else kernel
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = call(*inputs, 1e-6)
            loss = sum(x.float().square().mean() for x in outputs)
        return (*outputs, *torch.autograd.grad(loss, inputs))

    expected = run(False, False)
    for compiled in (False, True):
        for got, want in zip(run(True, compiled), expected):
            assert got.dtype == want.dtype and got.shape == want.shape
            assert (got.float() - want.float()).norm() <= 1e-2 * want.float().norm() + 1e-7


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("heads", [1, 14])
def test_norm_rotary_fusion(device, compiled, heads):
    from ohara.kernels.rope import apply_rotary, norm_rotary, rotary_table
    from ohara.models.qwen38.ops import RMSNorm
    torch.manual_seed(71)
    # KV slice has a non-contiguous token stride; tail tokens exercise the mask.
    storage = torch.randn(2, 79, 2 * heads * 128, device=device, dtype=torch.bfloat16)
    x = storage.chunk(2, -1)[0].unflatten(-1, (heads, 128)).detach().requires_grad_()
    norm = RMSNorm(128).to(device)
    with torch.no_grad():
        norm.weight.normal_(0, 0.1)
    cos, sin = rotary_table(torch.arange(79, device=device), 32, 10000.)
    fn = torch.compile(norm_rotary, fullgraph=True, backend="inductor" if device == "cuda" else "aot_eager") if compiled else norm_rotary
    actual = fn(x, norm.weight, cos, sin, 32, norm.eps)
    reference = apply_rotary(norm(x), cos, sin, 32)
    grad = torch.randn_like(actual)
    got = torch.autograd.grad(actual, (x, norm.weight), grad)
    want = torch.autograd.grad(reference, (x, norm.weight), grad)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0.016)
    for a, b in zip(got, want):
        assert (a.float() - b.float()).norm() / b.float().norm() < 0.015


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_elementwise_model_opt_in(device):
    torch.manual_seed(4)
    cfg = small(ngram_layers=())
    reference = HybridCED(small(ngram_layers=())).to(device)
    cfg.fused_elementwise = True
    fused = HybridCED(cfg).to(device)
    fused.load_state_dict(reference.state_dict())
    tokens = torch.randint(0, cfg.vocab_size, (2, 40), device=device)
    expected, grads = step(reference, tokens, device)
    actual, got = step(fused, tokens, device)
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0)
    assert_grads_close(got, grads, 0.08, per_parameter=False)
