"""``Config.short_conv`` (Canon layers / Inkling short convolutions) and ``rotary_dim=0`` (no RoPE)."""

import pytest
import torch

from ohara.models.hybrid import Config, HybridCED
from ohara.models.hybrid.decode import check_supported
from ohara.models.hybrid.model import ShortConv


def small(**overrides):
    values = dict(vocab_size=300, hidden_size=64, layout="SSSFGPPP", encoder_layers=4, num_heads=2,
                  head_dim=32, window=8, topk=6, ngram_dim=64, ngram_vocab=101, num_experts=8,
                  top_k=2, expert_dim=32, backend="torch", selection_chunk=16, bridge="last",
                  residual="mhc_identity", global_rope=True)
    return Config(**(values | overrides))


CONVS = ["kv", "canon", "post", "kv+canon+post"]


@pytest.mark.parametrize("conv", CONVS)
@pytest.mark.parametrize("rotary_dim", [16, 0])
def test_every_parameter_trains(conv, rotary_dim):
    torch.manual_seed(0)
    model = HybridCED(small(short_conv=conv, rotary_dim=rotary_dim))
    tokens = torch.randint(0, 300, (2, 40))
    model(tokens, tokens.roll(-1, 1)).loss.backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []
    assert any(isinstance(m, ShortConv) for m in model.modules())


@pytest.mark.parametrize("conv", CONVS)
def test_future_tokens_do_not_change_earlier_logits(conv):
    torch.manual_seed(0)
    model = HybridCED(small(short_conv=conv, mtp_steps=0)).eval()
    a = torch.randint(1, 300, (1, 40))
    b = a.clone()
    b[0, 30] = (b[0, 30] + 7) % 300
    torch.testing.assert_close(model(a).logits[0, :30], model(b).logits[0, :30], atol=1e-5, rtol=0)


def test_short_conv_is_causal_depthwise_with_residual():
    torch.manual_seed(0)
    conv = ShortConv(6, 4)
    x = torch.randn(2, 10, 3, 2)
    expected = torch.nn.functional.conv1d(x.flatten(2).transpose(1, 2), conv.conv.weight, padding=3, groups=6)
    expected = x + expected[..., :10].transpose(1, 2).view_as(x)
    torch.testing.assert_close(conv(x, None), expected)


def test_config_validation_and_decode_guard():
    with pytest.raises(ValueError):
        small(short_conv="kv+bogus")
    assert small(short_conv="none").short_convs == frozenset()
    assert small(short_conv="kv+post").short_convs == {"kv", "post"}
    with pytest.raises(NotImplementedError):
        check_supported(small(short_conv="kv"))


def test_conv_none_keeps_the_baseline_parameters():
    base, off = (HybridCED(small(**o)) for o in ({}, {"short_conv": "none"}))
    assert [n for n, _ in base.named_parameters()] == [n for n, _ in off.named_parameters()]


# ---- Config.rel_bias: Inkling's learned relative logits ----

from ohara.models.hybrid.model import relative_bias  # noqa: E402


def test_relative_bias_matches_inkling_formula():
    torch.manual_seed(0)
    rel, table = torch.randn(2, 9, 3, 4), torch.randn(4, 5)
    bias = relative_bias(rel, table, 5)
    for b, h, i, j in [(0, 0, 8, 8), (1, 2, 8, 4), (0, 1, 6, 1), (1, 0, 3, 5), (0, 2, 8, 3)]:
        d = i - j
        expected = (rel[b, i, h] @ table[:, d]) if 0 <= d < 5 else torch.tensor(0.0)
        torch.testing.assert_close(bias[b, h, i, j], expected)


@pytest.mark.parametrize("overrides", [{}, {"rotary_dim": 0, "short_conv": "kv+canon+post"},
                                       {"document_mask": True, "eos_token_id": 1}])
def test_zero_table_reproduces_the_unbiased_model(overrides):
    torch.manual_seed(0)
    model = HybridCED(small(rel_bias=True, mtp_steps=0, **overrides)).eval()
    for module in model.modules():
        if getattr(module, "rel", None) is not None:
            module.rel_table.data.zero_()
    plain = HybridCED(small(mtp_steps=0, **overrides)).eval()
    missing, unexpected = plain.load_state_dict(model.state_dict(), strict=False)
    assert not missing and all(".rel" in key for key in unexpected)
    tokens = torch.randint(2, 300, (2, 40))
    tokens[:, [7, 19]] = 1  # document boundaries when document_mask is on
    with torch.no_grad():
        torch.testing.assert_close(model(tokens).logits, plain(tokens).logits, atol=2e-5, rtol=1e-4)


def test_rel_bias_trains_and_is_causal():
    torch.manual_seed(0)
    model = HybridCED(small(rel_bias=True, rotary_dim=0, short_conv="kv+canon+post"))
    tokens = torch.randint(0, 300, (2, 40))
    model(tokens, tokens.roll(-1, 1)).loss.backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []
    assert all(m.rel_table.grad.abs().sum() > 0 for m in model.modules() if getattr(m, "rel", None) is not None)
    model = model.eval()
    a = torch.randint(1, 300, (1, 40))
    b = a.clone()
    b[0, 30] = (b[0, 30] + 7) % 300
    with torch.no_grad():
        torch.testing.assert_close(model(a).logits[0, :30], model(b).logits[0, :30], atol=1e-5, rtol=0)


def test_encoder_scope_keeps_decoder_hidden_states_conv_free():
    """short_conv_scope=encoder: no convolution reads decoder hidden states (decoder-skipping prefill)."""
    cfg = small(short_conv="kv+canon+post", short_conv_scope="encoder")
    model = HybridCED(cfg)
    for i, layer in enumerate(model.layers):
        convs = [layer.attention_canon, layer.expert_canon, layer.attention_post, layer.expert_post]
        assert all(c is not None for c in convs) if i < cfg.encoder_layers else all(c is None for c in convs)
        if layer.kind == "G":
            assert layer.attention.k_conv is not None  # reads the encoder output
    tokens = torch.randint(0, 300, (2, 40))
    model(tokens, tokens.roll(-1, 1)).loss.backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []


# ---- K layers: Kimi Delta Attention in the encoder ----

from ohara.models.hybrid.model import KimiDelta, kda_reference  # noqa: E402


@pytest.mark.parametrize("overrides", [{}, {"short_conv": "kv+canon+post", "short_conv_scope": "encoder"},
                                       {"rotary_dim": 0, "rel_bias": True}])
def test_kda_encoder_trains_and_is_causal(overrides):
    torch.manual_seed(0)
    model = HybridCED(small(layout="KKKFGPPP", **overrides))
    assert sum(isinstance(m, KimiDelta) for m in model.modules()) == 3
    tokens = torch.randint(0, 300, (2, 24))
    model(tokens, tokens.roll(-1, 1)).loss.backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []
    model = HybridCED(small(layout="KKKFGPPP", mtp_steps=0, **overrides)).eval()
    a = torch.randint(1, 300, (1, 24))
    b = a.clone()
    b[0, 18] = (b[0, 18] + 7) % 300
    with torch.no_grad():
        torch.testing.assert_close(model(a).logits[0, :18], model(b).logits[0, :18], atol=1e-5, rtol=0)


def test_kda_reference_is_a_decaying_delta_rule():
    """One head, two steps, worked by hand: S1 = b1 k1 v1^T; S2 = S1 e^g2 + b2 k2 (v2 - k2^T S1 e^g2)^T."""
    torch.manual_seed(0)
    q, k = torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4)
    v, g, beta = torch.randn(1, 2, 1, 3), -torch.rand(1, 2, 1, 4), torch.rand(1, 2, 1)
    out = kda_reference(q, k, v, g, beta)
    qn, kn = torch.nn.functional.normalize(q, dim=-1) * 0.5, torch.nn.functional.normalize(k, dim=-1)
    s1 = beta[0, 0, 0] * torch.outer(kn[0, 0, 0], v[0, 0, 0])
    decayed = s1 * g[0, 1, 0, :, None].exp()
    s2 = decayed + beta[0, 1, 0] * torch.outer(kn[0, 1, 0], v[0, 1, 0] - kn[0, 1, 0] @ decayed)
    torch.testing.assert_close(out[0, 0, 0], qn[0, 0, 0] @ s1)
    torch.testing.assert_close(out[0, 1, 0], qn[0, 1, 0] @ s2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and fla")
def test_kda_chunk_kernel_matches_reference():
    torch.manual_seed(0)
    cfg = small(layout="KKKFGPPP", backend="cuda")
    layer = KimiDelta(cfg).cuda()
    layer.reset_parameters()
    x = torch.randn(2, 200, cfg.hidden_size, device="cuda")
    with torch.autocast("cuda", torch.bfloat16):
        fast = layer(x, None)
        layer.cfg = small(layout="KKKFGPPP", backend="torch")
        slow = layer(x, None)
    torch.testing.assert_close(fast.float(), slow.float(), atol=3e-2, rtol=3e-2)


# ---- Selected architecture (kda_final): decoder-skipping prefill, fused relative logits ----


def final_like(**overrides):
    """kda_final at toy size: KDA encoder ending in F, NoPE everywhere with relative logits, encoder
    convs, both n-gram modules in the encoder, bridge=last."""
    values = dict(layout="KKKFGPPP", rotary_dim=0, rel_bias=True, short_conv="kv+canon+post",
                  short_conv_scope="encoder", ngram_layers=(2, 4), mtp_steps=0)
    return small(**(values | overrides))


def _scrambled_decoder_inputs(model, tokens, upto):
    """Logits with the decoder's input residual replaced by noise at positions < ``upto``."""
    encoder = model.config.encoder_layers

    def scramble(module, args):
        residual = args[0].clone()
        residual[:, :upto] = torch.randn_like(residual[:, :upto]) * 3
        return (residual, *args[1:])

    handle = model.layers[encoder].register_forward_pre_hook(scramble)
    try:
        with torch.no_grad():
            return model(tokens).logits
    finally:
        handle.remove()


@pytest.mark.parametrize("rel_layers", ["SFGP", "SFG"])
def test_selected_architecture_can_skip_the_decoder_in_prefill(rel_layers):
    """No decoder computation reads a decoder state of an earlier token: scrambling the decoder's input
    at positions < t leaves every logit at positions >= t unchanged."""
    torch.manual_seed(0)
    model = HybridCED(final_like(rel_layers=rel_layers)).eval()
    assert model.decoder_skip_blockers() == []
    tokens = torch.randint(1, 300, (2, 32))
    with torch.no_grad():
        clean = model(tokens).logits
    scrambled = _scrambled_decoder_inputs(model, tokens, upto=24)
    torch.testing.assert_close(scrambled[:, 24:], clean[:, 24:], atol=1e-5, rtol=0)
    assert (scrambled[:, :24] - clean[:, :24]).abs().max() > 1e-2  # the scramble does reach the decoder


@pytest.mark.parametrize("overrides,reason", [({"ngram_layers": (2, 6)}, "n-gram"),
                                              ({"short_conv_scope": "all"}, "canon/post"),
                                              ({"bridge": "none"}, "bridge=none")])
def test_decoder_skip_blockers_are_reported_and_real(overrides, reason):
    torch.manual_seed(0)
    model = HybridCED(final_like(**overrides)).eval()
    assert any(reason in blocker for blocker in model.decoder_skip_blockers())
    tokens = torch.randint(1, 300, (2, 32))
    with torch.no_grad():
        clean = model(tokens).logits
    assert (_scrambled_decoder_inputs(model, tokens, upto=24)[:, 24:] - clean[:, 24:]).abs().max() > 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("backend", ["flex", "triton"])
@pytest.mark.parametrize("kind", ["S", "F", "F_short"])
def test_fused_relative_attention_matches_dense(kind, backend):
    """FP32 inputs: the Triton split path (band kernel + Triton far part, LSE merge) and FlexAttention
    against the dense reference. "F": length > extent (both parts); "F_short": extent covers it all;
    "S": window < extent (the window bounds the band)."""
    from ohara.kernels.attention import relative_bias_attention, window_mask
    from ohara.models.hybrid.model import biased_attention

    torch.manual_seed(0)
    batch, length, heads, kv_heads, dim, window = 2, 512, 4, 2, 64, 64
    extent = 640 if kind == "F_short" else 96
    q, k, v = (torch.randn(batch, length, h, dim, device="cuda", requires_grad=True)
               for h in (heads, kv_heads, kv_heads))
    logits = torch.randn(batch, heads, length, extent, device="cuda", requires_grad=True)
    w = window if kind == "S" else 0
    fast = relative_bias_attention(q, k, v, logits, window=w, backend=backend)
    allowed = window_mask(length, w or length, q.device)[None]
    bias = relative_bias(logits.transpose(1, 2), torch.eye(extent, device="cuda"), extent)
    slow = biased_attention(q, k, v, allowed, bias)
    # Triton runs FP32 dots as TF32: compare at TF32 accuracy.
    tol = 2e-3 if backend == "flex" else 1e-2
    torch.testing.assert_close(fast, slow, atol=tol, rtol=tol)
    grad = torch.randn_like(fast)
    first = torch.autograd.grad(fast, (q, k, v, logits), grad)
    second = torch.autograd.grad(slow, (q, k, v, logits), grad)
    for a, b in zip(first, second):
        torch.testing.assert_close(a, b, atol=2.5 * tol, rtol=2.5 * tol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("far", ["auto", "triton"])
@pytest.mark.parametrize("window", [0, 128])
def test_relative_attention_bf16_matches_fp32_reference(far, window, logits_dtype):
    """The training path: BF16 q/k/v, FP32 (B, L, H, E) logits, MQA (FA4 far part on SM100 under "auto")."""
    from ohara.kernels import attention
    from ohara.kernels.attention import relative_attention, window_mask
    from ohara.models.hybrid.model import biased_attention

    torch.manual_seed(0)
    batch, length, heads, dim, extent = 2, 1024, 8, 128, 256
    q = torch.randn(batch, length, heads, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k, v = (torch.randn(batch, length, 1, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            for _ in range(2))
    logits = torch.randn(batch, length, heads, extent, device="cuda", dtype=logits_dtype, requires_grad=True)
    attention._FAR_BACKEND, previous = far, attention._FAR_BACKEND
    try:
        fast = relative_attention(q, k, v, logits, window=window)
        grad = torch.randn_like(fast)
        first = torch.autograd.grad(fast, (q, k, v, logits), grad)
    finally:
        attention._FAR_BACKEND = previous
    inputs = [t.detach().float().requires_grad_() for t in (q, k, v, logits)]
    allowed = window_mask(length, window or length, q.device)[None]
    slow = biased_attention(*inputs[:3], allowed, relative_bias(inputs[3], torch.eye(extent, device="cuda"), extent))
    second = torch.autograd.grad(slow, inputs, grad.float())
    torch.testing.assert_close(fast.float(), slow, atol=2e-2, rtol=2e-2)
    for name, a, b in zip("qkvr", first, second):
        cosine = torch.nn.functional.cosine_similarity(a.float().flatten(), b.flatten(), dim=0)
        assert cosine > 0.999, f"d{name} cosine {cosine:.5f}"
        assert (a.float() - b).abs().max() <= 0.05 * b.abs().max() + 1e-3, f"d{name}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and fla")
def test_selected_architecture_fast_path_matches_reference():
    torch.manual_seed(0)
    model = HybridCED(final_like(backend="cuda", rel_layers="SFG")).cuda()
    reference = HybridCED(final_like(backend="torch", rel_layers="SFG")).cuda()
    reference.load_state_dict(model.state_dict())
    tokens = torch.randint(1, 300, (2, 256), device="cuda")
    # BF16 autocast, as in training (the grouped CUDA experts need BF16): compare within BF16 noise.
    with torch.autocast("cuda", torch.bfloat16):
        fast = model(tokens, tokens.roll(-1, 1))
        slow = reference(tokens, tokens.roll(-1, 1))
    torch.testing.assert_close(fast.loss, slow.loss, atol=2e-2, rtol=1e-2)
    fast.loss.backward()
    slow.loss.backward()
    # n-gram modules are excluded: their fused kernels round differently in BF16 and their sigmoid gate
    # amplifies it (covered by test_hybrid_kernels.py::test_ngram_kernels_match_torch_block). The mHC
    # mixers' 3 + 12 scalars (``*_mixer.scale/base``) are excluded too: their gradient is a sum over
    # every token of nearly cancelling terms, so BF16 rounding dominates it (cosine 0.8 or even negative
    # with the earlier FlexAttention path as well); routers (discrete top-k on BF16 inputs) get 0.95.
    bad = []
    for (name, a), b in zip(model.named_parameters(), reference.parameters()):
        noisy = name.startswith("ngrams.") or name.endswith(("_mixer.scale", "_mixer.base"))
        if a.grad is not None and b.grad.norm() > 1e-6 and not noisy:
            cosine = torch.nn.functional.cosine_similarity(a.grad.flatten().float(), b.grad.flatten().float(), dim=0)
            if cosine <= (0.95 if name.endswith("router.weight") else 0.98):
                bad.append(f"{name}: {cosine:.4f}")
    assert not bad, "gradient cosine below threshold: " + ", ".join(bad)
