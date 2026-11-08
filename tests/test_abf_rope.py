"""ABF (HybridConfig.long_rope_theta): F/G/P layers use the long RoPE base, S layers keep rope_theta."""

import dataclasses

import torch

from ohara.models.hybrid.decode import Decoder
from tests.test_decode import build, incremental, production_like, tokens_with_eos


def test_default_is_unchanged():
    """long_rope_theta = 0 (and = rope_theta) give exactly the stage-1 model."""
    cfg = production_like()
    tokens = tokens_with_eos(1, 40)
    base = build(cfg)
    same = build(dataclasses.replace(cfg, long_rope_theta=cfg.rope_theta))
    assert base._rope_frequencies_long is None and same._rope_frequencies_long is None
    with torch.no_grad():
        torch.testing.assert_close(base(tokens).logits, same(tokens).logits, atol=0, rtol=0)


def test_long_theta_changes_only_global_layers():
    cfg = production_like()
    abf = dataclasses.replace(cfg, long_rope_theta=1e6)
    base, model = build(cfg), build(abf)
    assert model._rope_frequencies == base._rope_frequencies  # S layers: unchanged base
    assert model._rope_frequencies_long is not None
    assert model._rope_frequencies_long[0] == base._rope_frequencies[0]  # the first pair is base^0 = 1
    assert all(a < b for a, b in zip(model._rope_frequencies_long[1:], base._rope_frequencies[1:]))  # lower freqs
    state = model._pass(16, torch.device("cpu"))
    assert not torch.equal(state.cos_long, state.cos)
    tokens = tokens_with_eos(1, 40)
    with torch.no_grad():
        assert not torch.allclose(base(tokens).logits, model(tokens).logits)
    # an S-only model is unaffected by long_rope_theta
    s_only = dataclasses.replace(cfg, layout="SSSS", encoder_layers=4, bridge="none", ngram_layers=(2,))
    with torch.no_grad():
        torch.testing.assert_close(build(s_only)(tokens).logits,
                                   build(dataclasses.replace(s_only, long_rope_theta=1e6))(tokens).logits,
                                   atol=0, rtol=0)


def test_decode_matches_full_forward_with_abf():
    model = build(production_like(long_rope_theta=1e6))
    tokens = tokens_with_eos(1, 48)[0]
    with torch.no_grad():
        reference = model(tokens[None]).logits[0]
        decoder = Decoder(model)
        cache = decoder.new_cache(3, 64)
        logits = incremental(decoder, cache, tokens, row=2, splits=(5, 12, 30), max_keys=64)
    torch.testing.assert_close(logits, reference, atol=2e-5, rtol=1e-5)


def test_cp_projection_uses_long_theta():
    """long_context._project rotates F/G/P queries/keys with the long base, S with rope_theta, matching the
    native forward's tables."""
    from ohara.pretrain import long_context as lc

    model = build(production_like(long_rope_theta=1e6))
    cfg = model.config
    length = 24
    positions = torch.arange(length)
    state = model._pass(length, torch.device("cpu"))
    x = torch.randn(1, length, cfg.hidden_size)
    attention = {}
    for module in model.modules():
        kind = getattr(module, "kind", None)
        if kind in ("S", "F") and kind not in attention and hasattr(module, "q_norm"):
            attention[kind] = module
    with torch.no_grad():
        for kind, module in attention.items():
            q = lc._project(module, x, x, positions, None)[0]
            if cfg.optimizer_layout == "qwen":
                raw = module.q(x).unflatten(-1, (cfg.num_heads, cfg.head_dim))
            else:
                raw = module.q_gate(x).unflatten(-1, (cfg.num_heads, 2 * cfg.head_dim)).chunk(2, -1)[0]
            raw = module.q_norm(raw)
            expected = state.rope(raw) if kind == "S" else state.rope_long(raw)
            torch.testing.assert_close(q, expected, atol=1e-5, rtol=1e-5)


def test_hf_export_round_trip_keeps_long_theta(tmp_path):
    """export_hf -> config.json carries long_rope_theta; load_hf rebuilds the ABF model with identical logits."""
    import json

    from ohara.pretrain.export import config_from_dict, export_hf, load_hf

    model = build(production_like(long_rope_theta=1e6))
    cfg = model.config
    out = export_hf(model.state_dict(), cfg, tmp_path, dtype=None, max_shard_size="100KB")
    payload = json.loads((out / "config.json").read_text())
    assert payload["long_rope_theta"] == 1e6 and payload["rope_theta"] == cfg.rope_theta
    assert config_from_dict(payload) == cfg
    assert "ABF" in (out / "README.md").read_text()
    loaded = load_hf(out)
    assert loaded._rope_frequencies_long == model._rope_frequencies_long
    tokens = tokens_with_eos(2, 40)
    with torch.no_grad():
        torch.testing.assert_close(loaded(tokens).logits, model(tokens).logits, atol=0, rtol=0)


def test_cp_forward_runs_block_pre_hooks():
    """The CP forward must fire each block's forward pre-hooks (StepSharded gathers a block's weights there):
    with every layer's weights corrupted until its pre-hook restores them, CP and native losses still agree."""
    from ohara.pretrain import long_context as lc

    model = build(production_like(long_rope_theta=1e6, z_loss=1e-4, fp32_residual=False))
    tokens = tokens_with_eos(2, 48)
    targets = torch.roll(tokens, -1, 1)
    with torch.no_grad():
        reference = model(tokens, targets).loss
    saved = {id(layer): {n: p.detach().clone() for n, p in layer.named_parameters()} for layer in model.layers}
    calls = []

    def restore(layer, args):
        calls.append(id(layer))
        with torch.no_grad():
            for n, p in layer.named_parameters():
                p.copy_(saved[id(layer)][n])

    for layer in model.layers:
        layer.register_forward_pre_hook(restore)

    def corrupt():
        with torch.no_grad():
            for layer in model.layers:
                for p in layer.parameters():
                    p.normal_()

    for recompute in ("none", "selective"):
        corrupt()
        calls.clear()
        with torch.no_grad():
            loss = lc.forward(model, tokens, targets, recompute=recompute).loss
        assert calls == [id(layer) for layer in model.layers]
        torch.testing.assert_close(loss, reference, atol=1e-5, rtol=1e-5)


def test_recompute_replay_does_not_double_count_qb_parts():
    """Selective recompute replays the MoE block in backward; its routing samples (``qb_parts``, the list the
    trainer's quantile solve reads) and expert counts must not be appended twice."""
    from ohara.pretrain import long_context as lc

    model = build(production_like(long_rope_theta=1e6)).train()
    experts = [m for m in model.modules() if hasattr(m, "expert_counts")]
    for m in experts:  # what ohara.distributed.expert_parallel installs: samples as a list of blocks
        m.qb_parts = []
        m._accumulate_qb = (lambda mod: lambda logits, alpha, valid=None: mod.qb_parts.append(logits))(m)
    tokens = tokens_with_eos(1, 40)
    targets = torch.roll(tokens, -1, 1)
    out = lc.forward(model, tokens, targets, recompute="selective")
    after_forward = [len(m.qb_parts) for m in experts]
    counts = [m.expert_counts.clone() for m in experts]
    out.loss.backward()
    assert [len(m.qb_parts) for m in experts] == after_forward and min(after_forward) >= 1
    assert all(torch.equal(m.expert_counts, c) for m, c in zip(experts, counts))
