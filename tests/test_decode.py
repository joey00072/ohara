"""KV-cache decoding (ohara.models.hybrid.decode) equals full recompute at every position."""

import dataclasses

import pytest
import torch

from ohara.models.hybrid import Config, HybridCED
from ohara.models.hybrid.decode import Decoder

EOS = 5


def production_like(**overrides):
    """The production layout pattern at toy size: S/F encoder, G/P decoder with bridge=last,
    global RoPE, mhc_identity, GatedNorm, qwen layout, fused norm/RoPE, two n-gram modules,
    quantile-balanced MoE; window/topk small so the selection is active."""
    values = dict(vocab_size=300, hidden_size=64, layout="SSSFSFGPPPGPP", encoder_layers=6, num_heads=4,
                  head_dim=32, swa_kv_heads=1, global_kv_heads=1, rotary_dim=16, global_rope=True, window=8,
                  topk=6, bridge="last", decoder_local="forced", residual="mhc_identity", branches=4,
                  residual_rank=8, gated_norm=True, optimizer_layout="qwen", fused_norm_rope=True,
                  ngram_layers=(2, 8), ngram_dim=64, ngram_vocab=101, ngram_heads=2, num_experts=8, top_k=2,
                  expert_dim=32, quantile_balancing=True, mtp_steps=0, eos_token_id=EOS, backend="torch")
    return Config(**(values | overrides))


def build(cfg, seed=0, device="cpu", dtype=torch.float32):
    torch.manual_seed(seed)
    model = HybridCED(cfg).eval()
    with torch.no_grad():  # zero-initialized norms/biases would hide bugs: perturb everything small
        for parameter in model.parameters():
            if parameter.dim() <= 2:
                parameter.add_(torch.randn_like(parameter) * 0.1)
        for module in model.modules():
            if hasattr(module, "router_bias"):
                module.router_bias.normal_(0, 0.1)
    return model.to(device=device, dtype=dtype)


def tokens_with_eos(batch, length, seed=1):
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, 300, (batch, length), generator=generator)
    tokens[:, length // 3] = EOS  # n-gram hash reset (and a document boundary with document_mask)
    return tokens


def incremental(decoder, cache, tokens, row, splits, max_keys):
    """Logits from prefill chunks at ``splits`` then one-token decode steps (only ``row`` active)."""
    outputs, start = [], 0
    for stop in splits:
        hidden = decoder.prefill(cache, tokens[None, start:stop], row=row, start=start)
        outputs.append(decoder.logits(hidden)[0])
        start = stop
    for t in range(start, tokens.numel()):
        batch = row + 1
        step = torch.zeros(batch, dtype=torch.long)
        step[row] = tokens[t]
        active = torch.zeros(batch, dtype=torch.bool)
        active[row] = True
        outputs.append(decoder.logits(decoder.decode(cache, step, active, max_keys=max_keys))[row:row + 1])
    return torch.cat(outputs)


@pytest.mark.parametrize("splits", [(1,), (17,), (5, 12, 30), (9, 10, 40, 41)])
def test_prefill_and_decode_match_full_forward(splits):
    model = build(production_like())
    tokens = tokens_with_eos(1, 48)[0]
    with torch.no_grad():
        reference = model(tokens[None]).logits[0]
        decoder = Decoder(model)
        cache = decoder.new_cache(3, 64)
        logits = incremental(decoder, cache, tokens, row=2, splits=splits, max_keys=64)
    torch.testing.assert_close(logits, reference, atol=2e-5, rtol=1e-5)


def test_selection_is_exercised():
    """Changing topk changes the logits, so the comparisons above test the sparse selection."""
    cfg = production_like()
    model = build(cfg)
    other = HybridCED(dataclasses.replace(cfg, topk=2)).eval()
    other.load_state_dict(model.state_dict())
    tokens = tokens_with_eos(1, 48)[0][None]
    with torch.no_grad():
        assert (model(tokens).logits - other(tokens).logits).abs().max() > 1e-3


def test_ragged_batch_decode_matches_full_forward():
    """Rows at different lengths decode together (per-row positions, no padding); a row that
    is inactive for some steps keeps its state."""
    model = build(production_like(), seed=3)
    lengths = [7, 30, 19, 1]
    total = 45
    sequences = tokens_with_eos(len(lengths), total, seed=4)
    with torch.no_grad():
        decoder = Decoder(model)
        cache = decoder.new_cache(len(lengths), 64)
        got = [[] for _ in lengths]
        for row, length in enumerate(lengths):
            hidden = decoder.prefill(cache, sequences[row:row + 1, :length], row=row, start=0)
            got[row].append(decoder.logits(hidden)[0])
        position = list(lengths)
        step = 0
        while any(p < total for p in position):
            # Row 1 pauses every third step.
            active = torch.tensor([p < total and not (row == 1 and step % 3 == 0) for row, p in enumerate(position)])
            tokens = torch.tensor([sequences[row, min(p, total - 1)] for row, p in enumerate(position)])
            logits = decoder.logits(decoder.decode(cache, tokens, active, max_keys=64))
            for row in range(len(lengths)):
                if active[row]:
                    got[row].append(logits[row:row + 1])
                    position[row] += 1
            step += 1
        assert cache.lengths.tolist() == [total] * len(lengths)
        reference = model(sequences).logits
    for row in range(len(lengths)):
        torch.testing.assert_close(torch.cat(got[row]), reference[row], atol=2e-5, rtol=1e-5)


def test_batched_prefill_rows_share_start():
    model = build(production_like(), seed=5)
    tokens = tokens_with_eos(3, 40, seed=6)
    with torch.no_grad():
        decoder = Decoder(model)
        cache = decoder.new_cache(3, 40)
        hidden = torch.cat([decoder.prefill(cache, tokens[:, s:s + 16], start=s) for s in range(0, 40, 16)], 1)
        torch.testing.assert_close(decoder.logits(hidden), model(tokens).logits, atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("overrides", [
    dict(bridge="none"),
    dict(global_rope=False, fused_norm_rope=False),
    dict(residual="gated", gated_norm=False, optimizer_layout="fused", xsa="all"),
    dict(residual="plain", ngram_layers=(), quantile_balancing=False),
    dict(swa_kv_heads=2, global_kv_heads=2),
    dict(topk=0),
])
def test_other_supported_options(overrides):
    model = build(production_like(**overrides), seed=7)
    tokens = tokens_with_eos(1, 36, seed=8)[0]
    with torch.no_grad():
        decoder = Decoder(model)
        cache = decoder.new_cache(1, 40)
        logits = incremental(decoder, cache, tokens, row=0, splits=(11, 20), max_keys=40)
        torch.testing.assert_close(logits, model(tokens[None]).logits[0], atol=2e-5, rtol=1e-5)


def test_document_mask_if_available():
    if "document_mask" not in {f.name for f in dataclasses.fields(Config)}:
        pytest.skip("Config has no document_mask yet")
    model = build(production_like(document_mask=True), seed=9)
    tokens = tokens_with_eos(1, 48, seed=10)[0]
    tokens[30] = EOS
    with torch.no_grad():
        decoder = Decoder(model)
        cache = decoder.new_cache(1, 64)
        logits = incremental(decoder, cache, tokens, row=0, splits=(10, 25), max_keys=64)
        torch.testing.assert_close(logits, model(tokens[None]).logits[0], atol=2e-5, rtol=1e-5)


def test_unsupported_options_raise():
    with pytest.raises(NotImplementedError):
        Decoder(HybridCED(production_like(decoder_local="gated")))
    with pytest.raises(NotImplementedError):
        Decoder(HybridCED(production_like(bridge="fa", layout="SSSFSFGPPPGPP")))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_bf16_matches_full_forward():
    """Production kernels (Triton/FA4 attention, mHC/n-gram kernels, grouped MoE) under BF16
    autocast; dimensions large enough for the kernels' constraints."""
    cfg = production_like(hidden_size=256, num_heads=2, head_dim=128, rotary_dim=32, ngram_dim=256,
                          residual_rank=32, expert_dim=64, num_experts=16, top_k=4, window=16, topk=32,
                          backend="cuda", attention_backend="triton")
    model = build(cfg, device="cuda", dtype=torch.bfloat16)
    tokens = torch.randint(0, 300, (2, 160), device="cuda")
    tokens[:, 50] = EOS
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        reference = model(tokens).logits.float()
        decoder = Decoder(model)
        cache = decoder.new_cache(2, 256, dtype=torch.bfloat16)
        hidden = decoder.prefill(cache, tokens[:, :100], start=0)
        got = [decoder.logits(hidden).float()]
        hidden = decoder.prefill(cache, tokens[:, 100:130], start=100)
        got.append(decoder.logits(hidden).float())
        active = torch.ones(2, dtype=torch.bool, device="cuda")
        for t in range(130, 160):
            got.append(decoder.logits(decoder.decode(cache, tokens[:, t], active, max_keys=256)).float()[:, None])
        # The noise floor: the same full forward on a shorter sequence (BF16 kernels round
        # differently per shape; the n-gram sqrt gate and the routing amplify it).
        floor = (model(tokens[:, :130]).logits.float() - reference[:, :130]).abs().mean()
    got = torch.cat(got, 1)
    error = (got - reference).abs()
    assert error.mean() <= 4 * floor + 1e-3, (error.mean().item(), floor.item())
    agree = (got.argmax(-1) == reference.argmax(-1)).float().mean()
    assert agree > 0.95
    # One chunk for the whole sequence runs exactly the model's operations.
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        cache = decoder.new_cache(2, 256, dtype=torch.bfloat16)
        whole = decoder.logits(decoder.prefill(cache, tokens, start=0)).float()
    torch.testing.assert_close(whole, reference, atol=1e-3, rtol=0)


def test_ragged_batched_prefill_then_decode():
    """Right-padded prompts prefilled together into scattered rows equal each row alone."""
    model = build(production_like(), seed=11)
    lengths = [5, 23, 12]
    tokens = tokens_with_eos(3, 30, seed=12)
    rows = [3, 0, 2]
    with torch.no_grad():
        decoder = Decoder(model)
        cache = decoder.new_cache(4, 48)
        padded = tokens.clone()
        for b, n in enumerate(lengths):
            padded[b, n:] = 7
        hidden = decoder.prefill(cache, padded[:, :24], row=rows, start=0, lengths=torch.tensor(lengths))
        for b, n in enumerate(lengths):
            reference = model(tokens[b:b + 1, :n + 6]).logits[0]
            torch.testing.assert_close(decoder.logits(hidden[b, :n]), reference[:n], atol=2e-5, rtol=1e-5)
        assert cache.lengths[rows].tolist() == lengths
        got = [[] for _ in lengths]
        for t in range(6):
            step = torch.zeros(4, dtype=torch.long)
            active = torch.zeros(4, dtype=torch.bool)
            for b, n in enumerate(lengths):
                step[rows[b]], active[rows[b]] = tokens[b, n + t], True
            logits = decoder.logits(decoder.decode(cache, step, active, max_keys=48))
            for b in range(3):
                got[b].append(logits[rows[b]])
        for b, n in enumerate(lengths):
            reference = model(tokens[b:b + 1, :n + 6]).logits[0]
            torch.testing.assert_close(torch.stack(got[b]), reference[n:n + 6], atol=2e-5, rtol=1e-5)


def test_mixers_get_contiguous_residuals_in_batched_decode():
    """The mHC kernels read the residual as a contiguous (rows, branches * dim) matrix; a time-slice
    view (the n-gram output in decode) gave rows 1.. of a batched decode shifted memory on GPU (E7).
    The CPU reference path tolerates views, so check contiguity directly."""

    cfg = production_like()
    model = build(cfg)
    decoder = Decoder(model)
    cache = decoder.new_cache(rows=3, max_len=64)
    seen = []
    originals = {}
    for cls in {type(layer.attention_mixer) for layer in model.layers} | {type(layer.expert_mixer)
                                                                          for layer in model.layers}:
        if not hasattr(cls, "read"):
            continue
        originals[cls] = cls.read

        def read(self, residual, _orig=cls.read):
            flat = residual.reshape(-1, residual.size(-2) * residual.size(-1))  # what the kernels read
            seen.append(flat.stride(0) == flat.size(1) and flat.stride(1) == 1)
            return _orig(self, residual)
        cls.read = read
    try:
        with torch.no_grad():
            for r, n in enumerate((20, 13, 27)):
                decoder.prefill(cache, tokens_with_eos(1, n, seed=r)[:, :n].clamp_min(6), row=r, start=0)
            seen.clear()
            decoder.decode(cache, torch.tensor([7, 8, 9]), torch.ones(3, dtype=torch.bool), max_keys=64)
    finally:
        for cls, fn in originals.items():
            cls.read = fn
    assert seen and all(seen), f"{seen.count(False)} of {len(seen)} mixer reads got a strided (rows, n*d) view"
