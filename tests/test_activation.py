import pytest
import torch

from ohara.distributed.activation import apply_activation, parse
from ohara.models.hybrid import Config, HybridCED


def small(**overrides):
    values = dict(vocab_size=300, hidden_size=64, layout="SSSFGPPGPP", encoder_layers=4, num_heads=2,
                  head_dim=32, window=8, topk=6, ngram_dim=64, ngram_vocab=101, num_experts=8, top_k=2,
                  expert_dim=32, backend="torch", selection_chunk=16, residual="mhc_identity", bridge="last",
                  decoder_local="forced", global_rope=True, ngram_layers=(2, 6), quantile_balancing=True,
                  optimizer_layout="qwen", gated_norm=True, mtp_steps=0)
    return Config(**(values | overrides))


def step(spec, tokens, micro_batches=2):
    torch.manual_seed(0)
    model = HybridCED(small())
    apply_activation(model, spec)
    for _ in range(micro_batches):
        model(tokens, tokens.roll(-1, 1)).loss.backward()
    experts = [m for m in model.modules() if hasattr(m, "expert_counts")]
    return ({n: p.grad for n, p in model.named_parameters()}, [m.expert_counts.clone() for m in experts],
            [m.qb_samples.clone() for m in experts])


@pytest.mark.parametrize("spec", ["ngram", "layers", "layers=3", "ngram,layers=5", "sac", "sac_attn=4,ngram",
                                  "moe", "moe_full=3,mixers", "mixers=4"])
def test_policies_are_exact_and_count_once(spec):
    tokens = torch.randint(0, 300, (2, 40))
    grads, counts, samples = step("none", tokens)
    grads2, counts2, samples2 = step(spec, tokens)
    for name, grad in grads.items():
        torch.testing.assert_close(grads2[name], grad, atol=1e-6, rtol=1e-5, msg=name)
    assert all(torch.equal(a, b) for a, b in zip(counts, counts2))
    assert all(a.shape == b.shape and torch.equal(a, b) for a, b in zip(samples, samples2))
    assert samples[0].size(0) == 2 * tokens.numel()


def test_parse():
    assert parse("none") == {} and parse("") == {}
    assert parse("ngram, layers=8,budget=0.5") == {"ngram": None, "layers": 8, "budget": 0.5}
    with pytest.raises(ValueError):
        parse("layers,sac")
    with pytest.raises(ValueError):
        parse("bogus")
