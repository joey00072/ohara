"""Every model in ohara.models should construct, run, and reject bad configs.

These are shape-and-contract checks, not quality checks: they exist so that a
refactor cannot silently leave a model unable to run.
"""

from __future__ import annotations

import pytest
import torch

from ohara.models.llama import Config as LlamaConfig
from ohara.models.llama import Llama
from ohara.models.qwen3 import Qwen3, Qwen3Config
from ohara.models.transformer import Config as TransformerConfig
from ohara.models.transformer import ModelingLM, Transformer

BATCH, SEQ_LEN, VOCAB = 2, 8, 64


def token_ids(seq_len: int = SEQ_LEN) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.randint(0, VOCAB, (BATCH, seq_len), generator=generator)


def small_llama_config(**overrides) -> LlamaConfig:
    defaults = dict(
        vocab_size=VOCAB,
        max_sequence_length=16,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_hidden_layers=2,
        dropout=0.0,
    )
    return LlamaConfig(**{**defaults, **overrides})


def transformer_config(**overrides) -> TransformerConfig:
    defaults = dict(
        vocab_size=VOCAB,
        seq_len=16,
        d_model=32,
        hidden_dim=64,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
    )
    return TransformerConfig(**{**defaults, **overrides})


def qwen3_config(**overrides) -> Qwen3Config:
    defaults = dict(
        vocab_size=VOCAB,
        max_sequence_length=16,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    return Qwen3Config(**{**defaults, **overrides})


def build_language_models() -> dict[str, torch.nn.Module]:
    """One small instance of every token-in/logits-out model."""
    return {
        "llama": Llama(small_llama_config()),
        "transformer": Transformer(transformer_config()),
        "qwen3": Qwen3(qwen3_config()),
    }


@pytest.mark.parametrize("name", sorted(build_language_models()))
def test_language_model_forward_shape(name: str) -> None:
    model = build_language_models()[name].eval()
    with torch.no_grad():
        logits = model(token_ids())
    assert logits.shape == (BATCH, SEQ_LEN, VOCAB)
    assert torch.isfinite(logits).all()


def test_modeling_lm_wraps_transformer() -> None:
    model = ModelingLM(transformer_config()).eval()
    with torch.no_grad():
        logits = model(token_ids())
    assert logits.shape == (BATCH, SEQ_LEN, VOCAB)


def test_modeling_lm_save_and_load_round_trip(tmp_path) -> None:
    """The HF hub mixin hands the config back as a dict; loading must still work."""
    model = ModelingLM(transformer_config()).eval()
    ids = token_ids()
    with torch.no_grad():
        before = model(ids)

    model.save_pretrained(tmp_path)
    reloaded = ModelingLM.from_pretrained(tmp_path).eval()
    with torch.no_grad():
        after = reloaded(ids)

    assert isinstance(reloaded.config, TransformerConfig)
    torch.testing.assert_close(before, after)


def test_llama_safetensors_save_and_load_round_trip(tmp_path) -> None:
    model = Llama(
        small_llama_config(
            moe_num_experts=4,
            moe_experts_per_tok=2,
            moe_grouped=True,
            moe_num_shared_experts=1,
            moe_gate_fn="sigmoid",
        )
    ).eval()
    ids = token_ids()
    with torch.no_grad():
        before = model(ids)

    model.save_pretrained(tmp_path)
    reloaded = Llama.from_pretrained(tmp_path).eval()
    with torch.no_grad():
        after = reloaded(ids)

    assert (tmp_path / "config.json").is_file()
    assert (tmp_path / "model.safetensors").is_file()
    assert reloaded.config == model.config
    torch.testing.assert_close(before, after)


@pytest.mark.parametrize(
    ("model_name", "position"),
    [("llama", 4), ("qwen3", 4)],
)
def test_cached_decode_matches_full_forward(model_name: str, position: int) -> None:
    """Prefill + one cached step must reproduce the uncached forward pass."""
    model = build_language_models()[model_name].eval()
    ids = token_ids()[:1]

    with torch.no_grad():
        full = model(ids)
        cache = model.build_kv_cache()
        prefill = model(ids[:, :position], cache, 0)
        step = model(ids[:, position : position + 1], cache, position)

    torch.testing.assert_close(prefill[:, -1], full[:, position - 1], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(step[:, -1], full[:, position], rtol=1e-4, atol=1e-4)


def test_llama_scaling_param_groups_sum_to_total() -> None:
    model = Llama(small_llama_config())
    counts = model.num_scaling_params()
    assert (
        counts["token_embeddings"]
        + counts["lm_head"]
        + counts["transformer_matrices"]
        + counts["norms_and_scalars"]
        == counts["total"]
    )
    assert counts["total"] == sum(p.numel() for p in model.parameters())


def test_qwen3_init_zeroes_attention_biases() -> None:
    config = Qwen3Config(vocab_size=32, max_sequence_length=8, hidden_size=16,
                         intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                         num_key_value_heads=1, head_dim=8, attention_bias=True)
    attention = Qwen3(config).layers[0].attn
    for linear in (attention.query, attention.key, attention.value, attention.proj):
        assert torch.count_nonzero(linear.bias) == 0
