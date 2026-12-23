"""Every model in ohara.models should construct, run, and reject bad configs.

These are shape-and-contract checks, not quality checks: they exist so that a
refactor cannot silently leave a model unable to run.
"""

from __future__ import annotations

import pytest
import torch

from ohara.models.gemma import Gemma, GemmaConfig
from ohara.models.gpt import GPT
from ohara.models.gpt import Config as GPTConfig
from ohara.models.llama import Config as LlamaConfig
from ohara.models.llama import Llama
from ohara.models.mamba import Mamba, MambaConfig
from ohara.models.phi import Phi, PhiConfig
from ohara.models.qwen3 import Qwen3, Qwen3Config
from ohara.models.retnet import Config as RetNetConfig
from ohara.models.retnet import RetNet
from ohara.models.roformer import Config as RoFormerConfig
from ohara.models.roformer import RoFormer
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


@pytest.mark.parametrize(
    "model_cls,config",
    [
        (GPT, GPTConfig(vocab_size=VOCAB, max_sequence_length=16, dropout=0.0)),
        (GPT, GPTConfig(vocab_size=VOCAB, max_sequence_length=16, dropout=0.0, mlp="swiglu")),
        (RoFormer, RoFormerConfig(vocab_size=VOCAB, seq_len=16, dropout=0.0)),
        (RetNet, RetNetConfig(vocab_size=VOCAB, seq_len=16, dropout=0.0)),
        (Transformer, transformer_config()),
        (
            Gemma,
            GemmaConfig(
                vocab_size=VOCAB,
                max_sequence_length=16,
                hidden_size=32,
                num_attention_heads=4,
                num_hidden_layers=2,
            ),
        ),
    ],
    ids=["gpt", "gpt-swiglu", "roformer", "retnet", "transformer", "gemma"],
)
def test_language_model_forward_shape(model_cls, config) -> None:
    model = model_cls(config).eval()
    with torch.no_grad():
        logits = model(token_ids())
    assert logits.shape == (BATCH, SEQ_LEN, VOCAB)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize(
    "model_cls,config",
    [
        (Llama, small_llama_config()),
        (
            Phi,
            PhiConfig(
                vocab_size=VOCAB,
                max_sequence_length=16,
                hidden_size=160,
                num_attention_heads=4,
                num_hidden_layers=2,
                multiple_of=2,
            ),
        ),
        (
            Qwen3,
            Qwen3Config(
                vocab_size=VOCAB,
                max_sequence_length=16,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
            ),
        ),
    ],
    ids=["llama", "phi", "qwen3"],
)
def test_cached_decode_matches_full_forward(model_cls, config) -> None:
    model = model_cls(config).eval()
    ids = token_ids()
    position = 4
    with torch.no_grad():
        full = model(ids)
        cache = model.build_kv_cache(BATCH)
        prefill = model(ids[:, :position], cache, 0)
        step = model(ids[:, position : position + 1], cache, position)

    assert full.shape == (BATCH, SEQ_LEN, VOCAB)
    assert torch.isfinite(full).all()
    torch.testing.assert_close(prefill, full[:, :position], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(step[:, -1], full[:, position], rtol=1e-4, atol=1e-4)


def test_mamba_forward_shape() -> None:
    model = Mamba(MambaConfig(d_model=32, n_layers=2)).eval()
    with torch.no_grad():
        out = model(torch.randn(BATCH, SEQ_LEN, 32))
    assert out.shape == (BATCH, SEQ_LEN, 32)
    assert torch.isfinite(out).all()


def test_modeling_lm_save_and_load_round_trip(tmp_path) -> None:
    """The HF hub mixin hands the config back as a dict; loading must still work."""
    model = ModelingLM(transformer_config()).eval()
    ids = token_ids()
    with torch.no_grad():
        before = model(ids)
    assert before.shape == (BATCH, SEQ_LEN, VOCAB)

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


def test_gpt_rejects_unknown_mlp() -> None:
    with pytest.raises(ValueError, match="mlp must be one of"):
        GPT(GPTConfig(vocab_size=VOCAB, mlp="not-an-mlp"))


def test_gpt_rejects_indivisible_head_count() -> None:
    with pytest.raises(ValueError, match="divisible"):
        GPT(GPTConfig(vocab_size=VOCAB, hidden_size=30, num_attention_heads=4))


def test_gpt_rejects_sequence_longer_than_context() -> None:
    model = GPT(GPTConfig(vocab_size=VOCAB, max_sequence_length=16)).eval()
    with pytest.raises(ValueError, match="max_sequence_length"), torch.no_grad():
        model(token_ids(seq_len=17))


def test_roformer_requires_even_head_dim() -> None:
    # 12 / 4 = 3, an odd head dim, which rotary embeddings cannot split in pairs.
    with pytest.raises(ValueError, match="even"):
        RoFormer(RoFormerConfig(vocab_size=VOCAB, d_model=12, num_heads=4))


def test_retnet_requires_divisible_heads() -> None:
    with pytest.raises(ValueError, match="divisible"):
        RetNet(RetNetConfig(vocab_size=VOCAB, d_model=30, num_heads=4))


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
