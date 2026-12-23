"""Checkpoint publication preserves non-shape config and requested precision."""
import tempfile
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from examples.export_safetensors import export
from ohara.models.llama import Config, Llama


def test_export_restores_checkpoint_config_and_casts_weights():
    config = Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                    num_hidden_layers=1, num_attention_heads=4,
                    num_key_value_heads=2, max_sequence_length=16,
                    moe_shared_exclusive=True)
    model = Llama(config).eval()
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory, "model.pt")
        output = Path(directory, "export")
        torch.save({"model": model.state_dict(), "model_config": asdict(config)}, checkpoint)
        result = export(checkpoint, output, dtype=torch.bfloat16)
        loaded = Llama.from_pretrained(output, dtype=torch.bfloat16).eval()
        assert loaded.config == config
        assert result["config"]["moe_shared_exclusive"] is True
        # Only weights are exported. The loader recomputes rotary tables in FP32.
        assert all(p.dtype == torch.bfloat16 for p in loaded.parameters())
        assert loaded.freq_cos.dtype == loaded.freq_sin.dtype == torch.float32
        for child in model.children():
            child.bfloat16()
        ids = torch.tensor([[1, 2, 3]])
        torch.testing.assert_close(loaded(ids), model(ids), atol=0, rtol=0)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("publish", ["save_pretrained", "export"])
def test_bfloat16_roundtrip_preserves_router_decision(tmp_path, grouped, publish):
    config = Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_attention_heads=2,
        num_hidden_layers=1, moe_num_experts=2, moe_experts_per_tok=1, moe_grouped=grouped,
    )
    model = Llama(config)
    ff = model.layers[0].ff
    gate = ff.router if grouped else ff.gate
    with torch.no_grad():
        # Rounding this bias to +/-1 reverses the winning expert.
        ff.router_bias.copy_(torch.tensor([1.0001, -1.0001]))
        gate.weight.zero_()
        gate.weight[:, :2] = torch.tensor([[-1.0, -0.00005], [1.0, 0.00005]])

    output = tmp_path / "export"
    if publish == "save_pretrained":
        model.save_pretrained(output)
    else:
        checkpoint = tmp_path / "model.pt"
        torch.save({"model": model.state_dict(), "model_config": asdict(config)}, checkpoint)
        export(checkpoint, output, dtype=torch.bfloat16)
    saved = load_file(output / "model.safetensors")
    assert saved["token_emb.weight"].dtype == (torch.bfloat16 if publish == "export" else torch.float32)
    torch.testing.assert_close(saved["layers.0.ff.router_bias"], ff.router_bias, atol=0, rtol=0)

    loaded = Llama.from_pretrained(output, dtype=torch.bfloat16)
    assert all(p.dtype == torch.bfloat16 for p in loaded.parameters())
    restored = loaded.layers[0].ff
    torch.testing.assert_close(restored.router_bias, ff.router_bias, atol=0, rtol=0)
    x = torch.ones(1, 1, config.hidden_size, dtype=torch.bfloat16)
    ff.bfloat16()(x)
    restored.train()(x)
    assert restored.expert_counts.tolist() == ff.expert_counts.tolist() == [1, 0]
