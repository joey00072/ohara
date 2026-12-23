"""SFT checkpoint reconstruction and vocabulary resizing."""

import tempfile
import unittest
from pathlib import Path

import torch

from examples.train_sft import load_pretrained
from ohara.models.llama import Config, Llama


def write_checkpoint(directory: Path, config: Config) -> tuple[Path, Llama]:
    model = Llama(config)
    path = directory / "base.pt"
    torch.save({"model": model.state_dict(), "idx": 10}, path)
    return path, model


class LoadPretrainedTests(unittest.TestCase):
    def base_config(self, **overrides):
        options = {
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "max_sequence_length": 96,
            "num_hidden_layers": 3,
            "num_attention_heads": 2,
            "dropout": 0.0,
        }
        options.update(overrides)
        return Config(**options)

    def test_recovers_architecture_and_weights_from_wrapped_model(self):
        original = Llama(self.base_config())
        state = {f"module._orig_mod.{k}": v for k, v in original.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.pt"
            torch.save({"model": state}, path)
            model, recovered, pretrained_vocab = load_pretrained(path, 128, None)

        self.assertEqual(pretrained_vocab, 128)
        self.assertEqual(recovered.num_hidden_layers, 3)
        self.assertEqual(recovered.hidden_size, 64)
        self.assertEqual(recovered.intermediate_size, 128)
        self.assertEqual(recovered.num_attention_heads, 2)
        self.assertEqual(recovered.max_sequence_length, 96)
        torch.testing.assert_close(
            model.token_emb.weight, original.token_emb.weight
        )
        torch.testing.assert_close(
            model.layers[2].ff.down.weight, original.layers[2].ff.down.weight
        )

    def test_grows_the_vocabulary_for_chat_tokens(self):
        config = self.base_config()
        with tempfile.TemporaryDirectory() as directory:
            path, original = write_checkpoint(Path(directory), config)
            model, _, pretrained_vocab = load_pretrained(path, 136, None)

        self.assertEqual(pretrained_vocab, 128)
        self.assertEqual(model.token_emb.weight.shape[0], 136)
        self.assertEqual(model.vocab_proj.weight.shape[0], 136)
        # Pretrained rows must survive the resize untouched.
        torch.testing.assert_close(
            model.token_emb.weight[:128], original.token_emb.weight
        )
        logits = model(torch.tensor([[135, 4, 7]]))
        self.assertEqual(logits.shape, (1, 3, 136))

    def test_preserves_weight_tying(self):
        config = self.base_config(weight_tying=True)
        with tempfile.TemporaryDirectory() as directory:
            path, _ = write_checkpoint(Path(directory), config)
            model, recovered, _ = load_pretrained(path, 128, None)

        self.assertTrue(recovered.weight_tying)
        self.assertIs(model.vocab_proj.weight, model.token_emb.weight)

    def test_recovers_grouped_query_attention(self):
        config = self.base_config(
            hidden_size=128, num_attention_heads=4, num_key_value_heads=2
        )
        with tempfile.TemporaryDirectory() as directory:
            path, _ = write_checkpoint(Path(directory), config)
            _, recovered, _ = load_pretrained(path, 128, None)

        self.assertEqual(recovered.num_attention_heads, 4)
        self.assertEqual(recovered.num_key_value_heads, 2)

    def test_context_window_can_only_shrink(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _ = write_checkpoint(Path(directory), self.base_config())
            with self.assertRaisesRegex(ValueError, "exceeds the pretrained context window"):
                load_pretrained(path, 128, 512)
            model, recovered, _ = load_pretrained(path, 128, 48)

        self.assertEqual(recovered.max_sequence_length, 48)
        # The rotary buffer must be rebuilt to the new length.
        self.assertEqual(model.freq_cos.shape[0], 96)


if __name__ == "__main__":
    unittest.main()
