import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from ohara.tokenizer import get_token_bytes, load_tokenizer


class DummyTokenizer:
    def __init__(
        self,
        name_or_path: str,
        *,
        pad_token_id: int | None = 0,
        eos_token_id: int | None = 2,
        eos_token: str | None = "<eos>",
    ):
        self.name_or_path = name_or_path
        self.pad_token_id = pad_token_id
        self.pad_token = None if pad_token_id is None else "<pad>"
        self.eos_token_id = eos_token_id
        self.eos_token = eos_token
        self.bos_token_id = 1
        self.padding_side = None
        self.all_special_ids = [0, 1, 2]
        self.all_special_tokens = ["<pad>", "<bos>", "<eos>"]
        self._decode_map = {
            0: "<pad>",
            1: "<bos>",
            2: "<eos>",
            3: "A",
            4: "z",
        }

    def __len__(self):
        return len(self._decode_map)

    def decode(self, ids, skip_special_tokens=False):
        if skip_special_tokens:
            ids = [i for i in ids if i not in self.all_special_ids]
        return "".join(self._decode_map.get(i, "") for i in ids)


class TokenizerTests(unittest.TestCase):
    def test_load_tokenizer_source_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "tokenizer_config.json").write_text("{}")
            for prefer_hf, source, identifier in [(True, "hf", "hf-model"), (False, "local", tmp)]:
                tokenizer = DummyTokenizer(identifier)
                with self.subTest(source=source), patch(
                    "ohara.tokenizer.AutoTokenizer.from_pretrained", return_value=tokenizer
                ) as load:
                    result = load_tokenizer(hf_name="hf-model", tokenizer_dir=tmp, prefer_hf=prefer_hf)
                    self.assertEqual(result.source, source)
                    self.assertIs(result.tokenizer, tokenizer)
                    load.assert_called_once()
                    self.assertEqual(load.call_args.args[0], identifier)

    def test_load_tokenizer_falls_back_to_local_when_hf_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "tokenizer.json").write_text("{}")
            local = DummyTokenizer("local")
            with patch(
                "ohara.tokenizer.AutoTokenizer.from_pretrained",
                side_effect=[OSError("network unavailable"), local],
            ) as load:
                result = load_tokenizer(hf_name="hf-model", tokenizer_dir=tmp)

            self.assertEqual([call.args[0] for call in load.call_args_list], ["hf-model", tmp])
            self.assertEqual(result.source, "local")
            self.assertIs(result.tokenizer, local)

    def test_bytelevel_split_utf8_counts_raw_bytes(self):
        from tokenizers import Tokenizer, models, pre_tokenizers, decoders
        from transformers import PreTrainedTokenizerFast
        alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
        backend = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
        ids = tokenizer.encode("é", add_special_tokens=False)
        self.assertEqual(len(ids), 2)
        self.assertEqual(int(get_token_bytes(tokenizer)[ids].sum()), 2)

    def test_get_token_bytes_zeroes_special_tokens(self):
        tokenizer = DummyTokenizer("dummy")
        token_bytes = get_token_bytes(tokenizer)
        self.assertTrue(torch.equal(token_bytes[:3], torch.zeros(3, dtype=torch.int32)))
        self.assertEqual(int(token_bytes[3].item()), 1)
        self.assertEqual(int(token_bytes[4].item()), 1)

    def test_get_token_bytes_cache_roundtrip(self):
        tokenizer = DummyTokenizer("dummy")
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp).joinpath("token_bytes.pt")
            bytes_first = get_token_bytes(tokenizer, cache_path=cache_path)
            self.assertTrue(cache_path.exists())
            bytes_second = get_token_bytes(tokenizer, cache_path=cache_path)
            self.assertTrue(torch.equal(bytes_first.cpu(), bytes_second.cpu()))
            self.assertEqual(list(Path(tmp).glob(".*.tmp-*")), [])
            with self.assertRaises(ValueError):
                get_token_bytes(DummyTokenizer("different"), cache_path=cache_path)


if __name__ == "__main__":
    unittest.main()
