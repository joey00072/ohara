"""Validator: the sequence length and metric prefix are its own (eval.seq_len / eval.extra_seq_lens)."""

import contextlib
import json
import math
from types import SimpleNamespace

import numpy as np
import torch

from ohara.pretrain.config import EvalSection
from ohara.pretrain.validation import Validator


def _manifest(tmp_path):
    part = tmp_path / "src" / "val"
    part.mkdir(parents=True)
    np.arange(1, 64 * 64 + 2, dtype=np.uint32).tofile(part / "000000.bin")
    (part / "000000.json").write_text(json.dumps({"tokens": 64 * 64 + 1}))
    path = tmp_path / "val.json"
    path.write_text(json.dumps({"root": str(tmp_path), "sources": {"src": ["src/val"]},
                                "phases": [{"start_tokens": 0, "weights": {"src": 1.0}}]}))
    return path


def test_validator_seq_len_and_prefix(tmp_path):
    cfg = EvalSection(source=str(_manifest(tmp_path)), batches=1, micro_batch=2)
    assert cfg.seq_len == 0 and cfg.extra_seq_lens == ()
    mesh = SimpleNamespace(batch_rank=0, dims=SimpleNamespace(batch=1, data=1), device=torch.device("cpu"))
    table = torch.ones(8192)
    shapes = []

    def module(inputs, targets, loss_chunk_size=None):
        shapes.append(tuple(inputs.shape))
        return SimpleNamespace(loss=torch.tensor(2.0), auxiliary_loss=torch.tensor(0.0))

    run = SimpleNamespace(model=torch.nn.Linear(1, 1), module=module, step_sharded=None)
    for seq_len, prefix in [(16, "val"), (32, "val@32")]:
        shapes.clear()
        v = Validator(cfg, SimpleNamespace(vocab_size=8192), mesh, seq_len, table=table, prefix=prefix)
        out = v.run(run, contextlib.nullcontext(), None)
        assert shapes == [(2, seq_len)]
        assert set(out) == {f"{prefix}/src/loss", f"{prefix}/src/bpb", f"{prefix}/loss", f"{prefix}/bpb"}
        assert math.isclose(out[f"{prefix}/loss"], 2.0)
        assert math.isclose(out[f"{prefix}/bpb"], 2.0 / math.log(2))  # one byte per token
        # a fixed token set: a second run reads the same sequences
        assert v.run(run, contextlib.nullcontext(), None) == out
