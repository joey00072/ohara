"""Batch sources for pretraining: the interface, ``make_loader``, a token-bin loader, synthetic data.

Interface (W4's ``ohara.pretrain.data.MixtureBatches`` is the real one): a source is built for
one sequence reader (``Mesh.batch_rank`` of ``dims.batch``; CP and TP ranks of a reader share
its sequences) and yields ``(inputs, targets)`` int64 CPU tensors of shape (micro_batch, seq_len).
Its whole position is ``state_dict()``, a small JSON-able dict that is the same on every
rank; ``load_state_dict`` restores it. Positions count global sequences, so a run resumed
with a different world size continues at the same sample as long as the global batch is
unchanged.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from ohara.tokenbin import DTYPES, read_token_bin_metadata


class BatchSource(Protocol):
    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]: ...

    def state_dict(self) -> dict: ...

    def load_state_dict(self, state: dict) -> None: ...


class _GlobalSequences:
    """Rank ``rank`` takes sequences [s + rank * B, s + (rank + 1) * B) of each global micro-batch."""

    def __init__(self, seq_len, micro_batch, rank, world, seed):
        self.seq_len, self.micro_batch, self.rank, self.world, self.seed = seq_len, micro_batch, rank, world, seed
        self.sequences = 0

    def _indices(self):
        start = self.sequences + self.rank * self.micro_batch
        self.sequences += self.world * self.micro_batch
        return range(start, start + self.micro_batch)

    def state_dict(self):
        return {"sequences": self.sequences, "seq_len": self.seq_len, "seed": self.seed}

    def load_state_dict(self, state):
        if state["seq_len"] != self.seq_len or state["seed"] != self.seed:
            raise ValueError(f"data state {state} does not match seq_len={self.seq_len} seed={self.seed}")
        self.sequences = int(state["sequences"])


class TokenBinBatches(_GlobalSequences):
    """Blocks of seq_len + 1 tokens from an ohara.tokenbin corpus, permuted per epoch.

    Temporary: no document packing or mixtures. The permutation is affine (a * i + c mod n,
    a coprime to n), so it costs no memory at any corpus size; nothing is hashed on resume.
    """

    def __init__(self, path, seq_len, micro_batch, rank, world, seed=0):
        super().__init__(seq_len, micro_batch, rank, world, seed)
        metadata = read_token_bin_metadata(path)
        count = int(metadata["tokens"])
        # ohara.tokenbin records its dtype; W4's uint32 shards record only the token count.
        name = metadata.get("dtype") or {2: "uint16", 4: "uint32"}[Path(path).stat().st_size // max(count, 1)]
        dtype = DTYPES[str(name)]
        self.tokens = np.memmap(path, dtype=dtype, mode="r", shape=(count,))
        self.blocks = self.tokens.size // (seq_len + 1)
        if self.blocks < world * micro_batch:
            raise ValueError(f"{path} has {self.blocks} blocks, fewer than one global micro-batch")
        self._epoch = None

    def _block(self, index):
        epoch, position = divmod(index, self.blocks)
        if epoch != self._epoch:
            rng = np.random.default_rng([self.seed, epoch])
            while True:
                a = int(rng.integers(1, max(2, self.blocks)))
                if math.gcd(a, self.blocks) == 1:
                    break
            self._epoch, self._affine = epoch, (a, int(rng.integers(0, self.blocks)))
        a, c = self._affine
        return (a * position + c) % self.blocks

    def next_batch(self):
        size = self.seq_len + 1
        rows = [np.asarray(self.tokens[b * size:(b + 1) * size], dtype=np.int64)
                for b in map(self._block, self._indices())]
        block = torch.from_numpy(np.stack(rows))
        return block[:, :-1], block[:, 1:]


class SyntheticBatches(_GlobalSequences):
    """Each sequence repeats a random pattern of 8-64 tokens: learnable, so loss falls fast."""

    def __init__(self, vocab_size, seq_len, micro_batch, rank, world, seed=0):
        super().__init__(seq_len, micro_batch, rank, world, seed)
        self.vocab_size = vocab_size

    def next_batch(self):
        rows = []
        for index in self._indices():
            generator = torch.Generator().manual_seed(self.seed * 1_000_003 + index)
            period = int(torch.randint(8, 65, (), generator=generator))
            pattern = torch.randint(0, self.vocab_size, (period,), generator=generator)
            rows.append(pattern.repeat(math.ceil((self.seq_len + 1) / period))[:self.seq_len + 1])
        block = torch.stack(rows)
        return block[:, :-1], block[:, 1:]


def make_loader(model_cfg, cfg, mesh):
    """``cfg.data.source``: "synthetic", a W4 mixture manifest (.json), the same manifest read
    through Zephon (``"zephon:<manifest.json>?lanes=..&chunk=..&workers=.."``, see
    ``ohara.pretrain.zephon_data.from_source``), or one token file (an ohara.tokenbin bin, or a
    single W4 uint32 shard)."""
    source, b = cfg.data.source, cfg.batch
    args = (b.seq_len, b.micro_batch, mesh.batch_rank, mesh.dims.batch)
    if source == "synthetic":
        return SyntheticBatches(model_cfg.vocab_size, *args, seed=cfg.data.seed)
    if source.startswith("zephon:"):
        from .zephon_data import from_source

        return from_source(source, *args, seed=cfg.data.seed, prefetch=cfg.data.prefetch)
    if source.endswith(".json"):
        from .data import MixtureBatches

        return MixtureBatches(source, *args, seed=cfg.data.seed, prefetch=cfg.data.prefetch)
    return TokenBinBatches(source, *args, seed=cfg.data.seed)
