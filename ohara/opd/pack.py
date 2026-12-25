"""Pack scored samples into fixed training rows.

Each row holds ``seq_len + 1`` tokens: ``inputs = row[:-1]``, ``targets = row[1:]``. Samples are
placed back to back, each followed by ``<|endoftext|>`` so the model's document mask
(``Config.document_mask``) starts a new document after it, as in SFT packing. A target is trained
(``!= -1``) iff the student sampled it (``mask == 1``) and the teacher scored it (finite
``teacher_logprobs``). ``ref`` / ``old`` hold the teacher / rollout log-probs at the target positions.

First-fit decreasing over a fixed number of rows: what does not fit is returned for the next step
(a sample is never split; one longer than ``seq_len`` is dropped and counted).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ohara.opd.types import Sample
from ohara.qwen3_chat import ENDOFTEXT


@dataclass
class PackedBatch:
    inputs: torch.Tensor    # (rows, seq_len) int64
    targets: torch.Tensor   # (rows, seq_len) int64, -1 = no loss
    ref: torch.Tensor       # (rows, seq_len) float32
    old: torch.Tensor       # (rows, seq_len) float32
    samples: list[list[Sample]] = field(default_factory=list)  # per row

    @property
    def trained_tokens(self) -> int:
        return int((self.targets != -1).sum())


def sample_length(sample: Sample) -> int:
    return len(sample.tokens) + 1  # + EOS


def pack(samples: list[Sample], rows: int, seq_len: int) -> tuple[PackedBatch, list[Sample], list[Sample]]:
    """Returns (batch, leftover, dropped_too_long)."""
    too_long = [s for s in samples if sample_length(s) > seq_len + 1]
    order = sorted((s for s in samples if sample_length(s) <= seq_len + 1), key=sample_length, reverse=True)
    free = [seq_len + 1] * rows
    placed: list[list[Sample]] = [[] for _ in range(rows)]
    leftover = []
    for s in order:
        n = sample_length(s)
        for r in range(rows):
            if free[r] >= n:
                placed[r].append(s)
                free[r] -= n
                break
        else:
            leftover.append(s)
    buf = torch.full((rows, seq_len + 1), ENDOFTEXT, dtype=torch.long)
    targets = torch.full((rows, seq_len), -1, dtype=torch.long)
    ref = torch.zeros(rows, seq_len, dtype=torch.float32)
    old = torch.zeros(rows, seq_len, dtype=torch.float32)
    for r, row in enumerate(placed):
        pos = 0
        for s in row:
            if s.teacher_logprobs is None:
                raise ValueError("pack() needs scored samples (teacher_logprobs)")
            n = len(s.tokens)
            tokens = torch.tensor(s.tokens, dtype=torch.long)
            teacher = torch.tensor(s.teacher_logprobs, dtype=torch.float32)
            buf[r, pos:pos + n] = tokens
            # Token t (t >= 1) is the target of input position pos + t - 1.
            keep = torch.tensor(s.mask, dtype=torch.bool) & torch.isfinite(teacher)
            keep[0] = False
            t = keep.nonzero().squeeze(1)
            targets[r, pos + t - 1] = tokens[t]
            ref[r, pos + t - 1] = teacher[t]
            old[r, pos + t - 1] = torch.tensor(s.logprobs, dtype=torch.float32)[t]
            pos += n + 1  # the EOS after the sample stays untrained
    return PackedBatch(buf[:, :-1].contiguous(), targets, ref, old, placed), leftover, too_long
