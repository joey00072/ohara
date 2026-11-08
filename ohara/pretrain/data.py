"""Deterministic, resumable mixture loader over pre-tokenized uint32 shards (W4).

Layout (written by ``scripts/data/prepare.py``)::

    <root>/<source>/<part>/<index>.bin    little-endian uint32 tokens, every document + EOS
    <root>/<source>/<part>/<index>.json   sidecar; a shard counts only once its sidecar exists
    <root>/<source>/<part>/<index>.mask   SFT shards only: uint8 per token, 1 = supervised target

SFT shards (sidecar ``"sft": true``, written by the SFT packer) hold ``rows`` rows of exactly
``row_len`` tokens plus one trailing EOS, so window ``i`` is row ``i`` plus the next token. Their
targets are ``-1`` (ignored) where the ``.mask`` of the target token is 0. ``row_len`` must equal
``seq_len``. SFT and pretraining sources can share one manifest.

A source is an ordered list of parts. Parts are append-only: a part is read to the end
(shuffled within) before the next one starts, so extending a run past its budget means
adding ``part-002`` etc., never re-reading data. Only after every part is used does the
source start a second epoch (new permutation).

Everything is a pure function of the global sequence index ``g``:

- Mixing: sequences come in blocks of ``BLOCK`` global sequences. Block ``j`` of a phase
  holds exactly ``C_s(j) - C_s(j-1)`` sequences of source ``s``, where ``C_s(j)`` is the
  largest-remainder rounding of ``w_s * (j + 1) * BLOCK``, so every source is within one
  sequence of its weight at every block boundary. The block's order is a seeded permutation.
- A source's k-th sequence is window ``perm(k)`` of its parts, ``perm`` a keyed Feistel
  permutation per (part, epoch) (not an affine map: Marin traced a permanent loss shift in
  their 32B cooldown to ``(a*i + c) mod n``); window ``i`` of a shard is tokens
  ``[i * L, i * L + L + 1)`` (inputs and shifted targets, no tokens wasted).
- Rank ``r`` of ``W`` takes sequences ``[g + r * B, g + (r + 1) * B)`` of each global
  micro-batch, matching ``ohara.pretrain.loader``. The state is ``g`` (identical on every
  rank), so a resume on a different world size continues at the same sample as long as
  the global micro-batch (``W * B``) is unchanged.

Phases (e.g. the WSD decay mix) switch weights at a token offset; sources consumed before
a switch keep their position, so the decay mix does not replay what stage 1 already used.
"""

from __future__ import annotations

import json
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

EOS_ID = 151643  # Qwen3 "<|endoftext|>": appended after every document
TOKEN_DTYPE = np.dtype("<u4")
MASK_DTYPE = np.dtype("u1")
IGNORE_INDEX = -1  # target of an unsupervised SFT token (the trainer's cross-entropy ignore_index)
BLOCK = 4096  # global sequences per mixing block
SHUFFLE = "feistel"  # within-part window permutation; recorded in the state


@dataclass(frozen=True)
class Phase:
    start_tokens: int
    weights: dict[str, float]


def load_manifest(path: str | Path) -> dict:
    """``{"root": dir, "sources": {name: [part, ...]}, "phases": [{"start_tokens", "weights"}]}``.

    Part paths are relative to ``root``. Phase weights are renormalised over their sources.
    """
    manifest = json.loads(Path(path).read_text())
    root = Path(manifest.get("root", Path(path).parent))
    if not root.is_absolute():
        root = Path(path).parent / root
    manifest["root"] = root
    return manifest


def _exclusions(spec, root: Path) -> dict:
    """``{"<source>/<part>": {shard stem: [[start, end], ...]}}`` from the manifest's optional
    ``exclude``: a dict, or a JSON file (relative paths are relative to ``root``), keyed by
    ``"<source>/<part>/<shard stem>"`` (written by ``scripts/data/decontam.py exclude``)."""
    if not spec:
        return {}
    if not isinstance(spec, dict):
        path = Path(spec)
        spec = json.loads((path if path.is_absolute() else root / path).read_text())
    out: dict = {}
    for key, ranges in spec.items():
        part, stem = key.rsplit("/", 1)
        out.setdefault(part, {})[stem] = ranges
    return out


def _seed(*parts) -> list[int]:
    return [zlib.crc32(str(p).encode()) for p in parts]


class _Part:
    """The windows of one part: its published shards and their window offsets.

    ``exclude`` maps a shard stem to token ranges ``[start, end)`` (decontaminated documents);
    every window overlapping one is skipped, so no excluded token is ever read.
    """

    def __init__(self, path: Path, seq_len: int, exclude: dict | None = None):
        self.name = path.name
        self.files = sorted(p for p in path.glob("*.bin") if p.with_suffix(".json").exists())
        sizes = np.array([p.stat().st_size // TOKEN_DTYPE.itemsize for p in self.files], dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(np.maximum(sizes - 1, 0) // seq_len)])
        self.seq_len = seq_len
        skip = [np.zeros(0, np.int64)]
        for i, f in enumerate(self.files):
            last = int(self.offsets[i + 1] - self.offsets[i]) - 1
            for start, end in (exclude or {}).get(f.stem, []):
                # Window w holds tokens [w*L, w*L + L + 1): it overlaps [start, end) for these w.
                lo, hi = max(start - 1, 0) // seq_len, min((end - 1) // seq_len, last)
                skip.append(self.offsets[i] + np.arange(lo, hi + 1))
        skip = np.unique(np.concatenate(skip))
        self.excluded = int(skip.size)
        self.windows = int(self.offsets[-1]) - self.excluded
        # Kept window k is raw window k + #(skipped <= it): a searchsorted over skip - rank.
        self._skip = skip - np.arange(skip.size)
        self.digest = zlib.crc32(skip.tobytes()) if skip.size else None
        self.sft = self._check_sft(sizes)

    def _check_sft(self, sizes) -> bool:
        """A part is SFT when its first sidecar says ``"sft": true``; then every shard must be an
        SFT shard of ``row_len == seq_len`` with ``rows * row_len + 1`` tokens and a ``.mask`` of the
        same length. Pretraining parts read only one sidecar (thousands of shards on NFS)."""
        if not self.files or not json.loads(self.files[0].with_suffix(".json").read_text()).get("sft"):
            return False
        for f, size in zip(self.files, sizes.tolist()):
            meta = json.loads(f.with_suffix(".json").read_text())
            where = f"{f.parent.parent.name}/{f.parent.name}/{f.name}"
            if not meta.get("sft"):
                raise ValueError(f"{where}: SFT and non-SFT shards mixed in one part")
            row_len = int(meta.get("row_len", 0))
            if row_len != self.seq_len:
                raise ValueError(f"{where}: SFT row_len {row_len} != seq_len {self.seq_len}")
            rows = int(meta.get("rows", (size - 1) // row_len))
            if size != rows * row_len + 1 or int(meta.get("tokens", size)) != size:
                raise ValueError(f"{where}: {size} tokens, expected rows x row_len + 1 = {rows * row_len + 1}")
            mask = f.with_suffix(".mask")
            if not mask.exists() or mask.stat().st_size != size * MASK_DTYPE.itemsize:
                raise ValueError(f"{where}: missing or truncated {mask.name}")
        return True

    def _locate(self, window: int) -> tuple[int, int]:
        """(shard, first token) of kept window ``window``."""
        if self.excluded:
            window += int(np.searchsorted(self._skip, window, side="right"))
        shard = int(np.searchsorted(self.offsets, window, side="right")) - 1
        return shard, (window - int(self.offsets[shard])) * self.seq_len

    def read(self, window: int) -> np.ndarray:
        # One positioned read per window: no file handles or mappings held across thousands of shards.
        shard, start = self._locate(window)
        return np.fromfile(self.files[shard], dtype=TOKEN_DTYPE, count=self.seq_len + 1,
                           offset=start * TOKEN_DTYPE.itemsize)

    def read_with_mask(self, window: int) -> tuple[np.ndarray, np.ndarray | None]:
        """Tokens of the window and, for SFT parts, the supervision mask of the same tokens."""
        shard, start = self._locate(window)
        tokens = np.fromfile(self.files[shard], dtype=TOKEN_DTYPE, count=self.seq_len + 1,
                             offset=start * TOKEN_DTYPE.itemsize)
        if not self.sft:
            return tokens, None
        mask = np.fromfile(self.files[shard].with_suffix(".mask"), dtype=MASK_DTYPE, count=self.seq_len + 1,
                           offset=start * MASK_DTYPE.itemsize)
        return tokens, mask


_M64 = (1 << 64) - 1


def _mix64(z: int) -> int:
    """splitmix64 finaliser: a strong 64-bit mixing function (round function of the Feistel)."""
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return z ^ (z >> 31)


class Feistel:
    """Keyed pseudo-random permutation of ``range(n)`` with O(1) state (the round keys).

    A balanced Feistel network on ``2h`` bits (``4**h >= n``) is a bijection of ``range(4**h)``;
    cycle-walking (re-applying it until the value is ``< n``) restricts it to ``range(n)``, which
    takes < 4 applications on average. Pure Python integers, so results are exact everywhere.
    """

    ROUNDS = 6

    def __init__(self, n: int, seed):
        self.n = n
        self.half = max(1, ((n - 1).bit_length() + 1) // 2)
        self.mask = (1 << self.half) - 1
        rng = np.random.default_rng(seed)
        self.keys = [int(k) for k in rng.integers(0, 2**63, size=self.ROUNDS, dtype=np.int64)]

    def _round_trip(self, x: int) -> int:
        left, right = x >> self.half, x & self.mask
        for key in self.keys:
            left, right = right, left ^ (_mix64(right ^ key) & self.mask)
        return (left << self.half) | right

    def __call__(self, i: int) -> int:
        if not 0 <= i < self.n:
            raise IndexError(f"index {i} out of range for a permutation of {self.n}")
        if self.n == 1:
            return 0
        i = self._round_trip(i)
        while i >= self.n:
            i = self._round_trip(i)
        return i


class _Source:
    """``skip`` windows of the source's read order are passed over first: a new run (mid-training)
    continues each source exactly where an earlier run with the same parts and seed stopped."""

    def __init__(self, name: str, parts: list[Path], seq_len: int, seed: int, exclude: dict | None = None,
                 skip: int = 0):
        self.name, self.seed, self.skip = name, seed, int(skip)
        self.parts = [_Part(p, seq_len, (exclude or {}).get(f"{name}/{p.name}")) for p in parts]
        self.offsets = np.cumsum([0] + [p.windows for p in self.parts])
        self.windows = int(self.offsets[-1])
        self._perm: dict[tuple[int, int], Feistel] = {}

    def _permutation(self, part: int, epoch: int) -> Feistel:
        key = (part, epoch)
        if key not in self._perm:
            self._perm[key] = Feistel(self.parts[part].windows,
                                      _seed(self.seed, self.name, self.parts[part].name, epoch))
        return self._perm[key]

    def _where(self, k: int) -> tuple[int, int]:
        """(part, window within the part) of the source's k-th sequence."""
        if self.windows == 0:
            raise ValueError(f"source {self.name!r} is in the mixture but has no complete shards")
        epoch, position = divmod(k + self.skip, self.windows)
        part = int(np.searchsorted(self.offsets, position, side="right")) - 1
        index = position - int(self.offsets[part])
        return part, self._permutation(part, epoch)(index)

    def read(self, k: int) -> np.ndarray:
        part, window = self._where(k)
        return self.parts[part].read(window)

    def read_with_mask(self, k: int) -> tuple[np.ndarray, np.ndarray | None]:
        part, window = self._where(k)
        return self.parts[part].read_with_mask(window)


def _quota(weights: np.ndarray, total: int) -> np.ndarray:
    """Largest-remainder integer split of ``total`` by ``weights`` (ties go to the lower index)."""
    exact = weights * total
    counts = np.floor(exact).astype(np.int64)
    remainder = int(total - counts.sum())
    if remainder:
        order = np.lexsort((np.arange(len(weights)), -(exact - counts)))
        counts[order[:remainder]] += 1
    return counts


class MixtureBatches:
    """``BatchSource`` over a manifest of pre-tokenized sources (see module docstring).

    ``next_batch()`` returns ``(inputs, targets)`` int64 tensors of shape (micro_batch, seq_len);
    rows from SFT parts have ``targets == -1`` where the target token's mask is 0;
    ``state_dict()`` is a small JSON-able dict, the same on every rank. ``prefetch`` batches are
    read ahead on a background thread; the state always refers to the next batch returned.
    """

    def __init__(self, manifest, seq_len: int, micro_batch: int, rank: int, world: int,
                 seed: int = 0, prefetch: int = 2):
        if not isinstance(manifest, dict):
            manifest = load_manifest(manifest)
        root = Path(manifest["root"])
        exclude = _exclusions(manifest.get("exclude"), root)
        self.seq_len, self.micro_batch, self.rank, self.world, self.seed = seq_len, micro_batch, rank, world, seed
        self.names = list(manifest["sources"])
        self.skip = {name: int(n) for name, n in (manifest.get("skip") or {}).items()}
        if unknown := set(self.skip) - set(self.names):
            raise ValueError(f"skip names unknown sources {sorted(unknown)}")
        self.sources = [_Source(name, [root / p for p in manifest["sources"][name]], seq_len, seed, exclude,
                                self.skip.get(name, 0))
                        for name in self.names]
        # Any SFT part: targets are masked per row (non-SFT rows of a mixed manifest keep every target).
        self.sft = any(part.sft for source in self.sources for part in source.parts)
        self.phases, self.phase_starts = [], []
        for phase in manifest["phases"]:
            weights = np.array([float(phase["weights"].get(n, 0.0)) for n in self.names])
            unknown = set(phase["weights"]) - set(self.names)
            if unknown or weights.sum() <= 0 or (weights < 0).any():
                raise ValueError(f"bad phase weights {phase['weights']} for sources {self.names}")
            weights = weights / weights.sum()
            if ((weights > 0) & (weights * BLOCK < 1)).any():
                raise ValueError(f"weights below 1/{BLOCK} are not representable: {phase['weights']}")
            # Phase starts are rounded down to whole mixing blocks.
            start = int(phase["start_tokens"]) // seq_len // BLOCK * BLOCK
            if self.phase_starts and start <= self.phase_starts[-1]:
                raise ValueError("phases must start at increasing token offsets (>= one block apart)")
            self.phases.append(weights)
            self.phase_starts.append(start)
        if not self.phases or self.phase_starts[0] != 0:
            raise ValueError("the first phase must start at 0 tokens")
        # Source offsets at each phase start (sequences consumed by earlier phases).
        self._bases = [np.zeros(len(self.names), dtype=np.int64)]
        for p in range(1, len(self.phases)):
            span = (self.phase_starts[p] - self.phase_starts[p - 1]) // BLOCK
            self._bases.append(self._bases[-1] + _quota(self.phases[p - 1], span * BLOCK))
        self._cache = (None, None)  # (key, block); one tuple so the prefetch thread sees it atomically
        self.sequences = 0
        self.prefetch = prefetch
        self._pool = ThreadPoolExecutor(1) if prefetch > 0 else None
        self._pending: deque = deque()

    # ---- the pure index functions ----
    def _phase(self, g: int) -> int:
        return int(np.searchsorted(self.phase_starts, g, side="right")) - 1

    def consumed(self, g: int | None = None) -> dict[str, int]:
        """Sequences each source has supplied before global sequence ``g`` (default: now)."""
        g = self.sequences if g is None else g
        p = self._phase(g)
        block, offset = divmod(g - self.phase_starts[p], BLOCK)
        counts = self._bases[p] + _quota(self.phases[p], block * BLOCK)
        if offset:
            order, _ = self._block_order(p, block)
            counts += np.bincount(order[:offset], minlength=len(self.names))
        return dict(zip(self.names, counts.tolist()))

    def _block_order(self, p: int, block: int) -> tuple[np.ndarray, np.ndarray]:
        """Source of each sequence in a block, and its index within that source."""
        key, cached = self._cache
        if key != (p, block):
            weights = self.phases[p]
            before = _quota(weights, block * BLOCK)
            counts = _quota(weights, (block + 1) * BLOCK) - before
            order = np.repeat(np.arange(len(self.names)), counts)
            np.random.default_rng(_seed(self.seed, "mix", p, block)).shuffle(order)
            index = np.empty(BLOCK, dtype=np.int64)
            for s in range(len(self.names)):
                where = np.flatnonzero(order == s)
                index[where] = self._bases[p][s] + before[s] + np.arange(where.size)
            cached = (order, index)
            self._cache = ((p, block), cached)
        return cached

    def locate(self, g: int) -> tuple[int, int]:
        """(source index, sequence index within that source) of global sequence ``g``."""
        p = self._phase(g)
        block, offset = divmod(g - self.phase_starts[p], BLOCK)
        order, index = self._block_order(p, block)
        return int(order[offset]), int(index[offset])

    def sequence(self, g: int) -> np.ndarray:
        source, k = self.locate(g)
        return self.sources[source].read(k)

    def sequence_with_mask(self, g: int) -> tuple[np.ndarray, np.ndarray | None]:
        """Tokens of global sequence ``g`` and its SFT mask (None for pretraining sources)."""
        source, k = self.locate(g)
        return self.sources[source].read_with_mask(k)

    def _read(self, start: int) -> tuple[torch.Tensor, torch.Tensor]:
        first = start + self.rank * self.micro_batch
        if not self.sft:
            block = torch.from_numpy(np.stack([self.sequence(g) for g in range(first, first + self.micro_batch)])
                                     .astype(np.int64))
            return block[:, :-1], block[:, 1:]
        rows = [self.sequence_with_mask(g) for g in range(first, first + self.micro_batch)]
        block = np.stack([tokens for tokens, _ in rows]).astype(np.int64)
        targets = block[:, 1:].copy()  # a copy: inputs must keep the masked tokens
        for row, (_, mask) in enumerate(rows):
            if mask is not None:
                # targets[t] = tokens[t + 1], supervised only when token t + 1 is.
                targets[row, mask[1:] == 0] = IGNORE_INDEX
        return torch.from_numpy(block[:, :-1]), torch.from_numpy(targets)

    # ---- BatchSource ----
    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        step = self.world * self.micro_batch
        if self._pool is None:
            batch = self._read(self.sequences)
        else:
            if not self._pending:
                self._pending.append(self._pool.submit(self._read, self.sequences))
            while len(self._pending) < self.prefetch + 1:
                self._pending.append(self._pool.submit(self._read, self.sequences + len(self._pending) * step))
            batch = self._pending.popleft().result()
        self.sequences += step
        return batch

    def __iter__(self):
        return self

    __next__ = next_batch

    def _layout(self) -> dict:
        # A part with exclusions also records their digest: a changed removal list is a changed layout.
        return {name: [[p.name, p.windows] + ([p.digest] if p.excluded else []) for p in src.parts]
                for name, src in zip(self.names, self.sources)}

    def state_dict(self) -> dict:
        started = self._phase(self.sequences) + 1
        return {"sequences": self.sequences, "seq_len": self.seq_len, "seed": self.seed, "shuffle": SHUFFLE,
                "phases": [[s, w.tolist()] for s, w in zip(self.phase_starts[:started], self.phases[:started])],
                "parts": self._layout(), "consumed": self.consumed(), "skip": dict(self.skip),
                "names": list(self.names)}

    def load_state_dict(self, state: dict) -> None:
        """Restore ``sequences``. Checks the data the run has already seen is unchanged:
        same shuffle/seq_len/seed, same started phases, and per source the saved parts are a prefix
        of the current ones (appending parts is allowed unless the source already wrapped)."""
        if state.get("shuffle", "affine") != SHUFFLE:
            raise ValueError(f"data state was written with the {state.get('shuffle', 'affine')!r} "
                             f"shuffle; this loader uses {SHUFFLE!r} (different data order)")
        if state["seq_len"] != self.seq_len or state["seed"] != self.seed:
            raise ValueError(f"data state seq_len/seed {state['seq_len']}/{state['seed']} "
                             f"!= {self.seq_len}/{self.seed}")
        if state.get("skip", {}) != self.skip:
            raise ValueError(f"data state skip {state.get('skip', {})} != manifest skip {self.skip}")
        # Sources may be appended to the manifest later (mid-training adds new data at a later phase):
        # started phases are compared by source name, and a new source must have weight 0 in them.
        saved_names = state.get("names", self.names[:len(state["phases"][0][1])] if state["phases"] else [])
        if self.names[:len(saved_names)] != list(saved_names):
            raise ValueError(f"sources may only be appended: saved {saved_names}, now {self.names}")
        for i, (start, weights) in enumerate(state["phases"]):
            if i >= len(self.phases) or start != self.phase_starts[i]:
                raise ValueError(f"phase {i} changed after it started: saved {start} {weights}")
            current = self.phases[i]
            if (not np.allclose(weights, current[:len(weights)]) or np.any(current[len(weights):] > 0)):
                raise ValueError(f"phase {i} changed after it started: saved {start} {weights}")
        current = self._layout()
        for name, saved in state["parts"].items():
            consumed = state["consumed"].get(name, 0)
            parts = current.get(name, [])
            if consumed and parts[:len(saved)] != saved:
                raise ValueError(f"source {name!r} parts changed: saved {saved}, now {parts}")
            if consumed >= sum(p[1] for p in saved) and parts != saved:
                raise ValueError(f"source {name!r} already wrapped; its parts can no longer change")
        self.sequences = int(state["sequences"])
        for future in self._pending:
            future.cancel()
        self._pending.clear()


def long_context_hook(manifests: dict[str, str | Path], micro_batch: int = 1):
    """``ohara.pretrain.long_context.DataHook``: ``hook(stage, data_rank, data_ranks, seed)`` gives a
    ``MixtureBatches`` (an iterator with ``state_dict``) for ``manifests[stage.name]`` at
    ``stage.seq_len``. Pass the data-parallel rank/size: every CP rank of a group gets the same batch."""

    def hook(stage, data_rank: int, data_ranks: int, seed: int) -> MixtureBatches:
        return MixtureBatches(manifests[stage.name], stage.seq_len, micro_batch, data_rank, data_ranks, seed)

    return hook


def document_positions(inputs: torch.Tensor, eos_id: int = EOS_ID) -> torch.Tensor:
    """Position ids that restart at 0 after every EOS (optional per-document RoPE resets)."""
    index = torch.arange(inputs.size(-1), device=inputs.device).expand_as(inputs)
    starts = torch.zeros_like(index)
    starts[..., 1:] = torch.where(inputs[..., :-1] == eos_id, index[..., 1:], 0)
    return index - starts.cummax(-1).values
