"""Zephon backend for the pretraining loader (W29): the same ``BatchSource`` interface as
``ohara.pretrain.data.MixtureBatches``, with Zephon (github.com/datologyai/zephon, Apache-2.0)
doing lanes, fetching, batching and checkpoint/restore. Optional: needs ``pip install zephon``.

Two modes (``docs/pretrain/data.md``, section "Zephon"):

- ``pretokenized``: our uint32 shards and manifests. A Zephon ``WorkSource`` (``_ManifestWork``)
  cuts the global sequence stream of ``MixtureBatches`` (exact token mixture, phases at token
  offsets, Feistel shuffle, decontamination exclusions) into chunks of ``chunk`` sequences and
  routes chunk ``c`` to lane ``c % lanes``; a Zephon dataset adapter (``_WindowShard``) reads the
  ``seq_len + 1``-token windows (EOS-separated documents, packed when tokenized). With
  ``chunk`` dividing ``global_batch / lanes``, step ``t`` holds exactly the global sequences
  ``[t * N, (t + 1) * N)`` of ``MixtureBatches``, on any data-parallel size dividing ``lanes``.
- ``streaming``: raw text (HF Hub ``hf://`` URIs or local / NVMe directories of JSONL(.zst/.gz) or
  Parquet), Zephon's token-aware ``StaticMixtureWorkSource``, online Qwen3 tokenization (EOS after
  every document, special-token strings stay text), ``ensure_mixture``, ``pack_flat`` (wrap) to
  ``seq_len + 1``. The token mixture is approximate (Zephon estimates tokens per sample).

Elasticity: ``lanes`` (Zephon ``canonical_replicas``) is fixed for a run; every data-parallel size
must divide it and each optimizer step must consume a multiple of ``lanes`` sequences globally
(288 = lcm(36, 32, 8, ...) covers 36 -> 32 -> 8 GPUs with a 2016-sequence global batch). Every
loader instance takes part in ``state_dict()`` (Zephon aggregates lane state through
``aggregate``: a shared directory, or ``torch://`` for torchrun's TCPStore).
"""

from __future__ import annotations

import base64
import os
import time
from pathlib import Path

import numpy as np
import torch

from .data import EOS_ID, MixtureBatches, load_manifest

TOKENS = "input_ids"


def _zephon():
    try:
        import zephon
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("the Zephon loader needs `uv pip install zephon` (docs/pretrain/env.md)") from exc
    return zephon


# ---------------------------------------------------------------- pretokenized
class _WindowShard:
    """Zephon ``RandomAccessShard`` over one source of a manifest: sample ``k`` is the source's
    k-th sequence (``seq_len + 1`` tokens) in ``MixtureBatches`` order (parts, epochs, Feistel
    shuffle and exclusions included), read with one positioned read from the uint32 shards."""

    raw_bytes = 1 << 40  # only used by Zephon's size heuristics

    def __init__(self, mixture: MixtureBatches, source: int):
        self.mixture, self.source = mixture, source

    def __len__(self) -> int:
        return 1 << 62  # sources wrap into later epochs: every index is valid

    def __getitem__(self, k: int) -> dict:
        return {TOKENS: self.mixture.sources[self.source].read(int(k))}

    def getsamples(self, indices: list[int]) -> list[dict]:
        return [self[k] for k in indices]

    def close(self) -> None:
        pass


def _manifest_work(mixture: MixtureBatches, chunk: int):
    from zephon.io import Dataset
    from zephon.work import WorkChunk, WorkSource

    class _ManifestWork(WorkSource):
        """Global sequence ``g`` -> (source, index) by ``MixtureBatches.locate``; chunk ``c`` holds
        ``g`` in ``[c * chunk, (c + 1) * chunk)`` and belongs to lane ``c % canonical_replicas``.
        The state is the lane's next chunk index."""

        def __init__(self):
            super().__init__()
            self.next = None
            self.datasets = [Dataset.from_dict(name, {0: _WindowShard(mixture, s)})
                             for s, name in enumerate(mixture.names)]

        def __deepcopy__(self, memo):  # lane clones share the (read-only) mixture and datasets
            clone = object.__new__(type(self))
            clone.__dict__.update(self.__dict__)
            return clone

        def _bind_lane(self, lane_id, canonical_replicas):
            super()._bind_lane(lane_id, canonical_replicas)
            self.next = lane_id

        def next_chunk(self):
            c = self.next
            self.next += self._canon
            components = {name: [] for name in mixture.names}
            for g in range(c * chunk, (c + 1) * chunk):
                s, k = mixture.locate(g)
                components[mixture.names[s]].append((s, 0, k))
            return WorkChunk(components={n: v for n, v in components.items() if v}, seed=c)

        def state_dict(self):
            return {**super().state_dict(), "next": self.next, "chunk": chunk}

        def load_state_dict(self, state):
            self._verify_base_state(int(state["lane_id"]), int(state["canonical_replicas"]))
            if int(state["chunk"]) != chunk:
                raise ValueError(f"chunk changed: saved {state['chunk']}, now {chunk}")
            self.next = int(state["next"])

        @property
        def datasets_by_id(self):
            return dict(enumerate(self.datasets))

        def component_ids(self):
            return {name: s for s, name in enumerate(mixture.names)}

        def chunk_size_hint(self):
            return chunk

    return _ManifestWork()


# ---------------------------------------------------------------- streaming
def qwen3_tokenizer(path: str | Path):
    """Qwen3 ``tokenizer.json`` as a fast HF tokenizer: EOS ``<|endoftext|>`` (151643) and special-token
    strings inside documents encoded as text (``encode_special_tokens``), as in ``scripts/data``."""
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast(tokenizer_file=str(path), eos_token="<|endoftext|>", split_special_tokens=True)
    if tok.eos_token_id != EOS_ID:
        raise ValueError(f"EOS id {tok.eos_token_id} != {EOS_ID}: not the Qwen3 tokenizer")
    return tok


def _stream_pipeline(spec: dict, seq_len: int, seed: int, tokenizer, chunk: int, workers: int):
    """``spec``: ``{"sources": {name: hf:// URI or local dir}, "phases": [{"start_tokens": 0, "weights"}],
    "tokens_per_byte": {name: ratio}}`` (one phase; a decay phase is a second loader built at the switch,
    see data.md). ``tokens_per_byte`` pins Zephon's token estimate (e.g. from the shard sidecars);
    sources without one are measured at startup by tokenizing a sample."""
    zephon = _zephon()
    from zephon.io import Dataset
    from zephon.work import StaticMixtureWorkSource, TokenEstimation

    if len(spec["phases"]) != 1:
        raise ValueError("streaming mode runs one phase per loader; pass a single-phase spec")
    weights = {n: w for n, w in spec["phases"][0]["weights"].items() if w > 0}
    datasets = [Dataset.from_path(n, str(spec["sources"][n]), fmt=spec.get("formats", {}).get(n))
                for n in weights]
    work = StaticMixtureWorkSource(datasets=datasets, mixture=weights, chunk_size=chunk, seed=seed,
                                   shuffle_shards=True, shuffle_within_shard=True, exhausted_policy="repeat",
                                   token_estimation=TokenEstimation(primer=spec.get("tokens_per_byte") or "measure"))
    return (zephon.Pipeline(work)
            .tokenize(tokenizer=tokenizer, field=spec.get("text", "text"), add_attention_mask=False,
                      special_tokens="eos", eos_token_id=EOS_ID, parallelism=workers)
            .ensure_mixture()
            .pack_flat(seq_len + 1, algorithm="wrap", emit_positions=False)
            .batch(1)), list(weights)


# ---------------------------------------------------------------- the BatchSource
class ZephonBatches:
    """``BatchSource`` backed by a Zephon pipeline; drop-in for ``MixtureBatches``.

    ``rank``/``world`` are the data-parallel rank and size. ``lanes`` (default ``world``) is the
    Zephon lane count, fixed for a run; ``chunk`` is sequences per work chunk (pretokenized:
    pick a divisor of ``global_batch / lanes`` for step-exact equality with ``MixtureBatches``).
    ``coord`` is ``(global_rank, world_size)`` of all loader instances (default:
    ``torch.distributed`` if initialised, else ``(rank, world)``); ``aggregate`` is a shared
    directory or ``torch://`` (default ``$OHARA_ZEPHON_AGGREGATE`` or ``torch://``). ``cache``
    (streaming) is a node-local directory for Zephon's shard cache of remote (``hf://``) shards.
    """

    def __init__(self, manifest, seq_len: int, micro_batch: int, rank: int, world: int, seed: int = 0,
                 prefetch: int = 2, *, mode: str = "pretokenized", lanes: int | None = None, chunk: int | None = None,
                 coord: tuple[int, int] | None = None, aggregate: str | None = None, run_id: str | None = None,
                 workers: int = 2, tokenizer=None, cache: str | None = None, runner: str = "threads"):
        zephon = _zephon()
        lanes = lanes or world
        if lanes % world:
            raise ValueError(f"lanes={lanes} must be divisible by the data-parallel size {world}")
        self.seq_len, self.micro_batch, self.rank, self.world, self.seed = seq_len, micro_batch, rank, world, seed
        self.mode, self.lanes = mode, lanes
        if mode == "pretokenized":
            if not isinstance(manifest, dict):
                manifest = load_manifest(manifest)
            self.chunk = chunk or 8
            self.mixture = MixtureBatches(manifest, seq_len, 1, 0, 1, seed=seed, prefetch=0)
            self.names, self.phases = self.mixture.names, self.mixture.phases  # for the trainer's data metrics
            pipeline = zephon.Pipeline(_manifest_work(self.mixture, self.chunk)).batch(1)
        elif mode == "streaming":
            self.chunk = chunk or 1024
            self.mixture = None
            pipeline, self.names = _stream_pipeline(manifest, seq_len, seed, tokenizer, self.chunk, workers)
            self.tokens = dict.fromkeys(self.names, 0)
            weights = manifest["phases"][0]["weights"]
            self.phases = [[weights[n] for n in self.names]]
        else:
            raise ValueError(f"unknown mode {mode!r}")
        if coord is None:
            dist = torch.distributed
            coord = (dist.get_rank(), dist.get_world_size()) if dist.is_available() and dist.is_initialized() \
                else (rank, world)
        options = dict(runner=runner, deterministic=True, dp_degree=world, dp_group_id=rank,
                       canonical_replicas=lanes, world_size=coord[1], global_rank=coord[0],
                       run_id=run_id or f"ohara-{mode}-{seed}", max_workers=workers,
                       prefetch_batches=max(8, (prefetch + 1) * micro_batch))
        if coord[1] > 1:
            aggregate = aggregate or os.environ.get("OHARA_ZEPHON_AGGREGATE", "torch://")
            options["aggregate_store" if "://" in aggregate else "aggregate_dir"] = aggregate
        if cache is not None:
            from zephon.io import CacheOptions, StoreOptions

            options["io_options"] = StoreOptions(cache=CacheOptions.from_any({"enabled": True, "root": cache}))
        self.pipeline = pipeline.options(**options)
        self.sequences = 0  # global sequences consumed (all ranks advance in lockstep)
        self._iter = None

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._iter is None:
            self._iter = iter(self.pipeline)
        records = [next(self._iter).records[0] for _ in range(self.micro_batch)]
        if self.mixture is None:
            for record in records:
                for source, n in (record.meta.component_token_counts or {}).items():
                    self.tokens[self.names[source]] += n
        rows = [record.payload[TOKENS] for record in records]
        block = torch.from_numpy(np.stack(rows).astype(np.int64))
        self.sequences += self.world * self.micro_batch
        return block[:, :-1], block[:, 1:]

    def __iter__(self):
        return self

    __next__ = next_batch

    def _phase(self, g: int) -> int:
        """Phase of global sequence ``g`` (as ``MixtureBatches._phase``; streaming has one)."""
        return self.mixture._phase(g) if self.mixture is not None else 0

    def consumed(self) -> dict[str, int]:
        """Pretokenized: sequences per source so far over all ranks (exact at step boundaries when
        ``chunk`` divides ``global_batch / lanes``). Streaming: tokens per source this rank delivered."""
        return self.mixture.consumed(self.sequences) if self.mixture is not None else dict(self.tokens)

    def state_dict(self) -> dict:
        """Collective: every loader instance must call it at the same step (Zephon aggregates the
        lane states). JSON-able; identical on all ranks."""
        blob = self.pipeline.checkpoint(as_bytes=True)
        state = {"backend": "zephon", "mode": self.mode, "lanes": self.lanes, "chunk": self.chunk,
                 "seq_len": self.seq_len, "seed": self.seed, "sequences": self.sequences,
                 "zephon": base64.b64encode(blob).decode()}
        if self.mixture is not None:
            self.mixture.sequences = self.sequences
            state["mixture"] = self.mixture.state_dict()
        return state

    def load_state_dict(self, state: dict) -> None:
        if state.get("backend") != "zephon":
            raise ValueError("data state was not written by the Zephon loader")
        mine = {"mode": self.mode, "lanes": self.lanes, "chunk": self.chunk, "seq_len": self.seq_len, "seed": self.seed}
        saved = {k: state[k] for k in mine}
        if saved != mine:
            raise ValueError(f"Zephon data state {saved} does not match this loader {mine}")
        if self.mixture is not None:  # same manifest checks as MixtureBatches (parts, started phases)
            self.mixture.load_state_dict(state["mixture"])
        if self._iter is not None:
            raise RuntimeError("load_state_dict must be called before the first next_batch()")
        self.pipeline.restore(base64.b64decode(state["zephon"]))
        self.sequences = int(state["sequences"])

    def close(self) -> None:
        if self._iter is not None:
            self._iter.close()
            self._iter = None
        self.pipeline.close()


def from_source(source: str, seq_len: int, micro_batch: int, rank: int, world: int, **kwargs) -> ZephonBatches:
    """``cfg.data.source = "zephon:<manifest.json>[?lanes=288&chunk=7&aggregate=<dir>&workers=2]"``
    (pretokenized mode), the form ``ohara.pretrain.loader.make_loader`` dispatches on."""
    from urllib.parse import parse_qsl

    path, _, query = source.removeprefix("zephon:").partition("?")
    options = dict(parse_qsl(query))
    for key in ("lanes", "chunk", "workers"):
        if key in options:
            options[key] = int(options[key])
    return ZephonBatches(path, seq_len, micro_batch, rank, world, **{**kwargs, **options})


# ---------------------------------------------------------------- CLI: benchmarks and the HF cache
def _bench(args) -> None:
    """Throughput and CPU of one loader instance (``rank`` of ``world``); prints one JSON line."""
    import json
    import resource
    import tempfile

    tokenizer = None
    if args.mode == "streaming":
        tokenizer = qwen3_tokenizer(args.tokenizer)
        manifest = json.loads(Path(args.manifest).read_text())
    else:
        manifest = args.manifest
    if args.backend == "mixture":
        loader = MixtureBatches(manifest, args.seq_len, args.micro_batch, args.rank, args.world, prefetch=args.prefetch)
    else:
        loader = ZephonBatches(manifest, args.seq_len, args.micro_batch, args.rank, args.world, mode=args.mode,
                               lanes=args.lanes, chunk=args.chunk, workers=args.workers, tokenizer=tokenizer,
                               coord=(args.rank, args.world), prefetch=args.prefetch,
                               aggregate=tempfile.mkdtemp(), cache=args.cache, runner=args.runner)
    start, cpu0 = time.time(), time.process_time()
    loader.next_batch()
    first = time.time() - start
    profile = None
    if args.profile:
        import cProfile

        profile = cProfile.Profile()
        profile.enable()
    t0, c0, n = time.time(), time.process_time(), 0
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    while time.time() - t0 < args.seconds:
        inputs, _ = loader.next_batch()
        n += inputs.numel()
    wall, cpu = time.time() - t0, time.process_time() - c0
    if profile is not None:
        import pstats

        profile.disable()
        pstats.Stats(profile).sort_stats("tottime").print_stats(30)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    out = {"backend": args.backend, "mode": args.mode, "rank": args.rank, "world": args.world, "lanes": args.lanes,
           "workers": args.workers, "first_batch_s": round(first, 2), "tok_s": round(n / wall),
           "cpu_cores": round(cpu / wall, 2), "startup_cpu_s": round(c0 - cpu0, 1), "max_rss_gb": round(rss, 2)}
    if args.mode == "streaming":
        weights = manifest["phases"][0]["weights"]
        total = sum(loader.tokens.values()) or 1
        out["mixture"] = {k: [round(weights[k] / sum(weights.values()), 4), round(v / total, 4)]
                          for k, v in loader.tokens.items()}  # [target, delivered] token shares
    if args.cache:
        out["cache_gb"] = round(sum(f.stat().st_size for f in Path(args.cache).rglob("*") if f.is_file()) / 1e9, 2)
        out["cache_mb_s"] = round(out["cache_gb"] * 1e3 / (time.time() - start), 1)
    print(json.dumps(out), flush=True)
    if hasattr(loader, "close"):
        loader.close()
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        print(json.dumps({"worker_process_cpu_s": round(after.ru_utime + after.ru_stime
                                                        - children.ru_utime - children.ru_stime, 1)}), flush=True)


def _texts(path: Path, key: str = "text"):
    """Documents of a JSONL(.zst/.gz) file; corrupt lines are skipped (as in ``scripts/data``)."""
    import gzip
    import io
    import json

    if path.name.endswith(".zst"):
        import pyarrow as pa

        raw = pa.CompressedInputStream(pa.OSFile(str(path)), "zstd")
    else:
        raw = gzip.open(path, "rb") if path.name.endswith(".gz") else open(path, "rb")
    with io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="\n") as lines:
        for line in lines:
            try:
                text = json.loads(line, strict=False).get(key)
            except json.JSONDecodeError:
                continue
            if text:
                yield text


def _cache(args) -> None:
    """Fill a local / NVMe cache directory for streaming mode: download HF files (``files``: JSON list
    of ``{"repo", "path", "revision"}``, e.g. ``<tokens>/<source>/files.json``) with retries and
    resumable downloads; Parquet is linked as is, JSONL(.zst/.gz) is rewritten as Parquet with one
    ``text`` column (Zephon's JSONL reader is ~10x slower than its Parquet path). Files appear
    atomically, so a cache job can run ahead of training. Prints download MB/s and convert time."""
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    files = json.loads(Path(args.files).read_text())[args.skip:args.skip + args.count]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start, total, convert = time.time(), 0, 0.0
    for f in files:
        name = out / (Path(f["path"].replace("/", "__")).name.split(".")[0] + ".parquet")
        if name.exists():
            continue
        for attempt in range(8):
            try:
                local = Path(hf_hub_download(f["repo"], f["path"], repo_type="dataset", revision=f["revision"],
                                             local_dir=out / ".hf"))
                break
            except Exception as exc:  # network hiccup: back off and resume the partial download
                if attempt == 7:
                    raise
                print(f"retry {attempt + 1} {f['path']}: {exc}", flush=True)
                time.sleep(min(300, 10 * 2**attempt))
        total += local.stat().st_size
        if local.name.endswith(".parquet"):
            name.symlink_to(local)
            continue
        t = time.time()
        tmp = name.with_name(f".{name.name}.tmp")
        with pq.ParquetWriter(tmp, pa.schema([("text", pa.string())])) as writer:
            batch = []
            for text in _texts(local, args.text):
                batch.append(text)
                if len(batch) == 1024:
                    writer.write_table(pa.table({"text": batch}))
                    batch = []
            if batch:
                writer.write_table(pa.table({"text": batch}))
        tmp.replace(name)
        local.unlink()
        convert += time.time() - t
    wall = time.time() - start
    print(json.dumps({"files": len(files), "download_gb": round(total / 1e9, 2), "s": round(wall, 1),
                      "download_mb_s": round(total / 1e6 / max(wall - convert, 1e-9), 1),
                      "convert_s": round(convert, 1)}), flush=True)


def main(argv=None) -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m ohara.pretrain.zephon_data")
    sub = parser.add_subparsers(dest="cmd", required=True)
    bench = sub.add_parser("bench")
    bench.add_argument("manifest")
    bench.add_argument("--backend", choices=["zephon", "mixture"], default="zephon")
    bench.add_argument("--mode", default="pretokenized")
    bench.add_argument("--seq-len", type=int, default=4096)
    bench.add_argument("--micro-batch", type=int, default=8)
    bench.add_argument("--rank", type=int, default=0)
    bench.add_argument("--world", type=int, default=1)
    bench.add_argument("--lanes", type=int, default=None)
    bench.add_argument("--chunk", type=int, default=None)
    bench.add_argument("--workers", type=int, default=2)
    bench.add_argument("--prefetch", type=int, default=2)
    bench.add_argument("--seconds", type=float, default=60)
    bench.add_argument("--cache", default=None)
    bench.add_argument("--runner", default="threads")
    bench.add_argument("--profile", action="store_true")
    bench.add_argument("--tokenizer", default="/data/users/shubham/ohara-ar/data/tokens/tokenizer.json")
    cache = sub.add_parser("cache")
    cache.add_argument("files")
    cache.add_argument("out")
    cache.add_argument("--skip", type=int, default=0)
    cache.add_argument("--count", type=int, default=4)
    cache.add_argument("--text", default="text")
    args = parser.parse_args(argv)
    {"bench": _bench, "cache": _cache}[args.cmd](args)


if __name__ == "__main__":
    main()
