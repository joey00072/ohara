"""Download + tokenize sources into uint32 shards for ohara.pretrain.data (one shard per input file).

    python scripts/data/prepare.py list   --root R [--sources a,b]        # freeze file lists
    python scripts/data/prepare.py run    --root R [--sources a,b] --workers 60 --scratch /tmp/x
    python scripts/data/prepare.py status --root R                        # progress, rate, ETA
    python scripts/data/prepare.py manifest --root R --mix stage1 --out stage1.json [--exclude E]
    python scripts/data/prepare.py manifest --root R --mix val_stage1 [--sources dclm] --out v.json
    python scripts/data/prepare.py run --root R --parts val,part-000 --sample-tokens 28e9 ...  # bigger sample
    python scripts/data/prepare.py run --root R --parts part-001 --extend-tokens 42e9 ...    # extend it
    python scripts/data/prepare.py verify --root R --workers 24             # full corruption check

``run`` is resumable and idempotent: each part keeps ``assigned.txt`` (file indices handed out,
in order) and ``CLOSED`` once enough files were assigned to reach its target; a shard exists
only once its sidecar ``.json`` is written. Re-running redoes assigned-but-missing files and
continues. Run at most one ``run`` per source at a time (split sources across jobs).
Each file is downloaded to node-local scratch, tokenized, written to R and deleted.
"""

from __future__ import annotations

import argparse
import fnmatch
import gzip
import io
import json
import os
import random
import shutil
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sources as S  # noqa: E402

TOKENIZER = "Qwen/Qwen3-0.6B"
EOS_ID = 151643
DTYPE = np.dtype("<u4")


# ---------------------------------------------------------------- listing
def list_files(root: Path, source: str) -> list[dict]:
    path = root / source / "files.json"
    if path.exists():
        return json.loads(path.read_text())
    from huggingface_hub import HfApi

    api, files = HfApi(), []
    for repo, directory, pattern in S.SOURCES[source]["files"]:
        revision = api.dataset_info(repo).sha
        for entry in api.list_repo_tree(repo, repo_type="dataset", revision=revision,
                                        path_in_repo=directory or None, recursive=True):
            relative = entry.path[len(directory):].lstrip("/") if directory else entry.path
            if hasattr(entry, "size") and fnmatch.fnmatch(relative, pattern):
                files.append({"repo": repo, "revision": revision, "path": entry.path, "size": entry.size})
    if not files:
        raise RuntimeError(f"{source}: no files match {S.SOURCES[source]['files']}")
    files.sort(key=lambda f: (f["repo"], f["path"]))
    random.Random(f"ohara-{source}").shuffle(files)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(files))
    print(f"{source}: {len(files)} files, {sum(f['size'] for f in files) / 1e9:.1f} GB", flush=True)
    return files


# ---------------------------------------------------------------- one file -> one shard
def iter_texts(path: Path, key: str = "text"):
    name = path.name
    if name.endswith(".parquet"):
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(columns=[key], batch_size=1024):
            yield from (t for t in batch.column(0).to_pylist() if t)
        return
    if name.endswith(".zst"):
        import pyarrow as pa

        raw = pa.CompressedInputStream(pa.OSFile(str(path)), "zstd")
    elif name.endswith(".gz"):
        raw = gzip.open(path, "rb")
    else:
        raw = open(path, "rb")
    # Split on "\n" only: some JSONL writers leave raw "\r" inside strings.
    with io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="\n") as lines:
        for line in lines:
            try:
                text = json.loads(line, strict=False).get(key)
            except json.JSONDecodeError:  # a truncated/corrupt record: skip it, keep the file
                continue
            if text:
                yield text


_tok = None
_downloads = None  # multiprocessing semaphore: caps concurrent HF downloads per job (HTTP 429)


def _init_worker(downloads):
    global _downloads
    _downloads = downloads


def _tokenizer(path):
    global _tok
    if _tok is None:
        from tokenizers import Tokenizer

        _tok = Tokenizer.from_file(path)
        _tok.encode_special_tokens = True  # a literal "<|endoftext|>" in a document stays text
    return _tok


def tokenize_file(task: dict) -> dict:
    """Download one file to scratch, tokenize every document (+EOS) and publish the shard."""
    from huggingface_hub import hf_hub_download

    start = time.time()
    out = Path(task["out"])
    scratch = Path(task["scratch"]) / f"{out.parent.parent.name}-{out.parent.name}-{out.stem}"
    shutil.rmtree(scratch, ignore_errors=True)
    for attempt in range(5):
        try:
            if _downloads is not None:
                _downloads.acquire()
            try:
                local = Path(hf_hub_download(task["repo"], task["path"], repo_type="dataset",
                                             revision=task["revision"], local_dir=scratch / "dl"))
            finally:
                if _downloads is not None:
                    _downloads.release()
            break
        except Exception:
            if attempt == 4:
                raise
            time.sleep(30 * (attempt + 1))
    downloaded = time.time()
    tok, cap = _tokenizer(task["tokenizer"]), task.get("cap") or float("inf")
    tmp = scratch / "shard.bin"
    tokens = docs = nbytes = pending = 0
    with open(tmp, "wb") as handle:
        batch: list[str] = []

        def flush():
            nonlocal tokens, docs, pending
            ids = []
            for encoding in tok.encode_batch(batch, add_special_tokens=False):
                ids.extend(encoding.ids)
                ids.append(EOS_ID)
            np.asarray(ids, dtype=DTYPE).tofile(handle)
            tokens += len(ids)
            docs += len(batch)
            batch.clear()
            pending = 0

        for text in iter_texts(local, task.get("text", "text")):
            batch.append(text)
            nbytes += len(text)
            pending += len(text)
            if len(batch) == 256 or pending > 2**24:  # bounded memory for long documents
                flush()
                if tokens >= cap:
                    break
        if batch and tokens < cap:
            flush()
    out.parent.mkdir(parents=True, exist_ok=True)
    staged = out.with_name(f".{out.name}.tmp")
    shutil.copyfile(tmp, staged)
    staged.replace(out)
    meta = {"source_file": task["path"], "repo": task["repo"], "revision": task["revision"],
            "file_bytes": task["size"], "tokens": tokens, "documents": docs, "chars": nbytes,
            "tokenizer": TOKENIZER, "eos_id": EOS_ID, "download_s": round(downloaded - start, 1),
            "tokenize_s": round(time.time() - downloaded, 1), "finished": time.time()}
    out.with_suffix(".json").write_text(json.dumps(meta))
    shutil.rmtree(scratch, ignore_errors=True)
    return meta


# ---------------------------------------------------------------- scheduler
class Part:
    def __init__(self, root, source, name, target, cap):
        self.source, self.name, self.target, self.cap = source, name, target, cap
        self.dir = root / source / name
        self.dir.mkdir(parents=True, exist_ok=True)
        log = self.dir / "assigned.txt"
        self.assigned = [int(x) for x in log.read_text().split()] if log.exists() else []
        self.closed = (self.dir / "CLOSED").exists()
        self.done = {}  # file index -> sidecar
        for i in self.assigned:
            sidecar = self.dir / f"{i:06d}.json"
            if sidecar.exists():
                self.done[i] = json.loads(sidecar.read_text())

    @property
    def tokens(self):
        return sum(m["tokens"] for m in self.done.values())

    def assign(self, index):
        self.assigned.append(index)
        with open(self.dir / "assigned.txt", "a") as log:
            log.write(f"{index}\n")

    def close(self):
        self.closed = True
        (self.dir / "CLOSED").touch()
        print(f"closed {self.source}/{self.name}: {len(self.assigned)} files, {self.tokens / 1e9:.2f}B",
              flush=True)


def run(args):
    root = Path(args.root)
    from huggingface_hub import hf_hub_download

    tokenizer = root / "tokenizer.json"
    root.mkdir(parents=True, exist_ok=True)
    if not tokenizer.exists():
        shutil.copyfile(hf_hub_download(TOKENIZER, "tokenizer.json"), tokenizer)
    if args.mid1:  # val from the front of the file list, mid1-* parts from the end
        plan = [p for p in S.mid1_plan() if not args.sources or p[0] in args.sources.split(",")]
    else:
        plan = S.parts_plan(args.sources.split(",") if args.sources else None)
    if args.extend_tokens:  # part-001 tops each stage-1 source up to extend_tokens x weight (sample roots)
        def have(s):
            return sum(json.loads(f.read_text())["tokens"] for f in (root / s / "part-000").glob("[0-9]*.json"))
        plan = [(s, n, max(int(args.extend_tokens * S.STAGE1[s]) - have(s), 0), c)
                if n == "part-001" and s in S.STAGE1 else (s, n, t, c) for s, n, t, c in plan]
    if args.parts:
        plan = [p for p in plan if p[1] in args.parts.split(",")]
    files = {s: list_files(root, s) for s in dict.fromkeys(s for s, *_ in plan)}
    parts = {s: [Part(root, s2, n, t, c) for s2, n, t, c in plan if s2 == s] for s in files}
    # Next unassigned file: over every part on disk, not just the parts this run works on.
    cursor = {s: max((int(i) for log in (root / s).glob("*/assigned.txt") if not log.parent.name.startswith("mid1-")
                      for i in log.read_text().split()),
                     default=-1) + 1 for s in files}
    # mid1-* parts walk backwards from the end of the list.
    back = {s: min((int(i) for log in (root / s).glob("mid1-*/assigned.txt") for i in log.read_text().split()),
                   default=len(files[s])) - 1 for s in files}

    def is_back(part):
        return part.name.startswith("mid1-")
    # Tokens per compressed byte, refined from finished (uncapped) shards.
    seen = {s: [0, 0] for s in files}
    for s in files:
        for p in parts[s]:
            for m in p.done.values():
                if not p.cap:
                    seen[s][0] += m["tokens"]
                    seen[s][1] += m["file_bytes"]
    pending = [(p, i) for s in parts for p in parts[s] for i in p.assigned if i not in p.done]
    print(f"resuming {len(pending)} assigned-but-missing files", flush=True)
    inflight = {}  # future -> (part, index, estimated tokens)
    os.makedirs(args.scratch, exist_ok=True)

    def estimate(part, index):
        tokens, size = seen[part.source]
        est = (tokens / size if size else 0.4) * files[part.source][index]["size"]
        return min(est, part.cap) if part.cap else est

    def next_part():
        """Lowest part index first, then the least complete: samples finish before bulk parts.
        A part closes only once its finished shards reach the target (or files run out)."""
        best = None
        for s in files:
            p = next((q for q in parts[s] if not q.closed), None)
            if p is None:
                continue
            busy = [e for (q, _, e) in inflight.values() if q is p]
            exhausted = back[s] < cursor[s] if is_back(p) else cursor[s] >= len(files[s])
            if p.tokens >= p.target or (exhausted and not busy and not any(q is p for q, _ in pending)):
                p.close()
                return next_part()
            if exhausted or p.tokens + sum(busy) >= p.target:
                continue  # wait for in-flight shards before deciding
            key = (parts[s].index(p), (p.tokens + sum(busy)) / max(p.target, 1))
            if best is None or key < best[0]:
                best = (key, p)
        return best and best[1]

    def task(part, index):
        f = files[part.source][index]
        return dict(f, out=str(part.dir / f"{index:06d}.bin"), scratch=args.scratch, cap=part.cap,
                    tokenizer=str(tokenizer), text=S.SOURCES[part.source].get("text", "text"))

    import multiprocessing

    downloads = multiprocessing.get_context().Semaphore(args.max_downloads)
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(downloads,)) as pool:
        while True:
            while len(inflight) < args.workers:
                if pending:
                    part, index = pending.pop(0)
                else:
                    part = next_part()
                    if part is None:
                        break
                    if is_back(part):
                        index = back[part.source]
                        back[part.source] -= 1
                    else:
                        index = cursor[part.source]
                        cursor[part.source] += 1
                    part.assign(index)
                inflight[pool.submit(tokenize_file, task(part, index))] = (part, index, estimate(part, index))
            if not inflight:
                break
            finished, _ = wait(inflight, return_when=FIRST_COMPLETED)
            for fut in finished:
                part, index, _ = inflight.pop(fut)
                try:
                    meta = fut.result()
                except Exception as exc:  # stays assigned; the next run retries it
                    print(f"FAILED {part.source}/{part.name}/{index}: {exc!r}", flush=True)
                    continue
                part.done[index] = meta
                if not part.cap:
                    seen[part.source][0] += meta["tokens"]
                    seen[part.source][1] += meta["file_bytes"]
                print(f"{part.source}/{part.name}/{index:06d}: {meta['tokens'] / 1e6:.1f}M tok "
                      f"dl {meta['download_s']}s tok {meta['tokenize_s']}s", flush=True)
        for s in files:  # close parts whose last shards just landed
            p = next((q for q in parts[s] if not q.closed), None)
            if p is not None and p.tokens >= p.target:
                p.close()


# ---------------------------------------------------------------- status / manifest
def scan(root: Path):
    rows = []
    for sidecar in root.glob("*/*/[0-9]*.json"):
        try:  # a sidecar being written, or a stage-2 source's (prepare_long.py: no download fields)
            meta = json.loads(sidecar.read_text())
        except (OSError, ValueError):
            continue
        meta.setdefault("file_bytes", 0)
        meta.setdefault("tokenize_s", 0)
        meta.setdefault("finished", 0)
        rows.append((sidecar.parent.parent.name, sidecar.parent.name, meta))
    return rows


def status(args):
    root = Path(args.root)
    rows = scan(root)
    targets = {(s, p): t for s, p, t, _ in S.parts_plan([*dict.fromkeys([*S.STAGE1, *S.DECAY]), *S.LONG])}
    by_part: dict = {}
    for s, p, m in rows:
        entry = by_part.setdefault((s, p), [0, 0, 0])
        entry[0] += 1
        entry[1] += m["tokens"]
        entry[2] += m["file_bytes"]
    print(f"{'source/part':28s} {'shards':>6s} {'tokens':>9s} {'target':>9s} {'pct':>5s}")
    for key in sorted(by_part, key=lambda k: (k[1], k[0])):
        n, tok, _ = by_part[key]
        target = targets.get(key, 0)
        print(f"{'/'.join(key):28s} {n:6d} {tok / 1e9:8.2f}B {target / 1e9:8.2f}B "
              f"{100 * tok / max(target, 1):4.0f}%")
    total = sum(v[1] for v in by_part.values())
    want = sum(targets.values())
    left = sum(max(t - by_part.get(k, [0, 0])[1], 0) for k, t in targets.items()
               if k[0] not in S.LONG or k in by_part)  # long pools count once started
    now = time.time()
    recent = [m for *_, m in rows if now - m["finished"] < args.window * 3600]
    rate = sum(m["tokens"] for m in recent) / (args.window * 3600)
    dl = sum(m["file_bytes"] for m in recent) / (args.window * 3600)
    cpu = sum(m["tokenize_s"] for m in recent)
    print(f"total {total / 1e9:.1f}B / {want / 1e9:.1f}B tokens; on disk {4 * total / 1e12:.2f} TB")
    print(f"last {args.window}h: {rate / 1e6:.1f}M tok/s, download {dl / 1e6:.0f} MB/s, "
          f"{sum(m['tokens'] for m in recent) / max(cpu, 1) / 1e6:.2f}M tok/s per busy worker")
    if rate:
        print(f"{left / 1e9:.1f}B left; ETA at this rate: {left / rate / 3600:.1f} h")


def manifest(args):
    root = Path(args.root)
    # --decay-start/--decay-mix: a test cooldown branching from a stable checkpoint at that token offset.
    decay = S.DECAY_MIXES[args.decay_mix]
    mixes = {"stage1": [(0, S.STAGE1), (int(float(args.decay_start)), decay)], "sample": [(0, S.STAGE1)],
             "val": [(0, dict.fromkeys([*S.STAGE1, *S.DECAY, *S.MID1, *S.LONG], 1.0))],
             "val_stage1": [(0, S.STAGE1)],
             "sample_ext": [(0, S.STAGE1)],  # part-000 + the --extend-tokens part-001 (no decay phase)  # held-out shards at the stage-1 stable weights
             "mid1": [(0, S.MID1)],
             **{name: [(0, weights)] for name, weights in S.LONG_MIXES.items()}}
    phases = mixes[args.mix]
    if args.sources:  # e.g. a one-source manifest (per-source validation)
        keep = args.sources.split(",")
        phases = [(t, {k: v for k, v in w.items() if k in keep}) for t, w in phases]
    names = list(dict.fromkeys(s for _, w in phases for s in w))
    if args.mix in ("val", "val_stage1"):
        wanted = ["val"]
    elif args.mix == "sample":
        wanted = ["part-000"]
    elif args.mix == "sample_ext":
        wanted = ["part-000", "part-001"]
    elif args.mix == "mid1":
        wanted = ["mid1-000"]
    else:  # stage1 and long mixes (replay sources read stage-1 data again from a fresh state)
        wanted = ["part-000", "part-001"]
    sources = {}
    for s in names:
        sources[s] = []
        for p in wanted:
            part = root / s / p
            if not part.is_dir():
                continue
            log = part / "assigned.txt"
            assigned = log.read_text().split() if log.exists() else []
            if not assigned and (part / "CLOSED").exists():
                continue  # closed empty: part-000 already covered the extension target
            complete = sum((part / f"{int(i):06d}.json").exists() for i in assigned)
            # A growing part would change the window layout under a running job: skip it.
            if not (part / "CLOSED").exists() or complete != len(assigned):
                print(f"skipping {s}/{p}: {complete}/{len(assigned)} shards, not closed")
                continue
            sources[s].append(f"{s}/{p}")
        if not sources[s]:
            if args.mix not in ("sample", "sample_ext", "val", "val_stage1"):
                raise SystemExit(f"{s} has no complete parts; {args.mix} needs every source")
            print(f"dropping {s} from the {args.mix} mix (no complete parts yet)")
            del sources[s]
            phases = [(t, {k: v for k, v in w.items() if k != s}) for t, w in phases]
    out = {"root": str(root.resolve()), "sources": sources,
           "phases": [{"start_tokens": t, "weights": w} for t, w in phases]}
    if args.exclude:
        out["exclude"] = str(Path(args.exclude).resolve())
    if args.mix == "stage1":
        out["decay"] = {"start_tokens": phases[1][0], "mix": args.decay_mix}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out}: {len(sources)} sources, {len(phases)} phases")


# ---------------------------------------------------------------- verify
VOCAB = 151_669  # len(Qwen3 tokenizer); the model's embedding has 151,936 rows


def verify_shard(path: str) -> dict:
    """Size vs sidecar, ids < VOCAB, trailing EOS and document count, read in 256M-token chunks."""
    p = Path(path)
    meta = json.loads(p.with_suffix(".json").read_text())
    n = p.stat().st_size // DTYPE.itemsize
    out = {"path": path, "tokens": n, "errors": []}
    if p.stat().st_size % DTYPE.itemsize or n != meta["tokens"]:
        out["errors"].append(f"size {n} tokens != sidecar {meta['tokens']}")
    top, eos, last = 0, 0, None
    with open(p, "rb") as f:
        while chunk := f.read(1 << 30):
            a = np.frombuffer(chunk, dtype=DTYPE)
            top, eos, last = max(top, int(a.max())), eos + int((a == EOS_ID).sum()), int(a[-1])
    out.update(max_id=top, documents=eos)
    if top >= VOCAB:
        out["errors"].append(f"max id {top} >= {VOCAB}")
    if n and last != EOS_ID:  # empty upstream files give empty shards (0 windows): fine
        out["errors"].append(f"last token {last} is not EOS")
    if "documents" in meta and meta["documents"] != eos:
        out["errors"].append(f"{eos} EOS != sidecar documents {meta['documents']}")
    return out


def verify(args):
    """Full read of every shard (corruption check) + decoded random windows per source."""
    root = Path(args.root)
    paths = sorted(str(s.with_suffix(".bin")) for s in root.glob("*/*/[0-9]*.json"))
    if args.sources:
        paths = [p for p in paths if Path(p).parent.parent.name in args.sources.split(",")]
    totals: dict = {}
    bad = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(verify_shard, paths, chunksize=1):
            key = "/".join(Path(r["path"]).parts[-3:-1])
            t = totals.setdefault(key, [0, 0, 0, 0])
            t[0] += 1
            t[1] += r["tokens"]
            t[2] += r["documents"]
            t[3] = max(t[3], r["max_id"])
            if r["errors"]:
                bad += 1
                print(f"BAD {r['path']}: {'; '.join(r['errors'])}", flush=True)
    for key, (n, tok, docs, top) in sorted(totals.items()):
        print(f"{key:28s} {n:6d} shards {tok / 1e9:8.3f}B tokens {docs:11d} docs max id {top}")
    print(f"{len(paths)} shards, {bad} bad")
    tok = _tokenizer(str(root / "tokenizer.json"))
    rng = random.Random(0)
    for source in sorted({Path(p).parent.parent.name for p in paths}):
        mine = [p for p in paths if Path(p).parent.parent.name == source]
        for _ in range(args.samples):
            p = rng.choice(mine)
            n = Path(p).stat().st_size // DTYPE.itemsize
            start = rng.randrange(max(n - 64, 1))
            ids = np.fromfile(p, dtype=DTYPE, count=64, offset=start * DTYPE.itemsize).tolist()
            text = tok.decode(ids, skip_special_tokens=False).replace("\n", "\\n")
            print(f"[{source}] {text[:240]!r}")
    if bad:
        raise SystemExit(f"{bad} bad shards")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["list", "run", "status", "manifest", "verify"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--sources", default="")
    parser.add_argument("--parts", default="", help="run: only these parts, e.g. val,part-000")
    parser.add_argument("--mid1", action="store_true", help="run: val + mid1-* parts (files from the list's end)")
    parser.add_argument("--workers", type=int, default=60)
    parser.add_argument("--max-downloads", type=int, default=16, help="run: concurrent HF downloads (429s)")
    parser.add_argument("--extend-tokens", type=float, default=0,
                        help="run: part-001 brings each stage-1 source to this x weight (a bigger sample)")
    parser.add_argument("--sample-tokens", type=float, default=S.SAMPLE_TOKENS,
                        help="part-000 size: tokens of the stage-1 stable mix it must cover (x weight x MARGIN)")
    parser.add_argument("--scratch", default="/tmp/ohara-data")
    parser.add_argument("--window", type=float, default=1.0, help="status: hours for the rate")
    parser.add_argument("--mix", default="stage1")
    parser.add_argument("--out", default="stage1.json")
    parser.add_argument("--decay-start", default=str(S.STABLE_TOKENS), help="manifest: decay phase start (tokens)")
    parser.add_argument("--samples", type=int, default=3, help="verify: decoded windows per source")
    parser.add_argument("--exclude", default="", help="manifest: decontamination removal list (decontam.py exclude)")
    parser.add_argument("--decay-mix", default="default", choices=list(S.DECAY_MIXES), help="manifest: decay mix")
    args = parser.parse_args()
    S.SAMPLE_TOKENS = int(args.sample_tokens)
    if args.command == "list":
        for s in args.sources.split(",") if args.sources else S.SOURCES:
            list_files(Path(args.root), s)
    else:
        {"run": run, "status": status, "manifest": manifest, "verify": verify}[args.command](args)


if __name__ == "__main__":
    main()
