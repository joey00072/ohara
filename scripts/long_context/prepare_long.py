"""Stage-2 (long-context) data: new token sources in the ``ohara.pretrain.data`` shard format.

    # long SWE agent traces (rendered as plain text, no chat special tokens), docs >= 8k tokens; parquet
    # files are downloaded one at a time to --scratch (or read from local --inputs globs)
    python prepare_long.py agent  --root R --out agent_swe --repo nvidia/Open-SWE-Traces --scratch S \\
        --task 0/4 --workers 4 --min-tokens 8192 --max-tokens-total 8e9
    # long documents straight from a source's HF files (its frozen files.json, from the front of the list,
    # after the files its val part took): adjacent copies dropped, documents >= --min-tokens kept
    python prepare_long.py raw    --root R --out books_long --source books --scratch S --max-tokens-total 5e9
    # the same from any HF dataset repo's files (frozen in <root>/<out>/files.json, shuffled order): full arXiv
    # papers from proof-pile-2 (Dolma 3's arxiv is the same corpus cut into ~2-4k-token chunks)
    python prepare_long.py raw    --root R --out arxiv_long --repo EleutherAI/proof-pile-2 \\
        --pattern 'arxiv/train/*.jsonl.zst' --scratch S --max-tokens-total 5e9
    # the same from token shards already on disk (default parts: mid1-000), e.g. a copies-dropped replay source
    python prepare_long.py derive --root R --out stack_edu_dedup --source stack_edu --min-tokens 1
    # synthetic retrieval documents of exactly --length tokens (EOS included), so every window of a
    # manifest at seq_len = a multiple of --length holds whole documents (questions never lose their context)
    python prepare_long.py synth  --root R --out synth_32k --length 32768 --docs 50000 --task 0/2
    python prepare_long.py count  --root R --sources agent_swe,arxiv_long

Every output shard is ``<root>/<out>/part-000/<stem>.bin`` (uint32 tokens, every document followed by
EOS 151643) plus its ``.json`` sidecar, written last, so a shard exists only once complete and every
command is resumable (finished shards are skipped). ``--task I/N`` splits the inputs over jobs.
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import random
import re
import sys
import time
import warnings
import zlib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
for _dir in (_HERE, _HERE.parent / "data"):  # ctx-prep copy: prepare.py next to us; repo: scripts/data
    if (_dir / "prepare.py").exists():
        sys.path.insert(0, str(_dir))
        break

EOS_ID = 151643
DTYPE = np.dtype("<u4")
TOKENIZER = "Qwen/Qwen3-0.6B"

# SWE-bench (full/Lite/Verified) repositories: their trajectories never enter training.
SWE_BENCH_REPOS = {
    "astropy/astropy", "django/django", "matplotlib/matplotlib", "mwaskom/seaborn", "pallets/flask",
    "psf/requests", "pydata/xarray", "pylint-dev/pylint", "pytest-dev/pytest", "scikit-learn/scikit-learn",
    "sphinx-doc/sphinx", "sympy/sympy",
}

_tok = None


def tokenizer(path):
    global _tok
    if _tok is None:
        from tokenizers import Tokenizer

        _tok = Tokenizer.from_file(str(path))
        _tok.encode_special_tokens = True  # a literal "<|endoftext|>" stays text
    return _tok


def publish(out: Path, ids: np.ndarray, meta: dict):
    out.parent.mkdir(parents=True, exist_ok=True)
    staged = out.with_name(f".{out.name}.tmp")
    ids.astype(DTYPE).tofile(staged)
    staged.replace(out)
    meta = {**meta, "tokens": int(ids.size), "tokenizer": TOKENIZER, "eos_id": EOS_ID, "finished": time.time()}
    write_sidecar(out, meta)
    return meta


def write_sidecar(out: Path, meta: dict):
    """``<out>.json``, atomically: readers (loader, prepare.py status) never see a partial file."""
    staged = out.with_name(f".{out.stem}.json.tmp")
    staged.write_text(json.dumps(meta))
    staged.replace(out.with_suffix(".json"))


def split_task(items, task):
    index, count = (int(x) for x in task.split("/"))
    return [x for i, x in enumerate(items) if i % count == index]


# ---------------------------------------------------------------- agent traces
_IDENTITY = [
    (re.compile(r"You are a Claude agent, built on Anthropic's Claude Agent SDK\.?"), "You are a coding agent."),
    (re.compile(r"You are Claude Code, Anthropic's official CLI for Claude\.?"), "You are a coding agent."),
]


def _parse(value, python=False):
    """Structured columns arrive as lists/dicts or JSON strings (``python``: also Python-repr strings,
    the nebius trajectories). Message *content* is never parsed: tool output that looks like JSON stays text."""
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", "replace")
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in "[{":
            try:
                return json.loads(text)
            except (ValueError, RecursionError):
                pass
            if python:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        return ast.literal_eval(text)
                except (ValueError, SyntaxError, MemoryError, RecursionError, TypeError):
                    pass
    return value


def _text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # OpenAI content parts
        return "\n".join(_text(p.get("text") if isinstance(p, dict) else p) for p in content)
    if isinstance(content, dict):
        return _text(content.get("text", content.get("content", json.dumps(content, ensure_ascii=False))))
    return str(content)


def _call(call) -> str:
    call = _parse(call)
    if not isinstance(call, dict):
        return _text(call)
    function = call.get("function") or call
    arguments = _parse(function.get("arguments", function.get("input")))
    out = {"name": function.get("name")}
    if call.get("id"):
        out = {"id": call["id"], **out}
    out["arguments"] = arguments
    return json.dumps(out, ensure_ascii=False)


ROLES = {"system": "System", "user": "User", "human": "User", "assistant": "Assistant", "ai": "Assistant",
         "gpt": "Assistant", "tool": "Tool result", "function": "Tool result", "observation": "Tool result",
         "ipython": "Tool result"}


def render(messages, tools=None) -> str:
    """One trajectory as ordinary text (docs/midtraining_research/codex_agentic_reasoning.md §10.1)."""
    messages = _parse(messages, python=True)
    if not isinstance(messages, list):
        return ""
    blocks, tools_done = [], False
    tools = _parse(tools, python=True)
    if isinstance(tools, list):
        tools = [_parse(t) for t in tools]
    for m in messages:
        m = _parse(m)
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or m.get("from") or "").lower()
        label = ROLES.get(role, role.capitalize() or "Message")
        content = _text(m.get("content", m.get("text", m.get("value"))))
        if role == "system" and m.get("system_prompt") and not content:
            content = _text(m["system_prompt"])
        if label == "System":
            for pattern, repl in _IDENTITY:
                content = pattern.sub(repl, content)
            blocks.append(f"System:\n{content.strip()}")
            if tools and not tools_done:
                blocks.append("Tools:\n" + json.dumps(tools, ensure_ascii=False))
                tools_done = True
            continue
        if label == "Assistant":
            reasoning = _text(m.get("reasoning_content") or m.get("reasoning") or m.get("thinking"))
            if reasoning.strip():
                blocks.append(f"Assistant reasoning:\n{reasoning.strip()}")
            calls = _parse(m.get("tool_calls")) or []
            if content.strip():
                blocks.append(f"Assistant{' final' if not calls else ''}:\n{content.strip()}")
            for call in calls if isinstance(calls, list) else [calls]:
                blocks.append(f"Assistant tool call:\n{_call(call)}")
            continue
        if label == "Tool result":
            ref = m.get("tool_call_id") or m.get("name")
            blocks.append(f"Tool result{f' ({ref})' if ref else ''}:\n{content}")
            continue
        blocks.append(f"{label}:\n{content.strip()}")
    if tools and not tools_done:
        blocks.insert(0, "Tools:\n" + json.dumps(tools, ensure_ascii=False))
    return "\n\n".join(blocks)


def _row_view(row: dict):
    """(repo, resolved, messages, tools) for the four SWE trace schemas we use."""
    repo = row.get("repo") or ""
    if not repo:  # SWE-smith / nebius instance ids look like "owner__repo-123" or "owner__repo.sha.x"
        match = re.match(r"([^_]+)__([^.]+?)(?:[.-]\w+)*$", str(row.get("instance_id", "")))
        repo = f"{match.group(1)}/{match.group(2)}" if match else ""
    resolved = row.get("resolved", row.get("target"))
    messages = row.get("messages", row.get("trajectory"))
    return repo.lower(), resolved, messages, row.get("tools")


def _clean_repo(repo: str) -> str:
    return re.sub(r"-\d+$", "", repo)


def agent_file(task: dict) -> dict:
    import pyarrow.parquet as pq

    out = Path(task["out"])
    if out.with_suffix(".json").exists():
        return json.loads(out.with_suffix(".json").read_text())
    tok = tokenizer(task["tokenizer"])
    with fetched(task) as path:
        return _agent_file(task, tok, pq.ParquetFile(path), out)


def _agent_file(task, tok, pf, out):
    wanted = [c for c in ("instance_id", "repo", "messages", "trajectory", "tools", "resolved", "target")
              if c in pf.schema_arrow.names]
    stats = dict(rows=0, kept=0, short=0, unresolved=0, swebench=0, empty=0, documents=0)
    # Kept documents stream to the staged file: a 2 GB parquet holds billions of tokens (bounded memory).
    out.parent.mkdir(parents=True, exist_ok=True)
    staged, total = out.with_name(f".{out.name}.tmp"), 0
    handle = open(staged, "wb")
    for batch in pf.iter_batches(batch_size=16, columns=wanted):
        texts = []
        for row in batch.to_pylist():
            stats["rows"] += 1
            repo, resolved, messages, tools = _row_view(row)
            if _clean_repo(repo) in SWE_BENCH_REPOS or repo in SWE_BENCH_REPOS:
                stats["swebench"] += 1
                continue
            if task["resolved_only"] and resolved is not None and not bool(int(resolved)):
                stats["unresolved"] += 1
                continue
            text = render(messages, tools)
            if not text:
                stats["empty"] += 1
                continue
            texts.append(text)
        for encoding in tok.encode_batch(texts, add_special_tokens=False) if texts else []:
            if len(encoding.ids) + 1 < task["min_tokens"]:
                stats["short"] += 1
                continue
            np.asarray(encoding.ids + [EOS_ID], dtype=DTYPE).tofile(handle)
            total += len(encoding.ids) + 1
            stats["kept"] += 1
    handle.close()
    staged.replace(out)
    stats["documents"] = stats["kept"]
    meta = {"source_file": task["path"], "repo": task.get("repo"), "min_tokens": task["min_tokens"],
            "resolved_only": task["resolved_only"], **stats, "tokens": total, "tokenizer": TOKENIZER,
            "eos_id": EOS_ID, "finished": time.time()}
    write_sidecar(out, meta)
    return meta


class fetched:
    """Context manager: the task's file as a local path. ``repo`` set: downloaded to a private scratch
    dir (deleted afterwards); otherwise ``path`` is already local."""

    def __init__(self, task):
        self.task, self.dir = task, None

    def __enter__(self):
        if not self.task.get("repo"):
            return self.task["path"]
        import shutil

        from huggingface_hub import hf_hub_download

        self.dir = Path(self.task["scratch"]) / Path(self.task["out"]).stem
        shutil.rmtree(self.dir, ignore_errors=True)
        for attempt in range(5):
            try:
                return hf_hub_download(self.task["repo"], self.task["path"], repo_type="dataset",
                                       revision=self.task.get("revision"), local_dir=self.dir)
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(30 * (attempt + 1))

    def __exit__(self, *exc):
        if self.dir is not None:
            import shutil

            shutil.rmtree(self.dir, ignore_errors=True)


def list_repo_files(root: Path, out: str, repos: str, pattern: str) -> list[dict]:
    """Every file of the dataset repos matching ``pattern`` (fnmatch on the repo path), frozen with the
    revision in ``<root>/<out>/files.json`` so a resumed or split job sees the same list."""
    import fnmatch

    path = root / out / "files.json"
    if path.exists():
        return json.loads(path.read_text())
    from huggingface_hub import HfApi

    api, files = HfApi(), []
    for repo in repos.split(","):
        revision = api.dataset_info(repo).sha
        for entry in api.list_repo_tree(repo, repo_type="dataset", revision=revision, recursive=True):
            if hasattr(entry, "size") and fnmatch.fnmatch(entry.path, pattern):
                files.append({"repo": repo, "revision": revision, "path": entry.path, "size": entry.size})
    if not files:
        raise SystemExit(f"no files in {repos} match {pattern}")
    files.sort(key=lambda f: (f["repo"], f["path"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(files))
    return files


def run_budgeted(fn, tasks, workers, budget, keys):
    """Run ``fn`` over ``tasks`` (in order) until the finished shards hold ``budget`` tokens. Shards
    already published count first, so a resumed job does not overshoot."""
    done = 0
    with ProcessPoolExecutor(workers) as pool:
        pending = []
        for t in tasks:
            if done >= budget:
                break
            pending.append(pool.submit(fn, t))
            # Collect in completion order: one huge file must not hold up the other workers.
            while len(pending) >= workers or any(p.done() for p in pending):
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for p in finished:
                    pending.remove(p)
                    meta = p.result()
                    done += meta["tokens"]
                    print(json.dumps({k: meta.get(k) for k in keys}), flush=True)
                if done >= budget:
                    break
        for p in pending:
            meta = p.result()
            done += meta["tokens"]
            print(json.dumps({k: meta.get(k) for k in keys}), flush=True)
    return done


def agent(args):
    root = Path(args.root)
    if args.repo:
        entries = list_repo_files(root, args.out, args.repo, args.pattern)
        files = [f"{e['repo']}/{e['path']}" for e in entries]
        where = dict(zip(files, entries))
    else:
        files = []
        for pattern in args.inputs.split(","):
            files += sorted(glob.glob(pattern, recursive=True))
        where = {}
    if not files:
        raise SystemExit(f"no inputs match {args.inputs}")
    # Interleave the scaffold/model directories so any prefix of the list is a diverse sample.
    by_dir: dict[str, list[str]] = {}
    for f in files:
        by_dir.setdefault(os.path.dirname(f), []).append(f)
    order, queues = [], [list(v) for _, v in sorted(by_dir.items())]
    random.Random(0).shuffle(queues)
    while any(queues):
        for q in queues:
            if q:
                order.append(q.pop(0))
    outdir = root / args.out / args.part
    common = os.path.commonpath(files) if len(files) > 1 else os.path.dirname(files[0])
    tasks = []
    for i, f in enumerate(order):
        stem = f"{i:06d}-" + re.sub(r"[^A-Za-z0-9]+", "_", os.path.relpath(f, common))[-80:]
        task = dict(path=f, out=str(outdir / f"{stem}.bin"), tokenizer=str(root / "tokenizer.json"),
                    min_tokens=args.min_tokens, resolved_only=not args.all)
        if f in where:
            task.update(repo=where[f]["repo"], path=where[f]["path"], revision=where[f]["revision"],
                        scratch=args.scratch)
        tasks.append(task)
    tasks = split_task(tasks, args.task)
    budget = args.max_tokens_total / int(args.task.split("/")[1])  # this job's share
    done = run_budgeted(agent_file, tasks, args.workers, budget, ("source_file", "tokens", "kept", "rows"))
    print(f"agent: {done / 1e9:.2f}B tokens this job", flush=True)


# ---------------------------------------------------------------- derived long sources
def documents(tokens: np.ndarray, chunk: int = 1 << 26):
    """(start, end) of every document (EOS included) of a shard, scanned in chunks (bounded memory)."""
    starts, ends, begin = [], [], 0
    for lo in range(0, tokens.size, chunk):
        eos = np.flatnonzero(tokens[lo:lo + chunk] == EOS_ID) + lo + 1
        if eos.size:
            ends.append(eos)
            starts.append(np.concatenate([[begin], eos[:-1]]))
            begin = int(eos[-1])
    if not ends:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(starts), np.concatenate(ends)


def long_documents(tokens: np.ndarray, min_tokens: int):
    """Indices (start, end) of the documents to keep: length >= min_tokens and not an exact copy of the
    document right before it. Returns (spans, dropped duplicates)."""
    starts, ends = documents(tokens)
    lengths = ends - starts
    wanted = lengths >= min_tokens
    duplicates = 0
    # Only documents as long as the one before them can be copies of it (vectorized pre-check).
    for i in np.flatnonzero(wanted[1:] & (lengths[1:] == lengths[:-1])) + 1:
        if np.array_equal(tokens[starts[i - 1]:ends[i - 1]], tokens[starts[i]:ends[i]]):
            wanted[i] = False
            duplicates += 1
    keep = [(int(a), int(b)) for a, b in zip(starts[wanted], ends[wanted])]
    return keep, duplicates


def derive_shard(task: dict) -> dict:
    out = Path(task["out"])
    if out.with_suffix(".json").exists():
        return json.loads(out.with_suffix(".json").read_text())
    tokens = np.memmap(task["path"], dtype=DTYPE, mode="r")
    keep, duplicates = long_documents(tokens, task["min_tokens"])
    out.parent.mkdir(parents=True, exist_ok=True)
    staged = out.with_name(f".{out.name}.tmp")
    total, runs = 0, []
    for start, end in keep:  # back-to-back kept documents are written as one run
        if runs and runs[-1][1] == start:
            runs[-1][1] = end
        else:
            runs.append([start, end])
    with open(staged, "wb") as handle:
        for start, end in runs:
            np.asarray(tokens[start:end]).tofile(handle)
            total += end - start
    staged.replace(out)
    meta = {"source_file": task["path"], "min_tokens": task["min_tokens"], "documents": len(keep),
            "dropped_duplicates": duplicates, "tokens": int(total), "tokenizer": TOKENIZER, "eos_id": EOS_ID,
            "finished": time.time()}
    write_sidecar(out, meta)
    return meta


def derive(args):
    root = Path(args.root)
    shards = []
    for source in args.source.split(","):
        for part in args.parts.split(","):
            shards += [(source, part, p) for p in sorted((root / source / part).glob("*.bin"))
                       if p.with_suffix(".json").exists()]
    tasks = [dict(path=str(p), out=str(root / args.out / args.part / f"{s}-{part}-{p.stem}.bin"),
                  min_tokens=args.min_tokens) for s, part, p in shards]
    tasks = split_task(tasks, args.task)
    with ProcessPoolExecutor(args.workers) as pool:
        for meta in pool.map(derive_shard, tasks):
            print(json.dumps({k: meta[k] for k in ("source_file", "tokens", "documents", "dropped_duplicates")}),
                  flush=True)


# ---------------------------------------------------------------- long documents from raw HF files
def raw_file(task: dict) -> dict:
    """One file of a ``scripts/data/sources.py`` source: documents >= ``min_tokens`` (+EOS), a document
    identical to the one right before it dropped. Texts shorter than 2 chars per token can't reach
    ``min_tokens`` and are never tokenized."""
    from prepare import iter_texts

    out = Path(task["out"])
    if out.with_suffix(".json").exists():
        return json.loads(out.with_suffix(".json").read_text())
    tok = tokenizer(task["tokenizer"])
    min_tokens, min_chars = task["min_tokens"], 2 * task["min_tokens"]
    pieces, stats = [], dict(documents=0, seen=0, short=0, dropped_duplicates=0)
    batch, previous = [], None

    def flush():
        for encoding in tok.encode_batch(batch, add_special_tokens=False):
            if len(encoding.ids) + 1 < min_tokens:
                stats["short"] += 1
                continue
            pieces.append(np.asarray(encoding.ids + [EOS_ID], dtype=DTYPE))
            stats["documents"] += 1
        batch.clear()

    with fetched(task) as path:
        for text in iter_texts(Path(path), task.get("text", "text")):
            stats["seen"] += 1
            if text == previous:
                stats["dropped_duplicates"] += 1
                continue
            previous = text
            if len(text) < min_chars:
                stats["short"] += 1
                continue
            batch.append(text)
            if len(batch) == 64:
                flush()
        if batch:
            flush()
    ids = np.concatenate(pieces) if pieces else np.zeros(0, DTYPE)
    return publish(out, ids, {"source_file": task["path"], "repo": task.get("repo"), "min_tokens": min_tokens, **stats})


def raw(args):
    """Files of ``--source`` from the front of its frozen list (``<root>/<source>/files.json``, written by
    prepare.py), skipping every file a part of that source already holds (val, mid1-*): eval documents
    never enter training, and on large sources the mid1 parts (taken from the end) stay disjoint.
    With ``--repo`` (no ``--source``): every ``--pattern`` file of those HF dataset repos instead, frozen in
    ``<root>/<out>/files.json`` and taken in a fixed shuffled order, so any budget is a random sample."""
    root = Path(args.root)
    if args.repo:
        entries = list_repo_files(root, args.out, args.repo, args.pattern)
        order = list(range(len(entries)))
        random.Random(0).shuffle(order)
        outdir = root / args.out / args.part
        tasks = []
        for i in order:
            e = entries[i]
            stem = re.sub(r"[^A-Za-z0-9]+", "_", e["repo"].split("/")[-1])
            tasks.append(dict(e, out=str(outdir / f"{stem}-{i:06d}.bin"), scratch=args.scratch, text=args.text,
                              tokenizer=str(root / "tokenizer.json"), min_tokens=args.min_tokens))
        tasks = split_task(tasks, args.task)
        budget = args.max_tokens_total / int(args.task.split("/")[1])
        done = run_budgeted(raw_file, tasks, args.workers, budget,
                            ("source_file", "tokens", "documents", "seen", "dropped_duplicates"))
        print(f"raw {args.repo} -> {args.out}: {done / 1e9:.2f}B tokens this job", flush=True)
        return
    import sources as S

    listing = root / args.source / "files.json"
    if not listing.exists():
        raise SystemExit(f"{listing} missing: run prepare.py list --sources {args.source} first")
    if not (root / args.source / "val" / "assigned.txt").exists():
        raise SystemExit(f"{args.source}/val not assigned yet: its files must be known before we take ours")
    files = json.loads(listing.read_text())
    taken = {int(i) for log in (root / args.source).glob("*/assigned.txt") for i in log.read_text().split()}
    first = max(int(i) for i in (root / args.source / "val/assigned.txt").read_text().split()) + 1
    outdir = root / args.out / args.part
    text = S.SOURCES[args.source].get("text", "text")
    tasks = [dict(f, out=str(outdir / f"{args.source}-{i:06d}.bin"), scratch=args.scratch, text=text,
                  tokenizer=str(root / "tokenizer.json"), min_tokens=args.min_tokens)
             for i, f in enumerate(files) if i >= first and i not in taken]
    tasks = split_task(tasks, args.task)
    budget = args.max_tokens_total / int(args.task.split("/")[1])
    done = run_budgeted(raw_file, tasks, args.workers, budget,
                        ("source_file", "tokens", "documents", "seen", "dropped_duplicates"))
    print(f"raw {args.source} -> {args.out}: {done / 1e9:.2f}B tokens this job", flush=True)


# ---------------------------------------------------------------- synthetic retrieval
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])")
_FUNCTION = re.compile(r"^\s*(?:def|function|func|fn|sub)\s+([A-Za-z_]\w{3,40})\s*\(", re.M)

TEMPLATES = {
    "which_doc": [("Question: Which document above contains the sentence \"{s}\"?\nAnswer:", " Document {k}"),
                  ("Q: In which numbered document does this sentence appear: \"{s}\"\nA:", " Document {k}"),
                  ("Find the sentence \"{s}\" in the documents above. Which document is it in?\n", "Document {k}")],
    "next_sentence": [("Question: In the text above, which sentence comes right after \"{s}\"?\nAnswer:", " {n}"),
                      ("Q: Quote the sentence that follows \"{s}\" in the documents above.\nA:", " {n}"),
                      ("Continue the quotation from the documents above: \"{s}\" ...\n", "{n}")],
    "first_words": [("Question: How does Document {k} begin?\nAnswer:", " {f}"),
                    ("Q: Quote the first words of Document {k}.\nA:", " {f}")],
    "which_file": [("Question: Which file above defines the function `{s}`?\nAnswer:", " File {k}"),
                   ("Q: In which numbered file is `{s}` defined?\nA:", " File {k}")],
}


class Filler:
    """Random documents (adjacent duplicates skipped) from token shards, for haystacks."""

    def __init__(self, root: Path, sources: list[str], rng: random.Random, max_doc: int,
                 parts: tuple = ("mid1-000",)):
        self.files = [p for s in sources for part in parts for p in sorted((root / s).glob(f"{part}/*.bin"))
                      if p.with_suffix(".json").exists() and p.stat().st_size > 0]
        if not self.files:
            raise SystemExit(f"no filler shards for {sources}")
        self.rng, self.max_doc = rng, max_doc

    def document(self) -> np.ndarray:
        while True:
            path = self.rng.choice(self.files)
            size = path.stat().st_size // DTYPE.itemsize
            at = self.rng.randrange(max(1, size - 4 * self.max_doc))
            window = np.fromfile(path, dtype=DTYPE, count=4 * self.max_doc, offset=at * DTYPE.itemsize)
            eos = np.flatnonzero(window == EOS_ID)
            if eos.size < 3:
                continue
            for a, b in zip(eos[:-1], eos[1:]):
                doc = window[a + 1:b]
                if 64 <= doc.size <= self.max_doc:
                    return doc


def synth_document(rng: random.Random, tok, fillers: dict, length: int, questions: int, code_share: float):
    """One document of exactly ``length`` tokens: numbered documents (or code files) then questions."""
    code = rng.random() < code_share
    filler = fillers["code" if code else "text"]
    noun = "File" if code else "Document"
    seq, docs, k = [], [], 1
    while len(seq) < length - 1:
        body = filler.document()
        header = tok.encode(f"{'' if not seq else chr(10) + chr(10)}### {noun} {k}\n", add_special_tokens=False).ids
        begin = len(seq) + len(header)
        seq.extend(header)
        seq.extend(body.tolist())
        docs.append((k, begin, len(seq), body))
        k += 1
    reserve = 160 * questions + 64
    complete = [d for d in docs if d[2] <= length - 1 - reserve]
    qa_ids, answers, tries = [], 0, 0
    intro = tok.encode("\n\n### Questions\n", add_special_tokens=False).ids
    while answers < questions and tries < 8 * questions and complete:
        tries += 1
        number, _, _, body = rng.choice(complete)
        text = tok.decode(body.tolist())
        if code:
            names = [n for n in _FUNCTION.findall(text) if text.count(n) <= 3]
            if not names:
                continue
            kind, fields = "which_file", {"s": rng.choice(names), "k": number}
        else:
            sentences = [s.strip() for s in _SENTENCE.split(text) if 6 <= len(s.split()) <= 40]
            if len(sentences) < 3:
                continue
            kind = rng.choice(["which_doc", "next_sentence", "next_sentence", "first_words"])
            i = rng.randrange(len(sentences) - 1)
            fields = {"s": sentences[i], "n": sentences[i + 1], "k": number, "f": " ".join(text.split()[:12])}
            if kind == "next_sentence" and text.count(sentences[i]) != 1:
                continue
        prompt, answer = rng.choice(TEMPLATES[kind])
        piece = tok.encode(("\n\n" if answers else "") + prompt.format(**fields) + answer.format(**fields),
                           add_special_tokens=False).ids
        if len(intro) + len(qa_ids) + len(piece) > reserve:
            break
        qa_ids.extend(piece)
        answers += 1
    if not answers:
        return None
    qa_ids = intro + qa_ids
    out = np.asarray(seq[:length - 1 - len(qa_ids)] + qa_ids + [EOS_ID], dtype=DTYPE)
    assert out.size == length
    return out


def synth_shard(task: dict) -> dict:
    out = Path(task["out"])
    if out.with_suffix(".json").exists():
        return json.loads(out.with_suffix(".json").read_text())
    rng = random.Random(task["seed"])
    tok = tokenizer(task["tokenizer"])
    root = Path(task["root"])
    parts = tuple(task.get("filler_parts", ("mid1-000",)))
    fillers = {"text": Filler(root, task["text_sources"], rng, task["max_doc"], parts),
               "code": Filler(root, task["code_sources"], rng, task["max_doc"], parts)}
    pieces = []
    while len(pieces) < task["docs"]:
        doc = synth_document(rng, tok, fillers, task["length"], task["questions"], task["code_share"])
        if doc is not None:
            pieces.append(doc)
    return publish(out, np.concatenate(pieces), {"length": task["length"], "documents": len(pieces),
                                                 "seed": task["seed"], "questions": task["questions"]})


def synth(args):
    root = Path(args.root)
    per_shard = max(1, args.shard_tokens // args.length)
    shards = -(-args.docs // per_shard)
    tasks = [dict(out=str(root / args.out / args.part / f"{i:05d}.bin"), seed=zlib.crc32(f"{args.out}-{i}".encode()),
                  root=str(root), tokenizer=str(root / "tokenizer.json"), length=args.length,
                  docs=min(per_shard, args.docs - i * per_shard), questions=args.questions,
                  text_sources=args.text_sources.split(","), code_sources=args.code_sources.split(","),
                  code_share=args.code_share, max_doc=min(args.length // 4, 16384),
                  filler_parts=args.filler_parts.split(","))
             for i in range(shards)]
    tasks = split_task(tasks, args.task)
    with ProcessPoolExecutor(args.workers) as pool:
        for meta in pool.map(synth_shard, tasks):
            print(json.dumps({k: meta[k] for k in ("tokens", "documents", "length")}), flush=True)


# ---------------------------------------------------------------- counts
def count(args):
    root = Path(args.root)
    for source in args.sources.split(","):
        metas = [json.loads(p.read_text()) for p in sorted((root / source).glob("part-*/*.json"))]
        tokens = sum(m.get("tokens", 0) for m in metas)
        docs = sum(m.get("documents", 0) for m in metas)
        print(f"{source}: {len(metas)} shards, {tokens / 1e9:.3f}B tokens, {docs} documents", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["agent", "raw", "derive", "synth", "count"])
    p.add_argument("--root", required=True)
    p.add_argument("--out", default="")
    p.add_argument("--part", default="part-000")
    p.add_argument("--task", default="0/1")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--min-tokens", type=int, default=8192)
    p.add_argument("--scratch", default="/tmp/ohara-ctx", help="agent --repo / raw: download dir")
    p.add_argument("--max-tokens-total", type=float, default=float("inf"), help="agent/raw: over all --task jobs")
    # agent
    p.add_argument("--inputs", default="", help="agent: local parquet globs (comma list)")
    p.add_argument("--repo", default="", help="agent: HF dataset repos (comma list), files downloaded one by one")
    p.add_argument("--pattern", default="*.parquet", help="agent --repo: fnmatch on the repo path")
    p.add_argument("--all", action="store_true", help="agent: keep unresolved trajectories too")
    # derive / raw
    p.add_argument("--source", default="")
    p.add_argument("--parts", default="mid1-000", help="derive: token parts of --source to read")
    p.add_argument("--text", default="text", help="raw --repo: the text field of each record")
    # synth
    p.add_argument("--length", type=int, default=32768)
    p.add_argument("--docs", type=int, default=1000)
    p.add_argument("--questions", type=int, default=6)
    p.add_argument("--shard-tokens", type=int, default=2**28)
    p.add_argument("--text-sources", default="fineweb_edu,dclm,arxiv,wiki,books,pes2o")
    p.add_argument("--code-sources", default="stack_edu")
    p.add_argument("--code-share", type=float, default=0.3)
    p.add_argument("--filler-parts", default="mid1-000", help="synth: token parts the haystack documents come from")
    p.add_argument("--sources", default="")
    args = p.parse_args(argv)
    {"agent": agent, "raw": raw, "derive": derive, "synth": synth, "count": count}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
