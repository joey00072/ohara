"""Tokenize an explicit file range of a source into a new part (plan v2 fresh data).

    python -I tokenize_range.py --root DATA/tokens --source dclm --part v2-001 \
        --start 840 --end 2730 --target 26e9 --workers 4 --scratch /tmp/x

Unlike ``prepare.py run`` (which hands out files from the front/back cursor), this takes files
``[start, end)`` of the frozen ``<source>/files.json`` in order, so the range is chosen explicitly
(docs/pretrain/plan_v2.md, "Data partition"). Output is prepare.py-compatible: ``<index>.bin`` +
``.json`` sidecar per file, ``assigned.txt``, ``CLOSED`` once the finished shards reach ``--target``
(or the range runs out). A document identical to the one right before it is dropped (Dolma 3 stores
some sources' records 2-4x back to back, INCIDENTS I48). Resumable: rerun the same command.
Refuses a range that overlaps another part's assigned files of the same source. ``--path-regex``
keeps only the files of the range whose repo path matches (``re.search``), e.g. some Dolmino subsets;
the others stay free for another part. Sources added by ``sources_v2.py`` (next to this file) are known.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare as P  # noqa: E402  (a snapshot of scripts/data/prepare.py, copied next to this file)
import sources_v2  # noqa: E402,F401  (registers the plan-v2 sources in P.S.SOURCES)


CHUNK = 1 << 26  # 64 MB
PIECE = 1 << 20  # chars: longer documents are encoded in pieces cut after a newline (P24)
GROUP = 1 << 22  # chars per encode_batch call


def pieces(text: str) -> list[str]:
    """``text`` cut into pieces of <= PIECE chars, each ending right after a newline when there is one
    (a pretokenizer boundary), so encoding the pieces gives the same tokens up to the cuts."""
    out, start = [], 0
    while len(text) - start > PIECE:
        cut = text.rfind("\n", start + PIECE // 2, start + PIECE) + 1 or start + PIECE
        out.append(text[start:cut])
        start = cut
    out.append(text[start:])
    return out


def _drop_cache(handle):
    """Write back and evict a file's page cache: the job cgroup is charged for it (P20)."""
    handle.flush()
    os.fsync(handle.fileno())
    os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def _copy(src: Path, dst: Path):
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        while chunk := fin.read(CHUNK):
            fout.write(chunk)
            _drop_cache(fout)
        os.posix_fadvise(fin.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def tokenize_file(task: dict) -> dict:
    from huggingface_hub import hf_hub_download

    start = time.time()
    out = Path(task["out"])
    scratch = Path(task["scratch"]) / f"{out.parent.parent.name}-{out.parent.name}-{out.stem}"
    shutil.rmtree(scratch, ignore_errors=True)
    for attempt in range(6):
        try:
            local = Path(hf_hub_download(task["repo"], task["path"], repo_type="dataset",
                                         revision=task["revision"], local_dir=scratch / "dl"))
            break
        except Exception:
            if attempt == 5:
                raise
            time.sleep(30 * (attempt + 1))
    downloaded = time.time()
    tok = P._tokenizer(task["tokenizer"])
    tmp = scratch / "shard.bin"
    stats = dict(tokens=0, documents=0, chars=0, dropped_duplicates=0)
    previous = None
    written = [0]
    with open(tmp, "wb") as handle:
        batch: list[str] = []
        pending = 0

        def encode(group):  # [(piece, last piece of its document)]
            ids = []
            for (_, last), encoding in zip(group, tok.encode_batch([t for t, _ in group], add_special_tokens=False)):
                ids.extend(encoding.ids)
                if last:
                    ids.append(P.EOS_ID)
            np.asarray(ids, dtype=P.DTYPE).tofile(handle)
            stats["tokens"] += len(ids)

        def flush():
            # Bounded memory: one encode_batch call holds <= GROUP chars (a giant OCR'd book is cut into
            # pieces; tokenizers' Encoding objects cost ~100 B per token, P24).
            group, size = [], 0
            for text in batch:
                parts = pieces(text) if len(text) > PIECE else [text]
                for k, part in enumerate(parts):
                    if group and size + len(part) > GROUP:
                        encode(group)
                        group, size = [], 0
                    group.append((part, k == len(parts) - 1))
                    size += len(part)
            if group:
                encode(group)
            if handle.tell() - written[0] > CHUNK * 4:
                _drop_cache(handle)
                written[0] = handle.tell()
            stats["documents"] += len(batch)
            batch.clear()

        for text in P.iter_texts(local, task.get("text", "text")):
            if text == previous:
                stats["dropped_duplicates"] += 1
                continue
            previous = text
            batch.append(text)
            stats["chars"] += len(text)
            pending += len(text)
            if len(batch) == 256 or pending > GROUP:
                flush()
                pending = 0
        if batch:
            flush()
    local.unlink()  # the download's page cache goes with it
    out.parent.mkdir(parents=True, exist_ok=True)
    staged = out.with_name(f".{out.name}.tmp")
    _copy(tmp, staged)
    staged.replace(out)
    meta = {"source_file": task["path"], "repo": task["repo"], "revision": task["revision"],
            "file_bytes": task["size"], **stats, "tokenizer": P.TOKENIZER, "eos_id": P.EOS_ID,
            "download_s": round(downloaded - start, 1), "tokenize_s": round(time.time() - downloaded, 1),
            "finished": time.time(), "plan": "v2"}
    out.with_suffix(".json").write_text(json.dumps(meta))
    shutil.rmtree(scratch, ignore_errors=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--part", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--target", type=float, required=True, help="tokens (after dedup) to close the part")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--path-regex", default="", help="only files of the range whose path matches")
    args = ap.parse_args()
    root = Path(args.root)
    files = P.list_files(root, args.source)  # frozen files.json (built once for a new source)
    if not 0 <= args.start < args.end <= len(files):
        raise SystemExit(f"bad range [{args.start}, {args.end}) for {len(files)} files")
    part = root / args.source / args.part
    part.mkdir(parents=True, exist_ok=True)
    regex = re.compile(args.path_regex) if args.path_regex else None
    mine = {i for i in range(args.start, args.end) if regex is None or regex.search(files[i]["path"])}
    if not mine:
        raise SystemExit(f"no file of [{args.start}, {args.end}) matches --path-regex {args.path_regex!r}")
    for log in (root / args.source).glob("*/assigned.txt"):
        if log.parent == part:
            continue
        clash = mine & {int(x) for x in log.read_text().split()}
        if clash:
            raise SystemExit(f"range overlaps {log.parent.name}: {len(clash)} files, e.g. {min(clash)}")
    log = part / "assigned.txt"
    assigned = [int(x) for x in log.read_text().split()] if log.exists() else []
    if assigned and not set(assigned) <= mine:
        raise SystemExit(f"{part} already holds files outside [{args.start}, {args.end})")
    done = {}
    for i in assigned:
        sidecar = part / f"{i:06d}.json"
        if sidecar.exists():
            done[i] = json.loads(sidecar.read_text())
    if (part / "CLOSED").exists():
        print(f"{part} is CLOSED: {len(done)} shards, {sum(m['tokens'] for m in done.values()) / 1e9:.2f}B")
        return
    tokenizer = root / "tokenizer.json"
    text_key = P.S.SOURCES[args.source].get("text", "text")
    todo = [i for i in assigned if i not in done]
    cursor = max(assigned, default=args.start - 1) + 1
    ratio = [sum(m["tokens"] for m in done.values()), sum(m["file_bytes"] for m in done.values())]
    inflight = {}

    def tokens():
        return sum(m["tokens"] for m in done.values())

    def submit(pool, i):
        f = files[i]
        task = dict(f, out=str(part / f"{i:06d}.bin"), scratch=args.scratch, tokenizer=str(tokenizer), text=text_key)
        est = (ratio[0] / ratio[1] if ratio[1] else 0.4) * f["size"]
        inflight[pool.submit(tokenize_file, task)] = (i, est)

    print(f"{args.source}/{args.part}: files [{args.start}, {args.end}) ({len(mine)} match), {len(done)} done, "
          f"{tokens() / 1e9:.2f}B / {args.target / 1e9:.2f}B, resuming {len(todo)}", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        while True:
            while len(inflight) < args.workers:
                if todo:
                    submit(pool, todo.pop(0))
                    continue
                while cursor < args.end and cursor not in mine:
                    cursor += 1
                if cursor >= args.end or tokens() + sum(e for _, e in inflight.values()) >= args.target:
                    break
                with open(log, "a") as handle:
                    handle.write(f"{cursor}\n")
                submit(pool, cursor)
                cursor += 1
            if not inflight:
                break
            finished, _ = wait(inflight, return_when=FIRST_COMPLETED)
            for fut in finished:
                i, _ = inflight.pop(fut)
                try:
                    meta = fut.result()
                except Exception as exc:  # stays assigned; a rerun retries it
                    print(f"FAILED {args.source}/{args.part}/{i}: {exc!r}", flush=True)
                    continue
                done[i] = meta
                ratio[0] += meta["tokens"]
                ratio[1] += meta["file_bytes"]
                print(f"{args.source}/{args.part}/{i:06d}: {meta['tokens'] / 1e6:.1f}M tok, "
                      f"{meta['dropped_duplicates']} dup docs, dl {meta['download_s']}s tok {meta['tokenize_s']}s; "
                      f"total {tokens() / 1e9:.2f}B", flush=True)
    missing = [i for i in (int(x) for x in log.read_text().split()) if i not in done]
    if missing:
        raise SystemExit(f"{len(missing)} assigned files failed; rerun to retry: {missing[:10]}")
    if tokens() >= args.target or cursor >= args.end:
        (part / "CLOSED").touch()
        print(f"closed {args.source}/{args.part}: {len(done)} files, {tokens() / 1e9:.2f}B", flush=True)


if __name__ == "__main__":
    main()
