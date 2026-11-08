"""Fetch the raw SFT source files (sources.py) into ``<raw>/<source>/<repo path>``.

    python scripts/sft/download.py --raw R [--sources a,b] [--workers 3] [--list-only]

The repo revision and the matched file list are frozen in ``<raw>/<source>/files.json`` on first
run. A file is complete once ``<path>.done`` exists (resumable; partial files are restarted).
``max_bytes`` > 0 fetches only the first bytes of a JSONL file (HTTP range) and cuts at the last
full line, so a 24 GB file can be sampled from its head.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft_sources as S  # noqa: E402


def file_list(raw: Path, src: S.Source) -> list[dict]:
    path = raw / src.name / "files.json"
    if path.exists():
        return _resize(raw, src, path, json.loads(path.read_text()))
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.dataset_info(src.repo, files_metadata=True)
    out, seen = [], set()
    for pattern, max_bytes in src.files:
        for sib in sorted(info.siblings, key=lambda s: s.rfilename):
            if fnmatch.fnmatch(sib.rfilename, pattern) and sib.rfilename not in seen:
                seen.add(sib.rfilename)
                out.append({"repo": src.repo, "revision": info.sha, "path": sib.rfilename,
                            "size": sib.size, "max_bytes": max_bytes})
    if not out:
        raise SystemExit(f"{src.name}: no files match {src.files}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return out


def _resize(raw: Path, src: S.Source, path: Path, entries: list[dict]) -> list[dict]:
    """Apply a changed ``max_bytes`` of the registry to the frozen list (same revision). A head-sampled
    file whose budget grew loses its ``.done`` marker so it is fetched again; prep's units for it
    must be rebuilt (``prep.py units --refresh`` + delete its norm outputs)."""
    changed = False
    for e in entries:
        want = next((mb for pattern, mb in src.files if fnmatch.fnmatch(e["path"], pattern)), e["max_bytes"])
        if want == e["max_bytes"]:
            continue
        old = e["size"] if not e["max_bytes"] else min(e["size"] or 0, e["max_bytes"])
        new = e["size"] if not want else min(e["size"] or 0, want)
        e["max_bytes"], changed = want, True
        done = raw / src.name / (e["path"] + ".done")
        if new > old and done.exists():
            done.unlink()
            print(f"{src.name}/{e['path']}: max_bytes grew ({old / 1e9:.1f} -> {new / 1e9:.1f} GB): refetch", flush=True)
    if changed:
        path.write_text(json.dumps(entries, indent=1))
    return entries


def _partial(entry: dict, dest: Path):
    import requests
    from huggingface_hub import hf_hub_url

    url = hf_hub_url(entry["repo"], entry["path"], repo_type="dataset", revision=entry["revision"])
    headers = {"Range": f"bytes=0-{entry['max_bytes'] - 1}"}
    if os.environ.get("HF_TOKEN"):
        headers["authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    tmp = dest.with_name(dest.name + ".part")
    with requests.get(url, headers=headers, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 22):
                f.write(chunk)
    # Cut at the last newline: the tail line is incomplete.
    size = tmp.stat().st_size
    with open(tmp, "rb+") as f:
        back = min(size, 1 << 26)
        while True:
            f.seek(size - back)
            tail = f.read(back)
            cut = tail.rfind(b"\n")
            if cut >= 0 or back == size:
                break
            back = min(size, back * 4)
        f.truncate(size - back + cut + 1 if cut >= 0 else 0)
    tmp.replace(dest)


def fetch(raw: Path, src_name: str, entry: dict) -> str:
    dest = raw / src_name / entry["path"]
    done = dest.with_name(dest.name + ".done")
    if done.exists():
        return f"{src_name}/{entry['path']}: done"
    dest.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for attempt in range(6):
        try:
            if entry.get("max_bytes") and entry["size"] and entry["size"] > entry["max_bytes"]:
                _partial(entry, dest)
            else:
                from huggingface_hub import hf_hub_download

                hf_hub_download(entry["repo"], entry["path"], repo_type="dataset", revision=entry["revision"],
                                local_dir=raw / src_name)
            break
        except Exception as e:  # noqa: BLE001
            print(f"{src_name}/{entry['path']}: attempt {attempt} failed: {e!r}"[:400], flush=True)
            if attempt == 5:
                raise
            time.sleep(30 * (attempt + 1))
    size = dest.stat().st_size
    done.write_text(json.dumps({"bytes": size, "seconds": time.time() - t0, "finished": time.time()}))
    return f"{src_name}/{entry['path']}: {size / 1e9:.2f} GB in {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--sources", default="")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--list-only", action="store_true")
    args = ap.parse_args()
    raw = Path(args.raw)
    names = args.sources.split(",") if args.sources else [s.name for s in S.SOURCES]
    jobs = []
    for name in names:
        src = S.BY_NAME[name]
        if not src.files:
            continue
        entries = file_list(raw, src)
        total = sum(min(e["size"] or 0, e["max_bytes"] or 1 << 62) for e in entries)
        print(f"{name}: {len(entries)} files, {total / 1e9:.1f} GB", flush=True)
        jobs += [(name, e) for e in entries]
    if args.list_only:
        return
    # Small files first, so every source gets its first inputs early.
    jobs.sort(key=lambda j: min(j[1]["size"] or 0, j[1]["max_bytes"] or 1 << 62))
    with ThreadPoolExecutor(args.workers) as pool:
        for msg in pool.map(lambda j: fetch(raw, *j), jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
