"""Plan-v2 new sources (docs/pretrain/plan_v2.md section 7), registered into the snapshot's ``SOURCES``.

Importing this module (tokenize_range.py does) adds ``NEW`` to ``sources.SOURCES`` of the code snapshot
next to it, so the shared ``scripts/data/sources.py`` stays untouched. Commands (run via py.sbatch):

    # what a repo holds: files and GB per directory, and the columns/keys of one file per directory
    python -I sources_v2.py probe --repos tokyotech-llm/swallow-code-v2,nvidia/... [--depth 3]
    # freeze <root>/<source>/files.json (prepare.list_files: sorted, seeded shuffle, revision + size) and
    # check the text key on the first file of each list
    python -I sources_v2.py freeze --root DATA/tokens --sources swallow_code_v2,...
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sources as S  # noqa: E402  (the snapshot next to this file, the same module prepare.py imports)

NS1, NS11, NS12 = (f"nvidia/Nemotron-Pretraining-Specialized-v{v}" for v in ("1", "1.1", "1.2"))
# Layout and text columns checked with ``probe`` (plan_v2/logs/pv2-probe-4467.log, Nov 7). Same entry format as
# sources.py; ``exclude_basenames_of``: drop files whose basename appears in those sources' files.json.
NEW: dict = {
    # Qwen3-235B rewrites of The Stack v2 Python (stage 5 = final auto-formatted); jsonl, ~6.4 GB/file
    "swallow_code_v2": dict(files=[("tokyotech-llm/swallow-code-v2", "stage5-auto-format/python/medium", "*.jsonl")]),
    # Qwen3-235B-Thinking rewrites of FineMath: Q&A and textbook styles; jsonl, ~0.4-0.7 GB/file
    "swallow_math_v2": dict(files=[("tokyotech-llm/swallow-math-v2", "stage3-qa", "*.jsonl"),
                                   ("tokyotech-llm/swallow-math-v2", "stage3-textbook", "*.jsonl")]),
    # Nemotron Specialized (parquet: text, license, metadata, uuid)
    "nemo_stem_sft": dict(files=[(NS1, "Nemotron-Pretraining-STEM-SFT", "*.parquet")]),
    "nemo_mcq": dict(files=[(NS11, "Nemotron-Pretraining-Multiple-Choice", "*.parquet"),
                            (NS12, "Nemotron-Pretraining-Multiple-Choice", "*.parquet")]),
    "nemo_code_concepts": dict(files=[(NS11, "Nemotron-Pretraining-Code-Concepts", "*.parquet")]),
    "nemo_math_textbooks": dict(files=[(NS1, "Nemotron-Pretraining-Math-Textbooks", "*.parquet")]),
    "nemo_rqa": dict(files=[(NS1, "Nemotron-Pretraining-RQA", "*.parquet")]),
    # Dolmino pool Nemotron synth-QA (~360 MB/file); the mix's files of the same name are ~8 MB subsamples
    # of them, so every pool file whose name is in dolmino / dolmino_i2 (mix-1125) is dropped.
    "nemo_synth_qa": dict(files=[("allenai/dolma3_dolmino_pool", "data/nemotron-synth-qa", "*.jsonl.zst")],
                          exclude_basenames_of=["dolmino", "dolmino_i2"]),
}
S.SOURCES.update(NEW)


def _columns(fs, path: str) -> list[str]:
    """Column names (parquet footer) or the keys of the first JSON record of a repo file."""
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        with fs.open(path, "rb") as handle:
            return pq.ParquetFile(handle).schema_arrow.names
    with fs.open(path, "rb", block_size=1 << 20) as handle:
        raw = handle
        if path.endswith(".zst"):
            import pyarrow as pa

            raw = pa.CompressedInputStream(pa.PythonFile(handle, mode="r"), "zstd")
        elif path.endswith(".gz"):
            import gzip

            raw = gzip.GzipFile(fileobj=handle)
        line = io.TextIOWrapper(raw, encoding="utf-8").readline()
    record = json.loads(line)
    return [f"{k}:{type(v).__name__}" for k, v in record.items()]


def probe(args):
    from huggingface_hub import HfApi, HfFileSystem

    api, fs = HfApi(), HfFileSystem()
    for repo in args.repos.split(","):
        info = api.dataset_info(repo)
        card = (info.card_data or {})
        license_ = card.get("license") if hasattr(card, "get") else getattr(card, "license", None)
        print(f"== {repo} sha {info.sha} gated {info.gated} license {license_}", flush=True)
        dirs: dict = collections.defaultdict(lambda: [0, 0, None])
        for entry in api.list_repo_tree(repo, repo_type="dataset", revision=info.sha, recursive=True,
                                        path_in_repo=args.prefix or None):
            if not hasattr(entry, "size"):
                continue
            key = "/".join(entry.path.split("/")[:-1][:args.depth]) or "."
            d = dirs[key]
            d[0] += 1
            d[1] += entry.size
            if d[2] is None and entry.path.endswith((".parquet", ".jsonl", ".jsonl.zst", ".json.gz", ".jsonl.gz")):
                d[2] = entry.path
        for key in sorted(dirs):
            n, size, sample = dirs[key]
            cols = ""
            if sample and args.schema:
                try:
                    cols = _columns(fs, f"datasets/{repo}@{info.sha}/{sample}")
                except Exception as exc:  # noqa: BLE001
                    cols = f"ERR {exc!r}"[:200]
            print(f"  {key:70s} {n:6d} files {size / 1e9:8.2f} GB  {sample or ''}  {cols}", flush=True)


def freeze(args):
    import prepare as P  # noqa: E402

    from huggingface_hub import HfFileSystem

    root, fs = Path(args.root), HfFileSystem()
    for source in args.sources.split(","):
        files = _list_files(P, root, source)
        key = S.SOURCES[source].get("text", "text")
        first = files[0]
        cols = _columns(fs, f"datasets/{first['repo']}@{first['revision']}/{first['path']}")
        ok = any(c.split(":")[0] == key for c in cols)
        print(f"{source}: {len(files)} files, {sum(f['size'] for f in files) / 1e9:.2f} GB, "
              f"rev {first['revision'][:8]}, sizes {min(f['size'] for f in files) / 1e6:.0f}-"
              f"{max(f['size'] for f in files) / 1e6:.0f} MB, text key {key!r} {'OK' if ok else 'MISSING'} in {cols}",
              flush=True)
        if not ok:
            raise SystemExit(f"{source}: text key {key!r} not in {cols}")
        if first["path"].endswith(".parquet") and "license" in cols:
            import collections as C

            import pyarrow.parquet as pq

            for f in files[:3]:
                with fs.open(f"datasets/{f['repo']}@{f['revision']}/{f['path']}", "rb") as handle:
                    lic = pq.ParquetFile(handle).read(columns=["license"]).column(0).to_pylist()
                print(f"  license column of {f['path']}: {dict(C.Counter(lic).most_common(5))}", flush=True)


def _list_files(P, root: Path, source: str) -> list[dict]:
    """prepare.list_files, but files whose basename is in ``exclude_basenames_of`` sources are dropped
    before the seeded shuffle (same sort + shuffle as prepare.py otherwise)."""
    spec = S.SOURCES[source]
    path = root / source / "files.json"
    if path.exists() or not spec.get("exclude_basenames_of"):
        return P.list_files(root, source)
    import fnmatch
    import random

    from huggingface_hub import HfApi

    banned = {f["path"].rsplit("/", 1)[-1] for s in spec["exclude_basenames_of"]
              for f in json.loads((root / s / "files.json").read_text())}
    api, files, dropped = HfApi(), [], 0
    for repo, directory, pattern in spec["files"]:
        revision = api.dataset_info(repo).sha
        for entry in api.list_repo_tree(repo, repo_type="dataset", revision=revision,
                                        path_in_repo=directory or None, recursive=True):
            relative = entry.path[len(directory):].lstrip("/") if directory else entry.path
            if hasattr(entry, "size") and fnmatch.fnmatch(relative, pattern):
                if entry.path.rsplit("/", 1)[-1] in banned:
                    dropped += 1
                    continue
                files.append({"repo": repo, "revision": revision, "path": entry.path, "size": entry.size})
    files.sort(key=lambda f: (f["repo"], f["path"]))
    random.Random(f"ohara-{source}").shuffle(files)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(files))
    print(f"{source}: dropped {dropped} files named as in {spec['exclude_basenames_of']} "
          f"({len(banned)} names); kept {len(files)}", flush=True)
    return files


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--repos", required=True)
    p.add_argument("--prefix", default="")
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--schema", action="store_true")
    f = sub.add_parser("freeze")
    f.add_argument("--root", required=True)
    f.add_argument("--sources", required=True)
    args = ap.parse_args()
    {"probe": probe, "freeze": freeze}[args.cmd](args)


if __name__ == "__main__":
    main()
