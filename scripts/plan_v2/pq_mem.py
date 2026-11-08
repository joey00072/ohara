"""Peak RSS of reading one source file's text column, per reader variant (incident P20 diagnosis).

    python -I pq_mem.py --root DATA/tokens --source fineweb_edu --index 128 --scratch /tmp/x
"""

import argparse
import json
import resource
import subprocess
import sys
from pathlib import Path


def variant(path: str, key: str, kind: str):
    import pyarrow.parquet as pq

    n = chars = 0
    if kind == "prepare":  # prepare.iter_texts as is
        it = (t for b in pq.ParquetFile(path).iter_batches(columns=[key], batch_size=1024)
              for t in b.column(0).to_pylist())
    elif kind == "stream":
        pf = pq.ParquetFile(path, buffer_size=1 << 20, pre_buffer=False)
        it = (t for b in pf.iter_batches(columns=[key], batch_size=256, use_threads=False)
              for t in b.column(0).to_pylist())
    else:  # one row group at a time
        pf = pq.ParquetFile(path, buffer_size=1 << 20, pre_buffer=False)
        it = (t for g in range(pf.num_row_groups)
              for b in pf.read_row_group(g, columns=[key], use_threads=False).to_batches(256)
              for t in b.column(0).to_pylist())
    for t in it:
        n += 1
        chars += len(t or "")
    print(json.dumps({"kind": kind, "docs": n, "chars": chars,
                      "maxrss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20}), flush=True)


def _cgroup() -> Path:
    rel = Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
    path = Path("/sys/fs/cgroup") / rel
    while path != Path("/sys/fs/cgroup") and not (path / "memory.current").exists():
        path = path.parent
    return path.parent if path.name.startswith("task_") else path


def tokenize_probe(args):
    """tokenize_file on one file (2 copies in parallel, like 2 workers) while printing the job cgroup's
    memory.current and the anon/file/dirty/writeback split every 10 s."""
    import threading
    import time
    from concurrent.futures import ProcessPoolExecutor

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import tokenize_range as TR

    cg = _cgroup()
    root = Path(args.root)
    f = json.loads((root / args.source / "files.json").read_text())[args.index]
    out = Path(args.tokenize_to)
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            stat = dict(line.split() for line in (cg / "memory.stat").read_text().splitlines())
            cur = int((cg / "memory.current").read_text())
            print(f"{time.strftime('%H:%M:%S')} current {cur / 2**30:.2f}G anon {int(stat['anon']) / 2**30:.2f}G "
                  f"file {int(stat['file']) / 2**30:.2f}G dirty {int(stat['file_dirty']) / 2**30:.2f}G "
                  f"writeback {int(stat['file_writeback']) / 2**30:.2f}G", flush=True)
            stop.wait(10)

    print(f"cgroup {cg}", flush=True)
    threading.Thread(target=sample, daemon=True).start()
    tasks = [dict(f, out=str(out / f"{k}" / "000000.bin"), scratch=args.scratch,
                  tokenizer=str(root / "tokenizer.json"), text="text") for k in range(2)]
    with ProcessPoolExecutor(2) as pool:
        for meta in pool.map(TR.tokenize_file, tasks):
            print(json.dumps({k: meta[k] for k in ("tokens", "download_s", "tokenize_s")}), flush=True)
    time.sleep(20)
    stop.set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--source")
    ap.add_argument("--index", type=int)
    ap.add_argument("--scratch")
    ap.add_argument("--run", nargs=3)
    ap.add_argument("--tokenize-to", default="", help="run tokenize_range.tokenize_file into this dir, sampling the cgroup")
    args = ap.parse_args()
    if args.run:
        return variant(*args.run)
    if args.tokenize_to:
        return tokenize_probe(args)
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    f = json.loads((Path(args.root) / args.source / "files.json").read_text())[args.index]
    local = hf_hub_download(f["repo"], f["path"], repo_type="dataset", revision=f["revision"],
                            local_dir=args.scratch)
    md = pq.ParquetFile(local).metadata
    rgs = [md.row_group(i) for i in range(md.num_row_groups)]
    print(f"{f['path']}: {f['size'] / 1e9:.2f} GB, {md.num_rows} rows, {md.num_row_groups} row groups, "
          f"rows/rg max {max(r.num_rows for r in rgs)}, uncompressed/rg max "
          f"{max(r.total_byte_size for r in rgs) / 1e9:.2f} GB", flush=True)
    for kind in ("stream", "rowgroup", "prepare"):
        subprocess.run([sys.executable, "-I", __file__, "--run", local, "text", kind], check=False)


if __name__ == "__main__":
    main()
