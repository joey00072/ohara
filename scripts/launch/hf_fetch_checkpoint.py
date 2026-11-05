"""Download a resumable checkpoint pushed by scripts/launch/hf_pusher.py into a local run dir.

    python scripts/launch/hf_fetch_checkpoint.py --repo joey00072/ohara-d28-a1b-stage1-state \\
        --run-dir $RUN [--step latest|pre_decay|<milestone>|N] [--data-root DIR] [--list]

Only folders with ``COMPLETE.json`` are trusted (old-layout root ``step_*`` folders are accepted
with sizes + LFS sha256 from the Hub's tree). Downloads go to ``$RUN/hf_fetch/`` (resumable: rerun
after a failure, finished files are skipped; a squash of ``main`` mid-download is retried), every
file is checked against the marker's size and sha256, then the checkpoint is renamed atomically to
``$RUN/ckpt/step_N`` (permanent) or ``$RUN/ckpt/temporary/step_N`` so ``checkpoint.resume=auto``
picks it up. Also restores ``$RUN/ckpt/config.json``, ``$RUN/data_manifest.json`` (``root``
rewritten with ``--data-root``), the frozen code to ``$RUN/code`` and the original run files to
``$RUN/hf_restore/step_N/``, and writes and prints ``$RUN/resume_command.sh``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MARKER, PREFIX = "COMPLETE.json", "checkpoints"
STEP_DIR = re.compile(r"^step_(\d+)$")


def log(message):
    print(f"[fetch] {message}", file=sys.stderr, flush=True)


def sha256_file(path, chunk=8 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def retry(fn, attempts, what):
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as error:  # noqa: BLE001 - network errors, a squashed revision: retry
            if attempt == attempts - 1:
                raise
            wait = min(15 * 2**attempt, 600)
            log(f"{what} failed ({type(error).__name__}: {str(error)[:200]}); retry in {wait}s")
            time.sleep(wait)
    return None


def listing(api, repo, attempts):
    """{step: {"prefix", "legacy", "marker"}} of the complete checkpoints on main."""
    files = retry(lambda: api.list_repo_files(repo), attempts, "list")
    found = {}
    for path in files:
        parts = path.split("/")
        if parts[0] == PREFIX and len(parts) == 3 and parts[2] == MARKER and STEP_DIR.match(parts[1]):
            found[int(STEP_DIR.match(parts[1]).group(1))] = {"prefix": f"{PREFIX}/{parts[1]}", "legacy": False}
        elif len(parts) == 2 and parts[1] == "trainer.json" and STEP_DIR.match(parts[0]):
            found.setdefault(int(STEP_DIR.match(parts[0]).group(1)), {"prefix": parts[0], "legacy": True})
    return found


def read_marker(api, repo, entry, cache, attempts):
    if entry["legacy"]:  # old layout: file list from the tree; trainer.json gives kind/milestone
        tree = retry(lambda: list(api.list_repo_tree(repo, path_in_repo=entry["prefix"], recursive=True)),
                     attempts, "tree")
        meta = json.loads(Path(retry(lambda: api.hf_hub_download(repo, f"{entry['prefix']}/trainer.json",
                                                                 local_dir=str(cache)), attempts, "meta")).read_text())
        files = [{"path": e.path[len(entry["prefix"]) + 1:], "size": e.size,
                  "sha256": e.lfs.sha256 if getattr(e, "lfs", None) else None}
                 for e in tree if getattr(e, "size", None) is not None]
        return {"step": meta["step"], "tokens": meta.get("tokens"), "kind": meta.get("kind"),
                "milestone": meta.get("milestone"), "origin": "temporary" if meta.get("kind") == "temporary"
                else "permanent", "files": [{**f, "path": f"state/{f['path']}"} for f in files], "legacy": True}
    path = retry(lambda: api.hf_hub_download(repo, f"{entry['prefix']}/{MARKER}", local_dir=str(cache)),
                 attempts, "marker")
    return json.loads(Path(path).read_text())


def choose(found, markers, want):
    steps = sorted(found)
    if not steps:
        raise SystemExit("no complete checkpoint in the repo")
    if want == "latest":
        return steps[-1]
    if want.isdigit():
        if int(want) not in found:
            raise SystemExit(f"step {want} is not a complete checkpoint; have {steps}")
        return int(want)
    named = [s for s in steps if markers[s].get("milestone") == want]
    if not named:
        raise SystemExit(f"no complete checkpoint with milestone {want!r}; have "
                         f"{[(s, markers[s].get('milestone')) for s in steps]}")
    return named[-1]


def verify(root, files, workers, hashes=True):
    def check(entry):
        path = root / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["size"]:
            return f"{entry['path']}: size {path.stat().st_size if path.is_file() else 'missing'} != {entry['size']}"
        if hashes and entry.get("sha256") and sha256_file(path) != entry["sha256"]:
            return f"{entry['path']}: sha256 mismatch"
        return None

    with ThreadPoolExecutor(workers) as pool:
        return [e for e in pool.map(check, files) if e]


def train_args(launch_command):
    """The trainer arguments (after ``--``) of a launch_command.sh written by stage1.sh."""
    words = shlex.split(launch_command)
    if "--" in words:
        words = words[words.index("--") + 1:]
    elif any(w.endswith("pretrain_hybrid.py") for w in words):
        words = words[next(i for i, w in enumerate(words) if w.endswith("pretrain_hybrid.py")):]
    return words


def rewrite(args, overrides):
    """Replace ``--set key=...`` for every key in ``overrides`` (appending missing ones)."""
    out, seen = [], set()
    i = 0
    while i < len(args):
        if args[i] == "--set" and i + 1 < len(args):
            key = args[i + 1].split("=", 1)[0]
            if key in overrides:
                seen.add(key)
                if overrides[key] is not None:
                    out += ["--set", f"{key}={overrides[key]}"]
                i += 2
                continue
            out += args[i:i + 2]
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out + [x for k, v in overrides.items() if k not in seen and v is not None for x in ("--set", f"{k}={v}")]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default="joey00072/ohara-d28-a1b-stage1-state")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--step", default="latest", help="latest, pre_decay (any milestone name) or a step number")
    parser.add_argument("--data-root", help="rewrite the data manifest's root to this directory")
    parser.add_argument("--list", action="store_true", help="list complete checkpoints and exit")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--attempts", type=int, default=8)
    parser.add_argument("--no-hash", action="store_true", help="check sizes only (skip sha256)")
    parser.add_argument("--nproc", type=int, default=0, help="GPUs per node in the printed command (0 = auto)")
    args = parser.parse_args(argv)
    from huggingface_hub import HfApi, snapshot_download

    api, run = HfApi(), Path(args.run_dir).resolve()
    work = run / "hf_fetch"
    work.mkdir(parents=True, exist_ok=True)
    found = listing(api, args.repo, args.attempts)
    markers = {s: read_marker(api, args.repo, e, work / "markers", args.attempts) for s, e in found.items()}
    if args.list:
        for s in sorted(found):
            m = markers[s]
            print(f"step {s}\t{m.get('milestone') or m.get('kind')}\ttokens {m.get('tokens')}\t"
                  f"{sum(f['size'] for f in m['files']) / 1e9:.1f} GB\t{found[s]['prefix']}"
                  f"{'  (old layout)' if found[s]['legacy'] else ''}")
        return 0
    step = choose(found, markers, args.step)
    entry, marker = found[step], markers[step]
    name = f"step_{step:08d}"
    ckpt = run / "ckpt"
    target = ckpt / ("temporary" if marker.get("origin") == "temporary" else "") / name
    if (target / "trainer.json").is_file():
        log(f"{target} already installed")
    else:
        download = work / "download"
        prefix = entry["prefix"]
        state_files = [f for f in marker["files"] if f["path"].startswith("state/")]
        patterns = [f"{prefix}/*"] if not entry["legacy"] else [f"{prefix}/*", "run/*"]
        start = time.time()
        retry(lambda: snapshot_download(args.repo, revision="main", allow_patterns=patterns, local_dir=str(download),
                                        max_workers=args.workers), args.attempts, "download")
        local = download / prefix if not entry["legacy"] else download
        if entry["legacy"]:  # old layout: step_N/ and run/ at the root -> view as state/ + run/
            (download / "_legacy").mkdir(exist_ok=True)
            for sub, src in (("state", download / prefix), ("run", download / "run")):
                if src.exists() and not (download / "_legacy" / sub).exists():
                    src.rename(download / "_legacy" / sub)
            local = download / "_legacy"
        log(f"downloaded {sum(f['size'] for f in marker['files']) / 1e9:.2f} GB in {time.time() - start:.0f}s; verifying")
        errors = verify(local, marker["files"], args.workers, hashes=not args.no_hash)
        if errors:
            raise SystemExit("verification failed (rerun to resume the download):\n  " + "\n  ".join(errors[:20]))
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():  # an incomplete leftover: move aside first
            target.rename(target.with_name(f".trash-{name}-{int(time.time())}"))
        if any(not (local / f["path"]).exists() for f in state_files):
            raise SystemExit("checkpoint files missing after verification")
        os.rename(local / "state", target)  # atomic: trainer.json appears with every shard
        restore = run / "hf_restore" / name
        shutil.rmtree(restore, ignore_errors=True)
        restore.parent.mkdir(parents=True, exist_ok=True)
        if (local / "run").exists():
            os.rename(local / "run", restore)
        shutil.rmtree(download, ignore_errors=True)
        log(f"installed {target}")
    restore = run / "hf_restore" / name
    restore.mkdir(parents=True, exist_ok=True)
    for old, new in (("ckpt_config.json", ckpt / "config.json"), ("ckpt_milestones.json", None)):
        if new is not None and (restore / old).is_file() and not new.exists():
            shutil.copy2(restore / old, new)
    manifest = None
    if (restore / "data_manifest.json").is_file():
        manifest = run / "data_manifest.json"
        data = json.loads((restore / "data_manifest.json").read_text())
        if args.data_root:
            data["root"] = args.data_root
        manifest.write_text(json.dumps(data, indent=2) + "\n")
        missing = [p for parts in data.get("sources", {}).values() for p in parts
                   if not (Path(data["root"]) / p).exists()]
        if missing:
            log(f"WARNING: {len(missing)} data parts not found under {data['root']} (e.g. {missing[:3]}); "
                f"copy them or pass --data-root")
    code = run / "code"
    if (restore / "code.tar.gz").is_file() and not code.exists():
        tmp = run / "code.hf-tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        with tarfile.open(restore / "code.tar.gz") as tar:
            tar.extractall(tmp, filter="data")
        (tmp / "code").rename(code)
        tmp.rmdir()
    newer = [p for p in sorted(ckpt.glob("step_*")) + sorted((ckpt / "temporary").glob("step_*"))
             if (p / "trainer.json").exists() and int(p.name.split("_")[1]) > step
             and json.loads((p / "trainer.json").read_text()).get("kind") != "weights"]
    if newer:
        log(f"WARNING: newer local checkpoints {[str(p) for p in newer]} win under checkpoint.resume=auto; "
            f"use --set checkpoint.resume={target} to force this one")
    # The resume command: the original trainer arguments with this cluster's paths.
    launch = restore / "launch_command.sh"
    trainer = train_args(launch.read_text()) if launch.is_file() else ["examples/pretrain_hybrid.py"]
    if not trainer or not trainer[0].endswith(".py"):
        trainer = ["examples/pretrain_hybrid.py", *trainer]
    trainer = rewrite(trainer[1:], {"checkpoint.dir": str(ckpt), "checkpoint.resume": "auto",
                                    "data.source": str(manifest) if manifest else None,
                                    "logging.out_dir": str(run)})
    nproc = args.nproc or "${NPROC:-8}"
    workdir = code if code.exists() else Path("<ohara checkout>")
    command = (f"cd {shlex.quote(str(workdir))} && PYTHONPATH=$PWD torchrun --nnodes ${{NNODES:-1}} "
               f"--nproc_per_node {nproc} --rdzv-backend c10d --rdzv-endpoint ${{MASTER:-localhost}}:29500 "
               f"examples/pretrain_hybrid.py {shlex.join(trainer)}")
    (run / "resume_command.sh").write_text("#!/bin/bash\n# resume from HF " + f"{args.repo} {name}\n"
                                           "# keep batch.batch_tokens; set batch.micro_batch so ranks x micro_batch "
                                           "is unchanged (data position)\n" + command + "\n")
    print(f"checkpoint: {target}\nresume (also in {run / 'resume_command.sh'}):\n{command}")
    if (code / "scripts" / "launch" / "stage1.sh").is_file():
        print(f"\nor with the stage-1 launcher (Slurm + supervisor):\n  RUN={run} SRC={code} "
              f"MANIFEST={manifest or '<manifest>'} OHARA_AR=<shared root with venv-pretrain, secrets> "
              f"bash {code}/scripts/launch/stage1.sh")
    return 0


if __name__ == "__main__":
    sys.exit(main())
