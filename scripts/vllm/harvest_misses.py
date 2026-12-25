"""Converge a precompiled bundle: collect what engines compiled locally (non-strict misses) into the next version.

Slurm gives every job a private /tmp, so the node-local staged copy disappears when the job ends. Collect at engine
exit, inside the job (e.g. from the serve script's EXIT trap), then merge offline:

    # inside the job, after the engine stopped:
    python harvest_misses.py collect --staged /tmp/opd-precompiled/<id>/<role>/gpu<g> \
        --bundle $O/opd/precompiled/<id> --inbox $O/opd/precompiled/harvest/<id>
    # later, on a worker (writes a NEW bundle root; finalize/verify with OPD's bundle.py, then publish):
    python harvest_misses.py merge --bundle $O/opd/precompiled/<id> --inbox $O/opd/precompiled/harvest/<id> \
        --out $O/opd/precompiled/.build-<id>.h<N>

collect: every regular file under the staged copy whose bundle-relative path is not in the MANIFEST (Triton
specializations, quack objects, flashinfer modules, ...), minus locks / temporaries / runtime sidecars, goes to
<inbox>/<node>-gpu<g>-<job>/<path>. merge: base bundle + all inbox entries (first copy wins; same-path files must be
identical, conflicts are reported and skipped) into --out, without MANIFEST (finalize it with OPD's bundle.py).
"""

import argparse
import filecmp
import json
import os
import shutil
import socket

SKIP_SUFFIXES = (".lock", ".tmp", ".partial")


def skipped(rel):
    name = os.path.basename(rel)
    return (name.endswith(SKIP_SUFFIXES) or name == "lock" or ".tmp." in name or "/__pycache__/" in f"/{rel}"
            or rel.startswith(".") or rel == "MANIFEST")


def walk(root):
    for base, dirs, files in os.walk(root):
        for name in files:
            path = os.path.join(base, name)
            if os.path.isfile(path) and not os.path.islink(path):
                yield os.path.relpath(path, root)


def collect(staged, bundle, inbox):
    known = {e["path"] for e in json.load(open(os.path.join(bundle, "MANIFEST")))["files"]}
    tag = f"{socket.gethostname().split('.')[0]}-gpu{os.path.basename(staged.rstrip('/')).removeprefix('gpu')}-" \
          f"{os.environ.get('SLURM_JOB_ID', 'nojob')}"
    out = os.path.join(inbox, tag)
    count = 0
    for rel in walk(staged):
        if skipped(rel) or rel in known:
            continue
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(staged, rel), dst)
        count += 1
    print(f"harvest collect: {count} new files -> {out}")


def merge(bundle, inbox, out):
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    shutil.copytree(bundle, out, ignore=shutil.ignore_patterns("MANIFEST"))
    for base, dirs, files in os.walk(out):
        os.chmod(base, 0o755)
        for name in files:
            os.chmod(os.path.join(base, name), 0o644)
    added = conflicts = 0
    for tag in sorted(os.listdir(inbox)):
        root = os.path.join(inbox, tag)
        for rel in walk(root):
            if skipped(rel):
                continue
            src, dst = os.path.join(root, rel), os.path.join(out, rel)
            if os.path.exists(dst):
                if not filecmp.cmp(src, dst, shallow=False):
                    conflicts += 1
                    print(f"conflict (kept first): {rel} from {tag}")
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
            added += 1
    print(f"harvest merge: {added} files added from {len(os.listdir(inbox))} engines, {conflicts} conflicts -> {out}"
          " (now finalize with OPD bundle.py, verify, chmod -R a-w, publish under a new id)")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--staged", required=True)
    c.add_argument("--bundle", required=True)
    c.add_argument("--inbox", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--bundle", required=True)
    m.add_argument("--inbox", required=True)
    m.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.cmd == "collect":
        collect(args.staged, args.bundle, args.inbox)
    else:
        merge(args.bundle, args.inbox, args.out)


if __name__ == "__main__":
    main()
