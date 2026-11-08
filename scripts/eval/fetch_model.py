"""Download model weights from the HF Hub into a plain local folder for offline eval jobs.

    HF_TOKEN=... python scripts/eval/fetch_model.py joey00072/ohara-d28-a1b-stage1@pre_decay \\
        Qwen/Qwen3-4B-Base [--root $OHARA_AR/evals/_models] [--workers 4]

``<repo>[@<revision>]`` goes to ``<root>/<owner>__<name>@<revision>/`` (revision default ``main``),
written atomically enough for resumption: a ``COMPLETE`` marker is written last and holds the
resolved commit sha. Every request uses at most ``--workers`` parallel downloads (the account
shares one Hub rate limit). ``base_suite.py --ckpt hf:<repo>[@<revision>]`` reads these folders.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

OHARA_AR = Path(os.environ.get("OHARA_AR", "/data/users/shubham/ohara-ar"))
DEFAULT_ROOT = OHARA_AR / "evals" / "_models"
# Weights, configs and tokenizer files; no optimizer state, no other formats.
PATTERNS = ["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "tokenizer*", "README.md"]


def parse_spec(spec):
    """``hf:owner/name@rev`` or ``owner/name@rev`` -> (repo, revision)."""
    spec = spec.removeprefix("hf:")
    repo, _, revision = spec.partition("@")
    if repo.count("/") != 1:
        raise ValueError(f"not an HF repo id: {spec!r}")
    return repo, revision or "main"


def local_dir(spec, root=DEFAULT_ROOT):
    repo, revision = parse_spec(spec)
    return Path(root) / f"{repo.replace('/', '__')}@{revision}"


def fetch(spec, root=DEFAULT_ROOT, workers=4, token=None, log=print):
    """Download one model (skipped if complete); returns its folder."""
    from huggingface_hub import HfApi, snapshot_download

    repo, revision = parse_spec(spec)
    out = local_dir(spec, root)
    marker = out / "COMPLETE"
    if marker.exists():
        log(f"[fetch_model] {repo}@{revision}: complete ({out})")
        return out
    sha = HfApi(token=token).model_info(repo, revision=revision).sha
    started = time.time()
    snapshot_download(repo, revision=sha, local_dir=out, allow_patterns=PATTERNS, token=token,
                      max_workers=workers)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file() and ".cache" not in p.parts)
    marker.write_text(json.dumps({"repo": repo, "revision": revision, "sha": sha, "bytes": size,
                                  "time": time.time()}) + "\n")
    log(f"[fetch_model] {repo}@{revision} ({sha[:8]}): {size / 1e9:.1f} GB in {time.time() - started:.0f}s -> {out}")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("specs", nargs="+", help="<repo>[@<revision>]")
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--workers", type=int, default=4, help="parallel file downloads (<= 8: shared rate limit)")
    args = parser.parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "0"
    failed = []
    for spec in args.specs:
        try:
            fetch(spec, args.root, min(args.workers, 8), token=os.environ.get("HF_TOKEN"))
        except Exception as error:  # noqa: BLE001 - try the others, fail at the end
            failed.append(spec)
            print(f"[fetch_model] {spec} FAILED: {type(error).__name__}: {error}", flush=True)
    if failed:
        raise SystemExit(f"failed: {failed}")


if __name__ == "__main__":
    main()
