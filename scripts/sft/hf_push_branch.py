"""Push one checkpoint's weights to a NAMED BRANCH of a joey00072 model repo, never touching ``main`` unless --promote
(SFT-2, coordinator Nov 8). The run's supervisor pusher always commits to ``main`` and rotates ``step-*`` branches, so a
second run into the same repo uses this instead. Runs on a compute node (sbatch, ~96 GB; HF_TOKEN env, never printed).

    python scripts/sft/hf_push_branch.py --ckpt RUN/ckpt/step_N --repo joey00072/ohara-d28-a1b-sft --branch sft2-step-N
    python scripts/sft/hf_push_branch.py ... --promote      # also make it main (only after it beats the current main)

The export is ``hf_pusher.stream_export`` (bf16 safetensors + config.json + tokenizer) plus the recommended-decoding
``generation_config.json`` and model-card section (scripts/sft/hf_generation_config.py).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "launch"))
sys.path.insert(0, str(ROOT / "scripts" / "sft"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", help="default: <ckpt>/../config.json")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--branch", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--promote", action="store_true", help="also upload to main")
    args = ap.parse_args(argv)
    if not args.repo.startswith("joey00072/"):
        sys.exit("HF pushes go only to joey00072/* repos")
    if args.branch == "main":
        sys.exit("--branch must not be main (use --promote)")
    import json

    from huggingface_hub import HfApi

    import hf_generation_config as G
    from hf_pusher import stream_export

    ckpt = Path(args.ckpt)
    config = Path(args.config) if args.config else ckpt.parent / "config.json"
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    work = Path(tempfile.mkdtemp(prefix="hfbranch-", dir=os.environ.get("TMPDIR", "/tmp")))
    try:
        out = work / "export"
        stream_export(ckpt, config, out, tokenizer=args.tokenizer or None)
        (out / "generation_config.json").write_text(json.dumps(G.GENERATION, indent=2) + "\n")
        title = args.title or f"{args.repo.split('/')[1]} @ {args.branch}"
        (out / "README.md").write_text(f"# {title}\n\nCheckpoint `{ckpt}` (branch `{args.branch}`).\n" + G.SECTION)
        size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
        print(f"exported {ckpt} -> {out} ({size / 1e9:.1f} GB)", flush=True)
        api.create_branch(args.repo, branch=args.branch, revision="main", exist_ok=True)
        commit = api.upload_folder(repo_id=args.repo, folder_path=str(out), revision=args.branch, delete_patterns="*",
                                   commit_message=f"{args.branch}: {ckpt.name}")
        print(f"pushed {args.repo}@{args.branch}: {getattr(commit, 'oid', commit)}", flush=True)
        if args.promote:
            commit = api.upload_folder(repo_id=args.repo, folder_path=str(out), revision="main", delete_patterns="*",
                                       commit_message=f"promote {args.branch} to main")
            print(f"promoted to {args.repo}@main: {getattr(commit, 'oid', commit)}", flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
