"""Push a model card (README.md) and the recommended generation_config.json to a joey00072 model repo in one commit,
without touching the weights (coordinator, Nov 8: release card for ohara-d28-a1b-sft@main). Compute node / sbatch;
HF_TOKEN from the environment (never printed).

    python scripts/sft/hf_push_card.py --repo joey00072/ohara-d28-a1b-sft --readme scripts/sft/model_card/README.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--readme", required=True)
    ap.add_argument("--revision", default="main")
    ap.add_argument("--message", default="Model card: release README + recommended generation_config")
    args = ap.parse_args(argv)
    if not args.repo.startswith("joey00072/"):
        sys.exit("HF pushes go only to joey00072/* repos")
    from huggingface_hub import CommitOperationAdd, HfApi

    import hf_generation_config as G

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    ops = [CommitOperationAdd("README.md", Path(args.readme).read_bytes()),
           CommitOperationAdd("generation_config.json", (json.dumps(G.GENERATION, indent=2) + "\n").encode())]
    info = api.create_commit(args.repo, ops, revision=args.revision, commit_message=args.message)
    print(f"pushed {args.repo}@{args.revision}: {info.commit_url}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
