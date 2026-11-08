"""Add the recommended decode to the SFT model's HF repo (coordinator, Nov 8; INCIDENTS S23): a
``generation_config.json`` and a "Recommended decoding" section in the model card. Runs on a compute node (sbatch),
reads the token from $HF_TOKEN (never printed). Only joey00072 repos.

    python scripts/sft/hf_generation_config.py --repo joey00072/ohara-d28-a1b-sft [--revision main] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

GENERATION = {
    "_comment": "Recommended decoding (IFEval sweep, INCIDENTS S23). Thinking (reasoning low/medium/high): "
                "temperature 0.6, top_p 0.95. Non-thinking (reasoning: off): temperature 0.7, top_p 0.8. "
                "presence_penalty 1.0 in both (OpenAI semantics, generated tokens only). Greedy decoding loops.",
    "do_sample": True,
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 0,
    "presence_penalty": 1.0,
    "eos_token_id": [151645, 151643],
    "pad_token_id": 151643,
    "bos_token_id": None,
}

SECTION = """
## Recommended decoding

Greedy decoding falls into repetition loops on this SFT-only model. Sample, and use a presence penalty:

| Mode | System line | temperature | top_p | presence_penalty |
|---|---|---|---|---|
| Thinking | `reasoning: low` / `medium` / `high` (default medium) | 0.6 | 0.95 | 1.0 |
| Non-thinking | `reasoning: off` | 0.7 | 0.8 | 1.0 |

Stop on `<|im_end|>` (151645) or `<|endoftext|>` (151643). `presence_penalty` uses OpenAI semantics (logit minus 1.0 for
every token already generated, prompt excluded). In `ohara.serve`, pass `presence_penalty=1.0` per request or set
`OHARA_SERVE_PRESENCE_PENALTY=1.0`.

IFEval (prompt-level strict, 3 seeds) on step 6484:

| Decode | off | medium | truncated (off / medium) |
|---|---|---|---|
| greedy | 69.9 | 55.6 | 15.7% / 20.1% |
| recommended | 71.1 | 61.4 | 1.7% / 3.0% |
"""

MARKER = "## Recommended decoding"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", default="main")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if not args.repo.startswith("joey00072/"):
        sys.exit("HF pushes go only to joey00072/* repos")
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    try:
        readme = Path(hf_hub_download(args.repo, "README.md", revision=args.revision, token=api.token)).read_text()
    except Exception as error:  # noqa: BLE001
        print(f"no README.md on {args.repo}@{args.revision} ({type(error).__name__}); writing a new one")
        readme = f"# {args.repo.split('/')[1]}\n"
    if MARKER in readme:
        readme = readme[:readme.index(MARKER)].rstrip() + "\n"
    readme = readme.rstrip() + "\n" + SECTION
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "generation_config.json").write_text(json.dumps(GENERATION, indent=2) + "\n")
        (Path(tmp) / "README.md").write_text(readme)
        if args.dry_run:
            print(readme[-1500:])
            print((Path(tmp) / "generation_config.json").read_text())
            return 0
        commit = api.upload_folder(repo_id=args.repo, folder_path=tmp, revision=args.revision,
                                   commit_message="Recommended decoding: generation_config.json + model card section")
        print(f"pushed to {args.repo}@{args.revision}: {commit.oid if hasattr(commit, 'oid') else commit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
