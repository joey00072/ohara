"""Export one training checkpoint (DCP directory or torch file) to an HF-style folder.

    uv run python scripts/eval/export_checkpoint.py --checkpoint ckpt/step_0010000 \\
        --config ckpt/config.json --out export/step_0010000 --tokenizer Qwen/Qwen3-0.6B --verify

``--push-repo`` uploads the folder (private) with ``ohara.pretrain.export.push_checkpoint``.
"""

from __future__ import annotations

import argparse
import time

import torch

from ohara.pretrain.export import (
    PushConfig,
    export_hf,
    load_hf,
    model_state_from_checkpoint,
    push_checkpoint,
    read_config,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True, help="Config JSON or a training metrics.jsonl")
    parser.add_argument("--out", required=True)
    parser.add_argument("--key", default="model", help="dotted location of the model state")
    parser.add_argument("--tokenizer")
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--max-shard-size", default="5GB")
    parser.add_argument("--step", type=int)
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--kind", default="periodic")
    parser.add_argument("--verify", action="store_true", help="reload and compare logits on CPU")
    parser.add_argument("--push-repo")
    parser.add_argument("--push-artifacts", choices=["weights", "full"], default="weights")
    args = parser.parse_args()

    started = time.time()
    cfg = read_config(args.config)
    state = model_state_from_checkpoint(args.checkpoint, cfg, key=args.key)
    info = {"step": args.step, "tokens": args.tokens, "kind": args.kind, "source": args.checkpoint}
    out = export_hf(state, cfg, args.out, tokenizer=args.tokenizer, dtype=getattr(torch, args.dtype),
                    max_shard_size=args.max_shard_size, info=info)
    print(f"exported {args.checkpoint} -> {out} in {time.time() - started:.0f}s", flush=True)
    if args.verify:
        from ohara.models.hybrid import HybridCED

        reference = HybridCED(cfg)
        reference.load_state_dict(state)
        reference = reference.to(getattr(torch, args.dtype)).eval()
        tokens = torch.randint(0, cfg.vocab_size, (1, 64))
        with torch.no_grad():
            diff = (reference(tokens).logits.float() - load_hf(out)(tokens).logits.float()).abs().max()
        print(f"verify: max |logit difference| = {diff.item():.3g}")
        if diff > 0:
            raise SystemExit("exported weights do not reproduce the checkpoint's logits")
    if args.push_repo:
        push = PushConfig(repo_id=args.push_repo, artifacts=args.push_artifacts)
        state_dir = args.checkpoint if args.push_artifacts == "full" else None
        print("pushed to", args.push_repo, "branch", push_checkpoint(out, push, step=args.step or 0,
                                                                      state_dir=state_dir))


if __name__ == "__main__":
    main()
