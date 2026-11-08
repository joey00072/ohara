"""Guard against the preset trap (INCIDENTS P26): build the SFT model config exactly as the trainer does
(examples/pretrain_hybrid.py: preset + --set flags, NOT from the checkpoint) and diff it against the base run's
ckpt/config.json. Only ``document_mask`` may differ (SFT attention masking, no parameters). CPU only.

    python scripts/sft/runs/sft32k/check_config.py --base RUN/ckpt/config.json --world 64 -- <launch args after the .py>
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

ALLOWED = {"document_mask"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--world", type=int, default=64)
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    rest = args.rest[1:] if args.rest[:1] == ["--"] else args.rest
    import pretrain_hybrid as P

    from ohara.pretrain.export import config_dict
    from ohara.pretrain.train import plan

    parsed = P.parse_args(rest)
    cfg = P.load_config(parsed.config, parsed.set, parsed.preset)
    model_cfg = P.model_config(cfg)
    mine = config_dict(model_cfg)
    base = {k: v for k, v in json.loads(Path(args.base).read_text()).items() if k != "parallel"}
    diffs = {k: (base.get(k), mine.get(k)) for k in sorted(set(base) | set(mine))
             if k not in ("parallel",) and base.get(k) != mine.get(k)}
    bad = {k: v for k, v in diffs.items() if k not in ALLOWED}
    print("model config diffs vs base (base, sft):", json.dumps(diffs))
    info = plan(model_cfg, cfg, args.world)
    print("plan:", json.dumps({k: v for k, v in info.items() if k != "milestones"}, default=str))
    print("milestones:", json.dumps(info.get("milestones"), default=str)[:600])
    d = cfg.to_dict()
    for k in ("schedule", "sft", "checkpoint", "batch", "runtime", "context", "data", "optim"):
        print(k, json.dumps(d.get(k), default=str))
    if bad:
        print("ARCHITECTURE MISMATCH:", json.dumps(bad))
        return 1
    print("OK: architecture matches the base (only", sorted(set(diffs) & ALLOWED), "differ)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
