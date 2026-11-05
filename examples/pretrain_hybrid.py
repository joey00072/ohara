"""Pretrain the hybrid MoE (final_v2 by default) on any mesh; see docs/pretrain/distributed.md.

    torchrun --nproc_per_node 4 examples/pretrain_hybrid.py --config configs/run.yaml \\
        --set parallel.ep=4 --set batch.batch_tokens=1048576 --set checkpoint.dir=ckpt/run1
    uv run python examples/pretrain_hybrid.py --set model.depth=8 --set batch.seq_len=512 ...  # 1 GPU/CPU
    uv run python examples/pretrain_hybrid.py --describe --describe-world 40   # plan only

``--config`` is a YAML of ``ohara.pretrain.config.PretrainConfig`` sections; ``--set
section.key=value`` overrides it (``model.overrides.<Config field>=...`` for the model). The
model is ``hybrid_config(model.depth, VARIANTS[model.variant] | model.overrides)``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arch_search import VARIANTS, hybrid_config  # noqa: E402

from ohara.pretrain.config import PRESETS, load_config  # noqa: E402
from ohara.pretrain.train import plan, run  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="YAML with PretrainConfig sections")
    parser.add_argument("--preset", choices=sorted(PRESETS), help="named layout applied before --config/--set")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override, e.g. parallel.ep=8 or model.overrides.window=256")
    parser.add_argument("--describe", action="store_true", help="print the plan and exit")
    parser.add_argument("--describe-world", type=int, default=40)
    return parser.parse_args(argv)


def model_config(cfg):
    m = cfg.model
    return hybrid_config(m.depth, {**VARIANTS[m.variant], **m.overrides}, vocab_size=m.vocab_size)


def main(argv=None):
    args = parse_args(argv)
    cfg = load_config(args.config, args.set, args.preset)
    model_cfg = model_config(cfg)
    if args.describe:
        info = plan(model_cfg, cfg, int(os.environ.get("WORLD_SIZE", args.describe_world)))
        print(json.dumps({"layout": model_cfg.layout, **info, "train": cfg.to_dict()}, indent=2, default=str))
        return
    run(model_cfg, cfg)


if __name__ == "__main__":
    main()
