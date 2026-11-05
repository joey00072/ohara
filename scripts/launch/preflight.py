"""Checks before a long launch; exits non-zero on any failure (``--warn-only`` downgrades the
feature checks). Run from the frozen code snapshot with the pretraining venv:

    python scripts/launch/preflight.py --run-dir $RUN --gpus-per-node 4 --nodes 9 --min-nodes 8 \\
        --max-micro-batch 12 -- --preset fsdp_full_fast --set batch.batch_tokens=... --set ...

Checks: the config parses and plans at every node count the supervisor may use (same global
batch, so the schedule is unchanged); the manifest's decay phase starts with the LR decay; the
model has a z-loss field and the loss reads the head precision when the run asks for them; the
trainer switches an FP8 head to BF16 at the decay, or the run stops there
(``batch.max_steps``); /data has room for the checkpoint tiers.
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "examples"))
sys.path.insert(0, str(REPO))

MIXING_BLOCK_TOKENS = 4096 * 4096  # the loader rounds a phase start down to a whole block
BF16_WEIGHTS_GB = 47.7  # d28, 23.85B parameters
FULL_STATE_GB = 202  # measured (W15 ckpt-g3, d28 full state)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--gpus-per-node", type=int, default=4)
    parser.add_argument("--nodes", type=int, default=9)
    parser.add_argument("--min-nodes", type=int, default=8)
    parser.add_argument("--max-micro-batch", type=int, default=12)
    parser.add_argument("--plan-only", action="store_true", help="write <run>/plan.json; skip the checks' exit code")
    parser.add_argument("--warn-only", action="store_true", help="feature checks only warn")
    parser.add_argument("train", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    train = args.train[1:] if args.train[:1] == ["--"] else args.train
    train = train[1:] if train[:1] and train[0].endswith(".py") else train  # the training script itself

    import pretrain_hybrid
    from ohara.pretrain.config import load_config
    from ohara.pretrain.train import decay_start, plan

    sys.path.insert(0, str(REPO / "scripts" / "cluster"))
    import supervise

    errors, warnings = [], []
    a = pretrain_hybrid.parse_args(train)
    cfg = load_config(a.config, a.set, a.preset)
    try:
        model_cfg = pretrain_hybrid.model_config(cfg)
    except TypeError as error:  # e.g. model.overrides.z_loss before the model has the field
        print(f"ERROR: model config: {error} (Z_LOSS=0 launches without the z-loss)")
        return 1
    b = cfg.batch
    counts = supervise.node_counts(b.batch_tokens, b.seq_len, args.gpus_per_node, args.max_micro_batch,
                                   args.min_nodes, args.nodes)
    if args.nodes not in counts:
        errors.append(f"batch {b.batch_tokens} does not split over {args.nodes} nodes")
    if args.min_nodes < args.nodes and not [n for n in counts if n < args.nodes]:
        warnings.append(f"batch {b.batch_tokens} has no fallback below {args.nodes} nodes: a lost node means waiting")
    report = {"batch_tokens": b.batch_tokens, "node_counts": counts, "plans": {}}
    for n in counts:
        world = n * args.gpus_per_node
        micro, _ = supervise.fit_micro_batch(b.batch_tokens, b.seq_len, world, args.max_micro_batch)
        info = plan(model_cfg, dataclasses.replace(cfg, batch=dataclasses.replace(b, micro_batch=micro)), world)
        report["plans"][world] = {"micro_batch": micro, "accum": info["accum"], "steps": info["total_steps"]}
        total = info["total_steps"]
    decay = decay_start(cfg, total)
    report |= {"total_steps": total, "decay_step": decay, "decay_tokens": decay * b.batch_tokens,
               "milestones": info["milestones"], "flops_per_token": info["flops_per_token"]}
    if "pre_decay" not in info["milestones"].values():
        errors.append("a fractional milestone lands on the decay step and hides 'pre_decay' "
                      "(drop that fraction from checkpoint.milestones)")

    # The data mix must switch with the LR.
    source = cfg.data.source
    if source.endswith((".json", ".yaml")):
        if not Path(source).exists():
            errors.append(f"manifest {source} does not exist")
        else:
            manifest = json.loads(Path(source).read_text())
            phases = manifest.get("phases", [])
            start = phases[1]["start_tokens"] if len(phases) > 1 else None
            report["manifest_decay_tokens"] = start
            if start is None:
                warnings.append("manifest has one phase: the decay runs on the stable mix")
            elif abs(start - report["decay_tokens"]) > MIXING_BLOCK_TOKENS:
                errors.append(f"manifest decay starts at {start:,} tokens, LR decay at {report['decay_tokens']:,} "
                              f"(step {decay}); regenerate with prepare.py manifest --decay-start "
                              f"{report['decay_tokens']}")
    else:
        warnings.append(f"data.source={source!r} is not a mixture manifest")

    # Model / trainer features the launch asks for.
    from ohara.models.hybrid import model as hybrid_model
    from ohara.pretrain import train as trainer

    fields = {f.name for f in dataclasses.fields(type(model_cfg))}
    feature = errors if not args.warn_only else warnings
    if "z_loss" in cfg.model.overrides and "z_loss" not in fields:
        feature.append("model.overrides.z_loss is set but the model Config has no z_loss field")
    loss_source = inspect.getsource(hybrid_model.HybridCED._loss)
    if "z_loss" in cfg.model.overrides and "z_loss" not in loss_source:
        feature.append("HybridCED._loss does not pass z_loss= to linear_cross_entropy")
    if "fp8" in cfg.runtime.precision:
        if "ce_precision" not in loss_source:
            feature.append("runtime.precision has an FP8 head but HybridCED._loss ignores lm_head.ce_precision")
        report["trainer_switches_head"] = "set_head_precision" in inspect.getsource(trainer)
        if not report["trainer_switches_head"] and b.max_steps != decay:
            feature.append(f"the trainer does not switch the FP8 head to BF16 at the decay: stop at the decay "
                           f"(batch.max_steps={decay}) and relaunch with a BF16 head (fp8_head.md)")

    # /data space for the checkpoint tiers (temporary keep+1 in flight, two full permanents, weights).
    c = cfg.checkpoint
    weights = sum(1 for name in info["milestones"].values() if name not in c.full_milestones)
    if c.every:
        weights += total // c.every
    need = (c.keep_temporary + 1) * FULL_STATE_GB + len(c.full_milestones) * FULL_STATE_GB + weights * BF16_WEIGHTS_GB
    root = Path(c.dir or args.run_dir)
    while not root.exists():
        root = root.parent
    free = shutil.disk_usage(root).free / 1e9
    report |= {"disk_need_gb": round(need), "disk_free_gb": round(free), "weights_checkpoints": weights}
    if free < need:
        errors.append(f"{root}: {free:.0f} GB free, the checkpoint tiers need ~{need:.0f} GB by the end")
    elif free < need * 1.2:
        warnings.append(f"{root}: {free:.0f} GB free for ~{need:.0f} GB of checkpoints (<20% headroom)")

    print(json.dumps(report, indent=2, default=str))
    Path(args.run_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.run_dir) / "plan.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    for w in warnings:
        print(f"WARNING: {w}")
    for e in errors:
        print(f"ERROR: {e}")
    return 1 if errors and not args.plan_only else 0


if __name__ == "__main__":
    sys.exit(main())
