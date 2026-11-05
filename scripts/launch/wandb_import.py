"""Create/continue a stage-1 W&B run and import steps from metrics.jsonl, in the trainer's W&B view.

Records sharing a step (training metrics and validation are logged separately; a step replayed by
a later job) are MERGED in time order: later values win per key, no key is dropped. Keys go through
``ohara.pretrain.monitor.wandb_view`` (sections, tokens in billions, MFU in percent), the same names
live logging uses. Run only while the trainer is stopped (one writer per run).
"""
import argparse
import json

import wandb

from ohara.pretrain.monitor import define_wandb_metrics, wandb_view

p = argparse.ArgumentParser()
p.add_argument("--run-dir", required=True)
p.add_argument("--run-id", required=True)
p.add_argument("--from-step", type=int, default=0)
p.add_argument("--to-step", type=int, required=True)
p.add_argument("--only-prefix", default="", help="import only W&B keys with this prefix (e.g. val/)")
p.add_argument("--notes", default="")
a = p.parse_args()

rows = []
for line in open(f"{a.run_dir}/metrics.jsonl"):
    try:
        rows.append(json.loads(line))
    except json.JSONDecodeError:
        pass
merged = {}
for r in sorted(rows, key=lambda r: r.get("time", 0)):
    step = r.get("step", -1)
    if a.from_step <= step <= a.to_step:
        merged.setdefault(step, {}).update({k: v for k, v in r.items()
                                            if k not in ("step", "time") and isinstance(v, (int, float))})
views = {}
for step, record in merged.items():
    view = {k: v for k, v in wandb_view(record).items() if k.startswith(a.only_prefix)}
    if view:
        views[step] = view
run = wandb.init(entity="joey00072", project="ohara-pretrain", id=a.run_id, name=a.run_id, group="stage1-d28",
                 dir=a.run_dir, resume="allow", notes=a.notes or None)
define_wandb_metrics(run, "train/step")
for step in sorted(views):
    run.log({**views[step], "train/step": step})
run.finish()
print(f"imported {len(views)} steps ({a.only_prefix or 'all keys'}), {min(views)}..{max(views)}")
