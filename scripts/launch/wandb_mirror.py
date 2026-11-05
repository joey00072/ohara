"""Stream a cluster run's metrics to W&B from a machine that has a key (the cluster has none).

    KUBECONFIG=~/.kube/voltagepark-ord1-gb300.yaml uv run python scripts/launch/wandb_mirror.py \\
        --run-dir /data/users/shubham/ohara-ar/runs/stage1 --name stage1

Every ``--poll`` s it reads the new bytes of ``metrics.jsonl``, ``events.jsonl`` (health alerts ->
W&B alerts, i.e. email/Slack per your W&B settings) and ``eval/results.jsonl`` through
``kubectl exec`` and logs them to the runs ``<name>-live`` (train, x-axis ``train/step``, so the
steps a rollback repeats show up instead of being dropped) and ``<name>-eval-live`` (x-axis
``data/tokens``), in group ``<name>``. Offsets live in ``--state`` so a restart resumes.
metrics.jsonl on the cluster stays the source of truth; the cluster's own offline W&B runs
(``<run>/wandb``) can be synced after the run with ``wandb sync``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

KUBECTL = ["kubectl", "exec", "-n", "slurm", "login-0", "-c", "sshd", "--", "su", "-", "shubham", "-c"]


def read_from(path, offset):
    """(complete lines after ``offset``, new offset) of a remote file; ([], offset) on any error."""
    try:
        out = subprocess.run([*KUBECTL, f"tail -c +{offset + 1} {path} 2>/dev/null"], capture_output=True,
                             timeout=120).stdout
    except subprocess.TimeoutExpired:
        return [], offset
    end = out.rfind(b"\n") + 1  # a partially written last line waits for the next poll
    lines = [json.loads(line) for line in out[:end].decode(errors="replace").splitlines() if line.strip()]
    return lines, offset + end


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--name", default="stage1")
    parser.add_argument("--project", default="ohara-pretrain")
    parser.add_argument("--poll", type=float, default=60.0)
    parser.add_argument("--state", type=Path, help="offsets file (default ~/.cache/ohara_mirror_<name>.json)")
    args = parser.parse_args(argv)
    import wandb

    state_path = args.state or Path.home() / ".cache" / f"ohara_mirror_{args.name}.json"
    offsets = json.loads(state_path.read_text()) if state_path.exists() else {}
    train = wandb.init(project=args.project, id=f"{args.name}-live", name=f"{args.name}-live", group=args.name,
                       job_type="train", resume="allow")
    train.define_metric("train/step")
    train.define_metric("*", step_metric="train/step")
    evals = wandb.init(project=args.project, id=f"{args.name}-eval-live", name=f"{args.name}-eval-live",
                       group=args.name, job_type="eval", resume="allow", reinit="create_new")
    evals.define_metric("data/tokens")
    evals.define_metric("*", step_metric="data/tokens")
    run = args.run_dir.rstrip("/")
    while True:
        for name, path in (("metrics", f"{run}/metrics.jsonl"), ("events", f"{run}/events.jsonl"),
                           ("eval", f"{run}/eval/results.jsonl")):
            records, offsets[name] = read_from(path, offsets.get(name, 0))
            for r in records:
                if name == "metrics":
                    train.log({k: v for k, v in r.items() if isinstance(v, (int, float))} | {"train/step": r["step"]})
                elif name == "events" and r.get("action") != "skip_step":
                    level = wandb.AlertLevel.ERROR if r.get("action") in ("rollback", "stop") else wandb.AlertLevel.WARN
                    train.alert(title=f"{args.name} {r.get('check')}: {r.get('action')}",
                                text=f"step {r.get('step')}: {r.get('message')}", level=level, wait_duration=300)
                elif name == "eval":
                    suite = r["suite"]
                    evals.log({f"{suite}/{k}": v for k, v in r["metrics"].items() if isinstance(v, (int, float))}
                              | {"data/tokens": float(r.get("tokens") or 0), "train/step": r["step"]})
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(offsets))
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
