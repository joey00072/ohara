"""Per-node GPU-health sidecar: polls nvidia-smi, NVLink counters and DCGM health.

One process per node, next to training (it uses no GPU memory):

    srun --overlap --ntasks-per-node=1 uv run python scripts/monitor/gpu_health.py \\
        --out $RUN_DIR/gpu_health --interval 30 &

Each poll appends ``{"host", "time", "gpus": [...], "nvlink_errors": {...}, "dcgm_incidents":
[...], "events": [...]}`` to ``<out>/<host>.jsonl``; the last line doubles as the heartbeat.
Training rank 0 reads the directory with ``ohara.pretrain.monitor.read_gpu_health`` (metrics,
new events, stale heartbeats). ``--once`` prints one sample and exits.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from ohara.pretrain.monitor import (
    GPU_FIELDS,
    GpuLimits,
    gpu_events,
    parse_dcgm_health,
    parse_gpu_csv,
    parse_nvlink_errors,
)


def run(command, timeout=60):
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}  # See every GPU.
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout, env=env).stdout
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"error: {error}"


def sample():
    gpus = parse_gpu_csv(run(["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}",
                              "--format=csv,noheader,nounits"]))
    record = {"host": socket.gethostname(), "time": time.time(), "gpus": gpus,
              "nvlink_errors": parse_nvlink_errors(run(["nvidia-smi", "nvlink", "-e"])),
              "dcgm_incidents": []}
    if shutil.which("dcgmi"):
        record["dcgm_incidents"] = parse_dcgm_health(run(["dcgmi", "health", "-g", "0", "-c", "-j"]))
    if not gpus:
        record["dcgm_incidents"].append("nvidia-smi returned no GPUs")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="gpu_health")
    parser.add_argument("--interval", type=float, default=30.0)
    parser.add_argument("--max-temp", type=float, default=GpuLimits.max_temp)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    limits = GpuLimits(max_temp=args.max_temp)
    previous = None
    path = Path(args.out) / f"{socket.gethostname()}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        record = sample()
        events = gpu_events(record, limits, previous)
        record["events"] = [e.as_dict() for e in events]
        for event in events:
            print(f"[gpu-health] {event.message}", file=sys.stderr, flush=True)
        if args.once:
            print(json.dumps(record, indent=1))
            return
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")
        previous = record
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
