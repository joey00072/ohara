"""Uniform average of the last N checkpoints' weights into a new weights-only DCP checkpoint.

    python scripts/sft/average_checkpoints.py --ckpt-dir runs/sft_s2/ckpt --last 3 --out runs/sft_s2/avg/last3
    python scripts/sft/average_checkpoints.py --paths ckpt/step_00000572 ckpt/step_00000858 ... --out OUT

Inputs are trainer checkpoints (``ohara.pretrain.checkpoint``): weights-only (``kind=weights``,
model in bf16/fp32) or full ones (only the ``model.*`` tensors are read, never the optimizer).
``--last N`` takes the newest N completed permanent checkpoints of ``--ckpt-dir`` (weights and
full), by step. Floating tensors are averaged in FP32 and written in ``--dtype`` (default fp32;
the exporter casts to bf16); integer buffers (n-gram hash tables, counters) come from the newest
checkpoint (a difference is only logged: MoE load counters change, hash tables do not).

CPU only and bounded memory: tensors are processed in groups of at most ``--group-gb`` (FP32)
and every group is written as its own DCP file; the per-group metadata is then merged into one
``.metadata``, so the output reads like any trainer checkpoint (``dcp.load``, ``model_state_from_checkpoint``,
the HF pusher's ``stream_export``). ``trainer.json`` (``kind=weights``, ``averaged_from``) is written
last; ``config.json`` of the run is copied next to the shards for the exporter.

Run it as a CPU Slurm job (or on a training node), never on the login pod (4 GiB limit).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ohara.pretrain import checkpoint as ckpt  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def select(ckpt_dir: Path | None, last: int, paths: list[Path] | None) -> list[Path]:
    if paths:
        chosen = [Path(p) for p in paths]
    else:
        chosen = ckpt.completed(ckpt_dir)[-last:]
        if len(chosen) < last:
            raise SystemExit(f"{ckpt_dir} has {len(chosen)} completed checkpoints, need {last}")
    for path in chosen:
        if not (path / ckpt.COMPLETE).exists():
            raise SystemExit(f"{path} is incomplete (no {ckpt.COMPLETE})")
    return sorted(chosen, key=lambda p: json.loads((p / ckpt.COMPLETE).read_text())["step"])


def _tensors(path: Path) -> dict:
    from torch.distributed.checkpoint import FileSystemReader

    stored = FileSystemReader(str(path)).read_metadata().state_dict_metadata
    return {k: m for k, m in stored.items() if k.startswith("model.") and hasattr(m, "size")}


def groups(metas: dict, limit_bytes: float) -> list[list[str]]:
    out, current, size = [], [], 0
    for key, meta in metas.items():
        nbytes = 4 * max(1, torch.Size(meta.size).numel())
        if current and size + nbytes > limit_bytes:
            out.append(current)
            current, size = [], 0
        current.append(key)
        size += nbytes
    return out + ([current] if current else [])


def _read(path: Path, keys: list[str], metas: dict) -> dict:
    import torch.distributed.checkpoint as dcp

    state = {k: torch.empty(tuple(metas[k].size), dtype=metas[k].properties.dtype) for k in keys}
    dcp.load(state, checkpoint_id=str(path), no_dist=True)
    return state


def merge_metadata(parts: list[Path], out: Path) -> None:
    """Move each group's shard files into ``out`` (renamed ``__g<i>_<name>``) and write one merged
    ``.metadata`` whose storage entries point at the renamed files."""
    from torch.distributed.checkpoint import FileSystemReader

    merged = None
    for i, part in enumerate(parts):
        meta = FileSystemReader(str(part)).read_metadata()
        renames = {}
        for f in part.glob("*.distcp"):
            renames[f.name] = f"__g{i:04d}{f.name}"
            os.replace(f, out / renames[f.name])
        storage = {index: dataclasses.replace(info, relative_path=renames[info.relative_path])
                   for index, info in meta.storage_data.items()}
        if merged is None:
            merged = dataclasses.replace(meta, storage_data=dict(storage))
            merged.state_dict_metadata = dict(meta.state_dict_metadata)
        else:
            merged.state_dict_metadata.update(meta.state_dict_metadata)
            merged.storage_data.update(storage)
        shutil.rmtree(part)
    merged.storage_meta = None
    temporary = out / ".metadata.tmp"
    with open(temporary, "wb") as f:
        pickle.dump(merged, f)
    os.replace(temporary, out / ".metadata")


def average(paths: list[Path], out: Path, dtype=torch.float32, group_gb: float = 4.0, log=print) -> dict:
    import torch.distributed.checkpoint as dcp

    out = Path(out)
    if (out / ckpt.COMPLETE).exists():
        raise SystemExit(f"{out} already holds a completed checkpoint")
    metas = [_tensors(p) for p in paths]
    keys = metas[-1]
    for path, meta in zip(paths, metas):
        if set(meta) != set(keys) or any(tuple(meta[k].size) != tuple(keys[k].size) for k in keys):
            raise SystemExit(f"{path}: model tensors differ from {paths[-1]}")
    out.mkdir(parents=True, exist_ok=True)
    work = out / ".groups"
    shutil.rmtree(work, ignore_errors=True)
    parts, start, mismatched = [], time.time(), []
    for i, names in enumerate(groups(keys, group_gb * 1e9)):
        total, first = {}, {}
        for j, path in enumerate(paths):
            for key, tensor in _read(path, names, metas[j]).items():
                if tensor.is_floating_point():
                    total[key] = tensor.float() if key not in total else total[key].add_(tensor.float())
                elif j == 0:
                    first[key] = tensor
                else:
                    if not torch.equal(tensor, first[key]) and key not in mismatched:
                        mismatched.append(key)
                    total[key] = tensor  # the newest checkpoint's
            if len(paths) == 1:
                total.update(first)
        result = {k: (v / len(paths)).to(dtype) if v.is_floating_point() else v for k, v in total.items()}
        part = work / f"g{i:04d}"
        dcp.save(result, checkpoint_id=str(part), no_dist=True)
        parts.append(part)
        log(f"group {i}: {len(names)} tensors, {time.time() - start:.0f}s")
        del total, result
    if mismatched:  # e.g. MoE load counters: informational only
        log(f"integer buffers taken from the newest checkpoint (differ between inputs): {mismatched[:8]}")
    merge_metadata(parts, out)
    work.rmdir()
    config = paths[-1].parent / "config.json"
    if config.exists():
        shutil.copy(config, out / "config.json")
    newest = json.loads((paths[-1] / ckpt.COMPLETE).read_text())
    meta = {"step": newest["step"], "tokens": newest.get("tokens"), "kind": "weights", "milestone": None,
            "averaged_from": [{"path": str(p.resolve()), "step": json.loads((p / ckpt.COMPLETE).read_text())["step"]}
                              for p in paths],
            "dtype": str(dtype).replace("torch.", ""), "saved_at": time.time()}
    ckpt._atomic_write(out / ckpt.COMPLETE, meta)
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt-dir", type=Path, help="a run's ckpt/ (with --last)")
    parser.add_argument("--last", type=int, default=3)
    parser.add_argument("--paths", type=Path, nargs="+", help="explicit checkpoint step dirs instead")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="fp32")
    parser.add_argument("--group-gb", type=float, default=4.0, help="FP32 bytes per processed group")
    args = parser.parse_args(argv)
    if not args.paths and args.ckpt_dir is None:
        parser.error("--ckpt-dir or --paths")
    paths = select(args.ckpt_dir, args.last, args.paths)
    print("averaging", *[str(p) for p in paths], sep="\n  ", flush=True)
    meta = average(paths, args.out, DTYPES[args.dtype], args.group_gb, log=lambda m: print(m, flush=True))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
