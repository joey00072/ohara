"""Scaling ladder on the production trainer: one constant-LR trunk, WSD decay branches off it.

W7's method (``git show research:scripts/ladder/ladder.py``) on ``ohara.pretrain.train.Trainer``
(any mesh, per-block CUDA graphs, step-sharded FSDP): the trunk warms up and then holds the peak
LR. A branch with horizon T starts from the trunk at ``(1 - decay_fraction) * T`` tokens: the full
training state (masters, optimizer, router biases, data position) is snapshotted to host memory,
the branch decays the LR to zero (1-sqrt) over the remaining ``decay_fraction * T`` tokens, is
validated, writes one JSON result (docs/scaling/result_schema.md), and the snapshot is restored.
One job so yields finished WSD models at every horizon; the trunk only runs to the last branch start.

    # plan only (no GPU): steps, FLOPs, branch points
    uv run python scripts/ladder/ladder.py --describe --shape 1024 --branches 0.25e9,0.5e9,1e9,2e9 \\
        --set model.variant=kda_final_relsfg_moe
    # on the cluster (torchrun, nproc = GPUs), e.g. 4 GPUs:
    sbatch -J lad-1024 --gres=gpu:4 --cpus-per-task=128 --mem=0 --time=24:00:00 scripts/ladder/run.sbatch \\
        scripts/ladder/ladder.py --preset fsdp_full_fast --shape 1024 --branches 0.25e9,0.5e9,1e9,2e9,4e9,8e9 \\
        --set model.variant=kda_final_relsfg_moe --set data.source=<train manifest or .bin> \\
        --set eval.source=<validation manifest or .bin> --results-dir results/ladder/kda_1024

``--shape W`` picks the Marin-rule shape (width W, the table below's layer count, heads W / 128);
``--set`` takes any ``PretrainConfig`` key as in examples/pretrain_hybrid.py. With
``checkpoint.dir`` the trunk saves temporary checkpoints (never inside a branch) and a restarted
job resumes the trunk, skipping branches whose result file exists.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch.distributed.tensor import DTensor  # noqa: E402

from arch_search import VARIANTS, hybrid_config  # noqa: E402
from ohara.pretrain.config import PRESETS, load_config  # noqa: E402
from ohara.pretrain.resilience import PROCESS_START, Preempted  # noqa: E402
from ohara.pretrain.train import Timer, Trainer, plan  # noqa: E402
from ohara.scaling import WarmupStableDecayScheduler  # noqa: E402

# Marin rule (hidden -> layers, rounded to even for the encoder/decoder split); heads = width / 128.
SHAPES = {512: 6, 768: 8, 1024: 10, 1280: 14, 1536: 16, 1792: 18, 2048: 20, 2304: 24, 2560: 26}
QWEN3_EOS = 151_643
TIMING_SKIP = 5  # steps excluded from steady-state throughput (compile, CUDA-graph recording)


# -- planning (no GPU) --------------------------------------------------------------------------


def parse_branches(spec, decay_fraction, batch_tokens):
    """Comma list of token horizons -> sorted dicts (start step, decay steps, total steps)."""
    out = []
    for item in filter(None, (s.strip() for s in spec.split(","))):
        total = max(1, round(float(item) / batch_tokens))
        decay = max(1, round(decay_fraction * total))
        out.append({"horizon_tokens": float(item), "total_steps": total, "start_step": total - decay,
                    "decay_steps": decay, "tokens": total * batch_tokens})
    if not out:
        raise ValueError("--branches is empty")
    return sorted(out, key=lambda b: (b["start_step"], b["total_steps"]))


def model_config(cfg):
    m = cfg.model
    eos = QWEN3_EOS if m.vocab_size == 151_936 else 50_256
    return hybrid_config(m.depth, {**VARIANTS[m.variant], **m.overrides}, vocab_size=m.vocab_size, eos_token_id=eos)


def load(args):
    sets = list(args.set)
    if args.shape:
        if args.shape not in SHAPES:
            raise ValueError(f"--shape must be one of {sorted(SHAPES)}")
        sets = [f"model.depth={SHAPES[args.shape]}", f"model.overrides.width={args.shape}", *sets]
    cfg = load_config(args.config, sets, args.preset)
    branches = parse_branches(args.branches, args.decay_fraction, cfg.batch.batch_tokens)
    # The planner's horizon (milestones, progress) is the longest branch; the LR schedule is ours.
    cfg.batch.total_tokens = max(b["tokens"] for b in branches)
    cfg.batch.max_steps = 0
    return cfg, model_config(cfg), branches


def shape_record(model_cfg, cfg, seq_len, world):
    """Architecture, parameter and FLOP fields of a result (docs/scaling/result_schema.md)."""
    from ohara.models.hybrid import HybridCED

    with torch.device("meta"):
        model = HybridCED(model_cfg)
    counts, flops = model.num_scaling_params(), model.flop_counts(seq_len)
    active_nonembed = counts["active_transformer_matrices"]
    return {
        "variant": cfg.model.variant, "layout": model_cfg.layout, "encoder_layers": model_cfg.encoder_layers,
        "width": model_cfg.hidden_size, "layers": model_cfg.num_layers, "heads": model_cfg.num_heads,
        "head_dim": model_cfg.head_dim, "kv_heads": model_cfg.global_kv_heads, "swa_kv_heads": model_cfg.swa_kv_heads,
        "num_experts": model_cfg.num_experts, "top_k": model_cfg.top_k, "expert_dim": model_cfg.expert_dim,
        "shared_expert_dim": (0 if model_cfg.shared_expert_dim < 0 else model_cfg.shared_expert_dim or model_cfg.expert_dim),
        "vocab_size": model_cfg.vocab_size, "seq_len": seq_len,
        "params_active_nonembed": active_nonembed,
        "params_active_total": active_nonembed + counts["token_embeddings"] + counts["lm_head"],
        "params_total": counts["total"], "params_ngram_tables": counts["ngram_tables"],
        "params_embedding": counts["token_embeddings"], "params_lm_head": counts["lm_head"],
        "fwd_flops_per_token_nonembed": flops["forward_nonembed"],
        "fwd_flops_per_token_attention": flops["attention_forward"] + flops["selection_forward"],
        "train_flops_per_token": flops["train"],  # trainer MFU numerator (6N incl. LM head + attention)
        "train_flops_per_token_6n": 6 * active_nonembed,
    }


def describe(cfg, model_cfg, branches, world):
    shape = shape_record(model_cfg, cfg, cfg.batch.seq_len, world)
    trunk = max(b["start_step"] for b in branches)
    steps = trunk + sum(b["decay_steps"] for b in branches)
    tokens = steps * cfg.batch.batch_tokens
    return {**shape, "batch_tokens": cfg.batch.batch_tokens, "trunk_steps": trunk, "total_steps": steps,
            "total_tokens": tokens, "total_train_flops": tokens * shape["train_flops_per_token"],
            "gpu_hours_at_20pct_mfu": tokens * shape["train_flops_per_token"] / (0.2 * cfg.runtime.peak_flops) / 3600,
            "branches": branches, "plan": plan(model_cfg, cfg, world) | {"milestones": None}}


def code_snapshot():
    """Git commit (when the tree is a checkout) and a hash of the Python sources actually run."""
    digest = hashlib.sha1()
    files = sorted([*ROOT.glob("ohara/**/*.py"), ROOT / "examples/arch_search.py", *ROOT.glob("scripts/ladder/*.py")])
    for path in files:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    commit = None
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                timeout=10).stdout.strip() or None
    except Exception:
        pass
    return {"git_commit": commit, "source_sha1": digest.hexdigest()}


# -- the ladder ---------------------------------------------------------------------------------


def _local(t):
    return t.to_local() if isinstance(t, DTensor) else t


class TrunkSchedule:
    """Linear warmup to ``scale``, then constant (``WarmupStableDecayScheduler`` without decay)."""

    def __init__(self, scale, warmup):
        self.scale, self.warmup = scale, warmup

    def __call__(self, iteration):
        if self.warmup and iteration <= self.warmup:
            return self.scale * iteration / self.warmup
        return self.scale


class LadderTrainer(Trainer):
    def __init__(self, model_cfg, cfg, branches, results_dir, tag, extra=None):
        super().__init__(model_cfg, cfg)
        self.branches, self.results_dir, self.tag, self.extra = branches, Path(results_dir), tag, extra or {}
        s = cfg.schedule
        self.trunk_schedule = TrunkSchedule(getattr(s, "lr_scale", 1.0), s.warmup_steps)
        self.schedule = self.trunk_schedule
        self.shape = shape_record(model_cfg, cfg, cfg.batch.seq_len, self.mesh.world)
        self.code = code_snapshot()
        self.step_times = []  # wall seconds of every trunk step (index = step - 1 for steps this job ran)
        self.trunk_time_before = 0.0  # trunk step seconds of a run this job resumed from (from its records)
        self.trunk_evals = []

    # -- snapshot / restore of the whole training state, in place (addresses stay: CUDA graphs) --

    def _tensors(self):
        """Every tensor a branch changes: masters, buffers (router biases), optimizer state."""
        out = [_local(p.data if not isinstance(p, DTensor) else p) for p in self.model.parameters()]
        out += [b for name, b in self.model.named_buffers()
                if b is not None and name.rsplit(".", 1)[-1] not in ("qb_samples", "gate_up_cache")]
        for state in self.optimizer.state.values():
            out += [_local(v) for _, v in sorted(state.items()) if torch.is_tensor(v)]
        return out

    @torch.no_grad()
    def snapshot(self):
        self.run.discard_prefetch()
        tensors = self._tensors()
        host = [torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=t.is_cuda) for t in tensors]
        for h, t in zip(host, tensors):
            h.copy_(t, non_blocking=True)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        return {"host": host, "count": len(tensors), "step": self.step, "tokens": self.tokens,
                "loader": copy.deepcopy(self.loader.state_dict()), "health": copy.deepcopy(self.health),
                "skipped": self.skipped, "groups": [{k: v for k, v in g.items() if k != "params"}
                                                    for g in self.optimizer.param_groups]}

    @torch.no_grad()
    def restore(self, snap):
        self.run.discard_prefetch()  # prefetched all-gathers hold the branch's weights
        tensors = self._tensors()
        if len(tensors) != snap["count"]:
            raise RuntimeError("training state changed shape during a branch")
        for t, h in zip(tensors, snap["host"]):
            t.copy_(h, non_blocking=True)
        for group, saved in zip(self.optimizer.param_groups, snap["groups"]):
            group.update(saved)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        self.step, self.tokens, self.skipped = snap["step"], snap["tokens"], snap["skipped"]
        self.loader.load_state_dict(snap["loader"])
        self.health = copy.deepcopy(snap["health"])
        self.monitor.rewind(self.step)
        self.run.prefetch()

    # -- steps --

    def _one_step(self, timer, schedule):
        self.schedule = schedule
        logging = (self.step + 1) % self.cfg.logging.log_every == 0
        timer.start(logging)
        start = time.perf_counter()
        metrics, events = self.train_step(timer)
        elapsed = time.perf_counter() - start
        flags = self.resilience.step_end(self.step, False)
        if logging:
            self.perf(metrics, elapsed, 1, timer)
        return elapsed, flags, events

    def evaluate(self):
        if self.validator is None:
            return {}
        start = time.perf_counter()
        values = self.validator.run(self.run, self.autocast, self.cfg.runtime.loss_chunk_size)
        values["time/eval_s"] = time.perf_counter() - start
        return values

    def run_branch(self, branch, snap, timer):
        total, start = branch["total_steps"], branch["start_step"]
        s = self.cfg.schedule
        schedule = WarmupStableDecayScheduler(
            learning_rate=getattr(s, "lr_scale", 1.0), max_iters=total, warmup_iters=s.warmup_steps,
            warmdown_ratio=branch["decay_steps"] / total, final_lr_fraction=0.0, decay_shape="1-sqrt")
        self.event("branch_start", {"tokens": branch["tokens"], "start_step": start, "decay_steps": total - start})
        times, losses = [], []
        while self.step < total:
            elapsed, flags, events = self._one_step(timer, schedule)
            times.append(elapsed)
            losses.append(self._last_loss)
            if flags.stop:  # preempted inside a branch: save the trunk state, not the branch's
                self.restore(snap)
                self.preempt(flags.stop)
            for event in events:
                self.monitor.alert(event)  # no rollback inside a branch
        values = self.evaluate()
        return times, losses, values

    def train_step(self, timer):
        metrics, events = super().train_step(timer)
        self._last_loss = metrics["loss"]
        return metrics, events

    # -- results --

    def _rates(self, steps_time, steps):
        tokens_per_s = steps * self.cfg.batch.batch_tokens / max(steps_time, 1e-9)
        peak = self.mesh.world * self.cfg.runtime.peak_flops
        return {"tokens_per_s": tokens_per_s, "tokens_per_s_per_gpu": tokens_per_s / self.mesh.world,
                "mfu": tokens_per_s * self.shape["train_flops_per_token"] / peak,
                "mfu_6n": tokens_per_s * self.shape["train_flops_per_token_6n"] / peak}

    def result(self, branch, branch_times, branch_losses, values, pre_decay):
        world, start = self.mesh.world, branch["start_step"]
        trunk_times = self.step_times[:start - self.first_job_step] if start > self.first_job_step else []
        trunk_s = self.trunk_time_before + sum(trunk_times)
        train_s = trunk_s + sum(branch_times)
        steady = [t for i, t in enumerate(self.step_times + branch_times) if i >= TIMING_SKIP]
        rates = self._rates(sum(steady), len(steady)) if steady else self._rates(train_s, start + len(branch_times))
        evals = sum(e.get("time/eval_s", 0.0) for e in self.trunk_evals if e["step"] <= start)
        total_s = self.startup_s + train_s + values.get("time/eval_s", 0.0) + evals
        o, cfg = self.cfg.optim, self.cfg
        adam = {g["name"]: g["initial_lr"] for g in self.optimizer.param_groups if g.get("kind") == "adamw"}
        val = {k[4:]: v for k, v in values.items() if k.startswith("val/")}
        tail = branch_losses[-max(1, len(branch_losses) // 10):]
        return {
            "schema": "ohara.scaling.result/1", "tag": self.tag, "arch": self.cfg.model.variant, **self.shape,
            "batch_tokens": cfg.batch.batch_tokens, "micro_batch": cfg.batch.micro_batch,
            "matrix_lr": o.matrix_lr, "adam_lrs": adam, "weight_decay": o.weight_decay,
            "muon_update_scale": o.muon_update_scale, "warmup_steps": cfg.schedule.warmup_steps,
            "decay_shape": "1-sqrt", "decay_fraction": branch["decay_steps"] / branch["total_steps"],
            "seed": cfg.runtime.seed, "data_seed": cfg.data.seed, "data_source": cfg.data.source,
            "eval_source": cfg.eval.source, "branch_tokens": branch["tokens"], "branch_steps": branch["total_steps"],
            "branch_start_step": start, "branch_start_tokens": start * cfg.batch.batch_tokens,
            "val_bpb": val.get("bpb"), "val_loss": val.get("loss"),
            "val_sources": {k[:-4]: v for k, v in val.items() if k.endswith("/bpb")},
            "val_loss_sources": {k[:-5]: v for k, v in val.items() if k.endswith("/loss")},
            "pre_decay_val_bpb": pre_decay.get("val/bpb"), "train_loss": sum(tail) / len(tail),
            "train_loss_last": branch_losses[-1] if branch_losses else None,
            "skipped_steps": self.skipped,
            "wall_clock_s": train_s, "wall_clock_total_s": total_s, "startup_s": self.startup_s,
            "gpu_count": world, "gpu_type": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "gpu_hours": total_s * world / 3600, "gpu_hours_train": train_s * world / 3600,
            "job_elapsed_s": time.time() - PROCESS_START, **rates,
            "steady_steps": len(steady), "peak_flops_per_gpu": cfg.runtime.peak_flops,
            "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0,
            "parallel": self.mesh.dims.describe(), "code": self.code, **self.extra,
            "config": cfg.to_dict(), "model_config": {k: (list(v) if isinstance(v, tuple) else v)
                                                      for k, v in vars(self.model_cfg).items()},
        }

    def path(self, branch):
        return self.results_dir / f"{self.tag}_T{branch['tokens'] / 1e9:g}B.json"

    def write(self, branch, record):
        if self.mesh.is_main:
            self.results_dir.mkdir(parents=True, exist_ok=True)
            path = self.path(branch)
            path.with_suffix(".tmp").write_text(json.dumps(record, indent=1, default=str) + "\n")
            path.with_suffix(".tmp").replace(path)
            print(f"branch {branch['tokens'] / 1e9:g}B val_bpb {record['val_bpb']} train_loss "
                  f"{record['train_loss']:.4f} mfu {record['mfu']:.3f} (6N {record['mfu_6n']:.3f}) "
                  f"gpu_h {record['gpu_hours']:.2f} -> {path}", flush=True)

    # -- the loop --

    def train(self):
        mesh = self.mesh
        self.event("ladder", {"branches": self.branches, "shape": self.shape})
        resumed = self.resume()
        if resumed is not None and self.checkpointer is not None:
            self.checkpointer.prune(keep=[resumed])
        self.first_job_step = self.step
        records = self.results_dir / f"{self.tag}_trunk_time.json"
        if self.step and records.exists():  # trunk seconds a previous job spent before this resume point
            saved = json.loads(records.read_text())
            self.trunk_time_before = sum(saved.get("step_times", [])[:self.step])
        pending = [b for b in self.branches if not self.path(b).exists()]
        for b in [b for b in pending if b["start_step"] < self.step]:
            self.event("branch_skipped", {"tokens": b["tokens"], "reason": "trunk resumed past its start"})
        pending = [b for b in pending if b["start_step"] >= self.step]
        timer = Timer(mesh.device)
        self.startup_s = time.time() - PROCESS_START
        trunk_end = max((b["start_step"] for b in pending), default=self.step)
        while True:
            due = [b for b in pending if b["start_step"] == self.step]
            if due:
                values = self.evaluate()
                self.trunk_evals.append({"step": self.step, **values})
                self.event("trunk_eval", {"step": self.step, "bpb": values.get("val/bpb")})
                snap = self.snapshot()
                for branch in due:
                    times, losses, val = self.run_branch(branch, snap, timer)
                    self.write(branch, self.result(branch, times, losses, val, values))
                    self.restore(snap)
                del snap
                pending = [b for b in pending if b not in due]
            if self.step >= trunk_end:
                break
            elapsed, flags, events = self._one_step(timer, self.trunk_schedule)
            self.step_times.append(elapsed)
            if flags.stop:
                self.preempt(flags.stop)
            if self.checkpointer is not None:
                self.checkpointer.poll()
                if flags.save or self.checkpointer.temporary_due():
                    self.save("temporary")
            if mesh.is_main and (self.step % 50 == 0 or self.step == trunk_end):
                self.results_dir.mkdir(parents=True, exist_ok=True)
                times = ([0.0] * self.first_job_step) if not records.exists() else \
                    json.loads(records.read_text()).get("step_times", [])[:self.first_job_step]
                records.write_text(json.dumps({"step_times": times + self.step_times}))
            if events:
                self.handle(events)
        if self.checkpointer is not None:
            self.checkpointer.wait()
            if self.checkpointer.stager is not None:
                self.checkpointer.stager.close()
        self.event("done", {"step": self.step, "branches": len(self.branches)})
        self.monitor.finish()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="YAML with PretrainConfig sections")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="fsdp_full_fast")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--shape", type=int, help=f"Marin-rule width: one of {sorted(SHAPES)}")
    parser.add_argument("--branches", required=True, help="comma list of token horizons, e.g. 0.25e9,0.5e9,1e9")
    parser.add_argument("--decay-fraction", type=float, default=0.25, help="each branch decays over this share")
    parser.add_argument("--results-dir", default="results/ladder")
    parser.add_argument("--tag", default="", help="result file prefix (default: variant_w<width>_s<seed>)")
    parser.add_argument("--describe", action="store_true", help="print the plan and exit")
    parser.add_argument("--describe-world", type=int, default=1)
    args = parser.parse_args(argv)
    cfg, model_cfg, branches = load(args)
    if args.describe:
        world = int(os.environ.get("WORLD_SIZE", args.describe_world))
        print(json.dumps(describe(cfg, model_cfg, branches, world), indent=1, default=str))
        return
    tag = args.tag or f"{cfg.model.variant}_w{model_cfg.hidden_size}_s{cfg.runtime.seed}"
    trainer = LadderTrainer(model_cfg, cfg, branches, args.results_dir, tag,
                            extra={"command": " ".join(sys.argv), "slurm_job_id": os.environ.get("SLURM_JOB_ID")})
    import torch.distributed as dist

    error = None
    try:
        trainer.train()
    except BaseException as e:
        error = e
        raise
    finally:
        trainer.resilience.close(error, step=trainer.step, done=error is None)
        if error is None or isinstance(error, Preempted):
            dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
