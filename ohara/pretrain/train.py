"""The pretraining loop for any mesh: micro-batch accumulation, clipping, WSD, exact quantile
balancing, DCP resume, health checks and W&B logging.

    model_cfg = hybrid_config(...)                     # examples/pretrain_hybrid.py builds it
    run(model_cfg, load_config("run.yaml"))            # under torchrun, or one process

Parallelism comes entirely from ``cfg.parallel`` (ohara.distributed); see
docs/pretrain/distributed.md.
"""

from __future__ import annotations

import collections
import gc
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.profiler import record_function

from ohara.distributed.expert_parallel import solve_router_bias
from ohara.distributed.mesh import init_distributed
from ohara.distributed.parallelize import parallelize
from ohara.kernels import attention as attention_kernels
from ohara.distributed.utils import RowShardedEmbedding, clip_grad_norm_, group_grad_norms, group_weight_norms
from ohara.models.hybrid import HybridCED
from ohara.optim import build_muon_adamw
from ohara.scaling import WarmupStableDecayScheduler

from . import checkpoint as ckpt
from . import long_context
from .config import PretrainConfig
from .loader import make_loader
from .resilience import HealthStop, Preempted, Resilience
from .monitor import (
    Action,
    HealthChecker,
    HealthConfig,
    Monitor,
    MonitorConfig,
    StragglerDetector,
    memory_stats,
    moe_load_stats,
    rank_values,
)

WATCHED_WEIGHTS = ("adam_matrices", "unembedding")  # weight norms logged (router/gate growth)
REFERENCE_BATCH_TOKENS = 2**19  # arch_search's tuned batch; rates scale with sqrt(batch).


# -- optimizer and schedule -------------------------------------------------------------------


def build_optimizer(model, cfg: PretrainConfig, mesh):
    """MuonAdamW over ``model.optimizer_roles()``; n-gram tables get Adam without weight decay."""
    o, dims = cfg.optim, mesh.dims
    scale = math.sqrt(cfg.batch.batch_tokens / REFERENCE_BATCH_TOKENS) if o.lr_batch_scaling else 1.0
    matrix_lr = o.matrix_lr * scale
    replicated = dims.dense == "replicate" and dims.data > 1
    expert_replicas = dims.experts == "replicate" and dims.data // dims.ep > 1
    optimizer = build_muon_adamw(
        model, matrix_learning_rate=matrix_lr, embedding_learning_rate=o.embedding_lr * scale,
        unembedding_learning_rate=o.unembedding_lr * scale, scalar_learning_rate=o.scalar_lr * scale,
        weight_decay=o.weight_decay, momentum=o.momentum, ns_steps=o.ns_steps,
        muon_update_scale=o.muon_update_scale, momentum_dtype=o.momentum_dtype,
        distributed_muon=o.distributed_muon and replicated,
        process_group=mesh.data_group if replicated else None,
        expert_process_group=mesh.expert_replica_group if o.distributed_muon and expert_replicas else None,
        compile=torch.cuda.is_available() if o.compile == "auto" else bool(o.compile),
    )
    width_scale = math.sqrt(768 / model.config.hidden_size)
    for group in optimizer.param_groups:
        if group["name"] == "adam_matrices":  # the builder ties these to the unembedding rate
            group["lr"] = group["initial_lr"] = o.adam_matrix_lr * scale * width_scale
            group["lr_scale"] = group["lr"] / matrix_lr
            group["weight_decay"] = o.adam_matrix_weight_decay
    rows = {id(m.weight) for m in model.modules() if isinstance(m, RowShardedEmbedding)}
    for group in optimizer.param_groups:
        if group["name"] == "embedding" and rows:
            tables = [p for p in group["params"] if id(p) in rows]
            group["params"] = [p for p in group["params"] if id(p) not in rows]
            optimizer.add_param_group({**{k: v for k, v in group.items() if k != "params"},
                                       "name": "ngram", "params": tables, "weight_decay": o.ngram_weight_decay})
            break
    s = getattr(cfg, "schedule", None)
    if s is not None and getattr(s, "ngram_lr_scale", None) is not None:
        # The schedule multiplies every group by lr_scale; the n-gram tables end at ngram_lr_scale.
        for group in optimizer.param_groups:
            if group["name"] == "ngram":
                group["lr"] = group["initial_lr"] = group["initial_lr"] * s.ngram_lr_scale / s.lr_scale
    return optimizer


class ScheduleSlice:
    """This run's steps as a slice of a longer global schedule (``schedule.global_total_steps``):
    local iteration ``i`` (1-based, as the WSD scheduler) is global position
    ``step_offset + i * ratio`` with ``ratio = batch_tokens / global_step_tokens``."""

    def __init__(self, schedule, offset, ratio):
        self.schedule, self.offset, self.ratio = schedule, float(offset), float(ratio)
        self.max_iters = schedule.max_iters

    def __call__(self, iteration):
        return self.schedule(min(self.offset + iteration * self.ratio, float(self.max_iters)))


def _slice(cfg):
    """(global total steps, offset, local-to-global step ratio), or None for a whole-run schedule."""
    s = cfg.schedule
    if getattr(s, "global_total_steps", 0) <= 0:
        return None
    ratio = cfg.batch.batch_tokens / (s.global_step_tokens or cfg.batch.batch_tokens)
    return s.global_total_steps, s.step_offset, ratio


def lr_schedule(cfg: PretrainConfig, total_steps):
    """Multiplier on every group's initial rate: linear warmup, constant, then decay."""
    s = cfg.schedule
    sliced = _slice(cfg)
    wsd = WarmupStableDecayScheduler(learning_rate=getattr(s, "lr_scale", 1.0),
                                     max_iters=sliced[0] if sliced else total_steps, warmup_iters=s.warmup_steps,
                                     warmdown_ratio=s.decay_fraction, final_lr_fraction=s.final_lr_fraction,
                                     decay_shape=s.decay_shape)
    if sliced is None:
        return wsd
    total, offset, ratio = sliced
    end = offset + total_steps * ratio
    if offset < 0 or end > total + 1:
        raise ValueError(f"schedule slice [{offset}, {end:.1f}] global steps is outside the global schedule "
                         f"of {total} steps (schedule.step_offset / global_total_steps / batch.total_tokens)")
    return ScheduleSlice(wsd, offset, ratio)


def decay_start(cfg: PretrainConfig, total_steps):
    """Optimizer steps (of this run) completed when the decay begins (the 'pre-decay' branch point).
    For a slice of a global schedule it can be <= 0 (the decay began in an earlier run) or past
    the end of this run."""
    sliced = _slice(cfg)
    if sliced is None:
        return total_steps - round(cfg.schedule.decay_fraction * total_steps)
    total, offset, ratio = sliced
    start = total - round(cfg.schedule.decay_fraction * total)
    return math.ceil((start - offset) / ratio - 1e-9)


def set_learning_rates(optimizer, multiplier, momentum=None):
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * multiplier
        if momentum is not None and group.get("kind") == "muon":
            group["momentum"] = momentum


def muon_momentum(o, step):
    """Linear warmup from ``momentum_start`` to ``momentum`` over ``momentum_warmup_steps``."""
    if o.momentum_warmup_steps <= 0:
        return o.momentum
    return o.momentum_start + (o.momentum - o.momentum_start) * min(1.0, step / o.momentum_warmup_steps)


# -- SFT ------------------------------------------------------------------------------------


def micro_loss(output, accum, weight=None):
    """What one micro-batch backpropagates. Pretraining: its mean loss / accum. SFT (``weight``
    from ``Trainer.sft_weights``): its cross-entropy summed over the step's supervised tokens,
    while the auxiliary (router, MTP) losses keep their per-micro-batch mean / accum."""
    if weight is None:
        return output.loss / accum
    return (output.loss - output.auxiliary_loss) * weight + output.auxiliary_loss / accum


@torch.no_grad()
def init_special_rows(model, ids, trained_rows, noise=0.1, seed=0):
    """Embedding and LM-head rows of ``ids`` (chat tokens pretraining never trained) := the mean of
    the first ``trained_rows`` rows + N(0, (noise x per-dimension std)^2), on any layout.

    Collective on DTensor parameters (FSDP2 / step-sharded masters, TP): every rank gathers the
    full table once, computes the same rows (CPU-seeded noise) and writes its own shard. Plain
    (replicated) parameters are written in place. Returns the row norms before and after."""
    out, generator = {}, torch.Generator().manual_seed(seed)
    index = list(ids)
    for name, module in (("embedding", model.embedding), ("lm_head", model.lm_head)):
        if isinstance(module, RowShardedEmbedding):
            raise NotImplementedError("special-token init on a row-sharded token embedding")
        param = module.weight
        sharded = isinstance(param, DTensor)
        table = param.full_tensor() if sharded else param.data
        trained = table[:trained_rows].float()
        mean, std = trained.mean(0), trained.std(0)
        draw = torch.randn(len(index), table.size(1), generator=generator, dtype=torch.float32)
        rows = mean + draw.to(table.device) * (noise * std)
        positions = torch.tensor(index, device=table.device)
        before = table[positions].float().norm(dim=-1)
        if sharded:
            from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

            table = table.clone()
            table[positions] = rows.to(table.dtype)
            shape, offset = compute_local_shape_and_global_offset(param.shape, param.device_mesh, param.placements)
            local = param.to_local()
            local.copy_(table[tuple(slice(o, o + n) for o, n in zip(offset, shape))])
        else:
            param.data[positions] = rows.to(param.dtype)
        after = rows.to(table.dtype).float().norm(dim=-1)
        out[name] = {"trained_row_norm_mean": round(float(trained.norm(dim=-1).mean()), 5),
                     "before": [round(float(v), 5) for v in before], "after": [round(float(v), 5) for v in after]}
        del table, trained
    return out


# -- planning ---------------------------------------------------------------------------------


def plan(model_cfg, cfg: PretrainConfig, world):
    """Accumulation, steps, milestones and FLOPs for ``world`` ranks (no process group needed)."""
    dims = cfg.parallel.fit(world)
    b = cfg.batch
    micro_tokens = dims.batch * b.micro_batch * b.seq_len
    if b.batch_tokens % micro_tokens:
        raise ValueError(f"batch_tokens must be a multiple of dp x micro_batch x seq_len = {micro_tokens}")
    if b.seq_len % dims.cp:
        raise ValueError(f"seq_len {b.seq_len} does not split over cp={dims.cp}")
    total_steps = max(1, b.total_tokens // b.batch_tokens)
    with torch.device("meta"):
        reference = HybridCED(model_cfg)
    milestones = {round(f * total_steps): f"{round(f * 100)}pct" for f in cfg.checkpoint.milestones}
    milestones.setdefault(decay_start(cfg, total_steps), "pre_decay")
    return {
        "world": world, "parallel": dims.describe(), "accum": b.batch_tokens // micro_tokens,
        "total_steps": total_steps, "flops_per_token": reference.estimate_flops(b.seq_len),
        "params": reference.num_scaling_params(), "milestones": {k: v for k, v in milestones.items() if k > 0},
    }


def _compile_fn(mode, activation="none", cuda_graphs=False):
    mode = {True: "blocks", False: "none"}.get(mode, mode)
    if mode not in ("none", "blocks", "model"):
        raise ValueError(f"runtime.compile must be none, blocks or model, got {mode!r}")

    def prepare(model):
        if cuda_graphs and mode == "blocks":
            from ohara.distributed import cuda_graphs as graphs

            graphs.compile_model(model)
        elif mode != "none":
            compile_model(model, mode)
        if activation not in ("none", ""):
            from ohara.distributed.activation import apply_activation

            apply_activation(model, activation)  # after compile, before the first forward

    return prepare


def compile_model(model, mode):
    """``mode``: "blocks" (each layer and MTP block, plus n-gram and readouts: the FSDP-friendly
    form) or "model" (one graph, for DDP or a single GPU). Runs before FSDP/DDP wrapping."""
    # Layers of different kinds are separate entries of one code object's cache.
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
    if mode == "model":
        model.compile()
        return
    for module in [*model.blocks(), *model.ngrams, model.readout, model.encoder_readout]:
        if module is not None:
            # The forward only: module hooks (FSDP2, ohara.distributed.zero) run outside the graph.
            module.forward = torch.compile(module.forward)


def start_profiler():
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize()
    profiler = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
    profiler.start()
    return profiler


def stop_profiler(profiler, out_dir, rank):
    """Chrome trace per rank (``rank<r>.json.gz``) plus a kernel table from rank 0."""
    torch.cuda.synchronize()
    profiler.stop()
    out_dir.mkdir(parents=True, exist_ok=True)
    profiler.export_chrome_trace(str(out_dir / f"rank{rank}.json.gz"))
    if rank == 0:
        table = profiler.key_averages().table(sort_by="self_cuda_time_total", row_limit=60)
        (out_dir / "kernels.txt").write_text(table)


class Timer:
    """Wall-clock phases; synchronizes the device only on steps that will be logged."""

    def __init__(self, device):
        self.device, self.sync, self.times, self.last = device, False, {}, 0.0

    def start(self, sync):
        self.sync, self.times = sync, {}
        self.last = self._now()

    def mark(self, name):
        now = self._now()
        self.times[name] = self.times.get(name, 0.0) + now - self.last
        self.last = now

    def _now(self):
        if self.sync and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()


# -- the loop ---------------------------------------------------------------------------------


class Trainer:
    def __init__(self, model_cfg, cfg: PretrainConfig, build=HybridCED):
        self.cfg, self.model_cfg = cfg, model_cfg
        self.mesh = mesh = init_distributed(cfg.parallel)
        self.resilience = Resilience(cfg.resilience, cfg.logging.out_dir, mesh.rank, mesh.world)
        self.info = plan(model_cfg, cfg, mesh.world)
        torch.set_float32_matmul_precision("high")
        self.run = parallelize(build, model_cfg, mesh, seed=cfg.runtime.seed, precision=cfg.runtime.precision,
                               compile_fn=_compile_fn(cfg.runtime.compile, cfg.runtime.activation, cfg.runtime.cuda_graphs))
        if cfg.runtime.cuda_graphs and self.run.step_sharded is not None:
            from ohara.distributed import cuda_graphs

            cuda_graphs.attach(self.run.step_sharded)  # after parallelize: its gate/up hooks are installed
        self.model = self.run.model
        self.model.train()
        for module in self.run.moe:
            module.balanced = cfg.runtime.balanced_routing
        if mesh.device.type == "cuda":
            # Construction briefly holds the whole FP32 model; report training memory only.
            torch.cuda.reset_peak_memory_stats(mesh.device)
        self.optimizer = build_optimizer(self.model, cfg, mesh)
        self.groups = {g["name"]: g["params"] for g in self.optimizer.param_groups}
        self.schedule = lr_schedule(cfg, self.info["total_steps"])
        self.loader = make_loader(model_cfg, cfg, mesh)
        self.validator, self.extra_validators = None, []
        if cfg.eval.source and cfg.eval.every > 0:
            from .validation import Validator

            seq_len = cfg.eval.seq_len or cfg.batch.seq_len
            self.validator = Validator(cfg.eval, model_cfg, mesh, seq_len)
            self.extra_validators = [Validator(cfg.eval, model_cfg, mesh, int(n), table=self.validator.bytes.cpu(),
                                               prefix=f"val@{int(n)}")
                                     for n in cfg.eval.extra_seq_lens if int(n) != seq_len]
        self.bench = None
        bench = getattr(cfg, "bench", None)
        if bench is not None and bench.enabled:
            from .bench_eval import BenchEval

            self.bench = BenchEval(bench, mesh, cfg.batch.seq_len)  # never raises for missing data
        # Long context (stage 2): the CP forward of ohara.pretrain.long_context replaces the model's own.
        long = getattr(cfg, "context", None)
        mode = long.forward if long is not None else "model"
        if mode == "auto":
            mode = "cp" if mesh.cp > 1 else "model"
        if mode not in ("model", "cp"):
            raise ValueError(f"context.forward must be auto, model or cp, got {mode!r}")
        if mesh.cp > 1 and mode != "cp":
            raise ValueError("parallel.cp > 1 needs context.forward=cp (HybridCED.forward has no CP path)")
        if mode == "cp" and cfg.runtime.cuda_graphs:
            raise ValueError("context.forward=cp does not run the per-block CUDA graphs; set runtime.cuda_graphs=false")
        self.cp_forward, self.context, self.scaling = mode == "cp", None, None
        sft, opd = getattr(cfg, "sft", None), getattr(cfg, "opd", None)
        # OPD batches are token-weighted like SFT (mean over the step's trained tokens).
        self.sft_loss = bool(sft is not None and sft.enabled) or bool(opd is not None and opd.enabled)
        if self.cp_forward:
            from ohara.distributed.context_parallel import ContextParallel
            from ohara.kernels.rope import YaRN

            self.context = ContextParallel.from_mesh(mesh.mesh)  # Local() at cp = 1
            if long.yarn_factor > 0:
                self.scaling = YaRN(factor=long.yarn_factor, original_length=long.original_length)
        c = cfg.checkpoint
        self.checkpointer = ckpt.Checkpointer(
            c.dir, self.model, self.optimizer, mesh, keep_last=c.keep_last, async_save=c.async_save,
            async_mode=c.async_mode, milestones=self.info["milestones"], every=c.every, every_kind=c.every_kind,
            interval_minutes=c.interval_minutes, keep_temporary=c.keep_temporary,
            full_milestones=c.full_milestones, weights_dtype=c.weights_dtype, log=self.resilience.event) \
            if c.dir else None
        if c.dir and mesh.is_main:
            from .export import save_run_config

            save_run_config(c.dir, model_cfg, parallel=cfg.parallel.describe())  # for the eval node / exporter
        log = cfg.logging
        self.out_dir = Path(log.out_dir)
        self.monitor = Monitor(MonitorConfig(project=log.wandb_project, run_name=log.run_name, group=log.run_name,
                                             mode=log.wandb_mode, dir=str(self.out_dir), rank=mesh.rank,
                                             config={"train": cfg.to_dict(), "plan": self.info},
                                             run_id=log.run_name,
                                             step_metric=getattr(log, "wandb_step_metric", None)))
        self.health = HealthChecker(HealthConfig()) if log.health else None
        self.stragglers = StragglerDetector()
        self.autocast = torch.autocast(mesh.device.type, dtype=torch.bfloat16) if mesh.device.type == "cuda" \
            else torch.autocast("cpu", enabled=False)
        self.step, self.tokens, self.skipped, self.resumed_step = 0, 0, 0, 0
        self.clipped = 0  # steps clipped since the last log

    # -- state --

    def resume(self):
        c = self.cfg.checkpoint
        path = None
        if c.resume == "auto" and c.dir:
            path = ckpt.latest(c.dir)
        elif c.resume not in ("auto", "none"):
            path = Path(c.resume)
        if path is not None:
            self.load(path)
        elif c.init_from:
            self.init_from(Path(c.init_from))
        return path

    def init_from(self, path):
        """Model + optimizer from another run's full checkpoint; step 0, fresh schedule and data."""
        start = time.time()
        self.resilience.phase("restore", self.cfg.resilience.restore_grace_s)
        self.run.discard_prefetch()
        ckpt.materialize_state(self.optimizer)
        meta = ckpt.Checkpointer(path.parent, self.model, self.optimizer, self.mesh).load(path)
        self.resilience.restored(0, time.time() - start, path=str(path), from_world=meta["world"])
        self.event("init_from", {"path": str(path), "source_step": meta["step"],
                                 "source_tokens": meta["tokens"], "from_world": meta["world"]})
        sft = getattr(self.cfg, "sft", None)
        if sft is not None and sft.init_special_tokens:
            norms = init_special_rows(self.model, sft.special_token_ids, sft.trained_rows, sft.noise, sft.seed)
            self.event("init_special_tokens", {"ids": list(sft.special_token_ids), **norms})

    def load(self, path):
        start = time.time()
        self.resilience.phase("restore", self.cfg.resilience.restore_grace_s)
        self.run.discard_prefetch()
        ckpt.materialize_state(self.optimizer)
        checkpointer = self.checkpointer or ckpt.Checkpointer(Path(path).parent, self.model, self.optimizer,
                                                              self.mesh)
        meta = checkpointer.load(path)
        self.step, self.tokens = meta["step"], meta["tokens"]
        self.loader.load_state_dict(meta["data"])
        self.resumed_step = self.step
        self.monitor.rewind(self.step)  # else W&B drops every replayed step below its high-water mark
        self.resilience.restored(self.step, time.time() - start, path=str(path), from_world=meta["world"])
        self.event("resume", {"path": str(path), "step": self.step, "from_world": meta["world"],
                              "from_parallel": meta.get("parallel")})

    def save(self, kind="full", sync=False, prune=True):
        self.checkpointer.save(self.step, {"tokens": self.tokens, "data": self.loader.state_dict(),
                                           "config": self.cfg.to_dict()}, kind=kind, sync=sync, prune=prune)

    def preempt(self, reason):
        """Every rank agreed to stop: finish the pending save, save synchronously, exit 143."""
        self.resilience.event("preempt", reason=reason, step=self.step, signal=self.resilience.preemption.signal)
        if self.checkpointer is not None:
            self.resilience.phase("save", self.cfg.resilience.save_grace_s)
            self.checkpointer.wait()
            if self.step > self.resumed_step:
                self.save("temporary", sync=True, prune=False)
        raise Preempted(reason)

    def event(self, kind, payload):
        if self.mesh.is_main:
            print(json.dumps({"event": kind, "time": time.time(), **payload}, default=str), flush=True)

    # -- one optimizer step --

    def head_precision(self):
        """The FP8 LM head (``runtime.precision=fp8_head``) finishes in BF16: switch at the decay
        start, also when resuming past it (docs/pretrain/fp8_head.md)."""
        head = getattr(self.model, "lm_head", None)
        if str(getattr(head, "ce_precision", "bf16")).startswith("fp8") \
                and self.step >= decay_start(self.cfg, self.info["total_steps"]):
            from ohara.quantization.recipes import set_head_precision

            set_head_precision(self.model, "bf16")
            self.event("head_precision", {"step": self.step, "precision": "bf16"})

    def train_step(self, timer):
        cfg, run, mesh = self.cfg, self.run, self.mesh
        self.head_precision()
        accum = self.info["accum"]
        multiplier = self.schedule(self.step + 1)
        set_learning_rates(self.optimizer, multiplier, muon_momentum(cfg.optim, self.step))
        stats = torch.zeros(2, device=mesh.device)
        weights = supervised = None
        if self.sft_loss:
            # Every micro-batch first: the loss is a mean over the supervised tokens of the whole step.
            batches = [self.loader.next_batch() for _ in range(accum)]
            weights, supervised = self.sft_weights([batch[1] for batch in batches])
        for micro in range(accum):
            batch = batches[micro] if self.sft_loss else self.loader.next_batch()
            inputs, targets = batch[0], batch[1]
            policy = self.policy_inputs(batch)
            if mesh.device.type == "cuda":  # pageable copies would sync the host
                inputs, targets = inputs.pin_memory(), targets.pin_memory()
            inputs = inputs.to(mesh.device, non_blocking=True)
            targets = targets.to(mesh.device, non_blocking=True)
            if self.context is not None:
                inputs, targets = self.context.shard(inputs), self.context.shard(targets)
            timer.mark("data")
            # Sparse-attention plans are cached per selection tensor: never keep them past a micro-batch.
            attention_kernels.clear_plans()
            with run.micro_batch(micro == accum - 1), self.autocast:
                with record_function(f"forward{micro}"):
                    if self.cp_forward and policy is not None:
                        raise NotImplementedError("policy losses run on the model path (cp = 1); see opd_plan.md")
                    if self.cp_forward:
                        output = long_context.forward(run.model, inputs, targets, self.context, self.scaling,
                                                      recompute=cfg.context.recompute, offload=cfg.context.offload,
                                                      loss_chunk_size=cfg.runtime.loss_chunk_size)
                    else:
                        extra = {} if policy is None else {"policy": policy}
                        output = run.module(inputs, targets, loss_chunk_size=cfg.runtime.loss_chunk_size, **extra)
                total = micro_loss(output, accum, None if weights is None else weights[micro])
                if policy is not None:
                    self.policy_record(output, targets, policy)
                with record_function(f"backward{micro}"):
                    total.backward()
            reported = output.loss.detach() if weights is None else total.detach() * accum
            stats += torch.stack([reported.float(), output.auxiliary_loss.detach().float()])
            timer.mark("forward_backward")
        run.finish_gradients()
        timer.mark("grad_sync")
        # Needs only this step's routing samples: launched before the host sync below, its CPU
        # time overlaps the GPU's backward tail.
        with record_function("balance"):
            bias_stats = self._router_bias_step(run, mesh)
        timer.mark("balance")
        with record_function("clip"):
            norm = clip_grad_norm_(self.model, cfg.optim.grad_clip, mesh.world_group)
        timer.mark("clip")
        stats /= accum
        if mesh.dims.data > 1:
            dist.all_reduce(stats, group=mesh.data_group)
            stats /= mesh.dims.data
        extra = [supervised.reshape(1).float()] if supervised is not None else []
        loss, auxiliary, grad_norm, *extra = torch.cat([stats, norm[None].float(), *extra]).tolist()  # one host sync
        events = self.health.check(self.step + 1, {"loss": loss, "grad_norm": grad_norm}) if self.health else []
        skip = not math.isfinite(grad_norm) or any(e.action == Action.SKIP_STEP for e in events)
        clip = cfg.optim.grad_clip
        self.clipped += bool(clip and grad_norm > clip)
        if skip:
            self.skipped += 1
        else:
            with record_function("optimizer"):
                self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        run.prefetch()  # the next step's first all-gathers overlap the host work in between
        timer.mark("optimizer")
        self.step += 1
        self.tokens += cfg.batch.batch_tokens
        metrics = {"loss": loss, "aux_loss": auxiliary, "grad_norm": grad_norm, "lr": multiplier, **bias_stats,
                   **self.policy_metrics()}
        if extra:
            metrics |= {"train/supervised_frac": extra[0] / cfg.batch.batch_tokens, "train/supervised_tokens": extra[0]}
        return metrics, events

    # -- policy-loss hooks (ohara.opd.trainer overrides them; plain SFT / pretraining: no-ops) --

    def policy_inputs(self, batch):
        """``policy=`` for the model's forward from a loader batch, or None for cross-entropy."""
        return

    def policy_record(self, output, targets, policy):
        """Accumulate per-micro-batch statistics (on device, no host sync)."""

    def policy_metrics(self):
        """Step metrics from ``policy_record`` (called once per step, after the host sync)."""
        return {}

    def _router_bias_step(self, run, mesh):
        """The quantile-balancing bias solve (``solve_router_bias``), or with ``runtime.router_bias_update=False``
        only dropping the step's samples. ``runtime.log_bias_update``: ``bias/delta/L<i>`` (L2 norm of this step's
        bias change) and ``bias/agree/L<i>`` (fraction of experts whose change has the sign of the previous one)."""
        runtime = self.cfg.runtime
        modules = [m for m in run.moe if getattr(m, "quantile_balancing", False)]
        if not getattr(runtime, "router_bias_update", True):
            for m in modules:
                m.reset_qb_stats()
            return {}
        log = getattr(runtime, "log_bias_update", False)
        before = [m.router_bias.detach().clone() for m in modules] if log else None
        solve_router_bias(run.moe, mesh.data_group)
        if not log:
            return {}
        out, previous = {}, getattr(self, "_bias_deltas", None)
        deltas = [m.router_bias.detach() - b for m, b in zip(modules, before)]
        for i, d in enumerate(deltas):
            out[f"bias/delta/L{i}"] = d.float().norm().item()
            if previous is not None:
                out[f"bias/agree/L{i}"] = ((d * previous[i]) > 0).float().mean().item()
        self._bias_deltas = deltas
        return out

    def sft_weights(self, targets):
        """Per-micro-batch weights on the mean cross-entropy so that, after the data-parallel gradient
        mean, the step's loss is the mean over every supervised token of the global batch.

        ``targets``: this rank's full (unsharded) target rows of each micro-batch. With n_m supervised
        targets in micro-batch m, N in the global batch and B sequence readers, rank r backpropagates
        ``ce_m * n_m * B / N``. The model path's ``ce_m`` is the mean over n_m tokens, so the gradient
        mean over B ranks is sum(CE) / N. The CP path's ``ce_m`` on each of the cp ranks of a reader is
        ``local_sum * cp / n_m`` and the mean runs over B x cp ranks: the same sum(CE) / N. Returns
        (weights on this device, N as a 0-d tensor); one all-reduce, no host sync."""
        mesh = self.mesh
        counts = torch.stack([(t != -1).sum() for t in targets]).to(mesh.device, torch.float32)
        total = counts.sum()
        if mesh.dims.data > 1:
            dist.all_reduce(total, group=mesh.data_group)  # each CP rank of a reader counts its rows once more
        supervised = total / mesh.dims.cp
        return counts * mesh.dims.batch / supervised.clamp_min(1.0), supervised

    def handle(self, events):
        for event in events:
            self.monitor.alert(event)
            if event.action == Action.STOP:
                raise HealthStop(f"health check stopped training: {event.message}")
            if event.action == Action.ROLLBACK and self.checkpointer is not None:
                self.checkpointer.wait()
                path = ckpt.latest(self.cfg.checkpoint.dir)
                if path is not None:
                    # Restore the weights but not the data position: replaying the batches that
                    # led to the spike would likely reproduce it, so skip past them.
                    position = self.loader.state_dict()
                    self.load(path)
                    self.loader.load_state_dict(position)
                    self.event("rollback_skip_data", {"step": self.step, "data": position})

    def train(self):
        cfg, mesh, info = self.cfg, self.mesh, self.info
        self.event("config", {"plan": {k: v for k, v in info.items() if k != "milestones"}})
        resumed = self.resume()
        if resumed is not None and self.checkpointer is not None:
            self.checkpointer.prune(keep=[resumed])  # save-on-exit does not prune (I31)
        timer = Timer(mesh.device)
        stop = min(info["total_steps"], cfg.batch.max_steps or info["total_steps"])
        window_start, window_steps = time.perf_counter(), 0
        profiler = None
        if cfg.runtime.gc_every > 0:
            gc.disable()
        while self.step < stop:
            if cfg.runtime.gc_every > 0 and self.step % cfg.runtime.gc_every == 0:
                gc.collect()
            logging = (self.step + 1) % cfg.logging.log_every == 0 or self.step + 1 == stop
            if self.step + 1 == cfg.runtime.profile_step:
                profiler = start_profiler()
            timer.start(logging)
            metrics, events = self.train_step(timer)
            if profiler is not None and self.step + 1 == cfg.runtime.profile_step + cfg.runtime.profile_steps:
                stop_profiler(profiler, self.out_dir / "profile", mesh.rank)
                profiler = None
            window_steps += 1
            # Heartbeat + one CPU all-reduce: a signal / STOP file on any rank, temporary save due.
            flags = self.resilience.step_end(self.step, self.checkpointer is not None
                                             and self.checkpointer.temporary_due())
            if flags.stop:
                self.preempt(flags.stop)
            if self.checkpointer is not None:
                self.checkpointer.poll()
                kind = self.checkpointer.kind_for(self.step, final=self.step == stop, temporary=flags.save)
                if kind:
                    self.save(kind)
                timer.mark("checkpoint")
            if self.validator is not None and self.step % cfg.eval.every == 0:
                start = time.perf_counter()
                values = self.validator.run(self.run, self.autocast, cfg.runtime.loss_chunk_size)
                for extra in self.extra_validators:
                    values.update(extra.run(self.run, self.autocast, cfg.runtime.loss_chunk_size))
                values["time/eval_s"] = time.perf_counter() - start
                self.monitor.log_step(self.step, values)
                self.event("eval", {"step": self.step, "loss": values["val/loss"], "bpb": values["val/bpb"],
                                    "seconds": round(values["time/eval_s"], 1)})
                window_start += values["time/eval_s"]  # keep throughput numbers training-only
            if self.bench is not None and self.bench.due(self.step, self.info["milestones"]):
                values = self.bench.run(self.run, self.autocast)
                if values:
                    self.monitor.log_step(self.step, values)
                    self.event("bench", {"step": self.step, "seconds": round(values["time/bench_s"], 1),
                                         **{k[6:]: round(v, 4) for k, v in values.items()
                                            if k.startswith("bench/") and not k.endswith("/examples")}})
                    window_start += values["time/bench_s"]  # throughput stays training-only
            if logging:
                elapsed = time.perf_counter() - window_start
                self.perf(metrics, elapsed, window_steps, timer)
                window_start, window_steps = time.perf_counter(), 0
            if events:
                self.handle(events)
        if self.checkpointer is not None:
            self.checkpointer.wait()
            if self.checkpointer.stager is not None:
                self.checkpointer.stager.close()
        self.event("done", {"step": self.step, "tokens": self.tokens})
        self.monitor.finish()

    def progress_metrics(self, mfu, sequences_per_s):
        """Marin/Levanter-style run progress, LR schedule state, MFU stability and data mixture.
        Host-side only: no collectives, no GPU syncs."""
        total = self.info["total_steps"]
        out = {"progress/step": self.step, "progress/fraction": self.step / total,
               "progress/tokens_b": self.tokens / 1e9,
               "progress/total_tokens_b": total * self.cfg.batch.batch_tokens / 1e9,
               "progress/flops": self.tokens * self.info["flops_per_token"],  # cumulative model FLOPs
               "perf/sequences_per_s": sequences_per_s}
        for group in self.optimizer.param_groups:  # absolute per-group LR (and Muon momentum)
            name = group.get("name", group.get("kind", "group"))
            out[f"lr/{name}"] = float(group["lr"])
            if group.get("kind") == "muon" and "momentum" in group:
                out[f"optim/momentum/{name}"] = float(group["momentum"])
        window = self.__dict__.setdefault("_mfu_window", collections.deque(maxlen=50))
        window.append(float(mfu))
        if len(window) >= 2:
            ordered = sorted(window)
            out |= {"perf/mfu_window_mean": sum(ordered) / len(ordered),
                    "perf/mfu_window_p10": ordered[len(ordered) // 10],
                    "perf/mfu_window_p90": ordered[min(len(ordered) - 1, (9 * len(ordered)) // 10)]}
        consumed = getattr(self.loader, "consumed", None)
        if callable(consumed):  # MixtureBatches: tokens and live share per source, current phase weights
            try:
                counts = consumed()
                seen = max(1, sum(counts.values()))
                seq_len = self.cfg.batch.seq_len
                for name, n in counts.items():
                    out[f"data/tokens_b/{name}"] = n * seq_len / 1e9
                    out[f"data/share/{name}"] = n / seen
                phase = self.loader._phase(self.loader.sequences)
                out["data/phase"] = phase
                for name, weight in zip(self.loader.names, self.loader.phases[phase]):
                    out[f"mixture/weight/{name}"] = float(weight)
            except Exception:  # stats must never break training
                pass
        return out

    def perf(self, metrics, elapsed, steps, timer):
        mesh, cfg = self.mesh, self.cfg
        tokens_per_s = steps * cfg.batch.batch_tokens / elapsed
        metrics = {**metrics,
            "perf/tokens_per_s": tokens_per_s, "perf/tokens_per_s_per_gpu": tokens_per_s / mesh.world,
            "perf/mfu": self.info["flops_per_token"] * tokens_per_s / (mesh.world * cfg.runtime.peak_flops),
            # 6 x active matmul parameters (incl. LM head), the convention other codebases report.
            "perf/mfu_6n": 6 * self.info["params"]["active_effective"] * tokens_per_s
            / (mesh.world * cfg.runtime.peak_flops),
            # 6 x active non-embedding parameters (no LM head, no attention): the scaling-law N.
            "perf/mfu_6n_nonembed": 6 * self.info["params"]["active_transformer_matrices"] * tokens_per_s
            / (mesh.world * cfg.runtime.peak_flops),
            "perf/step_s": elapsed / steps, "skipped_steps": self.skipped, "data/tokens": self.tokens,
            "clipped_fraction": self.clipped / steps,  # steps whose norm exceeded optim.grad_clip
            **{f"time/{k}_s": v for k, v in timer.times.items()},
            **group_grad_norms(self.model, self.groups, mesh.world_group),
            **group_weight_norms(self.model, {k: v for k, v in self.groups.items() if k in WATCHED_WEIGHTS},
                                 mesh.world_group),
            **moe_load_stats(self.model, mesh.data_group), **memory_stats(),
        }
        metrics |= self.progress_metrics(metrics["perf/mfu"], steps * cfg.batch.batch_tokens / cfg.batch.seq_len
                                         / elapsed)
        self.clipped = 0
        stragglers, timing = self.stragglers.update(rank_values(elapsed / steps, mesh.world_group))
        metrics |= timing
        moe_events = self.health.check(self.step, {k: v for k, v in _floats(metrics).items()
                                                   if k.startswith(("moe_", "router_"))}) if self.health else []
        for event in moe_events:
            self.monitor.alert(event)
        flat = self.monitor.log_step(self.step, metrics)
        if mesh.is_main:
            times = {k[5:-2]: round(v, 4) for k, v in flat.items() if k.startswith("time/") and k.endswith("_s")
                     and not k.startswith("time/step")}
            print(f"step {self.step} loss {flat['loss']:.4f} gnorm {flat['grad_norm']:.3f} lr x{flat['lr']:.3f} "
                  f"tok/s/gpu {flat['perf/tokens_per_s_per_gpu']:.0f} "
                  f"mfu {flat['perf/mfu']:.3f} (6N {flat['perf/mfu_6n']:.3f}, 6N-nonembed {flat['perf/mfu_6n_nonembed']:.3f}) "
                  f"step {flat['perf/step_s']:.3f}s "
                  f"moe_max_load {flat.get('moe_max_load', float('nan')):.2f} "
                  f"mem {flat.get('mem/peak_gb', 0):.1f}GB {times}", flush=True)
        return metrics


def _floats(metrics):
    from .monitor import to_floats

    return to_floats(metrics)


def run(model_cfg, cfg: PretrainConfig, build=HybridCED):
    snapshot = cfg.runtime.memory_snapshot and torch.cuda.is_available()
    if snapshot:
        torch.cuda.memory._record_memory_history(max_entries=200_000)
    try:
        return _run(model_cfg, cfg, build)
    finally:
        if snapshot:
            Path(cfg.runtime.memory_snapshot).mkdir(parents=True, exist_ok=True)
            rank = dist.get_rank() if dist.is_initialized() else int(os.environ.get("RANK", 0))
            torch.cuda.memory._dump_snapshot(f"{cfg.runtime.memory_snapshot}/rank{rank}.pickle")


def _run(model_cfg, cfg: PretrainConfig, build=HybridCED):
    opd = getattr(cfg, "opd", None)
    if opd is not None and opd.enabled:
        from ohara.opd.trainer import OPDTrainer  # on-policy distillation (docs/posttraining_research/opd_plan.md)

        trainer = OPDTrainer(model_cfg, cfg, build)
    else:
        trainer = Trainer(model_cfg, cfg, build)
    error = None
    try:
        trainer.train()
    except BaseException as e:
        error = e
        raise
    finally:
        trainer.resilience.close(error, step=trainer.step, done=trainer.step >= trainer.info["total_steps"])
        if error is None or isinstance(error, Preempted):  # a crashed rank's peers would wait here
            dist.barrier()
        dist.destroy_process_group()
    return trainer
