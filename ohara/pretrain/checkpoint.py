"""Async DCP checkpoints of the parallel hybrid, reshardable across any mesh.

Layout of ``<dir>/step_<N>/``: DCP shards + ``.metadata``, ``rng-<rank>.pt`` and
``trainer.json`` (written last, by rank 0, once every shard is on disk; a directory without it
is incomplete and ignored). ``<dir>/milestones.json`` lists completed milestone checkpoints
(fractions of the planned steps and the pre-decay step) for export.

Tiers (``kind`` in ``trainer.json``): ``full`` (model + optimizer, permanent: milestones in
``full_milestones``, the final step, ``every`` when ``every_kind="full"``), ``weights`` (model
only, in ``weights_dtype``, permanent, never resumed from) and ``temporary`` (full state every
``interval_minutes`` of wall time and on preemption, in ``<dir>/temporary/``, the newest
``keep_temporary`` kept). The eval watcher only sees ``<dir>/step_*``; ``latest`` (resume)
picks the newest full or temporary one. Old checkpoints are moved aside, then deleted on a
background thread.

Keys are canonical parameter names (as in a single-process ``HybridCED``), never optimizer
indices: ``model.<name>`` for the state dict and ``optim.<name>.<key>`` for the optimizer state
of that parameter. Every tensor is saved with its global shape: FSDP2/TP parameters are
already DTensors; plain expert shards (and FSDP-sharded ones) are re-wrapped as ``Shard(0)``
over (ep, efsdp) of ``Mesh.expert_checkpoint_mesh``; n-gram rows as ``Shard(0)`` over the
world. DCP reshards on load, so a run can resume on a different world size, EP, FSDP or TP
layout. The trainer state (step, tokens, data position, health, config) is JSON.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.tensor import DTensor, Replicate, Shard

from ohara.distributed.expert_parallel import RoutedExperts
from ohara.distributed.utils import RowShardedEmbedding

COMPLETE = "trainer.json"
MANIFEST = "milestones.json"
TEMPORARY = "temporary"
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}


def _git_sha():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True, cwd=Path(__file__).parent).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def canonical(name):
    """Parameter name in the single-process model."""
    return name.replace("routed_experts.", "")


def step_dir(directory, step, kind="full"):
    directory = Path(directory) / TEMPORARY if kind == "temporary" else Path(directory)
    return directory / f"step_{step:08d}"


def completed(directory):
    """Completed permanent checkpoint directories (full and weights-only), oldest first."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.glob("step_*") if (p / COMPLETE).exists())


def kind_of(path):
    return json.loads((Path(path) / COMPLETE).read_text()).get("kind", "full")


def resumable(directory):
    """Completed full-state checkpoints (permanent and temporary), oldest step first."""
    paths = [p for p in completed(directory) if kind_of(p) != "weights"]
    paths += completed(Path(directory) / TEMPORARY)
    return sorted(paths, key=lambda p: (int(p.name.split("_")[1]), p.parent.name != TEMPORARY))


def latest(directory):
    """The checkpoint to resume from: the newest complete full-state one."""
    done = resumable(directory)
    return done[-1] if done else None


@torch.no_grad()
def materialize_state(optimizer):
    """Create every optimizer state tensor with a zero-gradient, zero-rate step.

    DCP loads in place, so the state must exist with its local shapes before a load. Zero
    gradients at lr=0 leave the parameters unchanged.
    """
    rates = [group["lr"] for group in optimizer.param_groups]
    params = [p for group in optimizer.param_groups for p in group["params"]]
    for parameter in params:
        parameter.grad = torch.zeros_like(parameter)
    for group in optimizer.param_groups:
        group["lr"] = 0.0
    optimizer.step()
    for group, rate in zip(optimizer.param_groups, rates):
        group["lr"] = rate
    for parameter in params:
        parameter.grad = None


class Checkpointer:
    """Saves and loads; ``kind_for`` / ``temporary_due`` give the tier policy (module docstring).

    ``log(name, /, **payload)`` (rank 0) receives a ``checkpoint`` event per completed save with
    ``stall_s`` (time the caller was blocked) and ``write_s`` (start to commit).
    """

    def __init__(self, directory, model, optimizer, mesh, *, keep_last=3, async_save=True, async_mode="thread",
                 milestones=None, every=0, every_kind="full", interval_minutes=0.0, keep_temporary=2,
                 full_milestones=None, weights_dtype="bf16", log=None):
        self.directory, self.model, self.optimizer, self.mesh = Path(directory), model, optimizer, mesh
        self.keep_last, self.async_save, self.async_mode = keep_last, async_save, async_mode
        self.milestones = dict(milestones or {})  # step -> name
        self.every, self.every_kind, self.interval = every, every_kind, interval_minutes * 60
        self.keep_temporary, self.weights_dtype = keep_temporary, DTYPES[weights_dtype]
        self.full_milestones = None if full_milestones is None else set(full_milestones)
        self.log = log or (lambda name, /, **payload: None)
        # DCP's own gloo group: the background writer's collectives must never interleave with
        # the main thread's (e.g. the per-step resilience all-reduce) on the default group.
        self.group = dist.new_group(backend="gloo") if dist.is_available() and dist.is_initialized() else None
        self.last_full = time.time()
        self.pending, self.stager = None, None
        self.pruner = None
        self.git_sha = _git_sha()
        self.kinds = {}
        for module_name, module in model.named_modules():
            prefix = f"{module_name}." if module_name else ""
            if isinstance(module, RoutedExperts):
                self.kinds.update({prefix + p: ("expert", None) for p, _ in module.named_parameters()})
            elif isinstance(module, RowShardedEmbedding):
                self.kinds[prefix + "weight"] = ("rows", module.num_embeddings)

    # -- state ---------------------------------------------------------------

    def _wrap(self, name, tensor):
        """A plain tensor or a fresh DTensor sharing ``tensor``'s storage, with the global shape."""
        kind, rows = self.kinds.get(name, (None, None))
        if kind is None or tensor.ndim == 0:
            if isinstance(tensor, DTensor):
                return DTensor.from_local(tensor.to_local(), tensor.device_mesh, tensor.placements,
                                          run_check=False, shape=tensor.shape, stride=tensor.stride())
            return tensor.detach()
        mesh = self.mesh
        if kind == "expert":
            fsdp = isinstance(tensor, DTensor)
            # A sharded stack knows its rows over efsdp; uneven chunks (256 experts over 36
            # ranks: some ranks hold none) make local rows x shards overcount.
            rows = tensor.shape[0] * mesh.ep if fsdp else tensor.size(0) * mesh.ep
            tensor = tensor.to_local() if fsdp else tensor
            shape = (rows, *tensor.shape[1:])
            device_mesh = mesh.expert_checkpoint_mesh
            placements = [Replicate(), Shard(0), Shard(0) if fsdp else Replicate(), Replicate()]
        else:
            shape = (rows, *tensor.shape[1:])
            device_mesh, placements = mesh.world_mesh, [Shard(0)]
        stride = torch.empty(shape, device="meta").stride()
        return DTensor.from_local(tensor, device_mesh, placements, run_check=False,
                                  shape=torch.Size(shape), stride=stride)

    def _flat_state(self, save=False, optimizer=True):
        """(state dict for DCP, [(key, owner dict, owner key)] for non-tensor optimizer state).

        Loads write in place through these entries. For saves, DTensors whose local tensor is a
        view into a larger buffer (MuonAdamW's per-parameter state is a view of its group's
        stack) are cloned: DCP's staging fails on them ("invalid python storage", torch 2.15).
        """
        state, targets = {}, []
        for name, tensor in self.model.state_dict().items():
            state[f"model.{canonical(name)}"] = self._wrap(name, tensor)
        names = {id(p): n for n, p in self.model.named_parameters()}
        for group in self.optimizer.param_groups if optimizer else ():
            for parameter in group["params"]:
                name = names[id(parameter)]
                owner = self.optimizer.state.get(parameter, {})
                for key, value in owner.items():
                    full = f"optim.{canonical(name)}.{key}"
                    if torch.is_tensor(value):
                        state[full] = self._wrap(name, value)
                    else:
                        state[full] = torch.tensor(value)
                        targets.append((full, owner, key))
        if save:
            for key, value in state.items():
                if isinstance(value, DTensor) and _partial_view(value.to_local()):
                    state[key] = DTensor.from_local(value.to_local().clone(), value.device_mesh, value.placements,
                                                    run_check=False, shape=value.shape, stride=value.stride())
        return state, targets

    # -- save ----------------------------------------------------------------

    def kind_for(self, step, *, final=False, temporary=False):
        """What to save after ``step``: "full", "weights", "temporary" or None."""
        name = self.milestones.get(step)
        if final or (name and (self.full_milestones is None or name in self.full_milestones)):
            return "full"
        if name:
            return "weights"
        if self.every and step % self.every == 0:
            return self.every_kind
        return "temporary" if temporary else None

    def temporary_due(self, now=None):
        """Wall time since the last full-state save reached ``interval_minutes`` (rank-local)."""
        return self.interval > 0 and (time.time() if now is None else now) - self.last_full >= self.interval

    def save(self, step, trainer_state, kind="full", sync=False, prune=True):
        """Start saving ``step``; at most one save is in flight, finished by ``poll``/``wait``.

        ``sync`` blocks until the checkpoint is committed (preemption); ``prune=False`` keeps
        old checkpoints (no background deletes while the job is being killed).
        """
        start = time.time()
        self.wait()
        path = step_dir(self.directory, step, kind)
        if (path / COMPLETE).exists():
            return
        permanent = step_dir(self.directory, step)
        if kind == "temporary" and (permanent / COMPLETE).exists() and kind_of(permanent) == "full":
            return
        if kind != "weights":
            self.last_full = start
        path.mkdir(parents=True, exist_ok=True)
        rng = {"cpu": torch.get_rng_state(), "world": self.mesh.world}
        if torch.cuda.is_available():
            rng["cuda"] = torch.cuda.get_rng_state()
        torch.save(rng, path / f"rng-{self.mesh.rank}.pt")
        if kind == "weights":
            state, _ = self._flat_state(save=True, optimizer=False)
            state = {k: v.to(self.weights_dtype) if v.is_floating_point() else v for k, v in state.items()}
        else:
            state, _ = self._flat_state(save=True)
        meta = {**trainer_state, "step": step, "kind": kind, "git_sha": self.git_sha, "world": self.mesh.world,
                "parallel": self.mesh.dims.describe(), "milestone": self.milestones.get(step),
                "saved_at": time.time()}
        timing = {"start": start, "prune": prune}
        if sync or not self.async_save:
            dcp.save(state, checkpoint_id=path, process_group=self.group)
            self._finish(path, meta, timing | {"stall": time.time() - start})
            return
        if self.mesh.device.type == "cuda" and kind != "weights":
            # Stage into reused pinned host buffers (training waits for this copy only), then
            # write in the background. "process" writes from a separate process (no GIL
            # contention) but needs /dev/shm for the whole local state; "thread" does not.
            from torch.distributed.checkpoint.staging import DefaultStager, StagingOptions
            from torch.distributed.checkpoint.state_dict_saver import AsyncCheckpointerType

            process = self.async_mode == "process"
            if self.stager is None:
                self.stager = DefaultStager(StagingOptions(use_shared_memory=process, use_async_staging=False))
            future = dcp.async_save(
                state, checkpoint_id=path, async_stager=self.stager, process_group=self.group,
                async_checkpointer_type=AsyncCheckpointerType.PROCESS if process else AsyncCheckpointerType.THREAD)
            future = getattr(future, "upload_completion", future)
        else:  # CPU, or the (small, freshly cast) weights-only state: plain copies, no buffer reuse
            future = dcp.async_save(state, checkpoint_id=path, process_group=self.group)
        self.pending = (future, path, meta, timing | {"stall": time.time() - start})

    def poll(self):
        if self.pending is not None and self.pending[0].done():
            self.wait()

    def wait(self):
        if self.pending is None:
            return
        future, path, meta, timing = self.pending
        self.pending = None
        future.result()
        self._finish(path, meta, timing)

    def _finish(self, path, meta, timing):
        # DCP writes .metadata after gathering every rank's write results, so once the
        # coordinator's save returns, every shard is on disk.
        if not self.mesh.is_main:
            return
        _atomic_write(path / COMPLETE, meta)
        if meta["milestone"]:
            manifest = self.directory / MANIFEST
            entries = json.loads(manifest.read_text())["milestones"] if manifest.exists() else []
            entries = [e for e in entries if e["step"] != meta["step"]]
            entries.append({"name": meta["milestone"], "step": meta["step"], "tokens": meta.get("tokens"),
                            "path": str(path.resolve()), "kind": meta["kind"], "git_sha": meta["git_sha"],
                            "saved_at": meta["saved_at"]})
            _atomic_write(manifest, {"milestones": sorted(entries, key=lambda e: e["step"])})
        self.log("checkpoint", step=meta["step"], kind=meta["kind"], stall_s=round(timing["stall"], 3),
                 write_s=round(time.time() - timing["start"], 3), path=str(path))
        if timing["prune"] and (self.pruner is None or not self.pruner.is_alive()):
            self.pruner = threading.Thread(target=self._prune, daemon=True, name="checkpoint-prune")
            self.pruner.start()

    def prune(self, keep=()):
        """Rank 0: prune in the background now, never touching ``keep``. For trainer startup after
        a resume: save-on-exit skips pruning (``prune=False``), so each restart otherwise leaves
        one more 200 GB temporary checkpoint until the next periodic save (I31)."""
        if self.mesh.is_main and (self.pruner is None or not self.pruner.is_alive()):
            self.pruner = threading.Thread(target=self._prune, args=(keep,), daemon=True, name="checkpoint-prune")
            self.pruner.start()

    def _prune(self, keep=()):
        """Rank 0: rename stale checkpoints aside (so no reader sees them as complete), then delete."""
        regular = [p for p in completed(self.directory)
                   if json.loads((p / COMPLETE).read_text()).get("milestone") is None and kind_of(p) == "full"]
        stale = regular[:-self.keep_last] if self.keep_last > 0 else []
        temporary = completed(self.directory / TEMPORARY)
        stale += temporary[:-self.keep_temporary] if self.keep_temporary > 0 else []
        keep = {Path(k).resolve() for k in keep}
        for old in stale:
            if old.resolve() in keep:
                continue
            try:
                old.rename(old.with_name(f".trash-{old.name}"))
            except OSError:
                continue
        for root in (self.directory, self.directory / TEMPORARY):
            for trash in root.glob(".trash-step_*"):
                shutil.rmtree(trash, ignore_errors=True)

    # -- load ----------------------------------------------------------------

    def load(self, path):
        """Load model and optimizer state in place; returns the trainer state from ``trainer.json``.

        The optimizer state must already exist (``materialize_state``).
        """
        path = Path(path)
        meta = json.loads((path / COMPLETE).read_text())
        state, targets = self._flat_state()
        dcp.load(state, checkpoint_id=path, process_group=self.group)
        # DCP loads in place: plain entries are the live tensors and DTensor entries wrap them
        # as views. Only non-tensor optimizer state needs copying back.
        for full, owner, key in targets:
            owner[key] = type(owner[key])(state[full].item())
        rng = path / f"rng-{self.mesh.rank}.pt"
        if rng.exists():
            saved = torch.load(rng, weights_only=False)
            if saved["world"] == self.mesh.world:
                torch.set_rng_state(saved["cpu"])
                if "cuda" in saved and torch.cuda.is_available():
                    torch.cuda.set_rng_state(saved["cuda"])
        if dist.is_initialized():
            dist.barrier()
        return meta


def _partial_view(tensor):
    storage = tensor.untyped_storage()
    return tensor.storage_offset() != 0 or storage.nbytes() != tensor.numel() * tensor.element_size()


def _atomic_write(path, payload):
    temporary = path.with_suffix(f".tmp{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    temporary.replace(path)
