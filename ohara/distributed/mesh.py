"""Named parallel dimensions, their validation, auto-fit to the world size, and process groups.

World layout (torchtitan order, ``tp`` innermost so a TP group is the fastest-varying ranks)::

    rank = ((r_replicate * dp_shard + r_shard) * cp + r_cp) * tp + r_tp

- ``dp_replicate`` x ``dp_shard`` ranks read different sequences; ``cp`` ranks hold shards of
  the same sequences; ``tp`` ranks see the same tokens. "Data ranks" = every rank of one TP
  index: they hold distinct tokens, so losses, router statistics and gradients average there.
- Dense parameters: FSDP2 over ``dp_shard x cp`` and replicated over ``dp_replicate`` (HSDP),
  or plain DDP over every data rank (``dense="replicate"``); TP shards them over ``tp``.
- Routed experts: ``ep`` is folded into ``dp_shard x cp`` (block index b = r_shard * cp + r_cp,
  EP rank b % ep, expert-FSDP rank b // ep), so an EP group is ``ep`` consecutive data ranks
  and EP never needs its own GPUs. Experts are replicated over ``tp``.
- N-gram rows are split over the whole world.

One of the sizes may be -1 and is filled from the world size (``ParallelConfig.fit``).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, fields, replace
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

DIMS = ("dp_replicate", "dp_shard", "cp", "tp")


@dataclass(frozen=True)
class ParallelConfig:
    dp_replicate: int = 1
    dp_shard: int = -1
    cp: int = 1
    tp: int = 1
    ep: int = 1
    # How dense parameters use the data ranks: "fsdp" (FSDP2/HSDP) or "replicate" (DDP).
    dense: str = "replicate"
    # Routed experts over the data ranks left after EP: "replicate" or "fsdp".
    experts: str = "replicate"
    # Options (no effect on the mesh).
    ep_backend: str = "all_to_all"  # or an ohara.distributed.comm backend: nccl, symm, hybridep
    fsdp_param_dtype: str = "fp32"  # "bf16": attention and routed-expert units all-gather BF16
    fsdp_reduce_dtype: str = "fp32"
    reshard_after_forward: bool = True  # False: keep every FSDP unit unsharded for a whole step
    # "fsdp2": torch FSDP2 units. "step": ohara.distributed.zero (sharded masters, plain unsharded
    # weights for the whole step, per-bucket reduce-scatter; dense = experts = fsdp, ep = tp = 1).
    fsdp_impl: str = "fsdp2"
    ddp_bucket_mb: int = 100
    init_device: str | None = None  # build the full model here before sharding (default: GPU)

    def fit(self, world):
        """Fill a -1 size from ``world`` and validate; returns a new ``ParallelConfig``."""
        sizes = {name: getattr(self, name) for name in DIMS}
        free = [name for name, size in sizes.items() if size == -1]
        if len(free) > 1:
            raise ValueError(f"at most one of {DIMS} may be -1, got {free}")
        known = math.prod(size for size in sizes.values() if size != -1)
        if free:
            if world % known:
                raise ValueError(f"world {world} is not divisible by {known} ({sizes})")
            sizes[free[0]] = world // known
        dims = replace(self, **sizes)
        dims.validate(world)
        return dims

    def validate(self, world):
        sizes = [getattr(self, name) for name in DIMS]
        if any(size < 1 for size in sizes) or self.ep < 1:
            raise ValueError(f"parallel sizes must be positive: {self}")
        if math.prod(sizes) != world:
            raise ValueError(f"{' x '.join(map(str, sizes))} = {math.prod(sizes)} ranks != world {world}")
        if (self.dp_shard * self.cp) % self.ep:
            raise ValueError(f"ep={self.ep} must divide dp_shard x cp = {self.dp_shard * self.cp}")
        if self.dense not in ("fsdp", "replicate") or self.experts not in ("fsdp", "replicate"):
            raise ValueError("dense and experts are 'fsdp' or 'replicate'")
        if self.fsdp_impl not in ("fsdp2", "step"):
            raise ValueError(f"fsdp_impl is 'fsdp2' or 'step', got {self.fsdp_impl!r}")
        if self.fsdp_impl == "step" and (self.dense, self.experts) != ("fsdp", "fsdp"):
            raise ValueError("fsdp_impl='step' shards dense parameters and experts: set dense = experts = 'fsdp'")
        if self.tp > 1 and self.dense != "fsdp":
            raise ValueError("tensor parallelism composes with FSDP2: set dense='fsdp' (dp_shard may be 1)")

    @property
    def data(self):
        """Ranks with distinct tokens (one TP index)."""
        return self.dp_replicate * self.dp_shard * self.cp

    @property
    def batch(self):
        """Ranks reading distinct sequences."""
        return self.dp_replicate * self.dp_shard

    @property
    def expert_shard(self):
        """Expert-FSDP size: data ranks per (replica, EP rank) after folding EP into dp_shard x cp."""
        return self.dp_shard * self.cp // self.ep

    def describe(self):
        return {f.name: getattr(self, f.name) for f in fields(self)}


class Mesh:
    """Device meshes and process groups for one ``ParallelConfig`` on the current world.

    Several root meshes view the same ranks: ``mesh`` (dp_replicate, dp_shard, cp, tp) for
    coordinates and CP; ``dense_mesh`` (dp_replicate, fsdp, tp) for FSDP2 + TP, which need one
    root; ``expert_mesh`` (dp_replicate, efsdp, ep, tp) for experts.
    """

    def __init__(self, dims: ParallelConfig, device: torch.device):
        self.world, self.rank = dist.get_world_size(), dist.get_rank()
        self.dims = dims = dims.fit(self.world)
        self.device = device
        kind = device.type
        ranks = torch.arange(self.world).view(dims.dp_replicate, dims.dp_shard, dims.cp, dims.tp)
        self.mesh = DeviceMesh(kind, ranks, mesh_dim_names=DIMS)
        self.dense_mesh = DeviceMesh(kind, ranks.reshape(dims.dp_replicate, -1, dims.tp),
                                     mesh_dim_names=("dp_replicate", "fsdp", "tp"))
        self.data_mesh = DeviceMesh(kind, ranks.reshape(-1, dims.tp), mesh_dim_names=("data", "tp"))
        experts = ranks.reshape(dims.dp_replicate, dims.expert_shard, dims.ep, dims.tp)
        self.expert_mesh = DeviceMesh(kind, experts, mesh_dim_names=("dp_replicate", "efsdp", "ep", "tp"))
        # The same ranks with ep outside efsdp: Shard(0) over (ep, efsdp) is then the expert
        # order "EP block, then FSDP chunk within it", which is how experts are split.
        self.expert_checkpoint_mesh = DeviceMesh(
            kind, experts.transpose(1, 2), mesh_dim_names=("dp_replicate", "ep", "efsdp", "tp"))
        self.replica_mesh = DeviceMesh(kind, experts.reshape(-1, dims.ep, dims.tp),
                                       mesh_dim_names=("replica", "ep", "tp"))
        self.world_mesh = DeviceMesh(kind, torch.arange(self.world), mesh_dim_names=("world",))
        self.coordinate = dict(zip(DIMS, self.mesh.get_coordinate()))
        block = self.coordinate["dp_shard"] * dims.cp + self.coordinate["cp"]
        self.ep_rank, self.expert_shard_rank = block % dims.ep, block // dims.ep

    def __getattr__(self, name):
        # Sizes as attributes: mesh.ep, mesh.tp, ...
        dims = self.__dict__.get("dims")
        if dims is not None and hasattr(dims, name):
            return getattr(dims, name)
        raise AttributeError(name)

    @property
    def data_group(self):
        """Ranks with distinct tokens: losses, router statistics and gradients average here."""
        return self.data_mesh.get_group("data")

    @property
    def tp_group(self):
        return self.data_mesh.get_group("tp")

    @property
    def tp_mesh(self):
        return self.dense_mesh["tp"]

    @property
    def cp_group(self):
        return self.mesh.get_group("cp")

    @property
    def ep_group(self):
        return self.expert_mesh.get_group("ep")

    @property
    def expert_replica_group(self):
        """Data ranks holding the same expert shard (same EP rank and TP index)."""
        return self.replica_mesh.get_group("replica")

    @property
    def world_group(self):
        return self.world_mesh.get_group()

    def fsdp_mesh(self, experts=False):
        """FSDP2 mesh: the 1-D shard mesh, or (dp_replicate, shard) for HSDP."""
        mesh, shard = (self.expert_mesh, "efsdp") if experts else (self.dense_mesh, "fsdp")
        return mesh["dp_replicate", shard] if self.dims.dp_replicate > 1 else mesh[shard]

    @property
    def batch_rank(self):
        """Index of this rank's sequences among the ``dims.batch`` sequence readers."""
        return self.coordinate["dp_replicate"] * self.dims.dp_shard + self.coordinate["dp_shard"]

    @property
    def is_main(self):
        return self.rank == 0


def init_distributed(dims: ParallelConfig, *, timeout_minutes=30):
    """Initialize the default process group from torchrun's environment and build the mesh.

    A single process without torchrun variables gets a one-rank gloo/nccl group, so every
    entry point runs the same code on one GPU.
    """
    cuda = torch.cuda.is_available()
    if cuda:
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        # Per-job port: two single-process jobs on one node must not share a rendezvous.
        os.environ.setdefault("MASTER_PORT", str(29511 + int(os.environ.get("SLURM_JOB_ID", 0)) % 10000))
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")
        # Async DCP stages and gathers on CPU, so CUDA runs need a gloo backend too.
        dist.init_process_group("cpu:gloo,cuda:nccl" if cuda else "gloo",
                                timeout=timedelta(minutes=timeout_minutes),
                                device_id=device if cuda else None)
    return Mesh(dims, device)
