"""Trainer -> vLLM weight sync over NCCL, without importing vLLM in the trainer.

Protocol: vLLM ``docs/training/weight_transfer/nccl.md`` ("Trainer Without vLLM over HTTP"; example
``examples/rl/rlhf_http_nccl_no_vllm.py``). Every student engine is a single-GPU ``vllm serve`` with
``--weight-transfer-config '{"backend": "nccl"}'`` and ``VLLM_SERVER_DEV_MODE=1``. Trainer rank 0 is
NCCL rank 0 of a private group; engine i is rank 1 + i. Rank 0 creates the ``ncclUniqueId`` (read
back from a private TCPStore), hands it to every engine over HTTP, and broadcasts each tensor.

Per update (``push``), on every trainer rank (gathering FSDP shards is collective):

1. rank 0: ``/pause?mode=keep`` on every engine (requests in flight are frozen, keep their KV and
   continue on the new weights: PipelineRL-style, the rollout log-probs record which weights produced
   each token, and IcePop / TIS in the loss absorbs the lag), ``/start_weight_update``, then
   ``/update_weights`` (names, dtypes, shapes) in the background;
2. every rank: ``full_tensor()`` of each parameter / buffer in a fixed order, converted to the HF
   export layout (split ``w_gate`` / ``w_up``, bf16 except ``router_bias`` FP32); rank 0 packs them into
   ``packed_bytes`` chunks and broadcasts;
3. rank 0: ``/finish_weight_update`` with the version label, ``/reset_prefix_cache``, ``/resume``.

The plugin's ``load_weights`` copies in place, so the engines' CUDA graphs stay valid.
"""

from __future__ import annotations

import base64
import datetime
import threading
from typing import Any, Iterator, Sequence

import requests
import torch
import torch.distributed as dist

from ohara.modules.moe_grouped import split_gate_up
from ohara.pretrain.export import KEEP_FP32, TRANSIENT, _strip


def row_sharded(model) -> dict[str, object]:
    """State-dict key -> ``RowShardedEmbedding`` (the n-gram tables: plain local row shards, not DTensors, O-D9)."""
    from ohara.distributed.utils import RowShardedEmbedding

    out = {}
    for name, module in model.named_modules():
        if isinstance(module, RowShardedEmbedding):
            out[f"{name}.weight" if name else "weight"] = module
    return out


def _gather_rows(module, local: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The full table from every rank's rows (ceil split, the last shard may be short); collective."""
    group = module.group
    world = dist.get_world_size(group) if dist.is_initialized() else 1
    if world == 1:
        return local.detach().to(dtype)
    rows = module.rows_per_rank
    shard = torch.zeros(rows, local.size(1), dtype=dtype, device=local.device)
    shard[: local.size(0)] = local.detach().to(dtype)
    full = torch.empty(rows * world, local.size(1), dtype=dtype, device=local.device)
    dist.all_gather_into_tensor(full, shard, group=group)
    return full[: module.num_embeddings]


def export_entries(model) -> list[tuple[str, str, torch.Size, torch.dtype]]:
    """(training key, export name, shape, dtype) of every tensor to sync, in sync order. A fused
    ``w13`` expert stack becomes two entries (``w_gate`` then ``w_up``) with the same training key.
    Shapes are global (row-sharded tables report ``(num_embeddings, dim)``)."""
    rows = row_sharded(model)
    out = []
    for key, value in model.state_dict().items():
        name = _strip(key)
        if not isinstance(value, torch.Tensor) or name.endswith(TRANSIENT) or name.startswith("mtp."):
            continue
        if not value.is_floating_point():
            dtype = value.dtype
        else:
            dtype = torch.float32 if name.endswith(KEEP_FP32) else torch.bfloat16
        if name.endswith(".w13"):
            gate, up = split_gate_up(torch.empty(value.shape, device="meta"))
            base = name[: -len("w13")]
            out.append((key, base + "w_gate", gate.shape, dtype))
            out.append((key, base + "w_up", up.shape, dtype))
        elif key in rows:
            out.append((key, name, torch.Size((rows[key].num_embeddings, value.shape[1])), dtype))
        else:
            out.append((key, name, value.shape, dtype))
    return out


def _full(value: torch.Tensor) -> torch.Tensor:
    return value.full_tensor() if hasattr(value, "full_tensor") else value


def iter_export_tensors(model, entries) -> Iterator[tuple[str, torch.Tensor]]:
    """Full (gathered) tensors in ``entries`` order; collective on every rank."""
    state = model.state_dict()
    rows = row_sharded(model)
    previous_key, pending = None, None
    for key, name, shape, dtype in entries:
        if key != previous_key:
            full = _gather_rows(rows[key], state[key], dtype) if key in rows else _full(state[key]).detach()
            if tuple(full.shape) != tuple(shape) and not name.endswith((".w_gate", ".w_up")):
                raise RuntimeError(f"weight sync: {name} gathered as {tuple(full.shape)}, expected {tuple(shape)}")
            pending = split_gate_up(full) if name.endswith((".w_gate", ".w_up")) and _strip(key).endswith(".w13") \
                else None
            previous_key = key
        tensor = full if pending is None else pending[0 if name.endswith(".w_gate") else 1]
        yield name, tensor.to(dtype).contiguous()


class WeightSync:
    def __init__(self, model, urls: Sequence[str], *, rank: int, device: torch.device,
                 packed_bytes: int = 1 << 30, store_port: int = 29650, timeout: float = 900.0,
                 pause_mode: str = "abort"):
        """``pause_mode``: ``abort`` (safe: in-flight requests are aborted, the producer re-queues their prompts;
        caches cleared) or ``keep`` (PipelineRL: requests continue on the new weights; needs the plugin's keep-mode
        pause verified)."""
        if pause_mode not in ("abort", "keep"):
            raise ValueError("pause_mode must be abort or keep")
        self.pause_mode = pause_mode
        self.model, self.urls, self.rank, self.device = model, [u.rstrip("/") for u in urls], rank, device
        self.packed_bytes, self.store_port, self.timeout = packed_bytes, store_port, timeout
        self.entries = export_entries(model)
        self.pg = None

    # -- HTTP (rank 0) ------------------------------------------------------------------------

    def _post(self, url: str, path: str, body: dict | None = None, params: dict | None = None) -> Any:
        r = requests.post(url + path, json=body or {}, params=params, timeout=self.timeout)
        if r.status_code == 404 and path == "/reset_prefix_cache":
            return None
        r.raise_for_status()
        return r.json() if r.content else None

    def _post_all(self, path: str, body: dict | None = None, params: dict | None = None) -> list[Any]:
        results, errors = [None] * len(self.urls), []

        def one(i, url):
            try:
                results[i] = self._post(url, path, body if not callable(body) else body(i), params)
            except BaseException as e:  # noqa: BLE001 - re-raised below
                errors.append((url, e))

        threads = [threading.Thread(target=one, args=(i, u)) for i, u in enumerate(self.urls)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise RuntimeError(f"{path} failed on {len(errors)} engines, e.g. {errors[0][0]}: {errors[0][1]}")
        return results

    def _background(self, path: str, body) -> threading.Thread:
        """The HTTP call in a thread; its exception is kept in ``thread.error`` (checked while broadcasting, so an
        engine-side failure fails the push instead of leaving rank 0 in a broadcast nobody receives, O-D9)."""
        def run():
            try:
                self._post_all(path, body)
            except BaseException as e:  # noqa: BLE001 - surfaced by _check
                thread.error = e

        thread = threading.Thread(target=run, daemon=True)
        thread.error = None
        thread.start()
        return thread

    @staticmethod
    def _check(thread) -> None:
        if thread is not None and thread.error is not None:
            raise RuntimeError(f"weight sync failed on the engines: {thread.error}") from thread.error

    # -- NCCL ---------------------------------------------------------------------------------

    def connect(self) -> None:
        """Rank 0 only: build the trainer + engines NCCL group."""
        if self.rank != 0:
            return
        sizes = [requests.get(u + "/get_world_size", timeout=60).json()["world_size"] for u in self.urls]
        offsets = [1 + sum(sizes[:i]) for i in range(len(sizes))]
        world = 1 + sum(sizes)
        store = dist.TCPStore("127.0.0.1", self.store_port, is_master=True, wait_for_workers=False)
        self.pg = dist.ProcessGroupNCCL(store, 0, world, dist.ProcessGroupNCCL.Options())
        connect = threading.Thread(target=self.pg.eager_connect_single_device, args=(self.device,))
        connect.start()
        reader = dist.TCPStore("127.0.0.1", self.store_port, is_master=False)
        reader.wait(["0"], datetime.timedelta(seconds=120))
        unique_id = base64.b64encode(reader.get("0")).decode()
        init = self._background("/init_weight_transfer_engine", lambda i: {"init_info": {
            "nccl_unique_id_b64": unique_id, "rank_offset": offsets[i], "world_size": world, "packed": True,
            "packed_buffer_size_bytes": self.packed_bytes}})
        connect.join()
        self.pg.allreduce([torch.zeros(1, device=self.device)]).wait()  # vLLM's warm-up all-reduce
        init.join()
        self._check(init)
        self._store = (store, reader)

    def _broadcast(self, tensor: torch.Tensor, update=None) -> None:
        import time

        opts = dist.BroadcastOptions()
        opts.rootRank = 0
        work = self.pg.broadcast([tensor], opts)
        deadline = time.time() + self.timeout
        while not work.is_completed():
            self._check(update)
            if time.time() > deadline:
                raise TimeoutError(f"weight sync broadcast stuck for {self.timeout} s")
            time.sleep(0.01)
        work.wait()

    @torch.no_grad()
    def push(self, version: str) -> dict[str, float]:
        """Collective over all trainer ranks. Returns timing (rank 0)."""
        import time

        begin = time.perf_counter()
        update = None
        if self.rank == 0:
            # keep: clear_cache=false keeps the in-flight KV (verified exact by the vLLM agent; the default true
            # preempts and recomputes every running request). abort: caches are cleared anyway.
            self._post_all("/pause", params={"mode": self.pause_mode,
                                             "clear_cache": "true" if self.pause_mode == "abort" else "false"})
            self._post_all("/start_weight_update")
            info = {"names": [e[1] for e in self.entries],
                    "dtype_names": [str(e[3]).removeprefix("torch.") for e in self.entries],
                    "shapes": [list(e[2]) for e in self.entries]}
            update = self._background("/update_weights", {"update_info": info})
        paused = time.perf_counter()
        chunk, size, total = [], 0, 0
        for _, tensor in iter_export_tensors(self.model, self.entries):
            if self.rank != 0:
                continue
            flat = tensor.view(-1).view(torch.uint8)
            chunk.append(flat)
            size += flat.numel()
            total += flat.numel()
            if size > self.packed_bytes:  # vLLM closes a chunk right after the tensor that passes the size
                self._broadcast(torch.cat(chunk), update)
                chunk, size = [], 0
        if self.rank == 0:
            if chunk:
                self._broadcast(torch.cat(chunk), update)
            torch.cuda.synchronize(self.device)
            update.join()
            self._check(update)
            self._post_all("/finish_weight_update", {"weight_version": version})
            self._post_all("/reset_prefix_cache")
            self._post_all("/resume")
        end = time.perf_counter()
        return {"sync/seconds": end - begin, "sync/pause_s": paused - begin, "sync/gbytes": total / 1e9}

    def close(self) -> None:
        if self.pg is not None:
            try:
                self._post_all("/shutdown_weight_transfer_engine")
            finally:
                self.pg.shutdown()
                self.pg = None
