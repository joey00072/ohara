import gc
import copy
import time
import math
from collections import deque
from contextlib import nullcontext
from pathlib import Path
from dataclasses import asdict, is_dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.distributed as dist

from typing import Any, Callable, Mapping, Protocol

from ohara.utils import BetterCycle
from ohara.data_resume import capture_input_state, unwrap_dataloader

from torch.utils.data import DataLoader


class RuntimeEngine(Protocol):
    device: torch.device
    is_global_zero: bool
    data_parallel_world_size: int

    def launch(self) -> None: ...
    def prepare_dataloaders(self, *dataloaders: DataLoader): ...
    def prepare(self, module: nn.Module, *optimizers: optim.Optimizer): ...
    def prepare_optimizers(self, *optimizers: optim.Optimizer): ...
    def to_device(self, value: Any) -> Any: ...
    def autocast_context(self): ...
    def no_backward_sync(self, module: nn.Module, enabled: bool = True): ...
    def backward(self, loss: torch.Tensor) -> None: ...
    def clip_gradients(
        self, model: nn.Module, optimizer: optim.Optimizer, max_norm: float
    ) -> torch.Tensor: ...
    def optimizer_step(self, optimizer: optim.Optimizer) -> bool: ...
    def synchronize(self) -> None: ...
    def save(self, path: str | Path, state: dict[str, Any]) -> None: ...
    def log_dict(self, payload: dict[str, Any], step: int | None = None) -> None: ...


def checked_optimizer_step(
    engine: RuntimeEngine,
    model: nn.Module,
    optimizer: optim.Optimizer,
    *,
    iteration: int,
    loss_is_finite: torch.Tensor,
    grad_clip_norm: float | None,
    apply_router_balancing: Callable[[nn.Module], None] | None,
) -> None:
    """Validate the whole accumulated update, then advance weights and router state."""
    uses_scaler = bool(getattr(engine, "grad_scaling_enabled", False))
    grad_norm = None
    if grad_clip_norm is not None and grad_clip_norm > 0:
        grad_norm = engine.clip_gradients(model, optimizer, max_norm=float(grad_clip_norm))
    elif not uses_scaler:
        # Only the finite status needs to cross ranks. Check each local shard
        # without gathering a full tensor or modifying unclipped gradients.
        from torch.distributed.tensor import DTensor

        gradients = []
        for parameter in model.parameters():
            grad = parameter.grad
            if grad is None:
                continue
            if isinstance(grad, DTensor):
                grad = grad.to_local()
            local = grad.coalesce().values() if grad.is_sparse else grad
            if local.numel():
                gradients.append(local)
        if gradients:
            grad_norm = nn.utils.get_total_norm(gradients, norm_type=math.inf)

    if not uses_scaler:
        if grad_norm is not None:
            loss_is_finite.logical_and_(torch.isfinite(grad_norm))
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(loss_is_finite, op=dist.ReduceOp.MIN)
        Trainer._check_device_condition(
            loss_is_finite,
            f"Non-finite loss or gradient norm detected at iter={iteration}",
        )

    stepped = engine.optimizer_step(optimizer)
    optimizer.zero_grad(set_to_none=True)
    if stepped is False:
        # A skipped GradScaler update must also discard its routing statistics.
        for module in model.modules():
            if callable(getattr(module, "reset_qb_stats", None)):
                module.reset_qb_stats()
    elif apply_router_balancing is not None:
        apply_router_balancing(model)


class Trainer:
    def __init__(
        self,
        engine: RuntimeEngine,
        model: nn.Module,
        optimizer: optim.Optimizer,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        get_lr: Callable[[int], float],
        micro_batch: int,
        max_iters: int,
        eval_iters: int,
        save_ckpt_iters: int,
        get_optimizer_hparams: Callable[[int], Mapping[str, float]] | None = None,
        ignore_index: int = -1,
        push_to_hub: bool = False,
        model_name: str = "",
        log_iter_loss: bool = False,
        iter_loss_window: int = 100,
        print_every: int = 1,
        eval_val_batches: int = 100,
        eval_train_batches: int = 0,
        grad_clip_norm: float | None = None,
        flops_per_token: float | None = None,
        peak_flops: float | None = None,
        timing_warmup_steps: int = 10,
        cudagraph_mark_step_begin: bool = False,
        checkpoint_path: str | Path = "./ckpt/model.pt",
        token_bytes: torch.Tensor | None = None,
        apply_router_balancing: Callable[[nn.Module], None] | None = None,
        loss_chunk_size: int = 0,
    ):
        if micro_batch < 1:
            raise ValueError("micro_batch must be at least 1")
        if max_iters < 1:
            raise ValueError("max_iters must be at least 1")
        if eval_iters < 0 or save_ckpt_iters < 0:
            raise ValueError("eval_iters and save_ckpt_iters cannot be negative")
        if eval_val_batches < 1:
            raise ValueError("eval_val_batches must be at least 1")
        if iter_loss_window < 1:
            raise ValueError("iter_loss_window must be at least 1")
        if loss_chunk_size < 0:
            raise ValueError("loss_chunk_size cannot be negative")
        self.engine = engine
        self.model = model
        self.optimizer = optimizer
        self.train_dataloader = BetterCycle(train_dataloader)
        self.val_dataloader = BetterCycle(val_dataloader)
        self.get_lr = get_lr
        self.get_optimizer_hparams = get_optimizer_hparams
        self.micro_batch = micro_batch
        self.max_iters = max_iters
        self.eval_iters = eval_iters
        self.save_ckpt_iters = save_ckpt_iters
        self.ignore_index = ignore_index
        self.push_to_hub = push_to_hub
        self.model_name = model_name
        self.log_iter_loss = log_iter_loss
        self.iter_loss_window = iter_loss_window
        self.print_every = max(1, int(print_every))
        self.eval_val_batches = max(1, int(eval_val_batches))
        self.eval_train_batches = max(0, int(eval_train_batches))
        self.grad_clip_norm = grad_clip_norm
        self.flops_per_token = flops_per_token
        self.peak_flops = peak_flops
        self.timing_warmup_steps = max(0, int(timing_warmup_steps))
        self.cudagraph_mark_step_begin = cudagraph_mark_step_begin
        self.checkpoint_path = Path(checkpoint_path)
        self.apply_router_balancing = apply_router_balancing
        self.loss_chunk_size = int(loss_chunk_size)
        if token_bytes is not None and token_bytes.ndim != 1:
            raise ValueError("token_bytes must be a one-dimensional vocabulary lookup")
        self.token_bytes = (
            self.engine.to_device(token_bytes) if token_bytes is not None else None
        )
        self.iter_loss_history: deque[float] = deque(maxlen=iter_loss_window)
        self.total_training_time_s: float = 0.0
        self.timed_steps: int = 0
        self.train_batches_consumed: int = 0
        self.train_tokens_seen: int = 0
        self._start_iter = 0
        self._validation_batches: list[tuple[torch.Tensor, torch.Tensor]] = []

        self.tokens_per_iter = 0
        self.world_size = getattr(engine, "data_parallel_world_size", 1)
        self.global_tokens_per_iter = 0

        if self.flops_per_token is None:
            self.flops_per_token = self._infer_flops_per_token()
        if self.peak_flops is None:
            self.peak_flops = self._infer_peak_flops()

    def _maybe_cudagraph_step_begin(self) -> None:
        if not self.cudagraph_mark_step_begin:
            return
        if hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin"):
            torch.compiler.cudagraph_mark_step_begin()

    @staticmethod
    def _is_distributed() -> bool:
        return dist.is_available() and dist.is_initialized()

    def _all_reduce_data_sum(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._is_distributed() and self.world_size > 1:
            dist.all_reduce(
                tensor, op=dist.ReduceOp.SUM,
                group=getattr(self.engine, "data_parallel_group", None),
            )
        return tensor

    def _raw_model(self) -> nn.Module:
        model = self.model
        while True:
            child = getattr(model, "module", None)
            if not isinstance(child, nn.Module):
                child = getattr(model, "_orig_mod", None)
            if not isinstance(child, nn.Module):
                return model
            model = child

    def _infer_flops_per_token(self) -> float | None:
        model = self.model.module if hasattr(self.model, "module") else self.model
        if hasattr(model, "estimate_flops"):
            try:
                return float(model.estimate_flops())
            except Exception:
                pass
        try:
            # Rough training-rule estimate often used for decoder-only models.
            num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            return float(6.0 * num_params)
        except Exception:
            return None

    def _infer_peak_flops(self) -> float | None:
        device = self.engine.device
        if device.type != "cuda" or not torch.cuda.is_available():
            return None

        device_index = device.index if device.index is not None else torch.cuda.current_device()
        name = torch.cuda.get_device_name(device_index).upper()
        # Approximate BF16 tensor FLOPs/s by SKU family.
        peak_map = {
            "H100": 9.89e14,
            "H200": 9.89e14,
            "A100": 3.12e14,
            "A800": 3.12e14,
            "L40": 1.81e14,
            "L40S": 3.62e14,
            "RTX 4090": 1.65e14,
            "RTX 6000 ADA": 1.46e14,
        }
        for key, value in sorted(peak_map.items(), key=lambda item: len(item[0]), reverse=True):
            if key in name:
                return value
        return None

    def _compute_perf_metrics(
        self, idx: int, elapsed_time: float, *, steps: int = 1,
        tokens: int | None = None,
    ) -> tuple[float, float | None, float | None, float | None]:
        tokens_per_sec = (
            self.global_tokens_per_iter * steps if tokens is None else tokens
        ) / max(elapsed_time * steps, 1e-9)

        mfu = None
        if self.flops_per_token and self.peak_flops:
            flops_per_sec = self.flops_per_token * tokens_per_sec
            denom = self.peak_flops * max(1, getattr(self.engine, "world_size", self.world_size))
            if denom > 0:
                mfu = 100.0 * (flops_per_sec / denom)

        if idx - self._start_iter > self.timing_warmup_steps:
            self.total_training_time_s += elapsed_time * steps
            self.timed_steps += steps

        eta_seconds = None
        avg_step = None
        if self.timed_steps > 0:
            avg_step = self.total_training_time_s / self.timed_steps
            eta_seconds = max(self.max_iters - idx, 0) * avg_step

        return tokens_per_sec, mfu, eta_seconds, avg_step

    @staticmethod
    def _check_device_condition(condition: torch.Tensor, message: str) -> None:
        # CUDA checks remain ordered with subsequent optimizer kernels without
        # copying a scalar to the host for every microbatch. CPU errors stay
        # ordinary, catchable exceptions.
        if condition.device.type == "cuda":
            torch._assert_async(condition, message)
        elif not bool(condition):
            raise RuntimeError(message)

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader, num_batches: int) -> dict[str, float]:
        source = dataloader.iterable if isinstance(dataloader, BetterCycle) else dataloader
        # Evaluation already moves each batch to the device. Iterating the
        # engine wrapper here would also advance the training sampler epoch.
        source = unwrap_dataloader(source)
        if isinstance(source, DataLoader) and source.persistent_workers:
            # DataLoader.__iter__ resets its cached worker iterator in place.
            source = copy.copy(source)
            source._iterator = None
        generators = {
            gen: gen.get_state()
            for obj in (source, getattr(source, "sampler", None))
            if isinstance(gen := getattr(obj, "generator", None), torch.Generator)
        }
        dataset = getattr(source, "dataset", None)
        save_state = getattr(dataset, "state_dict", None)
        load_state = getattr(dataset, "load_state_dict", None)
        state = None
        if callable(save_state) and callable(load_state):
            try:
                state = copy.deepcopy(save_state())
            except ValueError:
                # Some streaming sources support ordinary iteration but cannot
                # expose a resumable cursor. Their fresh evaluation iterator is
                # still valid; checkpoint capture records the limitation.
                pass
        was_training = self.model.training
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
        try:
            return self._evaluate(source, num_batches, is_validation=dataloader is self.val_dataloader)
        finally:
            for generator, rng_state in generators.items():
                generator.set_state(rng_state)
            if state is not None:
                load_state(state)
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            self.model.train(was_training)

    def _evaluate(
        self, source: DataLoader, num_batches: int, *, is_validation: bool
    ) -> dict[str, float]:
        was_training = self.model.training
        self.model.eval()

        requested_batches = max(1, int(num_batches))
        use_cache = is_validation and len(self._validation_batches) >= requested_batches
        if use_cache:
            evaluation_iterator = iter(self._validation_batches[:requested_batches])
        else:
            # Do not advance persistent data iterators during evaluation. The
            # validation prefix is cached after tokenization/device transfer so
            # later evaluations are comparable and require no network access.
            evaluation_iterator = BetterCycle(source)
            if is_validation:
                self._validation_batches = [
                    self.engine.to_device(next(evaluation_iterator))
                    for _ in range(requested_batches)
                ]
                evaluation_iterator.close()
                gc.collect()
                evaluation_iterator = iter(self._validation_batches)

        total_loss = torch.zeros((), device=self.engine.device, dtype=torch.float64)
        total_tokens = torch.zeros((), device=self.engine.device, dtype=torch.float64)
        total_correct = torch.zeros((), device=self.engine.device, dtype=torch.float64)
        total_bpb_nats = torch.zeros((), device=self.engine.device, dtype=torch.float64)
        total_bytes = torch.zeros((), device=self.engine.device, dtype=torch.float64)

        for _ in range(requested_batches):
            batch = self.engine.to_device(next(evaluation_iterator))
            data, target = batch[:2]
            model_kwargs = {"padding_mask": batch[2]} if len(batch) == 3 else {}
            self._maybe_cudagraph_step_begin()
            flat_target = target.reshape(-1)
            valid = flat_target != self.ignore_index
            valid_count = valid.sum()

            with self.engine.autocast_context():
                if self.loss_chunk_size:
                    loss_sum, token_losses, preds = self.model(
                        data,
                        targets=target,
                        loss_chunk_size=self.loss_chunk_size,
                        ignore_index=self.ignore_index,
                        return_loss_details=True,
                        **model_kwargs,
                    )
                    config = getattr(self._raw_model(), "config", None)
                    batch_vocab_size = getattr(config, "vocab_size", None)
                else:
                    logits: torch.Tensor = self.model(data, **model_kwargs)
                    # Match nanochat: reduced-precision model compute, FP32 loss math.
                    flat_logits = logits.float().reshape(-1, logits.size(-1))
                    token_losses = F.cross_entropy(
                        flat_logits,
                        flat_target,
                        ignore_index=self.ignore_index,
                        reduction="none",
                    )
                    loss_sum = token_losses.sum()
                    preds = flat_logits.argmax(dim=-1)
                    batch_vocab_size = flat_logits.size(-1)
            correct = (preds.eq(flat_target) & valid).sum()

            if self.token_bytes is not None:
                if (
                    batch_vocab_size is not None
                    and self.token_bytes.numel() < batch_vocab_size
                ):
                    raise ValueError("token_bytes is smaller than the model vocabulary")
                safe_target = torch.where(valid, flat_target, torch.zeros_like(flat_target))
                byte_counts = self.token_bytes[safe_target]
                count_for_bpb = valid & byte_counts.gt(0)
                total_bpb_nats += token_losses[count_for_bpb].sum()
                total_bytes += byte_counts[count_for_bpb].sum()

            total_loss += loss_sum
            total_tokens += valid_count
            total_correct += correct

        if isinstance(evaluation_iterator, BetterCycle):
            # In particular, release remote validation streams before opening
            # the training stream. Some Arrow/fsspec versions cannot finalize
            # two live remote Parquet readers safely at interpreter shutdown.
            evaluation_iterator.close()
            gc.collect()

        # Tensor-parallel ranks score identical targets. Only data-parallel
        # ranks contribute distinct examples to the validation totals.
        totals = self._all_reduce_data_sum(torch.stack((
            total_loss, total_tokens, total_correct, total_bpb_nats, total_bytes,
        )))
        total_loss, total_tokens, total_correct, total_bpb_nats, total_bytes = totals.unbind()

        tokens = float(total_tokens.item())
        if tokens <= 0:
            if was_training:
                self.model.train()
            raise RuntimeError("evaluation produced no valid target tokens")
        mean_loss = float((total_loss / tokens).item())
        ppl = float(math.exp(mean_loss))
        bits_per_token = float(mean_loss / math.log(2))
        accuracy = float((total_correct / tokens).item())

        if was_training:
            self.model.train()

        metrics = {
            "loss": mean_loss,
            "ppl": ppl,
            "bits_per_token": bits_per_token,
            "accuracy": accuracy,
            "tokens": float(total_tokens.item()),
        }
        bytes_count = float(total_bytes.item())
        if self.token_bytes is not None:
            metrics["bpb"] = (
                float(total_bpb_nats.item()) / (math.log(2) * bytes_count)
                if bytes_count > 0
                else float("inf")
            )
            metrics["bytes"] = bytes_count
        return metrics

    @torch.no_grad()
    def calculate_loss(self, dataloader: DataLoader, num_batches: int) -> torch.Tensor:
        metrics = self.evaluate(dataloader, num_batches)
        return torch.tensor(metrics["loss"], device=self.engine.device)

    def log_function(
        self,
        idx: int,
        lr: float,
        elapsed_time: float,
        train_step_loss: float | None = None,
        tokens_per_sec: float | None = None,
        mfu: float | None = None,
        eta_seconds: float | None = None,
    ) -> None:
        train_eval = (
            self.evaluate(self.train_dataloader, self.eval_train_batches)
            if self.eval_train_batches > 0
            else None
        )
        val_eval = self.evaluate(self.val_dataloader, self.eval_val_batches)

        message_parts = [
            f"iter: {idx}",
            f"val_loss: {val_eval['loss']:.4f}",
            f"val_ppl: {val_eval['ppl']:.2f}",
            f"val_bits/token: {val_eval['bits_per_token']:.4f}",
            f"val_acc: {val_eval['accuracy']:.4f}",
        ]
        if "bpb" in val_eval:
            message_parts.insert(4, f"val_bpb: {val_eval['bpb']:.4f}")
        if train_eval is not None:
            message_parts.insert(1, f"train_loss: {train_eval['loss']:.4f}")
            message_parts.insert(2, f"train_ppl: {train_eval['ppl']:.2f}")
        message_parts.extend([f"lr: {lr:e}", f"time: {elapsed_time:.4f}s"])
        if tokens_per_sec is not None:
            message_parts.append(f"tok/s: {tokens_per_sec:,.0f}")
        if mfu is not None:
            message_parts.append(f"mfu: {mfu:.2f}%")
        if eta_seconds is not None:
            message_parts.append(f"eta: {eta_seconds / 60.0:.1f}m")
        if self.engine.is_global_zero:
            print(" | ".join(message_parts))

        logs: dict[str, float] = {
            "validation_loss": val_eval["loss"],
            "validation_ppl": val_eval["ppl"],
            "validation_bits_per_token": val_eval["bits_per_token"],
            "validation_accuracy": val_eval["accuracy"],
            "iter": idx,
            "tokens": self.train_tokens_seen,
            "lr": lr,
            "time": elapsed_time,
            "total_training_time_s": self.total_training_time_s,
        }
        if "bpb" in val_eval:
            logs["validation_bpb"] = val_eval["bpb"]
        if train_eval is not None:
            logs.update(
                {
                    "training_eval_loss": train_eval["loss"],
                    "training_eval_ppl": train_eval["ppl"],
                    "training_eval_bits_per_token": train_eval["bits_per_token"],
                    "training_eval_accuracy": train_eval["accuracy"],
                }
            )
        if train_step_loss is not None:
            logs["training_step_loss"] = float(train_step_loss)
        if tokens_per_sec is not None:
            logs["tokens_per_sec"] = float(tokens_per_sec)
        if mfu is not None:
            logs["mfu"] = float(mfu)
        if eta_seconds is not None:
            logs["eta_seconds"] = float(eta_seconds)

        try:
            self.engine.log_dict(logs, step=idx)
        except Exception as e:
            print(f"Error logging: {e}")

    def train(self, start_iter: int = 0):
        self.engine.launch()
        if not 0 <= start_iter <= self.max_iters:
            raise ValueError("start_iter must be between 0 and max_iters")

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        self._start_iter = start_iter
        self.total_training_time_s = 0.0
        self.timed_steps = 0
        uses_scaler = bool(getattr(self.engine, "grad_scaling_enabled", False))
        window_steps = 0
        total_seen = torch.tensor(self.train_tokens_seen, dtype=torch.int64, device=self.engine.device)
        window_tokens_tensor = torch.zeros_like(total_seen)
        cuda_timing = self.engine.device.type == "cuda"
        timing_stream = torch.cuda.current_stream(self.engine.device) if cuda_timing else None
        timing_start = torch.cuda.Event(enable_timing=True) if cuda_timing else None
        timing_end = torch.cuda.Event(enable_timing=True) if cuda_timing else None

        idx: int = start_iter
        while True:
            if idx >= self.max_iters:
                break
            idx += 1
            evaluate_step = self.eval_iters > 0 and (
                idx % self.eval_iters == 0 or idx == self.max_iters
            )
            checkpoint_step = self.save_ckpt_iters > 0 and (
                idx % self.save_ckpt_iters == 0 or idx == self.max_iters
            )
            observe_step = (
                idx % self.print_every == 0 or self.log_iter_loss
                or evaluate_step or checkpoint_step or idx == self.max_iters
                or idx - start_iter == self.timing_warmup_steps
            )
            if window_steps == 0:
                start_time = time.perf_counter()
                if timing_start is not None:
                    timing_start.record(timing_stream)
            window_steps += 1

            lr = self.get_lr(idx)
            if not math.isfinite(lr) or lr < 0:
                raise RuntimeError(f"invalid learning rate at iter={idx}: {lr}")
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr * float(param_group.get("lr_scale", 1.0))
            if self.get_optimizer_hparams is not None:
                optimizer_hparams = self.get_optimizer_hparams(idx)
                unknown = set(optimizer_hparams) - {"momentum", "weight_decay"}
                if unknown:
                    raise ValueError(
                        "unknown scheduled optimizer hyperparameters: "
                        + ", ".join(sorted(unknown))
                    )
                for param_group in self.optimizer.param_groups:
                    if param_group.get("kind") != "muon":
                        continue
                    if "momentum" in optimizer_hparams:
                        param_group["momentum"] = float(optimizer_hparams["momentum"])
                    if "weight_decay" in optimizer_hparams:
                        param_group["weight_decay"] = float(
                            optimizer_hparams["weight_decay"]
                        )

            accumulated_batches = [
                self.engine.to_device(next(self.train_dataloader))
                for _ in range(self.micro_batch)
            ]
            self.train_batches_consumed += self.micro_batch
            self.tokens_per_iter = sum(batch[0].numel() for batch in accumulated_batches)
            local_valid_tokens = sum(
                (batch[1] != self.ignore_index).sum()
                for batch in accumulated_batches
            )
            counts = self._all_reduce_data_sum(torch.stack((
                local_valid_tokens,
                local_valid_tokens.new_tensor(self.tokens_per_iter),
            )))
            total_valid_tokens = counts[0]
            total_seen.add_(counts[1])
            window_tokens_tensor.add_(counts[1])
            self._check_device_condition(
                total_valid_tokens > 0,
                f"training batch at iter={idx} has no valid target tokens",
            )

            accumulated_loss_sum = torch.zeros(
                (), device=self.engine.device, dtype=torch.float32
            )
            loss_is_finite = torch.ones((), device=self.engine.device, dtype=torch.int32)
            for micro_step, batch in enumerate(accumulated_batches):
                data, target = batch[:2]
                model_kwargs = {"padding_mask": batch[2]} if len(batch) == 3 else {}
                sync_context = (
                    self.engine.no_backward_sync(
                        self.model, enabled=micro_step < self.micro_batch - 1
                    )
                    if self.micro_batch > 1
                    else nullcontext()
                )
                with sync_context:
                    self._maybe_cudagraph_step_begin()
                    with self.engine.autocast_context():
                        if self.loss_chunk_size:
                            loss_sum = self.model(
                                data,
                                targets=target,
                                loss_chunk_size=self.loss_chunk_size,
                                ignore_index=self.ignore_index,
                                **model_kwargs,
                            )
                        else:
                            logits: torch.Tensor = self.model(data, **model_kwargs)
                            loss_sum = F.cross_entropy(
                                logits.float().reshape(-1, logits.size(-1)),
                                target.reshape(-1),
                                ignore_index=self.ignore_index,
                                reduction="sum",
                            )
                            del logits
                    if not uses_scaler:
                        loss_is_finite.logical_and_(torch.isfinite(loss_sum.detach()))
                    if observe_step:
                        accumulated_loss_sum += loss_sum.detach()
                    self.engine.backward(loss_sum * self.world_size / total_valid_tokens)

            checked_optimizer_step(
                self.engine, self.model, self.optimizer,
                iteration=idx, loss_is_finite=loss_is_finite,
                grad_clip_norm=self.grad_clip_norm,
                apply_router_balancing=self.apply_router_balancing,
            )

            if not observe_step:
                continue
            step_loss_tensor = self._all_reduce_data_sum(accumulated_loss_sum) / total_valid_tokens
            if timing_end is not None:
                timing_end.record(timing_stream)
                timing_end.synchronize()
                elapsed_time = timing_start.elapsed_time(timing_end) / (1000 * window_steps)
            else:
                elapsed_time = (time.perf_counter() - start_time) / window_steps
            step_loss = float(step_loss_tensor)
            self.train_tokens_seen = int(total_seen)
            self.global_tokens_per_iter = int(counts[1])
            tokens_per_sec, mfu, eta_seconds, _ = self._compute_perf_metrics(
                idx, elapsed_time, steps=window_steps, tokens=int(window_tokens_tensor),
            )
            window_steps = 0
            window_tokens_tensor.zero_()
            if idx % self.print_every == 0 and self.engine.is_global_zero:
                base_msg = (
                    f"iter: {idx} | loss: {step_loss:.4f} | lr: {lr:e} | time: {elapsed_time:.4f}s "
                    f"| tok/s: {tokens_per_sec:,.2f}"
                )
                if mfu is not None:
                    base_msg += f" | mfu: {mfu:.2f}%"
                if eta_seconds is not None:
                    base_msg += f" | eta: {eta_seconds / 60.0:.1f}m"
                print(base_msg)

            if self.log_iter_loss:
                self.iter_loss_history.append(step_loss)
                iter_loss_avg = sum(self.iter_loss_history) / len(self.iter_loss_history)
                try:
                    self.engine.log_dict(
                        {
                            "train_iter_loss": step_loss,
                            "train_iter_loss_100": iter_loss_avg,
                            "iter": idx,
                            "tokens": self.train_tokens_seen,
                            "lr": lr,
                            "time": elapsed_time,
                            "tokens_per_sec": tokens_per_sec,
                            "total_training_time_s": self.total_training_time_s,
                        },
                        step=idx,
                    )
                except Exception as e:
                    print(f"Error logging iter loss: {e}")

            if evaluate_step:
                self.model.eval()
                self.log_function(
                    idx=idx,
                    lr=lr,
                    elapsed_time=elapsed_time,
                    train_step_loss=step_loss,
                    tokens_per_sec=tokens_per_sec,
                    mfu=mfu,
                    eta_seconds=eta_seconds,
                )
                self.model.train()

            if checkpoint_step:
                state = {
                    "model": self._raw_model().state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "idx": idx,
                    "lr": lr,
                    "train_step_loss": step_loss,
                    "gradient_accumulation_steps": self.micro_batch,
                    "train_batches_consumed": self.train_batches_consumed,
                    "train_tokens_seen": self.train_tokens_seen,
                    "torch_rng_state": torch.get_rng_state(),
                }
                model_config = getattr(self._raw_model(), "config", None)
                if model_config is not None:
                    state["model_config"] = (
                        asdict(model_config) if is_dataclass(model_config) else vars(model_config)
                    )
                if torch.cuda.is_available():
                    state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
                input_state = capture_input_state(
                    self.train_dataloader.iterable,
                    gradient_accumulation_steps=self.micro_batch,
                    data_rank=getattr(self.engine, "data_parallel_rank", 0),
                    data_world_size=self.world_size,
                )
                if self._is_distributed():
                    local_rng = {"torch_rng_state": state["torch_rng_state"]}
                    if "cuda_rng_state_all" in state:
                        local_rng["cuda_rng_state_all"] = state["cuda_rng_state_all"]
                    rng_states = [None] * dist.get_world_size()
                    dist.all_gather_object(rng_states, local_rng)
                    state["rng_states"] = rng_states
                    input_states = [None] * dist.get_world_size()
                    dist.all_gather_object(input_states, input_state)
                    state["input_states"] = input_states
                else:
                    state["input_states"] = [input_state]
                self.engine.save(self.checkpoint_path, state)
                if model_config is not None:
                    model_config.ckpt_iter = idx
                if self.push_to_hub and self.engine.is_global_zero:
                    self._raw_model().push_to_hub(
                        self.model_name, commit_message=f"checkpoint iter: {idx}"
                    )

        self.close()

    def close(self) -> None:
        """Release streaming iterators before Python begins interpreter shutdown."""
        self.train_dataloader.close()
        self.val_dataloader.close()
        gc.collect()
