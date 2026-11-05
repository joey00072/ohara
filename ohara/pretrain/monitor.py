"""Training observability: W&B logging, model probes, training-health and GPU-health checks.

    monitor = Monitor(MonitorConfig(project="ohara-pretrain", group=run, rank=rank))
    health = HealthChecker(HealthConfig())
    ...
    metrics = {"loss": loss, "grad_norm": norm, **grad_norms(groups), **moe_load_stats(model)}
    metrics = reduce_metrics(metrics, maxima=("grad_norm",))   # identical on every rank
    for event in health.check(step, metrics):                  # identical decisions on every rank
        ...                                                    # skip_step / rollback / alert / stop
    monitor.log_step(step, metrics)                            # rank 0 writes W&B + JSONL

Metric names (``/`` groups them in W&B): ``loss``, ``grad_norm``, ``grad_norm/<group>``,
``update_ratio/<group>``, ``param_rms/<group>``, ``attn_max_logit/L<i>``,
``router_entropy/L<i>``, ``moe_max_load/L<i>``, ``moe_dead/L<i>``, ``mixer_gate_mean/L<i>``,
``perf/{tokens_per_s,mfu,step_s,data_s,fwd_bwd_s,optim_s,comm_s}``, ``mem/{alloc_gb,peak_gb}``,
``data/{tokens,epoch,position}``, ``lr``, ``time/step_max_s``/``time/slowest_rank``.
GPU health comes from one sidecar per node (scripts/monitor/gpu_health.py) that writes
``<dir>/<host>.jsonl``; ``read_gpu_health`` turns those files into metrics and events.
"""

from __future__ import annotations

import collections
import enum
import json
import math
import os
import socket
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

# -- metric plumbing --------------------------------------------------------------------------


def flatten(metrics, prefix=""):
    """``{"a": {"b": 1}}`` -> ``{"a/b": 1}``."""
    flat = {}
    for key, value in metrics.items():
        name = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(flatten(value, name))
        else:
            flat[name] = value
    return flat


def to_floats(metrics):
    """Flatten and convert to Python floats with one device sync per device."""
    flat = flatten(metrics)
    tensors = collections.defaultdict(list)
    out = {}
    for key, value in flat.items():
        if isinstance(value, torch.Tensor):
            tensors[value.device].append((key, value.detach().float().mean()))
        elif isinstance(value, (int, float, bool)):
            out[key] = float(value)
    for items in tensors.values():
        values = torch.stack([v for _, v in items]).tolist()
        out.update({key: value for (key, _), value in zip(items, values)})
    return out


def _distributed(group=None):
    return dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1


def reduce_metrics(metrics, group=None, maxima=()):
    """Average scalar metrics across ranks (max for keys starting with any of ``maxima``).

    Returns floats, identical on every rank, so health decisions agree. At most two all-reduces.
    """
    flat = to_floats(metrics)
    if not _distributed(group):
        return flat
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else "cpu"
    world = dist.get_world_size(group)
    for is_max in (False, True):
        keys = sorted(k for k in flat if (bool(maxima) and k.startswith(tuple(maxima))) == is_max)
        if not keys:
            continue
        values = torch.tensor([flat[k] for k in keys], device=device, dtype=torch.float64)
        dist.all_reduce(values, op=dist.ReduceOp.MAX if is_max else dist.ReduceOp.SUM, group=group)
        if not is_max:
            values /= world
        flat.update(zip(keys, values.tolist()))
    return flat


def rank_values(value, group=None):
    """All-gather one float per rank (e.g. step time); a list of length world size."""
    if not _distributed(group):
        return [float(value)]
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else "cpu"
    local = torch.tensor([float(value)], device=device, dtype=torch.float64)
    out = torch.empty(dist.get_world_size(group), device=device, dtype=torch.float64)
    dist.all_gather_into_tensor(out, local, group=group)
    return out.tolist()


class StragglerDetector:
    """Flags ranks whose step time exceeds ``threshold`` x the median for ``patience`` log steps."""

    def __init__(self, threshold=1.15, patience=3):
        self.threshold, self.patience = threshold, patience
        self.strikes = collections.Counter()

    def update(self, step_times):
        median = sorted(step_times)[(len(step_times) - 1) // 2]  # Lower median: 2 ranks still compare.
        slow = {r for r, t in enumerate(step_times) if median > 0 and t > self.threshold * median}
        self.strikes = collections.Counter({r: self.strikes[r] + 1 for r in slow})
        stragglers = sorted(r for r, n in self.strikes.items() if n >= self.patience)
        metrics = {"time/step_max_s": max(step_times), "time/step_median_s": median,
                   "time/slowest_rank": max(range(len(step_times)), key=step_times.__getitem__),
                   "time/stragglers": len(stragglers)}
        return stragglers, metrics


# -- training-side measurements ---------------------------------------------------------------


@torch.no_grad()
def grad_norms(groups, reduce_groups=None):
    """``{"grad_norm/<name>": tensor}`` per parameter group, without a host sync.

    ``reduce_groups[name]`` is a process group whose ranks hold disjoint shards of that group
    (e.g. the EP group for routed experts); their squared norms are summed across it.
    """
    out = {}
    for name, params in groups.items():
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            continue
        grads = [g.to_local() if hasattr(g, "to_local") else g for g in grads]
        square = torch.stack([n.float() for n in torch._foreach_norm(grads)]).square().sum()
        group = (reduce_groups or {}).get(name)
        if group is not None and _distributed(group):
            dist.all_reduce(square, group=group)
        out[f"grad_norm/{name}"] = square.sqrt()
    return out


class UpdateTracker:
    """Update-to-parameter RMS ratio per group: call ``before()`` ahead of ``optimizer.step()``
    and ``after()`` once it is done, only on log steps (it clones the tracked tensors).

    ``sample`` caps how many tensors per group are tracked, to bound the extra memory.
    """

    def __init__(self, groups, sample=16):
        self.groups = {name: list(params)[:sample] for name, params in groups.items()}
        self.saved = None

    @torch.no_grad()
    def before(self):
        self.saved = {name: [p.detach().clone() for p in params] for name, params in self.groups.items()}

    @torch.no_grad()
    def after(self):
        out = {}
        for name, params in self.groups.items():
            if not params:
                continue
            delta = torch.stack([(p - s).float().norm() for p, s in zip(params, self.saved[name])])
            norm = torch.stack([s.float().norm() for s in self.saved[name]])
            count = sum(p.numel() for p in params)
            out[f"update_ratio/{name}"] = delta.norm() / norm.norm().clamp_min(1e-12)
            out[f"param_rms/{name}"] = norm.norm() / math.sqrt(count)
        self.saved = None
        return out


def _moe_modules(model):
    return [m for m in model.modules() if hasattr(m, "expert_load") and hasattr(m, "num_experts")]


@torch.no_grad()
def moe_load_stats(model, group=None, reset=True):
    """Max/mean expert load and dead-expert count per MoE layer from the training-time counters."""
    modules = _moe_modules(model)
    if not modules:
        return {}
    counts = torch.stack([m.expert_load(reset=reset).float() for m in modules])
    if _distributed(group):
        dist.all_reduce(counts, group=group)
    mean = counts.mean(-1).clamp_min(1e-9)
    max_load = counts.max(-1).values / mean
    dead = ((counts == 0) & (counts.sum(-1, keepdim=True) > 0)).sum(-1).float()  # No tokens: unknown.
    out = {f"moe_max_load/L{i}": max_load[i] for i in range(len(modules))}
    out |= {f"moe_dead/L{i}": dead[i] for i in range(len(modules))}
    out |= {"moe_max_load": max_load.max(), "moe_dead": dead.sum()}
    return out


class Probe:
    """Activation statistics from one small extra forward pass on a log step.

    Runs eagerly (``torch.compiler.set_stance("force_eager")``), under ``no_grad`` and in eval
    mode, so it neither recompiles the training graph nor feeds quantile balancing. With
    expert parallelism every rank must call ``run`` at the same step (the forward has
    collectives). Collects, per layer: max pre-softmax attention logit (from every SDPA call),
    router entropy normalized by log(E), and the mean/min of the residual mixer's write gate.
    """

    def __init__(self, model, layers_attr="layers"):
        self.model = model
        self.layers = getattr(model, layers_attr)

    @torch.no_grad()
    def run(self, tokens):
        stats = collections.defaultdict(list)
        current = [0]
        sdpa = F.scaled_dot_product_attention

        def attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
            kk = k.repeat_interleave(q.size(-3) // k.size(-3), dim=-3) if k.size(-3) != q.size(-3) else k
            scores = (q.float() @ kk.float().transpose(-1, -2)) * (scale or q.size(-1) ** -0.5)
            if is_causal:
                attn_mask = torch.ones(q.size(-2), k.size(-2), dtype=torch.bool, device=q.device).tril()
            if attn_mask is not None:
                scores = (scores.masked_fill(~attn_mask, -torch.inf) if attn_mask.dtype == torch.bool
                          else scores + attn_mask)
            stats[f"attn_max_logit/L{current[0]}"].append(scores.amax())
            return sdpa(q, k, v, attn_mask=attn_mask if not is_causal else None, dropout_p=dropout_p,
                        is_causal=is_causal, scale=scale, **kw)

        def router_hook(module, inputs, logits):
            p = logits.float().softmax(-1)
            entropy = -(p * p.clamp_min(1e-12).log()).sum(-1).mean() / math.log(p.size(-1))
            stats[f"router_entropy/L{current[0]}"].append(entropy)

        was_training = self.model.training
        with ExitStack() as stack:
            handles = []
            for i, layer in enumerate(self.layers):
                handles.append(layer.register_forward_pre_hook(lambda m, a, i=i: current.__setitem__(0, i)))
                for module in layer.modules():
                    if hasattr(module, "router") and hasattr(module, "num_experts"):
                        handles.append(module.router.register_forward_hook(router_hook))
            mixers = [m for layer in self.layers for m in layer.modules()
                      if callable(getattr(m, "read", None)) and callable(getattr(m, "write", None))]
            saved = {id(m): m.__dict__.get("read") for m in mixers}
            for m in mixers:
                m.read = self._recording_read(m.read, stats, current)
            stack.callback(lambda: [h.remove() for h in handles])
            stack.callback(lambda: [m.__dict__.pop("read") if saved[id(m)] is None
                                    else setattr(m, "read", saved[id(m)]) for m in mixers])
            stack.enter_context(_patched_sdpa(attention))
            if hasattr(torch.compiler, "set_stance"):
                stack.enter_context(torch.compiler.set_stance("force_eager"))
            self.model.eval()
            stack.callback(self.model.train, was_training)
            self.model(tokens)
        reduce = {"attn_max_logit": max, "mixer_gate_min": min}
        out = {}
        for key, values in stats.items():
            kind = key.split("/")[0]
            stacked = torch.stack(values)
            out[key] = (stacked.amax() if reduce.get(kind) is max else
                        stacked.amin() if reduce.get(kind) is min else stacked.mean())
        for kind in ("attn_max_logit", "router_entropy"):
            values = [v for k, v in out.items() if k.startswith(kind + "/")]
            if values:
                out[kind] = torch.stack(values).amax() if kind == "attn_max_logit" else torch.stack(values).amin()
        return out

    @staticmethod
    def _recording_read(original, stats, current):
        def read(residual):
            x, extra = original(residual)
            gate = extra[0] if isinstance(extra, tuple) else extra
            if isinstance(gate, torch.Tensor):
                stats[f"mixer_gate_mean/L{current[0]}"].append(gate.float().mean())
                stats[f"mixer_gate_min/L{current[0]}"].append(gate.float().amin())
            return x, extra
        return read


@contextmanager
def _patched_sdpa(replacement):
    original = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = replacement
    try:
        yield
    finally:
        F.scaled_dot_product_attention = original


def memory_stats():
    if not torch.cuda.is_available():
        return {}
    return {"mem/alloc_gb": torch.cuda.memory_allocated() / 2**30,
            "mem/peak_gb": torch.cuda.max_memory_allocated() / 2**30,
            "mem/reserved_gb": torch.cuda.memory_reserved() / 2**30}


# -- training health --------------------------------------------------------------------------


class Action(str, enum.Enum):
    ALERT = "alert"
    SKIP_STEP = "skip_step"  # Zero the gradients / do not apply this optimizer step.
    ROLLBACK = "rollback"  # Reload the last good checkpoint (optionally skipping the data window).
    STOP = "stop"  # Save nothing, exit non-zero; a human needs to look.


@dataclass
class Event:
    action: Action
    check: str
    message: str
    step: int
    value: float | None = None

    def as_dict(self):
        return {"action": self.action.value, "check": self.check, "message": self.message,
                "step": self.step, "value": self.value}


class SpikeDetector:
    """Rolling z-score over the last ``window`` accepted values; spikes are not added to the stats."""

    def __init__(self, window=200, threshold=6.0, warmup=50, min_std=1e-3, log=False):
        self.values = collections.deque(maxlen=window)
        self.threshold, self.warmup, self.min_std, self.log = threshold, warmup, min_std, log

    def update(self, value):
        """Returns the z-score (``None`` while warming up); a spike is ``z > threshold``."""
        x = math.log(max(value, 1e-12)) if self.log else value
        z = None
        if len(self.values) >= self.warmup:
            mean = sum(self.values) / len(self.values)
            std = math.sqrt(sum((v - mean) ** 2 for v in self.values) / len(self.values))
            z = (x - mean) / max(std, self.min_std)
        if z is None or z <= self.threshold:
            self.values.append(x)
        return z

    def is_spike(self, z):
        return z is not None and z > self.threshold


@dataclass
class HealthConfig:
    loss_key: str = "loss"
    grad_key: str = "grad_norm"
    window: int = 200
    warmup: int = 100  # Values seen before z-scores are trusted.
    loss_z: float = 6.0
    grad_z: float = 8.0  # On log(grad norm).
    max_nonfinite: int = 3  # Consecutive NaN/Inf steps skipped before a rollback.
    loss_spike_patience: int = 5  # Consecutive loss spikes before a rollback.
    max_rollbacks: int = 3  # Within ``rollback_window`` steps, then STOP.
    rollback_window: int = 2000
    max_load: float = 8.0  # Router collapse: busiest expert vs mean load.
    min_router_entropy: float = 0.2  # Normalized by log(E).
    dead_experts: int = 1  # Per layer, alert at or above this.
    alert_every: int = 100  # Minimum steps between repeated alerts of one check.


class HealthChecker:
    """Turns reduced metrics into actions. Feed identical metrics on every rank.

    ``on(action, fn)`` registers ``fn(event)`` hooks; ``check`` returns the events either way.
    """

    def __init__(self, config=None):
        self.config = cfg = config or HealthConfig()
        self.loss = SpikeDetector(cfg.window, cfg.loss_z, cfg.warmup)
        self.grad = SpikeDetector(cfg.window, cfg.grad_z, cfg.warmup, min_std=0.05, log=True)
        self.nonfinite = 0
        self.loss_spikes = 0
        self.rollbacks = []
        self.last_alert = {}
        self.hooks = collections.defaultdict(list)

    def on(self, action, fn):
        self.hooks[Action(action)].append(fn)
        return self

    def _alert(self, events, check, message, step, value=None):
        if step - self.last_alert.get(check, -math.inf) >= self.config.alert_every:
            self.last_alert[check] = step
            events.append(Event(Action.ALERT, check, message, step, value))

    def _rollback(self, events, check, message, step, value):
        cfg = self.config
        self.rollbacks = [s for s in self.rollbacks if step - s < cfg.rollback_window] + [step]
        if len(self.rollbacks) > cfg.max_rollbacks:
            events.append(Event(Action.STOP, check, f"{message}; {len(self.rollbacks)} rollbacks "
                                f"within {cfg.rollback_window} steps", step, value))
        else:
            events.append(Event(Action.ROLLBACK, check, message, step, value))
        self.nonfinite = self.loss_spikes = 0

    def check(self, step, metrics):
        cfg, events = self.config, []
        loss, grad = metrics.get(cfg.loss_key), metrics.get(cfg.grad_key)
        bad = [k for k in (cfg.loss_key, cfg.grad_key) if k in metrics and not math.isfinite(metrics[k])]
        if bad:
            self.nonfinite += 1
            message = f"non-finite {', '.join(bad)} ({self.nonfinite} in a row)"
            if self.nonfinite > cfg.max_nonfinite:
                self._rollback(events, "nonfinite", message, step, None)
            else:
                events.append(Event(Action.SKIP_STEP, "nonfinite", message, step, None))
            events.append(Event(Action.ALERT, "nonfinite", message, step, None))
        else:
            if loss is not None or grad is not None:  # A metrics-only call (e.g. MoE stats) keeps the streak.
                self.nonfinite = 0
            if loss is not None:
                z = self.loss.update(loss)
                if self.loss.is_spike(z):
                    self.loss_spikes += 1
                    message = f"loss spike {loss:.4f} (z={z:.1f}, {self.loss_spikes} in a row)"
                    if self.loss_spikes >= cfg.loss_spike_patience:
                        self._rollback(events, "loss_spike", message, step, loss)
                    self._alert(events, "loss_spike", message, step, loss)
                else:
                    self.loss_spikes = 0
            if grad is not None:
                z = self.grad.update(grad)
                if self.grad.is_spike(z):
                    self._alert(events, "grad_spike", f"grad norm spike {grad:.3g} (z={z:.1f})", step, grad)
        for key, value in metrics.items():
            if key.startswith("moe_dead/") and value >= cfg.dead_experts:
                self._alert(events, key, f"{int(value)} dead experts in {key[9:]}", step, value)
            elif key.startswith("moe_max_load/") and value > cfg.max_load:
                self._alert(events, key, f"router collapse in {key[13:]}: max/mean load {value:.1f}",
                            step, value)
            elif key.startswith("router_entropy/") and value < cfg.min_router_entropy:
                self._alert(events, key, f"low router entropy in {key[15:]}: {value:.3f}", step, value)
        for event in events:
            for fn in self.hooks[event.action]:
                fn(event)
        return events


# -- GPU health (sidecar output) --------------------------------------------------------------

GPU_FIELDS = (
    "index", "uuid", "temperature.gpu", "power.draw", "power.limit", "clocks.sm", "clocks.max.sm",
    "utilization.gpu", "memory.used", "memory.total", "ecc.errors.uncorrected.volatile.total",
    "ecc.errors.corrected.volatile.total", "remapped_rows.pending", "remapped_rows.failure",
    "clocks_event_reasons.active",
)
# Hardware slowdown, SW/HW thermal, HW power brake: throttling we did not ask for.
BAD_THROTTLE = {0x8: "hw_slowdown", 0x20: "sw_thermal", 0x40: "hw_thermal", 0x80: "power_brake"}


@dataclass
class GpuLimits:
    max_temp: float = 87.0
    min_sm_clock_ratio: float = 0.7  # Of clocks.max.sm, while utilization > 50%.
    stale_after: float = 180.0  # Seconds without a heartbeat.


def _number(text):
    text = text.strip()
    if text.lower().startswith("0x"):
        return int(text, 16)
    if text in ("Yes", "No"):
        return float(text == "Yes")
    try:
        return float(text)
    except ValueError:
        return None if text in ("[N/A]", "N/A", "[Not Supported]", "") else text


def parse_gpu_csv(text, fields=GPU_FIELDS):
    """Parse ``nvidia-smi --query-gpu=... --format=csv,noheader,nounits`` output."""
    rows = []
    for line in text.strip().splitlines():
        values = [v.strip() for v in line.split(",")]
        if len(values) == len(fields):
            rows.append({k: (v if k == "uuid" else _number(v)) for k, v in zip(fields, values)})
    return rows


def gpu_events(sample, limits=None, previous=None):
    """Events for one node sample ``{"host", "time", "gpus": [...], "xid": [...], "nvlink_errors": {...}}``."""
    limits = limits or GpuLimits()
    host, step = sample.get("host", "?"), int(sample.get("time", 0))
    events = []

    def alert(check, message, value=None):
        events.append(Event(Action.ALERT, check, f"{host}: {message}", step, value))

    old = {g["index"]: g for g in (previous or {}).get("gpus", [])}
    for gpu in sample.get("gpus", []):
        i = int(gpu["index"])
        if (gpu.get("temperature.gpu") or 0) > limits.max_temp:
            alert("gpu_temp", f"GPU{i} at {gpu['temperature.gpu']:.0f}C", gpu["temperature.gpu"])
        reasons = gpu.get("clocks_event_reasons.active")
        if isinstance(reasons, int):
            names = [name for bit, name in BAD_THROTTLE.items() if reasons & bit]
            if names:
                alert("gpu_throttle", f"GPU{i} throttled: {', '.join(names)}", reasons)
        sm, top = gpu.get("clocks.sm"), gpu.get("clocks.max.sm")
        if sm and top and (gpu.get("utilization.gpu") or 0) > 50 and sm < limits.min_sm_clock_ratio * top:
            alert("gpu_clock", f"GPU{i} SM clock {sm:.0f}/{top:.0f} MHz under load", sm)
        ecc = gpu.get("ecc.errors.uncorrected.volatile.total") or 0
        if ecc > (old.get(gpu["index"], {}).get("ecc.errors.uncorrected.volatile.total") or 0):
            alert("gpu_ecc", f"GPU{i} uncorrected ECC errors: {ecc:.0f}", ecc)
        if (gpu.get("remapped_rows.pending") or 0) > 0 or (gpu.get("remapped_rows.failure") or 0) > 0:
            alert("gpu_remap", f"GPU{i} row remapping pending/failed (reset needed)")
    for name, count in sample.get("nvlink_errors", {}).items():
        before = (previous or {}).get("nvlink_errors", {}).get(name, 0)
        if count > before:
            alert("nvlink", f"NVLink errors {name}: {before} -> {count}", count)
    seen = set((previous or {}).get("dcgm_incidents", []))
    for message in sample.get("dcgm_incidents", []):
        if message not in seen:  # DCGM keeps reporting an incident until it is cleared.
            alert("gpu_xid" if "XID" in message else "dcgm_health", message)
    return events


NVLINK_ERRORS = ("Malformed packet Errors", "Buffer overrun Errors", "Rx Errors", "Rx remote Errors",
                 "Rx General Errors", "Local link integrity Errors", "Link recovery failed events",
                 "Effective Errors")


def parse_nvlink_errors(text):
    """Sum ``nvidia-smi nvlink -e`` counters per GPU and kind: ``{"GPU0/Rx Errors": 0, ...}``."""
    counts, gpu = collections.Counter(), None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("GPU "):
            gpu = line.split(":")[0].replace(" ", "")
        elif line.startswith("Link ") and gpu is not None:
            name, _, value = line.split(":", 1)[1].rpartition(":")
            name = name.strip()
            if name in NVLINK_ERRORS and value.strip().isdigit():
                counts[f"{gpu}/{name}"] += int(value)
    return dict(counts)


def parse_dcgm_health(text):
    """Incident messages from ``dcgmi health -c -j`` (anything not Healthy), prefixed by GPU id."""
    start = text.find("{")
    if start < 0:
        return []
    try:
        report = json.loads(text[start:])
    except json.JSONDecodeError:
        return []
    incidents = []

    def walk(node, gpu=None):
        if isinstance(node, dict):
            if isinstance(node.get("overflow"), list) and node.get("value") not in (None, "Healthy", "Pass"):
                incidents.append(f"GPU{gpu} {node['value']}: {' '.join(node['overflow'])}")
            for key, child in node.items():
                walk(child, key if gpu is None and key.isdigit() else gpu)

    walk(report.get("body", report))
    return incidents


class GpuHealthReader:
    """Rank 0 reads the sidecar files each log step: ``(metrics, events)``.

    Events come from every line written since the previous ``read`` (not just the last one),
    so nothing is lost when the sidecar polls faster than training logs. A node whose last
    line is older than ``limits.stale_after`` raises a ``heartbeat`` alert.
    """

    def __init__(self, directory, limits=None):
        self.directory, self.limits = Path(directory), limits or GpuLimits()
        self.offsets, self.last = {}, {}

    def read(self, now=None):
        now = time.time() if now is None else now
        metrics, events = {}, []
        for path in sorted(self.directory.glob("*.jsonl")):
            with open(path, "rb") as f:
                f.seek(self.offsets.get(path, 0))
                data = f.read()
            complete = data[:data.rfind(b"\n") + 1]  # A line still being written waits.
            self.offsets[path] = self.offsets.get(path, 0) + len(complete)
            for line in complete.decode().splitlines():
                try:
                    sample = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.last[path] = sample
                events.extend(Event(**{**e, "action": Action(e["action"])}) for e in sample.get("events", []))
            sample = self.last.get(path)
            if sample is None:
                continue
            host = sample.get("host", path.stem)
            age = now - sample.get("time", 0)
            metrics[f"gpu/{host}/heartbeat_age_s"] = age
            if age > self.limits.stale_after:
                events.append(Event(Action.ALERT, "heartbeat", f"{host}: no GPU heartbeat for {age:.0f}s",
                                    int(now), age))
            gpus = sample.get("gpus", [])
            for key in ("temperature.gpu", "power.draw"):
                values = [g[key] for g in gpus if isinstance(g.get(key), float)]
                if values:
                    metrics[f"gpu/{host}/{key.split('.')[0]}_max"] = max(values)
        return metrics, events


def read_gpu_health(directory, limits=None, now=None):
    """One-shot ``GpuHealthReader(directory).read()``: every event in the files, latest metrics."""
    return GpuHealthReader(directory, limits).read(now)


# -- logging ----------------------------------------------------------------------------------

# W&B view of the trainer's metric names (metrics.jsonl keeps the raw names). Every chart gets a
# section and human units: W&B prints raw counts with SI prefixes ("16.9G" tokens), so token and
# FLOP counts are logged in billions / exaFLOPs, MFU in percent, and per-layer keys are zero-padded
# so L2 sorts before L10.
_RENAME = {"loss": "train/loss", "aux_loss": "train/aux_loss", "grad_norm": "train/grad_norm",
           "clipped_fraction": "train/clipped_fraction", "skipped_steps": "train/skipped_steps",
           "lr": "schedule/lr_multiplier", "moe_max_load": "moe/max_load", "moe_dead": "moe/dead_experts"}
_PREFIX = {"moe_max_load/": "moe/max_load/", "moe_dead/": "moe/dead_experts/", "weight_norm/": "norms/weight/",
           "grad_norm/": "norms/grad/"}
_PERCENT = ("perf/mfu", "perf/mfu_6n", "perf/mfu_window_mean", "perf/mfu_window_p10", "perf/mfu_window_p90")


def wandb_view(flat):
    """Rename/rescale a flat metrics dict for W&B (see ``_RENAME``); unknown keys pass through."""
    out = {}
    for key, value in flat.items():
        if key in _RENAME:
            out[_RENAME[key]] = value
        elif key in _PERCENT:
            out[key + "_pct"] = 100.0 * value
        elif key == "data/tokens":
            out["progress/tokens_b"] = value / 1e9
        elif key == "progress/flops":
            out["progress/eflop"] = value / 1e18
        else:
            for old, new in _PREFIX.items():
                if key.startswith(old):
                    tail = key[len(old):]
                    if tail[:1] == "L" and tail[1:].isdigit():
                        tail = f"L{int(tail[1:]):02d}"
                    out[new + tail] = value
                    break
            else:
                out[key] = value
    return out


class AsyncWandb:
    """Calls ``run.log`` / ``run.alert`` on a background thread through a bounded queue.

    W&B's client can block when its server is slow (HTTP 5xx, upload backlog). On rank 0 that
    stalls every rank at the next collective (I37). Training never waits here: a full queue
    drops the point (counted in ``dropped``; metrics.jsonl still has it).
    """

    def __init__(self, run, maxsize=1024):
        import queue
        import threading

        self.run, self.dropped, self._queue = run, 0, queue.Queue(maxsize=maxsize)
        self._thread = threading.Thread(target=self._work, daemon=True, name="wandb-log")
        self._thread.start()

    def _work(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            method, args, kwargs = item
            try:
                getattr(self.run, method)(*args, **kwargs)
            except Exception as error:  # a failed log must never take the trainer down
                print(f"wandb {method} failed: {error}", file=sys.stderr)

    def submit(self, method, *args, **kwargs):
        import queue

        try:
            self._queue.put_nowait((method, args, kwargs))
        except queue.Full:
            self.dropped += 1

    def close(self, timeout=120.0):
        """Flush what is queued (bounded wait), then stop the thread."""
        try:
            self._queue.put(None, timeout=timeout)
        except Exception:
            return
        self._thread.join(timeout)


class AsyncAppender:
    """Appends JSON lines on a background thread. Rank 0 appends to metrics.jsonl / events.jsonl
    on NFS every log step; while the HF pusher reads a 202 GB checkpoint from the same NFS, a small
    append can block for seconds and stall every rank at the next collective (I37). Unbounded queue:
    lines are tiny and never dropped; ``close`` flushes."""

    def __init__(self):
        import queue
        import threading

        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._work, daemon=True, name="jsonl-append")
        self._thread.start()

    def _work(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            path, line = item
            try:
                with open(path, "a") as f:
                    f.write(line)
            except OSError as error:
                print(f"append to {path} failed: {error}", file=sys.stderr)

    def append(self, path, record):
        self._queue.put((path, json.dumps(record) + "\n"))

    def close(self, timeout=120.0):
        self._queue.put(None)
        self._thread.join(timeout)


def define_wandb_metrics(run, step_metric):
    """Default x-axis ``step_metric``; ``progress/tokens_b`` is logged on every point, so any chart can
    switch to tokens. Run-table summaries: best (min) losses/bpb, best (max) benchmark accuracy."""
    run.define_metric(step_metric)
    run.define_metric("progress/tokens_b")
    run.define_metric("*", step_metric=step_metric)
    for pattern in ("train/loss", "val/*"):
        run.define_metric(pattern, step_metric=step_metric, summary="min,last")
    run.define_metric("bench/*", step_metric=step_metric, summary="max,last")


@dataclass
class MonitorConfig:
    project: str = "ohara-pretrain"
    run_name: str | None = None
    group: str | None = None  # Training and eval runs share it.
    job_type: str = "train"
    mode: str = "auto"  # auto | online | offline | disabled
    dir: str | None = None  # W&B files and metrics.jsonl / events.jsonl.
    rank: int = 0
    config: dict = field(default_factory=dict)
    tags: tuple = ()
    run_id: str | None = None  # Fixed id + resume="allow" so restarts append to one run.
    step_metric: str | None = None  # e.g. "data/tokens" for eval runs keyed by tokens seen.


def wandb_mode(mode="auto"):
    """``auto``: respect ``WANDB_MODE``; online when an API key is configured, else offline."""
    if mode != "auto":
        return mode
    env = os.environ.get("WANDB_MODE", "").lower()
    if env in {"online", "offline", "disabled", "dryrun"}:
        return "offline" if env == "dryrun" else env
    from ohara.tracking import wandb_is_configured

    return "online" if wandb_is_configured() else "offline"


class Monitor:
    """Rank 0 logs to W&B and a local JSONL; other ranks are no-ops (they still return floats)."""

    def __init__(self, config=None):
        self.config = cfg = config or MonitorConfig()
        self.run, self.wandb_log, self.appender = None, None, None
        self.dir = Path(cfg.dir) if cfg.dir else None
        if cfg.rank != 0:
            return
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)
            self.appender = AsyncAppender()  # NFS appends off the training thread (I37)
        mode = wandb_mode(cfg.mode)
        if mode != "disabled":
            import wandb

            self.run = wandb.init(project=cfg.project, name=cfg.run_name, group=cfg.group,
                                  job_type=cfg.job_type, mode=mode, dir=cfg.dir, config=cfg.config,
                                  tags=list(cfg.tags), id=cfg.run_id, resume="allow" if cfg.run_id else None)
            if cfg.step_metric:
                define_wandb_metrics(self.run, cfg.step_metric)
            self.wandb_log = AsyncWandb(self.run)  # training never blocks on W&B (I37)
            if mode == "offline":
                print(f"wandb offline: sync later with `wandb sync {self.run.dir}/..`", file=sys.stderr)

    def rewind(self, step):
        """After resuming from a checkpoint at ``step``: rewind the W&B run's history to it.

        W&B drops every point below the run's current step, so after a restart from an older
        checkpoint the replayed steps would be lost until training passes the old high-water mark.
        Uses W&B run rewind (``resume_from="<id>?_step=<step>"``); if the server refuses it, the run
        is reopened with ``resume="allow"`` as before.
        """
        if self.run is None or self.config.step_metric or not self.config.run_id or self.run.step <= step + 1:
            return
        import wandb

        cfg, previous = self.config, self.run.step
        kwargs = dict(project=cfg.project, name=cfg.run_name, group=cfg.group, job_type=cfg.job_type,
                      mode=wandb_mode(cfg.mode), dir=cfg.dir, config=cfg.config, tags=list(cfg.tags))
        self.wandb_log.close()
        self.run.finish(quiet=True)
        try:
            self.run = wandb.init(**kwargs, resume_from=f"{cfg.run_id}?_step={step}")
            print(f"wandb: rewound run {cfg.run_id} from step {previous} to {step}", file=sys.stderr)
        except Exception as error:  # rewind unsupported or refused: keep logging, with the gap
            print(f"wandb: rewind to step {step} failed ({error}); resuming without rewind", file=sys.stderr)
            self.run = wandb.init(**kwargs, id=cfg.run_id, resume="allow")
        self.wandb_log = AsyncWandb(self.run)

    def log_step(self, step, metrics):
        """Log one step; returns the flat float metrics. Tensors are synced once per device."""
        flat = metrics if all(isinstance(v, float) for v in metrics.values()) else to_floats(metrics)
        if self.config.rank != 0:
            return flat
        if self.run is not None:
            if self.config.step_metric:
                view = wandb_view(flat)
                view["perf/wandb_dropped"] = float(self.wandb_log.dropped)
                self.wandb_log.submit("log", {**view, self.config.step_metric: step})
            else:
                self.wandb_log.submit("log", flat, step=step)
        self._append("metrics.jsonl", {"step": step, "time": time.time(), **flat})
        return flat

    def alert(self, event):
        """Record a health event; ALERT/ROLLBACK/STOP also go to W&B alerts (email/Slack)."""
        if self.config.rank != 0:
            return
        print(f"[health] step {event.step} {event.action.value}: {event.message}", file=sys.stderr)
        self._append("events.jsonl", {"time": time.time(), "host": socket.gethostname(), **event.as_dict()})
        if self.run is not None and event.action != Action.SKIP_STEP:
            import wandb

            level = wandb.AlertLevel.ERROR if event.action in (Action.ROLLBACK, Action.STOP) else wandb.AlertLevel.WARN
            # Queued like logs (a slow server must not stall training); failures are printed there.
            self.wandb_log.submit("alert", title=f"{event.check}: {event.action.value}", text=event.message,
                                  level=level, wait_duration=300)

    def _append(self, name, record):
        if self.appender is not None:
            self.appender.append(self.dir / name, record)
        elif self.dir:
            with open(self.dir / name, "a") as f:
                f.write(json.dumps(record) + "\n")

    def finish(self):
        if self.appender is not None:
            self.appender.close()
        if self.run is not None:
            self.wandb_log.close()
            self.run.finish()
            self.run = None
