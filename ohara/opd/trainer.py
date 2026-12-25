"""OPD on the pretraining trainer: rollout batches in, policy-gradient loss, weights out every step.

``Trainer`` (ohara.pretrain.train) already does the hard parts (FSDP2, Muon, the router-bias solve,
checkpoints, resilience, token-weighted SFT loss). ``OPDTrainer`` changes three things:

- the loader: :class:`RolloutBatches`. Rank 0 runs the :class:`~ohara.opd.loop.Producer`, takes enough
  scored samples to fill the step's rows (``micro_batch x accum x data ranks`` rows of ``seq_len``), packs
  them (``ohara.opd.pack``) and scatters each data rank its rows;
- the loss: ``policy=`` in the model forward (``ohara.kernels.policy_loss``): sampled-token reverse KL to
  the teacher as the per-token advantage, IcePop / TIS against the engine log-probs;
- after each optimizer step: the weights go to every student engine (``ohara.opd.weight_sync``).

Launch: ``examples/pretrain_hybrid.py ... --set opd.enabled=True --set opd.config=<loop.yaml>``
(``data.source=synthetic``: the token loader is built but never read).
"""

from __future__ import annotations

import os
import time

import torch
import torch.distributed as dist

from ohara.pretrain.train import Trainer


class RolloutBatches:
    """``next_batch()`` -> (inputs, targets, ref, old) micro-batches of this rank's rows of the step."""

    def __init__(self, trainer: OPDTrainer):
        self.trainer = trainer
        cfg, mesh = trainer.cfg, trainer.mesh
        self.seq_len, self.micro = cfg.batch.seq_len, cfg.batch.micro_batch
        self.accum = trainer.info["accum"]
        self.readers = mesh.dims.batch
        self.rows_per_reader = self.micro * self.accum
        self.rows = self.rows_per_reader * self.readers
        self.fill = float(os.environ.get("OHARA_OPD_FILL", "0.92"))  # target packing fill before packing
        self.producer = None
        self.leftover = []
        self.pending: list = []
        self.stats: dict[str, float] = {}
        self.taken = 0
        # Rank 0 can wait minutes for rollouts: hand batches over on a CPU (gloo) group with a long timeout,
        # not on NCCL, whose watchdog would kill a collective that waits that long.
        import datetime

        self.group = dist.new_group(backend="gloo", timeout=datetime.timedelta(hours=2)) \
            if dist.is_initialized() and mesh.world > 1 else None
        if mesh.rank == 0:
            from ohara.opd.loop import LoopConfig, Producer

            self.producer = Producer(LoopConfig.load(cfg.opd.config))
            self.producer.start()

    def _step_rows(self):
        """Rank 0: take samples, pack, and split rows per data reader."""
        from ohara.opd.pack import pack

        opd = self.trainer.cfg.opd
        begin = time.perf_counter()
        need = int(self.fill * self.rows * self.seq_len) - sum(len(s.tokens) + 1 for s in self.leftover)
        fresh = self.producer.take(max(need, 0), version=self.trainer.step, max_lag=opd.max_lag) if need > 0 else []
        waited = time.perf_counter() - begin
        batch, self.leftover, dropped = pack(self.leftover + fresh, self.rows, self.seq_len)
        trained = batch.trained_tokens
        lengths = [len(s.tokens) - s.prompt_len for row in batch.samples for s in row]
        self.stats = {"opd/wait_s": waited, "opd/samples": float(len(lengths)), "opd/trained_tokens": float(trained),
                      "opd/fill": float(sum(len(s.tokens) + 1 for row in batch.samples for s in row))
                      / (self.rows * self.seq_len),
                      "opd/leftover": float(len(self.leftover)), "opd/dropped_too_long": float(len(dropped)),
                      "opd/mean_response": sum(lengths) / max(len(lengths), 1)}
        self.stats |= self.producer.metrics()
        n = self.rows_per_reader
        return [tuple(t[r * n:(r + 1) * n] for t in (batch.inputs, batch.targets, batch.ref, batch.old))
                for r in range(self.readers)]

    def next_batch(self):
        mesh = self.trainer.mesh
        if not self.pending:
            per_reader = self._step_rows() if mesh.rank == 0 else None
            box = [per_reader]
            if self.group is not None:
                dist.broadcast_object_list(box, src=0, group=self.group)  # rows x seq_len x 24 bytes
            mine = box[0][mesh.batch_rank]
            self.pending = [tuple(t[m * self.micro:(m + 1) * self.micro] for t in mine) for m in range(self.accum)]
        return self.pending.pop(0)

    def state_dict(self):
        return {"kind": "opd"}

    def load_state_dict(self, state):
        pass


class OPDTrainer(Trainer):
    def __init__(self, model_cfg, cfg, build=None):
        super().__init__(model_cfg, cfg, **({} if build is None else {"build": build}))
        opd = cfg.opd
        if self.cp_forward:
            raise ValueError("OPD runs the model path: set context.forward=model, parallel.cp=1")
        self.options = {"mode": opd.mode, "coef": opd.coef, "clip": opd.clip, "correction": opd.correction,
                        "lo": opd.lo, "hi": opd.hi}
        self._acc = None
        self.routers = []
        if opd.freeze_router:
            from ohara.modules.router import RouterLinear

            if getattr(cfg.runtime, "router_bias_update", True):
                raise ValueError("opd.freeze_router needs runtime.router_bias_update=False (bias frozen too)")
            self.routers = [m.weight for m in self.model.modules() if isinstance(m, RouterLinear)]
            # Taken at the first step: the checkpoint (init_from / resume) loads after __init__, in train().
            self.router_snapshot = None
            self.event("freeze_router", {"tensors": len(self.routers)})
        self.loader = RolloutBatches(self)
        self.sync = None
        urls = self._student_urls()
        if urls:
            from ohara.opd.weight_sync import WeightSync

            self.sync = WeightSync(self.model, urls, rank=self.mesh.rank, device=self.mesh.device,
                                   pause_mode=self.cfg.opd.pause_mode)
            self.sync.connect()

    def _student_urls(self):
        from ohara.opd.loop import LoopConfig, _urls

        if not self.cfg.opd.config:
            return []
        loop = LoopConfig.load(self.cfg.opd.config)
        return [] if loop.student.get("no_sync") else _urls(loop.student)

    # -- policy hooks ---------------------------------------------------------------------------

    def policy_inputs(self, batch):
        device = self.mesh.device
        ref, old = (t.to(device, non_blocking=True) for t in batch[2:4])
        return {"ref": ref, "old": old, **self.options}

    def policy_record(self, output, targets, policy):
        with torch.no_grad():
            valid = targets.to(policy["ref"].device) != -1
            lp, ref, old = output.token_logprobs, policy["ref"], policy["old"]
            ratio = (lp - old).exp()
            inside = (ratio >= self.options["lo"]) & (ratio <= self.options["hi"])
            clipped = ((ref - lp).abs() > self.options["clip"]) & valid
            adv = (ref - lp).clamp(-self.options["clip"], self.options["clip"]) * valid
            row = torch.stack([valid.sum(), ((lp - ref) * valid).sum(), ((lp - old).abs() * valid).sum(),
                               (~inside & valid).sum(), clipped.sum(), adv.sum(), (adv * adv).sum(),
                               ((adv > 0) & valid).sum()]).float()
            self._acc = row if self._acc is None else self._acc + row

    def policy_metrics(self):
        if self._acc is None:
            return {}
        acc, self._acc = self._acc, None
        if self.mesh.dims.data > 1:
            dist.all_reduce(acc, group=self.mesh.data_group)
        n, kl, mismatch, masked, clipped, adv, adv2, positive = acc.tolist()
        n = max(n, 1.0)
        mean = adv / n
        return {"opd/reverse_kl": kl / n, "opd/abs_logp_mismatch": mismatch / n, "opd/icepop_masked_frac": masked / n,
                "opd/adv_clipped_frac": clipped / n, "opd/tokens": n, "opd/adv_mean": mean,
                "opd/adv_std": max(adv2 / n - mean * mean, 0.0) ** 0.5, "opd/adv_positive_frac": positive / n}

    # -- frozen router ----------------------------------------------------------------------------

    def _router_bias_step(self, run, mesh):
        # Runs after the gradient sync and before clipping: drop router gradients so they neither move the
        # router nor count in the clip norm.
        for w in self.routers:
            if w.grad is not None:
                w.grad.zero_()
        return super()._router_bias_step(run, mesh)

    def _stop_rules(self, metrics):
        """Stop (after a weights checkpoint) on the opd_plan.md section 3 rules; every rank sees the same metrics."""
        import math

        opd = self.cfg.opd
        h = self.__dict__.setdefault("_hist", {"kl": [], "trunc": [], "loop": [], "load": []})
        kl = metrics.get("opd/reverse_kl")
        reasons = []
        if not math.isfinite(metrics.get("loss", 0.0)) or (kl is not None and not math.isfinite(kl)):
            reasons.append("non-finite loss / KL")
        if kl is not None:
            h["kl"].append(kl)
            base = h["kl"][:10]
            if len(h["kl"]) > 15 and kl > opd.kl_stop_factor * max(sum(base) / len(base), 1e-3):
                reasons.append(f"reverse KL {kl:.4f} > {opd.kl_stop_factor} x first-10 mean")
        w = opd.rise_window
        for key, name in (("trunc", "rollout/truncated_frac"), ("loop", "rollout/loop_frac")):
            if name in metrics:
                h[key].append(metrics[name])
                v = h[key]
                if len(v) >= 2 * w:
                    last, prev = sum(v[-w:]) / w, sum(v[-2 * w:-w]) / w
                    if last > prev + opd.rise_margin:
                        reasons.append(f"{name} rising: {prev:.3f} -> {last:.3f} over {w} steps")
        if self.cfg.runtime.router_bias_update and self.routers:
            h["load"].append(max(metrics.get("opd/moe_max_load_encoder", 0.0), metrics.get("opd/moe_max_load_decoder", 0.0)))
            if len(h["load"]) >= 20 and sorted(h["load"][-20:])[10] > 3.0:
                reasons.append("median max expert load > 3 for 20 steps after unfreezing the bias")
        if reasons:
            from ohara.pretrain.resilience import HealthStop

            self.event("opd_stop", {"step": self.step, "reasons": reasons})
            if self.checkpointer is not None:
                self.checkpointer.wait()
                self.save("weights", sync=True, prune=False)
            raise HealthStop("OPD stop rule: " + "; ".join(reasons))

    def _load_guard(self):
        """Encoder / decoder max expert load this step (counters not reset: ``perf`` logs them as usual).
        With the bias frozen, a median decoder or encoder load above ``opd.bias_unfreeze_load`` over the last 20
        steps switches the quantile-bias update on (coordinator, Nov 8; INCIDENTS S21 failure mode)."""
        from ohara.pretrain.monitor import moe_load_stats

        stats = moe_load_stats(self.model, self.mesh.data_group, reset=False)
        layers = sorted(int(k.split("/L")[1]) for k in stats if k.startswith("moe_max_load/L"))
        if not layers:
            return {}
        split = self.model_cfg.encoder_layers
        enc = max((float(stats[f"moe_max_load/L{i}"]) for i in layers if i < split), default=0.0)
        dec = max((float(stats[f"moe_max_load/L{i}"]) for i in layers if i >= split), default=0.0)
        history = self.__dict__.setdefault("_load_history", [])
        history.append(max(enc, dec))
        del history[:-20]
        out = {"opd/moe_max_load_encoder": enc, "opd/moe_max_load_decoder": dec,
               "opd/bias_update": float(bool(self.cfg.runtime.router_bias_update))}
        threshold = self.cfg.opd.bias_unfreeze_load
        if threshold > 0 and not self.cfg.runtime.router_bias_update and len(history) >= 20:
            median = sorted(history)[len(history) // 2]
            if median > threshold:
                self.cfg.runtime.router_bias_update = True
                self.event("bias_unfrozen", {"step": self.step, "median_max_load": median})
        return out

    @torch.no_grad()
    def _restore_routers(self):
        """Back to the snapshot; returns the largest local drift it undid (momentum carried over from the SFT
        optimizer state still moves a zero-grad parameter)."""
        drift = torch.zeros((), device=self.mesh.device)
        for w, saved in zip(self.routers, self.router_snapshot):
            local = w.to_local() if hasattr(w, "to_local") else w
            ref = saved.to_local() if hasattr(saved, "to_local") else saved
            if local.numel():
                drift = torch.maximum(drift, (local - ref).abs().max().float())
            w.copy_(saved)
        return drift

    # -- one step + weight push -----------------------------------------------------------------

    def train_step(self, timer):
        if self.routers and self.router_snapshot is None:
            self.router_snapshot = [w.detach().clone() for w in self.routers]
        metrics, events = super().train_step(timer)
        if self.routers:
            drift = self._restore_routers()
            if self.mesh.world > 1:
                dist.all_reduce(drift, op=dist.ReduceOp.MAX)
            metrics["opd/router_drift_undone"] = drift.item()
        metrics |= self._load_guard()
        self._stop_rules(metrics)
        metrics |= {k: v for k, v in self.loader.stats.items() if isinstance(v, (int, float))}
        if self.sync is not None and self.step % self.cfg.opd.sync_every == 0:
            metrics |= self.sync.push(str(self.step))
            timer.mark("weight_sync")
        return metrics, events
