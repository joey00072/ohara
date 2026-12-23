import unittest
import tempfile
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, Dataset, DistributedSampler, IterableDataset

from ohara.runtime import EngineConfig, OharaEngine, PrecisionConfig, PrecisionMode
from ohara.trainer import Trainer
from ohara.modules.moe import MoE


class EchoDataset(IterableDataset):
    def __init__(self, vocab_size: int = 16, seq_len: int = 8, ignore_index: int = -1):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.ignore_index = ignore_index

    def __iter__(self):
        g = torch.Generator().manual_seed(123)
        while True:
            x = torch.randint(0, self.vocab_size, (self.seq_len,), generator=g)
            y = x.clone()
            y[0] = self.ignore_index
            yield x, y


class EchoModel(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.scale = nn.Parameter(torch.tensor(10.0))

    def forward(self, x):
        return F.one_hot(x, num_classes=self.vocab_size).float() * self.scale


class FiniteEchoDataset(Dataset):
    def __len__(self):
        return 3

    def __getitem__(self, index):
        x = torch.tensor([(index + offset) % 16 for offset in range(8)])
        return x, x.clone()


class TrainerTests(unittest.TestCase):
    def _build_trainer(
        self,
        max_iters: int = 2,
        eval_iters: int = 1,
        token_bytes: torch.Tensor | None = None,
    ) -> Trainer:
        engine = OharaEngine(
            EngineConfig(precision=PrecisionConfig(mode=PrecisionMode.FP32))
        )
        engine.launch()

        train_loader = DataLoader(EchoDataset(), batch_size=2)
        val_loader = DataLoader(EchoDataset(), batch_size=2)
        train_loader, val_loader = engine.prepare_dataloaders(train_loader, val_loader)

        model = EchoModel(vocab_size=16)
        model = engine.prepare(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        optimizer = engine.prepare_optimizers(optimizer)[0]

        scheduler = lambda _: 1e-3
        return Trainer(
            engine=engine,
            model=model,
            optimizer=optimizer,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            get_lr=scheduler,
            micro_batch=1,
            max_iters=max_iters,
            eval_iters=eval_iters,
            save_ckpt_iters=0,
            ignore_index=-1,
            eval_val_batches=2,
            eval_train_batches=1,
            print_every=1,
            token_bytes=token_bytes,
        )

    def test_evaluate_returns_metrics(self):
        trainer = self._build_trainer(max_iters=1, eval_iters=1)
        metrics = trainer.evaluate(trainer.val_dataloader, num_batches=2)

        self.assertIn("loss", metrics)
        self.assertIn("ppl", metrics)
        self.assertIn("bits_per_token", metrics)
        self.assertIn("accuracy", metrics)
        self.assertGreaterEqual(metrics["accuracy"], 0.99)

    def test_evaluate_reports_true_bits_per_byte(self):
        token_bytes = torch.ones(16, dtype=torch.int32)
        token_bytes[0] = 0
        trainer = self._build_trainer(
            max_iters=1,
            eval_iters=1,
            token_bytes=token_bytes,
        )

        metrics = trainer.evaluate(trainer.val_dataloader, num_batches=2)

        self.assertIn("bpb", metrics)
        self.assertLess(metrics["bytes"], metrics["tokens"])
        # EchoModel assigns the same cross entropy to every correct class, so
        # excluding the zero-byte special token does not change this ratio.
        self.assertAlmostEqual(metrics["bpb"], metrics["bits_per_token"], places=6)

    def test_evaluate_does_not_advance_persistent_iterator(self):
        trainer = self._build_trainer(max_iters=1, eval_iters=1)
        self.assertIsNone(trainer.train_dataloader._iterator)
        trainer.evaluate(trainer.train_dataloader, num_batches=2)
        self.assertIsNone(trainer.train_dataloader._iterator)

    def test_train_eval_preserves_sampler_epoch_and_explicit_generator(self):
        trainer = self._build_trainer()
        dataset = FiniteEchoDataset()
        generator = torch.Generator().manual_seed(42)
        sampler = DistributedSampler(dataset, num_replicas=1, rank=0, shuffle=True)
        loader = trainer.engine.prepare_dataloaders(
            DataLoader(dataset, sampler=sampler, generator=generator)
        )
        next(iter(loader))
        state = generator.get_state()
        trainer.evaluate(loader, 1)
        self.assertEqual((loader.epoch, sampler.epoch), (1, 0))
        self.assertTrue(torch.equal(generator.get_state(), state))

    def test_train_eval_does_not_reset_active_workers(self):
        with patch("torch.cuda.is_available", return_value=False):
            trainer = self._build_trainer()
        loader = trainer.engine.prepare_dataloaders(
            DataLoader(FiniteEchoDataset(), num_workers=1, persistent_workers=True)
        )
        live = iter(loader)
        self.assertEqual(next(live)[0][0, 0].item(), 0)
        trainer.evaluate(loader, 2)
        self.assertEqual(next(live)[0][0, 0].item(), 1)

    def test_validation_batches_are_cached(self):
        trainer = self._build_trainer(max_iters=1, eval_iters=1)
        first = trainer.evaluate(trainer.val_dataloader, num_batches=2)
        self.assertEqual(len(trainer._validation_batches), 2)
        second = trainer.evaluate(trainer.val_dataloader, num_batches=2)
        self.assertEqual(first, second)

    def test_train_loop_with_eval_runs(self):
        trainer = self._build_trainer(max_iters=2, eval_iters=1)
        trainer.train()
        self.assertIsNone(trainer.train_dataloader._iterator)

    def test_prepared_dataloader_matches_engine_device(self):
        trainer = self._build_trainer(max_iters=1, eval_iters=0)
        data, target = next(trainer.train_dataloader)
        self.assertEqual(data.device, trainer.engine.device)
        self.assertEqual(target.device, trainer.engine.device)

    def test_true_bf16_casts_model_parameters(self):
        engine = OharaEngine(
            EngineConfig(precision=PrecisionConfig(mode=PrecisionMode.BF16_TRUE))
        )
        model = engine.prepare(nn.Linear(4, 4))
        self.assertEqual(next(model.parameters()).dtype, torch.bfloat16)

    def test_finite_dataloader_cycles_across_epochs(self):
        engine = OharaEngine(EngineConfig(precision=PrecisionConfig(mode=PrecisionMode.FP32)))
        model = engine.prepare(EchoModel(vocab_size=16))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        optimizer = engine.prepare_optimizers(optimizer)[0]
        train_loader = engine.prepare_dataloaders(
            DataLoader(FiniteEchoDataset(), batch_size=2, shuffle=True)
        )
        val_loader = engine.prepare_dataloaders(DataLoader(FiniteEchoDataset(), batch_size=2))
        trainer = Trainer(
            engine=engine,
            model=model,
            optimizer=optimizer,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            get_lr=lambda _: 1e-3,
            micro_batch=1,
            max_iters=5,
            eval_iters=0,
            save_ckpt_iters=0,
            print_every=100,
            eval_val_batches=1,
        )
        trainer.train()
        self.assertEqual(trainer.train_dataloader.idx, 2)
        self.assertEqual(trainer.train_tokens_seen, 64)

    def test_train_scales_group_learning_rates_and_muon_hyperparameters(self):
        trainer = self._build_trainer(max_iters=1, eval_iters=0)
        group = trainer.optimizer.param_groups[0]
        group["lr_scale"] = 3.0
        group["kind"] = "muon"
        group["momentum"] = 0.1
        group["weight_decay"] = 0.0
        trainer.get_lr = lambda _: 0.02
        trainer.get_optimizer_hparams = lambda _: {
            "momentum": 0.91,
            "weight_decay": 0.12,
        }

        trainer.train()

        self.assertEqual(group["lr"], 0.06)
        self.assertEqual(group["momentum"], 0.91)
        self.assertEqual(group["weight_decay"], 0.12)

    def test_final_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_path = Path(tmp, "model.pt")
            trainer = self._build_trainer(max_iters=2, eval_iters=0)
            trainer.save_ckpt_iters = 1
            trainer.checkpoint_path = checkpoint_path
            trainer.train()

            payload = trainer.engine.load(checkpoint_path)
            self.assertEqual(payload["idx"], 2)
            self.assertIn("optimizer", payload)
            self.assertIn("torch_rng_state", payload)
            self.assertEqual(payload["train_batches_consumed"], 2)
            self.assertEqual(payload["gradient_accumulation_steps"], 1)
            self.assertEqual(list(Path(tmp).glob("*.tmp-*")), [])

            saved_scale = trainer.model.scale.detach().clone()
            with torch.no_grad():
                trainer.model.scale.zero_()
            trainer.engine.load(
                checkpoint_path,
                {"model": trainer.model, "optimizer": trainer.optimizer},
            )
            self.assertTrue(torch.equal(trainer.model.scale, saved_scale))

    def test_scaled_overflow_skips_update_without_aborting(self):
        trainer = self._build_trainer(max_iters=1, eval_iters=0)
        trainer.engine._scaler = torch.amp.GradScaler("cpu", init_scale=1e38)
        trainer.grad_clip_norm = 1.0
        before = trainer.model.scale.detach().clone()
        old_scale = trainer.engine._scaler.get_scale()
        trainer.model.balancer = MoE(2, 4, num_experts=2, num_experts_per_tok=1)
        trainer.model.balancer.qb_samples = torch.full((3, 2), float("inf"))
        calls = []
        trainer.apply_router_balancing = lambda model: calls.append(model)
        # A backward hook causes an overflow while the forward loss is finite.
        hook = trainer.model.scale.register_hook(lambda gradient: gradient * float("inf"))
        try:
            trainer.train()
        finally:
            hook.remove()
        torch.testing.assert_close(trainer.model.scale, before)
        self.assertLess(trainer.engine._scaler.get_scale(), old_scale)
        self.assertEqual(calls, [])
        self.assertEqual(trainer.model.balancer.qb_samples.numel(), 0)

    def test_resume_timing_warmup_is_relative_to_restart(self):
        trainer = self._build_trainer(max_iters=20, eval_iters=0)
        trainer._start_iter = 15
        trainer.timing_warmup_steps = 2
        trainer._compute_perf_metrics(16, 10)
        trainer._compute_perf_metrics(17, 10)
        self.assertEqual(trainer.timed_steps, 0)
        trainer._compute_perf_metrics(18, 2)
        self.assertEqual(trainer.total_training_time_s, 2)

    def test_peak_lookup_distinguishes_l40s(self):
        trainer = self._build_trainer(max_iters=1, eval_iters=0)
        trainer.engine = SimpleNamespace(device=torch.device("cuda:0"))
        with patch("torch.cuda.is_available", return_value=True), patch(
            "torch.cuda.get_device_name", return_value="NVIDIA L40S"
        ):
            self.assertEqual(trainer._infer_peak_flops(), 3.62e14)

    def test_mfu_accounts_for_all_tp_devices_and_measured_window(self):
        trainer = self._build_trainer(max_iters=20, eval_iters=0)
        trainer.engine = SimpleNamespace(world_size=4)
        trainer.world_size = 1
        trainer.peak_flops = 100
        trainer.flops_per_token = 1
        trainer.timing_warmup_steps = 0
        speed, mfu, eta, average = trainer._compute_perf_metrics(
            3, 2, steps=3, tokens=600,
        )
        self.assertEqual(speed, 100)
        self.assertEqual(mfu, 25)
        self.assertEqual(eta, 34)
        self.assertEqual(average, 2)
        self.assertEqual(trainer.total_training_time_s, 6)
        self.assertEqual(trainer.timed_steps, 3)

    def test_logging_interval_preserves_updates_without_device_wide_waits(self):
        frequent = self._build_trainer(max_iters=5, eval_iters=0)
        infrequent = self._build_trainer(max_iters=5, eval_iters=0)
        frequent.micro_batch = infrequent.micro_batch = 2
        infrequent.print_every = 100
        frequent.train()
        with patch.object(infrequent.engine, "synchronize") as synchronize:
            infrequent.train()
        synchronize.assert_not_called()
        torch.testing.assert_close(frequent.model.scale, infrequent.model.scale)
        self.assertEqual(frequent.train_tokens_seen, infrequent.train_tokens_seen)
        for key in ("exp_avg", "exp_avg_sq", "step"):
            torch.testing.assert_close(
                frequent.optimizer.state[frequent.model.scale][key],
                infrequent.optimizer.state[infrequent.model.scale][key],
            )

    def test_nonfinite_backward_without_clipping_stops_before_optimizer(self):
        with patch("torch.cuda.is_available", return_value=False):
            trainer = self._build_trainer(max_iters=2, eval_iters=0)
        trainer.print_every = 100
        trainer.model.scale.register_hook(lambda grad: torch.full_like(grad, float("nan")))
        with patch.object(trainer.engine, "optimizer_step") as step:
            with self.assertRaisesRegex(RuntimeError, "Non-finite"):
                trainer.train()
        step.assert_not_called()
        trainer.close()

    def test_nonfinite_unlogged_step_stops_before_optimizer(self):
        # The catchable exception is a CPU contract. CUDA's asynchronous assert
        # aborts its device context and must be exercised in a separate process.
        with patch("torch.cuda.is_available", return_value=False):
            trainer = self._build_trainer(max_iters=5, eval_iters=0)
        trainer.print_every = 100
        trainer.model.scale.data.fill_(float("nan"))
        with patch.object(trainer.engine, "optimizer_step") as step:
            with self.assertRaisesRegex(RuntimeError, "Non-finite"):
                trainer.train()
        step.assert_not_called()
        trainer.close()

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_nonfinite_guard_fails_in_isolated_process(self):
        script = """
import torch
from ohara.trainer import Trainer
Trainer._check_device_condition(torch.tensor(False, device="cuda"), "Non-finite test")
torch.cuda.synchronize()
"""
        result = subprocess.run(
            ["uv", "run", "--active", "--no-sync", "python", "-c", script],
            capture_output=True, text=True, timeout=90,
            env={**os.environ, "CUDA_LAUNCH_BLOCKING": "1"},
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Non-finite test", result.stderr)

    def test_evaluation_preserves_stateful_training_cursor(self):
        class StatefulEcho(EchoDataset):
            def __init__(self):
                super().__init__()
                self.cursor = 0

            def state_dict(self):
                return {"cursor": self.cursor}

            def load_state_dict(self, state):
                self.cursor = state["cursor"]

            def __iter__(self):
                position = self.cursor
                while True:
                    value = torch.full((8,), position % 16, dtype=torch.long)
                    position += 1
                    self.cursor = position
                    yield value, value.clone()

        from ohara.utils import BetterCycle

        trainer = self._build_trainer(max_iters=1, eval_iters=0)
        dataset = StatefulEcho()
        trainer.train_dataloader = BetterCycle(DataLoader(dataset, batch_size=2))
        next(trainer.train_dataloader)
        self.assertEqual(dataset.cursor, 2)
        trainer.evaluate(trainer.train_dataloader, 2)
        self.assertEqual(dataset.cursor, 2)
        inputs, _ = next(trainer.train_dataloader)
        self.assertEqual(inputs[:, 0].tolist(), [2, 3])
        trainer.close()


if __name__ == "__main__":
    unittest.main()
