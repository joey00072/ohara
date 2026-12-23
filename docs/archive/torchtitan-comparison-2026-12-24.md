# TorchTitan comparison, December 24, 2026

We compared Ohara `74657fe` with PyTorch TorchTitan `716a70c5` and reproduced
six training and checkpoint issues. The links below pin the reference code.
The regression tests exercise Ohara independently of a TorchTitan checkout.

| TorchTitan behavior | Ohara reproduction and fix |
| --- | --- |
| [Validation counts distinct inputs across data ranks](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/components/validator.py#L348-L357) | Two tensor-parallel ranks counted three labels as six. `1f3b42d` reduces all five validation totals together across data ranks only. |
| [The synchronous checkpointer uses distributed checkpoint save](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/components/checkpointer/dcp.py#L327-L331) | A failed rank-zero file write left peers waiting at a barrier. `76aafc0` broadcasts the outcome so all ranks can retry. Ohara retains its portable single-file format. |
| [Expert bias persists in FP32](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/models/common/moe/moe.py#L819-L824) | Rounding a bias of 1.0001 to 1 changed the winning expert. `08191dc` keeps the bias in FP32 on safetensors export and load for both MoE implementations. |
| [Streaming checkpoints retain a pending Hugging Face cursor](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/components/data/sources.py#L256-L290) | Two resumes within one packed document replayed earlier rows. `e4685aa` preserves the cursor until the next source read and identifies the active split before the first batch. |
| [The optimizer verifies loss and gradient norm before updating](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/components/optim/optim.py#L186-L215) | A finite loss could produce a NaN gradient with clipping off. `991ad64` checks local gradients and coordinates the result across ranks. The trainer and distillation loop both discard router statistics on a skipped GradScaler update. |
| [Validation builds a separate iterator](https://github.com/pytorch/torchtitan/blob/716a70c5eb2a45e6eb6c529ea023efc58d530c68/torchtitan/components/validator.py#L308-L322) | Evaluating training data reset live workers and advanced sampler state. `21af0f8` isolates the worker iterator, preserves generators and avoids advancing the training epoch. |

## Verification

At `21af0f8`, the full suite with Flash Linear Attention 0.5.2 passed 549 tests
and four subtests. Seven tests required two CUDA GPUs and were skipped on
the single-GPU host. Ruff and the lockfile check passed.

Run the focused regressions from the Ohara root with `uv sync` followed by

```bash
uv run pytest -q tests/test_distributed.py tests/test_runtime_checkpoint_review.py \
  tests/test_export_safetensors.py tests/test_data_resume.py tests/test_trainer.py \
  tests/test_distill.py tests/test_training_resume_integration.py
```

Distributed checks used two CPU processes with Gloo. The write-failure test
assumes rank zero can still communicate after the filesystem error. It covers
failure and retry with a live process group. A lost rank requires recovery by
the launcher. Exact streaming resume still requires zero worker processes.
