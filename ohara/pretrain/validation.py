"""In-trainer validation: loss and bits per byte per source of a manifest, every N steps.

    validator = Validator(cfg.eval, model_cfg, mesh)        # cfg.eval.source = data/val.json
    metrics = validator.run(run, autocast, step)           # {"val/<source>/loss", ".../bpb", ...}

Each source is read from its start on every evaluation (a fixed token set, so evaluations are
comparable), sharded over the sequence readers like training data. The forward runs eager under
``torch.compiler.set_stance("force_eager")`` and ``no_grad``: compiled graphs and CUDA-graph
pools are neither recompiled nor re-recorded for inference shapes. bpb = summed nats /
(ln 2 x UTF-8 bytes of the targets), special tokens count 0 bytes. Router statistics and QB
samples are not recorded (eval mode).
"""

from __future__ import annotations

import math

import torch
import torch.distributed as dist

from .data import MixtureBatches, load_manifest


def token_bytes(tokenizer_name, vocab_size):
    from ohara.tokenizer import get_token_bytes, get_tokenizer

    table = get_token_bytes(get_tokenizer(hf_name=tokenizer_name)).float()
    if vocab_size > table.numel():  # padded vocabulary rows are never targets
        table = torch.nn.functional.pad(table, (0, vocab_size - table.numel()))
    return table[:vocab_size]


class Validator:
    """``cfg.source``: a manifest (one validation stream per source), or one token file (an
    ohara.tokenbin ``.bin``, e.g. scaling_climbmix/validation.bin: a single source named after the
    file's directory)."""

    def __init__(self, cfg, model_cfg, mesh, seq_len, table=None, prefix="val"):
        self.cfg, self.mesh, self.prefix = cfg, mesh, prefix
        self.loaders = {}
        if str(cfg.source).endswith(".bin"):
            from pathlib import Path

            from .loader import TokenBinBatches

            name = Path(cfg.source).parent.name or "validation"
            self.loaders[name] = TokenBinBatches(cfg.source, seq_len, cfg.micro_batch, mesh.batch_rank,
                                                 mesh.dims.batch, seed=0)
        else:
            manifest = load_manifest(cfg.source)
            names = [n for n in manifest["sources"] if not cfg.sources or n in cfg.sources]
            for name in names:
                single = {"root": manifest["root"], "sources": {name: manifest["sources"][name]},
                          "phases": [{"start_tokens": 0, "weights": {name: 1.0}}]}
                self.loaders[name] = MixtureBatches(single, seq_len, cfg.micro_batch, mesh.batch_rank,
                                                    mesh.dims.batch, seed=0, prefetch=0)
        self.start = {name: loader.state_dict() for name, loader in self.loaders.items()}
        table = token_bytes(cfg.tokenizer, model_cfg.vocab_size) if table is None else table
        self.bytes = table.to(mesh.device)

    @torch.no_grad()
    def run(self, run, autocast, loss_chunk_size):
        from ohara.kernels import attention as attention_kernels

        model, device = run.model, self.mesh.device
        sums = torch.zeros(len(self.loaders), 3, dtype=torch.float64, device=device)  # nats, tokens, bytes
        model.eval()
        try:
            if run.step_sharded is not None:
                run.step_sharded.gather()
            with torch.compiler.set_stance("force_eager"), autocast:
                for row, (name, loader) in enumerate(self.loaders.items()):
                    loader.load_state_dict(self.start[name])
                    for _ in range(self.cfg.batches):
                        inputs, targets = loader.next_batch()
                        inputs, targets = inputs.to(device), targets.to(device)
                        attention_kernels.clear_plans()
                        output = run.module(inputs, targets, loss_chunk_size=loss_chunk_size)
                        count = targets.numel()
                        nats = (output.loss - output.auxiliary_loss).double() * count
                        sums[row] += torch.stack([nats, torch.tensor(float(count), device=device, dtype=torch.float64),
                                                  self.bytes[targets].sum().double()])
        finally:
            if run.step_sharded is not None:
                run.step_sharded.release()
            attention_kernels.clear_plans()
            model.train()
        if self.mesh.dims.data > 1:
            dist.all_reduce(sums, group=self.mesh.data_group)
        # CP ranks of a reader see the same sequences: duplicates scale nats, tokens and bytes alike.
        values = sums.tolist()
        metrics = {}
        for (name, _), (nats, tokens, nbytes) in zip(self.loaders.items(), values):
            metrics[f"{self.prefix}/{name}/loss"] = nats / max(tokens, 1)
            metrics[f"{self.prefix}/{name}/bpb"] = nats / (math.log(2) * max(nbytes, 1))
        total = [sum(v[i] for v in values) for i in range(3)]
        metrics[f"{self.prefix}/loss"] = total[0] / max(total[1], 1)
        metrics[f"{self.prefix}/bpb"] = total[0] / (math.log(2) * max(total[2], 1))
        return metrics
