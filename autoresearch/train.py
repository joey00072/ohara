"""Single-GPU pretraining run scored by validation bits per byte. Edit freely.

    uv run python autoresearch/train.py

Trains for prepare.TIME_BUDGET seconds of optimizer-step time, evaluates with
prepare.evaluate_bpb, and prints a summary block that starts with ``---``.
The model, optimizer, schedule, and hyperparameters below are all fair game.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare import SEQ_LEN, TIME_BUDGET, VOCAB_SIZE, TrainBatches, check_prepared, evaluate_bpb

# -----------------------------------------------------------------------------
# Hyperparameters

DEPTH = 8
ASPECT_RATIO = 64  # model width = DEPTH * ASPECT_RATIO
HEAD_DIM = 128
DEVICE_BATCH_SIZE = 32  # sequences per micro-batch
TOTAL_BATCH_SIZE = 2**18  # tokens per optimizer step
MATRIX_LR = 0.02  # Muon
EMBEDDING_LR = 0.3  # AdamW, scaled by 1/sqrt(width / 768)
UNEMBEDDING_LR = 0.008  # AdamW, scaled by 1/sqrt(width / 768)
SCALAR_LR = 0.5  # AdamW
WEIGHT_DECAY = 0.2  # Muon cautious weight decay, cosine-decayed to zero
WARMUP_RATIO = 0.02  # fraction of the time budget spent warming up the LR
WARMDOWN_RATIO = 0.5  # fraction of the time budget spent decaying the LR
FINAL_LR_FRAC = 0.05
WARMUP_STEPS_UNTIMED = 10  # first steps (compilation) do not count toward the budget
SEED = 42

# -----------------------------------------------------------------------------
# Model


@dataclass
class GPTConfig:
    vocab_size: int = VOCAB_SIZE
    seq_len: int = SEQ_LEN
    n_layer: int = DEPTH
    n_embd: int = DEPTH * ASPECT_RATIO
    n_head: int = max(1, DEPTH * ASPECT_RATIO // HEAD_DIM)


def norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos + x2 * sin, x2 * cos - x1 * sin], dim=-1)


class Attention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_head, self.head_dim).unbind(2)
        q, k = norm(apply_rotary(q, cos, sin)), norm(apply_rotary(k, cos, sin))
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(F.relu(self.fc(x)).square())


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.attn = Attention(config)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(norm(x), cos, sin)
        return x + self.mlp(norm(x))


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layer))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Per-layer residual and input-embedding mixing scalars (modded-nanogpt).
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        head_dim = config.n_embd // config.n_head
        inv_freq = 1.0 / 100_000 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        freqs = torch.outer(torch.arange(config.seq_len, dtype=torch.float32), inv_freq)
        self.register_buffer("cos", freqs.cos()[None, :, None, :], persistent=False)
        self.register_buffer("sin", freqs.sin()[None, :, None, :], persistent=False)

    @torch.no_grad()
    def init_weights(self) -> None:
        width = self.config.n_embd
        bound = 3**0.5 * width**-0.5  # uniform with std 1/sqrt(width)
        nn.init.normal_(self.wte.weight, std=0.8)
        nn.init.normal_(self.lm_head.weight, std=0.001)
        for block in self.blocks:
            nn.init.uniform_(block.attn.qkv.weight, -bound, bound)
            nn.init.zeros_(block.attn.proj.weight)
            nn.init.uniform_(block.mlp.fc.weight, -0.4 * bound, 0.4 * bound)
            nn.init.zeros_(block.mlp.proj.weight)
        n = self.config.n_layer
        for i in range(n):
            self.resid_lambdas[i] = 1.15 - 0.10 * i / max(n - 1, 1)
            self.x0_lambdas[i] = 0.20 - 0.15 * i / max(n - 1, 1)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.size(1)
        cos, sin = self.cos[:, :T].to(torch.bfloat16), self.sin[:, :T].to(torch.bfloat16)
        x = x0 = norm(self.wte(idx))
        for i, block in enumerate(self.blocks):
            x = block(self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0, cos, sin)
        logits = self.lm_head(norm(x)).float()
        return 15 * torch.tanh(logits / 15)  # logit soft-capping

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def flops_per_token(self) -> float:
        matmul = sum(p.numel() for p in self.blocks.parameters()) + self.lm_head.weight.numel()
        attention = 12 * self.config.n_layer * self.config.n_embd * self.config.seq_len
        return 6 * matmul + attention


# -----------------------------------------------------------------------------
# Optimizer: Muon for block matrices, AdamW for everything else.

# Polar Express coefficients for five iterations (arXiv:2505.16932).
POLAR_EXPRESS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


@torch.compile(dynamic=False, fullgraph=True)
def muon_update(grads, params, momentum_buffer, second_moment, momentum, lr, wd, beta2):
    """Nesterov momentum, orthogonalization, NorMuon scaling, cautious decay."""
    momentum_buffer.lerp_(grads, 1 - momentum)
    g = grads.lerp(momentum_buffer, momentum)
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    tall = g.size(-2) > g.size(-1)
    for a, b, c in POLAR_EXPRESS:
        A = X.mT @ X if tall else X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + (X @ B if tall else B @ X)
    g = X.float()
    reduce_dim = -1 if g.size(-2) >= g.size(-1) else -2
    v_mean = g.square().mean(dim=reduce_dim, keepdim=True)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * g.size(reduce_dim)).sqrt()
    second_moment.lerp_(v_mean, 1 - beta2)
    step = second_moment.clamp_min(1e-10).rsqrt()
    v_norm_new = ((v_mean * g.size(reduce_dim)) * step.square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    g = g * step * (v_norm / v_norm_new.clamp_min(1e-10))
    mask = (g * params) >= 0
    params.sub_(lr * g + lr * wd * params * mask)


class MuonAdamW(torch.optim.Optimizer):
    def __init__(self, param_groups: list[dict]):
        super().__init__(param_groups, defaults={})

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            if group["kind"] == "adamw":
                self._adamw(group)
            else:
                self._muon(group)

    def _adamw(self, group: dict) -> None:
        beta1, beta2 = group["betas"]
        for p in group["params"]:
            state = self.state[p]
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            p.mul_(1 - group["lr"] * group["weight_decay"])
            state["exp_avg"].lerp_(p.grad, 1 - beta1)
            state["exp_avg_sq"].lerp_(p.grad.square(), 1 - beta2)
            bias1 = 1 - beta1 ** state["step"]
            bias2 = 1 - beta2 ** state["step"]
            denom = (state["exp_avg_sq"] / bias2).sqrt() + group["eps"]
            p.addcdiv_(state["exp_avg"], denom, value=-group["lr"] / bias1)

    def _muon(self, group: dict) -> None:
        params = group["params"]
        state = self.state[params[0]]
        stacked = torch.stack(params)
        if not state:
            rows, cols = stacked.shape[-2:]
            state["momentum_buffer"] = torch.zeros_like(stacked)
            shape = (len(params), rows, 1) if rows >= cols else (len(params), 1, cols)
            state["second_moment"] = torch.zeros(shape, device=stacked.device)
        rows, cols = stacked.shape[-2:]
        lr = group["lr"] * max(1.0, rows / cols) ** 0.5
        muon_update(
            torch.stack([p.grad for p in params]), stacked, state["momentum_buffer"],
            state["second_moment"], torch.tensor(group["momentum"]), torch.tensor(lr),
            torch.tensor(group["weight_decay"]), torch.tensor(group["beta2"]),
        )
        torch._foreach_copy_(params, list(stacked.unbind(0)))


def build_optimizer(model: GPT) -> MuonAdamW:
    scale = (model.config.n_embd / 768) ** -0.5
    groups = [
        dict(kind="adamw", params=[model.lm_head.weight], lr=UNEMBEDDING_LR * scale,
             betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
        dict(kind="adamw", params=[model.wte.weight], lr=EMBEDDING_LR * scale,
             betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001),
        dict(kind="adamw", params=[model.resid_lambdas], lr=SCALAR_LR * 0.01,
             betas=(0.8, 0.95), eps=1e-10, weight_decay=0.05),
        dict(kind="adamw", params=[model.x0_lambdas], lr=SCALAR_LR,
             betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
    ]
    matrices = list(model.blocks.parameters())
    for shape in sorted({p.shape for p in matrices}):
        groups.append(dict(kind="muon", params=[p for p in matrices if p.shape == shape],
                           lr=MATRIX_LR, momentum=0.95, beta2=0.9, weight_decay=WEIGHT_DECAY))
    optimizer = MuonAdamW(groups)
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    return optimizer


# -----------------------------------------------------------------------------
# Schedules, as functions of the fraction of the time budget used.


def lr_multiplier(progress: float) -> float:
    if progress < WARMUP_RATIO:
        return (progress + 1e-3) / WARMUP_RATIO
    if progress < 1 - WARMDOWN_RATIO:
        return 1.0
    decay = (1 - progress) / WARMDOWN_RATIO
    return decay + (1 - decay) * FINAL_LR_FRAC


def muon_momentum(progress: float) -> float:
    warmup = min(progress / 0.3, 1.0)
    momentum = 0.85 + 0.12 * warmup
    if progress > 1 - WARMDOWN_RATIO:
        decay = (progress - (1 - WARMDOWN_RATIO)) / WARMDOWN_RATIO
        momentum = 0.97 - 0.07 * decay
    return momentum


# -----------------------------------------------------------------------------
# Training


def main() -> None:
    total_start = time.perf_counter()
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    check_prepared()

    model = GPT(GPTConfig()).to(device)
    model.init_weights()
    optimizer = build_optimizer(model)
    compiled = torch.compile(model, dynamic=False)
    tokens_per_micro = DEVICE_BATCH_SIZE * SEQ_LEN
    assert TOTAL_BATCH_SIZE % tokens_per_micro == 0
    grad_accum = TOTAL_BATCH_SIZE // tokens_per_micro
    batches = TrainBatches(DEVICE_BATCH_SIZE, device, seed=SEED)
    print(f"params: {model.num_params():,} | width {model.config.n_embd} | heads {model.config.n_head} "
          f"| grad_accum {grad_accum}", flush=True)

    peak_flops = 312e12  # A100 bf16 dense
    training_time = 0.0
    step = 0
    x, y = next(batches)
    while True:
        progress = min(training_time / TIME_BUDGET, 1.0)
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(grad_accum):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = compiled(x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
            (loss / grad_accum).backward()
            x, y = next(batches)
        multiplier = lr_multiplier(progress)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * multiplier
            if group["kind"] == "muon":
                group["momentum"] = muon_momentum(progress)
                group["weight_decay"] = WEIGHT_DECAY * 0.5 * (1 + math.cos(math.pi * progress))
        optimizer.step()
        model.zero_grad(set_to_none=True)
        loss_value = loss.item()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        step += 1
        if not math.isfinite(loss_value) or loss_value > 100:
            print(f"FAIL: loss is {loss_value} at step {step}", flush=True)
            raise SystemExit(1)
        if step > WARMUP_STEPS_UNTIMED:
            training_time += elapsed
        if step % 25 == 0:
            mfu = 100 * model.flops_per_token() * TOTAL_BATCH_SIZE / elapsed / peak_flops
            print(f"step {step:5d} | loss {loss_value:.4f} | lrm {multiplier:.3f} | "
                  f"{elapsed * 1000:.0f}ms | mfu {mfu:.1f}% | {progress:.1%}", flush=True)
        if training_time >= TIME_BUDGET:
            break

    val_bpb = evaluate_bpb(compiled)
    timed_steps = step - WARMUP_STEPS_UNTIMED
    mfu = 100 * model.flops_per_token() * TOTAL_BATCH_SIZE * timed_steps / training_time / peak_flops
    print("---")
    print(f"val_bpb:          {val_bpb:.6f}")
    print(f"training_seconds: {training_time:.1f}")
    print(f"total_seconds:    {time.perf_counter() - total_start:.1f}")
    print(f"peak_vram_mb:     {torch.cuda.max_memory_allocated() / 2**20:.1f}")
    print(f"mfu_percent:      {mfu:.2f}")
    print(f"total_tokens_M:   {step * TOTAL_BATCH_SIZE / 1e6:.1f}")
    print(f"num_steps:        {step}")
    print(f"num_params_M:     {model.num_params() / 1e6:.1f}")
    print(f"depth:            {DEPTH}")


if __name__ == "__main__":
    main()
