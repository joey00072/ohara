import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .pscan import pscan


def scan(x: Tensor, h: Tensor) -> Tensor:
    # pscan expects (batch, time, channels, state); each channel has one state.
    return pscan(x.unsqueeze(-1), h.unsqueeze(-1)).squeeze(-1)


class RG_LRU(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.input_proj = nn.Linear(dim, dim)
        self.gate_proj = nn.Linear(dim, dim)
        self.forget_lambda = nn.Parameter(torch.linspace(-4.323, -9, dim))

        # Recurrence scaling constant from the paper.
        self.C = 8
        self.reset_parameters()

    def forward(self, x: Tensor, *args, **kwargs) -> Tensor:
        input_gate: torch.Tensor = self.input_proj(x)
        recurrence_gate: torch.Tensor = self.gate_proj(x)

        # h[t] = alpha[t] * h[t - 1] + beta[t] * input_gate[t] * x[t]
        alpha = (-self.C * F.softplus(self.forget_lambda) * recurrence_gate.sigmoid()).exp()

        beta = (1 - alpha**2 + 1e-6).sqrt()
        xbeta: Tensor = beta * input_gate.sigmoid() * x
        return scan(alpha, xbeta)

    def reset_parameters(self, init_std=None):
        init_std = init_std or (self.dim ** (-0.5))

        for w in [self.input_proj, self.gate_proj]:
            nn.init.trunc_normal_(
                w.weight,
                mean=0.0,
                std=init_std,
                a=-3 * init_std,
                b=3 * init_std,
            )


class Hawk(nn.Module):
    def __init__(self, *, dim: int = 1024, expansion_factor: float = 1.5, kernel_size: int = 4):
        super().__init__()
        self.dim = dim
        self.hidden = int(dim * expansion_factor)
        self.proj = nn.Linear(dim, 2 * self.hidden, bias=False)
        self.conv = nn.Conv1d(
            in_channels=self.hidden,
            out_channels=self.hidden,
            bias=True,
            kernel_size=kernel_size,
            groups=self.hidden,
            padding=kernel_size - 1,
        )
        self.linear_rnn = RG_LRU(self.hidden)
        self.output = nn.Linear(self.hidden, dim, bias=False)

        self.reset_parameters()

    def forward(self, x: Tensor) -> Tensor:
        sequence_length = x.size(1)
        gate, x = self.proj(x).chunk(2, dim=-1)
        x = self.conv(x.mT)[..., :sequence_length].mT
        h = self.linear_rnn(x)
        x = self.output(F.gelu(gate) * h)
        return x

    def reset_parameters(self, init_std=None):
        init_std = init_std or (self.dim ** (-0.5))

        nn.init.trunc_normal_(
            self.proj.weight,
            mean=0.0,
            std=init_std,
            a=-3 * init_std,
            b=3 * init_std,
        )

        out_std = self.hidden ** (-0.5)
        nn.init.trunc_normal_(
            self.output.weight,
            mean=0.0,
            std=out_std,
            a=-3 * out_std,
            b=3 * out_std,
        )
