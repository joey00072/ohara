"""MLP and GLU variants from https://arxiv.org/abs/2002.05202."""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F

from ohara.modules.activations import ACT2FN


def _hidden_dim(dim: int, hidden_dim: int | None, multiple_of: int) -> int:
    if hidden_dim is not None:
        return hidden_dim
    width = int(8 * dim / 3)
    return multiple_of * ((width + multiple_of - 1) // multiple_of)


def _reset_projections(module, inputs, init_std, factor):
    in_std = init_std or module.dim**-0.5
    out_std = (init_std or module.hidden_dim**-0.5) / factor
    for layer in inputs:
        nn.init.trunc_normal_(layer.weight, std=in_std, a=-3 * in_std, b=3 * in_std)
    nn.init.trunc_normal_(module.down.weight, std=out_std, a=-3 * out_std, b=3 * out_std)


class MLP(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        multiple_of: int = 4,
        dropout: float | None = None,
        activation_fn: str = "silu",
        bias: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.hidden_dim = _hidden_dim(dim, hidden_dim, multiple_of)

        self.up = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.down = nn.Linear(self.hidden_dim, dim, bias=bias)
        self.activation_fn = ACT2FN[activation_fn]

        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, x):
        x = self.up(x)
        x = self.activation_fn(x)
        x = self.down(x)
        x = self.dropout(x)
        return x

    def reset_parameters(self, init_std=None, factor=1.0):
        _reset_projections(self, (self.up,), init_std, factor)


class GLU(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        multiple_of: int = 4,
        dropout: float | None = None,
        activation_fn: str = "silu",
        bias: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__()
        self.dim = dim
        self.hidden_dim = _hidden_dim(dim, hidden_dim, multiple_of)

        self.up = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.gate = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.down = nn.Linear(self.hidden_dim, dim, bias=bias)

        self.activation = ACT2FN[activation_fn]
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, x):
        up = self.up(x)
        gate = self.gate(x)
        down = self.down(self.activation(gate) * up)
        return self.dropout(down)

    def reset_parameters(self, init_std=None, factor=1.0):
        _reset_projections(self, (self.up, self.gate), init_std, factor)


class SwiGLU(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        multiple_of: int = 4,
        dropout: float | None = None,
        bias: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.hidden_dim = _hidden_dim(dim, hidden_dim, multiple_of)

        self.up = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.down = nn.Linear(self.hidden_dim, dim, bias=bias)
        self.gate = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, x):
        return self.dropout(self.down(F.silu(self.gate(x)) * self.up(x)))

    def reset_parameters(self, init_std=None, factor=1.0):
        _reset_projections(self, (self.up, self.gate), init_std, factor)


class _BilinearBase(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        multiple_of: int = 4,
        dropout: float | None = None,
        bias: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.hidden_dim = _hidden_dim(dim, hidden_dim, multiple_of)

        self.w1 = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.w2 = nn.Linear(self.hidden_dim, dim, bias=bias)
        self.w3 = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()


class BiLinear(_BilinearBase):
    def forward(self, x):
        return self.dropout(self.w2(self.w1(x) * self.w3(x)))


class ReGLU(_BilinearBase):
    def forward(self, x):
        return self.dropout(self.w2(F.relu(self.w1(x)) * self.w3(x)))


class GEGLU(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        multiple_of: int = 4,
        dropout: float | None = None,
        bias: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.hidden_dim = _hidden_dim(dim, hidden_dim, multiple_of)

        self.gate = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.up = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.down = nn.Linear(self.hidden_dim, dim, bias=bias)

        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, x):
        return self.dropout(self.down(F.gelu(self.gate(x)) * self.up(x)))


MLP_MAP = {
    "swiglu": SwiGLU,
    "mlp": MLP,
    "glu": GLU,
    "bilinear": BiLinear,
    "reglu": ReGLU,
    "geglu": GEGLU,
}
