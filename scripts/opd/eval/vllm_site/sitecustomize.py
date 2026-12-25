"""Eval-only: the OPD eval watcher's vLLM servers get this directory on PYTHONPATH (watch.py ``Servers``).

``ohara.kernels.rope._norm_rotary`` takes the token count, the strides and the row count as ``tl.constexpr``, so
on vLLM every new token count of a mixed prefill/decode batch compiles a new kernel (~1-8 s each, the engine
stalls meanwhile: INCIDENTS E4 on ohara.serve, same on the plugin; generation throughput 0-1500 tok/s per GPU
at 255 running requests). Once ``ohara.kernels.rope`` is imported this swaps in the same kernel body with those
values as runtime ints (``scripts/eval/posttrain/kernel_patches.py``, bit-identical there). Nothing else changes.
"""

import importlib.abc
import importlib.util
import os
import sys

_TARGET = "ohara.kernels.rope"


def _dynamic_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _norm_rotary(X, W, COS, SIN, OUT, T, H: tl.constexpr, D: tl.constexpr, SB, ST, SH,
                     R: tl.constexpr, EPS: tl.constexpr, ROWS, BD: tl.constexpr, BM: tl.constexpr):
        row = tl.program_id(0) * BM + tl.arange(0, BM)
        col = tl.arange(0, BD)
        pos = row // H % T
        base = row // (H * T) * SB + pos * ST + row % H * SH
        mask = (row < ROWS)[:, None] & (col < D)[None, :]
        x = tl.load(X + base[:, None] + col[None, :], mask, 0).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
        w = tl.load(W + col, col < D, 0).to(tl.float32) + 1
        y = (x * r[:, None] * w[None, :]).to(OUT.dtype.element_ty).to(tl.float32)
        partner = tl.where(col < R // 2, col + R // 2, col - R // 2)
        yp = tl.gather(y, tl.broadcast_to(partner[None, :], (BM, BD)), axis=1)
        pair = col % (R // 2)
        cmask = (row < ROWS)[:, None] & (col < R)[None, :]
        c = tl.load(COS + pos[:, None] * (R // 2) + pair[None, :], cmask, 0)
        s = tl.load(SIN + pos[:, None] * (R // 2) + pair[None, :], cmask, 0)
        rotated = y * c + tl.where(col < R // 2, -yp, yp) * s
        tl.store(OUT + row[:, None] * D + col[None, :], tl.where(col[None, :] < R, rotated, y), mask)

    return _norm_rotary


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        if getattr(module, "triton", None) is not None and hasattr(module, "_norm_rotary"):
            module._norm_rotary = _dynamic_kernel()
            print(f"[opd-eval sitecustomize] pid {os.getpid()}: runtime-shape _norm_rotary installed", flush=True)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _Loader(spec.loader)
        return spec


if os.environ.get("OPD_EVAL_NORM_ROTARY_PATCH", "1") == "1":
    sys.meta_path.insert(0, _Finder())
