"""Turn off Triton integer specialization for the shape-dependent runtime args of the ohara kernels the engine runs.

Triton compiles one binary per combination of (arg % 16 == 0, arg == 1) over every integer argument. Token counts and
sequence lengths change every serving step, so these kernels kept compiling new specializations (hundreds per engine,
never covered by a precompiled bundle). ``do_not_specialize`` on exactly those args gives one binary per kernel; the
math is unchanged (the hints only steer index arithmetic / vectorization). Strides, pointers and per-model sizes stay
specialized. Applied once per process before any launch, identically in bundle builds and serving (cache keys match).
OHARA_VLLM_TRITON_SPECIALIZE=1 keeps Triton's default (A/B only).
"""

import importlib
import os

RUNTIME_INTS = {
    "ohara.kernels.attention": {
        "_window_fwd": ("TQ", "TK"),
        "_sparse_plan": ("TQ", "TK", "NBLK"),
        "_union_fwd": ("TQ", "TK", "NBLK"),
        "_pair_fwd": ("TQ", "TK", "NBLK"),
        "_selection_probs": ("TQ", "TK", "C0", "NK"),
        "_select_rows": ("TQ", "TK", "C0", "NK", "ROWS", "SQ0", "STQ"),
        "_selection_end": ("SQ0", "STQ"),
    },
    "ohara.kernels.mhc": {"_mix": ("N",), "_mix_partial": ("N",), "_mix_finish": ("N",), "_branch_sum": ("N",)},
    "ohara.kernels.moe": {
        "_topk_kernel": ("T",), "_gather_rows_kernel": ("P",), "_scatter_rows_kernel": ("T",),
        "_route_plan_kernel": ("P",), "_swiglu_forward_kernel": ("M",),
    },
    "ohara.kernels.fused": {"_swiglu_forward": ("M",), "_gather": ("P",), "_sum_rows": ("T",)},
}
_DONE = False


def unspecialize():
    """Mark the listed args ``do_not_specialize``; returns {kernel: [args]} actually changed."""
    global _DONE
    if _DONE or os.environ.get("OHARA_VLLM_TRITON_SPECIALIZE") == "1":
        return {}
    from triton.runtime.jit import JITFunction

    changed = {}
    for module_name, kernels in RUNTIME_INTS.items():
        try:
            module = importlib.import_module(module_name)
        except Exception:  # noqa: BLE001
            continue
        for name, args in kernels.items():
            fn = getattr(module, name, None)
            while fn is not None and not isinstance(fn, JITFunction):  # autotune / heuristics wrappers
                fn = getattr(fn, "fn", None)
            if fn is None:
                continue
            hit = []
            for param in fn.params:
                pname = getattr(param, "name", None) or getattr(getattr(param, "_param", None), "name", None)
                if pname in args and not getattr(param, "is_constexpr", False):
                    param.do_not_specialize = True
                    hit.append(pname)
            if hit:
                fn.do_not_specialize = sorted(set(list(fn.do_not_specialize) + hit), key=str)
                if hasattr(fn, "binder"):
                    fn.binder = None  # rebuilt on the next launch with the new flags
                changed[f"{module_name.rsplit('.', 1)[-1]}.{name}"] = hit
    _DONE = True
    return changed
