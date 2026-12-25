"""Import-time policy for packed-row scalar arguments; tile shapes stay constexpr."""

import os

NO_SPECIALIZE = os.environ.get("OHARA_TRITON_NO_SPECIALIZE", "0") == "1"


def no_specialize(*names):
    return list(names) if NO_SPECIALIZE else []


def runtime_scalars(*names):
    """Remove only indexing/count annotations before Triton inspects the function.

    Keeping the source signature intact preserves the original cache key when off.
    These arguments must never determine a tile's shape or a static loop bound.
    """
    def decorate(fn):
        if NO_SPECIALIZE:
            fn.__annotations__ = {k: v for k, v in fn.__annotations__.items() if k not in names}
        return fn
    return decorate
