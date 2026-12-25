"""vLLM general plugin: registers the ``ohara_hybrid`` HF config and the ``HybridCED`` architecture.

Installed as an entry point (``vllm.general_plugins``), so every vLLM process (API server,
engine core, workers) runs ``register`` before it reads the model config.
"""


_STACKS = None


def _quack_cache_sidecar():
    """quack's warm-cache fast path opens ``{sha}.lock`` with O_CREAT; in a read-only (precompiled-bundle) cache
    dir that raises PermissionError and quack falls through to compiling. Give it a writable copy of the cache
    (the .o files stay byte-identical) in the bundle runtime dir, before quack is imported."""
    import os
    import shutil
    import sys
    import tempfile

    src = os.environ.get("QUACK_CACHE_DIR")
    if not src or not os.path.isdir(src):
        return
    if all(os.access(base, os.W_OK) for base, _, _ in os.walk(src)):
        return
    side = os.path.join(os.environ.get("OPD_PRECOMPILED_RUNTIME") or tempfile.gettempdir(),
                        f"ohara_quack_cache.{os.getpid()}")
    shutil.copytree(src, side, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.lock"))
    for base, dirs, files in os.walk(side):
        os.chmod(base, 0o755)
        for name in files:
            os.chmod(os.path.join(base, name), 0o644)
    os.environ["QUACK_CACHE_DIR"] = side
    cache = sys.modules.get("quack.cache")
    if cache is not None:  # already imported: repoint its module-level state too
        cache.CACHE_DIR = side
        state = getattr(cache, "_state", None)
        if state is not None and hasattr(state, "CACHE_DIR"):
            state.CACHE_DIR = side


def register():
    global _STACKS
    import faulthandler
    import os
    import signal

    # `kill -USR1 <pid>` dumps every thread's Python stack (py-spy needs ptrace, blocked in the pods) to
    # $OHARA_VLLM_STACK_DIR/ohara_vllm_stacks.<pid>.txt (default /tmp): engine processes' stderr is redirected.
    # Registered in every vLLM process that loads plugins (API server, engine core, workers).
    if _STACKS is None:
        path = os.path.join(os.environ.get("OHARA_VLLM_STACK_DIR", "/tmp"), f"ohara_vllm_stacks.{os.getpid()}.txt")
        _STACKS = open(path, "a", buffering=1)
        faulthandler.register(signal.SIGUSR1, file=_STACKS, all_threads=True)
    _quack_cache_sidecar()
    from transformers import AutoConfig
    from vllm import ModelRegistry

    from .config import OharaHybridConfig

    AutoConfig.register(OharaHybridConfig.model_type, OharaHybridConfig, exist_ok=True)
    if "HybridCED" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model("HybridCED", "ohara_vllm.model:OharaHybridForCausalLM")
