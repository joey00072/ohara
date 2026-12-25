"""Opt-in serving guard; no installed package/plugin files are changed.

Activated by stage.sh only. Hooks the pinned dependency versions at compiler
boundaries AFTER disk-cache lookup, so cache hits keep working. Read-only cache
payload and compiler subprocess auditing provide additional independent checks.
"""
import functools
import importlib.abc
import importlib.machinery
import os
import re
from pathlib import Path
import sys


_MISS = {'keys': set(), 'labels': set(), 'events': 0, 'window': [], 'last_summary': 0.0}


def _strict():
    return os.environ.get('STRICT_PRECOMPILED', '1') == '1'


def _summary(now, force=False):
    window = _MISS['window'] = [t for t in _MISS['window'] if now - t <= 60]
    if force or now - _MISS['last_summary'] >= 60:
        _MISS['last_summary'] = now
        print(f"PRECOMPILED miss summary n={len(_MISS['keys']) + len(_MISS['labels'])} kernels={len(_MISS['keys'])} "
              f"other={len(_MISS['labels'])} last60s={len(window)} events={_MISS['events']}", file=sys.stderr, flush=True)


def event(name, kernel=None, key=None):
    """Strict: ``ERROR PRECOMPILED`` line + events file + raise (unchanged). Non-strict (coordinator, Nov 9): a miss
    compiles once into the node-local copy; log ONE ``WARN PRECOMPILED miss`` per new Triton kernel key (from the cache
    write, which knows kernel + key) or per new non-Triton label, count every per-stage event silently, and print a
    ``PRECOMPILED miss summary`` at most once a minute (v5c logged ~4k ERROR lines per engine, burying real errors)."""
    if _strict():
        message = f'ERROR PRECOMPILED: attempted {name}'
        print(message, file=sys.stderr, flush=True)
        if path := os.environ.get('OPD_PRECOMPILED_EVENTS'):
            with open(path, 'a') as f:
                f.write(message + '\n')
        raise RuntimeError(message)
    import time
    now = time.monotonic()
    _MISS['events'] += 1
    line = None
    if key is not None:
        if key not in _MISS['keys']:
            _MISS['keys'].add(key)
            _MISS['window'].append(now)
            line = f'WARN PRECOMPILED miss kernel={kernel or "?"} key={key[:12]}'
    elif not name.startswith(('Triton make_', 'Triton cache', 'compiler subprocess ptxas')) and name not in _MISS['labels']:
        _MISS['labels'].add(name)  # Triton stages / ptxas are covered by the per-key line from the cache write
        _MISS['window'].append(now)
        line = f'WARN PRECOMPILED miss kernel={name} key=-'
    if line:
        print(line, file=sys.stderr, flush=True)
        if path := os.environ.get('OPD_PRECOMPILED_EVENTS'):
            with open(path + '.misses', 'a') as f:
                f.write(line + '\n')
    _summary(now)


def guard(owner, name, label):
    if not hasattr(owner, name):
        raise RuntimeError(f'ERROR PRECOMPILED unsupported compiler API: {label}')
    original = getattr(owner, name)

    @functools.wraps(original)
    def checked(*args, **kwargs):
        event(label)
        return original(*args, **kwargs)

    descriptor = vars(owner).get(name)
    if isinstance(descriptor, staticmethod):
        checked = staticmethod(checked)
    elif isinstance(descriptor, classmethod):
        # All current guarded compiler entrypoints are static/instance methods.
        raise RuntimeError(f'ERROR PRECOMPILED unsupported compiler API: {label}')
    setattr(owner, name, checked)


def patch(module):
    name = module.__name__
    if name == 'flashinfer.jit.env':
        # FlashInfer 0.7.2 only skips Ninja for AOT. The exact-version/arch
        # manifest-verified cached_ops tree is an immutable private AOT provider.
        root = Path(os.environ['FLASHINFER_WORKSPACE_BASE']) / '.cache/flashinfer'
        candidates = sorted((root / module.flashinfer_version).glob('*/cached_ops'))
        if len(candidates) != 1:
            raise RuntimeError('ERROR PRECOMPILED expected one FlashInfer version/arch cached_ops tree')
        module.FLASHINFER_AOT_DIR = candidates[0]
        # core.py opens flashinfer_jit.log for append even on pure cache hits.
        # Its log directory is separate from the already-bound JIT/GEN dirs.
        logs = Path(os.environ['OPD_PRECOMPILED_RUNTIME']) / 'flashinfer-logs'
        logs.mkdir(parents=True, exist_ok=True)
        module.FLASHINFER_WORKSPACE_DIR = logs
    elif name == 'triton.backends.nvidia.compiler':
        for method in ('make_ttir', 'make_ttgir', 'make_llir', 'make_ptx', 'make_cubin'):
            guard(module.CUDABackend, method, f'Triton {method} cache miss')
    elif name == 'triton.runtime.cache':
        # Triton group JSON stores absolute source-node paths. Resolve each
        # child inside the verified local hash directory, never the old tree.
        import json

        def get_group(self, filename):
            group = self.get_file(f'__grp__{filename}')
            if group is None:
                return None
            with open(group) as f:
                children = json.load(f).get('child_paths')
            if not isinstance(children, dict):
                return None
            result = {}
            for key, old_path in children.items():
                local = Path(self.cache_dir) / Path(old_path).name
                if not local.is_file():
                    return None
                result[key] = str(local)
            return result

        original_init = module.FileCacheManager.__init__

        @functools.wraps(original_init)
        def readonly_init(self, key, override=False, dump=False):
            if override or dump:
                event('Triton debug/override cache request')
            elif not (Path(os.environ['TRITON_CACHE_DIR']) / key).is_dir():
                event('Triton cache directory miss')
            original_init(self, key, override=override, dump=dump)

        module.FileCacheManager.__init__ = readonly_init
        module.FileCacheManager.get_group = get_group
        original_put = module.FileCacheManager.put

        @functools.wraps(original_put)
        def put(self, data, filename, *args, **kwargs):
            # The one place that knows both the kernel (file stem) and the specialization key.
            event('Triton cache write/miss', kernel=Path(str(filename)).stem, key=str(getattr(self, 'key', filename)))
            return original_put(self, data, filename, *args, **kwargs)

        module.FileCacheManager.put = put
        guard(module.FileCacheManager, 'put_group', 'Triton cache group write/miss')
    elif name == 'triton.runtime.build':
        guard(module, '_build', 'Triton host-wrapper build')
    elif name == 'torch._inductor.graph':
        guard(module.GraphLowering, 'compile_to_module', 'inductor graph compilation cache miss')
    elif name == 'torch._inductor.cpp_builder':
        guard(module.CppBuilder, 'build', 'inductor C++ build')
    elif name == 'cutlass.base_dsl.compiler':
        guard(module.Compiler, 'compile', 'CuTeDSL compiler cache miss')
    elif name == 'quack.autotuner':
        # Its normal __init__ first creates a throwaway TRITON_CACHE_DIR/key
        # directory before switching to QUACK_CACHE_DIR. Hits need no writes.
        def cache_init(self, key):
            self.key = key
            self.cache_dir = str(Path(os.environ['QUACK_CACHE_DIR']) / key)
            self.lock_path = str(Path(os.environ['OPD_PRECOMPILED_RUNTIME']) / f'tune-{key}.lock')
            if not Path(self.cache_dir).is_dir():
                event('quack autotune cache directory miss')

        module.FileCacheManager.__init__ = cache_init
        original_check = module.Autotuner.check_disk_cache

        @functools.wraps(original_check)
        def check(self, tuning_key, configs, bench_fn):
            def guarded_bench():
                event('quack autotune cache miss')
                return bench_fn()
            return original_check(self, tuning_key, configs, guarded_bench)

        module.Autotuner.check_disk_cache = check
    elif name == 'quack.cache.jit':
        # Locks are bookkeeping, not prebuilt artifacts. Keep them out of the
        # immutable payload without changing the compiled-object key/path.
        original = module.FileLock.__init__

        @functools.wraps(original)
        def lock_init(self, lock_path, *args, **kwargs):
            import hashlib
            key = hashlib.md5(str(lock_path).encode()).hexdigest()
            path = Path(os.environ['OPD_PRECOMPILED_RUNTIME']) / f'quack-{key}.lock'
            original(self, path, *args, **kwargs)

        module.FileLock.__init__ = lock_init


TARGETS = {
    'flashinfer.jit.env', 'triton.backends.nvidia.compiler', 'triton.runtime.build', 'triton.runtime.cache',
    'torch._inductor.graph', 'torch._inductor.cpp_builder', 'cutlass.base_dsl.compiler', 'quack.cache.jit', 'quack.autotuner',
}


class Loader:
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec) if hasattr(self.original, 'create_module') else None

    def exec_module(self, module):
        self.original.exec_module(module)
        patch(module)

    def __getattr__(self, name):
        return getattr(self.original, name)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in TARGETS:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
            if spec and spec.loader:
                spec.loader = Loader(spec.loader)
                return spec
        return None


def audit(name, args):
    if name != 'subprocess.Popen':
        return
    executable, command, *_ = args
    basename = os.path.basename(os.fsdecode(executable))
    # Permit tool version/capability queries; never print command arguments.
    if isinstance(command, (tuple, list)) and any(x in ('--version', '-V', '-dumpversion') for x in command[1:]):
        return
    if basename in {'sh', 'bash', 'dash'} and isinstance(command, (tuple, list)):
        shell_text = ' '.join(os.fsdecode(part) for part in command[1:])
        if re.search(r'(?:^|[\s/;|&])(?:nvcc|ptxas|ninja|gcc|g\+\+|c\+\+|clang\+\+)(?:\s|$)', shell_text):
            event('shell compiler subprocess')
    if basename in {'nvcc', 'ptxas', 'ninja', 'gcc', 'g++', 'cc', 'c++', 'clang', 'clang++'}:
        event(f'compiler subprocess {basename}')


if os.environ.get('OPD_PRECOMPILED_ACTIVE') == '1':
    sys.meta_path.insert(0, Finder())
    sys.addaudithook(audit)
