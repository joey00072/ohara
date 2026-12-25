"""Integrity and compiler refusal are safety properties, independent of a GPU."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

TOOLS = Path(__file__).resolve().parents[1] / 'scripts/opd/precompiled'
spec = importlib.util.spec_from_file_location('opd_bundle', TOOLS / 'bundle.py')
bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundle)


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / 'bundle'
    for c in bundle.COMPONENTS:
        (root / 'student' / c).mkdir(parents=True)
    (root / 'student/triton/kernel.cubin').write_bytes(b'prebuilt')
    manifest = dict(schema=1, pin='test', roles=['student'], versions=bundle.versions(),
                    gpu_arch='sm_103', build_job='test', created_utc='test', validation='test',
                    files=bundle.inventory(root))
    (root / 'MANIFEST').write_text(json.dumps(manifest))
    return root


def test_integrity_checks_content_and_complete_inventory(tree):
    bundle.verify(tree, 'student', 'test', readonly=False)
    (tree / 'student/triton/kernel.cubin').write_bytes(b'modified')
    with pytest.raises(ValueError, match='inventory mismatch'):
        bundle.verify(tree, 'student', 'test', readonly=False)


def test_extra_files_pin_versions_and_writability_fail(tree, monkeypatch):
    with pytest.raises(ValueError, match='pin mismatch'):
        bundle.verify(tree, 'student', 'other', readonly=False)
    with pytest.raises(ValueError, match='writable'):
        bundle.verify(tree, 'student', 'test')
    monkeypatch.setattr(bundle, 'versions', lambda: {'torch': 'other'})
    with pytest.raises(ValueError, match='versions mismatch'):
        bundle.verify(tree, 'student', 'test', readonly=False, runtime_versions=True)
    (tree / 'student/vllm/unexpected').touch()
    with pytest.raises(ValueError, match='inventory mismatch'):
        bundle.verify(tree, 'student', 'test', readonly=False)


def test_symlinks_and_traversal_rejected(tree):
    (tree / 'student/triton/link').symlink_to('/tmp')
    with pytest.raises(ValueError, match='non-regular'):
        bundle.verify(tree, 'student', 'test', readonly=False)
    (tree / 'student/triton/link').unlink()
    data = json.loads((tree / 'MANIFEST').read_text())
    data['files'][0]['path'] = '../../escape'
    (tree / 'MANIFEST').write_text(json.dumps(data))
    with pytest.raises(ValueError, match='unsafe'):
        bundle.verify(tree, 'student', 'test', readonly=False)


def guarded_run(code, tmp_path, strict='1'):
    env = dict(os.environ, PYTHONPATH=str(TOOLS), OPD_PRECOMPILED_ACTIVE='1',
               STRICT_PRECOMPILED=strict, OPD_PRECOMPILED_EVENTS=str(tmp_path / 'events'),
               OPD_PRECOMPILED_RUNTIME=str(tmp_path))
    # sys.executable is the currently selected interpreter, launched through uv.
    return subprocess.run(['uv', 'run', '--no-project', '--python', sys.executable, 'python', '-c', code],
                          env=env, capture_output=True, text=True)


def test_strict_guard_refuses_compiler_before_exec(tmp_path):
    r = guarded_run("import subprocess; subprocess.run(['/does-not-exist/nvcc', '-c', 'kernel.cu'])", tmp_path)
    assert r.returncode != 0
    assert 'attempted compiler subprocess nvcc' in r.stderr
    assert 'FileNotFoundError' not in r.stderr
    assert (tmp_path / 'events').read_text().startswith('ERROR PRECOMPILED')


def test_guard_allows_noncompiler_subprocess(tmp_path):
    r = guarded_run("import subprocess; subprocess.run(['/bin/true'], check=True)", tmp_path)
    assert r.returncode == 0, r.stderr
    assert not (tmp_path / 'events').exists()


def test_log_monitor_ignores_aot_loads_and_marks_compilation():
    spec = importlib.util.spec_from_file_location('opd_supervise', TOOLS / 'supervise.py')
    monitor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(monitor)
    assert not monitor.COMPILE.search('torch.compile took 0.26 s in total')
    assert not monitor.COMPILE.search('Directly load AOT compilation from path /cache')
    assert monitor.COMPILE.search('Building JIT module sampling')
    assert monitor.COMPILE.search('Starting torch.compile')
    assert monitor.COMPILE.search('WARNING [jit_monitor.py:1] JIT compilation occurred')


def test_triton_group_paths_use_immutable_local_files(tmp_path):
    spec = importlib.util.spec_from_file_location('opd_guard', TOOLS / 'sitecustomize.py')
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    from types import SimpleNamespace

    local = tmp_path / 'cache'
    local.mkdir()
    (local / 'kernel.cubin').write_bytes(b'compiled')
    (local / '__grp__kernel.json').write_text(json.dumps({'child_paths': {
        'kernel.cubin': '/old/writable/source/kernel.cubin'}}))

    class Cache:
        cache_dir = str(local)

        def __init__(self, *args, **kwargs):
            pass

        def get_file(self, filename):
            path = local / filename
            return str(path) if path.exists() else None

        def put(self, *args):
            raise AssertionError('must not write')

        put_group = put

    module = SimpleNamespace(__name__='triton.runtime.cache', FileCacheManager=Cache)
    guard.patch(module)
    cache = object.__new__(Cache)
    assert cache.get_group('kernel.json') == {'kernel.cubin': str(local / 'kernel.cubin')}
    (local / 'kernel.cubin').unlink()
    assert cache.get_group('kernel.json') is None


def _supervise(tmp_path, code, timeout=20):
    env = dict(os.environ, OPD_PRECOMPILED_ACTIVE='1', STRICT_PRECOMPILED='1',
               OPD_PRECOMPILED_EVENTS=str(tmp_path / 'events'))
    return subprocess.run(['uv', 'run', '--no-project', '--python', sys.executable, 'python',
                           str(TOOLS / 'supervise.py'), '--', 'uv', 'run', '--no-project',
                           '--python', sys.executable, 'python', '-u', '-c', code],
                          env=env, capture_output=True, text=True, timeout=timeout)


def test_monitor_strict_stops_server_on_guard_event(tmp_path):
    r = _supervise(tmp_path, 'import time; print("ERROR PRECOMPILED: attempted triton compile"); time.sleep(30)')
    assert r.returncode == 86, r.stderr
    assert 'fatal=1' in r.stdout


def test_monitor_log_regex_is_advisory_in_strict_mode(tmp_path):
    # vLLM's jit_monitor fires on Triton's post-compile hook for disk-cache loads too (1108d1 strict run 5077).
    lines = ["(EngineCore pid=1) WARNING 11-08 23:30:00 [jit_monitor.py:88] Triton JIT compiled kernel _fwd_kernel "
             "for a new specialization", "Building JIT module sampling", "INFO: Application startup complete."]
    r = _supervise(tmp_path, f'print(*{lines!r}, sep="\\n")')
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count('WARN supervise: possible-compile') == 2
    assert 'summary at health: fatal=0 possible_compile=2' in r.stdout
    assert not (tmp_path / 'events').exists()  # the serve scripts refuse health only on a non-empty events file
    assert (tmp_path / 'events.advisory').read_text().count('\n') == 2


def test_stage_verifies_before_exposing_readonly_local_cache(tree, tmp_path):
    import shutil
    if not shutil.which('rsync'):
        pytest.skip('rsync unavailable')
    for path in tree.rglob('*'):
        path.chmod(0o555 if path.is_dir() else 0o444)
    tree.chmod(0o555)
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    fake_gpu = bin_dir / 'nvidia-smi'
    fake_gpu.write_text('#!/bin/sh\necho 10.3\n')
    fake_gpu.chmod(0o755)
    env = dict(os.environ, PATH=f'{bin_dir}:{os.environ["PATH"]}', BUNDLE=str(tree),
               VLLM_VENV=sys.executable, PRECOMPILED_LOCAL=str(tmp_path / 'local'), GPU='0')
    command = f'''. {TOOLS}/stage.sh
opd_cache_prepare student test /missing || exit $?
[[ $OPD_PRECOMPILED_ACTIVE == 1 && $STRICT_PRECOMPILED == 1 ]] || exit 2
[[ $TRITON_CACHE_DIR == */student/gpu0/student/triton ]] || exit 3
[[ $FLASHINFER_WORKSPACE_BASE == */student/flashinfer ]] || exit 4
'''
    try:
        result = subprocess.run(['bash', '-c', command], env=env, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
        staged = tmp_path / 'local/bundle/student/gpu0/student/triton/kernel.cubin'
        assert staged.read_bytes() == b'prebuilt'
        assert not staged.stat().st_mode & 0o222
    finally:
        # Permit pytest to remove the immutable fixture and staged copy.
        for path in tmp_path.rglob('*'):
            path.chmod(0o755 if path.is_dir() else 0o644)


def test_flashinfer_aot_artifacts_stay_readonly_while_logs_use_sidecar(tmp_path, monkeypatch):
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location('opd_guard', TOOLS / 'sitecustomize.py')
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    workspace = tmp_path / 'flashinfer'
    cached = workspace / '.cache/flashinfer/0.7.2.post1/103a/cached_ops'
    cached.mkdir(parents=True)
    runtime = tmp_path / 'runtime'
    monkeypatch.setenv('FLASHINFER_WORKSPACE_BASE', str(workspace))
    monkeypatch.setenv('OPD_PRECOMPILED_RUNTIME', str(runtime))
    env = SimpleNamespace(__name__='flashinfer.jit.env', flashinfer_version='0.7.2.post1',
                          FLASHINFER_JIT_DIR=cached)
    guard.patch(env)
    assert env.FLASHINFER_AOT_DIR == cached
    assert env.FLASHINFER_JIT_DIR == cached
    assert env.FLASHINFER_WORKSPACE_DIR == runtime / 'flashinfer-logs'
    assert env.FLASHINFER_WORKSPACE_DIR.is_dir()


def test_nonstrict_local_extra_allows_runtime_compiles_but_not_changed_payload(tree):
    """STRICT_PRECOMPILED=0: a rare Triton miss compiles once into the node-local copy; the next restart reuses it."""
    for path in sorted(tree.rglob('*'), reverse=True):
        path.chmod(0o755 if path.is_dir() else 0o444)
    extra = tree / 'student/triton/newhash/kernel_new.cubin'
    extra.parent.mkdir()
    extra.write_bytes(b'compiled at runtime')
    with pytest.raises(ValueError, match='extra|writable'):
        bundle.verify(tree, 'student', 'test', sidecars=True)  # strict staged copy rejects runtime outputs
    bundle.verify(tree, 'student', 'test', sidecars=True, local_extra=True)
    (tree / 'student/triton/runtime_dir_link').symlink_to('newhash')  # runtime-created links are extras too (5127)
    (tree / 'student/triton/runtime_file_link').symlink_to('kernel.cubin')
    bundle.verify(tree, 'student', 'test', sidecars=True, local_extra=True)
    with pytest.raises(ValueError, match='sidecars'):
        bundle.verify(tree, 'student', 'test', local_extra=True)  # never on a published bundle
    cubin = tree / 'student/triton/kernel.cubin'
    cubin.chmod(0o644)
    cubin.write_bytes(b'tampered')
    cubin.chmod(0o444)
    with pytest.raises(ValueError):
        bundle.verify(tree, 'student', 'test', sidecars=True, local_extra=True)  # listed payload must match
    for path in tree.rglob('*'):
        path.chmod(0o755 if path.is_dir() else 0o644)
    tree.chmod(0o755)


@pytest.mark.parametrize('strict', ['0', '1'])
def test_stage_sidecar_dirs_glob_safe(tmp_path, strict):
    """Non-strict staging makes EVERY cache dir writable (payload files stay read-only); strict only lock-taking caches.
    Runs from a CWD full of files: an unquoted `*` once expanded to them and left triton/ read-only (job 5085)."""
    root = tmp_path / 'stage' / 'student'
    caches = ['triton', 'quack', 'flashinfer', 'cute_dsl', 'vllm', 'inductor', 'xdg', 'cuda']
    for c in caches:
        (root / c / 'sub').mkdir(parents=True)
        (root / c / 'sub' / 'payload.bin').write_bytes(b'x')
    for path in sorted(root.rglob('*'), reverse=True):
        path.chmod(0o555 if path.is_dir() else 0o444)
    cwd = tmp_path / 'cwd'
    cwd.mkdir()
    for name in ('a.txt', 'b.log', 'triton'):
        (cwd / name).write_text('decoy')
    r = subprocess.run(['bash', '-c', f'source {TOOLS / "stage.sh"}; opd_sidecar_dirs "$1" "$2"', '_', str(root), strict],
                       cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    writable = {c for c in caches if os.access(root / c / 'sub', os.W_OK)}
    expected = set(caches) if strict == '0' else {'triton', 'quack', 'flashinfer', 'xdg'}
    assert writable == expected
    assert not any(os.access(p, os.W_OK) for p in root.rglob('payload.bin'))
    for path in root.rglob('*'):
        path.chmod(0o755 if path.is_dir() else 0o644)


def test_finalize_materializes_in_tree_symlinks_and_drops_others(tmp_path):
    """FlashInfer's TRT-LLM fused-MoE export leaves symlinks (teacher-v build 5091): in-tree targets become regular
    copies, dangling / outside / ancestor-loop links are dropped, and the result verifies as regular files only."""
    root = tmp_path / 'b'
    gen = root / 'teacher/flashinfer/gen'
    (gen / 'real_dir/sub').mkdir(parents=True)
    (gen / 'real_dir/sub/k.cubin').write_bytes(b'kernel')
    (gen / 'real.so').write_bytes(b'lib')
    (gen / 'file_link').symlink_to('real.so')
    (gen / 'dir_link').symlink_to('real_dir')
    (gen / 'real_dir/nested_link').symlink_to('sub/k.cubin')  # copied by dir_link as a link, fixed in a later pass
    outside = tmp_path / 'outside.bin'
    outside.write_bytes(b'x')
    (gen / 'out_link').symlink_to(outside)
    (gen / 'dangling').symlink_to('missing')
    (gen / 'loop').symlink_to('..')
    logs = []
    bundle.materialize_symlinks(root, log=logs.append)
    assert not any(p.is_symlink() for p in root.rglob('*'))
    assert (gen / 'file_link').read_bytes() == b'lib'
    assert (gen / 'dir_link/sub/k.cubin').read_bytes() == b'kernel'
    assert (gen / 'dir_link/nested_link').read_bytes() == b'kernel'
    assert not (gen / 'out_link').exists() and not (gen / 'dangling').exists() and not (gen / 'loop').exists()
    assert sum('dropped' in line for line in logs) == 3
    assert outside.read_bytes() == b'x'  # never touched
    bundle.inventory(root)  # regular files only: no "non-regular file" error


def test_sidecars_allow_writable_dirs_and_runtime_locks_but_not_writable_or_changed_payload(tree):
    """Staged copies need writable cache dirs for runtime lock files (quack opens <sha>.lock O_CREAT even on a hit);
    payload files must stay read-only and byte-identical."""
    for path in sorted(tree.rglob('*'), reverse=True):
        path.chmod(0o555 if path.is_dir() else 0o444)
    tree.chmod(0o555)
    bundle.verify(tree, 'student', 'test')  # fully read-only published bundle
    (tree / 'student/quack').chmod(0o755)
    (tree / 'student/quack/abc.lock').touch()
    with pytest.raises(ValueError):
        bundle.verify(tree, 'student', 'test')  # strict published check rejects the sidecars
    bundle.verify(tree, 'student', 'test', sidecars=True)
    cubin = tree / 'student/triton/kernel.cubin'
    cubin.chmod(0o644)
    with pytest.raises(ValueError, match='writable'):
        bundle.verify(tree, 'student', 'test', sidecars=True)  # payload must stay read-only
    for path in tree.rglob('*'):
        path.chmod(0o755 if path.is_dir() else 0o644)
    tree.chmod(0o755)


def test_log_monitor_ignores_flashinfer_informational_lines_but_flags_real_builds():
    spec = importlib.util.spec_from_file_location('opd_supervise2', TOOLS / 'supervise.py')
    monitor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(monitor)
    informational = [
        "(EngineCore pid=1) WARNING 11-08 20:12:50 [flashinfer.py:143] FlashInfer's precompiled kernels are missing or "
        "do not match flashinfer-python 0.7.2.post1 (flashinfer-cubin not installed, flashinfer-jit-cache not "
        "installed); kernels will be JIT compiled on first use",
        "2026-11-08 20:21:21,477 - INFO - autotuner.py:1048 - flashinfer.jit: [Autotuner]: Autotuning process starts ...",
        "2026-11-08 20:21:22,364 - INFO - autotune_cache.py:495 - flashinfer.jit: [Autotuner]: Managed autotune cache "
        "attached for this process: ManagedAutotuneCache(env=..., config=...)",
        "2026-11-08 20:21:30,000 - INFO - autotuner.py:1100 - flashinfer.jit: [Autotuner]: Autotuning process ends",
        "(EngineCore pid=1) INFO 11-08 22:50:01 [flashinfer.py:120] FLASHINFER_CUBIN_DIR=/tmp/opd-precompiled-1108d1-3/"
        "cubins overrides the installed flashinfer-cubin package",
    ]
    # Word boundaries: "recompil" inside a staged path ("/tmp/opd-precompiled-...") is not a recompilation.
    assert not monitor.is_compile_event("flashinfer: loading /tmp/opd-precompiled-1108d1/cubins/sampling.cubin")
    for line in informational:
        assert not monitor.is_compile_event(line), line
    real = [
        "/usr/local/cuda/bin/nvcc -c kernel.cu -o kernel.o",
        "[1/3] ninja: building sampling.so",
        "Compiling a graph for dynamic shape takes 12.3 s",
        "flashinfer.jit: build_and_load sampling",
        "Building JIT module sampling",
        "ERROR PRECOMPILED: attempted CuTeDSL compiler cache miss",
        "triton: recompiling kernel _fused_moe for new constexpr",
        "inductor: cache miss for graph 3, JIT compiling",
    ]
    for line in real:
        assert monitor.is_compile_event(line), line


def _guard(monkeypatch, strict):
    monkeypatch.setenv('STRICT_PRECOMPILED', strict)
    monkeypatch.delenv('OPD_PRECOMPILED_ACTIVE', raising=False)  # import without installing the finder
    spec = importlib.util.spec_from_file_location(f'opd_guard_{strict}', TOOLS / 'sitecustomize.py')
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    return guard


def test_guard_nonstrict_logs_one_warn_per_kernel_key(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv('OPD_PRECOMPILED_EVENTS', str(tmp_path / 'events'))
    guard = _guard(monkeypatch, '0')
    for _ in range(3):  # one specialization: every per-stage event, then the cache writes
        for stage in ('Triton cache directory miss', 'Triton make_ttir cache miss', 'Triton make_ttgir cache miss',
                      'Triton make_llir cache miss', 'compiler subprocess ptxas'):
            guard.event(stage)
        guard.event('Triton cache write/miss', kernel='_norm_rotary', key='ABCDEF0123456789')
        guard.event('Triton cache write/miss', kernel='_norm_rotary', key='ABCDEF0123456789')
    guard.event('Triton cache write/miss', kernel='_norm_rotary', key='ZZZZ')  # a second specialization
    guard.event('CuTeDSL compiler cache miss')
    guard.event('CuTeDSL compiler cache miss')
    err = capsys.readouterr().err
    assert 'ERROR PRECOMPILED' not in err and 'make_ttir' not in err
    assert err.count('WARN PRECOMPILED miss kernel=_norm_rotary key=ABCDEF012345') == 1
    assert err.count('WARN PRECOMPILED miss kernel=_norm_rotary key=ZZZZ') == 1
    assert err.count('WARN PRECOMPILED miss kernel=CuTeDSL compiler cache miss') == 1
    assert 'PRECOMPILED miss summary n=' in err  # the first event prints a summary; later ones are rate-limited
    assert not (tmp_path / 'events').exists()  # health refusal reads this file; non-strict never writes it
    assert (tmp_path / 'events.misses').read_text().count('WARN') == 3


def test_guard_strict_unchanged(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv('OPD_PRECOMPILED_EVENTS', str(tmp_path / 'events'))
    guard = _guard(monkeypatch, '1')
    with pytest.raises(RuntimeError, match='ERROR PRECOMPILED: attempted Triton make_ttir cache miss'):
        guard.event('Triton make_ttir cache miss')
    assert 'ERROR PRECOMPILED: attempted Triton make_ttir cache miss' in capsys.readouterr().err
    assert (tmp_path / 'events').read_text().startswith('ERROR PRECOMPILED')


def test_supervise_counts_guard_misses_not_as_advisory(tmp_path):
    lines = ["WARN PRECOMPILED miss kernel=_norm_rotary key=ABCDEF012345",
             "WARN PRECOMPILED miss kernel=CuTeDSL compiler cache miss key=-",
             "PRECOMPILED miss summary n=2 kernels=1 other=1 last60s=2 events=9", "INFO: Application startup complete."]
    r = _supervise(tmp_path, f'print(*{lines!r}, sep="\\n")')
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'possible-compile' not in r.stdout
    assert 'summary at health: fatal=0 possible_compile=0 misses=2' in r.stdout
