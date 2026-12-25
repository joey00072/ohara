"""Cache relocation, concurrent publication, and packed-scalar policy without CUDA."""

import ast
import errno
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/opd/trainer_triton.py"
spec = importlib.util.spec_from_file_location("trainer_triton", SCRIPT)
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)


def entry(root, name="key", content=b"compiled"):
    path = root / name
    path.mkdir(parents=True)
    (path / "kernel.cubin").write_bytes(content)
    (path / "__grp__kernel.json").write_text(json.dumps({
        "child_paths": {"kernel.cubin": "/old/location/kernel.cubin"}}))
    return path


def test_harvest_is_atomic_no_replace_and_rebases_groups(tmp_path):
    source, dest = tmp_path / "local", tmp_path / "nfs"
    original = entry(dest, "existing", b"original")
    entry(source, "existing", b"different")
    entry(source)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: cache.harvest(source, dest), range(4)))
    assert (original / "kernel.cubin").read_bytes() == b"original"
    assert (dest / "key/kernel.cubin").read_bytes() == b"compiled"
    group = json.loads((dest / "key/__grp__kernel.json").read_text())
    assert group["child_paths"] == {"kernel.cubin": str(dest / "key/kernel.cubin")}
    assert not list(dest.glob(".trainer-triton-*"))


def test_harvest_skips_incomplete_changing_and_symlink_entries(tmp_path, monkeypatch):
    source, dest = tmp_path / "local", tmp_path / "nfs"
    incomplete = entry(source, "incomplete")
    (incomplete / "kernel.cubin").unlink()
    good = entry(source, "changing")
    (source / "symlink").symlink_to(good, target_is_directory=True)
    copy = shutil.copyfile

    def mutate(src, dst):
        copy(src, dst)
        if Path(src).parent == good:
            (good / "kernel.cubin").write_bytes(b"mutated")

    monkeypatch.setattr(cache.shutil, "copyfile", mutate)
    cache.harvest(source, dest)
    assert list(dest.iterdir()) == []


def test_nfs_publication_is_exclusive_and_payload_survives(tmp_path, monkeypatch):
    def unsupported(*args):
        raise OSError(errno.EINVAL, "NFS does not support RENAME_NOREPLACE")

    monkeypatch.setattr(cache, "rename_noreplace", unsupported)
    source, dest = tmp_path / "local", tmp_path / "nfs"
    entry(source)
    cache.harvest(source, dest)
    link = dest / "key"
    assert link.is_symlink() and (link / "kernel.cubin").read_bytes() == b"compiled"
    payload = link.resolve()
    cache.harvest(source, dest)
    assert link.resolve() == payload
    # Even an existing empty directory must survive a racing publication.
    (dest / "empty").mkdir()
    candidate = dest / ".candidate"
    candidate.mkdir()
    assert not cache.publish(candidate, dest / "empty")
    assert not (dest / "empty").is_symlink()


def test_seed_once_under_flock_and_off_is_noop(tmp_path):
    if not shutil.which("rsync"):
        pytest.skip("rsync unavailable")
    nfs, local = tmp_path / "nfs", tmp_path / "local"
    entry(nfs)
    broken = entry(nfs, "incomplete")
    (broken / "kernel.cubin").unlink()
    env = dict(os.environ, TRITON_CACHE_DIR=str(nfs), OPD_TRAINER_TRITON_ROOT=str(local),
               SLURMD_NODENAME="node", TRAIN_VENV=sys.executable)
    shell = f'. "{ROOT}/scripts/opd/trainer_triton.sh"\nopd_trainer_triton_prepare\n'
    off = subprocess.run(["bash", "-ec", shell], env=env, capture_output=True, text=True)
    assert off.returncode == 0 and not local.exists()
    env["OPD_TRAINER_LOCAL_TRITON"] = "1"
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: subprocess.run(
            ["bash", "-ec", shell], env=env, capture_output=True, text=True), range(4)))
    assert all(r.returncode == 0 for r in results), results
    staged = next(local.glob("node-*/.seeded")).parent
    assert not (staged / "incomplete").exists()
    assert (nfs / "incomplete").exists()
    group = json.loads((staged / "key/__grp__kernel.json").read_text())
    assert group["child_paths"]["kernel.cubin"] == str(staged / "key/kernel.cubin")
    entry(nfs, "later")
    subprocess.run(["bash", "-ec", shell], env=env, check=True)
    assert not (staged / "later").exists()


def test_harvest_wrapper_always_zero_and_bounded(tmp_path):
    command = f''' . "{ROOT}/scripts/opd/trainer_triton.sh"
export OPD_TRAINER_LOCAL_TRITON=1 OPD_TRAINER_TRITON_LOCAL="{tmp_path}"
export OPD_TRAINER_TRITON_NFS="{tmp_path}/dest" TRAIN_VENV=/nonexistent
opd_trainer_triton_harvest
'''
    result = subprocess.run(["bash", "-ec", command], capture_output=True, timeout=10)
    assert result.returncode == 0


@pytest.mark.parametrize("flag", ["0", "1"])
def test_import_time_policy_preserves_tile_annotations(flag, monkeypatch):
    monkeypatch.setenv("OHARA_TRITON_NO_SPECIALIZE", flag)
    spec = importlib.util.spec_from_file_location("policy", ROOT / "ohara/kernels/_specialization.py")
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)

    @policy.runtime_scalars("rows")
    def kernel(rows: int, tile: int):
        pass

    assert kernel.__annotations__ == ({"tile": int} if flag == "1" else {"rows": int, "tile": int})
    assert policy.no_specialize("rows") == (["rows"] if flag == "1" else [])
    monkeypatch.setenv("OHARA_TRITON_NO_SPECIALIZE", "1" if flag == "0" else "0")
    assert policy.no_specialize("rows") == (["rows"] if flag == "1" else [])


def test_despecialized_names_exist_and_exclude_tile_constexpr():
    count = 0
    for path in (ROOT / "ohara/kernels").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.FunctionDef):
                continue
            for decorator in node.decorator_list:
                if not isinstance(decorator, ast.Call):
                    continue
                for keyword in decorator.keywords:
                    if keyword.arg != "do_not_specialize":
                        continue
                    args = {a.arg: a for a in node.args.args}
                    for name in keyword.value.args:
                        arg = args[name.value]
                        runtime = {name.value for d in node.decorator_list
                                   if isinstance(d, ast.Call) and ast.unparse(d.func) == "runtime_scalars"
                                   for name in d.args}
                        assert arg.annotation is None or arg.arg in runtime
                    count += 1
    assert count == 44
