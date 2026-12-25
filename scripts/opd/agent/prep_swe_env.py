"""Build per-repo uv environments for SWE-smith instances and validate instances (CPU job, aarch64-safe).

    # 1. instances of the N biggest repos -> <env-root>/instances.jsonl (+ per-repo stats)
    python scripts/opd/agent/prep_swe_env.py select --dataset-dir swe_smith_py/ --env-root ENV --top-repos 60
    # 2. build + validate (resumable, time-budgeted; shard the repos over jobs)
    python scripts/opd/agent/prep_swe_env.py build --env-root ENV --shard 0 --num-shards 4 \\
        --profiles swesmith_profiles.py --exclude-newer 2025-03-01 --max-instances 150 --time-budget 3000
    # 3. tasks.jsonl (validated instances only) + env.json (per-repo status)
    python scripts/opd/agent/prep_swe_env.py finalize --env-root ENV

Instances come from ``SWE-bench/SWE-smith-py`` (MIT; 50,908 rows, 131 repos; columns
``instance_id, repo, patch, FAIL_TO_PASS, PASS_TO_PASS, problem_statement, image_name``), as the
parquet shards in ``--dataset-dir`` or streamed from the Hub. ``repo`` is the mirror
``swesmith/<owner>__<name>.<commit8>``; its default branch is the clean source at that commit and
``patch`` introduces the bug. SWE-smith repos are disjoint from SWE-bench / SWE-bench Verified's.

Per repo, under ``<env-root>/<owner>__<name>.<commit8>/`` (the layout ``tasks.SWETask`` reads):

1. ``repo/``: shallow clone of ``github.com/<mirror>`` (commit recorded in env.json).
2. ``.venv/``: ``uv venv --python <py>`` (a uv-managed aarch64 CPython), then the install commands of
   SWE-smith's own repo profile (``--profiles``: their ``swesmith/profiles/python.py``, parsed with
   ``ast``, never executed; ``pip install`` -> ``uv pip install``, ``python setup.py install`` ->
   editable install, ``apt-get`` lines skipped and recorded) or ``-e .`` by default; then best effort
   the ``test`` / ``tests`` / ``testing`` extras, test requirement files and dependency groups, and
   ``pytest`` (+ ``--overrides`` JSON ``{repo: {"python": "3.9", "install": [...], "pip": [...]}}``).
   ``--exclude-newer`` (``UV_EXCLUDE_NEWER``) resolves dependencies as of SWE-smith's environment
   builds, so newer releases do not break the recorded PASS_TO_PASS tests.
3. Validation through the real harness (``SWETask``, isolated sandbox): the empty patch must fail a
   FAIL_TO_PASS test (only the F2P ids are run), and the gold fix (the bug patch reversed, applied
   in the agent's working copy and collected with ``git diff`` like a model's edit) must pass every
   F2P test. PASS_TO_PASS tests that fail under the gold fix are environment drift (aarch64, newer
   wheels): they are dropped from the instance (``p2p_dropped``), so the kept instance's gold reward
   is 1 by construction; an instance losing more than ``--max-p2p-drop`` of its P2P is rejected.
   The first ``--validate`` sampled instances decide the repo ``status`` (ok iff at least
   ``--min-ok`` of them pass); an ok repo then validates up to ``--max-instances`` instances.

Files: ``<repo>/env.json`` (commit, python, install log tail, status, timings), ``<repo>/validated.jsonl``
(one line per validated instance, appended, so a killed job resumes where it stopped; the build is
redone only if env.json is not ``ok``), ``<repo>/prep.log``. ``finalize`` writes ``tasks.jsonl``
(instances that passed, with the filtered PASS_TO_PASS) and ``env.json`` (per-repo summary).
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import glob
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ohara.opd.agent.sandbox import Limits  # noqa: E402
from ohara.opd.agent.tasks import SWETask  # noqa: E402

KEYS = ("instance_id", "repo", "patch", "FAIL_TO_PASS", "PASS_TO_PASS", "problem_statement")
TEST_REQUIREMENTS = ("requirements-test.txt", "requirements_test.txt", "test-requirements.txt",
                     "test_requirements.txt", "requirements-tests.txt", "requirements/test.txt",
                     "requirements/tests.txt", "requirements/testing.txt", "requirements-dev.txt",
                     "requirements_dev.txt", "dev-requirements.txt", "requirements/dev.txt")
TEST_EXTRAS = ("test", "tests", "testing")
TEST_GROUPS = ("test", "tests", "testing", "dev")


# ---------------------------------------------------------------------------------------------
# Instances


def read_rows(args):
    if getattr(args, "dataset_dir", None):
        import pyarrow.parquet as pq
        for path in sorted(glob.glob(os.path.join(args.dataset_dir, "**", "*.parquet"), recursive=True)):
            for batch in pq.ParquetFile(path).iter_batches(columns=list(KEYS), batch_size=2048):
                yield from batch.to_pylist()
    else:
        from datasets import load_dataset
        yield from load_dataset(args.dataset, split="train", streaming=True)


def norm(r: dict) -> dict:
    r = {k: r[k] for k in KEYS}
    for key in ("FAIL_TO_PASS", "PASS_TO_PASS"):
        if isinstance(r[key], str):
            r[key] = json.loads(r[key])
        r[key] = list(r[key])
    return r


def repo_name(inst: dict) -> str:
    return inst["repo"].split("/")[-1]


def load_instances(env_root: Path) -> dict[str, list[dict]]:
    by_repo: dict[str, list[dict]] = defaultdict(list)
    with open(env_root / "instances.jsonl") as f:
        for line in f:
            if line.strip():
                inst = json.loads(line)
                by_repo[repo_name(inst)].append(inst)
    return by_repo


def cmd_select(args):
    """Instances of the ``--top-repos`` repos with the most usable instances -> instances.jsonl."""
    env_root = Path(args.env_root)
    env_root.mkdir(parents=True, exist_ok=True)
    by_repo: dict[str, list[dict]] = defaultdict(list)
    dropped = defaultdict(int)
    for r in read_rows(args):
        r = norm(r)
        if not (r["problem_statement"] or "").strip():
            dropped["no_problem_statement"] += 1
        elif not r["FAIL_TO_PASS"]:
            dropped["no_f2p"] += 1
        elif not r["patch"].strip():
            dropped["no_patch"] += 1
        else:
            by_repo[repo_name(r)].append(r)
    exclude = set((args.exclude_repos or "").split(",")) - {""}
    names = [n for n in sorted(by_repo, key=lambda n: -len(by_repo[n])) if n not in exclude]
    if args.repos:
        names = [n for n in args.repos.split(",") if n in by_repo]
    stats = []
    for n in names:
        p2p = sorted(len(i["PASS_TO_PASS"]) for i in by_repo[n])
        stats.append({"repo": n, "instances": len(by_repo[n]), "median_p2p": p2p[len(p2p) // 2],
                      "max_p2p": p2p[-1]})
    for s in stats:
        print(json.dumps(s))
    names = names[:args.top_repos] if args.top_repos else names
    with open(env_root / "instances.jsonl", "w") as f:
        for n in names:
            for inst in by_repo[n]:
                f.write(json.dumps(inst) + "\n")
    summary = {"repos_total": len(by_repo), "instances_total": sum(map(len, by_repo.values())),
               "dropped": dict(dropped), "selected": names,
               "selected_instances": sum(len(by_repo[n]) for n in names), "repo_stats": stats}
    (env_root / "select.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "repo_stats"}))


# ---------------------------------------------------------------------------------------------
# SWE-smith profiles


def load_profiles(path: str | None) -> dict[str, dict]:
    """``{owner__repo.commit8: {"python", "install", "raw"}}`` from SWE-smith's profiles/python.py.

    Parsed with ``ast`` (the file is data here, it is never imported or executed)."""
    if not path:
        return {}
    tree = ast.parse(Path(path).read_text())
    out = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        fields: dict = {}
        for stmt in node.body:
            if not (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value):
                continue
            name, value = stmt.target.id, stmt.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                fields[name] = value.value
            elif name == "install_cmds" and isinstance(value, ast.Call):
                for kw in value.keywords:
                    if kw.arg == "default_factory" and isinstance(kw.value, ast.Lambda):
                        body = kw.value.body
                        if isinstance(body, ast.List):
                            cmds = [e.value if isinstance(e, ast.Constant) and isinstance(e.value, str) else None
                                    for e in body.elts]
                            fields["install_cmds"] = cmds
        if {"owner", "repo", "commit"} <= set(fields):
            key = f"{fields['owner']}__{fields['repo']}.{fields['commit'][:8]}"
            out[key] = {"python": fields.get("python_version"), "raw": fields.get("install_cmds")}
    return out


_PIP_RE = re.compile(r"^(?:python3? -m )?pip3? install\b")


def translate(cmds: list[str | None] | None) -> tuple[list[str] | None, list[str]]:
    """SWE-smith install commands -> shell lines run in ``repo/`` (``$PIP`` = uv pip into the venv).

    Returns ``(lines or None for the default, skipped)``; ``None`` entries (non-literal commands,
    e.g. cmake / bazel installers) and apt-get lines are skipped."""
    if cmds is None:
        return None, []
    lines, skipped = [], []
    for c in cmds:
        if c is None or "apt-get" in c or "apt " in c:
            skipped.append(c or "<non-literal>")
            continue
        for part in [p.strip() for p in c.split("&&")]:
            if _PIP_RE.match(part):
                rest = _PIP_RE.sub("", part).strip()
                rest = re.sub(r"(^|\s)-v+e(\s)", r"\1-e\2", rest)  # uv pip: -v conflicts with our -q
                lines.append("$PIP " + re.sub(r"(^|\s)-v+(?=\s|$)", "", rest).strip())
            elif re.match(r"^python3? setup\.py (install|develop)\b", part):
                lines.append("$PIP -e .")
            elif part.startswith(("conda ", "source ")):
                skipped.append(part)
            else:
                lines.append(part.replace("python -m ", "$PY -m ").replace("python3 -m ", "$PY -m "))
    return lines, skipped


# ---------------------------------------------------------------------------------------------
# Build


def sh(cmd: str, cwd: Path, log, timeout: float = 1800, env: dict | None = None) -> int:
    log.write(f"\n$ {cmd}\n")
    log.flush()
    try:
        p = subprocess.run(["bash", "-c", cmd], cwd=cwd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout,
                           env={**os.environ, **(env or {})})
        rc = p.returncode
    except subprocess.TimeoutExpired:
        rc = 124
    log.write(f"[rc={rc}]\n")
    log.flush()
    return rc


def _pyproject(repo: Path) -> dict:
    path = repo / "pyproject.toml"
    if not path.is_file():
        return {}
    try:
        import tomllib
        return tomllib.loads(path.read_text())
    except Exception:
        return {}


def build(mirror: str, env: Path, args, profile: dict, override: dict, log) -> dict:
    """Clone + venv + install; returns the env.json fields (raises on a fatal step)."""
    repo, venv = env / "repo", env / ".venv"
    if not (repo / ".git").exists():
        shutil.rmtree(repo, ignore_errors=True)
        if sh(f"git clone -q --depth 1 https://github.com/{mirror}.git {shlex.quote(str(repo))}", env, log, 1200):
            raise RuntimeError("clone failed")
    else:  # a previous partial build may have run install commands (e.g. rm tests/...)
        sh("git reset -q --hard && git clean -qfdx", repo, log, 600)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    python = override.get("python") or profile.get("python") or args.python
    shutil.rmtree(venv, ignore_errors=True)
    if sh(f"uv venv -q --seed --python {shlex.quote(python)} {shlex.quote(str(venv))}", env, log, 1200):
        raise RuntimeError(f"uv venv --python {python} failed")
    py = str(venv / "bin" / "python")
    pip = f"uv pip install -q --python {shlex.quote(py)}"
    run_env = {"PY": py, "PIP": pip, "VIRTUAL_ENV": str(venv), "PATH": f"{venv}/bin:{os.environ['PATH']}"}
    if args.exclude_newer:
        run_env["UV_EXCLUDE_NEWER"] = args.exclude_newer
    lines, skipped = translate(profile.get("raw"))
    if override.get("install"):
        lines = list(override["install"])
    meta = {"repo": mirror, "commit": commit, "python": python, "install": lines or ["$PIP -e ."],
            "install_skipped": skipped}
    if lines:
        for cmd in lines:
            if sh(cmd, repo, log, env=run_env):
                raise RuntimeError(f"install command failed: {cmd}")
    elif sh(f"{pip} -e .", repo, log, env=run_env):
        raise RuntimeError("pip install -e . failed")
    # Best effort: test dependencies the profile may not list (SWE-smith had them in a conda env file).
    extras = set((_pyproject(repo).get("project") or {}).get("optional-dependencies") or {})
    for extra in TEST_EXTRAS:
        if extra in extras or not (repo / "pyproject.toml").exists():
            sh(f"{pip} -e '.[{extra}]'", repo, log, env=run_env)
    for req in TEST_REQUIREMENTS:
        if (repo / req).is_file():
            sh(f"{pip} -r {shlex.quote(req)}", repo, log, env=run_env)
    groups = set(_pyproject(repo).get("dependency-groups") or {})
    for group in TEST_GROUPS:
        if group in groups:
            sh(f"{pip} --group {group}", repo, log, env=run_env)
    extra = ["pytest"] + list(override.get("pip", []))
    if sh(f"{pip} " + " ".join(shlex.quote(p) for p in extra), repo, log, env=run_env):
        raise RuntimeError("pytest install failed")
    sh(f"{shlex.quote(py)} -m pip freeze > {shlex.quote(str(env / 'freeze.txt'))} 2>/dev/null "
       f"|| uv pip freeze --python {shlex.quote(py)} > {shlex.quote(str(env / 'freeze.txt'))}", repo, log)
    return meta


# ---------------------------------------------------------------------------------------------
# Validation


async def validate_one(inst: dict, env_root: Path, scratch: Path, args) -> dict:
    """Empty patch (F2P only) must fail an F2P test; gold must pass every F2P; P2P failing under gold
    are dropped (rejected above ``--max-p2p-drop``)."""
    limits = Limits(timeout=args.grade_timeout)
    res: dict = {"instance_id": inst["instance_id"]}
    t0 = time.monotonic()
    try:
        empty_task = SWETask({**inst, "PASS_TO_PASS": []}, env_root, limits=limits, grade_timeout=args.grade_timeout)
        task = SWETask(inst, env_root, limits=limits, grade_timeout=args.grade_timeout)
        task.keep_status = True
        sb = await task.setup(scratch)
        res["setup_s"] = round(time.monotonic() - t0, 2)
        try:
            t = time.monotonic()
            reward, info = await empty_task.grade(sb, "")
            res["empty"] = {"f2p": info.get("f2p"), "error": info.get("error"), "pytest_rc": info.get("pytest_rc"),
                            "s": round(time.monotonic() - t, 2)}
            if info.get("pytest_rc") not in (0, 1):  # 2-5: interrupted / usage error / no tests: not a real run
                res.update(ok=False, why=f"pytest rc {info.get('pytest_rc')} without the fix",
                           log_tail=info.get("log_tail", "")[-1500:])
                return res
            if info.get("f2p", 1.0) >= 1.0:
                res.update(ok=False, why="f2p passes without the fix")
                return res
            (sb.root / "bug.patch").write_text(inst["patch"])
            rc, msg = await sb.run(f"git apply -R {shlex.quote(str(sb.root / 'bug.patch'))}")
            (sb.root / "bug.patch").unlink()
            if rc:
                raise RuntimeError(f"reverse patch failed: {msg[-300:]}")
            diff = await task.diff(sb)
            t = time.monotonic()
            reward, info = await task.grade(sb, diff)
            res["grade_s"] = round(time.monotonic() - t, 2)
            res["gold"] = {k: info.get(k) for k in ("f2p", "p2p", "error", "pytest_rc")}
            status = info.get("status") or {}
            if info.get("error") or info.get("f2p", 0.0) < 1.0:
                res.update(ok=False, why=f"gold fails F2P: {info.get('error') or info.get('f2p')}",
                           log_tail=info.get("log_tail", "")[-1500:])
                return res
            failing = [i for i in task.p2p if status.get(i) not in ("PASSED", "XFAIL")]
            res["p2p_dropped"] = failing
            if task.p2p and len(failing) > args.max_p2p_drop * len(task.p2p):
                res.update(ok=False, why=f"{len(failing)}/{len(task.p2p)} P2P fail under gold")
                return res
            res["ok"] = True
        finally:
            sb.cleanup()
    except Exception as exc:
        res.update(ok=False, why=f"{type(exc).__name__}: {exc}"[-500:])
    finally:
        res["total_s"] = round(time.monotonic() - t0, 2)
    return res


async def validate_many(insts: list[dict], env_root: Path, scratch: Path, args, out_path: Path,
                        deadline: float) -> list[dict]:
    sem = asyncio.Semaphore(args.concurrency)
    results = []

    async def one(inst):
        async with sem:
            if time.time() > deadline:
                return
            res = await validate_one(inst, env_root, scratch, args)
            results.append(res)
            with open(out_path, "a") as f:
                f.write(json.dumps(res) + "\n")

    await asyncio.gather(*(one(i) for i in insts))
    return results


def read_validated(path: Path) -> dict[str, dict]:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # a line cut by a killed job
                    continue
                out[r["instance_id"]] = r
    return out


def prep_repo(name: str, insts: list[dict], args, profiles: dict, overrides: dict, deadline: float) -> dict:
    env_root = Path(args.env_root)
    env = env_root / name
    meta_path = env / "env.json"
    env.mkdir(parents=True, exist_ok=True)
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if time.time() > deadline:
        return {**meta, "repo": name, "deferred": True}
    if args.revalidate and meta.get("status") == "failed" and meta.get("build_s") is not None:
        meta.update(status="validating", error=None)  # keep the build, redo the validation
        (env / "validated.jsonl").unlink(missing_ok=True)
        meta_path.write_text(json.dumps(meta, indent=1))
    if meta.get("status") == "failed" and not args.force:
        return meta
    picked = random.Random(0).sample(insts, len(insts))  # deterministic order; first --validate decide status
    scratch = Path(args.scratch) / name
    out_path = env / "validated.jsonl"
    if meta.get("status") not in ("ok", "validating") or args.force:
        t0 = time.time()
        meta = {"name": name, "instances": len(insts), "status": "failed", "arch": os.uname().machine}
        out_path.unlink(missing_ok=True)
        with open(env / "prep.log", "w") as log:
            try:
                meta.update(build(insts[0]["repo"], env, args, profiles.get(name, {}), overrides.get(name, {}), log))
                meta["build_s"] = round(time.time() - t0, 1)
                meta["status"] = "validating"
            except Exception as exc:
                meta["error"] = f"{type(exc).__name__}: {exc}"
                log.write(traceback.format_exc())
        meta["install_log_tail"] = (env / "prep.log").read_text(errors="replace")[-3000:]
        meta_path.write_text(json.dumps(meta, indent=1))
        if meta["status"] == "failed":
            return meta
    if meta["status"] == "validating":
        done = read_validated(out_path)
        todo = [i for i in picked[:args.validate] if i["instance_id"] not in done]
        if todo:
            asyncio.run(validate_many(todo, env_root, scratch, args, out_path, deadline))
            done = read_validated(out_path)
        first = [done[i["instance_id"]] for i in picked[:args.validate] if i["instance_id"] in done]
        if len(first) < min(args.validate, len(picked)):
            return {**meta, "deferred": True}
        n_ok = sum(r["ok"] for r in first)
        meta["sample_ok"] = f"{n_ok}/{len(first)}"
        if n_ok < min(args.min_ok, len(first)):
            meta.update(status="failed", error="validation failed: " + "; ".join(
                sorted({r.get("why", "")[:200] for r in first if not r["ok"]})))
        else:
            meta["status"] = "ok"
        meta_path.write_text(json.dumps(meta, indent=1))
        if meta["status"] == "failed":
            return meta
    done = read_validated(out_path)
    todo = [i for i in picked[:args.max_instances] if i["instance_id"] not in done]
    if todo:
        asyncio.run(validate_many(todo, env_root, scratch, args, out_path, deadline))
    shutil.rmtree(scratch, ignore_errors=True)
    done = read_validated(out_path)
    meta["validated"] = len(done)
    meta["validated_ok"] = sum(r["ok"] for r in done.values())
    meta["complete"] = len(done) >= min(args.max_instances, len(insts))
    meta_path.write_text(json.dumps(meta, indent=1))
    return meta


def cmd_build(args):
    env_root = Path(args.env_root)
    by_repo = load_instances(env_root)
    names = sorted(by_repo, key=lambda n: -len(by_repo[n]))
    if args.repos:
        names = [n for n in args.repos.split(",") if n in by_repo]
    names = names[args.shard::args.num_shards]
    deadline = time.time() + args.time_budget
    profiles = load_profiles(args.profiles)
    overrides = json.loads(Path(args.overrides).read_text()) if args.overrides else {}
    args.scratch = args.scratch or str(env_root / "_scratch")
    print(f"shard {args.shard}/{args.num_shards}: {len(names)} repos, {sum(len(by_repo[n]) for n in names)} "
          f"instances; profiles for {sum(n in profiles for n in names)}", flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = {pool.submit(prep_repo, n, by_repo[n], args, profiles, overrides, deadline): n for n in names}
        for fut in futures:
            meta = fut.result()
            print(json.dumps({"repo": futures[fut], **{k: meta.get(k) for k in (
                "status", "error", "python", "build_s", "sample_ok", "validated", "validated_ok", "complete",
                "deferred")}}), flush=True)


# ---------------------------------------------------------------------------------------------
# Finalize


def cmd_finalize(args):
    env_root = Path(args.env_root)
    by_repo = load_instances(env_root)
    envs, n_tasks = {}, 0
    timings: dict[str, list[float]] = defaultdict(list)
    with open(env_root / "tasks.jsonl", "w") as out:
        for name in sorted(by_repo, key=lambda n: -len(by_repo[n])):
            meta_path = env_root / name / "env.json"
            if not meta_path.exists():
                envs[name] = {"status": "not_built", "instances": len(by_repo[name])}
                continue
            meta = json.loads(meta_path.read_text())
            done = read_validated(env_root / name / "validated.jsonl")
            why: dict[str, int] = defaultdict(int)
            kept = 0
            if meta.get("status") == "ok":
                for inst in by_repo[name]:
                    r = done.get(inst["instance_id"])
                    if r is None:
                        continue
                    if not r["ok"]:
                        why[re.sub(r"\d+", "N", r.get("why", "?"))[:80]] += 1
                        continue
                    drop = set(r.get("p2p_dropped") or ())
                    row = {**inst, "PASS_TO_PASS": [t for t in inst["PASS_TO_PASS"] if t not in drop],
                           "p2p_dropped": len(drop), "setup_s": r.get("setup_s"), "grade_s": r.get("grade_s")}
                    out.write(json.dumps(row) + "\n")
                    kept += 1
                    for k in ("setup_s", "grade_s"):
                        if r.get(k) is not None:
                            timings[k].append(r[k])
            n_tasks += kept
            envs[name] = {k: meta.get(k) for k in ("status", "error", "python", "commit", "build_s", "sample_ok",
                                                   "install", "install_skipped", "instances")}
            envs[name].update(validated=len(done), kept=kept, rejected=dict(why))
    summary = {"tasks": n_tasks, "repos_ok": sum(e["status"] == "ok" for e in envs.values()),
               "repos_failed": sum(e["status"] == "failed" for e in envs.values()),
               "repos_pending": sum(e["status"] not in ("ok", "failed") for e in envs.values())}
    for k, v in timings.items():
        v.sort()
        summary[k] = {"p50": v[len(v) // 2], "p90": v[int(len(v) * 0.9)], "max": v[-1]}
    (env_root / "env.json").write_text(json.dumps({"summary": summary, "repos": envs}, indent=1))
    print(json.dumps(summary))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--dataset", default="SWE-bench/SWE-smith-py")
    s.add_argument("--dataset-dir", default=None, help="local parquet shards instead of streaming --dataset")
    s.add_argument("--env-root", required=True)
    s.add_argument("--repos", default=None, help="comma-separated mirror names (owner__name.commit8)")
    s.add_argument("--exclude-repos", default=None)
    s.add_argument("--top-repos", type=int, default=None, help="the N repos with the most instances")
    b = sub.add_parser("build")
    b.add_argument("--env-root", required=True)
    b.add_argument("--repos", default=None)
    b.add_argument("--shard", type=int, default=0)
    b.add_argument("--num-shards", type=int, default=1)
    b.add_argument("--profiles", default=None, help="SWE-smith swesmith/profiles/python.py")
    b.add_argument("--overrides", default=None)
    b.add_argument("--python", default="3.10")
    b.add_argument("--exclude-newer", default=None, help="resolve dependencies as of this date (UV_EXCLUDE_NEWER)")
    b.add_argument("--validate", type=int, default=3, help="sampled instances that decide the repo status")
    b.add_argument("--min-ok", type=int, default=2, help="of those, how many must pass")
    b.add_argument("--max-instances", type=int, default=150, help="instances validated per ok repo")
    b.add_argument("--max-p2p-drop", type=float, default=0.1)
    b.add_argument("--grade-timeout", type=float, default=600)
    b.add_argument("--jobs", type=int, default=4, help="repos in parallel")
    b.add_argument("--concurrency", type=int, default=4, help="instances in parallel per repo")
    b.add_argument("--time-budget", type=float, default=3000, help="seconds; no new work after it")
    b.add_argument("--scratch", default=None)
    b.add_argument("--force", action="store_true", help="rebuild failed / ok repos too")
    b.add_argument("--revalidate", action="store_true", help="redo validation of built repos that failed it")
    f = sub.add_parser("finalize")
    f.add_argument("--env-root", required=True)
    args = ap.parse_args()
    {"select": cmd_select, "build": cmd_build, "finalize": cmd_finalize}[args.cmd](args)


if __name__ == "__main__":
    main()
