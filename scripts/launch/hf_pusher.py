"""Push a run's checkpoints to Hugging Face so the run can be resumed on any cluster from HF alone.

    python scripts/launch/hf_pusher.py --run-dir $RUN --model-repo joey00072/ohara-d28-a1b-stage1 \\
        --state-repo joey00072/ohara-d28-a1b-stage1-state [--keep 3] [--state-every-hours 1] [--wandb]
    python scripts/launch/hf_fetch_checkpoint.py --repo joey00072/ohara-d28-a1b-stage1-state \\
        --run-dir $NEW_RUN --step latest          # the other direction (any cluster)

Submitted as a small CPU-only Slurm job by ``scripts/launch/hf_pusher.sh``; never run it on a login
pod (refused unless ``--allow-login``). Every ``--poll`` s it scans ``<run>/ckpt`` (layout:
``ohara.pretrain.checkpoint``) and:

State repo (resumable training state; ``main`` only, no other refs)::

    checkpoints/step_NNNNNNNN/state/      the checkpoint dir as saved: DCP model + optimizer shards
                                          (Muon momentum, Adam moments), .metadata, rng-<rank>.pt,
                                          trainer.json (step, tokens, data-loader position, config)
    checkpoints/step_NNNNNNNN/run/        ckpt_config.json (model config), train_config.json,
                                          data_manifest.json, code.tar.gz (frozen code snapshot),
                                          launch_command.sh, plan.json, W&B ids, metrics/events logs
    checkpoints/step_NNNNNNNN/COMPLETE.json   written LAST, in its own commit: file list with sizes
                                          and sha256 (LFS oids). Readers trust only folders with it.
    INDEX.json, README.md                 the complete checkpoints, pins, data needed to resume

- What is pushed: the newest complete full-state checkpoint (temporary or permanent) at most every
  ``--state-every-hours``, plus every permanent full milestone (``pre_decay``, ``100pct``) and the
  newest one once ``$RUN/DONE`` exists. Never a checkpoint without ``trainer.json`` or one being
  pruned: it is hard-linked into ``$RUN/hf_push/staging`` first (the trainer may rename/delete the
  original at any time; the staged links survive a pusher restart and the upload resumes).
- Keep ``--keep`` (3) complete checkpoints; ``--pin`` milestones (default ``pre_decay``) are kept
  as well and do not count. Older folders (and any incomplete debris of a killed upload) are
  deleted in one commit, then ``main`` is super-squashed (deleting files alone frees no storage:
  history keeps the LFS objects) and the LFS objects no ref points to any more are purged with
  ``permanently_delete_lfs_files`` (the squash alone takes up to 36 h to show in the quota).
- Folders of the old layout (``step_*/`` + ``run/`` at the repo root) count as one unpinned
  checkpoint and rotate out like the others.

Model repo (bf16 weights, HF format): every permanent checkpoint (``step_*``: bf16 weights every
10%, full ``pre_decay``/final) is exported (``stream_export``, a few GB of RAM) and committed to
``main``, then branched ``step-NNNNNN``; each branch is squashed to one root commit, so deleting it
really drops its files. Only the newest ``--keep-model`` (3) branches are kept; ``pre_decay`` and
``final`` stay as tags. ``main`` (= newest) is squashed and orphaned LFS objects purged likewise.

Faults: every Hub call retries with exponential backoff (network, 5xx, 429 with Retry-After);
storage/quota errors drop the oldest unpinned checkpoint (never the newest complete one) and
retry. A pusher killed at any point redoes the step cleanly on restart: the data commit is
idempotent (unchanged files are skipped), the marker is only written after the uploaded file list
and sizes match. State: ``$RUN/hf_push/state.json``; every push/delete/squash/purge is appended to
``$RUN/hf_push/pushes.jsonl``. Only repos under ``--namespace`` are ever written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import sys
import tarfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "launch"))

COMPLETE = "trainer.json"  # the trainer's completion marker inside a checkpoint dir
MARKER = "COMPLETE.json"  # ours, per HF checkpoint folder, committed last
INDEX = "INDEX.json"
PREFIX = "checkpoints"
FORMAT = 1
RUN_FILES = ("launch_command.sh", "plan.json", "preflight.txt", "wandb_run.json", "wandb_config.json",
             "excluded.json", "supervisor_job.json", "metrics.jsonl", "events.jsonl", "DONE")
RUN_DIRS = ("goodput",)
CODE_EXCLUDE = {".git", "__pycache__", ".venv", "ref", "results", "wandb", "data", ".pytest_cache",
                ".ruff_cache", ".claude"}
QUOTA_WORDS = ("quota", "storage limit", "storage space", "insufficient storage", "no space left",
               "exceeded your storage")
STEP_DIR = re.compile(r"^step_(\d+)$")


def log(message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())}] {message}", flush=True)


def read_meta(path):
    try:
        return json.loads((Path(path) / COMPLETE).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def checkpoints(ckpt_dir):
    """Completed checkpoints, oldest first: dicts with path, step, kind, milestone, tokens, temporary."""
    ckpt_dir = Path(ckpt_dir)
    found = []
    for root, temporary in ((ckpt_dir, False), (ckpt_dir / "temporary", True)):
        for path in sorted(root.glob("step_*")) if root.is_dir() else []:
            meta = read_meta(path)
            if meta is None:
                continue
            found.append({"path": path, "step": int(meta["step"]), "kind": meta.get("kind", "full"),
                          "milestone": meta.get("milestone"), "tokens": meta.get("tokens"),
                          "temporary": temporary, "saved_at": meta.get("saved_at"), "world": meta.get("world")})
    return sorted(found, key=lambda c: (c["step"], c["temporary"]))


def files_of(root):
    """{relative posix path: size} of every file under ``root``."""
    root = Path(root)
    return {p.relative_to(root).as_posix(): p.stat().st_size for p in sorted(root.rglob("*")) if p.is_file()}


def folder_bytes(path):
    return sum(files_of(path).values())


def sha256_file(path, chunk=8 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def link_tree(src, dst):
    """Hard-link every file of ``src`` into ``dst``; checks ``src`` is still complete afterwards."""
    src, dst = Path(src), Path(dst)
    names = sorted(p.relative_to(src) for p in src.rglob("*") if p.is_file())
    if COMPLETE not in {str(n) for n in names}:
        raise FileNotFoundError(f"{src} has no {COMPLETE}")
    for name in names:
        (dst / name).parent.mkdir(parents=True, exist_ok=True)
        os.link(src / name, dst / name)
    if not (src / COMPLETE).exists():  # renamed/pruned while linking: the links may be partial
        raise FileNotFoundError(f"{src} vanished while staging")
    return len(names)


def code_dir_of(run_dir, explicit=None):
    """The frozen code the run trains with: ``explicit``, else ``--workdir`` of the launch command,
    else ``<run>/code``."""
    if explicit:
        return Path(explicit) if Path(explicit).is_dir() else None
    command = Path(run_dir) / "launch_command.sh"
    if command.is_file():
        try:
            words = shlex.split(command.read_text())
        except ValueError:
            words = []
        for i, word in enumerate(words[:-1]):
            if word == "--workdir" and Path(words[i + 1]).is_dir():
                return Path(words[i + 1])
    return Path(run_dir) / "code" if (Path(run_dir) / "code").is_dir() else None


def code_tarball(code, out):
    """``out`` = tar.gz of ``code`` without caches/VCS/data; rebuilt only when the tree changes."""
    code, out = Path(code), Path(out)
    stamp = out.with_suffix(".stamp")
    snapshot = code / "SNAPSHOT.json"
    key = snapshot.read_text() if snapshot.is_file() else str(max((p.stat().st_mtime for p in code.rglob("*.py")),
                                                                  default=0))
    key = f"{code.resolve()}\n{key}"
    if out.is_file() and stamp.is_file() and stamp.read_text() == key:
        return out

    def keep(info):
        parts = Path(info.name).parts
        return None if any(part in CODE_EXCLUDE for part in parts) or info.name.endswith(".pyc") else info

    tmp = out.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as tar:
        tar.add(code, arcname="code", filter=keep)
    tmp.replace(out)
    stamp.write_text(key)
    return out


# -- Hub errors ----------------------------------------------------------------------------------


def status_of(error):
    return getattr(getattr(error, "response", None), "status_code", None)


def is_quota_error(error):
    status = status_of(error)
    if status == 429:  # rate limit: wait, never free space
        return False
    return status in (402, 507) or any(word in str(error).lower() for word in QUOTA_WORDS)


def is_fatal(error):
    """Errors no retry fixes (auth, bad request): raised at once."""
    return status_of(error) in (400, 401, 403) and not is_quota_error(error)


class QuotaError(RuntimeError):
    pass


def retry(fn, attempts=6, delay=30.0, what="hf call", sleep=time.sleep):
    """``fn()`` with exponential backoff (honours Retry-After); quota errors raise ``QuotaError``."""
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as error:  # noqa: BLE001 - network and Hub errors are retryable
            if is_quota_error(error):
                raise QuotaError(str(error)) from error
            if is_fatal(error) or attempt == attempts - 1:
                raise
            wait = min(delay * 2**attempt, 1800)
            after = getattr(getattr(error, "response", None), "headers", None) or {}
            try:
                wait = max(wait, float(after.get("Retry-After", 0)))
            except (TypeError, ValueError):
                pass
            log(f"{what} failed ({type(error).__name__}: {str(error)[:300]}); retry {attempt + 1} in {wait:.0f}s")
            sleep(wait)
    return None


# -- READMEs -------------------------------------------------------------------------------------


def model_card(meta, run, model_repo, state_repo, keep):
    rows = "\n".join(f"| {k} | {v} |" for k, v in meta.items() if v is not None)
    wandb = run.get("wandb", {})
    links = [f"- training state (resume): [{state_repo}](https://huggingface.co/{state_repo})"] if state_repo else []
    if wandb.get("url"):
        links.append(f"- W&B run (public): {wandb['url']}")
    links = "\n".join(links)
    return f"""---
library_name: ohara
tags: [ohara, hybrid, moe, pretraining-checkpoint]
---

# {model_repo.split('/')[-1]}

Stage-1 pretraining checkpoint (4k context) of the ohara hybrid causal encoder-decoder:
d28 `final_v2` (SWA + KV-bridged global + token-sparse attention, mHC residual, n-gram memory,
256-expert MoE top-8 + shared expert), 0.98B active backbone matrix parameters (1.25B incl. the LM head) / 23.85B total parameters, Qwen3 tokenizer.
Base model, not instruction tuned. `main` is the newest checkpoint; the newest {keep} are also
branches `step-NNNNNN` (older ones are deleted to save space); `pre_decay` and `final` are tags
and are kept.

| field | value |
|---|---|
{rows}

{links}

```python
# git clone https://github.com/joey00072/ohara ; pip install -e ohara
from huggingface_hub import snapshot_download
from ohara.pretrain.export import load_hf
model = load_hf(snapshot_download("{model_repo}", revision="main"), device="cuda")
```
"""


def state_readme(repo, model_repo, index, manifest):
    rows = "\n".join(
        f"| {c['step']} | {c.get('tokens') or '?'} | {c.get('milestone') or c.get('kind')} | "
        f"{'**pinned**' if c.get('pinned') else ''} | {c.get('bytes', 0) / 1e9:.1f} GB | `{c['path']}` |"
        for c in index["checkpoints"])
    pins = ", ".join(f"`{p}`" for p in index["pins"]) or "none"
    data = "The run trains on synthetic or single-file data (no manifest)."
    if manifest:
        sources = "\n".join(f"  - `{name}`: " + ", ".join(f"`{p}`" for p in parts)
                            for name, parts in manifest.get("sources", {}).items())
        data = (f"Data shards are NOT in this repo. The manifest (`run/data_manifest.json` in each "
                f"checkpoint) reads uint32 token shards `<root>/<part>/*.bin` + `.json` sidecars "
                f"(scripts/data/prepare.py) under root `{manifest.get('root')}`:\n{sources}\n\n"
                f"Copy or re-tokenize exactly these parts (same shard files and order: the loader "
                f"position is a pure function of the shard list) to the new cluster and pass "
                f"`--data-root` to the fetch script to point the manifest there.")
    return f"""---
tags: [ohara, training-state]
---

# {repo}

Resumable training state of an ohara pretraining run (weights-only exports:
[{model_repo}](https://huggingface.co/{model_repo})). Each folder `checkpoints/step_NNNNNNNN/`
holds everything `Trainer.load` needs (`state/`: DCP model + optimizer shards incl. Muon
momentum, per-rank RNG, `trainer.json` with step, tokens and the data-loader position; router
bias is part of the model state) and the run around it (`run/`: model config, training config,
data manifest, frozen code `code.tar.gz`, launch command, logs). A folder is complete only when
its `COMPLETE.json` exists (written last; lists every file with size and sha256).

Retention: only the newest {index['keep']} complete checkpoints are kept (history is squashed and
orphaned LFS objects purged, so deleted checkpoints free storage). Pinned milestones ({pins}) are
kept in addition and do not count towards the {index['keep']}.

| step | tokens | kind | pinned | size | path |
|---|---|---|---|---|---|
{rows}

## Resume on another cluster

```bash
git clone https://github.com/joey00072/ohara && cd ohara && uv sync   # or use run/code.tar.gz
python scripts/launch/hf_fetch_checkpoint.py --repo {repo} --run-dir $RUN --step latest \\
    [--data-root /path/to/token/shards]     # or --step pre_decay / --step N
# verifies sizes + sha256, installs $RUN/ckpt/<temporary/>step_N (picked up by checkpoint.resume=auto),
# $RUN/ckpt/config.json, $RUN/data_manifest.json, $RUN/code; prints and writes $RUN/resume_command.sh
```

DCP reshards on load, so any world size works; keep `batch.batch_tokens` and `batch.seq_len` and
pick `batch.micro_batch` so that ranks x micro_batch is unchanged (the loader position counts
global sequences). RNG state is restored only on the same world size.

## Data

{data}
"""


# -- the pusher ------------------------------------------------------------------------------------


class Pusher:
    def __init__(self, args, api=None, export_fn=None, wandb_run=None):
        self.args = args
        for repo in (args.model_repo, args.state_repo):
            if repo and repo.split("/")[0] != args.namespace:
                raise SystemExit(f"refusing to push to {repo}: only {args.namespace}/* is allowed")
        self.run_dir = Path(args.run_dir)
        self.ckpt_dir = Path(args.ckpt_dir or self.run_dir / "ckpt")
        self.work = self.run_dir / "hf_push"
        self.staging = Path(args.staging or self.work / "staging")
        self.exports = Path(args.export_dir or self.work / "exports")
        self.work.mkdir(parents=True, exist_ok=True)
        self.pins = tuple(p for p in (args.pin or "").split(",") if p)
        self.state_path = self.work / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        self.state.setdefault("model", {})
        self.state.setdefault("model_skipped", [])
        self.state.setdefault("model_deferred", [])
        legacy = self.state.pop("state_last", None)
        self.state.pop("state_full", None)
        self.state.setdefault("last_push", legacy or {"step": -1, "time": 0.0})
        self.state.setdefault("remote", {})  # step -> marker summary of complete checkpoints on HF
        self.state.setdefault("inflight", None)
        self.state["pins"] = list(self.pins)
        self.state["keep"] = args.keep
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi()
        self.api, self.export_fn = api, export_fn or self.export
        self.wandb, self.lock = wandb_run, threading.Lock()
        self.created = set()
        self.save_state()

    # -- bookkeeping ---------------------------------------------------------

    def save_state(self):
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2, default=str) + "\n")
        tmp.replace(self.state_path)

    def journal(self, **entry):
        entry = {"time": time.time(), **entry}
        with open(self.work / "pushes.jsonl", "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")
        log(f"{entry.get('action', 'push')} {json.dumps({k: v for k, v in entry.items() if k != 'time'}, default=str)}")
        return entry

    def record(self, **entry):
        entry = self.journal(action="push", **entry)
        if self.wandb is not None:
            kind = entry["target"]
            with self.lock:
                self.wandb.log({"push/train_step": entry["step"], f"push/{kind}_gb": entry["bytes"] / 1e9,
                                f"push/{kind}_duration_s": entry["duration_s"],
                                f"push/{kind}_mb_per_s": entry["bytes"] / 1e6 / max(entry["duration_s"], 1e-9),
                                f"push/{kind}_tokens_b": (entry.get("tokens") or 0) / 1e9})

    def call(self, fn, what, attempts=None):
        return retry(fn, attempts=attempts or self.args.attempts, delay=self.args.retry_delay, what=what)

    def run_info(self):
        info = {}
        if (self.run_dir / "wandb_run.json").exists():
            info["wandb"] = json.loads((self.run_dir / "wandb_run.json").read_text())
        code = code_dir_of(self.run_dir, self.args.code_dir)
        if code is not None and (code / "SNAPSHOT.json").exists():
            info["code"] = json.loads((code / "SNAPSHOT.json").read_text())
        return info

    def loss_at(self, step):
        """Mean logged training loss over the last few log steps up to ``step`` (None if unknown)."""
        path = self.run_dir / "metrics.jsonl"
        if not path.exists():
            return None
        losses = []
        with open(path) as f:
            for line in f:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "loss" in record and record.get("step", 1 << 62) <= step:
                    losses = (losses + [record["loss"]])[-10:]
        return round(sum(losses) / len(losses), 4) if losses else None

    def ensure_repo(self, repo):
        if repo in self.created:
            return
        private = bool(self.args.private)
        self.call(lambda: self.api.create_repo(repo, private=private, exist_ok=True), f"create {repo}")
        if not private and getattr(self.call(lambda: self.api.repo_info(repo), "repo_info"), "private", False):
            self.call(lambda: self.api.update_repo_settings(repo, private=False), "make public")
        self.created.add(repo)

    def with_quota_retry(self, fn, repo, what, keep_step=None):
        for attempt in range(3):
            try:
                return self.call(fn, what)
            except QuotaError as error:
                if attempt == 2:
                    raise
                log(f"{what}: storage error ({error}); freeing space in {repo}")
                freed = self.free_model_space() if repo == self.args.model_repo else self.free_state_space(keep_step)
                if not freed:
                    raise
        return None

    def squash_and_purge(self, repo, branches=("main",)):
        """Squash ``branches`` and permanently delete LFS objects that no ref's tree points to."""
        for branch in branches:
            self.call(lambda branch=branch: self.api.super_squash_history(
                repo, branch=branch, commit_message=f"squash {branch}"), f"squash {repo}@{branch}")
        self.journal(action="squash", repo=repo, branches=list(branches))
        if not self.args.purge_lfs:
            return
        try:
            refs = self.call(lambda: self.api.list_repo_refs(repo), "refs")
            referenced = set()
            for ref in [*refs.branches, *refs.tags]:
                entries = self.call(lambda ref=ref: list(self.api.list_repo_tree(repo, revision=ref.target_commit,
                                                                                  recursive=True)), "tree")
                referenced |= {e.lfs.sha256 for e in entries if getattr(e, "lfs", None) is not None}
            stale = [f for f in self.call(lambda: list(self.api.list_lfs_files(repo)), "lfs files")
                     if f.file_oid not in referenced]
            if stale:
                self.call(lambda: self.api.permanently_delete_lfs_files(repo, stale), "purge lfs")
                self.journal(action="purge_lfs", repo=repo, files=len(stale), bytes=sum(f.size for f in stale))
        except Exception as error:  # noqa: BLE001 - the squash alone frees the space within ~36 h
            log(f"LFS purge of {repo} skipped: {type(error).__name__}: {str(error)[:300]}")

    # -- model repo ----------------------------------------------------------

    def export(self, checkpoint, out):
        stream_export(checkpoint["path"], self.ckpt_dir / "config.json", out, tokenizer=self.args.tokenizer or None,
                      info={"step": checkpoint["step"], "tokens": checkpoint["tokens"],
                            "kind": checkpoint["milestone"] or checkpoint["kind"]})

    def push_model(self, checkpoint):
        repo, step = self.args.model_repo, checkpoint["step"]
        out = self.exports / f"step_{step:08d}"
        shutil.rmtree(out, ignore_errors=True)
        start = time.time()
        try:
            self.export_fn(checkpoint, out)
        except FileNotFoundError as error:  # pruned (only non-milestone fulls are) before the export
            log(f"skip model step {step}: {error}")
            shutil.rmtree(out, ignore_errors=True)
            return False
        exported = time.time() - start
        meta = {"step": step, "tokens": checkpoint["tokens"], "milestone": checkpoint["milestone"],
                "source": checkpoint["kind"], "train_loss_nats": self.loss_at(step)}
        info = self.run_info()
        if "code" in info:
            meta["code_tree_sha1"] = info["code"].get("tree_sha1")
        (out / "README.md").write_text(model_card(meta, info, repo, self.args.state_repo, self.args.keep_model))
        self.ensure_repo(repo)
        size, branch = folder_bytes(out), f"step-{step:06d}"
        upload = time.time()

        def commit():
            return self.api.upload_folder(repo_id=repo, folder_path=str(out), revision="main", delete_patterns="*",
                                          commit_message=f"step {step}: {checkpoint['milestone'] or checkpoint['kind']}")

        oid = getattr(self.with_quota_retry(commit, repo, f"upload {repo} {branch}"), "oid", None)
        self.call(lambda: self.api.create_branch(repo, branch=branch, revision=oid, exist_ok=True), "branch")
        # One root commit per branch: no shared history, so deleting the branch frees its files.
        self.call(lambda: self.api.super_squash_history(repo, branch=branch, commit_message=f"step {step}"),
                  "squash branch")
        head = self.branch_head(repo, branch) or oid
        tag = None
        if checkpoint["kind"] == "full" and checkpoint["milestone"]:
            tag = "final" if checkpoint["milestone"] in ("100pct", "final") else checkpoint["milestone"]
            self.call(lambda: self.api.create_tag(repo, tag=tag, revision=head, exist_ok=True), "tag")
        shutil.rmtree(out, ignore_errors=True)
        self.state["model"][str(step)] = {"branch": branch, "oid": head, "tag": tag, "time": time.time()}
        self.save_state()
        self.record(target="model", repo=repo, revision=branch, step=step, tokens=checkpoint["tokens"],
                    bytes=size, duration_s=round(time.time() - upload, 1), export_s=round(exported, 1), oid=head)
        self.rotate_model()
        return True

    def branch_head(self, repo, branch):
        refs = self.call(lambda: self.api.list_repo_refs(repo), "refs")
        return next((b.target_commit for b in refs.branches if b.name == branch), None)

    def model_branches(self, repo):
        refs = self.call(lambda: self.api.list_repo_refs(repo), "refs")
        return sorted((b.name for b in refs.branches if re.fullmatch(r"step-\d+", b.name)),
                      key=lambda name: int(name.split("-")[1]))

    def rotate_model(self, extra=0):
        """Delete ``step-*`` branches beyond the newest ``--keep-model`` (- ``extra``), squash main, purge."""
        repo = self.args.model_repo
        branches = self.model_branches(repo)
        keep = max(1, self.args.keep_model - extra)
        drop = branches[:-keep] if len(branches) > keep else []
        for branch in drop:
            self.call(lambda branch=branch: self.api.delete_branch(repo, branch=branch), "delete branch")
            self.journal(action="delete", target="model", repo=repo, revision=branch)
        self.squash_and_purge(repo)
        return bool(drop)

    def free_model_space(self):
        return self.rotate_model(extra=len(self.model_branches(self.args.model_repo)))

    # -- state repo: remote view -----------------------------------------------

    def remote_state(self):
        """{step: {"prefix", "complete", "legacy", "marker", "paths"}} of the state repo's main."""
        repo = self.args.state_repo
        files = self.call(lambda: list(self.api.list_repo_files(repo)), "files")
        found = {}
        for path in files:
            parts = path.split("/")
            if parts[0] == PREFIX and len(parts) >= 3 and STEP_DIR.match(parts[1]):
                entry = found.setdefault(int(STEP_DIR.match(parts[1]).group(1)),
                                         {"prefix": f"{PREFIX}/{parts[1]}", "complete": False, "legacy": False,
                                          "paths": []})
                entry["paths"].append(path)
                entry["complete"] |= parts[2] == MARKER and len(parts) == 3
            elif len(parts) >= 2 and STEP_DIR.match(parts[0]):  # old layout: step_N/ + run/ at the root
                entry = found.setdefault(int(STEP_DIR.match(parts[0]).group(1)),
                                         {"prefix": parts[0], "complete": False, "legacy": True, "paths": []})
                entry["paths"].append(path)
                entry["complete"] |= parts[1] == COMPLETE and len(parts) == 2
        for step, entry in found.items():
            if entry["legacy"]:
                entry["marker"] = {"step": step, "milestone": None, "kind": "legacy"}
            elif entry["complete"]:
                entry["marker"] = self.read_marker(step, entry["prefix"])
        return found

    def read_marker(self, step, prefix):
        cached = self.state["remote"].get(str(step))
        if cached:
            return cached
        repo = self.args.state_repo
        path = self.call(lambda: self.api.hf_hub_download(repo, f"{prefix}/{MARKER}",
                                                          local_dir=str(self.work / "markers")), "marker")
        marker = json.loads(Path(path).read_text())
        summary = {k: marker.get(k) for k in ("step", "tokens", "kind", "milestone", "origin", "total_bytes",
                                              "pushed_at")}
        self.state["remote"][str(step)] = summary
        return summary

    def pinned(self, marker):
        return bool(marker) and marker.get("milestone") in self.pins

    def index(self, remote):
        entries = []
        for step in sorted(s for s, e in remote.items() if e["complete"]):
            marker = remote[step]["marker"] or {}
            entries.append({"step": step, "path": remote[step]["prefix"], "tokens": marker.get("tokens"),
                            "kind": marker.get("kind"), "milestone": marker.get("milestone"),
                            "pinned": self.pinned(marker), "bytes": marker.get("total_bytes") or 0,
                            "legacy": remote[step]["legacy"]})
        return {"format": FORMAT, "keep": self.args.keep, "pins": list(self.pins), "checkpoints": entries,
                "updated_at": time.time()}

    def manifest(self):
        path = self.work / "data_manifest.json"
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return None

    def meta_operations(self, remote):
        from huggingface_hub import CommitOperationAdd

        index = self.index(remote)
        readme = state_readme(self.args.state_repo, self.args.model_repo, index, self.manifest())
        return [CommitOperationAdd(path_in_repo=INDEX, path_or_fileobj=(json.dumps(index, indent=2) + "\n").encode()),
                CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=readme.encode())]

    # -- state repo: push ---------------------------------------------------

    def stage_state(self, checkpoint):
        """``<staging>/step_N/{state,run}``: hard links of the checkpoint and copies of the run files.
        ``STAGED.json`` is written last; a staged dir with it is reused after a restart."""
        step = checkpoint["step"]
        root = self.staging / f"step_{step:08d}"
        if (root / "STAGED.json").is_file():
            return root
        shutil.rmtree(root, ignore_errors=True)
        link_tree(checkpoint["path"], root / "payload" / "state")
        run = root / "payload" / "run"
        run.mkdir(parents=True)
        for name in RUN_FILES:
            if (self.run_dir / name).is_file():
                shutil.copy2(self.run_dir / name, run / name)
        for name in RUN_DIRS:
            if (self.run_dir / name).is_dir():
                shutil.copytree(self.run_dir / name, run / name)
        for name in ("config.json", "milestones.json"):
            if (self.ckpt_dir / name).is_file():
                shutil.copy2(self.ckpt_dir / name, run / f"ckpt_{name}")
        config = (read_meta(root / "payload" / "state") or {}).get("config", {})
        (run / "train_config.json").write_text(json.dumps(config, indent=2) + "\n")
        source = config.get("data", {}).get("source")
        info = {"data_source": source, "manifest": None, "code_dir": None}
        if source and str(source).endswith(".json") and Path(source).is_file():
            shutil.copy2(source, run / "data_manifest.json")
            shutil.copy2(source, self.work / "data_manifest.json")
            info["manifest"] = str(source)
        code = code_dir_of(self.run_dir, self.args.code_dir)
        if code is not None:
            tarball = code_tarball(code, self.work / "code.tar.gz")
            if tarball.stat().st_size <= self.args.max_code_mb * 1e6:
                shutil.copy2(tarball, run / "code.tar.gz")
                info["code_dir"] = str(code)
            else:
                log(f"code tarball of {code} is {tarball.stat().st_size / 1e6:.0f} MB > --max-code-mb: not pushed")
        info |= {"origin": "temporary" if checkpoint["temporary"] else "permanent", "source_path": str(checkpoint["path"])}
        (root / "STAGED.json").write_text(json.dumps({"checkpoint": {k: v for k, v in checkpoint.items() if k != "path"},
                                                      **info}, indent=2) + "\n")
        return root

    def clean_staging(self, keep=None):
        for path in self.staging.glob("step_*") if self.staging.is_dir() else []:
            if path.name != keep:
                shutil.rmtree(path, ignore_errors=True)

    def push_state(self, checkpoint, now=None):
        repo, step = self.args.state_repo, checkpoint["step"]
        name = f"step_{step:08d}"
        self.clean_staging(keep=name)  # drop links of an older target: free the trainer's disk
        try:
            root = self.stage_state(checkpoint)
        except FileNotFoundError as error:  # pruned before it was linked: take the next one
            log(f"skip state step {step}: {error}")
            shutil.rmtree(self.staging / name, ignore_errors=True)
            return False
        staged = json.loads((root / "STAGED.json").read_text())
        payload, prefix = root / "payload", f"{PREFIX}/{name}"
        local = files_of(payload)
        self.ensure_repo(repo)
        self.state["inflight"] = {"step": step, "prefix": prefix, "since": time.time()}
        self.save_state()
        start = time.time()
        label = checkpoint["milestone"] or checkpoint["kind"]

        def commit():  # idempotent: unchanged files are skipped, stale ones under prefix deleted
            return self.api.upload_folder(repo_id=repo, folder_path=str(payload), path_in_repo=prefix,
                                          revision="main", delete_patterns="*",
                                          commit_message=f"step {step} ({label}): data")

        data = self.with_quota_retry(commit, repo, f"upload {repo} step {step}", keep_step=step)
        uploaded = time.time() - start
        files = self.verify_upload(prefix, payload, local)
        marker = {"format": FORMAT, "step": step, "tokens": checkpoint["tokens"], "kind": checkpoint["kind"],
                  "milestone": checkpoint["milestone"], "origin": staged["origin"],
                  "pinned": checkpoint["milestone"] in self.pins, "world": checkpoint.get("world"),
                  "saved_at": checkpoint.get("saved_at"), "pushed_at": time.time(),
                  "total_bytes": sum(local.values()), "data_commit": getattr(data, "oid", None),
                  "data_source": staged.get("data_source"), "code_dir": staged.get("code_dir"),
                  "run_dir": str(self.run_dir), "host": socket.gethostname(), "files": files}
        remote = self.remote_state()
        remote[step] = {"prefix": prefix, "complete": True, "legacy": False, "paths": [],
                        "marker": {k: marker.get(k) for k in ("step", "tokens", "kind", "milestone", "origin",
                                                               "total_bytes", "pushed_at")}}
        from huggingface_hub import CommitOperationAdd

        operations = [CommitOperationAdd(path_in_repo=f"{prefix}/{MARKER}",
                                         path_or_fileobj=(json.dumps(marker, indent=2) + "\n").encode())]
        operations += self.meta_operations(remote)
        self.with_quota_retry(lambda: self.api.create_commit(repo, operations=operations,
                                                             commit_message=f"step {step} ({label}): COMPLETE"),
                              repo, f"marker {repo} step {step}", keep_step=step)
        self.state["remote"][str(step)] = remote[step]["marker"]
        self.state["inflight"] = None
        self.state["last_push"] = {"step": step, "time": start if now is None else now}
        self.save_state()
        self.record(target="state", repo=repo, revision="main", path=prefix, step=step, tokens=checkpoint["tokens"],
                    bytes=sum(local.values()), duration_s=round(time.time() - start, 1),
                    upload_s=round(uploaded, 1), kind=label, pinned=marker["pinned"], oid=getattr(data, "oid", None))
        self.rotate_state(remote)
        shutil.rmtree(root, ignore_errors=True)
        return True

    def verify_upload(self, prefix, payload, local):
        """The uploaded file list must equal the local one, sizes included; returns the marker's
        file entries (sha256 from the Hub's LFS oid, computed locally for small non-LFS files)."""
        entries = self.call(lambda: [e for e in self.api.list_repo_tree(self.args.state_repo, path_in_repo=prefix,
                                                                         recursive=True) if hasattr(e, "size")
                                     and e.size is not None and not getattr(e, "path", "").endswith("/")],
                            "tree")
        remote = {e.path[len(prefix) + 1:]: e for e in entries}
        remote.pop(MARKER, None)
        if set(remote) != set(local):
            raise RuntimeError(f"{prefix}: uploaded files differ: missing {sorted(set(local) - set(remote))[:5]}, "
                               f"extra {sorted(set(remote) - set(local))[:5]}")
        files = []
        for path, size in sorted(local.items()):
            entry = remote[path]
            if entry.size != size:
                raise RuntimeError(f"{prefix}/{path}: {entry.size} bytes on the Hub, {size} local")
            lfs = getattr(entry, "lfs", None)
            sha = lfs.sha256 if lfs is not None else sha256_file(payload / path)
            files.append({"path": path, "size": size, "sha256": sha, "lfs": lfs is not None})
        return files

    def rotate_state(self, remote=None):
        """Keep the newest ``--keep`` complete unpinned checkpoints (+ pinned); delete the rest and
        incomplete debris (never the in-flight upload) in one commit, then squash and purge."""
        repo = self.args.state_repo
        remote = remote if remote is not None else self.remote_state()
        inflight = (self.state.get("inflight") or {}).get("step")
        complete = sorted(s for s, e in remote.items() if e["complete"])
        unpinned = [s for s in complete if not self.pinned(remote[s]["marker"])]
        drop = unpinned[:-self.args.keep] if len(unpinned) > self.args.keep else []
        debris = [s for s, e in remote.items() if not e["complete"] and s != inflight]
        if not drop and not debris:
            self.squash_and_purge(repo)
            return False
        self.delete_state(remote, drop + debris, reason="rotate")
        return True

    def delete_state(self, remote, steps, reason):
        from huggingface_hub import CommitOperationDelete

        repo = self.args.state_repo
        operations = [CommitOperationDelete(path_in_repo=f"{remote[s]['prefix']}/") for s in steps]
        survivors = {s: e for s, e in remote.items() if s not in steps}
        if any(remote[s]["legacy"] for s in steps) and not any(e["legacy"] for e in survivors.values()) and any(
                p.startswith("run/") for p in self.call(lambda: list(self.api.list_repo_files(repo)), "files")):
            operations.append(CommitOperationDelete(path_in_repo="run/"))  # the old layout's shared run/
        operations += self.meta_operations(survivors)
        self.call(lambda: self.api.create_commit(repo, operations=operations,
                                                 commit_message=f"{reason}: delete steps {sorted(steps)}"), "delete")
        for step in steps:
            self.state["remote"].pop(str(step), None)
            self.journal(action="delete", target="state", repo=repo, step=step, path=remote[step]["prefix"],
                         reason=reason, complete=remote[step]["complete"],
                         bytes=(remote[step].get("marker") or {}).get("total_bytes"))
        self.save_state()
        self.squash_and_purge(repo)

    def free_state_space(self, keep_step=None):
        """Quota: drop incomplete debris and then the oldest unpinned complete checkpoint, but never
        the newest complete one (the run must stay resumable from HF)."""
        remote = self.remote_state()
        debris = [s for s, e in remote.items() if not e["complete"] and s != keep_step]
        complete = sorted(s for s, e in remote.items() if e["complete"] and not self.pinned(e["marker"]))
        newest = max((s for s, e in remote.items() if e["complete"]), default=None)
        candidates = [s for s in complete if s != newest]
        steps = debris + candidates[:1]
        if not steps:
            log("storage error but nothing left to drop (only pinned + the newest checkpoint)")
            return False
        self.delete_state(remote, steps, reason="quota")
        return True

    # -- loop ----------------------------------------------------------------

    def poll(self, now=None):
        """One scan; returns True when the run is DONE and everything is pushed."""
        now = time.time() if now is None else now
        found = checkpoints(self.ckpt_dir)
        permanent = [c for c in found if not c["temporary"]]
        done = (self.run_dir / "DONE").exists()
        # State first: it is what a resume needs, and a model export killed by the OOM killer must
        # not block it (I41).
        if self.args.state_repo:
            pushed = {int(s) for s in self.state["remote"]}
            resumable = [c for c in found if c["kind"] != "weights"]
            for checkpoint in resumable:  # permanent full milestones (pre_decay, final): always
                if not checkpoint["temporary"] and checkpoint["milestone"] and checkpoint["step"] not in pushed:
                    if self.push_state(checkpoint, now):
                        pushed.add(checkpoint["step"])
            resumable = [c for c in checkpoints(self.ckpt_dir) if c["kind"] != "weights"]
            staged, urgent = self.resumable_inflight(), done
            if staged is not None and (not resumable or staged["step"] >= resumable[-1]["step"]):
                resumable = [c for c in resumable if c["step"] < staged["step"]] + [staged]
                urgent = True  # finish a killed upload now, whatever the cadence says
            last = self.state["last_push"]
            if resumable and resumable[-1]["step"] > max(pushed, default=-1) and (
                    urgent or now - last["time"] >= self.args.state_every_hours * 3600):
                self.push_state(resumable[-1], now)
            elif self.state.get("inflight") and not (self.staging / f"step_{self.state['inflight']['step']:08d}").exists():
                self.rotate_state()  # a killed upload whose checkpoint is gone: clear its debris
                self.state["inflight"] = None
                self.save_state()
        if self.args.model_repo:
            # Only what will survive the rotation: tagged fulls and the newest --keep-model.
            todo = [c for c in permanent if str(c["step"]) not in self.state["model"]
                    and c["step"] not in self.state["model_skipped"]]
            newest = {c["step"] for c in permanent[-self.args.keep_model:]}

            def export_fits():
                return memory_limit_gb() >= getattr(self.args, "full_export_gb", 0.0)

            for checkpoint in todo:
                if checkpoint["kind"] == "full" and not export_fits():
                    # A full checkpoint's fp32 n-gram table needs ~2x 11 GB during the DCP load; the
                    # pusher shares a training node (<=20 GB). Export it later with more memory (I41).
                    if checkpoint["step"] not in self.state["model_deferred"]:
                        self.state["model_deferred"].append(checkpoint["step"])
                        self.journal(action="defer", target="model", step=checkpoint["step"],
                                     reason=f"export needs >= {getattr(self.args, 'full_export_gb', 0)} GB RAM")
                        self.save_state()
                        (self.run_dir / "hf_push" / "DEFERRED_EXPORTS.json").write_text(
                            json.dumps(sorted(self.state["model_deferred"])) + "\n")
                    continue
                if checkpoint["step"] in newest or (checkpoint["kind"] == "full" and checkpoint["milestone"]):
                    self.push_model(checkpoint)
                else:
                    self.state["model_skipped"].append(checkpoint["step"])
                    self.journal(action="skip", target="model", step=checkpoint["step"], reason="superseded")
                    self.save_state()
        if not done:
            return False
        final = [c for c in checkpoints(self.ckpt_dir) if c["kind"] != "weights"]
        state_ok = not self.args.state_repo or not final or final[-1]["step"] <= max(
            (int(s) for s in self.state["remote"]), default=-1)
        model_ok = not self.args.model_repo or all(str(c["step"]) in self.state["model"]
                                                    or c["step"] in self.state["model_skipped"]
                                                    or c["step"] in self.state["model_deferred"] for c in permanent)
        return state_ok and model_ok

    def resumable_inflight(self):
        """The checkpoint of a killed upload, from its staged hard links (the original may be pruned)."""
        inflight = self.state.get("inflight")
        if not inflight:
            return None
        root = self.staging / f"step_{inflight['step']:08d}"
        try:
            staged = json.loads((root / "STAGED.json").read_text())
        except (OSError, json.JSONDecodeError):
            return None
        return {**staged["checkpoint"], "path": root / "payload" / "state"}

    def loop(self):
        while True:
            if self.wandb is not None:
                sync_train_run(self.run_dir)
            try:
                if self.poll():
                    # The supervisor stops resubmitting the pusher once IDLE is newer than DONE.
                    (self.work / "IDLE").write_text(json.dumps({"time": time.time()}) + "\n")
                    log("run DONE and pushed; wrote hf_push/IDLE; exiting")
                    return
            except Exception as error:  # noqa: BLE001 - keep watching; the next poll retries
                log(f"poll failed: {type(error).__name__}: {error}")
                self.journal(action="error", error=f"{type(error).__name__}: {str(error)[:500]}")
            if self.args.once:
                return
            time.sleep(self.args.poll)


# -- bounded-memory export --------------------------------------------------------------------


def memory_limit_gb():
    """This process's memory limit: the Slurm job's allocation (SLURM_MEM_PER_NODE, MB) if set, else
    a cgroup limit, else physical RAM. (Inside our Slurm-in-k8s jobs /sys/fs/cgroup is the node's
    root cgroup, so memory.max reads "max": the env var is the reliable source, I42.)"""
    if os.environ.get("SLURM_MEM_PER_NODE", "").isdigit():
        return int(os.environ["SLURM_MEM_PER_NODE"]) / 1e3
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            text = Path(path).read_text().strip()
            if text and text != "max" and int(text) < 1 << 60:
                return int(text) / 1e9
        except (OSError, ValueError):
            continue
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9


def stream_export(checkpoint, config_path, out, *, tokenizer=None, info=None, shard_gb=2.0, big_gb=4.0):
    """``ohara.pretrain.export.export_hf`` without holding the model in RAM: the DCP checkpoint
    is read one module group at a time (``shard_gb`` of bf16 per safetensors file, plus one
    group in its stored dtype), so a d28 export fits a few GB instead of ~50-100."""
    import torch
    import torch.distributed.checkpoint as dcp
    from safetensors.torch import save_file
    from torch.distributed.checkpoint import FileSystemReader

    from ohara.pretrain.export import (
        KEEP_FP32,
        TRANSIENT,
        _meta_model,
        _shapes,
        _strip,
        config_dict,
        convert_experts,
        read_config,
    )

    cfg = read_config(config_path)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stored = FileSystemReader(str(checkpoint)).read_metadata().state_dict_metadata
    found = {_strip(fqn[len("model."):]): (fqn, meta) for fqn, meta in stored.items()
             if fqn.startswith("model.") and hasattr(meta, "size")}
    layout = "w13" if any(name.endswith(".w13") for name in found) else "split"
    expected = convert_experts(_shapes(_meta_model(cfg).state_dict()), layout)
    if missing := [n for n in expected if n not in found and not n.endswith(TRANSIENT)]:
        raise KeyError(f"{checkpoint} lacks {len(missing)} model tensors, e.g. {missing[:3]}")
    groups = {}  # module prefix -> names (expert gate/up stay together for the layout conversion)
    for name in expected:
        if name in found:
            groups.setdefault(name.rsplit(".", 1)[0], []).append(name)
    shards, current, size = [], [], 0
    for names in groups.values():
        nbytes = sum(2 * expected[n].numel() for n in names)
        if current and size + nbytes > shard_gb * 1e9:
            shards.append(current)
            current, size = [], 0
        current, size = current + names, size + nbytes
    shards.append(current)
    weight_map, total = {}, 0
    for index, names in enumerate(shards):
        template = {found[n][0]: torch.empty(found[n][1].size, dtype=found[n][1].properties.dtype) for n in names}
        dcp.load(template, checkpoint_id=str(checkpoint), no_dist=True)
        tensors = convert_experts({n: template[found[n][0]] for n in names}, "split")
        del template
        # A tensor over big_gb keeps its stored dtype: converting would hold fp32 + bf16 at once
        # (the d28 n-gram table is 11.2 GB fp32 in a full checkpoint, so 16.8 GB peak OOMed the
        # 16 GB pusher job on pre_decay, I41). Loaders cast on load.
        tensors = {n: (t.to(torch.bfloat16) if t.is_floating_point() and not n.endswith(KEEP_FP32)
                       and t.numel() * t.element_size() <= big_gb * 1e9 else t).contiguous()
                   for n, t in tensors.items()}
        file = f"model-{index + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(tensors, str(out / file), metadata={"format": "pt"})
        weight_map |= dict.fromkeys(tensors, file)
        total += sum(t.numel() * t.element_size() for t in tensors.values())
        del tensors
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}, indent=2) + "\n")
    payload = {"architectures": ["HybridCED"], "model_type": "ohara_hybrid",
               "ohara_class": "ohara.models.hybrid.HybridCED", "torch_dtype": "bfloat16",
               **config_dict(cfg), "ohara_info": dict(info or {})}
    (out / "config.json").write_text(json.dumps(payload, indent=2) + "\n")
    if tokenizer:
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(tokenizer).save_pretrained(out)
    return out


# -- W&B ops run -----------------------------------------------------------------------------


def start_wandb(args, run_dir):
    """``<run id>-ops`` in the training run's group: push records, GPU health, reference curves."""
    import wandb

    identity = json.loads((run_dir / "wandb_run.json").read_text())
    run = wandb.init(entity=identity["entity"], project=identity["project"], group=identity["group"],
                     name=f"{identity['run_id']}-ops", id=f"{identity['run_id']}-ops", job_type="ops",
                     resume="allow", dir=str(run_dir / "hf_push"),
                     config={"model_repo": args.model_repo, "state_repo": args.state_repo,
                             "state_every_hours": args.state_every_hours, "train_run": identity["url"]})
    run.define_metric("push/train_step")
    run.define_metric("push/*", step_metric="push/train_step")
    run.define_metric("data/tokens")
    run.define_metric("ref/*", step_metric="data/tokens")
    run.define_metric("ops/time_h")
    run.define_metric("gpu/*", step_metric="ops/time_h")
    marker = run_dir / "hf_push" / "reference_logged"
    if not marker.exists():
        from wandb_setup import REFERENCE, reference_bpb

        offset = REFERENCE["constant_lr_offset"]
        for i in range(61):
            tokens = 1e9 * 300 ** (i / 60)  # 1B .. 300B, log-spaced
            decayed = {name: reference_bpb(name, tokens) for name in ("w16_chinchilla", "w7_loss_fit")}
            run.log({"data/tokens": tokens, **{f"ref/{k}_decayed_bpb": v for k, v in decayed.items()},
                     **{f"ref/{k}_constant_lr_bpb": v + offset for k, v in decayed.items()}})
        marker.write_text("1\n")
    return run


def sync_train_run(run_dir):
    """Give the training run its group and ``wandb_config.json`` (the trainer sets group = run name
    and cannot read a config file); repeated each poll since a resumed job resets the group."""
    try:
        import wandb

        identity = json.loads((run_dir / "wandb_run.json").read_text())
        extra = json.loads((run_dir / "wandb_config.json").read_text())
        run = wandb.Api(timeout=60).run(f"{identity['entity']}/{identity['project']}/{identity['run_id']}")
        if run.group != identity["group"] or "ohara_run" not in run.config:
            run.group = identity["group"]
            run.config.update(extra)
            run.update()
            log(f"W&B training run: group {identity['group']}, config ohara_run set")
    except Exception as error:  # noqa: BLE001 - the run may not exist yet
        if "Could not find run" not in str(error):
            log(f"W&B training run sync skipped: {str(error)[:200]}")


def gpu_health_thread(run, lock, directory, every=60.0):
    from ohara.pretrain.monitor import GpuHealthReader

    reader, start = GpuHealthReader(directory), time.time()

    def loop():
        import wandb

        first = True  # the first read replays the whole history: no alerts for it
        while True:
            try:
                if Path(directory).is_dir():
                    metrics, events = reader.read()
                    with lock:
                        if metrics:
                            run.log({"ops/time_h": (time.time() - start) / 3600, **metrics})
                        for event in [] if first else events:
                            if "power violation" not in event.message.lower():
                                run.alert(title=f"{event.check} {event.message.split(':')[0]}", text=event.message,
                                          level=wandb.AlertLevel.WARN, wait_duration=3600)
                    first = False
            except Exception as error:  # noqa: BLE001 - monitoring must never stop the pusher
                log(f"gpu health logging failed: {error}")
            time.sleep(every)

    thread = threading.Thread(target=loop, daemon=True, name="gpu-health")
    thread.start()
    return thread


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--ckpt-dir", help="default <run>/ckpt")
    parser.add_argument("--model-repo", default="joey00072/ohara-d28-a1b-stage1", help="'' = no weights pushes")
    parser.add_argument("--state-repo", default="joey00072/ohara-d28-a1b-stage1-state", help="'' = no state pushes")
    parser.add_argument("--namespace", default="joey00072", help="the only HF namespace written to")
    parser.add_argument("--state-every-hours", type=float, default=1.0)
    parser.add_argument("--keep", type=int, default=3, help="complete state checkpoints kept on HF (pins extra)")
    parser.add_argument("--keep-model", type=int, default=3, help="step-* branches kept in the model repo")
    parser.add_argument("--full-export-gb", type=float, default=48.0,
                        help="RAM a full-checkpoint weights export needs; below it the export is deferred")
    parser.add_argument("--pin", default="pre_decay",
                        help="comma-separated milestones kept outside --keep ('' = none)")
    parser.add_argument("--purge-lfs", type=int, default=1, help="permanently delete orphaned LFS objects")
    parser.add_argument("--private", action="store_true", help="create repos private (default: public)")
    parser.add_argument("--code-dir", help="frozen code to tar (default: launch command --workdir, else <run>/code)")
    parser.add_argument("--max-code-mb", type=float, default=512)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B", help="'' = no tokenizer in exports")
    parser.add_argument("--staging", help="hard-link staging (same filesystem as the checkpoints)")
    parser.add_argument("--export-dir", help="HF exports (local disk; default <run>/hf_push/exports)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--poll", type=float, default=120.0)
    parser.add_argument("--attempts", type=int, default=6)
    parser.add_argument("--retry-delay", type=float, default=30.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--allow-login", action="store_true", help="allow running on a login* host")
    parser.add_argument("--wandb", action="store_true", help="log pushes and GPU health to W&B (<run id>-ops)")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if socket.gethostname().startswith("login") and not args.allow_login:
        raise SystemExit("refusing to run on a login pod (4 GiB limit); submit scripts/launch/hf_pusher.sh")
    run_dir = Path(args.run_dir)
    import torch

    torch.set_num_threads(args.threads)
    wandb_run = start_wandb(args, run_dir) if args.wandb else None
    pusher = Pusher(args, wandb_run=wandb_run)
    if wandb_run is not None:
        gpu_health_thread(wandb_run, pusher.lock, run_dir / "gpu_health")
    pusher.loop()
    if wandb_run is not None:
        wandb_run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
