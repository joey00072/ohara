"""Eval-node watcher: export new checkpoints and evaluate them on this node's GPUs, asynchronously.

    python scripts/eval/watch.py --ckpt-root $RUN/ckpt --work-dir $RUN/eval --gpus 0,1,2,3 \
        --wandb-group stage1-d28 --wandb-entity joey00072 --wandb-public

Checkpoints are the completed ``step_*/`` directories of ohara.pretrain.checkpoint (those with
``trainer.json``; milestones are named there), its ``temporary/step_*`` (with
``--fast-every-tokens``), or the entries of ``<ckpt-root>/manifest.jsonl`` if a run writes one.
The model config is ``--config`` (default ``<ckpt-root>/config.json``). Each checkpoint is
exported once (bf16 safetensors, CPU subprocess) and every suite runs as its own job on a free
GPU slot (repeat a GPU in ``--gpus`` for two jobs on it).

Tiers (scripts/eval/suites.py): milestone / pre_decay / final / ema checkpoints get ``--full``,
the others ``--fast``. Periodic checkpoints are thinned by ``--eval-every`` (entries) and
``--fast-every-tokens``, newest first (``--backlog``). Results are appended to
``<work-dir>/results.jsonl`` (restarts skip what is done) and logged to the W&B run
``<group>-eval`` in the training run's project and group, x-axis ``data/tokens``.
``--once`` exits when nothing is left (catch-up mode); ``--replay`` only re-logs results.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ALWAYS = {"milestone", "pre_decay", "final", "ema"}
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE] + [str(HERE)]  # never shadow HF `evaluate`

from suites import TIERS  # noqa: E402


def discover(root, temporary=False):
    """Finished checkpoints: our manifest.jsonl, else W3's ``step_*/trainer.json``
    (ohara.pretrain.checkpoint), plus ``temporary/step_*`` when ``temporary``."""
    from ohara.pretrain.export import read_manifest

    entries = read_manifest(root)
    if entries:
        return entries
    paths = sorted(Path(root).glob("step_*")) + (sorted(Path(root).glob("temporary/step_*")) if temporary else [])
    for path in paths:
        try:
            meta = json.loads((path / "trainer.json").read_text())
        except (OSError, ValueError):  # Incomplete, or pruned while we looked.
            continue
        name = meta.get("milestone")
        kind = "periodic" if not name else "pre_decay" if "decay" in str(name) else "milestone"
        entries.append({"step": meta["step"], "tokens": meta.get("tokens"), "path": str(path),
                        "kind": kind, "milestone": name})
    unique = {}
    for entry in entries:  # A permanent checkpoint wins over a temporary one of the same step.
        unique.setdefault(entry["step"], entry)
    return sorted(unique.values(), key=lambda e: e["step"])


def select(entries, done, eval_every, backlog, every_tokens=0, last_tokens=None):
    """Checkpoints to evaluate, newest first: every special one, plus a thinned periodic set
    (every ``eval_every``-th entry; with ``every_tokens``, only those at least that many tokens
    past ``last_tokens``, the newest periodic checkpoint already evaluated)."""
    periodic = [e for e in entries if e.get("kind", "periodic") not in ALWAYS]
    keep = [e for i, e in enumerate(periodic) if i % eval_every == eval_every - 1 or i == len(periodic) - 1]
    if every_tokens and last_tokens is not None:
        keep = [e for e in keep if (e.get("tokens") or 0) >= last_tokens + every_tokens]
    keep = sorted((e for e in keep if e["step"] not in done), key=lambda e: -e["step"])[:backlog]
    chosen = [e for e in entries if e.get("kind") in ALWAYS] + keep
    unique = {e["step"]: e for e in chosen if e["step"] not in done}
    return sorted(unique.values(), key=lambda e: (e.get("kind") not in ALWAYS, -e["step"]))


class Watcher:
    def __init__(self, args):
        self.args = args
        self.work = Path(args.work_dir)
        (self.work / "logs").mkdir(parents=True, exist_ok=True)
        self.results = self.work / "results.jsonl"
        # bf16 exports (~48 GB each at d28) can live on node-local NVMe instead of the shared FS.
        self.exports = Path(args.export_dir) if args.export_dir else self.work / "exports"
        self.done = {}  # step -> set of finished suites
        self.kinds = {}  # step -> checkpoint kind (picks the tier)
        self.last_tokens = None  # newest periodic checkpoint evaluated (thinning by tokens)
        records = [json.loads(line) for line in self.results.read_text().splitlines()] if self.results.exists() else []
        for record in records:
            self.done.setdefault(record["step"], set()).add(record["suite"])
            self.kinds[record["step"]] = record.get("kind") or "periodic"
            self.note_periodic(record)
        self.free = list(args.gpus)
        self.running = {}  # slot -> (process, entry, suite, out path)
        self.export = None  # (process, entry)
        self.queue = []  # (entry, suite)
        self.monitor = None
        if args.wandb_group:
            self.monitor = open_wandb(args)
            if args.replay:
                for record in sorted(records, key=lambda r: (r.get("tokens") or 0, r["step"])):
                    self.log(record)

    def note_periodic(self, record):
        if record.get("kind", "periodic") not in ALWAYS:
            self.last_tokens = max(self.last_tokens or 0, record.get("tokens") or 0)

    def suites(self, step):
        """The tier of a checkpoint: full for milestones, pre_decay, final and EMA, else fast."""
        return self.args.full if self.kinds.get(step, "periodic") in ALWAYS else self.args.fast

    def log(self, record):
        self.monitor.log_step(record["step"], {**record["metrics"], "data/tokens": float(record.get("tokens") or 0),
                                               "train/step": float(record["step"])})

    @staticmethod
    def env(gpu):
        path = os.pathsep.join(p for p in (str(REPO), os.environ.get("PYTHONPATH")) if p)
        return {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONPATH": path}

    def export_dir(self, entry):
        return self.exports / f"step_{entry['step']:07d}"

    def finished(self, step):
        return self.done.get(step, set()) >= set(self.suites(step))

    def start_export(self, entry):
        out = self.export_dir(entry)
        if (out / "config.json").exists():
            self.enqueue(entry)
            return
        command = [sys.executable, str(HERE / "export_checkpoint.py"), "--checkpoint", entry["path"],
                   "--config", self.args.config or str(Path(self.args.ckpt_root) / "config.json"),
                   "--out", str(out), "--step", str(entry["step"]),
                   "--tokens", str(entry.get("tokens") or 0), "--kind", entry.get("kind", "periodic")]
        if self.args.tokenizer:
            command += ["--tokenizer", self.args.tokenizer]
        log = open(self.work / "logs" / f"export_{entry['step']:07d}.log", "w")
        env = self.env("")
        self.export = (subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env), entry)
        print(f"[watch] exporting step {entry['step']}", flush=True)

    def enqueue(self, entry):
        pending = {(e["step"], s) for e, s in self.queue} | {(e["step"], s) for _, e, s, _ in self.running.values()}
        self.kinds[entry["step"]] = entry.get("kind", "periodic")
        for suite in self.suites(entry["step"]):
            if suite not in self.done.get(entry["step"], set()) and (entry["step"], suite) not in pending:
                self.queue.append((entry, suite))

    def start_eval(self, gpu, entry, suite):
        out = self.export_dir(entry) / f"eval_{suite}.json"
        command = [sys.executable, str(HERE / "evaluate.py"), "--model", str(self.export_dir(entry)),
                   "--suite", suite, "--out", str(out), "--batch-size", str(self.args.batch_size),
                   "--sequence-length", str(self.args.sequence_length)]
        command += ["--batch-tokens", str(self.args.batch_tokens), "--max-gen-toks", str(self.args.max_gen_toks)]
        command += ["--cache", self.args.cache] if self.args.cache else []
        command += ["--val-dir", self.args.val_dir] if self.args.val_dir else []
        command += [x for spec in self.args.bpb for x in ("--bpb", spec)]
        if self.args.limit:
            command += ["--limit", str(self.args.limit)]
        if self.args.device == "cpu":
            command += ["--device", "cpu"]
        log = open(self.work / "logs" / f"eval_{entry['step']:07d}_{suite}.log", "w")
        env = self.env(str(gpu))
        self.running[gpu] = (subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env),
                             entry, suite, out)
        print(f"[watch] step {entry['step']} {suite} on gpu {gpu}", flush=True)

    def record(self, entry, suite, out):
        metrics = json.loads(out.read_text())["metrics"]
        record = {"step": entry["step"], "tokens": entry.get("tokens"), "kind": entry.get("kind"),
                  "suite": suite, "time": time.time(), "metrics": metrics}
        with open(self.results, "a") as f:
            f.write(json.dumps(record) + "\n")
        self.done.setdefault(entry["step"], set()).add(suite)
        self.note_periodic(record)
        if self.monitor:
            self.log(record)
        print(f"[watch] step {entry['step']} {suite}: {metrics}", flush=True)
        if self.finished(entry["step"]):
            self.after_all_suites(entry)

    def after_all_suites(self, entry):
        args = self.args
        if args.push_repo and entry.get("kind") in ALWAYS:
            from ohara.pretrain.export import PushConfig, push_checkpoint

            push = PushConfig(repo_id=args.push_repo, artifacts=args.push_artifacts, keep_last=args.push_keep)
            state = entry["path"] if args.push_artifacts == "full" else None
            threading.Thread(target=push_checkpoint, args=(self.export_dir(entry), push),
                             kwargs={"step": entry["step"], "state_dir": state}, daemon=False).start()
        if entry.get("kind", "periodic") not in ALWAYS and args.keep_exports:
            periodic = sorted(p for p in self.exports.glob("step_*")
                              if json.loads((p / "config.json").read_text()).get("ohara_info", {})
                              .get("kind", "periodic") not in ALWAYS)
            for old in periodic[:-args.keep_exports]:
                shutil.rmtree(old, ignore_errors=True)

    def poll(self):
        if self.export and self.export[0].poll() is not None:
            process, entry = self.export
            self.export = None
            if process.returncode == 0:
                self.enqueue(entry)
            else:
                print(f"[watch] export of step {entry['step']} failed; see logs", flush=True)
                self.done.setdefault(entry["step"], set()).update(self.suites(entry["step"]))
        for gpu, (process, entry, suite, out) in list(self.running.items()):
            if process.poll() is None:
                continue
            del self.running[gpu]
            self.free.append(gpu)
            if process.returncode == 0 and out.exists():
                self.record(entry, suite, out)
            else:
                print(f"[watch] step {entry['step']} {suite} failed ({process.returncode})", flush=True)
                self.done.setdefault(entry["step"], set()).add(suite)  # Retry needs a restart.
        if self.export is None:
            busy = {e["step"] for e, _ in self.queue} | {e["step"] for _, e, _, _ in self.running.values()}
            args = self.args
            entries = discover(args.ckpt_root, temporary=bool(args.fast_every_tokens))
            if args.steps:
                entries = [e for e in entries if e["step"] in args.steps]
            done = {s for s in self.done if self.finished(s)}
            todo = [e for e in select(entries, done, args.eval_every, args.backlog, args.fast_every_tokens,
                                      self.last_tokens) if e["step"] not in busy]
            if todo and len(self.queue) < 2 * len(self.args.gpus):
                self.start_export(todo[0])
        while self.free and self.queue:
            self.start_eval(self.free.pop(0), *self.queue.pop(0))

    def idle(self):
        return not self.running and not self.queue and self.export is None

    def run(self):
        while not self.args.replay:
            self.poll()
            if self.args.once and self.idle():
                break
            time.sleep(self.args.poll_seconds)
        if self.monitor:
            self.monitor.finish()


def make_public(entity, project):
    """Set a W&B project's visibility to public (``USER_READ``) via GraphQL, creating it if needed."""
    import requests
    import wandb

    query = """mutation UpsertModel($name: String!, $entityName: String!, $access: String) {
        upsertModel(input: {name: $name, entityName: $entityName, access: $access}) { model { name access } } }"""
    api = wandb.Api()
    base = (os.environ.get("WANDB_BASE_URL") or api.settings["base_url"]).rstrip("/")
    response = requests.post(f"{base}/graphql", auth=("api", os.environ.get("WANDB_API_KEY") or api.api_key),
                             json={"query": query, "variables": {"name": project, "entityName": entity,
                                                                 "access": "USER_READ"}}, timeout=60)
    response.raise_for_status()
    body = response.json()
    if body.get("errors"):
        raise RuntimeError(body["errors"])
    return body["data"]["upsertModel"]["model"]["access"]


def open_wandb(args):
    from ohara.pretrain.monitor import Monitor, MonitorConfig

    if args.wandb_entity:
        os.environ["WANDB_ENTITY"] = args.wandb_entity
    if args.wandb_public and args.wandb_mode != "offline":
        try:
            print(f"[watch] W&B project {args.wandb_entity}/{args.wandb_project} access:",
                  make_public(args.wandb_entity, args.wandb_project), flush=True)
        except Exception as error:  # Visibility is cosmetic; never block evals on it.
            print(f"[watch] could not make the W&B project public: {error}", flush=True)
    run_id = args.wandb_run_id or f"{args.wandb_group}-eval"
    return Monitor(MonitorConfig(project=args.wandb_project, group=args.wandb_group, job_type="eval",
                                 run_name=run_id, run_id=run_id, mode=args.wandb_mode, dir=str(args.work_dir),
                                 step_metric="data/tokens", tags=("eval",)))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt-root", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--export-dir", help="where exports go (default <work-dir>/exports), e.g. node-local NVMe")
    parser.add_argument("--config", help="model config JSON (default <ckpt-root>/config.json)")
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--gpus", type=lambda s: [x for x in s.split(",") if x], default=["0", "1", "2", "3"])
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    suites = lambda s: [x for x in s.split(",") if x]  # noqa: E731
    parser.add_argument("--fast", type=suites, default=TIERS["fast"], help="suites of periodic checkpoints")
    parser.add_argument("--full", type=suites, default=TIERS["full"], help="suites of milestone/pre_decay/final")
    parser.add_argument("--steps", type=lambda s: {int(x) for x in s.split(",") if x},
                        help="only these steps (split a catch-up over nodes)")
    parser.add_argument("--fast-every-tokens", type=float, default=0,
                        help="also watch temporary/ checkpoints; fast-evaluate one per this many tokens")
    parser.add_argument("--bpb", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--cache", help="eval cache (fetch.py), default $OHARA_EVAL_CACHE")
    parser.add_argument("--val-dir", help="W4 token root (default $OHARA_AR/data/tokens)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--batch-tokens", type=int, default=65536)
    parser.add_argument("--max-gen-toks", type=int, default=256)
    parser.add_argument("--sequence-length", type=int, default=4096)
    parser.add_argument("--limit", type=float)
    parser.add_argument("--eval-every", type=int, default=1, help="evaluate every n-th periodic checkpoint")
    parser.add_argument("--backlog", type=int, default=2, help="newest periodic checkpoints considered")
    parser.add_argument("--keep-exports", type=int, default=2, help="periodic exports kept on disk (0: all)")
    parser.add_argument("--poll-seconds", type=float, default=60)
    parser.add_argument("--once", action="store_true", help="exit when nothing is left to do")
    parser.add_argument("--wandb-group", help="training run group; omit to skip W&B")
    parser.add_argument("--wandb-project", default="ohara-pretrain")
    parser.add_argument("--wandb-mode", default="auto")
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--wandb-run-id", help="default <group>-eval")
    parser.add_argument("--wandb-public", action="store_true", help="set the project visibility to public")
    parser.add_argument("--replay", action="store_true", help="log results.jsonl to W&B and exit")
    parser.add_argument("--push-repo", help="push milestone exports here (private); off by default")
    parser.add_argument("--push-artifacts", choices=["weights", "full"], default="weights")
    parser.add_argument("--push-keep", type=int, default=2)
    return parser.parse_args(argv)


if __name__ == "__main__":
    Watcher(parse_args()).run()
