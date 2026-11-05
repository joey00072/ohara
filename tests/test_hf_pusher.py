"""scripts/launch/hf_pusher.py and hf_fetch_checkpoint.py against a fake Hub: layout, marker-last,
keep-3 rotation with a pinned pre_decay and LFS purge, crash/restart, quota fallback, fetch; scripts/launch/wandb_setup.py identity and reference curves."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "launch" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hp = _load("hf_pusher")
ws = _load("wandb_setup")


LFS_MIN = 100  # files at least this big are "LFS" in the fake Hub


class FakeApi:
    """A tiny Hub: repo = {branch: {path: bytes}}, tags = {name: {path: bytes}}, an LFS object store
    that only shrinks on purge, a call log; ``fail`` = exceptions raised by the next uploads/commits."""

    def __init__(self):
        self.repos, self.tags, self.calls, self.fail, self.lfs = {}, {}, [], [], {}

    def _store(self, repo, files):
        for data in files.values():
            if len(data) >= LFS_MIN:
                self.lfs.setdefault(repo, {})[hashlib.sha256(data).hexdigest()] = len(data)

    def _maybe_fail(self):
        if self.fail:
            raise self.fail.pop(0)

    def create_repo(self, repo, private=None, exist_ok=False):
        self.calls.append(("create_repo", repo, private))
        self.repos.setdefault(repo, {"main": {}})
        self.tags.setdefault(repo, {})

    def repo_info(self, repo):
        return SimpleNamespace(private=False)

    def upload_folder(self, *, repo_id, folder_path, revision, delete_patterns, commit_message, path_in_repo=None):
        self._maybe_fail()
        assert delete_patterns == "*"
        prefix = f"{path_in_repo}/" if path_in_repo else ""
        files = {prefix + p.relative_to(folder_path).as_posix(): p.read_bytes()
                 for p in Path(folder_path).rglob("*") if p.is_file()}
        tree = self.repos[repo_id][revision]
        tree = {k: v for k, v in tree.items() if not k.startswith(prefix)} | files
        self.repos[repo_id][revision] = tree
        self._store(repo_id, files)
        self.calls.append(("upload", repo_id, commit_message))
        return SimpleNamespace(oid=f"{repo_id}@{len(self.calls)}")

    def create_commit(self, repo, operations, commit_message):
        self._maybe_fail()
        tree = dict(self.repos[repo]["main"])
        for op in operations:
            if type(op).__name__ == "CommitOperationDelete":
                tree = {k: v for k, v in tree.items() if not (k == op.path_in_repo or
                                                             (op.path_in_repo.endswith("/") and k.startswith(op.path_in_repo)))}
            else:
                tree[op.path_in_repo] = op.path_or_fileobj
                self._store(repo, {op.path_in_repo: op.path_or_fileobj})
        self.repos[repo]["main"] = tree
        self.calls.append(("commit", repo, commit_message))
        return SimpleNamespace(oid=f"{repo}@{len(self.calls)}")

    def list_repo_files(self, repo):
        return sorted(self.repos[repo]["main"])

    def list_repo_tree(self, repo, path_in_repo=None, recursive=True, revision="main"):
        trees = self.repos[repo] | self.tags[repo]
        tree = trees.get(revision.split("#")[-1], trees["main"])
        out = []
        for path, data in sorted(tree.items()):
            if path_in_repo is None or path.startswith(path_in_repo + "/"):
                lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if len(data) >= LFS_MIN else None
                out.append(SimpleNamespace(path=path, size=len(data), lfs=lfs))
        return out

    def hf_hub_download(self, repo, filename, local_dir):
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.repos[repo]["main"][filename])
        return str(path)

    def create_branch(self, repo, branch, revision, exist_ok):
        self.repos[repo][branch] = dict(self.repos[repo]["main"])
        self.calls.append(("branch", repo, branch))

    def create_tag(self, repo, tag, revision, exist_ok):
        branch = revision.split("#")[1]
        self.tags[repo][tag] = dict(self.repos[repo][branch])

    def super_squash_history(self, repo, branch="main", commit_message=None):
        self.calls.append(("squash", repo, branch))

    def list_repo_refs(self, repo):
        return SimpleNamespace(branches=[SimpleNamespace(name=b, target_commit=f"head#{b}") for b in self.repos[repo]],
                               tags=[SimpleNamespace(name=t, target_commit=t) for t in self.tags[repo]])

    def delete_branch(self, repo, branch):
        self.repos[repo].pop(branch)
        self.calls.append(("delete_branch", repo, branch))

    def list_lfs_files(self, repo):
        return [SimpleNamespace(file_oid=oid, size=size) for oid, size in self.lfs.get(repo, {}).items()]

    def permanently_delete_lfs_files(self, repo, files):
        for f in files:
            self.lfs[repo].pop(f.file_oid)
        self.calls.append(("purge", repo, len(files)))

    def referenced(self, repo):
        return {hashlib.sha256(d).hexdigest() for t in [*self.repos[repo].values(), *self.tags[repo].values()]
                for d in t.values() if len(d) >= LFS_MIN}


def save(ckpt_dir, step, kind="full", milestone=None, temporary=False, ranks=2):
    path = Path(ckpt_dir) / ("temporary" if temporary else "") / f"step_{step:08d}"
    path.mkdir(parents=True)
    for r in range(ranks):
        (path / f"__{r}_0.distcp").write_bytes(os.urandom(256))
        (path / f"rng-{r}.pt").write_bytes(b"rng")
    (path / ".metadata").write_bytes(b"meta")
    (path / "trainer.json").write_text(json.dumps({"step": step, "kind": kind, "milestone": milestone,
                                                   "tokens": step * 100, "data": {"sequences": step},
                                                   "config": {"data": {"source": str(Path(ckpt_dir).parent /
                                                                                     "manifest.json")}}}))
    return path


def fake_export(checkpoint, out):
    out.mkdir(parents=True)
    (out / "model.safetensors").write_bytes(b"w" + str(checkpoint["step"]).encode() * 50)
    (out / "config.json").write_text("{}")


def make(tmp_path, api, **overrides):
    run = tmp_path / "run"
    (run / "ckpt").mkdir(parents=True, exist_ok=True)
    (run / "launch_command.sh").write_text("python3 supervise.py --workdir " + str(run / "code") +
                                           " -- examples/pretrain_hybrid.py --set data.source=/x/m.json\n")
    (run / "code" / "ohara").mkdir(parents=True, exist_ok=True)
    (run / "code" / "ohara" / "a.py").write_text("x = 1\n")
    (run / "code" / "__pycache__").mkdir(exist_ok=True)
    (run / "code" / "__pycache__" / "a.pyc").write_bytes(b"junk")
    (run / "ckpt" / "config.json").write_text("{}")
    (run / "manifest.json").write_text(json.dumps({"root": "/data/shards", "sources": {"web": ["web/part-000"]}}))
    (run / "metrics.jsonl").write_text("".join(json.dumps({"step": s, "loss": 10.0 - s / 100}) + "\n"
                                               for s in range(1, 200)))
    args = SimpleNamespace(run_dir=str(run), ckpt_dir=None, model_repo="joey00072/m", state_repo="joey00072/s",
                           namespace="joey00072", state_every_hours=1.0, keep=3, keep_model=3, pin="pre_decay",
                           purge_lfs=1, private=False, code_dir=None, max_code_mb=512, tokenizer="",
                           staging=None, export_dir=None, poll=0.0, attempts=2, retry_delay=0.0, once=True,
                           wandb=False)
    for key, value in overrides.items():
        setattr(args, key, value)
    return hp.Pusher(args, api=api, export_fn=fake_export), run / "ckpt"


def state_steps(api, complete=True):
    files = api.repos["joey00072/s"]["main"]
    steps = {int(p.split("/")[1][5:]) for p in files if p.startswith("checkpoints/")}
    return sorted(s for s in steps if not complete or f"checkpoints/step_{s:08d}/COMPLETE.json" in files)


def test_namespace_guard(tmp_path):
    with pytest.raises(SystemExit, match="refusing"):
        make(tmp_path, FakeApi(), model_repo="semianalysisai/m")


def test_state_layout_marker_last_and_contents(tmp_path):
    api = FakeApi()
    pusher, ckpt = make(tmp_path, api, model_repo="")
    save(ckpt, 5, temporary=True)
    pusher.poll(now=10_000.0)
    files = api.repos["joey00072/s"]["main"]
    base = "checkpoints/step_00000005/"
    for name in ("state/trainer.json", "state/__1_0.distcp", "state/rng-0.pt", "run/launch_command.sh",
                 "run/ckpt_config.json", "run/train_config.json", "run/data_manifest.json", "run/code.tar.gz"):
        assert base + name in files, name
    commits = [c[2] for c in api.calls if c[0] in ("upload", "commit")]
    assert commits[0].endswith(": data") and commits[1].endswith(": COMPLETE")  # marker in its own, later commit
    marker = json.loads(files[base + "COMPLETE.json"])
    assert marker["origin"] == "temporary" and marker["step"] == 5 and not marker["pinned"]
    listed = {f["path"]: f for f in marker["files"]}
    assert set(listed) == {p[len(base):] for p in files if p.startswith(base) and not p.endswith("COMPLETE.json")}
    for path, entry in listed.items():
        assert entry["size"] == len(files[base + path])
        assert entry["sha256"] == hashlib.sha256(files[base + path]).hexdigest()
    index = json.loads(files["INDEX.json"])
    assert [c["step"] for c in index["checkpoints"]] == [5] and index["keep"] == 3
    assert "web/part-000" in files["README.md"].decode()  # data needed on a new cluster
    import tarfile

    names = tarfile.open(fileobj=io.BytesIO(files[base + "run/code.tar.gz"])).getnames()
    assert "code/ohara/a.py" in names and not any("__pycache__" in n for n in names)


def test_rotation_keeps_three_plus_pinned_pre_decay_and_frees_lfs(tmp_path):
    api = FakeApi()
    pusher, ckpt = make(tmp_path, api, model_repo="")
    t = 0.0
    for step in (10, 20, 30):
        save(ckpt, step, temporary=True)
        t += 3601
        pusher.poll(now=t)
    save(ckpt, 35, "full", "pre_decay")  # pushed at once (no cadence), pinned
    save(ckpt, 40, temporary=True)
    pusher.poll(now=t + 10)  # pre_decay only: 40 waits for the cadence
    assert state_steps(api) == [10, 20, 30, 35]
    for step in (40, 50, 60):
        if step != 40:
            save(ckpt, step, temporary=True)
        t += 4000
        pusher.poll(now=t)
    assert state_steps(api, complete=False) == [35, 40, 50, 60]  # 3 newest + pinned pre_decay
    assert set(api.lfs["joey00072/s"]) == api.referenced("joey00072/s")  # deleted objects purged
    assert ("squash", "joey00072/s", "main") in api.calls
    index = json.loads(api.repos["joey00072/s"]["main"]["INDEX.json"])
    assert [(c["step"], c["pinned"]) for c in index["checkpoints"]] == [(35, True), (40, False), (50, False),
                                                                        (60, False)]
    records = [json.loads(line) for line in (tmp_path / "run/hf_push/pushes.jsonl").read_text().splitlines()]
    assert {r["step"] for r in records if r["action"] == "delete"} == {10, 20, 30}
    assert pusher.state["pins"] == ["pre_decay"]


def test_cadence_and_done(tmp_path):
    api = FakeApi()
    pusher, ckpt = make(tmp_path, api, model_repo="")
    save(ckpt, 5, temporary=True)
    pusher.poll(now=10_000.0)
    save(ckpt, 9, temporary=True)
    assert not pusher.poll(now=10_000.0 + 1800)  # < 1 h since the last push: wait
    assert state_steps(api) == [5]
    save(ckpt, 12, "full", "100pct")
    (tmp_path / "run/DONE").write_text("{}")
    assert pusher.poll(now=10_000.0 + 1900)  # final pushed regardless of the cadence, then done
    assert state_steps(api) == [5, 12]
    pusher.loop()
    assert (tmp_path / "run/hf_push/IDLE").exists()  # tells the supervisor to stop resubmitting


def test_crash_mid_upload_restarts_cleanly(tmp_path):
    api = FakeApi()
    pusher, ckpt = make(tmp_path, api, model_repo="")
    path = save(ckpt, 7, temporary=True)
    original = api.create_commit

    def die(*a, **k):  # killed after the data commit, before the marker
        raise KeyboardInterrupt

    api.create_commit = die
    with pytest.raises(KeyboardInterrupt):
        pusher.poll(now=1e9)
    assert state_steps(api) == [] and state_steps(api, complete=False) == [7]  # never looks complete
    shutil.rmtree(path)  # the trainer pruned it meanwhile: the staged links still hold it
    api.create_commit = original
    restarted, _ = make(tmp_path, api, model_repo="")
    assert restarted.state["inflight"]["step"] == 7
    restarted.poll(now=1e9 + 10)
    assert state_steps(api) == [7] and restarted.state["inflight"] is None
    assert not any((tmp_path / "run/hf_push/staging").iterdir())


def test_debris_of_a_lost_upload_is_deleted(tmp_path):
    api = FakeApi()
    pusher, ckpt = make(tmp_path, api, model_repo="")
    save(ckpt, 7, temporary=True)
    api.create_commit = lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        pusher.poll(now=1e9)
    del api.create_commit
    shutil.rmtree(tmp_path / "run/hf_push/staging")  # staging lost too (e.g. a different node)
    shutil.rmtree(ckpt / "temporary")
    save(ckpt, 9, temporary=True)
    restarted, _ = make(tmp_path, api, model_repo="")
    restarted.poll(now=1e9 + 10)
    assert state_steps(api, complete=False) == [9]


def test_marker_needs_matching_upload(tmp_path):
    api = FakeApi()
    pusher, ckpt = make(tmp_path, api, model_repo="")
    save(ckpt, 7, temporary=True)
    original = api.upload_folder

    def lossy(**kwargs):  # the Hub lost a file
        info = original(**kwargs)
        api.repos["joey00072/s"]["main"].pop("checkpoints/step_00000007/state/__1_0.distcp")
        return info

    api.upload_folder = lossy
    with pytest.raises(RuntimeError, match="uploaded files differ"):
        pusher.poll(now=1e9)
    assert state_steps(api) == []  # no marker for a folder that does not match


def test_quota_error_drops_oldest_unpinned_and_retries(tmp_path):
    api = FakeApi()
    pusher, ckpt = make(tmp_path, api, model_repo="")
    save(ckpt, 28, "full", "pre_decay")
    pusher.poll(now=0.0)
    for step, t in ((30, 4000.0), (40, 8000.0)):
        save(ckpt, step, temporary=True)
        pusher.poll(now=t)
    save(ckpt, 50, temporary=True)
    api.fail = [RuntimeError("403 Forbidden: storage quota exceeded for this account")]
    pusher.poll(now=12000.0)
    # 30 dropped to make room (never pinned 28, never the newest complete 40), then 50 uploaded
    assert state_steps(api) == [28, 40, 50]
    records = [json.loads(line) for line in (tmp_path / "run/hf_push/pushes.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records if r["action"] == "delete"] == [30]
    assert [r["reason"] for r in records if r["action"] == "delete"] == ["quota"]


def test_quota_never_drops_the_only_checkpoint(tmp_path):
    api = FakeApi()
    pusher, ckpt = make(tmp_path, api, model_repo="")
    save(ckpt, 5, temporary=True)
    pusher.poll(now=1e9)
    save(ckpt, 9, temporary=True)
    api.fail = [RuntimeError("storage quota exceeded")] * 3
    with pytest.raises(hp.QuotaError):
        pusher.poll(now=2e9)
    assert state_steps(api) == [5]


def test_legacy_layout_rotates_out(tmp_path):
    api = FakeApi()
    api.create_repo("joey00072/s")
    api.repos["joey00072/s"]["main"] = {"step_00000242/trainer.json": b"{}", "step_00000242/__0_0.distcp": b"x" * 300,
                                        "run/launch_command.sh": b"x", "README.md": b"old"}
    pusher, ckpt = make(tmp_path, api, model_repo="", keep=1)
    save(ckpt, 300, temporary=True)
    pusher.poll(now=1e9)
    files = api.repos["joey00072/s"]["main"]
    assert not any(p.startswith(("step_", "run/")) for p in files) and state_steps(api) == [300]


def test_model_repo_keeps_three_branches_and_tags(tmp_path):
    api = FakeApi()
    pusher, ckpt = make(tmp_path, api, state_repo="")
    for step in (10, 20):
        save(ckpt, step, "weights", f"{step}pct")
    save(ckpt, 28, "full", "pre_decay")
    for step in (30, 40, 50):
        save(ckpt, step, "weights", f"{step}pct")
    pusher.poll(now=0.0)
    model = api.repos["joey00072/m"]
    assert sorted(b for b in model if b != "main") == ["step-000030", "step-000040", "step-000050"]
    assert model["main"]["model.safetensors"].startswith(b"w50")
    assert api.tags["joey00072/m"]["pre_decay"]["model.safetensors"].startswith(b"w28")
    assert pusher.state["model_skipped"] == [10, 20]  # superseded before they were pushed
    assert ("squash", "joey00072/m", "step-000050") in api.calls  # one root commit per branch
    assert set(api.lfs["joey00072/m"]) == api.referenced("joey00072/m")
    save(ckpt, 60, "full", "100pct")
    (tmp_path / "run/DONE").write_text("{}")
    assert pusher.poll(now=1.0)
    assert sorted(b for b in model if b != "main") == ["step-000040", "step-000050", "step-000060"]
    assert set(api.tags["joey00072/m"]) == {"pre_decay", "final"}


def test_staging_survives_pruning(tmp_path):
    api = FakeApi()
    pusher, ckpt = make(tmp_path, api, model_repo="")
    path = save(ckpt, 7, temporary=True)
    original = api.upload_folder

    def prune_then_upload(**kwargs):  # the trainer prunes the checkpoint mid-upload
        shutil.rmtree(path)
        return original(**kwargs)

    api.upload_folder = prune_then_upload
    pusher.poll(now=1e9)
    assert "checkpoints/step_00000007/state/__1_0.distcp" in api.repos["joey00072/s"]["main"]


def test_link_tree_rejects_incomplete(tmp_path):
    src = tmp_path / "step_00000001"
    src.mkdir()
    (src / "__0_0.distcp").write_bytes(b"x")
    with pytest.raises(FileNotFoundError):
        hp.link_tree(src, tmp_path / "dst")


def test_retry_backs_off_and_fatal_is_immediate():
    calls, waits = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError(SimpleNamespace(status_code=503))
        return "ok"

    assert hp.retry(flaky, attempts=5, delay=1.0, sleep=waits.append) == "ok" and waits == [1.0, 2.0]
    error = RuntimeError("unauthorized")
    error.response = SimpleNamespace(status_code=401, headers={})
    with pytest.raises(RuntimeError):
        hp.retry(lambda: (_ for _ in ()).throw(error), attempts=5, delay=1.0, sleep=waits.append)
    assert waits == [1.0, 2.0]


def test_fetch_round_trip_against_fake_hub(tmp_path, monkeypatch):
    api = FakeApi()
    pusher, ckpt = make(tmp_path, api, model_repo="")
    save(ckpt, 28, "full", "pre_decay")
    save(ckpt, 40, temporary=True)
    pusher.poll(now=1e9)
    pusher.poll(now=1e9 + 3600)
    fetch = _load("hf_fetch_checkpoint")
    import huggingface_hub

    def snapshot_download(repo, revision, allow_patterns, local_dir, max_workers):
        import fnmatch

        for path, data in api.repos[repo]["main"].items():
            if any(fnmatch.fnmatch(path, p) for p in allow_patterns):
                (Path(local_dir) / path).parent.mkdir(parents=True, exist_ok=True)
                (Path(local_dir) / path).write_bytes(data)

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    new = tmp_path / "new"
    assert fetch.main(["--repo", "joey00072/s", "--run-dir", str(new), "--data-root", "/new/shards"]) == 0
    installed = new / "ckpt" / "temporary" / "step_00000040"
    assert json.loads((installed / "trainer.json").read_text())["step"] == 40
    assert (installed / "__1_0.distcp").read_bytes() == (ckpt / "temporary/step_00000040/__1_0.distcp").read_bytes()
    assert json.loads((new / "data_manifest.json").read_text())["root"] == "/new/shards"
    assert (new / "code" / "ohara" / "a.py").exists() and (new / "ckpt" / "config.json").exists()
    command = (new / "resume_command.sh").read_text()
    assert f"checkpoint.dir={new / 'ckpt'}" in command and f"data.source={new / 'data_manifest.json'}" in command
    assert fetch.main(["--repo", "joey00072/s", "--run-dir", str(tmp_path / "pd"), "--step", "pre_decay"]) == 0
    assert (tmp_path / "pd" / "ckpt" / "step_00000028" / "trainer.json").exists()
    # A corrupted download is refused and nothing is installed.
    api.repos["joey00072/s"]["main"]["checkpoints/step_00000040/state/__0_0.distcp"] = b"y" * 256
    with pytest.raises(SystemExit, match="verification failed"):
        fetch.main(["--repo", "joey00072/s", "--run-dir", str(tmp_path / "bad")])
    assert not (tmp_path / "bad" / "ckpt" / "temporary" / "step_00000040").exists()


def test_rate_limit_is_not_a_quota_error():
    response = SimpleNamespace(status_code=429)
    assert not hp.is_quota_error(SimpleNamespace(response=response, __str__=lambda self: "quota"))
    assert hp.is_quota_error(RuntimeError("Insufficient storage"))


def test_wandb_identity_is_fixed_and_reference(tmp_path):
    first = ws.run_identity(tmp_path, "joey00072", "ohara-pretrain", "stage1-d28")
    again = ws.run_identity(tmp_path, "x", "y", "z")
    assert first == again and first["run_id"].startswith("stage1-d28-")
    assert ws.reference_bpb("w16_chinchilla", 3e11) == pytest.approx(0.783, abs=0.002)
    assert ws.reference_bpb("w7_loss_fit", 3e11) == pytest.approx(0.724, abs=0.002)
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"phases": [{"start_tokens": 0, "weights": {"a": 1.0}}]}))
    extra = ws.extra_config(tmp_path, first, manifest)["ohara_run"]
    assert extra["data_manifest"]["phases"][0]["weights"] == {"a": 1.0} and len(extra["data_manifest"]["sha1"]) == 40


@pytest.mark.parametrize("layout", ["split", "w13"])
def test_stream_export_matches_model(tmp_path, layout):
    import torch
    import torch.distributed.checkpoint as dcp

    from ohara.models.hybrid import Config, HybridCED
    from ohara.pretrain.export import config_dict, load_hf

    cfg = Config(vocab_size=300, hidden_size=64, layout="SSSFGPPP", encoder_layers=4, num_heads=2, head_dim=32,
                 window=8, topk=6, ngram_dim=64, ngram_vocab=101, num_experts=8, top_k=2, expert_dim=32,
                 backend="torch", selection_chunk=16, residual="mhc_identity", quantile_balancing=True,
                 ngram_layers=(2, 6), mtp_steps=0, eos_token_id=0, expert_layout=layout)
    torch.manual_seed(0)
    reference = HybridCED(cfg).eval()
    state = {f"model.{k}": v for k, v in reference.state_dict().items()} | {"optim.x.m": torch.ones(3)}
    dcp.save(state, checkpoint_id=str(tmp_path / "step"), no_dist=True)
    (tmp_path / "config.json").write_text(json.dumps(config_dict(cfg)))
    out = hp.stream_export(tmp_path / "step", tmp_path / "config.json", tmp_path / "hf", shard_gb=1e-4,
                           info={"step": 1})
    assert len(list(out.glob("model-*.safetensors"))) > 3  # really sharded
    loaded = load_hf(out)
    tokens = torch.randint(0, 300, (1, 32))
    with torch.no_grad():
        expected = reference.to(torch.bfloat16)(tokens).logits.float()
        assert torch.equal(loaded(tokens).logits.float(), expected)


def test_5xx_and_timeouts_are_retried_then_pushed(tmp_path):
    api = FakeApi()
    pusher, ckpt = make(tmp_path, api, model_repo="", attempts=4)
    save(ckpt, 7, temporary=True)
    error = RuntimeError("502 Bad Gateway")
    error.response = SimpleNamespace(status_code=502, headers={"Retry-After": "0"})
    api.fail = [error, TimeoutError("read timed out"), ConnectionError("reset")]
    pusher.poll(now=1e9)
    assert state_steps(api) == [7]
    assert not any((tmp_path / "run/hf_push/staging").iterdir())


def test_checkpoint_pruned_before_staging_is_skipped(tmp_path, monkeypatch):
    api = FakeApi()
    pusher, ckpt = make(tmp_path, api, model_repo="")
    path = save(ckpt, 7, temporary=True)
    original = hp.link_tree

    def prune_while_linking(src, dst):  # the trainer renames it to .trash-step_* mid-link
        path.rename(path.with_name(f".trash-{path.name}"))
        return original(src, dst)

    monkeypatch.setattr(hp, "link_tree", prune_while_linking)
    assert not pusher.poll(now=1e9)  # no crash
    staging = tmp_path / "run/hf_push/staging"
    assert "joey00072/s" not in api.repos and not (staging.exists() and any(staging.iterdir()))
