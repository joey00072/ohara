"""scripts/long_context/prepare_long.py: trace rendering, long-document selection, synthetic docs."""

import importlib.util
import json
import random
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "prepare_long", Path(__file__).resolve().parents[1] / "scripts/long_context/prepare_long.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)
EOS = P.EOS_ID


def test_render_openai_style_with_tools_and_reasoning():
    messages = [
        {"role": "system", "content": "You are a Claude agent, built on Anthropic's Claude Agent SDK. Be careful."},
        {"role": "user", "content": "Fix the bug."},
        {"role": "assistant", "content": "", "reasoning_content": "Look at parser.py first.",
         "tool_calls": [{"id": "c1", "function": {"name": "bash", "arguments": '{"command": "cat parser.py"}'}}]},
        {"role": "tool", "content": "def f(): pass", "tool_call_id": "c1"},
        {"role": "assistant", "content": "Done."},
    ]
    text = P.render(messages, ['{"name": "bash"}'])
    assert "Claude" not in text and "You are a coding agent." in text
    assert text.index("System:") < text.index("Tools:") < text.index("User:\nFix the bug.")
    assert "Assistant reasoning:\nLook at parser.py first." in text
    assert 'Assistant tool call:\n{"id": "c1", "name": "bash", "arguments": {"command": "cat parser.py"}}' in text
    assert "Tool result (c1):\ndef f(): pass" in text
    assert text.endswith("Assistant final:\nDone.")
    assert "<|im_start|>" not in text


def test_render_parses_json_and_repr_strings():
    as_json = '[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]'
    as_repr = "[{'role': 'user', 'text': 'hi', 'system_prompt': None}, {'role': 'ai', 'text': 'yo'}]"
    assert P.render(as_json) == P.render(as_repr) == "User:\nhi\n\nAssistant final:\nyo"


def test_row_view_repo_from_instance_id_and_swebench_filter():
    repo, *_ = P._row_view({"instance_id": "django__django-11099", "trajectory": []})
    assert P._clean_repo(repo) in P.SWE_BENCH_REPOS
    repo, *_ = P._row_view({"instance_id": "mahmoud__boltons.3bfcfdd0.lm_rewrite__or6ab7bk", "messages": []})
    assert repo == "mahmoud/boltons"


def test_long_documents_drops_short_and_adjacent_copies():
    a, b, c = [1] * 10 + [EOS], [2] * 3 + [EOS], [3] * 12 + [EOS]
    tokens = np.array(a + a + a + b + c + a, dtype=np.uint32)
    keep, duplicates = P.long_documents(tokens, 8)
    assert duplicates == 2
    assert [tokens[s:e].tolist() for s, e in keep] == [a, c, a]
    starts, ends = P.documents(tokens, chunk=7)  # chunked scan gives the same boundaries
    assert (ends - starts).tolist() == [11, 11, 11, 4, 13, 11]


class _Tok:
    """Byte-level stand-in for the Qwen tokenizer."""

    class _E:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text, add_special_tokens=False):
        return self._E(list(text.encode()))

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode(errors="replace")


class _Filler:
    def __init__(self, rng, code=False):
        self.rng, self.code = rng, code

    def document(self):
        if self.code:
            text = "\n".join(f"def func_{self.rng.randrange(10**6)}(x):\n    return x" for _ in range(5))
        else:
            text = " ".join(f"This is test sentence number {self.rng.randrange(10**6)} in the text." for _ in range(20))
        return np.array(list(text.encode()), dtype=np.uint32)


def test_synth_document_is_exact_length_with_questions_at_the_end():
    rng = random.Random(0)
    fillers = {"text": _Filler(rng), "code": _Filler(rng, code=True)}
    for share in (0.0, 1.0):
        doc = P.synth_document(rng, _Tok(), fillers, 8192, 4, share)
        assert doc.size == 8192 and doc[-1] == EOS and (doc[:-1] != EOS).all()
        text = _Tok().decode(doc[:-1].tolist())
        tail = text[text.index("### Questions"):]
        body = text[:text.index("### Questions")]
        assert tail.count("\n\n") >= 1  # several questions
        for quoted in re.findall(r'"([^"]+)"', tail):
            assert quoted in body  # every quoted sentence is in the (untruncated part of the) haystack


import re  # noqa: E402


def test_render_keeps_json_looking_content_verbatim():
    deep = "[" * 5000 + "]" * 5000
    out = '{"a": [1, 2]}'
    text = P.render([{"role": "tool", "content": out}, {"role": "user", "content": deep}])
    assert text == f"Tool result:\n{out}\n\nUser:\n{deep}"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / f"scripts/long_context/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_manifest_weights_parts_and_skips(tmp_path):
    from ohara.pretrain.data import MixtureBatches

    M = _load("make_manifest")
    mid1 = {"sources": {"dclm": ["dclm/part-000"], "stack_edu": ["stack_edu/part-000"]},
            "phases": [{"start_tokens": 0, "weights": {"dclm": 0.6, "stack_edu": 0.4}}]}
    for name in [*mid1["sources"], *M.LONG["ctx32k"], *M.LONG["ctx256k"]]:
        part = tmp_path / name / "part-000"
        part.mkdir(parents=True, exist_ok=True)
        np.arange(5 * 32768 + 1, dtype=np.uint32).tofile(part / "000000.bin")
        (part / "000000.json").write_text(json.dumps({"tokens": 10**11}))
    prev = {"data": {"seq_len": 4096, "skip": {"dclm": 100}, "consumed": {"dclm": 20, "stack_edu": 7}}}
    m = M.build("ctx32k", prev, mid1, tmp_path)
    weights = m["phases"][0]["weights"]
    assert abs(sum(weights.values()) - 1) < 1e-5
    assert abs(weights["dclm"] - 0.43 * 0.6) < 1e-6 and weights["agent_swe"] == 0.14
    assert m["skip"] == {"dclm": 15, "stack_edu": 1}  # ceil(120 * 4096 / 32768), ceil(7 / 8)
    assert m["sources"]["synth_32k"] == ["synth_32k/part-000"]
    MixtureBatches(m, 32768, 1, 0, 1)  # the loader accepts it
    later = M.build("ctx256k", {"data": {"seq_len": 32768, "skip": m["skip"], "consumed": {"dclm": 9, "agent_swe": 17}}},
                    mid1, tmp_path)
    assert later["skip"] == {"dclm": 3, "stack_edu": 1, "agent_swe": 3}  # ceil(24/8), ceil(1/8), ceil(17/8)
    assert abs(sum(later["phases"][0]["weights"].values()) - 1) < 1e-5


def test_manifest_caps_small_sources_at_epochs():
    M = _load("make_manifest")
    long = {"big": 0.3, "small": 0.1, "tiny": 0.1}
    out = M.capped(long, 10e9, {"big": 10**11, "small": 4 * 10**8, "tiny": 10**3})
    assert abs(out["small"] - 1.5 * 4e8 / 10e9) < 1e-12 and out["tiny"] < 1e-6
    assert abs(sum(out.values()) - 0.5) < 1e-12 and out["big"] > 0.3


def test_manifest_replay_reads_deduplicated_copies(tmp_path):
    M = _load("make_manifest")
    mid1 = {"sources": {"stack_edu": ["stack_edu/part-000"], "arxiv": ["arxiv/part-000"], "dclm": ["dclm/part-000"]},
            "phases": [{"start_tokens": 0, "weights": {"stack_edu": 0.5, "arxiv": 0.25, "dclm": 0.25}}]}
    for name in [*mid1["sources"], "stack_edu_dedup", *M.LONG["ctx32k"]]:
        part = tmp_path / name / "part-000"
        part.mkdir(parents=True, exist_ok=True)
        (part / "000000.json").write_text(json.dumps({"tokens": 10**11}))
    m = M.build("ctx32k", None, mid1, tmp_path)
    w = m["phases"][0]["weights"]
    assert "stack_edu" not in w and "arxiv" not in w
    assert abs(w["stack_edu_dedup"] - 0.43 * 0.5) < 1e-6
    assert abs(w["arxiv_long"] - (0.43 * 0.25 + M.LONG["ctx32k"]["arxiv_long"])) < 1e-6
    assert m["sources"]["stack_edu_dedup"] == ["stack_edu_dedup/part-000"]


class _BatchTok(_Tok):
    def encode_batch(self, texts, add_special_tokens=False):
        return [self.encode(t) for t in texts]


def test_raw_file_keeps_long_documents_once(tmp_path, monkeypatch):
    long_a, long_b, short = "a" * 40, "b" * 50, "c" * 10
    src = tmp_path / "in.jsonl"
    src.write_text("\n".join(json.dumps({"text": t}) for t in [long_a, long_a, short, long_b, long_a]) + "\n")
    monkeypatch.setattr(P, "tokenizer", lambda path: _BatchTok())
    out = tmp_path / "out" / "part-000" / "src-000003.bin"
    meta = P.raw_file(dict(path=str(src), out=str(out), tokenizer="", min_tokens=16))
    ids = np.fromfile(out, dtype=P.DTYPE)
    assert meta["documents"] == 3 and meta["dropped_duplicates"] == 1 and meta["short"] == 1
    assert ids.size == 40 + 50 + 40 + 3 and (ids == EOS).sum() == 3
    assert json.loads(out.with_suffix(".json").read_text())["tokens"] == ids.size


def test_derive_drops_copies_and_merges_runs(tmp_path):
    a, b, c = [1] * 10 + [EOS], [2] * 3 + [EOS], [3] * 12 + [EOS]
    src = tmp_path / "s" / "mid1-000" / "000001.bin"
    src.parent.mkdir(parents=True)
    np.array(a + a + b + c + c, dtype=np.uint32).tofile(src)
    out = tmp_path / "o" / "part-000" / "x.bin"
    meta = P.derive_shard(dict(path=str(src), out=str(out), min_tokens=1))
    assert meta["dropped_duplicates"] == 2 and meta["documents"] == 3
    assert np.fromfile(out, dtype=P.DTYPE).tolist() == a + b + c


def test_manifest_cli_merges_mid1_and_stage2_exclusions(tmp_path):
    M = _load("make_manifest")
    root = tmp_path / "tokens"
    for name in ["dclm", *M.LONG["ctx32k"]]:
        part = root / name / ("mid1-000" if name == "dclm" else "part-000")
        part.mkdir(parents=True)
        (part / "000000.json").write_text(json.dumps({"tokens": 10**11}))
    data = tmp_path / "data"
    (data / "decontam").mkdir(parents=True)
    (data / "decontam" / "mid1.json").write_text(json.dumps({"dclm/mid1-000/000000": [[0, 5]]}))
    new = data / "decontam" / "exclude-ctx-new.json"
    new.write_text(json.dumps({"agent_swe/part-000/000000": [[10, 20]]}))
    mid1 = {"root": str(root), "exclude": str(data / "decontam" / "mid1.json"),
            "sources": {"dclm": ["dclm/mid1-000"]}, "phases": [{"start_tokens": 0, "weights": {"dclm": 1.0}}]}
    (data / "mid1.json").write_text(json.dumps(mid1))
    M.main(["--stage", "ctx32k", "--mid1", str(data / "mid1.json"), "--root", str(root), "--exclude", str(new),
            "--out", str(data / "ctx32k.json")])
    m = json.loads((data / "ctx32k.json").read_text())
    assert m["exclude"] == str(data / "decontam" / "exclude-ctx32k.json")
    assert json.loads(Path(m["exclude"]).read_text()) == {"agent_swe/part-000/000000": [[10, 20]],
                                                          "dclm/mid1-000/000000": [[0, 5]]}
    assert m["sources"]["dclm"] == ["dclm/mid1-000"]


def _fake_run(runs, name, step, seq_len, consumed, milestones=("100pct",)):
    run = runs / name
    entries = []
    for m in milestones:
        path = run / "ckpt" / f"step_{step:08d}-{m}"
        path.mkdir(parents=True)
        (path / "trainer.json").write_text(json.dumps({"data": {"seq_len": seq_len, "consumed": consumed}}))
        entries.append({"name": m, "kind": "full", "path": str(path)})
    (run / "ckpt" / "milestones.json").write_text(json.dumps({"milestones": entries}))
    (run / "DONE").touch()
    return run


def test_chain_dry_run_hops_and_evals(tmp_path):
    import subprocess

    repo = Path(__file__).resolve().parents[1]
    M = _load("make_manifest")
    root, data, runs = tmp_path / "data/tokens", tmp_path / "data", tmp_path / "runs"
    for name in ["dclm", *M.LONG["ctx32k"], *M.LONG["ctx256k"]]:
        part = root / name / ("mid1-000" if name == "dclm" else "part-000")
        part.mkdir(parents=True, exist_ok=True)
        (part / "000000.json").write_text(json.dumps({"tokens": 10**11}))
    (data / "decontam").mkdir(parents=True)
    (data / "decontam" / "exclude-ctx-new.json").write_text("{}")
    (data / "mid1.json").write_text(json.dumps({"root": str(root), "sources": {"dclm": ["dclm/mid1-000"]},
                                                "phases": [{"start_tokens": 0, "weights": {"dclm": 1.0}}]}))
    _fake_run(runs, "mid1", 100, 4096, {"dclm": 80})
    ctx32k = _fake_run(runs, "ctx32k", 200, 32768, {"dclm": 3, "agent_swe": 9}, ("75pct", "100pct"))
    _fake_run(runs, "ctx256k", 300, 262144, {})
    for run in ("ctx32k", "ctx256k"):
        (runs / run / "code").symlink_to(repo)
    for arm, acc in (("default", 0.5), ("k1024", 0.6)):  # 1024 wins by 10 points
        out = ctx32k / "eval/topk" / arm
        out.mkdir(parents=True)
        (out / "results.json").write_text(json.dumps({"summary": {"accuracy": {"niah_single": {
            "131072": {"accuracy": acc}, "32768": {"accuracy": 0.0}}}}}))
    stubs = tmp_path / "bin"
    stubs.mkdir()
    (stubs / "squeue").write_text("#!/bin/sh\nexit 0\n")
    (stubs / "squeue").chmod(0o755)
    chain = tmp_path / "chain"
    chain.mkdir()
    for tag in ("topk-default", "topk-1024"):  # the sweep was submitted while ctx32k trained
        (chain / f"eval-{tag}.submitted").write_text("1")
    env = {"PATH": f"{stubs}:/usr/bin:/bin", "OHARA_AR": str(tmp_path), "CHAIN": str(chain), "DRY": "1", "POLL": "1",
           "MANIFEST_ARGS": f"--root {root}"}
    result = subprocess.run(["bash", str(repo / "scripts/long_context/chain.sh")], env=env, capture_output=True,
                            text=True, timeout=120)
    log = result.stdout + result.stderr
    assert result.returncode == 0, log
    assert "DRY: would write TOPK=1024" in log
    assert log.count("DRY: would submit eval") == 3  # mid1, ctx32k, ctx256k finals
    assert "LENGTHS=4096,32768,131072,262144" in log and "STAGE_LENGTH=32768" in log and "STAGE_LENGTH=262144" in log
    for stage in ("ctx32k", "ctx256k"):
        m = json.loads((data / f"{stage}.json.dry").read_text())
        assert m["exclude"].endswith(f"exclude-{stage}.json")
        assert not (runs / stage / "INIT_FROM").exists()
    assert json.loads((data / "ctx32k.json.dry").read_text())["skip"] == {"dclm": 10}  # ceil(80 * 4096 / 32768)
    assert json.loads((data / "ctx256k.json.dry").read_text())["skip"]["agent_swe"] == 2  # ceil(9 / 8)
    assert "chain complete" in log


def test_agent_file_streams_kept_trajectories(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def traj(text):
        return json.dumps([{"role": "user", "content": text}, {"role": "assistant", "content": "ok"}])

    rows = {"instance_id": ["o__r-1", "django__django-2", "o__r-3", "o__r-4"],
            "messages": [traj("x" * 60), traj("y" * 60), traj("z"), traj("w" * 80)],
            "resolved": [1, 1, 1, 0]}
    src = tmp_path / "t.parquet"
    pq.write_table(pa.table(rows), src)
    monkeypatch.setattr(P, "tokenizer", lambda path: _BatchTok())
    out = tmp_path / "out" / "part-000" / "000000-t.bin"
    meta = P.agent_file(dict(path=str(src), out=str(out), tokenizer="", min_tokens=32, resolved_only=True))
    ids = np.fromfile(out, dtype=P.DTYPE)
    assert (meta["kept"], meta["swebench"], meta["short"], meta["unresolved"]) == (1, 1, 1, 1)
    assert meta["tokens"] == ids.size and (ids == EOS).sum() == 1 and ids[-1] == EOS
    assert not list(out.parent.glob(".*.tmp"))


def _sleepy(task):
    import time
    time.sleep(task["sleep"])
    return {"tokens": task["tokens"], "name": task["name"]}


def test_run_budgeted_collects_in_completion_order(capsys):
    tasks = [dict(name="slow", sleep=3, tokens=1), dict(name="a", sleep=0, tokens=1),
             dict(name="b", sleep=0, tokens=1), dict(name="c", sleep=0, tokens=1)]
    assert P.run_budgeted(_sleepy, tasks, 2, float("inf"), ("name",)) == 4
    order = [json.loads(line)["name"] for line in capsys.readouterr().out.splitlines()]
    assert order[-1] == "slow" and sorted(order) == ["a", "b", "c", "slow"]
