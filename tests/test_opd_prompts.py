"""OPD prompt pools (scripts/opd/prep_prompts.py): prefix replay, decontam hook, modes, schema."""

from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "opd"))
sys.path.insert(0, str(ROOT / "scripts" / "sft"))
sys.path.insert(0, str(ROOT / "scripts" / "data"))

import decontam as D  # noqa: E402
import prep_prompts as PP  # noqa: E402
import sft_sources as S  # noqa: E402


def _call(name, args):
    return {"type": "function", "function": {"name": name, "arguments": args}}


def _traj():
    return [
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": "Find the weather in Paris and summarize it."},
        {"role": "assistant", "content": "", "reasoning_content": "need weather", "tool_calls": [_call("weather", {"city": "Paris"})]},
        {"role": "tool", "content": '{"temp": 20}'},
        {"role": "assistant", "content": "", "reasoning_content": "need forecast", "tool_calls": [_call("forecast", {"city": "Paris"})]},
        {"role": "tool", "content": '{"rain": false}'},
        {"role": "assistant", "content": "It is 20C and dry.", "reasoning_content": "done"},
    ]


TOOLS = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {}}}},
         {"type": "function", "function": {"name": "forecast", "parameters": {"type": "object", "properties": {}}}}]


def _rec(messages, source="agentic_v4", tools=None, mode="think"):
    return {"id": "r1", "source": source, "group": "g1", "prompt": messages[1]["content"], "messages": messages,
            "tools": tools or [], "mode": mode, "meta": {"seed_dataset": "x"}}


# ---------------------------------------------------------------- prefix replay
def test_cut_points_and_replay_context():
    msgs = _traj()
    assert PP.cut_points(msgs) == [2, 4, 6]
    ctx, nxt = PP.replay_context(msgs, 4)
    assert nxt == "tool_call" and ctx[-1]["role"] == "tool" and len(ctx) == 4
    assert all("reasoning_content" not in m for m in ctx)
    assert ctx[2]["tool_calls"][0]["function"]["name"] == "weather"  # history keeps the call
    ctx, nxt = PP.replay_context(msgs, 6)
    assert nxt == "answer" and ctx[-1]["role"] == "tool"
    assert msgs[2]["reasoning_content"] == "need weather"  # the source record is untouched


def test_cut_points_skip_assistant_after_assistant_and_no_user():
    msgs = [{"role": "system", "content": "s"}, {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"},
            {"role": "assistant", "content": "b"}]
    assert PP.cut_points(msgs) == [3]


def test_choose_cuts_first_always_at_most_three():
    msgs = [{"role": "user", "content": "go"}]
    for k in range(8):
        msgs += [{"role": "assistant", "content": "", "tool_calls": [_call("weather", {"k": k})]},
                 {"role": "tool", "content": "ok"}]
    msgs.append({"role": "assistant", "content": "done"})
    for seed in range(20):
        cuts = PP.choose_cuts(msgs, TOOLS, random.Random(seed), max_tokens=10_000)
        assert cuts[0] == 1 and len(cuts) == 3 and cuts == sorted(set(cuts))
    # A tight token cap keeps only early cuts.
    cuts = PP.choose_cuts(msgs, None, random.Random(0), max_tokens=12)
    assert cuts and all(PP._est_tokens(msgs, None)[c] <= 12 for c in cuts)
    # Long cuts: inside [min, max] only.
    assert PP.choose_cuts(msgs, None, random.Random(0), max_tokens=10**6, min_tokens=10**5) == []


def test_build_items_replay_and_single():
    pool = PP.POOLS["tools"]
    src = S.BY_NAME["agentic_v4"]
    rec = _rec(_traj(), tools=TOOLS)
    rec["_norm"], rec["_ref"] = {"difficulty": None, "pass_rate": None}, "u#0#0"
    log = collections.Counter()
    items = PP.build_items(pool, src, rec, {}, random.Random(0), long_only=False, log=log)
    assert [it["meta"]["cut"] for it in items] == [2, 4, 6]
    assert [it["meta"]["next"] for it in items] == ["tool_call", "tool_call", "answer"]
    assert items[0]["meta"]["ref_tools"] == ["weather"]
    assert all(it["tools"] == TOOLS and it["messages"][0]["role"] == "system" for it in items)
    assert len({it["id"] for it in items}) == 3

    chat = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello", "reasoning_content": "greet"},
            {"role": "user", "content": "Write a haiku about rain."},
            {"role": "assistant", "content": "Rain...", "reasoning_content": "think"}]
    rec = _rec(chat, source="ifchat_v3")
    rec["_norm"], rec["_ref"] = {}, "u#1#0"
    items = PP.build_items(PP.POOLS["chat_if"], S.BY_NAME["ifchat_v3"], rec, {}, random.Random(0),
                           long_only=False, log=log)
    (it,) = items
    assert [m["role"] for m in it["messages"]] == ["system", "user", "assistant", "user"]
    assert "reasoning_content" not in it["messages"][2] and it["meta"]["turns"] == 2

    # Non-tool pools: records that call tools are skipped (no executor at OPD time); a declared but
    # unused tool list is dropped.
    rec = _rec(_traj(), source="science_v2", tools=TOOLS)
    rec["_norm"], rec["_ref"] = {}, "u#2#0"
    assert PP.build_items(PP.POOLS["stem"], S.BY_NAME["science_v2"], rec, {}, random.Random(0),
                          long_only=False, log=log) == []
    assert log["skip:uses_tools"] == 1
    rec = _rec(chat, source="science_v2", tools=TOOLS)
    rec["_norm"], rec["_ref"] = {}, "u#3#0"
    (it,) = PP.build_items(PP.POOLS["stem"], S.BY_NAME["science_v2"], rec, {}, random.Random(0),
                           long_only=False, log=log)
    assert it["tools"] is None and log["tools_dropped_unused"] == 1


# ---------------------------------------------------------------- modes / schema / answers
def test_modes_thinking_only_and_verifiable():
    msgs = [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "4"}]
    rec = _rec(msgs, source="math_v2")
    rec["_norm"], rec["_ref"] = {"difficulty": 0.75, "pass_rate": float("nan")}, "u#0#0"
    (it,) = PP.build_items(PP.POOLS["math"], S.BY_NAME["math_v2"], rec, {"expected_answer": " 4 "},
                           random.Random(0), long_only=False, log=collections.Counter())
    assert it["modes"] == ["low", "medium", "high"] and "off" not in it["modes"]
    assert it["answer"] == "4" and it["meta"]["verifiable"] == "math_answer"
    assert it["meta"]["difficulty"] == 0.75 and "pass_rate" not in it["meta"]
    for pool in PP.POOLS.values():
        assert pool.cap > 0 and abs(sum(pool.weights.values()) - 1) < 1e-6, pool.name

    rec = _rec([{"role": "user", "content": "Write f."}, {"role": "assistant", "content": "def f(): ..."}],
               source="oci_nothink", mode="off")
    rec["_norm"], rec["_ref"] = {}, "u#0#1"
    row = {"unit_tests": json.dumps(["assert f() is None", " "])}
    (it,) = PP.build_items(PP.POOLS["code"], S.BY_NAME["oci_nothink"], rec, row, random.Random(0),
                           long_only=False, log=collections.Counter())
    assert it["tests"] == {"kind": "python_asserts", "asserts": ["assert f() is None"]}
    assert it["meta"]["verifiable"] == "code_tests" and it["meta"]["license_review"] is True
    assert it["modes"] == ["low", "medium", "high"]


def test_schema_and_length_routing(tmp_path):
    tok = lambda text: list(range(len(text) // 4))  # noqa: E731
    pool = PP.POOLS["chat_if"]
    short = {"role": "user", "content": "short question"}
    huge = {"role": "user", "content": "x " * 40_000}  # ~20k fake tokens: over the 8k cap -> long pool
    items = []
    for i, m in enumerate([short, huge]):
        rec = _rec([m, {"role": "assistant", "content": "a"}], source="ifchat_v3")
        rec["id"] = f"r{i}"
        rec["_norm"], rec["_ref"] = {}, f"u#{i}#0"
        items += PP.build_items(pool, S.BY_NAME["ifchat_v3"], rec, {}, random.Random(0), long_only=False,
                                log=collections.Counter())
    files = {"main": open(tmp_path / "m.jsonl", "w"), "long": open(tmp_path / "l.jsonl", "w")}
    log = collections.Counter()
    PP.write_items(items, tok, pool, files, log)
    for f in files.values():
        f.close()
    (main,) = [json.loads(x) for x in open(tmp_path / "m.jsonl")]
    (long,) = [json.loads(x) for x in open(tmp_path / "l.jsonl")]
    keys = {"id", "pool", "domain", "source", "messages", "tools", "modes", "answer", "tests", "prompt_tokens", "meta"}
    assert set(main) == keys and set(long) == keys
    assert main["pool"] == "chat_if" and main["messages"][-1]["role"] == "user"
    assert main["prompt_tokens"] == len(PP.Q.generation_prompt(main["messages"], None, reasoning="medium")) // 4
    assert long["pool"] == "long" and long["meta"]["origin_pool"] == "chat_if"
    assert PP.LONG_MIN <= long["prompt_tokens"] <= PP.LONG_MAX
    assert main["tools"] is None and main["answer"] is None and main["tests"] is None


# ---------------------------------------------------------------- decontam hook
def test_rule_hits_exact_user_and_lcb():
    problem = "Find the number of ordered pairs (a, b) such that a + b = 10."
    decon = PP.Decon({PP.norm_hash(problem)}, user_check=lambda t: "AIME-like" in t, lcb_ids={"abc391_a"})
    msgs = [{"role": "user", "content": problem.upper() + "  "}]
    assert decon.rule_hits(msgs) == ["exact_prompt"]
    assert decon.rule_hits([{"role": "user", "content": "an AIME-like problem"}]) == ["user_13gram_math"]
    assert decon.rule_hits([{"role": "user", "content": "x"}], row={"url": "https://atcoder.jp/abc391_a"}) == \
        ["lcb_window_id"]
    assert decon.rule_hits([{"role": "user", "content": "clean"}], row={"url": "abc390_a"}) == []


def _tables(vocab=151_700):
    flags = np.full(vocab, D.START | D.LETTER, np.uint8)
    rng = np.random.default_rng(0)
    return {"flags": flags, "hash": rng.integers(1, 2**63, vocab, dtype=np.uint64),
            "length": np.ones(vocab, np.int64)}


def test_13gram_scan_and_decide(tmp_path):
    tables = _tables()
    eval_tokens = list(range(1000, 1040))
    grams = np.unique(D.ngrams(np.asarray(eval_tokens + [D.EOS_ID], np.int64), tables)[0])
    np.savez(tmp_path / "evals.npz", hashes=grams, tasks=np.zeros(grams.size, np.int16), names=np.array(["mock"]))
    evals = D.EvalSet(tmp_path / "evals.npz")
    tok = lambda text: [int(w) for w in text.split()]  # noqa: E731
    buf = PP.ScanBuffer(tmp_path / "pool.scan", tok, lambda p: D.scan_shard(p, tables, evals), chunk_tokens=10**9)
    rng = np.random.default_rng(1)
    for i in range(30):
        clean = rng.integers(2000, 3000, 30).tolist()
        buf.add("srcA", f"clean{i}", " ".join(map(str, clean)))
    buf.add("srcA", "dirty", " ".join(map(str, [5] + eval_tokens[:30] + [6])))
    buf.add("srcB", "partial", " ".join(map(str, eval_tokens[:13] + rng.integers(3000, 4000, 60).tolist())))
    buf.flush()
    assert sorted(p.name for p in (tmp_path / "pool.scan").glob("*.npz")) == ["srcA__0000.npz", "srcB__0000.npz"]
    assert not list((tmp_path / "pool.scan").glob("*.bin"))
    scans, docs, refs = PP.load_scans([tmp_path / "pool.scan"])
    assert docs == {"srcA": 31, "srcB": 1}
    bad = PP.contaminated_refs(scans, docs, refs, evals)
    # "partial": 1 matching 13-gram of 61 (< 50%) is not contamination under the paragraph rule.
    assert bad == {"dirty": ["mock"]}


# ---------------------------------------------------------------- quotas, smoke, row numbering
def test_plan_quotas_fill_shortfall():
    pool = PP.POOLS["math"]
    assert PP.plan_quotas(pool, {"math_v2": 100_000, "math_v4": 1000}) == {"math_v2": 59_000, "math_v4": 1000}
    q = PP.plan_quotas(PP.POOLS["chat_if"], {"ifchat_v3": 10**6, "dolci_instruct": 10**6, "ml_aya": 10})
    # No-think dolci_instruct stays at its share; the fill source ifchat_v3 takes the shortfall.
    assert q == {"ifchat_v3": 53_990, "dolci_instruct": 6000, "ml_aya": 10}
    q = PP.plan_quotas(PP.POOLS["long"], {"lc_longalign": 1000, "lc_transduction": 5000, "oswe": 3000, "swe_v3": 1000})
    assert q["lc_longalign"] == 1000 and q["oswe"] == 3000 and q["swe_v3"] == 1000
    assert q["lc_transduction"] == 5000 and sum(q.values()) == 10_000
    assert sum(PP.plan_quotas(PP.POOLS["long"], {"lc_longalign": 10}).values()) == 10


def test_pick_smoke_even():
    items = [{"pool": p, "id": f"{p}{i}"} for p in ("a", "b", "c") for i in range(300)]
    items += [{"pool": "d", "id": f"d{i}"} for i in range(10)]
    smoke = PP.pick_smoke(items, random.Random(0))
    c = collections.Counter(i["pool"] for i in smoke)
    assert len(smoke) == PP.SMOKE_SIZE and c["d"] == 10 and max(c.values()) - min(c["a"], c["b"], c["c"]) <= 1


def test_iter_wanted_rows_matches_prep_numbering(tmp_path):
    import prep as P

    lines = [json.dumps({"k": i}) for i in range(50)]
    text = "\n".join(lines[:10]) + "\n\n" + "\n".join(lines[10:]) + "\n"
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "f.jsonl").write_text(text)
    size = len(text.encode())
    for lo, hi in ((0, size // 2), (size // 2, size)):
        unit = {"path": "raw/f.jsonl", "bytes": [lo, hi]}
        ref = list(enumerate(P.iter_rows(tmp_path, unit)))
        wanted = {0, 3, len(ref) - 1}
        got = list(PP.iter_wanted_rows(tmp_path, unit, wanted))
        assert got == [(r, row) for r, row in ref if r in wanted]

    pa = __import__("pytest").importorskip("pyarrow")
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"k": list(range(300))}), tmp_path / "raw" / "f.parquet", row_group_size=70)
    unit = {"path": "raw/f.parquet", "rg": [1, 4]}
    ref = list(enumerate(P.iter_rows(tmp_path, unit)))
    wanted = {0, 69, 70, 150, len(ref) - 1}
    assert list(PP.iter_wanted_rows(tmp_path, unit, wanted)) == [(r, row) for r, row in ref if r in wanted]
