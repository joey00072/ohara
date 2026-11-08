"""SFT data pipeline (scripts/sft): adapters, filters, selection, packing, decontam additions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "sft"))
sys.path.insert(0, str(ROOT / "scripts" / "data"))
sys.path.insert(0, str(ROOT))

import adapters as A  # noqa: E402
import filters as F  # noqa: E402
import sft_sources as S  # noqa: E402

from ohara import qwen3_chat as Q  # noqa: E402


def _tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")


def run(adapter, source, row, tag="medium", harness=None):
    return list(A.ADAPTERS[adapter](S.BY_NAME[source], row, {"file_tag": tag, "harness": harness}))


# ---------------------------------------------------------------- adapters
def test_math_v2_think_and_nothink_variant():
    row = {"problem": "What is 2+2?", "expected_answer": "4", "uuid": "u1",
           "messages": [{"role": "user", "content": "Solve. What is 2+2?"},
                        {"role": "assistant", "content": "It is \\boxed{4}.", "reasoning_content": "2+2=4",
                         "tool_calls": []}],
           "metadata": {"reason_low_no_tool": {"accuracy": 1.0}, "reason_medium_no_tool": {"accuracy": 0.875}},
           "tools": []}
    recs = run("nemotron_math_v2", "math_v2", row, "medium")
    assert [r["source"] for r in recs] == ["math_v2", "math_v2_nothink"]
    think, off = recs
    assert think["mode"] == "think" and think["pass_rate"] == 0.875 and think["difficulty"] == 1.0
    assert off["mode"] == "off" and "reasoning_content" not in off["messages"][-1]
    assert think["group"] == off["group"]
    assert run("nemotron_math_v2", "math_v2", row, "low")[0]["source"] == "math_v2"
    assert len(run("nemotron_math_v2", "math_v2", row, "low")) == 1


def test_nemotron_messages_string_tool_params_and_missing_prompt():
    row = {"uuid": "x", "problem": "p", "messages": [
        {"role": "user", "content": "compute"},
        {"role": "assistant", "content": None, "reasoning_content": "use python",
         "tool_calls": [{"type": "function", "function": {"name": "py", "arguments": "{\"code\": \"1+1\"}"}}]},
        {"role": "tool", "content": "2"},
        {"role": "assistant", "content": "\\boxed{2}", "reasoning_content": "done"}],
        "tools": [{"type": "function", "function": {"name": "py", "parameters": "{\"type\": \"object\"}"}}]}
    rec = run("nemotron_messages", "math_v4", row)[0]
    assert rec["tools"][0]["function"]["parameters"] == {"type": "object"}
    assert rec["messages"][1]["tool_calls"][0]["function"]["arguments"] == {"code": "1+1"}
    with pytest.raises(A.Reject, match="missing_prompt"):
        run("nemotron_messages", "ifchat_v3", {"messages": [{"role": "user", "content": None},
                                                           {"role": "assistant", "content": "x"}]})


def test_openai_traj_resolved_swebench_identity_and_claude_tools():
    msgs = [{"role": "system", "content": "You are a Claude agent, built on Anthropic's Claude Agent SDK. CWD"},
            {"role": "user", "content": "fix bug"},
            {"role": "assistant", "content": "", "reasoning_content": "look",
             "tool_calls": [{"function": {"arguments": "{\"command\": \"ls\"}", "name": "Bash"}, "id": "a",
                             "type": "function"}]},
            {"role": "tool", "content": "a.py"},
            {"role": "assistant", "content": "Done.", "reasoning_content": "ok"}]
    tools = [json.dumps({"name": "Bash", "description": "run", "input_schema": {"type": "object"}})]
    row = {"instance_id": "foo__bar_pr1", "repo": "foo/bar", "messages": msgs, "tools": tools, "resolved": 1,
           "metadata": {"teacher_model": {"name": "Qwen3.8-Flash-Next", "reasoning_effort": "low"}}}
    rec = run("openai_traj", "oswe", row, harness="claudecode")[0]
    assert rec["messages"][0]["content"].startswith("You are a coding agent.")
    assert rec["tools"][0]["function"]["parameters"] == {"type": "object"}
    assert rec["effort_raw"] == "low" and rec["agentic"] and rec["group"] == "foo__bar_pr1"
    with pytest.raises(A.Reject, match="unresolved"):
        run("openai_traj", "oswe", dict(row, resolved=0))
    with pytest.raises(A.Reject, match="swe_bench_repo"):
        run("openai_traj", "oswe", dict(row, repo="django/django"))
    with pytest.raises(A.Reject, match="swe_bench_repo"):
        run("openai_traj", "swe_smith_kwai", {"instance_id": "sympy__sympy.abc.x", "messages": msgs})


def test_closed_teacher_rejected():
    row = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
           "source": "multi-env-claude.jsonl"}
    with pytest.raises(A.Reject, match="closed_teacher"):
        run("openai_traj", "ultradata_agent", row)


def test_mini_swe_agent_to_native():
    row = {"instance_id": "oauthlib__oauthlib.1fd52536.x", "messages": [
        {"role": "system", "content": "Your response must contain exactly ONE bash code block"},
        {"role": "user", "content": "<pr_description>fix</pr_description>"},
        {"role": "assistant", "content": "THOUGHT: look around.\n\n```bash\nls\n```"},
        {"role": "user", "content": "<returncode>0</returncode>\n<output>a.py</output>"},
        {"role": "assistant", "content": "THOUGHT: done.\n\n```bash\necho COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n```"}]}
    rec = run("openai_traj", "swe_smith_kwai", row)[0]
    roles = [m["role"] for m in rec["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assert rec["messages"][2]["tool_calls"][0]["function"]["arguments"] == {"command": "ls"}
    assert rec["messages"][2]["content"] == "look around."
    assert rec["tools"][0]["function"]["name"] == "bash"
    assert F.structural(rec["messages"], rec["tools"]) is None  # ends on the submit command


TERMINUS_FIRST = ("You are an AI assistant ...\n\nFormat your response as JSON\n\nTask Description:\nMake a file.\n\n"
                  "Current terminal state:\nCurrent Terminal Screen:\nroot@x:/app# \n\n\n\n")


def test_terminus_to_native():
    conv = [{"role": "user", "content": TERMINUS_FIRST},
            {"role": "assistant", "content": "<think>plan it</think>{\"analysis\": \"empty dir\", \"plan\": \"touch\","
                                              " \"commands\": [{\"keystrokes\": \"touch a\\n\", \"duration\": 0.1}],"
                                              " \"task_complete\": false}"},
            {"role": "user", "content": "New Terminal Output:\nroot@x:/app# touch a\n\n\n"},
            {"role": "assistant", "content": "<think>done</think>{\"analysis\": \"made\", \"plan\": \"finish\","
                                              " \"commands\": [], \"task_complete\": true}"},
            {"role": "user", "content": "Are you sure? ... include \"task_complete\": true again."},
            {"role": "assistant", "content": "<think>yes</think>{\"analysis\": \"made\", \"plan\": \"\","
                                              " \"commands\": [], \"task_complete\": true}"}]
    rec = run("terminus", "terminal", {"conversations": conv, "model": "deepseek-ai/DeepSeek-V3.2"})[0]
    m = rec["messages"]
    assert [x["role"] for x in m] == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant"]
    assert m[1]["content"].startswith("Make a file.") and "Format your response" not in m[1]["content"]
    assert m[2]["tool_calls"][0]["function"]["arguments"]["commands"][0]["keystrokes"] == "touch a\n"
    assert m[2]["reasoning_content"] == "plan it" and m[3]["content"] == "root@x:/app# touch a"
    assert m[4]["tool_calls"][0]["function"]["arguments"]["task_complete"] is True
    assert "tool_calls" not in m[-1] and m[-1]["content"] == "made"
    assert F.structural(m, rec["tools"]) is None
    bad = conv[:2] + [{"role": "user", "content": "Previous response had parsing errors:\nERROR: bad"}] + conv[3:]
    with pytest.raises(A.Reject):
        run("terminus", "terminal", {"conversations": bad})


def test_toucan_roles_and_dolci_calls():
    toucan = {"uuid": "t", "tools": json.dumps([{"type": "function", "function": {"name": "w", "parameters": {}}}]),
              "messages": json.dumps([
                  {"role": "user", "content": "weather?"},
                  {"role": "assistant", "content": "Fetching."},
                  {"role": "tool_call", "content": "{'name': 'w', 'arguments': '{\"city\": \"A\"}'}"},
                  {"role": "tool_call", "content": "{'name': 'w', 'arguments': '{\"city\": \"B\"}'}"},
                  {"role": "tool_response", "content": "1"}, {"role": "tool_response", "content": "2"},
                  {"role": "assistant", "content": "A=1, B=2"}])}
    m = run("openai_traj", "toucan_sft", toucan)[0]["messages"]
    assert [x["role"] for x in m] == ["user", "assistant", "tool", "tool", "assistant"]
    assert len(m[1]["tool_calls"]) == 2 and m[1]["content"] == "Fetching."
    dolci = {"id": "d", "messages": [
        {"role": "system", "content": "You are a helpful function-calling AI assistant. You are provided with "
                                      "function signatures within <functions></functions> XML tags.",
         "functions": json.dumps([{"name": "f", "parameters": {"type": "dict", "properties": {}}}])},
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "function_calls": "f(a=1, b='x')\nf(a=2)"},
        {"role": "environment", "content": "{\"r\": 1}\n{\"r\": 2}"},
        {"role": "assistant", "content": "done"}]}
    rec = run("messages", "dolci_tool_use", dolci)[0]
    assert rec["tools"][0]["function"]["parameters"]["type"] == "object"
    assert [x["role"] for x in rec["messages"]] == ["system", "user", "assistant", "tool", "tool", "assistant"]
    assert rec["messages"][2]["tool_calls"][0]["function"]["arguments"] == {"a": 1, "b": "x"}
    assert rec["messages"][0]["content"].startswith("You are a helpful function-calling AI assistant.")
    assert "<functions>" not in rec["messages"][0]["content"]


def test_inline_think_split_and_malformed():
    row = {"messages": [{"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "<think>\nhello?\n</think>\n\nHello!"}],
           "source": "smoltalk", "chat_template_kwargs": {}}
    rec = run("messages", "smoltalk2", row)[0]
    assert rec["messages"][-1] == {"role": "assistant", "content": "Hello!", "reasoning_content": "hello?"}
    assert rec["mode"] == "think"
    row["messages"][1]["content"] = "<think>a</think>b</think>c"
    with pytest.raises(A.Reject, match="malformed_think"):
        run("messages", "smoltalk2", row)


# ---------------------------------------------------------------- filters
def test_structural_and_control_tokens():
    ok = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    assert F.structural(ok, []) is None
    assert F.structural(ok[:1], []) == "no_final_assistant"
    call = {"type": "function", "function": {"name": "f", "arguments": {}}}
    cut = ok[:1] + [{"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "tool", "content": "x"},
                    {"role": "assistant", "content": "", "tool_calls": [call]}]
    assert F.structural(cut, []) == "ends_on_tool_call"
    unpaired = ok[:1] + [{"role": "assistant", "content": "", "tool_calls": [call, call]},
                         {"role": "tool", "content": "x"}, {"role": "assistant", "content": "a"}]
    assert F.structural(unpaired, []) == "call_without_response"
    assert F.control_tokens([{"role": "user", "content": "say <|im_end|>"}], []) == "control_tokens_in_text"
    assert F.control_tokens([{"role": "assistant", "content": "x", "reasoning_content": "a </think> b"}], [])
    assert F.control_tokens(ok, []) is None


def test_quality_filters():
    loop = " ".join(["the same twenty word sentence keeps coming back again and again in this trace now"] * 6)
    assert F.repeated_ngram(loop)
    assert not F.repeated_ngram(" ".join(f"w{i}" for i in range(500)))
    assert F.think_quality(" ".join(f"Wait, maybe {i}." for i in range(100)), 300) == "too_many_restarts"
    assert F.think_quality(" ".join(f"We add term {i} to the running sum." for i in range(60)), 400) is None
    assert F.truncated("math", {"content": "so the answer is 4"}, {"problem": "p"})
    assert not F.truncated("math", {"content": "\\boxed{4}"}, {"problem": "p"})
    assert F.truncated("code", {"content": "```python\nprint(1)"}, {})
    assert F.truncated("general", {"content": ""}, {})


def test_effort_labels_tags_and_budget():
    assert [Q.effort_label(n) for n in (100, 1536, 1537, 6144, 6145)] == ["low", "low", "medium", "medium", "high"]
    tags = [F.reasoning_tag("medium", "think", f"id{i}") for i in range(4000)]
    assert 0.07 < tags.count(None) / len(tags) < 0.13 and set(tags) == {None, "medium"}
    assert F.reasoning_tag("low", "off", "x") == "off"
    for i in range(200):
        b = F.budget_cut(5000, f"k{i}")
        assert 256 <= b <= 3500
    assert F.budget_cut(300, "k") is None


def test_shortest_correct_p25():
    lengths = [100, 200, 300, 400, 500, 600, 700, 800]
    picked = F.p25_shortest(lengths, 2)
    assert [lengths[i] for i in picked] == [300, 400]  # p25 = 275: the two shortest at/above it
    assert F.p25_shortest([5, 9], 1) == [0]  # N < 4: plain shortest


def test_minhash_near_duplicates():
    a = "Find all real numbers x such that x squared minus five x plus six equals zero and x is positive integer"
    b = a.replace("Find", "Determine")
    c = "Write a function that reverses a linked list in place without using extra memory at all please"
    assert set(F.minhash_bands(a)) & set(F.minhash_bands(b))
    assert not set(F.minhash_bands(a)) & set(F.minhash_bands(c))


def test_measure_caps_and_budget_variant():
    import prep

    tok = _tokenizer()
    from tokenizers import Tokenizer

    fast = Tokenizer.from_str(tok.backend_tokenizer.to_str())
    rec = run("nemotron_math_v2", "math_v2", {
        "problem": "p", "uuid": "u", "metadata": {}, "tools": [],
        "messages": [{"role": "user", "content": "What is 1+1?"},
                     {"role": "assistant", "content": "\\boxed{2}", "reasoning_content": " ".join(f"Term {i} adds {i % 7} more." for i in range(300))}]},
        "low")[0]
    reason, m = prep.measure(rec, fast, "math")
    assert reason == "think_cap" and m["think"] > 1536  # low-effort cap
    rec["effort_raw"] = "medium"
    reason, m = prep.measure(rec, fast, "math")
    assert reason is None and m["effort"] == "medium" and m["n"] > m["think"]
    v = prep.budget_variant(rec, m["think"], fast)
    assert v["variant"] == "budget" and v["source"] == "budget_trunc"
    text = Q.render(v["messages"], reasoning="low")
    cut_at = text.index("I have to answer now")
    assert text[cut_at - 2:].startswith("\n\n" + Q.BUDGET_PHRASE.strip("\n"))
    assert Q.BUDGET_PHRASE.rstrip("\n") in text and text.rstrip().endswith("\\boxed{2}<|im_end|>")


# ---------------------------------------------------------------- packing
def test_best_fit_packing_invariants(tmp_path):
    import prep

    rng = np.random.default_rng(0)
    L = 64
    convs = []
    for _ in range(300):
        n = int(rng.integers(3, L + 1))
        ids = np.concatenate([rng.integers(1, 1000, n - 1), [prep.EOS]]).astype("<u4")
        mask = np.concatenate([rng.integers(0, 2, n - 1), [0]]).astype("u1")
        convs.append((ids, mask))
    rows = prep.pack_rows([len(c[0]) for c in convs], L)
    assert sorted(i for r in rows for i in r) == list(range(len(convs)))  # every conversation once
    for r in rows:
        assert sum(len(convs[i][0]) for i in r) <= L
    assert len(rows) <= np.ceil(sum(len(c[0]) for c in convs) / L) * 1.1  # near-optimal
    ri, rm = [], []
    for r in rows:
        ids = np.concatenate([convs[i][0] for i in r])
        mask = np.concatenate([convs[i][1] for i in r])
        pad = L - ids.size
        ri.append(np.concatenate([ids, np.full(pad, prep.EOS, "<u4")]))
        rm.append(np.concatenate([mask, np.zeros(pad, "u1")]))
    meta = prep.write_shard(tmp_path, 0, L, ri, rm, {"source": "t"})
    ids = np.fromfile(tmp_path / "000000.bin", "<u4")
    mask = np.fromfile(tmp_path / "000000.mask", "u1")
    side = json.loads((tmp_path / "000000.json").read_text())
    assert side == meta and side["sft"] and side["row_len"] == L and side["rows"] == len(rows)
    assert ids.size == mask.size == len(rows) * L + 1 == side["tokens"]
    assert ids[-1] == prep.EOS and mask[-1] == 0
    assert side["supervised_tokens"] == int(mask.sum())
    # Every row starts at a conversation start and ends with EOS (conversation end or padding).
    starts = {int(c[0][0]) for c in convs}
    for k in range(len(rows)):
        row = ids[k * L:(k + 1) * L]
        assert row[-1] == prep.EOS and int(row[0]) in starts
        assert not mask[k * L:(k + 1) * L][row == prep.EOS].any()
    # The sidecar is written after the data files.
    assert (tmp_path / "000000.json").stat().st_mtime_ns >= (tmp_path / "000000.mask").stat().st_mtime_ns


def test_best_fit_rejects_long():
    import prep

    with pytest.raises(ValueError):
        prep.pack_rows([10, 70], 64)


def test_end_to_end_small(tmp_path):
    """units -> norm -> select -> render -> pack -> manifest on synthetic raw files."""
    import argparse

    import prep

    tok = _tokenizer()
    root = tmp_path
    tok.save_pretrained(root / "tokenizer")
    raw = root / "raw" / "math_v2" / "data"
    raw.mkdir(parents=True)
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = []
    for p in range(40):
        for s in range(3):
            think = " ".join(f"step {j} of problem {p}." for j in range(10 + 7 * s))
            rows.append({"problem": f"Problem {p}: compute {p} plus {p} carefully and report it.",
                         "uuid": f"{p}-{s}", "metadata": json.dumps({"reason_low_no_tool": {"accuracy": 0.5}}),
                         "tools": "[]", "messages": json.dumps([
                             {"role": "user", "content": f"Problem {p}: compute {p} plus {p} carefully."},
                             {"role": "assistant", "content": f"The answer is \\boxed{{{2 * p}}}.",
                              "reasoning_content": think}])})
    pq.write_table(pa.Table.from_pylist(rows), raw / "medium.parquet")
    (raw / "medium.parquet.done").write_text("{}")
    (root / "raw" / "math_v2" / "files.json").write_text(json.dumps([{"path": "data/medium.parquet"}]))
    ns = argparse.Namespace(root=str(root), task="0/1", workers=1, sources="", refresh=False,
                            exclude_license_review=False)
    prep.make_units(ns)
    prep.norm(ns)
    prep.select(ns)
    sel = json.loads((root / "select.json").read_text())["selected"]
    assert "s1/math_v2" in sel and "s1/math_v2_nothink" in sel and "s2/replay" in sel
    assert sel["s1/math_v2"]["records"] == 40 * 2  # k_per_prompt = 2 of 3 samples per problem
    prep.render(ns)
    from ohara.tokenbin import tokenizer_fingerprint

    prep._FINGERPRINT["fp"] = tokenizer_fingerprint(tok)
    prep.pack(ns)
    prep.manifest(ns)
    man = json.loads((root / "s1.json").read_text())
    assert abs(sum(man["phases"][0]["weights"].values()) - 1) < 1e-6
    for name, parts in man["sources"].items():
        d = root / "s1" / parts[0]
        side = json.loads((d / "000000.json").read_text())
        ids = np.fromfile(d / "000000.bin", "<u4")
        assert ids.size == side["rows"] * S.S1_LEN + 1 and side["tokenizer"] == prep._FINGERPRINT["fp"]
        assert side["template"] == Q.TEMPLATE_VERSION and side["source"] == name
    s2 = json.loads((root / "s2.json").read_text())
    assert "replay" in s2["sources"]
    assert (root / "report.md").exists()
    # the packed shards pass the loader-level invariants (masks, conversation boundaries, roles)
    import validate_shards

    assert validate_shards.main(["--manifest", str(root / "s1.json"), "--tokenizer", str(root / "tokenizer"),
                                 "--batches", "4", "--micro-batch", "1", "--show", "0"]) == 0
    # SFT-2 streams packed from the same render outputs pass the same checks
    import sft2_pack

    assert sft2_pack.main(["--root", str(root), "--tokens", "2e5"]) == 0
    man2 = json.loads((root / "sft2.json").read_text())
    assert "replay" in man2["sources"] and man2["stage_tokens"] == 200000
    assert validate_shards.main(["--manifest", str(root / "sft2.json"), "--tokenizer", str(root / "tokenizer"),
                                 "--batches", "2", "--micro-batch", "1", "--show", "0"]) == 0
    # SFT-3 (no tool sources in this fixture: replay only) packs and validates too
    import sft3_pack

    assert sft3_pack.main(["--root", str(root), "--tokens", "2e5", "--workers", "1"]) == 0
    man3 = json.loads((root / "sft3.json").read_text())
    assert "replay" in man3["sources"] and man3["stage_tokens"] == 200000
    assert validate_shards.main(["--manifest", str(root / "sft3.json"), "--tokenizer", str(root / "tokenizer"),
                                 "--batches", "2", "--micro-batch", "1", "--show", "0"]) == 0


def test_sft3_off_record_call_turn_opens_with_empty_think_then_tool_call():
    """INCIDENTS S26: a call turn followed by its tool response renders without a think block, so "empty think ->
    <tool_call>" never appears in training; the SFT-3 re-render ends at the call turn so it does."""
    import sft3_pack

    tools = [{"type": "function", "function": {"name": "add", "parameters": {"type": "object"}}}]
    call = {"type": "function", "function": {"name": "add", "arguments": {"a": 1, "b": 2}}}
    rec = {"tools": tools, "messages": [
        {"role": "user", "content": "Add 1 and 2."},
        {"role": "assistant", "content": "Let me add them.", "reasoning_content": "use add", "tool_calls": [call]},
        {"role": "tool", "content": "3"},
        {"role": "assistant", "content": "It is 3."}]}
    # the original rendering: the call turn has no think block; the empty think precedes only the prose answer
    plain = Q.render([dict(m, reasoning_content="") if m["role"] == "assistant" else m for m in rec["messages"]],
                     tools, reasoning="off")
    assert "<|im_start|>assistant\nLet me add them.\n<tool_call>" in plain
    assert "<|im_start|>assistant\n<think>\n\n</think>\n\nIt is 3." in plain
    msgs, kind = sft3_pack.off_record(rec)
    assert kind == "call" and msgs[-1]["role"] == "assistant" and len(msgs) == 2
    segs = Q.render_segments(msgs, tools, reasoning="off", supervise="loop")
    text = "".join(t for t, _ in segs)
    assert text.endswith("<|im_start|>assistant\n" + Q.EMPTY_THINK + "<tool_call>\n"
                         '{"name": "add", "arguments": {"a": 1, "b": 2}}\n</tool_call><|im_end|>\n')
    assert text.startswith("<|im_start|>system\nreasoning: off")
    supervised = "".join(t for t, sup in segs if sup)
    assert supervised.startswith("<tool_call>") and "use add" not in text and "Let me add" not in text
    # the eval's off-mode generation prompt is exactly the trained prefix
    assert text.startswith(Q.generation_prompt(msgs[:-1], tools, reasoning="off"))
    # parallel and no_call kinds; a conversation without tools has no off form
    two = dict(rec, messages=[rec["messages"][0], dict(rec["messages"][1], tool_calls=[call, call])])
    assert sft3_pack.off_record(two)[1] == "parallel"
    prose = dict(rec, messages=[rec["messages"][0], {"role": "assistant", "content": "I cannot add.",
                                                     "reasoning_content": "no"}])
    msgs, kind = sft3_pack.off_record(prose)
    assert kind == "no_call" and msgs[-1]["content"] == "I cannot add." and "reasoning_content" not in msgs[-1]
    assert sft3_pack.off_record(dict(rec, tools=[])) is None


# ---------------------------------------------------------------- decontam additions
def test_decontam_sft_rules():
    import decontam as D

    assert D.normalize_problem("  What is $2+2$?\n") == D.normalize_problem("what is 2 + 2")
    items = [{"platform": "codeforces", "contest_id": "2050", "contest_date": "2025-03-01T00:00:00"},
             {"platform": "atcoder", "contest_id": "abc300", "contest_date": "2024-01-01T00:00:00"}]
    assert D.lcb_in_window(items, "2025-02-01") == [items[0]]
    assert ("codeforces", "2050") in D.lcb_contest_ids(items, "2025-02-01")
    assert "nvidia/ToolScale" in D.DROP_SOURCES and "Salesforce/APIGen-MT-5k" in D.DROP_SOURCES
    assert "django/django" in D.SWE_BENCH_VERIFIED_REPOS and len(D.SWE_BENCH_VERIFIED_REPOS) == 12
    names = [name for name, _ in D.SFT_EVALS]
    for want in ("math500", "aime", "amc", "humanevalplus", "mbppplus", "livecodebench", "bfcl", "ifeval",
                 "gpqa_diamond", "swebench_verified"):
        assert want in names


def test_decontam_ngram_hit_on_rendered_conversation(tmp_path):
    import decontam as D

    tok = _tokenizer()
    from tokenizers import Tokenizer

    fast = Tokenizer.from_str(tok.backend_tokenizer.to_str())
    tok.save_pretrained(tmp_path / "tok")
    tables = D.token_tables(tmp_path / "tok" / "tokenizer.json")
    problem = ("Let a b and c be positive real numbers such that a plus b plus c equals one and find the "
               "minimum value of the sum of their reciprocals under these conditions")
    grams = D.text_ngrams([problem], fast, tables)
    np.savez(tmp_path / "e.npz", hashes=np.sort(grams), tasks=np.zeros(grams.size, np.int16), names=np.array(["aime"]))
    ev = D.EvalSet(tmp_path / "e.npz")
    clean = Q.encode(tok, [{"role": "user", "content": "Write a poem about the sea and the wind tonight."},
                           {"role": "assistant", "content": "The sea is calm."}])[0]
    dirty = Q.encode(tok, [{"role": "user", "content": problem},
                           {"role": "assistant", "content": "The minimum is 9.", "reasoning_content": "AM-HM."}])[0]
    path = tmp_path / "x.bin"
    np.asarray(clean + dirty, "<u4").tofile(path)
    sc = D.scan_shard(path, tables, ev)
    assert int(sc["docs"]) == 2 and set(sc["doc"].tolist()) == {1}


def test_posttrain_eval_file(tmp_path):
    import decontam as D

    p = tmp_path / "eval_texts.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [
        {"benchmark": "aime25", "id": "aime2025/1", "text": "Find the sum of all integer bases b>9.\n70"},
        {"benchmark": "lcb", "id": "lcb/arc196_d", "text": "Roadway"},
        {"benchmark": "lcb", "id": "lcb/abc400_a", "text": "Other"}]) + "\n")
    items = dict(D.posttrain_eval_items(p))
    assert items["pt_aime25"] == [["Find the sum of all integer bases b>9.\n70"]] and len(items["pt_lcb"]) == 2
    assert D.posttrain_lcb_ids(p) == ["abc400_a", "arc196_d"]
    assert "pt_aime25" in D.USER_TURN_EVALS and "pt_aime25" in D.EXACT_EVALS
    assert D.LCB_WINDOW_START == "2025-02-01"
    assert dict(D.posttrain_eval_items(tmp_path / "missing.jsonl")) == {}


# ---------------------------------------------------------------- mix revision (2026-11-06)
def test_mix_registry_shares_and_new_sources():
    assert abs(sum(S.DOMAIN_SHARE.values()) - 1) < 1e-9
    assert S.DOMAIN_SHARE["general"] >= 0.15  # broad coverage: chat / IF / knowledge / multilingual / safety
    for name in ("ml_nemotron", "ml_aya", "smoltalk2_ml", "lc_longalign"):
        assert name in S.BY_NAME
    assert S.BY_NAME["lc_longalign"].domain == "long" and S.BY_NAME["lc_longalign"].review
    assert S.BY_NAME["smoltalk2_ml"].review and not S.BY_NAME["ml_nemotron"].review
    # translated math / code statements escape 13-gram decontam: only the STEM translations are used
    assert all("_stem_" in g for g, _ in S.BY_NAME["ml_nemotron"].files)
    assert len({s.name for s in S.SOURCES}) == len(S.SOURCES)


def test_aya_adapter_language_and_length():
    good = {"inputs": "Explique a fotossíntese em poucas frases.", "language": "Portuguese",
            "targets": "A fotossíntese é o processo pelo qual as plantas convertem luz em energia química.",
            "annotation_type": "original-annotations"}
    rec = run("aya", "ml_aya", good)[0]
    assert rec["mode"] == "off" and [m["role"] for m in rec["messages"]] == ["user", "assistant"]
    assert rec["meta"]["language"] == "Portuguese"
    with pytest.raises(A.Reject, match="aya_language"):
        run("aya", "ml_aya", dict(good, language="English"))
    with pytest.raises(A.Reject, match="aya_too_short"):
        run("aya", "ml_aya", dict(good, targets="Sim."))


def test_ml_nemotron_effort_and_longalign_effort():
    row = {"uuid": "m1", "messages": [{"role": "user", "content": "Hilf mir bei dieser Aufgabe: A oder B?"},
                                      {"role": "assistant", "content": "\\boxed{B}", "reasoning_content": "B fits."}]}
    rec = run("nemotron_messages", "ml_nemotron", row)[0]
    assert rec["effort_raw"] == "medium" and rec["mode"] == "think"
    long_row = {"messages": [{"role": "user", "content": "<doc>...</doc> Summarise the document."},
                             {"role": "assistant", "content": "<think>\nRead it.\n</think>\n\nIt is short."}]}
    rec = run("messages", "lc_longalign", long_row)[0]
    assert rec["effort_raw"] == "medium" and rec["mode"] == "think"


def test_download_resize_refetches_grown_head(tmp_path):
    import dataclasses

    import download

    src = dataclasses.replace(S.BY_NAME["ifchat_v3"], files=(("data/chat.jsonl", 6 * S.GB), ("data/if.jsonl", 0)))
    d = tmp_path / src.name
    (d / "data").mkdir(parents=True)
    entries = [{"repo": src.repo, "revision": "r", "path": "data/chat.jsonl", "size": 17 * S.GB, "max_bytes": 2 * S.GB},
               {"repo": src.repo, "revision": "r", "path": "data/if.jsonl", "size": 3 * S.GB, "max_bytes": 0}]
    (d / "files.json").write_text(json.dumps(entries))
    for e in entries:
        (d / (e["path"] + ".done")).write_text("{}")
    out = download.file_list(tmp_path, src)
    assert out[0]["max_bytes"] == 6 * S.GB and out[1]["max_bytes"] == 0
    assert not (d / "data/chat.jsonl.done").exists() and (d / "data/if.jsonl.done").exists()
    assert json.loads((d / "files.json").read_text())[0]["max_bytes"] == 6 * S.GB
    # shrinking the head keeps the (larger) download
    src2 = dataclasses.replace(src, files=(("data/chat.jsonl", 1 * S.GB), ("data/if.jsonl", 0)))
    (d / "data/chat.jsonl.done").write_text("{}")
    download.file_list(tmp_path, src2)
    assert (d / "data/chat.jsonl.done").exists()


def test_exact_prompt_hash_matches_decontam_and_new_evals():
    import decontam

    text = "Find the number of ordered pairs $(x, y)$ with $x+y=20$."
    assert A.h64(A.norm_text(text)) == decontam.problem_hash(text)
    names = {n for n, _ in decontam.SFT_EVALS}
    assert {"mmlu_pro", "hmmt", "arena_hard", "alpaca_eval"} <= names
    assert {"mmlu_pro", "hmmt", "arena_hard", "alpaca_eval"} <= set(decontam.EXACT_EVALS)
    assert "hmmt" in decontam.USER_TURN_EVALS


def test_norm_text_keeps_non_latin_prompts_apart():
    import decontam

    ja = ["以下の数学問題を解いてください。三角形の面積を求めよ。", "次の文章を英語に翻訳してください。今日は良い天気です。"]
    assert A.norm_text(ja[0]) != A.norm_text(ja[1]) and A.norm_text(ja[0])
    assert A.norm_text("Solve: x_1 + 2 = 5!") == "solve x 1 2 5"  # ASCII: same as [a-z0-9]+
    for t in ja + ["Café au lait, s'il vous plaît"]:
        assert A.h64(A.norm_text(t)) == decontam.problem_hash(t)
    recs = [run("aya", "ml_aya", {"inputs": q, "targets": "回答です。" * 10, "language": "Japanese"})[0] for q in ja]
    assert recs[0]["group"] != recs[1]["group"]


def test_cross_source_dups_matches_pandas_reference():
    import pandas as pd
    import pyarrow as pa

    import prep

    rng = np.random.default_rng(0)
    n = 400
    prio = rng.integers(0, 6, n)
    share_of_prio = {0: "", 1: "math", 2: "math", 3: "swe", 4: "", 5: "swe"}  # a property of the source
    df = pd.DataFrame({"prio": prio, "share": [share_of_prio[int(x)] for x in prio]})
    df["pos"] = np.arange(n) * 2  # positions need not be contiguous (rows dropped before)
    pool = [f"{x:016x}" for x in rng.integers(0, 2**63, 60)]
    lists = [[pool[i] for i in rng.integers(0, 60, rng.integers(1, 9))] for _ in range(n)]
    keys, rows = prep.band_values(pa.array(lists, pa.list_(pa.string())))
    assert keys.dtype == np.uint64 and keys.size == sum(map(len, lists))
    got = set(prep.cross_source_dups(df, (keys, df["pos"].to_numpy()[rows].astype(np.int32))).tolist())
    ex = df.assign(bands=lists).explode("bands")
    owner = ex.groupby("bands")["prio"].min()
    ex["owner"] = ex["bands"].map(owner)
    # owner share: the share of the first owner row (by key, prio) is what the numpy version uses;
    # the reference takes any row at the owner priority; build it the same way.
    ex = ex.reset_index().sort_values(["bands", "prio", "index"], kind="stable")
    first = ex.groupby("bands").head(1).set_index("bands")["share"]
    ex["owner_share"] = ex["bands"].map(first)
    bad = (ex["owner"] < ex["prio"]) & ((ex["owner_share"] != ex["share"]) | (ex["share"] == ""))
    want = set(df.loc[ex.loc[bad, "index"].unique(), "pos"].tolist())
    assert got == want and got


def test_response_hash_mixed_key_types():
    import prep

    rec = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": {1: "a", "b": 2}}}]}]}
    assert len(prep._response_hash(rec)) == 16


def test_opencode_tools_and_tool_result_parts():
    schema = {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
              "properties": {"filePath": {"type": "string"}}, "required": ["filePath"]}
    tools = [{"id": "invalid", "description": "Do not use", "inputSchema": {"jsonSchema": schema}},
             {"id": "read", "description": "Read a file.", "inputSchema": {"jsonSchema": schema}}]
    out = A.norm_tools(tools)
    assert [t["function"]["name"] for t in out] == ["read"]
    assert "$schema" not in out[0]["function"]["parameters"]
    assert out[0]["function"]["parameters"]["required"] == ["filePath"]
    part = [{"type": "tool-result", "toolCallId": "c1", "toolName": "read",
             "output": {"type": "text", "value": "<file>\n00001| hello\n</file>"}}]
    assert A.text(part) == "<file>\n00001| hello\n</file>"
    assert A.text([{"type": "text", "text": "a"}, {"type": "image", "url": "x"}]) == "a\n"
    row = {"uuid": "o1", "tools": tools, "messages": [
        {"role": "system", "content": "You are opencode."}, {"role": "user", "content": "Read AGENTS.md"},
        {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
                                               "function": {"name": "read", "arguments": '{"filePath": "AGENTS.md"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": part},
        {"role": "assistant", "content": "It says hello."}]}
    rec = run("openai_traj", "opencode", row)[0]
    assert rec["messages"][3]["role"] == "tool" and "00001| hello" in rec["messages"][3]["content"]
    assert F.structural(rec["messages"], rec["tools"]) is None


def test_terminus_action_inside_think():
    task = "Task Description:\nFix the bug.\n\nCurrent terminal state:\nroot@x:/app# "
    action = '{\n  "analysis": "Run tests.",\n  "plan": "pytest",\n  "commands": [{"keystrokes": "pytest\\n", "duration": 1.0}],\n  "task_complete": false\n}'
    conv = [{"role": "user", "content": task},
            {"role": "assistant", "content": "<think>\nI should run the tests first.\n" + action + "\n</think>\n\n"},
            {"role": "user", "content": "New Terminal Output:\n1 passed\n"},
            {"role": "assistant", "content": '<think>\nDone.\n</think>\n\n{"analysis": "ok", "commands": [], "task_complete": true}'}]
    msgs = A.terminus_to_native(conv)
    first = msgs[2]
    assert first["reasoning_content"] == "I should run the tests first."
    assert first["tool_calls"][0]["function"]["arguments"]["commands"][0]["keystrokes"] == "pytest\n"
    assert msgs[-1]["role"] == "assistant" and not msgs[-1].get("tool_calls")
    # action JSON followed by more thinking: ambiguous, still rejected
    bad = [conv[0], {"role": "assistant", "content": "<think>\n" + action + "\nActually wait.\n</think>\n\n"}]
    with pytest.raises(A.Reject, match="terminus_json_unparsed"):
        A.terminus_to_native(bad)


def test_terminus_analysis_replaced_by_think():
    task = "Task Description:\nFind n.\n\nCurrent terminal state:\nroot@x:/app# "
    body = ('<think>\nWe need to verify n=10.\\nLet\'s write a script.",\n  "plan": "Write verify.py and run it.",\n'
            '  "commands": [\n    {\n      "keystrokes": "python3 verify.py\\n",\n      "duration": 0.5\n    }\n  ],\n'
            '  "task_complete": false\n}\n</think>\n\n')
    conv = [{"role": "user", "content": task}, {"role": "assistant", "content": body},
            {"role": "user", "content": "New Terminal Output:\nok\n"},
            {"role": "assistant", "content": '{"analysis": "done", "commands": [], "task_complete": true}'}]
    msgs = A.terminus_to_native(conv)
    a = msgs[2]
    assert a["reasoning_content"] == "We need to verify n=10.\nLet's write a script."
    assert a["content"] == "Write verify.py and run it."  # the analysis is not repeated
    assert a["tool_calls"][0]["function"]["arguments"]["commands"][0]["keystrokes"] == "python3 verify.py\n"


def test_answer_length_rule_by_domain():
    import prep

    assert prep.ANSWER_MEDIAN_X == {"math": 2.0, "general": 3.0}
    assert "code" not in prep.ANSWER_MEDIAN_X and "agentic" not in prep.ANSWER_MEDIAN_X
    assert "math_proofs" not in S.BY_NAME and "nvidia/Nemotron-Math-Proofs-v3-SFT" in S.EXCLUDED
    assert S.BY_NAME["cp_python"].k_per_prompt == 10 and S.BY_NAME["math_v4"].k_per_prompt == 2


def test_drop_aligns_stale_series_masks():
    import collections

    import pandas as pd

    import prep

    df = pd.DataFrame({"source": ["math_v2"] * 4 + ["cp_python"] * 2, "n": [1, 2, 3, 4, 5, 6]})
    a, b = df["n"] <= 2, df["n"] >= 5           # both built before either drop
    log = collections.defaultdict(collections.Counter)
    df = prep._drop(df, a, "a", log)
    df = prep._drop(df, b, "b", log)              # stale index: must align, not fail
    assert df["n"].tolist() == [3, 4]
    assert log["math_v2"]["a"] == 2 and log["cp_python"]["b"] == 2 and log["cp_python"]["b_tokens"] == 11
    df = prep._drop(df, np.array([True, False]), "c", log)
    assert df["n"].tolist() == [4]


def test_extra_code_sources():
    # rStar-Coder: no opening <think>, only passed rows, starter code appended
    row = {"question_id": "q1", "question": "Sum two ints.", "starter_code": "def f(a, b):",
           "response": "Add them.\n</think>\n\n```python\ndef f(a, b):\n    return a + b\n```", "is_passed": True}
    rec = run("rstar", "rstar_code", row)[0]
    assert rec["mode"] == "think" and rec["effort_raw"] == "high" and rec["group"] == "q1"
    assert rec["messages"][0]["content"].endswith("def f(a, b):")
    assert rec["messages"][1]["reasoning_content"] == "Add them." and rec["messages"][1]["content"].startswith("```python")
    with pytest.raises(A.Reject, match="tests_failed"):
        run("rstar", "rstar_code", dict(row, is_passed=False))
    # SYNTHETIC-1: literal "<think>n\n" prefix repaired, low scores rejected, grouped by problem
    syn = {"problem_id": "p9", "score": 1.0, "messages": [{"role": "user", "content": "Write fizzbuzz."},
           {"role": "assistant", "content": "<think>n\nLoop to n.\n</think>\n\nprint(1)"}]}
    rec = run("messages", "synthetic1_code", syn)[0]
    assert rec["messages"][1]["reasoning_content"] == "Loop to n." and rec["group"] == "p9"
    assert rec["effort_raw"] == "high"
    with pytest.raises(A.Reject, match="tests_failed"):
        run("messages", "synthetic1_code", dict(syn, score=0.5))
    # Cascade: opc-sft-stage2 rows only
    cas = {"source": "opc-sft-stage2", "generator": "DeepSeek-R1-0528", "messages": [
        {"role": "user", "content": "Write next_power_of_two."},
        {"role": "assistant", "content": "<think>\nBit trick.\n</think>\n\ndef f(n): ..."}]}
    assert run("messages", "cascade_code", cas)[0]["mode"] == "think"
    with pytest.raises(A.Reject, match="cascade_other_source"):
        run("messages", "cascade_code", dict(cas, source="OpenCodeReasoning"))
    # OpenCodeInstruct: all tests pass -> no-think pair
    oci = {"id": "o1", "input": "Reverse a list.", "output": "def r(x): return x[::-1]", "average_test_score": "1"}
    rec = run("oci", "oci_nothink", oci)[0]
    assert rec["mode"] == "off" and len(rec["messages"]) == 2
    with pytest.raises(A.Reject, match="tests_failed"):
        run("oci", "oci_nothink", dict(oci, average_test_score="0.9"))
    # Magpie: quality filter, from/value roles
    mag = {"input_quality": "good", "repeat_count": 0, "conversations": [
        {"from": "human", "value": "How do I read a CSV in pandas?"}, {"from": "gpt", "value": "Use pd.read_csv."}]}
    rec = run("messages", "magpie_coder", mag)[0]
    assert rec["mode"] == "off" and rec["messages"][0]["role"] == "user"
    with pytest.raises(A.Reject, match="magpie_quality"):
        run("messages", "magpie_coder", dict(mag, input_quality="poor"))
    assert all(S.BY_NAME[n].review for n in ("cascade_code", "oci_nothink", "magpie_coder"))
    assert not S.BY_NAME["rstar_code"].review and not S.BY_NAME["synthetic1_code"].review


def test_manifest_drops_weights_below_loader_limit():
    import prep

    w, dropped = prep.drop_tiny_weights({"a": 0.9, "b": 0.0999, "c": 0.0001})
    assert set(w) == {"a", "b"} and "c" in dropped and abs(sum(w.values()) - 1) < 1e-12
    assert min(w.values()) >= prep.MIN_WEIGHT and prep.MIN_WEIGHT * 4096 >= 1
