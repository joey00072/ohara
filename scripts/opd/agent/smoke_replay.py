"""End-to-end CPU smoke of the agent harness without a model: scripted ``generate`` replays a gold
trajectory (and a no-op one) through ``run_episode`` on prepared SWE envs and code tasks.

    python scripts/opd/agent/smoke_replay.py --swe-root $OHARA_AR/opd/agent_env/swe \\
        --code-tasks $OHARA_AR/opd/agent_env/code/tasks.jsonl --n 5 --out smoke.json

Per SWE instance (one per repo, ``--n`` repos): the gold episode views a touched file with
``str_replace_editor``, probes the isolation (reads the hidden F2P test file and the env store by
absolute path, opens a socket), writes the bug patch with a heredoc and reverses it with ``git apply
-R``, then calls ``submit``: reward must be 1. The no-op episode submits at once: reward must be 0.
Per code task: the gold episode writes the validated reference, runs it on the first public test,
and submits it as a final answer block (reward 1); the wrong one submits ``print(0)`` via the tool.
Also checks that a command timeout kills its whole process group. Exit status 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import shlex
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ohara import qwen3_chat as qc  # noqa: E402
from ohara.opd.agent import CodeExecTask, Sandbox, SWETask, run_episode  # noqa: E402
from ohara.opd.agent.sandbox import Limits, isolation_supported, netns_supported  # noqa: E402
from ohara.opd.agent.tasks import test_files  # noqa: E402
from ohara.opd.types import Completion  # noqa: E402


def call(name, **args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}) + "\n</tool_call>"


class Scripted:
    def __init__(self, tok, texts):
        self.tok, self.texts = tok, list(texts)

    async def __call__(self, prompt_ids, *, max_tokens):
        ids = self.tok(self.texts.pop(0), add_special_tokens=False)["input_ids"] + [qc.IM_END]
        return Completion(ids, [0.0] * len(ids), "stop")


def think(body):
    return "<think>\nreplay\n</think>\n\n" + body


def observations(sample):
    return [m["content"] for m in sample.info["transcript"] if m["role"] == "tool"]


def swe_gold_script(task: SWETask, env_root: Path) -> list[str]:
    patch = task.inst["patch"]
    touched = [line[6:] for line in patch.splitlines() if line.startswith("+++ b/")]
    hidden = env_root / task.env.name / "repo" / task.hidden[0]
    probe = (f"cat {shlex.quote(str(hidden))} >/dev/null 2>&1 && echo HIDDEN_READABLE || echo HIDDEN_BLOCKED; "
             f"ls {shlex.quote(str(env_root))} >/dev/null 2>&1 && echo STORE_VISIBLE || echo STORE_HIDDEN; "
             "python3 -c \"import socket; socket.create_connection(('pypi.org', 443), timeout=3)\" >/dev/null 2>&1 "
             "&& echo NET_OPEN || echo NET_BLOCKED")
    delim = "EOF_OHARA_SMOKE"
    apply = f"cat > /tmp/fix.patch <<'{delim}'\n{patch}{'' if patch.endswith(chr(10)) else chr(10)}{delim}\n" \
            "git apply -R /tmp/fix.patch && git status --short"
    return [think(call("str_replace_editor", command="view", path=touched[0], view_range=[1, 3])),
            think(call("bash", command=probe)),
            think(call("bash", command=apply)),
            think(call("submit"))]


async def smoke_swe(task, tok, env_root, scratch) -> dict:
    gold = await run_episode(task, Scripted(tok, swe_gold_script(task, env_root)), tok, reasoning="low",
                             max_tokens_total=200_000, max_tokens_turn=100_000, scratch=scratch)
    obs = observations(gold)
    probe = obs[1] if len(obs) > 1 else ""
    noop = await run_episode(task, Scripted(tok, [think(call("submit"))]), tok, reasoning="low", scratch=scratch)
    g, n = gold.info["grade"], noop.info["grade"]
    res = {"id": task.id, "gold_reward": gold.reward, "noop_reward": noop.reward, "finish": gold.info["finish"],
           "tool_errors": gold.info["tool_errors"], "gold_wall_s": round(gold.info["wall_s"], 1),
           "gold_grade_s": round(g.get("grade_s", -1), 1), "noop_grade_s": round(n.get("grade_s", -1), 1),
           "tool_s": round(gold.info["tool_s"], 1), "f2p": g.get("f2p"), "p2p": g.get("p2p"),
           "hidden_test_unreadable": "HIDDEN_BLOCKED" in probe, "env_store_hidden": "STORE_HIDDEN" in probe,
           "network_blocked": "NET_BLOCKED" in probe,
           "probe": probe[-600:]}
    res["ok"] = (gold.reward == 1.0 and noop.reward == 0.0 and res["hidden_test_unreadable"]
                 and res["env_store_hidden"] and res["network_blocked"])
    if gold.reward != 1.0:
        res["gold_grade"] = {k: v for k, v in g.items() if k != "status"}
        res["observations"] = [o[-800:] for o in obs]
    return res


async def smoke_code(row, tok, scratch) -> dict:
    task = CodeExecTask(row["id"], row["prompt"], row["tests"], time_limit=row["time_limit"])
    pub = (row.get("public_tests") or row["tests"])[0]
    delim = "EOF_OHARA_SMOKE"
    write = (f"cat > sol.py <<'{delim}'\n{row['reference']}\n{delim}\ncat > in.txt <<'{delim}'\n{pub['input']}"
             f"\n{delim}\npython3 sol.py < in.txt")
    gold = await run_episode(task, Scripted(tok, [think(call("bash", command=write)),
                                                  think("Final:\n```python\n" + row["reference"] + "\n```")]),
                             tok, reasoning="low", max_tokens_total=200_000, max_tokens_turn=100_000,
                             scratch=scratch)
    wrong = await run_episode(task, Scripted(tok, [think(call("submit", code="print(0)"))]), tok,
                              reasoning="low", scratch=scratch)
    obs = observations(gold)
    return {"id": row["id"], "gold_reward": gold.reward, "wrong_reward": wrong.reward,
            "gold_finish": gold.info["finish"], "tests": len(row["tests"]),
            "gold_grade_s": round(gold.info["grade"].get("grade_s", -1), 2),
            "public_ran": obs[0][:200] if obs else "", "ok": gold.reward == 1.0 and wrong.reward < 1.0}


async def smoke_timeout(scratch) -> dict:
    sb = Sandbox.create(scratch=scratch, limits=Limits(timeout=2))
    try:
        t = time.monotonic()
        rc, out = await sb.run("sleep 100 & echo $! > bg.pid; (sleep 100; echo late) & sleep 100")
        wall = time.monotonic() - t
        await asyncio.sleep(0.5)
        pid = int((sb.cwd / "bg.pid").read_text())
        try:
            os.kill(pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        return {"rc": rc, "wall_s": round(wall, 2), "bg_alive": alive, "ok": rc == 124 and not alive and wall < 6}
    finally:
        sb.cleanup()


async def main_async(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    scratch = Path(args.scratch)
    report = {"isolation": isolation_supported(), "netns": netns_supported(), "arch": os.uname().machine}
    report["timeout"] = await smoke_timeout(scratch)
    if args.swe_root:
        env_root = Path(args.swe_root)
        rows = [json.loads(line) for line in open(env_root / "tasks.jsonl")]
        by_repo = {}
        for r in random.Random(0).sample(rows, len(rows)):
            by_repo.setdefault(r["repo"], r)
        picked = list(by_repo.values())[:args.n]
        report["swe"] = []
        for r in picked:
            task = SWETask(r, env_root)
            assert test_files(task.f2p)
            res = await smoke_swe(task, tok, env_root, scratch)
            print(json.dumps(res)[:1500], flush=True)
            report["swe"].append(res)
    if args.code_tasks:
        rows = [json.loads(line) for line in open(args.code_tasks)]
        report["code"] = []
        for r in random.Random(0).sample(rows, args.n):
            res = await smoke_code(r, tok, scratch)
            print(json.dumps(res)[:1500], flush=True)
            report["code"].append(res)
    checks = [report["timeout"]["ok"]] + [r["ok"] for r in report.get("swe", []) + report.get("code", [])]
    report["all_ok"] = all(checks)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({"all_ok": report["all_ok"], "isolation": report["isolation"], "timeout": report["timeout"]}))
    return 0 if report["all_ok"] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--swe-root", default=None)
    ap.add_argument("--code-tasks", default=None)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--scratch", default="/tmp/ohara_opd_agent_smoke")
    ap.add_argument("--out", required=True)
    sys.exit(asyncio.run(main_async(ap.parse_args())))


if __name__ == "__main__":
    main()
