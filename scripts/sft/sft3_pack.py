"""SFT-3 data (coordinator, Nov 8; INCIDENTS S26): off-mode tool calling + code replay, as a CPU job:

    python scripts/sft/sft3_pack.py --root $R [--tokens 6e8] [--out sft3] [--workers 6]

Why: in the Qwen3 template an assistant turn gets a think block only when it is the last turn or carries reasoning.
A no-think tool call is followed by its tool response, so it renders as "<|im_start|>assistant\\n<tool_call>" with no
think block, and the empty think "<think>\\n\\n</think>\\n\\n" only ever precedes the final prose answer. The off-mode
eval prompt ends with that empty think, so the model continues with prose (BFCL off ~15, calls on ~1% of items).

Streams (share of --tokens):
  tools_off  30%  agentic_v4 / dolci_tool_use / toucan_sft re-rendered from the normalized records with
                  ``reasoning: off``, truncated after the first assistant turn that follows the last user query: that
                  turn is the last one, so it opens with the (masked) empty think and its supervised text starts
                  directly with <tool_call> (reasoning dropped, pre-call prose dropped). Kinds: parallel (>= 2 calls
                  in that turn) 25%, single call 60%, no_call 15% (tools offered, the assistant answers in prose: keeps
                  BFCL irrelevance). Only short conversations (<= SHORT_MAX tokens).
  code       25%  the S1 code-domain streams at their S1 weights (HumanEval+ / MBPP+ regressed in SFT-2).
  replay     45%  the S1 mix.
Filters as in SFT-2 (sft2_pack.Picker): 32-gram loops, prose-only replies of tool sources (except no_call),
decontamination (13-gram scan incl. BFCL / HumanEval+ / MBPP+ and exact prompts; whole prompt groups).
Outputs: <root>/sft3_render/ (re-rendered tool units), <root>/<out>/<stream>/part-000, <root>/<out>.json, -report.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "data"))
sys.path.insert(0, str(HERE.parents[1]))
import adapters as A  # noqa: E402
import prep  # noqa: E402
import sft2_pack as P  # noqa: E402
import sft_sources as S  # noqa: E402

TOOL_OFF_SOURCES = ("agentic_v4", "dolci_tool_use", "toucan_sft")
SHORT_MAX = 8192
TOOLS_OFF_SHARE, CODE_SHARE = 0.30, 0.25
KIND_SHARE = {"parallel": 0.25, "call": 0.60, "no_call": 0.15}
RENDER_DIR = "sft3_render"


def off_record(rec: dict) -> tuple[list[dict], str] | None:
    """(messages ending at the first answer turn after the last user query, kind) or None.

    Kinds: "parallel" / "call" (that turn has >= 2 / 1 tool calls; its prose is dropped) and "no_call" (a plain
    user -> assistant prose answer with tools offered). Reasoning is removed from every assistant turn.
    """
    from ohara import qwen3_chat as Q

    if not rec.get("tools"):
        return None
    msgs = [dict(m) for m in rec["messages"]]
    lq = Q.last_query_index(msgs)
    if msgs[lq]["role"] != "user" or lq + 1 >= len(msgs) or msgs[lq + 1]["role"] != "assistant":
        return None
    end = lq + 1
    calls = msgs[end].get("tool_calls") or []
    kind = "parallel" if len(calls) > 1 else "call" if calls else "no_call"
    msgs = msgs[:end + 1]
    for i, m in enumerate(msgs):
        if m["role"] == "assistant":
            _, content = Q._split_reasoning(m)
            m.pop("reasoning_content", None)
            m["content"] = "" if (i == end and calls) else content
    if kind == "no_call" and not msgs[end]["content"].strip():
        return None
    return msgs, kind


def rerender_unit(task) -> dict:
    """Off-mode re-render of one tool-source unit's selected s1 records (same layout as prep.render_unit)."""
    from ohara import qwen3_chat as Q

    root, unit_name = Path(task["root"]), task["unit"]
    out = root / RENDER_DIR / unit_name.replace("/", "__")
    done = out.with_suffix(".done.json")
    if done.exists():
        return json.loads(done.read_text())
    plan = json.loads(Path(task["plan"]).read_text())
    unit = {u["name"]: u for u in json.loads((root / "units.json").read_text())}[unit_name]
    want = collections.defaultdict(list)
    for p in plan["records"]:
        if p["stage"] == "s1" and p["variant"] != "budget" and not p["replay_of"]:
            want[(p["row"], p["sub"])].append(p)
    tok = prep.hf_tokenizer(root)
    exact_path = root / "decontam" / "exact_hashes.json"
    exact = set(json.loads(exact_path.read_text())) if exact_path.exists() else set()
    ids_all, mask_all, meta = [], [], []
    stats = collections.Counter()
    for r, k, rec in prep.unit_records(root, unit, collections.Counter()):
        for p in want.get((r, k), [])[:1]:
            res = off_record(rec)
            if res is None:
                stats["no_off_form"] += 1
                continue
            msgs, kind = res
            try:
                ids, mask = Q.encode(tok, msgs, rec["tools"], reasoning="off", supervise="loop", eos=True,
                                     max_tokens=SHORT_MAX)
            except ValueError:
                stats["too_long"] += 1
                continue
            if sum(mask) == 0:
                stats["no_supervised"] += 1
                continue
            flags = ["exact_prompt"] if A.h64(A.norm_text(rec["prompt"])) in exact else []
            ids_all.append(np.asarray(ids, dtype="<u4"))
            mask_all.append(np.asarray(mask, dtype="u1"))
            meta.append({"id": p["id"], "source": p["source"], "stage": "s1", "group": p["group"], "n": len(ids),
                         "sup": int(sum(mask)), "tag": "off", "mode": "off", "kind": kind, "flags": flags,
                         "replay_of": ""})
            stats[kind] += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    ids = np.concatenate(ids_all) if ids_all else np.zeros(0, "<u4")
    mask = np.concatenate(mask_all) if mask_all else np.zeros(0, "u1")
    ids.tofile(out.with_suffix(".bin"))
    mask.tofile(out.with_suffix(".mask"))
    prep.write_json(out.with_suffix(".meta.json"), meta)
    evals_path = root / "decontam" / "eval_ngrams.npz"
    if evals_path.exists() and ids.size:
        from decontam import scan_shard

        sc = scan_shard(out.with_suffix(".bin"), prep._tables(root), prep._evalset(evals_path))
        np.savez(out.with_suffix(".scan.npz"), **sc)
    result = {"unit": unit_name, "conversations": len(meta), "tokens": int(ids.size), **stats}
    prep.write_json(done, result)
    return result


def _renders(directory: Path) -> list[Path]:
    return sorted(Path(str(p).removesuffix(".done.json")) for p in directory.glob("*.done.json"))


def off_candidates(root: Path, bad_groups) -> dict:
    """kind -> [(render, offset, n, meta)] of the re-rendered tool conversations; adds their decontam groups."""
    renders = _renders(root / RENDER_DIR)
    removed, _ = prep.decontam_removed(root, renders)
    items = collections.defaultdict(list)
    for r in renders:
        meta = json.loads(r.with_suffix(".meta.json").read_text())
        rem, off = removed.get(r.name, {}), 0
        for i, m in enumerate(meta):
            if m["flags"] or i in rem:
                bad_groups[m["source"]].add(m["group"])
            items[m["kind"]].append((r, off, m["n"], {k: m[k] for k in ("source", "group", "tag", "mode", "kind")}))
            off += m["n"]
    return items


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--tokens", type=float, default=6e8)
    ap.add_argument("--out", default="sft3")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    root = Path(args.root)
    t0 = time.time()

    units = {u["name"]: u for u in json.loads((root / "units.json").read_text())}
    tasks = []
    for plan in sorted((root / "plan").glob("*.json")):
        unit = plan.stem.replace("__", "/", 1)
        if unit in units and units[unit]["source"] in TOOL_OFF_SOURCES:
            tasks.append({"root": str(root), "unit": unit, "plan": str(plan)})
    print(f"re-render: {len(tasks)} tool units", flush=True)
    prep.run_pool(rerender_unit, tasks, args.workers, "sft3-render")
    print(f"re-render done in {time.time() - t0:.0f}s", flush=True)

    s1_weights = json.loads((root / "s1.json").read_text())["phases"][0]["weights"]
    code = {s: w for s, w in s1_weights.items() if s in S.BY_NAME and S.BY_NAME[s].domain == "code"}
    code_total = sum(code.values()) or 1.0
    targets = {
        "tools_off": {k: TOOLS_OFF_SHARE * args.tokens * w for k, w in KIND_SHARE.items()},
        "code": {s: CODE_SHARE * args.tokens * w / code_total for s, w in code.items()},
        "replay": {s: (1 - TOOLS_OFF_SHARE - CODE_SHARE) * args.tokens * w for s, w in s1_weights.items()},
    }
    candidates, bad_groups = P.load_candidates(root, _renders(root / "render"), set(s1_weights))
    off_items = off_candidates(root, bad_groups)
    print(f"candidates loaded in {time.time() - t0:.0f}s: off kinds { {k: len(v) for k, v in off_items.items()} }",
          flush=True)

    picker = P.Picker(candidates, bad_groups, salt="sft3")
    report = {"targets": targets, "available_off": {k: {"conversations": len(v), "tokens": int(sum(x[2] for x in v))}
                                                    for k, v in off_items.items()}, "streams": {}}
    weights = {}
    for stream, mix in targets.items():
        picked, carry = [], 0.0
        for source, budget in mix.items():
            if stream == "tools_off":
                got = picker.take(stream, source, budget + carry, items=off_items.get(source, []))
                # a parallel shortfall goes to single calls (never to no_call)
                carry = max(0.0, budget - sum(p[2] for p in got)) if source == "parallel" else 0.0
            else:
                got = picker.take(stream, source, budget)
            picked += got
        if not picked:
            continue
        n_rows = P.write_stream(root / args.out, stream, picked, picker.arrays, salt="sft3")
        tokens = sum(p[2] for p in picked)
        weights[stream] = tokens
        by = collections.Counter(p[3].get("kind", p[3]["source"]) if stream == "tools_off" else p[3]["source"]
                                 for p in picked)
        report["streams"][stream] = {"conversations": len(picked), "tokens": int(tokens), "rows": n_rows,
                                     "by_source": dict(by),
                                     "by_origin": dict(collections.Counter(p[3]["source"] for p in picked))}
        print(f"{stream}: {len(picked)} conversations, {tokens / 1e9:.3f}B tokens, {n_rows} rows", flush=True)
    P.write_manifest(root, args.out, args.tokens, weights, report, picker.log)
    print(f"wrote {root / (args.out + '.json')} in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
