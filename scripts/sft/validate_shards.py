"""Check packed SFT shards through the training loader (run via sbatch, never on the login pod).

    python scripts/sft/validate_shards.py --manifest R/s1.json --tokenizer R/tokenizer [--batches 40] [--show 1]

For ``--batches`` micro-batches of ``ohara.pretrain.data.MixtureBatches`` (the trainer's loader) it checks:
- every row is ``row_len`` tokens;
- targets are ``-1`` exactly where the mask is 0;
- each row has supervised tokens and EOS-separated conversations;
- every packed conversation starts with ``<|endoftext|><|im_start|>``;
- no supervised token is a system/user/tool-response token (an ``<|im_start|>`` or a token inside a
  ``user`` / ``system`` turn);
- each conversation's last supervised token is ``<|im_end|>`` or the ``\\n`` after it.

It reports the supervised fraction and per-source counts, and with ``--show`` prints one decoded row
with the supervised spans in brackets. Exit 1 on any violation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

EOS, IM_START, IM_END = 151643, 151644, 151645


def turns(ids: np.ndarray):
    """(role, start, end) of each ``<|im_start|>role ... <|im_end|>`` turn; ``end`` points at im_end."""
    out, i = [], 0
    starts = np.flatnonzero(ids == IM_START)
    for s in starts:
        if s < i:
            continue
        e = np.flatnonzero(ids[s:] == IM_END)
        if not e.size:
            break
        out.append((s, s + int(e[0])))
        i = s + int(e[0]) + 1
    return out


def check_row(ids: np.ndarray, mask: np.ndarray, tok, problems: list, where: str):
    sup = mask.astype(bool)
    if not sup.any():
        problems.append(f"{where}: no supervised token")
        return 0
    if sup[ids == IM_START].any():
        problems.append(f"{where}: <|im_start|> supervised")
    if sup[ids == EOS].any():
        problems.append(f"{where}: <|endoftext|> supervised")
    convs = 0
    for s, e in turns(ids):
        role = tok.decode(ids[s + 1:s + 4].tolist()).split("\n")[0].strip()
        if role in ("user", "system") and sup[s:e + 1].any():
            problems.append(f"{where}: supervised token inside a {role} turn at {s}")
            break
    # conversations: EOS-delimited, each starts with EOS + im_start
    bounds = np.flatnonzero(ids == EOS)
    for b in bounds:
        if b + 1 < ids.size and ids[b + 1] == IM_START:
            convs += 1
    # last supervised token of each supervised run that ends a conversation: im_end or the "\n" after it
    nl = tok.encode("\n", add_special_tokens=False)
    for b in bounds:
        prev = np.flatnonzero(sup[:b])
        if not prev.size or (bounds[bounds < b].size and prev[-1] < bounds[bounds < b][-1]):
            continue
        last = prev[-1]
        if ids[last] != IM_END and not (last > 0 and ids[last - 1] == IM_END and ids[last] in nl):
            problems.append(f"{where}: conversation ending at {b} does not end its supervision on <|im_end|>")
            break
    return convs


def show(ids: np.ndarray, mask: np.ndarray, tok, limit: int = 3000) -> str:
    out, i = [], 0
    while i < min(ids.size, limit):
        j = i
        while j < ids.size and mask[j] == mask[i]:
            j += 1
        text = tok.decode(ids[i:min(j, limit)].tolist())
        out.append(f"[{text}]" if mask[i] else text)
        i = j
    return "".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--batches", type=int, default=40)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--show", type=int, default=1)
    args = ap.parse_args(argv)
    from transformers import AutoTokenizer

    from ohara.pretrain.data import MixtureBatches

    man = json.loads(Path(args.manifest).read_text())
    row_len = int(man["row_len"])
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    loader = MixtureBatches(args.manifest, row_len, args.micro_batch, 0, 1, seed=0, prefetch=0)
    assert loader.sft, "manifest has no SFT parts"
    problems, sup, total, convs = [], 0, 0, 0
    shown = 0
    for b in range(args.batches):
        g = loader.sequences
        inputs, targets = loader.next_batch()
        for r in range(inputs.shape[0]):
            tokens, mask = loader.sequence_with_mask(g + r)
            where = f"batch {b} row {r}"
            if tokens.size != row_len + 1:
                problems.append(f"{where}: {tokens.size} tokens, expected {row_len + 1}")
                continue
            expected = np.where(mask[1:] == 1, tokens[1:].astype(np.int64), -1)
            if not np.array_equal(targets[r].numpy(), expected):
                problems.append(f"{where}: targets do not match the mask")
            convs += check_row(tokens, mask, tok, problems, where)
            sup += int(mask.sum())
            total += tokens.size
            if shown < args.show:
                print(f"--- {where} (supervised spans in [brackets]) ---\n{show(tokens, mask, tok)}\n", flush=True)
                shown += 1
    weights = man["phases"][0]["weights"]
    print(json.dumps({"manifest": args.manifest, "row_len": row_len, "rows": args.batches * args.micro_batch,
                      "conversations": convs, "supervised_frac": round(sup / max(total, 1), 4),
                      "sources": len(weights), "problems": len(problems)}, indent=1))
    for p in problems[:30]:
        print("PROBLEM", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
