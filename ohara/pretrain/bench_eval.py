"""In-trainer benchmark evals: multiple-choice log-likelihood tasks every N steps, data-parallel.

    bench = BenchEval(cfg.bench, mesh, seq_len)                  # once, at startup (CPU work)
    metrics = bench.run(run, autocast)                           # {"bench/<task>/acc", ...}

The port of Levanter's ``eval_harness_steps`` hook (``levanter/main/train_lm.py``) for the
cheap, cached part of Marin's CORE suite (``scripts/eval/suites.py``). Prompts, few-shot
formatting, tokenization and metrics follow lm-evaluation-harness's task configs, without
importing it:

- request ``(context, continuation)``: ``context`` = few-shot examples joined by ``"\\n\\n"``
  then the question; ``continuation`` = ``" " + choice``. Trailing context whitespace moves to
  the continuation; the continuation's tokens are ``encode(context + continuation)`` minus
  ``encode(context)`` (lm-eval's ``_encode_pair``). Sequences longer than ``seq_len`` lose
  tokens on the left.
- ``acc``: argmax of the summed continuation log-probabilities; ``acc_norm``: argmax of the sum
  divided by the choice's character length. Greedy tasks (LAMBADA): ``acc`` = every
  continuation token is the argmax, plus ``ppl`` = exp(-mean summed log-prob).
- few-shot examples come from the task's training split, drawn per example from a seed of
  (task, example index): stable for any world size, but not lm-eval's sequential sampler, so a
  few-shot score can differ from the offline harness by sampling noise. 0-shot prompts match.

Data: the Arrow files lm-eval's ``datasets`` cache holds under ``<cache_dir>/hf/datasets``
(``scripts/eval/fetch.py``), read with pyarrow; no network. Startup: every rank reads the
(capped) examples, splits them over the data ranks by size, and tokenizes only its own share.
Tasks that fail to load or tokenize on any rank are disabled on every rank (one ``MIN``
all-reduce), so all ranks always run the same forwards.

Each pass: gathered weights (step sharding), eager under ``force_eager`` + ``no_grad`` + eval
mode, RNG state restored afterwards. Rows (one per distinct input) are right-padded to a
multiple of ``bucket`` tokens and batched by width into at most ``batch_tokens`` tokens; every
rank runs the same number of forwards (n-gram tables and EP exchange rows inside the forward),
padding with a one-row batch. The LM head runs only on the scored positions. Counts are
all-reduced once over the data group.
"""

from __future__ import annotations

import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist

DEFAULT_CACHE = "/data/users/shubham/ohara-ar/eval_cache"
HEAD_CHUNK = 1024  # scored positions per LM-head chunk (FP32 log-softmax over the vocabulary)


# -- task definitions (lm-eval task YAMLs, as of lm-eval 0.4) -----------------------------------


@dataclass
class Doc:
    """One example: ``texts`` is the shared context, or one context per choice (partial
    evaluation: WinoGrande, WSC); ``choices`` the continuations (one shared target for partial
    evaluation). ``norm_lengths``: characters per choice for ``acc_norm``."""

    texts: list
    choices: list
    gold: int
    norm_lengths: list = field(default_factory=list)

    @property
    def size(self):
        return max(len(self.texts), len(self.choices))

    def request(self, i):
        text = self.texts[i if len(self.texts) > 1 else 0]
        choice = self.choices[i if len(self.choices) > 1 else 0]
        return text, choice


@dataclass(frozen=True)
class TaskSpec:
    dataset: str  # HF id, e.g. "allenai/ai2_arc"
    config: str | None  # dataset config (cache directory); None = "default"
    split: str  # the split lm-eval scores
    fewshot_split: str | None  # where few-shot examples come from
    doc: object  # row -> Doc | None
    shots: int  # Marin's shot count (scripts/eval/suites.py CORE / MMLU)
    norm: bool = True  # report acc_norm
    greedy: bool = False  # loglikelihood task: acc = greedy match, plus perplexity
    files: object = None  # (cache_root) -> list of Arrow-file lists, for multi-config sets
    description: object = None  # row -> prefix before the few-shot examples
    first_n: bool = False  # few-shot = the first k rows of fewshot_split (MMLU's sampler)


def _preprocess_hellaswag(text):
    text = text.strip().replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    return text.replace("  ", " ")


def _mc(text, choices, gold, norm=None):
    return Doc([text], [str(c) for c in choices], int(gold), [float(len(c)) for c in (norm or choices)])


def _arc(row):
    labels = list(row["choices"]["label"])
    return _mc(f"Question: {row['question']}\nAnswer:", row["choices"]["text"], labels.index(row["answerKey"]))


def _hellaswag(row):
    if str(row["label"]) == "":
        return None
    context = row["ctx_a"] + " " + row["ctx_b"].capitalize()
    return _mc(_preprocess_hellaswag(row["activity_label"] + ": " + context),
               [_preprocess_hellaswag(e) for e in row["endings"]], int(row["label"]))


def _piqa(row):
    if int(row["label"]) < 0:
        return None
    return _mc(f"Question: {row['goal']}\nAnswer:", [row["sol1"], row["sol2"]], row["label"])


def _winogrande(row):
    sentence = row["sentence"]
    cut = sentence.index("_")
    contexts = [sentence[:cut] + option for option in (row["option1"], row["option2"])]
    return Doc(contexts, [sentence[cut + 1:].strip()], {"1": 0, "2": 1}[row["answer"]])


def _boolq(row):
    return _mc(f"{row['passage']}\nQuestion: {row['question']}?\nAnswer:", ["no", "yes"], row["label"])


def _copa(row):
    connector = {"cause": "because", "effect": "therefore"}[row["question"]]

    def choice(text):
        return " " + text[0].lower() + text[1:]

    return _mc(row["premise"].strip()[:-1] + f" {connector}", [choice(row["choice1"]), choice(row["choice2"])],
               row["label"])


def _commonsense_qa(row):
    text = row["choices"]["text"]
    prompt = (f"Question: {row['question'].strip()}\nA. {text[0]}\nB. {text[1]}\nC. {text[2]}\nD. {text[3]}\n"
              f"E. {text[4]}\nAnswer:")
    return _mc(prompt, list("ABCDE"), "ABCDE".index(row["answerKey"]))


def _openbookqa(row):
    labels = list(row["choices"]["label"])
    return _mc(row["question_stem"], row["choices"]["text"], labels.index(row["answerKey"].lstrip()))


_UPPER_PRONOUNS = ["A", "An", "The", "She", "He", "It", "They", "My", "His", "Her", "Their"]


def _wsc273(row):
    text = row["text"].replace("  ", " ")
    options = []
    for option in row["options"]:
        if row["pronoun"].lower() in ("my", "his", "her", "our", "their"):
            option += "'s"
        pronoun = option.split()[0]
        if text[row["pronoun_loc"] - 2] != "." and pronoun in _UPPER_PRONOUNS:
            option = option.replace(pronoun, pronoun.lower())
        options.append(option)
    template = text[:row["pronoun_loc"]]
    return Doc([template + options[0], template + options[1]], [text[row["pronoun_loc"] + len(row["pronoun"]):]],
               int(row["label"]))


def _lambada(row):
    words = row["text"].split(" ")
    return Doc([" ".join(words[:-1])], [words[-1]], 0)


def _mmlu(row):
    c = row["choices"]
    prompt = f"{row['question'].strip()}\nA. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\nAnswer:"
    return _mc(prompt, list("ABCD"), row["answer"])


def _mmlu_cloze(row):
    """OLMES-style cloze MMLU (not Marin's): the answer text is scored, so it moves early."""
    return _mc(f"Question: {row['question'].strip()}\nAnswer:", row["choices"], row["answer"])


def _mmlu_description(row):
    return f"The following are multiple choice questions (with answers) about {row['subject'].replace('_', ' ')}.\n\n"


def _mmlu_files(root):
    """One list of Arrow files per MMLU subject (lm-eval's 57 ``mmlu_<subject>`` tasks)."""
    base = Path(root) / "cais___mmlu"
    return sorted(p.name for p in base.iterdir() if p.is_dir() and p.name != "all") if base.is_dir() else []


TASKS = {
    "hellaswag": TaskSpec("Rowan/hellaswag", None, "validation", "train", _hellaswag, 0),
    "arc_easy": TaskSpec("allenai/ai2_arc", "ARC-Easy", "test", "train", _arc, 10),
    "arc_challenge": TaskSpec("allenai/ai2_arc", "ARC-Challenge", "test", "train", _arc, 10),
    "piqa": TaskSpec("baber/piqa", None, "validation", "train", _piqa, 10),
    "winogrande": TaskSpec("allenai/winogrande", "winogrande_xl", "validation", "train", _winogrande, 0, norm=False),
    "boolq": TaskSpec("aps/super_glue", "boolq", "validation", "train", _boolq, 10, norm=False),
    "copa": TaskSpec("aps/super_glue", "copa", "validation", "train", _copa, 0, norm=False),
    "commonsense_qa": TaskSpec("tau/commonsense_qa", None, "validation", "train", _commonsense_qa, 10, norm=False),
    "openbookqa": TaskSpec("allenai/openbookqa", "main", "test", "train", _openbookqa, 0),
    "wsc273": TaskSpec("lighteval/winograd_wsc", "wsc273", "test", None, _wsc273, 0, norm=False),
    "lambada_openai": TaskSpec("EleutherAI/lambada_openai", "default", "test", None, _lambada, 0, norm=False,
                               greedy=True),
    "mmlu": TaskSpec("cais/mmlu", "*", "test", "dev", _mmlu, 0, norm=False, files=_mmlu_files,
                     description=_mmlu_description, first_n=True),
    "mmlu_cloze": TaskSpec("cais/mmlu", "*", "test", "dev", _mmlu_cloze, 0, files=_mmlu_files, first_n=True),
}
# Default: cheap, cached CORE multiple-choice tasks at Marin's CORE shots, plus cloze MMLU
# (rises above chance much earlier than the letter form). Also available: copa, commonsense_qa,
# openbookqa, wsc273, lambada_openai, mmlu (Marin's 0-shot letter form), "hellaswag:10".
DEFAULT_TASKS = ("hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande", "boolq", "mmlu_cloze")


def parse_task(entry):
    """``"arc_easy"`` (Marin's shots) or ``"arc_easy:0"`` -> (name, shots, alias)."""
    name, _, shots = str(entry).partition(":")
    if name not in TASKS:
        raise KeyError(f"unknown bench task {name!r}; known: {sorted(TASKS)}")
    shots = TASKS[name].shots if shots == "" else int(shots)
    return name, shots, f"{name}_{shots}shot"


# -- data ---------------------------------------------------------------------------------------


def arrow_files(root, dataset, config, split):
    """``<root>/<org>___<name>/<config>/<version>/<hash>/<builder>-<split>[-0000k-of-0000n].arrow``."""
    base = Path(root) / dataset.replace("/", "___") / (config or "default")
    files = []
    for version in sorted(base.glob("*/*")):
        found = sorted(p for p in version.glob(f"*-{split}*.arrow")
                       if re.search(rf"-{split}(-\d+-of-\d+)?\.arrow$", p.name))
        if found:
            files = found  # the newest hash directory wins
    return files


def read_rows(files):
    import pyarrow as pa

    rows = []
    for path in files:
        with pa.memory_map(str(path)) as source:
            try:
                table = pa.ipc.open_stream(source).read_all()
            except pa.ArrowInvalid:
                table = pa.ipc.open_file(source).read_all()
        rows += table.to_pylist()
    return rows


def load_split(root, spec, split):
    """Rows of ``split``; MMLU-like tasks concatenate every subject (each row keeps ``subject``)."""
    if split is None:
        return []
    if spec.files is None:
        files = arrow_files(root, spec.dataset, spec.config, split)
        if not files:
            raise FileNotFoundError(f"no {split} Arrow files for {spec.dataset}/{spec.config} under {root}")
        return read_rows(files)
    rows, subjects = [], spec.files(root)
    if not subjects:
        raise FileNotFoundError(f"no {spec.dataset} subjects under {root}")
    for subject in subjects:
        files = arrow_files(root, spec.dataset, subject, split)
        if not files:
            raise FileNotFoundError(f"no {split} Arrow files for {spec.dataset}/{subject}")
        rows += [{**row, "subject": row.get("subject") or subject} for row in read_rows(files)]
    return rows


@dataclass
class Example:
    task: int
    index: int
    requests: list  # [(context, continuation)]
    gold: int
    norm_lengths: list

    @property
    def cost(self):
        return sum(len(c) + len(t) for c, t in self.requests)


def build_examples(task_index, name, shots, rows, fewshot_rows, spec, cap, seed):
    """Up to ``cap`` examples (a fixed random subset when capped), lm-eval formatting."""
    docs = [(i, d) for i, d in ((i, spec.doc(r)) for i, r in enumerate(rows)) if d is not None]
    if cap and len(docs) > cap:
        docs = sorted(random.Random(f"{seed}:{name}").sample(docs, cap), key=lambda x: x[0])
    pool = [(r, d) for r, d in ((r, spec.doc(r)) for r in fewshot_rows) if d is not None] if shots else []
    if shots and not pool:
        raise ValueError(f"{name}: {shots}-shot needs few-shot rows ({spec.fewshot_split})")
    examples = []
    for i, doc in docs:
        row = rows[i]
        prefix = spec.description(row) if spec.description else ""
        if shots:
            if spec.first_n:  # MMLU: the subject's first k dev rows
                shots_ = [d for r, d in pool if r.get("subject") == row.get("subject")][:shots]
            else:
                shots_ = [d for _, d in random.Random(f"{seed}:{name}:{i}").sample(pool, min(shots, len(pool)))]
            rendered = []
            for s in shots_:
                text, choice = s.request(s.gold)
                rendered.append(f"{text} {choice}")
            prefix += "\n\n".join(rendered) + "\n\n"
        requests = []
        for k in range(doc.size):
            text, choice = doc.request(k)
            requests.append((prefix + text, " " + choice))
        examples.append(Example(task_index, i, requests, doc.gold, doc.norm_lengths))
    return examples


def shard(examples, rank, world):
    """Largest first, dealt boustrophedon (0..W-1, W-1..0): similar work on every rank."""
    order = sorted(range(len(examples)), key=lambda i: (-examples[i].cost, examples[i].task, examples[i].index))
    mine = []
    for position, i in enumerate(order):
        lap, offset = divmod(position, world)
        if (offset if lap % 2 == 0 else world - 1 - offset) == rank:
            mine.append(examples[i])
    return mine


def encode_pairs(encode, requests, pad_id):
    """lm-eval ``_encode_pair`` for many requests: ``encode(list[str]) -> list[list[int]]``."""
    split = []
    for context, continuation in requests:
        spaces = len(context) - len(context.rstrip())
        if spaces:
            context, continuation = context[:-spaces], context[-spaces:] + continuation
        split.append((context, continuation))
    texts = list(dict.fromkeys(t for c, x in split if c for t in (c, c + x)))
    tokens = dict(zip(texts, encode(texts))) if texts else {}
    out = []
    for context, continuation in split:
        if not context:
            out.append(([pad_id], encode([continuation])[0]))
            continue
        head = tokens[context]
        out.append((head, tokens[context + continuation][len(head):]))
    return out


# -- batches ------------------------------------------------------------------------------------


@dataclass
class Batch:
    tokens: torch.Tensor  # (rows, width) int64
    rows: torch.Tensor  # (scored,) row of each scored position
    positions: torch.Tensor  # (scored,) position whose logits predict the target
    targets: torch.Tensor  # (scored,)
    owners: torch.Tensor  # (scored,) request slot


def plan_batches(pairs, max_len, bucket, batch_tokens, pad_id):
    """Distinct input rows (requests sharing an input run once), widest first, grouped by
    padded width; the last batch of a width has a power-of-two row count."""
    rows = {}
    for slot, (context, continuation) in enumerate(pairs):
        continuation = continuation[-max_len:] or [pad_id]
        full = (context + continuation)[-(max_len + 1):]
        start = len(full) - 1 - len(continuation)  # logits at start + j predict continuation[j]
        rows.setdefault(tuple(full[:-1]), []).append((slot, start, continuation))
    order = sorted(rows, key=len, reverse=True)
    by_width = {}
    for row in order:
        width = min(-(-len(row) // bucket) * bucket, max_len)
        by_width.setdefault(width, []).append(row)
    batches = []
    for width, group in by_width.items():
        per_batch = max(1, batch_tokens // width)
        for begin in range(0, len(group), per_batch):
            chunk = group[begin:begin + per_batch]
            count = min(per_batch, 1 << (len(chunk) - 1).bit_length())
            tokens = torch.full((count, width), pad_id, dtype=torch.long)
            where, targets, owners = [], [], []
            for r, row in enumerate(chunk):
                tokens[r, :len(row)] = torch.tensor(row, dtype=torch.long)
                for slot, start, continuation in rows[row]:
                    where += [(r, start + j) for j in range(len(continuation))]
                    targets += continuation
                    owners += [slot] * len(continuation)
            where = torch.tensor(where, dtype=torch.long).view(-1, 2)
            batches.append(Batch(tokens, where[:, 0].clone(), where[:, 1].clone(),
                                 torch.tensor(targets, dtype=torch.long), torch.tensor(owners, dtype=torch.long)))
    return batches


def dummy_batch(width, pad_id):
    empty = torch.zeros(0, dtype=torch.long)
    return Batch(torch.full((1, width), pad_id, dtype=torch.long), empty, empty, empty, empty)


class HeadScorer:
    """Replaces ``lm_head.forward`` for one call: the head (and its hooks) runs only on the scored
    positions, ``HEAD_CHUNK`` at a time; returns (scored, 2): log p(target), target == argmax."""

    def __init__(self, head):
        self.head, self.forward = head, head.forward

    def __call__(self, batch, device):
        rows, positions = batch.rows.to(device), batch.positions.to(device)
        targets = batch.targets.to(device)

        def scored(hidden):
            picked = hidden[rows, positions]
            out = []
            for k, chunk in enumerate(picked.split(HEAD_CHUNK)):
                logits = self.forward(chunk).float()
                target = targets[k * HEAD_CHUNK:(k + 1) * HEAD_CHUNK]
                logprob = logits.log_softmax(-1).gather(-1, target[:, None])[:, 0]
                out.append(torch.stack([logprob, (logits.argmax(-1) == target).float()], -1))
            return torch.cat(out) if out else picked.new_zeros((0, 2), dtype=torch.float32)

        return scored


# -- the hook -----------------------------------------------------------------------------------


def _log(message):
    print(f"[bench] {message}", file=sys.stderr, flush=True)


class BenchEval:
    """``cfg``: ``config.BenchSection``. ``tasks`` / ``encode`` / ``pad_id`` replace the cached
    datasets and the tokenizer (tests): ``tasks`` is ``[(alias, TaskSpec-like, [Example])]``."""

    def __init__(self, cfg, mesh, seq_len, tasks=None, encode=None, pad_id=None):
        started = time.perf_counter()
        self.cfg, self.mesh, self.seq_len = cfg, mesh, int(seq_len)
        self.enabled, self.error = True, None
        self.device = mesh.device
        self.world_group = getattr(mesh, "world_group", None) if dist.is_initialized() else None
        if mesh.dims.tp > 1 or mesh.dims.cp > 1:
            # Eval rows are not sharded over TP/CP ranks: decided from the config, so every rank agrees.
            self._disable(f"tp={mesh.dims.tp}, cp={mesh.dims.cp} not supported; bench evals off")
            return
        rank, world = mesh.batch_rank, mesh.dims.batch
        if encode is None:
            try:
                encode, pad_id = self._tokenizer()
            except Exception as error:  # noqa: BLE001 - every task off; the collectives below still run
                _log(f"rank {mesh.rank}: tokenizer unavailable: {type(error).__name__}: {error}")
                pad_id = 0
        self.pad_id = pad_id
        if tasks is None:
            tasks = self._load_tasks(skip=encode is None)
        self.names = [alias for alias, _, _ in tasks]
        self.specs = [spec for _, spec, _ in tasks]
        ok = torch.tensor([examples is not None for _, _, examples in tasks], dtype=torch.float32)
        everything = [e for _, _, examples in tasks if examples for e in examples]
        mine = shard(everything, rank, world)
        pairs, owners = [], []
        for t in range(len(tasks)):
            if not ok[t] or encode is None:
                ok[t] = 0
                continue
            requests = [(e, r) for e in mine if e.task == t for r in e.requests]
            try:
                pairs += encode_pairs(encode, [r for _, r in requests], pad_id)
                owners += [e for e, _ in requests]
            except Exception as error:  # noqa: BLE001 - logged, task disabled everywhere
                _log(f"rank {mesh.rank}: tokenizing {self.names[t]} failed: {type(error).__name__}: {error}")
                ok[t] = 0
                pairs, owners = pairs[:len(owners)], owners
        ok = self._agree(ok, dist.ReduceOp.MIN)
        for t, name in enumerate(self.names):
            if not ok[t] and mesh.is_main:
                _log(f"task {name} disabled (missing or unreadable on some rank)")
        self.active = [bool(v) for v in ok.tolist()]
        keep = [i for i, e in enumerate(owners) if self.active[e.task]]
        pairs, owners = [pairs[i] for i in keep], [owners[i] for i in keep]
        self.examples = [e for e in mine if self.active[e.task]]
        slot_of = {}
        for slot, e in enumerate(owners):
            slot_of.setdefault(id(e), []).append(slot)
        self.slots = [slot_of.get(id(e), []) for e in self.examples]
        self.continuation_tokens = [len(c) for _, c in pairs]
        self.batches = plan_batches(pairs, self.seq_len, cfg.bucket, cfg.batch_tokens, pad_id)
        count = self._agree(torch.tensor([float(len(self.batches))]), dist.ReduceOp.MAX)
        self.batches += [dummy_batch(min(cfg.bucket, self.seq_len), pad_id)
                         for _ in range(int(count.item()) - len(self.batches))]
        if not any(self.active):
            self._disable("no task available")
        tokens = sum(b.tokens.numel() for b in self.batches)
        self.summary = {"tasks": [n for n, a in zip(self.names, self.active) if a], "examples_local": len(self.examples),
                        "batches": len(self.batches), "padded_tokens_local": tokens,
                        "setup_s": round(time.perf_counter() - started, 1)}
        if mesh.is_main:
            _log(f"ready: {self.summary}")

    # -- setup helpers --

    def _disable(self, reason):
        self.enabled, self.error = False, reason
        if self.mesh.is_main:
            _log(reason)

    def _agree(self, values, op):
        if self.world_group is None or dist.get_world_size(self.world_group) == 1:
            return values
        values = values.to(self.device)
        dist.all_reduce(values, op=op, group=self.world_group)
        return values.cpu()

    def _cache(self):
        return Path(self.cfg.cache_dir or os.environ.get("OHARA_EVAL_CACHE", DEFAULT_CACHE))

    def _tokenizer(self):
        from transformers import AutoTokenizer

        hub = self._cache() / "hf" / "hub"
        try:  # the eval cache's copy: no network from every rank
            tokenizer = AutoTokenizer.from_pretrained(self.cfg.tokenizer, cache_dir=str(hub), local_files_only=True)
        except Exception:  # noqa: BLE001 - fall back to the job's HF_HOME
            tokenizer = AutoTokenizer.from_pretrained(self.cfg.tokenizer)
        token = tokenizer.convert_tokens_to_ids("<|endoftext|>")  # training's document separator
        if not isinstance(token, int) or token == tokenizer.unk_token_id:
            token = tokenizer.eos_token_id

        def encode(texts):
            return tokenizer(list(texts), add_special_tokens=False)["input_ids"]

        return encode, token

    def _load_tasks(self, skip=False):
        """Each task's capped examples on every rank, or None (logged) if it cannot be built."""
        root = self._cache() / "hf" / "datasets"
        tasks = []
        for entry in self.cfg.tasks:
            try:
                name, shots, alias = parse_task(entry)
            except (KeyError, ValueError) as error:
                if self.mesh.is_main:
                    _log(f"skip {entry!r}: {error}")
                continue
            spec = TASKS[name]
            if skip:
                tasks.append((alias, spec, None))
                continue
            try:
                rows = load_split(root, spec, spec.split)
                fewshot = load_split(root, spec, spec.fewshot_split) if shots else []
                examples = build_examples(len(tasks), name, shots, rows, fewshot, spec, self.cfg.max_examples,
                                          self.cfg.seed)
            except Exception as error:  # noqa: BLE001 - disable the task, keep training
                if self.mesh.is_main:
                    _log(f"task {alias} unavailable: {type(error).__name__}: {str(error)[:300]}")
                examples = None
            tasks.append((alias, spec, examples))
        return tasks

    # -- one pass --

    def due(self, step, milestones=()):
        if not self.enabled:
            return False
        return (self.cfg.every > 0 and step % self.cfg.every == 0) or (self.cfg.milestones and step in milestones)

    @torch.no_grad()
    def score(self, run, autocast):
        """(request slot -> summed log-prob, request slot -> all-greedy) for this rank's rows."""
        from ohara.kernels import attention as attention_kernels

        model, device = run.model, self.device
        head = model.lm_head
        scorer = HeadScorer(head)
        results, owners, failed = [], [], torch.zeros(1)
        devices = [device] if device.type == "cuda" else []
        model.eval()
        try:
            with torch.random.fork_rng(devices=devices):
                if run.step_sharded is not None:
                    run.step_sharded.gather()
                with torch.compiler.set_stance("force_eager"), autocast:
                    for batch in self.batches:
                        # Every rank stops together if one failed (a forward exchanges rows).
                        if self._agree(failed.clone(), dist.ReduceOp.MAX).item() > 0:
                            break
                        try:
                            attention_kernels.clear_plans()
                            head.forward = scorer(batch, device)
                            output = run.module(batch.tokens.to(device, non_blocking=True))
                            results.append(output.logits)
                            owners.append(batch.owners)
                        except Exception as error:  # noqa: BLE001 - reported below
                            failed[0] = 1
                            self.error = f"{type(error).__name__}: {str(error)[:300]}"
                            _log(f"rank {self.mesh.rank}: forward failed: {self.error}")
                        finally:
                            head.__dict__.pop("forward", None)
        finally:
            head.__dict__.pop("forward", None)
            if run.step_sharded is not None:
                run.step_sharded.release()
            attention_kernels.clear_plans()
            model.train()
        failed = self._agree(failed, dist.ReduceOp.MAX)
        if failed.item() > 0:
            return None
        slots = len(self.continuation_tokens)
        values = torch.cat(results).double().cpu() if results else torch.zeros(0, 2, dtype=torch.float64)
        owners = torch.cat(owners) if owners else torch.zeros(0, dtype=torch.long)
        logprob = torch.zeros(slots, dtype=torch.float64).index_add_(0, owners, values[:, 0])
        greedy = torch.zeros(slots, dtype=torch.float64).index_add_(0, owners, values[:, 1])
        return logprob, greedy >= torch.tensor(self.continuation_tokens, dtype=torch.float64)

    def run(self, run, autocast):
        """One pass on every rank; ``{}`` when disabled. Never raises for data or forward errors."""
        if not self.enabled:
            return {}
        started = time.perf_counter()
        scored = self.score(run, autocast)
        if scored is None:
            self._disable(f"bench evals disabled after an error: {self.error}")
            return {}
        logprob, greedy = scored
        # Per task: correct, correct_norm, examples, summed log-prob of greedy tasks.
        sums = torch.zeros(len(self.names), 4, dtype=torch.float64)
        for example, slots in zip(self.examples, self.slots):
            if not slots:
                continue
            ll = logprob[slots]
            spec = self.specs[example.task]
            if spec.greedy:
                hit = float(bool(greedy[slots].all()))
                sums[example.task] += torch.tensor([hit, hit, 1.0, ll.sum().item()], dtype=torch.float64)
                continue
            norm = ll / torch.tensor(example.norm_lengths, dtype=torch.float64) if example.norm_lengths else ll
            sums[example.task] += torch.tensor([float(int(ll.argmax()) == example.gold),
                                                float(int(norm.argmax()) == example.gold), 1.0, 0.0],
                                               dtype=torch.float64)
        if self.mesh.dims.data > 1:
            sums = sums.to(self.device)
            dist.all_reduce(sums, group=self.mesh.data_group)
        metrics, accs, norms, preferred = {}, [], [], []
        for t, (name, spec) in enumerate(zip(self.names, self.specs)):
            correct, correct_norm, count, ll = sums[t].tolist()
            if not self.active[t] or count == 0:
                continue
            metrics[f"bench/{name}/acc"] = correct / count
            accs.append(correct / count)
            if spec.greedy:
                metrics[f"bench/{name}/ppl"] = math.exp(-ll / count)
            if spec.norm:
                metrics[f"bench/{name}/acc_norm"] = correct_norm / count
                norms.append(correct_norm / count)
            preferred.append(correct_norm / count if spec.norm else correct / count)
            metrics[f"bench/{name}/examples"] = count
        if accs:
            metrics["bench/macro/acc"] = sum(accs) / len(accs)
            metrics["bench/macro/preferred"] = sum(preferred) / len(preferred)  # acc_norm where reported
        if norms:
            metrics["bench/macro/acc_norm"] = sum(norms) / len(norms)
        metrics["time/bench_s"] = time.perf_counter() - started
        return metrics
