"""lm-evaluation-harness adapter for ohara's HybridCED (or any model returning ``.logits``).

    lm = OharaLM(load_hf(path, device="cuda"), tokenizer, batch_tokens=65536, max_length=4096)
    lm_eval.simple_evaluate(model=lm, tasks=["hellaswag"])

Also registered as ``ohara`` for the lm_eval CLI: ``--model ohara --model_args path=<export>``.
Right padding is safe because the model is causal (n-gram hashes, sparse selection and routing
only look backwards). Batches are packed by padded token count (``batch_tokens``), requests
that share an input row (multiple-choice letters after one prompt) run once, and the LM head
is applied only at the scored positions. ``generate_until`` is batched greedy decoding without
a KV cache (the model has none): every step recomputes each row's prefix.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from lm_eval.api.model import TemplateLM
from lm_eval.api.registry import register_model
from lm_eval.utils import get_rolling_token_windows, make_disjoint_window
from torch import nn
from tqdm import tqdm


def document_separator(tokenizer):
    """The token training put between documents: Qwen3's ``<|endoftext|>`` (151643, W4's ``eos_id``),
    not its chat ``eos_token`` ``<|im_end|>`` (151645); other tokenizers: their EOS."""
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    token = convert("<|endoftext|>") if convert else None
    return token if isinstance(token, int) and token != getattr(tokenizer, "unk_token_id", None) \
        else tokenizer.eos_token_id


@register_model("ohara")
class OharaLM(TemplateLM):
    def __init__(self, model=None, tokenizer=None, *, path=None, batch_size=256, batch_tokens=65536,
                 max_length=4096, device="cuda", dtype=torch.bfloat16, max_gen_toks=256, head_chunk=4096, bucket=256):
        super().__init__()
        if model is None:
            from transformers import AutoTokenizer

            from ohara.pretrain.export import load_hf

            model = load_hf(path, device=device, dtype=dtype)
            tokenizer = AutoTokenizer.from_pretrained(path)
        self.model, self.tokenizer = model.eval(), tokenizer
        self.batch_size, self.batch_tokens = int(batch_size), int(batch_tokens)
        self.max_length, self.max_gen_toks, self.head_chunk = int(max_length), int(max_gen_toks), int(head_chunk)
        self.bucket = int(bucket)  # pad widths to a multiple: few distinct shapes for per-shape kernels
        self._device = next(model.parameters()).device
        self.autocast = self._device.type == "cuda"

    @property
    def eot_token_id(self):
        return document_separator(self.tokenizer)

    def tok_encode(self, string, add_special_tokens=False, **kwargs):
        return self.tokenizer.encode(string, add_special_tokens=False)

    def tok_decode(self, tokens):
        return self.tokenizer.decode(tokens)

    def _batches(self, lengths):
        """Consecutive index slices (input sorted longest first) within the row and token budgets."""
        start = 0
        while start < len(lengths):
            end = start + 1
            while (end < len(lengths) and end - start < self.batch_size
                   and (end + 1 - start) * self._width(lengths[start]) <= self.batch_tokens):
                end += 1
            yield start, end
            start = end

    def _width(self, length):
        return -(-length // self.bucket) * self.bucket

    @torch.no_grad()
    def _hidden(self, rows):
        """Final hidden states (or logits for models without ``lm_head``) of right-padded rows."""
        width = self._width(max(len(r) for r in rows))
        batch = torch.tensor([r + [self.eot_token_id] * (width - len(r)) for r in rows], device=self._device)
        head = getattr(self.model, "lm_head", None)
        if head is not None:
            self.model.lm_head = nn.Identity()
        try:
            with torch.autocast("cuda", torch.bfloat16, enabled=self.autocast):
                return self.model(batch).logits
        finally:
            if head is not None:
                self.model.lm_head = head

    @torch.no_grad()
    def _score(self, hidden, targets=None):
        """(log p(target) or None, argmax) per position of a (positions, hidden) block, in FP32,
        ``head_chunk`` positions at a time so full-vocabulary logits never pile up."""
        head = getattr(self.model, "lm_head", None)
        scores, best = [], []
        for k, chunk in enumerate(hidden.split(self.head_chunk)):
            if head is not None:
                with torch.autocast("cuda", torch.bfloat16, enabled=self.autocast):
                    chunk = head(chunk)
            logprobs = F.log_softmax(chunk.float(), -1)
            best.append(logprobs.argmax(-1))
            if targets is not None:
                target = targets[k * self.head_chunk:(k + 1) * self.head_chunk]
                scores.append(logprobs.gather(-1, target[:, None])[:, 0])
        return (torch.cat(scores) if scores else None), torch.cat(best)

    def _loglikelihood_tokens(self, requests, disable_tqdm=False):
        rows, spans = {}, []
        for i, (_, context, continuation) in enumerate(requests):
            full = (context + continuation)[-(self.max_length + 1):]
            spans.append((len(full) - 1 - len(continuation), continuation))
            rows.setdefault(tuple(full[:-1]), []).append(i)
        order = sorted(rows, key=len, reverse=True)
        results = [None] * len(requests)
        progress = tqdm(total=len(requests), disable=disable_tqdm)
        for start, end in self._batches([len(r) for r in order]):
            batch = order[start:end]
            hidden = self._hidden([list(r) for r in batch])
            where, targets, owner, members = [], [], [], []
            for b, row in enumerate(batch):
                for i in rows[row]:
                    begin, continuation = spans[i]
                    where += [(b, begin + j) for j in range(len(continuation))]
                    targets += continuation
                    owner += [len(members)] * len(continuation)
                    members.append(i)
            index = torch.tensor(where, device=hidden.device)
            target = torch.tensor(targets, device=hidden.device)
            token, best = self._score(hidden[index[:, 0], index[:, 1]], target)
            owner = torch.tensor(owner, device=hidden.device)
            token, miss = token.double(), (best != target).double()
            score = torch.zeros(len(members), dtype=torch.float64, device=hidden.device).index_add_(0, owner, token)
            misses = torch.zeros_like(score).index_add_(0, owner, miss)
            for k, (s, m) in enumerate(zip(score.tolist(), misses.tolist())):
                i = members[k]
                results[i] = (s, m == 0)
                if requests[i][0] is not None:
                    self.cache_hook.add_partial("loglikelihood", requests[i][0], results[i])
            progress.update(len(members))
        progress.close()
        return results

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        scores = []
        for request in tqdm(requests, disable=disable_tqdm):
            windows = [make_disjoint_window(w) for w in get_rolling_token_windows(
                token_list=self.tok_encode(request.args[0]), prefix_token=self.prefix_token_id,
                max_seq_len=self.max_length, context_len=1)]
            pieces = self._loglikelihood_tokens([(None, c, t) for c, t in windows], disable_tqdm=True)
            scores.append(sum(score for score, _ in pieces))
        return scores

    @torch.no_grad()
    def generate_until(self, requests, disable_tqdm=False):
        """Batched greedy decoding; a row leaves the batch at EOS, a stop string or its token budget."""
        eot_text = self.tok_decode([self.eot_token_id])
        items = []
        for i, request in enumerate(requests):
            context, kwargs = request.args
            until = kwargs.get("until") or [eot_text]
            until = [until] if isinstance(until, str) else list(until)
            budget = int(kwargs.get("max_gen_toks", self.max_gen_toks))
            tokens = self.tok_encode(context)[-(self.max_length - budget):] or [self.prefix_token_id]
            items.append((i, tokens, until, budget))
        items.sort(key=lambda item: -(len(item[1]) + item[3]))
        outputs = [None] * len(requests)
        progress = tqdm(total=len(requests), disable=disable_tqdm)
        for start, end in self._batches([len(t) + b for _, t, _, b in items]):
            active = [(i, tokens, [], until, budget) for i, tokens, until, budget in items[start:end]]
            while active:
                hidden = self._hidden([tokens + generated for _, tokens, generated, _, _ in active])
                last = torch.tensor([len(t) + len(g) - 1 for _, t, g, _, _ in active], device=hidden.device)
                next_tokens = self._score(hidden[torch.arange(len(active), device=hidden.device), last])[1]
                still = []
                for (i, tokens, generated, until, budget), token in zip(active, next_tokens.tolist()):
                    done = token == self.eot_token_id
                    if not done:
                        generated.append(token)
                    text = self.tok_decode(generated)
                    done = done or len(generated) >= budget or any(stop in text for stop in until)
                    if not done:
                        still.append((i, tokens, generated, until, budget))
                        continue
                    for stop in until:
                        text = text.split(stop)[0]
                    outputs[i] = text
                    self.cache_hook.add_partial("generate_until", requests[i].args, text)
                    progress.update(1)
                active = still
        progress.close()
        return outputs
