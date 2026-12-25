import asyncio
import json

import pytest

from ohara import qwen3_chat as qc
from ohara.opd.agent import tools as T
from ohara.opd.agent.episode import glue_text, run_episode
from ohara.opd.agent.sandbox import Sandbox
from ohara.opd.agent.tasks import Task
from ohara.opd.types import Completion


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except Exception:
        pytest.skip("Qwen3 tokenizer not cached")


class EchoTask(Task):
    """A shell task: reward 1 iff ``done.txt`` contains ``ok`` at submit time."""
    id, domain = "echo-1", "test"
    tools = [T.BASH, T.EDITOR, T.SUBMIT]

    def __init__(self, scratch):
        self.scratch = scratch

    def messages(self):
        return [{"role": "system", "content": "You are an agent."},
                {"role": "user", "content": "Write ok into done.txt, then submit."}]

    async def setup(self, scratch=None):
        return Sandbox.create(scratch=self.scratch, network=True)

    async def submission(self, sandbox, arguments):
        p = sandbox.cwd / "done.txt"
        return p.read_text() if p.exists() else ""

    async def grade(self, sandbox, submission):
        return float(submission.strip() == "ok"), {}


def tool_call(name, **args):
    return '<tool_call>\n{"name": "' + name + '", "arguments": ' + json.dumps(args) + "}\n</tool_call>"


class Scripted:
    """Fake engine: returns the scripted texts as canonical token ids + ``<|im_end|>``; records prompts."""

    def __init__(self, tokenizer, texts, finish="stop"):
        self.tok, self.texts, self.finish, self.prompts = tokenizer, list(texts), finish, []

    async def __call__(self, prompt_ids, *, max_tokens):
        self.prompts.append(list(prompt_ids))
        ids = self.tok(self.texts.pop(0), add_special_tokens=False)["input_ids"]
        if self.finish == "stop" and len(ids) < max_tokens:
            ids = ids + [qc.IM_END]
            return Completion(ids, [-0.5] * len(ids), "stop")
        ids = ids[:max_tokens]
        return Completion(ids, [-0.5] * len(ids), "length")


def think(r, body):
    return f"<think>\n{r}\n</think>\n\n{body}"


def episode(tokenizer, tmp_path, texts, **kw):
    gen = Scripted(tokenizer, texts)
    sample = asyncio.run(run_episode(EchoTask(tmp_path), gen, tokenizer, **kw))
    return sample, gen


def check_invariants(sample, gen, tokenizer):
    assert len(sample.tokens) == len(sample.mask) == len(sample.logprobs)
    assert not any(sample.mask[:sample.prompt_len])
    # Append-only: each generate call saw a prefix of the final sequence.
    for p in gen.prompts:
        assert sample.tokens[:len(p)] == p
    for m, lp in zip(sample.mask, sample.logprobs):
        assert (lp == -0.5) if m else (lp == 0.0)
    prompt = qc.generation_prompt(sample.messages, sample.tools, reasoning=sample.reasoning)
    assert sample.tokens[:sample.prompt_len] == tokenizer(prompt, add_special_tokens=False)["input_ids"]


def test_thinking_mode_matches_template(tokenizer, tmp_path):
    texts = [think("Look around first.", tool_call("bash", command="ls -a")),
             think("Write the file and check.", "Writing it.\n" + tool_call(
                 "str_replace_editor", command="create", path="done.txt", file_text="ok\n") + "\n"
                 + tool_call("bash", command="cat done.txt")),
             think("Done.", tool_call("submit"))]
    sample, gen = episode(tokenizer, tmp_path, texts, reasoning="low")
    check_invariants(sample, gen, tokenizer)
    assert sample.reward == 1.0 and not sample.truncated
    assert sample.info["finish"] == "submit" and sample.info["turns"] == 3 and sample.info["tool_calls"] == 4
    transcript = sample.info["transcript"]
    assert [m["role"] for m in transcript] == ["system", "user", "assistant", "tool", "assistant", "tool", "tool",
                                               "assistant"]
    rendered = qc.render(transcript, sample.tools, reasoning="low")
    expected = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    # The template closes the last turn with "<|im_end|>\n"; the episode ends at the stop token.
    assert sample.tokens == expected[:-1] and tokenizer.decode(expected[-1:]) == "\n"
    # Trained positions are exactly the sampled assistant tokens (each turn ends with <|im_end|>).
    trained = [t for t, m in zip(sample.tokens, sample.mask) if m]
    sampled = [i for x in texts for i in tokenizer(x, add_special_tokens=False)["input_ids"] + [qc.IM_END]]
    assert trained == sampled


def test_off_mode_keeps_empty_think(tokenizer, tmp_path):
    texts = [tool_call("bash", command="echo ok > done.txt"), "All set.\n" + tool_call("submit")]
    sample, gen = episode(tokenizer, tmp_path, texts, reasoning="off")
    check_invariants(sample, gen, tokenizer)
    assert sample.reward == 1.0
    transcript = sample.info["transcript"]
    assert transcript[2]["tool_calls"][0]["function"]["name"] == "bash"
    rendered = qc.render(transcript, sample.tools, reasoning="off")
    # Documented exception: the template drops the empty think block of earlier assistant turns;
    # the append-only sequence keeps the prefill it was sampled with on every turn.
    head, *turns = rendered.split("<|im_start|>assistant\n")
    assert all(not t.startswith(qc.EMPTY_THINK) for t in turns[:-1]) and turns[-1].startswith(qc.EMPTY_THINK)
    kept = head + "".join("<|im_start|>assistant\n" + ("" if t.startswith(qc.EMPTY_THINK) else qc.EMPTY_THINK) + t
                          for t in turns)
    expected = tokenizer(kept, add_special_tokens=False)["input_ids"]
    assert sample.tokens == expected[:-1]
    assert sample.tokens != tokenizer(rendered, add_special_tokens=False)["input_ids"][:-1]


def test_glue_text_matches_render_segments():
    msgs = [{"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "a", "arguments": {}}}]},
            {"role": "tool", "content": "o1"}, {"role": "tool", "content": "o2"}]
    text = qc.render(msgs, add_generation_prompt=True)
    after = text.split("</tool_call><|im_end|>", 1)[1]
    assert after == glue_text(["o1", "o2"], "low")
    off = qc.render(msgs, reasoning="off", add_generation_prompt=True)
    assert off.split("</tool_call><|im_end|>", 1)[1] == glue_text(["o1", "o2"], "off")


def test_format_error_nudge_and_stop(tokenizer, tmp_path):
    texts = [think("hmm", "<tool_call>\n{not json}\n</tool_call>"), think("hmm", "I think it is done."),
             think("hmm", "Really done.")]
    sample, gen = episode(tokenizer, tmp_path, texts, reasoning="low")
    check_invariants(sample, gen, tokenizer)
    info = sample.info
    assert info["format_errors"] == 1 and info["nudges"] == 1 and info["turns"] == 3
    assert info["finish"] == "no_action" and sample.reward == 0.0 and not info["grade"]["graded"]
    assert "could not be parsed" in info["transcript"][3]["content"]


def test_turn_and_token_limits(tokenizer, tmp_path):
    loop = [think("again", tool_call("bash", command="true"))] * 5
    sample, gen = episode(tokenizer, tmp_path, loop, max_turns=2)
    check_invariants(sample, gen, tokenizer)
    assert sample.truncated and sample.info["finish"] == "max_turns" and sample.info["turns"] == 2
    sample, gen = episode(tokenizer, tmp_path, loop, max_tokens_total=len(gen.prompts[0]) + 60)
    check_invariants(sample, gen, tokenizer)
    assert sample.truncated and sample.info["finish"] == "max_tokens"
    assert len(sample.tokens) <= len(gen.prompts[0]) + 60
    # A turn cut by the per-turn cap ends the episode without a stop token.
    sample, gen = episode(tokenizer, tmp_path, loop, max_tokens_turn=5)
    assert sample.truncated and sample.info["finish"] == "length" and sample.tokens[-1] != qc.IM_END
    assert sample.num_trained == 5
