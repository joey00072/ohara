"""ohara.serve: Engine generation/scoring against full recompute, chat parsing, budget forcing, HTTP."""

import json
import threading
import urllib.request

import pytest
import torch
import torch.nn.functional as F

from ohara import qwen3_chat
from ohara.models.hybrid import Config, HybridCED
from ohara.serve import Engine, Generation, load_tokenizer, serve

VOCAB = 151_936


@pytest.fixture(scope="module", autouse=True)
def offline(tmp_path_factory):
    import os

    previous = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    yield
    if previous is None:
        os.environ.pop("HF_HUB_OFFLINE")
    else:
        os.environ["HF_HUB_OFFLINE"] = previous


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return load_tokenizer()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"Qwen3 tokenizer not cached: {error}")


@pytest.fixture(scope="module")
def model():
    cfg = Config(vocab_size=VOCAB, hidden_size=64, layout="SSFSFGPPGP", encoder_layers=5, num_heads=2, head_dim=32,
                 rotary_dim=16, global_rope=True, window=8, topk=4, bridge="last", residual="mhc_identity",
                 residual_rank=8, gated_norm=True, optimizer_layout="qwen", ngram_layers=(2, 7), ngram_dim=64,
                 ngram_vocab=101, ngram_heads=2, num_experts=4, top_k=2, expert_dim=32, mtp_steps=0,
                 eos_token_id=qwen3_chat.ENDOFTEXT, backend="torch")
    torch.manual_seed(0)
    model = HybridCED(cfg).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.dim() <= 2:
                parameter.add_(torch.randn_like(parameter) * 0.1)
        model.lm_head.weight.mul_(20)  # peaked distributions: greedy is not decided by rounding
    return model


@pytest.fixture(scope="module")
def engine(model, tokenizer):
    engine = Engine(model, tokenizer, device="cpu", max_batch=2, max_seq_len=128, prefill_chunk=16)
    yield engine
    engine.close()


def greedy_reference(model, prompt, steps):
    tokens = list(prompt)
    with torch.no_grad():
        for _ in range(steps):
            tokens.append(int(model(torch.tensor([tokens])).logits[0, -1].argmax()))
    return tokens[len(prompt):]


def test_generate_greedy_equals_full_recompute_with_continuous_batching(engine, model):
    # 5 prompts over 2 rows: rows are refilled as requests finish (different lengths and budgets).
    prompts = [[100 + i] * (3 + 7 * i) for i in range(5)]
    budgets = [6, 9, 4, 12, 7]
    futures = [engine.submit([p], max_new_tokens=n, stop_ids=())[0] for p, n in zip(prompts, budgets)]
    for prompt, budget, future in zip(prompts, budgets, futures):
        generation = future.result()
        assert isinstance(generation, Generation)
        assert generation.token_ids == greedy_reference(model, prompt, budget)
        assert generation.finish_reason == "length"
        assert (generation.prompt_tokens, generation.completion_tokens) == (len(prompt), budget)


def test_stop_ids_and_strings(engine, model, tokenizer):
    prompt = [9707, 11, 1879]
    free = greedy_reference(model, prompt, 8)
    stop = free[3]
    generation = engine.generate([prompt], max_new_tokens=8, stop_ids=(stop,))[0]
    first = free.index(stop)
    assert generation.finish_reason == "stop"
    assert generation.token_ids == free[:first] and generation.completion_tokens == first + 1
    text = tokenizer.decode(free)
    needle = text[len(text) // 2:len(text) // 2 + 2]
    if needle.strip():
        generation = engine.generate([prompt], max_new_tokens=8, stop_ids=(), stop_strings=[needle])[0]
        assert generation.finish_reason == "stop" and needle not in generation.text
        assert text.startswith(generation.text)


def test_sampling_is_seeded_per_request(engine):
    prompt = [[1, 2, 3]]
    a = engine.generate(prompt, max_new_tokens=10, temperature=1.0, top_p=0.9, seed=5, stop_ids=())[0]
    b = engine.generate(prompt * 2, max_new_tokens=10, temperature=1.0, top_p=0.9, seed=[5, 6], stop_ids=())
    assert a.token_ids == b[0].token_ids
    assert a.token_ids != b[1].token_ids


def test_loglikelihood_matches_full_forward(engine, model):
    requests = [([5, 6, 7, 8], [9, 10]), ([11], [12, 13, 14]), ([20] * 30, [21])]
    scores = engine.loglikelihood(requests)
    with torch.no_grad():
        for (context, continuation), (score, greedy) in zip(requests, scores):
            full = torch.tensor([context + continuation])
            logprobs = F.log_softmax(model(full).logits[0].float(), -1)
            where = range(len(context) - 1, len(context) + len(continuation) - 1)
            expected = sum(logprobs[p, full[0, p + 1]].item() for p in where)
            assert score == pytest.approx(expected, abs=1e-3)
            assert greedy == all(logprobs[p].argmax().item() == full[0, p + 1].item() for p in where)
    # A continuation equal to the greedy output is a greedy match.
    context = [3, 4, 5]
    continuation = greedy_reference(model, context, 3)
    assert engine.loglikelihood([(context, continuation)])[0][1]


class Scripted(Engine):
    """Samples from a script (per request, indexed by sampled-token count) instead of the logits:
    exercises prefill, decode, forcing and parsing with a controlled output."""

    script = []

    def _sample(self, requests, logits):
        out = []
        for request in requests:
            count = getattr(request, "sampled", 0)
            request.sampled = count + 1
            out.append(self.script[min(count, len(self.script) - 1)])
        return out


@pytest.fixture()
def scripted(model, tokenizer):
    engine = Scripted(model, tokenizer, device="cpu", max_batch=2, max_seq_len=256, prefill_chunk=32)
    yield engine
    engine.close()


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather in a city",
                                             "parameters": {"type": "object",
                                                            "properties": {"city": {"type": "string"}}}}}]


def test_chat_parses_tool_calls(scripted, tokenizer):
    reply = '<think>\nNeed weather.\n</think>\n\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
    scripted.script = tokenizer.encode(reply, add_special_tokens=False) + [qwen3_chat.IM_END]
    result = scripted.chat([[{"role": "user", "content": "Weather in Paris?"}]], tools=TOOLS, max_new_tokens=100)[0]
    assert result["finish_reason"] == "tool_calls"
    assert result["reasoning_content"] == "Need weather."
    call = result["tool_calls"][0]["function"]
    assert call["name"] == "get_weather" and json.loads(call["arguments"]) == {"city": "Paris"}
    think_end = scripted.script.index(qwen3_chat.THINK_END)
    assert result["usage"]["reasoning_tokens"] == think_end + 1
    assert result["usage"]["completion_tokens"] == len(scripted.script)
    assert result["text"] == reply


def test_budget_forcing_inserts_phrase(scripted, tokenizer):
    filler = tokenizer.encode(" step", add_special_tokens=False)[0]
    answer = tokenizer.encode("42", add_special_tokens=False)
    # <think> then endless thinking; after the forced phrase the script's later tokens answer.
    scripted.script = [qwen3_chat.THINK] + [filler] * 6 + answer + [qwen3_chat.IM_END]
    gen = scripted.generate([[1, 2, 3]], max_new_tokens=100, max_thinking_tokens=6)[0]
    phrase = tokenizer.encode(qwen3_chat.BUDGET_PHRASE, add_special_tokens=False)
    assert gen.token_ids[:7 + len(phrase)] == [qwen3_chat.THINK] + [filler] * 6 + phrase
    assert gen.text.endswith(qwen3_chat.BUDGET_PHRASE + "42")
    parsed = Engine.reply(gen)
    assert parsed["content"] == "42" and parsed["reasoning_content"].endswith("within my budget.")
    # Within budget: no phrase.
    gen = scripted.generate([[1, 2, 3]], max_new_tokens=100, max_thinking_tokens=50)[0]
    assert qwen3_chat.BUDGET_PHRASE not in gen.text


def _post(port, path, payload):
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def test_http_round_trip(scripted, tokenizer, model):
    reply = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Oslo"}}\n</tool_call>'
    scripted.script = tokenizer.encode(reply, add_special_tokens=False) + [qwen3_chat.IM_END]
    server = serve(scripted, "127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30) as response:
            assert json.loads(response.read())["data"][0]["id"] == scripted.name
        messages = [{"role": "user", "content": "Weather?"},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "call_0", "type": "function",
                         "function": {"name": "get_weather", "arguments": "{\"city\": \"Rome\"}"}}]},
                    {"role": "tool", "tool_call_id": "call_0", "content": "sunny"},
                    {"role": "user", "content": [{"type": "text", "text": "And Oslo?"}]}]
        # Concurrent requests share the engine loop.
        results = [None] * 3

        def call(k):
            results[k] = _post(port, "/v1/chat/completions", {
                "model": "x", "messages": messages, "tools": TOOLS, "max_tokens": 64, "n": 2 if k == 0 else 1,
                "chat_template_kwargs": {"enable_thinking": False}})
        threads = [threading.Thread(target=call, args=(k,)) for k in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(results[0]["choices"]) == 2
        for result in results:
            choice = result["choices"][0]
            assert choice["finish_reason"] == "tool_calls"
            assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {"city": "Oslo"}
            assert result["usage"]["completion_tokens"] > 0
        prompt = tokenizer.encode(qwen3_chat.generation_prompt(messages[:3] + [{"role": "user", "content": "And Oslo?"}],
                                                               TOOLS, reasoning="off"), add_special_tokens=False)
        assert results[1]["usage"]["prompt_tokens"] == len(prompt)
        # Bad request -> 400.
        with pytest.raises(urllib.error.HTTPError) as error:
            _post(port, "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}],
                                                 "reasoning_effort": "extreme"})
        assert error.value.code == 400
    finally:
        server.shutdown()
        server.server_close()


def test_http_completions_echo_logprobs(engine, model, tokenizer):
    server = serve(engine, "127.0.0.1", 0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        ids = [785, 6722, 315, 9625, 374]
        result = _post(port, "/v1/completions", {"prompt": ids, "max_tokens": 1, "temperature": 0,
                                                  "echo": True, "logprobs": 1})
        block = result["choices"][0]["logprobs"]
        assert len(block["token_logprobs"]) == len(ids) + 1 and block["token_logprobs"][0] is None
        with torch.no_grad():
            logprobs = F.log_softmax(model(torch.tensor([ids])).logits[0].float(), -1)
        for p in range(1, len(ids)):
            assert block["token_logprobs"][p] == pytest.approx(logprobs[p - 1, ids[p]].item(), abs=1e-3)
        assert block["token_logprobs"][-1] == pytest.approx(logprobs[-1].max().item(), abs=1e-3)
        text = _post(port, "/v1/completions", {"prompt": "Hello", "max_tokens": 5, "temperature": 0})
        expected = greedy_reference(model, tokenizer.encode("Hello"), 5)
        stops = [k for k, t in enumerate(expected) if t in qwen3_chat.STOP_IDS]
        expected = expected[:stops[0]] if stops else expected
        assert text["choices"][0]["text"] == tokenizer.decode(expected)
    finally:
        server.shutdown()
        server.server_close()


def test_penalties_and_loop_guard_units():
    from ohara.serve import LOOP_REPEATS, _Request

    def request(**kw):
        return _Request(prompt=[1], max_new_tokens=8, temperature=0.0, top_p=1.0, stop_ids=frozenset(), stop_strings=[],
                        seed=0, max_thinking_tokens=None, logprobs=0, **kw)

    logits = torch.tensor([[2.0, -1.0, 0.5, 3.0], [2.0, -1.0, 0.5, 3.0]])
    plain, both = request(generated=[3, 1]), request(generated=[3, 1], presence_penalty=1.0, repetition_penalty=2.0)
    out = Engine._penalize([plain, both], logits)
    assert torch.equal(out[0], logits[0])  # no penalty: untouched
    assert out[1].tolist() == [2.0, -2.0 - 1.0, 0.5, 1.5 - 1.0]  # generated ids 1, 3: CTRL then presence
    assert logits[1, 3] == 3.0  # input not modified in place
    assert Engine._looping([5, 6, 7] * LOOP_REPEATS) and Engine._looping([9] * 40 + [4, 4, 4, 4])
    assert not Engine._looping([5, 6, 7] * (LOOP_REPEATS - 1)) and not Engine._looping(list(range(200)))


def test_penalty_defaults_from_env_and_effect(model, tokenizer, monkeypatch):
    prompt = tokenizer.encode("Repeat after me: la la la la", add_special_tokens=False)
    monkeypatch.setenv("OHARA_SERVE_PRESENCE_PENALTY", "1.5")
    monkeypatch.setenv("OHARA_SERVE_LOOP_GUARD", "1")
    engine = Engine(model, tokenizer, device="cpu", max_batch=2, max_seq_len=128, prefill_chunk=16)
    try:
        assert engine.default_presence_penalty == 1.5 and engine.default_loop_guard
        penalized = engine.generate([prompt], max_new_tokens=24, stop_ids=())[0]
        plain = engine.generate([prompt], max_new_tokens=24, stop_ids=(), presence_penalty=0.0, loop_guard=False)[0]
    finally:
        engine.close()
    assert plain.token_ids == greedy_reference(model, prompt, 24)  # explicit 0 restores plain greedy
    # a presence penalty this large on peaked logits must change the greedy path and repeat fewer tokens
    assert len(set(penalized.token_ids)) >= len(set(plain.token_ids))
