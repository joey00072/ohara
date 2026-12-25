"""Measurement regressions: uv run pytest scripts/opd/bench/engine_test.py."""

import argparse
import asyncio
import importlib.util
import json
import time
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("engine_replay", Path(__file__).with_name("engine_replay.py"))
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def test_metrics_and_histogram():
    counters, buckets = replay.parse_metrics('''# HELP ignored
vllm:generation_tokens_total{engine="0"} 12
vllm:generation_tokens_total{engine="1"} 8
vllm:time_to_first_token_seconds_bucket{engine="0",le="1.0"} 2
vllm:time_to_first_token_seconds_bucket{engine="0",le="2.0"} 4
vllm:time_to_first_token_seconds_bucket{engine="0",le="+Inf"} 5
''')
    assert counters["vllm:generation_tokens_total"] == 20
    hist = buckets["vllm:time_to_first_token_seconds_bucket"]
    assert replay.histogram_quantile(hist, .5) == 1.25
    assert replay.histogram_quantile(hist, .95) == 2
    assert replay.histogram_quantile({}, .5) is None


def test_windows_split_irregular_scrapes():
    rows = [{"dt": 6, "gen_tps": 10}, {"dt": 9, "gen_tps": 20}, {"dt": 5, "gen_tps": 30}]
    assert replay.throughput_windows(rows, 10) == [14, 25]
    assert replay.throughput_windows([{"dt": 9.9, "gen_tps": 0}], 10) == []


def test_replay_excludes_warmup_and_aborts(tmp_path, capsys):
    """A local token endpoint exercises the full HTTP and measurement lifecycle."""
    async def check():
        from aiohttp import web

        start = time.monotonic()
        seen, aborted = [], []

        async def metrics(request):
            # Constant known rate, independent of HTTP scheduler timing.
            elapsed = time.monotonic() - start
            count = int(elapsed * 100)
            return web.Response(text=f'''vllm:generation_tokens_total {elapsed * 1000}
vllm:request_success_total {elapsed * 10}
vllm:time_to_first_token_seconds_count {count}
vllm:time_to_first_token_seconds_sum {count * .2}
vllm:time_to_first_token_seconds_bucket{{le="0.5"}} {count}
vllm:time_to_first_token_seconds_bucket{{le="+Inf"}} {count}
''')

        async def generate(request):
            body = await request.json()
            seen.append(body)
            await asyncio.sleep(.04)
            return web.json_response({"choices": [{"token_ids": [1, 2], "finish_reason": "stop"}]})

        async def abort(request):
            aborted.extend((await request.json())["request_ids"])
            return web.Response()

        app = web.Application()
        app.router.add_get("/metrics", metrics)
        app.router.add_post("/inference/v1/generate", generate)
        app.router.add_post("/abort_requests", abort)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        args = argparse.Namespace(seed=42, label="test", fixed=32, prompts=None,
                                  temperature=1., top_p=1., max_tokens=16384, logprobs=0,
                                  n=1, ignore_eos=False, ramp=.02, skip=.06, seconds=.16,
                                  c=8, url=f"http://127.0.0.1:{port}", poll=.01,
                                  verbose=False, zero_tps=50, window=.04, out=str(tmp_path / "out"))
        try:
            await replay.run(args)
        finally:
            await runner.cleanup()
        summary = json.loads((tmp_path / "out").read_text())
        assert summary["gen_tps_mean"] == pytest.approx(1000, rel=.03)
        assert summary["done_per_min"] == pytest.approx(600, rel=.03)
        assert summary["seconds"] == pytest.approx(.16, abs=.04)
        assert summary["ttft_mean_s"] == pytest.approx(.2)
        assert summary["zero_windows"] == 0
        assert len(summary["windows"]) >= 3
        assert aborted and all(x.startswith("generate-tokens-engbench-test-") for x in aborted)
        assert seen[0]["sampling_params"]["logprobs"] == 0
        assert seen[0]["sampling_params"]["stop_token_ids"] == [151645, 151643]

    asyncio.run(check())
    capsys.readouterr()
