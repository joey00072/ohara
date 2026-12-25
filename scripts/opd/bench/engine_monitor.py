"""Read-only stall diagnostics; SIGUSR1 dumps 1108c EngineCore stacks to its log."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

from engine_replay import scrape


async def monitor(args):
    import aiohttp

    old, last_change, last_dump = None, time.monotonic(), 0.0
    async with aiohttp.ClientSession() as session:
        while True:
            try:
                counters, _ = await scrape(session, args.url)
                now = time.monotonic()
                generated = counters.get("vllm:generation_tokens_total", 0)
                running = counters.get("vllm:num_requests_running", 0)
                if generated != old or not running:
                    old, last_change = generated, now
                if running and now - last_change >= args.stall and now - last_dump >= 60:
                    # Match only the EngineCore PID printed by this specific server's log.
                    matches = re.findall(r"\(EngineCore pid=(\d+)\)", Path(args.log).read_text(errors="replace"))
                    if matches:
                        pid = int(matches[-1])
                        print(json.dumps({"utc": time.time(), "pid": pid, "stall_s": now - last_change,
                                          "generation_tokens": generated, "running": running}), flush=True)
                        subprocess.run(["ps", "-p", str(pid), "-o", "pid,ppid,psr,pcpu,stat,wchan:24,comm"], check=False)
                        subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,utilization.memory,memory.used", "--format=csv,noheader"], check=False)
                        os.kill(pid, signal.SIGUSR1)
                    last_dump = now
            except (OSError, TimeoutError, aiohttp.ClientError) as exc:
                print(type(exc).__name__, str(exc)[:160], flush=True)
            await asyncio.sleep(5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--stall", type=float, default=20)
    asyncio.run(monitor(parser.parse_args()))


if __name__ == "__main__":
    main()
