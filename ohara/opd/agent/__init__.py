"""Stage-2 agent harness for OPD: multi-turn tool-use rollouts of the student in a local sandbox.

Design (mini-swe-agent style, research: scratch/opd_research/harness.md):

* ``sandbox.Sandbox``: one rollout = a private copy of a prepared tree on node-local disk;
  every command is a stateless ``bash -c`` in its own session under ``prlimit``, network cut with
  ``unshare -rn`` when the node allows it (detected once, warns otherwise), wall-clock timeout that
  kills the process group, output capped head + tail. No docker: the GB300 nodes are aarch64.
* ``tools``: ``bash``, ``str_replace_editor`` (view / create / str_replace / insert) and ``submit``,
  in the Qwen3 hermes ``<tool_call>`` format of ``ohara.qwen3_chat``.
* ``tasks``: ``CodeExecTask`` (stdin/stdout problems, hidden tests, fraction or all-pass reward)
  and ``SWETask`` (SWE-smith instance on a per-repo uv venv; hidden F2P test files; reward 1 iff all
  F2P + P2P pass). Envs: ``scripts/opd/agent/prep_swe_env.py``; code data:
  ``scripts/opd/agent/prep_code_tasks.py``.
* ``episode.run_episode(task, generate, tokenizer, ...)`` -> ``ohara.opd.types.Sample``.

Token-sequence contract (see ``episode``): append-only. ``tokens[:prompt_len]`` is the tokenized
``generation_prompt(messages, tools, reasoning)``; then per turn the engine's sampled ids
(mask 1, with logprobs, ending in ``<|im_end|>``) and the template glue (mask 0):
``"\\n<|im_start|>user" + ("\\n<tool_response>\\n" + obs + "\\n</tool_response>")*n +
"<|im_end|>\\n<|im_start|>assistant\\n"`` (+ ``EMPTY_THINK`` in off mode). Sampled ids are never
re-tokenized. In thinking modes the sequence equals the Qwen3 rendering of the transcript; in off
mode earlier turns keep their empty think block (the template drops it) by design.

Open items:
* Filesystem is not isolated (no bwrap / mount namespace); hidden tests are kept out of the
  working copy, but a determined agent could read the prepared env on disk.
* Turns cut by ``max_tokens_turn`` end the episode (``truncated``); no "continue" glue yet.
* No repeated-action detector; format errors and nudges count as turns only.
* ``prep_swe_env.py`` installs with generic commands (``-e .[test]`` etc.); repos needing system
  packages or C toolchains beyond gcc will fail validation and are skipped (status in env.json).
* Per-turn latency of tool calls is not overlapped with other rollouts' generation beyond asyncio;
  the driver should run many episodes concurrently (~1 core per live rollout).
"""

from ohara.opd.agent.episode import run_episode
from ohara.opd.agent.sandbox import Limits, Sandbox
from ohara.opd.agent.tasks import CodeExecTask, SWETask, Task, load_code_tasks, load_swe_tasks

__all__ = ["CodeExecTask", "Limits", "SWETask", "Sandbox", "Task", "load_code_tasks", "load_swe_tasks",
           "run_episode"]
