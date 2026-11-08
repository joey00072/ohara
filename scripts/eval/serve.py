"""OpenAI-compatible server for an ohara HybridCED checkpoint (thin wrapper of ``ohara.serve``).

    uv run python scripts/eval/serve.py --ckpt runs/stage1/ckpt/step_00029669 --port 8000 --device cuda:0
"""

from ohara.serve import main

if __name__ == "__main__":
    main()
