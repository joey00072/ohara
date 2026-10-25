"""Serve a browser chat UI for a finetuned Ohara model.

    uv run python examples/chat_web.py --checkpoint ./ckpt/sft.pt
    uv run python examples/chat_web.py --checkpoint joey00072/ohara-moe-0.9B-a91M-chat-d12

Then open http://localhost:8080. To reach it from a laptop while the model runs
on a remote box, either bind publicly with ``--host 0.0.0.0`` or, better, leave
it on localhost and forward the port over ssh:

    ssh -N -L 8080:localhost:8080 root@<host>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ohara.chat_engine import ChatEngine, SamplingConfig
from ohara.webui import serve


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with a finetuned ohara model in a browser")
    parser.add_argument(
        "--checkpoint",
        default="./ckpt/sft.pt",
        help="legacy .pt checkpoint, local save_pretrained directory, or Hugging Face model ID",
    )
    parser.add_argument(
        "--tokenizer-dir",
        default=None,
        help="tokenizer saved beside the checkpoint (default: <checkpoint stem>/)",
    )
    parser.add_argument(
        "--tokenizer",
        default="EleutherAI/gpt-neo-125m",
        help="fallback tokenizer when no directory was saved next to the checkpoint",
    )
    parser.add_argument(
        "--moe-experts-per-tok",
        type=int,
        default=2,
        help="top-k for MoE checkpoints; no tensor shape records it",
    )
    parser.add_argument("--moe-shared-exclusive", action="store_true")
    parser.add_argument("--moe-gate-fn", choices=("softmax", "sigmoid"), default="softmax")
    parser.add_argument(
        "--moe-no-normalize-weights",
        action="store_true",
        help="the grouped checkpoint was trained without normalizing sigmoid weights",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--dtype",
        default=None,
        choices=("float32", "bfloat16", "float16"),
        help="default: bfloat16 on cuda, float32 on cpu",
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="enable Qwen3's thinking mode (disabled by default for concise chat)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dtype = getattr(torch, args.dtype) if args.dtype else None

    if Path(args.checkpoint).suffix == ".pt":
        engine = ChatEngine.from_checkpoint(
            args.checkpoint,
            tokenizer_dir=args.tokenizer_dir,
            tokenizer_name=args.tokenizer,
            device=args.device,
            dtype=dtype,
            moe_experts_per_tok=args.moe_experts_per_tok,
            moe_gate_fn=args.moe_gate_fn,
            moe_normalize_weights=not args.moe_no_normalize_weights,
            moe_shared_exclusive=args.moe_shared_exclusive,
        )
    else:
        engine = ChatEngine.from_pretrained(
            args.checkpoint,
            tokenizer_dir=args.tokenizer_dir,
            device=args.device,
            dtype=dtype,
            enable_thinking=args.enable_thinking,
        )
    info = engine.metadata(args.checkpoint)
    print(
        f"loaded {args.checkpoint}: {info['parameters'] / 1e6:.1f}M params, "
        f"{info['layers']} layers, ctx {info['context_length']}, "
        f"on {info['device']} in {info['dtype']}"
    )

    sampling = SamplingConfig(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_new_tokens=min(args.max_new_tokens, info["context_length"]),
    )
    serve(
        engine,
        host=args.host,
        port=args.port,
        checkpoint_path=args.checkpoint,
        sampling=sampling,
    )


if __name__ == "__main__":
    main()
