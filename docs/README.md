# Documentation

- [Quick start](../README.md): install, train, and chat.
- [Pretraining](pretrain.md): data preparation, distributed training, and resume.
- [Qwen3.8-Flash-Next](qwen38.md): training, CUDA kernels, and checkpoints.
- [Qwen3.8 distributed APIs](qwen38-scaling.md): FSDP, CP, TP, EP, and tests.
- [Llama versus Qwen Next](pretraining-comparison.md): shared-data pretraining and loss plots.

## Implementation notes

- [RoPE](notes/rope/RoFormer.md)
- [ALiBi](notes/alibi/alibi.md)
- [Gated feed-forward layers](<notes/glu/GLU Variants Improve Transformer.md>)
- [LoRA](notes/lora/lora.md)
- [Llama](notes/llama/llama.md)
- [GPT](notes/gpt/gpt.md)

## Historical reviews

These record findings and validation at specific revisions, not current bugs:

- [September 8 code review](archive/code-review-2026-09-08.md)
- [September 9 TorchTitan comparison](archive/torchtitan-comparison-2026-09-09.md)
- [December 24 TorchTitan comparison](archive/torchtitan-comparison-2026-12-24.md)
