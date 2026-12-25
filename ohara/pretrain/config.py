"""One config for a pretraining run: model, mesh, batch, optimizer, schedule, data, checkpoints,
precision recipe, runtime and logging. Loads from YAML; ``key.sub=value`` overrides win.

    cfg = load_config("run.yaml", ["parallel.ep=8", "batch.batch_tokens=16777216"])

YAML mirrors the sections below (unknown keys are errors)::

    model: {depth: 28, variant: final_v2, overrides: {gated_norm: true}}
    parallel: {ep: 8, dense: replicate}
    batch: {seq_len: 4096, micro_batch: 2, batch_tokens: 16777216, total_tokens: 3.0e11}
"""

from __future__ import annotations

import ast
import copy
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ohara.distributed.mesh import ParallelConfig
from ohara.pretrain.resilience import ResilienceConfig

GB300_BF16_PEAK = 2.5e15
QWEN3_VOCAB = 151_936


@dataclass
class ModelSection:
    """``hybrid_config(depth, VARIANTS[variant] | overrides)`` (examples/arch_search.py)."""

    depth: int = 28
    variant: str = "final_v2"
    vocab_size: int = QWEN3_VOCAB
    # final_v2 plus the plan's stabilizers: Qwen3.8 optimizer layout and GatedNorm.
    overrides: dict = field(default_factory=lambda: {"optimizer_layout": "qwen", "gated_norm": True})


@dataclass
class BatchSection:
    seq_len: int = 4096
    micro_batch: int = 8  # sequences per data rank per micro-step (before CP sharding); fits fsdp_full at d28
    # W7: 8M tokens (2048 x 4096). Must divide by world x micro_batch x seq_len: at mb 8 this
    # works for 1-256 GPUs in powers of two; at 36 GPUs use 8,257,536 (7 x 36 x 32768).
    batch_tokens: int = 8_388_608
    total_tokens: int = 3 * 10**11  # the schedule spans this
    max_steps: int = 0  # stop early (smoke tests, chunked jobs)


@dataclass
class OptimSection:
    """MuonAdamW, W7's stage-1 recipe (docs/pretrain/hparams.md). ``matrix_lr`` is the absolute
    Muon rate in ``muon_update_scale`` units; the AdamW rates are at width 768 and the builder
    multiplies them by sqrt(768 / width) (0.3 -> 0.196, 0.008 -> 0.0052, 0.004 -> 0.0026 at d28).
    The n-gram tables use ``embedding_lr``."""

    matrix_lr: float = 3e-3
    embedding_lr: float = 0.3
    unembedding_lr: float = 0.008
    adam_matrix_lr: float = 0.004  # routers, gates, gated-norm low rank, mHC mixers
    adam_matrix_weight_decay: float = 0.025  # light decay on routers/gates (Marin #8818: their norms grow)
    scalar_lr: float = 0.5  # norms and scalars train at 0.01 x this
    lr_batch_scaling: bool = False  # W7: the Muon optimum barely moves with batch (0.5M-8M)
    weight_decay: float = 0.1
    ngram_weight_decay: float = 0.0
    muon_update_scale: str = "moonlight"
    momentum: float = 0.95
    momentum_start: float = 0.85  # Muon momentum warms up linearly to ``momentum`` (W7's ladder)
    momentum_warmup_steps: int = 300
    ns_steps: int = 5
    momentum_dtype: str | None = None
    distributed_muon: bool = True  # split Newton-Schulz of replicated matrices across ranks
    compile: str | bool = "auto"  # MuonAdamW's compiled update; auto = on CUDA
    grad_clip: float = 0.5


@dataclass
class ScheduleSection:
    """WSD: linear warmup, constant, then decay over the last ``decay_fraction`` (1-sqrt)."""

    warmup_steps: int = 1000
    decay_fraction: float = 0.3  # W7: 30% beats 20% by 0.002 bpb
    decay_shape: str = "1-sqrt"
    final_lr_fraction: float = 0.0
    # Peak multiplier on every group's rate (Muon and AdamW alike): stage-2 continued pretraining
    # re-warms to a small fraction of the stage-1 peak (docs/pretrain/stage2.md).
    lr_scale: float = 1.0
    # The n-gram tables' multiplier (relative to their stage-1 rate) when it should differ from
    # ``lr_scale``; None = ``lr_scale``. SFT runs them at 0.05x while everything else is at 0.1x.
    ngram_lr_scale: float | None = None
    # A run that is one slice of a longer schedule (SFT S1 -> S2: one warmup, one decay across
    # both runs). ``global_total_steps`` > 0 is the whole schedule's length in global steps of
    # ``global_step_tokens`` tokens (0 = this run's batch.batch_tokens); this run starts after
    # ``step_offset`` global steps and each of its steps advances batch_tokens / global_step_tokens
    # global steps. warmup_steps and decay_fraction then refer to the global schedule.
    global_total_steps: int = 0
    step_offset: float = 0.0
    global_step_tokens: int = 0


@dataclass
class DataSection:
    source: str = "synthetic"  # "synthetic", a token-bin file, or a W4 mixture manifest (.json/.yaml)
    seed: int = 0
    prefetch: int = 8  # mixture batches read ahead (absorbs NFS stalls; ~2 MB each at mb 8)


@dataclass
class ContextSection:
    """Long-context training (stage 2; ohara.pretrain.long_context). ``forward="cp"`` runs
    ``long_context.forward`` (context parallelism over ``parallel.cp``, selective recompute, optional
    Grace offload) instead of the model's own forward; ``auto`` picks it when ``parallel.cp > 1``.
    ``yarn_factor`` > 0 applies YaRN to the F/G/P layers (CP path only); 0 keeps the stage-1 RoPE."""

    forward: str = "auto"  # auto | model | cp
    recompute: str = "selective"  # none | selective (cp forward only)
    offload: bool = False  # layer inputs to pinned host memory between forward and backward
    yarn_factor: float = 0.0
    original_length: int = 4096


@dataclass
class SFTSection:
    """Supervised fine-tuning (docs/posttraining_research/opus_sft_recipe.md §3, §7).

    ``enabled``: the loss is the mean over every supervised token of the global batch (SFT
    shards mask targets with -1, ohara.pretrain.data), not the mean of per-micro-batch means;
    auxiliary losses (router, MTP) keep their per-micro-batch scaling. Also logs
    ``train/supervised_frac``. ``init_special_tokens``: right after ``checkpoint.init_from`` (never on
    resume), the embedding and LM-head rows of ``special_token_ids`` are set to the mean of the
    first ``trained_rows`` rows plus N(0, (``noise`` x per-dimension std)^2) noise."""

    enabled: bool = False
    init_special_tokens: bool = False
    # Qwen3 <|im_start|> <|im_end|> <tool_call> </tool_call> <tool_response> </tool_response> <think> </think>
    special_token_ids: tuple = (151644, 151645, 151657, 151658, 151665, 151666, 151667, 151668)
    trained_rows: int = 151643  # ids below <|endoftext|>: the rows pretraining actually trained
    noise: float = 0.1
    seed: int = 0


@dataclass
class OPDSection:
    """On-policy distillation (ohara.opd, docs/posttraining_research/opd_plan.md). With ``enabled`` the
    loss is ``ohara.kernels.policy_loss`` on rollout batches from ``ohara.opd.loop`` instead of data
    shards (token-weighted like SFT), and the weights are pushed to the student engines every step.

    Loss: ``mode`` opd (teacher log-prob reference) | adv (given advantages); advantage clipped to
    +-``clip``; mismatch ``correction`` none | tis | icepop with ratio band [``lo``, ``hi``]."""

    enabled: bool = False
    config: str = ""          # the rollout config (YAML, ohara.opd.loop.LoopConfig): engines, teachers, prompts
    mode: str = "opd"
    coef: float = 1.0
    clip: float = 5.0
    correction: str = "icepop"
    lo: float = 0.5
    hi: float = 2.0
    sync_every: int = 1       # push weights every N optimizer steps
    max_lag: int = 2          # drop samples whose oldest token is more than this many versions behind
    # MoE router frozen (requested in the OPD thread Nov 8, approved by the coordinator on the merits: routing stays
    # consistent between engine and trainer; MiMo-V2.6 froze it after load imbalance 0.78 -> 2.0 in 20 RL steps).
    # Router weights never move (grads zeroed before clipping, weights restored after each step); set
    # runtime.router_bias_update=False too. bias_unfreeze_load > 0: switch the bias update back on when the median
    # (last 20 steps) encoder/decoder max expert load exceeds it (INCIDENTS S21).
    freeze_router: bool = True
    bias_unfreeze_load: float = 3.0
    pause_mode: str = "abort"  # weight-sync pause: abort (safe; prompts re-queued) | keep (PipelineRL, needs plugin PASS)
    # Stop rules (checked every step; a weights checkpoint is saved first): NaN loss; reverse KL > kl_stop_factor x its
    # first-10-step mean; truncation or loop fraction rising for rise_window steps (mean of the last window > prev
    # window by rise_margin abs); bias already unfrozen and median max expert load still > 3 for 20 more steps.
    kl_stop_factor: float = 4.0
    rise_window: int = 10
    rise_margin: float = 0.05


@dataclass
class EvalSection:
    """In-trainer validation (ohara.pretrain.validation): loss and bpb per manifest source."""

    source: str = ""  # a manifest, e.g. data/val.json; empty = off
    every: int = 500  # optimizer steps
    batches: int = 2  # micro-batches per source per sequence reader
    micro_batch: int = 2
    sources: tuple = ()  # subset of the manifest's sources; empty = all
    tokenizer: str = "Qwen/Qwen3-0.6B"  # for bytes per token
    # Sequence length of ``val/*`` (0 = batch.seq_len). A run at another length keeps its curve comparable with
    # earlier runs by validating at theirs (plan-v2 S2 trains at 8k; stage 1 and mid1 validated at 4096).
    seq_len: int = 0
    extra_seq_lens: tuple = ()  # also logged as ``val@<len>/*`` (e.g. (8192,)): cheap, a few seconds each


@dataclass
class BenchSection:
    """In-trainer benchmark evals (ohara.pretrain.bench_eval): multiple-choice accuracy on a
    capped subset of Marin's CORE tasks, data-parallel over all ranks. Off by default."""

    enabled: bool = False
    every: int = 2000  # optimizer steps
    milestones: bool = True  # also at the checkpoint milestones (10%, pre_decay, ...)
    # "name" (Marin's shots) or "name:shots"; see bench_eval.TASKS
    tasks: tuple = ("hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande", "boolq", "mmlu_cloze")
    max_examples: int = 1000  # per task, a fixed random subset; 0 = all
    cache_dir: str = ""  # eval cache (scripts/eval/fetch.py); empty = $OHARA_EVAL_CACHE or the cluster path
    batch_tokens: int = 16384  # padded tokens per forward
    bucket: int = 256  # rows padded to a multiple of this width
    tokenizer: str = "Qwen/Qwen3-0.6B"
    seed: int = 1234  # example subset and few-shot draws


@dataclass
class CheckpointSection:
    """Tiers (docs/pretrain/goodput.md): full state every ``interval_minutes`` of wall time
    (temporary, newest ``keep_temporary`` kept) and on preemption; permanent ``every`` steps
    (``every_kind`` weights = model only in ``weights_dtype``) and at milestones (full state for
    names in ``full_milestones``, else weights) and at the last step (full)."""

    dir: str | None = None
    every: int = 5000
    every_kind: str = "weights"  # full | weights
    keep_last: int = 3  # non-milestone full permanents
    interval_minutes: float = 10.0  # 0 = no time-based saves
    keep_temporary: int = 2
    full_milestones: tuple = ("pre_decay", "100pct")
    weights_dtype: str = "bf16"
    async_save: bool = True
    async_mode: str = "thread"  # "process": writer process, needs /dev/shm >= the local state
    resume: str = "auto"  # auto (newest full or temporary checkpoint in dir), none, or a step directory
    # Start a new run (mid-training, context extension) from another run's full checkpoint: model and
    # optimizer state (Muon momentum included) are loaded; step, schedule and data position start fresh.
    # Only used when this run's own dir has no checkpoint yet, so restarts resume normally.
    init_from: str = ""
    milestones: tuple = (0.25, 0.5, 0.75, 1.0)  # fractions of total steps, plus the pre-decay step


@dataclass
class RuntimeSection:
    seed: int = 0
    precision: str = "bf16"  # an ohara.quantization recipe name
    compile: str = "blocks"  # none | blocks (per layer; FSDP-friendly) | model (one graph)
    loss_chunk_size: int = 512
    peak_flops: float = GB300_BF16_PEAK
    cuda_graphs: bool = False  # per-block CUDA graphs (ohara.distributed.cuda_graphs, W25); compile="blocks"
    activation: str = "none"  # ohara.distributed.activation policy, e.g. "moe_full", "budget=0.9"
    balanced_routing: bool = False  # benchmark only: uniform expert load, router decisions ignored
    gc_every: int = 50  # Python GC off, collected every N steps on all ranks (no rank stalls at random)
    memory_snapshot: str = ""  # debug: record CUDA allocations, dump <dir>/rank<r>.pickle at exit or error
    profile_step: int = 0  # > 0: torch.profiler traces (every rank) of steps [profile_step, +profile_steps)
    profile_steps: int = 1
    # Debug (long-context routing, INCIDENTS P29): False = keep the loaded router_bias (samples are dropped, no solve);
    # log_bias_update = per-layer |delta bias| and sign agreement of consecutive deltas as ``bias/*`` metrics.
    router_bias_update: bool = True
    log_bias_update: bool = False


@dataclass
class LoggingSection:
    out_dir: str = "results/pretrain"
    log_every: int = 10
    wandb_project: str = "ohara-pretrain"
    wandb_mode: str = "auto"  # auto | online | offline | disabled
    # W&B x-axis: logged as a metric so a resumed run's replayed steps are recorded (W&B drops points
    # below its internal _step; run rewind is private preview). None = log with step=.
    wandb_step_metric: str | None = "train/step"
    run_name: str | None = None
    health: bool = True  # skip non-finite steps, roll back on repeated spikes (ohara.pretrain.monitor)


# Sharded over every GPU, no EP: each step all-gathers BF16 weights once (all 256 experts on every
# GPU) and keeps them across micro-batches; MoE compute is local. ``fsdp_impl="step"``
# (ohara.distributed.zero) holds them as plain tensors for the step; "fsdp2" is torch FSDP2. Fastest measured layout on
# GB300 at d28 (docs/pretrain/distributed.md). Works whenever BF16 weights + gradients fit a GPU.
FSDP_FULL = dict(ep=1, dense="fsdp", experts="fsdp", fsdp_param_dtype="bf16", reshard_after_forward=False,
                 fsdp_impl="step")

# ``--preset`` names: overrides applied before the YAML and the command line.
PRESETS = {
    "fsdp_full": {"parallel": FSDP_FULL},  # default: one node to one NVL72 domain
    "fsdp_full_lowmem": {"parallel": FSDP_FULL | {"fsdp_reduce_dtype": "bf16"}, "batch": {"micro_batch": 2}},
    "fsdp_full_fsdp2": {"parallel": FSDP_FULL | {"fsdp_impl": "fsdp2"}},  # torch FSDP2 units (reference)
    # Fastest measured stage-1 setup (W15/W25, Nov 4): fsdp_full + per-block CUDA graphs + fused
    # norm/RoPE, micro-batch 12 (49k tokens/GPU). batch.batch_tokens must be a multiple of
    # world x 49152; 36 GPUs: 8,847,360 (accum 5).
    "fsdp_full_fast": {"parallel": FSDP_FULL, "runtime": {"cuda_graphs": True}, "batch": {"micro_batch": 12},
                       "model": {"overrides": {"optimizer_layout": "qwen", "gated_norm": True,
                                               "fused_norm_rope": True}}},
    "ep8": {"parallel": {"ep": 8, "dense": "replicate"}},  # experts do not fit one GPU / many domains
    "ep8_fsdp": {"parallel": {"ep": 8, "dense": "fsdp", "experts": "fsdp"}},
    "hsdp": {"parallel": FSDP_FULL | {"dp_replicate": -1, "dp_shard": 4}},  # set dp_shard = GPUs per node
    "tp2_ep4": {"parallel": {"tp": 2, "ep": 4, "dense": "fsdp"}},
    "single_gpu": {"parallel": {"dense": "replicate"}, "runtime": {"compile": "model"}},
}

# SFT of Ohara-D28-A1B from the context-extension checkpoint (docs/posttraining_research/opus_sft_recipe.md
# §3.4): the stage-1 parameter groups at 0.1x their stage-1 peak (Muon 3e-4, unembedding 5.24e-4,
# embedding 1.96e-2, adam matrices 2.62e-4, norms/scalars 5e-4 at d28), n-gram tables at 0.05x (9.82e-3,
# no weight decay), 150-step warmup, constant, linear decay to 0 over the last 30% of the global
# (S1 + S2) schedule; grad clip 0.5, Muon momentum 0.95 (no momentum warmup), z-loss 1e-4, router aux
# 1e-3, quantile balancing, MTP 0.1 (final_v2 has no MTP), BF16 head, in-trainer evals off.
# Not set here: data, batch, checkpoint.init_from, schedule.global_total_steps/step_offset and
# model.overrides.document_mask=true (all from the launch command, scripts/sft/runs/).
SFT_RECIPE = {
    "optim": {"matrix_lr": 3e-3, "embedding_lr": 0.3, "unembedding_lr": 0.008, "adam_matrix_lr": 0.004,
              "adam_matrix_weight_decay": 0.025, "scalar_lr": 0.5, "weight_decay": 0.1, "ngram_weight_decay": 0.0,
              "muon_update_scale": "moonlight", "momentum": 0.95, "momentum_start": 0.95,
              "momentum_warmup_steps": 0, "grad_clip": 0.5},
    "schedule": {"lr_scale": 0.1, "ngram_lr_scale": 0.05, "warmup_steps": 150, "decay_fraction": 0.3,
                 "decay_shape": "linear", "final_lr_fraction": 0.0},
    "sft": {"enabled": True, "init_special_tokens": True},
    "runtime": {"precision": "bf16"},
    "eval": {"source": ""},
    "bench": {"enabled": False},
}
_SFT_MODEL = {"optimizer_layout": "qwen", "gated_norm": True, "z_loss": 1e-4, "router_aux_coef": 1e-3,
              "quantile_balancing": True, "mtp_loss_coef": 0.1, "eos_token_id": 151643}
# S1 (32k rows): the model's own forward with per-block CUDA graphs, as ctx32k.
PRESETS["sft_s1"] = SFT_RECIPE | {
    "parallel": FSDP_FULL, "runtime": {"precision": "bf16", "cuda_graphs": True}, "batch": {"micro_batch": 1},
    "model": {"overrides": _SFT_MODEL | {"fused_norm_rope": True}}, "context": {"forward": "model"}}
# S2 (128k rows): long_context.forward at cp=1 (the document mask's CP path), selective recompute with
# the layer inputs offloaded to host memory, eager (scripts/sft/runs/sft_s2/launch_command.sh). It starts
# from S1's final checkpoint, whose special-token rows are already trained: no re-initialisation.
PRESETS["sft_s2"] = SFT_RECIPE | {
    "sft": {"enabled": True, "init_special_tokens": False},
    "parallel": FSDP_FULL | {"cp": 1}, "runtime": {"precision": "bf16", "compile": "none", "cuda_graphs": False},
    "batch": {"micro_batch": 1}, "model": {"overrides": _SFT_MODEL},
    "context": {"forward": "cp", "recompute": "selective", "offload": True}}


@dataclass
class PretrainConfig:
    model: ModelSection = field(default_factory=ModelSection)
    parallel: ParallelConfig = field(default_factory=lambda: ParallelConfig(**FSDP_FULL))
    batch: BatchSection = field(default_factory=BatchSection)
    optim: OptimSection = field(default_factory=OptimSection)
    schedule: ScheduleSection = field(default_factory=ScheduleSection)
    data: DataSection = field(default_factory=DataSection)
    context: ContextSection = field(default_factory=ContextSection)
    sft: SFTSection = field(default_factory=SFTSection)
    opd: OPDSection = field(default_factory=OPDSection)
    checkpoint: CheckpointSection = field(default_factory=CheckpointSection)
    eval: EvalSection = field(default_factory=EvalSection)
    bench: BenchSection = field(default_factory=BenchSection)
    runtime: RuntimeSection = field(default_factory=RuntimeSection)
    logging: LoggingSection = field(default_factory=LoggingSection)
    resilience: ResilienceConfig = field(default_factory=ResilienceConfig)

    def to_dict(self):
        return dataclasses.asdict(self)


def _value(text):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text  # bare strings: dense=fsdp


_BOOL_WORDS = {"true": True, "1": True, "yes": True, "on": True, "false": False, "0": False, "no": False, "off": False}


def _coerce(kind, value):
    # `--set x.enabled=false` reaches here as the string "false" (literal_eval only knows False), and
    # a non-empty string is truthy: that silently enabled bench evals on the stage-1 run (I35).
    if kind in ("bool", bool) and isinstance(value, str):
        if value.strip().lower() not in _BOOL_WORDS:
            raise ValueError(f"not a boolean: {value!r}")
        return _BOOL_WORDS[value.strip().lower()]
    if kind in ("int", int) and isinstance(value, float) and value.is_integer():
        return int(value)  # 3e11 in YAML or on the command line
    if kind in ("int", int) and isinstance(value, str):
        return int(float(value))
    if kind in ("float", float) and isinstance(value, (int, str)):
        return float(value)
    return value


def _build(cls, values, path=""):
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"unknown config keys under {path or 'root'}: {sorted(unknown)}")
    kwargs = {}
    for name, value in values.items():
        spec = known[name]
        default = spec.default_factory() if spec.default_factory is not dataclasses.MISSING else spec.default
        if dataclasses.is_dataclass(default) and isinstance(value, dict):
            kwargs[name] = _build(type(default), dataclasses.asdict(default) | value, f"{path}{name}.")
        elif isinstance(default, dict) and isinstance(value, dict):
            kwargs[name] = default | value
        else:
            kwargs[name] = _coerce(spec.type, value)
    return cls(**kwargs)


def apply_overrides(values, overrides):
    """``["a.b=1", "model.overrides.window=256"]`` into a nested dict."""
    for item in overrides:
        key, _, text = item.partition("=")
        if not _:
            raise ValueError(f"override {item!r} is not key=value")
        node = values
        *parents, leaf = key.strip().split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = _value(text.strip())
    return values


def _merge(base, extra):
    out = dict(base)
    for key, value in extra.items():
        out[key] = _merge(out.get(key, {}), value) if isinstance(value, dict) and isinstance(out.get(key), dict) \
            else value
    return out


def load_config(path=None, overrides=(), preset=None):
    """``PRESETS[preset]``, then the YAML, then ``key=value`` overrides."""
    values = copy.deepcopy(PRESETS[preset]) if preset else {}  # overrides must not edit PRESETS in place
    values = _merge(values, yaml.safe_load(Path(path).read_text()) or {} if path else {})
    return _build(PretrainConfig, apply_overrides(values, overrides))
