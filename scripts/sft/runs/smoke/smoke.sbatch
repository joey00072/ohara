#!/bin/bash
# SFT smoke test on ONE node (4 GPUs): scripts/sft/runs/smoke/README.md. Legs, all in this one job:
#   A  S1 path (preset sft_s1: model forward, CUDA graphs, document mask) on 32k synthetic rows, init_from $R/INIT_FROM
#      with special-token init, accumulation 2, stops at step 20 (max_steps) after a full save;
#   B  the same command again: resumes from step 20 (no second init_from) and finishes at step 40;
#   C  S2 path (preset sft_s2: long_context.forward at cp=1, selective recompute + offload) on 128k rows, init_from
#      A's step-40 full checkpoint, continuing the global schedule (step_offset 40), 6 steps;
#   D  average A's last 3 checkpoints (scripts/sft/average_checkpoints.py) and export the average to an HF folder
#      (the pusher's stream_export), CPU only;
#   E  summary: loss, supervised_frac, tok/s/GPU, peak memory per leg.
#   OHARA_WORKDIR=$R/code sbatch --nodelist=worker-N $R/code/scripts/sft/runs/smoke/smoke.sbatch
#   LEGS="A B" sbatch ... (subset); STEPS=40 S2_STEPS=6 knobs.
#SBATCH -p main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=120
#SBATCH --mem-per-gpu=215G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH -J sft-smoke
#SBATCH -o /data/users/shubham/ohara-ar/runs/sft_smoke/logs/%x-%j.out
set -uo pipefail
O=/data/users/shubham/ohara-ar; R=$O/runs/sft_smoke
cd "${OHARA_WORKDIR:-$R/code}"
. scripts/cluster/env_pretrain.sh
export HF_HUB_OFFLINE=1 PYTHONPATH=$PWD WANDB_DIR=$R WANDB_CACHE_DIR=$O/cache/wandb WANDB_CONFIG_DIR=$O/cache/wandb-config
export WANDB_API_KEY="$(cat $O/secrets/wandb_key 2>/dev/null)" WANDB_ENTITY=joey00072 WANDB_MODE=${WANDB_MODE_SMOKE:-online}
export OMP_NUM_THREADS=30
INIT=$(cat $R/INIT_FROM) || { echo "no $R/INIT_FROM"; exit 1; }
DATA=${DATA:-$O/sft-prep/smoke}
LEGS=${LEGS:-A B C D E}; STEPS=${STEPS:-40}; S2_STEPS=${S2_STEPS:-6}
GLOBAL=$((STEPS + S2_STEPS * 2))             # S2 batch (4 x 128k) = 2 global steps of S1's (4 x 32k x 2)
S1_BATCH=$((4 * 32768 * 2)); S2_BATCH=$((4 * 131072))
TRAIN="$PRETRAIN_VENV/bin/torchrun --standalone --nproc-per-node 4 examples/pretrain_hybrid.py"
COMMON="--set batch.micro_batch=1 --set schedule.global_total_steps=$GLOBAL --set schedule.global_step_tokens=$S1_BATCH
  --set schedule.warmup_steps=5 --set model.overrides.document_mask=True --set model.overrides.eos_token_id=151643
  --set checkpoint.interval_minutes=0 --set checkpoint.async_save=False --set checkpoint.keep_last=1
  --set logging.wandb_project=ohara-pretrain --set logging.log_every=1 --set eval.source= --set bench.enabled=False"
echo "[$(date -Is)] job=$SLURM_JOB_ID node=$SLURMD_NODENAME init=$INIT legs=$LEGS"
leg_a() {  # S1 path: $1 = extra args
  $TRAIN --preset sft_s1 $COMMON --set data.source=$DATA/L32768.json --set batch.seq_len=32768 \
    --set batch.batch_tokens=$S1_BATCH --set batch.total_tokens=$((STEPS * S1_BATCH)) --set schedule.step_offset=0 \
    --set checkpoint.dir=$R/a/ckpt --set checkpoint.init_from=$INIT --set checkpoint.every=10 \
    --set checkpoint.every_kind=weights --set checkpoint.milestones=\(1.0\,\) --set checkpoint.full_milestones=\(\'100pct\'\,\) \
    --set logging.out_dir=$R/a --set logging.run_name=sft-smoke-s1 "$@"
}
case " $LEGS " in *" A "*)
  echo "== A: S1 path, init_from + special tokens, stop at step $((STEPS / 2))"
  leg_a --set batch.max_steps=$((STEPS / 2)) || { echo "LEG A FAILED"; exit 1; } ;; esac
case " $LEGS " in *" B "*)
  echo "== B: resume to step $STEPS"
  leg_a || { echo "LEG B FAILED"; exit 1; } ;; esac
case " $LEGS " in *" C "*)
  echo "== C: S2 path at 131072 tokens/GPU (cp=1, selective recompute, offload)"
  S1_FINAL=$R/a/ckpt/$(printf 'step_%08d' $STEPS)
  $TRAIN --preset sft_s2 $COMMON --set data.source=$DATA/L131072.json --set batch.seq_len=131072 \
    --set batch.batch_tokens=$S2_BATCH --set batch.total_tokens=$((S2_STEPS * S2_BATCH)) --set schedule.step_offset=$STEPS \
    --set checkpoint.dir=$R/c/ckpt --set checkpoint.init_from=$S1_FINAL --set checkpoint.every=0 \
    --set checkpoint.milestones=\(1.0\,\) --set checkpoint.full_milestones=\(\'100pct\'\,\) \
    --set logging.out_dir=$R/c --set logging.run_name=sft-smoke-s2 || { echo "LEG C FAILED"; exit 1; } ;; esac
case " $LEGS " in *" D "*)
  echo "== D: average the last 3 checkpoints of A, export the average"
  rm -rf $R/a/avg /tmp/sft-smoke-export
  $PRETRAIN_VENV/bin/python scripts/sft/average_checkpoints.py --ckpt-dir $R/a/ckpt --last 3 --out $R/a/avg \
    || { echo "LEG D FAILED (average)"; exit 1; }
  $PRETRAIN_VENV/bin/python -c "
import sys; sys.path.insert(0, 'scripts/launch')
from hf_pusher import stream_export
stream_export('$R/a/avg', '$R/a/ckpt/config.json', '/tmp/sft-smoke-export', info={'step': $STEPS, 'averaged': 3})
" && ls -la /tmp/sft-smoke-export && du -sh /tmp/sft-smoke-export || { echo "LEG D FAILED (export)"; exit 1; } ;; esac
case " $LEGS " in *" E "*)
  echo "== E: summary"
  $PRETRAIN_VENV/bin/python - $R <<'PY'
import json, math, sys
from pathlib import Path
for leg in ("a", "c"):
    path = Path(sys.argv[1]) / leg / "metrics.jsonl"
    if not path.exists():
        continue
    rows = [r for r in map(json.loads, path.read_text().splitlines()) if "loss" in r]
    if not rows:
        continue
    loss = [r["loss"] for r in rows]
    tail = rows[len(rows) // 2:]
    print(f"{leg}: steps {rows[0]['step']}..{rows[-1]['step']}  loss {loss[0]:.4f} -> {loss[-1]:.4f}  "
          f"finite {all(map(math.isfinite, loss))}  supervised_frac "
          f"{min(r.get('train/supervised_frac', float('nan')) for r in rows):.3f}.."
          f"{max(r.get('train/supervised_frac', float('nan')) for r in rows):.3f}  "
          f"tok/s/gpu {sum(r['perf/tokens_per_s_per_gpu'] for r in tail) / len(tail):.0f}  "
          f"peak mem {max(r.get('mem/peak_gb', 0) for r in rows):.1f} GB  lr x{rows[0]['lr']:.4f}..x{rows[-1]['lr']:.4f}")
PY
  grep -h '"event": "\(init_from\|init_special_tokens\|resume\)"' $R/logs/sft-smoke-$SLURM_JOB_ID.out | cut -c1-600 ;; esac
echo "[$(date -Is)] smoke done"
