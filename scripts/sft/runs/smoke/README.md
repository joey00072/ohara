# SFT smoke test (1 node, 4 GPUs)

Checks the whole SFT path before sft_s1 starts: SFT shards with loss masks, document mask, global
supervised-token loss, special-token init, the S1 forward (graphs) and the S2 forward (CP=1, 128k
tokens/GPU, selective recompute, offload), save + resume, checkpoint averaging and the HF-folder
export. About 1-1.5 h of one node, most of it loading the 200 GB stage-1 state twice and compiling.

Run dir: `$O/runs/sft_smoke` (`O=/data/users/shubham/ohara-ar`). Commands run on the login pod
(`kubectl exec -n slurm login-1 -c sshd -- su - shubham`); the GPU work is one Slurm job.

## 1. Code and init checkpoint

`code/` must be refreshed right before the job (it is a copy of `$O/sft-prep/src`, synced from the
workstation; other agents keep changing the model/kernels for the document mask):

```bash
O=/data/users/shubham/ohara-ar; R=$O/runs/sft_smoke
rm -rf $R/code && cp -a $O/sft-prep/src $R/code && mkdir -p $R/logs
# init_from: ctx256k's final full checkpoint once it exists; until then stage 1's pre_decay full state
# (same architecture; 72-GPU checkpoint, DCP reshards it onto 4 GPUs).
echo $O/runs/stage1/ckpt/step_00029669 > $R/INIT_FROM
```

## 2. Synthetic data (CPU, ~1-2 min, ~0.5 GB RAM; fine on the login pod)

The tokenizer is read from the local copy, never from the Hub (`HF_HUB_OFFLINE=1`):

```bash
cd $R/code && HF_HUB_OFFLINE=1 PYTHONPATH=$R/code $O/venv-pretrain/bin/python scripts/sft/smoke/make_synthetic.py \
  --out $O/sft-prep/smoke --row-len 32768 --row-len 131072 --conversations 3000 \
  --tokenizer $O/sft/models/qwen3-tokenizer
```

It prints rows and supervised fraction per source (expect ~0.15-0.3). The loader repeats the
few rows (epochs), which is fine for a smoke and makes the loss fall fast.

## 3. Submit (one node; pick an idle one with `sinfo`)

```bash
OHARA_WORKDIR=$R/code sbatch --nodelist=worker-N $R/code/scripts/sft/runs/smoke/smoke.sbatch
tail -f $R/logs/sft-smoke-<job>.out
```

Knobs: `LEGS="A B"` (subset), `STEPS=40`, `S2_STEPS=6`, `WANDB_MODE_SMOKE=offline`.
Legs: A = S1 path to step 20 (init_from + special-token init, accumulation 2, weights save every
10, full save at 20); B = same command, resumes at 20, ends at 40; C = S2 path, 6 steps at 131,072
tokens per GPU from A's step 40, continuing the global schedule; D = average of A's last 3
checkpoints (steps 20 full, 30 weights, 40 full) + `stream_export` to `/tmp/sft-smoke-export` on
the node; E = summary.

## 4. What to check (in the job log)

| Check | Where | Pass |
|---|---|---|
| init_from + special tokens | `"event": "init_from"` then `"event": "init_special_tokens"` once (leg A only) | `after` norms ~ `trained_row_norm_mean`-scale mean row, not the pretrained `before` |
| document mask on | model config line / `$R/a/ckpt/config.json` has `"document_mask": true`, `"eos_token_id": 151643` | |
| resume | leg B prints `"event": "resume"` with step 20, no second `init_special_tokens` | |
| loss | E summary `a: loss x -> y` | finite, falls (synthetic data is easy) |
| supervised_frac | `train/supervised_frac` | 0.1-0.4, never 0 |
| throughput | `tok/s/gpu` (A: graphs path, compare ctx32k ~ stage-1; C: eager CP path, expect ~15-25k) | |
| memory | `peak mem` per leg | A well under 277 GB; C is the S2 risk: < ~250 GB (4-GPU static state is larger than at 16 GPUs) |
| LR | E summary `lr x..` | A: warmup over 5 steps to x0.1, constant, decay starts at global step 36 (70% of 52); C continues below A's last value toward 0 |
| averaging/export | leg D | `$R/a/avg/trainer.json` (`kind: weights`, `averaged_from` 3 steps), export folder with safetensors + config |
| no NaN / skipped steps | `skipped_steps` in metrics, `[health]` lines | 0 |

If C runs out of memory: retry with `--set context.offload=True` already on; next fallback is a
smaller S2 row (e.g. 64k) and documenting it, since the document mask does not support CP > 1.
