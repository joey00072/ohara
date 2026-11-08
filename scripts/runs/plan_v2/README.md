# Plan v2 run records (Ohara-D28-A1B, GB300 cluster)

Verbatim copies of the files each plan-v2 stage was launched with, fetched from
`/data/users/shubham/ohara-ar/` on 2026-11-08. They reference cluster paths (`$O`,
`$OHARA_AR`, `runs/<run>/code`) and read secrets from `$OHARA_AR/secrets/` at run time; no
secret values are stored here. The files are kept exactly as they ran, so `scripts/runs/` is
excluded from ruff.

| dir | what ran | code it used on the cluster |
|---|---|---|
| `s2/` | S2 (8k, from stage-1 step 29669). `launch_command.sh` = r1 (live); `.orig-r0` = first attempt | `runs/s2/code` (`CODE_BASIS`) |
| `s2_probe0/`, `s2_probe50/` | S2 probes: trainer args (+ probe spec) | `plan_v2/probe/launch_probe.sh` |
| `s3a/`, `s3b/` | S3a / S3b (32k) | `runs/s3b/code` |
| `s4/` | S4 (128k, CP=2), stopped; `.orig-graphs` / `.orig-fsdpfull` = earlier attempts | `runs/s3b/code` |
| `s4a/` | S4a (replacement for S4) | `runs/s3b/code` |
| `s5a/`, `s5b/` | S5a / S5b | `runs/s3b/code` |
| `sft/` | SFT on S5b final (`autolaunch.sh` = gate + launch) | `runs/sft/code` |
| `sft2/` | SFT-2 (short continued SFT) + post-run push | `runs/sft/code` |
| `mid1/` | mid1 (pre-plan-v2 mid-training) | `runs/mid1/code` |
| `manifests/` | small data/SFT manifests (`data/*.json`, `sft-prep/*.json`, plan_v2 ranges and end-token files); the `*.exclude.json` decontam lists (1.7-2.4 MB) stay on the cluster | |
| `orchestration/` | local orchestrators run from the workstation via kubectl (`s5_orchestrate5.py` = final S4a -> evals -> S5a -> S5b driver; watch / autolaunch / gate helpers) | |

The SFT launch files also live, identical, in `scripts/sft/runs/sft32k/` (with the SFT-3 drafts).

## Code reconciliation (2026-11-08)

Every file under `ohara/`, `scripts/`, `tests/`, `examples/`, `docs/` was compared by md5 across
`runs/{mid1,s2,s3b,sft}/code`, `runs/sft/evalcode`, `evals/code`, the shared `ohara/` tree and this
repo. Result: the repo already held the newest version of every training / eval file, or a strict
superset:

- `ohara/pretrain/long_context.py`: repo = s3b (ABF + CP pre-hook + qb_parts fix, P29); `runs/sft/code`
  lacks only the qb_parts fix (SFT / SFT-2 ran without it).
- `ohara/serve.py`: repo = `evals/code` (presence / repetition penalties, loop guard) and includes the
  `cuda.set_device` fix from `runs/sft/code`.
- `ohara/pretrain/{config,train,validation,resilience}.py`, `ohara/models/hybrid/*`, `export.py`:
  repo = s3b / sft (router_bias_update, eval.seq_len / extra_seq_lens, SFT special-token init, ABF).
  `evals/code` has older training code (only used for evals).
- `scripts/data/decontam.py`, `scripts/data/sources.py`, `scripts/plan_v2/make_manifest.py`, several
  tests and `docs/pretrain/plan_v2.md`: repo newer than every snapshot.
- `scripts/sft/runs/sft32k/sft2_go.sh`: repo = live `runs/sft2/go.sh` (`MIN_NODES=${MIN_NODES:-8}`).

Added from the cluster: `scripts/eval/_*.sbatch` (evals/code only), `scripts/plan_v2/{dolsub,ranges}.sbatch`,
`verify_parts.py`, `s3b/{biasdebug,cpdebug}.sh`, `s5/niah_big.sbatch`, and `decontam_v2.sbatch` (the
cluster copy adds the `verify` step). Stage launch files moved from `scripts/plan_v2/<stage>/` to here;
the S2 and S4 copies were replaced by the versions that actually ran (the old ones match `.orig-r0` /
`.orig-graphs`).

Skipped: snapshot-only `*.orig-*` code backups (`*.orig-noabf`, `.orig-prehook`, `.orig-qbparts`,
`.orig-biasdbg`, `runs/s2/*.py.orig-*`), `evalcode/.bak-s23/`, `plan_v2/s2/r1b/code/` (identical to
`runs/s2/code`), a stray `tests/.test_runtime_checkpoint_review.py.itCP1u`.
