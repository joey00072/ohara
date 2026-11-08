#!/bin/bash
# After SFT-3 (runs/sft3) is DONE: (1) the chat-lite suite with the new default decode, sharded one task per job
# (same OUT dir), then a CPU job merges results.json/.md; (2) weights to branch sft3-step-N of joey00072/ohara-d28-a1b-sft
# (never main). bash + jq + Slurm only (login-1).
#   setsid nohup bash $O/runs/sft3/post.sh >> $O/runs/sft3/post.log 2>&1 < /dev/null &
set -u
O=/data/users/shubham/ohara-ar; R=$O/runs/sft3
TASKS="ifeval bfcl gsm8k math500 lcb humaneval mbpp aime25 aime26 mmlu_pro_chat mmlu gpqa mmlu_ll"
log() { echo "[$(date -u '+%F %T')] $*"; }
log "waiting for runs/sft3/DONE + final full checkpoint"
while :; do
  final=$(jq -r '.milestones[]? | select(.name == "100pct" and .kind == "full") | .path' $R/ckpt/milestones.json 2>/dev/null | tail -1)
  [ -f $R/DONE ] && [ -n "$final" ] && [ -f "$final/trainer.json" ] && break
  sleep 60
done
step=$(basename $final | sed 's/step_0*//')
log "SFT-3 DONE: $final (step $step)"
OUTD=$R/eval/posttrain/sft3_chat_lite_v2decode
mkdir -p $R/logs $OUTD
ids=""
for t in $TASKS; do
  j=$(OHARA_WORKDIR=$O/evals/code OUT=$OUTD sbatch --parsable --exclude=worker-9 --time=4:00:00 -J ev-sft3-$t \
      -o $R/logs/ev-sft3-$t-%j.out $O/evals/code/scripts/eval/posttrain_suite.sbatch $final chat lite --tasks $t --engine serve)
  ids="$ids${ids:+:}$j"
done
merge=$(sbatch --parsable --dependency=afterany:$ids -p main --gres=gpu:0 -c 2 --mem=8G --time=0:30:00 -J sft3-merge \
        -o $R/logs/merge-%j.log --wrap "cd $O/runs/sft/evalcode && . scripts/cluster/env_pretrain.sh > /dev/null && \$PRETRAIN_VENV/bin/python -I scripts/sft/merge_eval_results.py --out $OUTD")
push=$(sbatch --parsable -J sft3-hfbranch -p main --gres=gpu:0 -c 8 --mem=96G --time=3:00:00 -w worker-9 -o $R/logs/hfbranch-%j.log \
       --wrap "cd $O/runs/sft/code && . scripts/cluster/env_pretrain.sh > /dev/null && export HF_HUB_OFFLINE=0 HF_HOME=$O/hf TMPDIR=/tmp && HF_TOKEN=\$(cat $O/secrets/hf_token) PYTHONPATH=$O/runs/sft/code \$PRETRAIN_VENV/bin/python -I scripts/sft/hf_push_branch.py --ckpt $final --repo joey00072/ohara-d28-a1b-sft --branch sft3-step-$(printf %06d $step) --title 'Ohara-D28-A1B SFT-3 (off-mode tool calls + code replay, step $step)'")
echo "final=$final eval_jobs=$ids merge_job=$merge push_job=$push submitted=$(date -u '+%F %T')" > $R/POSTRUN
log "POSTRUN: $(cat $R/POSTRUN)"
