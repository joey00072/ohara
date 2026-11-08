#!/bin/bash
# After SFT-2 (runs/sft2) is DONE: (1) the chat-lite suite with the new default decode on its final full checkpoint
# (like-for-like with the final's run in runs/sft/eval/posttrain/final_chat_lite_v2decode), (2) its weights to branch
# sft2-step-N of joey00072/ohara-d28-a1b-sft (never main). bash + jq + Slurm only (login-1).
#   setsid nohup bash $O/runs/sft2/post.sh >> $O/runs/sft2/post.log 2>&1 < /dev/null &
set -u
O=/data/users/shubham/ohara-ar; R=$O/runs/sft2
log() { echo "[$(date -u '+%F %T')] $*"; }
log "waiting for runs/sft2/DONE + final full checkpoint"
while :; do
  final=$(jq -r '.milestones[]? | select(.name == "100pct" and .kind == "full") | .path' $R/ckpt/milestones.json 2>/dev/null | tail -1)
  [ -f $R/DONE ] && [ -n "$final" ] && [ -f "$final/trainer.json" ] && break
  sleep 60
done
step=$(basename $final | sed 's/step_0*//')
log "SFT-2 DONE: $final (step $step)"
mkdir -p $R/logs $R/eval/posttrain
ev=$(OHARA_WORKDIR=$O/evals/code OUT=$R/eval/posttrain/sft2_chat_lite_v2decode sbatch --parsable ${EVAL_NODE:+-w $EVAL_NODE} \
     --time=8:00:00 -J ev-sft2-v2 -o $R/logs/ev-sft2-v2-%j.out $O/evals/code/scripts/eval/posttrain_suite.sbatch $final chat lite --engine serve)
push=$(sbatch --parsable -J sft2-hfbranch -p main --gres=gpu:0 -c 8 --mem=96G --time=3:00:00 -w worker-9 -o $R/logs/hfbranch-%j.log \
       --wrap "cd $O/runs/sft/code && . scripts/cluster/env_pretrain.sh > /dev/null && export HF_HUB_OFFLINE=0 HF_HOME=$O/hf TMPDIR=/tmp && HF_TOKEN=\$(cat $O/secrets/hf_token) PYTHONPATH=$O/runs/sft/code \$PRETRAIN_VENV/bin/python -I scripts/sft/hf_push_branch.py --ckpt $final --repo joey00072/ohara-d28-a1b-sft --branch sft2-step-$(printf %06d $step) --title 'Ohara-D28-A1B SFT-2 (continued SFT, step $step)'")
echo "final=$final eval_job=$ev push_job=$push submitted=$(date -u '+%F %T')" > $R/POSTRUN
log "POSTRUN: $(cat $R/POSTRUN)"
