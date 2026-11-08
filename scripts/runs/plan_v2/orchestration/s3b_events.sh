#!/bin/bash
# Exit on the first event: ABF flag in the tree, 32k native smoke finished, S3a DONE, or S3a job gone.
export KUBECONFIG=$HOME/.kube/voltagepark-ord1-gb300.yaml
REPO=/mnt/HC_Volume_106662354/home/joey/workspace/ohara
L(){ kubectl exec -n slurm login-1 -c sshd -- su - shubham -c "$1" < /dev/null 2>/dev/null; }
SKIP_SMOKE=${SKIP_SMOKE:-0}; SKIP_FLAG=${SKIP_FLAG:-0}
while :; do
  if [ "$SKIP_FLAG" = 0 ] && grep -rlq "long_rope_theta\|rope_theta_long" $REPO/ohara 2>/dev/null; then echo "EVENT flag $(date -u)"; grep -rn "long_rope_theta\|rope_theta_long" $REPO/ohara | head; exit 0; fi
  s=$(L "squeue -h -j 4660,4642 -o '%i %T'; test -f /data/users/shubham/ohara-ar/runs/s3a/DONE && echo S3A_DONE")
  if echo "$s" | grep -q S3A_DONE; then echo "EVENT s3a_done $(date -u)"; exit 0; fi
  if ! echo "$s" | grep -q "^4642 "; then echo "EVENT s3a_job_gone $(date -u): $s"; exit 0; fi
  if [ "$SKIP_SMOKE" = 0 ] && ! echo "$s" | grep -q "^4660 "; then echo "EVENT smoke_native_done $(date -u)"; exit 0; fi
  sleep 60
done
