#!/bin/bash
# Wait for S3b DONE + complete final full checkpoint, free its nodes, start S4 (ABF). Exit early (code 2) if the
# S3b supervisor dies without DONE, so a human/agent can look.
export KUBECONFIG=$HOME/.kube/voltagepark-ord1-gb300.yaml
L(){ kubectl exec -n slurm login-1 -c sshd -- su - shubham -c "$1" < /dev/null 2>/dev/null; }
O=/data/users/shubham/ohara-ar
while :; do
  s=$(L "test -f $O/runs/s3b/DONE && test -f $O/runs/s3b/ckpt/step_00002384/.metadata && grep -q '\"kind\": \"full\"' $O/runs/s3b/ckpt/step_00002384/trainer.json && echo READY; pgrep -f 'supervise.py --run-dir $O/runs/s3b ' > /dev/null && echo SUP")
  if echo "$s" | grep -q READY; then break; fi
  if ! echo "$s" | grep -q SUP; then echo "S3b supervisor not running and not DONE $(date -u)"; L "tail -n 8 $O/runs/s3b/supervise.log"; exit 2; fi
  sleep 60
done
echo "S3b ready $(date -u)"
L "J=\$(squeue -h -u shubham -n s3b -o %i); [ -n \"\$J\" ] && scancel \$J; for i in \$(seq 1 60); do squeue -h -u shubham -n s3b | grep -q . || break; sleep 5; done; squeue -h -u shubham -n s3b"
echo "starting S4 $(date -u)"
L "cd $O/runs/s4; export ABF='--set model.overrides.long_rope_theta=1e6'; bash start.sh 2>&1 | tail -6"
