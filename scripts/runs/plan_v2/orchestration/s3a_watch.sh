#!/bin/bash
# Wait for the S2 manifest job, then start the S2 supervisor on login-1 (no Python there: start.sh only runs the stdlib supervisor, as mid1).
export KUBECONFIG=$HOME/.kube/voltagepark-ord1-gb300.yaml
L(){ kubectl exec -n slurm login-1 -c sshd -- su - shubham -c "$1" < /dev/null; }
J=${1:?manifest job id}
while :; do
  st=$(L "sacct -j $J -X -n -o State | head -1" 2>/dev/null | tr -d ' ')
  case "$st" in
    COMPLETED) break ;;
    FAILED|CANCELLED*|TIMEOUT|OUT_OF_ME*|NODE_FAIL) echo "manifest job $J ended $st"; L "tail -n 20 /data/users/shubham/ohara-ar/plan_v2/logs/pv2-manifest-s3a-$J.log"; exit 2 ;;
  esac
  sleep 30
done
echo "manifest done $(date -u)"; L "cat /data/users/shubham/ohara-ar/plan_v2/logs/pv2-manifest-s3a-$J.log"
L "grep -q '^wrote ' /data/users/shubham/ohara-ar/plan_v2/logs/pv2-manifest-s3a-$J.log && test -s /data/users/shubham/ohara-ar/data/v2-s3a.json" || { echo "manifest log has no 'wrote'"; exit 3; }
echo "starting S3a $(date -u)"; L "bash /data/users/shubham/ohara-ar/runs/s3a/start.sh"
