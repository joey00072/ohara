#!/bin/bash
# Snapshot this working tree (tracked + untracked, not ignored) to $OHARA_AR/opd/src/<stamp> on the GB300 cluster;
# prints the remote dir. Jobs run from a frozen snapshot, so later syncs never change a running job.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
STAMP=${1:-$(date -u +%m%d-%H%M%S)}
DEST=/data/users/shubham/ohara-ar/opd/src/$STAMP
git ls-files -co --exclude-standard ohara scripts examples tests docs pyproject.toml | grep -v -E '^(ref|runs|data)/' \
  | tar czf - -T - | KUBECONFIG=$HOME/.kube/voltagepark-ord1-gb300.yaml kubectl exec -i -n slurm login-1 -c sshd -- \
  su - shubham -c "mkdir -p $DEST && tar xzf - -C $DEST && echo $DEST"
