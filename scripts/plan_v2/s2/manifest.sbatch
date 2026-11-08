#!/bin/bash
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH -J pv2-manifest
#SBATCH -o /data/users/shubham/ohara-ar/plan_v2/logs/%x-%j.log
# Build data/v2-s2.json (+ v2-s2.exclude.json, logical keys) from the decontam-v2 exclusions; plan_v2/make_manifest.py.
# Extra args pass through (e.g. --phase-b-start 30e9 --require swallow_code_v2/v2-001,...).
set -euo pipefail
O=/data/users/shubham/ohara-ar
python3 -I $O/plan_v2/code/make_manifest.py --stage s2 --root $O/data/tokens \
  --exclude ${EXCLUDE:-$O/data/decontam-v2/exclude-v2.json} --scan-root ${SCAN_ROOT:-$O/data/decontam-v2/root} ${SCANNED:+--scanned $SCANNED} --out ${OUT:-$O/data/v2-s2.json} "$@"
