#!/bin/bash
# Build manifests (mid1 + val) once every mid1-000 part is CLOSED, then start the supervisor.
set -euo pipefail
O=/data/users/shubham/ohara-ar; R=$O/runs/mid1; cd $O
. $O/ohara/scripts/cluster/env_pretrain.sh > /dev/null
EXC=""; [ -f $O/data/decontam/exclude-mid1.json ] && EXC="--exclude $O/data/decontam/exclude-mid1.json"
uv run python $R/code/scripts/data/prepare.py manifest --root $O/data/tokens --mix mid1 --out $O/data/mid1.json $EXC
uv run python $R/code/scripts/data/prepare.py manifest --root $O/data/tokens --mix val --out $O/data/val.json
test -f $O/runs/stage1/ckpt/step_00029669/.metadata
bash $R/start.sh
