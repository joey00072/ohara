#!/bin/bash
#SBATCH -J ohara-chat -p main -N 1 -n 1 -w worker-17 --gres=gpu:1 -c 16 --mem=200G --time=12:00:00
#SBATCH -o /data/users/shubham/ohara-ar/runs/chat/serve-%j.log
# OpenAI-compatible chat server for the release SFT model (ohara.serve). Port 8000 on worker-17.
OHARA_AR=/data/users/shubham/ohara-ar
cd $OHARA_AR/runs/chat/code
. scripts/cluster/env_pretrain.sh
export PYTHONPATH=$PWD HF_HUB_OFFLINE=1
export OHARA_SERVE_PRESENCE_PENALTY=1.0
exec "$PRETRAIN_VENV/bin/python" scripts/eval/serve.py --ckpt $OHARA_AR/runs/sft/ckpt/step_00006484 \
  --port 8000 --host 0.0.0.0 --device cuda:0 --name ohara-d28-a1b-sft
