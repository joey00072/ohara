#!/bin/bash
# Plan v2 (S2) 13-gram decontamination: snapshot code in $OHARA_AR/plan_v2/decontam_code, output
# $OHARA_AR/data/decontam-v2. ROOT is a symlink view (root/<source>/<part> -> data/tokens/<source>/<part>)
# so exactly the complete parts are scanned (keys stay physical <source>/<part>/<stem>).
#   sbatch --export=ALL,STEP=evals   decontam_v2.sbatch
#   sbatch --export=ALL,STEP=scan --array=0-23 decontam_v2.sbatch    # resumable; i % 24
#   sbatch --export=ALL,STEP=report  decontam_v2.sbatch               # report + exclude-v2.json
# Parts appended later (never re-report launched parts: the boilerplate drop set would move), e.g.
#   N=$OHARA_AR/data/decontam-v2-r1; mkdir -p $N/root/fineweb_edu; ln -s $OHARA_AR/data/tokens/tokenizer.json $N/root/
#   ln -s $OHARA_AR/data/tokens/fineweb_edu/v2-001 $N/root/fineweb_edu/   # only parts with CLOSED
#   OUT=$N STEP=freeze sbatch --export=ALL decontam_v2.sbatch     # launch eval set minus launch drop set
#   OUT=$N STEP=scan sbatch --export=ALL --array=0-7 decontam_v2.sbatch
#   OUT=$N STEP=report NAME=exclude-new.json sbatch --export=ALL decontam_v2.sbatch
#   OUT=$N STEP=merge NAME=exclude-v2-r1.json sbatch --export=ALL decontam_v2.sbatch  # BASE + new keys only
# (Set variables in the environment: sbatch --export splits on commas.)
#SBATCH -p main
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH -J pv2-decon
#SBATCH -o /data/users/shubham/ohara-ar/plan_v2/logs/%x-%A_%a.log
set -euo pipefail
OHARA_AR=/data/users/shubham/ohara-ar
. $OHARA_AR/ohara/scripts/cluster/env_pretrain.sh
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
OUT=${OUT:-$OHARA_AR/data/decontam-v2}
ROOT=${ROOT:-$OUT/root}
SOURCES=${SOURCES:-$(ls $ROOT | grep -v tokenizer.json | paste -sd,)}
PARTS=${PARTS:-mid1-000,v2-001,v2-002,v2-003,part-000}
NAME=${NAME:-exclude-v2.json}
BASE=${BASE:-$OHARA_AR/data/decontam-v2}
D="$PRETRAIN_VENV/bin/python -I $OHARA_AR/plan_v2/decontam_code/decontam.py"
A=(--root $ROOT --out $OUT --sources $SOURCES --parts $PARTS)
W=${WORKERS:-7}
echo "node $(hostname) step=${STEP:-scan} task=${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1} sources=$SOURCES parts=$PARTS $(date -u)"
case ${STEP:-scan} in
  evals)
    unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
    HF_TOKEN="$(cat $OHARA_AR/secrets/hf_token)"; export HF_TOKEN
    export HF_HOME=/tmp/ohara-decon-$SLURM_JOB_ID HF_HUB_DISABLE_PROGRESS_BARS=1; trap 'rm -rf $HF_HOME' EXIT
    nice -n 19 $D evals --root $ROOT --out $OUT ;;
  scan) nice -n 19 ionice -c 3 $D scan "${A[@]}" --task ${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1} --workers $W ;;
  report)
    nice -n 19 $D report "${A[@]}" ${EXTRA:-}
    nice -n 19 $D exclude "${A[@]}" --workers ${XWORKERS:-3} --name $NAME ;;  # mmaps whole shards: 7 workers hit 16.4G (P42)
  freeze)  # eval n-grams of BASE minus BASE's dropped boilerplate n-grams (frozen policy for new parts)
    $PRETRAIN_VENV/bin/python -I -c "import numpy as np, sys; b, o = sys.argv[1:]; e = np.load(b + '/eval_ngrams.npz')
k = ~np.isin(e['hashes'], np.load(b + '/dropped_ngrams.npy'))
np.savez(o + '/eval_ngrams.npz', hashes=e['hashes'][k], tasks=e['tasks'][k], names=e['names']); print(int(k.sum()), 'of', k.size)" $BASE $OUT ;;
  merge)  # BASE's exclude file + the new parts' keys (an existing key must not change)
    $PRETRAIN_VENV/bin/python -I -c "import json, sys; a, b, o = sys.argv[1:]; x = json.load(open(a)); y = json.load(open(b))
assert not set(x) & set(y), sorted(set(x) & set(y))[:5]
x.update(y); json.dump(dict(sorted(x.items())), open(o, 'w')); print(len(x), 'shards ->', o)" \
      $BASE/${BASE_NAME:-exclude-v2.json} $OUT/exclude-new.json $OUT/$NAME ;;
  verify)  # every BASE entry byte-identical in OUT/NAME; report what NAME adds
    $PRETRAIN_VENV/bin/python -I -c "import json, sys; a, b = sys.argv[1:]; ta, tb = open(a).read(), open(b).read()
x, y = json.loads(ta), json.loads(tb)
bad = [k for k in x if json.dumps({k: x[k]})[1:-1] not in tb or y.get(k) != x[k]]
assert not bad and set(x) <= set(y), bad[:5]
new = {k: y[k] for k in set(y) - set(x)}; parts = {}
for k, r in new.items():
    c = parts.setdefault(k.rsplit('/', 1)[0], [0, 0]); c[0] += len(r); c[1] += sum(e - s for s, e in r)
print('OK', len(x), 'base keys identical;', len(new), 'new keys'); [print(p, n, 'docs', t, 'tokens') for p, (n, t) in sorted(parts.items())]" \
      $BASE/${BASE_NAME:-exclude-v2.json} $OUT/$NAME ;;
  *) echo "STEP: evals | scan | report | freeze | merge | verify"; exit 2 ;;
esac
echo "done $(date -u)"
