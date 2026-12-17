#!/usr/bin/env bash
# Submit one arm from the same Base-1488 weights, with a fresh optimizer.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
case "${1:-}" in
    control|cnn) export ARM="$1" ;;
    *) echo "Usage: bash run_cnn_refinement.sh control|cnn" >&2; exit 2 ;;
esac
export PYTHON="${CNN_PYTHON:-$(dirname "$PWD")/depth/bin/python}"
export BASE="${CNN_BASE:-$PWD/exp/us3d_fold5_base_agl_e1500_20261207_034241_2246256/best.pth}"
export TRAIN=dataset/splits/us3d/train_fold5.txt
export VAL=dataset/splits/us3d/val_fold5.txt
mkdir -p logs
log=$(mktemp "$PWD/logs/refine_${ARM}_$(date +%Y%m%d_%H%M%S)_XXXXXX.log")
echo "Log: $log"
exec > >(tee -a "$log") 2>&1
echo "[$(date -Is)] arm=$ARM directory=$PWD python=$PYTHON source=$BASE"
[[ -x "$PYTHON" ]] || { echo "Missing interpreter, set CNN_PYTHON"; exit 1; }
for file in "$BASE" "$TRAIN" "$VAL" train.py; do
    [[ -s "$file" && -r "$file" ]] || { echo "Missing or unreadable: $file"; exit 1; }
done

job=$(sbatch --parsable --export=ALL --chdir="$PWD" \
    --partition=hiperf --nodelist=tesla-a100 --nodes=1 --ntasks=1 \
    --gres=gpu:a100:8 --cpus-per-task=16 --mem=80000 --time=10:00:00 \
    --job-name="refine-$ARM" --open-mode=append --output="$log" --error="$log" <<'SLURM'
#!/usr/bin/env bash
set -euo pipefail
trap 'rc=$?; echo "[$(date -Is)] job=$SLURM_JOB_ID exit=$rc"' EXIT
export OMP_NUM_THREADS=1
out="$PWD/exp/refine_${ARM}_${SLURM_JOB_ID}"
echo "[$(date -Is)] host=$(hostname) output=$out"
mkdir -p "$PWD/exp"
mkdir "$out"
"$PYTHON" -u - "$BASE" "$TRAIN" "$VAL" "$out/cities.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
import torch
from dataset.us3d import read_us3d_split
from prepare_agl_city_stats import validate_agl_city_stats

checkpoint, train, val, output = sys.argv[1:]
saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
args = saved['args']
if saved['epoch'] + 1 != 1488 or args.get('encoder') != 'vitb' or args.get('height_activation') != 'softplus':
    raise ValueError('Expected the original Base-1488 Softplus checkpoint')
stats = args['agl_city_stats']
validate_agl_city_stats(stats, train, 250.)
training = {Path(row[0]).stem for row in read_us3d_split(train)}
validation = sorted(Path(row[0]).stem for row in read_us3d_split(val))
digest = hashlib.sha256('\n'.join(validation).encode()).hexdigest()
if (len(training) != 5331 or training.intersection(validation)
        or digest != '20978fe05388ae23afd99f96a85958dc6a1e4cc1124276df26ed132f89fa5fc5'):
    raise ValueError('Expected the 5331/592 GeoPose fold 5 split')
Path(output).write_text(json.dumps(stats), encoding='utf-8')
print('Base-1488 and fold 5 verified')
PY

extra=()
if [[ "$ARM" == cnn ]]; then
    extra=(--cnn-refinement --cnn-lr 1e-4)
fi
"$PYTHON" -u -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 train.py \
    --dataset us3d --encoder vitb --train-split "$TRAIN" --val-split "$VAL" \
    --init-from "$BASE" --save-path "$out" --epochs 97 --train-steps 8000 \
    --bs 8 --micro-batch-size 8 --lr 5e-7 --lr-scheduler constant \
    --height-loss l1-agl --agl-city-stats "$out/cities.json" --height-activation softplus \
    --attention-backend sdpa --sampling-mode native --img-size 518 \
    --val-img-size 518 --val-tile-overlap 126 --val-tile-batch-size 4 \
    --height-crop-prob 0.6 --height-crop-mid-first-prob 0.5 --hflip-prob 0.5 \
    --zero-height-after-epochs 0 --max-depth 250 --num-workers 2 --seed 42 "${extra[@]}"
test -s "$out/latest.pth"
SLURM
)
job=${job%%;*}
echo "Submitted job $job, output $PWD/exp/refine_${ARM}_$job"
echo "tail -f '$log'"
echo "sacct -j $job --format=JobID,State,ExitCode,Elapsed"
