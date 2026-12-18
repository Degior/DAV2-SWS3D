#!/usr/bin/env bash
set -euo pipefail

export OPENCV_LOG_LEVEL=ERROR
export OMP_NUM_THREADS=1

if [[ "${1:-}" == --job ]]; then
    out="$PWD/exp/cnn_fusion_${FUSION_ARM}_${SLURM_JOB_ID}"
    mkdir -p "$PWD/exp"
    mkdir "$out"
    trap 'rc=$?; echo "[$(date -Is)] job=$SLURM_JOB_ID exit=$rc"' EXIT
    echo "[$(date -Is)] arm=$FUSION_ARM host=$(hostname) output=$out"

    "$FUSION_PYTHON" -u - "$FUSION_BASE" "$out/cities.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
import torch
from dataset.us3d import read_us3d_split
from prepare_agl_city_stats import validate_agl_city_stats

source, output = sys.argv[1:]
checkpoint = torch.load(source, map_location='cpu', weights_only=True)
args = checkpoint['args']
if (checkpoint['epoch'] + 1 != 1488 or args.get('encoder') != 'vitb'
        or args.get('height_activation') != 'softplus'):
    raise ValueError('Expected the original Base-1488 Softplus checkpoint')
train = 'dataset/splits/us3d/train_fold5.txt'
val = 'dataset/splits/us3d/val_fold5.txt'
stats = args['agl_city_stats']
validate_agl_city_stats(stats, train, 250.)
training = [Path(row[0]).stem for row in read_us3d_split(train)]
validation = sorted(Path(row[0]).stem for row in read_us3d_split(val))
digest = hashlib.sha256('\n'.join(validation).encode()).hexdigest()
if (len(training) != 5331 or len(set(training)) != 5331 or len(validation) != 592
        or set(training).intersection(validation)
        or digest != '20978fe05388ae23afd99f96a85958dc6a1e4cc1124276df26ed132f89fa5fc5'):
    raise ValueError('Expected the 5331/592 GeoPose fold 5 split')
Path(output).write_text(json.dumps(stats), encoding='utf-8')
print('Base-1488 and fold 5 verified', flush=True)
PY

    extra=()
    if [[ "$FUSION_ARM" == fusion ]]; then
        extra=(--cnn-fusion --cnn-pretrained "$FUSION_WEIGHTS" --cnn-backbone-lr 1e-5 --cnn-lr 1e-4)
    fi
    "$FUSION_PYTHON" -u -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 train.py \
        --dataset us3d --encoder vitb \
        --train-split dataset/splits/us3d/train_fold5.txt --val-split dataset/splits/us3d/val_fold5.txt \
        --init-from "$FUSION_BASE" --save-path "$out" --epochs 97 --train-steps 8000 \
        --bs 8 --micro-batch-size 8 --lr 5e-7 --lr-scheduler constant \
        --height-loss l1-agl --agl-city-stats "$out/cities.json" --height-activation softplus \
        --attention-backend sdpa --sampling-mode native --img-size 518 \
        --val-img-size 518 --val-tile-overlap 126 --val-tile-batch-size 4 \
        --height-crop-prob 0.6 --height-crop-mid-first-prob 0.5 --hflip-prob 0.5 \
        --zero-height-after-epochs 0 --max-depth 250 --num-workers 2 --seed 42 "${extra[@]}"

    "$FUSION_PYTHON" -u - "$out/latest.pth" <<'PY'
import sys
import torch
c = torch.load(sys.argv[1], map_location='cpu', weights_only=True)
if c.get('experiment_steps') != 8000:
    raise RuntimeError('The experiment did not complete 8000 updates')
print('Completed 8000 updates:', sys.argv[1], flush=True)
PY
    exit 0
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
arm="${1:-both}"
case "$arm" in control|fusion|both) ;; *) echo "Usage: bash run_cnn_fusion.sh control|fusion|both" >&2; exit 2 ;; esac
export FUSION_PYTHON="${FUSION_PYTHON:-/misc/home6/s0032/depth-dinov3/bin/python}"
export FUSION_BASE="${FUSION_BASE:-$PWD/exp/us3d_fold5_base_agl_e1500_20261207_034241_2246256/best.pth}"
export FUSION_WEIGHTS="${FUSION_WEIGHTS:-$(dirname "$PWD")/checkpoints/edgenext_small_usi.pth}"
[[ -x "$FUSION_PYTHON" ]] || { echo "Missing interpreter: $FUSION_PYTHON" >&2; exit 1; }
for file in "$FUSION_BASE" dataset/splits/us3d/train_fold5.txt dataset/splits/us3d/val_fold5.txt; do
    [[ -s "$file" && -r "$file" ]] || { echo "Missing or unreadable: $file" >&2; exit 1; }
done
if [[ "$arm" != control ]]; then
    [[ -s "$FUSION_WEIGHTS" ]] || { echo "Missing EdgeNeXt-S weights: $FUSION_WEIGHTS" >&2; exit 1; }
    "$FUSION_PYTHON" -c 'import timm; assert timm.__version__ == "1.0.22", "Install timm==1.0.22"'
fi
mkdir -p logs

submit() {
    local name="$1" dependency="${2:-}" job
    local dependencies=()
    if [[ -n "$dependency" ]]; then dependencies=(--dependency="afterok:$dependency"); fi
    job=$(sbatch --parsable --export="ALL,FUSION_ARM=$name" --chdir="$PWD" \
        --partition=hiperf --nodelist=tesla-a100 --nodes=1 --ntasks=1 \
        --gres=gpu:a100:8 --cpus-per-task=48 --mem=80000 --time=20:00:00 \
        --job-name="fusion-$name" --output="$PWD/logs/cnn_fusion_${name}_%j.log" \
        "${dependencies[@]}" "$PWD/run_cnn_fusion.sh" --job)
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]] || { echo "Invalid job ID: $job" >&2; return 1; }
    echo "$name job: $job; output: $PWD/exp/cnn_fusion_${name}_$job" >&2
    printf '%s\n' "$job"
}

if [[ "$arm" == both ]]; then
    control=$(submit control)
    fusion=$(submit fusion "$control")
    echo "Control: $control; fusion: $fusion (afterok:$control)"
else
    job=$(submit "$arm")
    echo "$arm: $job"
fi
