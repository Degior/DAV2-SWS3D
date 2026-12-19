#!/usr/bin/env bash
set -euo pipefail
export OPENCV_LOG_LEVEL=ERROR
export OMP_NUM_THREADS=1

if [[ "${1:-}" == --job ]]; then
    echo "[$(date -Is)] arm=$LOSS_ABLATION_ARM host=$(hostname) batch=$LOSS_ABLATION_BATCH"
    exec "$LOSS_ABLATION_PYTHON" -u loss_ablation.py run \
        --batch "$LOSS_ABLATION_BATCH" --arm "$LOSS_ABLATION_ARM"
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export LOSS_ABLATION_PYTHON="${LOSS_ABLATION_PYTHON:-/misc/home6/s0032/depth-dinov3/bin/python}"
source_checkpoint="${LOSS_ABLATION_SOURCE:-$PWD/exp/cnn_fusion_fusion_21217948/best.pth}"
[[ -x "$LOSS_ABLATION_PYTHON" ]] || { echo "Missing Python: $LOSS_ABLATION_PYTHON" >&2; exit 1; }
[[ -s "$source_checkpoint" ]] || { echo "Missing source checkpoint: $source_checkpoint" >&2; exit 1; }
"$LOSS_ABLATION_PYTHON" -c 'import timm; assert timm.__version__ == "1.0.22", "Install timm==1.0.22"'
mkdir -p logs exp
export LOSS_ABLATION_BATCH="$PWD/exp/crop_rmse_ablation_$(date +%Y%m%d_%H%M%S)_$$"
"$LOSS_ABLATION_PYTHON" -u loss_ablation.py prepare \
    --source "$source_checkpoint" --batch "$LOSS_ABLATION_BATCH"

previous=""
for arm in control a b c; do
    dependency=()
    if [[ -n "$previous" ]]; then dependency=(--dependency="afterok:$previous"); fi
    job=$(sbatch --parsable --export="ALL,LOSS_ABLATION_ARM=$arm" --chdir="$PWD" \
        --partition=hiperf --nodelist=tesla-a100 --nodes=1 --ntasks=1 \
        --gres=gpu:a100:8 --cpus-per-task=48 --mem=80000 --time=20:00:00 \
        --job-name="loss-$arm" --output="$PWD/logs/crop_rmse_${arm}_%j.log" \
        "${dependency[@]}" "$PWD/run_crop_rmse_ablation.sh" --job)
    job=${job%%;*}
    [[ "$job" =~ ^[0-9]+$ ]] || { echo "Invalid job ID: $job" >&2; exit 1; }
    echo "$arm job: $job; output: $LOSS_ABLATION_BATCH/$arm"
    previous="$job"
done
echo "Batch: $LOSS_ABLATION_BATCH"
