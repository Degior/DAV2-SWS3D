#!/bin/bash
#SBATCH --job-name=us3d-dinov3
#SBATCH --partition=hiperf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-dinov3-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}/metric_depth"
: "${DINOV3_REPO:=$HOME/dinov3-meta}"
: "${PYTHON_BIN:=$HOME/depth-dinov3/bin/python}"
: "${TRAIN_SPLIT:=$PWD/dataset/splits/us3d/train_fold5.txt}"
: "${VAL_SPLIT:=$PWD/dataset/splits/us3d/val_fold5.txt}"
: "${RUN_DIR:=$PWD/exp/us3d_dinov3_sat_528_${SLURM_JOB_ID}}"
command -v "$PYTHON_BIN" >/dev/null
test -f "$DINOV3_REPO/dinov3/hub/backbones.py"
test -s "$TRAIN_SPLIT"
test -s "$VAL_SPLIT"

export PYTHONPATH="$DINOV3_REPO${PYTHONPATH:+:$PYTHONPATH}"
export OPENCV_LOG_LEVEL=ERROR OMP_NUM_THREADS=1

exec "$PYTHON_BIN" -u -m torch.distributed.run \
    --standalone --nnodes=1 --nproc-per-node=gpu train.py \
    --encoder "${ENCODER:-dinov3-vitl16-sat493m}" \
    --dataset us3d --sampling-mode native --height-loss berhu \
    --train-split "$TRAIN_SPLIT" --val-split "$VAL_SPLIT" \
    --save-path "$RUN_DIR" --epochs "${EPOCHS:-40}" \
    --bs "${BATCH_SIZE:-2}" --num-workers "${NUM_WORKERS:-8}" \
    --val-tile-overlap 126 --val-tile-batch-size 1 \
    "$@"
