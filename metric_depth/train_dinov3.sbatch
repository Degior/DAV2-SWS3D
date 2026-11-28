#!/bin/bash
#SBATCH --job-name=us3d-dinov3
#SBATCH --partition=hiperf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-dinov3-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}/metric_depth"
: "${DINOV3_REPO:?Set DINOV3_REPO to the official DINOv3 checkout}"
: "${TRAIN_SPLIT:?Set TRAIN_SPLIT to the absolute path of the US3D training split}"
: "${VAL_SPLIT:?Set VAL_SPLIT to the absolute path of the US3D validation split}"
: "${RUN_DIR:?Set RUN_DIR to the output directory for this run}"
test -f "$DINOV3_REPO/dinov3/hub/backbones.py"
test -s "$TRAIN_SPLIT"
test -s "$VAL_SPLIT"

export PYTHONPATH="$DINOV3_REPO${PYTHONPATH:+:$PYTHONPATH}"
export OPENCV_LOG_LEVEL=ERROR OMP_NUM_THREADS=1

exec "${PYTHON_BIN:-python}" -u -m torch.distributed.run \
    --standalone --nnodes=1 --nproc-per-node=gpu train.py \
    --encoder "${ENCODER:-dinov3-vitl16-sat493m}" \
    --dataset us3d --sampling-mode native --height-loss berhu \
    --train-split "$TRAIN_SPLIT" --val-split "$VAL_SPLIT" \
    --save-path "$RUN_DIR" --epochs "${EPOCHS:-40}" \
    --bs "${BATCH_SIZE:-2}" --num-workers "${NUM_WORKERS:-2}" \
    --img-size 518 --val-img-size 518 --val-tile-overlap 126 --val-tile-batch-size 1 \
    "$@"
