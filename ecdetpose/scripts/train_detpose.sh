#!/usr/bin/env bash
set -euo pipefail

CONFIG=${CONFIG:-/code/EdgeCrafter/ecdetpose/configs/ecdetpose/ecdetpose_l_coco.yml}
DET_CKPT=${DET_CKPT:-/code/EdgeCrafter/checkpoints/ecdet_l.pth}
POSE_CKPT=${POSE_CKPT:-/code/EdgeCrafter/checkpoints/ecpose_l.pth}
DEVICE=${DEVICE:-cuda:0}
SHARED_INIT=${SHARED_INIT:-det}

python /code/EdgeCrafter/ecdetpose/train.py \
  -c "${CONFIG}" \
  -d "${DEVICE}" \
  --det-tuning "${DET_CKPT}" \
  --pose-tuning "${POSE_CKPT}" \
  --shared-init "${SHARED_INIT}" \
  "$@"
