#!/usr/bin/env bash
set -euo pipefail

# 合并任务微调前推理测试脚本

CONFIG=${CONFIG:-/code/EdgeCrafter/ecdetpose/configs/ecdetpose/ecdetpose_l_coco.yml}
DET_CKPT=${DET_CKPT:-/code/EdgeCrafter/checkpoints/ecdet_l.pth}
POSE_CKPT=${POSE_CKPT:-/code/EdgeCrafter/checkpoints/ecpose_l.pth}
INPUT=${INPUT:-/code/EdgeCrafter/COCO_train2014_000000260482.jpg}
DEVICE=${DEVICE:-cuda:0}
SHARED_INIT=${SHARED_INIT:-det}

python /code/EdgeCrafter/ecdetpose/tools/inference/torch_inf.py \
  -c "${CONFIG}" \
  -i "${INPUT}" \
  -d "${DEVICE}" \
  --det-resume "${DET_CKPT}" \
  --pose-resume "${POSE_CKPT}" \
  --shared-init "${SHARED_INIT}" \
  "$@"
