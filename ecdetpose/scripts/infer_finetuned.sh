#!/usr/bin/env bash
set -euo pipefail

# 合并任务微调后推理测试脚本

CONFIG=${CONFIG:-/code/EdgeCrafter/ecdetpose/configs/ecdetpose/ecdetpose_l_body_pose_multitask.yml}
RESUME=${RESUME:-/code/EdgeCrafter/ecdetpose/output/ecdetpose_l_body_pose_multitask_recovered/last.pth}
INPUT=${INPUT:-/code/EdgeCrafter/47.jpg}
DEVICE=${DEVICE:-cuda:0}

python /code/EdgeCrafter/ecdetpose/tools/inference/torch_inf.py \
  -c "${CONFIG}" \
  -i "${INPUT}" \
  -d "${DEVICE}" \
  --resume "${RESUME}" \
  "$@"
