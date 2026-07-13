#!/usr/bin/env bash
set -euo pipefail
count=1

OUTPUT_DIR=/code/EdgeCrafter/ecdetpose/output/ecdetpose_l_person_car_animal_85_416x768_detonly
mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/summary"

export PYTORCH_JIT=0
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
export OMP_NUM_THREADS=4

CONFIG=${CONFIG:-/code/EdgeCrafter/ecdetpose/configs/ecdetpose/ecdetpose_l_person_car_animal_85_detonly.yml}
DET_CKPT=${DET_CKPT:-/code/EdgeCrafter/checkpoints/ecdet_l.pth}
POSE_CKPT=${POSE_CKPT:-/code/EdgeCrafter/checkpoints/ecpose_l.pth}
# DEVICE=${DEVICE:-cuda:0}
SHARED_INIT=${SHARED_INIT:-pose}

nohup torchrun --standalone --nproc_per_node=7  "/code/EdgeCrafter/ecdetpose/train.py" \
  -c "${CONFIG}" \
  --det-tuning "${DET_CKPT}" \
  --pose-tuning "${POSE_CKPT}" \
  --shared-init "${SHARED_INIT}" \
  --output-dir "${OUTPUT_DIR}" \
  --summary-dir "${OUTPUT_DIR}/summary" \
  "$@" > /code/EdgeCrafter/ecdetpose/train_detonly_person_car_animal_${count}.txt 2>&1 &


# # 终止
# pkill -f "ecdetpose_l_person_car_animal_85_detonly"

# # 评估指令-----------------------------------------------
# set -euo pipefail

# export PYTORCH_JIT=0
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
# export OMP_NUM_THREADS=7

# OUTPUT_DIR=/code/EdgeCrafter/ecdetpose/output/ecdetpose_l_person_car_animal_85_416x768_detonly_val
# mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/summary"

# model_path=/code/EdgeCrafter/ecdetpose/output/ecdetpose_l_person_car_animal_85_416x768_detonly/last.pth

# nohup torchrun --standalone --nproc_per_node=7   "/code/EdgeCrafter/ecdetpose/train.py"    \
#   -c /code/EdgeCrafter/ecdetpose/configs/ecdetpose/ecdetpose_l_person_car_animal_85_detonly.yml \
#   --test-only   --use-amp   --seed=0   -r ${model_path}    \
#   --output-dir "${OUTPUT_DIR}"    \
#   --summary-dir "${OUTPUT_DIR}/summary"    > /code/EdgeCrafter/ecdetpose/val${count}.txt 2>&1 &
