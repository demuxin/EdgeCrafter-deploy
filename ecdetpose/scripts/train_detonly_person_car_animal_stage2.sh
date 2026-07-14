#!/usr/bin/env bash
set -euo pipefail
count=1

export PYTORCH_JIT=0
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
export OMP_NUM_THREADS=4

CONFIG=${CONFIG:-/code/EdgeCrafter/ecdetpose/configs/ecdetpose/ecdetpose_l_person_car_animal_85_detonly_stage2.yml}

# 训练脚本-----------------------------------------------
OUTPUT_DIR=/code/EdgeCrafter/ecdetpose/output/ecdetpose_l_person_car_animal_85_416x768_detonly_stage2
mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/summary"
TUNING=${TUNING:-${RESUME:-/code/EdgeCrafter/ecdetpose/output/ecdetpose_l_person_car_animal_85_416x768_detonly/last.pth}}
# DEVICE=${DEVICE:-cuda:0}


nohup torchrun --standalone --nproc_per_node=7  "/code/EdgeCrafter/ecdetpose/train.py" \
  -c "${CONFIG}" \
  -t "${TUNING}" \
  --output-dir "${OUTPUT_DIR}" \
  --summary-dir "${OUTPUT_DIR}/summary" \
  "$@" > "${OUTPUT_DIR}/train_detonly_person_car_animal_stage2${count}.txt" 2>&1 &


# 验证脚本(检测任务)-----------------------------------------------
OUTPUT_DIR=/code/EdgeCrafter/ecdetpose/output/ecdetpose_l_person_car_animal_85_416x768_detonly_stage2_val
mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/summary"

MODEL_PATH=/code/EdgeCrafter/ecdetpose/output/ecdetpose_l_person_car_animal_85_416x768_detonly_stage2/best.pth
# DEVICE=${DEVICE:-cuda:0}


nohup torchrun --standalone --nproc_per_node=7  "/code/EdgeCrafter/ecdetpose/train.py" \
  -c "${CONFIG}" \
  -r "${MODEL_PATH}" \
  --test-only \
  --output-dir "${OUTPUT_DIR}" \
  --summary-dir "${OUTPUT_DIR}/summary" \
  "$@" > "${OUTPUT_DIR}/val${count}.txt" 2>&1 &


# 验证脚本(关键点任务)-----------------------------------------------
CONFIG=/code/EdgeCrafter/ecdetpose/configs/ecdetpose/ecdetpose_l_coco.yml

OUTPUT_DIR=/code/EdgeCrafter/ecdetpose/output/ecdetpose_l_person_car_animal_85_416x768_detonly_stage2_val
mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/summary"

MODEL_PATH=/code/EdgeCrafter/ecdetpose/output/ecdetpose_l_person_car_animal_85_416x768_detonly_stage2/best.pth
# DEVICE=${DEVICE:-cuda:0}


nohup torchrun --standalone --nproc_per_node=7  "/code/EdgeCrafter/ecdetpose/train.py" \
  -c "${CONFIG}" \
  -r "${MODEL_PATH}" \
  --test-only \
  --output-dir "${OUTPUT_DIR}" \
  --summary-dir "${OUTPUT_DIR}/summary" \
  -u val_dataloader.total_batch_size=56 \
  "$@" > "${OUTPUT_DIR}/val${count}.txt" 2>&1 &