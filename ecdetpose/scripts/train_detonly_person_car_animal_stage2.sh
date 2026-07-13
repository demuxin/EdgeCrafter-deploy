#!/usr/bin/env bash
set -euo pipefail
count=1

OUTPUT_DIR=/code/EdgeCrafter/ecdetpose/output/ecdetpose_l_person_car_animal_85_416x768_detonly_stage2
mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/summary"

export PYTORCH_JIT=0
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
export OMP_NUM_THREADS=4

CONFIG=${CONFIG:-/code/EdgeCrafter/ecdetpose/configs/ecdetpose/ecdetpose_l_person_car_animal_85_detonly_stage2.yml}
TUNING=${TUNING:-${RESUME:-/code/EdgeCrafter/ecdetpose/output/ecdetpose_l_person_car_animal_85_416x768_detonly/last.pth}}
# DEVICE=${DEVICE:-cuda:0}


nohup torchrun --standalone --nproc_per_node=7  "/code/EdgeCrafter/ecdetpose/train.py" \
  -c "${CONFIG}" \
  -t "${TUNING}" \
  --output-dir "${OUTPUT_DIR}" \
  --summary-dir "${OUTPUT_DIR}/summary" \
  "$@" > /code/EdgeCrafter/ecdetpose/train_detonly_person_car_animal_stage2${count}.txt 2>&1 &
