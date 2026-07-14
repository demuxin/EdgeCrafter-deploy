#!/bin/bash
count=16

set -euo pipefail

export PYTORCH_JIT=0
export CUDA_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=4
# 用于调试 CUDA 问题
# export CUDA_LAUNCH_BLOCKING=1

SCRIPT_DIR="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"

CONFIG="${SCRIPT_DIR}/configs/ecpose/ecpose_l_coco.yml"

# 训练指令-----------------------------------------------
OUTPUT_DIR=/code/EdgeCrafter/ecdetseg/output/ecpose_l_coco
mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/summary"

pretrained_model=/code/EdgeCrafter/checkpoints/ecdet_l.pth

nohup torchrun --standalone --nproc_per_node=8   "${SCRIPT_DIR}/train.py"   \
    -c "${CONFIG}"   --use-amp   --seed=0   -t ${pretrained_model}   \
    --output-dir "${OUTPUT_DIR}"   --summary-dir "${OUTPUT_DIR}/summary"   \
    > "${OUTPUT_DIR}/train${count}.txt" 2>&1 &


# # 评估指令-----------------------------------------------
OUTPUT_DIR=/code/EdgeCrafter/ecpose/output/ecpose_l_coco_val
mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/summary"

model_path=/code/EdgeCrafter/checkpoints/ecpose_l.pth

nohup torchrun --standalone --nproc_per_node=4   "${SCRIPT_DIR}/train.py"   \
    -c "${CONFIG}"   --test-only   \
    --use-amp   --seed=0   -r ${model_path}    --output-dir "${OUTPUT_DIR}"    \
    --summary-dir "${OUTPUT_DIR}/summary"    \
    > "${OUTPUT_DIR}/val${count}.txt" 2>&1 &

