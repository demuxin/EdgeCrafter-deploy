#!/bin/bash
count=16
# 训练指令-----------------------------------------------
set -euo pipefail

export PYTORCH_JIT=0
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6
export OMP_NUM_THREADS=4
# 用于调试 CUDA 问题
# export CUDA_LAUNCH_BLOCKING=1

SCRIPT_DIR="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"

CONFIG="${SCRIPT_DIR}/configs/ecdet/ecdet_l_person_car_animal_85.yml"
OUTPUT_DIR=/code/EdgeCrafter/ecdetseg/output/ecdet_l_person_car_animal_85
mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/summary"

pretrained_model=/code/EdgeCrafter/checkpoints/ecdet_l.pth

nohup torchrun --standalone --nproc_per_node=8   "${SCRIPT_DIR}/train.py"   -c "${CONFIG}"   --use-amp   --seed=0   -t ${pretrained_model}   --output-dir "${OUTPUT_DIR}"   --summary-dir "${OUTPUT_DIR}/summary"   > /code/EdgeCrafter/ecdetseg/train${count}.txt 2>&1 &


# # 评估指令-----------------------------------------------
# set -euo pipefail

# export PYTORCH_JIT=0
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# export OMP_NUM_THREADS=4

# OUTPUT_DIR=/code/EdgeCrafter/ecdetseg/output/ecdet_l_person_car_animal_85_bs128_ep80_val
# mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/summary"

# model_path=/code/EdgeCrafter/ecdetseg/output/ecdet_l_person_car_animal_85_bs128_ep80_h416_w768/last.pth

# nohup torchrun --standalone --nproc_per_node=8   train.py   -c configs/ecdet/ecdet_l_person_car_animal_85.yml   --test-only   --use-amp   --seed=0   -t ${model_path}    --output-dir "${OUTPUT_DIR}"    --summary-dir "${OUTPUT_DIR}/summary"    > /code/EdgeCrafter/ecdetseg/val${count}.txt 2>&1 &


# # 二阶段低学习率精调-----------------------------------------------
# # 基于第一阶段 best.pth 继续榨性能，推荐优先使用这一段。
# # 与 resume 的区别：这里会重新开始一个更短、更低学习率的新阶段，而不是原样接着跑老日程。
# set -euo pipefail

# export PYTORCH_JIT=0
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# export OMP_NUM_THREADS=4

# STAGE1_DIR=/code/EdgeCrafter/ecdetseg/output/ecdet_l_person_car_animal_85_bs128
# OUTPUT_DIR=/code/EdgeCrafter/ecdetseg/output/ecdet_l_person_car_animal_85_stage2
# mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/summary"

# model_path=${STAGE1_DIR}/best.pth
# nohup torchrun --standalone --nproc_per_node=8    train.py    -c configs/ecdet/ecdet_l_person_car_animal_85_stage2.yml    --use-amp    --seed=0    -t ${model_path}    --output-dir "${OUTPUT_DIR}"    --summary-dir "${OUTPUT_DIR}/summary"    > /code/EdgeCrafter/ecdetseg/train_stage2.txt 2>&1 &

# # 真正断点续训-----------------------------------------------
# # 只有在第一阶段意外中断、想按原 schedule 接着跑时才用 resume。
# set -euo pipefail

# export PYTORCH_JIT=0
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# export OMP_NUM_THREADS=4

# OUTPUT_DIR=/code/EdgeCrafter/ecdetseg/output/ecdet_l_person_car_animal_85_bs128
# mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/summary"

# model_path=${OUTPUT_DIR}/last.pth
# nohup torchrun --standalone --nproc_per_node=8    train.py   -c configs/ecdet/ecdet_l_person_car_animal_85.yml    --use-amp    --seed=0    -r ${model_path}    --output-dir "${OUTPUT_DIR}"    --summary-dir "${OUTPUT_DIR}/summary"    > /code/EdgeCrafter/ecdetseg/train_resume.txt 2>&1 &
