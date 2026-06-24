#!/bin/bash
count=0
# # 训练指令-----------------------------------------------
# set -euo pipefail

# export PYTORCH_JIT=0
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# export OMP_NUM_THREADS=4

# OUTPUT_DIR=/code/EdgeCrafter/ecdetseg/output/ecdet_l_person_car_animal_85_bs128
# mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/summary"

# pretrained_model=/code/EdgeCrafter/checkpoints/ecdet_l.pth

# nohup torchrun --standalone --nproc_per_node=8   train.py   -c configs/ecdet/ecdet_l_person_car_animal_85.yml   --use-amp   --seed=0   -t ${pretrained_model}   --output-dir "${OUTPUT_DIR}"   --summary-dir "${OUTPUT_DIR}/summary"   > /code/EdgeCrafter/ecdetseg/train${count}.txt 2>&1 &


# 评估指令-----------------------------------------------
set -euo pipefail

export PYTORCH_JIT=0
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_NUM_THREADS=4

OUTPUT_DIR=/code/EdgeCrafter/ecdetseg/output/ecdet_l_person_car_animal_85_bs128_val
mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/summary"

model_path=/code/EdgeCrafter/ecdetseg/output/ecdet_l_person_car_animal_85_bs128/best.pth

nohup torchrun --standalone --nproc_per_node=8   train.py   -c configs/ecdet/ecdet_l_person_car_animal_85.yml --test-only  --use-amp   --seed=0   -t ${model_path}   --output-dir "${OUTPUT_DIR}"   --summary-dir "${OUTPUT_DIR}/summary"   > /code/EdgeCrafter/ecdetseg/val${count}.txt 2>&1 &
