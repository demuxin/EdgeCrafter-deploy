#!/usr/bin/env bash
set -euo pipefail

CONFIG=${CONFIG:-/code/EdgeCrafter/ecdetpose/configs/ecdetpose/ecdetpose_l_person_car_animal_85_detonly_stage2.yml}
RESUME=${RESUME:-/code/EdgeCrafter/ecdetpose/output/ecdetpose_l_person_car_animal_85_416x768_detonly_stage2/best.pth}
INPUT=${INPUT:-/code/EdgeCrafter/dataset/person_car_animal/quantization/cluster_0061.jpg}
DEVICE=${DEVICE:-cuda:0}

python /code/EdgeCrafter/ecdetpose/tools/inference/torch_inf.py \
  -c "${CONFIG}" \
  -i "${INPUT}" \
  -d "${DEVICE}" \
  --resume "${RESUME}" \
  "$@"
