#!/usr/bin/env bash
set -euo pipefail

CONFIG=${CONFIG:-/code/EdgeCrafter/ecdetpose/configs/ecdetpose/ecdetpose_l_person_car_animal_85_detonly_sample_10.yml}
RESUME=${RESUME:-/code/EdgeCrafter/ecdetpose/output/ecdetpose_l_person_car_animal_85_416x768_sample_10_detonly/last.pth}
INPUT=${INPUT:-/code/EdgeCrafter/COCO_train2014_000000260482.jpg}
DEVICE=${DEVICE:-cuda:0}

python /code/EdgeCrafter/ecdetpose/tools/inference/torch_inf.py \
  -c "${CONFIG}" \
  -i "${INPUT}" \
  -d "${DEVICE}" \
  --resume "${RESUME}" \
  "$@"
