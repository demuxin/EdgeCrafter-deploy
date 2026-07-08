#!/usr/bin/env bash
set -euo pipefail

CONFIG=${CONFIG:-/code/EdgeCrafter/ecdetpose/configs/ecdetpose/ecdetpose_l_person_car_animal_85_detonly_sample_10_stage2.yml}
RESUME=${RESUME:-/code/EdgeCrafter/outputs/ecdetpose_l_person_car_animal_85_detonly_sample_10/last.pth}
DEVICE=${DEVICE:-cuda:0}

python /code/EdgeCrafter/ecdetpose/train.py \
  -c "${CONFIG}" \
  -d "${DEVICE}" \
  -r "${RESUME}" \
  "$@"
