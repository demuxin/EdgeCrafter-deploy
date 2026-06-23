#!/usr/bin/env bash
set -euo pipefail

ROOT=/code/EdgeCrafter
DATASET_ROOT=${DATASET_ROOT:-${ROOT}/dataset}
CONFIG=${CONFIG:-${ROOT}/ecpose/configs/ecpose/ecpose_l_coco.yml}
OUTPUT_DIR=${OUTPUT_DIR:-${ROOT}/ecpose/output/ecpose_l_coco}
CKPT=${CKPT:-${ROOT}/checkpoints/ecdet_l.pth}
GPUS=${GPUS:-8}
DEVICE=${DEVICE:-cuda:0}

case "${1:-train}" in
  train)
    shift || true
    mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/summary"

    if [ "${GPUS}" -gt 1 ]; then
      exec torchrun --standalone --nproc_per_node="${GPUS}" \
        "${ROOT}/ecpose/train.py" \
        -c "${CONFIG}" \
        -t "${CKPT}" \
        --use-amp \
        --seed=0 \
        --output-dir "${OUTPUT_DIR}" \
        --summary-dir "${OUTPUT_DIR}/summary" \
        "$@"
    fi

    exec python "${ROOT}/ecpose/train.py" \
      -c "${CONFIG}" \
      -d "${DEVICE}" \
      -t "${CKPT}" \
      --use-amp \
      --seed=0 \
      --output-dir "${OUTPUT_DIR}" \
      --summary-dir "${OUTPUT_DIR}/summary" \
      "$@"
    ;;

  eval)
    shift || true
    RESUME=${RESUME:-${OUTPUT_DIR}/last.pth}
    test -f "${RESUME}" || { echo "Missing checkpoint: ${RESUME}" >&2; exit 1; }

    exec python "${ROOT}/ecpose/train.py" \
      -c "${CONFIG}" \
      -d "${DEVICE}" \
      -r "${RESUME}" \
      --test-only \
      --use-amp \
      --seed=0 \
      "$@"
    ;;

  resume)
    shift || true
    RESUME=${RESUME:-${OUTPUT_DIR}/last.pth}
    test -f "${RESUME}" || { echo "Missing checkpoint: ${RESUME}" >&2; exit 1; }
    mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/summary"

    if [ "${GPUS}" -gt 1 ]; then
      exec torchrun --standalone --nproc_per_node="${GPUS}" \
        "${ROOT}/ecpose/train.py" \
        -c "${CONFIG}" \
        -r "${RESUME}" \
        --use-amp \
        --seed=0 \
        --output-dir "${OUTPUT_DIR}" \
        --summary-dir "${OUTPUT_DIR}/summary" \
        "$@"
    fi

    exec python "${ROOT}/ecpose/train.py" \
      -c "${CONFIG}" \
      -d "${DEVICE}" \
      -r "${RESUME}" \
      --use-amp \
      --seed=0 \
      --output-dir "${OUTPUT_DIR}" \
      --summary-dir "${OUTPUT_DIR}/summary" \
      "$@"
    ;;

  *)
    echo "Usage: $0 {train|eval|resume} [train.py overrides]" >&2
    echo "  train   - 从头开始训练（使用预训练权重）" >&2
    echo "  eval    - 评估模型（使用 OUTPUT_DIR/last.pth）" >&2
    echo "  resume  - 从断点续训（使用 OUTPUT_DIR/last.pth）" >&2
    exit 2
    ;;
esac

# # 终止
# pkill -f "ecdetpose_l_person_car_animal_85_detonly"