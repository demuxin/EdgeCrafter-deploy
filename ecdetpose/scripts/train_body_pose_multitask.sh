#!/usr/bin/env bash
set -euo pipefail

ROOT=/code/EdgeCrafter
CONFIG=${CONFIG:-${ROOT}/ecdetpose/configs/ecdetpose/ecdetpose_l_body_pose_multitask_ecdet_matched.yml}
OUTPUT_DIR=${OUTPUT_DIR:-${ROOT}/ecdetpose/output/ecdetpose_l_body_pose_multitask_det}
# CONFIG=${CONFIG:-${ROOT}/ecdetpose/configs/ecdetpose/ecdetpose_l_face_detk_multitask_ecdet_matched.yml}
# OUTPUT_DIR=${OUTPUT_DIR:-${ROOT}/ecdetpose/output/ecdetpose_l_face_detk_multitask_det_matched}
DET_CKPT=${DET_CKPT:-${ROOT}/checkpoints/ecdet_l.pth}
POSE_CKPT=${POSE_CKPT:-${ROOT}/checkpoints/ecpose_l.pth}
GPUS=${GPUS:-8}

# 随机种子
SEED=${SEED:-0}

# These variables must be present before Python imports torch. They constrain
# CUDA library choices that otherwise depend on runtime benchmarking or TF32.
export PYTHONHASHSEED="${SEED}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export NVIDIA_TF32_OVERRIDE=0

# 参数判断
case "${1:-train}" in
  train)
    # shift表示将位置参数（$1、$2、$3...）向左移动
    # || true表示即使最后没有参数了，也不报错，继续循环
    shift || true
    # if [ $((16 % GPUS)) -ne 0 ]; then
    #   echo "GPUS (${GPUS}) must divide total_batch_size (16)." >&2
    #   exit 2
    # fi
    mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/summary"
    # 是否多卡运行判断
    if [ "${GPUS}" -gt 1 ]; then
      exec torchrun --standalone --nproc_per_node="${GPUS}" \
        "${ROOT}/ecdetpose/train.py" \
        -c "${CONFIG}" \
        --det-tuning "${DET_CKPT}" \
        --pose-tuning "${POSE_CKPT}" \
        --shared-init det \
        --seed "${SEED}" \
        --deterministic \
        --output-dir "${OUTPUT_DIR}" \
        --summary-dir "${OUTPUT_DIR}/summary" \
        "$@"
    fi
    exec python "${ROOT}/ecdetpose/train.py" \
      -c "${CONFIG}" \
      -d "${DEVICE:-cuda:0}" \
      --det-tuning "${DET_CKPT}" \
      --pose-tuning "${POSE_CKPT}" \
      --shared-init pose \
      --seed "${SEED}" \
      --deterministic \
      --output-dir "${OUTPUT_DIR}" \
      --summary-dir "${OUTPUT_DIR}/summary" \
      "$@"
    ;;
  eval)
    shift || true
    RESUME=${RESUME:-${OUTPUT_DIR}/last.pth}
    test -f "${RESUME}" || { echo "Missing checkpoint: ${RESUME}" >&2; exit 1; }
    exec python "${ROOT}/ecdetpose/train.py" \
      -c "${CONFIG}" \
      -d "${DEVICE:-cuda:0}" \
      -r "${RESUME}" \
      --test-only \
      "$@"
    ;;
  recover)
    shift || true
    TUNING=${TUNING:-${OUTPUT_DIR}/last.pth}
    RECOVERY_OUTPUT_DIR=${RECOVERY_OUTPUT_DIR:-${OUTPUT_DIR}_recovered}
    test -f "${TUNING}" || { echo "Missing checkpoint: ${TUNING}" >&2; exit 1; }
    mkdir -p "${RECOVERY_OUTPUT_DIR}" "${RECOVERY_OUTPUT_DIR}/summary"
    if [ "${GPUS}" -gt 1 ]; then
      exec torchrun --standalone --nproc_per_node="${GPUS}" \
        "${ROOT}/ecdetpose/train.py" \
        -c "${CONFIG}" \
        -t "${TUNING}" \
        --output-dir "${RECOVERY_OUTPUT_DIR}" \
        --summary-dir "${RECOVERY_OUTPUT_DIR}/summary" \
        "$@"
    fi
    exec python "${ROOT}/ecdetpose/train.py" \
      -c "${CONFIG}" \
      -d "${DEVICE:-cuda:0}" \
      -t "${TUNING}" \
      --output-dir "${RECOVERY_OUTPUT_DIR}" \
      --summary-dir "${RECOVERY_OUTPUT_DIR}/summary" \
      "$@"
    ;;
  *)
    echo "Usage: $0 {train|eval|recover} [train.py overrides]" >&2
    exit 2
    ;;
esac

# # 终止
# pkill -f "ecdetpose_l_person_car_animal_85_detonly"
