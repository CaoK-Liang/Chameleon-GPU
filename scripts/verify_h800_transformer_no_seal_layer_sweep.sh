#!/usr/bin/env bash
set -euo pipefail

ROOT="${HIPPO_ROOT:-/root/Hippo-GPU-main}"
MODE="${MODE:-standalone}"
LAYERS_LIST="${LAYERS_LIST:-1 2 4}"
MODEL="${MODEL:-bert-base}"
SEQ="${SEQ:-64}"
JOBS="${JOBS:-112}"
HE_THREADS="${HE_THREADS:-16}"
MPC_THREADS="${MPC_THREADS:-16}"
HIDDEN_STD="${HIDDEN_STD:-1.0}"
WEIGHT_STD="${WEIGHT_STD:-0.02}"
SHARE_MASK_STD="${SHARE_MASK_STD:-1.0}"
SOFTMAX_APPROX_MSE_LIMIT="${SOFTMAX_APPROX_MSE_LIMIT:-1e-5}"

for layers in ${LAYERS_LIST}; do
  case "${layers}" in
    1)
      mse_limit="${MSE_LIMIT_L1:-2e-4}"
      max_abs_limit="${MAX_ABS_LIMIT_L1:-6e-2}"
      ;;
    2)
      mse_limit="${MSE_LIMIT_L2:-1e-3}"
      max_abs_limit="${MAX_ABS_LIMIT_L2:-1.2e-1}"
      ;;
    4)
      mse_limit="${MSE_LIMIT_L4:-5e-3}"
      max_abs_limit="${MAX_ABS_LIMIT_L4:-3e-1}"
      ;;
    8)
      mse_limit="${MSE_LIMIT_L8:-5e-2}"
      max_abs_limit="${MAX_ABS_LIMIT_L8:-1.0}"
      ;;
    12)
      mse_limit="${MSE_LIMIT_L12:-1.5e-1}"
      max_abs_limit="${MAX_ABS_LIMIT_L12:-1.8}"
      ;;
    24)
      mse_limit="${MSE_LIMIT_L24:-8e-1}"
      max_abs_limit="${MAX_ABS_LIMIT_L24:-4.0}"
      ;;
    *)
      mse_limit="${MSE_LIMIT:-5e-2}"
      max_abs_limit="${MAX_ABS_LIMIT:-1.0}"
      ;;
  esac

  echo "Running no-SEAL ${MODE} layer sweep: layers=${layers}"
  if [[ "${MODE}" == "2pc" || "${MODE}" == "sci" ]]; then
    LAYERS="${layers}" \
    MODEL="${MODEL}" \
    SEQ="${SEQ}" \
    JOBS="${JOBS}" \
    HE_THREADS="${HE_THREADS}" \
    MPC_THREADS="${MPC_THREADS}" \
    HIDDEN_STD="${HIDDEN_STD}" \
    WEIGHT_STD="${WEIGHT_STD}" \
    SHARE_MASK_STD="${SHARE_MASK_STD}" \
    MSE_LIMIT="${mse_limit}" \
    MAX_ABS_LIMIT="${max_abs_limit}" \
      "${ROOT}/scripts/verify_h800_transformer_no_seal_sci_loopback.sh"
  elif [[ "${MODE}" == "standalone" ]]; then
    LAYERS="${layers}" \
    MODEL="${MODEL}" \
    SEQ="${SEQ}" \
    JOBS="${JOBS}" \
    HE_THREADS="${HE_THREADS}" \
    MPC_THREADS="${MPC_THREADS}" \
    MSE_LIMIT="${mse_limit}" \
    MAX_ABS_LIMIT="${max_abs_limit}" \
    SOFTMAX_APPROX_MSE_LIMIT="${SOFTMAX_APPROX_MSE_LIMIT}" \
      "${ROOT}/scripts/verify_h800_transformer_no_seal_regression.sh"
  else
    echo "MODE must be standalone or 2pc, got ${MODE}" >&2
    exit 1
  fi
done

echo "Transformer no-SEAL layer sweep passed: mode=${MODE} layers=${LAYERS_LIST}"
