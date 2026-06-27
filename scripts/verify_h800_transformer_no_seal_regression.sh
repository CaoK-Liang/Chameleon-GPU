#!/usr/bin/env bash
set -euo pipefail

ROOT="${HIPPO_ROOT:-/root/Hippo-GPU-main}"
BUILD="${BUILD:-${ROOT}/Transformer-CKKS/build-h800-no-seal-phantom-boundary}"
LAYERS="${LAYERS:-1}"
MODEL="${MODEL:-bert-base}"
SEQ="${SEQ:-64}"
JOBS="${JOBS:-112}"
HE_THREADS="${HE_THREADS:-112}"
MPC_THREADS="${MPC_THREADS:-112}"
MSE_LIMIT="${MSE_LIMIT:-2e-4}"
MAX_ABS_LIMIT="${MAX_ABS_LIMIT:-6e-2}"
SOFTMAX_APPROX_MSE_LIMIT="${SOFTMAX_APPROX_MSE_LIMIT:-1e-8}"
LOG="${BUILD}/demo_encoder_24layer_no_seal_layers${LAYERS}.log"

BUILD="${BUILD}" "${ROOT}/scripts/verify_h800_transformer_no_seal_boundary.sh"

set +e
"${BUILD}/demo_encoder_24layer" \
  --model="${MODEL}" \
  --seq="${SEQ}" \
  --layers="${LAYERS}" \
  --he-threads="${HE_THREADS}" \
  --mpc-threads="${MPC_THREADS}" \
  --verbose >"${LOG}" 2>&1
status=$?
set -e
if [[ ${status} -ne 0 ]]; then
  echo "demo_encoder_24layer no-SEAL regression run failed; inspect ${LOG}" >&2
  tail -200 "${LOG}" >&2
  exit "${status}"
fi

final_line="$(grep -E 'encoder_24layer_total_MSE_vs_plain_reference=' "${LOG}" | tail -1 || true)"
if [[ -z "${final_line}" ]]; then
  echo "no final MSE line found in ${LOG}" >&2
  tail -80 "${LOG}" >&2
  exit 1
fi

final_mse="$(sed -E 's/.*encoder_24layer_total_MSE_vs_plain_reference=([^ ]+).*/\1/' <<<"${final_line}")"
final_max_abs="$(sed -E 's/.*max_abs_error=([^ ]+).*/\1/' <<<"${final_line}")"
softmax_approx_mse="$(
  grep -E 'mse_vs_euston_approx=' "${LOG}" \
    | sed -E 's/.*mse_vs_euston_approx=([^ ]+).*/\1/' \
    | awk 'BEGIN{max=0} {if ($1+0 > max) max=$1+0} END{printf "%.17g", max}'
)"

awk -v value="${final_mse}" -v limit="${MSE_LIMIT}" \
  'BEGIN{exit !((value + 0) <= (limit + 0))}' || {
    echo "final MSE ${final_mse} exceeds limit ${MSE_LIMIT}" >&2
    tail -80 "${LOG}" >&2
    exit 1
  }

awk -v value="${final_max_abs}" -v limit="${MAX_ABS_LIMIT}" \
  'BEGIN{exit !((value + 0) <= (limit + 0))}' || {
    echo "final max_abs_error ${final_max_abs} exceeds limit ${MAX_ABS_LIMIT}" >&2
    tail -80 "${LOG}" >&2
    exit 1
  }

awk -v value="${softmax_approx_mse}" -v limit="${SOFTMAX_APPROX_MSE_LIMIT}" \
  'BEGIN{exit !((value + 0) <= (limit + 0))}' || {
    echo "softmax Euston-approx MSE ${softmax_approx_mse} exceeds limit ${SOFTMAX_APPROX_MSE_LIMIT}" >&2
    tail -120 "${LOG}" >&2
    exit 1
  }

echo "Transformer no-SEAL H800 regression passed:"
echo "  log=${LOG}"
echo "  layers=${LAYERS} model=${MODEL} seq=${SEQ}"
echo "  final_mse=${final_mse} final_max_abs=${final_max_abs}"
echo "  softmax_approx_mse_max=${softmax_approx_mse}"
