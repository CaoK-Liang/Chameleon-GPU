#!/usr/bin/env bash
set -euo pipefail

ROOT="${HIPPO_ROOT:-/root/Hippo-GPU-main}"
JOBS="${JOBS:-112}"
HE_THREADS="${HE_THREADS:-64}"
MPC_THREADS="${MPC_THREADS:-32}"

export HIPPO_ROOT="${ROOT}"
export JOBS

"${ROOT}/scripts/verify_h800_phantom_no_seal_gpu.sh"
"${ROOT}/scripts/verify_h800_transformer_no_seal_dependency_gate.sh"

BUILD="${BUILD:-${ROOT}/Transformer-CKKS/build-h800-no-seal-phantom-boundary}" \
LAYERS="${LAYERS:-1}" \
MODEL="${MODEL:-bert-base}" \
SEQ="${SEQ:-64}" \
HE_THREADS="${HE_THREADS}" \
MPC_THREADS="${MPC_THREADS}" \
"${ROOT}/scripts/verify_h800_transformer_no_seal_regression.sh"

echo "H800 no-SEAL GPU verification completed."
