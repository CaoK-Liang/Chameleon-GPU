#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CHAMELEON_ROOT="${CHAMELEON_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}"
BUILD_DIR="${BUILD_DIR:-$CHAMELEON_ROOT/Transformer-CKKS/build-final}"
DEMO="$BUILD_DIR/demo_encoder_24layer"
LOG_DIR="${LOG_DIR:-$BUILD_DIR/final_runs}"
HE_THREADS="${HE_THREADS:-64}"
MPC_THREADS="${MPC_THREADS:-32}"
LAYERS_MODE="${LAYERS_MODE:-full}"

if [[ ! -x "$DEMO" ]]; then
  echo "Missing executable: $DEMO" >&2
  echo "Build it first with the commands in README.md." >&2
  exit 1
fi

mkdir -p "$LOG_DIR"

run_case() {
  local model="$1"
  local seq="$2"
  local layers="$3"
  local log_name="$4"
  if [[ "${LAYERS_MODE}" == "smoke" ]]; then
    layers=1
  fi
  local log_path="$LOG_DIR/$log_name"

  echo "Running $model seq=$seq layers=$layers"
  "$DEMO" \
    --model="$model" \
    --seq="$seq" \
    --layers="$layers" \
    --he-threads="$HE_THREADS" \
    --mpc-threads="$MPC_THREADS" \
    > "$log_path" 2>&1

  grep -E 'total\(measured\)|phase-profile-total' "$log_path" | tail -n 2
}

run_case gpt2 64 12 gpt2_64.log
run_case bert-base 128 12 bert_base_128.log
run_case bert-large 128 24 bert_large_128.log
