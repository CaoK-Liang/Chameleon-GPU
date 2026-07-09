#!/usr/bin/env bash
set -euo pipefail

HIPPO_ROOT="${HIPPO_ROOT:-/root/Hippo-GPU-main}"
BUILD_DIR="${BUILD_DIR:-$HIPPO_ROOT/Transformer-CKKS/build-final}"
DEMO="$BUILD_DIR/demo_encoder_24layer"
LOG_DIR="${LOG_DIR:-$BUILD_DIR/final_runs}"
HE_THREADS="${HE_THREADS:-64}"
MPC_THREADS="${MPC_THREADS:-32}"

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
  local log_path="$LOG_DIR/$log_name"

  echo "Running $model seq=$seq layers=$layers"
  "$DEMO" \
    --model="$model" \
    --seq="$seq" \
    --layers="$layers" \
    --he-threads="$HE_THREADS" \
    --mpc-threads="$MPC_THREADS" \
    > "$log_path" 2>&1

  grep -E 'total\(measured\)|encoder_24layer_total_MSE_vs_plain_reference' "$log_path"
}

run_case bert-base 64 12 bert_base_64_layers12.log
run_case bert-base 128 12 bert_base_128_layers12.log
run_case bert-large 128 24 bert_large_128_layers24.log
