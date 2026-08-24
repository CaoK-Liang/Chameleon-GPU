#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CHAMELEON_ROOT="${CHAMELEON_ROOT:-$(cd -- "$SCRIPT_DIR/.." && pwd)}"
EZPC_ROOT="${EZPC_ROOT:-/root/EzPC}"
if [[ -d "$EZPC_ROOT/SCI/build-ninja/install" ]]; then
  DEFAULT_SCI_INSTALL_PREFIX="$EZPC_ROOT/SCI/build-ninja/install"
else
  DEFAULT_SCI_INSTALL_PREFIX="$EZPC_ROOT/SCI/build/install"
fi
SCI_INSTALL_PREFIX="${SCI_INSTALL_PREFIX:-$DEFAULT_SCI_INSTALL_PREFIX}"

BUILD_DIR="${BUILD_DIR:-$CHAMELEON_ROOT/Transformer-CKKS/build-final-2pc}"
DEMO="$BUILD_DIR/demo_encoder_24layer"
LOG_DIR="${LOG_DIR:-$BUILD_DIR/two_party_loopback}"
MODEL="${MODEL:-gpt2}"
SEQ="${SEQ:-64}"
LAYERS="${LAYERS:-1}"
HE_THREADS="${HE_THREADS:-64}"
MPC_THREADS="${MPC_THREADS:-32}"
ADDRESS="${ADDRESS:-127.0.0.1}"
PORT="${PORT:-18000}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-900}"
BUILD_IF_MISSING="${BUILD_IF_MISSING:-1}"
CUDA_ARCH="${CHAMELEON_CUDA_ARCHITECTURES:-89}"

build_if_needed() {
  if [[ -x "$DEMO" || "$BUILD_IF_MISSING" == "0" ]]; then
    return
  fi
  cmake -S "$CHAMELEON_ROOT/Transformer-CKKS" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCHAMELEON_ROOT="$CHAMELEON_ROOT" \
    -DCHAMELEON_ENABLE_CUDA=ON \
    -DCHAMELEON_USE_OPENBLAS=OFF \
    -DCHAMELEON_ENABLE_PHANTOM=ON \
    -DCHAMELEON_PHANTOM_FHE_ROOT="${CHAMELEON_PHANTOM_FHE_ROOT:-/root/phantom-fhe-main}" \
    -DCHAMELEON_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DTRANSFORMER_CKKS_USE_EZPC_SCI=ON \
    -DEZPC_ROOT="$EZPC_ROOT" \
    -DSCI_INSTALL_PREFIX="$SCI_INSTALL_PREFIX"
  cmake --build "$BUILD_DIR" --target demo_encoder_24layer -j "${BUILD_JOBS:-8}"
}

require_ready() {
  if [[ ! -x "$DEMO" ]]; then
    echo "Missing executable: $DEMO" >&2
    echo "Set BUILD_IF_MISSING=1 or build the SCI-enabled target first." >&2
    exit 1
  fi
  if [[ ! -d "$SCI_INSTALL_PREFIX/include" || ! -d "$SCI_INSTALL_PREFIX/lib" ]]; then
    echo "SCI install prefix is incomplete: $SCI_INSTALL_PREFIX" >&2
    exit 1
  fi
}

run_party() {
  local party="$1"
  local log_path="$2"
  timeout "${TIMEOUT_SECONDS}s" "$DEMO" \
    --two-party \
    --party="$party" \
    --address="$ADDRESS" \
    --port="$PORT" \
    --model="$MODEL" \
    --seq="$SEQ" \
    --layers="$LAYERS" \
    --he-threads="$HE_THREADS" \
    --mpc-threads="$MPC_THREADS" \
    > "$log_path" 2>&1
}

build_if_needed
require_ready
mkdir -p "$LOG_DIR"

ALICE_LOG="$LOG_DIR/alice_${MODEL}_seq${SEQ}_layers${LAYERS}.log"
BOB_LOG="$LOG_DIR/bob_${MODEL}_seq${SEQ}_layers${LAYERS}.log"
rm -f "$ALICE_LOG" "$BOB_LOG"

run_party 1 "$ALICE_LOG" &
ALICE_PID=$!
sleep 1
run_party 2 "$BOB_LOG" &
BOB_PID=$!
echo "Started ALICE pid=$ALICE_PID and BOB pid=$BOB_PID on ${ADDRESS}:${PORT}"

cleanup() {
  kill "$ALICE_PID" "$BOB_PID" 2>/dev/null || true
}
trap cleanup EXIT

ALICE_STATUS=0
BOB_STATUS=0
wait "$ALICE_PID" || ALICE_STATUS=$?
wait "$BOB_PID" || BOB_STATUS=$?
trap - EXIT

if [[ "$ALICE_STATUS" != "0" || "$BOB_STATUS" != "0" ]]; then
  echo "Two-party loopback failed: ALICE=$ALICE_STATUS BOB=$BOB_STATUS" >&2
  echo "Alice log: $ALICE_LOG" >&2
  echo "Bob log:   $BOB_LOG" >&2
  exit 1
fi

echo "Two-party loopback completed with two OS processes."
echo "Alice log: $ALICE_LOG"
echo "Bob log:   $BOB_LOG"
grep -hE 'two_party_socket_comm_MB=|total\(measured\)|phase-profile-total' \
  "$ALICE_LOG" "$BOB_LOG" || true
