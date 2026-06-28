#!/usr/bin/env bash
set -euo pipefail

ROOT="${HIPPO_ROOT:-/root/Hippo-GPU-main}"
CUDA_BIN="${CUDA_BIN:-/usr/local/cuda/bin}"
ARCH="${HIPPO_CUDA_ARCHITECTURES:-90}"
JOBS="${JOBS:-112}"
PHANTOM_ROOT="${PHANTOM_ROOT:-/root/phantom-fhe-main}"
BUILD="${BUILD:-${ROOT}/Transformer-CKKS/build-h800-modpack-profile}"
OUT_DIR="${OUT_DIR:-${BUILD}/profile}"
REPEAT="${REPEAT:-3}"
MODEL="${MODEL:-bert-base}"
SEQ="${SEQ:-64}"
LAYERS="${LAYERS:-1}"
HE_THREADS="${HE_THREADS:-32}"
MPC_THREADS="${MPC_THREADS:-32}"

export PATH="${CUDA_BIN}:${PATH}"

require_command() {
  local name="$1"
  if ! command -v "${name}" >/dev/null; then
    echo "${name} not found" >&2
    exit 1
  fi
}

require_command cmake
require_command ninja
require_command nvcc

mkdir -p "${OUT_DIR}"

if command -v nvidia-smi >/dev/null; then
  nvidia-smi -L | tee "${OUT_DIR}/gpu.txt"
fi

cmake -S "${ROOT}/Transformer-CKKS" \
  -B "${BUILD}" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
  -DCMAKE_CUDA_COMPILER="${CUDA_BIN}/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DPROJECT_R_ROOT="${ROOT}" \
  -DHIPPO_ENABLE_CUDA=ON \
  -DHIPPO_USE_OPENBLAS=OFF \
  -DHIPPO_ENABLE_PHANTOM=ON \
  -DHIPPO_PHANTOM_FHE_ROOT="${PHANTOM_ROOT}" \
  -DHIPPO_CUDA_ARCHITECTURES="${ARCH}" \
  -DCMAKE_CUDA_ARCHITECTURES="${ARCH}" \
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=OFF

cmake --build "${BUILD}" \
  --target demo_no_seal_linear_modpack_correctness demo_encoder_24layer \
  --parallel "${JOBS}"

export LD_LIBRARY_PATH="${BUILD}/phantom-fhe/lib:${LD_LIBRARY_PATH:-}"

modpack_csv="${OUT_DIR}/modpack_profile.csv"
encoder_csv="${OUT_DIR}/encoder_stage_profile.csv"
encoder_mse_csv="${OUT_DIR}/encoder_mse_profile.csv"

echo "run,op,rlwe_to_mlwe_ms,ub_ms,ua_ms,rescale_ms,modpack_ms,total_ms" \
  >"${modpack_csv}"
echo "run,stage,time_ms,comm_mb" >"${encoder_csv}"
echo "run,mse,max_abs_error" >"${encoder_mse_csv}"

parse_modpack_log() {
  local run="$1"
  local log="$2"
  awk -v run="${run}" '
    /^(qkv|fc1|fc2|mha):/ {
      op=$1
      sub(":", "", op)
      rlwe=ub=ua=rescale=modpack=total=""
    }
    /GPU RLWE->MLWE decompose:/ { rlwe=$(NF - 1) }
    /GPU MLWE UB = U \* B:/ { ub=$(NF - 1) }
    /GPU MLWE UA = U \* A:/ { ua=$(NF - 1) }
    /GPU MLWE rescale:/ { rescale=$(NF - 1) }
    /GPU MLWE ModPack:/ { modpack=$(NF - 1) }
    /^(qkv|fc1|fc2|mha)_modpack_ms=/ {
      total=""
      n=split($0, parts, /[ =]+/)
      for (i = 1; i <= n; ++i) {
        if (parts[i] ~ /_total_ms$/) {
          total=parts[i + 1]
        }
      }
      print run "," op "," rlwe "," ub "," ua "," rescale "," modpack "," total
    }
  ' "${log}" >>"${modpack_csv}"
}

parse_encoder_log() {
  local run="$1"
  local log="$2"
  awk -v run="${run}" '
    /time_ms=/ && /comm_MB=/ {
      stage=$0
      sub(/[[:space:]]+time_ms=.*/, "", stage)
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", stage)
      time=$0
      sub(/.*time_ms=[[:space:]]*/, "", time)
      sub(/[[:space:]].*/, "", time)
      comm=$0
      sub(/.*comm_MB=[[:space:]]*/, "", comm)
      sub(/[[:space:]].*/, "", comm)
      print run ",\"" stage "\"," time "," comm
    }
    /encoder_24layer_total_MSE_vs_plain_reference=/ {
      mse=$0
      sub(/.*encoder_24layer_total_MSE_vs_plain_reference=/, "", mse)
      sub(/[[:space:]].*/, "", mse)
      max_abs=$0
      sub(/.*max_abs_error=/, "", max_abs)
      sub(/[[:space:]].*/, "", max_abs)
      print run "," mse "," max_abs >> mse_csv
    }
  ' mse_csv="${encoder_mse_csv}" "${log}" >>"${encoder_csv}"
}

for run in $(seq 1 "${REPEAT}"); do
  modpack_log="${OUT_DIR}/modpack_run_${run}.log"
  encoder_log="${OUT_DIR}/encoder_run_${run}.log"

  echo "== ModPack profile run ${run}/${REPEAT} =="
  "${BUILD}/demo_no_seal_linear_modpack_correctness" | tee "${modpack_log}"
  parse_modpack_log "${run}" "${modpack_log}"

  echo "== Encoder profile run ${run}/${REPEAT} =="
  "${BUILD}/demo_encoder_24layer" \
    "--model=${MODEL}" \
    "--seq=${SEQ}" \
    "--layers=${LAYERS}" \
    "--he-threads=${HE_THREADS}" \
    "--mpc-threads=${MPC_THREADS}" | tee "${encoder_log}"
  parse_encoder_log "${run}" "${encoder_log}"
done

echo "Wrote:"
echo "  ${modpack_csv}"
echo "  ${encoder_csv}"
echo "  ${encoder_mse_csv}"
