#!/usr/bin/env bash
set -euo pipefail

ROOT="${HIPPO_ROOT:-/root/Hippo-GPU-main}"
CUDA_BIN="${CUDA_BIN:-/usr/local/cuda/bin}"
ARCH="${HIPPO_CUDA_ARCHITECTURES:-90}"
JOBS="${JOBS:-112}"
SCI_JOBS="${SCI_JOBS:-${JOBS}}"
PHANTOM_ROOT="${PHANTOM_ROOT:-/root/phantom-fhe-main}"
HIPPO_ENABLE_PHANTOM="${HIPPO_ENABLE_PHANTOM:-ON}"
EZPC_ROOT="${EZPC_ROOT:-${ROOT}/EzPC}"
SCI_BUILD="${SCI_BUILD:-${EZPC_ROOT}/SCI/build}"
SCI_INSTALL_PREFIX="${SCI_INSTALL_PREFIX:-${SCI_BUILD}/install}"
BUILD="${BUILD:-${ROOT}/Transformer-CKKS/build-h800-no-seal-phantom-sci}"
MODEL="${MODEL:-bert-base}"
SEQ="${SEQ:-64}"
LAYERS="${LAYERS:-1}"
HE_THREADS="${HE_THREADS:-16}"
MPC_THREADS="${MPC_THREADS:-16}"
PORT="${PORT:-$((19000 + ($$ % 1000)))}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-600}"
CUDA_VISIBLE_DEVICES_VALUE="${CUDA_VISIBLE_DEVICES:-0}"
VERBOSE="${VERBOSE:-0}"

HIDDEN_STD="${HIDDEN_STD:-1.0}"
WEIGHT_STD="${WEIGHT_STD:-0.02}"
SHARE_MASK_STD="${SHARE_MASK_STD:-1.0}"
MSE_LIMIT="${MSE_LIMIT:-2e-4}"
MAX_ABS_LIMIT="${MAX_ABS_LIMIT:-6e-2}"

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

if [[ ! -f "${EZPC_ROOT}/SCI/CMakeLists.txt" ]]; then
  echo "EzPC/SCI not found at ${EZPC_ROOT}/SCI; clone EzPC into ${EZPC_ROOT} first." >&2
  exit 1
fi

patch_ezpc_sci_no_linear_he() {
  local patch_file="${ROOT}/scripts/patches/ezpc_sci_no_linear_he.patch"
  if grep -q 'option(SCI_BUILD_LINEAR_HE' "${EZPC_ROOT}/SCI/CMakeLists.txt"; then
    return
  fi
  if [[ ! -f "${patch_file}" ]]; then
    echo "Missing EzPC/SCI no-LinearHE patch: ${patch_file}" >&2
    exit 1
  fi
  echo "Patching EzPC/SCI to make LinearHE/SEAL optional"
  if git -C "${EZPC_ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git -C "${EZPC_ROOT}" apply --ignore-whitespace "${patch_file}"
  else
    patch -l -d "${EZPC_ROOT}" -p1 < "${patch_file}"
  fi
}

patch_ezpc_sci_no_linear_he

if command -v nvidia-smi >/dev/null; then
  nvidia-smi -L
fi

required_sci_libs=(
  SCI-OT
  SCI-BuildingBlocks
  SCI-LinearOT
  SCI-GC
  SCI-Math
  SCI-FloatingPoint
)

sci_missing=0
for lib in "${required_sci_libs[@]}"; do
  if [[ ! -f "${SCI_INSTALL_PREFIX}/lib/lib${lib}.a" ]]; then
    sci_missing=1
  fi
done

if [[ "${sci_missing}" -ne 0 ]]; then
  echo "Building EzPC/SCI without LinearHE/SEAL into ${SCI_INSTALL_PREFIX}"
  rm -rf "${SCI_INSTALL_PREFIX}"
  cmake -S "${EZPC_ROOT}/SCI" \
    -B "${SCI_BUILD}" \
    -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DSCI_BUILD_LINEAR_HE=OFF \
    -DCMAKE_INSTALL_PREFIX="${SCI_INSTALL_PREFIX}"
  cmake --build "${SCI_BUILD}" --parallel "${SCI_JOBS}"
  cmake --install "${SCI_BUILD}"
fi

echo "Configuring Transformer no-SEAL + SCI build at ${BUILD}"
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
  -DHIPPO_ENABLE_PHANTOM="${HIPPO_ENABLE_PHANTOM}" \
  -DHIPPO_PHANTOM_FHE_ROOT="${PHANTOM_ROOT}" \
  -DHIPPO_CUDA_ARCHITECTURES="${ARCH}" \
  -DCMAKE_CUDA_ARCHITECTURES="${ARCH}" \
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=ON \
  -DEZPC_ROOT="${EZPC_ROOT}" \
  -DSCI_INSTALL_PREFIX="${SCI_INSTALL_PREFIX}"

cmake --build "${BUILD}" --target demo_encoder_24layer --parallel "${JOBS}"

demo="${BUILD}/demo_encoder_24layer"
forbidden_links="$(ldd "${demo}" | egrep -i 'libseal|libhexl|libopenblas|libblas\.so|liblapack' || true)"
if [[ -n "${forbidden_links}" ]]; then
  echo "demo_encoder_24layer links a forbidden legacy FHE/BLAS library:" >&2
  echo "${forbidden_links}" >&2
  exit 1
fi

forbidden_build_refs="$(egrep -R -n -i \
  'libseal|libhexl|SEAL::seal|HEXL::hexl|/SEAL-|include/SEAL|seal[/]seal[.]h|seal_gpu_ckks_backend\.cpp|seal_helpers\.cpp|seal_low_level\.cpp|rlwe_transpose\.cpp|mlwe_transpose\.cpp|blas_ppmm\.cpp|libopenblas|libblas\.so|liblapack|-lopenblas|-lblas|-llapack' \
  "${BUILD}/build.ninja" "${BUILD}/compile_commands.json" "${BUILD}/CMakeFiles" 2>/dev/null || true)"
if [[ -n "${forbidden_build_refs}" ]]; then
  echo "SCI no-SEAL build graph contains forbidden legacy FHE/BLAS references:" >&2
  echo "${forbidden_build_refs}" >&2
  exit 1
fi

alice_log="${BUILD}/loopback_alice.log"
bob_log="${BUILD}/loopback_bob.log"
rm -f "${alice_log}" "${bob_log}"

common_args=(
  --2pc
  "--model=${MODEL}"
  "--seq=${SEQ}"
  "--layers=${LAYERS}"
  "--he-threads=${HE_THREADS}"
  "--mpc-threads=${MPC_THREADS}"
  --quiet-2pc
  "--port=${PORT}"
  "--hidden-std=${HIDDEN_STD}"
  "--weight-std=${WEIGHT_STD}"
  "--share-mask-std=${SHARE_MASK_STD}"
)
if [[ "${VERBOSE}" != "0" ]]; then
  common_args+=(--verbose)
fi

terminate_group() {
  local pid="${1:-}"
  if [[ -n "${pid}" ]] && kill -0 "-${pid}" 2>/dev/null; then
    kill -TERM "-${pid}" 2>/dev/null || true
    sleep 1
    kill -KILL "-${pid}" 2>/dev/null || true
  fi
}

cleanup() {
  terminate_group "${alice_pid:-}"
  terminate_group "${bob_pid:-}"
}
trap cleanup EXIT

echo "Running Alice/Bob loopback on port ${PORT}"
setsid env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES_VALUE}" \
  timeout "${TIMEOUT_SECONDS}" \
  "${demo}" "${common_args[@]}" --party=1 \
  >"${alice_log}" 2>&1 &
alice_pid=$!

sleep 2

setsid env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES_VALUE}" \
  timeout "${TIMEOUT_SECONDS}" \
  "${demo}" "${common_args[@]}" --party=2 --ip=127.0.0.1 \
  >"${bob_log}" 2>&1 &
bob_pid=$!

process_done() {
  local pid="$1"
  local stat
  stat="$(ps -p "${pid}" -o stat= 2>/dev/null | tr -d ' ' || true)"
  [[ -z "${stat}" || "${stat}" == Z* ]]
}

set +e
alice_status=""
bob_status=""
while [[ -z "${alice_status}" || -z "${bob_status}" ]]; do
  if [[ -z "${alice_status}" ]] && process_done "${alice_pid}"; then
    wait "${alice_pid}"
    alice_status=$?
  fi
  if [[ -z "${bob_status}" ]] && process_done "${bob_pid}"; then
    wait "${bob_pid}"
    bob_status=$?
  fi
  if [[ -n "${alice_status}" && "${alice_status}" -ne 0 && -z "${bob_status}" ]]; then
    terminate_group "${bob_pid}"
    wait "${bob_pid}"
    bob_status=$?
  fi
  if [[ -n "${bob_status}" && "${bob_status}" -ne 0 && -z "${alice_status}" ]]; then
    terminate_group "${alice_pid}"
    wait "${alice_pid}"
    alice_status=$?
  fi
  if [[ -z "${alice_status}" || -z "${bob_status}" ]]; then
    sleep 1
  fi
done
set -e
trap - EXIT

if [[ "${alice_status}" -ne 0 || "${bob_status}" -ne 0 ]]; then
  echo "SCI loopback failed: alice_status=${alice_status} bob_status=${bob_status}" >&2
  echo "--- Alice tail (${alice_log}) ---" >&2
  tail -160 "${alice_log}" >&2 || true
  echo "--- Bob tail (${bob_log}) ---" >&2
  tail -160 "${bob_log}" >&2 || true
  exit 1
fi

final_line="$(grep -hE 'encoder_24layer_total_MSE_vs_plain_reference=' "${alice_log}" "${bob_log}" | tail -1 || true)"
if [[ -z "${final_line}" ]]; then
  echo "no final MSE line found in loopback logs" >&2
  tail -80 "${alice_log}" >&2 || true
  tail -80 "${bob_log}" >&2 || true
  exit 1
fi

final_mse="$(sed -E 's/.*encoder_24layer_total_MSE_vs_plain_reference=([^ ]+).*/\1/' <<<"${final_line}")"
final_max_abs="$(sed -E 's/.*max_abs_error=([^ ]+).*/\1/' <<<"${final_line}")"

awk -v value="${final_mse}" -v limit="${MSE_LIMIT}" \
  'BEGIN{exit !((value + 0) <= (limit + 0))}' || {
    echo "final MSE ${final_mse} exceeds limit ${MSE_LIMIT}" >&2
    tail -120 "${alice_log}" >&2 || true
    exit 1
  }

awk -v value="${final_max_abs}" -v limit="${MAX_ABS_LIMIT}" \
  'BEGIN{exit !((value + 0) <= (limit + 0))}' || {
    echo "final max_abs_error ${final_max_abs} exceeds limit ${MAX_ABS_LIMIT}" >&2
    tail -120 "${alice_log}" >&2 || true
    exit 1
  }

sci_line="$(grep -hE '^two_party_socket_comm_MB=' "${alice_log}" "${bob_log}" | tail -1 || true)"

echo "Transformer no-SEAL SCI loopback passed:"
echo "  build=${BUILD}"
echo "  alice_log=${alice_log}"
echo "  bob_log=${bob_log}"
echo "  model=${MODEL} seq=${SEQ} layers=${LAYERS}"
echo "  hidden_std=${HIDDEN_STD} weight_std=${WEIGHT_STD} share_mask_std=${SHARE_MASK_STD}"
echo "  final_mse=${final_mse} final_max_abs=${final_max_abs}"
if [[ -n "${sci_line}" ]]; then
  echo "  ${sci_line}"
fi
