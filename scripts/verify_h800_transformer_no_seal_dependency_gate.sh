#!/usr/bin/env bash
set -euo pipefail

ROOT="${HIPPO_ROOT:-/root/Hippo-GPU-main}"
CUDA_BIN="${CUDA_BIN:-/usr/local/cuda/bin}"
ARCH="${HIPPO_CUDA_ARCHITECTURES:-90}"
JOBS="${JOBS:-112}"
PHANTOM_ROOT="${PHANTOM_ROOT:-/root/phantom-fhe-main}"
HIPPO_ENABLE_PHANTOM="${HIPPO_ENABLE_PHANTOM:-ON}"
BUILD="${BUILD:-${ROOT}/Transformer-CKKS/build-h800-no-seal-dependency-gate}"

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

if command -v nvidia-smi >/dev/null; then
  nvidia-smi -L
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
  -DHIPPO_ENABLE_SEAL_COMPAT=OFF \
  -DHIPPO_ENABLE_PHANTOM="${HIPPO_ENABLE_PHANTOM}" \
  -DHIPPO_PHANTOM_FHE_ROOT="${PHANTOM_ROOT}" \
  -DHIPPO_CUDA_ARCHITECTURES="${ARCH}" \
  -DCMAKE_CUDA_ARCHITECTURES="${ARCH}" \
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=OFF

cmake --build "${BUILD}" --target demo_encoder_24layer --parallel "${JOBS}"

demo="${BUILD}/demo_encoder_24layer"
forbidden_pattern='libseal|libhexl|libopenblas|libblas\.so|liblapack|-lseal|-lhexl|-lopenblas|-lblas|-llapack|SEAL::seal|HEXL::hexl'

forbidden_links="$(ldd "${demo}" | egrep -i "${forbidden_pattern}" || true)"
if [[ -n "${forbidden_links}" ]]; then
  echo "demo_encoder_24layer links forbidden legacy libraries:" >&2
  echo "${forbidden_links}" >&2
  exit 1
fi

forbidden_build_refs="$(egrep -R -n -i "${forbidden_pattern}" "${BUILD}/build.ninja" "${BUILD}/CMakeFiles" 2>/dev/null || true)"
if [[ -n "${forbidden_build_refs}" ]]; then
  echo "no-SEAL build graph contains forbidden legacy library references:" >&2
  echo "${forbidden_build_refs}" >&2
  exit 1
fi

if [[ "${HIPPO_ENABLE_PHANTOM}" == "ON" ]]; then
  if ! ldd "${demo}" | grep -F 'libPhantom.so' >/dev/null; then
    echo "HIPPO_ENABLE_PHANTOM=ON but demo_encoder_24layer does not link libPhantom.so" >&2
    exit 1
  fi
fi

echo "Transformer no-SEAL dependency gate passed:"
echo "  build=${BUILD}"
echo "  phantom=${HIPPO_ENABLE_PHANTOM}"
echo "  forbidden legacy libraries absent from ldd and build graph"
