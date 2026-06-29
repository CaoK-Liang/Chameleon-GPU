#!/usr/bin/env bash
set -euo pipefail

ROOT="${HIPPO_ROOT:-/root/Hippo-GPU-main}"
CUDA_BIN="${CUDA_BIN:-/usr/local/cuda/bin}"
ARCH="${HIPPO_CUDA_ARCHITECTURES:-90}"
JOBS="${JOBS:-112}"
PHANTOM_ROOT="${PHANTOM_ROOT:-/root/phantom-fhe-main}"
HIPPO_ENABLE_PHANTOM="${HIPPO_ENABLE_PHANTOM:-ON}"
BUILD="${BUILD:-${ROOT}/Transformer-CKKS/build-h800-no-seal-phantom-boundary}"
LOG="${BUILD}/demo_encoder_24layer_no_seal_build.log"

export PATH="${CUDA_BIN}:${PATH}"

if ! command -v cmake >/dev/null; then
  echo "cmake not found" >&2
  exit 1
fi
if ! command -v nvcc >/dev/null; then
  echo "nvcc not found; set CUDA_BIN if CUDA is not under /usr/local/cuda/bin" >&2
  exit 1
fi

CMAKE_GENERATOR="${CMAKE_GENERATOR:-}"
if [[ -z "${CMAKE_GENERATOR}" ]]; then
  if command -v ninja >/dev/null; then
    CMAKE_GENERATOR="Ninja"
  else
    CMAKE_GENERATOR="Unix Makefiles"
  fi
fi
if [[ "${CMAKE_GENERATOR}" == "Ninja" ]] && ! command -v ninja >/dev/null; then
  echo "ninja not found" >&2
  exit 1
fi

if command -v nvidia-smi >/dev/null; then
  nvidia-smi -L
fi

cmake -S "${ROOT}/Transformer-CKKS" \
  -B "${BUILD}" \
  -G "${CMAKE_GENERATOR}" \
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
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=OFF

set +e
cmake --build "${BUILD}" \
  --target demo_encoder_24layer \
  --parallel "${JOBS}" >"${LOG}" 2>&1
status=$?
set -e

if [[ ${status} -ne 0 ]]; then
  if grep -E "demo_encoder_layer\\.cpp:[0-9]+:[0-9]+: error: .*seal.* has not been declared" "${LOG}" >/dev/null; then
    echo "demo_encoder_24layer no-SEAL target still reaches unguarded SEAL setup code." >&2
    grep -m 1 -E "demo_encoder_layer\\.cpp:[0-9]+:[0-9]+: error: .*seal.* has not been declared" "${LOG}" >&2 || true
    echo "Full build log: ${LOG}" >&2
    exit 1
  fi
  echo "demo_encoder_24layer no-SEAL build failed before reaching a recognized SEAL boundary; inspect ${LOG}" >&2
  tail -200 "${LOG}" >&2
  exit "${status}"
fi

if ldd "${BUILD}/demo_encoder_24layer" \
  | egrep -i 'libseal|libhexl|libopenblas|libblas\.so|liblapack' >/dev/null; then
  echo "demo_encoder_24layer no-SEAL target links a forbidden legacy FHE/BLAS library" >&2
  ldd "${BUILD}/demo_encoder_24layer" \
    | egrep -i 'libseal|libhexl|libopenblas|libblas\.so|liblapack' >&2
  exit 1
fi

forbidden_build_refs="$(egrep -R -n -i \
  'libseal|libhexl|SEAL::seal|HEXL::hexl|/SEAL-|include/SEAL|seal[/]seal[.]h|seal_gpu_ckks_backend\.cpp|seal_helpers\.cpp|seal_low_level\.cpp|rlwe_transpose\.cpp|mlwe_transpose\.cpp|blas_ppmm\.cpp' \
  "${BUILD}/build.ninja" "${BUILD}/Makefile" "${BUILD}/compile_commands.json" "${BUILD}/CMakeFiles" 2>/dev/null || true)"
if [[ -n "${forbidden_build_refs}" ]]; then
  echo "demo_encoder_24layer no-SEAL build graph contains forbidden SEAL/OpenBLAS compatibility references:" >&2
  echo "${forbidden_build_refs}" >&2
  exit 1
fi

echo "Transformer no-SEAL demo_encoder_24layer built without forbidden legacy links."
