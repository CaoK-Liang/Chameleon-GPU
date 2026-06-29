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
require_command nvcc

CMAKE_GENERATOR="${CMAKE_GENERATOR:-}"
if [[ -z "${CMAKE_GENERATOR}" ]]; then
  if command -v ninja >/dev/null; then
    CMAKE_GENERATOR="Ninja"
  else
    CMAKE_GENERATOR="Unix Makefiles"
  fi
fi
if [[ "${CMAKE_GENERATOR}" == "Ninja" ]]; then
  require_command ninja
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

targets=(
  demo_encoder_24layer
  demo_no_seal_linear_qkv
  demo_no_seal_linear_fc1
  demo_no_seal_linear_fc2
  demo_no_seal_linear_modpack_correctness
  demo_no_seal_linear_score
  demo_no_seal_attention_head
  demo_no_seal_multi_head_attention
  demo_no_seal_softmax_euston
  demo_no_seal_layernorm_euston
  demo_no_seal_gelu_moai
)

cmake --build "${BUILD}" --target "${targets[@]}" --parallel "${JOBS}"

forbidden_pattern='libseal|libhexl|libopenblas|libblas\.so|liblapack|-lseal|-lhexl|-lopenblas|-lblas|-llapack|SEAL::seal|HEXL::hexl'

for target in "${targets[@]}"; do
  forbidden_links="$(ldd "${BUILD}/${target}" | egrep -i "${forbidden_pattern}" || true)"
  if [[ -n "${forbidden_links}" ]]; then
    echo "${target} links forbidden legacy libraries:" >&2
    echo "${forbidden_links}" >&2
    exit 1
  fi
done

forbidden_build_refs="$(egrep -R -n -i "${forbidden_pattern}" "${BUILD}/build.ninja" "${BUILD}/Makefile" "${BUILD}/compile_commands.json" "${BUILD}/CMakeFiles" 2>/dev/null || true)"
if [[ -n "${forbidden_build_refs}" ]]; then
  echo "no-SEAL build graph contains forbidden legacy library references:" >&2
  echo "${forbidden_build_refs}" >&2
  exit 1
fi

forbidden_source_refs="$(egrep -R -n -i \
  '/SEAL-|include/SEAL|seal[/]seal[.]h|seal_gpu_ckks_backend\.cpp|seal_helpers\.cpp|seal_low_level\.cpp|rlwe_transpose\.cpp|mlwe_transpose\.cpp|blas_ppmm\.cpp' \
  "${BUILD}/build.ninja" "${BUILD}/Makefile" "${BUILD}/compile_commands.json" "${BUILD}/CMakeFiles" 2>/dev/null || true)"
if [[ -n "${forbidden_source_refs}" ]]; then
  echo "no-SEAL build graph contains forbidden SEAL/OpenBLAS compatibility sources or includes:" >&2
  echo "${forbidden_source_refs}" >&2
  exit 1
fi

if [[ "${HIPPO_ENABLE_PHANTOM}" == "ON" ]]; then
  for target in "${targets[@]}"; do
    if ! ldd "${BUILD}/${target}" | grep -F 'libPhantom.so' >/dev/null; then
      echo "HIPPO_ENABLE_PHANTOM=ON but ${target} does not link libPhantom.so" >&2
      exit 1
    fi
  done
fi

"${BUILD}/demo_no_seal_linear_modpack_correctness"

echo "Transformer no-SEAL dependency gate passed:"
echo "  build=${BUILD}"
echo "  phantom=${HIPPO_ENABLE_PHANTOM}"
echo "  forbidden legacy libraries absent from ldd and build graph"
