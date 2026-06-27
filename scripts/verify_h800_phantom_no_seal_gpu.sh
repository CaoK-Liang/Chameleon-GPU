#!/usr/bin/env bash
set -euo pipefail

ROOT="${HIPPO_ROOT:-/root/Hippo-GPU-main}"
PHANTOM_ROOT="${PHANTOM_ROOT:-/root/phantom-fhe-main}"
CUDA_BIN="${CUDA_BIN:-/usr/local/cuda/bin}"
ARCH="${HIPPO_CUDA_ARCHITECTURES:-90}"
JOBS="${JOBS:-112}"

export PATH="${CUDA_BIN}:${PATH}"

if ! command -v cmake >/dev/null; then
  echo "cmake not found" >&2
  exit 1
fi
if ! command -v ninja >/dev/null; then
  echo "ninja not found" >&2
  exit 1
fi
if ! command -v nvcc >/dev/null; then
  echo "nvcc not found; set CUDA_BIN if CUDA is not under /usr/local/cuda/bin" >&2
  exit 1
fi

if command -v nvidia-smi >/dev/null; then
  nvidia-smi -L
fi

BUILD="${ROOT}/CKKS-Matrix/build-h800-phantom-no-seal"

echo "Using HIPPO_CUDA_ARCHITECTURES=${ARCH}, JOBS=${JOBS}, PHANTOM_ROOT=${PHANTOM_ROOT}"

cmake -S "${ROOT}/CKKS-Matrix" \
  -B "${BUILD}" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 \
  -DHIPPO_ENABLE_CUDA=ON \
  -DHIPPO_ENABLE_SEAL_LEGACY=OFF \
  -DHIPPO_USE_OPENBLAS=OFF \
  -DHIPPO_USE_PHANTOM=ON \
  -DPHANTOM_ROOT="${PHANTOM_ROOT}" \
  -DPHANTOM_ENABLE_EXAMPLE=OFF \
  -DPHANTOM_ENABLE_BENCH=OFF \
  -DPHANTOM_ENABLE_TEST=OFF \
  -DPHANTOM_ENABLE_PYTHON_BINDING=OFF \
  -DPHANTOM_USE_CUDA_PTX=ON \
  -DHIPPO_CUDA_ARCHITECTURES="${ARCH}" \
  -DCMAKE_CUDA_ARCHITECTURES="${ARCH}"

cmake --build "${BUILD}" \
  --target demo_phantom_ckks_runtime_no_seal \
  --parallel "${JOBS}"

"${BUILD}/demo_phantom_ckks_runtime_no_seal"

if ldd "${BUILD}/demo_phantom_ckks_runtime_no_seal" \
  | egrep -i 'libseal|libhexl|libopenblas|libblas\.so|liblapack' >/dev/null; then
  echo "Phantom no-SEAL demo links a legacy FHE/BLAS library" >&2
  ldd "${BUILD}/demo_phantom_ckks_runtime_no_seal" \
    | egrep -i 'libseal|libhexl|libopenblas|libblas\.so|liblapack' >&2
  exit 1
fi

echo "H800 Phantom no-SEAL GPU verification completed."
