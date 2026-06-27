#!/usr/bin/env bash
set -euo pipefail

ROOT="${HIPPO_ROOT:-/root/Hippo-GPU-main}"
CUDA_BIN="${CUDA_BIN:-/usr/local/cuda/bin}"
ARCH="${HIPPO_CUDA_ARCHITECTURES:-90}"
JOBS="${JOBS:-112}"
HE_THREADS="${HE_THREADS:-64}"
MPC_THREADS="${MPC_THREADS:-32}"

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
echo "Using HIPPO_CUDA_ARCHITECTURES=${ARCH}, JOBS=${JOBS}"

CORE_BUILD="${ROOT}/CKKS-Matrix/build-h800-core-only"
CKKS_BUILD="${ROOT}/CKKS-Matrix/build-h800-no-openblas"
TRANSFORMER_BUILD="${ROOT}/Transformer-CKKS/build-h800-no-openblas"

cmake -S "${ROOT}/CKKS-Matrix" \
  -B "${CORE_BUILD}" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 \
  -DHIPPO_ENABLE_CUDA=ON \
  -DHIPPO_USE_OPENBLAS=OFF \
  -DHIPPO_ENABLE_SEAL_LEGACY=OFF \
  -DHIPPO_CUDA_ARCHITECTURES="${ARCH}"

cmake --build "${CORE_BUILD}" \
  --target demo_gpu_ckks_core_correctness demo_gpu_ckks_evaluator_no_seal_correctness \
  --parallel "${JOBS}"

"${CORE_BUILD}/demo_gpu_ckks_core_correctness"
"${CORE_BUILD}/demo_gpu_ckks_evaluator_no_seal_correctness"

if ldd "${CORE_BUILD}/demo_gpu_ckks_evaluator_no_seal_correctness" \
  | egrep -i 'libseal|libhexl|libopenblas|libblas\.so|liblapack' >/dev/null; then
  echo "core-only no-SEAL evaluator target links a legacy FHE/BLAS library" >&2
  ldd "${CORE_BUILD}/demo_gpu_ckks_evaluator_no_seal_correctness" \
    | egrep -i 'libseal|libhexl|libopenblas|libblas\.so|liblapack' >&2
  exit 1
fi

cmake -S "${ROOT}/CKKS-Matrix" \
  -B "${CKKS_BUILD}" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 \
  -DPROJECT_R_ROOT="${ROOT}" \
  -DPROJECT_R_LOCAL_PREFIX="${ROOT}/local" \
  -DHIPPO_ENABLE_CUDA=ON \
  -DHIPPO_USE_OPENBLAS=OFF \
  -DHIPPO_CUDA_ARCHITECTURES="${ARCH}"

cmake --build "${CKKS_BUILD}" \
  --target demo_cuda_ppmm_correctness \
           demo_gpu_seal_ntt_compat \
           demo_gpu_rescale_ntt_compat \
           demo_gpu_rlwe_mlwe_decomp \
           demo_gpu_rlwe_evaluator_compat \
  --parallel "${JOBS}"

"${CKKS_BUILD}/demo_cuda_ppmm_correctness"
"${CKKS_BUILD}/demo_gpu_seal_ntt_compat"
"${CKKS_BUILD}/demo_gpu_rescale_ntt_compat"
"${CKKS_BUILD}/demo_gpu_rlwe_mlwe_decomp"

env HIPPO_CUDA_KEYSWITCH=1 HIPPO_CUDA_KEYSWITCH_BATCH=1 \
  HIPPO_CUDA_KEYSWITCH_STAGE1_BATCH=0 \
  "${CKKS_BUILD}/demo_gpu_rlwe_evaluator_compat"

cmake -S "${ROOT}/Transformer-CKKS" \
  -B "${TRANSFORMER_BUILD}" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 \
  -DPROJECT_R_ROOT="${ROOT}" \
  -DPROJECT_R_LOCAL_PREFIX="${ROOT}/local" \
  -DEUSTON_SEAL_BS_PREFIX="${ROOT}/local-seal41-bs" \
  -DUSE_EUSTON_SEAL_BS=ON \
  -DHIPPO_ENABLE_CUDA=ON \
  -DHIPPO_USE_OPENBLAS=OFF \
  -DHIPPO_CUDA_ARCHITECTURES="${ARCH}" \
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=OFF

cmake --build "${TRANSFORMER_BUILD}" \
  --target demo_encoder_24layer \
  --parallel "${JOBS}"

if ldd "${TRANSFORMER_BUILD}/demo_encoder_24layer" \
  | egrep -i 'libopenblas|libblas\.so|liblapack' >/dev/null; then
  echo "Transformer no-OpenBLAS target links a CPU BLAS/LAPACK library" >&2
  ldd "${TRANSFORMER_BUILD}/demo_encoder_24layer" \
    | egrep -i 'libopenblas|libblas\.so|liblapack' >&2
  exit 1
fi

NUMACTL_PREFIX=()
if command -v numactl >/dev/null; then
  NUMACTL_PREFIX=(numactl --cpunodebind=0 --membind=0)
fi

env OMP_NUM_THREADS="${HE_THREADS}" \
  HIPPO_CUDA_PPMM=1 \
  HIPPO_CUDA_KEYSWITCH=1 \
  HIPPO_CUDA_KEYSWITCH_BATCH=1 \
  HIPPO_CUDA_KEYSWITCH_STAGE1_BATCH=0 \
  "${NUMACTL_PREFIX[@]}" \
  "${TRANSFORMER_BUILD}/demo_encoder_24layer" \
    --model=bert-base \
    --seq=64 \
    --layers=1 \
    --he-threads="${HE_THREADS}" \
    --mpc-threads="${MPC_THREADS}" \
    --hidden-std=1.0 \
    --weight-std=0.02 \
    --share-mask-std=0.003

echo "H800 GPU verification completed."
