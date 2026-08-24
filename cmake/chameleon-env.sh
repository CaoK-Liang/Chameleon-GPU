#!/usr/bin/env bash

_CHAMELEON_ENV_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CHAMELEON_ROOT="${CHAMELEON_ROOT:-$(cd -- "${_CHAMELEON_ENV_DIR}/.." && pwd)}"
export PHANTOM_ROOT="${PHANTOM_ROOT:-/root/phantom-fhe-main}"
export CUDA_BIN="${CUDA_BIN:-/usr/local/cuda/bin}"
export CHAMELEON_CUDA_ARCHITECTURES="${CHAMELEON_CUDA_ARCHITECTURES:-89}"

export PATH="${CUDA_BIN}:${PATH:-}"
export LD_LIBRARY_PATH="${CHAMELEON_ROOT}/Transformer-CKKS/build-final/phantom-fhe/lib:${LD_LIBRARY_PATH:-}"

unset _CHAMELEON_ENV_DIR
