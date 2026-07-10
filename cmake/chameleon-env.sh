#!/usr/bin/env bash

export CHAMELEON_ROOT="${CHAMELEON_ROOT:-/root/Chameleon-GPU}"
export PHANTOM_ROOT="${PHANTOM_ROOT:-/root/phantom-fhe-main}"
export CUDA_BIN="${CUDA_BIN:-/usr/local/cuda/bin}"
export CHAMELEON_CUDA_ARCHITECTURES="${CHAMELEON_CUDA_ARCHITECTURES:-89}"

export PATH="${CUDA_BIN}:${PATH:-}"
export LD_LIBRARY_PATH="${CHAMELEON_ROOT}/Transformer-CKKS/build-final/phantom-fhe/lib:${LD_LIBRARY_PATH:-}"
