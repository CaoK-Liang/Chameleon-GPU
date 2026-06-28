#!/usr/bin/env bash

export HIPPO_ROOT="${HIPPO_ROOT:-/root/Hippo-GPU-main}"
export PROJECT_R_ROOT="$HIPPO_ROOT"
export PHANTOM_ROOT="${PHANTOM_ROOT:-/root/phantom-fhe-main}"
export CUDA_BIN="${CUDA_BIN:-/usr/local/cuda/bin}"
export HIPPO_CUDA_ARCHITECTURES="${HIPPO_CUDA_ARCHITECTURES:-90}"

export PATH="$CUDA_BIN:${PATH:-}"
export LD_LIBRARY_PATH="$HIPPO_ROOT/Transformer-CKKS/build-h800-no-seal/phantom-fhe/lib:$HIPPO_ROOT/CKKS-Matrix/build-h800-phantom-no-seal/phantom-fhe/lib:${LD_LIBRARY_PATH:-}"
