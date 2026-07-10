# Transformer-CKKS Final Runtime

This directory contains the final no-SEAL/no-OpenBLAS Transformer encoder
runtime used by Chameleon-GPU.

Build from the repository root:

```bash
cmake -S Transformer-CKKS -B Transformer-CKKS/build-final \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 \
  -DCHAMELEON_ROOT=/root/Chameleon-GPU \
  -DCHAMELEON_ENABLE_CUDA=ON \
  -DCHAMELEON_USE_OPENBLAS=OFF \
  -DCHAMELEON_ENABLE_PHANTOM=ON \
  -DCHAMELEON_PHANTOM_FHE_ROOT=/root/phantom-fhe-main \
  -DCHAMELEON_CUDA_ARCHITECTURES="${CHAMELEON_CUDA_ARCHITECTURES:-89}" \
  -DCMAKE_CUDA_ARCHITECTURES="${CHAMELEON_CUDA_ARCHITECTURES:-89}" \
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=OFF

cmake --build Transformer-CKKS/build-final --target demo_encoder_24layer -j 16
```

Run:

```bash
./Transformer-CKKS/build-final/demo_encoder_24layer \
  --model=gpt2 --seq=64 --layers=12 \
  --he-threads=64 --mpc-threads=32
```

Two-party loopback uses a separate SCI-enabled build and launches Alice/Bob as
two OS processes:

```bash
scripts/run_two_party_loopback.sh
```

See the repository root [README.md](../README.md) for dependencies, full model
commands, two-party loopback details, final timing/communication numbers, and
dependency-gate checks.
