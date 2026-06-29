# Hippo CKKS-Matrix

`CKKS-Matrix` is the GPU encrypted matrix-computation backend used by
Hippo-GPU. It provides CKKS/RLWE/MLWE data structures, CUDA packing/evaluator
kernels, Phantom-backed runtime adapters, PT-CT multiplication, ModPack, and
no-SEAL correctness demos used by `Transformer-CKKS`.

For the end-to-end operator acceleration design, see
[`../README_GPU_ACCELERATION.md`](../README_GPU_ACCELERATION.md).

## Main Features

- Coefficient-packed RLWE and MLWE matrix representations.
- GPU RLWE-to-MLWE decomposition and MLWE-to-RLWE ModPack.
- Hippo-owned GPU key-switching helpers.
- CUDA/cuBLAS PT-CT matrix multiplication for QKV, FFN, projection, and UA/UB
  paths.
- GPU CKKS evaluator helpers used by attention score, attention head, and
  nonlinear runtime paths.
- Phantom-backed no-SEAL runtime/key-material adapter.
- Timing, error, and demo utilities for repeatable operator measurement.

## Source Layout

```text
src/cuda_ppmm.*           CUDA/cuBLAS modular PP-MM backend.
src/gpu_ckks_core.*       GPU NTT/RNS/evaluator kernels.
src/gpu_ckks_backend.*    Hippo-owned GPU CKKS backend interface.
src/native_gpu_ckks_*     Native no-SEAL GPU CKKS runtime.
src/phantom_*             Phantom-backed no-SEAL runtime adapter.
src/gpu_mlwe_pipeline.*   GPU RLWE/MLWE packing and ModPack helpers.
src/matrix.*              Matrix containers and numeric utilities.
src/modular_arith.*       RNS and modular arithmetic utilities.
src/timing.*              Timing and reporting helpers.

demo/                     Operator demos.
benchmarks/               Benchmark drivers and output format docs.
```

## Demo Targets

```text
demo_cuda_ppmm_correctness
demo_gpu_ckks_core_correctness
demo_gpu_ckks_evaluator_no_seal_correctness
demo_phantom_ckks_runtime_no_seal
bench_plain_double_ops
```

## Dependencies

Default local layout:

```text
/root/Hippo-GPU-main
/root/phantom-fhe-main
```

CUDA and cuBLAS are required. CPU OpenBLAS/BLAS/LAPACK are not part of the
default GPU target.

## Build

```bash
export HIPPO_ROOT=/root/Hippo-GPU-main
export PHANTOM_ROOT=/root/phantom-fhe-main
export CUDA_BIN=/usr/local/cuda/bin
export HIPPO_CUDA_ARCHITECTURES=90
export PATH="$CUDA_BIN:$PATH"
export JOBS=${JOBS:-32}

cd "$HIPPO_ROOT/CKKS-Matrix"

cmake -S . -B build-gpu-phantom-no-seal -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
  -DCMAKE_CUDA_COMPILER="$CUDA_BIN/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 \
  -DPROJECT_R_ROOT="$HIPPO_ROOT" \
  -DPHANTOM_ROOT="$PHANTOM_ROOT" \
  -DHIPPO_ENABLE_CUDA=ON \
  -DHIPPO_USE_OPENBLAS=OFF \
  -DHIPPO_USE_PHANTOM=ON \
  -DPHANTOM_ENABLE_EXAMPLE=OFF \
  -DPHANTOM_ENABLE_BENCH=OFF \
  -DPHANTOM_ENABLE_TEST=OFF \
  -DPHANTOM_ENABLE_PYTHON_BINDING=OFF \
  -DPHANTOM_USE_CUDA_PTX=ON \
  -DHIPPO_CUDA_ARCHITECTURES="$HIPPO_CUDA_ARCHITECTURES" \
  -DCMAKE_CUDA_ARCHITECTURES="$HIPPO_CUDA_ARCHITECTURES"

cmake --build build-gpu-phantom-no-seal --parallel "$JOBS"
```

Build one target:

```bash
cmake --build build-gpu-phantom-no-seal \
  --target demo_phantom_ckks_runtime_no_seal \
  --parallel "$JOBS"
```

## Run

```bash
export LD_LIBRARY_PATH="$HIPPO_ROOT/CKKS-Matrix/build-gpu-phantom-no-seal/phantom-fhe/lib:${LD_LIBRARY_PATH:-}"
```

CUDA PP-MM correctness:

```bash
./build-gpu-phantom-no-seal/demo_cuda_ppmm_correctness
```

GPU CKKS evaluator correctness:

```bash
./build-gpu-phantom-no-seal/demo_gpu_ckks_evaluator_no_seal_correctness
```

Phantom-backed runtime correctness:

```bash
./build-gpu-phantom-no-seal/demo_phantom_ckks_runtime_no_seal
```

## Relationship To Transformer-CKKS

`Transformer-CKKS` directly compiles selected files from this directory. The
main reuse points are:

- CUDA/cuBLAS PT-CT matrix multiplication for `QKV`, `FC1`, `FC2`, and
  `Multi-head attention`. UA defaults to the exact pedantic FP32 SGEMM path with
  safe 6/7/8-bit digit bases, supports `HIPPO_CUDA_PPMM_UA_FLOAT32=0` for the
  FP64 DGEMM reference path, and supports the optional
  `HIPPO_CUDA_PPMM_UA_FUSED=1` fused integer/RNS comparison path. The optional
  `HIPPO_CUDA_PPMM_UA_GROUPED_GEMM=1` cross-tower batched SGEMM path is kept as
  an experiment and is default-off because current full-encoder profiles are
  slower.
- SinC/batch-CCMM logic for `Attention score` and `Attention head`.
- GPU NTT/RNS/evaluator and Hippo-owned key-switch helper code.
- Matrix containers and timing utilities.

After changing shared CKKS-Matrix code, rebuild Transformer-CKKS:

```bash
cd "$HIPPO_ROOT/Transformer-CKKS"
cmake --build build-gpu-no-seal --target demo_encoder_24layer --parallel "$JOBS"
```
