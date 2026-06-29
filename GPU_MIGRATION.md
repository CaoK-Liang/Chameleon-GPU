# Hippo-GPU Migration Notes

This tree is the GPU migration copy of `/root/Hippo-main`. The current default
delivery path is no-SEAL and no-OpenBLAS: PhantomFHE supplies CKKS context/key
material, Hippo CUDA kernels implement the CKKS/RLWE/MLWE runtime, and cuBLAS is
used for GPU matrix multiplication.

For a detailed operator-by-operator explanation of how the GPU version
accelerates the CPU flow, see
[`README_GPU_ACCELERATION.md`](README_GPU_ACCELERATION.md).

## Current Status

The migration goal is functionally reached for the default GPU build:

- Default CKKS-Matrix and Transformer targets do not call `find_package` for
  SEAL/HEXL and do not link `libseal`, `libhexl`, `libopenblas`, `libblas`, or
  `liblapack`.
- `HIPPO_CUDA_ARCHITECTURES` must match the actual GPU. H800/H100 use compute
  capability `90`; RTX 4080/4090 class validation machines use `89`.
- Transformer public operator boundaries no longer expose SEAL context, key, or
  ciphertext types. Layer-to-layer ciphertext transfer uses Hippo GPU runtime
  types such as `GpuPackedRlweCiphertexts`.
- PhantomFHE is the runtime context/key source for the no-SEAL Transformer
  build. Hippo-owned GPU kernels remain responsible for ModPack and other
  fixed-layout RNS operations that Phantom does not expose at this boundary.
- The CPU Hippo inference flow is preserved: the GPU version evaluates the same
  encoder stages in the same order, with the backend swapped from CPU FHE/BLAS
  components to PhantomFHE plus CUDA/cuBLAS components.

Remaining work is now optimization and calibration, not removal of SEAL or CPU
BLAS from the default path.

## Repository Layout

```text
/root/Hippo-main              CPU baseline project.
/root/Hippo-GPU-main          GPU migration project.
/root/phantom-fhe-main        PhantomFHE source tree used by Hippo-GPU.
```

## Dependency Policy

Allowed default backend dependencies:

- CUDA runtime and cuBLAS.
- PhantomFHE from `/root/phantom-fhe-main`.
- OpenMP and standard system libraries.
- EzPC/SCI only for two-party builds.

Forbidden in default GPU targets:

- SEAL and HEXL.
- CPU OpenBLAS, generic BLAS, and LAPACK.
- Historical compatibility sources such as SEAL serialization helpers or CPU
  BLAS PP-MM implementations.

The verification scripts scan `ldd`, `build.ninja`, `compile_commands.json`,
and CMake build metadata. If a no-SEAL target reaches a forbidden dependency,
the script fails.

## Runtime Architecture

### Context And Keys

`Transformer-CKKS/src/runtime/no_seal_ckks_runtime.hpp` builds the GPU runtime
context and module key bundles. With `HIPPO_ENABLE_PHANTOM=ON`, setup creates a
Phantom CKKS context and secret key, exports the key material needed by Hippo,
and constructs the `PhantomGpuCkksBackend` / Hippo key bundles from that
Phantom-owned material.

Two-party mode sends explicit Phantom/Hippo key payloads through
`TwoPartyRuntime`; it does not serialize or synchronize SEAL objects.

### Linear Operators

`QKV`, `FC1`, `FC2`, and `Multi-head attention` use the same high-level flow as
the CPU implementation:

```text
MPC shares
  -> GPU coefficient-RLWE encryption
  -> GPU RLWE-to-MLWE decomposition
  -> CUDA/cuBLAS PT-CT multiplication for UA/UB
  -> Hippo GPU ModPack and key-switch
  -> GPU-RLWE-to-MPC share refresh
```

The UA/UB matrix path is implemented in `CKKS-Matrix/src/cuda_ppmm.cu`. The
reference path follows the CPU implementation shape: digit panels are converted
to `double`, multiplied with cuBLAS DGEMM, then rounded back into the RNS
modular accumulation. The experimental UA fast path can instead use exact
pedantic FP32 cuBLAS SGEMM with smaller digit bases. None of these paths use
OpenBLAS.

### Score And Attention Head

`linear_score` and `attention_head` use the no-SEAL SinC runtime:

```text
MPC shares
  -> SinC GPU encryption
  -> encrypted right-pretransposed batch CCMM
  -> Phantom/Hippo evaluator bridge for add/relin/rotate/rescale
  -> SinC-to-MPC share refresh
```

### Nonlinear Operators

`softmax_euston`, `layernorm_euston`, and `gelu_moai` run encrypted slot-RLWE
approximations. The bridge provides:

- MPC-to-slot-RLWE.
- Encrypted polynomial/rotation/reduction operations.
- Phantom evaluator dispatch for add, multiply, rescale, relinearize, rotate,
  and key-switch where available.
- Slot-RLWE-to-MPC share refresh.

### Communication Path

Standalone runs use the same raw-RLWE masking/decrypt/share-refresh code path
locally. Two-party runs split Bob-compute and Alice-receive paths over the
socket runtime and SCI field-to-ring bridge.

## Build Environment

On the GPU migration machine:

```bash
export HIPPO_ROOT=/root/Hippo-GPU-main
export PHANTOM_ROOT=/root/phantom-fhe-main
export CUDA_BIN=/usr/local/cuda/bin
export HIPPO_CUDA_ARCHITECTURES=90
export PATH="$CUDA_BIN:$PATH"
export JOBS=${JOBS:-32}
```

Use `HIPPO_CUDA_ARCHITECTURES=90` for H800/H100 and `89` for RTX 4080/4090
class validation machines.

Install baseline packages:

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential gcc-11 g++-11 cmake ninja-build git pkg-config \
  libssl-dev libgmp-dev libmpfr-dev \
  autoconf automake libtool texinfo yasm nasm
```

## CKKS-Matrix Build

```bash
cd "$HIPPO_ROOT/CKKS-Matrix"

cmake -S . -B build-gpu-phantom-no-seal -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
  -DCMAKE_CUDA_COMPILER="$CUDA_BIN/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 \
  -DPROJECT_R_ROOT="$HIPPO_ROOT" \
  -DHIPPO_ENABLE_CUDA=ON \
  -DHIPPO_USE_OPENBLAS=OFF \
  -DHIPPO_USE_PHANTOM=ON \
  -DPHANTOM_ROOT="$PHANTOM_ROOT" \
  -DPHANTOM_ENABLE_EXAMPLE=OFF \
  -DPHANTOM_ENABLE_BENCH=OFF \
  -DPHANTOM_ENABLE_TEST=OFF \
  -DPHANTOM_ENABLE_PYTHON_BINDING=OFF \
  -DPHANTOM_USE_CUDA_PTX=ON \
  -DHIPPO_CUDA_ARCHITECTURES="$HIPPO_CUDA_ARCHITECTURES" \
  -DCMAKE_CUDA_ARCHITECTURES="$HIPPO_CUDA_ARCHITECTURES"

cmake --build build-gpu-phantom-no-seal \
  --target demo_cuda_ppmm_correctness \
           demo_gpu_ckks_evaluator_no_seal_correctness \
           demo_phantom_ckks_runtime_no_seal \
  --parallel "$JOBS"
```

Run:

```bash
export LD_LIBRARY_PATH="$HIPPO_ROOT/CKKS-Matrix/build-gpu-phantom-no-seal/phantom-fhe/lib:${LD_LIBRARY_PATH:-}"
./build-gpu-phantom-no-seal/demo_cuda_ppmm_correctness
./build-gpu-phantom-no-seal/demo_gpu_ckks_evaluator_no_seal_correctness
./build-gpu-phantom-no-seal/demo_phantom_ckks_runtime_no_seal
```

## Transformer Build

```bash
cd "$HIPPO_ROOT/Transformer-CKKS"

cmake -S . -B build-gpu-no-seal -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
  -DCMAKE_CUDA_COMPILER="$CUDA_BIN/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DPROJECT_R_ROOT="$HIPPO_ROOT" \
  -DHIPPO_ENABLE_CUDA=ON \
  -DHIPPO_USE_OPENBLAS=OFF \
  -DHIPPO_ENABLE_PHANTOM=ON \
  -DHIPPO_PHANTOM_FHE_ROOT="$PHANTOM_ROOT" \
  -DHIPPO_CUDA_ARCHITECTURES="$HIPPO_CUDA_ARCHITECTURES" \
  -DCMAKE_CUDA_ARCHITECTURES="$HIPPO_CUDA_ARCHITECTURES" \
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=OFF

cmake --build build-gpu-no-seal \
  --target demo_encoder_24layer demo_no_seal_linear_modpack_correctness \
  --parallel "$JOBS"
```

Run:

```bash
export LD_LIBRARY_PATH="$HIPPO_ROOT/Transformer-CKKS/build-gpu-no-seal/phantom-fhe/lib:${LD_LIBRARY_PATH:-}"
./build-gpu-no-seal/demo_encoder_24layer \
  --model=bert-base --seq=64 --layers=1 \
  --he-threads=64 --mpc-threads=32
```

## Verification Scripts

Use the consolidated no-SEAL GPU gate:

```bash
cd "$HIPPO_ROOT"
scripts/verify_h800_gpu.sh
```

Individual gates:

```bash
scripts/verify_h800_phantom_no_seal_gpu.sh
scripts/verify_h800_transformer_no_seal_dependency_gate.sh
scripts/verify_h800_transformer_no_seal_regression.sh
scripts/verify_h800_transformer_no_seal_sci_loopback.sh
LAYERS_LIST="4 8 12 24" scripts/verify_h800_transformer_no_seal_layer_sweep.sh
```

The dependency gate builds:

```text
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
```

and rejects forbidden FHE/BLAS libraries in link output and build metadata.

## Validated No-SEAL Results

Recent validation on this machine:

- `demo_cuda_ppmm_correctness` passes.
- `demo_gpu_ckks_evaluator_no_seal_correctness` passes.
- `demo_phantom_ckks_runtime_no_seal` passes.
- `demo_no_seal_linear_modpack_correctness` passes for QKV, FC1, FC2, and MHA.
- `demo_encoder_24layer --model=bert-base --seq=64 --layers=1` runs through a
  complete encoder layer with per-stage timing, communication, MSE, and max-abs
  output.
- Standalone layer sweep has closed for `4/8/12/24` layers with relaxed
  migration thresholds.

Observed standalone `bert-base seq=64` final error after the no-SEAL migration
was roughly:

```text
1 layer   MSE ~= 1.27e-4
2 layers  MSE ~= 5.33e-4
4 layers  MSE ~= 3.97e-3
8 layers  MSE ~= 3.70e-2
12 layers MSE ~= 1.11e-1
24 layers MSE ~= 3.85e-1
```

These thresholds are intentionally loose for migration gating. Error tightening
is tracked separately from dependency removal.

## Profiling And Optimization

Use:

```bash
scripts/profile_h800_modpack.sh
```

Recent RTX 4080 SUPER validation of the default no-SEAL GPU path uses synthetic
weights and standalone execution. Sequential one-layer timings:

```text
bert-base  seq=64   layers=1   total ~= 2.46 s   MSE ~= 1.27e-4
bert-base  seq=128  layers=1   total ~= 3.01 s   MSE ~= 4.95e-6
bert-large seq=128  layers=1   total ~= 4.38 s   MSE ~= 8.25e-6
```

The default UA path is exact pedantic FP32 SGEMM. FP64 DGEMM and fused
integer/RNS UA remain comparison paths. A cross-tower batched SGEMM path was
implemented behind `HIPPO_CUDA_PPMM_UA_GROUPED_GEMM=1`, but full-encoder
profiles were slower on all three one-layer validation cases, so it remains
default-off.

## Runtime Switches

Useful debugging switches:

```bash
HIPPO_CUDA_PPMM=1
HIPPO_CUDA_PPMM_UA_FLOAT32=0
HIPPO_CUDA_PPMM_UA_FUSED=1
HIPPO_CUDA_PPMM_UA_GROUPED_GEMM=1
HIPPO_PHANTOM_EVALUATOR=0
HIPPO_CUDA_KEYSWITCH_STAGE1_BATCH=0
```

`HIPPO_CUDA_PPMM=1` forces supported PP-MM calls onto CUDA. The no-SEAL default
build is not intended to fall back to CPU OpenBLAS.

The default UA path is exact FP32 digit-panel SGEMM. It uses cuBLAS
`cublasGemmEx` with `CUBLAS_COMPUTE_32F_PEDANTIC` and `CUBLAS_PEDANTIC_MATH`,
so TF32 is not used. Digit bits are selected by shape: 8 bits for small K when
exact, 7 bits for medium K, and 6 bits for large K such as FC2/intermediate-size
paths. `HIPPO_CUDA_PPMM_UA_FLOAT32=0` disables this path and falls back to the
FP64 DGEMM reference path unless another explicit UA path is enabled.
`HIPPO_CUDA_PPMM_UA_DIGIT_BITS=6|7|8` can force a value, but unsafe choices fail
instead of silently producing modular residue errors.
`HIPPO_CUDA_PPMM_UA_FLOAT32_LEFT_DIGIT_BATCH=0` batches all left digits; the
default batches up to four left digits per SGEMM to limit temporary memory.

`HIPPO_CUDA_PPMM_UA_FUSED=1` explicitly enables the experimental integer/RNS
fused UA kernel and takes precedence over the default FP32 path. It remains
available as a fallback and comparison path.

`HIPPO_CUDA_PPMM_UA_GROUPED_GEMM=1` explicitly enables the experimental
cross-tower batched SGEMM path. It is intentionally default-off because current
full-encoder profiles are slower than the normal per-tower SGEMM path.

`HIPPO_PHANTOM_EVALUATOR=0` forces the Hippo-native evaluator fallback for
debug comparison when the Phantom bridge is enabled by default.

`HIPPO_CUDA_KEYSWITCH_STAGE1_BATCH=0` lets the GPU process all switch components
in one stage-1 batch after checking memory pressure.

## Remaining Work

The remaining work is optimization and numerical calibration:

1. Continue profiling ModPack, UA/UB, batched key-switch, and nonlinear
   evaluator kernels with Nsight Systems/Compute.
2. Reduce multi-layer error drift by tightening scale metadata, approximation
   constants, and share-refresh quantization.
3. Promote the routine CI/regression gate from 1-layer smoke tests to scheduled
   `4/8/12/24` layer sweeps.
4. Decide whether ModPack should remain a Hippo-owned GPU RNS primitive or be
   reimplemented against lower-level Phantom key-switch internals if Phantom
   exposes those APIs.
