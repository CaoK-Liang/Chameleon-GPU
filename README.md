# Hippo-GPU

Hippo-GPU is the GPU migration of the Hippo privacy-preserving Transformer
inference project. The CPU baseline is kept at `/root/Hippo-main`; this tree
keeps the same encoder-stage order while replacing the default backend with
PhantomFHE, Hippo CUDA kernels, and CUDA/cuBLAS matrix acceleration.

The default delivery target is no-SEAL and no-OpenBLAS. SEAL, HEXL, OpenBLAS,
generic BLAS, and LAPACK are not required by default GPU targets and are
rejected by the dependency gate.

## Current Scope

Supported encoder cases:

```text
bert-base   seq=64    12 encoder layers
bert-base   seq=128   12 encoder layers
bert-large  seq=128   24 encoder layers
```

The current executable demos run continuous encoder blocks:

```text
QKV -> Attention score -> softmax_euston -> Attention head
    -> Multi-head attention -> LayerNorm 1 -> FC1 -> GELU -> FC2 -> LayerNorm 2
```

The default demos use deterministic synthetic input activations and synthetic
weights generated from fixed seeds. They are intended for migration,
correctness, dependency, and performance validation. They do not yet load a
real BERT checkpoint and do not include tokenizer, embedding lookup, attention
mask preprocessing, pooler, or classifier heads.

The encrypted operator path itself is not a mock path: QKV/FC/MHA, score/head
CCMM, softmax, LayerNorm, GELU, ModPack, key-switch, rotation, rescale, and
share-refresh run through Hippo/Phantom GPU runtime code. The plain reference
path is used only for error reporting.

For a compact environment/build/run guide, see
[`README_QUICKSTART_GPU.md`](README_QUICKSTART_GPU.md). For detailed performance
architecture, see
[`README_GPU_ACCELERATION.md`](README_GPU_ACCELERATION.md).

## Repository Layout

```text
Hippo-GPU-main/
  CKKS-Matrix/          GPU CKKS/RLWE/MLWE kernels, ModPack, PP-MM, demos.
  Transformer-CKKS/     End-to-end BERT encoder private inference demos.
  EzPC/                 Optional EzPC/SCI checkout for two-party builds.
  scripts/              Build, dependency-gate, regression, and profiling.
  cmake/                Environment helper scripts.

/root/phantom-fhe-main  PhantomFHE runtime source used by the GPU build.
```

## Dependency Policy

Allowed default backend dependencies:

- CUDA runtime and cuBLAS.
- PhantomFHE from `/root/phantom-fhe-main`.
- OpenMP and standard system libraries.
- EzPC/SCI only for explicit two-party builds.

Forbidden in default GPU targets:

- SEAL and HEXL.
- CPU OpenBLAS, generic BLAS, and LAPACK.
- Compatibility sources that bring those libraries into the build graph.

## System Requirements

Install baseline packages:

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential gcc-11 g++-11 cmake ninja-build git pkg-config \
  libssl-dev libgmp-dev libmpfr-dev \
  autoconf automake libtool texinfo yasm nasm
```

Set the local environment:

```bash
export HIPPO_ROOT=/root/Hippo-GPU-main
export PHANTOM_ROOT=/root/phantom-fhe-main
export CUDA_BIN=/usr/local/cuda/bin
export PATH="$CUDA_BIN:$PATH"
export JOBS=${JOBS:-32}
```

Set the CUDA architecture for the actual GPU:

```bash
# H800/H100:
export HIPPO_CUDA_ARCHITECTURES=90

# RTX 4080/4090 class validation machines:
# export HIPPO_CUDA_ARCHITECTURES=89
```

If PhantomFHE is stored elsewhere, set `PHANTOM_ROOT` before configuring.

## Build CKKS-Matrix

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

cmake --build build-gpu-phantom-no-seal --parallel "$JOBS"
```

Run core GPU demos:

```bash
export LD_LIBRARY_PATH="$HIPPO_ROOT/CKKS-Matrix/build-gpu-phantom-no-seal/phantom-fhe/lib:${LD_LIBRARY_PATH:-}"
./build-gpu-phantom-no-seal/demo_cuda_ppmm_correctness
./build-gpu-phantom-no-seal/demo_gpu_ckks_evaluator_no_seal_correctness
./build-gpu-phantom-no-seal/demo_phantom_ckks_runtime_no_seal
```

## Build Transformer-CKKS

Standalone build:

```bash
cd "$HIPPO_ROOT/Transformer-CKKS"

cmake -S . -B build-gpu-no-seal -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
  -DCMAKE_CUDA_COMPILER="$CUDA_BIN/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 \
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

Run a one-layer smoke test:

```bash
export LD_LIBRARY_PATH="$HIPPO_ROOT/Transformer-CKKS/build-gpu-no-seal/phantom-fhe/lib:${LD_LIBRARY_PATH:-}"
./build-gpu-no-seal/demo_encoder_24layer \
  --model=bert-base --seq=64 --layers=1 \
  --he-threads=64 --mpc-threads=32 \
  --profile-ops
```

Run full supported standalone cases:

```bash
./build-gpu-no-seal/demo_encoder_24layer \
  --model=bert-base --seq=64 --layers=12 \
  --he-threads=64 --mpc-threads=32

./build-gpu-no-seal/demo_encoder_24layer \
  --model=bert-base --seq=128 --layers=12 \
  --he-threads=64 --mpc-threads=32

./build-gpu-no-seal/demo_encoder_24layer \
  --model=bert-large --seq=128 --layers=24 \
  --he-threads=64 --mpc-threads=32
```

## Two-Party Mode

Two-party execution requires EzPC/SCI. The loopback verifier builds an SCI
enabled no-SEAL target and runs Alice/Bob locally:

```bash
cd "$HIPPO_ROOT"
scripts/verify_h800_transformer_no_seal_sci_loopback.sh
```

Manual Alice/Bob commands are documented in
[`Transformer-CKKS/README.md`](Transformer-CKKS/README.md).

## Verification

Run the consolidated gate:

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

The dependency gate builds the encoder and QKV/FC/score/attention/nonlinear
operator demos, checks link output, scans the build graph, and runs the ModPack
correctness demo. Override the architecture to match the actual GPU, for
example compute capability `89` on RTX 4080/4090 class machines:

```bash
HIPPO_CUDA_ARCHITECTURES=89 scripts/verify_h800_transformer_no_seal_dependency_gate.sh
```

## Profiling

Use:

```bash
scripts/profile_h800_modpack.sh
```

The encoder demo can also emit per-stage and per-substep timings directly:

```bash
./build-gpu-no-seal/demo_encoder_24layer \
  --model=bert-base --seq=64 --layers=1 \
  --he-threads=64 --mpc-threads=32 \
  --profile-ops
```

Current standalone one-layer reference numbers from the RTX 4080 SUPER
validation build, using synthetic weights and default no-SEAL GPU paths:

```text
bert-base  seq=64   layers=1   total ~= 2.46 s   MSE ~= 1.27e-4
bert-base  seq=128  layers=1   total ~= 3.01 s   MSE ~= 4.95e-6
bert-large seq=128  layers=1   total ~= 4.38 s   MSE ~= 8.25e-6
```

These are standalone process timings, not two-machine network timings.

## Important Runtime Switches

```bash
# Disable the default exact FP32 UA path and use the FP64 DGEMM reference path.
HIPPO_CUDA_PPMM_UA_FLOAT32=0

# Explicitly enable the experimental fused integer/RNS UA kernel.
HIPPO_CUDA_PPMM_UA_FUSED=1

# Explicitly enable the experimental cross-tower batched SGEMM path.
# It is currently slower on the validation machines, so it is default-off.
HIPPO_CUDA_PPMM_UA_GROUPED_GEMM=1

# Force Hippo-native evaluator fallback for debugging.
HIPPO_PHANTOM_EVALUATOR=0
```

The default UA path is exact pedantic FP32 digit-panel SGEMM. It disables TF32,
chooses safe 6/7/8-bit digit bases by shape, and currently beats both the FP64
DGEMM reference path and the optional fused integer/RNS UA path on the current
validation workload.

## Output Files

Network benchmark scripts write timestamped output under:

```text
$HIPPO_ROOT/OUTPUT/project_r_all_networks_<timestamp>/
```

Key files:

```text
project_r_all_networks_results.tsv   Per case total time and communication.
project_r_all_networks_stages.tsv    Per stage time and communication.
project_r_all_networks_summary.txt   Human-readable case summary.
driver.log                           Script log.
run_manifest.txt                     Model, network, and thread configuration.
```
