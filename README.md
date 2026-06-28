# Hippo-GPU

Hippo-GPU is the GPU migration of the Hippo privacy-preserving Transformer
inference project. The CPU baseline is kept at `/root/Hippo-main`; this tree
keeps the same encoder inference flow while replacing the default backend with
PhantomFHE, Hippo CUDA kernels, and CUDA/cuBLAS matrix acceleration.

The default build is no-SEAL and no-OpenBLAS. SEAL, HEXL, OpenBLAS, generic
BLAS, and LAPACK are not required and are rejected by the H800 dependency gate.

## What This Repository Contains

```text
Hippo-GPU-main/
  CKKS-Matrix/          GPU CKKS/RLWE/MLWE kernels, ModPack, PP-MM, demos.
  Transformer-CKKS/     End-to-end BERT encoder private inference demos.
  EzPC/                 Optional EzPC/SCI checkout for two-party builds.
  scripts/              H800 build, dependency-gate, regression, profiling.
  cmake/                Environment helper scripts.

/root/phantom-fhe-main  PhantomFHE runtime source used by the GPU build.
```

Supported encoder cases:

```text
bert-base   seq=64    12 encoder layers
bert-base   seq=128   12 encoder layers
bert-large  seq=128   24 encoder layers
```

The current demo evaluates continuous encoder blocks. It does not include token
embedding, attention masks, pooler, or classifier heads.

## Dependency Policy

Allowed default backend dependencies:

- CUDA runtime and cuBLAS.
- PhantomFHE from `/root/phantom-fhe-main`.
- OpenMP and standard system libraries.
- EzPC/SCI for explicit two-party builds.

Forbidden in default GPU targets:

- SEAL and HEXL.
- CPU OpenBLAS, generic BLAS, and LAPACK.
- Historical compatibility sources that bring those dependencies into the
  build graph.

## System Requirements

The current machine is treated as an H800/H100 class target, so CUDA
architecture defaults to `90`.

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential gcc-11 g++-11 cmake ninja-build git pkg-config \
  libssl-dev libgmp-dev libmpfr-dev \
  autoconf automake libtool texinfo yasm nasm
```

Environment:

```bash
export HIPPO_ROOT=/root/Hippo-GPU-main
export PHANTOM_ROOT=/root/phantom-fhe-main
export CUDA_BIN=/usr/local/cuda/bin
export HIPPO_CUDA_ARCHITECTURES=90
export PATH="$CUDA_BIN:$PATH"
```

If PhantomFHE is stored at `/root/phantom-fhe`, set `PHANTOM_ROOT` to that path
before configuring.

## Build CKKS-Matrix

```bash
cd "$HIPPO_ROOT/CKKS-Matrix"

cmake -S . -B build-h800-phantom-no-seal -G Ninja \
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

cmake --build build-h800-phantom-no-seal --parallel 112
```

Run core GPU demos:

```bash
export LD_LIBRARY_PATH="$HIPPO_ROOT/CKKS-Matrix/build-h800-phantom-no-seal/phantom-fhe/lib:${LD_LIBRARY_PATH:-}"
./build-h800-phantom-no-seal/demo_cuda_ppmm_correctness
./build-h800-phantom-no-seal/demo_gpu_ckks_evaluator_no_seal_correctness
./build-h800-phantom-no-seal/demo_phantom_ckks_runtime_no_seal
```

## Build Transformer-CKKS

Standalone build:

```bash
cd "$HIPPO_ROOT/Transformer-CKKS"

cmake -S . -B build-h800-no-seal -G Ninja \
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

cmake --build build-h800-no-seal \
  --target demo_encoder_24layer demo_no_seal_linear_modpack_correctness \
  --parallel 112
```

Run a one-layer encoder smoke test:

```bash
export LD_LIBRARY_PATH="$HIPPO_ROOT/Transformer-CKKS/build-h800-no-seal/phantom-fhe/lib:${LD_LIBRARY_PATH:-}"
./build-h800-no-seal/demo_encoder_24layer \
  --model=bert-base --seq=64 --layers=1 \
  --he-threads=32 --mpc-threads=32
```

Run a full `bert-base seq=128` standalone case:

```bash
./build-h800-no-seal/demo_encoder_24layer \
  --model=bert-base --seq=128 --layers=12 \
  --he-threads=64 --mpc-threads=32 \
  --hidden-std=1.0 --weight-std=0.02 --share-mask-std=0.003
```

## Two-Party Mode

Two-party execution requires EzPC/SCI:

```bash
cd "$HIPPO_ROOT"
scripts/verify_h800_transformer_no_seal_sci_loopback.sh
```

For manual Alice/Bob commands, see `Transformer-CKKS/README.md`.

## Verification

Run the consolidated H800 gate:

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
correctness demo.

## Profiling

Use:

```bash
scripts/profile_h800_modpack.sh
```

This profiles the one-layer encoder and the no-SEAL ModPack correctness path.
Recent H800 profiling after UA all-RNS-tower batching reduced measured
`bert-base seq=64` one-layer encoder time from about `7875 ms` to `7614 ms`.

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
