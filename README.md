# Hippo-GPU Final

Hippo-GPU is the GPU version of Hippo private Transformer inference. It keeps
the CPU Hippo encoder flow, but replaces the CPU SEAL/OpenBLAS backend with a
no-SEAL GPU runtime:

- PhantomFHE supplies CKKS context, keys, ciphertext ownership, evaluator
  operations, NTT/RNS/key-switch/rotation/relinearization/rescale support.
- Hippo CUDA kernels implement the project-specific coefficient-RLWE,
  slot-RLWE, ModPack, share-refresh, SinC, and PP-MM bridge paths.
- CUDA/cuBLAS/cuBLASLt accelerate matrix-heavy GPU paths. CPU OpenBLAS, generic
  BLAS, LAPACK, SEAL, and HEXL are not part of the final default build.

The final executable is `demo_encoder_24layer`. The default configuration uses
compact raw-RLWE batch serialization and GPU half-pack communication. The old
experimental variants and generated build directories have been removed; the
validated local build directory is `Transformer-CKKS/build-final`.

## Supported Models

The final validation scope is:

```text
bert-base   seq=64    12 encoder layers
bert-base   seq=128   12 encoder layers
bert-large  seq=128   24 encoder layers
```

Each encoder layer follows the same stage order as the CPU Hippo version:

```text
QKV
Attention score
Softmax
Attention head
Multi-head attention
LayerNorm 1
FC1
GELU
FC2
LayerNorm 2
```

The demo uses deterministic synthetic activations and weights for migration and
performance validation. The encrypted operator path is real GPU/Phantom code;
the plaintext path is used only for parity and MSE reporting.

## Dependencies

Expected local layout:

```text
/root/Hippo-GPU-main      this repository
/root/phantom-fhe-main    PhantomFHE source tree
/usr/local/cuda           CUDA toolkit
```

Install system packages:

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential gcc-11 g++-11 cmake git pkg-config \
  libssl-dev libgmp-dev libmpfr-dev \
  autoconf automake libtool texinfo yasm nasm
```

Set the environment:

```bash
cd /root/Hippo-GPU-main
source cmake/project-r-env.sh
```

The current machine used for this final validation has RTX 4080 SUPER GPUs, so
the default CUDA architecture is `89`. Use `90` for H800/H100:

```bash
export HIPPO_CUDA_ARCHITECTURES=90
```

## Build

Configure and build the final no-SEAL target:

```bash
cd /root/Hippo-GPU-main

cmake -S Transformer-CKKS -B Transformer-CKKS/build-final \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 \
  -DPROJECT_R_ROOT=/root/Hippo-GPU-main \
  -DHIPPO_ENABLE_CUDA=ON \
  -DHIPPO_USE_OPENBLAS=OFF \
  -DHIPPO_ENABLE_PHANTOM=ON \
  -DHIPPO_PHANTOM_FHE_ROOT=/root/phantom-fhe-main \
  -DHIPPO_CUDA_ARCHITECTURES="${HIPPO_CUDA_ARCHITECTURES:-89}" \
  -DCMAKE_CUDA_ARCHITECTURES="${HIPPO_CUDA_ARCHITECTURES:-89}" \
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=OFF

cmake --build Transformer-CKKS/build-final --target demo_encoder_24layer -j 16
```

The final build must report:

```text
PhantomFHE source runtime enabled
SEAL/HEXL compatibility removed
BLAS backend: disabled; CUDA/cuBLAS is required
```

## Run

Use 64 HE threads and 32 MPC threads for the final local measurements:

```bash
./Transformer-CKKS/build-final/demo_encoder_24layer \
  --model=bert-base --seq=64 --layers=12 \
  --he-threads=64 --mpc-threads=32

./Transformer-CKKS/build-final/demo_encoder_24layer \
  --model=bert-base --seq=128 --layers=12 \
  --he-threads=64 --mpc-threads=32

./Transformer-CKKS/build-final/demo_encoder_24layer \
  --model=bert-large --seq=128 --layers=24 \
  --he-threads=64 --mpc-threads=32
```

Or run all three:

```bash
scripts/run_final_models.sh
```

Logs are written to `Transformer-CKKS/build-final/final_runs/`.

## Two-Party Loopback

`scripts/run_final_models.sh` is the standalone local measurement path. To run
the privacy inference as a real two-party loopback, use the SCI-enabled script
below. It builds `Transformer-CKKS/build-final-2pc` with
`TRANSFORMER_CKKS_USE_EZPC_SCI=ON`, then starts two OS processes: Alice listens
on localhost and Bob connects to the same port.

```bash
scripts/run_two_party_loopback.sh
```

Useful overrides:

```bash
MODEL=bert-base SEQ=64 LAYERS=1 PORT=18123 \
  scripts/run_two_party_loopback.sh
```

By default the script uses `/root/EzPC/SCI/build-ninja/install` when present,
otherwise `/root/EzPC/SCI/build/install`. Override with
`SCI_INSTALL_PREFIX=/path/to/sci/install` if needed. Logs are written to
`Transformer-CKKS/build-final-2pc/two_party_loopback/` and contain separate
`two_party=ALICE` and `two_party=BOB` runs plus socket communication counters.

## Final Validation Results

Measured on this machine with two RTX 4080 SUPER GPUs. The executable uses one
GPU for the current standalone run.

```text
model                 layers  total time   avg/layer   communication   MSE vs plain approximate
bert-base seq=64        12      26.318 s    2.193 s     1871.892 MB     2.694695e-09
bert-base seq=128       12      35.888 s    2.991 s     3391.315 MB     1.651918e-09
bert-large seq=128      24     100.401 s    4.183 s     8506.538 MB     2.384219e-09
```

Per-layer communication in the final default version:

```text
bert-base seq=64      155.991 MB/layer
bert-base seq=128     282.610 MB/layer
bert-large seq=128    354.439 MB/layer
```

The communication-heavy conversion points are still Softmax MPC-to-slot-RLWE,
GELU MPC-to-slot-RLWE, and Attention score/head MPC-to-SinC.

## Dependency Gate

After building, verify that no forbidden libraries are linked:

```bash
ldd Transformer-CKKS/build-final/demo_encoder_24layer \
  | egrep -i 'libseal|libhexl|libopenblas|libblas\.so|liblapack' || true
```

The expected output is empty. The expected allowed GPU libraries include
`libPhantom.so`, `libcudart.so`, `libcublas.so`, and `libcublasLt.so`.

## Project Layout

```text
CKKS-Matrix/          GPU CKKS/RLWE/MLWE primitives, PP-MM, ModPack, Phantom bridge.
Transformer-CKKS/     final Transformer encoder runtime and demo.
cmake/                environment helper.
scripts/              final run script and optional plaintext weight export helper.
models/               optional local model/plaintext assets.
third_party/          local third-party notes.
```

## Notes

- The default path does not require SEAL, HEXL, OpenBLAS, BLAS, or LAPACK.
- PhantomFHE is required and is built as part of `Transformer-CKKS/build-final`.
- Accuracy numbers above compare encrypted approximate inference against the
  same plaintext approximate pipeline. Exact nonlinear approximation error is
  reported separately by the executable.
- Build artifacts are intentionally kept under `Transformer-CKKS/build-final`;
  remove and rebuild that directory when changing CUDA architecture or Phantom.
