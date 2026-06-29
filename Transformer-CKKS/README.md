# Hippo Transformer-CKKS

`Transformer-CKKS` is the end-to-end Hippo-GPU Transformer encoder inference
path. The default build is a no-SEAL, no-OpenBLAS GPU build: CKKS context/key
material comes from PhantomFHE, encrypted matrix work uses Hippo CUDA kernels
and cuBLAS, and two-party share conversion uses the Hippo/EzPC-SCI runtime.

The inference flow is intentionally kept aligned with the CPU Hippo project in
`/root/Hippo-main`; the migration changes the FHE/linear-algebra backend, not
the encoder-stage order.

The current demos use deterministic synthetic input activations and synthetic
weights. They are migration/performance/correctness drivers, not checkpoint
loaders. The encrypted operator runtime is real no-SEAL GPU code; the plain
reference path is used only to report MSE and max-absolute error.

## Supported Encoder Cases

```text
bert-base   seq=64    12 encoder layers
bert-base   seq=128   12 encoder layers
bert-large  seq=128   24 encoder layers
```

The current demo evaluates continuous encoder blocks. Embedding lookup,
attention masks, pooler, and classifier heads are outside this demo path.

For a detailed operator-by-operator acceleration description, see
[`../README_GPU_ACCELERATION.md`](../README_GPU_ACCELERATION.md).

## Encoder Pipeline

Each layer runs the same stage order as the CPU implementation:

```text
QKV
Attention score
softmax_euston
Attention head
Multi-head attention
LayerNorm 1
FC1
GELU
FC2
LayerNorm 2
```

Runtime mapping in the GPU build:

- `QKV`, `FC1`, `FC2`, and `Multi-head attention` use MPC shares at the
  boundary, GPU coefficient-RLWE internally, CUDA/cuBLAS PT-CT multiplication,
  Hippo GPU ModPack, and raw GPU-RLWE-to-MPC share refresh.
- `Attention score` and `Attention head` use the no-SEAL SinC/batch-CCMM path
  with Phantom-owned context/key material and Hippo GPU key-switch helpers.
- `softmax_euston`, `layernorm_euston`, and `gelu_moai` run encrypted slot-RLWE
  approximations through the Phantom/Hippo GPU evaluator bridge.
- Two-party mode serializes explicit Hippo raw-RLWE payloads and SCI messages;
  it does not synchronize SEAL objects.

## Source Layout

```text
src/linear/
  linear_QKV.*                    Q/K/V projection.
  linear_score.*                  Attention score K * Q^T.
  attention_head.*                Softmax * V attention head.
  multi_head_attention.*          Output projection after attention heads.
  linear_fc1.*                    First FFN layer.
  linear_fc2.*                    Second FFN layer.
  no_seal_sinc_runtime.*          Shared SinC encryption/CCMM/share bridge.
  mpc_types.hpp                   Share containers and per-stage stats.

src/nolinear/
  softmax_euston.*                Encrypted softmax approximation.
  layernorm_euston.*              Encrypted LayerNorm approximation.
  gelu_moai.*                     Encrypted GELU polynomial approximation.
  no_seal_gpu_evaluator.hpp       Phantom/Hippo evaluator dispatch.

src/runtime/
  no_seal_ckks_runtime.hpp        Phantom/Hippo runtime context and key bundle.
  gpu_coefficient_bridge.hpp      MPC <-> coefficient-RLWE bridge.
  gpu_slot_bridge.hpp             MPC <-> slot-RLWE bridge.
  two_party_runtime.hpp           Alice/Bob socket runtime.
  sci_bridge.hpp                  EzPC/SCI field-to-ring bridge.

demo/
  demo_encoder_24layer.cpp        Continuous multi-layer encoder path.
  demo_no_seal_operator_smoke.cpp Operator smoke target body.
  demo_no_seal_linear_modpack_correctness.cpp
                                  QKV/FC/MHA ModPack correctness gate.
```

## Dependencies

Default local layout:

```text
/root/Hippo-GPU-main              This repository.
/root/phantom-fhe-main            PhantomFHE source tree.
/root/Hippo-GPU-main/EzPC/SCI/build/install
                                  EzPC/SCI install prefix for --2pc builds.
```

Required system tools:

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential gcc-11 g++-11 cmake ninja-build git pkg-config \
  libssl-dev libgmp-dev libmpfr-dev \
  autoconf automake libtool texinfo yasm nasm
```

CUDA must provide `nvcc` and cuBLAS. Use compute capability `90` on H800/H100
and `89` on RTX 4080/4090 class validation machines:

```bash
export HIPPO_ROOT=/root/Hippo-GPU-main
export PHANTOM_ROOT=/root/phantom-fhe-main
export CUDA_BIN=/usr/local/cuda/bin
export HIPPO_CUDA_ARCHITECTURES=90
export PATH="$CUDA_BIN:$PATH"
export JOBS=${JOBS:-32}
```

The default GPU build must not find, link, or require SEAL, HEXL, OpenBLAS,
BLAS, or LAPACK.

## Build Standalone Mode

Standalone mode runs one process and does not support `--2pc`.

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

If PhantomFHE is added as a source subdirectory, the shared library is under
the build tree:

```bash
export LD_LIBRARY_PATH="$HIPPO_ROOT/Transformer-CKKS/build-gpu-no-seal/phantom-fhe/lib:${LD_LIBRARY_PATH:-}"
```

Run a one-layer smoke test:

```bash
./build-gpu-no-seal/demo_encoder_24layer \
  --model=bert-base --seq=64 --layers=1 \
  --he-threads=64 --mpc-threads=32 \
  --profile-ops
```

Run a full supported configuration:

```bash
./build-gpu-no-seal/demo_encoder_24layer \
  --model=bert-base --seq=128 --layers=12 \
  --he-threads=64 --mpc-threads=32 \
  --hidden-std=1.0 --weight-std=0.02 --share-mask-std=0.003
```

## Build Two-Party Mode

Two-party mode requires EzPC/SCI. The consolidated script can build and verify
the loopback configuration:

```bash
cd "$HIPPO_ROOT"
scripts/verify_h800_transformer_no_seal_sci_loopback.sh
```

Manual build:

```bash
cd "$HIPPO_ROOT/Transformer-CKKS"

cmake -S . -B build-gpu-no-seal-sci -G Ninja \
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
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=ON \
  -DEZPC_ROOT="$HIPPO_ROOT/EzPC" \
  -DSCI_INSTALL_PREFIX="$HIPPO_ROOT/EzPC/SCI/build/install"

cmake --build build-gpu-no-seal-sci --target demo_encoder_24layer --parallel "$JOBS"
```

Alice is the server; Bob is the client. The SCI bridge uses `port + 10000`.

```bash
# Alice
./build-gpu-no-seal-sci/demo_encoder_24layer \
  --2pc --party=1 --port=18000 \
  --model=bert-base --seq=64 --layers=1 \
  --he-threads=64 --mpc-threads=32
```

```bash
# Bob
./build-gpu-no-seal-sci/demo_encoder_24layer \
  --2pc --party=2 --ip=127.0.0.1 --port=18000 \
  --model=bert-base --seq=64 --layers=1 \
  --he-threads=64 --mpc-threads=32
```

For two machines, replace `127.0.0.1` with Alice's IP address and open both
`port` and `port + 10000`.

## No-SEAL Operator Targets

The dependency gate builds these operator demos without SEAL/OpenBLAS:

```text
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

Run the full build/link/source dependency gate:

```bash
cd "$HIPPO_ROOT"
scripts/verify_h800_transformer_no_seal_dependency_gate.sh
```

Layer sweep:

```bash
LAYERS_LIST="4 8 12 24" scripts/verify_h800_transformer_no_seal_layer_sweep.sh
```

## Profiling

The ModPack/UA/UB profiling entry point is:

```bash
cd "$HIPPO_ROOT"
scripts/profile_h800_modpack.sh
```

Current standalone one-layer validation numbers with synthetic weights and the
default no-SEAL GPU path are:

```text
bert-base  seq=64   layers=1   total ~= 2.46 s   MSE ~= 1.27e-4
bert-base  seq=128  layers=1   total ~= 3.01 s   MSE ~= 4.95e-6
bert-large seq=128  layers=1   total ~= 4.38 s   MSE ~= 8.25e-6
```

These are local standalone process timings, not two-machine network timings.

The default UA fast path is exact pedantic FP32 cuBLAS SGEMM with safe 6/7/8-bit
digit bases selected by shape. To force the older FP64 DGEMM reference path:

```bash
HIPPO_CUDA_PPMM_UA_FLOAT32=0
```

`HIPPO_CUDA_PPMM_UA_FUSED=1` remains available for the fused integer/RNS
comparison path and takes precedence over the default FP32 path.

`HIPPO_CUDA_PPMM_UA_GROUPED_GEMM=1` enables an experimental cross-tower batched
SGEMM path. It is default-off because current full-encoder profiles are slower
than the normal per-tower SGEMM path.

## Output Counters

The encoder demo reports total time, per-stage time, communication, and error
metrics. Important fields include:

```text
total(measured)
stage=...
comm_MB=...
two_party_socket_comm_MB=...
sci_f2r_rounds=...
mse=...
max_abs=...
```

For comparison tables, keep the same metric definition across CPU and GPU runs.
