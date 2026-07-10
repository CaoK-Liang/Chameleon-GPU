# Chameleon-GPU

GPU repository: [CaoK-Liang/Chameleon-GPU](https://github.com/CaoK-Liang/Chameleon-GPU)

Chameleon-GPU is the no-SEAL/no-OpenBLAS GPU implementation of Chameleon private
Transformer encoder inference. It preserves the CPU encoder data flow and
operator logic while replacing the HE and matrix backends with:

- PhantomFHE for GPU CKKS context, keys, ciphertexts and evaluator operations.
- Chameleon CUDA kernels for coefficient/slot RLWE, ModPack, SinC and protocol
  bridges.
- CUDA, cuBLAS and cuBLASLt for GPU matrix work.

Only one runtime and one executable are retained:
`Transformer-CKKS/build-final/demo_encoder_24layer`.

## Models

```text
gpt2        seq=64    default 12 layers
bert-base   seq=128   default 12 layers
bert-large  seq=128   default 24 layers
```

`gpt2-64` uses hidden size 768 and 12 attention heads.

## Retained Layout

```text
CKKS-Matrix/          GPU CKKS/RLWE/MLWE and Chameleon CUDA implementation.
Transformer-CKKS/     Final encoder runtime and executable.
scripts/              Final three-model runner, two-party runner and optional
                      plaintext-weight exporter.
cmake/                Environment helper.
third_party/          Dependency policy note; no SEAL/OpenBLAS source.
```

Historical ablations, compatibility demos, matrix benchmark targets, downloaded
model caches and old build trees have been removed.

## Dependencies

```text
/root/Chameleon-GPU
/root/phantom-fhe-main
/usr/local/cuda
```

Install baseline packages:

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential gcc-11 g++-11 cmake git pkg-config \
  libssl-dev libgmp-dev libmpfr-dev
```

Set the environment:

```bash
cd /root/Chameleon-GPU
source cmake/chameleon-env.sh
```

The default architecture is `89` for the current Ada GPU. Set
`CHAMELEON_CUDA_ARCHITECTURES=90` for H800/H100.

## Build

```bash
cd /root/Chameleon-GPU

cmake -S Transformer-CKKS -B Transformer-CKKS/build-final \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 \
  -DCHAMELEON_ENABLE_CUDA=ON \
  -DCHAMELEON_ENABLE_PHANTOM=ON \
  -DCHAMELEON_PHANTOM_FHE_ROOT=/root/phantom-fhe-main \
  -DCHAMELEON_CUDA_ARCHITECTURES="${CHAMELEON_CUDA_ARCHITECTURES:-89}" \
  -DCMAKE_CUDA_ARCHITECTURES="${CHAMELEON_CUDA_ARCHITECTURES:-89}" \
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=OFF

cmake --build Transformer-CKKS/build-final \
  --target demo_encoder_24layer -j 16
```

Configuration must report:

```text
PhantomFHE source runtime enabled
SEAL/HEXL compatibility removed
BLAS backend: disabled; CUDA/cuBLAS is required
```

## Run

One-layer smoke tests:

```bash
./Transformer-CKKS/build-final/demo_encoder_24layer \
  --model=gpt2 --seq=64 --layers=1 \
  --he-threads=64 --mpc-threads=32

./Transformer-CKKS/build-final/demo_encoder_24layer \
  --model=bert-base --seq=128 --layers=1 \
  --he-threads=64 --mpc-threads=32

./Transformer-CKKS/build-final/demo_encoder_24layer \
  --model=bert-large --seq=128 --layers=1 \
  --he-threads=64 --mpc-threads=32
```

Run all full-depth models with `scripts/run_final_models.sh`.

## Reference Results

Fresh full-depth runs after the Chameleon rename and clean rebuild:

```text
model                  layers    time         communication    MSE vs plain reference
gpt2 seq=64            12        13.982 s     1485.014 MB      1.719234e-09
bert-base seq=128      12        22.311 s     2900.675 MB      1.709936e-08
bert-large seq=128     24        58.601 s     7399.490 MB      2.168060e-09
```

The 12-layer runs each produced 120 stage, 240 conversion and 240 wire-parity
records. The 24-layer run produced 240 stage, 480 conversion and 480
wire-parity records. Every layer and aggregate phase-accounting gate passed.

## Profiling

Every layer reports:

- `[conversion-profile]`: every MPC/RLWE/SinC conversion time and
  communication.
- `[phase-profile]`: HE compute versus HE/MPC conversion time.
- `[stage-profile]`: Attention layer, Attention score, Softmax, Attention
  head, Multi-head attention, LayerNorm1, FC1, GELU, FC2 and LayerNorm2.

`[phase-profile-total] ... accounting_status=PASS` is the accounting gate.
Setup and plaintext reference work are reported separately.

## Two-Party Loopback

Two-party mode is an optional build configuration of this same source:

```bash
MODEL=gpt2 SEQ=64 LAYERS=1 PORT=18123 \
  scripts/run_two_party_loopback.sh
```

The script creates `Transformer-CKKS/build-final-2pc` only when requested and
starts separate Alice and Bob OS processes.

## Dependency Gate

```bash
ldd Transformer-CKKS/build-final/demo_encoder_24layer \
  | egrep -i 'libseal|libhexl|libopenblas|libblas\.so|liblapack' || true
```

Expected output is empty. Phantom, CUDA, cuBLAS and cuBLASLt are allowed.
