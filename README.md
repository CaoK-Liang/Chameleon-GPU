# GPU Private Transformer Inference Runtime

This repository contains a CUDA implementation of a private Transformer
encoder runtime. It uses PhantomFHE for CKKS operations, project CUDA kernels
for protocol conversions, and cuBLAS/cuBLASLt for GPU matrix operations.

The build produces one executable:

```text
Transformer-CKKS/build-final/demo_encoder_24layer
```

The executable supports the following configurations:

| Model argument | Sequence length | Full-depth layers |
| --- | ---: | ---: |
| `gpt2` | 64 | 12 |
| `bert-base` | 128 | 12 |
| `bert-large` | 128 | 24 |

## 1. System requirements

- Linux on x86-64;
- an NVIDIA GPU and a compatible driver;
- CUDA Toolkit with `nvcc`, cuBLAS, and cuBLASLt;
- CMake 3.16 or newer and Ninja;
- GCC/G++ 11, or another host compiler supported by the installed CUDA
  Toolkit;
- OpenSSL, GMP, and MPFR development packages.

Example dependency installation on Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential gcc-11 g++-11 cmake ninja-build git pkg-config \
  libssl-dev libgmp-dev libmpfr-dev
```

Confirm that the GPU toolchain is visible before configuring the project:

```bash
nvidia-smi
/usr/local/cuda/bin/nvcc --version
gcc-11 --version
```

## 2. Prepare source paths

Run the following commands from the repository root. The packaged source may
contain PhantomFHE at `third_party/phantom-fhe`. If that directory is absent,
set `PHANTOM_ROOT` to an external PhantomFHE source or installation directory.

```bash
cd /path/to/project

export PROJECT_ROOT="$(pwd -P)"
export CHAMELEON_ROOT="${PROJECT_ROOT}"

if [[ -f "${PROJECT_ROOT}/third_party/phantom-fhe/CMakeLists.txt" ]]; then
  export PHANTOM_ROOT="${PROJECT_ROOT}/third_party/phantom-fhe"
else
  export PHANTOM_ROOT=/path/to/phantom-fhe
fi

export CUDA_BIN="${CUDA_BIN:-/usr/local/cuda/bin}"
export CHAMELEON_CUDA_ARCHITECTURES="${CHAMELEON_CUDA_ARCHITECTURES:-89}"
source cmake/chameleon-env.sh
```

CUDA architecture `89` targets Ada GPUs. Use `90` for H100/H800-class GPUs,
or set the value that matches the target GPU before running CMake.

## 3. Configure and compile

The following configuration builds the GPU CKKS runtime without the optional
EzPC/SCI two-party backend:

```bash
export CC_BIN="$(command -v gcc-11)"
export CXX_BIN="$(command -v g++-11)"

cmake -S Transformer-CKKS -B Transformer-CKKS/build-final -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="${CC_BIN}" \
  -DCMAKE_CXX_COMPILER="${CXX_BIN}" \
  -DCMAKE_CUDA_COMPILER="${CUDA_BIN}/nvcc" \
  -DCMAKE_CUDA_HOST_COMPILER="${CXX_BIN}" \
  -DCHAMELEON_ROOT="${CHAMELEON_ROOT}" \
  -DCHAMELEON_ENABLE_CUDA=ON \
  -DCHAMELEON_USE_OPENBLAS=OFF \
  -DCHAMELEON_ENABLE_PHANTOM=ON \
  -DCHAMELEON_PHANTOM_FHE_ROOT="${PHANTOM_ROOT}" \
  -DCHAMELEON_CUDA_ARCHITECTURES="${CHAMELEON_CUDA_ARCHITECTURES}" \
  -DCMAKE_CUDA_ARCHITECTURES="${CHAMELEON_CUDA_ARCHITECTURES}" \
  -DTRANSFORMER_CKKS_USE_EZPC_SCI=OFF

cmake --build Transformer-CKKS/build-final \
  --target demo_encoder_24layer \
  -j "$(nproc)"
```

Use a new build directory when changing the CUDA architecture, CUDA Toolkit,
or host compiler.

## 4. Run smoke tests

The smoke mode runs one encoder layer for each supported model configuration:

```bash
LAYERS_MODE=smoke bash scripts/run_final_models.sh
```

The same tests can be launched separately:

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

## 5. Run the full model configurations

Run all three configurations sequentially:

```bash
bash scripts/run_final_models.sh
```

Logs are written under
`Transformer-CKKS/build-final/final_runs/`. The thread counts and log
directory can be overridden when needed:

```bash
HE_THREADS=64 MPC_THREADS=32 \
LOG_DIR=/path/to/logs \
bash scripts/run_final_models.sh
```

To run the models individually:

```bash
./Transformer-CKKS/build-final/demo_encoder_24layer \
  --model=gpt2 --seq=64 --layers=12 \
  --he-threads=64 --mpc-threads=32

./Transformer-CKKS/build-final/demo_encoder_24layer \
  --model=bert-base --seq=128 --layers=12 \
  --he-threads=64 --mpc-threads=32

./Transformer-CKKS/build-final/demo_encoder_24layer \
  --model=bert-large --seq=128 --layers=24 \
  --he-threads=64 --mpc-threads=32
```

Runtime output and generated logs contain timing and communication accounting,
including per-stage time, conversion time and traffic, aggregate phase time,
wire payload bytes, setup time, and optional two-party socket traffic.

## 6. Optional two-party loopback

EzPC/SCI is optional and is not required for the default build above. Prepare
an EzPC/SCI installation, set its paths explicitly, and launch the loopback
runner as follows:

```bash
export EZPC_ROOT=/path/to/EzPC
export SCI_INSTALL_PREFIX="${EZPC_ROOT}/SCI/build/install"

MODEL=gpt2 SEQ=64 LAYERS=1 PORT=18123 \
  bash scripts/run_two_party_loopback.sh
```

The script creates a separate `Transformer-CKKS/build-final-2pc` directory and
launches the two parties as separate operating-system processes.

## 7. Dependency check

After compilation, the following command checks that the executable is not
linked to removed CPU HE or BLAS backends:

```bash
ldd Transformer-CKKS/build-final/demo_encoder_24layer \
  | grep -Ei 'libseal|libhexl|libopenblas|libblas\.so|liblapack' || true
```

No matching line should be printed. CUDA, cuBLAS, cuBLASLt, and PhantomFHE are
expected dependencies.

## 8. Common build issues

- If CMake cannot find PhantomFHE, verify that
  `${PHANTOM_ROOT}/CMakeLists.txt` or `${PHANTOM_ROOT}/include/phantom.h`
  exists and pass `CHAMELEON_PHANTOM_FHE_ROOT` again.
- If `nvcc` rejects the host compiler, choose a GCC/G++ version supported by
  the installed CUDA Toolkit and reconfigure in a new build directory.
- If CUDA code is built for the wrong GPU, set both CUDA architecture options
  to the GPU's compute capability and reconfigure.
- If the executable cannot load a library, source `cmake/chameleon-env.sh` in
  the same shell before running it.

Third-party license and attribution files must be retained when redistributing
the source package.
