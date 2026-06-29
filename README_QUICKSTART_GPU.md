# Hippo-GPU Quickstart

这个文档只说明如何在当前 GPU 版本上快速配置环境、构建、运行和复现实验结果。更详细的
算子级加速设计见 [`README_GPU_ACCELERATION.md`](README_GPU_ACCELERATION.md)，迁移状态见
[`GPU_MIGRATION.md`](GPU_MIGRATION.md)。

## 项目是什么

`/root/Hippo-GPU-main` 是 `/root/Hippo-main` 的 GPU 迁移版本。目标是保持 CPU 版
Hippo Transformer 隐私推理流程不变，只把后端从 CPU SEAL/OpenBLAS 路径换成：

- PhantomFHE：CKKS runtime、context、key material、encode/decode、encrypt/decrypt
  和可用的 GPU evaluator API。
- Hippo CUDA kernels：Hippo 协议特有的 RLWE/MLWE layout、ModPack、key-switch、
  SinC/CCMM、slot/coefficient bridge。
- CUDA/cuBLAS：线性层 UA/UB digit-panel 矩阵乘。

默认交付目标是 no-SEAL/no-OpenBLAS。默认 GPU 构建不需要 SEAL、HEXL、OpenBLAS、
BLAS 或 LAPACK。

当前 demo 使用固定随机种子的 synthetic input 和 synthetic weights，用来验证迁移、
性能、误差和依赖门禁。它还不是 BERT checkpoint/tokenizer/embedding/pooler/classifier
完整加载器；但加密算子路径是真实 no-SEAL GPU runtime，不是 mock。

## 当前机器配置

当前本机检测结果：

```text
2 x NVIDIA GeForce RTX 4080 SUPER
compute capability = 8.9
GPU memory = 32760 MiB each
driver = 595.71.05
```

所以本机应使用：

```bash
export HIPPO_CUDA_ARCHITECTURES=89
```

如果切回 H800/H100，使用：

```bash
export HIPPO_CUDA_ARCHITECTURES=90
```

## 依赖

必须有：

- NVIDIA driver 和 CUDA toolkit，默认假设 CUDA 在 `/usr/local/cuda`。
- `nvcc`、CUDA runtime、cuBLAS。
- GCC/G++ 11。
- CMake、Ninja 和基础构建工具。
- PhantomFHE 源码，默认路径 `/root/phantom-fhe-main`。

可选：

- EzPC/SCI：仅两方 `--2pc` 构建需要。

不需要：

- SEAL、HEXL。
- OpenBLAS、通用 BLAS、LAPACK。

安装基础包：

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential gcc-11 g++-11 cmake ninja-build git pkg-config \
  libssl-dev libgmp-dev libmpfr-dev \
  autoconf automake libtool texinfo yasm nasm
```

## 环境变量

当前机器推荐：

```bash
export HIPPO_ROOT=/root/Hippo-GPU-main
export PHANTOM_ROOT=/root/phantom-fhe-main
export CUDA_BIN=/usr/local/cuda/bin
export HIPPO_CUDA_ARCHITECTURES=89
export JOBS=32

export PATH="$CUDA_BIN:$PATH"
```

运行时默认线程建议：

```bash
export HIPPO_HE_THREADS=64
export HIPPO_MPC_THREADS=32
```

这些线程参数最终通过 demo 命令的 `--he-threads` 和 `--mpc-threads` 传入。

## 构建 CKKS-Matrix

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

运行 CKKS-Matrix 基础 demo：

```bash
export LD_LIBRARY_PATH="$HIPPO_ROOT/CKKS-Matrix/build-gpu-phantom-no-seal/phantom-fhe/lib:${LD_LIBRARY_PATH:-}"

./build-gpu-phantom-no-seal/demo_cuda_ppmm_correctness
./build-gpu-phantom-no-seal/demo_gpu_ckks_evaluator_no_seal_correctness
./build-gpu-phantom-no-seal/demo_phantom_ckks_runtime_no_seal
```

## 构建 Transformer-CKKS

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

运行前设置 PhantomFHE shared library 路径：

```bash
export LD_LIBRARY_PATH="$HIPPO_ROOT/Transformer-CKKS/build-gpu-no-seal/phantom-fhe/lib:${LD_LIBRARY_PATH:-}"
```

## 运行

一层 smoke test：

```bash
cd "$HIPPO_ROOT/Transformer-CKKS"

./build-gpu-no-seal/demo_encoder_24layer \
  --model=bert-base --seq=64 --layers=1 \
  --he-threads="$HIPPO_HE_THREADS" \
  --mpc-threads="$HIPPO_MPC_THREADS"
```

三个支持的完整配置：

```bash
./build-gpu-no-seal/demo_encoder_24layer \
  --model=bert-base --seq=64 --layers=12 \
  --he-threads="$HIPPO_HE_THREADS" \
  --mpc-threads="$HIPPO_MPC_THREADS"

./build-gpu-no-seal/demo_encoder_24layer \
  --model=bert-base --seq=128 --layers=12 \
  --he-threads="$HIPPO_HE_THREADS" \
  --mpc-threads="$HIPPO_MPC_THREADS"

./build-gpu-no-seal/demo_encoder_24layer \
  --model=bert-large --seq=128 --layers=24 \
  --he-threads="$HIPPO_HE_THREADS" \
  --mpc-threads="$HIPPO_MPC_THREADS"
```

如果需要输出每个算子内部步骤耗时，增加：

```bash
--profile-ops
```

`--profile-ops` 会输出更多细粒度日志，耗时会比普通运行更高，不建议用它作为最终吞吐数字。

## 依赖门禁

检查 no-SEAL/no-OpenBLAS 构建是否仍然干净：

```bash
cd "$HIPPO_ROOT"
HIPPO_CUDA_ARCHITECTURES="$HIPPO_CUDA_ARCHITECTURES" \
  scripts/verify_h800_transformer_no_seal_dependency_gate.sh
```

脚本名里仍保留 `h800`，但可以通过 `HIPPO_CUDA_ARCHITECTURES=89` 在当前 RTX 4080 SUPER
机器上运行。

完整 GPU gate：

```bash
HIPPO_CUDA_ARCHITECTURES="$HIPPO_CUDA_ARCHITECTURES" scripts/verify_h800_gpu.sh
```

## 当前记录结果

下面是仓库当前保留的本机 standalone GPU 日志结果。配置为：

```text
GPU: RTX 4080 SUPER, compute capability 8.9
build: no-SEAL/no-OpenBLAS, PhantomFHE + Hippo CUDA + cuBLAS
threads: he_threads=64, mpc_threads=32
input/weights: synthetic fixed-seed demo data
mode: single-process standalone, not two-machine network timing
```

一层结果：

| Model | Seq | Layers | Time | Comm | MSE | Max abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bert-base | 64 | 1 | 2.461 s | 217.352 MB | 1.272407e-04 | 5.054085e-02 |
| bert-base | 128 | 1 | 3.014 s | 408.464 MB | 4.954999e-06 | 9.366961e-03 |
| bert-large | 128 | 1 | 4.379 s | 522.240 MB | 8.246531e-06 | 1.336247e-02 |

完整支持层数结果：

| Model | Seq | Layers | Time | Comm | MSE | Max abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bert-base | 64 | 12 | 31.115 s | 2608.228 MB | 1.111779e-01 | 1.289494e+00 |
| bert-base | 128 | 12 | 36.400 s | 4901.573 MB | 1.068156e-02 | 4.855874e-01 |
| bert-large | 128 | 24 | 98.203 s | 12533.769 MB | 3.039091e-02 | 6.292715e-01 |

结果摘要也记录在 [`profiling/README.md`](profiling/README.md)。本机原始日志路径为：

```text
profiling/base64_l1_ua_grouped_off_seq.log
profiling/base128_l1_ua_grouped_off_seq.log
profiling/large128_l1_ua_grouped_off_seq.log
profiling/cpu_gpu_full_compare_20260629/gpu_base64.log
profiling/cpu_gpu_full_compare_20260629/gpu_base128.log
profiling/cpu_gpu_full_compare_20260629/gpu_large128.log
```

这些原始日志默认不提交到 git。如果换 GPU、换 CUDA、换 PhantomFHE 或继续改代码，应重新跑
上面的三组命令，并更新这个表和 `profiling/README.md`。

## 常用运行开关

默认 UA 是 exact FP32 digit-panel cuBLAS SGEMM，关闭 TF32。常用调试开关：

```bash
# 使用 FP64 DGEMM reference UA 路径。
HIPPO_CUDA_PPMM_UA_FLOAT32=0

# 使用实验 fused integer/RNS UA 路径。
HIPPO_CUDA_PPMM_UA_FUSED=1

# 使用实验 cross-tower batched SGEMM 路径，当前默认关闭。
HIPPO_CUDA_PPMM_UA_GROUPED_GEMM=1

# 强制 Hippo-native evaluator fallback 调试。
HIPPO_PHANTOM_EVALUATOR=0
```

当前默认路径是 FP32 digit-panel SGEMM，因为它在现有验证 workload 上比 FP64 DGEMM 和
fused integer/RNS UA 更快；`HIPPO_CUDA_PPMM_UA_GROUPED_GEMM=1` 目前也比默认路径慢，所以
保留为实验开关。
