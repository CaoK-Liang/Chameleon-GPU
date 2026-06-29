# CKKS-Matrix Benchmarks

This directory contains benchmark helpers for Hippo-GPU CKKS-Matrix operator
experiments. Full encoder profiling is driven from the repository-level GPU
profiling scripts.

For the full CPU-to-GPU acceleration design, see
[`../../README_GPU_ACCELERATION.md`](../../README_GPU_ACCELERATION.md).

## Recommended Profiling

```bash
cd /root/Hippo-GPU-main
scripts/profile_h800_modpack.sh
```

The script configures a no-SEAL/no-OpenBLAS Transformer build, builds
`demo_no_seal_linear_modpack_correctness` and `demo_encoder_24layer`, runs the
ModPack correctness demo, and records one-layer encoder timing.

## CKKS-Matrix Demos

```bash
cd /root/Hippo-GPU-main/CKKS-Matrix
cmake --build build-gpu-phantom-no-seal \
  --target demo_cuda_ppmm_correctness \
           demo_gpu_ckks_evaluator_no_seal_correctness \
           demo_phantom_ckks_runtime_no_seal \
  --parallel "${JOBS:-32}"
```

Run:

```bash
./build-gpu-phantom-no-seal/demo_cuda_ppmm_correctness
./build-gpu-phantom-no-seal/demo_gpu_ckks_evaluator_no_seal_correctness
./build-gpu-phantom-no-seal/demo_phantom_ckks_runtime_no_seal
```

## Output Layout

Profiling scripts write under the selected build directory, for example:

```text
Transformer-CKKS/build-gpu-modpack-profile/profile/
```

Typical files:

```text
demo_encoder_24layer.log
demo_no_seal_linear_modpack_correctness.log
profile_summary.txt
```

Use `--he-threads` and `--mpc-threads` for encoder runs. The GPU delivery path
does not use `OPENBLAS_NUM_THREADS`.

The default UA benchmark path is exact pedantic FP32 cuBLAS SGEMM. Use
`HIPPO_CUDA_PPMM_UA_FLOAT32=0` for the FP64 DGEMM reference path,
`HIPPO_CUDA_PPMM_UA_FUSED=1` for the experimental fused integer/RNS path, and
`HIPPO_CUDA_PPMM_UA_GROUPED_GEMM=1` for the experimental cross-tower batched
SGEMM path.
