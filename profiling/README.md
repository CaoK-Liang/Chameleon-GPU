# Hippo-GPU Profiling Snapshot

This directory is intentionally kept lightweight in git. Raw `*.log`, Nsight
Systems `*.sqlite`/`*.nsys-rep`, Nsight Compute stdout/stderr, and other large
profiling artifacts are ignored by the repository. Keep summary numbers here
and regenerate raw logs locally when needed.

Current standalone GPU snapshot:

```text
GPU: RTX 4080 SUPER, compute capability 8.9
build: no-SEAL/no-OpenBLAS, PhantomFHE + Hippo CUDA + cuBLAS
threads: he_threads=64, mpc_threads=32
input/weights: synthetic fixed-seed demo data
mode: single-process standalone
```

One-layer runs:

| Model | Seq | Layers | Time | Comm | MSE | Max abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bert-base | 64 | 1 | 2.461 s | 217.352 MB | 1.272407e-04 | 5.054085e-02 |
| bert-base | 128 | 1 | 3.014 s | 408.464 MB | 4.954999e-06 | 9.366961e-03 |
| bert-large | 128 | 1 | 4.379 s | 522.240 MB | 8.246531e-06 | 1.336247e-02 |

Full supported layer runs:

| Model | Seq | Layers | Time | Comm | MSE | Max abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bert-base | 64 | 12 | 31.115 s | 2608.228 MB | 1.111779e-01 | 1.289494e+00 |
| bert-base | 128 | 12 | 36.400 s | 4901.573 MB | 1.068156e-02 | 4.855874e-01 |
| bert-large | 128 | 24 | 98.203 s | 12533.769 MB | 3.039091e-02 | 6.292715e-01 |

Local raw logs used for this snapshot:

```text
profiling/base64_l1_ua_grouped_off_seq.log
profiling/base128_l1_ua_grouped_off_seq.log
profiling/large128_l1_ua_grouped_off_seq.log
profiling/cpu_gpu_full_compare_20260629/gpu_base64.log
profiling/cpu_gpu_full_compare_20260629/gpu_base128.log
profiling/cpu_gpu_full_compare_20260629/gpu_large128.log
```

Those raw files are not tracked by default.
