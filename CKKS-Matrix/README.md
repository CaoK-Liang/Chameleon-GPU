# CKKS-Matrix GPU Runtime

`CKKS-Matrix` contains the low-level Chameleon-GPU CKKS/RLWE/MLWE runtime used by
the final Transformer encoder build.

The final project build is driven from the repository root and primarily builds
`Transformer-CKKS/build-final/demo_encoder_24layer`. This directory is kept as
the implementation library for:

- Phantom-backed CKKS runtime adapters.
- GPU coefficient-RLWE and slot-RLWE containers.
- Chameleon CUDA PP-MM, ModPack, raw-RLWE, SinC, and share bridge kernels.
- CUDA/cuBLAS/cuBLASLt matrix paths.

The final default path does not require SEAL, HEXL, OpenBLAS, generic BLAS, or
LAPACK.

For dependencies, build commands, final model commands, and measured
time/communication numbers, use the repository root [README.md](../README.md).
