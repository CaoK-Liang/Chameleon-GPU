# GPU CKKS Matrix Runtime

This directory provides the low-level CKKS/RLWE/MLWE implementation used by
the Transformer runtime. It includes PhantomFHE adapters, GPU
coefficient/slot-RLWE containers, CUDA protocol-conversion kernels, and CUDA
matrix paths.

The supported build uses CUDA, cuBLAS, cuBLASLt, and PhantomFHE. The final
executable is built from `Transformer-CKKS`; this directory is compiled as one
of its implementation components.

See the repository root [README.md](../README.md) for environment setup,
complete build options, and model run commands.
