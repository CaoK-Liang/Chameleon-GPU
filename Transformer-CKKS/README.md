# Transformer CKKS Runtime

This directory contains the Transformer encoder runtime and the
`demo_encoder_24layer` entry point. The shared executable supports the
`gpt2`, `bert-base`, and `bert-large` configurations.

Configure and build this directory from the repository root so that the
project's GPU kernels and PhantomFHE dependency are resolved consistently:

```bash
cmake -S Transformer-CKKS -B Transformer-CKKS/build-final -G Ninja [options]
cmake --build Transformer-CKKS/build-final \
  --target demo_encoder_24layer \
  -j "$(nproc)"
```

Standard runtime output contains timing and communication accounting. The
optional SCI-enabled build uses a separate build directory and launches two
operating-system processes.

See the repository root [README.md](../README.md) for the required packages,
complete CMake options, and commands for all three model configurations.
