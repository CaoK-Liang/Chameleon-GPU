# Hippo-GPU Acceleration Design

This document describes how Hippo-GPU accelerates the CPU Hippo Transformer
private-inference flow. The intent is to preserve the CPU inference algorithm
and operator order while moving CKKS/RLWE/MLWE arithmetic, matrix multiplication,
ModPack, evaluator operations, and data bridges onto GPU-oriented runtime
paths.

The CPU baseline is `/root/Hippo-main`. The GPU tree is `/root/Hippo-GPU-main`.
The default GPU build does not depend on SEAL or CPU OpenBLAS. PhantomFHE
provides CKKS context/key material and GPU evaluator APIs; Hippo-owned CUDA
kernels implement protocol-specific RNS layouts, ModPack, MLWE/RLWE packing,
SinC/CCMM layout transforms, and PP-MM matrix multiplication.

## What Is Accelerated

The encoder flow remains:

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

The GPU migration changes the backend implementation of each stage:

```text
CPU Hippo:
  SEAL/CPU CKKS objects + CPU NTT/RNS/key-switch + CPU OpenBLAS PP-MM

Hippo-GPU:
  Phantom/Hippo GPU CKKS objects + CUDA NTT/RNS/key-switch + cuBLAS/Hippo PP-MM
```

The current demos use deterministic synthetic weights and activations to make
profiling repeatable. The encrypted GPU operator implementations are real
runtime paths, not mock replacements. Plain CPU references are used only to
report MSE and max-absolute error.

## Dependency And Runtime Boundaries

Default allowed dependencies:

- CUDA runtime.
- cuBLAS for dense floating-point digit-panel matrix multiplication.
- PhantomFHE for CKKS context, secret-key ownership, encryption/decryption,
  encode/decode, and evaluator calls where the Phantom API is available.
- EzPC/SCI only for explicit two-party builds.

Default forbidden dependencies:

- SEAL and HEXL.
- CPU OpenBLAS, generic BLAS, and LAPACK.

The no-SEAL dependency gate checks `ldd`, CMake build files, Ninja files,
compile commands, and operator targets.

## Data Representations

### CPU Baseline

The CPU version generally uses SEAL ciphertext/plaintext objects and CPU-side
RNS vectors. Matrix multiplication uses CPU BLAS-style digit-panel
decomposition for protocol-specific PP-MM.

### GPU Version

Hippo-GPU uses:

- `GpuPackedRlweCiphertexts` for layer-to-layer GPU coefficient-RLWE data.
- `GpuDeviceRlweCiphertext` and `GpuDeviceMlweMatrixCiphertext` for resident
  device ciphertext buffers.
- Hippo-owned RNS tower buffers for ModPack, CMT, and RK matrix layouts.
- Phantom-owned ciphertexts when the operation is naturally expressed through
  Phantom evaluator APIs.

The design tries to keep data resident on GPU. Export/import between Phantom
and Hippo is still present at some boundaries, but the main migration direction
is to reduce those crossings and keep ciphertexts in GPU-native layouts across
batched evaluator calls.

## Linear Layers: QKV, FC1, FC2, MHA Projection

Affected stages:

```text
QKV
Multi-head attention output projection
FC1
FC2
```

CPU flow:

```text
MPC shares
  -> coefficient-RLWE
  -> RLWE-to-MLWE
  -> U * B and U * A with CPU digit-panel PP-MM / OpenBLAS
  -> ModPack
  -> coefficient-RLWE-to-MPC
```

GPU flow:

```text
MPC shares
  -> GPU coefficient-RLWE
  -> GPU RLWE-to-MLWE decomposition
  -> CUDA/cuBLAS U * B and U * A
  -> GPU MLWE rescale
  -> Hippo GPU ModPack
  -> GPU coefficient-RLWE-to-MPC share refresh
```

### UA/UB Matrix Multiplication

The heavy part of QKV/FC1/FC2 is usually `UA = U * A`. In CPU Hippo, this is a
digit-panel matrix multiplication over RNS data accelerated by CPU OpenBLAS.

Hippo-GPU keeps the same mathematical decomposition but moves the heavy work to
GPU:

1. Encode the plaintext weight matrix `U` into signed integers at the current
   CKKS scale.
2. Split `U` and each RNS tower of `A`/`B` into small digit panels.
3. Multiply digit panels with cuBLAS.
4. Round the exact digit-panel products back into modular residues.
5. Accumulate residues into the target RNS tower with modular weights.

The default UA path is:

```text
digit-panel cuBLAS SGEMM FP32, pedantic mode, TF32 disabled
```

The digit base is chosen so FP32 accumulation is exact for the shape:

```text
6, 7, or 8 digit bits depending on shared_dim/K
```

This improves parallelism because smaller digits create more independent digit
GEMMs, and SGEMM is much faster than DGEMM on gaming/server GPUs. Correctness is
preserved by requiring:

```text
2 * digit_bits + ceil(log2(shared_dim)) <= 24
```

so each FP32 accumulator exactly represents the integer digit dot product.

Runtime switches:

```bash
# Default: exact FP32 SGEMM, TF32 disabled.
HIPPO_CUDA_PPMM_UA_FLOAT32=1

# Reference path: FP64 DGEMM digit panels.
HIPPO_CUDA_PPMM_UA_FLOAT32=0

# Experimental integer/RNS fused kernel.
HIPPO_CUDA_PPMM_UA_FUSED=1

# Experimental cross-tower batched SGEMM path.
# It is default-off because current profiles are slower.
HIPPO_CUDA_PPMM_UA_GROUPED_GEMM=1
```

### GPU Parallelism Used

The linear path gets GPU parallelism from several levels:

- RNS towers are processed in independent CUDA streams.
- Each digit-panel GEMM runs on cuBLAS, exploiting SIMT parallelism and GPU
  memory bandwidth.
- Left digit panels are cached and batched in chunks to reuse device buffers.
- UB and UA share encoded-U device upload state to avoid repeated Host-to-Device
  copies within the same projection.
- ModPack key material is uploaded once and cached on device.
- MLWE rescale and ModPack operate over strips/towers with batched CUDA kernels.

### Current Performance Meaning

For one encoder layer, QKV/FC1/FC2 are still among the largest costs because
they contain the largest dense matrix products. The default FP32 SGEMM path is
currently faster than FP64 DGEMM and the fused integer/RNS UA kernel on the
validation workloads. Cross-tower batched SGEMM was implemented as an
experimental switch but measured slower, so it remains default-off.

## ModPack

CPU flow:

```text
MLWE components -> CPU RNS/key-switch/packing -> RLWE ciphertexts
```

GPU flow:

```text
GpuDeviceMlweMatrixCiphertext
  -> batched MLWE strip rescale
  -> device-resident Hippo ModPack switching keys
  -> GPU key-switch accumulation
  -> GpuPackedRlweCiphertexts
```

ModPack is a Hippo protocol primitive rather than a generic Phantom operation.
It stays in Hippo-owned CUDA kernels because it needs a specific MLWE/RLWE
layout and strip packing pattern. The optimization focus is:

- Keep switching keys resident on GPU.
- Batch strip rescale and key-switch operations.
- Fuse strip packing/scatter where possible.
- Avoid bouncing through host vectors or SEAL compatibility objects.

## Attention Score

Stage:

```text
Attention score = K * Q^T
```

CPU flow:

```text
MPC Q/K shares
  -> SinC encryption
  -> encrypted CCMM
  -> CMT/key-switch/rotate/relinearize
  -> SinC-to-MPC
```

GPU flow:

```text
MPC Q/K shares
  -> GPU SinC packing/encryption
  -> batch CCMM in no-SEAL GPU runtime
  -> RK-matrix-aware CMT/tweak/scatter
  -> Phantom/Hippo batched Galois/key-switch helpers
  -> SinC-to-MPC share refresh
```

GPU acceleration work already done:

- SinC packing and encryption are batched across columns where possible.
- CCMM uses GPU RLWE/RK matrix layouts instead of SEAL ciphertexts.
- CMT direct RK path avoids full `GpuPackedRlweCiphertexts <-> RK matrix`
  round trips.
- CMT tweak is iterative/in-place on GPU rather than recursive clone/select
  operations.
- Middle key-switch columns are extracted/scattered in batches to reduce
  single-column temporary objects and NTT round trips.

Remaining optimization opportunities:

- True hoisted multi-Galois key-switch for groups of rotations.
- Better batching of SinC MPC-to-RLWE and RLWE-to-MPC communication.
- More RK-layout-native CCMM kernels to remove remaining packed bridges.

## Softmax

Stage:

```text
softmax_euston
```

CPU flow:

```text
MPC score shares
  -> slot-RLWE
  -> encrypted polynomial exp approximation
  -> rotate-add reductions
  -> inverse approximation
  -> multiply exp by inverse sum
  -> MPC shares
```

GPU flow:

```text
MPC score shares
  -> Phantom/Hippo slot bridge
  -> GPU encrypted polynomial/evaluator path
  -> batched rotate-add-sum
  -> GPU inverse approximation
  -> slot-RLWE-to-MPC
```

GPU parallelism used:

- Multiple score/head chunks are represented as packed RLWE batches.
- Polynomial powers and term products are batched through the no-SEAL evaluator
  helpers.
- Rotation/add reductions use GPU key-switch and rotate kernels.
- Slot bridge encode/decode maps are cached to reduce repeated setup.

The operator still uses the same Euston approximation family as the CPU private
inference flow. Approximation error is expected and is tracked separately from
dependency migration.

## Attention Head

Stage:

```text
Attention head = softmax(score) * V
```

CPU flow mirrors attention score with SinC encryption and CCMM. The GPU path
uses the same no-SEAL SinC runtime as score:

```text
MPC softmax/V shares
  -> GPU SinC encryption
  -> batch CCMM
  -> RK-aware CMT/key-switch
  -> SinC-to-MPC
```

The key acceleration direction is the same as score: avoid per-column
ciphertext object churn, batch Galois/key-switch work, and keep CMT data in RK
matrix layout.

## LayerNorm

Stages:

```text
LayerNorm 1
LayerNorm 2
```

CPU flow:

```text
MPC shares
  -> slot-RLWE
  -> mean reduction
  -> variance/square reduction
  -> sqrt approximation
  -> inverse approximation
  -> normalize
  -> MPC shares
```

GPU flow:

```text
MPC shares
  -> GPU slot-RLWE
  -> batched rotate-add mean/variance reductions
  -> Phantom/Hippo encrypted square/rescale/rotate operations
  -> GPU sqrt/inverse approximation
  -> GPU normalize
  -> slot-RLWE-to-MPC
```

GPU acceleration points:

- Slot packing/decode map caching.
- Batched RLWE ciphertext operations through the evaluator bridge.
- Rotation reductions on GPU instead of CPU ciphertext loops.
- Device-resident temporary buffers for repeated nonlinear operations.

LayerNorm uses calibration metadata in the demo to keep the approximation range
stable over synthetic multi-layer runs. That affects error behavior but does
not replace the encrypted operator.

## GELU

Stage:

```text
gelu_moai
```

CPU flow:

```text
MPC shares
  -> slot-RLWE
  -> encrypted polynomial powers
  -> polynomial term multiply/rescale/add
  -> MPC shares
```

GPU flow:

```text
MPC shares
  -> GPU slot-RLWE
  -> batched square/multiply/relinearize/rescale
  -> scalar-constant fast path for constant multiplications
  -> batched term add
  -> slot-RLWE-to-MPC
```

GPU acceleration points:

- Batch/fusion of polynomial term products.
- Scalar constant multiply fast path avoids constructing full plaintext slot
  vectors when a scalar constant is sufficient.
- Batched rescale and evaluator calls reduce per-ciphertext launch overhead.
- Slot bridge batching reduces repeated encode/decode work.

GELU remains one of the heavier nonlinear stages because high-degree polynomial
evaluation creates many encrypted multiplications and rescale/key-switch steps.

## Slot And Coefficient Bridges

Hippo-GPU uses two main bridges:

```text
MPC <-> coefficient-RLWE
MPC <-> slot-RLWE
```

Coefficient-RLWE bridge is used by linear layers. Slot-RLWE bridge is used by
softmax, LayerNorm, and GELU.

Acceleration work:

- Batch encode/decode where the Phantom runtime API supports it.
- Cache slot maps and encode/decode metadata.
- Keep raw RLWE payloads in GPU-owned buffers as long as possible.
- Batch raw-RLWE share-refresh messages in two-party mode.

Standalone mode exercises the same masking/decrypt/share-refresh logic locally.
Two-party mode sends explicit raw-RLWE and SCI messages over sockets.

## PhantomFHE Usage

PhantomFHE is used where it maps naturally to CKKS runtime operations:

- Context and key ownership.
- Encode/decode and encrypt/decrypt.
- Evaluator operations: add, multiply, relinearize, rescale, mod-switch,
  rotate/Galois, and batch variants where available.

Hippo-owned CUDA kernels remain in use where the protocol requires custom
layouts not directly exposed by Phantom:

- UA/UB digit-panel PP-MM.
- MLWE decomposition and ModPack.
- RK matrix CMT/tweak/scatter.
- Some RNS/NTT buffer transforms and bridge layouts.

This split is intentional. The migration target is no-SEAL/no-OpenBLAS, not
"all operations must be inside Phantom." Phantom is the CKKS runtime/key/evaluator
source; Hippo kernels implement Hippo-specific protocol plumbing.

## Current Validation Snapshot

Recent standalone one-layer profile, synthetic weights, default no-SEAL GPU
paths:

```text
bert-base seq=64:
  total ~= 2.46 s, MSE ~= 1.27e-4

bert-base seq=128:
  total ~= 3.01 s, MSE ~= 4.95e-6

bert-large seq=128:
  total ~= 4.38 s, MSE ~= 8.25e-6
```

A two-layer `bert-base seq=64` standalone run confirms weight encode cache reuse
on the second layer:

```text
total ~= 4.50 s, MSE ~= 5.33e-4
plaintext U encode cache_hit=1 for four linear projections in layer 2
```

These timings are for a local validation GPU build. H800/H100 timings should be
collected with `HIPPO_CUDA_ARCHITECTURES=90` and the same profiling command set.

## Profiling Workflow

Build the no-SEAL Transformer target and run:

```bash
./build-gpu-no-seal/demo_encoder_24layer \
  --model=bert-base --seq=64 --layers=1 \
  --he-threads=64 --mpc-threads=32 \
  --profile-ops
```

For script-driven profiling:

```bash
scripts/profile_h800_modpack.sh
```

Use Nsight Systems to align stage logs with GPU kernels. NVTX ranges are enabled
when the build finds NVTX headers/libraries:

```bash
nsys profile -t cuda,nvtx,osrt \
  ./build-gpu-no-seal/demo_encoder_24layer \
  --model=bert-base --seq=64 --layers=1 \
  --he-threads=64 --mpc-threads=32 \
  --profile-ops
```

Use Nsight Compute on targeted kernels only; full encoder NCU runs are slow:

```bash
ncu --kernel-name regex:keyswitch_stage1 \
  ./build-gpu-no-seal/demo_encoder_24layer \
  --model=bert-base --seq=64 --layers=1 \
  --he-threads=64 --mpc-threads=32
```

## Optimization Priorities

The remaining work is performance and numerical calibration rather than
dependency removal.

Near-term performance priorities:

1. Attention score/head: true hoisted multi-Galois key-switch and more native
   RK-layout CCMM.
2. Linear layers: cuBLASLt shape tuning or custom digit-panel kernels only if
   they beat the current pedantic FP32 SGEMM path under the full encoder gate.
3. Nonlinear stages: further GELU/softmax/LayerNorm batch fusion and slot bridge
   batching.
4. Memory: persistent runtime buffer pools for ciphertexts, RNS scratch, and
   packed bridge buffers.
5. Two-party mode: production-grade batched share-refresh over real network
   runs, not only loopback validation.

Numerical priorities:

1. Tighten scale metadata and ModPack decode-domain tracking.
2. Tune approximation ranges for softmax, LayerNorm, and GELU.
3. Compare against the CPU Hippo approximation flow stage by stage before
   comparing against a full non-private BERT reference.
