# Hippo GPU Migration Notes

This tree is the GPU migration copy of `/root/Hippo-main`.

## Current stage

The first migration stage keeps the existing SEAL/HEXL CPU backend intact and
adds CUDA paths for CKKS-Matrix plaintext-ciphertext modular panel matrix
multiplication, the explicit `seal_low_level` NTT transforms, and
`rescale_ntt_poly_to_next`.

Implemented CUDA entry points:

- `CKKS-Matrix/src/cuda_ppmm.hpp`
- `CKKS-Matrix/src/cuda_ppmm.cu`
- `CKKS-Matrix/src/gpu_ckks_context.hpp`
- `CKKS-Matrix/src/gpu_ckks_context.cpp`
- `CKKS-Matrix/src/gpu_ckks_core.hpp`
- `CKKS-Matrix/src/gpu_ckks_core.cu`

Current CUDA coverage:

- `compute_blas_ub_tower`
- `compute_blas_ua_tower`
- `compute_blas_ua_tower_parallel`
- `compute_blas_right_multiply_tower`
- SEAL-compatible Harvey NTT/iNTT for `transform_poly_to_ntt_inplace` and
  `transform_poly_from_ntt_inplace`
- NTT-form RNS rescale/drop-last-prime for `rescale_ntt_poly_to_next`
- Device-resident RNS polynomial buffers for chained GPU NTT/rescale/iNTT
- Device-resident RLWE ciphertext and MLWE matrix ciphertext layouts. RLWE uses
  `[component][tower][degree]`; MLWE uses `[tower][row][degree]` for `a` and
  `[tower][row][col]` for `b`, matching the existing host layout.
- CUDA modulus/root/inverse tables cached per coefficient modulus chain
- Algorithm2 strip/component packing can now gather from a device-resident MLWE
  layout into RNS polynomials on CUDA, then run NTT/rescale without building the
  temporary `coeffs[tower][degree]` vectors on CPU. This path is controlled by
  `HIPPO_CUDA_DEVICE_PACKING`.
- In the decomposed MLWE PP-MM path, UB and UA tower products can be written
  directly into `GpuDeviceMlweMatrixCiphertext`, so Algorithm2 packing/rescale
  consumes device MLWE products without uploading `a_tower_products` and
  `b_tower_products` from host vectors at each fused stage. This path is
  controlled by `HIPPO_CUDA_PPMM_DEVICE_OUTPUT`.
- Algorithm2 fused MLWE state now has an optional device backing. SEAL-input
  `decompose_rlwe_to_mlwe_timed` uploads ciphertext components into
  `GpuPackedRlweCiphertexts` and then uses the GPU RLWE-to-MLWE path by
  default. `decompose_gpu_rlwe_to_mlwe_timed` can also consume
  `GpuPackedRlweCiphertexts` directly, inverse-NTT the RLWE components on
  device, and scatter them into `GpuDeviceMlweMatrixCiphertext`. Later fused
  stages read PP-MM inputs from device MLWE state and write rescaled outputs
  back into device MLWE state. Disable this boundary with
  `HIPPO_CUDA_RLWE_TO_MLWE=0`.
- CKKS `switch_key_component_ntt_inplace` split into GPU stage 1
  key multiplication/accumulation and stage 2 special-prime mod-switch/
  accumulator add. This path is available behind `HIPPO_CUDA_KEYSWITCH=1`.
- Batched GPU key-switch staging for Algorithm2 ModPack. One strip's component
  NTTs and flattened switching keys are uploaded as a batch, the accumulator
  stays device-resident across components, and the flattened key batch is cached
  on the host. This path is available behind
  `HIPPO_CUDA_KEYSWITCH=1 HIPPO_CUDA_KEYSWITCH_BATCH=1`.
- GPU key-switch stage 1 now batches the switch-component dimension. It performs
  one repeated-table iNTT over a component chunk, fills all RNS decomposition
  operands with one kernel, and runs repeated-table forward NTTs across the
  chunk instead of launching those stages once per switch component.
- GPU key-switch stage 2 now batches the same switch-component chunk. The
  special-prime iNTT, correction NTT, mod-switch finish, and accumulator add are
  launched over the whole chunk instead of once per switch component.
- Final ModPack has a device-resident batched key-switch boundary. A-components
  are packed as a CUDA batch, NTTed on device, and accumulated into a device
  RLWE accumulator. ModPack can now return `GpuPackedRlweCiphertexts` through
  `pack_mlwe_to_gpu_rlwe_timed`; the legacy `pack_mlwe_to_rlwe_timed` wrapper
  materializes that GPU output into SEAL ciphertexts only at the compatibility
  boundary. This path is controlled by `HIPPO_CUDA_MODPACK_DEVICE_KEYSWITCH`
  and requires
  `HIPPO_CUDA_KEYSWITCH=1 HIPPO_CUDA_KEYSWITCH_BATCH=1`.
- Transformer linear projection outputs now carry GPU packed RLWE alongside the
  existing SEAL ciphertext vectors. `linear_QKV`, `linear_fc1`, `linear_fc2`,
  and `multi_head_attention` use `pack_mlwe_to_gpu_rlwe_timed` when the GPU
  ModPack key-switch path is enabled, then pass `GpuPackedRlweCiphertexts`
  directly into the CKKS-to-MPC bridge. When a GPU output pointer is supplied,
  `pack_mlwe_to_rlwe_prefer_gpu` no longer materializes the compatibility
  `std::vector<seal::Ciphertext>`.
- The CKKS-to-MPC bridge now has a GPU packed RLWE input path. P1 samples the
  coefficient mask on host, NTTs it, adds it into the device RLWE c0 component
  on CUDA, and sends a raw RNS RLWE payload instead of a serialized
  `seal::Ciphertext`. Alice uploads the raw masked components, decrypts on CUDA
  with `plain = c0 + c1 * sk`, runs CUDA iNTT, and reads the required
  coefficient shares. Local single-process validation uses the same raw masked
  GPU decrypt path instead of `seal::Decryptor`.
- GPU packed RLWE now has basic evaluator-style primitives for component-wise
  add, NTT size-2 ciphertext multiply producing a size-3 ciphertext, and
  batched `rescale_to_next` over all components. These are exposed through
  `add_gpu_rlwe_ciphertexts`, `multiply_gpu_rlwe_ciphertexts_ntt`, and
  `rescale_gpu_rlwe_ciphertexts_to_next`. The core-only no-SEAL evaluator demo
  now also exercises Hippo-owned relinearization and Galois key-switch wiring
  using the CUDA batched key-switch path.
- The demo-local no-SEAL relin/Galois key container has been promoted into the
  runtime GPU evaluator path as `gpu::GpuRlweSwitchKey` plus
  `GpuRlweEvaluationKeys`. Transformer nonlinear GPU call sites now route
  square/multiply/relinearize and rotation through the Hippo-owned runtime key
  bundle; SEAL key objects are only used at compatibility construction/fallback
  boundaries.
- `GpuPackedRlweCiphertexts`, `GpuRlweEvaluationKeys`, and the implemented
  no-SEAL `GpuCkksBackend` GPU RLWE helpers now live in
  `CKKS-Matrix/src/gpu_rlwe_pipeline.hpp`, which does not include or expose
  `seal::` types. `attention_head.hpp` and `linear_score.hpp` use this header
  plus small no-SEAL type headers instead of pulling in `algorithm2.hpp`,
  `seal_low_level.hpp`, or QKV's SEAL-heavy public API for shared structs.
- `Transformer-CKKS/src/linear/attention_head.hpp` no longer exposes
  `seal::SEALContext`, `seal::PublicKey`, `seal::SecretKey`,
  `seal::GaloisKeys`, `seal::RelinKeys`, or `seal::Ciphertext`. Its public
  runtime entry now takes a `GpuCkksBackend`-based
  `AttentionHeadRuntimeContext`, an `AttentionHeadKeyBundle`, and returns
  `GpuPackedRlweCiphertexts` for SinC columns. The old SEAL declarations are
  isolated in `attention_head_seal_compat.hpp` for compatibility builds. The
  no-SEAL runtime now uses the shared Hippo-owned SinC runtime helper for
  MPC-to-SinC encryption, encrypted right-pretransposed batch CCMM, and
  SinC-to-MPC; it feeds `GpuPackedRlweCiphertexts` through Hippo-owned
  relin/Galois key-switching instead of SEAL key objects.
- `Transformer-CKKS/src/linear/linear_QKV.hpp` no longer includes
  `algorithm2.hpp`, `seal_low_level.hpp`, or `<seal/seal.h>`. The shared
  `PtCtTimingStats` struct now lives in `CKKS-Matrix/src/ptct_timing.hpp`,
  QKV public results expose GPU packed RLWE outputs instead of SEAL ciphertext
  vectors, and the old SEAL context/public-key/secret-key/ModPack API is
  isolated in `linear_QKV_seal_compat.hpp`. The no-SEAL runtime entry takes a
  `GpuCkksBackend`-based `LinearQkvRuntimeContext` plus `LinearQkvKeyBundle`.
  It now runs MPC-to-GPU-RLWE, GPU RLWE-to-MLWE decomposition, stacked or
  per-projection PT-CT, Hippo-owned ModPack key-switch, and GPU-RLWE-to-MPC
  without SEAL objects.
- `Transformer-CKKS/src/linear/linear_fc1.hpp` has the same no-SEAL boundary
  shape as QKV: public results expose `GpuPackedRlweCiphertexts`, the old
  SEAL context/public-key/secret-key/ModPack API is isolated in
  `linear_fc1_seal_compat.hpp`, and the no-SEAL runtime entry takes
  `LinearFc1RuntimeContext` plus `LinearFc1KeyBundle`. The shared config,
  rows-per-ciphertext, open-share, and reference helpers now live in
  `linear_fc1_runtime.cpp`; the runtime execution path uses the shared
  no-SEAL GPU linear helper for MPC-to-GPU-RLWE, MLWE/PT-CT/ModPack, and
  GPU-RLWE-to-MPC.
- `Transformer-CKKS/src/linear/linear_fc2.hpp` now matches the same no-SEAL
  public boundary as FC1. It exposes `GpuPackedRlweCiphertexts`, uses
  `LinearFc2RuntimeContext` plus `LinearFc2KeyBundle`, and keeps the legacy
  SEAL context/public-key/secret-key/ModPack API in
  `linear_fc2_seal_compat.hpp`. Shared FC2 config, rows-per-ciphertext,
  open-share, and reference helpers live in `linear_fc2_runtime.cpp`; runtime
  execution uses the shared no-SEAL GPU linear helper.
- `Transformer-CKKS/src/linear/linear_score.hpp` no longer exposes
  `seal::SEALContext`, `seal::PublicKey`, `seal::SecretKey`,
  `seal::GaloisKeys`, `seal::RelinKeys`, or `seal::Ciphertext`. Its public
  result exposes `GpuPackedRlweCiphertexts` for score SinC columns, the runtime
  entry takes `LinearScoreRuntimeContext` plus `LinearScoreKeyBundle`, and the
  old SEAL context/key/run API is isolated in `linear_score_seal_compat.hpp`.
  Shared score config, Galois-element calculation, SinC packing, open-share,
  and reference helpers live in `linear_score_runtime.cpp`. The no-SEAL
  standalone runtime now uses the Hippo-owned `GpuCkksBackend` for SinC
  encryption, encrypted right-pretransposed batch CCMM, and SinC-to-MPC, then
  returns score `GpuPackedRlweCiphertexts`. The score batch CCMM path now
  performs RK-layout GPU matrix multiplication, two Galois key-switched CMTs,
  D3 relinearization, and rescale using `LinearScoreKeyBundle` Hippo-owned
  relin/Galois keys instead of the former development local-product fallback.
- `Transformer-CKKS/src/linear/no_seal_sinc_runtime.hpp` exposes the shared
  no-SEAL SinC encryption, SinC-to-MPC, and right-pretransposed RLWE batch CCMM
  helper API used by score and attention runtime code. The implementation is
  currently hosted by `linear_score_runtime.cpp` and exports only
  `GpuCkksBackend`, `GpuPackedRlweCiphertexts`, `GpuRlweEvaluationKeys`, and
  Hippo-owned profile/stat types.
- `Transformer-CKKS/src/linear/multi_head_attention.hpp` no longer includes
  `algorithm2.hpp`, `seal_low_level.hpp`, or `<seal/seal.h>`. Its public
  result exposes `GpuPackedRlweCiphertexts`, the runtime entry takes
  `MultiHeadAttentionRuntimeContext` plus `MultiHeadAttentionKeyBundle`, and
  the old SEAL context/public-key/secret-key/ModPack API is isolated in
  `multi_head_attention_seal_compat.hpp`. Shared config, rows-per-ciphertext,
  open-share, and reference helpers live in
  `multi_head_attention_runtime.cpp`; runtime execution uses the shared
  no-SEAL GPU linear helper.
- `Transformer-CKKS/demo/demo_encoder_layer.cpp` no longer pulls
  `seal_gpu_ckks_backend.hpp` or `<seal/seal.h>` into the
  `HIPPO_ENABLE_SEAL_COMPAT=OFF` build. The SEAL-to-native GPU backend helper
  and the demo's NativeGpuCkksBackend construction blocks are now guarded by
  `HIPPO_ENABLE_SEAL_COMPAT && CKKS_MATRIX_USE_CUDA_SEAL_NTT`.
- `Transformer-CKKS/demo/demo_encoder_layer.cpp` and
  `Transformer-CKKS/demo/demo_encoder_24layer.cpp` no longer require direct
  SEAL key/context setup in the `HIPPO_ENABLE_SEAL_COMPAT=OFF` build. The
  compat build keeps the legacy SEAL objects, while the no-SEAL build
  constructs real `NativeGpuCkksBackend` runtime contexts and module key
  bundles, then calls the no-SEAL `run_*` APIs. The no-SEAL executable now
  compiles with a poison `seal/seal.h` include path and links without SEAL,
  HEXL, OpenBLAS, BLAS, or LAPACK.
- `Transformer-CKKS/src/runtime/no_seal_ckks_runtime.hpp` builds deterministic
  no-SEAL native GPU CKKS runtime contexts from Hippo config structs. It
  creates the CUDA modulus chain, level ids, and native secret-key NTTs without
  SEAL. The primary runtime/key-management APIs now take explicit Hippo-owned
  secret values and build ModPack plus RLWE relin/Galois switching keys from
  that material; deterministic seed-based helpers remain only as local demo
  wrappers.
  `Transformer-CKKS/src/runtime/gpu_coefficient_bridge.hpp`
  provides the no-SEAL GPU MPC-to-coefficient-RLWE and coefficient-RLWE-to-MPC
  bridge helpers. `CKKS-Matrix/src/gpu_mlwe_pipeline.hpp/.cpp` provide
  no-SEAL GPU MLWE decomposition, PT-CT/rescale, and ModPack APIs using
  `GpuBackendParmsId`, `GpuCkksBackend`, and `gpu::GpuRlweSwitchKey`.
- `Transformer-CKKS/src/runtime/gpu_slot_bridge.hpp` provides the shared
  no-SEAL slot-RLWE bridge for nonlinear layers. Softmax, LayerNorm, and GELU
  now use the same raw-RLWE MPC-to-slot-RLWE and masked slot-RLWE-to-MPC
  protocol, with Alice receive-only and Bob GPU-evaluator branches.
- Flattened switching-key batches now have a CUDA device cache keyed by
  modulus level, key id, strip width, and component range. The final ModPack
  path also reuses per-worker CUDA scratch buffers for B-strip packing,
  A-component packing, the RLWE accumulator, and batched key-switch temporaries.

The coefficient-view streaming path,
`compute_blas_ua_tower_from_coeff_view`, intentionally remains CPU-only until
Hippo has a device-side ciphertext layout.

## Build

For standalone Transformer demos without SCI and with CPU OpenBLAS fallback:

```bash
cmake -S /root/Hippo-GPU/Transformer-CKKS \
      -B /root/Hippo-GPU/Transformer-CKKS/build-gpu \
      -GNinja \
      -DCMAKE_BUILD_TYPE=Release \
      -DHIPPO_ENABLE_CUDA=ON \
      -DHIPPO_CUDA_ARCHITECTURES="90" \
      -DTRANSFORMER_CKKS_USE_EZPC_SCI=OFF

cmake --build /root/Hippo-GPU/Transformer-CKKS/build-gpu --target demo_encoder_24layer
```

For the GPU migration build without CPU OpenBLAS:

```bash
cmake -S /root/Hippo-GPU/Transformer-CKKS \
      -B /root/Hippo-GPU/Transformer-CKKS/build-gpu-no-openblas \
      -GNinja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
      -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
      -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 \
      -DHIPPO_ENABLE_CUDA=ON \
      -DHIPPO_USE_OPENBLAS=OFF \
      -DHIPPO_CUDA_ARCHITECTURES="90" \
      -DTRANSFORMER_CKKS_USE_EZPC_SCI=OFF

cmake --build /root/Hippo-GPU/Transformer-CKKS/build-gpu-no-openblas --target demo_encoder_24layer
```

`90` is the CUDA architecture for the NVIDIA H800/H100 Hopper GPUs installed
on the current migration machine. Override `HIPPO_CUDA_ARCHITECTURES` on other
machines if `deviceQuery` reports a different compute capability.

For this H800 machine, use the consolidated verification script:

```bash
/root/Hippo-GPU-main/scripts/verify_h800_gpu.sh
```

The script builds and runs:

- `CKKS-Matrix/build-h800-core-only/demo_gpu_ckks_core_correctness`
- `CKKS-Matrix/build-h800-core-only/demo_gpu_ckks_evaluator_no_seal_correctness`
- `CKKS-Matrix/build-h800-no-openblas/demo_cuda_ppmm_correctness`
- `CKKS-Matrix/build-h800-no-openblas/demo_gpu_seal_ntt_compat`
- `CKKS-Matrix/build-h800-no-openblas/demo_gpu_rescale_ntt_compat`
- `CKKS-Matrix/build-h800-no-openblas/demo_gpu_rlwe_mlwe_decomp`
- `CKKS-Matrix/build-h800-no-openblas/demo_gpu_rlwe_evaluator_compat`
- `Transformer-CKKS/build-h800-no-openblas/demo_encoder_24layer`

It also checks that the core-only no-SEAL evaluator demo links no SEAL, HEXL,
OpenBLAS, BLAS, or LAPACK library, and that the Transformer no-OpenBLAS build
does not link a CPU BLAS/LAPACK library.

For the Transformer no-SEAL migration boundary, configure with
`HIPPO_ENABLE_SEAL_COMPAT=OFF`:

```bash
cmake -S /root/Hippo-GPU-main/Transformer-CKKS \
      -B /root/Hippo-GPU-main/Transformer-CKKS/build-h800-no-seal-boundary \
      -GNinja \
      -DHIPPO_ENABLE_CUDA=ON \
      -DHIPPO_USE_OPENBLAS=OFF \
      -DHIPPO_ENABLE_SEAL_COMPAT=OFF \
      -DHIPPO_CUDA_ARCHITECTURES=90 \
      -DTRANSFORMER_CKKS_USE_EZPC_SCI=OFF
```

In this mode CMake does not find or link SEAL/HEXL, only the
`demo_encoder_24layer` migration target is configured, and a poison
`seal/seal.h` include directory is placed first on the target include path.
The Transformer linear headers plus MOAI GELU, Euston LayerNorm, and Euston
Softmax have been split at the public boundary.  `nolinear/gelu_moai.hpp`,
`nolinear/layernorm_euston.hpp`, and `nolinear/softmax_euston.hpp` now expose
Hippo/Phantom runtime context and key-bundle types, while the legacy SEAL
context/key/ciphertext entry points live behind `*_seal_compat.hpp` headers.
`demo_encoder_layer.cpp` and `demo_encoder_24layer.cpp` now follow that split:
direct SEAL context/key setup and compatibility `run_*` calls are guarded by
`HIPPO_ENABLE_SEAL_COMPAT`; the no-SEAL path constructs native Hippo GPU CKKS
runtime context objects and module key bundles and calls the no-SEAL
signatures. QKV, MHA, FC1, and FC2 now use the no-SEAL GPU linear helper for
MPC-to-GPU-RLWE, MLWE decomposition, PT-CT/rescale, Hippo-owned ModPack, and
GPU-RLWE-to-MPC. `linear_score` and `attention_head` now run through no-SEAL
SinC encryption, encrypted right-pretransposed batch CCMM, and SinC-to-MPC
with Hippo GPU ciphertexts. The linear and SinC paths now have Bob-compute /
Alice-receive raw-RLWE orchestration for no-SEAL two-party execution; current
H800 boundary builds still compile with `TRANSFORMER_CKKS_USE_EZPC_SCI=OFF`,
so socket/SCI runtime validation requires a separate SCI-enabled build.
The no-SEAL `demo_encoder_24layer --model=bert-base --seq=64 --layers=1`
execution now runs through the full encoder layer: QKV, score, softmax,
attention head, MHA, residuals, LayerNorm1, FC1, GELU, FC2, and LayerNorm2.
`nolinear/softmax_euston_runtime.cpp` now evaluates softmax with the
Hippo-owned encrypted no-SEAL GPU evaluator: MPC-to-slot-RLWE, encrypted
`cipher_exp_5`, encrypted row rotation-sum, encrypted inverse, encrypted
normalization, and slot-RLWE-to-MPC all use `GpuCkksBackend`,
`GpuPackedRlweCiphertexts`, and Hippo-owned relin/Galois keys.
`nolinear/layernorm_euston_runtime.cpp` now evaluates LayerNorm with the same
encrypted no-SEAL evaluator path: encrypted mean/centering rotations,
square/sum, sqrt approximation, inverse, normalization, and slot-RLWE-to-MPC.
`nolinear/gelu_moai_runtime.cpp` now evaluates the MOAI GELU polynomial on
encrypted GPU RLWE ciphertexts with Hippo-owned relinearization/rescale keys
instead of opening to a standalone plaintext fallback. The shared
`runtime/gpu_slot_bridge.hpp` now handles Softmax/LayerNorm/GELU
MPC-to-slot-RLWE and slot-RLWE-to-MPC for both standalone validation and the
two-party Alice/Bob raw-RLWE flow. The no-SEAL linear
GPU-RLWE-to-MPC bridge now decodes ModPack outputs in the centered coefficient
domain for standalone validation and re-shares them with bounded real masks, so
the former local wrap-refresh guard before GELU is no longer needed.
The current no-SEAL nonlinear path is encrypted end to end in the standalone
runtime. Softmax now also reports an Euston plaintext-approximation reference:
the no-SEAL evaluator matches that approximation at about `5e-12` MSE on the
H800 1-layer regression, while the remaining `2e-5` Softmax-vs-exact drift is
the Euston approximation itself.
`runtime/two_party_runtime.hpp` is also split from its SEAL serialization
helpers: the core runtime and `runtime/sci_bridge.hpp` no longer include SEAL,
while `runtime/two_party_runtime_seal_compat.hpp` carries the legacy
`send/recv/sync_seal_*` helpers for compatibility builds.

Use the boundary script to verify that the no-SEAL target compiles and links
without forbidden compatibility libraries while the remaining Hippo/Phantom
runtime APIs are filled in:

```bash
/root/Hippo-GPU-main/scripts/verify_h800_transformer_no_seal_boundary.sh
```

Use the regression script to build the boundary target, verify forbidden links,
run `demo_encoder_24layer`, and enforce H800 correctness thresholds:

```bash
/root/Hippo-GPU-main/scripts/verify_h800_transformer_no_seal_regression.sh

# Optional longer run:
LAYERS=24 /root/Hippo-GPU-main/scripts/verify_h800_transformer_no_seal_regression.sh
```

For the SCI-enabled no-SEAL two-party loopback build, use:

```bash
/root/Hippo-GPU-main/scripts/verify_h800_transformer_no_seal_sci_loopback.sh
```

This script builds EzPC/SCI with `SCI_BUILD_LINEAR_HE=OFF`, so the SCI install
used by the Transformer target does not build or install SCI-HE/LinearHE and
does not need SEAL. It then configures
`Transformer-CKKS/build-h800-no-seal-sci` with:

- `HIPPO_ENABLE_SEAL_COMPAT=OFF`
- `HIPPO_USE_OPENBLAS=OFF`
- `TRANSFORMER_CKKS_USE_EZPC_SCI=ON`
- `HIPPO_CUDA_ARCHITECTURES=90`

The linked `demo_encoder_24layer` binary is checked with `ldd` for forbidden
legacy dependencies (`libseal`, `libhexl`, `libopenblas`, `libblas.so`, and
`liblapack`) before Alice/Bob loopback starts. The default H800 SCI regression
now uses the same full-amplitude demo distribution as the standalone
Transformer no-SEAL regression:

```bash
MODEL=bert-base SEQ=64 LAYERS=1 \
HE_THREADS=16 MPC_THREADS=16 \
HIDDEN_STD=1.0 WEIGHT_STD=0.02 SHARE_MASK_STD=1.0 \
/root/Hippo-GPU-main/scripts/verify_h800_transformer_no_seal_sci_loopback.sh
```

On this machine the default loopback completed with
`encoder_24layer_total_MSE_vs_plain_reference=1.271397e-04`,
`max_abs_error=5.035045e-02`, 24 main two-party rounds, and 4 SCI F2R calls
with script default `VERBOSE=0`. The critical F2R fix was raising the no-SEAL
GPU coefficient bridge decode domain from 8 to 20 share integer bits. With
CKKS scale `2^40`, the old 8-bit setting only left about a ±256 real decode
period and caused 512-level QKV wraps under the default amplitude. The new
default uses `HIPPO_GPU_COEFF_F2R_SHARE_INTEGER_BITS=20`, giving the full
60-bit input field-to-ring conversion for the current `{60,40,60}` /
post-rescale coefficient domain while still keeping local shares within int64
re-encoding range. Override this environment variable only for domain-size
experiments.

The former `demo_encoder_24layer` open-and-reshare wrap refreshes after MHA,
FC1, and FC2 have been replaced by
`runtime::refresh_matrix_shares_two_party`. Alice samples a fresh bounded
`p0` mask and sends only the correction `old_p0 - new_p0`; Bob combines that
correction with his local `p1` and centers it in the configured wrap period.
This keeps downstream local shares in the small real domain without exchanging
both original shares or opening the intermediate plaintext value. Set
`VERBOSE=1` only when debugging, because verbose mode still performs explicit
compatibility reconstructions for intermediate error reporting.

Multi-layer SCI loopback has also been pushed past the 1-layer default:

```bash
LAYERS=2 MSE_LIMIT=1e-3 MAX_ABS_LIMIT=0.12 \
/root/Hippo-GPU-main/scripts/verify_h800_transformer_no_seal_sci_loopback.sh

LAYERS=4 VERBOSE=0 MSE_LIMIT=5e-3 MAX_ABS_LIMIT=0.3 \
/root/Hippo-GPU-main/scripts/verify_h800_transformer_no_seal_sci_loopback.sh
```

On this machine, the 2-layer run completed with
`final_mse=5.326561e-04`, `final_max_abs=8.913813e-02`, 80 main runtime
rounds, and 8 SCI F2R calls. The 4-layer run completed with
`final_mse=3.969590e-03`, `final_max_abs=2.566780e-01`, 84 main runtime
rounds, and 16 SCI F2R calls. These longer runs are currently tracked with
explicit looser thresholds while the remaining no-SEAL approximation and
LayerNorm calibration drift is reduced.

The lower-amplitude smoke configuration remains useful when isolating SCI
transport issues:

```bash
HIDDEN_STD=0.01 WEIGHT_STD=0.001 SHARE_MASK_STD=0.01 \
MSE_LIMIT=1e-5 MAX_ABS_LIMIT=1e-2 \
/root/Hippo-GPU-main/scripts/verify_h800_transformer_no_seal_sci_loopback.sh
```

## No-OpenBLAS Status

`HIPPO_USE_OPENBLAS=OFF` now builds and runs `demo_encoder_24layer` without
linking `libopenblas`.

Current CUDA coverage in this mode:

- PT-CT modular PP-MM: UB, UA, and right-multiply paths.
- CCMM frequency-domain `RkMatrix` multiplication used by Score and
  AttentionHead.

Current limitations:

- CCMM CUDA is correctness-oriented. It packs each tower/frequency slice on the
  host and calls cuBLAS separately; performance still needs to be profiled and
  optimized on H800.
- Rotations, encryption, decryption, and nonlinear CKKS evaluator operations
  still use SEAL.
- Hippo's explicit `seal_low_level` NTT and NTT-rescale transforms now have a
  GPU path. SEAL may still run internal NTT/rescale work inside evaluator/RNS/
  key-switch routines until those routines are replaced.
- GPU rescale is now table-cached and can run NTT/rescale/iNTT as one
  device-resident sub-chain. Algorithm2 packing has a CUDA path backed by the
  MLWE device layout, and the decomposed MLWE PP-MM path can now write UB/UA
  products directly into that layout. Fused-stage MLWE state can now stay on
  device between stages. Final ModPack component NTTs and key-switch
  accumulator also have a device-resident path, with cached device switching
  keys, batched stage2 special-prime mod-switch, and reused CUDA scratch
  buffers. GPU packed RLWE outputs can now be decomposed back into device MLWE
  without materializing SEAL ciphertexts, and the legacy SEAL-input
  decomposition wrapper uses this GPU path by default after uploading the input
  ciphertexts. Existing SEAL-facing APIs still materialize GPU RLWE outputs
  into `seal::Ciphertext` for compatibility.
- Component key-switch has a GPU-owned CKKS stage implementation and matches
  SEAL output. The batched path removes per-component target/key uploads and
  accumulator downloads, and stage1/stage2 now batch switch components in
  chunks. It is still a correctness-first implementation; enable it with
  `HIPPO_CUDA_KEYSWITCH=1 HIPPO_CUDA_KEYSWITCH_BATCH=1` for correctness testing.
- The coefficient-view streaming Algorithm2 path still needs OpenBLAS; the
  encoder linear modules use the decomposed-MLWE path and work in no-OpenBLAS
  mode.

Quick verification:

```bash
/root/Hippo-GPU/CKKS-Matrix/build-gpu-no-openblas/demo_cuda_ppmm_correctness
/root/Hippo-GPU/CKKS-Matrix/build-gpu-no-openblas/demo_gpu_seal_ntt_compat
/root/Hippo-GPU/CKKS-Matrix/build-gpu-no-openblas/demo_gpu_rescale_ntt_compat
/root/Hippo-GPU/CKKS-Matrix/build-gpu-no-openblas/demo_gpu_rlwe_mlwe_decomp

ldd /root/Hippo-GPU/Transformer-CKKS/build-gpu-no-openblas/demo_encoder_24layer | grep openblas
# should print nothing
```

## SEAL Removal Plan

Removing SEAL is the next major migration phase. The current SEAL dependency is
not isolated to one file; it provides context metadata, ciphertext/plaintext
layout, NTT tables, rescale, rotations, Galois/relin key switching, encryption,
decryption, serialization, and patched SEAL-4.1 scale metadata behavior.

Recommended replacement order:

1. Add Hippo-owned metadata and layout types:
   `GpuCkksContext`, `GpuRnsPolynomial`, `GpuCiphertext`, `GpuPlaintext`,
   `GpuGaloisKey`, `GpuRelinKey`, and `GpuModPackKey`.
2. Port fixed-parameter RNS modular arithmetic and SEAL-compatible NTT/iNTT for
   `N=4096/8192/16384/32768`.
3. Replace `seal_low_level.cpp` calls with CUDA equivalents:
   NTT transforms, rescale-to-next, mod-switch, coefficient packing, and
   key-switch primitives. The explicit NTT transform pair and
   `rescale_ntt_poly_to_next` are now replaced in CUDA builds; CKKS component
   key-switch has an optional GPU implementation.
4. Make MLWE/RLWE products device-resident across
   `decompose -> multiply -> rescale -> ModPack`. The NTT/rescale/iNTT
   sub-chain and component NTT/rescale boundary are now device-resident.
5. Replace nonlinear evaluator operations used by Softmax, LayerNorm, and GELU.
   The no-SEAL Transformer runtime now uses encrypted Hippo-owned GPU
   evaluator operations for these stages in standalone validation; remaining
   work is production key management, two-party raw-RLWE exchange, and
   end-to-end scale/wrap calibration.
6. Replace SEAL serialization in the two-party runtime with explicit Hippo
   ciphertext buffer serialization.

PhantomFHE remains useful as a reference/prototype for CKKS evaluator behavior,
but the long-term backend should be Hippo-owned because the current system uses
fixed parameter sets and patched SEAL metadata behavior.

## GPU-Owned CKKS Core

The first GPU-owned CKKS core target is now available and does not link SEAL,
HEXL, or OpenBLAS.

Build:

```bash
cmake -S /root/Hippo-GPU/CKKS-Matrix \
      -B /root/Hippo-GPU/CKKS-Matrix/build-gpu-core-only \
      -GNinja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
      -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
      -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 \
      -DHIPPO_ENABLE_CUDA=ON \
      -DHIPPO_USE_OPENBLAS=OFF \
      -DHIPPO_ENABLE_SEAL_LEGACY=OFF \
      -DHIPPO_CUDA_ARCHITECTURES="90"

cmake --build /root/Hippo-GPU/CKKS-Matrix/build-gpu-core-only \
      --target demo_gpu_ckks_core_correctness \
               demo_gpu_ckks_evaluator_no_seal_correctness
```

Verify no legacy dependencies:

```bash
ldd /root/Hippo-GPU/CKKS-Matrix/build-gpu-core-only/demo_gpu_ckks_core_correctness \
  | egrep 'seal|hexl|openblas'
# should print nothing
```

Implemented GPU-owned pieces:

- `GpuCkksContext`
- `GpuRnsPolynomial`
- `GpuDeviceRnsPolynomial`
- `GpuCiphertext`
- 64-bit RNS prime generation with `q = 1 mod 2N`
- primitive `2N`-th root generation
- bit-reversal/root/twist tables
- SEAL-compatible Harvey root tables from explicit SEAL coeff moduli
- CUDA RNS add/sub/mul
- CUDA negacyclic NTT/iNTT
- CUDA SEAL-compatible Harvey NTT/iNTT
- CUDA SEAL-compatible `rescale_ntt_poly_to_next`
- CUDA table cache for modulus/root/inverse tables
- Device upload/download plus device-resident NTT/rescale APIs
- CUDA RLWE-to-MLWE decomposition from `GpuDeviceRlweCiphertext` batches into
  `GpuDeviceMlweMatrixCiphertext`, including device inverse SEAL NTT for
  NTT-form RLWE inputs.
- CUDA CKKS key-switch stage 1:
  target preparation, RNS conversion/NTT, key multiplication, and modular
  accumulation.
- CUDA CKKS key-switch stage 2:
  special-prime inverse NTT, rounding mod-switch back to current Q, and
  accumulator add.

Correctness target:

```bash
/root/Hippo-GPU/CKKS-Matrix/build-gpu-core-only/demo_gpu_ckks_core_correctness
/root/Hippo-GPU/CKKS-Matrix/build-gpu-core-only/demo_gpu_ckks_evaluator_no_seal_correctness
```

Legacy compatibility target, linked with SEAL only for comparison:

```bash
/root/Hippo-GPU/CKKS-Matrix/build-gpu-no-openblas/demo_gpu_seal_ntt_compat
/root/Hippo-GPU/CKKS-Matrix/build-gpu-no-openblas/demo_gpu_rescale_ntt_compat
/root/Hippo-GPU/CKKS-Matrix/build-gpu-no-openblas/demo_gpu_keyswitch_stage1_compat
```

Current checks:

- RNS add/sub/mul versus CPU reference.
- Forward negacyclic NTT versus naive CPU NTT for `N=16`.
- NTT/iNTT roundtrip for `N=8192, coeff_modulus_bits={60,40,60}`.
- SEAL-compatible forward/inverse NTT exact output match for data and key
  levels at `N=4096` and `N=8192`.
- SEAL-compatible NTT rescale exact output match across chain levels at
  `N=4096`, `N=8192`, and `N=16384`.
- CKKS key-switch stage 1 and stage 2 exact output match against CPU reference,
  and the combined stage output matches SEAL `switch_key_inplace` for
  `N=4096` and `N=8192`.
- GPU RLWE-to-MLWE decomposition exact output match against the CPU
  `mod_decomp_to_matrices` mapping for both coeff-form and NTT-form RLWE
  inputs.
- GPU RLWE add, size-2 NTT multiply, and batched RLWE rescale primitive checks
  in `demo_gpu_ckks_core_correctness`.
- No-SEAL evaluator checks in
  `demo_gpu_ckks_evaluator_no_seal_correctness`: deterministic no-noise
  encrypt/decrypt, ciphertext add/decrypt, NTT size-2 ciphertext multiply with
  size-3 decrypt, Hippo-owned no-SEAL relinearization, component-wise rescale,
  raw Galois NTT permutation, and Hippo-owned no-SEAL Galois key-switch for
  rotation. Relinearization and rotation checks use a centered error bound
  because CKKS key-switching introduces normal RNS rounding error.
- Transformer SEAL-compat/no-OpenBLAS
  `demo_encoder_24layer --model=bert-base --seq=64 --layers=1` runs through
  QKV, MHA, FC1, and FC2 with GPU packed RLWE outputs feeding the CKKS-to-MPC
  bridge directly. The no-SEAL build now runs through QKV, encrypted
  `linear_score`, encrypted Euston softmax, `attention_head`, MHA, encrypted
  LayerNorm1, FC1, encrypted MOAI GELU, FC2, and encrypted LayerNorm2. The
  1-layer no-SEAL run completes, and the H800 no-SEAL boundary/regression
  scripts verify
  that the target links without SEAL, HEXL, OpenBLAS, BLAS, or LAPACK. The run
  now keeps the linear output shares in the small real domain through the
  two-party share-refresh protocol instead of opening and resharing
  intermediate values. The 1-layer no-SEAL run currently reports about
  `1.3e-4` MSE versus the plain reference; the remaining drift is from
  approximation/runtime calibration rather than the old 524k-scale share
  cancellation failure.

Next replacement targets:

1. Tighten the multi-layer SCI-enabled no-SEAL accuracy envelope. The 2-layer
   and 4-layer Alice/Bob loopbacks now run, but use explicit looser thresholds
   while LayerNorm calibration and approximation drift are reduced.
2. Wire external/production Hippo or Phantom secret-key provisioning into the
   explicit-secret key-management API. The runtime API no longer requires the
   development seed generator, but demos still create deterministic local
   secrets for reproducible validation.
3. Calibrate the remaining no-SEAL approximation and scale-management paths so
   the encrypted standalone run closes the residual `1e-4`-level drift versus
   the plain reference.
4. Promote the default H800 regression from 1 layer to a scheduled 24-layer
   run once runtime is acceptable for routine validation.

## Runtime switches

The CUDA PP-MM path is enabled in auto mode when compiled with
`HIPPO_ENABLE_CUDA=ON` and a CUDA device is visible. Auto mode only uses CUDA
for large right-hand panel widths, currently `right_cols >= 8192`. Re-profile
this threshold on H800; it was originally chosen for smaller migration GPUs.

Disable it at runtime and fall back to the CPU OpenBLAS path:

```bash
HIPPO_CUDA_PPMM=0 ./demo_encoder_24layer ...
```

Force all supported PP-MM calls, including small UB products, onto CUDA:

```bash
HIPPO_CUDA_PPMM=1 ./demo_encoder_24layer ...
```

The SEAL-compatible GPU NTT path is enabled by default in CUDA builds for
Hippo's explicit `seal_low_level` transform calls. Disable it and use SEAL's CPU
NTT for comparison:

```bash
HIPPO_CUDA_SEAL_NTT=0 ./demo_encoder_24layer ...
```

The GPU NTT-rescale path is also enabled by default in CUDA builds. Disable it
independently and use SEAL's CPU RNSTool rescale for comparison:

```bash
HIPPO_CUDA_RESCALE_NTT=0 ./demo_encoder_24layer ...
```

Algorithm2 also uses a device-resident component generation boundary for
ModPack by default. Disable it and use the previous host-vector component path:

```bash
HIPPO_CUDA_DEVICE_COMPONENT=0 ./demo_encoder_24layer ...
```

Disable the fused device NTT/rescale/iNTT sub-chain while keeping the lower
level GPU NTT/rescale functions available:

```bash
HIPPO_CUDA_DEVICE_RESCALE=0 ./demo_encoder_24layer ...
```

Algorithm2 device packing is enabled by default in CUDA builds. It gathers from
`GpuDeviceMlweMatrixCiphertext` into CUDA RNS polynomials instead of building
temporary CPU coefficient vectors. Disable it for the previous host-packing
baseline:

```bash
HIPPO_CUDA_DEVICE_PACKING=0 ./demo_encoder_24layer ...
```

The decomposed MLWE PP-MM path writes UB/UA tower products directly into
`GpuDeviceMlweMatrixCiphertext` by default when device packing/rescale are
enabled. Disable only this direct-output boundary to compare against the
stage-level device upload path:

```bash
HIPPO_CUDA_PPMM_DEVICE_OUTPUT=0 ./demo_encoder_24layer ...
```

Fused MLWE state is kept device-resident between PP-MM stages by default. This
also makes final ModPack consume the existing device state instead of uploading
host towers again. Disable it to compare against the previous stage-level host
MLWE state path:

```bash
HIPPO_CUDA_MLWE_DEVICE_STATE=0 ./demo_encoder_24layer ...
```

RLWE-to-MLWE decomposition writes directly into `GpuDeviceMlweMatrixCiphertext`
by default when device MLWE state is enabled. This includes the legacy
SEAL-input wrapper, which uploads the input ciphertexts and then uses the GPU
decomposition kernels. Disable only this boundary to compare against the
previous CPU `mod_decomp_to_matrices` path:

```bash
HIPPO_CUDA_RLWE_TO_MLWE=0 ./demo_encoder_24layer ...
```

The GPU CKKS component key-switch path is implemented but disabled by default
until the H800 performance profile is finalized. Enable it for correctness
testing:

```bash
HIPPO_CUDA_KEYSWITCH=1 ./demo_encoder_24layer ...
```

Enable the batched GPU key-switch staging used by Algorithm2 ModPack:

```bash
HIPPO_CUDA_KEYSWITCH=1 HIPPO_CUDA_KEYSWITCH_BATCH=1 ./demo_encoder_24layer ...
```

With batched GPU key-switch enabled, final ModPack uses the device-resident
component NTT and accumulator path by default. Disable only this boundary to
compare against the previous host-vector component NTT wrapper:

```bash
HIPPO_CUDA_KEYSWITCH=1 HIPPO_CUDA_KEYSWITCH_BATCH=1 \
HIPPO_CUDA_MODPACK_DEVICE_KEYSWITCH=0 ./demo_encoder_24layer ...
```

Tune the stage1 switch-component chunk size. The default is `32` to keep
OpenMP strip concurrency from using too much temporary GPU memory on smaller
GPUs. On H800, use `0` to process all switch components in one stage1 batch
after checking memory pressure:

```bash
HIPPO_CUDA_KEYSWITCH=1 HIPPO_CUDA_KEYSWITCH_BATCH=1 \
HIPPO_CUDA_KEYSWITCH_STAGE1_BATCH=0 ./demo_encoder_24layer ...
```

## PhantomFHE

PhantomFHE is wired into CKKS-Matrix as an optional no-SEAL CKKS runtime
validation path. Its source tree is expected at `/root/phantom-fhe-main`.

Enable the integrated H800 no-SEAL runtime demo:

```bash
cmake -S /root/Hippo-GPU-main/CKKS-Matrix \
      -B /root/Hippo-GPU-main/CKKS-Matrix/build-h800-phantom-no-seal \
      -DHIPPO_ENABLE_CUDA=ON \
      -DHIPPO_ENABLE_SEAL_LEGACY=OFF \
      -DHIPPO_USE_OPENBLAS=OFF \
      -DHIPPO_USE_PHANTOM=ON \
      -DPHANTOM_ROOT=/root/phantom-fhe-main \
      -DHIPPO_CUDA_ARCHITECTURES=90
```

The corresponding verification script is:

```bash
scripts/verify_h800_phantom_no_seal_gpu.sh
```

`demo_phantom_ckks_runtime_no_seal` covers Phantom-owned CKKS
encode/decode/encrypt/decrypt/add/multiply/relinearize/rescale/rotate and a
Phantom ciphertext -> Hippo `GpuDeviceRlweCiphertext` -> Phantom round trip
through Hippo's GPU add evaluator. The script rejects accidental links to SEAL,
HEXL, OpenBLAS, BLAS, or LAPACK.

## Transformer no-SEAL Phantom Runtime Status

The default Transformer and CKKS-Matrix CMake configuration is now the GPU
delivery path:

- `HIPPO_ENABLE_CUDA=ON`
- `HIPPO_ENABLE_SEAL_COMPAT=OFF`
- `HIPPO_ENABLE_SEAL_LEGACY=OFF` in CKKS-Matrix
- `HIPPO_USE_OPENBLAS=OFF`
- `HIPPO_ENABLE_PHANTOM=ON` / `HIPPO_USE_PHANTOM=ON`
- `HIPPO_CUDA_ARCHITECTURES=90` for H800/H100

`demo_encoder_24layer` no longer gets its no-SEAL Transformer runtime key
material from deterministic Hippo-only seed expansion when Phantom is enabled.
The setup path builds a Phantom CKKS context and secret key, serializes the
Phantom secret key payload, and constructs the Hippo `NativeGpuCkksBackend`
from that Phantom-owned NTT secret key material. In two-party mode Alice sends
the serialized Phantom secret key payload through `TwoPartyRuntime`, and Bob
loads the same payload before constructing his local Hippo GPU backend and
Hippo-owned ModPack/relin/Galois key bundles. The Transformer evaluator still
uses the existing Hippo GPU evaluator kernels; this is the first production
step that makes Phantom the runtime context/key source without changing the
Transformer inference flow.

Phantom requires a special modulus for its key context. The Transformer data
levels remain unchanged by appending one Phantom-only special prime to the
Phantom key context and then exporting the first data level as the original
Hippo modulus chain, for example `{60,40,60}` remains `{60,40,60}` in the
Transformer operator runtime.

New verification entry points:

```bash
scripts/verify_h800_transformer_no_seal_dependency_gate.sh
scripts/verify_h800_transformer_no_seal_sci_loopback.sh
scripts/verify_h800_transformer_no_seal_regression.sh
scripts/verify_h800_transformer_no_seal_layer_sweep.sh
```

Validated on H800:

- CKKS-Matrix Phantom no-SEAL runtime demo passes and links no SEAL/HEXL/OpenBLAS.
- Transformer dependency gate passes with `libPhantom.so`, CUDA, and cuBLAS only
  for the FHE/BLAS backend dependencies.
- `demo_encoder_24layer --model=bert-base --seq=64 --layers=1` standalone:
  MSE around `1.27e-4`, max abs around `5.03e-2`.
- SCI Alice/Bob loopback for 1 layer passes with MSE around `1.27e-4`, max abs
  around `5.06e-2`.
- Standalone 2-layer sweep passes with MSE around `5.33e-4`, max abs around
  `9.0e-2`.

Remaining migration work:

- Replace the historical macro name `CKKS_MATRIX_USE_CUDA_SEAL_NTT` in the
  no-SEAL GPU NTT path with a neutral name while preserving compatibility for
  legacy targets.
- Move more evaluator operations from Hippo-native key-switch wrappers toward
  Phantom-owned evaluator/key-switch APIs where that does not change the
  Transformer operator flow.
- Run the layer sweep for `8 12 24` with relaxed thresholds, then tune error
  accumulation after the migration boundary is stable.
