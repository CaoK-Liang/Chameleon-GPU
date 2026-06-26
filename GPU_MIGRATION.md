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
  `rescale_gpu_rlwe_ciphertexts_to_next`. Full evaluator multiply still needs
  GPU relinearization wiring before it can replace the SEAL path end to end.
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
      -DHIPPO_CUDA_ARCHITECTURES="86;89" \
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
      -DHIPPO_CUDA_ARCHITECTURES="86;89" \
      -DTRANSFORMER_CKKS_USE_EZPC_SCI=OFF

cmake --build /root/Hippo-GPU/Transformer-CKKS/build-gpu-no-openblas --target demo_encoder_24layer
```

`86` is the CUDA architecture for the NVIDIA A10 currently installed on this
machine. `89` covers Ada-generation test GPUs such as L20/L40. Override
`HIPPO_CUDA_ARCHITECTURES` on the target machine if `deviceQuery` reports a
different compute capability.

## No-OpenBLAS Status

`HIPPO_USE_OPENBLAS=OFF` now builds and runs `demo_encoder_24layer` without
linking `libopenblas`.

Current CUDA coverage in this mode:

- PT-CT modular PP-MM: UB, UA, and right-multiply paths.
- CCMM frequency-domain `RkMatrix` multiplication used by Score and
  AttentionHead.

Current limitations:

- CCMM CUDA is correctness-oriented. It packs each tower/frequency slice on the
  host and calls cuBLAS separately, so Score and AttentionHead are slower than
  the CPU/OpenBLAS path on A10.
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
  chunks. It is still a correctness-first implementation on A10; enable it with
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
      -DHIPPO_CUDA_ARCHITECTURES="86;89"

cmake --build /root/Hippo-GPU/CKKS-Matrix/build-gpu-core-only \
      --target demo_gpu_ckks_core_correctness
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
- Transformer `demo_encoder_24layer --model=bert-base --seq=64 --layers=1`
  runs through QKV, MHA, FC1, and FC2 with GPU packed RLWE outputs feeding the
  CKKS-to-MPC bridge directly.

Next replacement targets:

1. Add GPU-aware consumer paths after the CKKS-to-MPC boundary where nonlinear
   and residual stages still expect host MPC/SEAL objects.
2. Move CKKS-to-MPC mask sampling/NTT and coefficient extraction fully onto
   CUDA, then add a device-side secret-key cache so Alice does not re-upload
   the key polynomial for each strip.
3. Wire the GPU add/rescale primitives into the remaining evaluator call sites,
   then add GPU relinearization for multiply and GPU Galois automorphism plus
   key-switch for rotations.
4. Audit remaining legacy host-only callers and route them through the device
   layout or remove them from the no-SEAL build.

## Runtime switches

The CUDA PP-MM path is enabled in auto mode when compiled with
`HIPPO_ENABLE_CUDA=ON` and a CUDA device is visible. Auto mode only uses CUDA
for large right-hand panel widths, currently `right_cols >= 8192`. This keeps
small UB products on CPU because A10 FP64/cuBLAS launch overhead is higher than
OpenBLAS for those shapes.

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
while it is still slower than SEAL on A10. Enable it for correctness testing:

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

Tune the stage1 switch-component chunk size. The default is `32` to keep A10
OpenMP strip concurrency from using too much temporary GPU memory. Use `0` to
process all switch components in one stage1 batch, which may be useful on L20
after checking memory pressure:

```bash
HIPPO_CUDA_KEYSWITCH=1 HIPPO_CUDA_KEYSWITCH_BATCH=1 \
HIPPO_CUDA_KEYSWITCH_STAGE1_BATCH=0 ./demo_encoder_24layer ...
```

## PhantomFHE

PhantomFHE is configured as an optional future dependency for the CKKS evaluator
prototype. Its source tree is expected at `/root/phantom-fhe-main`.

Enable dependency discovery after PhantomFHE has been built:

```bash
cmake -S /root/Hippo-GPU/Transformer-CKKS \
      -B /root/Hippo-GPU/Transformer-CKKS/build-gpu \
      -DHIPPO_ENABLE_CUDA=ON \
      -DHIPPO_ENABLE_PHANTOM=ON \
      -DHIPPO_PHANTOM_FHE_ROOT=/root/phantom-fhe-main
```

PhantomFHE is not linked into the first PP-MM stage. It should be used later for
NTT/Evaluator experiments, or replaced by a Hippo-owned CUDA CKKS backend once
the fixed Hippo parameter sets are stabilized.
