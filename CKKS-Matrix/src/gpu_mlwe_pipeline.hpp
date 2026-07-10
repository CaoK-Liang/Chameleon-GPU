#pragma once

#include "cuda_ppmm.hpp"
#include "gpu_rlwe_pipeline.hpp"
#include "matrix.hpp"
#include "ptct_timing.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ckks_matrix::gpu {
class GpuDeviceMlweMatrixCiphertext;
}

namespace ckks_matrix {

using ChameleonGpuModPackSwitchingKey = gpu::GpuRlweSwitchKey;

struct GpuMlweMatrixCiphertext {
    GpuBackendParmsId parms_id{};
    double scale = 1.0;
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<std::vector<std::uint64_t>> a_towers;
    std::vector<std::vector<std::uint64_t>> b_towers;
    std::shared_ptr<gpu::GpuDeviceMlweMatrixCiphertext> device_state;
};

struct GpuPlainMatrixEncodingCache {
    const HostMatrix* source = nullptr;
    long double plain_scale = 0.0L;
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::uint64_t version = 0;
    std::vector<std::int64_t> encoded;
    cuda_ppmm::SignedMatrixDeviceCache device_digit_cache;
};

GpuMlweMatrixCiphertext decompose_gpu_rlwe_to_mlwe_timed(
    const GpuCkksBackend& backend,
    const GpuPackedRlweCiphertexts& ciphertexts,
    const MatmulShape& first_shape,
    std::size_t rows_per_ciphertext,
    PtCtTimingStats* timings);

GpuMlweMatrixCiphertext multiply_plain_mlwe_matrix_timed(
    const GpuCkksBackend& backend,
    const GpuMlweMatrixCiphertext& state,
    const HostMatrix& plain_matrix,
    const MatmulShape& shape,
    std::size_t rows_per_ciphertext,
    bool open_mp,
    GpuPlainMatrixEncodingCache* plain_cache,
    PtCtTimingStats* timings);

GpuPackedRlweCiphertexts pack_mlwe_to_gpu_rlwe_timed(
    const GpuCkksBackend& backend,
    const GpuMlweMatrixCiphertext& state,
    const std::vector<ChameleonGpuModPackSwitchingKey>& switching_keys,
    std::size_t rows_per_ciphertext,
    bool open_mp,
    PtCtTimingStats* timings);

bool gpu_modpack_device_key_cache_enabled();

bool gpu_modpack_device_key_preupload_enabled();

bool preload_gpu_modpack_switching_keys(
    const std::vector<ChameleonGpuModPackSwitchingKey>& switching_keys,
    std::size_t rows_per_ciphertext);

}  // namespace ckks_matrix
