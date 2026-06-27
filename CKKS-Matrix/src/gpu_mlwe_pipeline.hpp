#pragma once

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

using HippoGpuModPackSwitchingKey = gpu::GpuRlweSwitchKey;

struct GpuMlweMatrixCiphertext {
    GpuBackendParmsId parms_id{};
    double scale = 1.0;
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<std::vector<std::uint64_t>> a_towers;
    std::vector<std::vector<std::uint64_t>> b_towers;
    std::shared_ptr<gpu::GpuDeviceMlweMatrixCiphertext> device_state;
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
    PtCtTimingStats* timings);

GpuPackedRlweCiphertexts pack_mlwe_to_gpu_rlwe_timed(
    const GpuCkksBackend& backend,
    const GpuMlweMatrixCiphertext& state,
    const std::vector<HippoGpuModPackSwitchingKey>& switching_keys,
    std::size_t rows_per_ciphertext,
    bool open_mp,
    PtCtTimingStats* timings);

}  // namespace ckks_matrix
