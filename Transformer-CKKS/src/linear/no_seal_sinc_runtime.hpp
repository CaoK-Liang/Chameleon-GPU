#pragma once

#include "gpu_rlwe_pipeline.hpp"
#include "linear/conversion_profile.hpp"
#include "rlwe_batch_ccmm_types.hpp"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace transformer_ckks::linear {

using NoSealComplexMatrix =
    std::vector<std::vector<std::complex<double>>>;

struct NoSealComplexSincEncryption {
    ckks_matrix::GpuPackedRlweCiphertexts columns;
    ConversionProfile profile;
};

struct NoSealComplexSincShares {
    std::vector<NoSealComplexMatrix> p0;
    std::vector<NoSealComplexMatrix> p1;
    ConversionProfile profile;
};

std::size_t no_seal_sinc_slot_capacity(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    std::size_t matrix_dim);

NoSealComplexSincEncryption
no_seal_encrypt_complex_sinc_matrix_columns_from_mpc_shares_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const std::vector<NoSealComplexMatrix>& p0_blocks,
    const std::vector<NoSealComplexMatrix>& p1_blocks,
    std::size_t matrix_dim,
    long double scale,
    int column_threads);

NoSealComplexSincShares
no_seal_secure_complex_sinc_columns_to_mpc_shares_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuPackedRlweCiphertexts& columns,
    std::size_t matrix_dim,
    std::size_t batch_count,
    std::uint64_t seed);

void append_no_seal_gpu_sinc_columns(
    ckks_matrix::GpuPackedRlweCiphertexts& dst,
    ckks_matrix::GpuPackedRlweCiphertexts&& src);

ckks_matrix::GpuPackedRlweCiphertexts
no_seal_rlwe_batch_ccmm_right_transposed_gpu(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const ckks_matrix::GpuPackedRlweCiphertexts& left_columns,
    const ckks_matrix::GpuPackedRlweCiphertexts& right_transposed_columns,
    std::size_t matrix_dim,
    ckks_matrix::RlweBatchCcmmStats* stats);

}  // namespace transformer_ckks::linear
