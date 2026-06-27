#pragma once

#include "matrix.hpp"
#include "ptct_timing.hpp"
#include "seal_low_level.hpp"

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
#include "gpu_rlwe_pipeline.hpp"
#endif

#include <seal/seal.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace ckks_matrix::gpu {
class GpuDeviceMlweMatrixCiphertext;
class GpuDeviceRlweCiphertext;
}

namespace ckks_matrix {

struct MlweMatrixCiphertext {
    seal::parms_id_type parms_id;
    double scale = 1.0;
    size_t rows = 0;
    size_t cols = 0;
    std::vector<std::vector<uint64_t>> a_towers;
    std::vector<std::vector<uint64_t>> b_towers;
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    std::shared_ptr<gpu::GpuDeviceMlweMatrixCiphertext> device_state;
#endif
};

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
GpuRlweEvaluationKeys make_gpu_rlwe_evaluation_keys(
    const seal::SEALContext& context,
    const seal::RelinKeys* relin_keys,
    const seal::GaloisKeys* galois_keys,
    const std::vector<std::uint32_t>& galois_elts);

GpuRlweEvaluationKeys make_gpu_rlwe_evaluation_keys(
    const seal::SEALContext& context,
    const seal::RelinKeys& relin_keys);

GpuRlweEvaluationKeys make_gpu_rlwe_evaluation_keys(
    const seal::SEALContext& context,
    const seal::RelinKeys& relin_keys,
    const seal::GaloisKeys& galois_keys,
    const std::vector<std::uint32_t>& galois_elts);
#endif

std::vector<seal::Ciphertext> multiply_plain_matrix_cipher_matrix(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts,
    const HostMatrix& plain_matrix,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    long double plain_scale);

std::vector<seal::Ciphertext> multiply_plain_matrix_cipher_matrix_parallel(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts,
    const HostMatrix& plain_matrix,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    long double plain_scale);

std::vector<seal::Ciphertext> multiply_plain_matrix_cipher_matrix_chain_fused(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& initial_ciphertexts,
    const std::vector<HostMatrix>& plain_matrices,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    const std::vector<MatmulShape>& shapes,
    size_t rows_per_ciphertext,
    bool open_mp);

MlweMatrixCiphertext decompose_rlwe_to_mlwe_timed(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts,
    const MatmulShape& first_shape,
    size_t rows_per_ciphertext,
    PtCtTimingStats* timings);

MlweMatrixCiphertext multiply_plain_mlwe_matrix_timed(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const HostMatrix& plain_matrix,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    bool open_mp,
    PtCtTimingStats* timings);

MlweMatrixCiphertext multiply_encoded_plain_mlwe_matrix_timed(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const std::vector<int64_t>& encoded_plain_matrix,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    bool open_mp,
    PtCtTimingStats* timings);

std::vector<seal::Ciphertext> pack_mlwe_to_rlwe_timed(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    size_t rows_per_ciphertext,
    bool open_mp,
    PtCtTimingStats* timings);

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
GpuPackedRlweCiphertexts pack_mlwe_to_gpu_rlwe_timed(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    size_t rows_per_ciphertext,
    bool open_mp,
    PtCtTimingStats* timings);

GpuPackedRlweCiphertexts upload_seal_ciphertexts_to_gpu_rlwe(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts);

MlweMatrixCiphertext decompose_gpu_rlwe_to_mlwe_timed(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts,
    const MatmulShape& first_shape,
    size_t rows_per_ciphertext,
    PtCtTimingStats* timings);

std::vector<seal::Ciphertext> materialize_gpu_rlwe_ciphertexts(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& packed);

seal::Ciphertext materialize_gpu_rlwe_ciphertext_with_c0_ntt_mask(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& packed,
    std::size_t index,
    const std::vector<std::uint64_t>& c0_ntt_mask);

std::vector<std::vector<std::uint64_t>> download_gpu_rlwe_ciphertext_with_c0_ntt_mask(
    const GpuCkksBackend& backend,
    GpuBackendParmsId parms_id,
    const GpuPackedRlweCiphertexts& packed,
    std::size_t index,
    const std::vector<std::uint64_t>& c0_ntt_mask);

std::vector<std::vector<std::uint64_t>> download_gpu_rlwe_ciphertext_with_c0_ntt_mask(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& packed,
    std::size_t index,
    const std::vector<std::uint64_t>& c0_ntt_mask);

std::vector<std::uint64_t> decrypt_rlwe_ciphertext_to_coeffs_gpu(
    const GpuCkksBackend& backend,
    GpuBackendParmsId parms_id,
    const std::vector<std::vector<std::uint64_t>>& components_ntt,
    double scale);

std::vector<std::uint64_t> decrypt_rlwe_ciphertext_to_coeffs_gpu(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<std::uint64_t>>& components_ntt,
    double scale);

std::vector<std::uint64_t> decrypt_rlwe_ciphertext_to_ntt_poly_gpu(
    const GpuCkksBackend& backend,
    GpuBackendParmsId parms_id,
    const std::vector<std::vector<std::uint64_t>>& components_ntt,
    double scale);

std::vector<std::uint64_t> decrypt_rlwe_ciphertext_to_ntt_poly_gpu(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<std::uint64_t>>& components_ntt,
    double scale);

std::vector<std::uint64_t> decrypt_gpu_rlwe_ciphertext_to_ntt_poly(
    const GpuCkksBackend& backend,
    GpuBackendParmsId parms_id,
    const gpu::GpuDeviceRlweCiphertext& ciphertext_ntt);

std::vector<std::uint64_t> decrypt_gpu_rlwe_ciphertext_to_ntt_poly(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const GpuPackedRlweCiphertexts& packed,
    std::size_t index);

std::uint64_t gpu_rlwe_ciphertext_uncompressed_bytes(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& packed,
    std::size_t index);

std::uint64_t gpu_rlwe_ciphertext_uncompressed_bytes(
    const GpuPackedRlweCiphertexts& packed,
    std::size_t index);

GpuPackedRlweCiphertexts add_gpu_rlwe_ciphertexts(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs);

GpuPackedRlweCiphertexts add_gpu_rlwe_ciphertexts(
    const GpuCkksBackend& backend,
    const GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs);

GpuPackedRlweCiphertexts clone_gpu_rlwe_ciphertexts(
    const GpuPackedRlweCiphertexts& ciphertexts);

GpuPackedRlweCiphertexts select_gpu_rlwe_ciphertext(
    const GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t index);

void set_gpu_rlwe_ciphertexts_scale(
    GpuPackedRlweCiphertexts& ciphertexts,
    double scale);

void negate_gpu_rlwe_ciphertexts_inplace(
    const seal::SEALContext& context,
    GpuPackedRlweCiphertexts& ciphertexts);

void multiply_by_x_power_gpu_rlwe_ciphertexts_inplace(
    const seal::SEALContext& context,
    GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t shift);

void multiply_by_x_power_gpu_rlwe_ciphertexts_inplace(
    const GpuCkksBackend& backend,
    GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t shift);

void add_plain_to_gpu_rlwe_ciphertexts_inplace(
    const seal::SEALContext& context,
    GpuPackedRlweCiphertexts& ciphertexts,
    const seal::Plaintext& plain);

void add_plain_to_gpu_rlwe_ciphertexts_inplace(
    const GpuCkksBackend& backend,
    GpuPackedRlweCiphertexts& ciphertexts,
    const GpuCkksPlaintext& plain);

void sub_plain_from_gpu_rlwe_ciphertexts_inplace(
    const seal::SEALContext& context,
    GpuPackedRlweCiphertexts& ciphertexts,
    const seal::Plaintext& plain);

void sub_plain_from_gpu_rlwe_ciphertexts_inplace(
    const GpuCkksBackend& backend,
    GpuPackedRlweCiphertexts& ciphertexts,
    const GpuCkksPlaintext& plain);

GpuPackedRlweCiphertexts mod_switch_gpu_rlwe_ciphertexts_to(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts,
    seal::parms_id_type target_parms_id);

GpuPackedRlweCiphertexts multiply_plain_gpu_rlwe_ciphertexts_ntt(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts,
    const seal::Plaintext& plain);

GpuPackedRlweCiphertexts multiply_gpu_rlwe_ciphertexts_ntt(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs);

GpuPackedRlweCiphertexts relinearize_gpu_rlwe_ciphertexts(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts,
    const seal::RelinKeys& relin_keys);

GpuPackedRlweCiphertexts relinearize_gpu_rlwe_ciphertexts(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts,
    const GpuRlweEvaluationKeys& evaluation_keys);

GpuPackedRlweCiphertexts multiply_and_relinearize_gpu_rlwe_ciphertexts_ntt(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs,
    const seal::RelinKeys& relin_keys);

GpuPackedRlweCiphertexts multiply_and_relinearize_gpu_rlwe_ciphertexts_ntt(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs,
    const GpuRlweEvaluationKeys& evaluation_keys);

GpuPackedRlweCiphertexts apply_galois_gpu_rlwe_ciphertexts(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts,
    std::uint32_t galois_elt,
    const seal::GaloisKeys& galois_keys);

GpuPackedRlweCiphertexts apply_galois_gpu_rlwe_ciphertexts(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts,
    std::uint32_t galois_elt,
    const GpuRlweEvaluationKeys& evaluation_keys);

GpuPackedRlweCiphertexts rotate_gpu_rlwe_ciphertexts(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts,
    int steps,
    const seal::GaloisKeys& galois_keys);

GpuPackedRlweCiphertexts rotate_gpu_rlwe_ciphertexts(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts,
    int steps,
    const GpuRlweEvaluationKeys& evaluation_keys);

GpuPackedRlweCiphertexts rescale_gpu_rlwe_ciphertexts_to_next(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts);
#endif

MlweMatrixCiphertext encrypt_matrix_mlwe(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const HostMatrix& matrix,
    size_t rows_per_ciphertext,
    long double scale,
    bool open_mp);

MlweMatrixCiphertext multiply_plain_matrix_mlwe_chain(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& initial_state,
    const std::vector<HostMatrix>& plain_matrices,
    const std::vector<MatmulShape>& shapes,
    size_t rows_per_ciphertext,
    bool open_mp);

HostMatrix decrypt_matrix_mlwe(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const MlweMatrixCiphertext& state,
    size_t rows_per_ciphertext);

MlweMatrixCiphertext add_plain_matrix_to_mlwe(
    const seal::SEALContext& context,
    const HostMatrix& plain_matrix,
    const MlweMatrixCiphertext& ciphertext);

MlweMatrixCiphertext add_mlwe_to_plain_matrix(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& ciphertext,
    const HostMatrix& plain_matrix);

MlweMatrixCiphertext add_mlwe_ciphertexts(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& lhs,
    const MlweMatrixCiphertext& rhs);

}  // namespace ckks_matrix
