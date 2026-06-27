#pragma once

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
#include "gpu_rlwe_pipeline.hpp"
#endif
#include "matrix.hpp"
#include "rlwe_batch_ccmm_types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

#include <seal/seal.h>

namespace ckks_matrix {

std::vector<std::uint32_t> rlwe_batch_cmt_galois_elts(
    std::size_t ring_degree, std::size_t matrix_dim);

std::vector<seal::Ciphertext> rlwe_encrypt_rk_constant_matrix_columns(
    const seal::SEALContext &context,
    const seal::PublicKey &public_key,
    const std::vector<std::vector<double>> &matrix,
    std::size_t matrix_dim,
    long double scale);

std::vector<seal::Ciphertext> rlwe_encrypt_sinc_matrix_columns(
    const seal::SEALContext &context,
    const seal::PublicKey &public_key,
    const std::vector<HostMatrix> &batch_matrices,
    std::size_t matrix_dim,
    long double scale);

std::vector<seal::Ciphertext> rlwe_batch_ccmm(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const seal::RelinKeys &relin_keys,
    const std::vector<seal::Ciphertext> &left_columns,
    const std::vector<seal::Ciphertext> &right_columns,
    std::size_t matrix_dim,
    RlweBatchCcmmStats *stats = nullptr);

std::vector<seal::Ciphertext> rlwe_batch_ccmm_right_transposed(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const seal::RelinKeys &relin_keys,
    const std::vector<seal::Ciphertext> &left_columns,
    const std::vector<seal::Ciphertext> &right_transposed_columns,
    std::size_t matrix_dim,
    RlweBatchCcmmStats *stats = nullptr);

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
GpuPackedRlweCiphertexts rlwe_batch_ccmm_gpu(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const seal::RelinKeys &relin_keys,
    const std::vector<seal::Ciphertext> &left_columns,
    const std::vector<seal::Ciphertext> &right_columns,
    std::size_t matrix_dim,
    RlweBatchCcmmStats *stats = nullptr);

GpuPackedRlweCiphertexts rlwe_batch_ccmm_right_transposed_gpu(
    const seal::SEALContext &context,
    const seal::GaloisKeys &galois_keys,
    const seal::RelinKeys &relin_keys,
    const std::vector<seal::Ciphertext> &left_columns,
    const std::vector<seal::Ciphertext> &right_transposed_columns,
    std::size_t matrix_dim,
    RlweBatchCcmmStats *stats = nullptr);
#endif

std::vector<std::vector<std::vector<double>>> rlwe_decrypt_rk_matrix_columns(
    const seal::SEALContext &context,
    const seal::SecretKey &secret_key,
    const std::vector<seal::Ciphertext> &columns,
    std::size_t matrix_dim);

std::vector<HostMatrix> rlwe_decrypt_sinc_matrix_columns(
    const seal::SEALContext &context,
    const seal::SecretKey &secret_key,
    const std::vector<seal::Ciphertext> &columns,
    std::size_t matrix_dim,
    std::size_t batch_count);

RlweBatchCcmmProbeReport rlwe_batch_ccmm_precision_probe(
    const seal::SEALContext &context,
    const seal::SecretKey &secret_key,
    const seal::GaloisKeys &galois_keys,
    const seal::RelinKeys &relin_keys,
    const std::vector<seal::Ciphertext> &left_columns,
    const std::vector<seal::Ciphertext> &right_columns,
    const std::vector<HostMatrix> &left_batch,
    const std::vector<HostMatrix> &right_batch,
    std::size_t matrix_dim);

}  // namespace ckks_matrix
