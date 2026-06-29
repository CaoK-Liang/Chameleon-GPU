#pragma once

#include "modular_arith.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ckks_matrix::cuda_ppmm {

bool is_enabled();
bool force_all();
const char* backend_name();
bool last_ua_used_fused();
bool last_ua_used_float32();
bool last_ua_used_grouped_gemm();
uint32_t last_ua_digit_bits();
const char* last_ua_path_label();

struct SignedMatrixDeviceCache {
    std::shared_ptr<void> impl;
    const std::vector<int64_t>* source = nullptr;
    uint64_t source_version = 0;
    size_t left_size = 0;
    size_t left_digits = 0;
};

void compute_ub_tower(
    const std::vector<uint64_t>& b_tower_matrix,
    const std::vector<int64_t>& encoded_u,
    const MontgomeryReducer& reducer,
    std::vector<uint64_t>& result,
    size_t plaintext_rows,
    size_t shared_dim,
    size_t ciphertext_cols);

void compute_ub_tower_to_device(
    const std::vector<uint64_t>& b_tower_matrix,
    const std::vector<int64_t>& encoded_u,
    const MontgomeryReducer& reducer,
    uint64_t* device_result,
    size_t plaintext_rows,
    size_t shared_dim,
    size_t ciphertext_cols);

void compute_ub_tower_device_to_device(
    const uint64_t* device_b_tower_matrix,
    const std::vector<int64_t>& encoded_u,
    const MontgomeryReducer& reducer,
    uint64_t* device_result,
    size_t plaintext_rows,
    size_t shared_dim,
    size_t ciphertext_cols);

void compute_ub_all_towers_device_to_device(
    const uint64_t* device_b_tower_matrices,
    const std::vector<int64_t>& encoded_u,
    const std::vector<MontgomeryReducer>& reducers,
    uint64_t* device_result_towers,
    size_t tower_count,
    size_t plaintext_rows,
    size_t shared_dim,
    size_t ciphertext_cols,
    SignedMatrixDeviceCache* left_cache = nullptr,
    uint64_t left_cache_version = 0);

void compute_ua_tower(
    const std::vector<uint64_t>& a_tower_matrix,
    const std::vector<int64_t>& encoded_u,
    const MontgomeryReducer& reducer,
    std::vector<uint64_t>& result,
    size_t plaintext_rows,
    size_t shared_dim,
    size_t poly_modulus_degree);

void compute_ua_tower_to_device(
    const std::vector<uint64_t>& a_tower_matrix,
    const std::vector<int64_t>& encoded_u,
    const MontgomeryReducer& reducer,
    uint64_t* device_result,
    size_t plaintext_rows,
    size_t shared_dim,
    size_t poly_modulus_degree);

void compute_ua_tower_device_to_device(
    const uint64_t* device_a_tower_matrix,
    const std::vector<int64_t>& encoded_u,
    const MontgomeryReducer& reducer,
    uint64_t* device_result,
    size_t plaintext_rows,
    size_t shared_dim,
    size_t poly_modulus_degree);

void compute_ua_all_towers_device_to_device(
    const uint64_t* device_a_tower_matrices,
    const std::vector<int64_t>& encoded_u,
    const std::vector<MontgomeryReducer>& reducers,
    uint64_t* device_result_towers,
    size_t tower_count,
    size_t plaintext_rows,
    size_t shared_dim,
    size_t poly_modulus_degree,
    SignedMatrixDeviceCache* left_cache = nullptr,
    uint64_t left_cache_version = 0,
    size_t active_poly_cols = 0);

void compute_right_multiply_tower(
    const std::vector<uint64_t>& left_tower_matrix,
    const std::vector<int64_t>& encoded_right,
    const MontgomeryReducer& reducer,
    std::vector<uint64_t>& result,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols);

void compute_unsigned_matrix_product(
    const std::vector<uint64_t>& left_matrix,
    const std::vector<uint64_t>& right_matrix,
    const MontgomeryReducer& reducer,
    std::vector<uint64_t>& result,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols);

}  // namespace ckks_matrix::cuda_ppmm
