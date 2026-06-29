#pragma once

#include "gpu_ckks_context.hpp"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace ckks_matrix::gpu {

struct GpuRlweSwitchKey {
    GpuCkksContext key_context;
    GpuCkksContext switch_context;
    std::size_t switch_component_count = 1;
    std::size_t key_component_count = 2;
    std::vector<std::uint64_t> flattened_key_ntt;
    mutable std::shared_ptr<GpuDeviceUint64Buffer> device_flattened_key_ntt;
    mutable std::shared_ptr<GpuDeviceUint64Buffer> device_batched_modpack_key_ntt;
    mutable std::size_t device_batched_modpack_rows_per_ciphertext = 0;
};

void gpu_rns_add_inplace(
    const GpuCkksContext& context,
    std::vector<std::uint64_t>& lhs,
    const std::vector<std::uint64_t>& rhs);

void gpu_rns_sub_inplace(
    const GpuCkksContext& context,
    std::vector<std::uint64_t>& lhs,
    const std::vector<std::uint64_t>& rhs);

void gpu_rns_multiply_inplace(
    const GpuCkksContext& context,
    std::vector<std::uint64_t>& lhs,
    const std::vector<std::uint64_t>& rhs);

void gpu_forward_negacyclic_ntt_inplace(
    const GpuCkksContext& context,
    std::vector<std::uint64_t>& poly);

void gpu_inverse_negacyclic_ntt_inplace(
    const GpuCkksContext& context,
    std::vector<std::uint64_t>& poly);

void gpu_forward_seal_ntt_inplace(
    const GpuCkksContext& context,
    std::uint64_t* poly,
    std::size_t word_count);

void gpu_inverse_seal_ntt_inplace(
    const GpuCkksContext& context,
    std::uint64_t* poly,
    std::size_t word_count);

void gpu_forward_seal_ntt_inplace(
    const GpuCkksContext& context,
    std::vector<std::uint64_t>& poly);

void gpu_forward_seal_ntt_batched_inplace(
    const GpuCkksContext& context,
    std::vector<std::uint64_t>& polys,
    std::size_t batch_count);

void gpu_inverse_seal_ntt_inplace(
    const GpuCkksContext& context,
    std::vector<std::uint64_t>& poly);

std::vector<std::uint64_t> gpu_rescale_ntt_poly_to_next(
    const GpuCkksContext& context,
    const std::vector<std::uint64_t>& poly);

GpuDeviceRnsPolynomial gpu_upload_rns_poly(
    const GpuCkksContext& context,
    const std::vector<std::uint64_t>& poly);

std::vector<std::uint64_t> gpu_download_rns_poly(
    const GpuDeviceRnsPolynomial& poly);

GpuDeviceUint64Buffer gpu_upload_u64_buffer(
    const std::vector<std::uint64_t>& data);

std::vector<std::uint64_t> gpu_download_u64_buffer(
    const GpuDeviceUint64Buffer& buffer);

GpuDeviceUint64Buffer gpu_clone_u64_buffer(
    const GpuDeviceUint64Buffer& buffer);

GpuDeviceUint64Buffer gpu_add_u64_buffers_mod(
    const GpuDeviceUint64Buffer& lhs,
    const GpuDeviceUint64Buffer& rhs,
    std::uint64_t modulus);

void gpu_seal_ntt_u64_buffer_inplace(
    const GpuCkksContext& context,
    GpuDeviceUint64Buffer& buffer,
    bool inverse);

GpuDeviceUint64Buffer gpu_transpose_rk_matrix_tower(
    const GpuDeviceUint64Buffer& input,
    std::size_t dim,
    std::size_t subring_degree);

GpuDeviceUint64Buffer gpu_multiply_rk_matrix_tower_ntt(
    const GpuDeviceUint64Buffer& lhs_ntt,
    const GpuDeviceUint64Buffer& rhs_ntt,
    std::size_t dim,
    std::size_t subring_degree,
    std::uint64_t modulus);

GpuDeviceUint64Buffer gpu_rk_matrix_cmt_prepare_tower(
    const GpuDeviceUint64Buffer& input,
    std::size_t dim,
    std::size_t subring_degree,
    std::uint64_t modulus,
    int log_dim);

GpuDeviceUint64Buffer gpu_rk_matrix_cmt_bit_reverse_tower(
    const GpuDeviceUint64Buffer& input,
    std::size_t dim,
    std::size_t subring_degree,
    int log_dim);

GpuDeviceUint64Buffer gpu_rk_matrix_cmt_tweak_stage_tower(
    const GpuDeviceUint64Buffer& input,
    std::size_t dim,
    std::size_t subring_degree,
    std::uint64_t modulus,
    std::size_t len,
    std::size_t stage_subring_degree,
    int sign);

GpuDeviceUint64Buffer gpu_rk_matrix_cmt_finalize_tower(
    const GpuDeviceUint64Buffer& input,
    std::size_t dim,
    std::size_t subring_degree,
    std::uint64_t modulus);

void gpu_copy_rk_matrix_column_to_rlwe_component(
    const GpuDeviceUint64Buffer& input,
    GpuDeviceRlweCiphertext& output,
    std::size_t component,
    std::size_t tower,
    std::size_t dim,
    std::size_t subring_degree,
    std::size_t column);

void gpu_copy_rlwe_component_to_rk_matrix_column(
    const GpuDeviceRlweCiphertext& input,
    GpuDeviceUint64Buffer& output,
    std::size_t component,
    std::size_t tower,
    std::size_t dim,
    std::size_t subring_degree,
    std::size_t column);

GpuDeviceRlweCiphertext gpu_extract_rk_pair_columns_to_rlwe_batch_coeff(
    const GpuCkksContext& context,
    const std::vector<const GpuDeviceUint64Buffer*>& c0_towers,
    const std::vector<const GpuDeviceUint64Buffer*>& c1_towers,
    const std::vector<std::uint32_t>& source_columns,
    const std::vector<std::uint64_t>& tower_multipliers,
    std::size_t dim,
    std::size_t subring_degree,
    double scale);

void gpu_scatter_rlwe_batch_coeff_to_rk_pair_columns(
    const GpuDeviceRlweCiphertext& batch_coeff,
    const std::vector<GpuDeviceUint64Buffer*>& c0_towers,
    const std::vector<GpuDeviceUint64Buffer*>& c1_towers,
    const std::vector<std::uint32_t>& target_columns,
    std::size_t dim,
    std::size_t subring_degree);

GpuDeviceMlweMatrixCiphertext gpu_upload_mlwe_ciphertext(
    const GpuCkksContext& context,
    std::size_t rows,
    std::size_t cols,
    const std::vector<std::vector<std::uint64_t>>& a_towers,
    const std::vector<std::vector<std::uint64_t>>& b_towers,
    double scale);

void gpu_download_mlwe_ciphertext(
    const GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::vector<std::vector<std::uint64_t>>& a_towers,
    std::vector<std::vector<std::uint64_t>>& b_towers);

void gpu_zero_mlwe_ciphertext(GpuDeviceMlweMatrixCiphertext& ciphertext);

GpuDeviceMlweMatrixCiphertext gpu_decompose_rlwe_ciphertexts_to_mlwe(
    const GpuCkksContext& context,
    const std::vector<const GpuDeviceRlweCiphertext*>& ciphertexts,
    std::size_t rows,
    std::size_t cols,
    std::size_t rows_per_ciphertext,
    double scale);

GpuDeviceRlweCiphertext gpu_upload_rlwe_ciphertext(
    const GpuCkksContext& context,
    const std::vector<std::vector<std::uint64_t>>& components,
    bool is_ntt_form,
    double scale);

std::vector<std::vector<std::uint64_t>> gpu_download_rlwe_ciphertext(
    const GpuDeviceRlweCiphertext& ciphertext);

GpuDeviceRlweCiphertext gpu_clone_rlwe_ciphertext(
    const GpuDeviceRlweCiphertext& ciphertext);

GpuDeviceRlweCiphertext gpu_extract_rlwe_components(
    const GpuDeviceRlweCiphertext& ciphertext,
    std::size_t first_component,
    std::size_t component_count);

GpuDeviceRlweCiphertext gpu_apply_galois_ntt_rlwe(
    const GpuDeviceRlweCiphertext& ciphertext_ntt,
    const GpuDeviceUint64Buffer& permutation_table);

void gpu_keyswitch_rlwe_components_ntt_inplace(
    const GpuCkksContext& current_context,
    const GpuRlweSwitchKey& switching_key,
    const GpuDeviceRlweCiphertext& targets_ntt,
    GpuDeviceRlweCiphertext& accumulator_ntt);

GpuDeviceRlweCiphertext gpu_relinearize_rlwe_ciphertext_ntt(
    const GpuCkksContext& current_context,
    const GpuDeviceRlweCiphertext& ciphertext_ntt,
    const GpuRlweSwitchKey& relin_key);

GpuDeviceRlweCiphertext gpu_apply_galois_ntt_rlwe_keyswitched(
    const GpuCkksContext& current_context,
    const GpuDeviceRlweCiphertext& ciphertext_ntt,
    const GpuDeviceUint64Buffer& permutation_table,
    const GpuRlweSwitchKey& galois_key);

GpuDeviceRlweCiphertext gpu_apply_galois_ntt_rlwe_vector_keyswitched(
    const GpuCkksContext& current_context,
    const std::vector<const GpuDeviceRlweCiphertext*>& ciphertexts_ntt,
    const std::vector<std::uint32_t>& galois_elts,
    const std::vector<const GpuRlweSwitchKey*>& galois_keys);

GpuDeviceRlweCiphertext gpu_apply_galois_ntt_rlwe_packed_vector_keyswitched(
    const GpuCkksContext& current_context,
    const GpuDeviceRlweCiphertext& packed_ciphertexts_ntt,
    std::size_t group_count,
    const std::vector<std::uint32_t>& galois_elts,
    const std::vector<const GpuRlweSwitchKey*>& galois_keys);

void gpu_zero_rlwe_component(
    GpuDeviceRlweCiphertext& ciphertext,
    std::size_t component);

void gpu_negate_rlwe_ciphertext_inplace(
    const GpuCkksContext& context,
    GpuDeviceRlweCiphertext& ciphertext);

void gpu_multiply_rlwe_ciphertext_by_tower_scalars_inplace(
    const GpuCkksContext& context,
    GpuDeviceRlweCiphertext& ciphertext,
    const std::vector<std::uint64_t>& scalars);

void gpu_negacyclic_shift_rlwe_ciphertext_inplace(
    const GpuCkksContext& context,
    GpuDeviceRlweCiphertext& ciphertext,
    std::size_t shift);

void gpu_add_rlwe_ciphertext_inplace(
    const GpuCkksContext& context,
    GpuDeviceRlweCiphertext& lhs,
    const GpuDeviceRlweCiphertext& rhs);

std::pair<GpuDeviceRlweCiphertext, GpuDeviceRlweCiphertext>
gpu_tweak_subring_butterfly_rlwe_coeff(
    const GpuCkksContext& context,
    const GpuDeviceRlweCiphertext& even_coeff,
    const GpuDeviceRlweCiphertext& odd_coeff,
    std::size_t monomial_exponent);

void gpu_tweak_subring_butterfly_rlwe_coeff_inplace(
    const GpuCkksContext& context,
    GpuDeviceRlweCiphertext& even_coeff,
    GpuDeviceRlweCiphertext& odd_coeff,
    std::size_t monomial_exponent);

void gpu_multiply_plain_rns_poly_inplace(
    const GpuCkksContext& context,
    GpuDeviceRlweCiphertext& ciphertext,
    const GpuDeviceRnsPolynomial& plain);

GpuDeviceRlweCiphertext gpu_multiply_rlwe_ciphertexts_ntt(
    const GpuCkksContext& context,
    const GpuDeviceRlweCiphertext& lhs,
    const GpuDeviceRlweCiphertext& rhs);

GpuDeviceRlweCiphertext gpu_rescale_rlwe_ciphertext_to_next(
    const GpuCkksContext& context,
    const GpuDeviceRlweCiphertext& ciphertext_ntt);

GpuDeviceRlweCiphertext gpu_mod_switch_drop_rlwe_ciphertext_to_next(
    const GpuCkksContext& context,
    const GpuDeviceRlweCiphertext& ciphertext_ntt);

void gpu_add_rns_poly_to_rlwe_c0_inplace(
    const GpuCkksContext& context,
    GpuDeviceRlweCiphertext& ciphertext,
    const GpuDeviceRnsPolynomial& poly);

GpuDeviceRnsPolynomial gpu_decrypt_rlwe_ciphertext_to_coeff_poly(
    const GpuCkksContext& context,
    const GpuDeviceRlweCiphertext& ciphertext_ntt,
    const GpuDeviceRnsPolynomial& secret_key_ntt);

GpuDeviceRnsPolynomial gpu_decrypt_rlwe_ciphertext_to_ntt_poly(
    const GpuCkksContext& context,
    const GpuDeviceRlweCiphertext& ciphertext_ntt,
    const GpuDeviceRnsPolynomial& secret_key_ntt);

GpuDeviceRlweCiphertext gpu_make_rlwe_accumulator_from_c0_ntt(
    const GpuDeviceRnsPolynomial& c0_ntt,
    std::size_t component_count,
    double scale);

void gpu_reset_rlwe_accumulator_from_c0_ntt(
    const GpuDeviceRnsPolynomial& c0_ntt,
    GpuDeviceRlweCiphertext& accumulator,
    std::size_t component_count,
    double scale);

void gpu_reset_rlwe_accumulator_from_component_ntt(
    const GpuDeviceRlweCiphertext& source_ntt,
    std::size_t source_component,
    GpuDeviceRlweCiphertext& accumulator,
    std::size_t component_count,
    double scale);

void gpu_reset_grouped_rlwe_accumulators_from_components_ntt(
    const GpuDeviceRlweCiphertext& source_ntt,
    std::size_t source_first_component,
    std::size_t source_component_stride,
    GpuDeviceRlweCiphertext& accumulators,
    std::size_t group_count,
    std::size_t component_count,
    double scale);

GpuDeviceRnsPolynomial gpu_pack_blas_ub_strip_to_device_coeff_poly(
    const GpuCkksContext& context,
    const std::vector<std::vector<std::uint64_t>>& tower_products,
    std::size_t strip,
    std::size_t ciphertext_cols,
    std::size_t rows_per_ciphertext);

GpuDeviceRnsPolynomial gpu_pack_blas_ua_component_strip_to_device_coeff_poly(
    const GpuCkksContext& context,
    const std::vector<std::vector<std::uint64_t>>& tower_products,
    std::size_t component,
    std::size_t strip,
    std::size_t ciphertext_cols,
    std::size_t rows_per_ciphertext);

GpuDeviceRnsPolynomial gpu_pack_mlwe_b_strip_to_device_coeff_poly(
    const GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t strip,
    std::size_t rows_per_ciphertext);

void gpu_pack_mlwe_b_strip_to_device_coeff_poly_into(
    const GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t strip,
    std::size_t rows_per_ciphertext,
    GpuDeviceRnsPolynomial& output);

GpuDeviceRnsPolynomial gpu_pack_mlwe_a_component_strip_to_device_coeff_poly(
    const GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t component,
    std::size_t strip,
    std::size_t rows_per_ciphertext);

GpuDeviceRlweCiphertext gpu_pack_mlwe_a_strip_components_to_device_ntt_batch(
    const GpuCkksContext& context,
    const GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t strip,
    std::size_t rows_per_ciphertext);

void gpu_pack_mlwe_a_strip_components_to_device_ntt_batch_into(
    const GpuCkksContext& context,
    const GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t strip,
    std::size_t rows_per_ciphertext,
    GpuDeviceRlweCiphertext& output);

void gpu_pack_mlwe_strip_to_device_ntt_batch_into(
    const GpuCkksContext& context,
    const GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t strip,
    std::size_t rows_per_ciphertext,
    GpuDeviceRlweCiphertext& output);

void gpu_pack_mlwe_all_strips_to_device_ntt_batch_into(
    const GpuCkksContext& context,
    const GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t rows_per_ciphertext,
    GpuDeviceRlweCiphertext& output);

void gpu_rescale_mlwe_strip_to_next_batched_into(
    const GpuCkksContext& current_context,
    const GpuCkksContext& next_context,
    const GpuDeviceMlweMatrixCiphertext& input,
    GpuDeviceMlweMatrixCiphertext& output,
    std::size_t strip,
    std::size_t rows_per_ciphertext);

void gpu_rescale_mlwe_strip_range_to_next_batched_into(
    const GpuCkksContext& current_context,
    const GpuCkksContext& next_context,
    const GpuDeviceMlweMatrixCiphertext& input,
    GpuDeviceMlweMatrixCiphertext& output,
    std::size_t first_strip,
    std::size_t strip_count,
    std::size_t rows_per_ciphertext);

void gpu_rescale_mlwe_all_strips_to_next_batched_into(
    const GpuCkksContext& current_context,
    const GpuCkksContext& next_context,
    const GpuDeviceMlweMatrixCiphertext& input,
    GpuDeviceMlweMatrixCiphertext& output,
    std::size_t rows_per_ciphertext);

void gpu_unpack_device_coeff_poly_to_mlwe_b_strip(
    const GpuDeviceRnsPolynomial& coeff_poly,
    GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t strip,
    std::size_t rows_per_ciphertext);

void gpu_unpack_device_coeff_poly_to_mlwe_a_component_strip(
    const GpuDeviceRnsPolynomial& coeff_poly,
    GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t component,
    std::size_t strip,
    std::size_t rows_per_ciphertext);

void gpu_forward_seal_ntt_inplace(
    const GpuCkksContext& context,
    GpuDeviceRnsPolynomial& poly);

void gpu_inverse_seal_ntt_inplace(
    const GpuCkksContext& context,
    GpuDeviceRnsPolynomial& poly);

void gpu_forward_seal_ntt_inplace(
    const GpuCkksContext& context,
    GpuDeviceRlweCiphertext& ciphertext);

void gpu_inverse_seal_ntt_inplace(
    const GpuCkksContext& context,
    GpuDeviceRlweCiphertext& ciphertext);

GpuDeviceRnsPolynomial gpu_rescale_ntt_poly_to_next_device(
    const GpuCkksContext& context,
    const GpuDeviceRnsPolynomial& poly);

std::vector<std::uint64_t> gpu_keyswitch_stage1_accumulate(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const std::vector<std::uint64_t>& target_ntt,
    const std::vector<std::uint64_t>& flattened_key,
    std::size_t key_component_count);

std::vector<std::uint64_t> gpu_keyswitch_stage2_modswitch_accumulate(
    const GpuCkksContext& switch_context,
    const GpuCkksContext& current_context,
    const std::vector<std::uint64_t>& stage1_product,
    const std::vector<std::uint64_t>& accumulator_ntt,
    std::size_t key_component_count);

std::vector<std::uint64_t> gpu_keyswitch_batched_accumulate(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const GpuCkksContext& switch_context,
    const std::vector<std::uint64_t>& targets_ntt,
    const std::vector<std::uint64_t>& flattened_keys,
    const std::vector<std::uint64_t>& accumulator_ntt,
    std::size_t switch_component_count,
    std::size_t key_component_count);

void gpu_keyswitch_batched_accumulate_device(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const GpuCkksContext& switch_context,
    const GpuDeviceRlweCiphertext& targets_ntt,
    const std::vector<std::uint64_t>& flattened_keys,
    GpuDeviceRlweCiphertext& accumulator_ntt,
    std::size_t switch_component_count,
    std::size_t key_component_count);

void gpu_keyswitch_batched_accumulate_device(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const GpuCkksContext& switch_context,
    const GpuDeviceRlweCiphertext& targets_ntt,
    std::size_t first_target_component,
    const GpuDeviceUint64Buffer& flattened_keys,
    GpuDeviceRlweCiphertext& accumulator_ntt,
    std::size_t switch_component_count,
    std::size_t key_component_count);

void gpu_keyswitch_batched_accumulate_device(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const GpuCkksContext& switch_context,
    const GpuDeviceRlweCiphertext& targets_ntt,
    const GpuDeviceUint64Buffer& flattened_keys,
    GpuDeviceRlweCiphertext& accumulator_ntt,
    std::size_t switch_component_count,
    std::size_t key_component_count);

void gpu_keyswitch_grouped_batched_accumulate_device(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const GpuCkksContext& switch_context,
    const GpuDeviceRlweCiphertext& targets_ntt,
    std::size_t first_target_component,
    std::size_t target_component_stride,
    const GpuDeviceUint64Buffer& flattened_keys,
    GpuDeviceRlweCiphertext& accumulators_ntt,
    std::size_t group_count,
    std::size_t switch_component_count,
    std::size_t key_component_count);

}  // namespace ckks_matrix::gpu
