#pragma once

#include "linear/multi_head_attention.hpp"
#include "seal_low_level.hpp"

#include <seal/seal.h>

#include <vector>

namespace transformer_ckks::linear {

seal::SEALContext make_multi_head_attention_context(
    const MultiHeadAttentionConfig& config);

std::vector<ckks_matrix::ModPackSwitchingKey>
create_multi_head_attention_modpack_keys(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const MultiHeadAttentionConfig& config);

MultiHeadAttentionResult run_multi_head_attention(
    const MultiHeadAttentionConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& attention_head_transposed_shares,
    const HostMatrix& output_weight_transposed,
    const ckks_matrix::GpuCkksBackend* gpu_backend = nullptr);

MultiHeadAttentionResult run_bert_large_128_multi_head_attention(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& attention_head_transposed_shares,
    const HostMatrix& output_weight_transposed);

MultiHeadAttentionResult run_bert_large_256_multi_head_attention(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& attention_head_transposed_shares,
    const HostMatrix& output_weight_transposed);

}  // namespace transformer_ckks::linear
