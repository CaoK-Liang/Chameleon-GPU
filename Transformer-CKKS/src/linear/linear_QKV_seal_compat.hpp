#pragma once

#include "linear/linear_QKV.hpp"
#include "seal_low_level.hpp"

#include <seal/seal.h>

#include <vector>

namespace transformer_ckks::linear {

seal::SEALContext make_linear_qkv_context(const LinearQkvConfig& config);

std::vector<ckks_matrix::ModPackSwitchingKey> create_linear_qkv_modpack_keys(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const LinearQkvConfig& config);

LinearQkvResult run_linear_qkv(
    const LinearQkvConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& input_transposed_shares,
    const LinearQkvWeights& weights,
    const ckks_matrix::GpuCkksBackend* gpu_backend = nullptr);

LinearQkvResult run_bert_large_128_linear_qkv(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& input_transposed_shares,
    const LinearQkvWeights& weights);

LinearQkvResult run_bert_large_256_linear_qkv(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& input_transposed_shares,
    const LinearQkvWeights& weights);

}  // namespace transformer_ckks::linear
