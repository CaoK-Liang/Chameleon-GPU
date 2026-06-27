#pragma once

#include "linear/linear_fc1.hpp"
#include "seal_low_level.hpp"

#include <seal/seal.h>

#include <vector>

namespace transformer_ckks::linear {

seal::SEALContext make_linear_fc1_context(
    const LinearFc1Config& config);

std::vector<ckks_matrix::ModPackSwitchingKey>
create_linear_fc1_modpack_keys(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const LinearFc1Config& config);

LinearFc1Result run_linear_fc1(
    const LinearFc1Config& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& layernorm_transposed_shares,
    const HostMatrix& fc1_weight_transposed,
    const ckks_matrix::GpuCkksBackend* gpu_backend = nullptr);

LinearFc1Result run_bert_large_128_linear_fc1(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& layernorm_transposed_shares,
    const HostMatrix& fc1_weight_transposed);

LinearFc1Result run_bert_large_256_linear_fc1(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& layernorm_transposed_shares,
    const HostMatrix& fc1_weight_transposed);

}  // namespace transformer_ckks::linear
