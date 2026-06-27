#pragma once

#include "linear/linear_fc2.hpp"
#include "seal_low_level.hpp"

#include <seal/seal.h>

#include <vector>

namespace transformer_ckks::linear {

seal::SEALContext make_linear_fc2_context(
    const LinearFc2Config& config);

std::vector<ckks_matrix::ModPackSwitchingKey>
create_linear_fc2_modpack_keys(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const LinearFc2Config& config);

LinearFc2Result run_linear_fc2(
    const LinearFc2Config& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& gelu_transposed_shares,
    const HostMatrix& fc2_weight_transposed,
    const ckks_matrix::GpuCkksBackend* gpu_backend = nullptr);

LinearFc2Result run_bert_large_128_linear_fc2(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& gelu_transposed_shares,
    const HostMatrix& fc2_weight_transposed);

LinearFc2Result run_bert_large_256_linear_fc2(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& modpack_switching_keys,
    const MpcMatrixShares& gelu_transposed_shares,
    const HostMatrix& fc2_weight_transposed);

}  // namespace transformer_ckks::linear
