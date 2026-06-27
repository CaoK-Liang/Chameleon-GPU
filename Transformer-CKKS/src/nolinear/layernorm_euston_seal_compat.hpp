#pragma once

#include "nolinear/layernorm_euston.hpp"

#include <seal/seal.h>

namespace transformer_ckks::nolinear {

seal::SEALContext make_euston_layernorm_context(
    const EustonLayerNormConfig& config);

void create_euston_layernorm_keys(
    const seal::SEALContext& context,
    seal::KeyGenerator& keygen,
    seal::GaloisKeys& galois_keys,
    seal::RelinKeys& relin_keys,
    const EustonLayerNormConfig& config);

EustonLayerNormResult run_euston_layernorm(
    const EustonLayerNormConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const linear::MpcMatrixShares& input_transposed_shares,
    const ckks_matrix::GpuCkksBackend* gpu_backend = nullptr);

}  // namespace transformer_ckks::nolinear
