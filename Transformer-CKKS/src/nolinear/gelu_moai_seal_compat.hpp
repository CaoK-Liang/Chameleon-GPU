#pragma once

#include "nolinear/gelu_moai.hpp"

#include <seal/seal.h>

namespace transformer_ckks::nolinear {

seal::SEALContext make_moai_gelu_context(
    const MoaiGeluConfig& config);

void create_moai_gelu_keys(
    const seal::SEALContext& context,
    seal::KeyGenerator& keygen,
    seal::GaloisKeys& galois_keys,
    seal::RelinKeys& relin_keys,
    const MoaiGeluConfig& config);

MoaiGeluResult run_moai_gelu(
    const MoaiGeluConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const linear::MpcMatrixShares& input_transposed_shares,
    const ckks_matrix::GpuCkksBackend* gpu_backend = nullptr);

}  // namespace transformer_ckks::nolinear
