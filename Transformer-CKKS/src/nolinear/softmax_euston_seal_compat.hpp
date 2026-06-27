#pragma once

#include "nolinear/softmax_euston.hpp"

#include <seal/seal.h>

namespace transformer_ckks::nolinear {

seal::SEALContext make_euston_softmax_context(
    const EustonSoftmaxConfig& config);

void create_euston_softmax_keys(
    const seal::SEALContext& context,
    seal::KeyGenerator& keygen,
    seal::GaloisKeys& galois_keys,
    seal::RelinKeys& relin_keys,
    const EustonSoftmaxConfig& config);

EustonSoftmaxResult run_euston_softmax(
    const EustonSoftmaxConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const std::vector<linear::HostMatrix>& shifted_scores,
    const ckks_matrix::GpuCkksBackend* gpu_backend = nullptr);

EustonSoftmaxResult run_euston_softmax_mpc(
    const EustonSoftmaxConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const linear::MpcScoreShares& shifted_score_shares,
    const ckks_matrix::GpuCkksBackend* gpu_backend = nullptr);

}  // namespace transformer_ckks::nolinear
