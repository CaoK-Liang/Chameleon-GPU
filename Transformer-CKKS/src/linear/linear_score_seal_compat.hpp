#pragma once

#include "linear/linear_score.hpp"

#include <seal/seal.h>

namespace transformer_ckks::linear {

seal::SEALContext make_linear_score_context(const LinearScoreConfig& config);

void create_linear_score_keys(
    const seal::SEALContext& context,
    seal::KeyGenerator& keygen,
    const LinearScoreConfig& config,
    seal::GaloisKeys& galois_keys,
    seal::RelinKeys& relin_keys);

LinearScoreResult run_linear_score(
    const LinearScoreConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const MpcMatrixShares& q_transposed_shares,
    const MpcMatrixShares& k_transposed_shares);

LinearScoreResult run_bert_large_128_linear_score(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const MpcMatrixShares& q_transposed_shares,
    const MpcMatrixShares& k_transposed_shares);

LinearScoreResult run_bert_large_256_linear_score(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const MpcMatrixShares& q_transposed_shares,
    const MpcMatrixShares& k_transposed_shares);

}  // namespace transformer_ckks::linear
