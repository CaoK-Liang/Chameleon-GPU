#pragma once

#include "linear/attention_head.hpp"

#include <seal/seal.h>

#include <cstdint>
#include <vector>

namespace transformer_ckks::linear {

seal::SEALContext make_attention_head_context(const AttentionHeadConfig& config);

void create_attention_head_keys(
    const seal::SEALContext& context,
    seal::KeyGenerator& keygen,
    const AttentionHeadConfig& config,
    seal::GaloisKeys& galois_keys,
    seal::RelinKeys& relin_keys);

AttentionHeadResult run_attention_head(
    const AttentionHeadConfig& config,
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const MpcScoreShares& softmax_transposed_shares,
    const MpcMatrixShares& v_transposed_shares);

AttentionHeadResult run_bert_large_128_attention_head(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const MpcScoreShares& softmax_transposed_shares,
    const MpcMatrixShares& v_transposed_shares);

AttentionHeadResult run_bert_large_256_attention_head(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const seal::SecretKey& secret_key,
    const seal::GaloisKeys& galois_keys,
    const seal::RelinKeys& relin_keys,
    const MpcScoreShares& softmax_transposed_shares,
    const MpcMatrixShares& v_transposed_shares);

}  // namespace transformer_ckks::linear
