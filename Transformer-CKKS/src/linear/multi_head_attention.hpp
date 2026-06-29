#pragma once

#include "gpu_mlwe_pipeline.hpp"
#include "gpu_rlwe_pipeline.hpp"
#include "linear/conversion_profile.hpp"
#include "linear/mpc_types.hpp"
#include "ptct_timing.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace transformer_ckks::linear {

struct MultiHeadAttentionConfig {
    std::size_t sequence_length = 128;
    std::size_t hidden_size = 1024;
    std::size_t poly_modulus_degree = 8192;
    std::vector<int> coeff_modulus_bits = {60, 40, 60};
    int scale_bits = 40;
    bool branch_openmp = true;
    int branch_threads = 8;
    std::uint64_t mask_seed = 0x4d484154544e4f55ULL;
};

struct MultiHeadAttentionProfile {
    ckks_matrix::PtCtTimingStats ptct;
    ConversionProfile output_rlwe_to_mpc;
    double total_ms = 0.0;
    bool ok = false;
    std::string error_message;
};

struct MultiHeadAttentionResult {
    MpcMatrixShares output_transposed;
    ckks_matrix::GpuPackedRlweCiphertexts output_gpu_coeff_rlwe;

    bool has_gpu_coeff_rlwe() const {
        return !output_gpu_coeff_rlwe.ciphertexts.empty();
    }

    ConversionProfile input_mpc_to_coeff_rlwe;
    ckks_matrix::PtCtTimingStats input_decomp;
    MultiHeadAttentionProfile projection;
    double total_ms = 0.0;
};

MultiHeadAttentionConfig bert_large_128_multi_head_attention_config();
MultiHeadAttentionConfig bert_large_256_multi_head_attention_config();
MultiHeadAttentionConfig bert_base_64_multi_head_attention_config();
MultiHeadAttentionConfig bert_base_128_multi_head_attention_config();

std::size_t multi_head_attention_rows_per_ciphertext(
    const MultiHeadAttentionConfig& config);

using MultiHeadAttentionRuntimeContext = ckks_matrix::GpuCkksBackend;

struct MultiHeadAttentionKeyBundle {
    std::vector<ckks_matrix::gpu::GpuRlweSwitchKey> modpack_switching_keys;
    mutable ckks_matrix::GpuPlainMatrixEncodingCache weight_encoding_cache;
};

MultiHeadAttentionResult run_multi_head_attention(
    const MultiHeadAttentionConfig& config,
    const MultiHeadAttentionRuntimeContext& runtime_context,
    const MultiHeadAttentionKeyBundle& key_bundle,
    const MpcMatrixShares& attention_head_transposed_shares,
    const HostMatrix& output_weight_transposed);

MultiHeadAttentionResult run_bert_large_128_multi_head_attention(
    const MultiHeadAttentionRuntimeContext& runtime_context,
    const MultiHeadAttentionKeyBundle& key_bundle,
    const MpcMatrixShares& attention_head_transposed_shares,
    const HostMatrix& output_weight_transposed);

MultiHeadAttentionResult run_bert_large_256_multi_head_attention(
    const MultiHeadAttentionRuntimeContext& runtime_context,
    const MultiHeadAttentionKeyBundle& key_bundle,
    const MpcMatrixShares& attention_head_transposed_shares,
    const HostMatrix& output_weight_transposed);

HostMatrix open_multi_head_attention_shares(const MpcMatrixShares& shares);

HostMatrix reference_multi_head_attention_from_transposed(
    const HostMatrix& output_weight_transposed,
    const HostMatrix& attention_head_transposed,
    const MultiHeadAttentionConfig& config);

}  // namespace transformer_ckks::linear
