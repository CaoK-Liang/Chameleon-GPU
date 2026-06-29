#pragma once

#include "gpu_mlwe_pipeline.hpp"
#include "gpu_rlwe_pipeline.hpp"
#include "linear/conversion_profile.hpp"
#include "linear/mpc_types.hpp"
#include "ptct_timing.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace transformer_ckks::linear {

struct LinearQkvConfig {
    std::size_t sequence_length = 128;
    std::size_t hidden_size = 1024;
    std::size_t poly_modulus_degree = 8192;
    std::vector<int> coeff_modulus_bits = {60, 40, 60};
    int scale_bits = 40;
    bool branch_openmp = true;
    int branch_threads = 8;
    bool parallel_projections = false;
    bool stack_fusion = true;
    std::uint64_t mask_seed = 0x51564b564c494e45ULL;
};

struct LinearQkvWeights {
    // Bert-large uses H^T as input, so each projection is W_*^T * H^T.
    // Each matrix must have shape hidden_size x hidden_size.
    HostMatrix q_transposed;
    HostMatrix k_transposed;
    HostMatrix v_transposed;
};

struct LinearQkvProjectionProfile {
    std::string name;
    ckks_matrix::PtCtTimingStats ptct;
    ConversionProfile output_rlwe_to_mpc;
    double total_ms = 0.0;
    bool ok = false;
    std::string error_message;
};

struct LinearQkvResult {
    MpcMatrixShares q;
    MpcMatrixShares k;
    MpcMatrixShares v;

    // Coefficient-packed CKKS outputs before the final CKKS->MPC bridge.
    ckks_matrix::GpuPackedRlweCiphertexts q_gpu_coeff_rlwe;
    ckks_matrix::GpuPackedRlweCiphertexts k_gpu_coeff_rlwe;
    ckks_matrix::GpuPackedRlweCiphertexts v_gpu_coeff_rlwe;

    bool has_gpu_coeff_rlwe() const {
        return !q_gpu_coeff_rlwe.ciphertexts.empty() &&
               !k_gpu_coeff_rlwe.ciphertexts.empty() &&
               !v_gpu_coeff_rlwe.ciphertexts.empty();
    }

    ConversionProfile input_mpc_to_coeff_rlwe;
    ckks_matrix::PtCtTimingStats shared_input_decomp;
    bool stack_fused = false;
    LinearQkvProjectionProfile stack_profile;
    LinearQkvProjectionProfile q_profile;
    LinearQkvProjectionProfile k_profile;
    LinearQkvProjectionProfile v_profile;
    double total_ms = 0.0;
};

LinearQkvConfig bert_large_128_config();
LinearQkvConfig bert_large_256_config();
LinearQkvConfig bert_base_64_config();
LinearQkvConfig bert_base_128_config();

std::size_t rows_per_ciphertext(const LinearQkvConfig& config);

using LinearQkvRuntimeContext = ckks_matrix::GpuCkksBackend;

struct LinearQkvKeyBundle {
    std::vector<ckks_matrix::gpu::GpuRlweSwitchKey> modpack_switching_keys;
    mutable const LinearQkvWeights* stacked_weight_source = nullptr;
    mutable std::shared_ptr<HostMatrix> stacked_weight_cache;
    mutable ckks_matrix::GpuPlainMatrixEncodingCache stack_weight_encoding_cache;
    mutable ckks_matrix::GpuPlainMatrixEncodingCache q_weight_encoding_cache;
    mutable ckks_matrix::GpuPlainMatrixEncodingCache k_weight_encoding_cache;
    mutable ckks_matrix::GpuPlainMatrixEncodingCache v_weight_encoding_cache;
};

LinearQkvResult run_linear_qkv(
    const LinearQkvConfig& config,
    const LinearQkvRuntimeContext& runtime_context,
    const LinearQkvKeyBundle& key_bundle,
    const MpcMatrixShares& input_transposed_shares,
    const LinearQkvWeights& weights);

LinearQkvResult run_bert_large_128_linear_qkv(
    const LinearQkvRuntimeContext& runtime_context,
    const LinearQkvKeyBundle& key_bundle,
    const MpcMatrixShares& input_transposed_shares,
    const LinearQkvWeights& weights);

LinearQkvResult run_bert_large_256_linear_qkv(
    const LinearQkvRuntimeContext& runtime_context,
    const LinearQkvKeyBundle& key_bundle,
    const MpcMatrixShares& input_transposed_shares,
    const LinearQkvWeights& weights);

}  // namespace transformer_ckks::linear
