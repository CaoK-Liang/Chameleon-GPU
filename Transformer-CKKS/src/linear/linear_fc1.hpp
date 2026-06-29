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

struct LinearFc1Config {
    std::size_t sequence_length = 128;
    std::size_t hidden_size = 1024;
    std::size_t intermediate_size = 4096;
    std::size_t poly_modulus_degree = 8192;
    std::vector<int> coeff_modulus_bits = {60, 40, 60};
    int scale_bits = 40;
    bool branch_openmp = true;
    int branch_threads = 8;
    std::uint64_t mask_seed = 0x4d484154544e4f55ULL;
};

struct LinearFc1Profile {
    ckks_matrix::PtCtTimingStats ptct;
    ConversionProfile output_rlwe_to_mpc;
    double total_ms = 0.0;
    bool ok = false;
    std::string error_message;
};

struct LinearFc1Result {
    MpcMatrixShares output_transposed;
    ckks_matrix::GpuPackedRlweCiphertexts output_gpu_coeff_rlwe;

    bool has_gpu_coeff_rlwe() const {
        return !output_gpu_coeff_rlwe.ciphertexts.empty();
    }

    ConversionProfile input_mpc_to_coeff_rlwe;
    ckks_matrix::PtCtTimingStats input_decomp;
    LinearFc1Profile projection;
    double total_ms = 0.0;
};

LinearFc1Config bert_large_128_linear_fc1_config();
LinearFc1Config bert_large_256_linear_fc1_config();
LinearFc1Config bert_base_64_linear_fc1_config();
LinearFc1Config bert_base_128_linear_fc1_config();

std::size_t linear_fc1_rows_per_ciphertext(
    const LinearFc1Config& config);

using LinearFc1RuntimeContext = ckks_matrix::GpuCkksBackend;

struct LinearFc1KeyBundle {
    std::vector<ckks_matrix::gpu::GpuRlweSwitchKey> modpack_switching_keys;
    mutable ckks_matrix::GpuPlainMatrixEncodingCache weight_encoding_cache;
};

LinearFc1Result run_linear_fc1(
    const LinearFc1Config& config,
    const LinearFc1RuntimeContext& runtime_context,
    const LinearFc1KeyBundle& key_bundle,
    const MpcMatrixShares& layernorm_transposed_shares,
    const HostMatrix& fc1_weight_transposed);

LinearFc1Result run_bert_large_128_linear_fc1(
    const LinearFc1RuntimeContext& runtime_context,
    const LinearFc1KeyBundle& key_bundle,
    const MpcMatrixShares& layernorm_transposed_shares,
    const HostMatrix& fc1_weight_transposed);

LinearFc1Result run_bert_large_256_linear_fc1(
    const LinearFc1RuntimeContext& runtime_context,
    const LinearFc1KeyBundle& key_bundle,
    const MpcMatrixShares& layernorm_transposed_shares,
    const HostMatrix& fc1_weight_transposed);

HostMatrix open_linear_fc1_shares(const MpcMatrixShares& shares);

HostMatrix reference_linear_fc1_from_transposed(
    const HostMatrix& fc1_weight_transposed,
    const HostMatrix& layernorm_transposed,
    const LinearFc1Config& config);

}  // namespace transformer_ckks::linear
