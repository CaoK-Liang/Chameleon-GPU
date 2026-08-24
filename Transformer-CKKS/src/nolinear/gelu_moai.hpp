#pragma once

#include "gpu_rlwe_pipeline.hpp"
#include "linear/mpc_types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace transformer_ckks::nolinear {

struct MoaiGeluConfig {
    std::size_t sequence_length = 128;
    std::size_t intermediate_size = 4096;
    bool transposed_input = true;

    // The 435-bit degree-24 chain fits the 438-bit tc128 budget at N=16384.
    std::size_t poly_modulus_degree = 16384;
    // Degree-24 MOAI GELU has large negative-tail cancellation after
    // input scaling; 45-bit middle primes preserve enough CKKS precision.
    std::vector<int> coeff_modulus_bits =
        {60, 45, 45, 45, 45, 45, 45, 45, 60};
    int scale_bits = 45;
    int he_threads = 8;
    int mpc_threads = 32;

    double input_scale_factor = 0.1;
    std::uint64_t mask_seed = 0x47454c554d4f4149ULL;
};

struct MoaiGeluStage {
    std::uint64_t online_comm_bytes = 0;
    double online_ms = 0.0;
    double input_scale_ms = 0.0;
    double power_ladder_ms = 0.0;
    double power_cross_ms = 0.0;
    double term_plainmul_ms = 0.0;
    double term_rescale_ms = 0.0;
    double term_add_ms = 0.0;
    double const_add_ms = 0.0;
};

struct MoaiGeluResult {
    linear::MpcMatrixShares gelu_mpc;
    linear::HostMatrix gelu;

    MoaiGeluStage mpc_to_slot_rlwe;
    MoaiGeluStage he_polynomial;
    MoaiGeluStage slot_rlwe_to_mpc;

    std::size_t slot_ciphertexts = 0;
    std::size_t slot_transfer_ciphertexts = 0;
    std::size_t groups_per_ciphertext = 0;
    double total_ms = 0.0;
};

MoaiGeluConfig bert_large_128_moai_gelu_config();
MoaiGeluConfig bert_large_256_moai_gelu_config();
MoaiGeluConfig gpt2_64_moai_gelu_config();
MoaiGeluConfig bert_base_128_moai_gelu_config();

using MoaiGeluRuntimeContext = ckks_matrix::GpuCkksBackend;

struct MoaiGeluKeyBundle {
    ckks_matrix::GpuRlweEvaluationKeys evaluation_keys;
};

MoaiGeluResult run_moai_gelu(
    const MoaiGeluConfig& config,
    const MoaiGeluRuntimeContext& runtime_context,
    const MoaiGeluKeyBundle& key_bundle,
    const linear::MpcMatrixShares& input_transposed_shares);

linear::HostMatrix open_moai_gelu_shares(
    const linear::MpcMatrixShares& shares);

linear::HostMatrix reference_moai_gelu_polynomial(
    const linear::HostMatrix& input_transposed,
    const MoaiGeluConfig& config);

linear::HostMatrix reference_exact_gelu(
    const linear::HostMatrix& input_transposed,
    const MoaiGeluConfig& config);

}  // namespace transformer_ckks::nolinear
