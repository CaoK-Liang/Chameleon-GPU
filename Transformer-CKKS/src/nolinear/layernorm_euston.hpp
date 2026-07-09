#pragma once

#include "gpu_rlwe_pipeline.hpp"
#include "linear/mpc_types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace transformer_ckks::nolinear {

struct EustonLayerNormConfig {
    std::size_t sequence_length = 128;
    std::size_t hidden_size = 1024;
    bool transposed_input = true;

    std::size_t poly_modulus_degree = 16384;
    std::vector<int> coeff_modulus_bits =
        {58, 42, 42, 42, 42, 42, 42, 53, 53, 40, 58};
    int scale_bits = 40;
    int he_threads = 8;
    int mpc_threads = 32;
    bool use_euston_scale_metadata_tricks = true;

    double variance_magnify = 1024.0;
    double epsilon = 1e-12;
    // If positive, use this public calibration value as the expected
    // sum_i (x_i - mean)^2 before the sqrt approximation. With Euston
    // scale-metadata tricks enabled, the HE path snaps it to the nearest
    // power of two so CKKS scale metadata remains valid.
    double calibration_sum_sq = 0.0;
    double inverse_bound = 2.0;
    int inverse_iters = 2;
    int sqrt_poly_degree = 3;
    double sqrt_domain_preferred_min = -0.5;
    double sqrt_domain_preferred_max = 0.5;
    double sqrt_domain_hard_min = -0.75;
    double sqrt_domain_hard_max = 0.75;
    double inverse_product_min_gate = 0.98;
    bool enforce_sqrt_domain = true;
    std::uint64_t mask_seed = 0x4c4e455553544f4eULL;
    bool collect_diagnostics = false;

    // Optional public affine parameters. Empty vectors mean gamma=1, beta=0.
    std::vector<double> gamma;
    std::vector<double> beta;
};

struct EustonLayerNormDiagnostics {
    bool available = false;
    linear::HostMatrix mean;
    linear::HostMatrix centered;
    linear::HostMatrix sum_sq;
    linear::HostMatrix sqrt_normalized_sum;
    linear::HostMatrix inverse_sqrt_normalized_sum;
    linear::HostMatrix normalized_pre_affine;
    linear::HostMatrix normalized;
};

struct EustonLayerNormCalibration {
    double calibration_sum_sq = 0.0;
    double effective_variance_magnify = 0.0;
    double inverse_bound = 2.0;
    int inverse_iters = 2;
    double approx_mse = 0.0;
    double approx_max_abs_error = 0.0;
    double sum_sq_min = 0.0;
    double sum_sq_avg = 0.0;
    double sum_sq_max = 0.0;
    double sqrt_domain_min = 0.0;
    double sqrt_domain_max = 0.0;
    double sqrt_input_min = 0.0;
    double sqrt_input_max = 0.0;
    double inverse_product_min = 0.0;
    double inverse_product_max = 0.0;
    bool sqrt_domain_preferred = false;
};

struct EustonLayerNormStage {
    std::uint64_t online_comm_bytes = 0;
    double online_ms = 0.0;
};

struct EustonLayerNormResult {
    linear::MpcMatrixShares normalized_mpc;
    linear::HostMatrix normalized;
    EustonLayerNormDiagnostics diagnostics;

    EustonLayerNormStage mpc_to_slot_rlwe;
    EustonLayerNormStage he_center;
    EustonLayerNormStage he_square_sum;
    EustonLayerNormStage he_sqrt;
    EustonLayerNormStage he_inverse;
    EustonLayerNormStage he_normalize;
    EustonLayerNormStage slot_rlwe_to_mpc;

    std::size_t slot_ciphertexts = 0;
    std::size_t slot_transfer_ciphertexts = 0;
    std::size_t groups_per_ciphertext = 0;
    std::size_t rotations_per_sum = 0;
    std::size_t total_rotations = 0;
    double total_ms = 0.0;
};

EustonLayerNormConfig bert_large_128_euston_layernorm_config();
EustonLayerNormConfig bert_large_256_euston_layernorm_config();
EustonLayerNormConfig bert_base_64_euston_layernorm_config();
EustonLayerNormConfig bert_base_128_euston_layernorm_config();

using EustonLayerNormRuntimeContext = ckks_matrix::GpuCkksBackend;

struct EustonLayerNormKeyBundle {
    ckks_matrix::GpuRlweEvaluationKeys evaluation_keys;
};

std::vector<std::uint32_t> euston_layernorm_galois_elts(
    const EustonLayerNormConfig& config);

std::vector<int> euston_layernorm_rotation_steps(
    const EustonLayerNormConfig& config);

EustonLayerNormResult run_euston_layernorm(
    const EustonLayerNormConfig& config,
    const EustonLayerNormRuntimeContext& runtime_context,
    const EustonLayerNormKeyBundle& key_bundle,
    const linear::MpcMatrixShares& input_transposed_shares);

linear::HostMatrix open_layernorm_shares(
    const linear::MpcMatrixShares& shares);

linear::HostMatrix reference_euston_layernorm(
    const linear::HostMatrix& input_transposed,
    const EustonLayerNormConfig& config);

linear::HostMatrix reference_euston_layernorm_approx(
    const linear::HostMatrix& input_transposed,
    const EustonLayerNormConfig& config);

EustonLayerNormDiagnostics reference_euston_layernorm_diagnostics(
    const linear::HostMatrix& input_transposed,
    const EustonLayerNormConfig& config);

EustonLayerNormCalibration calibrate_euston_layernorm(
    const linear::HostMatrix& input_transposed,
    const EustonLayerNormConfig& base_config,
    double max_calibration_sum_sq = 0.0);

}  // namespace transformer_ckks::nolinear
