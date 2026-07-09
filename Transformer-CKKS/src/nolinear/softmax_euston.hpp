#pragma once

#include "gpu_rlwe_pipeline.hpp"
#include "linear/mpc_types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace transformer_ckks::nolinear {

struct EustonSoftmaxConfig {
    std::size_t sequence_length = 128;
    std::size_t num_heads = 16;

    // Scores are produced as K * Q^T in the transposed inference flow.  A
    // softmax column is therefore one query column over the key dimension.
    bool transposed_scores = true;
    double attention_score_scale = 1.0;
    double public_exp_shift = 0.0;
    // Fallback hierarchy for the public Euston softmax shift c:
    // head/query shifts, then head shifts, then the scalar shift.
    std::vector<double> public_exp_shift_by_head;
    std::vector<std::vector<double>> public_exp_shift_by_head_query;

    std::size_t poly_modulus_degree = 16384;
    std::vector<int> coeff_modulus_bits =
        {58, 40, 41, 41, 41, 41, 41, 42, 39, 39, 39, 58};
    int scale_bits = 38;
    int he_threads = 1;
    int mpc_threads = 32;

    // Euston cipher_exp_5 and inverse parameters. By default the exp input
    // scaling and inverse pre/post scaling are represented through CKKS scale
    // metadata, matching Euston's patched-SEAL evaluator style. Disabling the
    // trick keeps the same approximation formula but performs those scalings
    // as real constant multiplications.
    double inverse_bound = 32.0;
    std::vector<double> inverse_bound_candidates =
        {8.0, 12.0, 16.0, 24.0, 32.0};
    int inverse_iters = 4;
    bool use_euston_scale_metadata_tricks = true;
    // If positive, evaluate exp(x / 2^k) with Euston's exp polynomial and
    // square k times. This widens the usable negative input range without
    // adding secret-dependent clipping.
    int exp_range_reduction_power = 1;
    double exp_domain_min = -10.0;
    double exp_domain_max = 0.0;
    bool enforce_exp_domain = true;
    double public_exp_shift_margin = 0.05;
    double row_sum_min_gate = 0.95;
};

struct EustonSoftmaxCalibrationStats {
    std::vector<double> public_exp_shift_by_head;
    std::vector<std::vector<double>> public_exp_shift_by_head_query;
    double inverse_bound = 32.0;
    int inverse_iters = 4;
    int exp_range_reduction_power = 1;
    double approx_mse = 0.0;
    double approx_mean_abs_error = 0.0;
    double approx_max_abs_error = 0.0;
    double approx_row_sum_min = 0.0;
    double approx_row_sum_max = 0.0;
    double exp_sum_min = 0.0;
    double exp_sum_max = 0.0;
};

struct EustonSoftmaxStage {
    std::uint64_t online_comm_bytes = 0;
    double online_ms = 0.0;
};

struct EustonSoftmaxResult {
    linear::MpcScoreShares probabilities_mpc;
    std::vector<linear::HostMatrix> probabilities;

    EustonSoftmaxStage mpc_to_slot_rlwe;
    EustonSoftmaxStage he_exp;
    EustonSoftmaxStage he_rotation_sum;
    EustonSoftmaxStage he_inverse;
    EustonSoftmaxStage he_normalize;
    EustonSoftmaxStage slot_rlwe_to_mpc;

    std::size_t slot_ciphertexts = 0;
    std::size_t slot_transfer_ciphertexts = 0;
    std::size_t rotations_per_ciphertext = 0;
    std::size_t total_rotations = 0;
    double total_ms = 0.0;
};

EustonSoftmaxConfig bert_large_128_euston_softmax_config();
EustonSoftmaxConfig bert_base_64_euston_softmax_config();
EustonSoftmaxConfig bert_base_128_euston_softmax_config();

using EustonSoftmaxRuntimeContext = ckks_matrix::GpuCkksBackend;

struct EustonSoftmaxKeyBundle {
    ckks_matrix::GpuRlweEvaluationKeys evaluation_keys;
};

std::vector<std::uint32_t> euston_softmax_galois_elts(
    const EustonSoftmaxConfig& config);

std::vector<int> euston_softmax_rotation_steps(
    const EustonSoftmaxConfig& config);

double euston_softmax_public_exp_shift_for_head(
    const EustonSoftmaxConfig& config,
    std::size_t head);

double euston_softmax_public_exp_shift_for_head_query(
    const EustonSoftmaxConfig& config,
    std::size_t head,
    std::size_t query);

EustonSoftmaxCalibrationStats calibrate_euston_softmax_scores(
    const std::vector<linear::HostMatrix>& shifted_scores,
    const EustonSoftmaxConfig& base_config,
    int max_inverse_iters = 4);

EustonSoftmaxResult run_euston_softmax(
    const EustonSoftmaxConfig& config,
    const EustonSoftmaxRuntimeContext& runtime_context,
    const EustonSoftmaxKeyBundle& key_bundle,
    const std::vector<linear::HostMatrix>& shifted_scores);

EustonSoftmaxResult run_euston_softmax_mpc(
    const EustonSoftmaxConfig& config,
    const EustonSoftmaxRuntimeContext& runtime_context,
    const EustonSoftmaxKeyBundle& key_bundle,
    const linear::MpcScoreShares& shifted_score_shares);

std::vector<linear::HostMatrix> reference_euston_softmax(
    const std::vector<linear::HostMatrix>& shifted_scores,
    const EustonSoftmaxConfig& config);

std::vector<linear::HostMatrix> reference_euston_softmax_approx(
    const std::vector<linear::HostMatrix>& shifted_scores,
    const EustonSoftmaxConfig& config);

}  // namespace transformer_ckks::nolinear
