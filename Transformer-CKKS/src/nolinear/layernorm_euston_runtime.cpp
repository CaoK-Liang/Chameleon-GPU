#include "nolinear/layernorm_euston.hpp"

#include "matrix.hpp"
#include "nolinear/no_seal_gpu_evaluator.hpp"
#include "runtime/gpu_coefficient_bridge.hpp"
#include "runtime/gpu_slot_bridge.hpp"
#include "runtime/nvtx_range.hpp"
#include "runtime/two_party_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace transformer_ckks::nolinear {
namespace {

using Clock = std::chrono::steady_clock;
using HostMatrix = linear::HostMatrix;
namespace two_party = transformer_ckks::runtime;

double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(
               Clock::now() - start)
        .count();
}

bool debug_no_seal_layernorm_enabled() {
    const char* value = std::getenv("CHAMELEON_DEBUG_LAYER_NORM_NO_SEAL");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

void debug_print_gpu_slots(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const char* label,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts) {
    if (!debug_no_seal_layernorm_enabled() ||
        ciphertexts.ciphertexts.empty() || !ciphertexts.ciphertexts.front()) {
        return;
    }
    double max_abs = 0.0;
    double first = 0.0;
    bool saw_first = false;
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            continue;
        }
        const auto components =
            ckks_matrix::gpu::gpu_download_rlwe_ciphertext(*ciphertext);
        const std::vector<std::uint64_t> plain_ntt =
            runtime_context.decrypt_rlwe_to_ntt_poly(
                ciphertexts.parms_id, components, ciphertexts.scale);
        const std::vector<std::complex<double>> decoded =
            runtime_context.decode_slots_from_ntt_poly(
                ciphertexts.parms_id, plain_ntt, ciphertexts.scale);
        if (!decoded.empty() && !saw_first) {
            first = decoded.front().real();
            saw_first = true;
        }
        for (const auto& slot : decoded) {
            max_abs = std::max(max_abs, std::abs(slot.real()));
        }
    }
    const ckks_matrix::GpuCkksLevelInfo level =
        runtime_context.level_info(ciphertexts.parms_id);
    std::cerr << "[layernorm no-seal debug] " << label
              << " cts=" << ciphertexts.ciphertexts.size()
              << " towers=" << level.coeff_moduli.size()
              << " scale=" << ciphertexts.scale
              << " first=" << first
              << " max_abs=" << max_abs << '\n';
}

double ckks_scale(const EustonLayerNormConfig& config) {
    return std::ldexp(1.0, config.scale_bits);
}

double input_ckks_scale(const EustonLayerNormConfig& config) {
    return ckks_scale(config) / static_cast<double>(config.hidden_size);
}

bool is_power_of_two(std::size_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

std::size_t feature_block_size(const EustonLayerNormConfig& config) {
    if (config.hidden_size == 768) {
        return 256;
    }
    return config.hidden_size;
}

std::size_t feature_block_count(const EustonLayerNormConfig& config) {
    const std::size_t block_size = feature_block_size(config);
    return block_size == 0 ? 0 : config.hidden_size / block_size;
}

std::size_t groups_per_ciphertext(const EustonLayerNormConfig& config) {
    return (config.poly_modulus_degree / 2) / feature_block_size(config);
}

std::size_t slot_ciphertext_count(const EustonLayerNormConfig& config) {
    const std::size_t groups = groups_per_ciphertext(config);
    return ((config.sequence_length + groups - 1) / groups) *
           feature_block_count(config);
}

std::vector<int> layernorm_rotation_steps_impl(const EustonLayerNormConfig& config) {
    const std::size_t stride = groups_per_ciphertext(config);
    const std::size_t block_size = feature_block_size(config);
    std::vector<int> steps;
    for (std::size_t block = 1; block < block_size; block <<= 1) {
        steps.push_back(static_cast<int>(block * stride));
    }
    return steps;
}

double effective_variance_magnify(const EustonLayerNormConfig& config) {
    const double raw = config.calibration_sum_sq > 0.0
        ? config.calibration_sum_sq
        : config.variance_magnify;
    if (config.use_euston_scale_metadata_tricks && raw >= 1.0) {
        return std::exp2(std::round(std::log2(raw)));
    }
    return raw;
}

HostMatrix unpack_layernorm_slots(
    const std::vector<std::vector<double>>& decoded,
    const EustonLayerNormConfig& config);

HostMatrix make_matrix_like(const EustonLayerNormConfig& config,
                            double value = 0.0) {
    return HostMatrix(
        config.hidden_size,
        std::vector<double>(config.sequence_length, value));
}

HostMatrix subtract_matrices(const HostMatrix& lhs,
                             const HostMatrix& rhs,
                             const EustonLayerNormConfig& config) {
    HostMatrix out = make_matrix_like(config);
    for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
        for (std::size_t token = 0; token < config.sequence_length; ++token) {
            out[feature][token] = lhs[feature][token] - rhs[feature][token];
        }
    }
    return out;
}

HostMatrix decode_layernorm_ciphertexts(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const EustonLayerNormConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts) {
    if (ciphertexts.ciphertexts.empty()) {
        return {};
    }
    std::vector<std::vector<double>> decoded_slots;
    decoded_slots.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument(
                "LayerNorm diagnostics saw a null ciphertext");
        }
        const auto components =
            ckks_matrix::gpu::gpu_download_rlwe_ciphertext(*ciphertext);
        const std::vector<std::uint64_t> plain_ntt =
            runtime_context.decrypt_rlwe_to_ntt_poly(
                ciphertexts.parms_id, components, ciphertexts.scale);
        const std::vector<std::complex<double>> decoded =
            runtime_context.decode_slots_from_ntt_poly(
                ciphertexts.parms_id, plain_ntt, ciphertexts.scale);
        std::vector<double> real_slots(decoded.size(), 0.0);
        for (std::size_t i = 0; i < decoded.size(); ++i) {
            real_slots[i] = decoded[i].real();
        }
        decoded_slots.push_back(std::move(real_slots));
    }
    return unpack_layernorm_slots(decoded_slots, config);
}

void validate_config(const EustonLayerNormConfig& config) {
    if (config.sequence_length != 64 &&
        config.sequence_length != 128 &&
        config.sequence_length != 256) {
        throw std::invalid_argument(
            "Euston LayerNorm currently supports sequence length 64, 128, or 256");
    }
    if (config.hidden_size != 768 && config.hidden_size != 1024) {
        throw std::invalid_argument(
            "Euston LayerNorm currently targets hidden_size=768 or 1024");
    }
    if (config.poly_modulus_degree != 16384 &&
        config.poly_modulus_degree != 32768) {
        throw std::invalid_argument(
            "Euston LayerNorm requires CKKS N=16384 or N=32768");
    }
    const std::size_t block_size = feature_block_size(config);
    if (block_size == 0 || config.hidden_size % block_size != 0 ||
        !is_power_of_two(block_size)) {
        throw std::invalid_argument(
            "LayerNorm feature block size must be a power-of-two divisor of hidden_size");
    }
    if (groups_per_ciphertext(config) == 0 ||
        groups_per_ciphertext(config) * block_size !=
            config.poly_modulus_degree / 2) {
        throw std::invalid_argument(
            "LayerNorm feature block must fill the slot rows exactly");
    }
    if (config.he_threads <= 0 || config.mpc_threads <= 0) {
        throw std::invalid_argument("LayerNorm thread counts must be positive");
    }
    if (config.variance_magnify <= 0.0 || config.calibration_sum_sq < 0.0 ||
        config.epsilon < 0.0 ||
        config.inverse_bound <= 0.0 ||
        config.inverse_iters < 0 ||
        (config.sqrt_poly_degree != 2 && config.sqrt_poly_degree != 3) ||
        config.inverse_product_min_gate < 0.0 ||
        config.inverse_product_min_gate > 1.0) {
        throw std::invalid_argument("invalid Euston LayerNorm approximation parameter");
    }
    if (config.sqrt_domain_preferred_min >=
            config.sqrt_domain_preferred_max ||
        config.sqrt_domain_hard_min >= config.sqrt_domain_hard_max) {
        throw std::invalid_argument("invalid LayerNorm sqrt approximation domain");
    }
    if (config.enforce_sqrt_domain &&
        (config.sqrt_domain_hard_min <= -1.0 ||
         config.sqrt_domain_hard_max <= config.sqrt_domain_hard_min)) {
        throw std::invalid_argument(
            "LayerNorm hard sqrt domain must stay inside sqrt(1+x)");
    }
    if (!config.gamma.empty() && config.gamma.size() != config.hidden_size) {
        throw std::invalid_argument("LayerNorm gamma size mismatch");
    }
    if (!config.beta.empty() && config.beta.size() != config.hidden_size) {
        throw std::invalid_argument("LayerNorm beta size mismatch");
    }
}

void validate_matrix_shape(const HostMatrix& matrix,
                           std::size_t rows,
                           std::size_t cols,
                           const char* label) {
    if (ckks_matrix::row_count(matrix) != rows ||
        ckks_matrix::col_count(matrix) != cols) {
        throw std::invalid_argument(std::string(label) + " shape mismatch");
    }
}

void validate_mpc_shares(const linear::MpcMatrixShares& shares,
                         const EustonLayerNormConfig& config) {
    validate_matrix_shape(shares.p0, config.hidden_size,
                          config.sequence_length, "LayerNorm p0");
    validate_matrix_shape(shares.p1, config.hidden_size,
                          config.sequence_length, "LayerNorm p1");
}

double sqrt_one_plus_plain_approx(double x,
                                  const EustonLayerNormConfig& config) {
    const double x2 = x * x;
    double result = 1.0 + 0.5 * x - 0.125 * x2;
    if (config.sqrt_poly_degree >= 3) {
        result += 0.0625 * x2 * x;
    }
    return result;
}

double inverse_euston_plain_approx(double x,
                                   const EustonLayerNormConfig& config) {
    const double scaled = x / config.inverse_bound;
    double y = 1.0 - scaled;
    double result = 1.0 + y;
    for (int i = 0; i < config.inverse_iters; ++i) {
        y *= y;
        result *= (1.0 + y);
    }
    return result / config.inverse_bound;
}

void validate_runtime_context_matches_config(
    const EustonLayerNormConfig& config,
    const ckks_matrix::GpuCkksBackend& runtime_context) {
    const ckks_matrix::GpuBackendParmsId parms_id =
        runtime_context.first_parms_id();
    const ckks_matrix::GpuCkksLevelInfo level =
        runtime_context.level_info(parms_id);
    if (level.poly_modulus_degree != config.poly_modulus_degree) {
        throw std::invalid_argument(
            "Euston LayerNorm GPU runtime poly_modulus_degree mismatch");
    }
    if (config.coeff_modulus_bits.size() < 2 ||
        level.coeff_moduli.size() + 1 != config.coeff_modulus_bits.size()) {
        throw std::invalid_argument(
            "Euston LayerNorm GPU runtime modulus count mismatch");
    }
    for (std::size_t i = 0; i < level.coeff_moduli.size(); ++i) {
        if (two_party::modulus_bit_length(level.coeff_moduli[i]) !=
            config.coeff_modulus_bits[i]) {
            throw std::invalid_argument(
                "Euston LayerNorm GPU runtime coeff_modulus_bits mismatch");
        }
    }
    if (!runtime_context.has_secret_key()) {
        throw std::invalid_argument(
            "Euston LayerNorm no-SEAL runtime needs a Chameleon-owned secret key");
    }
}

std::vector<std::vector<double>> pack_layernorm_slots(
    const HostMatrix& matrix,
    const EustonLayerNormConfig& config) {
    validate_matrix_shape(matrix, config.hidden_size, config.sequence_length,
                          "LayerNorm packed matrix");
    const std::size_t slots = config.poly_modulus_degree / 2;
    const std::size_t groups_per_ct = groups_per_ciphertext(config);
    const std::size_t block_size = feature_block_size(config);
    const std::size_t blocks = feature_block_count(config);
    const std::size_t cts = slot_ciphertext_count(config);
    std::vector<std::vector<double>> packed(
        cts, std::vector<double>(slots, 0.0));

    for (std::size_t token = 0; token < config.sequence_length; ++token) {
        const std::size_t token_block = token / groups_per_ct;
        const std::size_t group_offset = token % groups_per_ct;
        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            const std::size_t feature_block = feature / block_size;
            const std::size_t local_feature = feature % block_size;
            const std::size_t ct_index =
                token_block * blocks + feature_block;
            const std::size_t slot =
                local_feature * groups_per_ct + group_offset;
            packed[ct_index][slot] = matrix[feature][token];
        }
    }
    return packed;
}

HostMatrix unpack_layernorm_slots(
    const std::vector<std::vector<double>>& decoded,
    const EustonLayerNormConfig& config) {
    if (decoded.size() != slot_ciphertext_count(config)) {
        throw std::invalid_argument("LayerNorm decoded slot batch mismatch");
    }
    const std::size_t slots = config.poly_modulus_degree / 2;
    const std::size_t groups_per_ct = groups_per_ciphertext(config);
    const std::size_t block_size = feature_block_size(config);
    const std::size_t blocks = feature_block_count(config);
    for (const auto& ct_slots : decoded) {
        if (ct_slots.size() != slots) {
            throw std::invalid_argument("LayerNorm decoded slot vector mismatch");
        }
    }

    HostMatrix out(config.hidden_size,
                   std::vector<double>(config.sequence_length, 0.0));
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
        const std::size_t token_block = token / groups_per_ct;
        const std::size_t group_offset = token % groups_per_ct;
        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            const std::size_t feature_block = feature / block_size;
            const std::size_t local_feature = feature % block_size;
            const std::size_t ct_index =
                token_block * blocks + feature_block;
            const std::size_t slot =
                local_feature * groups_per_ct + group_offset;
            out[feature][token] = decoded[ct_index][slot];
        }
    }
    return out;
}

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double sample_mask(std::uint64_t& state) {
    const std::uint64_t bits = splitmix64(state);
    const int centered = static_cast<int>(bits % 2000001ULL) - 1000000;
    return static_cast<double>(centered) / 1000000.0;
}

ckks_matrix::GpuPackedRlweCiphertexts encrypt_slot_vectors_from_shares_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const std::vector<std::vector<double>>& p0_slots,
    const std::vector<std::vector<double>>& p1_slots,
    double scale,
    EustonLayerNormStage& stage) {
    const two_party::GpuSlotRlweBridgeResult bridged =
        two_party::gpu_slot_rlwe_encrypt_shares(
            runtime_context, p0_slots, p1_slots, scale);
    stage.online_comm_bytes += bridged.profile.online_comm_bytes;
    stage.online_ms += bridged.profile.online_ms;
    return bridged.ciphertexts;
}

linear::MpcMatrixShares slot_rlwe_to_mpc_shares_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const EustonLayerNormConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    EustonLayerNormStage& stage) {
    const two_party::GpuSlotMpcShares slot_shares =
        two_party::gpu_slot_rlwe_to_mpc_slots(
            runtime_context, ciphertexts, slot_ciphertext_count(config),
            config.mask_seed);
    linear::MpcMatrixShares shares;
    shares.p0 = unpack_layernorm_slots(slot_shares.p0_slots, config);
    shares.p1 = unpack_layernorm_slots(slot_shares.p1_slots, config);
    stage.online_comm_bytes += slot_shares.profile.online_comm_bytes;
    stage.online_ms += slot_shares.profile.online_ms;
    return shares;
}

void multiply_const_scale_one_gpu_inplace(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    double constant) {
    const ckks_matrix::GpuCkksPlaintext plain =
        no_seal_eval::encode_constant_slots(
            runtime_context, ciphertexts.parms_id, constant, 1.0);
    ciphertexts = no_seal_eval::multiply_plain_ntt(
        runtime_context, ciphertexts, plain);
}

void compensate_rescale_to_target_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    ckks_matrix::GpuPackedRlweCiphertexts& rescaled,
    ckks_matrix::GpuBackendParmsId input_parms_id,
    double lhs_scale,
    double rhs_scale,
    double target_scale) {
    const auto input_level = runtime_context.level_info(input_parms_id);
    if (input_level.coeff_moduli.empty()) {
        throw std::invalid_argument(
            "LayerNorm rescale compensation saw an empty modulus chain");
    }
    const double dropped_modulus =
        static_cast<double>(input_level.coeff_moduli.back());
    const double actual_scale = lhs_scale * rhs_scale / dropped_modulus;
    if (!(actual_scale > 0.0) || !std::isfinite(actual_scale)) {
        throw std::invalid_argument("invalid LayerNorm rescale actual scale");
    }
    const double correction = target_scale / actual_scale;
    if (std::abs(correction - 1.0) > 1e-12) {
        multiply_const_scale_one_gpu_inplace(
            runtime_context, rescaled, correction);
    }
    no_seal_eval::set_scale(rescaled, target_scale);
}

ckks_matrix::GpuPackedRlweCiphertexts multiply_const_to_metadata_scale_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    double coefficient,
    double output_scale) {
    const double encoded_scalar =
        coefficient * output_scale / ciphertexts.scale;
    ckks_matrix::GpuPackedRlweCiphertexts output =
        no_seal_eval::multiply_plain_ntt(
            runtime_context, ciphertexts,
            no_seal_eval::encode_constant_slots(
                runtime_context, ciphertexts.parms_id,
                encoded_scalar, 1.0));
    no_seal_eval::set_scale(output, output_scale);
    return output;
}

ckks_matrix::GpuPackedRlweCiphertexts multiply_const_rescale_to_target_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    double constant,
    double target_scale) {
    const ckks_matrix::GpuCkksLevelInfo level =
        runtime_context.level_info(ciphertexts.parms_id);
    if (level.coeff_moduli.empty()) {
        throw std::invalid_argument(
            "LayerNorm constant multiply saw an empty modulus chain");
    }
    const double plain_scale =
        target_scale *
        static_cast<double>(level.coeff_moduli.back()) /
        ciphertexts.scale;
    return no_seal_eval::multiply_const_rescale(
        runtime_context, ciphertexts, constant, plain_scale, target_scale,
        true);
}

ckks_matrix::GpuPackedRlweCiphertexts sum_by_hidden_rotations_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const EustonLayerNormConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& input) {
    return no_seal_eval::rotate_add_sums(
        runtime_context, input, euston_layernorm_rotation_steps(config),
        evaluation_keys);
}

ckks_matrix::GpuPackedRlweCiphertexts replicate_feature_block_totals_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const EustonLayerNormConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& partial_sums) {
    const std::size_t blocks = feature_block_count(config);
    if (blocks <= 1) {
        return no_seal_eval::clone(partial_sums);
    }
    if (partial_sums.ciphertexts.size() != slot_ciphertext_count(config)) {
        throw std::invalid_argument(
            "LayerNorm GPU feature-block sum count mismatch");
    }

    ckks_matrix::GpuPackedRlweCiphertexts totals;
    totals.parms_id = partial_sums.parms_id;
    totals.scale = partial_sums.scale;
    totals.ciphertexts.reserve(partial_sums.ciphertexts.size());
    for (std::size_t token_block = 0;
         token_block < partial_sums.ciphertexts.size() / blocks;
         ++token_block) {
        const std::size_t base = token_block * blocks;
        auto total = no_seal_eval::select(partial_sums, base);
        for (std::size_t block = 1; block < blocks; ++block) {
            auto addend = no_seal_eval::select(partial_sums, base + block);
            total = no_seal_eval::add_level_match(
                runtime_context, total, addend);
        }
        for (std::size_t block = 0; block < blocks; ++block) {
            auto cloned = no_seal_eval::clone(total);
            totals.ciphertexts.push_back(cloned.ciphertexts.front());
        }
    }
    return totals;
}

ckks_matrix::GpuPackedRlweCiphertexts center_columns_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const EustonLayerNormConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& input,
    EustonLayerNormStage& stage) {
    transformer_ckks::runtime::ScopedNvtxRange range(
        "LayerNorm.HE center");
    const auto start = Clock::now();
    auto sums = sum_by_hidden_rotations_gpu(
        runtime_context, evaluation_keys, config, input);
    sums = replicate_feature_block_totals_gpu(
        runtime_context, config, sums);

    auto centered = no_seal_eval::multiply_plain_ntt(
        runtime_context, input,
        no_seal_eval::encode_constant_slots(
            runtime_context, input.parms_id,
            static_cast<double>(config.hidden_size), 1.0));
    no_seal_eval::set_scale(centered, input_ckks_scale(config));
    no_seal_eval::set_scale(sums, input_ckks_scale(config));
    centered = no_seal_eval::sub_level_match(
        runtime_context, centered, sums);
    no_seal_eval::set_scale(centered, ckks_scale(config));
    stage.online_ms = elapsed_ms(start);
    return centered;
}

ckks_matrix::GpuPackedRlweCiphertexts square_sum_columns_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const EustonLayerNormConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& centered,
    EustonLayerNormStage& stage) {
    transformer_ckks::runtime::ScopedNvtxRange range(
        "LayerNorm.HE square + sum");
    const auto start = Clock::now();
    auto square_input = centered;
    const ckks_matrix::GpuCkksLevelInfo level =
        runtime_context.level_info(square_input.parms_id);
    if (static_cast<double>(level.coeff_moduli.back()) >
        4.0 * ckks_scale(config)) {
        square_input = no_seal_eval::mod_switch_to(
            runtime_context, square_input,
            runtime_context.next_parms_id(square_input.parms_id));
    }
    auto squares = no_seal_eval::square_rescale(
        runtime_context, square_input, evaluation_keys, ckks_scale(config),
        true);
    auto sums = sum_by_hidden_rotations_gpu(
        runtime_context, evaluation_keys, config, squares);
    sums = replicate_feature_block_totals_gpu(
        runtime_context, config, sums);
    stage.online_ms = elapsed_ms(start);
    return sums;
}

ckks_matrix::GpuPackedRlweCiphertexts sqrt_one_plus_approx_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const EustonLayerNormConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& x,
    double target_scale) {
    if (config.use_euston_scale_metadata_tricks &&
        config.sqrt_poly_degree < 3) {
        const double sum_scale = 2.0 * x.scale;
        const auto x2 = no_seal_eval::square_rescale(
            runtime_context, x, evaluation_keys, target_scale, false);
        auto x2_term = multiply_const_to_metadata_scale_gpu(
            runtime_context, x2, -0.125, sum_scale);

        auto half_x = no_seal_eval::mod_switch_to(
            runtime_context, x, x2.parms_id);
        half_x = multiply_const_to_metadata_scale_gpu(
            runtime_context, half_x, 0.5, sum_scale);

        no_seal_eval::add_const_inplace(
            runtime_context, half_x, 1.0, half_x.scale);
        auto result = no_seal_eval::add(runtime_context, half_x, x2_term);
        return result;
    }

    auto x2 = no_seal_eval::square_rescale(
        runtime_context, x, evaluation_keys, target_scale, true);
    compensate_rescale_to_target_gpu(
        runtime_context, x2, x.parms_id, x.scale, x.scale, target_scale);
    debug_print_gpu_slots(runtime_context, "sqrt_x2", x2);
    auto x2_scaled = multiply_const_rescale_to_target_gpu(
        runtime_context, x2, -1.0 / 8.0, target_scale);
    debug_print_gpu_slots(runtime_context, "sqrt_x2_term", x2_scaled);
    auto half_x = multiply_const_rescale_to_target_gpu(
        runtime_context, x, 0.5, target_scale);
    debug_print_gpu_slots(runtime_context, "sqrt_half_x", half_x);
    half_x = no_seal_eval::mod_switch_to(
        runtime_context, half_x, x2_scaled.parms_id);
    no_seal_eval::set_scale(half_x, target_scale);
    no_seal_eval::add_const_inplace(
        runtime_context, half_x, 1.0, half_x.scale);
    no_seal_eval::set_scale(x2_scaled, half_x.scale);
    half_x = no_seal_eval::add(runtime_context, half_x, x2_scaled);
    no_seal_eval::set_scale(half_x, target_scale);
    if (config.sqrt_poly_degree >= 3) {
        auto x3 = no_seal_eval::multiply_rescale(
            runtime_context, x, x2, evaluation_keys, target_scale, true);
        compensate_rescale_to_target_gpu(
            runtime_context, x3, x2.parms_id, x.scale, x2.scale,
            target_scale);
        debug_print_gpu_slots(runtime_context, "sqrt_x3", x3);
        auto x3_scaled = multiply_const_rescale_to_target_gpu(
            runtime_context, x3, 1.0 / 16.0, target_scale);
        debug_print_gpu_slots(runtime_context, "sqrt_x3_term", x3_scaled);
        half_x = no_seal_eval::mod_switch_to(
            runtime_context, half_x, x3_scaled.parms_id);
        no_seal_eval::set_scale(half_x, x3_scaled.scale);
        half_x = no_seal_eval::add(runtime_context, half_x, x3_scaled);
        no_seal_eval::set_scale(half_x, target_scale);
    }
    return half_x;
}

ckks_matrix::GpuPackedRlweCiphertexts sqrt_denominator_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const EustonLayerNormConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& square_sums,
    EustonLayerNormStage& stage) {
    transformer_ckks::runtime::ScopedNvtxRange range(
        "LayerNorm.HE sqrt");
    const auto start = Clock::now();
    const double target_scale = ckks_scale(config);
    auto normalized = no_seal_eval::clone(square_sums);
    const double variance_magnify = effective_variance_magnify(config);
    const bool metadata_magnify =
        config.use_euston_scale_metadata_tricks && variance_magnify >= 1.0;
    const double epsilon_sum =
        static_cast<double>(config.hidden_size) * config.epsilon;
    if (epsilon_sum != 0.0) {
        no_seal_eval::add_const_inplace(
            runtime_context, normalized, epsilon_sum, normalized.scale);
    }
    if (metadata_magnify) {
        no_seal_eval::set_scale(
            normalized, normalized.scale * variance_magnify);
    } else {
        const double desired_scale = target_scale;
        const double raw_factor =
            desired_scale / (normalized.scale * variance_magnify);
        multiply_const_scale_one_gpu_inplace(
            runtime_context, normalized, raw_factor);
        no_seal_eval::set_scale(normalized, desired_scale);
    }
    no_seal_eval::add_const_inplace(
        runtime_context, normalized, -1.0, normalized.scale);
    if (metadata_magnify && config.sqrt_poly_degree >= 3) {
        normalized = multiply_const_rescale_to_target_gpu(
            runtime_context, normalized, 1.0, target_scale);
    }
    debug_print_gpu_slots(runtime_context, "sqrt_input", normalized);
    auto roots = sqrt_one_plus_approx_gpu(
        runtime_context, evaluation_keys, config, normalized, target_scale);
    const double inverse_input_scale =
        target_scale *
        (config.sqrt_poly_degree >= 3
             ? std::min(variance_magnify, 3.0)
             : variance_magnify);
    const double raise_threshold =
        config.sqrt_poly_degree >= 3 ? inverse_input_scale
                                     : inverse_input_scale / 4.0;
    if (roots.scale < raise_threshold) {
        const double raw_factor = inverse_input_scale / roots.scale;
        multiply_const_scale_one_gpu_inplace(
            runtime_context, roots, raw_factor);
        no_seal_eval::set_scale(roots, inverse_input_scale);
    }
    stage.online_ms = elapsed_ms(start);
    return roots;
}

ckks_matrix::GpuPackedRlweCiphertexts inverse_denominator_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const EustonLayerNormConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& roots,
    EustonLayerNormStage& stage) {
    transformer_ckks::runtime::ScopedNvtxRange range(
        "LayerNorm.HE inverse");
    const auto start = Clock::now();
    auto x = no_seal_eval::clone(roots);
    no_seal_eval::set_scale(x, x.scale * config.inverse_bound);

    auto y = no_seal_eval::clone(x);
    no_seal_eval::sub_const_inplace(
        runtime_context, y, 1.0, y.scale);
    no_seal_eval::negate_inplace(runtime_context, y);

    auto tmp = no_seal_eval::clone(y);
    no_seal_eval::add_const_inplace(
        runtime_context, tmp, 1.0, y.scale);
    auto res = no_seal_eval::clone(tmp);
    for (int i = 0; i < config.inverse_iters; ++i) {
        y = no_seal_eval::square_rescale(
            runtime_context, y, evaluation_keys, 1.0, false);
        tmp = no_seal_eval::clone(y);
        no_seal_eval::add_const_inplace(
            runtime_context, tmp, 1.0, y.scale);
        res = no_seal_eval::mod_switch_to(
            runtime_context, res, tmp.parms_id);
        res = no_seal_eval::multiply_rescale(
            runtime_context, res, tmp, evaluation_keys, 1.0, false);
    }
    no_seal_eval::set_scale(res, res.scale * config.inverse_bound);
    stage.online_ms = elapsed_ms(start);
    return res;
}

void normalize_gpu_inplace(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const EustonLayerNormConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& inverses,
    ckks_matrix::GpuPackedRlweCiphertexts& centered,
    EustonLayerNormStage& stage) {
    transformer_ckks::runtime::ScopedNvtxRange range(
        "LayerNorm.HE normalize");
    const auto start = Clock::now();
    const double target_scale = ckks_scale(config);
    const double variance_magnify = effective_variance_magnify(config);
    const double final_factor =
        std::sqrt(static_cast<double>(config.hidden_size) /
                  variance_magnify);
    if (std::abs(final_factor - 1.0) > 1e-12) {
        centered = multiply_const_rescale_to_target_gpu(
            runtime_context, centered, final_factor, target_scale);
    }
    centered = no_seal_eval::multiply_rescale(
        runtime_context, centered, inverses, evaluation_keys, 1.0, false);
    stage.online_ms = elapsed_ms(start);
}

void apply_public_affine_inplace(linear::MpcMatrixShares& shares,
                                 const EustonLayerNormConfig& config) {
    if (config.gamma.empty() && config.beta.empty()) {
        return;
    }
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    const two_party::TwoPartyRuntime* runtime = two_party::active_runtime();
    const bool add_public_beta =
        runtime == nullptr || !runtime->enabled() || runtime->is_alice();
    for (std::size_t feature = 0; feature < rows; ++feature) {
        const double gamma =
            config.gamma.empty() ? 1.0 : config.gamma[feature];
        const double beta =
            config.beta.empty() ? 0.0 : config.beta[feature];
        for (std::size_t token = 0; token < cols; ++token) {
            shares.p0[feature][token] =
                gamma * shares.p0[feature][token] +
                (add_public_beta ? beta : 0.0);
            shares.p1[feature][token] =
                gamma * shares.p1[feature][token];
        }
    }
}

void populate_layernorm_result_shape(const EustonLayerNormConfig& config,
                                     EustonLayerNormResult& result) {
    result.slot_ciphertexts = slot_ciphertext_count(config);
    result.slot_transfer_ciphertexts = (result.slot_ciphertexts + 1) / 2;
    result.groups_per_ciphertext = groups_per_ciphertext(config);
    result.rotations_per_sum = euston_layernorm_rotation_steps(config).size();
    result.total_rotations =
        2 * result.slot_ciphertexts * result.rotations_per_sum;
}

}  // namespace

std::vector<int> euston_layernorm_rotation_steps(
    const EustonLayerNormConfig& config) {
    validate_config(config);
    return layernorm_rotation_steps_impl(config);
}

EustonLayerNormConfig bert_large_128_euston_layernorm_config() {
    EustonLayerNormConfig config;
    config.sequence_length = 128;
    return config;
}

EustonLayerNormConfig bert_large_256_euston_layernorm_config() {
    EustonLayerNormConfig config;
    config.sequence_length = 256;
    return config;
}

EustonLayerNormConfig gpt2_64_euston_layernorm_config() {
    EustonLayerNormConfig config;
    config.sequence_length = 64;
    config.hidden_size = 768;
    return config;
}

EustonLayerNormConfig bert_base_128_euston_layernorm_config() {
    EustonLayerNormConfig config;
    config.sequence_length = 128;
    config.hidden_size = 768;
    return config;
}

std::vector<std::uint32_t> euston_layernorm_galois_elts(
    const EustonLayerNormConfig& config) {
    validate_config(config);
    std::vector<std::uint32_t> elts;
    for (const int step : euston_layernorm_rotation_steps(config)) {
        elts.push_back(no_seal_eval::galois_elt_from_step(
            config.poly_modulus_degree, 3, step));
    }
    std::sort(elts.begin(), elts.end());
    elts.erase(std::unique(elts.begin(), elts.end()), elts.end());
    return elts;
}

EustonLayerNormResult run_euston_layernorm(
    const EustonLayerNormConfig& config,
    const EustonLayerNormRuntimeContext& runtime_context,
    const EustonLayerNormKeyBundle& key_bundle,
    const linear::MpcMatrixShares& input_transposed_shares) {
    validate_config(config);
    validate_mpc_shares(input_transposed_shares, config);
    validate_runtime_context_matches_config(config, runtime_context);
    transformer_ckks::runtime::ScopedNvtxRange total_range("LayerNorm");

    const auto total_start = Clock::now();
    EustonLayerNormResult result;
    populate_layernorm_result_shape(config, result);

    ckks_matrix::GpuPackedRlweCiphertexts input_ciphertexts;
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "LayerNorm.MPC-to-slot-RLWE");
        const std::vector<std::vector<double>> p0_slots =
            pack_layernorm_slots(input_transposed_shares.p0, config);
        const std::vector<std::vector<double>> p1_slots =
            pack_layernorm_slots(input_transposed_shares.p1, config);
        input_ciphertexts =
            encrypt_slot_vectors_from_shares_gpu(
                runtime_context, p0_slots, p1_slots,
                input_ckks_scale(config), result.mpc_to_slot_rlwe);
    }
    const bool active_alice =
        two_party::active_runtime() &&
        two_party::active_runtime()->is_alice();
    if (!active_alice &&
        input_ciphertexts.ciphertexts.size() != result.slot_ciphertexts) {
        throw std::runtime_error(
            "LayerNorm no-SEAL MPC-to-slot-RLWE produced the wrong count");
    }
    if (active_alice) {
        ckks_matrix::GpuPackedRlweCiphertexts empty_ciphertexts;
        {
            transformer_ckks::runtime::ScopedNvtxRange range(
                "LayerNorm.slot-RLWE-to-MPC");
            result.normalized_mpc = slot_rlwe_to_mpc_shares_gpu(
                runtime_context, config, empty_ciphertexts,
                result.slot_rlwe_to_mpc);
        }
        apply_public_affine_inplace(result.normalized_mpc, config);
        result.normalized = open_layernorm_shares(result.normalized_mpc);
        result.total_ms = elapsed_ms(total_start);
        return result;
    }
    debug_print_gpu_slots(runtime_context, "input", input_ciphertexts);
    HostMatrix diagnostic_input;
    if (config.collect_diagnostics) {
        diagnostic_input = decode_layernorm_ciphertexts(
            runtime_context, config, input_ciphertexts);
    }

    ckks_matrix::GpuPackedRlweCiphertexts centered_ciphertexts =
        center_columns_gpu(runtime_context, key_bundle.evaluation_keys,
                           config, input_ciphertexts, result.he_center);
    debug_print_gpu_slots(runtime_context, "centered", centered_ciphertexts);
    if (config.collect_diagnostics) {
        result.diagnostics.available = true;
        result.diagnostics.centered = decode_layernorm_ciphertexts(
            runtime_context, config, centered_ciphertexts);
        result.diagnostics.mean = subtract_matrices(
            diagnostic_input, result.diagnostics.centered, config);
    }
    const ckks_matrix::GpuPackedRlweCiphertexts square_sums =
        square_sum_columns_gpu(runtime_context, key_bundle.evaluation_keys,
                               config, centered_ciphertexts,
                               result.he_square_sum);
    debug_print_gpu_slots(runtime_context, "square_sums", square_sums);
    if (config.collect_diagnostics) {
        result.diagnostics.sum_sq = decode_layernorm_ciphertexts(
            runtime_context, config, square_sums);
    }
    const ckks_matrix::GpuPackedRlweCiphertexts roots =
        sqrt_denominator_gpu(runtime_context, key_bundle.evaluation_keys,
                             config, square_sums, result.he_sqrt);
    debug_print_gpu_slots(runtime_context, "roots", roots);
    if (config.collect_diagnostics) {
        result.diagnostics.sqrt_normalized_sum =
            decode_layernorm_ciphertexts(runtime_context, config, roots);
    }
    const ckks_matrix::GpuPackedRlweCiphertexts inverses =
        inverse_denominator_gpu(runtime_context, key_bundle.evaluation_keys,
                                config, roots, result.he_inverse);
    debug_print_gpu_slots(runtime_context, "inverses", inverses);
    if (config.collect_diagnostics) {
        result.diagnostics.inverse_sqrt_normalized_sum =
            decode_layernorm_ciphertexts(runtime_context, config, inverses);
    }
    normalize_gpu_inplace(runtime_context, key_bundle.evaluation_keys,
                          config, inverses, centered_ciphertexts,
                          result.he_normalize);
    debug_print_gpu_slots(runtime_context, "normalized", centered_ciphertexts);
    if (config.collect_diagnostics) {
        result.diagnostics.normalized_pre_affine =
            decode_layernorm_ciphertexts(
                runtime_context, config, centered_ciphertexts);
    }

    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "LayerNorm.slot-RLWE-to-MPC");
        result.normalized_mpc = slot_rlwe_to_mpc_shares_gpu(
            runtime_context, config, centered_ciphertexts,
            result.slot_rlwe_to_mpc);
    }
    apply_public_affine_inplace(result.normalized_mpc, config);
    result.normalized = open_layernorm_shares(result.normalized_mpc);
    if (config.collect_diagnostics) {
        result.diagnostics.normalized = result.normalized;
    }
    result.total_ms = elapsed_ms(total_start);
    return result;
}

linear::HostMatrix open_layernorm_shares(
    const linear::MpcMatrixShares& shares) {
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    validate_matrix_shape(shares.p1, rows, cols, "LayerNorm p1");
    HostMatrix opened = shares.p0;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            opened[row][col] += shares.p1[row][col];
        }
    }
    return opened;
}

linear::HostMatrix reference_euston_layernorm(
    const linear::HostMatrix& input_transposed,
    const EustonLayerNormConfig& config) {
    validate_config(config);
    validate_matrix_shape(input_transposed, config.hidden_size,
                          config.sequence_length, "LayerNorm reference input");
    HostMatrix output(config.hidden_size,
                      std::vector<double>(config.sequence_length, 0.0));
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
        double mean = 0.0;
        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            mean += input_transposed[feature][token];
        }
        mean /= static_cast<double>(config.hidden_size);

        double sum_sq = 0.0;
        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            const double centered = input_transposed[feature][token] - mean;
            sum_sq += centered * centered;
        }
        const double denom =
            std::sqrt(sum_sq / static_cast<double>(config.hidden_size) +
                      config.epsilon);
        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            const double gamma =
                config.gamma.empty() ? 1.0 : config.gamma[feature];
            const double beta =
                config.beta.empty() ? 0.0 : config.beta[feature];
            output[feature][token] =
                gamma * (input_transposed[feature][token] - mean) / denom + beta;
        }
    }
    return output;
}

EustonLayerNormDiagnostics reference_euston_layernorm_diagnostics(
    const linear::HostMatrix& input_transposed,
    const EustonLayerNormConfig& config) {
    validate_config(config);
    validate_matrix_shape(input_transposed, config.hidden_size,
                          config.sequence_length,
                          "LayerNorm diagnostics reference input");
    EustonLayerNormDiagnostics diagnostics;
    diagnostics.available = true;
    diagnostics.mean = make_matrix_like(config);
    diagnostics.centered = make_matrix_like(config);
    diagnostics.sum_sq = make_matrix_like(config);
    diagnostics.sqrt_normalized_sum = make_matrix_like(config);
    diagnostics.inverse_sqrt_normalized_sum = make_matrix_like(config);
    diagnostics.normalized_pre_affine = make_matrix_like(config);
    diagnostics.normalized = make_matrix_like(config);

    const double variance_magnify = effective_variance_magnify(config);
    const double final_factor =
        std::sqrt(static_cast<double>(config.hidden_size) /
                  variance_magnify);
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
        double mean = 0.0;
        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            mean += input_transposed[feature][token];
        }
        mean /= static_cast<double>(config.hidden_size);

        double sum_sq = 0.0;
        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            const double centered = input_transposed[feature][token] - mean;
            sum_sq += centered * centered;
        }

        const double normalized_sum =
            (sum_sq + static_cast<double>(config.hidden_size) * config.epsilon) /
                variance_magnify - 1.0;
        const double root = sqrt_one_plus_plain_approx(normalized_sum, config);
        const double inverse = inverse_euston_plain_approx(root, config);

        for (std::size_t feature = 0; feature < config.hidden_size; ++feature) {
            const double centered = input_transposed[feature][token] - mean;
            const double pre_affine = centered * final_factor * inverse;
            const double gamma =
                config.gamma.empty() ? 1.0 : config.gamma[feature];
            const double beta =
                config.beta.empty() ? 0.0 : config.beta[feature];
            diagnostics.mean[feature][token] = mean;
            diagnostics.centered[feature][token] = centered;
            diagnostics.sum_sq[feature][token] = sum_sq;
            diagnostics.sqrt_normalized_sum[feature][token] = root;
            diagnostics.inverse_sqrt_normalized_sum[feature][token] = inverse;
            diagnostics.normalized_pre_affine[feature][token] = pre_affine;
            diagnostics.normalized[feature][token] =
                gamma * pre_affine + beta;
        }
    }
    return diagnostics;
}

linear::HostMatrix reference_euston_layernorm_approx(
    const linear::HostMatrix& input_transposed,
    const EustonLayerNormConfig& config) {
    return reference_euston_layernorm_diagnostics(
        input_transposed, config).normalized;
}

EustonLayerNormCalibration calibrate_euston_layernorm(
    const linear::HostMatrix& input_transposed,
    const EustonLayerNormConfig& base_config,
    double max_calibration_sum_sq) {
    validate_config(base_config);
    validate_matrix_shape(input_transposed, base_config.hidden_size,
                          base_config.sequence_length,
                          "LayerNorm calibration input");
    if (max_calibration_sum_sq < 0.0) {
        throw std::invalid_argument(
            "LayerNorm calibration cap must be non-negative");
    }

    double min_sum_sq = std::numeric_limits<double>::infinity();
    double max_sum_sq = 0.0;
    long double total_sum_sq = 0.0L;
    std::vector<double> token_sum_sqs;
    token_sum_sqs.reserve(base_config.sequence_length);
    for (std::size_t token = 0; token < base_config.sequence_length; ++token) {
        double mean = 0.0;
        for (std::size_t feature = 0; feature < base_config.hidden_size;
             ++feature) {
            mean += input_transposed[feature][token];
        }
        mean /= static_cast<double>(base_config.hidden_size);

        double sum_sq = 0.0;
        for (std::size_t feature = 0; feature < base_config.hidden_size;
             ++feature) {
            const double centered = input_transposed[feature][token] - mean;
            sum_sq += centered * centered;
        }
        min_sum_sq = std::min(min_sum_sq, sum_sq);
        max_sum_sq = std::max(max_sum_sq, sum_sq);
        total_sum_sq += sum_sq;
        token_sum_sqs.push_back(sum_sq);
    }
    const double avg_sum_sq = static_cast<double>(
        total_sum_sq /
        static_cast<long double>(base_config.sequence_length));
    const double epsilon_sum =
        static_cast<double>(base_config.hidden_size) * base_config.epsilon;

    std::vector<double> candidate_magnifies;
    auto add_candidate_magnify = [&](double value) {
        if (value <= 0.0 || !std::isfinite(value)) {
            return;
        }
        if (max_calibration_sum_sq > 0.0 &&
            value > max_calibration_sum_sq) {
            return;
        }
        candidate_magnifies.push_back(value);
    };
    if (base_config.use_euston_scale_metadata_tricks) {
        const double upper = std::max({
            64.0, max_sum_sq * 2.0, avg_sum_sq * 4.0,
            base_config.variance_magnify});
        for (double value = 64.0; value <= upper * 1.0001; value *= 2.0) {
            add_candidate_magnify(value);
        }
    } else {
        add_candidate_magnify(min_sum_sq);
        add_candidate_magnify(avg_sum_sq);
        add_candidate_magnify(max_sum_sq);
        add_candidate_magnify(base_config.variance_magnify);
    }
    add_candidate_magnify(effective_variance_magnify(base_config));
    add_candidate_magnify(avg_sum_sq);
    add_candidate_magnify(max_sum_sq);
    auto add_domain_targets = [&](double low, double high) {
        if (low <= -1.0 || high <= low) {
            return;
        }
        add_candidate_magnify((max_sum_sq + epsilon_sum) / (1.0 + high));
        add_candidate_magnify((min_sum_sq + epsilon_sum) / (1.0 + low));
        add_candidate_magnify((avg_sum_sq + epsilon_sum) / 1.0);
        add_candidate_magnify(
            std::sqrt((max_sum_sq + epsilon_sum) *
                      (min_sum_sq + epsilon_sum) /
                      ((1.0 + high) * (1.0 + low))));
    };
    add_domain_targets(base_config.sqrt_domain_preferred_min,
                       base_config.sqrt_domain_preferred_max);
    add_domain_targets(base_config.sqrt_domain_hard_min,
                       base_config.sqrt_domain_hard_max);
    if (candidate_magnifies.empty()) {
        add_candidate_magnify(
            max_calibration_sum_sq > 0.0
                ? max_calibration_sum_sq
                : std::max(avg_sum_sq, base_config.variance_magnify));
    }
    std::sort(candidate_magnifies.begin(), candidate_magnifies.end());
    candidate_magnifies.erase(
        std::unique(candidate_magnifies.begin(), candidate_magnifies.end()),
        candidate_magnifies.end());

    std::vector<double> candidate_inverse_bounds{
        1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0};
    candidate_inverse_bounds.push_back(base_config.inverse_bound);
    std::sort(candidate_inverse_bounds.begin(),
              candidate_inverse_bounds.end());
    candidate_inverse_bounds.erase(
        std::unique(candidate_inverse_bounds.begin(),
                    candidate_inverse_bounds.end()),
        candidate_inverse_bounds.end());

    const HostMatrix exact =
        reference_euston_layernorm(input_transposed, base_config);
    EustonLayerNormCalibration best;
    best.sum_sq_min = min_sum_sq;
    best.sum_sq_avg = avg_sum_sq;
    best.sum_sq_max = max_sum_sq;
    best.inverse_iters = base_config.inverse_iters;
    double best_objective = std::numeric_limits<double>::infinity();

    for (double magnify : candidate_magnifies) {
        for (double inverse_bound : candidate_inverse_bounds) {
            EustonLayerNormConfig candidate = base_config;
            candidate.calibration_sum_sq = magnify;
            candidate.variance_magnify = magnify;
            candidate.inverse_bound = inverse_bound;
            const double effective_magnify =
                effective_variance_magnify(candidate);
            const double domain_min =
                (min_sum_sq + epsilon_sum) / effective_magnify - 1.0;
            const double domain_max =
                (max_sum_sq + epsilon_sum) / effective_magnify - 1.0;
            const double sqrt_input_min = domain_min + 1.0;
            const double sqrt_input_max = domain_max + 1.0;
            const bool in_preferred_domain =
                domain_min >= candidate.sqrt_domain_preferred_min &&
                domain_max <= candidate.sqrt_domain_preferred_max;
            const bool in_hard_domain =
                domain_min >= candidate.sqrt_domain_hard_min &&
                domain_max <= candidate.sqrt_domain_hard_max;
            if (candidate.enforce_sqrt_domain && !in_hard_domain) {
                continue;
            }
            if (sqrt_input_min <= 0.0 || sqrt_input_max >= 2.0) {
                continue;
            }
            double inverse_product_min =
                std::numeric_limits<double>::infinity();
            double inverse_product_max = 0.0;
            long double sqrt_center_sum = 0.0L;
            bool inverse_quality_ok = true;
            for (const double sum_sq : token_sum_sqs) {
                const double sqrt_input =
                    (sum_sq + epsilon_sum) / effective_magnify;
                const double centered_input = sqrt_input - 1.0;
                const double root =
                    sqrt_one_plus_plain_approx(centered_input, candidate);
                const double inverse =
                    inverse_euston_plain_approx(root, candidate);
                const double product = root * inverse;
                if (!std::isfinite(root) || !std::isfinite(inverse) ||
                    !std::isfinite(product) || root <= 0.0 ||
                    root >= candidate.inverse_bound * 2.0 ||
                    product < candidate.inverse_product_min_gate) {
                    inverse_quality_ok = false;
                    break;
                }
                inverse_product_min =
                    std::min(inverse_product_min, product);
                inverse_product_max =
                    std::max(inverse_product_max, product);
                sqrt_center_sum +=
                    static_cast<long double>(centered_input) * centered_input;
            }
            if (!inverse_quality_ok) {
                continue;
            }
            const double sqrt_center_mse = static_cast<double>(
                sqrt_center_sum /
                static_cast<long double>(token_sum_sqs.size()));
            const EustonLayerNormDiagnostics approx_diag =
                reference_euston_layernorm_diagnostics(
                    input_transposed, candidate);
            const HostMatrix& approx = approx_diag.normalized;

            long double squared = 0.0L;
            double max_abs_error = 0.0;
            std::size_t count = 0;
            bool finite = true;
            for (std::size_t feature = 0;
                 feature < candidate.hidden_size; ++feature) {
                for (std::size_t token = 0;
                     token < candidate.sequence_length; ++token) {
                    const double actual = approx[feature][token];
                    const double expected = exact[feature][token];
                    if (!std::isfinite(actual)) {
                        finite = false;
                        break;
                    }
                    const double diff = actual - expected;
                    squared += static_cast<long double>(diff) * diff;
                    max_abs_error =
                        std::max(max_abs_error, std::abs(diff));
                    ++count;
                }
                if (!finite) {
                    break;
                }
            }
            if (!finite || count == 0) {
                continue;
            }
            const double mse = static_cast<double>(
                squared / static_cast<long double>(count));
            const double preferred_penalty = in_preferred_domain ? 0.0 : 1.0;
            const double inverse_product_low =
                std::max(0.0, 1.0 - inverse_product_min);
            const double inverse_product_high =
                std::max(0.0, inverse_product_max - 1.0);
            const double objective =
                mse + 1.0e-6 * max_abs_error * max_abs_error +
                1.0e-3 * sqrt_center_mse +
                1.0e-2 * (inverse_product_low * inverse_product_low +
                           inverse_product_high * inverse_product_high) +
                preferred_penalty;
            if (objective < best_objective) {
                best_objective = objective;
                best.calibration_sum_sq = magnify;
                best.effective_variance_magnify =
                    effective_magnify;
                best.inverse_bound = inverse_bound;
                best.inverse_iters = candidate.inverse_iters;
                best.approx_mse = mse;
                best.approx_max_abs_error = max_abs_error;
                best.sqrt_domain_min = domain_min;
                best.sqrt_domain_max = domain_max;
                best.sqrt_input_min = sqrt_input_min;
                best.sqrt_input_max = sqrt_input_max;
                best.inverse_product_min = inverse_product_min;
                best.inverse_product_max = inverse_product_max;
                best.sqrt_domain_preferred = in_preferred_domain;
            }
        }
    }

    if (!std::isfinite(best_objective)) {
        throw std::runtime_error(
            "LayerNorm calibration failed to find finite parameters");
    }
    return best;
}

}  // namespace transformer_ckks::nolinear
