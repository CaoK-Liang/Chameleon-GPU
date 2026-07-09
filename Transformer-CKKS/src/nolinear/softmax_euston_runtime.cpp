#include "nolinear/softmax_euston.hpp"

#include "nolinear/no_seal_gpu_evaluator.hpp"
#include "runtime/gpu_coefficient_bridge.hpp"
#include "runtime/gpu_slot_bridge.hpp"
#include "runtime/nvtx_range.hpp"
#include "runtime/two_party_runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace transformer_ckks::nolinear {
namespace {

using Clock = std::chrono::steady_clock;
using HostMatrix = linear::HostMatrix;
namespace two_party = transformer_ckks::runtime;

constexpr std::array<double, 8> kCipherExp5EustonCoeffs{
    0.9999176045120705,
    0.9987416303869157,
    0.4953285812872865,
    0.159281595830637,
    0.03551592614263832,
    0.00533666218566905,
    0.00048218432821377466,
    1.9546405829954175e-05};

double cipher_exp_5_euston_plain(
    double x,
    const EustonSoftmaxConfig& config);

double inverse_euston_plain(
    double sum,
    const EustonSoftmaxConfig& config);

double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(
               Clock::now() - start)
        .count();
}

double ckks_scale(const EustonSoftmaxConfig& config) {
    return std::ldexp(1.0, config.scale_bits);
}

bool softmax_debug_scales_enabled() {
    const char* env = std::getenv("HIPPO_SOFTMAX_DEBUG_SCALES");
    return env != nullptr && std::string(env) != "0" &&
           std::string(env) != "false" && std::string(env) != "FALSE";
}

void debug_softmax_scale(
    const char* label,
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts) {
    if (!softmax_debug_scales_enabled()) {
        return;
    }
    const auto level = runtime_context.level_info(ciphertexts.parms_id);
    int total_bits = 0;
    for (const std::uint64_t modulus : level.coeff_moduli) {
        total_bits += two_party::modulus_bit_length(modulus);
    }
    std::cerr << "[softmax-scale] " << label
              << " log2(scale)=" << std::log2(ciphertexts.scale)
              << " towers=" << level.coeff_moduli.size()
              << " total_mod_bits=" << total_bits
              << " cts=" << ciphertexts.ciphertexts.size()
              << '\n';
}

std::size_t softmax_groups(const EustonSoftmaxConfig& config) {
    return config.num_heads * config.sequence_length;
}

std::size_t groups_per_ciphertext(const EustonSoftmaxConfig& config) {
    return config.poly_modulus_degree / (2 * config.sequence_length);
}

std::vector<int> softmax_rotation_steps_impl(const EustonSoftmaxConfig& config) {
    const std::size_t stride = groups_per_ciphertext(config);
    std::vector<int> steps;
    for (std::size_t block = 1; block < config.sequence_length; block <<= 1) {
        steps.push_back(static_cast<int>(block * stride));
    }
    return steps;
}

double public_exp_shift_for_head_unchecked(
    const EustonSoftmaxConfig& config,
    std::size_t head) {
    if (!config.public_exp_shift_by_head_query.empty()) {
        double sum = 0.0;
        for (const double shift :
             config.public_exp_shift_by_head_query.at(head)) {
            sum += shift;
        }
        return sum /
            static_cast<double>(
                config.public_exp_shift_by_head_query.at(head).size());
    }
    return config.public_exp_shift_by_head.empty()
        ? config.public_exp_shift
        : config.public_exp_shift_by_head.at(head);
}

double public_exp_shift_for_query_unchecked(
    const EustonSoftmaxConfig& config,
    std::size_t head,
    std::size_t query) {
    if (!config.public_exp_shift_by_head_query.empty()) {
        return config.public_exp_shift_by_head_query.at(head).at(query);
    }
    return config.public_exp_shift_by_head.empty()
        ? config.public_exp_shift
        : config.public_exp_shift_by_head.at(head);
}

void validate_config(const EustonSoftmaxConfig& config) {
    if (config.sequence_length != 64 && config.sequence_length != 128) {
        throw std::invalid_argument(
            "Euston column-packed softmax currently supports sequence length 64 or 128");
    }
    if (config.num_heads != 12 && config.num_heads != 16) {
        throw std::invalid_argument(
            "Euston column-packed softmax currently targets 12 or 16 heads");
    }
    if (config.poly_modulus_degree < 8192 ||
        (config.poly_modulus_degree & (config.poly_modulus_degree - 1)) != 0) {
        throw std::invalid_argument(
            "Euston Softmax GPU runtime requires power-of-two CKKS N >= 8192");
    }
    if (groups_per_ciphertext(config) == 0 ||
        softmax_groups(config) % groups_per_ciphertext(config) != 0) {
        throw std::invalid_argument(
            "Euston Softmax slot packing requires softmax groups to divide ciphertext capacity");
    }
    if (config.he_threads <= 0 || config.mpc_threads <= 0) {
        throw std::invalid_argument("softmax thread counts must be positive");
    }
    if (!config.public_exp_shift_by_head.empty() &&
        config.public_exp_shift_by_head.size() != config.num_heads) {
        throw std::invalid_argument(
            "softmax public_exp_shift_by_head must be empty or match num_heads");
    }
    if (!config.public_exp_shift_by_head_query.empty()) {
        if (config.public_exp_shift_by_head_query.size() !=
            config.num_heads) {
            throw std::invalid_argument(
                "softmax public_exp_shift_by_head_query must be empty or match num_heads");
        }
        for (const auto& shifts :
             config.public_exp_shift_by_head_query) {
            if (shifts.size() != config.sequence_length) {
                throw std::invalid_argument(
                    "softmax public_exp_shift_by_head_query rows must match sequence_length");
            }
        }
    }
    if (config.inverse_bound <= 0.0 || config.inverse_iters < 0) {
        throw std::invalid_argument(
            "softmax inverse_bound must be positive and inverse_iters non-negative");
    }
    if (config.public_exp_shift_margin < 0.0 ||
        config.row_sum_min_gate < 0.0 ||
        config.row_sum_min_gate > 1.0) {
        throw std::invalid_argument(
            "softmax shift margin must be non-negative and row_sum_min_gate must be in [0, 1]");
    }
    for (const double bound : config.inverse_bound_candidates) {
        if (bound <= 0.0 || !std::isfinite(bound)) {
            throw std::invalid_argument(
                "softmax inverse_bound_candidates must contain positive finite values");
        }
    }
    if (config.exp_range_reduction_power < 0 ||
        config.exp_range_reduction_power > 8 ||
        config.exp_domain_min >= config.exp_domain_max) {
        throw std::invalid_argument(
            "invalid Euston Softmax exp domain/range-reduction parameter");
    }
}

void validate_scores(const std::vector<HostMatrix>& scores,
                     const EustonSoftmaxConfig& config) {
    if (scores.size() != config.num_heads) {
        throw std::invalid_argument("softmax score head count mismatch");
    }
    for (const auto& head : scores) {
        if (head.size() != config.sequence_length ||
            (!head.empty() && head.front().size() != config.sequence_length)) {
            throw std::invalid_argument("softmax score shape mismatch");
        }
    }
}

void validate_score_shares(const linear::MpcScoreShares& shares,
                           const EustonSoftmaxConfig& config) {
    validate_scores(shares.p0, config);
    validate_scores(shares.p1, config);
}

void validate_runtime_context_matches_config(
    const EustonSoftmaxConfig& config,
    const ckks_matrix::GpuCkksBackend& runtime_context) {
    const ckks_matrix::GpuBackendParmsId parms_id =
        runtime_context.first_parms_id();
    const ckks_matrix::GpuCkksLevelInfo level =
        runtime_context.level_info(parms_id);
    if (level.poly_modulus_degree != config.poly_modulus_degree) {
        throw std::invalid_argument(
            "Euston Softmax GPU runtime poly_modulus_degree mismatch");
    }
    if (level.coeff_moduli.size() != config.coeff_modulus_bits.size()) {
        throw std::invalid_argument(
            "Euston Softmax GPU runtime modulus count mismatch");
    }
    for (std::size_t i = 0; i < level.coeff_moduli.size(); ++i) {
        if (two_party::modulus_bit_length(level.coeff_moduli[i]) !=
            config.coeff_modulus_bits[i]) {
            throw std::invalid_argument(
                "Euston Softmax GPU runtime coeff_modulus_bits mismatch");
        }
    }
    if (!runtime_context.has_secret_key()) {
        throw std::invalid_argument(
            "Euston Softmax no-SEAL runtime needs a Hippo-owned secret key");
    }
}

std::vector<std::vector<double>> pack_column_slots(
    const std::vector<HostMatrix>& shifted_scores,
    const EustonSoftmaxConfig& config,
    bool subtract_public_exp_shift) {
    const std::size_t seq = config.sequence_length;
    const std::size_t slots = config.poly_modulus_degree / 2;
    const std::size_t groups_per_ct = groups_per_ciphertext(config);
    const std::size_t cts = softmax_groups(config) / groups_per_ct;
    std::vector<std::vector<double>> packed(
        cts, std::vector<double>(slots, 0.0));

    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < seq; ++query) {
            const double public_exp_shift = subtract_public_exp_shift
                ? public_exp_shift_for_query_unchecked(config, head, query)
                : 0.0;
            const std::size_t group = head * seq + query;
            const std::size_t ct_index = group / groups_per_ct;
            const std::size_t group_offset = group % groups_per_ct;
            for (std::size_t key = 0; key < seq; ++key) {
                const double value = config.transposed_scores
                    ? shifted_scores[head][key][query]
                    : shifted_scores[head][query][key];
                const std::size_t slot = key * groups_per_ct + group_offset;
                packed[ct_index][slot] =
                    config.attention_score_scale * value - public_exp_shift;
            }
        }
    }
    return packed;
}

double score_value(const std::vector<HostMatrix>& scores,
                   const EustonSoftmaxConfig& config,
                   std::size_t head,
                   std::size_t query,
                   std::size_t key) {
    return config.transposed_scores
        ? scores[head][key][query]
        : scores[head][query][key];
}

double output_value(const std::vector<HostMatrix>& values,
                    const EustonSoftmaxConfig& config,
                    std::size_t head,
                    std::size_t query,
                    std::size_t key) {
    return config.transposed_scores
        ? values[head][key][query]
        : values[head][query][key];
}

struct SoftmaxApproxStats {
    double mse = 0.0;
    double mean_abs_error = 0.0;
    double max_abs_error = 0.0;
    double row_sum_min = std::numeric_limits<double>::infinity();
    double row_sum_max = -std::numeric_limits<double>::infinity();
    double exp_sum_min = std::numeric_limits<double>::infinity();
    double exp_sum_max = -std::numeric_limits<double>::infinity();
    double shifted_min = std::numeric_limits<double>::infinity();
    double shifted_max = -std::numeric_limits<double>::infinity();
};

void accumulate_query_approx_stats(
    const std::vector<HostMatrix>& shifted_scores,
    const std::vector<HostMatrix>& exact,
    const EustonSoftmaxConfig& config,
    std::size_t head,
    std::size_t query,
    double public_exp_shift,
    long double& squared,
    long double& absolute,
    std::size_t& count,
    SoftmaxApproxStats& stats) {
    const std::size_t seq = config.sequence_length;
    std::vector<double> exp_values(seq, 0.0);
    double sum = 0.0;
    for (std::size_t key = 0; key < seq; ++key) {
        const double x =
            config.attention_score_scale *
                score_value(shifted_scores, config, head, query, key) -
            public_exp_shift;
        stats.shifted_min = std::min(stats.shifted_min, x);
        stats.shifted_max = std::max(stats.shifted_max, x);
        const double exp_approx = cipher_exp_5_euston_plain(x, config);
        exp_values[key] = exp_approx;
        sum += exp_approx;
    }
    stats.exp_sum_min = std::min(stats.exp_sum_min, sum);
    stats.exp_sum_max = std::max(stats.exp_sum_max, sum);
    const double inverse = inverse_euston_plain(sum, config);
    double row_sum = 0.0;
    for (std::size_t key = 0; key < seq; ++key) {
        const double actual = exp_values[key] * inverse;
        row_sum += actual;
        const double expected =
            output_value(exact, config, head, query, key);
        const double diff = actual - expected;
        const double abs_diff = std::abs(diff);
        squared += static_cast<long double>(diff) * diff;
        absolute += static_cast<long double>(abs_diff);
        ++count;
        stats.max_abs_error = std::max(stats.max_abs_error, abs_diff);
    }
    stats.row_sum_min = std::min(stats.row_sum_min, row_sum);
    stats.row_sum_max = std::max(stats.row_sum_max, row_sum);
}

void accumulate_head_approx_stats(
    const std::vector<HostMatrix>& shifted_scores,
    const std::vector<HostMatrix>& exact,
    const EustonSoftmaxConfig& config,
    std::size_t head,
    long double& squared,
    long double& absolute,
    std::size_t& count,
    SoftmaxApproxStats& stats) {
    const std::size_t seq = config.sequence_length;
    for (std::size_t query = 0; query < seq; ++query) {
        accumulate_query_approx_stats(
            shifted_scores, exact, config, head, query,
            public_exp_shift_for_query_unchecked(config, head, query),
            squared, absolute, count, stats);
    }
}

SoftmaxApproxStats evaluate_approx_stats(
    const std::vector<HostMatrix>& shifted_scores,
    const std::vector<HostMatrix>& exact,
    const EustonSoftmaxConfig& config) {
    SoftmaxApproxStats stats;
    long double squared = 0.0L;
    long double absolute = 0.0L;
    std::size_t count = 0;
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        accumulate_head_approx_stats(
            shifted_scores, exact, config, head, squared, absolute, count,
            stats);
    }
    stats.mse = count == 0
        ? 0.0
        : static_cast<double>(squared / static_cast<long double>(count));
    stats.mean_abs_error = count == 0
        ? 0.0
        : static_cast<double>(absolute / static_cast<long double>(count));
    return stats;
}

double calibration_objective(
    const SoftmaxApproxStats& stats,
    const EustonSoftmaxConfig& config) {
    if (!std::isfinite(stats.mse) ||
        !std::isfinite(stats.mean_abs_error) ||
        !std::isfinite(stats.max_abs_error) ||
        !std::isfinite(stats.row_sum_min) ||
        !std::isfinite(stats.row_sum_max) ||
        stats.exp_sum_min <= 0.0) {
        return std::numeric_limits<double>::infinity();
    }
    const double reduction =
        std::ldexp(1.0, config.exp_range_reduction_power);
    const double reduced_min = stats.shifted_min / reduction;
    const double reduced_max = stats.shifted_max / reduction;
    if (config.enforce_exp_domain &&
        (reduced_min < config.exp_domain_min ||
         reduced_max > config.exp_domain_max)) {
        return std::numeric_limits<double>::infinity();
    }
    if (stats.exp_sum_max >= config.inverse_bound) {
        return std::numeric_limits<double>::infinity();
    }
    if (stats.row_sum_min < config.row_sum_min_gate) {
        return std::numeric_limits<double>::infinity();
    }
    const double exp_low =
        std::max(0.0, config.exp_domain_min - reduced_min);
    const double exp_high =
        std::max(0.0, reduced_max - config.exp_domain_max);
    const double row_low = std::max(0.0, 1.0 - stats.row_sum_min);
    const double row_high = std::max(0.0, stats.row_sum_max - 1.0);
    const double inverse_high =
        std::max(0.0, stats.exp_sum_max / config.inverse_bound - 0.95);
    return stats.mean_abs_error +
        1.0e-2 * stats.mse +
        1.0e-5 * stats.max_abs_error * stats.max_abs_error +
        1.0e-2 * (exp_low * exp_low + exp_high * exp_high) +
        1.0e-1 * (row_low * row_low + row_high * row_high) +
        1.0e-2 * inverse_high * inverse_high;
}

std::vector<HostMatrix> stable_reference_softmax(
    const std::vector<HostMatrix>& shifted_scores,
    const EustonSoftmaxConfig& config) {
    const std::size_t seq = config.sequence_length;
    std::vector<HostMatrix> out(
        config.num_heads,
        HostMatrix(seq, std::vector<double>(seq, 0.0)));

    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < seq; ++query) {
            double max_x = -std::numeric_limits<double>::infinity();
            for (std::size_t key = 0; key < seq; ++key) {
                const double x =
                    config.attention_score_scale *
                    score_value(shifted_scores, config, head, query, key);
                max_x = std::max(max_x, x);
            }
            double denom = 0.0;
            for (std::size_t key = 0; key < seq; ++key) {
                const double x =
                    config.attention_score_scale *
                    score_value(shifted_scores, config, head, query, key);
                denom += std::exp(x - max_x);
            }
            for (std::size_t key = 0; key < seq; ++key) {
                const double x =
                    config.attention_score_scale *
                    score_value(shifted_scores, config, head, query, key);
                const double p = std::exp(x - max_x) / denom;
                if (config.transposed_scores) {
                    out[head][key][query] = p;
                } else {
                    out[head][query][key] = p;
                }
            }
        }
    }
    return out;
}

std::pair<double, double> scaled_score_range_for_query(
    const std::vector<HostMatrix>& shifted_scores,
    const EustonSoftmaxConfig& config,
    std::size_t head,
    std::size_t query) {
    double min_x = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    for (std::size_t key = 0; key < config.sequence_length; ++key) {
        const double x =
            config.attention_score_scale *
            score_value(shifted_scores, config, head, query, key);
        min_x = std::min(min_x, x);
        max_x = std::max(max_x, x);
    }
    return {min_x, max_x};
}

struct SoftmaxQueryDiagnostic {
    std::size_t head = 0;
    std::size_t query = 0;
    double score_min = 0.0;
    double score_max = 0.0;
    double spread = 0.0;
    double shift = 0.0;
    double shifted_min = 0.0;
    double shifted_max = 0.0;
    double reduced_min = 0.0;
    double reduced_max = 0.0;
    double exp_sum = 0.0;
    double exp_sum_over_bound = 0.0;
    double row_sum = 0.0;
    double approx_mse = 0.0;
    double approx_max_abs_error = 0.0;
    double objective = std::numeric_limits<double>::infinity();
    bool finite = false;
};

SoftmaxQueryDiagnostic evaluate_query_diagnostic(
    const std::vector<HostMatrix>& shifted_scores,
    const std::vector<HostMatrix>& exact,
    const EustonSoftmaxConfig& config,
    std::size_t head,
    std::size_t query,
    double public_exp_shift) {
    const std::size_t seq = config.sequence_length;
    SoftmaxQueryDiagnostic diag;
    diag.head = head;
    diag.query = query;
    diag.shift = public_exp_shift;
    diag.score_min = std::numeric_limits<double>::infinity();
    diag.score_max = -std::numeric_limits<double>::infinity();

    std::vector<double> exp_values(seq, 0.0);
    for (std::size_t key = 0; key < seq; ++key) {
        const double scaled_score =
            config.attention_score_scale *
            score_value(shifted_scores, config, head, query, key);
        diag.score_min = std::min(diag.score_min, scaled_score);
        diag.score_max = std::max(diag.score_max, scaled_score);
        const double x = scaled_score - public_exp_shift;
        const double exp_approx = cipher_exp_5_euston_plain(x, config);
        exp_values[key] = exp_approx;
        diag.exp_sum += exp_approx;
    }

    diag.spread = diag.score_max - diag.score_min;
    diag.shifted_min = diag.score_min - public_exp_shift;
    diag.shifted_max = diag.score_max - public_exp_shift;
    const double reduction =
        std::ldexp(1.0, config.exp_range_reduction_power);
    diag.reduced_min = diag.shifted_min / reduction;
    diag.reduced_max = diag.shifted_max / reduction;
    diag.exp_sum_over_bound = diag.exp_sum / config.inverse_bound;
    const double inverse = inverse_euston_plain(diag.exp_sum, config);

    long double squared = 0.0L;
    long double absolute = 0.0L;
    for (std::size_t key = 0; key < seq; ++key) {
        const double actual = exp_values[key] * inverse;
        diag.row_sum += actual;
        const double expected =
            output_value(exact, config, head, query, key);
        const double diff = actual - expected;
        absolute += static_cast<long double>(std::abs(diff));
        squared += static_cast<long double>(diff) * diff;
        diag.approx_max_abs_error =
            std::max(diag.approx_max_abs_error, std::abs(diff));
    }
    diag.approx_mse =
        static_cast<double>(squared / static_cast<long double>(seq));
    const double approx_mean_abs_error =
        static_cast<double>(absolute / static_cast<long double>(seq));
    SoftmaxApproxStats stats;
    stats.mse = diag.approx_mse;
    stats.mean_abs_error = approx_mean_abs_error;
    stats.max_abs_error = diag.approx_max_abs_error;
    stats.row_sum_min = diag.row_sum;
    stats.row_sum_max = diag.row_sum;
    stats.exp_sum_min = diag.exp_sum;
    stats.exp_sum_max = diag.exp_sum;
    stats.shifted_min = diag.shifted_min;
    stats.shifted_max = diag.shifted_max;
    diag.objective = calibration_objective(stats, config);
    diag.finite =
        std::isfinite(diag.score_min) && std::isfinite(diag.score_max) &&
        std::isfinite(diag.shift) && std::isfinite(diag.exp_sum) &&
        std::isfinite(diag.row_sum) && std::isfinite(diag.approx_mse) &&
        diag.exp_sum > 0.0;
    return diag;
}

SoftmaxQueryDiagnostic best_query_diagnostic(
    const std::vector<HostMatrix>& shifted_scores,
    const std::vector<HostMatrix>& exact,
    const EustonSoftmaxConfig& config,
    std::size_t head,
    std::size_t query) {
    const auto [min_x, max_x] =
        scaled_score_range_for_query(shifted_scores, config, head, query);
    const double fallback_shift =
        public_exp_shift_for_query_unchecked(config, head, query);
    const double reduction =
        std::ldexp(1.0, config.exp_range_reduction_power);
    const double domain_shift_low =
        max_x - config.exp_domain_max * reduction +
        config.public_exp_shift_margin;
    const double domain_shift_high =
        min_x - config.exp_domain_min * reduction;
    const double shift_low = config.enforce_exp_domain
        ? std::max(0.0, domain_shift_low)
        : 0.0;
    const double shift_high =
        std::min(64.0, std::max({shift_low, 12.0, max_x + 2.0,
                                 fallback_shift + 2.0,
                                 domain_shift_high}));
    const double shift_step = 0.05;
    const int steps = static_cast<int>(
        std::round((shift_high - shift_low) / shift_step));

    SoftmaxQueryDiagnostic best =
        evaluate_query_diagnostic(
            shifted_scores, exact, config, head, query, fallback_shift);
    for (int step = 0; step <= steps; ++step) {
        const double shift =
            shift_low + shift_step * static_cast<double>(step);
        const SoftmaxQueryDiagnostic diag =
            evaluate_query_diagnostic(
                shifted_scores, exact, config, head, query, shift);
        if (diag.objective < best.objective ||
            (!std::isfinite(best.objective) && diag.finite) ||
            (diag.objective == best.objective &&
             diag.approx_mse < best.approx_mse)) {
            best = diag;
        }
    }
    return best;
}

const char* query_diagnostic_status(
    const SoftmaxQueryDiagnostic& diag,
    const EustonSoftmaxConfig& config) {
    if (!diag.finite) {
        return "NONFINITE";
    }
    if (diag.reduced_max > config.exp_domain_max) {
        return "EXP_HIGH";
    }
    if (diag.reduced_min < config.exp_domain_min) {
        return "EXP_WIDE";
    }
    if (diag.exp_sum_over_bound >= 1.5) {
        return "INV_HIGH";
    }
    if (diag.row_sum < config.row_sum_min_gate || diag.row_sum > 1.25) {
        return "ROWSUM";
    }
    return "OK";
}

void print_softmax_calibration_failure_diagnostics(
    const std::vector<HostMatrix>& shifted_scores,
    const std::vector<HostMatrix>& exact,
    const EustonSoftmaxConfig& config,
    int max_inverse_iters) {
    std::cerr
        << "[softmax-calibration-failure] no finite global calibration; "
        << "seq=" << config.sequence_length
        << " heads=" << config.num_heads
        << " inverse_bound=" << config.inverse_bound
        << " inverse_iters=" << config.inverse_iters
        << " max_inverse_iters=" << max_inverse_iters
        << " exp_range_reduction_power="
        << config.exp_range_reduction_power
        << " exp_domain=[" << config.exp_domain_min
        << "," << config.exp_domain_max << "]"
        << " shift_search_max=64"
        << '\n';

    double max_spread = 0.0;
    double min_shifted_min = std::numeric_limits<double>::infinity();
    double max_shifted_max = -std::numeric_limits<double>::infinity();
    double max_exp_sum_over_bound = 0.0;
    double min_row_sum = std::numeric_limits<double>::infinity();
    double max_row_sum = -std::numeric_limits<double>::infinity();
    std::size_t nonfinite_rows = 0;
    std::size_t exp_range_rows = 0;
    std::size_t inverse_rows = 0;
    std::size_t row_sum_rows = 0;

    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < config.sequence_length; ++query) {
            const SoftmaxQueryDiagnostic diag =
                best_query_diagnostic(
                    shifted_scores, exact, config, head, query);
            const char* status = query_diagnostic_status(diag, config);
            max_spread = std::max(max_spread, diag.spread);
            min_shifted_min = std::min(min_shifted_min, diag.shifted_min);
            max_shifted_max = std::max(max_shifted_max, diag.shifted_max);
            max_exp_sum_over_bound =
                std::max(max_exp_sum_over_bound, diag.exp_sum_over_bound);
            min_row_sum = std::min(min_row_sum, diag.row_sum);
            max_row_sum = std::max(max_row_sum, diag.row_sum);
            if (!diag.finite) {
                ++nonfinite_rows;
            }
            if (diag.reduced_min < config.exp_domain_min ||
                diag.reduced_max > config.exp_domain_max) {
                ++exp_range_rows;
            }
            if (diag.exp_sum_over_bound >= 1.5) {
                ++inverse_rows;
            }
            if (diag.row_sum < config.row_sum_min_gate ||
                diag.row_sum > 1.25 ||
                !std::isfinite(diag.row_sum)) {
                ++row_sum_rows;
            }
            std::cerr
                << "[softmax-calibration-failure] row"
                << " head=" << head
                << " query=" << query
                << " status=" << status
                << " score_min=" << diag.score_min
                << " score_max=" << diag.score_max
                << " spread=" << diag.spread
                << " shift=" << diag.shift
                << " shifted_min=" << diag.shifted_min
                << " shifted_max=" << diag.shifted_max
                << " reduced_min=" << diag.reduced_min
                << " reduced_max=" << diag.reduced_max
                << " exp_sum=" << diag.exp_sum
                << " exp_sum_over_bound=" << diag.exp_sum_over_bound
                << " row_sum=" << diag.row_sum
                << " approx_mse=" << diag.approx_mse
                << " approx_max_abs_error="
                << diag.approx_max_abs_error
                << '\n';
        }
    }

    std::cerr
        << "[softmax-calibration-failure] summary"
        << " max_spread=" << max_spread
        << " shifted_range=[" << min_shifted_min << ','
        << max_shifted_max << ']'
        << " max_exp_sum_over_bound=" << max_exp_sum_over_bound
        << " row_sum_range=[" << min_row_sum << ','
        << max_row_sum << ']'
        << " nonfinite_rows=" << nonfinite_rows
        << " exp_range_rows=" << exp_range_rows
        << " inverse_risk_rows=" << inverse_rows
        << " row_sum_bad_rows=" << row_sum_rows
        << '\n';
}

std::vector<HostMatrix> unpack_column_real_slots(
    const std::vector<std::vector<double>>& decoded,
    const EustonSoftmaxConfig& config) {
    const std::size_t seq = config.sequence_length;
    const std::size_t groups_per_ct = groups_per_ciphertext(config);
    std::vector<HostMatrix> out(
        config.num_heads,
        HostMatrix(seq, std::vector<double>(seq, 0.0)));

    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < seq; ++query) {
            const std::size_t group = head * seq + query;
            const std::size_t ct_index = group / groups_per_ct;
            const std::size_t group_offset = group % groups_per_ct;
            for (std::size_t key = 0; key < seq; ++key) {
                const std::size_t slot = key * groups_per_ct + group_offset;
                if (config.transposed_scores) {
                    out[head][key][query] = decoded[ct_index][slot];
                } else {
                    out[head][query][key] = decoded[ct_index][slot];
                }
            }
        }
    }
    return out;
}

std::vector<HostMatrix> open_mpc_scores(
    const linear::MpcScoreShares& shares) {
    if (shares.p0.size() != shares.p1.size()) {
        throw std::invalid_argument("MPC score share head count mismatch");
    }
    std::vector<HostMatrix> out = shares.p0;
    for (std::size_t head = 0; head < out.size(); ++head) {
        if (shares.p0[head].size() != shares.p1[head].size()) {
            throw std::invalid_argument("MPC score share row count mismatch");
        }
        for (std::size_t row = 0; row < out[head].size(); ++row) {
            if (shares.p0[head][row].size() !=
                shares.p1[head][row].size()) {
                throw std::invalid_argument(
                    "MPC score share column count mismatch");
            }
            for (std::size_t col = 0; col < out[head][row].size(); ++col) {
                out[head][row][col] =
                    shares.p0[head][row][col] +
                    shares.p1[head][row][col];
            }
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

double cipher_exp_5_euston_plain(
    double x,
    const EustonSoftmaxConfig& config) {
    const double reduction =
        std::ldexp(1.0, config.exp_range_reduction_power);
    const double u = 0.5 * (x / reduction);
    double power = 1.0;
    double poly = kCipherExp5EustonCoeffs[0];
    for (std::size_t i = 1; i < kCipherExp5EustonCoeffs.size(); ++i) {
        power *= u;
        poly += kCipherExp5EustonCoeffs[i] * power;
    }
    double value = poly * poly;
    for (int i = 0; i < config.exp_range_reduction_power; ++i) {
        value *= value;
    }
    return value;
}

double inverse_euston_plain(
    double sum,
    const EustonSoftmaxConfig& config) {
    const double z = sum / config.inverse_bound;
    double y = 1.0 - z;
    double res = 1.0 + y;
    for (int i = 0; i < config.inverse_iters; ++i) {
        y *= y;
        res *= 1.0 + y;
    }
    return res / config.inverse_bound;
}

ckks_matrix::GpuPackedRlweCiphertexts
encrypt_slot_vectors_from_shares_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const std::vector<std::vector<double>>& p0_slots,
    const std::vector<std::vector<double>>& p1_slots,
    double scale,
    EustonSoftmaxStage& stage) {
    const two_party::GpuSlotRlweBridgeResult bridged =
        two_party::gpu_slot_rlwe_encrypt_shares(
            runtime_context, p0_slots, p1_slots, scale);
    stage.online_comm_bytes += bridged.profile.online_comm_bytes;
    stage.online_ms += bridged.profile.online_ms;
    return bridged.ciphertexts;
}

ckks_matrix::GpuPackedRlweCiphertexts
encrypt_slot_vectors_from_plain_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const std::vector<std::vector<double>>& slots,
    double scale,
    EustonSoftmaxStage& stage) {
    if (slots.empty()) {
        throw std::invalid_argument("slot-RLWE plaintext slot batch is empty");
    }
    std::vector<std::vector<double>> zeros(
        slots.size(), std::vector<double>(slots.front().size(), 0.0));
    return encrypt_slot_vectors_from_shares_gpu(
        runtime_context, slots, zeros, scale, stage);
}

linear::MpcScoreShares slot_rlwe_to_mpc_shares_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const EustonSoftmaxConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    EustonSoftmaxStage& stage) {
    const two_party::GpuSlotMpcShares slot_shares =
        two_party::gpu_slot_rlwe_to_mpc_slots(
            runtime_context, ciphertexts,
            softmax_groups(config) / groups_per_ciphertext(config),
            0x455553544f4e4d50ULL);
    linear::MpcScoreShares shares;
    shares.p0 = unpack_column_real_slots(slot_shares.p0_slots, config);
    shares.p1 = unpack_column_real_slots(slot_shares.p1_slots, config);
    stage.online_comm_bytes += slot_shares.profile.online_comm_bytes;
    stage.online_ms += slot_shares.profile.online_ms;
    return shares;
}

ckks_matrix::GpuPackedRlweCiphertexts row_sum_by_rotations_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const EustonSoftmaxConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& exp_ciphertexts,
    EustonSoftmaxStage& stage) {
    transformer_ckks::runtime::ScopedNvtxRange range(
        "softmax_euston.HE rotation sum");
    const auto start = Clock::now();
    auto sums = no_seal_eval::rotate_add_sums(
        runtime_context, exp_ciphertexts, euston_softmax_rotation_steps(config),
        evaluation_keys);
    stage.online_ms = elapsed_ms(start);
    return sums;
}

void add_scalar_plain_gpu_inplace(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    double value,
    double scale) {
    no_seal_eval::add_const_inplace(
        runtime_context, ciphertexts, value, scale);
}

void sub_scalar_plain_gpu_inplace(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    double value,
    double scale) {
    no_seal_eval::sub_const_inplace(
        runtime_context, ciphertexts, value, scale);
}

ckks_matrix::GpuPackedRlweCiphertexts multiply_const_rescale_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuPackedRlweCiphertexts& src,
    double constant,
    double target_scale,
    bool natural_scale) {
    return no_seal_eval::multiply_const_rescale(
        runtime_context, src, constant,
        natural_scale ? src.scale : target_scale, target_scale,
        !natural_scale);
}

ckks_matrix::GpuPackedRlweCiphertexts cipher_exp_5_euston_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const EustonSoftmaxConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& x,
    double target_scale) {
    auto x_eval = no_seal_eval::clone(x);
    const bool natural_scale = config.use_euston_scale_metadata_tricks;
    const double reduction =
        std::ldexp(1.0, config.exp_range_reduction_power);
    if (natural_scale) {
        no_seal_eval::set_scale(x_eval, x_eval.scale * 2.0 * reduction);
    } else {
        x_eval = multiply_const_rescale_gpu(
            runtime_context, x_eval, 0.5 / reduction, target_scale, false);
    }
    debug_softmax_scale("exp.x_eval", runtime_context, x_eval);

    constexpr int degree = 8;

    std::vector<ckks_matrix::GpuPackedRlweCiphertexts> xs(degree);
    xs[1] = no_seal_eval::clone(x_eval);
    xs[2] = no_seal_eval::square_rescale(
        runtime_context, x_eval, evaluation_keys, target_scale,
        !natural_scale);
    debug_softmax_scale("exp.x2", runtime_context, xs[2]);
    xs[4] = no_seal_eval::square_rescale(
        runtime_context, xs[2], evaluation_keys, target_scale,
        !natural_scale);
    debug_softmax_scale("exp.x4", runtime_context, xs[4]);

    for (int i : {1, 3, 5, 7}) {
        xs[static_cast<std::size_t>(i)] = multiply_const_rescale_gpu(
            runtime_context, x_eval,
            kCipherExp5EustonCoeffs[static_cast<std::size_t>(i)],
            target_scale, natural_scale);
    }

    for (int i : {3, 7}) {
        const auto x2 = no_seal_eval::clone(xs[2]);
        xs[static_cast<std::size_t>(i)] = no_seal_eval::multiply_rescale(
            runtime_context, xs[static_cast<std::size_t>(i)], x2,
            evaluation_keys, target_scale, !natural_scale);
    }

    xs[6] = multiply_const_rescale_gpu(
        runtime_context, xs[2], kCipherExp5EustonCoeffs[6], target_scale,
        natural_scale);

    for (int i : {5, 6, 7}) {
        const auto x4 = no_seal_eval::clone(xs[4]);
        xs[static_cast<std::size_t>(i)] = no_seal_eval::multiply_rescale(
            runtime_context, xs[static_cast<std::size_t>(i)], x4,
            evaluation_keys, target_scale, !natural_scale);
    }

    xs[2] = multiply_const_rescale_gpu(
        runtime_context, xs[2], kCipherExp5EustonCoeffs[2], target_scale,
        natural_scale);
    xs[4] = multiply_const_rescale_gpu(
        runtime_context, xs[4], kCipherExp5EustonCoeffs[4], target_scale,
        natural_scale);

    const auto parms_id = xs[7].parms_id;
    const double sum_scale = natural_scale ? xs[7].scale : target_scale;
    auto res = no_seal_eval::mod_switch_to(
        runtime_context, xs[1], parms_id);
    no_seal_eval::set_scale(res, sum_scale);
    for (int i = 2; i < degree; ++i) {
        auto term = no_seal_eval::mod_switch_to(
            runtime_context, xs[static_cast<std::size_t>(i)], parms_id);
        no_seal_eval::set_scale(term, sum_scale);
        res = no_seal_eval::add(runtime_context, res, term);
    }
    add_scalar_plain_gpu_inplace(
        runtime_context, res, kCipherExp5EustonCoeffs[0], res.scale);

    auto out = no_seal_eval::square_rescale(
        runtime_context, res, evaluation_keys, target_scale,
        !natural_scale);
    debug_softmax_scale("exp.base_output", runtime_context, out);
    for (int i = 0; i < config.exp_range_reduction_power; ++i) {
        out = no_seal_eval::square_rescale(
            runtime_context, out, evaluation_keys, target_scale,
            !natural_scale);
        if (!natural_scale) {
            no_seal_eval::set_scale(out, target_scale);
        }
    }
    debug_softmax_scale("exp.output", runtime_context, out);
    return out;
}

ckks_matrix::GpuPackedRlweCiphertexts eval_exp_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const EustonSoftmaxConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    EustonSoftmaxStage& stage) {
    transformer_ckks::runtime::ScopedNvtxRange range(
        "softmax_euston.HE exp approximation");
    const auto start = Clock::now();
    auto input = ciphertexts;
    const ckks_matrix::GpuCkksLevelInfo level =
        runtime_context.level_info(input.parms_id);
    if (static_cast<double>(level.coeff_moduli.back()) >
        4.0 * ckks_scale(config)) {
        input = no_seal_eval::mod_switch_to(
            runtime_context, input,
            runtime_context.next_parms_id(input.parms_id));
    }
    auto output = cipher_exp_5_euston_gpu(
        runtime_context, evaluation_keys, config, input,
        ckks_scale(config));
    stage.online_ms = elapsed_ms(start);
    return output;
}

ckks_matrix::GpuPackedRlweCiphertexts inverse_sums_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const EustonSoftmaxConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& sums,
    EustonSoftmaxStage& stage) {
    transformer_ckks::runtime::ScopedNvtxRange range(
        "softmax_euston.HE inverse");
    const auto start = Clock::now();
    const double scale = ckks_scale(config);

    auto z = no_seal_eval::clone(sums);
    if (config.use_euston_scale_metadata_tricks) {
        no_seal_eval::set_scale(z, z.scale * config.inverse_bound);
    } else {
        z = multiply_const_rescale_gpu(
            runtime_context, z, 1.0 / config.inverse_bound, scale, false);
    }
    debug_softmax_scale("inverse.z", runtime_context, z);

    auto y = no_seal_eval::clone(z);
    try {
        sub_scalar_plain_gpu_inplace(runtime_context, y, 1.0, y.scale);
    } catch (const std::exception& e) {
        throw std::runtime_error(
            std::string("softmax inverse subtract initial 1: ") + e.what());
    }
    no_seal_eval::negate_inplace(runtime_context, y);
    debug_softmax_scale("inverse.y0", runtime_context, y);

    auto tmp = no_seal_eval::clone(y);
    try {
        add_scalar_plain_gpu_inplace(runtime_context, tmp, 1.0, y.scale);
    } catch (const std::exception& e) {
        throw std::runtime_error(
            std::string("softmax inverse add initial 1: ") + e.what());
    }
    auto res = no_seal_eval::clone(tmp);
    debug_softmax_scale("inverse.res0", runtime_context, res);

    for (int i = 0; i < config.inverse_iters; ++i) {
        y = no_seal_eval::square_rescale(
            runtime_context, y, evaluation_keys, scale,
            !config.use_euston_scale_metadata_tricks);
        if (!config.use_euston_scale_metadata_tricks) {
                no_seal_eval::set_scale(y, scale);
        }
        debug_softmax_scale(
            (std::string("inverse.y_square.") + std::to_string(i)).c_str(),
            runtime_context, y);

        tmp = no_seal_eval::clone(y);
        try {
            add_scalar_plain_gpu_inplace(runtime_context, tmp, 1.0, y.scale);
        } catch (const std::exception& e) {
            throw std::runtime_error(
                std::string("softmax inverse add iteration ") +
                std::to_string(i) + ": " + e.what());
        }

        res = no_seal_eval::mod_switch_to(
            runtime_context, res, tmp.parms_id);
        if (!config.use_euston_scale_metadata_tricks) {
            no_seal_eval::set_scale(res, tmp.scale);
        }

        res = no_seal_eval::multiply_rescale(
            runtime_context, res, tmp, evaluation_keys, scale,
            !config.use_euston_scale_metadata_tricks);
        if (!config.use_euston_scale_metadata_tricks) {
            no_seal_eval::set_scale(res, scale);
        }
        debug_softmax_scale(
            (std::string("inverse.res.") + std::to_string(i)).c_str(),
            runtime_context, res);
    }

    if (config.use_euston_scale_metadata_tricks) {
        no_seal_eval::set_scale(res, res.scale * config.inverse_bound);
    } else {
        res = multiply_const_rescale_gpu(
            runtime_context, res, 1.0 / config.inverse_bound, scale, false);
    }
    debug_softmax_scale("inverse.output", runtime_context, res);
    stage.online_ms = elapsed_ms(start);
    return res;
}

void normalize_with_inverse_gpu_inplace(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const ckks_matrix::GpuPackedRlweCiphertexts& inverses,
    ckks_matrix::GpuPackedRlweCiphertexts& exp_ciphertexts,
    const EustonSoftmaxConfig& config,
    EustonSoftmaxStage& stage) {
    transformer_ckks::runtime::ScopedNvtxRange range(
        "softmax_euston.HE normalize");
    const auto start = Clock::now();
    const double scale = ckks_scale(config);
    debug_softmax_scale("normalize.exp_input", runtime_context,
                        exp_ciphertexts);
    debug_softmax_scale("normalize.inverse_input", runtime_context,
                        inverses);
    exp_ciphertexts = no_seal_eval::multiply_rescale(
        runtime_context, exp_ciphertexts, inverses, evaluation_keys, scale,
        !config.use_euston_scale_metadata_tricks);
    if (!config.use_euston_scale_metadata_tricks) {
        no_seal_eval::set_scale(exp_ciphertexts, scale);
    }
    debug_softmax_scale("normalize.output", runtime_context,
                        exp_ciphertexts);
    stage.online_ms = elapsed_ms(start);
}

void populate_softmax_result_shape(const EustonSoftmaxConfig& config,
                                   EustonSoftmaxResult& result) {
    result.slot_ciphertexts =
        softmax_groups(config) / groups_per_ciphertext(config);
    result.slot_transfer_ciphertexts = (result.slot_ciphertexts + 1) / 2;
    result.rotations_per_ciphertext = euston_softmax_rotation_steps(config).size();
    result.total_rotations =
        result.slot_ciphertexts * result.rotations_per_ciphertext;
}

}  // namespace

std::vector<int> euston_softmax_rotation_steps(
    const EustonSoftmaxConfig& config) {
    validate_config(config);
    return softmax_rotation_steps_impl(config);
}

double euston_softmax_public_exp_shift_for_head(
    const EustonSoftmaxConfig& config,
    std::size_t head) {
    validate_config(config);
    if (head >= config.num_heads) {
        throw std::out_of_range("softmax head index out of range");
    }
    return public_exp_shift_for_head_unchecked(config, head);
}

double euston_softmax_public_exp_shift_for_head_query(
    const EustonSoftmaxConfig& config,
    std::size_t head,
    std::size_t query) {
    validate_config(config);
    if (head >= config.num_heads || query >= config.sequence_length) {
        throw std::out_of_range("softmax head/query index out of range");
    }
    return public_exp_shift_for_query_unchecked(config, head, query);
}

EustonSoftmaxCalibrationStats calibrate_euston_softmax_scores(
    const std::vector<linear::HostMatrix>& shifted_scores,
    const EustonSoftmaxConfig& base_config,
    int max_inverse_iters) {
    validate_config(base_config);
    validate_scores(shifted_scores, base_config);
    if (max_inverse_iters < base_config.inverse_iters) {
        throw std::invalid_argument(
            "softmax calibration max_inverse_iters must be >= inverse_iters");
    }

    const std::vector<HostMatrix> exact =
        stable_reference_softmax(shifted_scores, base_config);

    std::vector<double> candidate_bounds =
        base_config.inverse_bound_candidates.empty()
            ? std::vector<double>{base_config.inverse_bound}
            : base_config.inverse_bound_candidates;
    if (std::find(candidate_bounds.begin(), candidate_bounds.end(),
                  base_config.inverse_bound) == candidate_bounds.end()) {
        candidate_bounds.push_back(base_config.inverse_bound);
    }
    std::sort(candidate_bounds.begin(), candidate_bounds.end());
    candidate_bounds.erase(
        std::unique(candidate_bounds.begin(), candidate_bounds.end()),
        candidate_bounds.end());

    EustonSoftmaxCalibrationStats best;
    double best_objective = std::numeric_limits<double>::infinity();

    for (int inverse_iters = base_config.inverse_iters;
         inverse_iters <= max_inverse_iters; ++inverse_iters) {
        for (double inverse_bound : candidate_bounds) {
            EustonSoftmaxConfig candidate = base_config;
            candidate.public_exp_shift_by_head.clear();
            candidate.public_exp_shift_by_head_query.clear();
            candidate.inverse_bound = inverse_bound;
            candidate.inverse_iters = inverse_iters;

            std::vector<std::vector<double>> query_shifts(
                candidate.num_heads,
                std::vector<double>(candidate.sequence_length, 0.0));
            for (std::size_t head = 0; head < candidate.num_heads; ++head) {
                for (std::size_t query = 0;
                     query < candidate.sequence_length; ++query) {
                    const auto [min_x, max_x] =
                        scaled_score_range_for_query(
                            shifted_scores, candidate, head, query);
                    const double fallback_shift =
                        public_exp_shift_for_query_unchecked(
                            base_config, head, query);
                    const double reduction =
                        std::ldexp(1.0,
                                   candidate.exp_range_reduction_power);
                    const double domain_shift_low =
                        max_x - candidate.exp_domain_max * reduction +
                        candidate.public_exp_shift_margin;
                    const double domain_shift_high =
                        min_x - candidate.exp_domain_min * reduction;
                    const double shift_low = candidate.enforce_exp_domain
                        ? std::max(0.0, domain_shift_low)
                        : 0.0;
                    const double shift_high =
                        std::min(64.0, std::max({shift_low, 12.0,
                                                 max_x + 2.0,
                                                 fallback_shift + 2.0,
                                                 domain_shift_high}));
                    const double shift_step = 0.05;
                    const int steps = static_cast<int>(
                        std::round((shift_high - shift_low) / shift_step));

                    double best_query_shift = fallback_shift;
                    double best_query_objective =
                        std::numeric_limits<double>::infinity();
                    double best_query_mse =
                        std::numeric_limits<double>::infinity();
                    double best_query_mae =
                        std::numeric_limits<double>::infinity();
                    for (int step = 0; step <= steps; ++step) {
                        const double shift =
                            shift_low +
                            shift_step * static_cast<double>(step);
                        SoftmaxApproxStats query_stats;
                        long double squared = 0.0L;
                        long double absolute = 0.0L;
                        std::size_t count = 0;
                        accumulate_query_approx_stats(
                            shifted_scores, exact, candidate, head, query,
                            shift, squared, absolute, count, query_stats);
                        query_stats.mse = count == 0
                            ? 0.0
                            : static_cast<double>(
                                  squared /
                                  static_cast<long double>(count));
                        query_stats.mean_abs_error = count == 0
                            ? 0.0
                            : static_cast<double>(
                                  absolute /
                                  static_cast<long double>(count));
                        const double objective =
                            calibration_objective(
                                query_stats, candidate);
                        if (objective < best_query_objective ||
                            (objective == best_query_objective &&
                             query_stats.mean_abs_error < best_query_mae) ||
                            (objective == best_query_objective &&
                             query_stats.mean_abs_error == best_query_mae &&
                             query_stats.mse < best_query_mse)) {
                            best_query_objective = objective;
                            best_query_mse = query_stats.mse;
                            best_query_mae = query_stats.mean_abs_error;
                            best_query_shift = shift;
                        }
                    }
                    query_shifts[head][query] = best_query_shift;
                }
            }

            candidate.public_exp_shift_by_head_query = query_shifts;
            const SoftmaxApproxStats stats =
                evaluate_approx_stats(shifted_scores, exact, candidate);
            const double objective =
                calibration_objective(stats, candidate);
            if (objective < best_objective) {
                best_objective = objective;
                best.public_exp_shift_by_head_query = query_shifts;
                best.public_exp_shift_by_head.assign(
                    query_shifts.size(), 0.0);
                for (std::size_t head = 0; head < query_shifts.size();
                     ++head) {
                    double sum = 0.0;
                    for (const double shift : query_shifts[head]) {
                        sum += shift;
                    }
                    best.public_exp_shift_by_head[head] =
                        sum / static_cast<double>(
                            query_shifts[head].size());
                }
                best.inverse_bound = inverse_bound;
                best.inverse_iters = inverse_iters;
                best.exp_range_reduction_power =
                    candidate.exp_range_reduction_power;
                best.approx_mse = stats.mse;
                best.approx_mean_abs_error = stats.mean_abs_error;
                best.approx_max_abs_error = stats.max_abs_error;
                best.approx_row_sum_min = stats.row_sum_min;
                best.approx_row_sum_max = stats.row_sum_max;
                best.exp_sum_min = stats.exp_sum_min;
                best.exp_sum_max = stats.exp_sum_max;
            }
        }
    }

    if (!std::isfinite(best_objective)) {
        print_softmax_calibration_failure_diagnostics(
            shifted_scores, exact, base_config, max_inverse_iters);
        throw std::runtime_error(
            "softmax score calibration failed to find finite parameters");
    }
    return best;
}

EustonSoftmaxConfig bert_large_128_euston_softmax_config() {
    EustonSoftmaxConfig config;
    return config;
}

EustonSoftmaxConfig bert_base_64_euston_softmax_config() {
    EustonSoftmaxConfig config;
    config.sequence_length = 64;
    config.num_heads = 12;
    return config;
}

EustonSoftmaxConfig bert_base_128_euston_softmax_config() {
    EustonSoftmaxConfig config;
    config.sequence_length = 128;
    config.num_heads = 12;
    return config;
}

std::vector<std::uint32_t> euston_softmax_galois_elts(
    const EustonSoftmaxConfig& config) {
    validate_config(config);
    std::vector<std::uint32_t> elts;
    for (const int step : euston_softmax_rotation_steps(config)) {
        elts.push_back(no_seal_eval::galois_elt_from_step(
            config.poly_modulus_degree, 3, step));
    }
    std::sort(elts.begin(), elts.end());
    elts.erase(std::unique(elts.begin(), elts.end()), elts.end());
    return elts;
}

EustonSoftmaxResult run_euston_softmax(
    const EustonSoftmaxConfig& config,
    const EustonSoftmaxRuntimeContext& runtime_context,
    const EustonSoftmaxKeyBundle& key_bundle,
    const std::vector<linear::HostMatrix>& shifted_scores) {
    validate_config(config);
    validate_scores(shifted_scores, config);
    validate_runtime_context_matches_config(config, runtime_context);
    transformer_ckks::runtime::ScopedNvtxRange total_range(
        "softmax_euston");
    const auto total_start = Clock::now();
    EustonSoftmaxResult result;
    populate_softmax_result_shape(config, result);

    EustonSoftmaxStage input_pack_stage;
    ckks_matrix::GpuPackedRlweCiphertexts input_ciphertexts;
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "softmax_euston.plaintext-to-slot-RLWE");
        const std::vector<std::vector<double>> packed_scores =
            pack_column_slots(shifted_scores, config, true);
        input_ciphertexts =
            encrypt_slot_vectors_from_plain_gpu(
                runtime_context, packed_scores, ckks_scale(config),
                input_pack_stage);
    }
    result.mpc_to_slot_rlwe = input_pack_stage;

    ckks_matrix::GpuPackedRlweCiphertexts probability_ciphertexts =
        eval_exp_gpu(runtime_context, key_bundle.evaluation_keys, config,
                     input_ciphertexts, result.he_exp);
    const ckks_matrix::GpuPackedRlweCiphertexts sums =
        row_sum_by_rotations_gpu(runtime_context, key_bundle.evaluation_keys,
                                 config, probability_ciphertexts,
                                 result.he_rotation_sum);
    const ckks_matrix::GpuPackedRlweCiphertexts inverses =
        inverse_sums_gpu(runtime_context, key_bundle.evaluation_keys, config,
                         sums, result.he_inverse);
    normalize_with_inverse_gpu_inplace(
        runtime_context, key_bundle.evaluation_keys, inverses,
        probability_ciphertexts, config, result.he_normalize);

    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "softmax_euston.slot-RLWE-to-MPC");
        result.probabilities_mpc = slot_rlwe_to_mpc_shares_gpu(
            runtime_context, config, probability_ciphertexts,
            result.slot_rlwe_to_mpc);
    }
    result.probabilities = open_mpc_scores(result.probabilities_mpc);
    result.total_ms = elapsed_ms(total_start);
    return result;
}

EustonSoftmaxResult run_euston_softmax_mpc(
    const EustonSoftmaxConfig& config,
    const EustonSoftmaxRuntimeContext& runtime_context,
    const EustonSoftmaxKeyBundle& key_bundle,
    const linear::MpcScoreShares& shifted_score_shares) {
    validate_config(config);
    validate_score_shares(shifted_score_shares, config);
    validate_runtime_context_matches_config(config, runtime_context);
    transformer_ckks::runtime::ScopedNvtxRange total_range(
        "softmax_euston");
    const auto total_start = Clock::now();
    EustonSoftmaxResult result;
    populate_softmax_result_shape(config, result);

    ckks_matrix::GpuPackedRlweCiphertexts input_ciphertexts;
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "softmax_euston.MPC-to-slot-RLWE");
        const std::vector<std::vector<double>> p0_slots =
            pack_column_slots(shifted_score_shares.p0, config, true);
        const std::vector<std::vector<double>> p1_slots =
            pack_column_slots(shifted_score_shares.p1, config, false);
        input_ciphertexts =
            encrypt_slot_vectors_from_shares_gpu(
                runtime_context, p0_slots, p1_slots, ckks_scale(config),
                result.mpc_to_slot_rlwe);
    }
    if (two_party::active_runtime() &&
        two_party::active_runtime()->is_alice()) {
        ckks_matrix::GpuPackedRlweCiphertexts empty_ciphertexts;
        {
            transformer_ckks::runtime::ScopedNvtxRange range(
                "softmax_euston.slot-RLWE-to-MPC");
            result.probabilities_mpc = slot_rlwe_to_mpc_shares_gpu(
                runtime_context, config, empty_ciphertexts,
                result.slot_rlwe_to_mpc);
        }
        result.probabilities = open_mpc_scores(result.probabilities_mpc);
        result.total_ms = elapsed_ms(total_start);
        return result;
    }

    ckks_matrix::GpuPackedRlweCiphertexts probability_ciphertexts =
        eval_exp_gpu(runtime_context, key_bundle.evaluation_keys, config,
                     input_ciphertexts, result.he_exp);
    const ckks_matrix::GpuPackedRlweCiphertexts sums =
        row_sum_by_rotations_gpu(runtime_context, key_bundle.evaluation_keys,
                                 config, probability_ciphertexts,
                                 result.he_rotation_sum);
    const ckks_matrix::GpuPackedRlweCiphertexts inverses =
        inverse_sums_gpu(runtime_context, key_bundle.evaluation_keys, config,
                         sums, result.he_inverse);
    normalize_with_inverse_gpu_inplace(
        runtime_context, key_bundle.evaluation_keys, inverses,
        probability_ciphertexts, config, result.he_normalize);

    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "softmax_euston.slot-RLWE-to-MPC");
        result.probabilities_mpc = slot_rlwe_to_mpc_shares_gpu(
            runtime_context, config, probability_ciphertexts,
            result.slot_rlwe_to_mpc);
    }
    result.probabilities = open_mpc_scores(result.probabilities_mpc);
    result.total_ms = elapsed_ms(total_start);
    return result;
}

std::vector<linear::HostMatrix> reference_euston_softmax(
    const std::vector<linear::HostMatrix>& shifted_scores,
    const EustonSoftmaxConfig& config) {
    validate_config(config);
    validate_scores(shifted_scores, config);
    const std::size_t seq = config.sequence_length;
    std::vector<HostMatrix> out(
        config.num_heads,
        HostMatrix(seq, std::vector<double>(seq, 0.0)));

    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < seq; ++query) {
            const double public_exp_shift =
                public_exp_shift_for_query_unchecked(config, head, query);
            double denom = 0.0;
            for (std::size_t key = 0; key < seq; ++key) {
                const double x = score_value(
                    shifted_scores, config, head, query, key);
                denom += std::exp(
                    config.attention_score_scale * x -
                    public_exp_shift);
            }
            for (std::size_t key = 0; key < seq; ++key) {
                const double x = score_value(
                    shifted_scores, config, head, query, key);
                const double p = std::exp(
                    config.attention_score_scale * x -
                    public_exp_shift) / denom;
                if (config.transposed_scores) {
                    out[head][key][query] = p;
                } else {
                    out[head][query][key] = p;
                }
            }
        }
    }
    return out;
}

std::vector<linear::HostMatrix> reference_euston_softmax_approx(
    const std::vector<linear::HostMatrix>& shifted_scores,
    const EustonSoftmaxConfig& config) {
    validate_config(config);
    validate_scores(shifted_scores, config);
    const std::size_t seq = config.sequence_length;
    std::vector<HostMatrix> out(
        config.num_heads,
        HostMatrix(seq, std::vector<double>(seq, 0.0)));

    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < seq; ++query) {
            const double public_exp_shift =
                public_exp_shift_for_query_unchecked(config, head, query);
            std::vector<double> exp_values(seq, 0.0);
            double sum = 0.0;
            for (std::size_t key = 0; key < seq; ++key) {
                const double score = score_value(
                    shifted_scores, config, head, query, key);
                const double x =
                    config.attention_score_scale * score -
                    public_exp_shift;
                const double exp_approx =
                    cipher_exp_5_euston_plain(x, config);
                exp_values[key] = exp_approx;
                sum += exp_approx;
            }

            const double inverse = inverse_euston_plain(sum, config);
            for (std::size_t key = 0; key < seq; ++key) {
                const double p = exp_values[key] * inverse;
                if (config.transposed_scores) {
                    out[head][key][query] = p;
                } else {
                    out[head][query][key] = p;
                }
            }
        }
    }
    return out;
}

}  // namespace transformer_ckks::nolinear
