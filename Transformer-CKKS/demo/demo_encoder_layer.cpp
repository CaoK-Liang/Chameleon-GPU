#include "linear/attention_head.hpp"
#include "linear/linear_QKV.hpp"
#include "linear/linear_fc1.hpp"
#include "linear/linear_fc2.hpp"
#include "linear/linear_score.hpp"
#include "linear/gpu_linear_runtime.hpp"
#include "linear/multi_head_attention.hpp"
#include "native_gpu_ckks_backend.hpp"
#include "nolinear/gelu_moai.hpp"
#include "nolinear/layernorm_euston.hpp"
#include "nolinear/softmax_euston.hpp"
#include "runtime/sci_bridge.hpp"
#include "runtime/no_seal_ckks_runtime.hpp"
#include "runtime/nvtx_range.hpp"
#include "runtime/two_party_runtime.hpp"



#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cctype>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using HostMatrix = ckks_matrix::HostMatrix;
namespace linear = transformer_ckks::linear;
namespace nolinear = transformer_ckks::nolinear;
namespace runtime = transformer_ckks::runtime;

struct StageSummary {
    std::string name;
    double ms = 0.0;
    std::uint64_t comm_bytes = 0;
    // Bytes actually sent by this process on the main and SCI online sockets.
    std::uint64_t socket_comm_bytes = 0;
};

struct ConversionSummary {
    std::string name;
    double ms = 0.0;
    std::uint64_t comm_bytes = 0;
};

struct PhaseSummary {
    double he_compute_ms = 0.0;
    double conversion_ms = 0.0;
    std::uint64_t he_compute_comm_bytes = 0;
    std::uint64_t conversion_comm_bytes = 0;
};

struct ErrorStats {
    double mse = 0.0;
    double mean_abs_error = 0.0;
    double max_abs_error = 0.0;
    std::size_t worst_head = 0;
    std::size_t worst_row = 0;
    std::size_t worst_col = 0;
    double worst_actual = 0.0;
    double worst_expected = 0.0;
};

struct LayerNormCalibrationStats {
    double min_sum_sq = 0.0;
    double avg_sum_sq = 0.0;
    double max_sum_sq = 0.0;
};

double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double bytes_to_mb(std::uint64_t bytes) {
    return static_cast<double>(bytes) / 1.0e6;
}

double micros_to_ms(long long micros) {
    return static_cast<double>(micros) / 1000.0;
}

bool env_flag_enabled(const char* name, bool default_value = false) {
    const char* value = std::getenv(name);
    if (value == nullptr) {
        return default_value;
    }
    std::string normalized(value);
    std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                   [](unsigned char c) {
                       return static_cast<char>(std::tolower(c));
                   });
    return !(normalized == "0" || normalized == "false" ||
             normalized == "off" || normalized == "no");
}

std::string env_string(const char* name, const std::string& fallback) {
    const char* value = std::getenv(name);
    return value == nullptr ? fallback : std::string(value);
}

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double deterministic_value(std::uint64_t& state, double amplitude) {
    const std::uint64_t bits = splitmix64(state);
    const int centered = static_cast<int>(bits % 2001ULL) - 1000;
    return amplitude * static_cast<double>(centered) / 1000.0;
}

double uniform_amplitude_for_std(double stddev) {
    return std::sqrt(3.0) * stddev;
}

HostMatrix make_matrix(std::size_t rows,
                       std::size_t cols,
                       std::uint64_t seed,
                       double amplitude) {
    HostMatrix matrix(rows, std::vector<double>(cols, 0.0));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            matrix[r][c] = deterministic_value(seed, amplitude);
        }
    }
    return matrix;
}

linear::MpcMatrixShares make_matrix_shares(const HostMatrix& plain,
                                           std::uint64_t seed,
                                           double mask_amplitude) {
    const std::size_t rows = ckks_matrix::row_count(plain);
    const std::size_t cols = ckks_matrix::col_count(plain);
    linear::MpcMatrixShares shares;
    shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    shares.p1.assign(rows, std::vector<double>(cols, 0.0));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            shares.p0[r][c] = deterministic_value(seed, mask_amplitude);
            shares.p1[r][c] = plain[r][c] - shares.p0[r][c];
        }
    }
    return shares;
}

linear::MpcMatrixShares add_shares(const linear::MpcMatrixShares& lhs,
                                   const linear::MpcMatrixShares& rhs) {
    const std::size_t rows = ckks_matrix::row_count(lhs.p0);
    const std::size_t cols = ckks_matrix::col_count(lhs.p0);
    if (rows != ckks_matrix::row_count(rhs.p0) ||
        cols != ckks_matrix::col_count(rhs.p0)) {
        throw std::invalid_argument("MPC residual add shape mismatch");
    }
    linear::MpcMatrixShares out = lhs;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            out.p0[r][c] += rhs.p0[r][c];
            out.p1[r][c] += rhs.p1[r][c];
        }
    }
    return out;
}

HostMatrix open_shares(const linear::MpcMatrixShares& shares) {
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    HostMatrix opened(rows, std::vector<double>(cols, 0.0));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            opened[r][c] = shares.p0[r][c] + shares.p1[r][c];
        }
    }
    return opened;
}

double max_abs_matrix(const HostMatrix& matrix) {
    double max_abs = 0.0;
    for (const auto& row : matrix) {
        for (double value : row) {
            max_abs = std::max(max_abs, std::abs(value));
        }
    }
    return max_abs;
}

double max_abs_scores(const std::vector<HostMatrix>& scores) {
    double max_abs = 0.0;
    for (const auto& head : scores) {
        max_abs = std::max(max_abs, max_abs_matrix(head));
    }
    return max_abs;
}

HostMatrix add_matrices(const HostMatrix& lhs, const HostMatrix& rhs) {
    const std::size_t rows = ckks_matrix::row_count(lhs);
    const std::size_t cols = ckks_matrix::col_count(lhs);
    if (rows != ckks_matrix::row_count(rhs) ||
        cols != ckks_matrix::col_count(rhs)) {
        throw std::invalid_argument("plaintext residual add shape mismatch");
    }
    HostMatrix out(rows, std::vector<double>(cols, 0.0));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            out[r][c] = lhs[r][c] + rhs[r][c];
        }
    }
    return out;
}

LayerNormCalibrationStats layernorm_sum_sq_stats(
    const HostMatrix& input,
    const nolinear::EustonLayerNormConfig& config) {
    const std::size_t rows = ckks_matrix::row_count(input);
    const std::size_t cols = ckks_matrix::col_count(input);
    if (rows != config.hidden_size || cols != config.sequence_length) {
        throw std::invalid_argument("LayerNorm calibration input shape mismatch");
    }
    LayerNormCalibrationStats stats;
    stats.min_sum_sq = std::numeric_limits<double>::infinity();
    long double total = 0.0L;
    for (std::size_t token = 0; token < cols; ++token) {
        double mean = 0.0;
        for (std::size_t feature = 0; feature < rows; ++feature) {
            mean += input[feature][token];
        }
        mean /= static_cast<double>(rows);
        long double sum_sq = 0.0L;
        for (std::size_t feature = 0; feature < rows; ++feature) {
            const double centered = input[feature][token] - mean;
            sum_sq += static_cast<long double>(centered) * centered;
        }
        const double value = static_cast<double>(sum_sq);
        stats.min_sum_sq = std::min(stats.min_sum_sq, value);
        stats.max_sum_sq = std::max(stats.max_sum_sq, value);
        total += sum_sq;
    }
    stats.avg_sum_sq = static_cast<double>(total / static_cast<long double>(cols));
    return stats;
}

HostMatrix multiply_left_plain(const HostMatrix& left,
                               const HostMatrix& right) {
    const std::size_t rows = ckks_matrix::row_count(left);
    const std::size_t shared = ckks_matrix::col_count(left);
    const std::size_t cols = ckks_matrix::col_count(right);
    if (shared != ckks_matrix::row_count(right)) {
        throw std::invalid_argument("plaintext matmul shape mismatch");
    }
    HostMatrix out(rows, std::vector<double>(cols, 0.0));
    for (std::ptrdiff_t r = 0; r < static_cast<std::ptrdiff_t>(rows); ++r) {
        for (std::size_t k = 0; k < shared; ++k) {
            const double lhs = left[static_cast<std::size_t>(r)][k];
            if (lhs == 0.0) {
                continue;
            }
            for (std::size_t c = 0; c < cols; ++c) {
                out[static_cast<std::size_t>(r)][c] += lhs * right[k][c];
            }
        }
    }
    return out;
}

ErrorStats compare_matrices(const HostMatrix& actual,
                            const HostMatrix& expected) {
    const std::size_t rows = ckks_matrix::row_count(actual);
    const std::size_t cols = ckks_matrix::col_count(actual);
    if (rows != ckks_matrix::row_count(expected) ||
        cols != ckks_matrix::col_count(expected)) {
        throw std::invalid_argument("MSE comparison shape mismatch");
    }
    ErrorStats stats;
    long double squared = 0.0L;
    long double abs_sum = 0.0L;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            const double diff = actual[r][c] - expected[r][c];
            const double abs_diff = std::abs(diff);
            squared += static_cast<long double>(diff) * diff;
            abs_sum += abs_diff;
            if (abs_diff > stats.max_abs_error) {
                stats.max_abs_error = abs_diff;
                stats.worst_row = r;
                stats.worst_col = c;
                stats.worst_actual = actual[r][c];
                stats.worst_expected = expected[r][c];
            }
        }
    }
    stats.mse = static_cast<double>(
        squared / static_cast<long double>(rows * cols));
    stats.mean_abs_error = static_cast<double>(
        abs_sum / static_cast<long double>(rows * cols));
    return stats;
}

ErrorStats compare_score_matrices(
    const std::vector<HostMatrix>& actual,
    const std::vector<HostMatrix>& expected) {
    if (actual.size() != expected.size()) {
        throw std::invalid_argument("score MSE comparison head count mismatch");
    }
    ErrorStats stats;
    long double squared = 0.0L;
    long double abs_sum = 0.0L;
    std::size_t count = 0;
    for (std::size_t h = 0; h < actual.size(); ++h) {
        const std::size_t rows = ckks_matrix::row_count(actual[h]);
        const std::size_t cols = ckks_matrix::col_count(actual[h]);
        if (rows != ckks_matrix::row_count(expected[h]) ||
            cols != ckks_matrix::col_count(expected[h])) {
            throw std::invalid_argument("score MSE comparison shape mismatch");
        }
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                const double diff = actual[h][r][c] - expected[h][r][c];
                const double abs_diff = std::abs(diff);
                squared += static_cast<long double>(diff) * diff;
                abs_sum += abs_diff;
                ++count;
                if (abs_diff > stats.max_abs_error) {
                    stats.max_abs_error = abs_diff;
                    stats.worst_head = h;
                    stats.worst_row = r;
                    stats.worst_col = c;
                    stats.worst_actual = actual[h][r][c];
                    stats.worst_expected = expected[h][r][c];
                }
            }
        }
    }
    stats.mse = static_cast<double>(
        squared / static_cast<long double>(count));
    stats.mean_abs_error = static_cast<double>(
        abs_sum / static_cast<long double>(count));
    return stats;
}

std::string arg_value(int argc,
                      char** argv,
                      const std::string& prefix,
                      const std::string& fallback) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        if (arg.rfind(prefix, 0) == 0) {
            return arg.substr(prefix.size());
        }
    }
    return fallback;
}

bool has_arg(int argc, char** argv, const std::string& flag) {
    for (int i = 1; i < argc; ++i) {
        if (argv[i] == flag) {
            return true;
        }
    }
    return false;
}

int parse_positive_thread_arg(int argc,
                              char** argv,
                              const std::string& prefix,
                              const std::string& fallback,
                              int max_allowed,
                              const char* label) {
    const int value = std::stoi(arg_value(argc, argv, prefix, fallback));
    if (value < 1) {
        throw std::invalid_argument(std::string(label) + " must be positive");
    }
    return std::min(value, max_allowed);
}

std::string modulus_bits_to_string(const std::vector<int>& bits) {
    std::string out = "{";
    for (std::size_t i = 0; i < bits.size(); ++i) {
        if (i != 0) {
            out += ",";
        }
        out += std::to_string(bits[i]);
    }
    out += "}";
    return out;
}

void apply_score_attention_sinc_variant(
    const std::string& variant,
    linear::LinearScoreConfig& score_config,
    linear::AttentionHeadConfig& attention_config) {
    if (variant == "8192" || variant == "original" || variant == "default") {
        score_config.poly_modulus_degree = 8192;
        score_config.coeff_modulus_bits = {60, 40, 60};
        score_config.scale_bits = 40;
        attention_config.poly_modulus_degree = 8192;
        attention_config.coeff_modulus_bits = {60, 40, 60};
        attention_config.scale_bits = 40;
        return;
    }
    if (variant == "4096_30") {
        score_config.poly_modulus_degree = 4096;
        score_config.coeff_modulus_bits = {39, 30, 39};
        score_config.scale_bits = 30;
        attention_config.poly_modulus_degree = 4096;
        attention_config.coeff_modulus_bits = {39, 30, 39};
        attention_config.scale_bits = 30;
        return;
    }
    if (variant == "4096_32") {
        score_config.poly_modulus_degree = 4096;
        score_config.coeff_modulus_bits = {38, 32, 38};
        score_config.scale_bits = 32;
        attention_config.poly_modulus_degree = 4096;
        attention_config.coeff_modulus_bits = {38, 32, 38};
        attention_config.scale_bits = 32;
        return;
    }
    throw std::invalid_argument(
        "--score-sinc-variant must be one of 8192, 4096_30, or 4096_32");
}

std::uint64_t qkv_comm(const linear::LinearQkvResult& result) {
    if (result.stack_fused) {
        return result.input_mpc_to_coeff_rlwe.total_comm_bytes +
               result.stack_profile.output_rlwe_to_mpc.total_comm_bytes;
    }
    return result.input_mpc_to_coeff_rlwe.total_comm_bytes +
           result.q_profile.output_rlwe_to_mpc.total_comm_bytes +
           result.k_profile.output_rlwe_to_mpc.total_comm_bytes +
           result.v_profile.output_rlwe_to_mpc.total_comm_bytes;
}

std::uint64_t linear_score_comm(const linear::LinearScoreResult& result) {
    return result.qk_slot_rlwe_to_mpc.total_comm_bytes +
           result.mpc_to_sinc.total_comm_bytes +
           result.sinc_to_mpc.total_comm_bytes;
}

std::uint64_t softmax_comm(const nolinear::EustonSoftmaxResult& result) {
    return result.mpc_to_slot_rlwe.online_comm_bytes +
           result.he_exp.online_comm_bytes +
           result.he_rotation_sum.online_comm_bytes +
           result.he_inverse.online_comm_bytes +
           result.he_normalize.online_comm_bytes +
           result.slot_rlwe_to_mpc.online_comm_bytes;
}

std::uint64_t attention_head_comm(const linear::AttentionHeadResult& result) {
    return result.v_slot_rlwe_to_mpc.total_comm_bytes +
           result.mpc_to_sinc.total_comm_bytes +
           result.sinc_to_mpc.total_comm_bytes;
}

std::uint64_t multi_head_comm(const linear::MultiHeadAttentionResult& result) {
    return result.input_mpc_to_coeff_rlwe.total_comm_bytes +
           result.projection.output_rlwe_to_mpc.total_comm_bytes;
}

std::uint64_t layernorm_comm(const nolinear::EustonLayerNormResult& result) {
    return result.mpc_to_slot_rlwe.online_comm_bytes +
           result.he_center.online_comm_bytes +
           result.he_square_sum.online_comm_bytes +
           result.he_sqrt.online_comm_bytes +
           result.he_inverse.online_comm_bytes +
           result.he_normalize.online_comm_bytes +
           result.slot_rlwe_to_mpc.online_comm_bytes;
}

std::uint64_t fc1_comm(const linear::LinearFc1Result& result) {
    return result.input_mpc_to_coeff_rlwe.total_comm_bytes +
           result.projection.output_rlwe_to_mpc.total_comm_bytes;
}

std::uint64_t gelu_comm(const nolinear::MoaiGeluResult& result) {
    return result.mpc_to_slot_rlwe.online_comm_bytes +
           result.he_polynomial.online_comm_bytes +
           result.slot_rlwe_to_mpc.online_comm_bytes;
}

std::uint64_t fc2_comm(const linear::LinearFc2Result& result) {
    return result.input_mpc_to_coeff_rlwe.total_comm_bytes +
           result.projection.output_rlwe_to_mpc.total_comm_bytes;
}

void print_stage(const StageSummary& stage) {
    std::cout << std::left << std::setw(34) << stage.name
              << " time_ms=" << std::right << std::setw(12)
              << std::fixed << std::setprecision(3) << stage.ms
              << " comm_MB=" << std::setw(10)
              << bytes_to_mb(stage.comm_bytes)
              << " socket_comm_MB=" << std::setw(10)
              << bytes_to_mb(stage.socket_comm_bytes) << '\n';
}

void print_conversion_detail(const std::string& prefix,
                             const linear::ConversionProfile& profile) {
    std::cout << "  " << std::left << std::setw(30) << prefix
              << " time_ms=" << std::right << std::setw(10)
              << std::fixed << std::setprecision(3) << profile.total_ms
              << " comm_MB=" << std::setw(9)
              << bytes_to_mb(profile.total_comm_bytes) << '\n';
}

void append_conversion(std::vector<ConversionSummary>& conversions,
                       const std::string& name,
                       double ms,
                       std::uint64_t comm_bytes) {
    conversions.push_back({name, ms, comm_bytes});
}

void append_conversion(std::vector<ConversionSummary>& conversions,
                       const std::string& name,
                       const linear::ConversionProfile& profile) {
    append_conversion(
        conversions, name, profile.total_ms, profile.total_comm_bytes);
}

void append_conversion_if_active(
    std::vector<ConversionSummary>& conversions,
    const std::string& name,
    const linear::ConversionProfile& profile) {
    if (profile.total_ms != 0.0 || profile.total_comm_bytes != 0) {
        append_conversion(conversions, name, profile);
    }
}

std::vector<ConversionSummary> collect_encoder_conversions(
    const linear::LinearQkvResult& qkv,
    const linear::LinearScoreResult& score,
    const nolinear::EustonSoftmaxResult& softmax,
    const linear::AttentionHeadResult& attention,
    const linear::MultiHeadAttentionResult& mha,
    const nolinear::EustonLayerNormResult& layernorm1,
    const linear::LinearFc1Result& fc1,
    const nolinear::MoaiGeluResult& gelu,
    const linear::LinearFc2Result& fc2,
    const nolinear::EustonLayerNormResult& layernorm2) {
    std::vector<ConversionSummary> conversions;
    append_conversion(conversions, "Attention layer MPC->coeff-RLWE",
                      qkv.input_mpc_to_coeff_rlwe);
    if (qkv.stack_fused) {
        append_conversion(conversions, "Attention layer coeff-RLWE->MPC",
                          qkv.stack_profile.output_rlwe_to_mpc);
    } else {
        append_conversion(conversions, "Q coeff-RLWE->MPC",
                          qkv.q_profile.output_rlwe_to_mpc);
        append_conversion(conversions, "K coeff-RLWE->MPC",
                          qkv.k_profile.output_rlwe_to_mpc);
        append_conversion(conversions, "V coeff-RLWE->MPC",
                          qkv.v_profile.output_rlwe_to_mpc);
    }
    append_conversion_if_active(
        conversions, "Attention score Q/K slot-RLWE->MPC",
        score.qk_slot_rlwe_to_mpc);
    append_conversion(conversions, "Attention score MPC->SinC",
                      score.mpc_to_sinc);
    append_conversion(conversions, "Attention score SinC->MPC",
                      score.sinc_to_mpc);
    append_conversion(conversions, "Softmax MPC->slot-RLWE",
                      softmax.mpc_to_slot_rlwe.online_ms,
                      softmax.mpc_to_slot_rlwe.online_comm_bytes);
    append_conversion(conversions, "Softmax slot-RLWE->MPC",
                      softmax.slot_rlwe_to_mpc.online_ms,
                      softmax.slot_rlwe_to_mpc.online_comm_bytes);
    append_conversion_if_active(
        conversions, "Attention head V slot-RLWE->MPC",
        attention.v_slot_rlwe_to_mpc);
    append_conversion(conversions, "Attention head MPC->SinC",
                      attention.mpc_to_sinc);
    append_conversion(conversions, "Attention head SinC->MPC",
                      attention.sinc_to_mpc);
    append_conversion(conversions, "Multi-head attention MPC->coeff-RLWE",
                      mha.input_mpc_to_coeff_rlwe);
    append_conversion(conversions, "Multi-head attention coeff-RLWE->MPC",
                      mha.projection.output_rlwe_to_mpc);
    append_conversion(conversions, "LayerNorm1 MPC->slot-RLWE",
                      layernorm1.mpc_to_slot_rlwe.online_ms,
                      layernorm1.mpc_to_slot_rlwe.online_comm_bytes);
    append_conversion(conversions, "LayerNorm1 slot-RLWE->MPC",
                      layernorm1.slot_rlwe_to_mpc.online_ms,
                      layernorm1.slot_rlwe_to_mpc.online_comm_bytes);
    append_conversion(conversions, "FC1 MPC->coeff-RLWE",
                      fc1.input_mpc_to_coeff_rlwe);
    append_conversion(conversions, "FC1 coeff-RLWE->MPC",
                      fc1.projection.output_rlwe_to_mpc);
    append_conversion(conversions, "GELU MPC->slot-RLWE",
                      gelu.mpc_to_slot_rlwe.online_ms,
                      gelu.mpc_to_slot_rlwe.online_comm_bytes);
    append_conversion(conversions, "GELU slot-RLWE->MPC",
                      gelu.slot_rlwe_to_mpc.online_ms,
                      gelu.slot_rlwe_to_mpc.online_comm_bytes);
    append_conversion(conversions, "FC2 MPC->coeff-RLWE",
                      fc2.input_mpc_to_coeff_rlwe);
    append_conversion(conversions, "FC2 coeff-RLWE->MPC",
                      fc2.projection.output_rlwe_to_mpc);
    append_conversion(conversions, "LayerNorm2 MPC->slot-RLWE",
                      layernorm2.mpc_to_slot_rlwe.online_ms,
                      layernorm2.mpc_to_slot_rlwe.online_comm_bytes);
    append_conversion(conversions, "LayerNorm2 slot-RLWE->MPC",
                      layernorm2.slot_rlwe_to_mpc.online_ms,
                      layernorm2.slot_rlwe_to_mpc.online_comm_bytes);
    return conversions;
}

double profile_stage_ms(const std::vector<StageSummary>& stages) {
    double total = 0.0;
    for (const auto& stage : stages) {
        total += stage.ms;
    }
    return total;
}

std::uint64_t profile_stage_comm(
    const std::vector<StageSummary>& stages) {
    std::uint64_t total = 0;
    for (const auto& stage : stages) {
        total += stage.comm_bytes;
    }
    return total;
}

double profile_conversion_ms(
    const std::vector<ConversionSummary>& conversions) {
    double total = 0.0;
    for (const auto& conversion : conversions) {
        total += conversion.ms;
    }
    return total;
}

std::uint64_t profile_conversion_comm(
    const std::vector<ConversionSummary>& conversions) {
    std::uint64_t total = 0;
    for (const auto& conversion : conversions) {
        total += conversion.comm_bytes;
    }
    return total;
}

void add_aggregate_conversion(
    std::vector<ConversionSummary>& aggregate,
    const ConversionSummary& conversion) {
    for (auto& current : aggregate) {
        if (current.name == conversion.name) {
            current.ms += conversion.ms;
            current.comm_bytes += conversion.comm_bytes;
            return;
        }
    }
    aggregate.push_back(conversion);
}

void print_encoder_stage_breakdown(
    std::size_t layer,
    const std::vector<StageSummary>& stages) {
    static const std::vector<std::string> expected_names = {
        "Attention layer", "Attention score", "Softmax", "Attention head",
        "Multi-head attention", "LayerNorm1", "FC1", "GELU", "FC2",
        "LayerNorm2"};
    if (stages.size() != expected_names.size()) {
        throw std::runtime_error(
            "encoder stage profile must contain exactly ten stages");
    }
    std::cout << "encoder stage breakdown layer=" << layer << ":\n";
    for (std::size_t i = 0; i < stages.size(); ++i) {
        if (stages[i].name != expected_names[i]) {
            throw std::runtime_error(
                "encoder stage profile order/name mismatch at index " +
                std::to_string(i));
        }
        std::cout << "[stage-profile] layer=" << layer
                  << " stage=\"" << stages[i].name << "\""
                  << " time_ms=" << std::fixed << std::setprecision(3)
                  << stages[i].ms
                  << " comm_MB=" << bytes_to_mb(stages[i].comm_bytes)
                  << " socket_comm_MB="
                  << bytes_to_mb(stages[i].socket_comm_bytes)
                  << '\n';
    }
}

void print_conversion_breakdown(
    const std::string& scope,
    const std::vector<ConversionSummary>& conversions) {
    std::cout << "conversion breakdown " << scope << ":\n";
    for (const auto& conversion : conversions) {
        std::cout << "[conversion-profile] " << scope
                  << " bridge=\"" << conversion.name << "\""
                  << " time_ms=" << std::fixed << std::setprecision(3)
                  << conversion.ms
                  << " comm_MB=" << bytes_to_mb(conversion.comm_bytes)
                  << '\n';
    }
    std::cout << "[conversion-profile-total] " << scope
              << " time_ms=" << profile_conversion_ms(conversions)
              << " comm_MB="
              << bytes_to_mb(profile_conversion_comm(conversions))
              << " accounting=party_sent_payload_only" << '\n';
}

PhaseSummary make_phase_summary(
    const std::vector<StageSummary>& stages,
    const std::vector<ConversionSummary>& conversions) {
    const double stage_ms = profile_stage_ms(stages);
    const double conversion_ms = profile_conversion_ms(conversions);
    const std::uint64_t stage_comm = profile_stage_comm(stages);
    const std::uint64_t conversion_comm =
        profile_conversion_comm(conversions);
    if (conversion_ms > stage_ms + 1.0) {
        throw std::runtime_error(
            "HE/MPC conversion time exceeds profiled encoder stage time");
    }
    if (conversion_comm != stage_comm) {
        throw std::runtime_error(
            "HE/MPC conversion communication does not match encoder communication");
    }
    PhaseSummary summary;
    summary.conversion_ms = std::min(conversion_ms, stage_ms);
    summary.he_compute_ms = stage_ms - summary.conversion_ms;
    summary.conversion_comm_bytes = conversion_comm;
    summary.he_compute_comm_bytes = stage_comm - conversion_comm;
    return summary;
}

void print_phase_breakdown(const std::string& scope,
                           const PhaseSummary& phase) {
    std::cout << "two-phase breakdown " << scope << ":\n";
    std::cout << "[phase-profile] " << scope
              << " phase=\"HE compute\" time_ms=" << std::fixed
              << std::setprecision(3) << phase.he_compute_ms
              << " comm_MB=" << bytes_to_mb(phase.he_compute_comm_bytes)
              << '\n';
    std::cout << "[phase-profile] " << scope
              << " phase=\"HE/MPC conversion\" time_ms="
              << phase.conversion_ms
              << " comm_MB=" << bytes_to_mb(phase.conversion_comm_bytes)
              << '\n';
    std::cout << "[phase-profile-total] " << scope
              << " time_ms="
              << (phase.he_compute_ms + phase.conversion_ms)
              << " comm_MB="
              << bytes_to_mb(phase.he_compute_comm_bytes +
                             phase.conversion_comm_bytes)
              << " accounting_status=PASS\n";
}

void print_profile_step(const std::string& name,
                        double ms,
                        std::uint64_t comm_bytes = 0,
                        const std::string& note = "") {
    std::cout << "    " << std::left << std::setw(38) << name
              << " time_ms=" << std::right << std::setw(10)
              << std::fixed << std::setprecision(3) << ms
              << " comm_MB=" << std::setw(9)
              << bytes_to_mb(comm_bytes);
    if (!note.empty()) {
        std::cout << " " << note;
    }
    std::cout << '\n';
}

void print_ptct_detail(const std::string& prefix,
                       const ckks_matrix::PtCtTimingStats& stats) {
    std::cout << "  " << prefix << " PT-CT / ModPack:\n";
    print_profile_step("RLWE->MLWE decompose",
                       micros_to_ms(stats.rlwe_to_mlwe_micros));
    print_profile_step(
        "plaintext U encode", micros_to_ms(stats.plain_encode_micros), 0,
        stats.plain_encode_cache_hit ? "cache_hit=1" : "cache_hit=0");
    print_profile_step("PP-MM setup",
                       micros_to_ms(stats.ppmm_setup_micros));
    print_profile_step("UB = U * B", micros_to_ms(stats.ub_micros));
    print_profile_step("UA = U * A", micros_to_ms(stats.ua_micros));
    print_profile_step("MLWE rescale",
                       micros_to_ms(stats.mlwe_rescale_micros));
    print_profile_step(
        "ModPack key upload",
        micros_to_ms(stats.modpack_key_upload_micros), 0,
        stats.modpack_key_cache_hit ? "cache_hit=1" : "cache_hit=0");
    print_profile_step("ModPack MLWE->RLWE",
                       micros_to_ms(stats.mlwe_to_rlwe_micros));
}

template <typename ProjectionProfile>
void print_linear_projection_profile(const std::string& prefix,
                                     const ProjectionProfile& profile) {
    print_ptct_detail(prefix, profile.ptct);
    print_profile_step(prefix + " coeff-RLWE->MPC",
                       profile.output_rlwe_to_mpc.total_ms,
                       profile.output_rlwe_to_mpc.total_comm_bytes);
    print_profile_step(prefix + " projection total", profile.total_ms);
}

void print_qkv_operator_profile(const linear::LinearQkvResult& result) {
    std::cout << "[op-profile] QKV stack_fused="
              << (result.stack_fused ? 1 : 0)
              << " total_ms=" << std::fixed << std::setprecision(3)
              << result.total_ms
              << " comm_MB=" << bytes_to_mb(qkv_comm(result)) << '\n';
    print_profile_step("input MPC->coeff-RLWE",
                       result.input_mpc_to_coeff_rlwe.total_ms,
                       result.input_mpc_to_coeff_rlwe.total_comm_bytes);
    print_ptct_detail("shared input", result.shared_input_decomp);
    if (result.stack_fused) {
        print_linear_projection_profile("QKV fused stack",
                                        result.stack_profile);
    } else {
        print_linear_projection_profile("Q", result.q_profile);
        print_linear_projection_profile("K", result.k_profile);
        print_linear_projection_profile("V", result.v_profile);
    }
}

void print_fc1_operator_profile(const linear::LinearFc1Result& result) {
    std::cout << "[op-profile] FC1 total_ms=" << std::fixed
              << std::setprecision(3) << result.total_ms
              << " comm_MB=" << bytes_to_mb(fc1_comm(result)) << '\n';
    print_profile_step("input MPC->coeff-RLWE",
                       result.input_mpc_to_coeff_rlwe.total_ms,
                       result.input_mpc_to_coeff_rlwe.total_comm_bytes);
    print_ptct_detail("input", result.input_decomp);
    print_linear_projection_profile("FC1", result.projection);
}

void print_fc2_operator_profile(const linear::LinearFc2Result& result) {
    std::cout << "[op-profile] FC2 total_ms=" << std::fixed
              << std::setprecision(3) << result.total_ms
              << " comm_MB=" << bytes_to_mb(fc2_comm(result)) << '\n';
    print_profile_step("input MPC->coeff-RLWE",
                       result.input_mpc_to_coeff_rlwe.total_ms,
                       result.input_mpc_to_coeff_rlwe.total_comm_bytes);
    print_ptct_detail("input", result.input_decomp);
    print_linear_projection_profile("FC2", result.projection);
}

void print_mha_operator_profile(
    const linear::MultiHeadAttentionResult& result) {
    std::cout << "[op-profile] Multi-head attention total_ms=" << std::fixed
              << std::setprecision(3) << result.total_ms
              << " comm_MB=" << bytes_to_mb(multi_head_comm(result)) << '\n';
    print_profile_step("input MPC->coeff-RLWE",
                       result.input_mpc_to_coeff_rlwe.total_ms,
                       result.input_mpc_to_coeff_rlwe.total_comm_bytes);
    print_ptct_detail("input", result.input_decomp);
    print_linear_projection_profile("MHA output projection",
                                    result.projection);
}

ckks_matrix::RlweBatchCcmmStats aggregate_ccmm_stats(
    const std::vector<linear::LinearScoreChunkProfile>& chunks) {
    ckks_matrix::RlweBatchCcmmStats total;
    for (const auto& chunk : chunks) {
        total.right_cmt_ms += chunk.ccmm_stats.right_cmt_ms;
        total.ppmm_ms += chunk.ccmm_stats.ppmm_ms;
        total.first_result_cmt_ms += chunk.ccmm_stats.first_result_cmt_ms;
        total.second_result_cmt_ms += chunk.ccmm_stats.second_result_cmt_ms;
        total.relin_ms += chunk.ccmm_stats.relin_ms;
        total.combine_rescale_ms += chunk.ccmm_stats.combine_rescale_ms;
    }
    return total;
}

ckks_matrix::RlweBatchCcmmStats aggregate_ccmm_stats(
    const std::vector<linear::AttentionHeadChunkProfile>& chunks) {
    ckks_matrix::RlweBatchCcmmStats total;
    for (const auto& chunk : chunks) {
        total.right_cmt_ms += chunk.ccmm_stats.right_cmt_ms;
        total.ppmm_ms += chunk.ccmm_stats.ppmm_ms;
        total.first_result_cmt_ms += chunk.ccmm_stats.first_result_cmt_ms;
        total.second_result_cmt_ms += chunk.ccmm_stats.second_result_cmt_ms;
        total.relin_ms += chunk.ccmm_stats.relin_ms;
        total.combine_rescale_ms += chunk.ccmm_stats.combine_rescale_ms;
    }
    return total;
}

void print_ccmm_stats(const std::string& prefix,
                      const ckks_matrix::RlweBatchCcmmStats& stats) {
    std::cout << "  " << prefix << " batch-CCMM:\n";
    print_profile_step("right CMT", stats.right_cmt_ms);
    print_profile_step("PP-MM / encrypted matmul", stats.ppmm_ms);
    print_profile_step("first result CMT", stats.first_result_cmt_ms);
    print_profile_step("second result CMT", stats.second_result_cmt_ms);
    print_profile_step("relinearize", stats.relin_ms);
    print_profile_step("combine + rescale", stats.combine_rescale_ms);
}

void print_score_operator_profile(const linear::LinearScoreResult& result) {
    std::cout << "[op-profile] Attention score chunks="
              << result.chunks.size()
              << " total_ms=" << std::fixed << std::setprecision(3)
              << result.total_ms
              << " comm_MB=" << bytes_to_mb(linear_score_comm(result))
              << '\n';
    print_profile_step("Q/K slot-RLWE->MPC bridge",
                       result.qk_slot_rlwe_to_mpc.total_ms,
                       result.qk_slot_rlwe_to_mpc.total_comm_bytes);
    print_profile_step("MPC->SinC total", result.mpc_to_sinc.total_ms,
                       result.mpc_to_sinc.total_comm_bytes);
    print_ccmm_stats("Attention score", aggregate_ccmm_stats(result.chunks));
    print_profile_step("CCMM measured total", result.total_ccmm_ms);
    print_profile_step("SinC->MPC total", result.sinc_to_mpc.total_ms,
                       result.sinc_to_mpc.total_comm_bytes);
}

void print_attention_operator_profile(
    const linear::AttentionHeadResult& result) {
    std::cout << "[op-profile] Attention head chunks="
              << result.chunks.size()
              << " total_ms=" << std::fixed << std::setprecision(3)
              << result.total_ms
              << " comm_MB=" << bytes_to_mb(attention_head_comm(result))
              << '\n';
    print_profile_step("V slot-RLWE->MPC bridge",
                       result.v_slot_rlwe_to_mpc.total_ms,
                       result.v_slot_rlwe_to_mpc.total_comm_bytes);
    print_profile_step("MPC->SinC total", result.mpc_to_sinc.total_ms,
                       result.mpc_to_sinc.total_comm_bytes);
    print_ccmm_stats("Attention head", aggregate_ccmm_stats(result.chunks));
    print_profile_step("CCMM measured total", result.total_ccmm_ms);
    print_profile_step("SinC->MPC total", result.sinc_to_mpc.total_ms,
                       result.sinc_to_mpc.total_comm_bytes);
}

void print_softmax_operator_profile(
    const nolinear::EustonSoftmaxResult& result) {
    std::cout << "[op-profile] softmax_euston cts="
              << result.slot_ciphertexts
              << " rotations_per_ct=" << result.rotations_per_ciphertext
              << " total_rotations=" << result.total_rotations
              << " total_ms=" << std::fixed << std::setprecision(3)
              << result.total_ms
              << " comm_MB=" << bytes_to_mb(softmax_comm(result)) << '\n';
    print_profile_step("MPC->slot-RLWE",
                       result.mpc_to_slot_rlwe.online_ms,
                       result.mpc_to_slot_rlwe.online_comm_bytes);
    print_profile_step("HE exp approximation", result.he_exp.online_ms,
                       result.he_exp.online_comm_bytes);
    print_profile_step("HE rotation sum", result.he_rotation_sum.online_ms,
                       result.he_rotation_sum.online_comm_bytes);
    print_profile_step("HE inverse", result.he_inverse.online_ms,
                       result.he_inverse.online_comm_bytes);
    print_profile_step("HE normalize", result.he_normalize.online_ms,
                       result.he_normalize.online_comm_bytes);
    print_profile_step("slot-RLWE->MPC",
                       result.slot_rlwe_to_mpc.online_ms,
                       result.slot_rlwe_to_mpc.online_comm_bytes);
}

void print_layernorm_operator_profile(
    const std::string& name,
    const nolinear::EustonLayerNormResult& result) {
    std::cout << "[op-profile] " << name
              << " cts=" << result.slot_ciphertexts
              << " groups_per_ct=" << result.groups_per_ciphertext
              << " rotations_per_sum=" << result.rotations_per_sum
              << " total_rotations=" << result.total_rotations
              << " total_ms=" << std::fixed << std::setprecision(3)
              << result.total_ms
              << " comm_MB=" << bytes_to_mb(layernorm_comm(result)) << '\n';
    print_profile_step("MPC->slot-RLWE",
                       result.mpc_to_slot_rlwe.online_ms,
                       result.mpc_to_slot_rlwe.online_comm_bytes);
    print_profile_step("HE center", result.he_center.online_ms,
                       result.he_center.online_comm_bytes);
    print_profile_step("HE square + sum", result.he_square_sum.online_ms,
                       result.he_square_sum.online_comm_bytes);
    print_profile_step("HE sqrt", result.he_sqrt.online_ms,
                       result.he_sqrt.online_comm_bytes);
    print_profile_step("HE inverse", result.he_inverse.online_ms,
                       result.he_inverse.online_comm_bytes);
    print_profile_step("HE normalize", result.he_normalize.online_ms,
                       result.he_normalize.online_comm_bytes);
    print_profile_step("slot-RLWE->MPC",
                       result.slot_rlwe_to_mpc.online_ms,
                       result.slot_rlwe_to_mpc.online_comm_bytes);
}

void print_gelu_operator_profile(const nolinear::MoaiGeluResult& result) {
    std::cout << "[op-profile] GELU cts=" << result.slot_ciphertexts
              << " groups_per_ct=" << result.groups_per_ciphertext
              << " total_ms=" << std::fixed << std::setprecision(3)
              << result.total_ms
              << " comm_MB=" << bytes_to_mb(gelu_comm(result)) << '\n';
    print_profile_step("MPC->slot-RLWE",
                       result.mpc_to_slot_rlwe.online_ms,
                       result.mpc_to_slot_rlwe.online_comm_bytes);
    print_profile_step("HE input scale", result.he_polynomial.input_scale_ms);
    print_profile_step("HE power ladder",
                       result.he_polynomial.power_ladder_ms);
    print_profile_step("HE cross powers",
                       result.he_polynomial.power_cross_ms);
    print_profile_step("HE term modswitch/plainmul",
                       result.he_polynomial.term_plainmul_ms);
    print_profile_step("HE term batched rescale",
                       result.he_polynomial.term_rescale_ms);
    print_profile_step("HE term add", result.he_polynomial.term_add_ms);
    print_profile_step("HE const add", result.he_polynomial.const_add_ms);
    print_profile_step("HE polynomial total",
                       result.he_polynomial.online_ms,
                       result.he_polynomial.online_comm_bytes);
    print_profile_step("slot-RLWE->MPC",
                       result.slot_rlwe_to_mpc.online_ms,
                       result.slot_rlwe_to_mpc.online_comm_bytes);
}

void print_encoder_operator_profiles(
    const linear::LinearQkvResult& qkv,
    const linear::LinearScoreResult& score,
    const nolinear::EustonSoftmaxResult& softmax,
    const linear::AttentionHeadResult& attention,
    const linear::MultiHeadAttentionResult& mha,
    const nolinear::EustonLayerNormResult& layernorm1,
    const linear::LinearFc1Result& fc1,
    const nolinear::MoaiGeluResult& gelu,
    const linear::LinearFc2Result& fc2,
    const nolinear::EustonLayerNormResult& layernorm2) {
    std::cout << "operator step profile:\n";
    print_qkv_operator_profile(qkv);
    print_score_operator_profile(score);
    print_softmax_operator_profile(softmax);
    print_attention_operator_profile(attention);
    print_mha_operator_profile(mha);
    print_layernorm_operator_profile("LayerNorm 1", layernorm1);
    print_fc1_operator_profile(fc1);
    print_gelu_operator_profile(gelu);
    print_fc2_operator_profile(fc2);
    print_layernorm_operator_profile("LayerNorm 2", layernorm2);
}

void print_matrix_error(const std::string& name, const ErrorStats& stats) {
    std::cout << std::left << std::setw(34) << name
              << std::scientific << std::setprecision(6)
              << " mse=" << stats.mse
              << " max_abs_error=" << stats.max_abs_error
              << " worst=(" << stats.worst_row << ','
              << stats.worst_col << ")"
              << " actual=" << stats.worst_actual
              << " expected=" << stats.worst_expected
              << '\n';
}

void print_score_error(const std::string& name, const ErrorStats& stats) {
    std::cout << std::left << std::setw(34) << name
              << std::scientific << std::setprecision(6)
              << " mse=" << stats.mse
              << " max_abs_error=" << stats.max_abs_error
              << " worst=(head " << stats.worst_head << ','
              << stats.worst_row << ',' << stats.worst_col << ")"
              << " actual=" << stats.worst_actual
              << " expected=" << stats.worst_expected
              << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string model = arg_value(argc, argv, "--model=", "bert-large");
        const std::size_t seq =
            static_cast<std::size_t>(std::stoull(arg_value(argc, argv, "--seq=", "128")));
        if (model == "gpt2") {
            if (seq != 64) {
                throw std::invalid_argument(
                    "demo_encoder_layer supports gpt2 --seq=64");
            }
        } else if (model == "bert-base") {
            if (seq != 128) {
                throw std::invalid_argument(
                    "demo_encoder_layer supports bert-base --seq=128");
            }
        } else if (model == "bert-large") {
            if (seq != 128) {
                throw std::invalid_argument(
                    "demo_encoder_layer supports bert-large --seq=128 with softmax_euston");
            }
        } else {
            throw std::invalid_argument(
                "--model must be gpt2, bert-base, or bert-large");
        }
        const std::string legacy_threads =
            arg_value(argc, argv, "--threads=", "");
        const int he_threads = parse_positive_thread_arg(
            argc, argv, "--he-threads=",
            legacy_threads.empty() ? "64" : legacy_threads,
            64, "HE threads");
        const int mpc_threads = parse_positive_thread_arg(
            argc, argv, "--mpc-threads=",
            legacy_threads.empty() ? "32" : legacy_threads,
            32, "MPC threads");
        const bool verbose = has_arg(argc, argv, "--verbose");
        const bool profile_ops =
            has_arg(argc, argv, "--profile-ops") ||
            env_flag_enabled("CHAMELEON_PROFILE_OPS", false);
        const runtime::TwoPartyConfig two_party_config =
            runtime::parse_two_party_config(argc, argv);
        std::unique_ptr<runtime::TwoPartyRuntime> two_party;
        if (two_party_config.enabled) {
            two_party = std::make_unique<runtime::TwoPartyRuntime>(two_party_config);
        }
        runtime::ScopedActiveRuntime active_runtime(two_party.get());
        const bool qkv_stack_fusion =
            !has_arg(argc, argv, "--no-qkv-stack-fusion");
        const bool qkv_parallel =
            !qkv_stack_fusion && !two_party &&
            has_arg(argc, argv, "--parallel-qkv") &&
            !has_arg(argc, argv, "--no-parallel-qkv");
        const int qkv_projection_threads = parse_positive_thread_arg(
            argc, argv, "--qkv-projection-threads=",
            std::to_string(qkv_parallel
                ? std::max(1, he_threads / 3)
                : he_threads),
            he_threads, "QKV projection threads");

        linear::LinearQkvConfig qkv_config;
        linear::LinearScoreConfig score_config;
        nolinear::EustonSoftmaxConfig softmax_config;
        linear::AttentionHeadConfig attention_config;
        linear::MultiHeadAttentionConfig mha_config;
        nolinear::EustonLayerNormConfig layernorm_config;
        linear::LinearFc1Config fc1_config;
        nolinear::MoaiGeluConfig gelu_config;
        linear::LinearFc2Config fc2_config;

        if (model == "gpt2") {
            qkv_config = linear::gpt2_64_config();
            score_config = linear::gpt2_64_score_config();
            softmax_config = nolinear::gpt2_64_euston_softmax_config();
            attention_config = linear::gpt2_64_attention_head_config();
            mha_config = linear::gpt2_64_multi_head_attention_config();
            layernorm_config = nolinear::gpt2_64_euston_layernorm_config();
            fc1_config = linear::gpt2_64_linear_fc1_config();
            gelu_config = nolinear::gpt2_64_moai_gelu_config();
            fc2_config = linear::gpt2_64_linear_fc2_config();
        } else if (model == "bert-base") {
            qkv_config = linear::bert_base_128_config();
            score_config = linear::bert_base_128_score_config();
            softmax_config = nolinear::bert_base_128_euston_softmax_config();
            attention_config = linear::bert_base_128_attention_head_config();
            mha_config = linear::bert_base_128_multi_head_attention_config();
            layernorm_config = nolinear::bert_base_128_euston_layernorm_config();
            fc1_config = linear::bert_base_128_linear_fc1_config();
            gelu_config = nolinear::bert_base_128_moai_gelu_config();
            fc2_config = linear::bert_base_128_linear_fc2_config();
        } else {
            qkv_config = linear::bert_large_128_config();
            score_config = linear::bert_large_128_score_config();
            softmax_config = nolinear::bert_large_128_euston_softmax_config();
            attention_config = linear::bert_large_128_attention_head_config();
            mha_config = linear::bert_large_128_multi_head_attention_config();
            layernorm_config = nolinear::bert_large_128_euston_layernorm_config();
            fc1_config = linear::bert_large_128_linear_fc1_config();
            gelu_config = nolinear::bert_large_128_moai_gelu_config();
            fc2_config = linear::bert_large_128_linear_fc2_config();
        }

        qkv_config.branch_threads = qkv_projection_threads;
        qkv_config.branch_openmp = qkv_projection_threads > 1;
        qkv_config.parallel_projections = qkv_parallel;
        qkv_config.stack_fusion = qkv_stack_fusion;

        score_config.sinc_pack_column_threads = mpc_threads;
        const std::string score_sinc_variant =
            arg_value(argc, argv, "--score-sinc-variant=", "4096_32");

        softmax_config.he_threads = he_threads;
        softmax_config.mpc_threads = mpc_threads;
        softmax_config.attention_score_scale = 1.0 / std::sqrt(
            static_cast<double>(score_config.head_dim));
        softmax_config.public_exp_shift = 4.0;

        attention_config.sinc_pack_column_threads = mpc_threads;
        apply_score_attention_sinc_variant(
            score_sinc_variant, score_config, attention_config);

        mha_config.branch_threads = he_threads;
        mha_config.branch_openmp = he_threads > 1;

        layernorm_config.he_threads = he_threads;
        layernorm_config.mpc_threads = mpc_threads;

        fc1_config.branch_threads = he_threads;
        fc1_config.branch_openmp = he_threads > 1;

        gelu_config.he_threads = he_threads;
        gelu_config.mpc_threads = mpc_threads;

        fc2_config.branch_threads = he_threads;
        fc2_config.branch_openmp = he_threads > 1;

        std::cout << "demo_encoder_layer: model=" << model
                  << " seq=" << seq
                  << " hidden=" << qkv_config.hidden_size
                  << " intermediate=" << fc1_config.intermediate_size
                  << " heads=" << score_config.num_heads
                  << " he_threads=" << he_threads
                  << " mpc_threads=" << mpc_threads
                  << " qkv_stack_fusion="
                  << (qkv_stack_fusion ? "true" : "false")
                  << " qkv_parallel=" << (qkv_parallel ? "true" : "false")
                  << " qkv_projection_threads=" << qkv_projection_threads
                  << " softmax=softmax_euston_mpc"
                  << " score_sinc_variant=" << score_sinc_variant
                  << " two_party="
                  << (two_party ? runtime::party_name(two_party->party())
                                : "disabled")
                  << " patched_seal="
                  << "false"
                  << '\n';
        std::cout << "[communication-accounting] comm_MB="
                  << "party_sent_payload_only recv_bytes=excluded"
                  << " socket_fields=separate" << '\n';
        std::cout << "score/attention SinC CKKS: N="
                  << score_config.poly_modulus_degree
                  << " coeff_modulus_bits="
                  << modulus_bits_to_string(score_config.coeff_modulus_bits)
                  << " scale=2^" << score_config.scale_bits << '\n';

        const auto setup_start = Clock::now();
        const std::uint64_t qkv_secret_seed =
            qkv_config.mask_seed ^ 0x51564b5f4e534cULL;
        const std::uint64_t score_secret_seed =
            score_config.mask_seed ^ 0x53434f52454e534cULL;
        const std::uint64_t softmax_secret_seed =
            0x534f46544e534cULL;
        const std::uint64_t attention_secret_seed =
            attention_config.mask_seed ^ 0x4154544e4e534cULL;
        const std::uint64_t mha_secret_seed =
            mha_config.mask_seed ^ 0x4d48414e534cULL;
        const std::uint64_t layernorm_secret_seed =
            layernorm_config.mask_seed ^ 0x4c4e4e534cULL;
        const std::uint64_t fc1_secret_seed =
            fc1_config.mask_seed ^ 0x4643314e534cULL;
        const std::uint64_t gelu_secret_seed =
            gelu_config.mask_seed ^ 0x47454c554e534cULL;
        const std::uint64_t fc2_secret_seed =
            fc2_config.mask_seed ^ 0x4643324e534cULL;
        auto qkv_context = runtime::make_no_seal_native_gpu_backend(
            qkv_config.poly_modulus_degree, qkv_config.coeff_modulus_bits,
            qkv_secret_seed);
        auto score_context = runtime::make_no_seal_native_gpu_backend(
            score_config.poly_modulus_degree, score_config.coeff_modulus_bits,
            score_secret_seed);
        auto softmax_context = runtime::make_no_seal_native_gpu_backend(
            softmax_config.poly_modulus_degree,
            softmax_config.coeff_modulus_bits,
            softmax_secret_seed);
        auto attention_context = runtime::make_no_seal_native_gpu_backend(
            attention_config.poly_modulus_degree,
            attention_config.coeff_modulus_bits,
            attention_secret_seed);
        auto mha_context = runtime::make_no_seal_native_gpu_backend(
            mha_config.poly_modulus_degree, mha_config.coeff_modulus_bits,
            mha_secret_seed);
        auto layernorm_context = runtime::make_no_seal_native_gpu_backend(
            layernorm_config.poly_modulus_degree,
            layernorm_config.coeff_modulus_bits,
            layernorm_secret_seed);
        auto fc1_context = runtime::make_no_seal_native_gpu_backend(
            fc1_config.poly_modulus_degree, fc1_config.coeff_modulus_bits,
            fc1_secret_seed);
        auto gelu_context = runtime::make_no_seal_native_gpu_backend(
            gelu_config.poly_modulus_degree, gelu_config.coeff_modulus_bits,
            gelu_secret_seed);
        auto fc2_context = runtime::make_no_seal_native_gpu_backend(
            fc2_config.poly_modulus_degree, fc2_config.coeff_modulus_bits,
            fc2_secret_seed);
        linear::LinearQkvKeyBundle qkv_modpack_keys{
            runtime::make_no_seal_development_modpack_switching_keys(
                qkv_context, linear::rows_per_ciphertext(qkv_config),
                qkv_secret_seed, qkv_config.mask_seed ^ 0x514b564d504bULL)};
        linear::LinearScoreKeyBundle score_key_bundle{
            runtime::make_no_seal_development_rlwe_evaluation_keys(
                score_context, linear::linear_score_galois_elts(score_config),
                score_secret_seed, score_config.mask_seed ^ 0x53434f524b4559ULL)};
        nolinear::EustonSoftmaxKeyBundle softmax_key_bundle{
            runtime::make_no_seal_development_rlwe_evaluation_keys(
                softmax_context,
                nolinear::euston_softmax_galois_elts(softmax_config),
                softmax_secret_seed,
                0x534f46544b4559ULL)};
        linear::AttentionHeadKeyBundle attention_key_bundle{
            runtime::make_no_seal_development_rlwe_evaluation_keys(
                attention_context,
                linear::attention_head_galois_elts(attention_config),
                attention_secret_seed,
                attention_config.mask_seed ^ 0x4154544b4559ULL)};
        linear::MultiHeadAttentionKeyBundle mha_modpack_keys{
            runtime::make_no_seal_development_modpack_switching_keys(
                mha_context,
                linear::multi_head_attention_rows_per_ciphertext(mha_config),
                mha_secret_seed, mha_config.mask_seed ^ 0x4d48414d504bULL)};
        nolinear::EustonLayerNormKeyBundle layernorm_key_bundle{
            runtime::make_no_seal_development_rlwe_evaluation_keys(
                layernorm_context,
                nolinear::euston_layernorm_galois_elts(layernorm_config),
                layernorm_secret_seed,
                layernorm_config.mask_seed ^ 0x4c4e4b4559ULL)};
        linear::LinearFc1KeyBundle fc1_modpack_keys{
            runtime::make_no_seal_development_modpack_switching_keys(
                fc1_context, linear::linear_fc1_rows_per_ciphertext(fc1_config),
                fc1_secret_seed, fc1_config.mask_seed ^ 0x4643314d504bULL)};
        nolinear::MoaiGeluKeyBundle gelu_key_bundle{
            runtime::make_no_seal_development_rlwe_evaluation_keys(
                gelu_context, {}, gelu_secret_seed,
                gelu_config.mask_seed ^ 0x47454c554b4559ULL)};
        linear::LinearFc2KeyBundle fc2_modpack_keys{
            runtime::make_no_seal_development_modpack_switching_keys(
                fc2_context, linear::linear_fc2_rows_per_ciphertext(fc2_config),
                fc2_secret_seed, fc2_config.mask_seed ^ 0x4643324d504bULL)};
        if (two_party) {
            runtime::warmup_sci_bridge_runtime();
        }

        const ckks_matrix::GpuCkksBackend* qkv_gpu_backend_ptr = nullptr;
        const ckks_matrix::GpuCkksBackend* mha_gpu_backend_ptr = nullptr;
        const ckks_matrix::GpuCkksBackend* fc1_gpu_backend_ptr = nullptr;
        const ckks_matrix::GpuCkksBackend* fc2_gpu_backend_ptr = nullptr;
        const ckks_matrix::GpuCkksBackend* softmax_gpu_backend_ptr = nullptr;
        const ckks_matrix::GpuCkksBackend* layernorm_gpu_backend_ptr = nullptr;
        const ckks_matrix::GpuCkksBackend* gelu_gpu_backend_ptr = nullptr;

        const double setup_ms = elapsed_ms(setup_start);

        const double hidden_state_std =
            std::stod(arg_value(argc, argv, "--hidden-std=", "1.0"));
        const double linear_weight_std =
            std::stod(arg_value(argc, argv, "--weight-std=", "0.02"));
        const double mpc_share_mask_std =
            std::stod(arg_value(argc, argv, "--share-mask-std=", "1.0"));
        const double hidden_amplitude =
            uniform_amplitude_for_std(hidden_state_std);
        const double weight_amplitude =
            uniform_amplitude_for_std(linear_weight_std);
        const double share_mask_amplitude =
            uniform_amplitude_for_std(mpc_share_mask_std);
        std::cout << std::fixed << std::setprecision(6)
                  << "randomization: hidden_std~" << hidden_state_std
                  << " uniform_amplitude=" << hidden_amplitude
                  << " weight_std~" << linear_weight_std
                  << " uniform_amplitude=" << weight_amplitude
                  << " share_mask_std~" << mpc_share_mask_std
                  << " uniform_amplitude=" << share_mask_amplitude
                  << std::defaultfloat << '\n';

        const HostMatrix input_transposed =
            make_matrix(qkv_config.hidden_size, qkv_config.sequence_length,
                        0x494e505554313238ULL, hidden_amplitude);
        linear::MpcMatrixShares input_shares =
            make_matrix_shares(input_transposed, 0x494e5055544d5043ULL,
                               share_mask_amplitude);
        if (two_party) {
            input_shares =
                runtime::keep_local_matrix_share(input_shares, two_party->party());
        }

        linear::LinearQkvWeights qkv_weights{
            make_matrix(qkv_config.hidden_size, qkv_config.hidden_size,
                        0x51574549474854ULL, weight_amplitude),
            make_matrix(qkv_config.hidden_size, qkv_config.hidden_size,
                        0x4b574549474854ULL, weight_amplitude),
            make_matrix(qkv_config.hidden_size, qkv_config.hidden_size,
                        0x56574549474854ULL, weight_amplitude)};
        const HostMatrix mha_weight_transposed =
            make_matrix(mha_config.hidden_size, mha_config.hidden_size,
                        0x4f574549474854ULL, weight_amplitude);
        const HostMatrix fc1_weight_transposed =
            make_matrix(fc1_config.intermediate_size, fc1_config.hidden_size,
                        0x4643315745494748ULL, weight_amplitude);
        const HostMatrix fc2_weight_transposed =
            make_matrix(fc2_config.hidden_size, fc2_config.intermediate_size,
                        0x4643325745494748ULL, weight_amplitude);

        const auto reference_start = Clock::now();
        const HostMatrix q_reference =
            multiply_left_plain(qkv_weights.q_transposed, input_transposed);
        const HostMatrix k_reference =
            multiply_left_plain(qkv_weights.k_transposed, input_transposed);
        const HostMatrix v_reference =
            multiply_left_plain(qkv_weights.v_transposed, input_transposed);
        const std::vector<HostMatrix> score_reference =
            linear::reference_scores_from_transposed_qk(
                q_reference, k_reference, score_config);
        const std::vector<HostMatrix> softmax_reference =
            nolinear::reference_euston_softmax(
                score_reference, softmax_config);
        const HostMatrix attention_reference =
            linear::reference_attention_head_from_transposed_softmax_v(
                softmax_reference, v_reference, attention_config);
        const HostMatrix mha_reference =
            linear::reference_multi_head_attention_from_transposed(
                mha_weight_transposed, attention_reference, mha_config);
        const HostMatrix attn_residual_reference =
            add_matrices(input_transposed, mha_reference);

        nolinear::EustonLayerNormConfig layernorm1_config = layernorm_config;
        nolinear::EustonLayerNormConfig layernorm2_config = layernorm_config;
        const LayerNormCalibrationStats layernorm1_calibration =
            layernorm_sum_sq_stats(attn_residual_reference, layernorm1_config);
        layernorm1_config.calibration_sum_sq =
            layernorm1_calibration.avg_sum_sq;

        const HostMatrix layernorm1_reference =
            nolinear::reference_euston_layernorm(
                attn_residual_reference, layernorm1_config);
        const HostMatrix layernorm1_approx_reference =
            nolinear::reference_euston_layernorm_approx(
                attn_residual_reference, layernorm1_config);
        const HostMatrix fc1_reference =
            linear::reference_linear_fc1_from_transposed(
                fc1_weight_transposed, layernorm1_reference, fc1_config);
        const HostMatrix gelu_reference =
            nolinear::reference_moai_gelu_polynomial(
                fc1_reference, gelu_config);
        const HostMatrix fc2_reference =
            linear::reference_linear_fc2_from_transposed(
                fc2_weight_transposed, gelu_reference, fc2_config);
        const HostMatrix ffn_residual_reference =
            add_matrices(layernorm1_reference, fc2_reference);
        const LayerNormCalibrationStats layernorm2_calibration =
            layernorm_sum_sq_stats(ffn_residual_reference, layernorm2_config);
        layernorm2_config.calibration_sum_sq =
            layernorm2_calibration.avg_sum_sq;
        const HostMatrix layernorm2_reference =
            nolinear::reference_euston_layernorm(
                ffn_residual_reference, layernorm2_config);
        const HostMatrix layernorm2_approx_reference =
            nolinear::reference_euston_layernorm_approx(
                ffn_residual_reference, layernorm2_config);
        const double reference_ms = elapsed_ms(reference_start);

        std::cout << std::scientific << std::setprecision(6)
                  << "LayerNorm calibration_sum_sq: LN1="
                  << layernorm1_config.calibration_sum_sq
                  << " LN2=" << layernorm2_config.calibration_sum_sq
                  << std::defaultfloat << '\n';
        std::cout << std::scientific << std::setprecision(6)
                  << "LayerNorm sum_sq range: LN1 min/avg/max="
                  << layernorm1_calibration.min_sum_sq << " / "
                  << layernorm1_calibration.avg_sum_sq << " / "
                  << layernorm1_calibration.max_sum_sq
                  << " LN2 min/avg/max="
                  << layernorm2_calibration.min_sum_sq << " / "
                  << layernorm2_calibration.avg_sum_sq << " / "
                  << layernorm2_calibration.max_sum_sq
                  << std::defaultfloat << '\n';

        std::vector<StageSummary> stages;
        const auto total_start = Clock::now();

        if (verbose) {
            std::cerr << "[encoder] QKV\n";
        }
        linear::LinearQkvResult qkv = linear::run_linear_qkv(
            qkv_config, qkv_context, qkv_modpack_keys,
            input_shares, qkv_weights);
        stages.push_back({"Attention layer", qkv.total_ms, qkv_comm(qkv)});

        if (verbose) {
            std::cerr << "[encoder] Attention score\n";
        }
        linear::LinearScoreResult score = linear::run_linear_score(
            score_config, score_context, score_key_bundle, qkv.q, qkv.k);
        stages.push_back({"Attention score", score.total_ms,
                          linear_score_comm(score)});
        if (verbose) {
            std::cerr << "[encoder] score max_abs p0="
                      << max_abs_scores(score.scores.p0)
                      << " p1=" << max_abs_scores(score.scores.p1)
                      << " open="
                      << max_abs_scores(linear::open_score_shares(score.scores))
                      << "\n";
        }

        if (verbose) {
            std::cerr << "[encoder] softmax_euston\n";
        }
        nolinear::EustonSoftmaxResult softmax =
            nolinear::run_euston_softmax_mpc(
                softmax_config, softmax_context, softmax_key_bundle,
                score.scores);
        stages.push_back({"Softmax", softmax.total_ms,
                          softmax_comm(softmax)});
        if (verbose) {
            std::cerr << "[encoder] softmax max_abs p0="
                      << max_abs_scores(softmax.probabilities_mpc.p0)
                      << " p1=" << max_abs_scores(softmax.probabilities_mpc.p1)
                      << "\n";
        }

        if (verbose) {
            std::cerr << "[encoder] Attention head\n";
        }
        linear::AttentionHeadResult attention = linear::run_attention_head(
            attention_config, attention_context, attention_key_bundle,
            softmax.probabilities_mpc, qkv.v);
        stages.push_back({"Attention head", attention.total_ms,
                          attention_head_comm(attention)});

        if (verbose) {
            std::cerr << "[encoder] Multi-head attention\n";
        }
        linear::MultiHeadAttentionResult mha = linear::run_multi_head_attention(
            mha_config, mha_context, mha_modpack_keys,
            attention.output_transposed, mha_weight_transposed);
        stages.push_back({"Multi-head attention", mha.total_ms,
                          multi_head_comm(mha)});
        if (verbose) {
            std::cerr << "[encoder] MHA max_abs p0="
                      << max_abs_matrix(mha.output_transposed.p0)
                      << " p1=" << max_abs_matrix(mha.output_transposed.p1)
                      << " open="
                      << max_abs_matrix(open_shares(mha.output_transposed))
                      << "\n";
        }

        const auto attn_residual_start = Clock::now();
        linear::MpcMatrixShares attn_residual =
            add_shares(input_shares, mha.output_transposed);
        stages.back().ms += elapsed_ms(attn_residual_start);
        if (verbose) {
            std::cerr << "[encoder] Attention residual max_abs p0="
                      << max_abs_matrix(attn_residual.p0)
                      << " p1=" << max_abs_matrix(attn_residual.p1)
                      << " open="
                      << max_abs_matrix(open_shares(attn_residual))
                      << "\n";
        }

        if (verbose) {
            std::cerr << "[encoder] LayerNorm 1\n";
        }
        nolinear::EustonLayerNormResult layernorm1 =
            nolinear::run_euston_layernorm(
                layernorm1_config, layernorm_context, layernorm_key_bundle,
                attn_residual);
        stages.push_back({"LayerNorm1", layernorm1.total_ms,
                          layernorm_comm(layernorm1)});
        if (verbose) {
            std::cerr << "[encoder] LayerNorm1 max_abs p0="
                      << max_abs_matrix(layernorm1.normalized_mpc.p0)
                      << " p1=" << max_abs_matrix(layernorm1.normalized_mpc.p1)
                      << " open="
                      << max_abs_matrix(open_shares(layernorm1.normalized_mpc))
                      << "\n";
        }

        if (verbose) {
            std::cerr << "[encoder] FC1\n";
        }
        linear::LinearFc1Result fc1 = linear::run_linear_fc1(
            fc1_config, fc1_context, fc1_modpack_keys,
            layernorm1.normalized_mpc, fc1_weight_transposed);
        stages.push_back({"FC1", fc1.total_ms, fc1_comm(fc1)});
        if (verbose) {
            std::cerr << "[encoder] FC1 max_abs p0="
                      << max_abs_matrix(fc1.output_transposed.p0)
                      << " p1=" << max_abs_matrix(fc1.output_transposed.p1)
                      << " open="
                      << max_abs_matrix(open_shares(fc1.output_transposed))
                      << "\n";
        }

        if (verbose) {
            std::cerr << "[encoder] GELU\n";
        }
        nolinear::MoaiGeluResult gelu = nolinear::run_moai_gelu(
            gelu_config, gelu_context, gelu_key_bundle,
            fc1.output_transposed);
        stages.push_back({"GELU", gelu.total_ms, gelu_comm(gelu)});
        if (verbose) {
            std::cerr << "[encoder] GELU max_abs p0="
                      << max_abs_matrix(gelu.gelu_mpc.p0)
                      << " p1=" << max_abs_matrix(gelu.gelu_mpc.p1)
                      << " open="
                      << max_abs_matrix(open_shares(gelu.gelu_mpc))
                      << "\n";
        }

        if (verbose) {
            std::cerr << "[encoder] FC2\n";
        }
        linear::LinearFc2Result fc2 = linear::run_linear_fc2(
            fc2_config, fc2_context, fc2_modpack_keys,
            gelu.gelu_mpc, fc2_weight_transposed);
        stages.push_back({"FC2", fc2.total_ms, fc2_comm(fc2)});

        const auto ffn_residual_start = Clock::now();
        linear::MpcMatrixShares ffn_residual =
            add_shares(layernorm1.normalized_mpc, fc2.output_transposed);
        stages.back().ms += elapsed_ms(ffn_residual_start);

        if (verbose) {
            std::cerr << "[encoder] LayerNorm 2\n";
        }
        nolinear::EustonLayerNormResult layernorm2 =
            nolinear::run_euston_layernorm(
                layernorm2_config, layernorm_context, layernorm_key_bundle,
                ffn_residual);
        stages.push_back({"LayerNorm2", layernorm2.total_ms,
                          layernorm_comm(layernorm2)});

        const double measured_total_ms = elapsed_ms(total_start);

        std::uint64_t total_comm = 0;
        double stage_total_ms = 0.0;
        for (const auto& stage : stages) {
            total_comm += stage.comm_bytes;
            stage_total_ms += stage.ms;
        }

        std::cout << "setup_ms=" << std::fixed << std::setprecision(3)
                  << setup_ms << '\n';
        print_encoder_stage_breakdown(0, stages);
        const std::vector<ConversionSummary> conversions =
            collect_encoder_conversions(
                qkv, score, softmax, attention, mha, layernorm1, fc1, gelu,
                fc2, layernorm2);
        print_conversion_breakdown("layer=0", conversions);
        print_phase_breakdown(
            "layer=0", make_phase_summary(stages, conversions));
        if (profile_ops) {
            print_encoder_operator_profiles(
                qkv, score, softmax, attention, mha, layernorm1, fc1, gelu,
                fc2, layernorm2);
        }

        linear::MpcMatrixShares q_check = qkv.q;
        linear::MpcMatrixShares k_check = qkv.k;
        linear::MpcMatrixShares v_check = qkv.v;
        linear::MpcScoreShares score_check = score.scores;
        linear::MpcScoreShares softmax_check = softmax.probabilities_mpc;
        linear::MpcMatrixShares attention_check = attention.output_transposed;
        linear::MpcMatrixShares mha_check = mha.output_transposed;
        linear::MpcMatrixShares attn_residual_check = attn_residual;
        linear::MpcMatrixShares layernorm1_check = layernorm1.normalized_mpc;
        linear::MpcMatrixShares fc1_check = fc1.output_transposed;
        linear::MpcMatrixShares gelu_check = gelu.gelu_mpc;
        linear::MpcMatrixShares fc2_check = fc2.output_transposed;
        linear::MpcMatrixShares ffn_residual_check = ffn_residual;
        linear::MpcMatrixShares layernorm2_check = layernorm2.normalized_mpc;
        if (two_party) {
            q_check = two_party->reconstruct_matrix_shares_for_validation(
                qkv.q, "encoder Q validation");
            k_check = two_party->reconstruct_matrix_shares_for_validation(
                qkv.k, "encoder K validation");
            v_check = two_party->reconstruct_matrix_shares_for_validation(
                qkv.v, "encoder V validation");
            score_check = two_party->reconstruct_score_shares_for_validation(
                score.scores, "encoder score validation");
            softmax_check = two_party->reconstruct_score_shares_for_validation(
                softmax.probabilities_mpc, "encoder softmax validation");
            attention_check = two_party->reconstruct_matrix_shares_for_validation(
                attention.output_transposed, "encoder attention validation");
            mha_check = two_party->reconstruct_matrix_shares_for_validation(
                mha.output_transposed, "encoder MHA validation");
            attn_residual_check = two_party->reconstruct_matrix_shares_for_validation(
                attn_residual, "encoder attention residual validation");
            layernorm1_check = two_party->reconstruct_matrix_shares_for_validation(
                layernorm1.normalized_mpc, "encoder LayerNorm1 validation");
            fc1_check = two_party->reconstruct_matrix_shares_for_validation(
                fc1.output_transposed, "encoder FC1 validation");
            gelu_check = two_party->reconstruct_matrix_shares_for_validation(
                gelu.gelu_mpc, "encoder GELU validation");
            fc2_check = two_party->reconstruct_matrix_shares_for_validation(
                fc2.output_transposed, "encoder FC2 validation");
            ffn_residual_check = two_party->reconstruct_matrix_shares_for_validation(
                ffn_residual, "encoder FFN residual validation");
            layernorm2_check = two_party->reconstruct_matrix_shares_for_validation(
                layernorm2.normalized_mpc, "encoder LayerNorm2 validation");
        }

        const HostMatrix final_open = open_shares(layernorm2_check);
        const ErrorStats total_error =
            compare_matrices(final_open, layernorm2_reference);

        const ErrorStats q_error =
            compare_matrices(open_shares(q_check), q_reference);
        const ErrorStats k_error =
            compare_matrices(open_shares(k_check), k_reference);
        const ErrorStats v_error =
            compare_matrices(open_shares(v_check), v_reference);
        const ErrorStats score_error =
            compare_score_matrices(linear::open_score_shares(score_check),
                                   score_reference);
        const ErrorStats softmax_error =
            compare_score_matrices(
                linear::open_score_shares(softmax_check),
                softmax_reference);
        const ErrorStats attention_error =
            compare_matrices(open_shares(attention_check),
                             attention_reference);
        const ErrorStats mha_error =
            compare_matrices(open_shares(mha_check),
                             mha_reference);
        const ErrorStats attn_residual_error =
            compare_matrices(open_shares(attn_residual_check),
                             attn_residual_reference);
        const ErrorStats layernorm1_error =
            compare_matrices(open_shares(layernorm1_check),
                             layernorm1_reference);
        const ErrorStats layernorm1_vs_approx_error =
            compare_matrices(open_shares(layernorm1_check),
                             layernorm1_approx_reference);
        const ErrorStats layernorm1_approx_only_error =
            compare_matrices(layernorm1_approx_reference,
                             layernorm1_reference);
        const ErrorStats fc1_error =
            compare_matrices(open_shares(fc1_check),
                             fc1_reference);
        const ErrorStats gelu_error =
            compare_matrices(open_shares(gelu_check),
                             gelu_reference);
        const ErrorStats fc2_error =
            compare_matrices(open_shares(fc2_check),
                             fc2_reference);
        const ErrorStats ffn_residual_error =
            compare_matrices(open_shares(ffn_residual_check),
                             ffn_residual_reference);
        const ErrorStats layernorm2_vs_approx_error =
            compare_matrices(final_open, layernorm2_approx_reference);
        const ErrorStats layernorm2_approx_only_error =
            compare_matrices(layernorm2_approx_reference,
                             layernorm2_reference);

        long double checksum = 0.0L;
        for (const auto& row : final_open) {
            for (double value : row) {
                checksum += value;
            }
        }

        std::cout << "stage accuracy details (opened for demo only):\n";
        print_matrix_error("Q", q_error);
        print_matrix_error("K", k_error);
        print_matrix_error("V", v_error);
        print_score_error("Attention score", score_error);
        print_score_error("softmax_euston", softmax_error);
        print_matrix_error("Attention head", attention_error);
        print_matrix_error("Multi-head attention", mha_error);
        print_matrix_error("Residual after attention", attn_residual_error);
        print_matrix_error("LayerNorm 1", layernorm1_error);
        print_matrix_error("LayerNorm 1 vs approx", layernorm1_vs_approx_error);
        print_matrix_error("LayerNorm 1 approx only", layernorm1_approx_only_error);
        print_matrix_error("FC1", fc1_error);
        print_matrix_error("GELU", gelu_error);
        print_matrix_error("FC2", fc2_error);
        print_matrix_error("Residual after FFN", ffn_residual_error);
        print_matrix_error("LayerNorm 2", total_error);
        print_matrix_error("LayerNorm 2 vs approx", layernorm2_vs_approx_error);
        print_matrix_error("LayerNorm 2 approx only", layernorm2_approx_only_error);

        std::cout << std::left << std::setw(34) << "total(stage sum)"
                  << " time_ms=" << std::right << std::setw(12)
                  << std::fixed << std::setprecision(3) << stage_total_ms
                  << " comm_MB=" << std::setw(10)
                  << bytes_to_mb(total_comm) << '\n';
        std::cout << std::left << std::setw(34) << "total(measured)"
                  << " time_ms=" << std::right << std::setw(12)
                  << measured_total_ms
                  << " comm_MB=" << std::setw(10)
                  << bytes_to_mb(total_comm) << '\n';
        std::cout << std::scientific << std::setprecision(6)
                  << "final_open_checksum_for_demo=" << static_cast<double>(checksum)
                  << '\n';
        std::cout << "reference_plain_ms=" << std::fixed << std::setprecision(3)
                  << reference_ms << '\n';
        std::cout << std::scientific << std::setprecision(6)
                  << "total_MSE_vs_plain_reference=" << total_error.mse
                  << " max_abs_error=" << total_error.max_abs_error
                  << " worst=(" << total_error.worst_row << ','
                  << total_error.worst_col << ")"
                  << " actual=" << total_error.worst_actual
                  << " expected=" << total_error.worst_expected
                  << '\n';
        if (two_party) {
            two_party->sync();
            const runtime::SciBridgeStats sci_stats =
                runtime::sci_bridge_stats();
            const std::uint64_t main_runtime_rounds = two_party->rounds();
            std::cout << std::fixed << std::setprecision(3)
                      << "two_party_socket_comm_MB="
                      << bytes_to_mb(two_party->comm_bytes())
                      << " rounds=" << main_runtime_rounds
                      << " main_runtime_rounds=" << main_runtime_rounds
                      << " sci_f2r_rounds=" << sci_stats.f2r_rounds
                      << " sci_f2r_calls=" << sci_stats.f2r_calls
                      << " sci_f2r_comm_MB="
                      << bytes_to_mb(sci_stats.f2r_comm_bytes)
                      << " sci_bridge_setup_rounds="
                      << sci_stats.setup_rounds
                      << " sci_bridge_setup_comm_MB="
                      << bytes_to_mb(sci_stats.setup_comm_bytes)
                      << " sci_bridge_setup_ms="
                      << sci_stats.setup_ms
                      << std::defaultfloat << '\n';
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "demo_encoder_layer failed: " << ex.what() << '\n';
        return 1;
    }
}
