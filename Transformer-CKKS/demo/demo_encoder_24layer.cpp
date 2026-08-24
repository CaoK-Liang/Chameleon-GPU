#define main demo_encoder_layer_single_main
#include "demo_encoder_layer.cpp"
#undef main

#include "runtime/two_party_share_refresh.hpp"
#include "linear/gpu_linear_runtime.hpp"
#include "phantom_gpu_ckks_backend.hpp"
#include "plaintext/bert_plaintext.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>

namespace {

namespace plaintext = transformer_ckks::plaintext;

// Benchmark output is intentionally limited to timing and communication
// accounting. Numerical-accuracy diagnostics remain available internally for
// runtime gates, but are never emitted by this executable.
constexpr bool kEmitPrecisionDiagnostics = false;

enum class RlweWireFraming {
    kIndividual,
    kCompactBatch,
};

enum class RlweWireSender {
    kAlice,
    kBob,
};

std::uint64_t checked_wire_product(std::uint64_t lhs,
                                   std::uint64_t rhs,
                                   const char* label) {
    if (rhs != 0 && lhs > std::numeric_limits<std::uint64_t>::max() / rhs) {
        throw std::overflow_error(std::string(label) + " wire-size overflow");
    }
    return lhs * rhs;
}

std::uint64_t expected_rlwe_wire_bytes(
    std::size_t poly_modulus_degree,
    std::size_t wire_ciphertext_count,
    std::size_t component_count,
    std::size_t active_towers,
    RlweWireFraming framing,
    std::size_t batch_count) {
    if (poly_modulus_degree == 0 || wire_ciphertext_count == 0 ||
        component_count == 0 || active_towers == 0 || batch_count == 0) {
        throw std::invalid_argument("RLWE wire parity shape must be non-zero");
    }
    const std::uint64_t words_per_ciphertext = checked_wire_product(
        checked_wire_product(component_count, poly_modulus_degree,
                             "RLWE component/degree"),
        active_towers, "RLWE tower");
    const std::uint64_t payload_per_ciphertext = checked_wire_product(
        words_per_ciphertext, sizeof(std::uint64_t), "RLWE payload");

    if (framing == RlweWireFraming::kIndividual) {
        if (batch_count != 1) {
            throw std::invalid_argument(
                "individual RLWE wire framing requires batch_count=1");
        }
        const std::uint64_t header_per_ciphertext =
            sizeof(std::uint64_t) +
            sizeof(ckks_matrix::GpuBackendParmsId) + sizeof(double) +
            3 * sizeof(std::uint64_t);
        return checked_wire_product(
            wire_ciphertext_count,
            header_per_ciphertext + payload_per_ciphertext,
            "individual RLWE batch");
    }

    if (wire_ciphertext_count % batch_count != 0) {
        throw std::invalid_argument(
            "compact RLWE wire ciphertext count is not batch aligned");
    }
    const std::uint64_t ciphertexts_per_batch =
        wire_ciphertext_count / batch_count;
    const std::uint64_t compact_header =
        sizeof(std::uint64_t) +  // send_bytes length prefix
        sizeof(std::uint64_t) +  // compact-batch magic
        sizeof(std::uint64_t) +  // ciphertext count
        sizeof(ckks_matrix::GpuBackendParmsId) + sizeof(double) +
        3 * sizeof(std::uint64_t);
    const std::uint64_t batch_payload = checked_wire_product(
        ciphertexts_per_batch, payload_per_ciphertext,
        "compact RLWE batch payload");
    return checked_wire_product(
        batch_count, compact_header + batch_payload,
        "compact RLWE batches");
}

void require_rlwe_wire_parity(
    std::size_t layer,
    const char* bridge,
    std::size_t poly_modulus_degree,
    std::size_t logical_ciphertext_count,
    std::size_t wire_ciphertext_count,
    std::size_t component_count,
    std::size_t active_towers,
    RlweWireFraming framing,
    std::size_t batch_count,
    RlweWireSender sender,
    std::uint64_t reported_wire_bytes) {
    if (component_count != 2) {
        throw std::runtime_error(
            std::string(bridge) + " parity gate requires two RLWE components");
    }
    if (logical_ciphertext_count < wire_ciphertext_count) {
        throw std::runtime_error(
            std::string(bridge) + " parity gate has more wire than logical ciphertexts");
    }
    const std::uint64_t expected = expected_rlwe_wire_bytes(
        poly_modulus_degree, wire_ciphertext_count, component_count,
        active_towers, framing, batch_count);
    const runtime::TwoPartyRuntime* live_runtime = runtime::active_runtime();
    const bool current_party_sends = live_runtime == nullptr ||
        (live_runtime->is_alice() == (sender == RlweWireSender::kAlice));
    const bool bytes_match = live_runtime == nullptr
        ? reported_wire_bytes == expected
        : (!current_party_sends || reported_wire_bytes >= expected);
    if (!bytes_match) {
        throw std::runtime_error(
            std::string(bridge) + " RLWE wire parity failed: expected=" +
            std::to_string(expected) + " reported=" +
            std::to_string(reported_wire_bytes));
    }
    std::cout << "[wire-parity] layer=" << layer
              << " bridge=" << bridge
              << " N=" << poly_modulus_degree
              << " logical_cts=" << logical_ciphertext_count
              << " wire_cts=" << wire_ciphertext_count
              << " components=" << component_count
              << " active_towers=" << active_towers
              << " wire_bytes=" << expected
              << " reported_bytes=" << reported_wire_bytes
              << " framing="
              << (framing == RlweWireFraming::kCompactBatch
                      ? "compact-batch"
                      : "individual")
              << " batches=" << batch_count
              << " sender="
              << (sender == RlweWireSender::kAlice ? "ALICE" : "BOB")
              << " byte_check="
              << (current_party_sends ? "sender" : "receiver-shape-only")
              << " status=PASS\n";
}

std::size_t first_data_level_towers(const std::vector<int>& modulus_bits,
                                        const char* label) {
    if (modulus_bits.size() < 2) {
        throw std::invalid_argument(
            std::string(label) + " needs at least one data and one special prime");
    }
    return modulus_bits.size() - 1;
}

std::size_t ceil_div(std::size_t value, std::size_t divisor) {
    if (divisor == 0) {
        throw std::invalid_argument("ceil_div divisor must be non-zero");
    }
    return (value + divisor - 1) / divisor;
}

void require_linear_wire_parity(
    std::size_t layer,
    const char* input_bridge,
    const char* output_bridge,
    std::size_t poly_modulus_degree,
    std::size_t input_ciphertexts,
    std::size_t output_ciphertexts,
    std::size_t data_towers,
    std::uint64_t input_bytes,
    std::uint64_t output_bytes) {
    if (data_towers < 2) {
        throw std::runtime_error(
            std::string(input_bridge) + " needs two first-data-level towers");
    }
    require_rlwe_wire_parity(
        layer, input_bridge, poly_modulus_degree, input_ciphertexts,
        input_ciphertexts, 2, data_towers, RlweWireFraming::kIndividual,
        1, RlweWireSender::kAlice, input_bytes);
    require_rlwe_wire_parity(
        layer, output_bridge, poly_modulus_degree, output_ciphertexts,
        output_ciphertexts, 2, data_towers - 1,
        RlweWireFraming::kIndividual, 1, RlweWireSender::kBob,
        output_bytes);
}

void require_sinc_wire_parity(
    std::size_t layer,
    const char* input_bridge,
    const char* output_bridge,
    std::size_t poly_modulus_degree,
    std::size_t matrix_dim,
    std::size_t chunk_count,
    std::size_t data_towers,
    std::uint64_t input_bytes,
    std::uint64_t output_bytes) {
    if (data_towers < 2 || chunk_count == 0) {
        throw std::runtime_error(
            std::string(input_bridge) + " has an invalid SinC parity shape");
    }
    const std::size_t input_batches = 2 * chunk_count;
    const std::size_t input_ciphertexts = input_batches * matrix_dim;
    require_rlwe_wire_parity(
        layer, input_bridge, poly_modulus_degree, input_ciphertexts,
        input_ciphertexts, 2, data_towers,
        RlweWireFraming::kCompactBatch, input_batches,
        RlweWireSender::kAlice, input_bytes);

    const std::size_t output_ciphertexts = chunk_count * matrix_dim;
    const std::size_t output_batches = runtime::active_runtime() != nullptr
        ? chunk_count
        : output_ciphertexts;
    require_rlwe_wire_parity(
        layer, output_bridge, poly_modulus_degree, output_ciphertexts,
        output_ciphertexts, 2, data_towers - 1,
        RlweWireFraming::kCompactBatch, output_batches,
        RlweWireSender::kBob, output_bytes);
}

void require_slot_wire_parity(
    std::size_t layer,
    const char* input_bridge,
    const char* output_bridge,
    std::size_t poly_modulus_degree,
    std::size_t logical_ciphertexts,
    std::size_t transfer_ciphertexts,
    std::size_t input_towers,
    std::size_t output_towers,
    std::uint64_t input_bytes,
    std::uint64_t output_bytes) {
    require_rlwe_wire_parity(
        layer, input_bridge, poly_modulus_degree, logical_ciphertexts,
        transfer_ciphertexts, 2, input_towers,
        RlweWireFraming::kCompactBatch, 1, RlweWireSender::kAlice,
        input_bytes);
    require_rlwe_wire_parity(
        layer, output_bridge, poly_modulus_degree, logical_ciphertexts,
        transfer_ciphertexts, 2, output_towers,
        RlweWireFraming::kCompactBatch, 1, RlweWireSender::kBob,
        output_bytes);
}

HostMatrix add_public_bias_to_matrix(const HostMatrix& matrix,
                                     const std::vector<double>& bias) {
    if (bias.empty()) {
        return matrix;
    }
    const std::size_t rows = ckks_matrix::row_count(matrix);
    const std::size_t cols = ckks_matrix::col_count(matrix);
    if (bias.size() != rows) {
        throw std::invalid_argument("public bias size mismatch");
    }
    HostMatrix out = matrix;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            out[r][c] += bias[r];
        }
    }
    return out;
}

void add_public_bias_to_shares(linear::MpcMatrixShares& shares,
                               const std::vector<double>& bias,
                               const runtime::TwoPartyRuntime* two_party) {
    if (bias.empty()) {
        return;
    }
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    if (bias.size() != rows ||
        rows != ckks_matrix::row_count(shares.p1) ||
        cols != ckks_matrix::col_count(shares.p1)) {
        throw std::invalid_argument("public bias share shape mismatch");
    }
    const bool add_to_p0 =
        two_party == nullptr || !two_party->enabled() || two_party->is_alice();
    if (!add_to_p0) {
        return;
    }
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            shares.p0[r][c] += bias[r];
        }
    }
}

void add_aggregate_stage(std::vector<StageSummary>& stages,
                         const std::string& name,
                         double ms,
                         std::uint64_t comm_bytes,
                         std::uint64_t socket_comm_bytes) {
    for (auto& stage : stages) {
        if (stage.name == name) {
            stage.ms += ms;
            stage.comm_bytes += comm_bytes;
            stage.socket_comm_bytes += socket_comm_bytes;
            return;
        }
    }
    stages.push_back({name, ms, comm_bytes, socket_comm_bytes});
}

std::uint64_t current_online_socket_comm_bytes(
    const runtime::TwoPartyRuntime* two_party) {
    const runtime::SciBridgeStats sci_stats = runtime::sci_bridge_stats();
    return (two_party ? two_party->comm_bytes() : 0) +
           sci_stats.f2r_comm_bytes;
}

std::uint64_t sum_stage_comm(const std::vector<StageSummary>& stages) {
    std::uint64_t total = 0;
    for (const auto& stage : stages) {
        total += stage.comm_bytes;
    }
    return total;
}

double sum_stage_ms(const std::vector<StageSummary>& stages) {
    double total = 0.0;
    for (const auto& stage : stages) {
        total += stage.ms;
    }
    return total;
}

std::vector<int> parse_int_list_arg(const std::string& value,
                                    const char* label) {
    std::vector<int> out;
    std::string current;
    auto flush = [&]() {
        if (current.empty()) {
            throw std::invalid_argument(
                std::string(label) + " contains an empty item");
        }
        out.push_back(std::stoi(current));
        current.clear();
    };
    for (char ch : value) {
        if (ch == ',' || ch == ';' || ch == ':') {
            flush();
        } else if (!std::isspace(static_cast<unsigned char>(ch)) &&
                   ch != '{' && ch != '}') {
            current.push_back(ch);
        }
    }
    if (!current.empty()) {
        flush();
    }
    if (out.size() < 2) {
        throw std::invalid_argument(
            std::string(label) + " must contain at least two modulus sizes");
    }
    for (const int bit_count : out) {
        if (bit_count <= 0 || bit_count > 62) {
            throw std::invalid_argument(
                std::string(label) + " entries must be in [1, 62]");
        }
    }
    return out;
}

std::vector<double> parse_double_list_arg(const std::string& value,
                                          const char* label) {
    std::vector<double> out;
    std::string current;
    auto flush = [&]() {
        if (current.empty()) {
            throw std::invalid_argument(
                std::string(label) + " contains an empty item");
        }
        out.push_back(std::stod(current));
        current.clear();
    };
    for (char ch : value) {
        if (ch == ',' || ch == ';' || ch == ':') {
            flush();
        } else if (!std::isspace(static_cast<unsigned char>(ch)) &&
                   ch != '{' && ch != '}') {
            current.push_back(ch);
        }
    }
    if (!current.empty()) {
        flush();
    }
    if (out.empty()) {
        throw std::invalid_argument(
            std::string(label) + " must contain at least one value");
    }
    for (const double entry : out) {
        if (!std::isfinite(entry) || entry <= 0.0) {
            throw std::invalid_argument(
                std::string(label) + " entries must be positive finite values");
        }
    }
    return out;
}

struct MatrixValueStats {
    double min = std::numeric_limits<double>::infinity();
    double avg = 0.0;
    double max = -std::numeric_limits<double>::infinity();
};

MatrixValueStats matrix_value_stats(
    const std::vector<std::vector<double>>& values) {
    MatrixValueStats stats;
    long double sum = 0.0L;
    std::size_t count = 0;
    for (const auto& row : values) {
        for (const double value : row) {
            stats.min = std::min(stats.min, value);
            stats.max = std::max(stats.max, value);
            sum += value;
            ++count;
        }
    }
    if (count == 0) {
        stats.min = 0.0;
        stats.max = 0.0;
        stats.avg = 0.0;
    } else {
        stats.avg = static_cast<double>(
            sum / static_cast<long double>(count));
    }
    return stats;
}

struct MatrixDistributionStats {
    double min = std::numeric_limits<double>::infinity();
    double max = -std::numeric_limits<double>::infinity();
    double max_abs = 0.0;
    double mean = 0.0;
    double rms = 0.0;
    double stddev = 0.0;
    std::size_t count = 0;
    std::size_t max_abs_row = 0;
    std::size_t max_abs_col = 0;
};

MatrixDistributionStats matrix_distribution_stats(const HostMatrix& matrix) {
    MatrixDistributionStats stats;
    long double sum = 0.0L;
    long double sum_sq = 0.0L;
    for (std::size_t row = 0; row < matrix.size(); ++row) {
        for (std::size_t col = 0; col < matrix[row].size(); ++col) {
            const double value = matrix[row][col];
            stats.min = std::min(stats.min, value);
            stats.max = std::max(stats.max, value);
            const double abs_value = std::abs(value);
            if (abs_value > stats.max_abs) {
                stats.max_abs = abs_value;
                stats.max_abs_row = row;
                stats.max_abs_col = col;
            }
            sum += value;
            sum_sq += static_cast<long double>(value) * value;
            ++stats.count;
        }
    }
    if (stats.count == 0) {
        stats.min = 0.0;
        stats.max = 0.0;
        return stats;
    }
    const long double inv_count =
        1.0L / static_cast<long double>(stats.count);
    stats.mean = static_cast<double>(sum * inv_count);
    stats.rms = static_cast<double>(std::sqrt(sum_sq * inv_count));
    const long double variance =
        std::max(0.0L, sum_sq * inv_count -
                            static_cast<long double>(stats.mean) *
                                stats.mean);
    stats.stddev = static_cast<double>(std::sqrt(variance));
    return stats;
}

void print_matrix_distribution(
    const std::string& label,
    const HostMatrix& matrix) {
    if constexpr (!kEmitPrecisionDiagnostics) {
        return;
    }
    const MatrixDistributionStats stats =
        matrix_distribution_stats(matrix);
    std::cerr << "[encoder24] " << label
              << " stats min=" << stats.min
              << " max=" << stats.max
              << " max_abs=" << stats.max_abs
              << " max_abs_at=(" << stats.max_abs_row
              << "," << stats.max_abs_col << ")"
              << " mean=" << stats.mean
              << " rms=" << stats.rms
              << " std=" << stats.stddev
              << '\n';
}

HostMatrix open_matrix_for_stage_parity(
    const linear::MpcMatrixShares& shares,
    runtime::TwoPartyRuntime* two_party,
    const std::string& label) {
    if (two_party != nullptr && two_party->enabled()) {
        return open_shares(
            two_party->reconstruct_matrix_shares_for_validation(
                shares, label.c_str()));
    }
    return open_shares(shares);
}

std::vector<HostMatrix> open_scores_for_stage_parity(
    const linear::MpcScoreShares& shares,
    runtime::TwoPartyRuntime* two_party,
    const std::string& label) {
    if (two_party != nullptr && two_party->enabled()) {
        return linear::open_score_shares(
            two_party->reconstruct_score_shares_for_validation(
                shares, label.c_str()));
    }
    return linear::open_score_shares(shares);
}

void print_stage_matrix_parity(
    int layer,
    const char* stage,
    const HostMatrix& plain_approx,
    const HostMatrix& exact_plain,
    const HostMatrix& encrypted_open) {
    if constexpr (!kEmitPrecisionDiagnostics) {
        return;
    }
    const ErrorStats plain_error =
        compare_matrices(plain_approx, exact_plain);
    const ErrorStats encrypted_error =
        compare_matrices(encrypted_open, exact_plain);
    std::cerr << "[encoder24] layer " << layer
              << " stage_parity stage=" << stage
              << " plain_approx_vs_exact_mse=" << plain_error.mse
              << " plain_approx_vs_exact_mae="
              << plain_error.mean_abs_error
              << " plain_approx_vs_exact_max_abs_error="
              << plain_error.max_abs_error
              << " encrypted_vs_exact_mse=" << encrypted_error.mse
              << " encrypted_vs_exact_mae="
              << encrypted_error.mean_abs_error
              << " encrypted_vs_exact_max_abs_error="
              << encrypted_error.max_abs_error
              << '\n';
}

void print_stage_score_parity(
    int layer,
    const char* stage,
    const std::vector<HostMatrix>& plain_approx,
    const std::vector<HostMatrix>& exact_plain,
    const std::vector<HostMatrix>& encrypted_open) {
    if constexpr (!kEmitPrecisionDiagnostics) {
        return;
    }
    const ErrorStats plain_error =
        compare_score_matrices(plain_approx, exact_plain);
    const ErrorStats encrypted_error =
        compare_score_matrices(encrypted_open, exact_plain);
    std::cerr << "[encoder24] layer " << layer
              << " stage_parity stage=" << stage
              << " plain_approx_vs_exact_mse=" << plain_error.mse
              << " plain_approx_vs_exact_mae="
              << plain_error.mean_abs_error
              << " plain_approx_vs_exact_max_abs_error="
              << plain_error.max_abs_error
              << " encrypted_vs_exact_mse=" << encrypted_error.mse
              << " encrypted_vs_exact_mae="
              << encrypted_error.mean_abs_error
              << " encrypted_vs_exact_max_abs_error="
              << encrypted_error.max_abs_error
              << '\n';
}

void print_stage_qkv_parity(
    int layer,
    const HostMatrix& q_plain_approx,
    const HostMatrix& k_plain_approx,
    const HostMatrix& v_plain_approx,
    const HostMatrix& q_exact_plain,
    const HostMatrix& k_exact_plain,
    const HostMatrix& v_exact_plain,
    const HostMatrix& q_encrypted_open,
    const HostMatrix& k_encrypted_open,
    const HostMatrix& v_encrypted_open) {
    if constexpr (!kEmitPrecisionDiagnostics) {
        return;
    }
    const ErrorStats q_plain =
        compare_matrices(q_plain_approx, q_exact_plain);
    const ErrorStats k_plain =
        compare_matrices(k_plain_approx, k_exact_plain);
    const ErrorStats v_plain =
        compare_matrices(v_plain_approx, v_exact_plain);
    const ErrorStats q_encrypted =
        compare_matrices(q_encrypted_open, q_exact_plain);
    const ErrorStats k_encrypted =
        compare_matrices(k_encrypted_open, k_exact_plain);
    const ErrorStats v_encrypted =
        compare_matrices(v_encrypted_open, v_exact_plain);
    std::cerr << "[encoder24] layer " << layer
              << " stage_parity stage=QKV"
              << " plain_approx_vs_exact_mse_qkv="
              << q_plain.mse << '/' << k_plain.mse << '/' << v_plain.mse
              << " plain_approx_vs_exact_mae_qkv="
              << q_plain.mean_abs_error << '/'
              << k_plain.mean_abs_error << '/'
              << v_plain.mean_abs_error
              << " plain_approx_vs_exact_max_abs_error_qkv="
              << q_plain.max_abs_error << '/'
              << k_plain.max_abs_error << '/'
              << v_plain.max_abs_error
              << " encrypted_vs_exact_mse_qkv="
              << q_encrypted.mse << '/'
              << k_encrypted.mse << '/'
              << v_encrypted.mse
              << " encrypted_vs_exact_mae_qkv="
              << q_encrypted.mean_abs_error << '/'
              << k_encrypted.mean_abs_error << '/'
              << v_encrypted.mean_abs_error
              << " encrypted_vs_exact_max_abs_error_qkv="
              << q_encrypted.max_abs_error << '/'
              << k_encrypted.max_abs_error << '/'
              << v_encrypted.max_abs_error
              << '\n';
}

void print_layernorm_hotspot(
    const std::string& label,
    const HostMatrix& input_transposed,
    const HostMatrix& output_transposed,
    const nolinear::EustonLayerNormConfig& config) {
    if constexpr (!kEmitPrecisionDiagnostics) {
        return;
    }
    const MatrixDistributionStats output_stats =
        matrix_distribution_stats(output_transposed);
    const std::size_t feature = output_stats.max_abs_row;
    const std::size_t token = output_stats.max_abs_col;
    if (input_transposed.empty() || output_transposed.empty() ||
        feature >= input_transposed.size() ||
        token >= input_transposed[feature].size()) {
        return;
    }
    double mean = 0.0;
    for (std::size_t row = 0; row < config.hidden_size; ++row) {
        mean += input_transposed[row][token];
    }
    mean /= static_cast<double>(config.hidden_size);
    double sum_sq = 0.0;
    for (std::size_t row = 0; row < config.hidden_size; ++row) {
        const double centered = input_transposed[row][token] - mean;
        sum_sq += centered * centered;
    }
    const double centered = input_transposed[feature][token] - mean;
    const double denom =
        std::sqrt(sum_sq / static_cast<double>(config.hidden_size) +
                  config.epsilon);
    const double gamma =
        config.gamma.empty() ? 1.0 : config.gamma[feature];
    const double beta =
        config.beta.empty() ? 0.0 : config.beta[feature];
    const double pre_affine = centered / denom;
    std::cerr << "[encoder24] " << label
              << " hotspot feature/token=" << feature << '/' << token
              << " input=" << input_transposed[feature][token]
              << " mean=" << mean
              << " centered=" << centered
              << " sum_sq=" << sum_sq
              << " denom=" << denom
              << " pre_affine=" << pre_affine
              << " gamma=" << gamma
              << " beta=" << beta
              << " output=" << output_transposed[feature][token]
              << '\n';
}

double score_value_for_softmax_layout(
    const std::vector<HostMatrix>& scores,
    const nolinear::EustonSoftmaxConfig& config,
    std::size_t head,
    std::size_t query,
    std::size_t key) {
    return config.transposed_scores
        ? scores[head][key][query]
        : scores[head][query][key];
}

void print_score_distribution(
    const std::string& label,
    const std::vector<HostMatrix>& scores,
    const nolinear::EustonSoftmaxConfig& config) {
    if constexpr (!kEmitPrecisionDiagnostics) {
        return;
    }
    double score_min = std::numeric_limits<double>::infinity();
    double score_max = -std::numeric_limits<double>::infinity();
    double spread_min = std::numeric_limits<double>::infinity();
    double spread_max = -std::numeric_limits<double>::infinity();
    long double spread_sum = 0.0L;
    std::size_t row_count = 0;
    std::size_t max_spread_head = 0;
    std::size_t max_spread_query = 0;
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < config.sequence_length; ++query) {
            double row_min = std::numeric_limits<double>::infinity();
            double row_max = -std::numeric_limits<double>::infinity();
            for (std::size_t key = 0; key < config.sequence_length; ++key) {
                const double scaled =
                    config.attention_score_scale *
                    score_value_for_softmax_layout(
                        scores, config, head, query, key);
                row_min = std::min(row_min, scaled);
                row_max = std::max(row_max, scaled);
            }
            const double spread = row_max - row_min;
            score_min = std::min(score_min, row_min);
            score_max = std::max(score_max, row_max);
            spread_min = std::min(spread_min, spread);
            if (spread > spread_max) {
                spread_max = spread;
                max_spread_head = head;
                max_spread_query = query;
            }
            spread_sum += spread;
            ++row_count;
        }
    }
    const double spread_avg = row_count == 0
        ? 0.0
        : static_cast<double>(
              spread_sum / static_cast<long double>(row_count));
    if (row_count == 0) {
        score_min = 0.0;
        score_max = 0.0;
        spread_min = 0.0;
        spread_max = 0.0;
    }
    std::cerr << "[encoder24] " << label
              << " score_stats scaled_min=" << score_min
              << " scaled_max=" << score_max
              << " spread_min/avg/max="
              << spread_min << '/' << spread_avg << '/' << spread_max
              << " max_spread_head/query="
              << max_spread_head << '/' << max_spread_query
              << '\n';
}

struct SoftmaxDomainStats {
    double shifted_min = std::numeric_limits<double>::infinity();
    double shifted_max = -std::numeric_limits<double>::infinity();
    double reduced_min = std::numeric_limits<double>::infinity();
    double reduced_max = -std::numeric_limits<double>::infinity();
    double spread_max = 0.0;
    double exp_sum_min = std::numeric_limits<double>::infinity();
    double exp_sum_max = -std::numeric_limits<double>::infinity();
    double row_sum_min = std::numeric_limits<double>::infinity();
    double row_sum_max = -std::numeric_limits<double>::infinity();
    std::size_t rows = 0;
    std::size_t unsafe_rows = 0;
    std::size_t inverse_unsafe_rows = 0;
    std::size_t row_sum_below_gate_rows = 0;
    std::size_t row_sum_nonfinite_rows = 0;
};

int required_euston_range_reduction_power(
    const std::vector<HostMatrix>& scores,
    const nolinear::EustonSoftmaxConfig& config) {
    const double domain_width =
        config.exp_domain_max - config.exp_domain_min;
    if (domain_width <= 0.0) {
        throw std::invalid_argument("softmax exp domain width must be positive");
    }
    double max_spread = 0.0;
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < config.sequence_length; ++query) {
            double row_min = std::numeric_limits<double>::infinity();
            double row_max = -std::numeric_limits<double>::infinity();
            for (std::size_t key = 0; key < config.sequence_length; ++key) {
                const double scaled =
                    config.attention_score_scale *
                    score_value_for_softmax_layout(
                        scores, config, head, query, key);
                row_min = std::min(row_min, scaled);
                row_max = std::max(row_max, scaled);
            }
            if (std::isfinite(row_min) && std::isfinite(row_max)) {
                max_spread = std::max(max_spread, row_max - row_min);
            }
        }
    }
    int power = 0;
    const double required_width =
        max_spread + std::max(0.0, config.public_exp_shift_margin);
    while (power < 8 &&
           required_width > domain_width * std::ldexp(1.0, power)) {
        ++power;
    }
    return power;
}

double euston_exp_approx_for_demo(
    double x,
    const nolinear::EustonSoftmaxConfig& config) {
    static constexpr double coeffs[] = {
        0.9999176045120705,
        0.9987416303869157,
        0.4953285812872865,
        0.159281595830637,
        0.03551592614263832,
        0.00533666218566905,
        0.00048218432821377466,
        1.9546405829954175e-05};
    const double reduction =
        std::ldexp(1.0, config.exp_range_reduction_power);
    const double u = 0.5 * (x / reduction);
    double power = 1.0;
    double poly = coeffs[0];
    for (std::size_t i = 1; i < sizeof(coeffs) / sizeof(coeffs[0]); ++i) {
        power *= u;
        poly += coeffs[i] * power;
    }
    double value = poly * poly;
    for (int i = 0; i < config.exp_range_reduction_power; ++i) {
        value *= value;
    }
    return value;
}

double euston_inverse_approx_for_demo(
    double sum,
    const nolinear::EustonSoftmaxConfig& config) {
    const double z = sum / config.inverse_bound;
    double y = 1.0 - z;
    double result = 1.0 + y;
    for (int i = 0; i < config.inverse_iters; ++i) {
        y *= y;
        result *= 1.0 + y;
    }
    return result / config.inverse_bound;
}

SoftmaxDomainStats print_softmax_domain_diagnostics(
    std::size_t layer,
    const std::vector<HostMatrix>& scores,
    const nolinear::EustonSoftmaxConfig& config,
    bool print_rows) {
    SoftmaxDomainStats stats;
    const double reduction =
        std::ldexp(1.0, config.exp_range_reduction_power);
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < config.sequence_length; ++query) {
            double row_min = std::numeric_limits<double>::infinity();
            double row_max = -std::numeric_limits<double>::infinity();
            for (std::size_t key = 0; key < config.sequence_length; ++key) {
                const double scaled =
                    config.attention_score_scale *
                    score_value_for_softmax_layout(
                        scores, config, head, query, key);
                row_min = std::min(row_min, scaled);
                row_max = std::max(row_max, scaled);
            }
            const double shift =
                nolinear::euston_softmax_public_exp_shift_for_head_query(
                    config, head, query);
            const double shifted_min = row_min - shift;
            const double shifted_max = row_max - shift;
            const double reduced_min = shifted_min / reduction;
            const double reduced_max = shifted_max / reduction;
            double exp_sum = 0.0;
            for (std::size_t key = 0; key < config.sequence_length; ++key) {
                const double scaled =
                    config.attention_score_scale *
                    score_value_for_softmax_layout(
                        scores, config, head, query, key);
                exp_sum += euston_exp_approx_for_demo(
                    scaled - shift, config);
            }
            const double inverse =
                euston_inverse_approx_for_demo(exp_sum, config);
            const double row_sum = exp_sum * inverse;
            const bool domain_unsafe =
                reduced_max > config.exp_domain_max ||
                reduced_min < config.exp_domain_min ||
                !std::isfinite(exp_sum);
            const bool inverse_unsafe =
                !std::isfinite(exp_sum) || exp_sum <= 0.0 ||
                exp_sum >= config.inverse_bound;
            const bool row_sum_below_gate =
                std::isfinite(row_sum) &&
                row_sum < config.row_sum_min_gate;
            const bool row_sum_unsafe =
                row_sum_below_gate || !std::isfinite(row_sum);
            const bool unsafe =
                domain_unsafe || inverse_unsafe || row_sum_unsafe;
            stats.shifted_min = std::min(stats.shifted_min, shifted_min);
            stats.shifted_max = std::max(stats.shifted_max, shifted_max);
            stats.reduced_min = std::min(stats.reduced_min, reduced_min);
            stats.reduced_max = std::max(stats.reduced_max, reduced_max);
            stats.spread_max = std::max(stats.spread_max, row_max - row_min);
            stats.exp_sum_min = std::min(stats.exp_sum_min, exp_sum);
            stats.exp_sum_max = std::max(stats.exp_sum_max, exp_sum);
            stats.row_sum_min = std::min(stats.row_sum_min, row_sum);
            stats.row_sum_max = std::max(stats.row_sum_max, row_sum);
            ++stats.rows;
            if (unsafe) {
                ++stats.unsafe_rows;
            }
            if (inverse_unsafe) {
                ++stats.inverse_unsafe_rows;
            }
            if (row_sum_unsafe) {
                if (row_sum_below_gate) {
                    ++stats.row_sum_below_gate_rows;
                }
            }
            if (!std::isfinite(row_sum)) {
                ++stats.row_sum_nonfinite_rows;
            }
            if (kEmitPrecisionDiagnostics && print_rows && unsafe) {
                std::cerr << "[encoder24] layer " << layer
                          << " softmax_domain row head=" << head
                          << " query=" << query
                          << " score_min=" << row_min
                          << " score_max=" << row_max
                          << " spread=" << (row_max - row_min)
                          << " shift=" << shift
                          << " shifted_min=" << shifted_min
                          << " shifted_max=" << shifted_max
                          << " reduced_min=" << reduced_min
                          << " reduced_max=" << reduced_max
                          << " exp_sum=" << exp_sum
                          << " inverse_bound=" << config.inverse_bound
                          << " row_sum_min_gate="
                          << config.row_sum_min_gate
                          << " row_sum=" << row_sum
                          << '\n';
            }
        }
    }
    if (stats.rows == 0) {
        stats.shifted_min = stats.shifted_max = 0.0;
        stats.reduced_min = stats.reduced_max = 0.0;
        stats.exp_sum_min = stats.exp_sum_max = 0.0;
        stats.row_sum_min = stats.row_sum_max = 0.0;
    }
    if constexpr (kEmitPrecisionDiagnostics) {
        std::cerr << "[encoder24] layer " << layer
                  << " softmax_domain summary unsafe_rows="
                  << stats.unsafe_rows << '/' << stats.rows
                  << " shifted_range=[" << stats.shifted_min
                  << "," << stats.shifted_max << "]"
                  << " reduced_range=[" << stats.reduced_min
                  << "," << stats.reduced_max << "]"
                  << " domain=[" << config.exp_domain_min
                  << "," << config.exp_domain_max << "]"
                  << " range_reduction_power="
                  << config.exp_range_reduction_power
                  << " max_spread=" << stats.spread_max
                  << " exp_sum_range=[" << stats.exp_sum_min
                  << "," << stats.exp_sum_max << "]"
                  << " inverse_bound=" << config.inverse_bound
                  << " inverse_unsafe_rows="
                  << stats.inverse_unsafe_rows
                  << " row_sum_range=[" << stats.row_sum_min
                  << "," << stats.row_sum_max << "]"
                  << " row_sum_min_gate=" << config.row_sum_min_gate
                  << " row_sum_below_gate_rows="
                  << stats.row_sum_below_gate_rows
                  << " row_sum_nonfinite_rows="
                  << stats.row_sum_nonfinite_rows
                  << '\n';
    }
    return stats;
}

void print_layernorm_diagnostic_errors(
    const std::string& label,
    const nolinear::EustonLayerNormDiagnostics& actual,
    const nolinear::EustonLayerNormDiagnostics& expected,
    const HostMatrix& exact_normalized) {
    if constexpr (!kEmitPrecisionDiagnostics) {
        return;
    }
    if (!actual.available || !expected.available) {
        return;
    }
    const ErrorStats mean_error =
        compare_matrices(actual.mean, expected.mean);
    const ErrorStats centered_error =
        compare_matrices(actual.centered, expected.centered);
    const ErrorStats sum_sq_error =
        compare_matrices(actual.sum_sq, expected.sum_sq);
    const ErrorStats sqrt_error =
        compare_matrices(actual.sqrt_normalized_sum,
                         expected.sqrt_normalized_sum);
    const ErrorStats inverse_error =
        compare_matrices(actual.inverse_sqrt_normalized_sum,
                         expected.inverse_sqrt_normalized_sum);
    const ErrorStats normalized_pre_affine_error =
        compare_matrices(actual.normalized_pre_affine,
                         expected.normalized_pre_affine);
    const ErrorStats normalized_error =
        compare_matrices(actual.normalized, expected.normalized);
    const ErrorStats approx_only_error =
        compare_matrices(expected.normalized, exact_normalized);

    std::cerr << "[encoder24] " << label
              << " diagnostics mean mse=" << mean_error.mse
              << " max=" << mean_error.max_abs_error
              << " centered mse=" << centered_error.mse
              << " max=" << centered_error.max_abs_error
              << " sum_sq mse=" << sum_sq_error.mse
              << " max=" << sum_sq_error.max_abs_error
              << '\n';
    std::cerr << "[encoder24] " << label
              << " diagnostics sqrt mse=" << sqrt_error.mse
              << " max=" << sqrt_error.max_abs_error
              << " inverse mse=" << inverse_error.mse
              << " max=" << inverse_error.max_abs_error
              << " normalized_pre_affine mse="
              << normalized_pre_affine_error.mse
              << " max="
              << normalized_pre_affine_error.max_abs_error
              << '\n';
    std::cerr << "[encoder24] " << label
              << " diagnostics normalized_vs_approx mse="
              << normalized_error.mse
              << " max=" << normalized_error.max_abs_error
              << " approx_vs_exact mse=" << approx_only_error.mse
              << " max=" << approx_only_error.max_abs_error
              << '\n';
}

linear::MpcMatrixShares refresh_wrapped_matrix_two_party(
    runtime::TwoPartyRuntime* two_party,
    const linear::MpcMatrixShares& shares,
    std::uint64_t seed,
    double mask_amplitude,
    double wrap_period,
    double wrap_threshold,
    double& refresh_ms,
    std::uint64_t& refresh_comm_bytes) {
    runtime::MatrixShareRefreshResult refreshed =
        runtime::refresh_matrix_shares_two_party(
            two_party, shares, seed, mask_amplitude,
            wrap_period, wrap_threshold);
    refresh_ms = refreshed.wall_ms;
    refresh_comm_bytes = refreshed.comm_bytes;
    return std::move(refreshed.shares);
}

struct NoSealBackendSetup {
    std::shared_ptr<ckks_matrix::GpuCkksBackend> backend;
    std::vector<int> secret_values;
    std::shared_ptr<ckks_matrix::phantom_runtime::PhantomCkksRuntime>
        phantom_runtime;
    std::vector<std::uint8_t> serialized_secret_key;

    NoSealBackendSetup(
        std::shared_ptr<ckks_matrix::GpuCkksBackend> runtime_backend,
        std::vector<int> recovered_secret_values
        ,
        std::shared_ptr<ckks_matrix::phantom_runtime::PhantomCkksRuntime>
            phantom,
        std::vector<std::uint8_t> secret_payload
        )
        : backend(std::move(runtime_backend)),
          secret_values(std::move(recovered_secret_values))
          ,
          phantom_runtime(std::move(phantom)),
          serialized_secret_key(std::move(secret_payload))
    {}
};

NoSealBackendSetup make_no_seal_backend_setup(
    runtime::TwoPartyRuntime* two_party,
    std::size_t poly_modulus_degree,
    const std::vector<int>& coeff_modulus_bits,
    std::uint64_t secret_seed,
    std::vector<int> rotation_steps = {},
    bool generate_evaluation_keys = false,
    std::vector<std::uint32_t> galois_elts = {}) {
    ckks_matrix::phantom_runtime::PhantomCkksParameters parameters;
    parameters.poly_modulus_degree = poly_modulus_degree;
    parameters.coeff_modulus_bits = coeff_modulus_bits;
    parameters.special_modulus_size = 1;
    parameters.generate_public_key = false;
    parameters.generate_evaluation_keys = generate_evaluation_keys;
    parameters.rotation_steps = std::move(rotation_steps);
    parameters.galois_elts = std::move(galois_elts);

    if (two_party && two_party->enabled() && !two_party->is_alice()) {
        std::vector<std::uint8_t> payload = two_party->recv_bytes();
    auto bundle =
        ckks_matrix::phantom_runtime::make_phantom_sourced_native_gpu_backend(
            parameters, payload);
        return NoSealBackendSetup(
            std::make_shared<ckks_matrix::phantom_runtime::PhantomGpuCkksBackend>(
                std::move(bundle.backend)),
            std::move(bundle.secret_values),
            std::move(bundle.phantom_runtime),
            std::move(bundle.serialized_secret_key));
    }

    auto bundle =
        ckks_matrix::phantom_runtime::make_phantom_sourced_native_gpu_backend(
            parameters);
    if (two_party && two_party->enabled()) {
        two_party->send_bytes(bundle.serialized_secret_key);
    }
    return NoSealBackendSetup(
        std::make_shared<ckks_matrix::phantom_runtime::PhantomGpuCkksBackend>(
            std::move(bundle.backend)),
        std::move(bundle.secret_values),
        std::move(bundle.phantom_runtime),
        std::move(bundle.serialized_secret_key));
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
                    "demo_encoder_24layer supports gpt2 --seq=64");
            }
        } else if (model == "bert-base") {
            if (seq != 128) {
                throw std::invalid_argument(
                    "demo_encoder_24layer supports bert-base --seq=128");
            }
        } else if (model == "bert-large") {
            if (seq != 128) {
                throw std::invalid_argument(
                    "demo_encoder_24layer supports bert-large --seq=128");
            }
        } else {
            throw std::invalid_argument(
                "--model must be gpt2, bert-base, or bert-large");
        }
        const std::string default_layers =
            (model == "gpt2" || model == "bert-base") ? "12" : "24";
        const std::size_t layers =
            static_cast<std::size_t>(
                std::stoull(arg_value(argc, argv, "--layers=", default_layers)));
        if (layers == 0) {
            throw std::invalid_argument("--layers must be positive");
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
        const bool profile_ops =
            has_arg(argc, argv, "--profile-ops") ||
            env_flag_enabled("CHAMELEON_PROFILE_OPS", false);
        const std::string bert_plaintext_dir =
            arg_value(argc, argv, "--bert-plaintext-dir=", "");
        const bool allow_bert_attention_mask_padding =
            has_arg(argc, argv, "--allow-bert-attention-mask-padding");
        const runtime::TwoPartyConfig two_party_config =
            runtime::parse_two_party_config(argc, argv);
        std::unique_ptr<runtime::TwoPartyRuntime> two_party;
        if (two_party_config.enabled) {
            two_party = std::make_unique<runtime::TwoPartyRuntime>(two_party_config);
        }
        const bool two_party_validation = two_party &&
            (has_arg(argc, argv, "--enable-2pc-validation") ||
             env_flag_enabled("CHAMELEON_ENABLE_2PC_VALIDATION", false));
        const bool verbose = false;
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
        const std::string softmax_public_exp_shift_arg =
            arg_value(argc, argv, "--softmax-public-exp-shift=", "");
        softmax_config.public_exp_shift =
            softmax_public_exp_shift_arg.empty()
                ? 4.0
                : std::stod(softmax_public_exp_shift_arg);
        const std::string softmax_poly_modulus_degree_arg =
            arg_value(argc, argv, "--softmax-poly-modulus-degree=", "");
        if (!softmax_poly_modulus_degree_arg.empty()) {
            softmax_config.poly_modulus_degree =
                static_cast<std::size_t>(
                    std::stoull(softmax_poly_modulus_degree_arg));
        }
        const std::string softmax_scale_bits_arg =
            arg_value(argc, argv, "--softmax-scale-bits=", "");
        if (!softmax_scale_bits_arg.empty()) {
            softmax_config.scale_bits = std::stoi(softmax_scale_bits_arg);
        }
        const std::string softmax_coeff_modulus_bits_arg =
            arg_value(argc, argv, "--softmax-coeff-modulus-bits=", "");
        if (!softmax_coeff_modulus_bits_arg.empty()) {
            softmax_config.coeff_modulus_bits =
                parse_int_list_arg(softmax_coeff_modulus_bits_arg,
                                   "--softmax-coeff-modulus-bits");
        }
        const std::string softmax_inverse_bound_arg =
            arg_value(argc, argv, "--softmax-inverse-bound=", "");
        if (!softmax_inverse_bound_arg.empty()) {
            softmax_config.inverse_bound =
                std::stod(softmax_inverse_bound_arg);
        }
        const std::string softmax_inverse_iters_arg =
            arg_value(argc, argv, "--softmax-inverse-iters=", "");
        if (!softmax_inverse_iters_arg.empty()) {
            softmax_config.inverse_iters =
                std::stoi(softmax_inverse_iters_arg);
        }
        if (has_arg(argc, argv, "--softmax-no-scale-metadata-tricks") ||
            env_flag_enabled("CHAMELEON_SOFTMAX_NO_SCALE_METADATA_TRICKS", false)) {
            softmax_config.use_euston_scale_metadata_tricks = false;
        }
        softmax_config.public_exp_shift_margin = std::stod(
            arg_value(argc, argv, "--softmax-calibration-shift-margin=",
                      env_string("CHAMELEON_SOFTMAX_CALIBRATION_SHIFT_MARGIN",
                                 std::to_string(
                                     softmax_config.public_exp_shift_margin))));
        const std::string softmax_inverse_bounds_arg =
            arg_value(argc, argv, "--softmax-calibration-inverse-bounds=",
                      env_string("CHAMELEON_SOFTMAX_CALIBRATION_INVERSE_BOUNDS",
                                 ""));
        if (!softmax_inverse_bounds_arg.empty()) {
            softmax_config.inverse_bound_candidates =
                parse_double_list_arg(
                    softmax_inverse_bounds_arg,
                    "--softmax-calibration-inverse-bounds");
        }
        softmax_config.row_sum_min_gate = std::stod(
            arg_value(argc, argv, "--softmax-row-sum-min-gate=",
                      env_string("CHAMELEON_SOFTMAX_ROW_SUM_MIN_GATE",
                                 std::to_string(
                                     softmax_config.row_sum_min_gate))));
        const std::string softmax_exp_rr_arg =
            arg_value(argc, argv, "--softmax-exp-range-reduction-power=", "");
        if (!softmax_exp_rr_arg.empty()) {
            softmax_config.exp_range_reduction_power =
                std::stoi(softmax_exp_rr_arg);
        }
        const std::string softmax_exp_domain_min_arg =
            arg_value(argc, argv, "--softmax-exp-domain-min=", "");
        if (!softmax_exp_domain_min_arg.empty()) {
            softmax_config.exp_domain_min =
                std::stod(softmax_exp_domain_min_arg);
        }
        const std::string softmax_exp_domain_max_arg =
            arg_value(argc, argv, "--softmax-exp-domain-max=", "");
        if (!softmax_exp_domain_max_arg.empty()) {
            softmax_config.exp_domain_max =
                std::stod(softmax_exp_domain_max_arg);
        }
        const bool softmax_allow_out_of_domain =
            has_arg(argc, argv, "--softmax-allow-out-of-domain") ||
            env_flag_enabled("CHAMELEON_SOFTMAX_ALLOW_OUT_OF_DOMAIN", false);
        softmax_config.enforce_exp_domain =
            !softmax_allow_out_of_domain ||
            has_arg(argc, argv, "--softmax-enforce-exp-domain") ||
            has_arg(argc, argv, "--softmax-hard-domain-gate") ||
            env_flag_enabled("CHAMELEON_SOFTMAX_ENFORCE_EXP_DOMAIN", false);
        const bool softmax_hard_domain_gate =
            has_arg(argc, argv, "--softmax-hard-domain-gate") ||
            env_flag_enabled("CHAMELEON_SOFTMAX_HARD_DOMAIN_GATE", false);
        const bool softmax_print_domain_rows =
            has_arg(argc, argv, "--softmax-print-domain-rows") ||
            env_flag_enabled("CHAMELEON_SOFTMAX_PRINT_DOMAIN_ROWS", false);
        const bool softmax_auto_calibrate =
            !has_arg(argc, argv, "--softmax-no-auto-calibrate") &&
            (has_arg(argc, argv, "--softmax-auto-calibrate") ||
             env_flag_enabled("CHAMELEON_SOFTMAX_AUTO_CALIBRATE", true));
        const bool softmax_evaluator_mae_gate =
            (!two_party || two_party_validation) &&
            !has_arg(argc, argv, "--softmax-disable-evaluator-mae-gate") &&
            env_flag_enabled("CHAMELEON_SOFTMAX_EVALUATOR_MAE_GATE", true);
        const double softmax_evaluator_mae_tolerance = std::stod(
            arg_value(argc, argv, "--softmax-evaluator-mae-tolerance=",
                      env_string("CHAMELEON_SOFTMAX_EVALUATOR_MAE_TOLERANCE",
                                 "1e-4")));
        const int softmax_calibration_max_inverse_iters = std::stoi(
            arg_value(
                argc, argv, "--softmax-calibration-max-inverse-iters=",
                std::to_string(softmax_config.inverse_iters)));
        if (softmax_calibration_max_inverse_iters <
            softmax_config.inverse_iters) {
            throw std::invalid_argument(
                "--softmax-calibration-max-inverse-iters must be >= "
                "--softmax-inverse-iters");
        }

        attention_config.sinc_pack_column_threads = mpc_threads;
        apply_score_attention_sinc_variant(
            score_sinc_variant, score_config, attention_config);

        mha_config.branch_threads = he_threads;
        mha_config.branch_openmp = he_threads > 1;

        layernorm_config.he_threads = he_threads;
        layernorm_config.mpc_threads = mpc_threads;
        layernorm_config.use_euston_scale_metadata_tricks =
            !has_arg(argc, argv, "--no-layernorm-scale-metadata-tricks");
        const std::string layernorm_inverse_iters_arg =
            arg_value(argc, argv, "--layernorm-inverse-iters=", "");
        if (!layernorm_inverse_iters_arg.empty()) {
            layernorm_config.inverse_iters =
                std::stoi(layernorm_inverse_iters_arg);
        }
        const std::string layernorm_sqrt_degree_arg =
            arg_value(argc, argv, "--layernorm-sqrt-poly-degree=",
                      env_string("CHAMELEON_LAYERNORM_SQRT_POLY_DEGREE", ""));
        if (!layernorm_sqrt_degree_arg.empty()) {
            layernorm_config.sqrt_poly_degree =
                std::stoi(layernorm_sqrt_degree_arg);
        }
        if (layernorm_inverse_iters_arg.empty() &&
            layernorm_config.sqrt_poly_degree < 3) {
            layernorm_config.inverse_iters = 3;
        }
        const std::string layernorm_inverse_product_gate_arg =
            arg_value(
                argc, argv, "--layernorm-inverse-product-min-gate=",
                env_string("CHAMELEON_LAYERNORM_INVERSE_PRODUCT_MIN_GATE", ""));
        if (!layernorm_inverse_product_gate_arg.empty()) {
            layernorm_config.inverse_product_min_gate =
                std::stod(layernorm_inverse_product_gate_arg);
        }
        const bool nonlinear_long_chain =
            has_arg(argc, argv, "--nonlinear-long-chain") ||
            env_flag_enabled("CHAMELEON_NONLINEAR_LONG_CHAIN", false);
        if (nonlinear_long_chain) {
            if (softmax_coeff_modulus_bits_arg.empty() &&
                softmax_config.exp_range_reduction_power > 0) {
                softmax_config.coeff_modulus_bits =
                    {58, 38, 38, 38, 38, 38, 38, 38, 38,
                     38, 38, 38, 38, 38, 38, 38, 42, 58};
            }
            layernorm_config.coeff_modulus_bits =
                {58, 42, 42, 42, 42, 42, 42, 42,
                 42, 42, 42, 42, 42, 42, 58};
            if (layernorm_inverse_iters_arg.empty()) {
                layernorm_config.inverse_iters =
                    layernorm_config.sqrt_poly_degree >= 3 ? 2 : 4;
            }
        }
        if (softmax_coeff_modulus_bits_arg.empty() &&
            (softmax_config.exp_range_reduction_power > 0 ||
             (softmax_auto_calibrate &&
              softmax_config.enforce_exp_domain))) {
            softmax_config.coeff_modulus_bits =
                {58, 38, 38, 38, 38, 38, 38, 38, 38,
                 38, 38, 38, 38, 38, 38, 38, 42, 58};
        }
        const std::string layernorm_scale_bits_arg =
            arg_value(argc, argv, "--layernorm-scale-bits=", "");
        if (!layernorm_scale_bits_arg.empty()) {
            layernorm_config.scale_bits =
                std::stoi(layernorm_scale_bits_arg);
        }
        const std::string layernorm_coeff_modulus_bits_arg =
            arg_value(argc, argv, "--layernorm-coeff-modulus-bits=", "");
        if (!layernorm_coeff_modulus_bits_arg.empty()) {
            layernorm_config.coeff_modulus_bits =
                parse_int_list_arg(layernorm_coeff_modulus_bits_arg,
                                   "--layernorm-coeff-modulus-bits");
        }
        if (has_arg(argc, argv, "--no-layernorm-hard-sqrt-domain") ||
            env_flag_enabled("CHAMELEON_DISABLE_LAYERNORM_HARD_SQRT_DOMAIN",
                             false)) {
            layernorm_config.enforce_sqrt_domain = false;
        }
        const bool layernorm_auto_calibrate =
            !has_arg(argc, argv, "--no-layernorm-auto-calibrate") &&
            !env_flag_enabled("CHAMELEON_DISABLE_LAYERNORM_AUTO_CALIBRATE", false);
        const bool layernorm_diagnostics =
            has_arg(argc, argv, "--layernorm-diagnostics") ||
            env_flag_enabled("CHAMELEON_LAYERNORM_DIAGNOSTICS", false);
        const double layernorm_calibration_cap = std::stod(
            arg_value(argc, argv, "--layernorm-calibration-cap=", "0.0"));
        if (layernorm_calibration_cap < 0.0) {
            throw std::invalid_argument(
                "--layernorm-calibration-cap must be non-negative");
        }

        fc1_config.branch_threads = he_threads;
        fc1_config.branch_openmp = he_threads > 1;

        gelu_config.he_threads = he_threads;
        gelu_config.mpc_threads = mpc_threads;
        const std::string gelu_scale_bits_arg =
            arg_value(argc, argv, "--gelu-scale-bits=", "");
        if (!gelu_scale_bits_arg.empty()) {
            gelu_config.scale_bits = std::stoi(gelu_scale_bits_arg);
        }
        const std::string gelu_coeff_modulus_bits_arg =
            arg_value(argc, argv, "--gelu-coeff-modulus-bits=", "");
        if (!gelu_coeff_modulus_bits_arg.empty()) {
            gelu_config.coeff_modulus_bits =
                parse_int_list_arg(gelu_coeff_modulus_bits_arg.c_str(),
                                   "--gelu-coeff-modulus-bits");
        }
        const std::string gelu_input_scale_factor_arg =
            arg_value(argc, argv, "--gelu-input-scale-factor=", "");
        if (!gelu_input_scale_factor_arg.empty()) {
            gelu_config.input_scale_factor =
                std::stod(gelu_input_scale_factor_arg);
        }

        fc2_config.branch_threads = he_threads;
        fc2_config.branch_openmp = he_threads > 1;

        std::unique_ptr<plaintext::BertPlaintextBundle> bert_plaintext;
        if (!bert_plaintext_dir.empty()) {
            bert_plaintext =
                std::make_unique<plaintext::BertPlaintextBundle>(
                    plaintext::load_bert_plaintext_bundle(bert_plaintext_dir));
            if (bert_plaintext->config.hidden_size != qkv_config.hidden_size ||
                bert_plaintext->config.sequence_length != qkv_config.sequence_length) {
                throw std::invalid_argument(
                    "BERT plaintext bundle shape does not match encoder model/seq");
            }
            if (bert_plaintext->config.has_encoder) {
                if (bert_plaintext->config.intermediate_size !=
                        fc1_config.intermediate_size ||
                    bert_plaintext->encoder_layers.size() <
                        layers) {
                    throw std::invalid_argument(
                        "BERT plaintext encoder weights do not match requested layers");
                }
                if (softmax_public_exp_shift_arg.empty()) {
                    softmax_config.public_exp_shift = 6.0;
                }
            }
            if (!allow_bert_attention_mask_padding &&
                !plaintext::attention_mask_all_ones(bert_plaintext->input)) {
                throw std::invalid_argument(
                    "BERT plaintext bundle contains padding attention_mask=0, "
                    "but the encrypted encoder path does not yet apply attention masks; "
                    "use an unpadded input or pass --allow-bert-attention-mask-padding "
                    "for debug-only runs");
            }
        }

        if constexpr (kEmitPrecisionDiagnostics) {
            std::cout << "demo_encoder_24layer: model=" << model
                  << " seq=" << seq
                  << " layers=" << layers
                  << " hidden=" << qkv_config.hidden_size
                  << " intermediate=" << fc1_config.intermediate_size
                  << " heads=" << score_config.num_heads
                  << " he_threads=" << he_threads
                  << " mpc_threads=" << mpc_threads
                  << " qkv_stack_fusion="
                  << (qkv_config.stack_fusion ? "true" : "false")
                  << " linear_poly_modulus_degree="
		                  << qkv_config.poly_modulus_degree
	                  << " linear_coeff_modulus_bits="
	                  << modulus_bits_to_string(qkv_config.coeff_modulus_bits)
	                  << " linear_scale=2^" << qkv_config.scale_bits
	                  << " qkv_parallel=" << (qkv_parallel ? "true" : "false")
                  << " qkv_projection_threads=" << qkv_projection_threads
                  << " softmax=softmax_euston_mpc"
                  << " softmax_public_exp_shift="
                  << softmax_config.public_exp_shift
                  << " softmax_scale_metadata_tricks="
                  << (softmax_config.use_euston_scale_metadata_tricks
                          ? "true"
                          : "false")
                  << " softmax_inverse_bound="
                  << softmax_config.inverse_bound
                  << " softmax_inverse_iters="
                  << softmax_config.inverse_iters
                  << " softmax_auto_calibrate="
                  << (softmax_auto_calibrate ? "true" : "false")
                  << " softmax_evaluator_mae_gate="
                  << (softmax_evaluator_mae_gate ? "true" : "false")
                  << " softmax_evaluator_mae_tolerance="
                  << softmax_evaluator_mae_tolerance
                  << " softmax_calibration_shift_margin="
                  << softmax_config.public_exp_shift_margin
                  << " softmax_row_sum_min_gate="
                  << softmax_config.row_sum_min_gate
                  << " softmax_exp_range_reduction_power="
                  << softmax_config.exp_range_reduction_power
                  << " softmax_exp_domain=["
                  << softmax_config.exp_domain_min << ','
                  << softmax_config.exp_domain_max << ']'
                  << " softmax_enforce_exp_domain="
                  << (softmax_config.enforce_exp_domain ? "true" : "false")
                  << " softmax_hard_domain_gate="
                  << (softmax_hard_domain_gate ? "true" : "false")
                  << " softmax_ckks_N="
                  << softmax_config.poly_modulus_degree
                  << " softmax_coeff_modulus_bits="
                  << modulus_bits_to_string(softmax_config.coeff_modulus_bits)
                  << " softmax_scale=2^"
                  << softmax_config.scale_bits
                  << " layernorm_scale_metadata_tricks="
                  << (layernorm_config.use_euston_scale_metadata_tricks
                          ? "true" : "false")
                  << " layernorm_calibration_cap="
                  << layernorm_calibration_cap
                  << " layernorm_inverse_iters="
                  << layernorm_config.inverse_iters
                  << " layernorm_sqrt_poly_degree="
                  << layernorm_config.sqrt_poly_degree
                  << " layernorm_inverse_product_min_gate="
                  << layernorm_config.inverse_product_min_gate
                  << " nonlinear_long_chain="
                  << (nonlinear_long_chain ? "true" : "false")
                  << " layernorm_enforce_sqrt_domain="
                  << (layernorm_config.enforce_sqrt_domain ? "true" : "false")
                  << " layernorm_sqrt_preferred_domain=["
                  << layernorm_config.sqrt_domain_preferred_min << ','
                  << layernorm_config.sqrt_domain_preferred_max << ']'
                  << " layernorm_sqrt_hard_domain=["
                  << layernorm_config.sqrt_domain_hard_min << ','
                  << layernorm_config.sqrt_domain_hard_max << ']'
                  << " layernorm_ckks_N="
                  << layernorm_config.poly_modulus_degree
                  << " layernorm_coeff_modulus_bits="
                  << modulus_bits_to_string(layernorm_config.coeff_modulus_bits)
                  << " layernorm_scale=2^"
                  << layernorm_config.scale_bits
                  << " layernorm_auto_calibrate="
                  << (layernorm_auto_calibrate ? "true" : "false")
                  << " layernorm_diagnostics="
                  << (layernorm_diagnostics ? "true" : "false")
                  << " gelu_input_scale_factor="
                  << gelu_config.input_scale_factor
                  << " gelu_ckks_N="
                  << gelu_config.poly_modulus_degree
                  << " gelu_coeff_modulus_bits="
                  << modulus_bits_to_string(gelu_config.coeff_modulus_bits)
                  << " gelu_scale=2^"
                  << gelu_config.scale_bits
                  << " score_sinc_variant=" << score_sinc_variant
                  << " bert_plaintext="
                  << (bert_plaintext ? "enabled" : "disabled")
                  << " bert_encoder_weights="
                  << (bert_plaintext && bert_plaintext->config.has_encoder
                          ? "enabled"
                          : "disabled")
                  << " two_party="
                  << (two_party ? runtime::party_name(two_party->party())
                                : "disabled")
                  << " two_party_validation="
                  << (two_party_validation ? "enabled" : "disabled")
                  << " patched_seal="
                  << "false"
                      << '\n';
        }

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
        auto qkv_setup = make_no_seal_backend_setup(
            two_party.get(), qkv_config.poly_modulus_degree,
            qkv_config.coeff_modulus_bits, qkv_secret_seed);
        auto score_setup = make_no_seal_backend_setup(
            two_party.get(), score_config.poly_modulus_degree,
            score_config.coeff_modulus_bits, score_secret_seed, {}, true,
            linear::linear_score_galois_elts(score_config));
        auto softmax_setup = make_no_seal_backend_setup(
            two_party.get(), softmax_config.poly_modulus_degree,
            softmax_config.coeff_modulus_bits, softmax_secret_seed,
            nolinear::euston_softmax_rotation_steps(softmax_config), true);
        auto attention_setup = make_no_seal_backend_setup(
            two_party.get(), attention_config.poly_modulus_degree,
            attention_config.coeff_modulus_bits, attention_secret_seed, {}, true,
            linear::attention_head_galois_elts(attention_config));
        auto mha_setup = make_no_seal_backend_setup(
            two_party.get(), mha_config.poly_modulus_degree,
            mha_config.coeff_modulus_bits, mha_secret_seed);
        auto layernorm_setup = make_no_seal_backend_setup(
            two_party.get(), layernorm_config.poly_modulus_degree,
            layernorm_config.coeff_modulus_bits, layernorm_secret_seed,
            nolinear::euston_layernorm_rotation_steps(layernorm_config), true);
        auto fc1_setup = make_no_seal_backend_setup(
            two_party.get(), fc1_config.poly_modulus_degree,
            fc1_config.coeff_modulus_bits, fc1_secret_seed);
        auto gelu_setup = make_no_seal_backend_setup(
            two_party.get(), gelu_config.poly_modulus_degree,
            gelu_config.coeff_modulus_bits, gelu_secret_seed, {}, true);
        auto fc2_setup = make_no_seal_backend_setup(
            two_party.get(), fc2_config.poly_modulus_degree,
            fc2_config.coeff_modulus_bits, fc2_secret_seed);

        auto& qkv_context = *qkv_setup.backend;
        auto& score_context = *score_setup.backend;
        auto& softmax_context = *softmax_setup.backend;
        auto& attention_context = *attention_setup.backend;
        auto& mha_context = *mha_setup.backend;
        auto& layernorm_context = *layernorm_setup.backend;
        auto& fc1_context = *fc1_setup.backend;
        auto& gelu_context = *gelu_setup.backend;
        auto& fc2_context = *fc2_setup.backend;
        const auto& qkv_secret_values = qkv_setup.secret_values;
        const auto& score_secret_values = score_setup.secret_values;
        const auto& softmax_secret_values = softmax_setup.secret_values;
        const auto& attention_secret_values = attention_setup.secret_values;
        const auto& mha_secret_values = mha_setup.secret_values;
        const auto& layernorm_secret_values = layernorm_setup.secret_values;
        const auto& fc1_secret_values = fc1_setup.secret_values;
        const auto& gelu_secret_values = gelu_setup.secret_values;
        const auto& fc2_secret_values = fc2_setup.secret_values;
        linear::LinearQkvKeyBundle qkv_modpack_keys;
        qkv_modpack_keys.modpack_switching_keys =
            runtime::make_no_seal_modpack_switching_keys(
                qkv_context, linear::rows_per_ciphertext(qkv_config),
                qkv_secret_values,
                qkv_config.mask_seed ^ 0x514b564d504bULL);
        linear::LinearScoreKeyBundle score_key_bundle{
            runtime::make_no_seal_rlwe_evaluation_keys(
                score_context, linear::linear_score_galois_elts(score_config),
                score_secret_values,
                score_config.mask_seed ^ 0x53434f524b4559ULL)};
        nolinear::EustonSoftmaxKeyBundle softmax_key_bundle{
            runtime::make_no_seal_rlwe_evaluation_keys(
                softmax_context,
                nolinear::euston_softmax_galois_elts(softmax_config),
                softmax_secret_values,
                0x534f46544b4559ULL)};
        linear::AttentionHeadKeyBundle attention_key_bundle{
            runtime::make_no_seal_rlwe_evaluation_keys(
                attention_context,
                linear::attention_head_galois_elts(attention_config),
                attention_secret_values,
                attention_config.mask_seed ^ 0x4154544b4559ULL)};
        linear::MultiHeadAttentionKeyBundle mha_modpack_keys;
        mha_modpack_keys.modpack_switching_keys =
            runtime::make_no_seal_modpack_switching_keys(
                mha_context,
                linear::multi_head_attention_rows_per_ciphertext(mha_config),
                mha_secret_values,
                mha_config.mask_seed ^ 0x4d48414d504bULL);
        nolinear::EustonLayerNormKeyBundle layernorm_key_bundle{
            runtime::make_no_seal_rlwe_evaluation_keys(
                layernorm_context,
                nolinear::euston_layernorm_galois_elts(layernorm_config),
                layernorm_secret_values,
                layernorm_config.mask_seed ^ 0x4c4e4b4559ULL)};
        linear::LinearFc1KeyBundle fc1_modpack_keys;
        fc1_modpack_keys.modpack_switching_keys =
            runtime::make_no_seal_modpack_switching_keys(
                fc1_context,
                linear::linear_fc1_rows_per_ciphertext(fc1_config),
                fc1_secret_values,
                fc1_config.mask_seed ^ 0x4643314d504bULL);
        nolinear::MoaiGeluKeyBundle gelu_key_bundle{
            runtime::make_no_seal_rlwe_evaluation_keys(
                gelu_context, {}, gelu_secret_values,
                gelu_config.mask_seed ^ 0x47454c554b4559ULL)};
        linear::LinearFc2KeyBundle fc2_modpack_keys;
        fc2_modpack_keys.modpack_switching_keys =
            runtime::make_no_seal_modpack_switching_keys(
                fc2_context,
                linear::linear_fc2_rows_per_ciphertext(fc2_config),
                fc2_secret_values,
                fc2_config.mask_seed ^ 0x4643324d504bULL);
        if (two_party) {
            runtime::warmup_sci_bridge_runtime();
        }
        const std::uint64_t main_setup_comm_bytes =
            two_party ? two_party->comm_bytes() : 0;
        const std::uint64_t main_setup_rounds =
            two_party ? two_party->rounds() : 0;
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
        HostMatrix reference_state;
        if (bert_plaintext) {
            const auto plaintext_front_start = Clock::now();
            reference_state =
                plaintext::bert_embedding_output_transposed(*bert_plaintext);
            std::cout << std::fixed << std::setprecision(3)
                      << "bert_plaintext_frontend_ms="
                      << elapsed_ms(plaintext_front_start)
                      << std::defaultfloat << '\n';
        } else {
            reference_state =
                make_matrix(qkv_config.hidden_size, qkv_config.sequence_length,
                            0x494e505554313238ULL, hidden_amplitude);
        }
        HostMatrix exact_reference_state = reference_state;
        linear::MpcMatrixShares state_shares =
            make_matrix_shares(reference_state, 0x494e5055544d5043ULL,
                               share_mask_amplitude);
        if (two_party) {
            state_shares =
                runtime::keep_local_matrix_share(state_shares, two_party->party());
        }

        const linear::LinearQkvWeights synthetic_qkv_weights{
            make_matrix(qkv_config.hidden_size, qkv_config.hidden_size,
                        0x51574549474854ULL, weight_amplitude),
            make_matrix(qkv_config.hidden_size, qkv_config.hidden_size,
                        0x4b574549474854ULL, weight_amplitude),
            make_matrix(qkv_config.hidden_size, qkv_config.hidden_size,
                        0x56574549474854ULL, weight_amplitude)};
        const HostMatrix synthetic_mha_weight_transposed =
            make_matrix(mha_config.hidden_size, mha_config.hidden_size,
                        0x4f574549474854ULL, weight_amplitude);
        const HostMatrix synthetic_fc1_weight_transposed =
            make_matrix(fc1_config.intermediate_size, fc1_config.hidden_size,
                        0x4643315745494748ULL, weight_amplitude);
        const HostMatrix synthetic_fc2_weight_transposed =
            make_matrix(fc2_config.hidden_size, fc2_config.intermediate_size,
                        0x4643325745494748ULL, weight_amplitude);

        std::vector<StageSummary> aggregate_stages;
        std::vector<ConversionSummary> aggregate_conversions;
        double reference_total_ms = 0.0;
        double measured_total_ms = 0.0;

        for (std::size_t layer = 0; layer < layers; ++layer) {
            const plaintext::BertPlaintextEncoderLayer* bert_layer =
                bert_plaintext && bert_plaintext->config.has_encoder
                    ? &bert_plaintext->encoder_layers.at(layer)
                    : nullptr;
            const linear::LinearQkvWeights& qkv_weights =
                bert_layer ? bert_layer->qkv_weights : synthetic_qkv_weights;
            const HostMatrix& mha_weight_transposed =
                bert_layer ? bert_layer->attention_output_weight_transposed
                           : synthetic_mha_weight_transposed;
            const HostMatrix& fc1_weight_transposed =
                bert_layer ? bert_layer->intermediate_weight_transposed
                           : synthetic_fc1_weight_transposed;
            const HostMatrix& fc2_weight_transposed =
                bert_layer ? bert_layer->output_weight_transposed
                           : synthetic_fc2_weight_transposed;
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer << '\n';
                if (two_party) {
                    linear::MpcMatrixShares input_check =
                        two_party->reconstruct_matrix_shares_for_validation(
                            state_shares, "encoder24 layer input debug");
                    const HostMatrix input_open = open_shares(input_check);
                    const ErrorStats input_error =
                        compare_matrices(input_open, reference_state);
                    std::cerr << "[encoder24] layer " << layer
                              << " input open max_abs="
                              << max_abs_matrix(input_open)
                              << " mse_vs_reference="
                              << input_error.mse
                              << " max_abs_error="
                              << input_error.max_abs_error
                              << '\n';
                }
            }

            const auto reference_start = Clock::now();
            if (verbose) {
                print_matrix_distribution(
                    "layer " + std::to_string(layer) +
                        " reference input",
                    reference_state);
                const ErrorStats input_approx_vs_exact =
                    compare_matrices(reference_state, exact_reference_state);
                std::cerr << "[encoder24] layer " << layer
                          << " plaintext_approx_input_vs_exact mse="
                          << input_approx_vs_exact.mse
                          << " max_abs_error="
                          << input_approx_vs_exact.max_abs_error
                          << '\n';
                const HostMatrix input_open =
                    open_matrix_for_stage_parity(
                        state_shares, two_party.get(),
                        "encoder24 input stage parity");
                print_stage_matrix_parity(
                    layer, "Input", reference_state, exact_reference_state,
                    input_open);
            }
            HostMatrix q_reference =
                multiply_left_plain(qkv_weights.q_transposed, reference_state);
            HostMatrix k_reference =
                multiply_left_plain(qkv_weights.k_transposed, reference_state);
            HostMatrix v_reference =
                multiply_left_plain(qkv_weights.v_transposed, reference_state);
            if (bert_layer) {
                q_reference =
                    add_public_bias_to_matrix(q_reference,
                                              bert_layer->query_bias);
                k_reference =
                    add_public_bias_to_matrix(k_reference,
                                              bert_layer->key_bias);
                v_reference =
                    add_public_bias_to_matrix(v_reference,
                                              bert_layer->value_bias);
            }
            if (verbose) {
                print_matrix_distribution(
                    "layer " + std::to_string(layer) +
                        " reference Q",
                    q_reference);
                print_matrix_distribution(
                    "layer " + std::to_string(layer) +
                        " reference K",
                    k_reference);
                print_matrix_distribution(
                    "layer " + std::to_string(layer) +
                        " reference V",
                    v_reference);
            }
            const std::vector<HostMatrix> score_reference =
                linear::reference_scores_from_transposed_qk(
                    q_reference, k_reference, score_config);
            nolinear::EustonSoftmaxConfig layer_softmax_config =
                softmax_config;
            if (verbose) {
                print_score_distribution(
                    "layer " + std::to_string(layer) +
                        " reference attention score",
                    score_reference, layer_softmax_config);
            }
            if (softmax_auto_calibrate &&
                layer_softmax_config.enforce_exp_domain &&
                softmax_exp_rr_arg.empty()) {
                const int required_rr =
                    required_euston_range_reduction_power(
                        score_reference, layer_softmax_config);
                if (required_rr >
                    layer_softmax_config.exp_range_reduction_power) {
                    if (verbose) {
                        std::cerr << "[encoder24] layer " << layer
                                  << " softmax auto range_reduction_power="
                                  << required_rr
                                  << " reason=max_score_spread_exceeds_domain"
                                  << '\n';
                    }
                    layer_softmax_config.exp_range_reduction_power =
                        required_rr;
                }
            }
            if (softmax_auto_calibrate) {
                const nolinear::EustonSoftmaxCalibrationStats calibration =
                    nolinear::calibrate_euston_softmax_scores(
                        score_reference, layer_softmax_config,
                        softmax_calibration_max_inverse_iters);
                layer_softmax_config.public_exp_shift_by_head =
                    calibration.public_exp_shift_by_head;
                layer_softmax_config.public_exp_shift_by_head_query =
                    calibration.public_exp_shift_by_head_query;
                layer_softmax_config.inverse_bound =
                    calibration.inverse_bound;
                layer_softmax_config.inverse_iters =
                    calibration.inverse_iters;
                layer_softmax_config.exp_range_reduction_power =
                    calibration.exp_range_reduction_power;
                if (verbose) {
                    std::cerr << "[encoder24] layer " << layer
                              << " softmax calibration inverse_bound="
                              << calibration.inverse_bound
                              << " inverse_iters="
                              << calibration.inverse_iters
                              << " range_reduction_power="
                              << calibration.exp_range_reduction_power
                              << " approx_mse="
                              << calibration.approx_mse
                              << " approx_mae="
                              << calibration.approx_mean_abs_error
                              << " approx_max_abs_error="
                              << calibration.approx_max_abs_error
                              << " approx_row_sum_range=["
                              << calibration.approx_row_sum_min
                              << ","
                              << calibration.approx_row_sum_max
                              << "] exp_sum_range=["
                              << calibration.exp_sum_min
                              << ","
                              << calibration.exp_sum_max
                              << "] head_shift_avg=[";
                    for (std::size_t h = 0;
                         h < calibration.public_exp_shift_by_head.size();
                         ++h) {
                        if (h != 0) {
                            std::cerr << ",";
                        }
                        std::cerr
                            << calibration.public_exp_shift_by_head[h];
                    }
                    const MatrixValueStats shift_stats =
                        matrix_value_stats(
                            layer_softmax_config
                                .public_exp_shift_by_head_query);
                    std::cerr << "] query_shift_min/avg/max="
                              << shift_stats.min << '/'
                              << shift_stats.avg << '/'
                              << shift_stats.max
                              << " shift_margin="
                              << layer_softmax_config.public_exp_shift_margin
                              << '\n';
                }
            }
            if (verbose || softmax_hard_domain_gate ||
                softmax_print_domain_rows ||
                layer_softmax_config.enforce_exp_domain) {
                const SoftmaxDomainStats domain_stats =
                    print_softmax_domain_diagnostics(
                        layer, score_reference, layer_softmax_config,
                        softmax_print_domain_rows);
                if (layer_softmax_config.enforce_exp_domain &&
                    domain_stats.unsafe_rows != 0) {
                    throw std::runtime_error(
                        "softmax domain gate failed: shifted/reduced scores "
                        "or inverse sums violate the configured Euston "
                        "softmax domain");
                }
            }
            const std::vector<HostMatrix> softmax_reference =
                nolinear::reference_euston_softmax(
                    score_reference, layer_softmax_config);
            const std::vector<HostMatrix> softmax_approx_reference =
                nolinear::reference_euston_softmax_approx(
                    score_reference, layer_softmax_config);
            const ErrorStats softmax_plain_approx_error =
                compare_score_matrices(softmax_approx_reference,
                                       softmax_reference);
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " softmax plaintext_approx_vs_exact mse="
                          << softmax_plain_approx_error.mse
                          << " mae="
                          << softmax_plain_approx_error.mean_abs_error
                          << " max_abs_error="
                          << softmax_plain_approx_error.max_abs_error
                          << '\n';
            }
            const HostMatrix attention_reference =
                linear::reference_attention_head_from_transposed_softmax_v(
                    softmax_approx_reference, v_reference, attention_config);
            HostMatrix mha_reference =
                linear::reference_multi_head_attention_from_transposed(
                    mha_weight_transposed, attention_reference, mha_config);
            if (bert_layer) {
                mha_reference =
                    add_public_bias_to_matrix(
                        mha_reference, bert_layer->attention_output_bias);
            }
            const HostMatrix attn_residual_reference =
                add_matrices(reference_state, mha_reference);
            if (verbose) {
                print_matrix_distribution(
                    "layer " + std::to_string(layer) +
                        " reference MHA",
                    mha_reference);
                print_matrix_distribution(
                    "layer " + std::to_string(layer) +
                        " reference attention residual",
                    attn_residual_reference);
            }

            nolinear::EustonLayerNormConfig layernorm1_config = layernorm_config;
            nolinear::EustonLayerNormConfig layernorm2_config = layernorm_config;
            if (bert_layer) {
                layernorm1_config.gamma =
                    bert_layer->attention_layer_norm_gamma;
                layernorm1_config.beta =
                    bert_layer->attention_layer_norm_beta;
                layernorm2_config.gamma =
                    bert_layer->output_layer_norm_gamma;
                layernorm2_config.beta =
                    bert_layer->output_layer_norm_beta;
            }
            const LayerNormCalibrationStats layernorm1_calibration =
                layernorm_sum_sq_stats(attn_residual_reference, layernorm1_config);
            if (layernorm_auto_calibrate) {
                const nolinear::EustonLayerNormCalibration calibration =
                    nolinear::calibrate_euston_layernorm(
                        attn_residual_reference, layernorm1_config,
                        layernorm_calibration_cap);
                layernorm1_config.calibration_sum_sq =
                    calibration.calibration_sum_sq;
                layernorm1_config.variance_magnify =
                    calibration.calibration_sum_sq;
                layernorm1_config.inverse_bound =
                    calibration.inverse_bound;
                layernorm1_config.inverse_iters =
                    calibration.inverse_iters;
                if (verbose) {
                    std::cerr << "[encoder24] layer " << layer
                              << " LayerNorm1 calibration sum_sq_min/avg/max="
                              << calibration.sum_sq_min << '/'
                              << calibration.sum_sq_avg << '/'
                              << calibration.sum_sq_max
                              << " calibration_sum_sq="
                              << calibration.calibration_sum_sq
                              << " effective_magnify="
                              << calibration.effective_variance_magnify
                              << " inverse_bound="
                              << calibration.inverse_bound
                              << " inverse_iters="
                              << calibration.inverse_iters
                              << " sqrt_domain=["
                              << calibration.sqrt_domain_min << ','
                              << calibration.sqrt_domain_max << ']'
                              << " sqrt_input=["
                              << calibration.sqrt_input_min << ','
                              << calibration.sqrt_input_max << ']'
                              << " inverse_product=["
                              << calibration.inverse_product_min << ','
                              << calibration.inverse_product_max << ']'
                              << " sqrt_preferred="
                              << (calibration.sqrt_domain_preferred
                                      ? "true"
                                      : "false")
                              << " approx_mse="
                              << calibration.approx_mse
                              << " approx_max_abs_error="
                              << calibration.approx_max_abs_error
                              << '\n';
                }
            } else {
                layernorm1_config.calibration_sum_sq =
                    layernorm_calibration_cap > 0.0
                        ? std::min(layernorm1_calibration.avg_sum_sq,
                                   layernorm_calibration_cap)
                        : layernorm1_calibration.avg_sum_sq;
            }
            layernorm1_config.collect_diagnostics =
                layernorm_diagnostics && verbose && !two_party;

            const HostMatrix layernorm1_exact_reference =
                nolinear::reference_euston_layernorm(
                    attn_residual_reference, layernorm1_config);
            const HostMatrix layernorm1_reference =
                nolinear::reference_euston_layernorm_approx(
                    attn_residual_reference, layernorm1_config);
            const ErrorStats layernorm1_plain_approx_error =
                compare_matrices(layernorm1_reference,
                                 layernorm1_exact_reference);
            if (verbose) {
                print_matrix_distribution(
                    "layer " + std::to_string(layer) +
                        " reference LayerNorm1 approx",
                    layernorm1_reference);
                std::cerr << "[encoder24] layer " << layer
                          << " LayerNorm1 plaintext_approx_vs_exact mse="
                          << layernorm1_plain_approx_error.mse
                          << " max_abs_error="
                          << layernorm1_plain_approx_error.max_abs_error
                          << '\n';
                print_layernorm_hotspot(
                    "layer " + std::to_string(layer) +
                        " reference LayerNorm1 approx",
                    attn_residual_reference, layernorm1_reference,
                    layernorm1_config);
            }
            HostMatrix fc1_reference =
                linear::reference_linear_fc1_from_transposed(
                    fc1_weight_transposed, layernorm1_reference, fc1_config);
            if (bert_layer) {
                fc1_reference =
                    add_public_bias_to_matrix(fc1_reference,
                                              bert_layer->intermediate_bias);
            }
            if (verbose) {
                print_matrix_distribution(
                    "layer " + std::to_string(layer) +
                        " reference FC1",
                    fc1_reference);
            }
            const MatrixDistributionStats fc1_stats =
                matrix_distribution_stats(fc1_reference);
            const HostMatrix gelu_reference =
                nolinear::reference_moai_gelu_polynomial(
                    fc1_reference, gelu_config);
            const HostMatrix gelu_exact_reference =
                nolinear::reference_exact_gelu(fc1_reference,
                                               gelu_config);
            const ErrorStats gelu_plain_approx_error =
                compare_matrices(gelu_reference, gelu_exact_reference);
            if (verbose) {
                print_matrix_distribution(
                    "layer " + std::to_string(layer) +
                        " reference GELU approx",
                    gelu_reference);
                std::cerr << "[encoder24] layer " << layer
                          << " GELU plaintext_approx_vs_exact mse="
                          << gelu_plain_approx_error.mse
                          << " max_abs_error="
                          << gelu_plain_approx_error.max_abs_error
                          << " fc1_input_range=["
                          << fc1_stats.min << ',' << fc1_stats.max
                          << "] fc1_max_abs=" << fc1_stats.max_abs
                          << " fc1_outside_moai_fit_range="
                          << (fc1_stats.max_abs > 8.0 ? "true" : "false")
                          << '\n';
            }
            HostMatrix fc2_reference =
                linear::reference_linear_fc2_from_transposed(
                    fc2_weight_transposed, gelu_reference, fc2_config);
            if (bert_layer) {
                fc2_reference =
                    add_public_bias_to_matrix(fc2_reference,
                                              bert_layer->output_bias);
            }
            if (verbose) {
                print_matrix_distribution(
                    "layer " + std::to_string(layer) +
                        " reference FC2",
                    fc2_reference);
            }
            const HostMatrix ffn_residual_reference =
                add_matrices(layernorm1_reference, fc2_reference);
            if (verbose) {
                print_matrix_distribution(
                    "layer " + std::to_string(layer) +
                        " reference FFN residual",
                    ffn_residual_reference);
            }
            const LayerNormCalibrationStats layernorm2_calibration =
                layernorm_sum_sq_stats(ffn_residual_reference, layernorm2_config);
            if (layernorm_auto_calibrate) {
                const nolinear::EustonLayerNormCalibration calibration =
                    nolinear::calibrate_euston_layernorm(
                        ffn_residual_reference, layernorm2_config,
                        layernorm_calibration_cap);
                layernorm2_config.calibration_sum_sq =
                    calibration.calibration_sum_sq;
                layernorm2_config.variance_magnify =
                    calibration.calibration_sum_sq;
                layernorm2_config.inverse_bound =
                    calibration.inverse_bound;
                layernorm2_config.inverse_iters =
                    calibration.inverse_iters;
                if (verbose) {
                    std::cerr << "[encoder24] layer " << layer
                              << " LayerNorm2 calibration sum_sq_min/avg/max="
                              << calibration.sum_sq_min << '/'
                              << calibration.sum_sq_avg << '/'
                              << calibration.sum_sq_max
                              << " calibration_sum_sq="
                              << calibration.calibration_sum_sq
                              << " effective_magnify="
                              << calibration.effective_variance_magnify
                              << " inverse_bound="
                              << calibration.inverse_bound
                              << " inverse_iters="
                              << calibration.inverse_iters
                              << " sqrt_domain=["
                              << calibration.sqrt_domain_min << ','
                              << calibration.sqrt_domain_max << ']'
                              << " sqrt_input=["
                              << calibration.sqrt_input_min << ','
                              << calibration.sqrt_input_max << ']'
                              << " inverse_product=["
                              << calibration.inverse_product_min << ','
                              << calibration.inverse_product_max << ']'
                              << " sqrt_preferred="
                              << (calibration.sqrt_domain_preferred
                                      ? "true"
                                      : "false")
                              << " approx_mse="
                              << calibration.approx_mse
                              << " approx_max_abs_error="
                              << calibration.approx_max_abs_error
                              << '\n';
                }
            } else {
                layernorm2_config.calibration_sum_sq =
                    layernorm_calibration_cap > 0.0
                        ? std::min(layernorm2_calibration.avg_sum_sq,
                                   layernorm_calibration_cap)
                        : layernorm2_calibration.avg_sum_sq;
            }
            layernorm2_config.collect_diagnostics =
                layernorm_diagnostics && verbose && !two_party;
            const HostMatrix layernorm2_exact_reference =
                nolinear::reference_euston_layernorm(
                    ffn_residual_reference, layernorm2_config);
            const HostMatrix layernorm2_reference =
                nolinear::reference_euston_layernorm_approx(
                    ffn_residual_reference, layernorm2_config);
            const ErrorStats layernorm2_plain_approx_error =
                compare_matrices(layernorm2_reference,
                                 layernorm2_exact_reference);
            if (verbose) {
                print_matrix_distribution(
                    "layer " + std::to_string(layer) +
                        " reference LayerNorm2 approx",
                    layernorm2_reference);
                std::cerr << "[encoder24] layer " << layer
                          << " LayerNorm2 plaintext_approx_vs_exact mse="
                          << layernorm2_plain_approx_error.mse
                          << " max_abs_error="
                          << layernorm2_plain_approx_error.max_abs_error
                          << '\n';
                print_layernorm_hotspot(
                    "layer " + std::to_string(layer) +
                        " reference LayerNorm2 approx",
                    ffn_residual_reference, layernorm2_reference,
                    layernorm2_config);
            }

            HostMatrix q_exact_reference =
                multiply_left_plain(qkv_weights.q_transposed,
                                    exact_reference_state);
            HostMatrix k_exact_reference =
                multiply_left_plain(qkv_weights.k_transposed,
                                    exact_reference_state);
            HostMatrix v_exact_reference =
                multiply_left_plain(qkv_weights.v_transposed,
                                    exact_reference_state);
            if (bert_layer) {
                q_exact_reference =
                    add_public_bias_to_matrix(q_exact_reference,
                                              bert_layer->query_bias);
                k_exact_reference =
                    add_public_bias_to_matrix(k_exact_reference,
                                              bert_layer->key_bias);
                v_exact_reference =
                    add_public_bias_to_matrix(v_exact_reference,
                                              bert_layer->value_bias);
            }
            const std::vector<HostMatrix> score_exact_reference =
                linear::reference_scores_from_transposed_qk(
                    q_exact_reference, k_exact_reference, score_config);
            const std::vector<HostMatrix> softmax_exact_path_reference =
                nolinear::reference_euston_softmax(
                    score_exact_reference, layer_softmax_config);
            const HostMatrix attention_exact_reference =
                linear::reference_attention_head_from_transposed_softmax_v(
                    softmax_exact_path_reference, v_exact_reference,
                    attention_config);
            HostMatrix mha_exact_reference =
                linear::reference_multi_head_attention_from_transposed(
                    mha_weight_transposed, attention_exact_reference,
                    mha_config);
            if (bert_layer) {
                mha_exact_reference =
                    add_public_bias_to_matrix(
                        mha_exact_reference,
                        bert_layer->attention_output_bias);
            }
            const HostMatrix attn_residual_exact_reference =
                add_matrices(exact_reference_state, mha_exact_reference);
            const HostMatrix layernorm1_exact_path_reference =
                nolinear::reference_euston_layernorm(
                    attn_residual_exact_reference, layernorm1_config);
            HostMatrix fc1_exact_reference =
                linear::reference_linear_fc1_from_transposed(
                    fc1_weight_transposed, layernorm1_exact_path_reference,
                    fc1_config);
            if (bert_layer) {
                fc1_exact_reference =
                    add_public_bias_to_matrix(fc1_exact_reference,
                                              bert_layer->intermediate_bias);
            }
            const HostMatrix gelu_exact_path_reference =
                nolinear::reference_exact_gelu(fc1_exact_reference,
                                               gelu_config);
            HostMatrix fc2_exact_reference =
                linear::reference_linear_fc2_from_transposed(
                    fc2_weight_transposed, gelu_exact_path_reference,
                    fc2_config);
            if (bert_layer) {
                fc2_exact_reference =
                    add_public_bias_to_matrix(fc2_exact_reference,
                                              bert_layer->output_bias);
            }
            const HostMatrix ffn_residual_exact_reference =
                add_matrices(layernorm1_exact_path_reference,
                             fc2_exact_reference);
            const HostMatrix layernorm2_exact_path_reference =
                nolinear::reference_euston_layernorm(
                    ffn_residual_exact_reference, layernorm2_config);
            const ErrorStats layer_plain_approx_vs_exact_error =
                compare_matrices(layernorm2_reference,
                                 layernorm2_exact_path_reference);
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " plaintext_approx_layer_output_vs_exact_path mse="
                          << layer_plain_approx_vs_exact_error.mse
                          << " max_abs_error="
                          << layer_plain_approx_vs_exact_error.max_abs_error
                          << '\n';
            }
            reference_total_ms += elapsed_ms(reference_start);

            std::vector<StageSummary> layer_stages;
            std::vector<ConversionSummary> layer_extra_conversions;
            const auto layer_start = Clock::now();
            runtime::ScopedNvtxRange layer_nvtx(
                runtime::nvtx_encoder_layer_name(layer));

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " input max_abs p0="
                          << max_abs_matrix(state_shares.p0)
                          << " p1=" << max_abs_matrix(state_shares.p1)
                          << '\n';
                std::cerr << "[encoder24] layer " << layer << " QKV\n";
            }
            const std::uint64_t qkv_socket_before =
                current_online_socket_comm_bytes(two_party.get());
            linear::LinearQkvResult qkv = [&] {
                runtime::ScopedNvtxRange nvtx(
                    runtime::nvtx_encoder_stage_name(layer, "QKV"));
                return linear::run_linear_qkv(
                    qkv_config, qkv_context, qkv_modpack_keys,
                    state_shares, qkv_weights);
            }();
            {
                const std::size_t rows_per_ct =
                    qkv_config.poly_modulus_degree /
                    qkv_config.sequence_length;
                const std::size_t input_cts =
                    ceil_div(qkv_config.hidden_size, rows_per_ct);
                const std::size_t data_towers =
                    first_data_level_towers(
                        qkv_config.coeff_modulus_bits, "QKV");
                if (qkv.stack_fused) {
                    require_linear_wire_parity(
                        layer, "QKV.MPC->coeff-RLWE",
                        "QKV.coeff-RLWE->MPC",
                        qkv_config.poly_modulus_degree, input_cts,
                        ceil_div(3 * qkv_config.hidden_size, rows_per_ct),
                        data_towers,
                        qkv.input_mpc_to_coeff_rlwe.online_comm_bytes,
                        qkv.stack_profile.output_rlwe_to_mpc.online_comm_bytes);
                } else {
                    require_rlwe_wire_parity(
                        layer, "QKV.MPC->coeff-RLWE",
                        qkv_config.poly_modulus_degree, input_cts, input_cts,
                        2, data_towers, RlweWireFraming::kIndividual, 1,
                        RlweWireSender::kAlice,
                        qkv.input_mpc_to_coeff_rlwe.online_comm_bytes);
                    const std::size_t projection_cts =
                        ceil_div(qkv_config.hidden_size, rows_per_ct);
                    require_rlwe_wire_parity(
                        layer, "Q.coeff-RLWE->MPC",
                        qkv_config.poly_modulus_degree, projection_cts,
                        projection_cts, 2, data_towers - 1,
                        RlweWireFraming::kIndividual, 1,
                        RlweWireSender::kBob,
                        qkv.q_profile.output_rlwe_to_mpc.online_comm_bytes);
                    require_rlwe_wire_parity(
                        layer, "K.coeff-RLWE->MPC",
                        qkv_config.poly_modulus_degree, projection_cts,
                        projection_cts, 2, data_towers - 1,
                        RlweWireFraming::kIndividual, 1,
                        RlweWireSender::kBob,
                        qkv.k_profile.output_rlwe_to_mpc.online_comm_bytes);
                    require_rlwe_wire_parity(
                        layer, "V.coeff-RLWE->MPC",
                        qkv_config.poly_modulus_degree, projection_cts,
                        projection_cts, 2, data_towers - 1,
                        RlweWireFraming::kIndividual, 1,
                        RlweWireSender::kBob,
                        qkv.v_profile.output_rlwe_to_mpc.online_comm_bytes);
                }
            }
            if (bert_layer) {
                add_public_bias_to_shares(qkv.q, bert_layer->query_bias,
                                          two_party.get());
                add_public_bias_to_shares(qkv.k, bert_layer->key_bias,
                                          two_party.get());
                add_public_bias_to_shares(qkv.v, bert_layer->value_bias,
                                          two_party.get());
            }
            layer_stages.push_back({
                "Attention layer", qkv.total_ms, qkv_comm(qkv),
                current_online_socket_comm_bytes(two_party.get()) -
                    qkv_socket_before});
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " Q max_abs p0=" << max_abs_matrix(qkv.q.p0)
                          << " p1=" << max_abs_matrix(qkv.q.p1)
                          << " K max_abs p0=" << max_abs_matrix(qkv.k.p0)
                          << " p1=" << max_abs_matrix(qkv.k.p1)
                          << " V max_abs p0=" << max_abs_matrix(qkv.v.p0)
                          << " p1=" << max_abs_matrix(qkv.v.p1)
                          << '\n';
                const HostMatrix q_open =
                    open_matrix_for_stage_parity(
                        qkv.q, two_party.get(), "encoder24 Q debug");
                const HostMatrix k_open =
                    open_matrix_for_stage_parity(
                        qkv.k, two_party.get(), "encoder24 K debug");
                const HostMatrix v_open =
                    open_matrix_for_stage_parity(
                        qkv.v, two_party.get(), "encoder24 V debug");
                const ErrorStats q_error =
                    compare_matrices(q_open, q_reference);
                const ErrorStats k_error =
                    compare_matrices(k_open, k_reference);
                const ErrorStats v_error =
                    compare_matrices(v_open, v_reference);
                std::cerr << "[encoder24] layer " << layer
                          << " Q/K/V mse_vs_reference="
                          << q_error.mse << '/'
                          << k_error.mse << '/'
                          << v_error.mse
                          << " max_abs_error="
                          << q_error.max_abs_error << '/'
                          << k_error.max_abs_error << '/'
                          << v_error.max_abs_error
                          << '\n';
                print_stage_qkv_parity(
                    layer, q_reference, k_reference, v_reference,
                    q_exact_reference, k_exact_reference, v_exact_reference,
                    q_open, k_open, v_open);
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " Attention score\n";
            }
            const std::uint64_t score_socket_before =
                current_online_socket_comm_bytes(two_party.get());
            linear::LinearScoreResult score = [&] {
                runtime::ScopedNvtxRange nvtx(
                    runtime::nvtx_encoder_stage_name(layer, "Attention score"));
                return linear::run_linear_score(
                    score_config, score_context, score_key_bundle, qkv.q,
                    qkv.k);
            }();
            require_sinc_wire_parity(
                layer, "AttentionScore.MPC->SinC",
                "AttentionScore.SinC->MPC",
                score_config.poly_modulus_degree, score_config.block_dim,
                score.chunks.size(),
                first_data_level_towers(
                    score_config.coeff_modulus_bits, "Attention score"),
                score.mpc_to_sinc.online_comm_bytes,
                score.sinc_to_mpc.online_comm_bytes);
            layer_stages.push_back({
                "Attention score", score.total_ms, linear_score_comm(score),
                current_online_socket_comm_bytes(two_party.get()) -
                    score_socket_before});
            if (verbose) {
                const auto score_open =
                    open_scores_for_stage_parity(
                        score.scores, two_party.get(),
                        "encoder24 score debug");
                const ErrorStats score_error =
                    compare_score_matrices(score_open, score_reference);
                std::cerr << "[encoder24] layer " << layer
                          << " score mse_vs_reference="
                          << score_error.mse
                          << " max_abs_error="
                          << score_error.max_abs_error
                          << '\n';
                print_stage_score_parity(
                    layer, "Attention_score", score_reference,
                    score_exact_reference, score_open);
                if (!two_party) {
                    print_score_distribution(
                        "layer " + std::to_string(layer) +
                            " open attention score",
                        score_open, layer_softmax_config);
                }
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " softmax_euston\n";
            }
            const std::uint64_t softmax_socket_before =
                current_online_socket_comm_bytes(two_party.get());
            nolinear::EustonSoftmaxResult softmax = [&] {
                runtime::ScopedNvtxRange nvtx(
                    runtime::nvtx_encoder_stage_name(layer, "softmax_euston"));
                return nolinear::run_euston_softmax_mpc(
                    layer_softmax_config, softmax_context, softmax_key_bundle,
                    score.scores);
            }();
            {
                const std::size_t input_towers =
                    first_data_level_towers(
                        layer_softmax_config.coeff_modulus_bits, "Softmax");
                const std::size_t consumed_towers =
                    static_cast<std::size_t>(
                        layer_softmax_config.inverse_iters +
                        layer_softmax_config.exp_range_reduction_power + 6);
                if (input_towers <= consumed_towers) {
                    throw std::runtime_error(
                        "Softmax first-data-level modulus chain is too short");
                }
                require_slot_wire_parity(
                    layer, "Softmax.MPC->slot-RLWE",
                    "Softmax.slot-RLWE->MPC",
                    layer_softmax_config.poly_modulus_degree,
                    softmax.slot_ciphertexts,
                    softmax.slot_transfer_ciphertexts, input_towers,
                    input_towers - consumed_towers,
                    softmax.mpc_to_slot_rlwe.online_comm_bytes,
                    softmax.slot_rlwe_to_mpc.online_comm_bytes);
            }
            layer_stages.push_back({
                "Softmax", softmax.total_ms, softmax_comm(softmax),
                current_online_socket_comm_bytes(two_party.get()) -
                    softmax_socket_before});
            if (verbose || softmax_evaluator_mae_gate) {
                const auto softmax_open =
                    open_scores_for_stage_parity(
                        softmax.probabilities_mpc, two_party.get(),
                        "encoder24 softmax debug");
                const ErrorStats softmax_error =
                    compare_score_matrices(softmax_open, softmax_reference);
                const ErrorStats softmax_approx_error =
                    compare_score_matrices(
                        softmax_open, softmax_approx_reference);
                double softmax_max_abs = 0.0;
                for (const auto& matrix : softmax_open) {
                    softmax_max_abs =
                        std::max(softmax_max_abs, max_abs_matrix(matrix));
                }
                if constexpr (kEmitPrecisionDiagnostics) {
                    std::cerr << "[encoder24] layer " << layer
                              << " softmax open max_abs="
                              << softmax_max_abs
                              << " mse_vs_exact_reference="
                              << softmax_error.mse
                              << " mae_vs_exact_reference="
                              << softmax_error.mean_abs_error
                              << " max_abs_error="
                              << softmax_error.max_abs_error
                              << " mse_vs_euston_approx="
                              << softmax_approx_error.mse
                              << " mae_vs_euston_approx="
                              << softmax_approx_error.mean_abs_error
                              << " approx_max_abs_error="
                              << softmax_approx_error.max_abs_error
                              << '\n';
                }
                if (softmax_evaluator_mae_gate &&
                    softmax_approx_error.mean_abs_error >
                        softmax_evaluator_mae_tolerance) {
                    throw std::runtime_error(
                        "softmax evaluator MAE gate failed: encrypted "
                        "softmax output diverges from the plaintext Euston "
                        "approximation");
                }
                print_stage_score_parity(
                    layer, "Softmax", softmax_approx_reference,
                    softmax_exact_path_reference, softmax_open);
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " Attention head\n";
            }
            const std::uint64_t attention_socket_before =
                current_online_socket_comm_bytes(two_party.get());
            linear::AttentionHeadResult attention = [&] {
                runtime::ScopedNvtxRange nvtx(
                    runtime::nvtx_encoder_stage_name(layer, "Attention head"));
                return linear::run_attention_head(
                    attention_config, attention_context, attention_key_bundle,
                    softmax.probabilities_mpc, qkv.v);
            }();
            require_sinc_wire_parity(
                layer, "AttentionHead.MPC->SinC",
                "AttentionHead.SinC->MPC",
                attention_config.poly_modulus_degree,
                attention_config.block_dim, attention.chunks.size(),
                first_data_level_towers(
                    attention_config.coeff_modulus_bits, "Attention head"),
                attention.mpc_to_sinc.online_comm_bytes,
                attention.sinc_to_mpc.online_comm_bytes);
            layer_stages.push_back({
                "Attention head", attention.total_ms,
                attention_head_comm(attention),
                current_online_socket_comm_bytes(two_party.get()) -
                    attention_socket_before});
            if (verbose) {
                const HostMatrix attention_open =
                    open_matrix_for_stage_parity(
                        attention.output_transposed, two_party.get(),
                        "encoder24 attention debug");
                const ErrorStats attention_error =
                    compare_matrices(attention_open, attention_reference);
                std::cerr << "[encoder24] layer " << layer
                          << " attention open max_abs="
                          << max_abs_matrix(attention_open)
                          << " mse_vs_reference="
                          << attention_error.mse
                          << " max_abs_error="
                          << attention_error.max_abs_error
                          << '\n';
                print_stage_matrix_parity(
                    layer, "Attention_head", attention_reference,
                    attention_exact_reference, attention_open);
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " Multi-head attention\n";
            }
            const std::uint64_t mha_socket_before =
                current_online_socket_comm_bytes(two_party.get());
            linear::MultiHeadAttentionResult mha = [&] {
                runtime::ScopedNvtxRange nvtx(
                    runtime::nvtx_encoder_stage_name(
                        layer, "Multi-head attention"));
                return linear::run_multi_head_attention(
                    mha_config, mha_context, mha_modpack_keys,
                    attention.output_transposed, mha_weight_transposed);
            }();
            {
                const std::size_t rows_per_ct =
                    mha_config.poly_modulus_degree /
                    mha_config.sequence_length;
                const std::size_t cts =
                    ceil_div(mha_config.hidden_size, rows_per_ct);
                require_linear_wire_parity(
                    layer, "MHA.MPC->coeff-RLWE",
                    "MHA.coeff-RLWE->MPC",
                    mha_config.poly_modulus_degree, cts, cts,
                    first_data_level_towers(
                        mha_config.coeff_modulus_bits, "MHA"),
                    mha.input_mpc_to_coeff_rlwe.online_comm_bytes,
                    mha.projection.output_rlwe_to_mpc.online_comm_bytes);
            }
            if (bert_layer) {
                add_public_bias_to_shares(
                    mha.output_transposed,
                    bert_layer->attention_output_bias,
                    two_party.get());
            }
            layer_stages.push_back({
                "Multi-head attention", mha.total_ms, multi_head_comm(mha),
                current_online_socket_comm_bytes(two_party.get()) -
                    mha_socket_before});
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " MHA output max_abs p0="
                          << max_abs_matrix(mha.output_transposed.p0)
                          << " p1="
                          << max_abs_matrix(mha.output_transposed.p1)
                          << '\n';
                const HostMatrix mha_open =
                    open_matrix_for_stage_parity(
                        mha.output_transposed, two_party.get(),
                        "encoder24 MHA debug");
                const ErrorStats mha_error =
                    compare_matrices(mha_open, mha_reference);
                std::cerr << "[encoder24] layer " << layer
                          << " MHA open max_abs="
                          << max_abs_matrix(mha_open)
                          << " mse_vs_reference="
                          << mha_error.mse
                          << " max_abs_error="
                          << mha_error.max_abs_error
                          << '\n';
                print_stage_matrix_parity(
                    layer, "Multi_head_attention", mha_reference,
                    mha_exact_reference, mha_open);
            }

            if (two_party) {
                double refresh_ms = 0.0;
                std::uint64_t refresh_comm = 0;
                mha.output_transposed = refresh_wrapped_matrix_two_party(
                    two_party.get(), mha.output_transposed,
                    0x4d48415245465200ULL + layer,
                    share_mask_amplitude, std::ldexp(1.0, 20), 1024.0,
                    refresh_ms, refresh_comm);
                layer_stages.back().ms += refresh_ms;
                layer_stages.back().comm_bytes += refresh_comm;
                layer_stages.back().socket_comm_bytes += refresh_comm;
                append_conversion(
                    layer_extra_conversions, "MHA MPC share refresh",
                    refresh_ms, refresh_comm);
                if (verbose) {
                    std::cerr << "[encoder24] layer " << layer
                              << " MHA share refresh ms=" << refresh_ms
                              << " comm_MB=" << bytes_to_mb(refresh_comm)
                              << '\n';
                }
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " Residual add after attention\n";
            }
            const auto attn_residual_start = Clock::now();
            linear::MpcMatrixShares attn_residual = [&] {
                runtime::ScopedNvtxRange nvtx(
                    runtime::nvtx_encoder_stage_name(
                        layer, "Residual add after attention"));
                return add_shares(state_shares, mha.output_transposed);
            }();
            layer_stages.back().ms += elapsed_ms(attn_residual_start);
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " attention residual max_abs p0="
                          << max_abs_matrix(attn_residual.p0)
                          << " p1=" << max_abs_matrix(attn_residual.p1)
                          << '\n';
                const HostMatrix residual_open =
                    open_matrix_for_stage_parity(
                        attn_residual, two_party.get(),
                        "encoder24 attention residual debug");
                const ErrorStats residual_error =
                    compare_matrices(residual_open,
                                     attn_residual_reference);
                std::cerr << "[encoder24] layer " << layer
                          << " attention residual open max_abs="
                          << max_abs_matrix(residual_open)
                          << " mse_vs_reference="
                          << residual_error.mse
                          << " max_abs_error="
                          << residual_error.max_abs_error
                          << '\n';
                print_stage_matrix_parity(
                    layer, "Attention_residual", attn_residual_reference,
                    attn_residual_exact_reference, residual_open);
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " LayerNorm 1\n";
            }
            const std::uint64_t layernorm1_socket_before =
                current_online_socket_comm_bytes(two_party.get());
            nolinear::EustonLayerNormResult layernorm1 = [&] {
                runtime::ScopedNvtxRange nvtx(
                    runtime::nvtx_encoder_stage_name(layer, "LayerNorm 1"));
                return nolinear::run_euston_layernorm(
                    layernorm1_config, layernorm_context,
                    layernorm_key_bundle, attn_residual);
            }();
            require_slot_wire_parity(
                layer, "LayerNorm1.MPC->slot-RLWE",
                "LayerNorm1.slot-RLWE->MPC",
                layernorm1_config.poly_modulus_degree,
                layernorm1.slot_ciphertexts,
                layernorm1.slot_transfer_ciphertexts,
                first_data_level_towers(
                    layernorm1_config.coeff_modulus_bits, "LayerNorm1"),
                1, layernorm1.mpc_to_slot_rlwe.online_comm_bytes,
                layernorm1.slot_rlwe_to_mpc.online_comm_bytes);
            layer_stages.push_back({
                "LayerNorm1", layernorm1.total_ms,
                layernorm_comm(layernorm1),
                current_online_socket_comm_bytes(two_party.get()) -
                    layernorm1_socket_before});
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " LayerNorm1 output max_abs p0="
                          << max_abs_matrix(layernorm1.normalized_mpc.p0)
                          << " p1="
                          << max_abs_matrix(layernorm1.normalized_mpc.p1)
                          << '\n';
                const HostMatrix layernorm1_open =
                    open_matrix_for_stage_parity(
                        layernorm1.normalized_mpc, two_party.get(),
                        "encoder24 LayerNorm1 debug");
                const ErrorStats layernorm1_error =
                    compare_matrices(layernorm1_open,
                                     layernorm1_reference);
                std::cerr << "[encoder24] layer " << layer
                          << " LayerNorm1 open max_abs="
                          << max_abs_matrix(layernorm1_open)
                          << " mse_vs_reference="
                          << layernorm1_error.mse
                          << " max_abs_error="
                          << layernorm1_error.max_abs_error
                          << '\n';
                print_stage_matrix_parity(
                    layer, "LayerNorm1", layernorm1_reference,
                    layernorm1_exact_path_reference, layernorm1_open);
                if (!two_party) {
                    print_matrix_distribution(
                        "layer " + std::to_string(layer) +
                            " open LayerNorm1",
                        layernorm1_open);
                    if (layernorm_diagnostics &&
                        layernorm1.diagnostics.available) {
                        const HostMatrix layernorm1_input_open =
                            open_shares(attn_residual);
                        const auto expected_diagnostics =
                            nolinear::reference_euston_layernorm_diagnostics(
                                layernorm1_input_open, layernorm1_config);
                        const HostMatrix exact_for_actual_input =
                            nolinear::reference_euston_layernorm(
                                layernorm1_input_open, layernorm1_config);
                        print_layernorm_diagnostic_errors(
                            "layer " + std::to_string(layer) +
                                " LayerNorm1",
                            layernorm1.diagnostics, expected_diagnostics,
                            exact_for_actual_input);
                    }
                }
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer << " FC1\n";
            }
            const std::uint64_t fc1_socket_before =
                current_online_socket_comm_bytes(two_party.get());
            linear::LinearFc1Result fc1 = [&] {
                runtime::ScopedNvtxRange nvtx(
                    runtime::nvtx_encoder_stage_name(layer, "FC1"));
                return linear::run_linear_fc1(
                    fc1_config, fc1_context, fc1_modpack_keys,
                    layernorm1.normalized_mpc, fc1_weight_transposed);
            }();
            {
                const std::size_t rows_per_ct =
                    fc1_config.poly_modulus_degree /
                    fc1_config.sequence_length;
                require_linear_wire_parity(
                    layer, "FC1.MPC->coeff-RLWE",
                    "FC1.coeff-RLWE->MPC",
                    fc1_config.poly_modulus_degree,
                    ceil_div(fc1_config.hidden_size, rows_per_ct),
                    ceil_div(fc1_config.intermediate_size, rows_per_ct),
                    first_data_level_towers(
                        fc1_config.coeff_modulus_bits, "FC1"),
                    fc1.input_mpc_to_coeff_rlwe.online_comm_bytes,
                    fc1.projection.output_rlwe_to_mpc.online_comm_bytes);
            }
            if (bert_layer) {
                add_public_bias_to_shares(
                    fc1.output_transposed, bert_layer->intermediate_bias,
                    two_party.get());
            }
            layer_stages.push_back({
                "FC1", fc1.total_ms, fc1_comm(fc1),
                current_online_socket_comm_bytes(two_party.get()) -
                    fc1_socket_before});
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " FC1 output max_abs p0="
                          << max_abs_matrix(fc1.output_transposed.p0)
                          << " p1="
                          << max_abs_matrix(fc1.output_transposed.p1)
                          << '\n';
                const HostMatrix fc1_open =
                    open_matrix_for_stage_parity(
                        fc1.output_transposed, two_party.get(),
                        "encoder24 FC1 debug");
                const ErrorStats fc1_error =
                    compare_matrices(fc1_open, fc1_reference);
                std::cerr << "[encoder24] layer " << layer
                          << " FC1 mse_vs_reference="
                          << fc1_error.mse
                          << " max_abs_error="
                          << fc1_error.max_abs_error
                          << '\n';
                print_stage_matrix_parity(
                    layer, "FC1", fc1_reference,
                    fc1_exact_reference, fc1_open);
                if (!two_party) {
                    print_matrix_distribution(
                        "layer " + std::to_string(layer) +
                            " open FC1",
                        fc1_open);
                }
            }

            if (two_party) {
                double refresh_ms = 0.0;
                std::uint64_t refresh_comm = 0;
                fc1.output_transposed = refresh_wrapped_matrix_two_party(
                    two_party.get(), fc1.output_transposed,
                    0x4643315245465200ULL + layer,
                    share_mask_amplitude, std::ldexp(1.0, 20), 10.0,
                    refresh_ms, refresh_comm);
                layer_stages.back().ms += refresh_ms;
                layer_stages.back().comm_bytes += refresh_comm;
                layer_stages.back().socket_comm_bytes += refresh_comm;
                append_conversion(
                    layer_extra_conversions, "FC1 MPC share refresh",
                    refresh_ms, refresh_comm);
                if (verbose) {
                    const HostMatrix fc1_refresh_open =
                        open_shares(fc1.output_transposed);
                    std::cerr << "[encoder24] layer " << layer
                              << " FC1 share refresh ms=" << refresh_ms
                              << " comm_MB=" << bytes_to_mb(refresh_comm)
                              << " p0="
                              << max_abs_matrix(fc1.output_transposed.p0)
                              << " p1="
                              << max_abs_matrix(fc1.output_transposed.p1)
                              << " open="
                              << max_abs_matrix(fc1_refresh_open)
                              << '\n';
                }
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer << " GELU\n";
            }
            const std::uint64_t gelu_socket_before =
                current_online_socket_comm_bytes(two_party.get());
            nolinear::MoaiGeluResult gelu = [&] {
                runtime::ScopedNvtxRange nvtx(
                    runtime::nvtx_encoder_stage_name(layer, "GELU"));
                return nolinear::run_moai_gelu(
                    gelu_config, gelu_context, gelu_key_bundle,
                    fc1.output_transposed);
            }();
            require_slot_wire_parity(
                layer, "GELU.MPC->slot-RLWE",
                "GELU.slot-RLWE->MPC",
                gelu_config.poly_modulus_degree, gelu.slot_ciphertexts,
                gelu.slot_transfer_ciphertexts,
                first_data_level_towers(
                    gelu_config.coeff_modulus_bits, "GELU"),
                1, gelu.mpc_to_slot_rlwe.online_comm_bytes,
                gelu.slot_rlwe_to_mpc.online_comm_bytes);
            layer_stages.push_back({
                "GELU", gelu.total_ms, gelu_comm(gelu),
                current_online_socket_comm_bytes(two_party.get()) -
                    gelu_socket_before});
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " GELU output max_abs p0="
                          << max_abs_matrix(gelu.gelu_mpc.p0)
                          << " p1=" << max_abs_matrix(gelu.gelu_mpc.p1)
                          << '\n';
                const HostMatrix gelu_open =
                    open_matrix_for_stage_parity(
                        gelu.gelu_mpc, two_party.get(),
                        "encoder24 GELU debug");
                const ErrorStats gelu_error =
                    compare_matrices(gelu_open, gelu_reference);
                std::cerr << "[encoder24] layer " << layer
                          << " GELU open max_abs="
                          << max_abs_matrix(gelu_open)
                          << " mse_vs_reference="
                          << gelu_error.mse
                          << " max_abs_error="
                          << gelu_error.max_abs_error
                          << '\n';
                print_stage_matrix_parity(
                    layer, "GELU", gelu_reference,
                    gelu_exact_path_reference, gelu_open);
                if (!two_party) {
                    print_matrix_distribution(
                        "layer " + std::to_string(layer) +
                            " open GELU",
                        gelu_open);
                }
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer << " FC2\n";
            }
            const std::uint64_t fc2_socket_before =
                current_online_socket_comm_bytes(two_party.get());
            linear::LinearFc2Result fc2 = [&] {
                runtime::ScopedNvtxRange nvtx(
                    runtime::nvtx_encoder_stage_name(layer, "FC2"));
                return linear::run_linear_fc2(
                    fc2_config, fc2_context, fc2_modpack_keys,
                    gelu.gelu_mpc, fc2_weight_transposed);
            }();
            {
                const std::size_t rows_per_ct =
                    fc2_config.poly_modulus_degree /
                    fc2_config.sequence_length;
                require_linear_wire_parity(
                    layer, "FC2.MPC->coeff-RLWE",
                    "FC2.coeff-RLWE->MPC",
                    fc2_config.poly_modulus_degree,
                    ceil_div(fc2_config.intermediate_size, rows_per_ct),
                    ceil_div(fc2_config.hidden_size, rows_per_ct),
                    first_data_level_towers(
                        fc2_config.coeff_modulus_bits, "FC2"),
                    fc2.input_mpc_to_coeff_rlwe.online_comm_bytes,
                    fc2.projection.output_rlwe_to_mpc.online_comm_bytes);
            }
            if (bert_layer) {
                add_public_bias_to_shares(
                    fc2.output_transposed, bert_layer->output_bias,
                    two_party.get());
            }
            layer_stages.push_back({
                "FC2", fc2.total_ms, fc2_comm(fc2),
                current_online_socket_comm_bytes(two_party.get()) -
                    fc2_socket_before});
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " FC2 output max_abs p0="
                          << max_abs_matrix(fc2.output_transposed.p0)
                          << " p1="
                          << max_abs_matrix(fc2.output_transposed.p1)
                          << '\n';
                const HostMatrix fc2_open =
                    open_matrix_for_stage_parity(
                        fc2.output_transposed, two_party.get(),
                        "encoder24 FC2 debug");
                const ErrorStats fc2_error =
                    compare_matrices(fc2_open, fc2_reference);
                std::cerr << "[encoder24] layer " << layer
                          << " FC2 open max_abs="
                          << max_abs_matrix(fc2_open)
                          << " mse_vs_reference="
                          << fc2_error.mse
                          << " max_abs_error="
                          << fc2_error.max_abs_error
                          << '\n';
                print_stage_matrix_parity(
                    layer, "FC2", fc2_reference,
                    fc2_exact_reference, fc2_open);
                if (!two_party) {
                    print_matrix_distribution(
                        "layer " + std::to_string(layer) +
                            " open FC2",
                        fc2_open);
                }
            }

            if (two_party) {
                double refresh_ms = 0.0;
                std::uint64_t refresh_comm = 0;
                fc2.output_transposed = refresh_wrapped_matrix_two_party(
                    two_party.get(), fc2.output_transposed,
                    0x4643325245465200ULL + layer,
                    share_mask_amplitude, std::ldexp(1.0, 20), 1024.0,
                    refresh_ms, refresh_comm);
                layer_stages.back().ms += refresh_ms;
                layer_stages.back().comm_bytes += refresh_comm;
                layer_stages.back().socket_comm_bytes += refresh_comm;
                append_conversion(
                    layer_extra_conversions, "FC2 MPC share refresh",
                    refresh_ms, refresh_comm);
                if (verbose) {
                    std::cerr << "[encoder24] layer " << layer
                              << " FC2 share refresh ms=" << refresh_ms
                              << " comm_MB=" << bytes_to_mb(refresh_comm)
                              << '\n';
                }
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " Residual add after FFN\n";
            }
            const auto ffn_residual_start = Clock::now();
            linear::MpcMatrixShares ffn_residual = [&] {
                runtime::ScopedNvtxRange nvtx(
                    runtime::nvtx_encoder_stage_name(
                        layer, "Residual add after FFN"));
                return add_shares(layernorm1.normalized_mpc,
                                  fc2.output_transposed);
            }();
            layer_stages.back().ms += elapsed_ms(ffn_residual_start);
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " FFN residual max_abs p0="
                          << max_abs_matrix(ffn_residual.p0)
                          << " p1=" << max_abs_matrix(ffn_residual.p1)
                          << '\n';
                const HostMatrix ffn_residual_open =
                    open_matrix_for_stage_parity(
                        ffn_residual, two_party.get(),
                        "encoder24 FFN residual debug");
                print_stage_matrix_parity(
                    layer, "FFN_residual", ffn_residual_reference,
                    ffn_residual_exact_reference, ffn_residual_open);
            }

            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " LayerNorm 2\n";
            }
            const std::uint64_t layernorm2_socket_before =
                current_online_socket_comm_bytes(two_party.get());
            nolinear::EustonLayerNormResult layernorm2 = [&] {
                runtime::ScopedNvtxRange nvtx(
                    runtime::nvtx_encoder_stage_name(layer, "LayerNorm 2"));
                return nolinear::run_euston_layernorm(
                    layernorm2_config, layernorm_context,
                    layernorm_key_bundle, ffn_residual);
            }();
            require_slot_wire_parity(
                layer, "LayerNorm2.MPC->slot-RLWE",
                "LayerNorm2.slot-RLWE->MPC",
                layernorm2_config.poly_modulus_degree,
                layernorm2.slot_ciphertexts,
                layernorm2.slot_transfer_ciphertexts,
                first_data_level_towers(
                    layernorm2_config.coeff_modulus_bits, "LayerNorm2"),
                1, layernorm2.mpc_to_slot_rlwe.online_comm_bytes,
                layernorm2.slot_rlwe_to_mpc.online_comm_bytes);
            layer_stages.push_back({
                "LayerNorm2", layernorm2.total_ms,
                layernorm_comm(layernorm2),
                current_online_socket_comm_bytes(two_party.get()) -
                    layernorm2_socket_before});
            if (verbose) {
                std::cerr << "[encoder24] layer " << layer
                          << " LayerNorm2 output max_abs p0="
                          << max_abs_matrix(layernorm2.normalized_mpc.p0)
                          << " p1="
                          << max_abs_matrix(layernorm2.normalized_mpc.p1)
                          << '\n';
                const HostMatrix layernorm2_open =
                    open_matrix_for_stage_parity(
                        layernorm2.normalized_mpc, two_party.get(),
                        "encoder24 LayerNorm2 debug");
                const ErrorStats layernorm2_error =
                    compare_matrices(layernorm2_open,
                                     layernorm2_reference);
                std::cerr << "[encoder24] layer " << layer
                          << " LayerNorm2 open max_abs="
                          << max_abs_matrix(layernorm2_open)
                          << " mse_vs_reference="
                          << layernorm2_error.mse
                          << " max_abs_error="
                          << layernorm2_error.max_abs_error
                          << '\n';
                print_stage_matrix_parity(
                    layer, "LayerNorm2", layernorm2_reference,
                    layernorm2_exact_path_reference, layernorm2_open);
                if (!two_party) {
                    print_matrix_distribution(
                        "layer " + std::to_string(layer) +
                            " open LayerNorm2",
                        layernorm2_open);
                    if (layernorm_diagnostics &&
                        layernorm2.diagnostics.available) {
                        const HostMatrix layernorm2_input_open =
                            open_shares(ffn_residual);
                        const auto expected_diagnostics =
                            nolinear::reference_euston_layernorm_diagnostics(
                                layernorm2_input_open, layernorm2_config);
                        const HostMatrix exact_for_actual_input =
                            nolinear::reference_euston_layernorm(
                                layernorm2_input_open, layernorm2_config);
                        print_layernorm_diagnostic_errors(
                            "layer " + std::to_string(layer) +
                                " LayerNorm2",
                            layernorm2.diagnostics, expected_diagnostics,
                            exact_for_actual_input);
                    }
                }
            }

            const double layer_ms = elapsed_ms(layer_start);
            std::vector<ConversionSummary> layer_conversions =
                collect_encoder_conversions(
                    qkv, score, softmax, attention, mha, layernorm1, fc1,
                    gelu, fc2, layernorm2);
            layer_conversions.insert(
                layer_conversions.end(), layer_extra_conversions.begin(),
                layer_extra_conversions.end());
            print_encoder_stage_breakdown(layer, layer_stages);
            const std::string layer_scope =
                "layer=" + std::to_string(layer);
            print_conversion_breakdown(layer_scope, layer_conversions);
            print_phase_breakdown(
                layer_scope,
                make_phase_summary(layer_stages, layer_conversions));

            for (const auto& stage : layer_stages) {
                add_aggregate_stage(aggregate_stages, stage.name,
                                    stage.ms, stage.comm_bytes,
                                    stage.socket_comm_bytes);
            }
            for (const auto& conversion : layer_conversions) {
                add_aggregate_conversion(
                    aggregate_conversions, conversion);
            }
            measured_total_ms += layer_ms;
            const std::uint64_t layer_comm = sum_stage_comm(layer_stages);
            std::cout << "encoder_layer[" << layer << "]"
                      << " measured_ms=" << std::fixed << std::setprecision(3)
                      << layer_ms
                      << " stage_sum_ms=" << sum_stage_ms(layer_stages)
                      << " comm_MB=" << bytes_to_mb(layer_comm)
                      << std::defaultfloat << '\n';
            if (profile_ops) {
                std::cout << "encoder_layer[" << layer << "] ";
                print_encoder_operator_profiles(
                    qkv, score, softmax, attention, mha, layernorm1, fc1,
                    gelu, fc2, layernorm2);
            }

            state_shares = std::move(layernorm2.normalized_mpc);
            reference_state = std::move(layernorm2_reference);
            exact_reference_state = std::move(layernorm2_exact_path_reference);
        }

        const double aggregate_stage_ms = sum_stage_ms(aggregate_stages);
        const std::uint64_t aggregate_comm = sum_stage_comm(aggregate_stages);
        std::uint64_t aggregate_socket_comm = 0;
        for (const auto& stage : aggregate_stages) {
            aggregate_socket_comm += stage.socket_comm_bytes;
        }

        const bool open_final_output = !two_party || two_party_validation;
        HostMatrix final_open;
        ErrorStats final_error;
        ErrorStats final_encrypted_vs_exact_error;
        ErrorStats final_plain_approx_vs_exact_error;
        long double checksum = 0.0L;
        if (open_final_output) {
            linear::MpcMatrixShares final_check = state_shares;
            if (two_party) {
                final_check =
                    two_party->reconstruct_matrix_shares_for_validation(
                        state_shares, "encoder 24-layer final validation");
            }
            final_open = open_shares(final_check);
            final_error = compare_matrices(final_open, reference_state);
            final_encrypted_vs_exact_error =
                compare_matrices(final_open, exact_reference_state);
            final_plain_approx_vs_exact_error =
                compare_matrices(reference_state, exact_reference_state);
            for (const auto& row : final_open) {
                for (double value : row) {
                    checksum += value;
                }
            }
        }

        if (open_final_output && bert_plaintext &&
            bert_plaintext->config.has_pooler) {
            const auto plaintext_post_start = Clock::now();
            const std::vector<double> pooled =
                plaintext::bert_pooler_output(*bert_plaintext, final_open);
            const double post_ms = elapsed_ms(plaintext_post_start);
            std::cout << std::fixed << std::setprecision(3)
                      << "bert_plaintext_pooler_ms=" << post_ms
                      << std::defaultfloat << '\n';
            if constexpr (kEmitPrecisionDiagnostics) {
                if (bert_plaintext->config.has_classifier) {
                const std::vector<double> logits =
                    plaintext::bert_classifier_logits(
                        *bert_plaintext, pooled);
                std::cout << std::scientific << std::setprecision(6)
                          << "bert_plaintext_classifier checksum="
                          << plaintext::vector_checksum(logits)
                          << " l2=" << plaintext::vector_l2_norm(logits)
                          << " max_abs=" << plaintext::vector_max_abs(logits)
                          << std::defaultfloat << '\n';
                }
            }
        }

        std::cout << "setup_ms=" << std::fixed << std::setprecision(3)
                  << setup_ms << '\n';
        std::cout << layers << "-layer aggregate stage breakdown:\n";
        for (const auto& stage : aggregate_stages) {
            print_stage(stage);
        }
        const std::string aggregate_scope =
            "aggregate_layers=" + std::to_string(layers);
        print_conversion_breakdown(
            aggregate_scope, aggregate_conversions);
        print_phase_breakdown(
            aggregate_scope,
            make_phase_summary(aggregate_stages, aggregate_conversions));
        std::cout << std::left << std::setw(34) << "total(stage sum)"
                  << " time_ms=" << std::right << std::setw(12)
                  << std::fixed << std::setprecision(3) << aggregate_stage_ms
                  << " comm_MB=" << std::setw(10)
                  << bytes_to_mb(aggregate_comm)
                  << " socket_comm_MB=" << std::setw(10)
                  << bytes_to_mb(aggregate_socket_comm) << '\n';
        std::cout << std::left << std::setw(34) << "total(measured)"
                  << " time_ms=" << std::right << std::setw(12)
                  << measured_total_ms
                  << " comm_MB=" << std::setw(10)
                  << bytes_to_mb(aggregate_comm)
                  << " socket_comm_MB=" << std::setw(10)
                  << bytes_to_mb(aggregate_socket_comm) << '\n';
        std::cout << "reference_plain_ms=" << std::fixed << std::setprecision(3)
                  << reference_total_ms << '\n';
        if constexpr (kEmitPrecisionDiagnostics) {
            if (open_final_output) {
            std::cout << std::scientific << std::setprecision(6)
                      << "final_open_checksum_for_demo="
                      << static_cast<double>(checksum) << '\n'
                      << "encoder_24layer_total_MSE_vs_plain_reference="
                      << final_error.mse
                      << " max_abs_error=" << final_error.max_abs_error
                      << " worst=(" << final_error.worst_row << ','
                      << final_error.worst_col << ")"
                      << " actual=" << final_error.worst_actual
                      << " expected=" << final_error.worst_expected << '\n'
                      << "encoder_24layer_total_MSE_encrypted_approx_vs_exact="
                      << final_encrypted_vs_exact_error.mse
                      << " max_abs_error="
                      << final_encrypted_vs_exact_error.max_abs_error
                      << " worst=("
                      << final_encrypted_vs_exact_error.worst_row << ','
                      << final_encrypted_vs_exact_error.worst_col << ")"
                      << " actual="
                      << final_encrypted_vs_exact_error.worst_actual
                      << " expected="
                      << final_encrypted_vs_exact_error.worst_expected << '\n'
                      << "encoder_24layer_total_MSE_plain_approx_vs_exact="
                      << final_plain_approx_vs_exact_error.mse
                      << " max_abs_error="
                      << final_plain_approx_vs_exact_error.max_abs_error
                      << " worst=("
                      << final_plain_approx_vs_exact_error.worst_row << ','
                      << final_plain_approx_vs_exact_error.worst_col << ")"
                      << " actual="
                      << final_plain_approx_vs_exact_error.worst_actual
                      << " expected="
                      << final_plain_approx_vs_exact_error.worst_expected
                          << '\n';
            }
        }
        if (two_party) {
            two_party->sync();
            const runtime::SciBridgeStats sci_stats =
                runtime::sci_bridge_stats();
            const std::uint64_t main_total_comm_bytes =
                two_party->comm_bytes();
            const std::uint64_t main_online_comm_bytes =
                main_total_comm_bytes - main_setup_comm_bytes;
            const std::uint64_t setup_socket_comm_bytes =
                main_setup_comm_bytes + sci_stats.setup_comm_bytes;
            const std::uint64_t online_socket_comm_bytes =
                main_online_comm_bytes + sci_stats.f2r_comm_bytes;
            const std::uint64_t main_runtime_rounds = two_party->rounds();
            std::cout << std::fixed << std::setprecision(3)
                      << "two_party_socket_comm_MB="
                      << bytes_to_mb(main_total_comm_bytes)
                      << " rounds=" << main_runtime_rounds
                      << " main_runtime_rounds=" << main_runtime_rounds
                      << " main_setup_rounds=" << main_setup_rounds
                      << " main_online_rounds="
                      << (main_runtime_rounds - main_setup_rounds)
                      << " main_setup_socket_comm_MB="
                      << bytes_to_mb(main_setup_comm_bytes)
                      << " main_online_socket_comm_MB="
                      << bytes_to_mb(main_online_comm_bytes)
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
                      << " two_party_setup_socket_comm_MB="
                      << bytes_to_mb(setup_socket_comm_bytes)
                      << " two_party_online_socket_comm_MB="
                      << bytes_to_mb(online_socket_comm_bytes)
                      << " two_party_total_socket_comm_MB="
                      << bytes_to_mb(
                             setup_socket_comm_bytes +
                             online_socket_comm_bytes)
                      << std::defaultfloat << '\n';
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "demo_encoder_24layer failed: " << ex.what() << '\n';
        return 1;
    }
}
