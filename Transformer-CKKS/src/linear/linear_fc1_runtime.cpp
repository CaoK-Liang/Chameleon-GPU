#include "linear/linear_fc1.hpp"

#include "linear/gpu_linear_runtime.hpp"
#include "matrix.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace transformer_ckks::linear {
namespace {

constexpr std::size_t kBertLargeHiddenSize = 1024;
constexpr std::size_t kBertLargeIntermediateSize = 4096;
constexpr std::size_t kBertBaseHiddenSize = 768;
constexpr std::size_t kBertBaseIntermediateSize = 3072;
constexpr std::size_t kCoeffPolyModulusDegree = 8192;
constexpr int kCoeffScaleBits = 40;

void validate_matrix_shape(const HostMatrix& matrix,
                           std::size_t rows,
                           std::size_t cols,
                           const char* label) {
    if (ckks_matrix::row_count(matrix) != rows ||
        ckks_matrix::col_count(matrix) != cols) {
        throw std::invalid_argument(std::string(label) + " shape mismatch");
    }
}

void validate_mpc_shares(const MpcMatrixShares& shares,
                         std::size_t rows,
                         std::size_t cols,
                         const char* label) {
    validate_matrix_shape(shares.p0, rows, cols,
                          (std::string(label) + ".p0").c_str());
    validate_matrix_shape(shares.p1, rows, cols,
                          (std::string(label) + ".p1").c_str());
}

void validate_linear_fc1_config(const LinearFc1Config& config) {
    const bool bert_large =
        config.hidden_size == kBertLargeHiddenSize &&
        config.intermediate_size == kBertLargeIntermediateSize;
    const bool bert_base =
        config.hidden_size == kBertBaseHiddenSize &&
        config.intermediate_size == kBertBaseIntermediateSize;
    if (!bert_large && !bert_base) {
        throw std::invalid_argument(
            "linear_fc1 supports BERT-large 1024/4096 or BERT-base 768/3072");
    }
    if (config.poly_modulus_degree != kCoeffPolyModulusDegree ||
        config.scale_bits != kCoeffScaleBits ||
        config.coeff_modulus_bits != std::vector<int>({60, 40, 60})) {
        throw std::invalid_argument(
            "linear_fc1 requires CKKS N=8192, coeff_modulus={60,40,60}, scale=2^40");
    }
    if (config.sequence_length != 64 &&
        config.sequence_length != 128 &&
        config.sequence_length != 256) {
        throw std::invalid_argument(
            "linear_fc1 supports sequence length 64, 128, or 256");
    }
}

void validate_linear_fc1_inputs(
    const LinearFc1Config& config,
    const MpcMatrixShares& layernorm_transposed_shares,
    const HostMatrix& fc1_weight_transposed) {
    validate_linear_fc1_config(config);
    (void)linear_fc1_rows_per_ciphertext(config);
    validate_mpc_shares(layernorm_transposed_shares, config.hidden_size,
                        config.sequence_length,
                        "linear_fc1 LayerNorm^T input");
    validate_matrix_shape(fc1_weight_transposed, config.intermediate_size,
                          config.hidden_size, "linear_fc1 W_fc1^T");
}

}  // namespace

LinearFc1Config bert_large_128_linear_fc1_config() {
    LinearFc1Config config;
    config.sequence_length = 128;
    return config;
}

LinearFc1Config bert_large_256_linear_fc1_config() {
    LinearFc1Config config;
    config.sequence_length = 256;
    return config;
}

LinearFc1Config bert_base_64_linear_fc1_config() {
    LinearFc1Config config;
    config.sequence_length = 64;
    config.hidden_size = kBertBaseHiddenSize;
    config.intermediate_size = kBertBaseIntermediateSize;
    return config;
}

LinearFc1Config bert_base_128_linear_fc1_config() {
    LinearFc1Config config;
    config.sequence_length = 128;
    config.hidden_size = kBertBaseHiddenSize;
    config.intermediate_size = kBertBaseIntermediateSize;
    return config;
}

std::size_t linear_fc1_rows_per_ciphertext(
    const LinearFc1Config& config) {
    if (config.sequence_length == 0 ||
        config.poly_modulus_degree % config.sequence_length != 0) {
        throw std::invalid_argument(
            "linear_fc1 requires sequence_length to divide N");
    }
    const std::size_t rows =
        config.poly_modulus_degree / config.sequence_length;
    if (rows == 0 || rows * config.sequence_length > config.poly_modulus_degree) {
        throw std::invalid_argument("invalid rows_per_ciphertext for linear_fc1");
    }
    return rows;
}

LinearFc1Result run_linear_fc1(
    const LinearFc1Config& config,
    const LinearFc1RuntimeContext& runtime_context,
    const LinearFc1KeyBundle& key_bundle,
    const MpcMatrixShares& layernorm_transposed_shares,
    const HostMatrix& fc1_weight_transposed) {
    validate_linear_fc1_inputs(
        config, layernorm_transposed_shares, fc1_weight_transposed);
    transformer_ckks::runtime::ScopedNvtxRange total_range("FC1");
    const auto total_start = std::chrono::steady_clock::now();
    const std::size_t rows_per_ct = linear_fc1_rows_per_ciphertext(config);
    const ckks_matrix::MatmulShape shape{
        config.intermediate_size, config.hidden_size, config.sequence_length};
    ckks_matrix::validate_panel_matmul_shape(
        shape, config.poly_modulus_degree);

    GpuLinearInputState input = prepare_gpu_linear_input(
        runtime_context, layernorm_transposed_shares, shape, rows_per_ct,
        std::ldexp(1.0L, config.scale_bits));
    GpuLinearProjectionResult projection = [&] {
        transformer_ckks::runtime::ScopedNvtxRange range("FC1.projection");
        if (gpu_linear_current_party_is_alice()) {
            return receive_gpu_linear_projection_two_party(
                runtime_context, shape, rows_per_ct, config.mask_seed);
        }
        return run_gpu_linear_projection_from_mlwe(
            runtime_context, input.input_mlwe, fc1_weight_transposed, shape,
            rows_per_ct, key_bundle.modpack_switching_keys,
            config.branch_openmp, config.mask_seed, input.decomp,
            &key_bundle.weight_encoding_cache);
    }();

    LinearFc1Result result;
    result.output_transposed = std::move(projection.output_shares);
    result.output_gpu_coeff_rlwe =
        std::move(projection.output_gpu_coeff_rlwe);
    result.input_mpc_to_coeff_rlwe = input.input_mpc_to_coeff_rlwe;
    result.input_decomp = input.decomp;
    result.projection.ptct = projection.ptct;
    result.projection.output_rlwe_to_mpc =
        projection.output_rlwe_to_mpc;
    result.projection.total_ms = projection.total_ms;
    result.projection.ok = true;
    result.total_ms = gpu_linear_elapsed_ms(total_start);
    return result;
}

LinearFc1Result run_bert_large_128_linear_fc1(
    const LinearFc1RuntimeContext& runtime_context,
    const LinearFc1KeyBundle& key_bundle,
    const MpcMatrixShares& layernorm_transposed_shares,
    const HostMatrix& fc1_weight_transposed) {
    return run_linear_fc1(
        bert_large_128_linear_fc1_config(), runtime_context, key_bundle,
        layernorm_transposed_shares, fc1_weight_transposed);
}

LinearFc1Result run_bert_large_256_linear_fc1(
    const LinearFc1RuntimeContext& runtime_context,
    const LinearFc1KeyBundle& key_bundle,
    const MpcMatrixShares& layernorm_transposed_shares,
    const HostMatrix& fc1_weight_transposed) {
    return run_linear_fc1(
        bert_large_256_linear_fc1_config(), runtime_context, key_bundle,
        layernorm_transposed_shares, fc1_weight_transposed);
}

HostMatrix open_linear_fc1_shares(const MpcMatrixShares& shares) {
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    validate_matrix_shape(shares.p1, rows, cols, "linear_fc1 p1");
    HostMatrix opened = shares.p0;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            opened[row][col] += shares.p1[row][col];
        }
    }
    return opened;
}

HostMatrix reference_linear_fc1_from_transposed(
    const HostMatrix& fc1_weight_transposed,
    const HostMatrix& layernorm_transposed,
    const LinearFc1Config& config) {
    validate_linear_fc1_config(config);
    validate_matrix_shape(fc1_weight_transposed, config.intermediate_size,
                          config.hidden_size, "reference W_fc1^T");
    validate_matrix_shape(layernorm_transposed, config.hidden_size,
                          config.sequence_length, "reference LayerNorm^T");
    HostMatrix output(config.intermediate_size,
                      std::vector<double>(config.sequence_length, 0.0));
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t row = 0;
         row < static_cast<std::ptrdiff_t>(config.intermediate_size); ++row) {
        const std::size_t r = static_cast<std::size_t>(row);
        for (std::size_t k = 0; k < config.hidden_size; ++k) {
            const double lhs = fc1_weight_transposed[r][k];
            if (lhs == 0.0) {
                continue;
            }
            for (std::size_t col = 0; col < config.sequence_length; ++col) {
                output[r][col] += lhs * layernorm_transposed[k][col];
            }
        }
    }
    return output;
}

}  // namespace transformer_ckks::linear
