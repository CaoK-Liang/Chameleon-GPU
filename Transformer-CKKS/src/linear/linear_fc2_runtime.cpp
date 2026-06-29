#include "linear/linear_fc2.hpp"

#include "linear/gpu_linear_runtime.hpp"
#include "matrix.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <chrono>
#include <cstddef>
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

void validate_linear_fc2_config(const LinearFc2Config& config) {
    const bool bert_large =
        config.hidden_size == kBertLargeHiddenSize &&
        config.intermediate_size == kBertLargeIntermediateSize;
    const bool bert_base =
        config.hidden_size == kBertBaseHiddenSize &&
        config.intermediate_size == kBertBaseIntermediateSize;
    if (!bert_large && !bert_base) {
        throw std::invalid_argument(
            "linear_fc2 supports BERT-large 1024/4096 or BERT-base 768/3072");
    }
    if (config.poly_modulus_degree != kCoeffPolyModulusDegree ||
        config.scale_bits != kCoeffScaleBits ||
        config.coeff_modulus_bits != std::vector<int>({60, 40, 60})) {
        throw std::invalid_argument(
            "linear_fc2 requires CKKS N=8192, coeff_modulus={60,40,60}, scale=2^40");
    }
    if (config.sequence_length != 64 &&
        config.sequence_length != 128 &&
        config.sequence_length != 256) {
        throw std::invalid_argument(
            "linear_fc2 supports sequence length 64, 128, or 256");
    }
}

void validate_linear_fc2_inputs(
    const LinearFc2Config& config,
    const MpcMatrixShares& gelu_transposed_shares,
    const HostMatrix& fc2_weight_transposed) {
    validate_linear_fc2_config(config);
    (void)linear_fc2_rows_per_ciphertext(config);
    validate_mpc_shares(gelu_transposed_shares, config.intermediate_size,
                        config.sequence_length,
                        "linear_fc2 GELU^T input");
    validate_matrix_shape(fc2_weight_transposed, config.hidden_size,
                          config.intermediate_size, "linear_fc2 W_fc2^T");
}

}  // namespace

LinearFc2Config bert_large_128_linear_fc2_config() {
    LinearFc2Config config;
    config.sequence_length = 128;
    return config;
}

LinearFc2Config bert_large_256_linear_fc2_config() {
    LinearFc2Config config;
    config.sequence_length = 256;
    return config;
}

LinearFc2Config bert_base_64_linear_fc2_config() {
    LinearFc2Config config;
    config.sequence_length = 64;
    config.hidden_size = kBertBaseHiddenSize;
    config.intermediate_size = kBertBaseIntermediateSize;
    return config;
}

LinearFc2Config bert_base_128_linear_fc2_config() {
    LinearFc2Config config;
    config.sequence_length = 128;
    config.hidden_size = kBertBaseHiddenSize;
    config.intermediate_size = kBertBaseIntermediateSize;
    return config;
}

std::size_t linear_fc2_rows_per_ciphertext(
    const LinearFc2Config& config) {
    if (config.sequence_length == 0 ||
        config.poly_modulus_degree % config.sequence_length != 0) {
        throw std::invalid_argument(
            "linear_fc2 requires sequence_length to divide N");
    }
    const std::size_t rows =
        config.poly_modulus_degree / config.sequence_length;
    if (rows == 0 || rows * config.sequence_length > config.poly_modulus_degree) {
        throw std::invalid_argument("invalid rows_per_ciphertext for linear_fc2");
    }
    return rows;
}

LinearFc2Result run_linear_fc2(
    const LinearFc2Config& config,
    const LinearFc2RuntimeContext& runtime_context,
    const LinearFc2KeyBundle& key_bundle,
    const MpcMatrixShares& gelu_transposed_shares,
    const HostMatrix& fc2_weight_transposed) {
    validate_linear_fc2_inputs(
        config, gelu_transposed_shares, fc2_weight_transposed);
    transformer_ckks::runtime::ScopedNvtxRange total_range("FC2");
    const auto total_start = std::chrono::steady_clock::now();
    const std::size_t rows_per_ct = linear_fc2_rows_per_ciphertext(config);
    const ckks_matrix::MatmulShape shape{
        config.hidden_size, config.intermediate_size, config.sequence_length};
    ckks_matrix::validate_panel_matmul_shape(
        shape, config.poly_modulus_degree);

    GpuLinearInputState input = prepare_gpu_linear_input(
        runtime_context, gelu_transposed_shares, shape, rows_per_ct,
        std::ldexp(1.0L, config.scale_bits));
    GpuLinearProjectionResult projection = [&] {
        transformer_ckks::runtime::ScopedNvtxRange range("FC2.projection");
        if (gpu_linear_current_party_is_alice()) {
            return receive_gpu_linear_projection_two_party(
                runtime_context, shape, rows_per_ct, config.mask_seed);
        }
        return run_gpu_linear_projection_from_mlwe(
            runtime_context, input.input_mlwe, fc2_weight_transposed, shape,
            rows_per_ct, key_bundle.modpack_switching_keys,
            config.branch_openmp, config.mask_seed, input.decomp,
            &key_bundle.weight_encoding_cache);
    }();

    LinearFc2Result result;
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

LinearFc2Result run_bert_large_128_linear_fc2(
    const LinearFc2RuntimeContext& runtime_context,
    const LinearFc2KeyBundle& key_bundle,
    const MpcMatrixShares& gelu_transposed_shares,
    const HostMatrix& fc2_weight_transposed) {
    return run_linear_fc2(
        bert_large_128_linear_fc2_config(), runtime_context, key_bundle,
        gelu_transposed_shares, fc2_weight_transposed);
}

LinearFc2Result run_bert_large_256_linear_fc2(
    const LinearFc2RuntimeContext& runtime_context,
    const LinearFc2KeyBundle& key_bundle,
    const MpcMatrixShares& gelu_transposed_shares,
    const HostMatrix& fc2_weight_transposed) {
    return run_linear_fc2(
        bert_large_256_linear_fc2_config(), runtime_context, key_bundle,
        gelu_transposed_shares, fc2_weight_transposed);
}

HostMatrix open_linear_fc2_shares(const MpcMatrixShares& shares) {
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    validate_matrix_shape(shares.p1, rows, cols, "linear_fc2 p1");
    HostMatrix opened = shares.p0;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            opened[row][col] += shares.p1[row][col];
        }
    }
    return opened;
}

HostMatrix reference_linear_fc2_from_transposed(
    const HostMatrix& fc2_weight_transposed,
    const HostMatrix& gelu_transposed,
    const LinearFc2Config& config) {
    validate_linear_fc2_config(config);
    validate_matrix_shape(fc2_weight_transposed, config.hidden_size,
                          config.intermediate_size, "reference W_fc2^T");
    validate_matrix_shape(gelu_transposed, config.intermediate_size,
                          config.sequence_length, "reference GELU^T");
    HostMatrix output(config.hidden_size,
                      std::vector<double>(config.sequence_length, 0.0));
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t row = 0;
         row < static_cast<std::ptrdiff_t>(config.hidden_size); ++row) {
        const std::size_t r = static_cast<std::size_t>(row);
        for (std::size_t k = 0; k < config.intermediate_size; ++k) {
            const double lhs = fc2_weight_transposed[r][k];
            if (lhs == 0.0) {
                continue;
            }
            for (std::size_t col = 0; col < config.sequence_length; ++col) {
                output[r][col] += lhs * gelu_transposed[k][col];
            }
        }
    }
    return output;
}

}  // namespace transformer_ckks::linear
