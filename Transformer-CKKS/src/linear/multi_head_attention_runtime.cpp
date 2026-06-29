#include "linear/multi_head_attention.hpp"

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
constexpr std::size_t kBertBaseHiddenSize = 768;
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

void validate_multi_head_attention_config(
    const MultiHeadAttentionConfig& config) {
    if (config.hidden_size != kBertLargeHiddenSize &&
        config.hidden_size != kBertBaseHiddenSize) {
        throw std::invalid_argument(
            "multi_head_attention supports hidden_size=1024 or 768");
    }
    if (config.poly_modulus_degree != kCoeffPolyModulusDegree ||
        config.scale_bits != kCoeffScaleBits ||
        config.coeff_modulus_bits != std::vector<int>({60, 40, 60})) {
        throw std::invalid_argument(
            "multi_head_attention requires CKKS N=8192, coeff_modulus={60,40,60}, scale=2^40");
    }
    if (config.sequence_length != 64 &&
        config.sequence_length != 128 &&
        config.sequence_length != 256) {
        throw std::invalid_argument(
            "multi_head_attention supports sequence length 64, 128, or 256");
    }
}

void validate_multi_head_attention_inputs(
    const MultiHeadAttentionConfig& config,
    const MpcMatrixShares& attention_head_transposed_shares,
    const HostMatrix& output_weight_transposed) {
    validate_multi_head_attention_config(config);
    (void)multi_head_attention_rows_per_ciphertext(config);
    validate_mpc_shares(attention_head_transposed_shares, config.hidden_size,
                        config.sequence_length,
                        "multi_head_attention O^T input");
    validate_matrix_shape(output_weight_transposed, config.hidden_size,
                          config.hidden_size, "multi_head_attention W_O^T");
}

}  // namespace

MultiHeadAttentionConfig bert_large_128_multi_head_attention_config() {
    MultiHeadAttentionConfig config;
    config.sequence_length = 128;
    return config;
}

MultiHeadAttentionConfig bert_large_256_multi_head_attention_config() {
    MultiHeadAttentionConfig config;
    config.sequence_length = 256;
    return config;
}

MultiHeadAttentionConfig bert_base_64_multi_head_attention_config() {
    MultiHeadAttentionConfig config;
    config.sequence_length = 64;
    config.hidden_size = kBertBaseHiddenSize;
    return config;
}

MultiHeadAttentionConfig bert_base_128_multi_head_attention_config() {
    MultiHeadAttentionConfig config;
    config.sequence_length = 128;
    config.hidden_size = kBertBaseHiddenSize;
    return config;
}

std::size_t multi_head_attention_rows_per_ciphertext(
    const MultiHeadAttentionConfig& config) {
    if (config.sequence_length == 0 ||
        config.poly_modulus_degree % config.sequence_length != 0) {
        throw std::invalid_argument(
            "multi_head_attention requires sequence_length to divide N");
    }
    const std::size_t rows =
        config.poly_modulus_degree / config.sequence_length;
    if (rows == 0 || rows * config.sequence_length > config.poly_modulus_degree) {
        throw std::invalid_argument(
            "invalid rows_per_ciphertext for multi_head_attention");
    }
    return rows;
}

MultiHeadAttentionResult run_multi_head_attention(
    const MultiHeadAttentionConfig& config,
    const MultiHeadAttentionRuntimeContext& runtime_context,
    const MultiHeadAttentionKeyBundle& key_bundle,
    const MpcMatrixShares& attention_head_transposed_shares,
    const HostMatrix& output_weight_transposed) {
    validate_multi_head_attention_inputs(
        config, attention_head_transposed_shares, output_weight_transposed);
    transformer_ckks::runtime::ScopedNvtxRange total_range(
        "Multi-head attention");
    const auto total_start = std::chrono::steady_clock::now();
    const std::size_t rows_per_ct =
        multi_head_attention_rows_per_ciphertext(config);
    const ckks_matrix::MatmulShape shape{
        config.hidden_size, config.hidden_size, config.sequence_length};
    ckks_matrix::validate_panel_matmul_shape(
        shape, config.poly_modulus_degree);

    GpuLinearInputState input = prepare_gpu_linear_input(
        runtime_context, attention_head_transposed_shares, shape,
        rows_per_ct, std::ldexp(1.0L, config.scale_bits));
    GpuLinearProjectionResult projection = [&] {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "Multi-head attention.projection");
        if (gpu_linear_current_party_is_alice()) {
            return receive_gpu_linear_projection_two_party(
                runtime_context, shape, rows_per_ct, config.mask_seed);
        }
        return run_gpu_linear_projection_from_mlwe(
            runtime_context, input.input_mlwe, output_weight_transposed,
            shape, rows_per_ct, key_bundle.modpack_switching_keys,
            config.branch_openmp, config.mask_seed, input.decomp,
            &key_bundle.weight_encoding_cache);
    }();

    MultiHeadAttentionResult result;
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

MultiHeadAttentionResult run_bert_large_128_multi_head_attention(
    const MultiHeadAttentionRuntimeContext& runtime_context,
    const MultiHeadAttentionKeyBundle& key_bundle,
    const MpcMatrixShares& attention_head_transposed_shares,
    const HostMatrix& output_weight_transposed) {
    return run_multi_head_attention(
        bert_large_128_multi_head_attention_config(), runtime_context,
        key_bundle, attention_head_transposed_shares,
        output_weight_transposed);
}

MultiHeadAttentionResult run_bert_large_256_multi_head_attention(
    const MultiHeadAttentionRuntimeContext& runtime_context,
    const MultiHeadAttentionKeyBundle& key_bundle,
    const MpcMatrixShares& attention_head_transposed_shares,
    const HostMatrix& output_weight_transposed) {
    return run_multi_head_attention(
        bert_large_256_multi_head_attention_config(), runtime_context,
        key_bundle, attention_head_transposed_shares,
        output_weight_transposed);
}

HostMatrix open_multi_head_attention_shares(const MpcMatrixShares& shares) {
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    validate_matrix_shape(shares.p1, rows, cols, "multi_head_attention p1");
    HostMatrix opened = shares.p0;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            opened[row][col] += shares.p1[row][col];
        }
    }
    return opened;
}

HostMatrix reference_multi_head_attention_from_transposed(
    const HostMatrix& output_weight_transposed,
    const HostMatrix& attention_head_transposed,
    const MultiHeadAttentionConfig& config) {
    validate_multi_head_attention_config(config);
    validate_matrix_shape(output_weight_transposed, config.hidden_size,
                          config.hidden_size, "reference W_O^T");
    validate_matrix_shape(attention_head_transposed, config.hidden_size,
                          config.sequence_length, "reference attention O^T");
    HostMatrix output(config.hidden_size,
                      std::vector<double>(config.sequence_length, 0.0));
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t row = 0;
         row < static_cast<std::ptrdiff_t>(config.hidden_size); ++row) {
        const std::size_t r = static_cast<std::size_t>(row);
        for (std::size_t k = 0; k < config.hidden_size; ++k) {
            const double lhs = output_weight_transposed[r][k];
            if (lhs == 0.0) {
                continue;
            }
            for (std::size_t col = 0; col < config.sequence_length; ++col) {
                output[r][col] += lhs * attention_head_transposed[k][col];
            }
        }
    }
    return output;
}

}  // namespace transformer_ckks::linear
