#include "linear/attention_head.hpp"

#include "linear/no_seal_sinc_runtime.hpp"
#include "matrix.hpp"
#include "runtime/nvtx_range.hpp"
#include "runtime/two_party_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace transformer_ckks::linear {
namespace {

using Clock = std::chrono::steady_clock;
using ComplexMatrix = NoSealComplexMatrix;
namespace two_party = transformer_ckks::runtime;

constexpr std::size_t kBertLargeHiddenSize = 1024;
constexpr std::size_t kBertLargeHeads = 16;
constexpr std::size_t kBertLargeHeadDim = 64;
constexpr std::size_t kBertBaseHiddenSize = 768;
constexpr std::size_t kBertBaseHeads = 12;
constexpr std::size_t kBertBaseHeadDim = 64;
constexpr std::size_t kSincBlockDim = 64;

double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(
               Clock::now() - start)
        .count();
}

long double ckks_scale(const AttentionHeadConfig& config) {
    return std::ldexp(1.0L, config.scale_bits);
}

void add_profile(ConversionProfile& dst, const ConversionProfile& src) {
    dst.online_comm_bytes += src.online_comm_bytes;
    dst.offline_comm_bytes += src.offline_comm_bytes;
    dst.total_comm_bytes += src.total_comm_bytes;
    dst.online_ms += src.online_ms;
    dst.offline_ms += src.offline_ms;
    dst.total_ms += src.total_ms;
}

void finish_profile(ConversionProfile& profile) {
    profile.total_comm_bytes =
        profile.online_comm_bytes + profile.offline_comm_bytes;
    profile.total_ms = profile.online_ms + profile.offline_ms;
}

int modulus_bit_length(std::uint64_t modulus) {
    int bits = 0;
    while (modulus != 0) {
        ++bits;
        modulus >>= 1U;
    }
    return bits;
}

bool is_supported_sinc_ckks_params(const AttentionHeadConfig& config) {
    return (config.poly_modulus_degree == 8192 &&
            config.coeff_modulus_bits == std::vector<int>{60, 40, 60} &&
            config.scale_bits == 40) ||
           (config.poly_modulus_degree == 4096 &&
            config.coeff_modulus_bits == std::vector<int>{39, 30, 39} &&
            config.scale_bits == 30) ||
           (config.poly_modulus_degree == 4096 &&
            config.coeff_modulus_bits == std::vector<int>{38, 32, 38} &&
            config.scale_bits == 32);
}

std::size_t token_block_count(const AttentionHeadConfig& config) {
    if (config.sequence_length == 0 ||
        config.sequence_length % config.block_dim != 0) {
        throw std::invalid_argument(
            "attention_head requires sequence_length divisible by block_dim");
    }
    return config.sequence_length / config.block_dim;
}

std::size_t query_pair_count(const AttentionHeadConfig& config) {
    const std::size_t token_blocks = token_block_count(config);
    return (token_blocks + 1) / 2;
}

std::size_t complex_block_count(const AttentionHeadConfig& config) {
    return config.num_heads * token_block_count(config) *
           query_pair_count(config);
}

void validate_attention_head_config(const AttentionHeadConfig& config) {
    const bool bert_large =
        config.hidden_size == kBertLargeHiddenSize &&
        config.num_heads == kBertLargeHeads &&
        config.head_dim == kBertLargeHeadDim;
    const bool bert_base =
        config.hidden_size == kBertBaseHiddenSize &&
        config.num_heads == kBertBaseHeads &&
        config.head_dim == kBertBaseHeadDim;
    if ((!bert_large && !bert_base) || config.block_dim != kSincBlockDim) {
        throw std::invalid_argument(
            "attention_head supports BERT-large 16x64 or BERT-base 12x64 heads");
    }
    if (!is_supported_sinc_ckks_params(config)) {
        throw std::invalid_argument(
            "attention_head requires one of CKKS {N=8192,{60,40,60},scale=2^40}, "
            "{N=4096,{39,30,39},scale=2^30}, or {N=4096,{38,32,38},scale=2^32}");
    }
    if (config.sequence_length != 64 &&
        config.sequence_length != 128 &&
        config.sequence_length != 256) {
        throw std::invalid_argument(
            "attention_head supports sequence length 64, 128, or 256");
    }
    if (config.num_heads * config.head_dim != config.hidden_size) {
        throw std::invalid_argument(
            "attention_head head layout does not match hidden size");
    }
    (void)complex_block_count(config);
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

void validate_mpc_shares(const MpcMatrixShares& shares,
                         std::size_t rows,
                         std::size_t cols,
                         const char* label) {
    validate_matrix_shape(shares.p0, rows, cols, label);
    validate_matrix_shape(shares.p1, rows, cols, label);
}

void validate_score_shares(const MpcScoreShares& shares,
                           const AttentionHeadConfig& config,
                           const char* label) {
    if (shares.p0.size() != config.num_heads ||
        shares.p1.size() != config.num_heads) {
        throw std::invalid_argument(std::string(label) + " head count mismatch");
    }
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        validate_matrix_shape(shares.p0[head], config.sequence_length,
                              config.sequence_length, label);
        validate_matrix_shape(shares.p1[head], config.sequence_length,
                              config.sequence_length, label);
    }
}

void validate_runtime_context_matches_config(
    const AttentionHeadConfig& config,
    const ckks_matrix::GpuCkksBackend& runtime_context) {
    const ckks_matrix::GpuBackendParmsId parms_id =
        runtime_context.first_parms_id();
    const ckks_matrix::GpuCkksLevelInfo level =
        runtime_context.level_info(parms_id);
    if (level.poly_modulus_degree != config.poly_modulus_degree) {
        throw std::invalid_argument(
            "attention_head GPU runtime poly_modulus_degree mismatch");
    }
    if (config.coeff_modulus_bits.size() < 2 ||
        level.coeff_moduli.size() + 1 != config.coeff_modulus_bits.size()) {
        throw std::invalid_argument(
            "attention_head GPU runtime modulus count mismatch");
    }
    for (std::size_t i = 0; i < level.coeff_moduli.size(); ++i) {
        if (modulus_bit_length(level.coeff_moduli[i]) !=
            config.coeff_modulus_bits[i]) {
            throw std::invalid_argument(
                "attention_head GPU runtime coeff_modulus_bits mismatch");
        }
    }
    if (!runtime_context.has_secret_key()) {
        throw std::invalid_argument(
            "attention_head no-SEAL runtime needs a Chameleon-owned secret key");
    }
}

std::size_t complex_row_count(const ComplexMatrix& matrix) {
    return matrix.size();
}

std::size_t complex_col_count(const ComplexMatrix& matrix) {
    return matrix.empty() ? 0 : matrix.front().size();
}

void validate_complex_matrix_shape(const ComplexMatrix& matrix,
                                   std::size_t rows,
                                   std::size_t cols,
                                   const char* label) {
    if (complex_row_count(matrix) != rows) {
        throw std::invalid_argument(std::string(label) + " row mismatch");
    }
    for (const auto& row : matrix) {
        if (row.size() != cols) {
            throw std::invalid_argument(std::string(label) + " column mismatch");
        }
    }
}

void validate_score_matrices(const std::vector<HostMatrix>& scores,
                             const AttentionHeadConfig& config,
                             const char* label) {
    if (scores.size() != config.num_heads) {
        throw std::invalid_argument(std::string(label) + " head count mismatch");
    }
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        validate_matrix_shape(scores[head], config.sequence_length,
                              config.sequence_length, label);
    }
}

ComplexMatrix combine_real_imag_blocks(const HostMatrix& real_block,
                                       const HostMatrix& imag_block,
                                       std::size_t matrix_dim) {
    validate_matrix_shape(real_block, matrix_dim, matrix_dim,
                          "complex real block");
    validate_matrix_shape(imag_block, matrix_dim, matrix_dim,
                          "complex imag block");
    ComplexMatrix result(
        matrix_dim,
        std::vector<std::complex<double>>(matrix_dim, {0.0, 0.0}));
    for (std::size_t row = 0; row < matrix_dim; ++row) {
        for (std::size_t col = 0; col < matrix_dim; ++col) {
            result[row][col] = {real_block[row][col], imag_block[row][col]};
        }
    }
    return result;
}

ComplexMatrix real_block_to_complex(const HostMatrix& real_block,
                                    std::size_t matrix_dim) {
    validate_matrix_shape(real_block, matrix_dim, matrix_dim,
                          "complex source block");
    ComplexMatrix result(
        matrix_dim,
        std::vector<std::complex<double>>(matrix_dim, {0.0, 0.0}));
    for (std::size_t row = 0; row < matrix_dim; ++row) {
        for (std::size_t col = 0; col < matrix_dim; ++col) {
            result[row][col] = {real_block[row][col], 0.0};
        }
    }
    return result;
}

ComplexMatrix transpose_complex_matrix(const ComplexMatrix& matrix) {
    const std::size_t rows = complex_row_count(matrix);
    const std::size_t cols = complex_col_count(matrix);
    ComplexMatrix result(
        cols, std::vector<std::complex<double>>(rows, {0.0, 0.0}));
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            result[col][row] = matrix[row][col];
        }
    }
    return result;
}

std::vector<ComplexMatrix> transpose_complex_block_batch(
    const std::vector<ComplexMatrix>& blocks) {
    std::vector<ComplexMatrix> result;
    result.reserve(blocks.size());
    for (const ComplexMatrix& block : blocks) {
        result.push_back(transpose_complex_matrix(block));
    }
    return result;
}

void make_attention_head_complex_block_batches(
    const HostMatrix& v_transposed,
    const std::vector<HostMatrix>& softmax_transposed,
    const AttentionHeadConfig& config,
    std::vector<ComplexMatrix>& left_complex,
    std::vector<ComplexMatrix>& right_complex) {
    validate_matrix_shape(v_transposed, config.hidden_size,
                          config.sequence_length, "attention_head V^T");
    validate_score_matrices(softmax_transposed, config,
                            "attention_head softmax^T");
    const std::size_t token_blocks = token_block_count(config);
    const std::size_t query_pairs = query_pair_count(config);
    left_complex.clear();
    right_complex.clear();
    left_complex.reserve(complex_block_count(config));
    right_complex.reserve(complex_block_count(config));
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        const std::size_t head_base = head * config.head_dim;
        for (std::size_t key_block = 0; key_block < token_blocks;
             ++key_block) {
            HostMatrix v_block(
                config.block_dim,
                std::vector<double>(config.block_dim, 0.0));
            for (std::size_t feature = 0; feature < config.block_dim;
                 ++feature) {
                for (std::size_t key = 0; key < config.block_dim; ++key) {
                    const std::size_t global_key =
                        key_block * config.block_dim + key;
                    v_block[feature][key] =
                        v_transposed[head_base + feature][global_key];
                }
            }
            for (std::size_t query_pair = 0; query_pair < query_pairs;
                 ++query_pair) {
                const std::size_t query_even_block = 2 * query_pair;
                const std::size_t query_odd_block = query_even_block + 1;
                HostMatrix softmax_even(
                    config.block_dim,
                    std::vector<double>(config.block_dim, 0.0));
                HostMatrix softmax_odd(
                    config.block_dim,
                    std::vector<double>(config.block_dim, 0.0));
                for (std::size_t key = 0; key < config.block_dim; ++key) {
                    const std::size_t global_key =
                        key_block * config.block_dim + key;
                    for (std::size_t query = 0; query < config.block_dim;
                         ++query) {
                        softmax_even[key][query] =
                            softmax_transposed[head][global_key]
                                               [query_even_block *
                                                    config.block_dim +
                                                query];
                        if (query_odd_block < token_blocks) {
                            softmax_odd[key][query] =
                                softmax_transposed[head][global_key]
                                                   [query_odd_block *
                                                        config.block_dim +
                                                    query];
                        }
                    }
                }
                left_complex.push_back(
                    real_block_to_complex(v_block, config.block_dim));
                right_complex.push_back(
                    combine_real_imag_blocks(
                        softmax_even, softmax_odd, config.block_dim));
            }
        }
    }
}

HostMatrix reassemble_attention_head_from_complex_products(
    const std::vector<ComplexMatrix>& complex_blocks,
    const AttentionHeadConfig& config) {
    if (complex_blocks.size() != complex_block_count(config)) {
        throw std::invalid_argument(
            "attention_head complex product count mismatch");
    }
    const std::size_t token_blocks = token_block_count(config);
    const std::size_t query_pairs = query_pair_count(config);
    HostMatrix output(
        config.hidden_size,
        std::vector<double>(config.sequence_length, 0.0));
    std::size_t complex_index = 0;
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        const std::size_t head_base = head * config.head_dim;
        for (std::size_t key_block = 0; key_block < token_blocks;
             ++key_block) {
            (void)key_block;
            for (std::size_t query_pair = 0; query_pair < query_pairs;
                 ++query_pair) {
                const ComplexMatrix& block = complex_blocks[complex_index++];
                validate_complex_matrix_shape(
                    block, config.block_dim, config.block_dim,
                    "attention_head complex product block");
                for (std::size_t feature = 0; feature < config.block_dim;
                     ++feature) {
                    for (std::size_t query = 0; query < config.block_dim;
                         ++query) {
                        output[head_base + feature]
                              [(2 * query_pair) * config.block_dim + query] +=
                            block[feature][query].real();
                        if (2 * query_pair + 1 < token_blocks) {
                            output[head_base + feature]
                                  [(2 * query_pair + 1) *
                                       config.block_dim +
                                   query] += block[feature][query].imag();
                        }
                    }
                }
            }
        }
    }
    return output;
}

std::vector<ComplexMatrix> slice_complex_blocks(
    const std::vector<ComplexMatrix>& blocks,
    std::size_t offset,
    std::size_t count) {
    if (offset + count > blocks.size()) {
        throw std::invalid_argument("complex block slice out of range");
    }
    return std::vector<ComplexMatrix>(
        blocks.begin() + static_cast<std::ptrdiff_t>(offset),
        blocks.begin() + static_cast<std::ptrdiff_t>(offset + count));
}

}  // namespace

AttentionHeadResult run_attention_head(
    const AttentionHeadConfig& config,
    const AttentionHeadRuntimeContext& runtime_context,
    const AttentionHeadKeyBundle& key_bundle,
    const MpcScoreShares& softmax_transposed_shares,
    const MpcMatrixShares& v_transposed_shares) {
    validate_attention_head_config(config);
    validate_score_shares(softmax_transposed_shares, config,
                          "attention_head softmax^T");
    validate_mpc_shares(v_transposed_shares, config.hidden_size,
                        config.sequence_length, "attention_head V^T");
    validate_runtime_context_matches_config(config, runtime_context);
    if (!config.pretranspose_right_mpc) {
        throw std::logic_error(
            "attention_head no-SEAL encrypted batch CCMM currently requires "
            "pretranspose_right_mpc=true");
    }
    transformer_ckks::runtime::ScopedNvtxRange total_range("Attention head");

    const ckks_matrix::GpuBackendParmsId parms_id =
        runtime_context.first_parms_id();
    if (key_bundle.evaluation_keys.relin_keys.find(parms_id) ==
        key_bundle.evaluation_keys.relin_keys.end()) {
        throw std::invalid_argument(
            "attention_head missing Chameleon-owned relin key");
    }
    for (const std::uint32_t galois_elt :
         attention_head_galois_elts(config)) {
        if (key_bundle.evaluation_keys.galois_keys.find(
                std::make_pair(parms_id, galois_elt)) ==
            key_bundle.evaluation_keys.galois_keys.end()) {
            throw std::invalid_argument(
                "attention_head missing Chameleon-owned Galois key");
        }
    }

    const auto total_start = Clock::now();
    const std::size_t slot_capacity =
        no_seal_sinc_slot_capacity(runtime_context, config.block_dim);
    if (slot_capacity == 0) {
        throw std::invalid_argument("SinC slot capacity cannot be zero");
    }

    std::vector<ComplexMatrix> left_complex_p0;
    std::vector<ComplexMatrix> right_complex_p0;
    std::vector<ComplexMatrix> left_complex_p1;
    std::vector<ComplexMatrix> right_complex_p1;
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "Attention head.prepare_blocks");
        make_attention_head_complex_block_batches(
            v_transposed_shares.p0, softmax_transposed_shares.p0, config,
            left_complex_p0, right_complex_p0);
        make_attention_head_complex_block_batches(
            v_transposed_shares.p1, softmax_transposed_shares.p1, config,
            left_complex_p1, right_complex_p1);

        right_complex_p0 = transpose_complex_block_batch(right_complex_p0);
        right_complex_p1 = transpose_complex_block_batch(right_complex_p1);
    }

    AttentionHeadResult result;
    std::vector<ComplexMatrix> product_complex_p0;
    std::vector<ComplexMatrix> product_complex_p1;
    product_complex_p0.reserve(complex_block_count(config));
    product_complex_p1.reserve(complex_block_count(config));

    const std::size_t total_complex_blocks = complex_block_count(config);
    for (std::size_t offset = 0; offset < total_complex_blocks;
         offset += slot_capacity) {
        const std::size_t chunk_count =
            std::min(slot_capacity, total_complex_blocks - offset);
        const auto chunk_start = Clock::now();
        transformer_ckks::runtime::ScopedNvtxRange chunk_range(
            "Attention head.chunk." + std::to_string(offset));

        AttentionHeadChunkProfile chunk;
        chunk.offset = offset;
        chunk.complex_block_count = chunk_count;

        const std::vector<ComplexMatrix> left_p0 =
            slice_complex_blocks(left_complex_p0, offset, chunk_count);
        const std::vector<ComplexMatrix> left_p1 =
            slice_complex_blocks(left_complex_p1, offset, chunk_count);
        const std::vector<ComplexMatrix> right_p0 =
            slice_complex_blocks(right_complex_p0, offset, chunk_count);
        const std::vector<ComplexMatrix> right_p1 =
            slice_complex_blocks(right_complex_p1, offset, chunk_count);

        NoSealComplexSincEncryption left_ct;
        {
            transformer_ckks::runtime::ScopedNvtxRange range(
                "Attention head.MPC-to-SinC.left");
            left_ct =
                no_seal_encrypt_complex_sinc_matrix_columns_from_mpc_shares_gpu(
                runtime_context, left_p0, left_p1, config.block_dim,
                ckks_scale(config), config.sinc_pack_column_threads);
        }
        NoSealComplexSincEncryption right_ct;
        {
            transformer_ckks::runtime::ScopedNvtxRange range(
                "Attention head.MPC-to-SinC.right");
            right_ct =
                no_seal_encrypt_complex_sinc_matrix_columns_from_mpc_shares_gpu(
                runtime_context, right_p0, right_p1, config.block_dim,
                ckks_scale(config), config.sinc_pack_column_threads);
        }
        chunk.mpc_to_sinc_left = left_ct.profile;
        chunk.mpc_to_sinc_right = right_ct.profile;
        add_profile(result.mpc_to_sinc, left_ct.profile);
        add_profile(result.mpc_to_sinc, right_ct.profile);

        NoSealComplexSincEncryption product_ct;
        NoSealComplexSincShares product_shares;
        if (two_party::active_runtime() &&
            two_party::active_runtime()->is_alice()) {
            transformer_ckks::runtime::ScopedNvtxRange range(
                "Attention head.SinC-to-MPC");
            product_shares =
                no_seal_secure_complex_sinc_columns_to_mpc_shares_gpu(
                    runtime_context, product_ct.columns, config.block_dim,
                    chunk_count, config.mask_seed ^ (0x9e37ULL + offset));
        } else {
            const auto ccmm_start = Clock::now();
            {
                transformer_ckks::runtime::ScopedNvtxRange range(
                    "Attention head.batch-CCMM");
                product_ct.columns = no_seal_rlwe_batch_ccmm_right_transposed_gpu(
                    runtime_context, key_bundle.evaluation_keys, left_ct.columns,
                    right_ct.columns, config.block_dim, &chunk.ccmm_stats);
            }
            chunk.ccmm_ms = elapsed_ms(ccmm_start);
            result.total_ccmm_ms += chunk.ccmm_ms;

            {
                transformer_ckks::runtime::ScopedNvtxRange range(
                    "Attention head.SinC-to-MPC");
                product_shares =
                    no_seal_secure_complex_sinc_columns_to_mpc_shares_gpu(
                    runtime_context, product_ct.columns, config.block_dim,
                    chunk_count, config.mask_seed ^ (0x9e37ULL + offset));
            }
            append_no_seal_gpu_sinc_columns(
                result.output_gpu_sinc_columns,
                std::move(product_ct.columns));
        }
        chunk.sinc_to_mpc = product_shares.profile;
        add_profile(result.sinc_to_mpc, product_shares.profile);

        product_complex_p0.insert(
            product_complex_p0.end(),
            std::make_move_iterator(product_shares.p0.begin()),
            std::make_move_iterator(product_shares.p0.end()));
        product_complex_p1.insert(
            product_complex_p1.end(),
            std::make_move_iterator(product_shares.p1.begin()),
            std::make_move_iterator(product_shares.p1.end()));
        chunk.chunk_total_ms = elapsed_ms(chunk_start);
        result.chunks.push_back(std::move(chunk));
    }

    finish_profile(result.mpc_to_sinc);
    finish_profile(result.sinc_to_mpc);
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "Attention head.reassemble");
        result.output_transposed.p0 =
            reassemble_attention_head_from_complex_products(
                product_complex_p0, config);
        result.output_transposed.p1 =
            reassemble_attention_head_from_complex_products(
                product_complex_p1, config);
    }
    result.total_ms = elapsed_ms(total_start);
    return result;
}

AttentionHeadResult run_bert_large_128_attention_head(
    const AttentionHeadRuntimeContext& runtime_context,
    const AttentionHeadKeyBundle& key_bundle,
    const MpcScoreShares& softmax_transposed_shares,
    const MpcMatrixShares& v_transposed_shares) {
    return run_attention_head(
        bert_large_128_attention_head_config(), runtime_context, key_bundle,
        softmax_transposed_shares, v_transposed_shares);
}

AttentionHeadResult run_bert_large_256_attention_head(
    const AttentionHeadRuntimeContext& runtime_context,
    const AttentionHeadKeyBundle& key_bundle,
    const MpcScoreShares& softmax_transposed_shares,
    const MpcMatrixShares& v_transposed_shares) {
    return run_attention_head(
        bert_large_256_attention_head_config(), runtime_context, key_bundle,
        softmax_transposed_shares, v_transposed_shares);
}

AttentionHeadConfig bert_large_128_attention_head_config() {
    AttentionHeadConfig config;
    config.sequence_length = 128;
    return config;
}

AttentionHeadConfig bert_large_256_attention_head_config() {
    AttentionHeadConfig config;
    config.sequence_length = 256;
    return config;
}

AttentionHeadConfig gpt2_64_attention_head_config() {
    AttentionHeadConfig config;
    config.sequence_length = 64;
    config.hidden_size = kBertBaseHiddenSize;
    config.num_heads = kBertBaseHeads;
    config.head_dim = kBertBaseHeadDim;
    config.poly_modulus_degree = 4096;
    config.coeff_modulus_bits = {38, 32, 38};
    config.scale_bits = 32;
    return config;
}

AttentionHeadConfig bert_base_128_attention_head_config() {
    AttentionHeadConfig config = gpt2_64_attention_head_config();
    config.sequence_length = 128;
    return config;
}

std::vector<std::uint32_t> attention_head_galois_elts(
    const AttentionHeadConfig& config) {
    validate_attention_head_config(config);
    auto is_pow2 = [](std::size_t value) {
        return value != 0 && (value & (value - 1)) == 0;
    };
    if (!is_pow2(config.poly_modulus_degree) ||
        !is_pow2(config.block_dim) ||
        config.block_dim == 0 ||
        config.block_dim > config.poly_modulus_degree ||
        config.poly_modulus_degree % config.block_dim != 0) {
        throw std::invalid_argument(
            "invalid attention_head batch CMT parameters");
    }
    const std::size_t subring_degree =
        config.poly_modulus_degree / config.block_dim;
    const std::size_t modulus = 2 * config.poly_modulus_degree;
    std::vector<std::uint32_t> elts;
    elts.reserve(config.block_dim - 1);
    for (std::size_t t = 1; t < config.block_dim; ++t) {
        elts.push_back(static_cast<std::uint32_t>(
            (2 * subring_degree * t + 1) % modulus));
    }
    return elts;
}

HostMatrix open_attention_head_shares(const MpcMatrixShares& shares) {
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    validate_matrix_shape(shares.p1, rows, cols, "attention_head p1");
    HostMatrix opened = shares.p0;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            opened[row][col] += shares.p1[row][col];
        }
    }
    return opened;
}

HostMatrix reference_attention_head_from_transposed_softmax_v(
    const std::vector<HostMatrix>& softmax_transposed,
    const HostMatrix& v_transposed,
    const AttentionHeadConfig& config) {
    validate_attention_head_config(config);
    if (softmax_transposed.size() != config.num_heads) {
        throw std::invalid_argument(
            "reference attention softmax head count mismatch");
    }
    for (const auto& head_matrix : softmax_transposed) {
        validate_matrix_shape(head_matrix, config.sequence_length,
                              config.sequence_length,
                              "reference attention softmax^T");
    }
    validate_matrix_shape(v_transposed, config.hidden_size,
                          config.sequence_length, "reference V^T");

    HostMatrix output(config.hidden_size,
                      std::vector<double>(config.sequence_length, 0.0));
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        const std::size_t head_base = head * config.head_dim;
        for (std::size_t feature = 0; feature < config.head_dim; ++feature) {
            for (std::size_t key = 0; key < config.sequence_length; ++key) {
                const double v_value = v_transposed[head_base + feature][key];
                if (v_value == 0.0) {
                    continue;
                }
                for (std::size_t query = 0;
                     query < config.sequence_length; ++query) {
                    output[head_base + feature][query] +=
                        v_value * softmax_transposed[head][key][query];
                }
            }
        }
    }
    return output;
}

}  // namespace transformer_ckks::linear
