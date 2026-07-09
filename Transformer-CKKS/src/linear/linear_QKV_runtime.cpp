#include "linear/linear_QKV.hpp"

#include "linear/gpu_linear_runtime.hpp"
#include "matrix.hpp"

#include <chrono>
#include <cmath>
#include <memory>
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

bool is_supported_hidden_size(std::size_t hidden_size) {
    return hidden_size == kBertLargeHiddenSize ||
           hidden_size == kBertBaseHiddenSize;
}

bool is_supported_sequence_length(std::size_t sequence_length) {
    return sequence_length == 64 ||
           sequence_length == 128 ||
           sequence_length == 256;
}

void validate_linear_qkv_config(const LinearQkvConfig& config) {
    if (!is_supported_hidden_size(config.hidden_size)) {
        throw std::invalid_argument("linear_QKV supports hidden_size=1024 or 768");
    }
    if (config.poly_modulus_degree != kCoeffPolyModulusDegree ||
        config.scale_bits != kCoeffScaleBits ||
        config.coeff_modulus_bits != std::vector<int>({60, 40, 60})) {
        throw std::invalid_argument(
            "linear_QKV requires CKKS N=8192, coeff_modulus={60,40,60}, scale=2^40");
    }
    if (!is_supported_sequence_length(config.sequence_length)) {
        throw std::invalid_argument(
            "linear_QKV supports sequence length 64, 128, or 256");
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

void validate_mpc_shares(const MpcMatrixShares& shares,
                         std::size_t rows,
                         std::size_t cols,
                         const char* label) {
    validate_matrix_shape(shares.p0, rows, cols,
                          (std::string(label) + ".p0").c_str());
    validate_matrix_shape(shares.p1, rows, cols,
                          (std::string(label) + ".p1").c_str());
}

void validate_linear_qkv_inputs(const LinearQkvConfig& config,
                                const MpcMatrixShares& input_transposed_shares,
                                const LinearQkvWeights& weights) {
    validate_linear_qkv_config(config);
    (void)rows_per_ciphertext(config);
    validate_mpc_shares(input_transposed_shares, config.hidden_size,
                        config.sequence_length, "linear_QKV H^T input");
    validate_matrix_shape(weights.q_transposed, config.hidden_size,
                          config.hidden_size, "linear_QKV W_Q^T");
    validate_matrix_shape(weights.k_transposed, config.hidden_size,
                          config.hidden_size, "linear_QKV W_K^T");
    validate_matrix_shape(weights.v_transposed, config.hidden_size,
                          config.hidden_size, "linear_QKV W_V^T");
}

HostMatrix stack_qkv_weights(const LinearQkvWeights& weights,
                             std::size_t hidden_size) {
    HostMatrix stacked(3 * hidden_size,
                       std::vector<double>(hidden_size, 0.0));
    for (std::size_t row = 0; row < hidden_size; ++row) {
        stacked[row] = weights.q_transposed[row];
        stacked[hidden_size + row] = weights.k_transposed[row];
        stacked[2 * hidden_size + row] = weights.v_transposed[row];
    }
    return stacked;
}

const HostMatrix& cached_stack_qkv_weights(
    const LinearQkvKeyBundle& key_bundle,
    const LinearQkvWeights& weights,
    std::size_t hidden_size) {
    if (key_bundle.stacked_weight_cache &&
        key_bundle.stacked_weight_source == &weights) {
        return *key_bundle.stacked_weight_cache;
    }
    key_bundle.stacked_weight_cache =
        std::make_shared<HostMatrix>(
            stack_qkv_weights(weights, hidden_size));
    key_bundle.stacked_weight_source = &weights;
    key_bundle.stack_weight_encoding_cache = {};
    return *key_bundle.stacked_weight_cache;
}

MpcMatrixShares move_share_rows(MpcMatrixShares& shares,
                                std::size_t row_begin,
                                std::size_t row_count) {
    if (row_begin + row_count > shares.p0.size() ||
        row_begin + row_count > shares.p1.size()) {
        throw std::invalid_argument("QKV fused share split row range mismatch");
    }
    MpcMatrixShares out;
    out.p0.reserve(row_count);
    out.p1.reserve(row_count);
    for (std::size_t row = 0; row < row_count; ++row) {
        out.p0.push_back(std::move(shares.p0[row_begin + row]));
        out.p1.push_back(std::move(shares.p1[row_begin + row]));
    }
    return out;
}

LinearQkvProjectionProfile make_qkv_projection_profile(
    std::string name,
    GpuLinearProjectionResult&& projection) {
    LinearQkvProjectionProfile profile;
    profile.name = std::move(name);
    profile.ptct = projection.ptct;
    profile.output_rlwe_to_mpc = projection.output_rlwe_to_mpc;
    profile.total_ms = projection.total_ms;
    profile.ok = true;
    return profile;
}

}  // namespace

LinearQkvConfig bert_large_128_config() {
    LinearQkvConfig config;
    config.sequence_length = 128;
    return config;
}

LinearQkvConfig bert_large_256_config() {
    LinearQkvConfig config;
    config.sequence_length = 256;
    return config;
}

LinearQkvConfig bert_base_64_config() {
    LinearQkvConfig config;
    config.sequence_length = 64;
    config.hidden_size = kBertBaseHiddenSize;
    return config;
}

LinearQkvConfig bert_base_128_config() {
    LinearQkvConfig config;
    config.sequence_length = 128;
    config.hidden_size = kBertBaseHiddenSize;
    return config;
}

std::size_t rows_per_ciphertext(const LinearQkvConfig& config) {
    if (config.sequence_length == 0 ||
        config.poly_modulus_degree % config.sequence_length != 0) {
        throw std::invalid_argument(
            "linear_QKV requires sequence_length to divide N");
    }
    const std::size_t rows =
        config.poly_modulus_degree / config.sequence_length;
    if (rows == 0 || rows * config.sequence_length > config.poly_modulus_degree) {
        throw std::invalid_argument("invalid rows_per_ciphertext for linear_QKV");
    }
    return rows;
}

LinearQkvResult run_linear_qkv(
    const LinearQkvConfig& config,
    const LinearQkvRuntimeContext& runtime_context,
    const LinearQkvKeyBundle& key_bundle,
    const MpcMatrixShares& input_transposed_shares,
    const LinearQkvWeights& weights) {
    validate_linear_qkv_inputs(config, input_transposed_shares, weights);
    transformer_ckks::runtime::ScopedNvtxRange total_range("QKV");
    const auto total_start = std::chrono::steady_clock::now();
    const std::size_t rows_per_ct = rows_per_ciphertext(config);
    const long double scale = std::ldexp(1.0L, config.scale_bits);
    const ckks_matrix::MatmulShape shape{
        config.hidden_size, config.hidden_size, config.sequence_length};
    const ckks_matrix::MatmulShape stacked_shape{
        3 * config.hidden_size, config.hidden_size, config.sequence_length};
    ckks_matrix::validate_panel_matmul_shape(
        shape, config.poly_modulus_degree);
    if (config.stack_fusion) {
        ckks_matrix::validate_panel_matmul_shape(
            stacked_shape, config.poly_modulus_degree);
        if (config.hidden_size % rows_per_ct != 0) {
            throw std::invalid_argument(
                "linear_QKV stack fusion requires hidden_size to align with ciphertext rows");
        }
    }

    LinearQkvResult result;
    if (config.stack_fusion) {
        GpuLinearInputState input = prepare_gpu_linear_input(
            runtime_context, input_transposed_shares, stacked_shape,
            rows_per_ct, scale);
        result.input_mpc_to_coeff_rlwe = input.input_mpc_to_coeff_rlwe;
        result.shared_input_decomp = input.decomp;
        if (gpu_linear_current_party_is_alice()) {
            GpuLinearProjectionResult stack_work = [&] {
                transformer_ckks::runtime::ScopedNvtxRange range(
                    "QKV.stack_projection");
                return receive_gpu_linear_projection_two_party(
                    runtime_context, stacked_shape, rows_per_ct,
                    config.mask_seed ^ 0x51564bULL);
            }();
            result.stack_fused = true;
            result.q = move_share_rows(stack_work.output_shares, 0,
                                       config.hidden_size);
            result.k = move_share_rows(stack_work.output_shares,
                                       config.hidden_size,
                                       config.hidden_size);
            result.v = move_share_rows(stack_work.output_shares,
                                       2 * config.hidden_size,
                                       config.hidden_size);
            result.stack_profile = make_qkv_projection_profile(
                "QKV-stack", std::move(stack_work));
            result.q_profile.name = "Q";
            result.q_profile.ok = true;
            result.k_profile.name = "K";
            result.k_profile.ok = true;
            result.v_profile.name = "V";
            result.v_profile.ok = true;
            result.total_ms = gpu_linear_elapsed_ms(total_start);
            return result;
        }
        const HostMatrix& stacked_weights = cached_stack_qkv_weights(
            key_bundle, weights, config.hidden_size);
        GpuLinearProjectionResult stack_work = [&] {
            transformer_ckks::runtime::ScopedNvtxRange range(
                "QKV.stack_projection");
            return run_gpu_linear_projection_from_mlwe(
                runtime_context, input.input_mlwe, stacked_weights, stacked_shape,
                rows_per_ct, key_bundle.modpack_switching_keys,
                config.branch_openmp, config.mask_seed ^ 0x51564bULL,
                result.shared_input_decomp,
                &key_bundle.stack_weight_encoding_cache);
        }();

        const std::size_t strips_per_projection =
            config.hidden_size / rows_per_ct;
        result.stack_fused = true;
        result.q = move_share_rows(stack_work.output_shares, 0,
                                   config.hidden_size);
        result.k = move_share_rows(stack_work.output_shares,
                                   config.hidden_size, config.hidden_size);
        result.v = move_share_rows(stack_work.output_shares,
                                   2 * config.hidden_size,
                                   config.hidden_size);
        result.q_gpu_coeff_rlwe = move_gpu_ciphertext_range_no_seal(
            stack_work.output_gpu_coeff_rlwe, 0, strips_per_projection);
        result.k_gpu_coeff_rlwe = move_gpu_ciphertext_range_no_seal(
            stack_work.output_gpu_coeff_rlwe, strips_per_projection,
            strips_per_projection);
        result.v_gpu_coeff_rlwe = move_gpu_ciphertext_range_no_seal(
            stack_work.output_gpu_coeff_rlwe, 2 * strips_per_projection,
            strips_per_projection);
        result.stack_profile = make_qkv_projection_profile(
            "QKV-stack", std::move(stack_work));
        result.q_profile.name = "Q";
        result.q_profile.ok = true;
        result.k_profile.name = "K";
        result.k_profile.ok = true;
        result.v_profile.name = "V";
        result.v_profile.ok = true;
        result.total_ms = gpu_linear_elapsed_ms(total_start);
        return result;
    }

    GpuLinearInputState input = prepare_gpu_linear_input(
        runtime_context, input_transposed_shares, shape, rows_per_ct, scale);
    result.input_mpc_to_coeff_rlwe = input.input_mpc_to_coeff_rlwe;
    result.shared_input_decomp = input.decomp;

    GpuLinearProjectionResult q_work;
    GpuLinearProjectionResult k_work;
    GpuLinearProjectionResult v_work;
    if (gpu_linear_current_party_is_alice()) {
        q_work = [&] {
            transformer_ckks::runtime::ScopedNvtxRange range(
                "QKV.Q_projection");
            return receive_gpu_linear_projection_two_party(
                runtime_context, shape, rows_per_ct,
                config.mask_seed ^ 0x1001ULL);
        }();
        k_work = [&] {
            transformer_ckks::runtime::ScopedNvtxRange range(
                "QKV.K_projection");
            return receive_gpu_linear_projection_two_party(
                runtime_context, shape, rows_per_ct,
                config.mask_seed ^ 0x2002ULL);
        }();
        v_work = [&] {
            transformer_ckks::runtime::ScopedNvtxRange range(
                "QKV.V_projection");
            return receive_gpu_linear_projection_two_party(
                runtime_context, shape, rows_per_ct,
                config.mask_seed ^ 0x3003ULL);
        }();
    } else {
        q_work = [&] {
            transformer_ckks::runtime::ScopedNvtxRange range(
                "QKV.Q_projection");
            return run_gpu_linear_projection_from_mlwe(
                runtime_context, input.input_mlwe, weights.q_transposed, shape,
                rows_per_ct, key_bundle.modpack_switching_keys,
                config.branch_openmp, config.mask_seed ^ 0x1001ULL,
                result.shared_input_decomp,
                &key_bundle.q_weight_encoding_cache);
        }();
        k_work = [&] {
            transformer_ckks::runtime::ScopedNvtxRange range(
                "QKV.K_projection");
            return run_gpu_linear_projection_from_mlwe(
                runtime_context, input.input_mlwe, weights.k_transposed, shape,
                rows_per_ct, key_bundle.modpack_switching_keys,
                config.branch_openmp, config.mask_seed ^ 0x2002ULL,
                result.shared_input_decomp,
                &key_bundle.k_weight_encoding_cache);
        }();
        v_work = [&] {
            transformer_ckks::runtime::ScopedNvtxRange range(
                "QKV.V_projection");
            return run_gpu_linear_projection_from_mlwe(
                runtime_context, input.input_mlwe, weights.v_transposed, shape,
                rows_per_ct, key_bundle.modpack_switching_keys,
                config.branch_openmp, config.mask_seed ^ 0x3003ULL,
                result.shared_input_decomp,
                &key_bundle.v_weight_encoding_cache);
        }();
    }

    result.q = std::move(q_work.output_shares);
    result.k = std::move(k_work.output_shares);
    result.v = std::move(v_work.output_shares);
    result.q_gpu_coeff_rlwe = std::move(q_work.output_gpu_coeff_rlwe);
    result.k_gpu_coeff_rlwe = std::move(k_work.output_gpu_coeff_rlwe);
    result.v_gpu_coeff_rlwe = std::move(v_work.output_gpu_coeff_rlwe);
    result.q_profile = make_qkv_projection_profile(
        "Q", std::move(q_work));
    result.k_profile = make_qkv_projection_profile(
        "K", std::move(k_work));
    result.v_profile = make_qkv_projection_profile(
        "V", std::move(v_work));
    result.total_ms = gpu_linear_elapsed_ms(total_start);
    return result;
}

LinearQkvResult run_bert_large_128_linear_qkv(
    const LinearQkvRuntimeContext& runtime_context,
    const LinearQkvKeyBundle& key_bundle,
    const MpcMatrixShares& input_transposed_shares,
    const LinearQkvWeights& weights) {
    return run_linear_qkv(
        bert_large_128_config(), runtime_context, key_bundle,
        input_transposed_shares, weights);
}

LinearQkvResult run_bert_large_256_linear_qkv(
    const LinearQkvRuntimeContext& runtime_context,
    const LinearQkvKeyBundle& key_bundle,
    const MpcMatrixShares& input_transposed_shares,
    const LinearQkvWeights& weights) {
    return run_linear_qkv(
        bert_large_256_config(), runtime_context, key_bundle,
        input_transposed_shares, weights);
}

}  // namespace transformer_ckks::linear
