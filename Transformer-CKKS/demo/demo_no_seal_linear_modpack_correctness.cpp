#include "linear/linear_QKV.hpp"
#include "linear/linear_fc1.hpp"
#include "linear/linear_fc2.hpp"
#include "linear/multi_head_attention.hpp"
#include "native_gpu_ckks_backend.hpp"
#if HIPPO_ENABLE_PHANTOM
#include "phantom_gpu_ckks_backend.hpp"
#endif
#include "runtime/no_seal_ckks_runtime.hpp"

#if defined(_OPENMP)
#include <omp.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using HostMatrix = ckks_matrix::HostMatrix;
namespace linear = transformer_ckks::linear;
namespace runtime = transformer_ckks::runtime;

struct BackendSetup {
    std::shared_ptr<ckks_matrix::GpuCkksBackend> backend;
    std::vector<int> secret_values;
};

struct ErrorStats {
    double max_abs_error = 0.0;
    double mse = 0.0;
    std::size_t worst_row = 0;
    std::size_t worst_col = 0;
    double worst_actual = 0.0;
    double worst_expected = 0.0;
};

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

double env_double(const char* name, double fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return fallback;
    }
    return std::stod(value);
}

int env_int(const char* name, int fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        return fallback;
    }
    return std::stoi(value);
}

BackendSetup make_backend(
    std::size_t poly_modulus_degree,
    const std::vector<int>& coeff_modulus_bits,
    std::uint64_t secret_seed) {
#if HIPPO_ENABLE_PHANTOM
    ckks_matrix::phantom_runtime::PhantomCkksParameters parameters;
    parameters.poly_modulus_degree = poly_modulus_degree;
    parameters.coeff_modulus_bits = coeff_modulus_bits;
    parameters.coeff_modulus_bits.push_back(coeff_modulus_bits.back());
    parameters.special_modulus_size = 1;
    parameters.generate_public_key = false;
    parameters.generate_evaluation_keys = false;
    auto bundle =
        ckks_matrix::phantom_runtime::make_phantom_sourced_native_gpu_backend(
            parameters);
    return {
        std::make_shared<ckks_matrix::phantom_runtime::PhantomGpuCkksBackend>(
            std::move(bundle.backend)),
        std::move(bundle.secret_values)};
#else
    std::vector<int> secret_values =
        runtime::make_no_seal_secret_values(
            poly_modulus_degree, secret_seed);
    auto backend =
        runtime::make_no_seal_native_gpu_backend_from_secret(
            poly_modulus_degree, coeff_modulus_bits, secret_values);
    return {
        std::make_shared<ckks_matrix::NativeGpuCkksBackend>(
            std::move(backend)),
        std::move(secret_values)};
#endif
}

HostMatrix make_matrix(std::size_t rows,
                       std::size_t cols,
                       std::uint64_t seed,
                       double amplitude) {
    HostMatrix matrix(rows, std::vector<double>(cols, 0.0));
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            matrix[row][col] = deterministic_value(seed, amplitude);
        }
    }
    return matrix;
}

linear::MpcMatrixShares make_mpc_shares(const HostMatrix& plain,
                                        std::uint64_t seed) {
    const std::size_t rows = ckks_matrix::row_count(plain);
    const std::size_t cols = ckks_matrix::col_count(plain);
    linear::MpcMatrixShares shares;
    shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    shares.p1.assign(rows, std::vector<double>(cols, 0.0));
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            shares.p0[row][col] = deterministic_value(seed, 0.004);
            shares.p1[row][col] = plain[row][col] - shares.p0[row][col];
        }
    }
    return shares;
}

HostMatrix open_shares(const linear::MpcMatrixShares& shares) {
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    if (rows != ckks_matrix::row_count(shares.p1) ||
        cols != ckks_matrix::col_count(shares.p1)) {
        throw std::invalid_argument("MPC share shape mismatch");
    }
    HostMatrix opened(rows, std::vector<double>(cols, 0.0));
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            opened[row][col] = shares.p0[row][col] + shares.p1[row][col];
        }
    }
    return opened;
}

HostMatrix multiply_left_plain(const HostMatrix& left,
                               const HostMatrix& right) {
    const std::size_t rows = ckks_matrix::row_count(left);
    const std::size_t shared = ckks_matrix::col_count(left);
    const std::size_t cols = ckks_matrix::col_count(right);
    if (shared != ckks_matrix::row_count(right)) {
        throw std::invalid_argument("reference matmul shape mismatch");
    }
    HostMatrix out(rows, std::vector<double>(cols, 0.0));
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (std::ptrdiff_t row = 0;
         row < static_cast<std::ptrdiff_t>(rows); ++row) {
        const std::size_t r = static_cast<std::size_t>(row);
        for (std::size_t k = 0; k < shared; ++k) {
            const double lhs = left[r][k];
            if (lhs == 0.0) {
                continue;
            }
            for (std::size_t col = 0; col < cols; ++col) {
                out[r][col] += lhs * right[k][col];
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
        throw std::invalid_argument("comparison shape mismatch");
    }
    ErrorStats stats;
    long double squared = 0.0L;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            const double diff = actual[row][col] - expected[row][col];
            const double abs_diff = std::abs(diff);
            squared += static_cast<long double>(diff) *
                       static_cast<long double>(diff);
            if (abs_diff > stats.max_abs_error) {
                stats.max_abs_error = abs_diff;
                stats.worst_row = row;
                stats.worst_col = col;
                stats.worst_actual = actual[row][col];
                stats.worst_expected = expected[row][col];
            }
        }
    }
    stats.mse = static_cast<double>(
        squared / static_cast<long double>(rows * cols));
    return stats;
}

void require_gpu_rlwe_output(
    const std::string& name,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t expected_count) {
    if (ciphertexts.ciphertexts.size() != expected_count) {
        throw std::runtime_error(
            name + " ModPack GPU RLWE count mismatch: got " +
            std::to_string(ciphertexts.ciphertexts.size()) +
            ", expected " + std::to_string(expected_count));
    }
}

void print_and_check(const std::string& name,
                     const ErrorStats& stats,
                     double mse_limit,
                     double max_abs_limit) {
    std::cout << std::scientific
              << name << "_mse=" << stats.mse
              << " " << name << "_max_abs=" << stats.max_abs_error
              << std::defaultfloat
              << " worst=(" << stats.worst_row << "," << stats.worst_col
              << ") actual=" << stats.worst_actual
              << " expected=" << stats.worst_expected << "\n";
    if (!std::isfinite(stats.mse) ||
        !std::isfinite(stats.max_abs_error) ||
        stats.mse > mse_limit ||
        stats.max_abs_error > max_abs_limit) {
        throw std::runtime_error(name + " correctness check failed");
    }
}

double elapsed_ms(const std::chrono::steady_clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - start)
        .count();
}

double micros_to_ms(long long micros) {
    return static_cast<double>(micros) / 1000.0;
}

void print_ptct_profile(const char* prefix,
                        const ckks_matrix::PtCtTimingStats& timings) {
    std::cout << prefix
              << "_encode_ms=" << micros_to_ms(timings.plain_encode_micros)
              << ' ' << prefix
              << "_encode_cache_hit="
              << (timings.plain_encode_cache_hit ? 1 : 0)
              << ' ' << prefix
              << "_setup_ms=" << micros_to_ms(timings.ppmm_setup_micros)
              << ' ' << prefix
              << "_ub_ms=" << micros_to_ms(timings.ub_micros)
              << ' ' << prefix
              << "_ua_ms=" << micros_to_ms(timings.ua_micros)
              << ' ' << prefix
              << "_rescale_ms=" << micros_to_ms(timings.mlwe_rescale_micros)
              << ' ' << prefix
              << "_modpack_key_upload_ms="
              << micros_to_ms(timings.modpack_key_upload_micros)
              << ' ' << prefix
              << "_modpack_key_cache_hit="
              << (timings.modpack_key_cache_hit ? 1 : 0)
              << ' ' << prefix
              << "_modpack_ms=" << micros_to_ms(timings.mlwe_to_rlwe_micros)
              << "\n";
}

double bytes_to_mb(std::uint64_t bytes) {
    return static_cast<double>(bytes) / 1.0e6;
}

void print_backend(const std::string& name,
                   const ckks_matrix::GpuCkksBackend& backend,
                   std::size_t key_count) {
    const auto level = backend.level_info(backend.first_parms_id());
    std::cout << name << ": backend=" << backend.backend_name()
              << " degree=" << level.poly_modulus_degree
              << " moduli=" << level.coeff_moduli.size()
              << " modpack_keys=" << key_count << "\n";
}

void run_qkv(double input_amplitude,
             double weight_amplitude,
             double mse_limit,
             double max_abs_limit) {
    linear::LinearQkvConfig config = linear::bert_base_64_config();
    config.branch_openmp = true;
    config.stack_fusion = true;
    auto setup = make_backend(
        config.poly_modulus_degree, config.coeff_modulus_bits,
        config.mask_seed ^ 0x514b56534d4f4bULL);
    linear::LinearQkvKeyBundle keys{
        runtime::make_no_seal_modpack_switching_keys(
            *setup.backend, linear::rows_per_ciphertext(config),
            setup.secret_values, config.mask_seed ^ 0x514b564d504bULL)};
    print_backend("qkv", *setup.backend, keys.modpack_switching_keys.size());

    const HostMatrix input = make_matrix(
        config.hidden_size, config.sequence_length,
        0x1111222233334444ULL, input_amplitude);
    const linear::MpcMatrixShares input_shares =
        make_mpc_shares(input, 0x1234cafe9876ULL);
    linear::LinearQkvWeights weights;
    weights.q_transposed = make_matrix(
        config.hidden_size, config.hidden_size,
        0x5151515151515151ULL, weight_amplitude);
    weights.k_transposed = make_matrix(
        config.hidden_size, config.hidden_size,
        0x6262626262626262ULL, weight_amplitude);
    weights.v_transposed = make_matrix(
        config.hidden_size, config.hidden_size,
        0x7373737373737373ULL, weight_amplitude);

    const auto start = std::chrono::steady_clock::now();
    const linear::LinearQkvResult result = linear::run_linear_qkv(
        config, *setup.backend, keys, input_shares, weights);
    const double total_ms = elapsed_ms(start);

    const std::size_t expected_ct =
        config.hidden_size / linear::rows_per_ciphertext(config);
    require_gpu_rlwe_output("qkv.Q", result.q_gpu_coeff_rlwe, expected_ct);
    require_gpu_rlwe_output("qkv.K", result.k_gpu_coeff_rlwe, expected_ct);
    require_gpu_rlwe_output("qkv.V", result.v_gpu_coeff_rlwe, expected_ct);
    print_and_check("qkv_q", compare_matrices(
                        open_shares(result.q),
                        multiply_left_plain(weights.q_transposed, input)),
                    mse_limit, max_abs_limit);
    print_and_check("qkv_k", compare_matrices(
                        open_shares(result.k),
                        multiply_left_plain(weights.k_transposed, input)),
                    mse_limit, max_abs_limit);
    print_and_check("qkv_v", compare_matrices(
                        open_shares(result.v),
                        multiply_left_plain(weights.v_transposed, input)),
                    mse_limit, max_abs_limit);
    print_ptct_profile("qkv", result.stack_profile.ptct);
    std::cout << "qkv_modpack_ms="
              << micros_to_ms(result.stack_profile.ptct.mlwe_to_rlwe_micros)
              << " qkv_total_ms=" << total_ms << "\n";
}

void run_fc1(double input_amplitude,
             double weight_amplitude,
             double mse_limit,
             double max_abs_limit) {
    linear::LinearFc1Config config =
        linear::bert_base_64_linear_fc1_config();
    config.branch_openmp = true;
    auto setup = make_backend(
        config.poly_modulus_degree, config.coeff_modulus_bits,
        config.mask_seed ^ 0x464331534d4f4bULL);
    linear::LinearFc1KeyBundle keys{
        runtime::make_no_seal_modpack_switching_keys(
            *setup.backend, linear::linear_fc1_rows_per_ciphertext(config),
            setup.secret_values, config.mask_seed ^ 0x4643314d504bULL)};
    print_backend("fc1", *setup.backend, keys.modpack_switching_keys.size());

    const HostMatrix input = make_matrix(
        config.hidden_size, config.sequence_length,
        0x4c4e315452414e53ULL, input_amplitude);
    const HostMatrix weights = make_matrix(
        config.intermediate_size, config.hidden_size,
        0x464331575452414eULL, weight_amplitude);
    const linear::MpcMatrixShares shares =
        make_mpc_shares(input, 0x4d50434c4e31ULL);
    const auto start = std::chrono::steady_clock::now();
    const linear::LinearFc1Result result =
        linear::run_linear_fc1(config, *setup.backend, keys, shares, weights);
    const double total_ms = elapsed_ms(start);

    require_gpu_rlwe_output(
        "fc1", result.output_gpu_coeff_rlwe,
        config.intermediate_size /
            linear::linear_fc1_rows_per_ciphertext(config));
    print_and_check(
        "fc1",
        compare_matrices(
            linear::open_linear_fc1_shares(result.output_transposed),
            linear::reference_linear_fc1_from_transposed(
                weights, input, config)),
        mse_limit, max_abs_limit);
    print_ptct_profile("fc1", result.projection.ptct);
    std::cout << "fc1_modpack_ms="
              << micros_to_ms(result.projection.ptct.mlwe_to_rlwe_micros)
              << " fc1_total_ms=" << total_ms
              << " fc1_output_bridge_MB="
              << bytes_to_mb(
                     result.projection.output_rlwe_to_mpc.total_comm_bytes)
              << "\n";
}

void run_fc2(double input_amplitude,
             double weight_amplitude,
             double mse_limit,
             double max_abs_limit) {
    linear::LinearFc2Config config =
        linear::bert_base_64_linear_fc2_config();
    config.branch_openmp = true;
    auto setup = make_backend(
        config.poly_modulus_degree, config.coeff_modulus_bits,
        config.mask_seed ^ 0x464332534d4f4bULL);
    linear::LinearFc2KeyBundle keys{
        runtime::make_no_seal_modpack_switching_keys(
            *setup.backend, linear::linear_fc2_rows_per_ciphertext(config),
            setup.secret_values, config.mask_seed ^ 0x4643324d504bULL)};
    print_backend("fc2", *setup.backend, keys.modpack_switching_keys.size());

    const HostMatrix input = make_matrix(
        config.intermediate_size, config.sequence_length,
        0x47454c555452414eULL, input_amplitude);
    const HostMatrix weights = make_matrix(
        config.hidden_size, config.intermediate_size,
        0x464332575452414eULL, weight_amplitude);
    const linear::MpcMatrixShares shares =
        make_mpc_shares(input, 0x4d504347454c55ULL);
    const auto start = std::chrono::steady_clock::now();
    const linear::LinearFc2Result result =
        linear::run_linear_fc2(config, *setup.backend, keys, shares, weights);
    const double total_ms = elapsed_ms(start);

    require_gpu_rlwe_output(
        "fc2", result.output_gpu_coeff_rlwe,
        config.hidden_size / linear::linear_fc2_rows_per_ciphertext(config));
    print_and_check(
        "fc2",
        compare_matrices(
            linear::open_linear_fc2_shares(result.output_transposed),
            linear::reference_linear_fc2_from_transposed(
                weights, input, config)),
        mse_limit, max_abs_limit);
    print_ptct_profile("fc2", result.projection.ptct);
    std::cout << "fc2_modpack_ms="
              << micros_to_ms(result.projection.ptct.mlwe_to_rlwe_micros)
              << " fc2_total_ms=" << total_ms
              << " fc2_output_bridge_MB="
              << bytes_to_mb(
                     result.projection.output_rlwe_to_mpc.total_comm_bytes)
              << "\n";
}

void run_mha(double input_amplitude,
             double weight_amplitude,
             double mse_limit,
             double max_abs_limit) {
    linear::MultiHeadAttentionConfig config =
        linear::bert_base_64_multi_head_attention_config();
    config.branch_openmp = true;
    auto setup = make_backend(
        config.poly_modulus_degree, config.coeff_modulus_bits,
        config.mask_seed ^ 0x4d4841534d4f4bULL);
    linear::MultiHeadAttentionKeyBundle keys{
        runtime::make_no_seal_modpack_switching_keys(
            *setup.backend,
            linear::multi_head_attention_rows_per_ciphertext(config),
            setup.secret_values, config.mask_seed ^ 0x4d48414d504bULL)};
    print_backend("mha", *setup.backend, keys.modpack_switching_keys.size());

    const HostMatrix input = make_matrix(
        config.hidden_size, config.sequence_length,
        0x4154544e48454144ULL, input_amplitude);
    const HostMatrix weights = make_matrix(
        config.hidden_size, config.hidden_size,
        0x4d4841574f4f5554ULL, weight_amplitude);
    const linear::MpcMatrixShares shares =
        make_mpc_shares(input, 0x4d50434d4841ULL);
    const auto start = std::chrono::steady_clock::now();
    const linear::MultiHeadAttentionResult result =
        linear::run_multi_head_attention(
            config, *setup.backend, keys, shares, weights);
    const double total_ms = elapsed_ms(start);

    require_gpu_rlwe_output(
        "mha", result.output_gpu_coeff_rlwe,
        config.hidden_size /
            linear::multi_head_attention_rows_per_ciphertext(config));
    print_and_check(
        "mha",
        compare_matrices(
            linear::open_multi_head_attention_shares(
                result.output_transposed),
            linear::reference_multi_head_attention_from_transposed(
                weights, input, config)),
        mse_limit, max_abs_limit);
    print_ptct_profile("mha", result.projection.ptct);
    std::cout << "mha_modpack_ms="
              << micros_to_ms(result.projection.ptct.mlwe_to_rlwe_micros)
              << " mha_total_ms=" << total_ms
              << " mha_output_bridge_MB="
              << bytes_to_mb(
                     result.projection.output_rlwe_to_mpc.total_comm_bytes)
              << "\n";
}

}  // namespace

int main() {
    try {
        const int threads = std::max(
            1, env_int("HIPPO_MODPACK_CORRECTNESS_THREADS", 16));
#if defined(_OPENMP)
        omp_set_dynamic(0);
        omp_set_num_threads(threads);
#endif
        const double input_amplitude =
            env_double("HIPPO_MODPACK_INPUT_AMPLITUDE", 0.02);
        const double weight_amplitude =
            env_double("HIPPO_MODPACK_WEIGHT_AMPLITUDE", 0.01);
        const double mse_limit =
            env_double("HIPPO_MODPACK_MSE_LIMIT", 1e-6);
        const double max_abs_limit =
            env_double("HIPPO_MODPACK_MAX_ABS_LIMIT", 2e-2);

        std::cout << "demo_no_seal_linear_modpack_correctness:"
                  << " threads=" << threads
                  << " input_amplitude=" << input_amplitude
                  << " weight_amplitude=" << weight_amplitude
                  << " mse_limit=" << mse_limit
                  << " max_abs_limit=" << max_abs_limit << "\n";
        run_qkv(input_amplitude, weight_amplitude,
                mse_limit, max_abs_limit);
        run_fc1(input_amplitude, weight_amplitude,
                mse_limit, max_abs_limit);
        run_fc2(input_amplitude, weight_amplitude,
                mse_limit, max_abs_limit);
        run_mha(input_amplitude, weight_amplitude,
                mse_limit, max_abs_limit);
        std::cout
            << "no-SEAL linear ModPack correctness passed for QKV/FC1/FC2/MHA\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr
            << "demo_no_seal_linear_modpack_correctness failed: "
            << ex.what() << "\n";
        return 1;
    }
}
