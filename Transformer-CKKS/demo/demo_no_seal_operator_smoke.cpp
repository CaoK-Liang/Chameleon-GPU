#include "linear/attention_head.hpp"
#include "linear/linear_QKV.hpp"
#include "linear/linear_fc1.hpp"
#include "linear/linear_fc2.hpp"
#include "linear/linear_score.hpp"
#include "linear/multi_head_attention.hpp"
#include "native_gpu_ckks_backend.hpp"
#if HIPPO_ENABLE_PHANTOM
#include "phantom_gpu_ckks_backend.hpp"
#endif
#include "nolinear/gelu_moai.hpp"
#include "nolinear/layernorm_euston.hpp"
#include "nolinear/softmax_euston.hpp"
#include "runtime/no_seal_ckks_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef HIPPO_NO_SEAL_OPERATOR_KIND
#define HIPPO_NO_SEAL_OPERATOR_KIND 0
#endif

namespace {

namespace linear = transformer_ckks::linear;
namespace nolinear = transformer_ckks::nolinear;
namespace runtime = transformer_ckks::runtime;

struct BackendSetup {
    std::shared_ptr<ckks_matrix::GpuCkksBackend> backend;
    std::vector<int> secret_values;
};

BackendSetup make_backend(
    std::size_t poly_modulus_degree,
    const std::vector<int>& coeff_modulus_bits,
    std::uint64_t secret_seed,
    std::vector<int> rotation_steps = {},
    bool generate_evaluation_keys = false,
    std::vector<std::uint32_t> galois_elts = {}) {
#if HIPPO_ENABLE_PHANTOM
    ckks_matrix::phantom_runtime::PhantomCkksParameters parameters;
    parameters.poly_modulus_degree = poly_modulus_degree;
    parameters.coeff_modulus_bits = coeff_modulus_bits;
    parameters.coeff_modulus_bits.push_back(coeff_modulus_bits.back());
    parameters.special_modulus_size = 1;
    parameters.generate_public_key = false;
    parameters.generate_evaluation_keys = generate_evaluation_keys;
    parameters.rotation_steps = std::move(rotation_steps);
    parameters.galois_elts = std::move(galois_elts);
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

void print_ok(const std::string& name,
              const ckks_matrix::GpuCkksBackend& backend,
              std::size_t key_count) {
    const auto level = backend.level_info(backend.first_parms_id());
    std::cout << name << " no-SEAL smoke ok"
              << " backend=" << backend.backend_name()
              << " degree=" << level.poly_modulus_degree
              << " moduli=" << level.coeff_moduli.size()
              << " key_count=" << key_count << "\n";
}

double deterministic_input(std::size_t row, std::size_t col) {
    const double phase =
        0.013 * static_cast<double>((row % 257) + 1) +
        0.071 * static_cast<double>((col % 31) + 1);
    return 0.125 * std::sin(phase) + 0.03125 * std::cos(0.37 * phase);
}

double deterministic_mask(std::size_t row, std::size_t col) {
    const double phase =
        0.019 * static_cast<double>((row % 193) + 3) -
        0.053 * static_cast<double>((col % 29) + 5);
    return 0.01 * std::cos(phase);
}

struct MatrixError {
    double mse = 0.0;
    double max_abs = 0.0;
};

MatrixError compare_host_matrices(const linear::HostMatrix& actual,
                                  const linear::HostMatrix& expected) {
    if (actual.size() != expected.size()) {
        throw std::invalid_argument("matrix row count mismatch");
    }
    MatrixError error;
    std::size_t count = 0;
    for (std::size_t row = 0; row < actual.size(); ++row) {
        if (actual[row].size() != expected[row].size()) {
            throw std::invalid_argument("matrix column count mismatch");
        }
        for (std::size_t col = 0; col < actual[row].size(); ++col) {
            const double diff = actual[row][col] - expected[row][col];
            error.mse += diff * diff;
            error.max_abs = std::max(error.max_abs, std::abs(diff));
            ++count;
        }
    }
    if (count != 0) {
        error.mse /= static_cast<double>(count);
    }
    return error;
}

int run_qkv() {
    auto config = linear::bert_base_64_config();
    auto setup = make_backend(
        config.poly_modulus_degree, config.coeff_modulus_bits,
        config.mask_seed ^ 0x514b56534d4f4bULL);
    linear::LinearQkvKeyBundle keys{
        runtime::make_no_seal_modpack_switching_keys(
            *setup.backend, linear::rows_per_ciphertext(config),
            setup.secret_values, config.mask_seed ^ 0x514b564d504bULL)};
    print_ok("linear_qkv", *setup.backend,
             keys.modpack_switching_keys.size());
    return 0;
}

int run_fc1() {
    auto config = linear::bert_base_64_linear_fc1_config();
    auto setup = make_backend(
        config.poly_modulus_degree, config.coeff_modulus_bits,
        config.mask_seed ^ 0x464331534d4f4bULL);
    linear::LinearFc1KeyBundle keys{
        runtime::make_no_seal_modpack_switching_keys(
            *setup.backend, linear::linear_fc1_rows_per_ciphertext(config),
            setup.secret_values, config.mask_seed ^ 0x4643314d504bULL)};
    print_ok("linear_fc1", *setup.backend,
             keys.modpack_switching_keys.size());
    return 0;
}

int run_fc2() {
    auto config = linear::bert_base_64_linear_fc2_config();
    auto setup = make_backend(
        config.poly_modulus_degree, config.coeff_modulus_bits,
        config.mask_seed ^ 0x464332534d4f4bULL);
    linear::LinearFc2KeyBundle keys{
        runtime::make_no_seal_modpack_switching_keys(
            *setup.backend, linear::linear_fc2_rows_per_ciphertext(config),
            setup.secret_values, config.mask_seed ^ 0x4643324d504bULL)};
    print_ok("linear_fc2", *setup.backend,
             keys.modpack_switching_keys.size());
    return 0;
}

int run_score() {
    auto config = linear::bert_base_64_score_config();
    auto setup = make_backend(
        config.poly_modulus_degree, config.coeff_modulus_bits,
        config.mask_seed ^ 0x53434f52534d4f4bULL, {}, true,
        linear::linear_score_galois_elts(config));
    linear::LinearScoreKeyBundle keys{
        runtime::make_no_seal_rlwe_evaluation_keys(
            *setup.backend, linear::linear_score_galois_elts(config),
            setup.secret_values, config.mask_seed ^ 0x53434f524b4559ULL)};
    print_ok("linear_score", *setup.backend,
             keys.evaluation_keys.relin_keys.size() +
                 keys.evaluation_keys.galois_keys.size());
    return 0;
}

int run_attention_head() {
    auto config = linear::bert_base_64_attention_head_config();
    auto setup = make_backend(
        config.poly_modulus_degree, config.coeff_modulus_bits,
        config.mask_seed ^ 0x415454534d4f4bULL, {}, true,
        linear::attention_head_galois_elts(config));
    linear::AttentionHeadKeyBundle keys{
        runtime::make_no_seal_rlwe_evaluation_keys(
            *setup.backend, linear::attention_head_galois_elts(config),
            setup.secret_values, config.mask_seed ^ 0x4154544b4559ULL)};
    print_ok("attention_head", *setup.backend,
             keys.evaluation_keys.relin_keys.size() +
                 keys.evaluation_keys.galois_keys.size());
    return 0;
}

int run_multi_head_attention() {
    auto config = linear::bert_base_64_multi_head_attention_config();
    auto setup = make_backend(
        config.poly_modulus_degree, config.coeff_modulus_bits,
        config.mask_seed ^ 0x4d4841534d4f4bULL);
    linear::MultiHeadAttentionKeyBundle keys{
        runtime::make_no_seal_modpack_switching_keys(
            *setup.backend,
            linear::multi_head_attention_rows_per_ciphertext(config),
            setup.secret_values, config.mask_seed ^ 0x4d48414d504bULL)};
    print_ok("multi_head_attention", *setup.backend,
             keys.modpack_switching_keys.size());
    return 0;
}

int run_softmax() {
    auto config = nolinear::bert_base_64_euston_softmax_config();
    auto setup = make_backend(
        config.poly_modulus_degree, config.coeff_modulus_bits,
        0x534f4654534d4f4bULL,
        nolinear::euston_softmax_rotation_steps(config), true);
    nolinear::EustonSoftmaxKeyBundle keys{
        runtime::make_no_seal_rlwe_evaluation_keys(
            *setup.backend, nolinear::euston_softmax_galois_elts(config),
            setup.secret_values, 0x534f46544b4559ULL)};
    print_ok("softmax_euston", *setup.backend,
             keys.evaluation_keys.relin_keys.size() +
                 keys.evaluation_keys.galois_keys.size());
    return 0;
}

int run_layernorm() {
    auto config = nolinear::bert_base_64_euston_layernorm_config();
    auto setup = make_backend(
        config.poly_modulus_degree, config.coeff_modulus_bits,
        config.mask_seed ^ 0x4c4e534d4f4bULL,
        nolinear::euston_layernorm_rotation_steps(config), true);
    nolinear::EustonLayerNormKeyBundle keys{
        runtime::make_no_seal_rlwe_evaluation_keys(
            *setup.backend, nolinear::euston_layernorm_galois_elts(config),
            setup.secret_values, config.mask_seed ^ 0x4c4e4b4559ULL)};
    print_ok("layernorm_euston", *setup.backend,
             keys.evaluation_keys.relin_keys.size() +
                 keys.evaluation_keys.galois_keys.size());
    return 0;
}

int run_gelu() {
    auto config = nolinear::bert_base_64_moai_gelu_config();
    auto setup = make_backend(
        config.poly_modulus_degree, config.coeff_modulus_bits,
        config.mask_seed ^ 0x47454c53534d4f4bULL, {}, true);
    nolinear::MoaiGeluKeyBundle keys{
        runtime::make_no_seal_rlwe_evaluation_keys(
            *setup.backend, {}, setup.secret_values,
            config.mask_seed ^ 0x47454c554b4559ULL)};

    linear::HostMatrix input(
        config.intermediate_size,
        std::vector<double>(config.sequence_length, 0.0));
    linear::MpcMatrixShares input_shares;
    input_shares.p0 = input;
    input_shares.p1 = input;
    for (std::size_t row = 0; row < config.intermediate_size; ++row) {
        for (std::size_t col = 0; col < config.sequence_length; ++col) {
            const double value = deterministic_input(row, col);
            const double mask = deterministic_mask(row, col);
            input[row][col] = value;
            input_shares.p0[row][col] = mask;
            input_shares.p1[row][col] = value - mask;
        }
    }

    const nolinear::MoaiGeluResult result =
        nolinear::run_moai_gelu(config, *setup.backend, keys, input_shares);
    const linear::HostMatrix reference =
        nolinear::reference_moai_gelu_polynomial(input, config);
    const MatrixError error = compare_host_matrices(result.gelu, reference);
    const bool fastpath =
        std::getenv("HIPPO_SCALAR_CONST_FASTPATH") == nullptr ||
        std::string(std::getenv("HIPPO_SCALAR_CONST_FASTPATH")) != "0";

    print_ok("gelu_moai", *setup.backend,
             keys.evaluation_keys.relin_keys.size() +
                 keys.evaluation_keys.galois_keys.size());
    std::cout << "gelu_moai correctness"
              << " fastpath=" << (fastpath ? "on" : "off")
              << " total_ms=" << result.total_ms
              << " mpc_to_slot_ms=" << result.mpc_to_slot_rlwe.online_ms
              << " he_polynomial_ms=" << result.he_polynomial.online_ms
              << " term_plainmul_ms="
              << result.he_polynomial.term_plainmul_ms
              << " term_rescale_ms="
              << result.he_polynomial.term_rescale_ms
              << " slot_to_mpc_ms=" << result.slot_rlwe_to_mpc.online_ms
              << " mse=" << error.mse
              << " max_abs=" << error.max_abs << "\n";
    if (error.mse > 1e-3 || error.max_abs > 0.25) {
        throw std::runtime_error("gelu_moai correctness check failed");
    }
    return 0;
}

}  // namespace

int main() {
    try {
#if HIPPO_NO_SEAL_OPERATOR_KIND == 1
        return run_qkv();
#elif HIPPO_NO_SEAL_OPERATOR_KIND == 2
        return run_fc1();
#elif HIPPO_NO_SEAL_OPERATOR_KIND == 3
        return run_fc2();
#elif HIPPO_NO_SEAL_OPERATOR_KIND == 4
        return run_score();
#elif HIPPO_NO_SEAL_OPERATOR_KIND == 5
        return run_attention_head();
#elif HIPPO_NO_SEAL_OPERATOR_KIND == 6
        return run_multi_head_attention();
#elif HIPPO_NO_SEAL_OPERATOR_KIND == 7
        return run_softmax();
#elif HIPPO_NO_SEAL_OPERATOR_KIND == 8
        return run_layernorm();
#elif HIPPO_NO_SEAL_OPERATOR_KIND == 9
        return run_gelu();
#else
        throw std::invalid_argument("unknown no-SEAL operator smoke kind");
#endif
    } catch (const std::exception& ex) {
        std::cerr << "demo_no_seal_operator_smoke failed: "
                  << ex.what() << "\n";
        return 1;
    }
}
