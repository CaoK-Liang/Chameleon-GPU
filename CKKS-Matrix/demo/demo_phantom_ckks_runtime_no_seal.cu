#include "gpu_ckks_core.hpp"
#include "phantom_ckks_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ckks_matrix::phantom_runtime::PhantomCkksParameters;
using ckks_matrix::phantom_runtime::PhantomCkksRuntime;

std::vector<double> make_message(std::size_t slots, double offset) {
    std::vector<double> values(slots, 0.0);
    for (std::size_t i = 0; i < slots; ++i) {
        const double centered = static_cast<double>(static_cast<int>(i % 17) - 8);
        values[i] = offset + centered / 16.0;
    }
    return values;
}

void require_close(
    const char* name,
    const std::vector<double>& actual,
    const std::vector<double>& expected,
    double tolerance) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error(std::string(name) + " size mismatch");
    }
    double max_error = 0.0;
    std::size_t max_index = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double error = std::abs(actual[i] - expected[i]);
        if (error > max_error) {
            max_error = error;
            max_index = i;
        }
    }
    if (max_error > tolerance) {
        std::cerr << name << " max_error=" << max_error
                  << " at slot=" << max_index
                  << " actual=" << actual[max_index]
                  << " expected=" << expected[max_index] << '\n';
        throw std::runtime_error(std::string(name) + " mismatch");
    }
    std::cout << name << " ok, max_error=" << max_error << '\n';
}

std::vector<double> add_expected(
    const std::vector<double>& lhs,
    const std::vector<double>& rhs) {
    std::vector<double> result(lhs.size(), 0.0);
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        result[i] = lhs[i] + rhs[i];
    }
    return result;
}

std::vector<double> mul_expected(
    const std::vector<double>& lhs,
    const std::vector<double>& rhs) {
    std::vector<double> result(lhs.size(), 0.0);
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        result[i] = lhs[i] * rhs[i];
    }
    return result;
}

std::vector<double> rotate_expected(
    const std::vector<double>& values,
    int step) {
    std::vector<double> result(values.size(), 0.0);
    const std::size_t slots = values.size();
    for (std::size_t i = 0; i < slots; ++i) {
        result[i] = values[(i + static_cast<std::size_t>(step)) % slots];
    }
    return result;
}

}  // namespace

int main() {
    try {
        PhantomCkksParameters parameters;
        parameters.poly_modulus_degree = 8192;
        parameters.coeff_modulus_bits = {60, 40, 40, 60};
        parameters.special_modulus_size = 1;
        parameters.rotation_steps = {1};
        parameters.scale = std::pow(2.0, 40);

        PhantomCkksRuntime runtime(parameters);
        const std::size_t slots = runtime.slot_count();
        const auto lhs = make_message(slots, 0.25);
        const auto rhs = make_message(slots, -0.125);

        auto lhs_plain = runtime.encode(lhs, parameters.scale);
        auto rhs_plain = runtime.encode(rhs, parameters.scale);
        require_close(
            "phantom encode/decode",
            runtime.decode(lhs_plain),
            lhs,
            1e-3);

        auto lhs_cipher = runtime.encrypt_symmetric(lhs_plain);
        auto rhs_cipher = runtime.encrypt_symmetric(rhs_plain);
        require_close(
            "phantom symmetric encrypt/decrypt",
            runtime.decrypt_decode(lhs_cipher),
            lhs,
            1e-3);

        auto lhs_asym_cipher = runtime.encrypt_asymmetric(lhs_plain);
        require_close(
            "phantom asymmetric encrypt/decrypt",
            runtime.decrypt_decode(lhs_asym_cipher),
            lhs,
            1e-3);

        auto phantom_add = lhs_cipher;
        phantom::add_inplace(runtime.context(), phantom_add, rhs_cipher);
        require_close(
            "phantom add",
            runtime.decrypt_decode(phantom_add),
            add_expected(lhs, rhs),
            2e-3);

        auto hippo_lhs =
            ckks_matrix::phantom_runtime::import_phantom_ciphertext_to_gpu(
                lhs_cipher);
        auto hippo_rhs =
            ckks_matrix::phantom_runtime::import_phantom_ciphertext_to_gpu(
                rhs_cipher);
        auto hippo_context =
            ckks_matrix::phantom_runtime::make_gpu_ckks_context_from_phantom(
                runtime.context(), lhs_cipher.chain_index());
        ckks_matrix::gpu::gpu_add_rlwe_ciphertext_inplace(
            hippo_context, hippo_lhs, hippo_rhs);

        PhantomCiphertext hippo_add_exported;
        ckks_matrix::phantom_runtime::export_gpu_ciphertext_to_phantom(
            runtime.context(),
            hippo_lhs,
            lhs_cipher.chain_index(),
            hippo_add_exported);
        require_close(
            "phantom->hippo gpu add->phantom",
            runtime.decrypt_decode(hippo_add_exported),
            add_expected(lhs, rhs),
            2e-3);

        auto phantom_mul = lhs_cipher;
        phantom::multiply_inplace(runtime.context(), phantom_mul, rhs_cipher);
        if (phantom_mul.size() != 3) {
            throw std::runtime_error("phantom multiply did not produce a size-3 ciphertext");
        }
        phantom::relinearize_inplace(
            runtime.context(), phantom_mul, runtime.relin_key());
        if (phantom_mul.size() != 2) {
            throw std::runtime_error("phantom relinearize did not reduce ciphertext size to 2");
        }
        phantom::rescale_to_next_inplace(runtime.context(), phantom_mul);
        require_close(
            "phantom multiply/relinearize/rescale",
            runtime.decrypt_decode(phantom_mul),
            mul_expected(lhs, rhs),
            1e-2);

        auto phantom_rot = lhs_cipher;
        phantom::rotate_inplace(
            runtime.context(), phantom_rot, 1, runtime.galois_key());
        require_close(
            "phantom rotate",
            runtime.decrypt_decode(phantom_rot),
            rotate_expected(lhs, 1),
            2e-3);

        std::cout << "Phantom no-SEAL CKKS runtime correctness demo passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "demo_phantom_ckks_runtime_no_seal failed: "
                  << ex.what() << '\n';
        return 1;
    }
}
