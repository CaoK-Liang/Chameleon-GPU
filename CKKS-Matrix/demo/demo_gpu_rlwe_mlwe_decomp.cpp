#include "algorithm2.hpp"
#include "gpu_ckks_context.hpp"
#include "gpu_ckks_core.hpp"
#include "matrix.hpp"
#include "options.hpp"
#include "seal_helpers.hpp"
#include "seal_low_level.hpp"

#include <seal/keygenerator.h>

#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require_towers_equal(
    const char* name,
    const std::vector<std::vector<std::uint64_t>>& actual,
    const std::vector<std::vector<std::uint64_t>>& expected) {
    if (actual.size() != expected.size())
        throw std::runtime_error(std::string(name) + " tower count mismatch");
    std::size_t entries = 0;
    for (std::size_t tower = 0; tower < actual.size(); ++tower) {
        if (actual[tower].size() != expected[tower].size())
            throw std::runtime_error(std::string(name) + " tower size mismatch");
        entries += actual[tower].size();
        for (std::size_t i = 0; i < actual[tower].size(); ++i) {
            if (actual[tower][i] != expected[tower][i]) {
                std::cerr << name << " mismatch at tower=" << tower
                          << ", index=" << i
                          << ": actual=" << actual[tower][i]
                          << ", expected=" << expected[tower][i] << '\n';
                throw std::runtime_error(std::string(name) + " mismatch");
            }
        }
    }
    std::cout << name << " ok, entries=" << entries << '\n';
}

ckks_matrix::GpuPackedRlweCiphertexts upload_to_gpu_packed_rlwe(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts) {
    if (ciphertexts.empty())
        throw std::invalid_argument("ciphertexts must not be empty");

    auto context_data = context.get_context_data(ciphertexts.front().parms_id());
    if (!context_data)
        throw std::invalid_argument("invalid ciphertext parms_id");

    const std::size_t degree = context_data->parms().poly_modulus_degree();
    const auto moduli = ckks_matrix::coeff_moduli(context, ciphertexts.front().parms_id());
    auto gpu_context =
        ckks_matrix::gpu::make_gpu_ckks_context_from_moduli(degree, moduli);

    ckks_matrix::GpuPackedRlweCiphertexts packed;
    packed.parms_id = ciphertexts.front().parms_id();
    packed.scale = ciphertexts.front().scale();
    packed.ciphertexts.reserve(ciphertexts.size());
    for (const auto& ciphertext : ciphertexts) {
        if (ciphertext.size() < 2)
            throw std::invalid_argument("ciphertext must have two components");
        if (ciphertext.parms_id() != packed.parms_id)
            throw std::invalid_argument("ciphertext parms_id mismatch");

        std::vector<std::vector<std::uint64_t>> components(
            2, std::vector<std::uint64_t>(degree * moduli.size()));
        for (std::size_t component = 0; component < 2; ++component) {
            const std::uint64_t* src = ciphertext.data(component);
            std::copy(src, src + components[component].size(),
                      components[component].begin());
        }
        auto device_ciphertext =
            ckks_matrix::gpu::gpu_upload_rlwe_ciphertext(
                gpu_context, components, ciphertext.is_ntt_form(),
                ciphertext.scale());
        packed.ciphertexts.push_back(
            std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                std::move(device_ciphertext)));
    }
    return packed;
}

}  // namespace

int main() {
    try {
        ckks_matrix::Options options;
        options.poly_modulus_degree = 4096;
        options.scale_bits = 30;
        options.coeff_modulus_bits = {40, 40, 40};
        const std::size_t rows = 32;
        const std::size_t cols = 16;
        const std::size_t rows_per_ciphertext = 16;
        const long double scale = static_cast<long double>(1ULL << 30U);

        auto context = ckks_matrix::make_ckks_context(options);
        seal::KeyGenerator keygen(context);
        seal::SecretKey secret_key = keygen.secret_key();
        seal::PublicKey public_key;
        keygen.create_public_key(public_key);

        auto matrix = ckks_matrix::make_cipher_matrix(rows, cols);
        auto ciphertexts = ckks_matrix::encrypt_matrix_strips(
            context, public_key, matrix, rows_per_ciphertext, scale);
        ckks_matrix::MatmulShape shape{rows, rows, cols};

        setenv("HIPPO_CUDA_RLWE_TO_MLWE", "0", 1);
        ckks_matrix::PtCtTimingStats cpu_timings;
        auto cpu_state = ckks_matrix::decompose_rlwe_to_mlwe_timed(
            context, ciphertexts, shape, rows_per_ciphertext, &cpu_timings);
        setenv("HIPPO_CUDA_RLWE_TO_MLWE", "1", 1);

        auto gpu_packed = upload_to_gpu_packed_rlwe(context, ciphertexts);
        ckks_matrix::PtCtTimingStats gpu_timings;
        auto gpu_state = ckks_matrix::decompose_gpu_rlwe_to_mlwe_timed(
            context, gpu_packed, shape, rows_per_ciphertext, &gpu_timings);
        if (!gpu_state.device_state)
            throw std::runtime_error("GPU decomposition did not return device state");

        std::vector<std::vector<std::uint64_t>> actual_a;
        std::vector<std::vector<std::uint64_t>> actual_b;
        ckks_matrix::gpu::gpu_download_mlwe_ciphertext(
            *gpu_state.device_state, actual_a, actual_b);

        require_towers_equal("gpu_decompose_b", actual_b, cpu_state.b_towers);
        require_towers_equal("gpu_decompose_a", actual_a, cpu_state.a_towers);
        std::cout << "GPU RLWE->MLWE decomposition compatibility checks passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "GPU RLWE->MLWE decomposition check failed: "
                  << ex.what() << '\n';
        return 1;
    }
}
