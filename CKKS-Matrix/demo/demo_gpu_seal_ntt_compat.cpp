#include "gpu_ckks_context.hpp"
#include "gpu_ckks_core.hpp"

#include <seal/seal.h>
#include <seal/util/iterator.h>
#include <seal/util/ntt.h>

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::uint64_t next_random(std::uint64_t& state) {
    state ^= state << 7U;
    state ^= state >> 9U;
    state ^= state << 8U;
    return state;
}

void require_equal(
    const std::vector<std::uint64_t>& expected,
    const std::vector<std::uint64_t>& actual,
    const std::string& label) {
    if (expected.size() != actual.size())
        throw std::runtime_error(label + " size mismatch");
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (expected[i] != actual[i]) {
            throw std::runtime_error(
                label + " mismatch at word " + std::to_string(i) +
                ": expected=" + std::to_string(expected[i]) +
                ", actual=" + std::to_string(actual[i]));
        }
    }
    std::cout << label << " ok, entries=" << expected.size() << '\n';
}

void run_context_data_case(
    const seal::SEALContext::ContextData& context_data,
    const std::string& label) {
    const std::size_t degree = context_data.parms().poly_modulus_degree();
    const auto& moduli = context_data.parms().coeff_modulus();
    const std::size_t tower_count = moduli.size();
    std::vector<std::uint64_t> coeff_moduli;
    coeff_moduli.reserve(tower_count);
    for (const auto& modulus : moduli)
        coeff_moduli.push_back(modulus.value());

    auto gpu_context =
        ckks_matrix::gpu::make_gpu_ckks_context_from_moduli(degree, coeff_moduli);

    std::vector<std::uint64_t> input(degree * tower_count);
    std::uint64_t state = 0x123456789abcdef0ULL ^ static_cast<std::uint64_t>(degree);
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        const std::uint64_t modulus = coeff_moduli[tower];
        for (std::size_t i = 0; i < degree; ++i)
            input[tower * degree + i] = next_random(state) % modulus;
    }

    auto seal_forward = input;
    seal::util::ntt_negacyclic_harvey(
        seal::util::RNSIter(seal_forward.data(), degree),
        tower_count,
        context_data.small_ntt_tables());

    auto gpu_forward = input;
    ckks_matrix::gpu::gpu_forward_seal_ntt_inplace(gpu_context, gpu_forward);
    require_equal(seal_forward, gpu_forward, label + "_forward_N" + std::to_string(degree));

    auto seal_inverse = seal_forward;
    seal::util::inverse_ntt_negacyclic_harvey(
        seal::util::RNSIter(seal_inverse.data(), degree),
        tower_count,
        context_data.small_ntt_tables());

    auto gpu_inverse = gpu_forward;
    ckks_matrix::gpu::gpu_inverse_seal_ntt_inplace(gpu_context, gpu_inverse);
    require_equal(seal_inverse, gpu_inverse, label + "_inverse_N" + std::to_string(degree));
    require_equal(input, gpu_inverse, label + "_roundtrip_N" + std::to_string(degree));
}

void run_case(std::size_t degree, const std::vector<int>& bit_sizes) {
    seal::EncryptionParameters parms(seal::scheme_type::ckks);
    parms.set_poly_modulus_degree(degree);
    parms.set_coeff_modulus(seal::CoeffModulus::Create(degree, bit_sizes));
    seal::SEALContext context(parms, true, seal::sec_level_type::none);
    auto first_context_data = context.first_context_data();
    auto key_context_data = context.key_context_data();
    if (!first_context_data || !key_context_data)
        throw std::runtime_error("failed to create SEAL context");

    run_context_data_case(*first_context_data, "seal_compatible_data");
    run_context_data_case(*key_context_data, "seal_compatible_key");
}

}  // namespace

int main() {
    try {
        run_case(4096, {40, 40});
        run_case(8192, {60, 40, 60});
        std::cout << "GPU SEAL NTT compatibility checks passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "GPU SEAL NTT compatibility check failed: " << ex.what() << '\n';
        return 1;
    }
}
