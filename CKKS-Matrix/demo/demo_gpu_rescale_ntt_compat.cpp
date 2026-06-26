#include "gpu_ckks_context.hpp"
#include "gpu_ckks_core.hpp"

#include <seal/seal.h>
#include <seal/util/iterator.h>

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

std::vector<std::uint64_t> coeff_moduli(const seal::SEALContext::ContextData& data) {
    std::vector<std::uint64_t> moduli;
    for (const auto& modulus : data.parms().coeff_modulus())
        moduli.push_back(modulus.value());
    return moduli;
}

void run_context_data_case(
    const seal::SEALContext::ContextData& context_data,
    const std::string& label) {
    if (!context_data.next_context_data())
        return;

    const std::size_t degree = context_data.parms().poly_modulus_degree();
    const auto moduli = coeff_moduli(context_data);
    const std::size_t tower_count = moduli.size();
    auto gpu_context =
        ckks_matrix::gpu::make_gpu_ckks_context_from_moduli(degree, moduli);

    std::vector<std::uint64_t> input(degree * tower_count);
    std::uint64_t state =
        0xfedcba9876543210ULL ^ static_cast<std::uint64_t>(degree + tower_count);
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        const std::uint64_t modulus = moduli[tower];
        for (std::size_t i = 0; i < degree; ++i)
            input[tower * degree + i] = next_random(state) % modulus;
    }

    auto seal_rescaled = input;
    context_data.rns_tool()->divide_and_round_q_last_ntt_inplace(
        seal::util::RNSIter(seal_rescaled.data(), degree),
        context_data.small_ntt_tables(),
        seal::MemoryManager::GetPool());
    seal_rescaled.resize(degree * (tower_count - 1));

    auto gpu_rescaled =
        ckks_matrix::gpu::gpu_rescale_ntt_poly_to_next(gpu_context, input);
    require_equal(seal_rescaled, gpu_rescaled, label);

    auto device_input = ckks_matrix::gpu::gpu_upload_rns_poly(gpu_context, input);
    auto device_output =
        ckks_matrix::gpu::gpu_rescale_ntt_poly_to_next_device(gpu_context, device_input);
    auto device_rescaled = ckks_matrix::gpu::gpu_download_rns_poly(device_output);
    require_equal(seal_rescaled, device_rescaled, label + "_device");
}

void run_case(std::size_t degree, const std::vector<int>& bit_sizes) {
    seal::EncryptionParameters parms(seal::scheme_type::ckks);
    parms.set_poly_modulus_degree(degree);
    parms.set_coeff_modulus(seal::CoeffModulus::Create(degree, bit_sizes));
    seal::SEALContext context(parms, true, seal::sec_level_type::none);

    std::size_t level = 0;
    for (auto data = context.key_context_data(); data; data = data->next_context_data()) {
        if (!data->next_context_data())
            break;
        run_context_data_case(
            *data,
            "rescale_ntt_N" + std::to_string(degree) +
                "_level" + std::to_string(level) +
                "_towers" + std::to_string(data->parms().coeff_modulus().size()));
        ++level;
    }
}

}  // namespace

int main() {
    try {
        run_case(4096, {40, 40, 40});
        run_case(8192, {60, 40, 40, 60});
        run_case(16384, {60, 40, 60, 40, 60, 60});
        std::cout << "GPU NTT rescale compatibility checks passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "GPU NTT rescale compatibility check failed: "
                  << ex.what() << '\n';
        return 1;
    }
}
