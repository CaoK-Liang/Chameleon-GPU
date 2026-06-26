#include "gpu_ckks_context.hpp"
#include "gpu_ckks_core.hpp"
#include "seal_low_level.hpp"

#include <seal/seal.h>
#include <seal/util/iterator.h>
#include <seal/util/ntt.h>

#include <algorithm>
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

std::vector<std::uint64_t> coeff_moduli(const seal::SEALContext::ContextData& data) {
    std::vector<std::uint64_t> moduli;
    for (const auto& modulus : data.parms().coeff_modulus())
        moduli.push_back(modulus.value());
    return moduli;
}

ckks_matrix::gpu::GpuCkksContext gpu_context_from_data(
    const seal::SEALContext::ContextData& data) {
    return ckks_matrix::gpu::make_gpu_ckks_context_from_moduli(
        data.parms().poly_modulus_degree(), coeff_moduli(data));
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

std::vector<std::uint64_t> flatten_key_for_stage1(
    const ckks_matrix::ModPackSwitchingKey& key,
    const seal::SEALContext::ContextData& current_data,
    const seal::SEALContext::ContextData& key_data,
    std::size_t& key_component_count) {
    const std::size_t degree = current_data.parms().poly_modulus_degree();
    const std::size_t decomp_modulus_size = current_data.parms().coeff_modulus().size();
    const std::size_t rns_modulus_size = decomp_modulus_size + 1;
    const std::size_t key_modulus_size = key_data.parms().coeff_modulus().size();
    const auto& key_vector = key.data()[0];
    key_component_count = key_vector[0].data().size();

    std::vector<std::uint64_t> flattened(
        decomp_modulus_size * key_component_count * rns_modulus_size * degree);
    for (std::size_t j = 0; j < decomp_modulus_size; ++j) {
        const auto& public_key_ct = key_vector[j].data();
        for (std::size_t component = 0; component < key_component_count; ++component) {
            for (std::size_t tower = 0; tower < rns_modulus_size; ++tower) {
                const std::size_t key_index =
                    tower == decomp_modulus_size ? key_modulus_size - 1 : tower;
                const std::uint64_t* src =
                    public_key_ct.data(component) + key_index * degree;
                const std::size_t dst_base =
                    ((j * key_component_count + component) * rns_modulus_size + tower) *
                    degree;
                std::copy(src, src + degree, flattened.begin() + static_cast<std::ptrdiff_t>(dst_base));
            }
        }
    }
    return flattened;
}

std::vector<std::uint64_t> cpu_keyswitch_stage1_reference(
    const seal::SEALContext::ContextData& current_data,
    const seal::SEALContext::ContextData& key_data,
    const std::vector<std::uint64_t>& target_ntt,
    const std::vector<std::uint64_t>& flattened_key,
    std::size_t key_component_count) {
    const std::size_t degree = current_data.parms().poly_modulus_degree();
    const auto current_moduli = coeff_moduli(current_data);
    const auto key_moduli = coeff_moduli(key_data);
    const std::size_t decomp_modulus_size = current_moduli.size();
    const std::size_t rns_modulus_size = decomp_modulus_size + 1;

    std::vector<std::uint64_t> target_coeff(target_ntt);
    seal::util::inverse_ntt_negacyclic_harvey(
        seal::util::RNSIter(target_coeff.data(), degree),
        decomp_modulus_size,
        current_data.small_ntt_tables());

    std::vector<std::uint64_t> output(
        key_component_count * rns_modulus_size * degree, 0);
    std::vector<std::uint64_t> operand(degree);
    for (std::size_t tower = 0; tower < rns_modulus_size; ++tower) {
        const std::size_t key_index =
            tower == decomp_modulus_size ? key_moduli.size() - 1 : tower;
        const std::uint64_t modulus = key_moduli[key_index];
        for (std::size_t j = 0; j < decomp_modulus_size; ++j) {
            if (tower == j) {
                std::copy(
                    target_ntt.begin() + static_cast<std::ptrdiff_t>(j * degree),
                    target_ntt.begin() + static_cast<std::ptrdiff_t>((j + 1) * degree),
                    operand.begin());
            } else {
                for (std::size_t i = 0; i < degree; ++i) {
                    std::uint64_t value = target_coeff[j * degree + i];
                    if (current_moduli[j] > modulus)
                        value %= modulus;
                    operand[i] = value;
                }
                seal::util::ntt_negacyclic_harvey(
                    seal::util::CoeffIter(operand.data()),
                    key_data.small_ntt_tables()[key_index]);
            }

            for (std::size_t component = 0; component < key_component_count; ++component) {
                const std::size_t key_base =
                    ((j * key_component_count + component) * rns_modulus_size + tower) *
                    degree;
                const std::size_t out_base =
                    (component * rns_modulus_size + tower) * degree;
                for (std::size_t i = 0; i < degree; ++i) {
                    const auto product =
                        static_cast<unsigned __int128>(operand[i]) *
                        flattened_key[key_base + i];
                    const auto sum =
                        (static_cast<unsigned __int128>(output[out_base + i]) +
                         product) %
                        modulus;
                    output[out_base + i] = static_cast<std::uint64_t>(sum);
                }
            }
        }
    }
    return output;
}

std::vector<std::uint64_t> cpu_keyswitch_stage2_reference(
    const seal::SEALContext::ContextData& current_data,
    const seal::SEALContext::ContextData& key_data,
    const std::vector<std::uint64_t>& stage1_product,
    const std::vector<std::uint64_t>& accumulator_ntt,
    std::size_t key_component_count) {
    const std::size_t degree = current_data.parms().poly_modulus_degree();
    const auto current_moduli = coeff_moduli(current_data);
    const auto key_moduli = coeff_moduli(key_data);
    const std::size_t decomp_modulus_size = current_moduli.size();
    const std::size_t rns_modulus_size = decomp_modulus_size + 1;
    const std::uint64_t special_modulus = key_moduli.back();
    const std::uint64_t special_half = special_modulus >> 1U;

    std::vector<std::uint64_t> output(accumulator_ntt);
    std::vector<std::uint64_t> special_coeff(degree);
    std::vector<std::uint64_t> correction(degree);
    for (std::size_t component = 0; component < key_component_count; ++component) {
        const std::size_t component_stage1_base = component * rns_modulus_size * degree;
        const std::size_t component_output_base = component * decomp_modulus_size * degree;
        std::copy(
            stage1_product.begin() +
                static_cast<std::ptrdiff_t>(component_stage1_base + decomp_modulus_size * degree),
            stage1_product.begin() +
                static_cast<std::ptrdiff_t>(component_stage1_base + (decomp_modulus_size + 1) * degree),
            special_coeff.begin());
        seal::util::inverse_ntt_negacyclic_harvey(
            seal::util::CoeffIter(special_coeff.data()),
            key_data.small_ntt_tables()[key_moduli.size() - 1]);
        for (auto& value : special_coeff)
            value = (value + special_half) % special_modulus;

        for (std::size_t tower = 0; tower < decomp_modulus_size; ++tower) {
            const std::uint64_t modulus = current_moduli[tower];
            const std::uint64_t half_mod = special_half % modulus;
            for (std::size_t i = 0; i < degree; ++i) {
                std::uint64_t value = special_coeff[i];
                if (special_modulus > modulus)
                    value %= modulus;
                correction[i] = value >= half_mod ? value - half_mod : modulus - (half_mod - value);
            }
            seal::util::ntt_negacyclic_harvey(
                seal::util::CoeffIter(correction.data()),
                current_data.small_ntt_tables()[tower]);

            const std::uint64_t inv_special =
                ckks_matrix::gpu::pow_mod_u64(special_modulus % modulus, modulus - 2, modulus);
            const std::size_t stage1_base = component_stage1_base + tower * degree;
            const std::size_t output_base = component_output_base + tower * degree;
            for (std::size_t i = 0; i < degree; ++i) {
                const std::uint64_t product = stage1_product[stage1_base + i];
                const std::uint64_t diff =
                    product >= correction[i] ? product - correction[i] : modulus - (correction[i] - product);
                const std::uint64_t scaled =
                    ckks_matrix::gpu::multiply_mod_u64(diff, inv_special, modulus);
                output[output_base + i] =
                    ckks_matrix::gpu::add_mod_u64(output[output_base + i], scaled, modulus);
            }
        }
    }
    return output;
}

void run_case(std::size_t degree, const std::vector<int>& bit_sizes) {
    seal::EncryptionParameters parms(seal::scheme_type::ckks);
    parms.set_poly_modulus_degree(degree);
    parms.set_coeff_modulus(seal::CoeffModulus::Create(degree, bit_sizes));
    seal::SEALContext context(parms, true, seal::sec_level_type::none);

    seal::KeyGenerator keygen(context);
    const auto secret_key = keygen.secret_key();
    const std::size_t rows_per_ciphertext = 2;
    auto modpack_keys =
        ckks_matrix::create_mod_pack_switching_keys(context, secret_key, rows_per_ciphertext);

    auto current_data = context.first_context_data();
    auto key_data = context.key_context_data();
    if (!current_data || !key_data)
        throw std::runtime_error("failed to create SEAL context data");

    const auto current_moduli = coeff_moduli(*current_data);
    const std::size_t decomp_modulus_size = current_moduli.size();
    std::vector<std::uint64_t> target_ntt(degree * decomp_modulus_size);
    std::uint64_t state = 0x0badf00d12345678ULL ^ static_cast<std::uint64_t>(degree);
    for (std::size_t tower = 0; tower < decomp_modulus_size; ++tower) {
        for (std::size_t i = 0; i < degree; ++i)
            target_ntt[tower * degree + i] = next_random(state) % current_moduli[tower];
    }

    std::size_t key_component_count = 0;
    auto flattened_key = flatten_key_for_stage1(
        modpack_keys[0], *current_data, *key_data, key_component_count);
    auto expected = cpu_keyswitch_stage1_reference(
        *current_data, *key_data, target_ntt, flattened_key, key_component_count);

    const auto current_gpu_context = gpu_context_from_data(*current_data);
    const auto key_gpu_context = gpu_context_from_data(*key_data);
    auto actual = ckks_matrix::gpu::gpu_keyswitch_stage1_accumulate(
        current_gpu_context, key_gpu_context, target_ntt, flattened_key, key_component_count);

    require_equal(
        expected,
        actual,
        "keyswitch_stage1_N" + std::to_string(degree) +
            "_current_towers" + std::to_string(decomp_modulus_size));

    const std::size_t current_words = degree * decomp_modulus_size;
    std::vector<std::uint64_t> accumulator(key_component_count * current_words);
    for (std::size_t component = 0; component < key_component_count; ++component) {
        for (std::size_t tower = 0; tower < decomp_modulus_size; ++tower) {
            const std::uint64_t modulus = current_moduli[tower];
            const std::size_t base = component * current_words + tower * degree;
            for (std::size_t i = 0; i < degree; ++i)
                accumulator[base + i] = next_random(state) % modulus;
        }
    }

    auto expected_stage2 = cpu_keyswitch_stage2_reference(
        *current_data, *key_data, expected, accumulator, key_component_count);
    auto switch_moduli = current_moduli;
    switch_moduli.push_back(coeff_moduli(*key_data).back());
    auto switch_gpu_context =
        ckks_matrix::gpu::make_gpu_ckks_context_from_moduli(degree, switch_moduli);
    auto actual_stage2 = ckks_matrix::gpu::gpu_keyswitch_stage2_modswitch_accumulate(
        switch_gpu_context, current_gpu_context, actual, accumulator, key_component_count);
    require_equal(
        expected_stage2,
        actual_stage2,
        "keyswitch_stage2_N" + std::to_string(degree) +
            "_current_towers" + std::to_string(decomp_modulus_size));

    seal::Ciphertext seal_accumulator(context, current_data->parms_id(), key_component_count);
    seal_accumulator.resize(context, current_data->parms_id(), key_component_count);
    seal_accumulator.is_ntt_form() = true;
    seal_accumulator.scale() = 1.0;
    for (std::size_t component = 0; component < key_component_count; ++component) {
        std::copy(
            accumulator.begin() + static_cast<std::ptrdiff_t>(component * current_words),
            accumulator.begin() + static_cast<std::ptrdiff_t>((component + 1) * current_words),
            seal_accumulator.data(component));
    }
    seal::Evaluator evaluator(context);
    ckks_matrix::switch_key_component_ntt_inplace(
        evaluator, seal_accumulator, target_ntt.data(), modpack_keys[0]);
    std::vector<std::uint64_t> seal_output(key_component_count * current_words);
    for (std::size_t component = 0; component < key_component_count; ++component) {
        std::copy(
            seal_accumulator.data(component),
            seal_accumulator.data(component) + current_words,
            seal_output.begin() + static_cast<std::ptrdiff_t>(component * current_words));
    }
    require_equal(
        seal_output,
        actual_stage2,
        "keyswitch_stage1_stage2_vs_seal_N" + std::to_string(degree) +
            "_current_towers" + std::to_string(decomp_modulus_size));
}

}  // namespace

int main() {
    try {
        run_case(4096, {40, 40, 40});
        run_case(8192, {60, 40, 40, 60});
        std::cout << "GPU key-switch stage checks passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "GPU key-switch stage1 check failed: " << ex.what() << '\n';
        return 1;
    }
}
