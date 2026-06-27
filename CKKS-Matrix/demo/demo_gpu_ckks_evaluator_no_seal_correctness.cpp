#include "gpu_ckks_context.hpp"
#include "gpu_ckks_core.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ckks_matrix::gpu::GpuCkksContext;
using ckks_matrix::gpu::GpuDeviceRlweCiphertext;
using ckks_matrix::gpu::GpuRlweSwitchKey;
using RnsPoly = std::vector<std::uint64_t>;
using RlweComponents = std::vector<RnsPoly>;

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

RnsPoly make_small_message(const GpuCkksContext& context, std::uint64_t seed) {
    RnsPoly poly(context.rns_word_count(), 0);
    std::vector<int> values(context.poly_modulus_degree, 0);
    for (std::size_t i = 0; i < context.poly_modulus_degree; ++i) {
        values[i] = static_cast<int>(splitmix64(seed) % 17U) - 8;
    }
    for (std::size_t tower = 0; tower < context.coeff_moduli.size(); ++tower) {
        const std::uint64_t modulus = context.coeff_moduli[tower];
        const std::size_t base = tower * context.poly_modulus_degree;
        for (std::size_t i = 0; i < context.poly_modulus_degree; ++i) {
            const int value = values[i];
            if (value >= 0) {
                poly[base + i] = static_cast<std::uint64_t>(value);
            } else {
                poly[base + i] = modulus - static_cast<std::uint64_t>(-value);
            }
        }
    }
    return poly;
}

int bit_count_u64(std::uint64_t value) {
    int bits = 0;
    while (value != 0) {
        ++bits;
        value >>= 1U;
    }
    return bits;
}

std::vector<std::int64_t> decode_small_signed_values(
    const GpuCkksContext& context,
    const RnsPoly& poly) {
    std::vector<std::int64_t> values(context.poly_modulus_degree, 0);
    const std::uint64_t modulus = context.coeff_moduli.front();
    for (std::size_t i = 0; i < context.poly_modulus_degree; ++i) {
        const std::uint64_t residue = poly[i];
        if (residue > modulus / 2) {
            values[i] = -static_cast<std::int64_t>(modulus - residue);
        } else {
            values[i] = static_cast<std::int64_t>(residue);
        }
    }
    return values;
}

RnsPoly encode_signed_values(
    const GpuCkksContext& context,
    const std::vector<std::int64_t>& values) {
    if (values.size() != context.poly_modulus_degree) {
        throw std::invalid_argument("signed value vector has wrong size");
    }
    RnsPoly poly(context.rns_word_count(), 0);
    for (std::size_t tower = 0; tower < context.coeff_moduli.size(); ++tower) {
        const std::uint64_t modulus = context.coeff_moduli[tower];
        const std::size_t base = tower * context.poly_modulus_degree;
        for (std::size_t i = 0; i < context.poly_modulus_degree; ++i) {
            const std::int64_t value = values[i];
            if (value >= 0) {
                poly[base + i] = static_cast<std::uint64_t>(value) % modulus;
            } else {
                poly[base + i] =
                    modulus - (static_cast<std::uint64_t>(-value) % modulus);
                if (poly[base + i] == modulus) {
                    poly[base + i] = 0;
                }
            }
        }
    }
    return poly;
}

RnsPoly make_random_ntt_poly(
    const GpuCkksContext& context,
    std::uint64_t seed) {
    RnsPoly poly(context.rns_word_count(), 0);
    for (std::size_t tower = 0; tower < context.coeff_moduli.size(); ++tower) {
        const std::uint64_t modulus = context.coeff_moduli[tower];
        const std::size_t base = tower * context.poly_modulus_degree;
        for (std::size_t i = 0; i < context.poly_modulus_degree; ++i) {
            poly[base + i] = splitmix64(seed) % modulus;
        }
    }
    return poly;
}

RnsPoly apply_galois_ntt_poly_host(
    const GpuCkksContext& context,
    const RnsPoly& poly_ntt,
    std::uint32_t galois_elt);

RnsPoly cpu_add(
    const GpuCkksContext& context,
    const RnsPoly& lhs,
    const RnsPoly& rhs) {
    RnsPoly out(lhs.size(), 0);
    for (std::size_t tower = 0; tower < context.coeff_moduli.size(); ++tower) {
        const std::uint64_t modulus = context.coeff_moduli[tower];
        const std::size_t base = tower * context.poly_modulus_degree;
        for (std::size_t i = 0; i < context.poly_modulus_degree; ++i) {
            out[base + i] = ckks_matrix::gpu::add_mod_u64(
                lhs[base + i], rhs[base + i], modulus);
        }
    }
    return out;
}

RnsPoly cpu_sub(
    const GpuCkksContext& context,
    const RnsPoly& lhs,
    const RnsPoly& rhs) {
    RnsPoly out(lhs.size(), 0);
    for (std::size_t tower = 0; tower < context.coeff_moduli.size(); ++tower) {
        const std::uint64_t modulus = context.coeff_moduli[tower];
        const std::size_t base = tower * context.poly_modulus_degree;
        for (std::size_t i = 0; i < context.poly_modulus_degree; ++i) {
            out[base + i] = ckks_matrix::gpu::sub_mod_u64(
                lhs[base + i], rhs[base + i], modulus);
        }
    }
    return out;
}

RnsPoly cpu_mul(
    const GpuCkksContext& context,
    const RnsPoly& lhs,
    const RnsPoly& rhs) {
    RnsPoly out(lhs.size(), 0);
    for (std::size_t tower = 0; tower < context.coeff_moduli.size(); ++tower) {
        const std::uint64_t modulus = context.coeff_moduli[tower];
        const std::size_t base = tower * context.poly_modulus_degree;
        for (std::size_t i = 0; i < context.poly_modulus_degree; ++i) {
            out[base + i] = ckks_matrix::gpu::multiply_mod_u64(
                lhs[base + i], rhs[base + i], modulus);
        }
    }
    return out;
}

RnsPoly to_ntt(const GpuCkksContext& context, RnsPoly poly) {
    ckks_matrix::gpu::gpu_forward_seal_ntt_inplace(context, poly);
    return poly;
}

RnsPoly to_coeff(const GpuCkksContext& context, RnsPoly poly_ntt) {
    ckks_matrix::gpu::gpu_inverse_seal_ntt_inplace(context, poly_ntt);
    return poly_ntt;
}

void require_equal(
    const char* name,
    const RnsPoly& actual,
    const RnsPoly& expected) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error(std::string(name) + " size mismatch");
    }
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            std::cerr << name << " mismatch at word=" << i
                      << ": actual=" << actual[i]
                      << ", expected=" << expected[i] << '\n';
            throw std::runtime_error(std::string(name) + " mismatch");
        }
    }
    std::cout << name << " ok, words=" << actual.size() << '\n';
}

void require_centered_error_bounded(
    const char* name,
    const GpuCkksContext& context,
    const RnsPoly& actual,
    const RnsPoly& expected,
    std::uint64_t bound) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error(std::string(name) + " size mismatch");
    }
    std::uint64_t max_error = 0;
    std::size_t max_word = 0;
    for (std::size_t tower = 0; tower < context.coeff_moduli.size(); ++tower) {
        const std::uint64_t modulus = context.coeff_moduli[tower];
        const std::size_t base = tower * context.poly_modulus_degree;
        for (std::size_t i = 0; i < context.poly_modulus_degree; ++i) {
            const std::size_t index = base + i;
            const std::uint64_t delta =
                actual[index] >= expected[index]
                    ? actual[index] - expected[index]
                    : expected[index] - actual[index];
            const std::uint64_t centered =
                std::min(delta, modulus - delta);
            if (centered > max_error) {
                max_error = centered;
                max_word = index;
            }
        }
    }
    if (max_error > bound) {
        std::cerr << name << " max centered error " << max_error
                  << " exceeds bound " << bound
                  << " at word=" << max_word << '\n';
        throw std::runtime_error(std::string(name) + " error bound exceeded");
    }
    std::cout << name << " ok, words=" << actual.size()
              << ", max_centered_error=" << max_error << '\n';
}

GpuDeviceRlweCiphertext encrypt_noiseless_ntt(
    const GpuCkksContext& context,
    const RnsPoly& message_coeff,
    const RnsPoly& secret_key_ntt,
    std::uint64_t seed) {
    const RnsPoly message_ntt = to_ntt(context, message_coeff);
    RnsPoly c1_ntt = make_random_ntt_poly(context, seed);
    RnsPoly c0_ntt = cpu_sub(context, message_ntt, cpu_mul(context, c1_ntt, secret_key_ntt));
    return ckks_matrix::gpu::gpu_upload_rlwe_ciphertext(
        context, RlweComponents{std::move(c0_ntt), std::move(c1_ntt)},
        true, 1.0);
}

GpuDeviceRlweCiphertext make_plaintext_only_ciphertext_ntt(
    const GpuCkksContext& context,
    const RnsPoly& message_coeff) {
    RnsPoly c0_ntt = to_ntt(context, message_coeff);
    RnsPoly c1_ntt(context.rns_word_count(), 0);
    return ckks_matrix::gpu::gpu_upload_rlwe_ciphertext(
        context, RlweComponents{std::move(c0_ntt), std::move(c1_ntt)},
        true, 1.0);
}

RnsPoly decrypt_size2_coeff(
    const GpuCkksContext& context,
    const GpuDeviceRlweCiphertext& ciphertext_ntt,
    const RnsPoly& secret_key_ntt) {
    auto d_secret = ckks_matrix::gpu::gpu_upload_rns_poly(
        context, secret_key_ntt);
    auto d_plain = ckks_matrix::gpu::gpu_decrypt_rlwe_ciphertext_to_coeff_poly(
        context, ciphertext_ntt, d_secret);
    return ckks_matrix::gpu::gpu_download_rns_poly(d_plain);
}

RnsPoly decrypt_size3_coeff_host(
    const GpuCkksContext& context,
    const GpuDeviceRlweCiphertext& ciphertext_ntt,
    const RnsPoly& secret_key_ntt) {
    if (ciphertext_ntt.component_count() != 3) {
        throw std::invalid_argument("size-3 decrypt expects exactly 3 components");
    }
    const auto components =
        ckks_matrix::gpu::gpu_download_rlwe_ciphertext(ciphertext_ntt);
    RnsPoly plain_ntt(context.rns_word_count(), 0);
    for (std::size_t tower = 0; tower < context.coeff_moduli.size(); ++tower) {
        const std::uint64_t modulus = context.coeff_moduli[tower];
        const std::size_t base = tower * context.poly_modulus_degree;
        for (std::size_t i = 0; i < context.poly_modulus_degree; ++i) {
            const std::size_t index = base + i;
            const std::uint64_t s = secret_key_ntt[index];
            const std::uint64_t s2 =
                ckks_matrix::gpu::multiply_mod_u64(s, s, modulus);
            std::uint64_t value = components[0][index];
            value = ckks_matrix::gpu::add_mod_u64(
                value,
                ckks_matrix::gpu::multiply_mod_u64(components[1][index], s, modulus),
                modulus);
            value = ckks_matrix::gpu::add_mod_u64(
                value,
                ckks_matrix::gpu::multiply_mod_u64(components[2][index], s2, modulus),
                modulus);
            plain_ntt[index] = value;
        }
    }
    return to_coeff(context, std::move(plain_ntt));
}

int log2_power_of_two(std::size_t value) {
    if (value == 0 || (value & (value - 1)) != 0) {
        throw std::invalid_argument("value must be a power of two");
    }
    int power = 0;
    while ((std::size_t{1} << power) < value) {
        ++power;
    }
    return power;
}

std::uint32_t reverse_bits_u32(std::uint32_t value, int bit_count) {
    std::uint32_t result = 0;
    for (int i = 0; i < bit_count; ++i) {
        result <<= 1;
        result |= value & 1U;
        value >>= 1;
    }
    return result;
}

std::vector<std::uint64_t> make_galois_ntt_permutation_table(
    std::size_t degree,
    std::uint32_t galois_elt) {
    if ((galois_elt & 1U) == 0) {
        throw std::invalid_argument("Galois element must be odd");
    }
    const int degree_power = log2_power_of_two(degree);
    if (static_cast<std::uint64_t>(galois_elt) >=
        (std::uint64_t{2} << degree_power)) {
        throw std::invalid_argument("Galois element out of range");
    }

    std::vector<std::uint64_t> table(degree);
    const std::uint32_t degree_minus_one =
        static_cast<std::uint32_t>(degree - 1);
    for (std::size_t i = degree; i < (degree << 1); ++i) {
        const std::uint32_t reversed = reverse_bits_u32(
            static_cast<std::uint32_t>(i), degree_power + 1);
        std::uint64_t index_raw =
            (static_cast<std::uint64_t>(galois_elt) *
             static_cast<std::uint64_t>(reversed)) >>
            1;
        index_raw &= degree_minus_one;
        table[i - degree] = reverse_bits_u32(
            static_cast<std::uint32_t>(index_raw), degree_power);
    }
    return table;
}

RnsPoly apply_galois_ntt_poly_host(
    const GpuCkksContext& context,
    const RnsPoly& poly_ntt,
    std::uint32_t galois_elt) {
    const std::vector<std::uint64_t> table =
        make_galois_ntt_permutation_table(
            context.poly_modulus_degree, galois_elt);
    RnsPoly out(poly_ntt.size(), 0);
    for (std::size_t tower = 0; tower < context.coeff_moduli.size(); ++tower) {
        const std::size_t base = tower * context.poly_modulus_degree;
        for (std::size_t i = 0; i < context.poly_modulus_degree; ++i) {
            out[base + i] = poly_ntt[base + table[i]];
        }
    }
    return out;
}

GpuCkksContext make_no_seal_key_context(const GpuCkksContext& context) {
    std::vector<int> bits = context.coeff_modulus_bits;
    if (bits.empty()) {
        bits.reserve(context.coeff_moduli.size() + 1);
        for (const std::uint64_t modulus : context.coeff_moduli) {
            bits.push_back(bit_count_u64(modulus));
        }
    }
    if (bits.empty()) {
        throw std::invalid_argument("cannot build key-switch context without moduli");
    }
    bits.push_back(bits.back());
    GpuCkksContext key_context =
        ckks_matrix::gpu::make_gpu_ckks_context(context.poly_modulus_degree, bits);
    if (key_context.coeff_moduli.size() != context.coeff_moduli.size() + 1) {
        throw std::runtime_error("key-switch context has wrong modulus count");
    }
    for (std::size_t i = 0; i < context.coeff_moduli.size(); ++i) {
        if (key_context.coeff_moduli[i] != context.coeff_moduli[i]) {
            throw std::runtime_error("key-switch context prefix moduli changed");
        }
    }
    return key_context;
}

GpuRlweSwitchKey make_noiseless_switch_key(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const RnsPoly& secret_key_ntt_key_context,
    const RnsPoly& new_key_ntt_key_context,
    std::uint64_t seed) {
    const std::size_t degree = current_context.poly_modulus_degree;
    const std::size_t decomp_modulus_size = current_context.coeff_moduli.size();
    const std::size_t rns_modulus_size = decomp_modulus_size + 1;
    constexpr std::size_t key_component_count = 2;
    if (key_context.poly_modulus_degree != degree ||
        key_context.coeff_moduli.size() != rns_modulus_size) {
        throw std::invalid_argument("invalid no-SEAL key-switch context shape");
    }
    if (secret_key_ntt_key_context.size() != key_context.rns_word_count() ||
        new_key_ntt_key_context.size() != key_context.rns_word_count()) {
        throw std::invalid_argument("invalid no-SEAL key-switch key polynomial shape");
    }

    GpuRlweSwitchKey key;
    key.key_context = key_context;
    key.switch_context = key_context;
    key.flattened_key_ntt.resize(
        decomp_modulus_size * key_component_count * rns_modulus_size * degree);

    const std::uint64_t special_prime = key_context.coeff_moduli.back();
    for (std::size_t j = 0; j < decomp_modulus_size; ++j) {
        RnsPoly c1 = make_random_ntt_poly(
            key_context, seed ^ (0xA5A50000ULL + 0x1009ULL * j));
        RnsPoly c0(key_context.rns_word_count(), 0);
        for (std::size_t tower = 0; tower < rns_modulus_size; ++tower) {
            const std::uint64_t modulus = key_context.coeff_moduli[tower];
            const std::size_t base = tower * degree;
            for (std::size_t i = 0; i < degree; ++i) {
                c0[base + i] = ckks_matrix::gpu::sub_mod_u64(
                    0,
                    ckks_matrix::gpu::multiply_mod_u64(
                        c1[base + i], secret_key_ntt_key_context[base + i],
                        modulus),
                    modulus);
            }
        }

        const std::uint64_t modulus = current_context.coeff_moduli[j];
        const std::uint64_t factor = special_prime % modulus;
        const std::size_t base = j * degree;
        for (std::size_t i = 0; i < degree; ++i) {
            c0[base + i] = ckks_matrix::gpu::add_mod_u64(
                c0[base + i],
                ckks_matrix::gpu::multiply_mod_u64(
                    factor, new_key_ntt_key_context[base + i], modulus),
                modulus);
        }

        for (std::size_t component = 0; component < key_component_count; ++component) {
            const RnsPoly& src = component == 0 ? c0 : c1;
            for (std::size_t tower = 0; tower < rns_modulus_size; ++tower) {
                const std::size_t src_base = tower * degree;
                const std::size_t dst_base =
                    ((j * key_component_count + component) * rns_modulus_size +
                     tower) *
                    degree;
                std::copy(
                    src.begin() + static_cast<std::ptrdiff_t>(src_base),
                    src.begin() + static_cast<std::ptrdiff_t>(src_base + degree),
                    key.flattened_key_ntt.begin() +
                        static_cast<std::ptrdiff_t>(dst_base));
            }
        }
    }
    return key;
}

GpuDeviceRlweCiphertext relinearize_no_seal(
    const GpuCkksContext& context,
    const GpuDeviceRlweCiphertext& ciphertext_ntt,
    const GpuRlweSwitchKey& relin_key) {
    return ckks_matrix::gpu::gpu_relinearize_rlwe_ciphertext_ntt(
        context, ciphertext_ntt, relin_key);
}

GpuDeviceRlweCiphertext apply_galois_no_seal(
    const GpuCkksContext& context,
    const GpuDeviceRlweCiphertext& ciphertext_ntt,
    std::uint32_t galois_elt,
    const GpuRlweSwitchKey& galois_key) {
    const auto permutation = ckks_matrix::gpu::gpu_upload_u64_buffer(
        make_galois_ntt_permutation_table(context.poly_modulus_degree, galois_elt));
    return ckks_matrix::gpu::gpu_apply_galois_ntt_rlwe_keyswitched(
        context, ciphertext_ntt, permutation, galois_key);
}

void run_no_seal_evaluator_case(const GpuCkksContext& context) {
    std::cout << "no-SEAL evaluator context N="
              << context.poly_modulus_degree
              << ", towers=" << context.coeff_moduli.size() << '\n';

    const RnsPoly secret_coeff = make_small_message(context, 0x5EED5001ULL);
    const RnsPoly secret_ntt = to_ntt(context, secret_coeff);
    const std::vector<std::int64_t> secret_values =
        decode_small_signed_values(context, secret_coeff);
    const GpuCkksContext key_context = make_no_seal_key_context(context);
    const RnsPoly secret_key_context_coeff =
        encode_signed_values(key_context, secret_values);
    const RnsPoly secret_key_context_ntt =
        to_ntt(key_context, secret_key_context_coeff);
    const RnsPoly secret_key_context_ntt_square =
        cpu_mul(key_context, secret_key_context_ntt, secret_key_context_ntt);
    const GpuRlweSwitchKey relin_key = make_noiseless_switch_key(
        context, key_context, secret_key_context_ntt,
        secret_key_context_ntt_square, 0x52454c494eULL);

    const RnsPoly message_a = make_small_message(context, 0xA11CE001ULL);
    const RnsPoly message_b = make_small_message(context, 0xB0B00001ULL);

    auto ct_a = encrypt_noiseless_ntt(
        context, message_a, secret_ntt, 0xC1A00001ULL);
    auto ct_b = encrypt_noiseless_ntt(
        context, message_b, secret_ntt, 0xC1B00001ULL);

    require_equal(
        "gpu_no_seal_encrypt_decrypt",
        decrypt_size2_coeff(context, ct_a, secret_ntt),
        message_a);

    auto ct_sum = ckks_matrix::gpu::gpu_clone_rlwe_ciphertext(ct_a);
    ckks_matrix::gpu::gpu_add_rlwe_ciphertext_inplace(context, ct_sum, ct_b);
    require_equal(
        "gpu_no_seal_add_decrypt",
        decrypt_size2_coeff(context, ct_sum, secret_ntt),
        cpu_add(context, message_a, message_b));

    auto ct_product = ckks_matrix::gpu::gpu_multiply_rlwe_ciphertexts_ntt(
        context, ct_a, ct_b);
    const RnsPoly expected_product = to_coeff(
        context, cpu_mul(context, to_ntt(context, message_a), to_ntt(context, message_b)));
    require_equal(
        "gpu_no_seal_mul_size3_decrypt",
        decrypt_size3_coeff_host(context, ct_product, secret_ntt),
        expected_product);
    auto ct_relinearized = relinearize_no_seal(context, ct_product, relin_key);
    require_centered_error_bounded(
        "gpu_no_seal_relinearize_decrypt",
        context,
        decrypt_size2_coeff(context, ct_relinearized, secret_ntt),
        expected_product,
        1024);

    auto ct_rescaled = ckks_matrix::gpu::gpu_rescale_rlwe_ciphertext_to_next(
        context, ct_product);
    const auto product_components =
        ckks_matrix::gpu::gpu_download_rlwe_ciphertext(ct_product);
    const auto rescaled_components =
        ckks_matrix::gpu::gpu_download_rlwe_ciphertext(ct_rescaled);
    for (std::size_t component = 0; component < product_components.size(); ++component) {
        auto d_component = ckks_matrix::gpu::gpu_upload_rns_poly(
            context, product_components[component]);
        auto d_expected = ckks_matrix::gpu::gpu_rescale_ntt_poly_to_next_device(
            context, d_component);
        require_equal(
            component == 0 ? "gpu_no_seal_rescale_c0" :
            component == 1 ? "gpu_no_seal_rescale_c1" :
                             "gpu_no_seal_rescale_c2",
            rescaled_components[component],
            ckks_matrix::gpu::gpu_download_rns_poly(d_expected));
    }

    const auto permutation = ckks_matrix::gpu::gpu_upload_u64_buffer(
        make_galois_ntt_permutation_table(context.poly_modulus_degree, 3));
    auto plaintext_only = make_plaintext_only_ciphertext_ntt(context, message_a);
    auto raw_galois = ckks_matrix::gpu::gpu_apply_galois_ntt_rlwe(
        plaintext_only, permutation);
    const RnsPoly expected_raw_galois = to_coeff(
        context, ckks_matrix::gpu::gpu_download_rlwe_ciphertext(raw_galois)[0]);
    require_equal(
        "gpu_no_seal_raw_galois_without_keys",
        decrypt_size2_coeff(context, raw_galois, secret_ntt),
        expected_raw_galois);
    const RnsPoly rotated_secret_key_context_ntt =
        apply_galois_ntt_poly_host(key_context, secret_key_context_ntt, 3);
    const GpuRlweSwitchKey galois_key = make_noiseless_switch_key(
        context, key_context, secret_key_context_ntt,
        rotated_secret_key_context_ntt, 0x47414c4f4953ULL);
    auto ct_rotated = apply_galois_no_seal(context, ct_a, 3, galois_key);
    require_centered_error_bounded(
        "gpu_no_seal_rotate_key_switch_decrypt",
        context,
        decrypt_size2_coeff(context, ct_rotated, secret_ntt),
        expected_raw_galois,
        1024);
}

}  // namespace

int main() {
    const auto small = ckks_matrix::gpu::make_gpu_ckks_context(16, {30, 31, 32});
    run_no_seal_evaluator_case(small);

    const auto linear = ckks_matrix::gpu::make_gpu_ckks_context(
        8192, {60, 40, 60});
    run_no_seal_evaluator_case(linear);

    std::cout << "GPU no-SEAL evaluator correctness checks passed.\n";
    return 0;
}
