#pragma once

#include "gpu_ckks_core.hpp"
#include "gpu_ckks_context.hpp"
#include "gpu_mlwe_pipeline.hpp"
#include "native_gpu_ckks_backend.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace transformer_ckks::runtime {

inline std::uint64_t no_seal_splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline ckks_matrix::GpuBackendParmsId make_no_seal_parms_id(
    std::size_t poly_modulus_degree,
    const std::vector<std::uint64_t>& coeff_moduli) {
    std::uint64_t state =
        0x484950504f4e534cULL ^ static_cast<std::uint64_t>(poly_modulus_degree);
    for (const std::uint64_t modulus : coeff_moduli) {
        state ^= modulus + 0x9e3779b97f4a7c15ULL + (state << 6U) + (state >> 2U);
    }

    ckks_matrix::GpuBackendParmsId parms_id{};
    for (std::uint64_t& word : parms_id) {
        word = no_seal_splitmix64(state);
    }
    return parms_id;
}

inline std::uint64_t no_seal_signed_to_mod(
    int value,
    std::uint64_t modulus) {
    if (value >= 0) {
        return static_cast<std::uint64_t>(value) % modulus;
    }
    const std::uint64_t magnitude =
        static_cast<std::uint64_t>(-static_cast<std::int64_t>(value)) %
        modulus;
    return magnitude == 0 ? 0 : modulus - magnitude;
}

inline std::vector<int> make_no_seal_secret_values(
    std::size_t poly_modulus_degree,
    std::uint64_t seed) {
    std::vector<int> secret(poly_modulus_degree, 0);
    for (std::size_t i = 0; i < poly_modulus_degree; ++i) {
        const std::uint64_t sample = no_seal_splitmix64(seed) % 3ULL;
        secret[i] = static_cast<int>(sample) - 1;
    }
    return secret;
}

inline std::vector<ckks_matrix::NativeGpuCkksLevelSpec>
make_no_seal_native_level_specs(
    std::size_t poly_modulus_degree,
    const std::vector<int>& coeff_modulus_bits) {
    if (poly_modulus_degree == 0 || coeff_modulus_bits.empty()) {
        throw std::invalid_argument(
            "no-SEAL native CKKS runtime needs a non-empty modulus chain");
    }

    const ckks_matrix::gpu::GpuCkksContext full_context =
        ckks_matrix::gpu::make_gpu_ckks_context(
            poly_modulus_degree, coeff_modulus_bits);
    if (full_context.coeff_moduli.empty()) {
        throw std::invalid_argument(
            "no-SEAL native CKKS runtime produced an empty modulus chain");
    }

    std::vector<ckks_matrix::NativeGpuCkksLevelSpec> levels;
    levels.reserve(full_context.coeff_moduli.size());
    for (std::size_t tower_count = full_context.coeff_moduli.size();
         tower_count > 0; --tower_count) {
        std::vector<std::uint64_t> moduli(
            full_context.coeff_moduli.begin(),
            full_context.coeff_moduli.begin() +
                static_cast<std::ptrdiff_t>(tower_count));
        ckks_matrix::NativeGpuCkksLevelSpec level;
        level.parms_id = make_no_seal_parms_id(poly_modulus_degree, moduli);
        level.poly_modulus_degree = poly_modulus_degree;
        level.coeff_moduli = std::move(moduli);
        level.chain_index = tower_count - 1;
        level.slot_generator = 3;
        levels.push_back(std::move(level));
    }
    return levels;
}

inline void install_no_seal_secret_key(
    ckks_matrix::NativeGpuCkksBackend& backend,
    const std::vector<ckks_matrix::NativeGpuCkksLevelSpec>& levels,
    const std::vector<int>& secret_values) {
    for (const auto& level : levels) {
        if (secret_values.size() != level.poly_modulus_degree) {
            throw std::invalid_argument("no-SEAL secret key degree mismatch");
        }
        std::vector<std::uint64_t> secret_ntt(
            level.poly_modulus_degree * level.coeff_moduli.size(), 0);
        for (std::size_t tower = 0; tower < level.coeff_moduli.size();
             ++tower) {
            const std::uint64_t modulus = level.coeff_moduli[tower];
            const std::size_t base = tower * level.poly_modulus_degree;
            for (std::size_t coeff = 0; coeff < level.poly_modulus_degree;
                 ++coeff) {
                secret_ntt[base + coeff] =
                    no_seal_signed_to_mod(secret_values[coeff], modulus);
            }
        }
        ckks_matrix::gpu::gpu_forward_seal_ntt_inplace(
            backend.gpu_context(level.parms_id), secret_ntt);
        backend.set_secret_key_ntt(level.parms_id, std::move(secret_ntt));
    }
}

inline ckks_matrix::NativeGpuCkksBackend
make_no_seal_native_gpu_backend_from_secret(
    std::size_t poly_modulus_degree,
    const std::vector<int>& coeff_modulus_bits,
    const std::vector<int>& secret_values) {
    if (secret_values.size() != poly_modulus_degree) {
        throw std::invalid_argument("no-SEAL native secret key degree mismatch");
    }
    std::vector<ckks_matrix::NativeGpuCkksLevelSpec> levels =
        make_no_seal_native_level_specs(
            poly_modulus_degree, coeff_modulus_bits);
    const ckks_matrix::GpuBackendParmsId first_parms_id =
        levels.front().parms_id;
    ckks_matrix::NativeGpuCkksBackend backend(levels, first_parms_id);
    install_no_seal_secret_key(backend, levels, secret_values);
    return backend;
}

inline ckks_matrix::NativeGpuCkksBackend make_no_seal_native_gpu_backend(
    std::size_t poly_modulus_degree,
    const std::vector<int>& coeff_modulus_bits,
    std::uint64_t secret_seed) {
    return make_no_seal_native_gpu_backend_from_secret(
        poly_modulus_degree, coeff_modulus_bits,
        make_no_seal_secret_values(poly_modulus_degree, secret_seed));
}

using NoSealRnsPoly = std::vector<std::uint64_t>;

inline NoSealRnsPoly encode_no_seal_signed_values(
    const ckks_matrix::gpu::GpuCkksContext& context,
    const std::vector<int>& values) {
    if (values.size() != context.poly_modulus_degree) {
        throw std::invalid_argument("no-SEAL keygen signed vector degree mismatch");
    }
    NoSealRnsPoly poly(context.rns_word_count(), 0);
    for (std::size_t tower = 0; tower < context.coeff_moduli.size();
         ++tower) {
        const std::uint64_t modulus = context.coeff_moduli[tower];
        const std::size_t base = tower * context.poly_modulus_degree;
        for (std::size_t i = 0; i < context.poly_modulus_degree; ++i) {
            poly[base + i] = no_seal_signed_to_mod(values[i], modulus);
        }
    }
    return poly;
}

inline NoSealRnsPoly make_no_seal_random_ntt_poly(
    const ckks_matrix::gpu::GpuCkksContext& context,
    std::uint64_t seed) {
    NoSealRnsPoly poly(context.rns_word_count(), 0);
    for (std::size_t tower = 0; tower < context.coeff_moduli.size();
         ++tower) {
        const std::uint64_t modulus = context.coeff_moduli[tower];
        const std::size_t base = tower * context.poly_modulus_degree;
        for (std::size_t i = 0; i < context.poly_modulus_degree; ++i) {
            poly[base + i] = no_seal_splitmix64(seed) % modulus;
        }
    }
    return poly;
}

inline ckks_matrix::gpu::GpuCkksContext make_no_seal_keyswitch_context(
    const ckks_matrix::gpu::GpuCkksContext& current_context) {
    std::vector<int> bits = current_context.coeff_modulus_bits;
    if (bits.empty()) {
        bits.reserve(current_context.coeff_moduli.size() + 1);
        for (const std::uint64_t modulus : current_context.coeff_moduli) {
            int bit_count = 0;
            std::uint64_t value = modulus;
            while (value != 0) {
                ++bit_count;
                value >>= 1U;
            }
            bits.push_back(bit_count);
        }
    }
    if (bits.empty()) {
        throw std::invalid_argument(
            "no-SEAL key-switch context needs a non-empty modulus chain");
    }
    const int extra_modulus_bits = bits.back();
    ckks_matrix::gpu::GpuCkksContext key_context =
        ckks_matrix::gpu::make_gpu_ckks_context_extend_moduli(
            current_context.poly_modulus_degree,
            current_context.coeff_moduli,
            bits,
            extra_modulus_bits);
    if (key_context.coeff_moduli.size() !=
        current_context.coeff_moduli.size() + 1) {
        throw std::runtime_error("no-SEAL key-switch context shape mismatch");
    }
    for (std::size_t i = 0; i < current_context.coeff_moduli.size(); ++i) {
        if (key_context.coeff_moduli[i] != current_context.coeff_moduli[i]) {
            throw std::runtime_error(
                "no-SEAL key-switch context prefix changed");
        }
    }
    return key_context;
}

inline ckks_matrix::ChameleonGpuModPackSwitchingKey
make_no_seal_development_switch_key(
    const ckks_matrix::gpu::GpuCkksContext& current_context,
    const ckks_matrix::gpu::GpuCkksContext& key_context,
    const NoSealRnsPoly& old_key_ntt,
    const NoSealRnsPoly& new_key_ntt,
    std::uint64_t seed) {
    const std::size_t degree = current_context.poly_modulus_degree;
    const std::size_t decomp_modulus_size =
        current_context.coeff_moduli.size();
    const std::size_t rns_modulus_size = decomp_modulus_size + 1;
    constexpr std::size_t key_component_count = 2;
    if (key_context.poly_modulus_degree != degree ||
        key_context.coeff_moduli.size() != rns_modulus_size) {
        throw std::invalid_argument("invalid no-SEAL switch key context");
    }
    if (old_key_ntt.size() != key_context.rns_word_count() ||
        new_key_ntt.size() != key_context.rns_word_count()) {
        throw std::invalid_argument("invalid no-SEAL switch key polynomial");
    }

    ckks_matrix::ChameleonGpuModPackSwitchingKey key;
    key.key_context = key_context;
    key.switch_context = key_context;
    key.switch_component_count = 1;
    key.key_component_count = key_component_count;
    key.flattened_key_ntt.resize(
        decomp_modulus_size * key_component_count *
        rns_modulus_size * degree);

    const std::uint64_t special_prime = key_context.coeff_moduli.back();
    for (std::size_t j = 0; j < decomp_modulus_size; ++j) {
        NoSealRnsPoly c1 = make_no_seal_random_ntt_poly(
            key_context, seed ^ (0xA5A50000ULL + 0x1009ULL * j));
        NoSealRnsPoly c0(key_context.rns_word_count(), 0);
        for (std::size_t tower = 0; tower < rns_modulus_size; ++tower) {
            const std::uint64_t modulus = key_context.coeff_moduli[tower];
            const std::size_t base = tower * degree;
            for (std::size_t i = 0; i < degree; ++i) {
                c0[base + i] = ckks_matrix::gpu::sub_mod_u64(
                    0,
                    ckks_matrix::gpu::multiply_mod_u64(
                        c1[base + i], old_key_ntt[base + i], modulus),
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
                    factor, new_key_ntt[base + i], modulus),
                modulus);
        }

        for (std::size_t component = 0; component < key_component_count;
             ++component) {
            const NoSealRnsPoly& src = component == 0 ? c0 : c1;
            for (std::size_t tower = 0; tower < rns_modulus_size; ++tower) {
                const std::size_t src_base = tower * degree;
                const std::size_t dst_base =
                    ((j * key_component_count + component) *
                         rns_modulus_size +
                     tower) *
                    degree;
                std::copy(
                    src.begin() + static_cast<std::ptrdiff_t>(src_base),
                    src.begin() +
                        static_cast<std::ptrdiff_t>(src_base + degree),
                    key.flattened_key_ntt.begin() +
                        static_cast<std::ptrdiff_t>(dst_base));
            }
        }
    }
    return key;
}

inline std::vector<ckks_matrix::ChameleonGpuModPackSwitchingKey>
make_no_seal_modpack_switching_keys(
    const ckks_matrix::GpuCkksBackend& backend,
    std::size_t rows_per_ciphertext,
    const std::vector<int>& secret_values,
    std::uint64_t key_seed) {
    if (rows_per_ciphertext == 0) {
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");
    }
    const ckks_matrix::GpuBackendParmsId current_parms_id =
        backend.next_parms_id(backend.first_parms_id());
    const auto& current_context = backend.gpu_context(current_parms_id);
    if (current_context.poly_modulus_degree % rows_per_ciphertext != 0) {
        throw std::invalid_argument(
            "rows_per_ciphertext must divide no-SEAL key degree");
    }
    if (secret_values.size() != current_context.poly_modulus_degree) {
        throw std::invalid_argument("no-SEAL ModPack secret degree mismatch");
    }
    const ckks_matrix::gpu::GpuCkksContext key_context =
        make_no_seal_keyswitch_context(current_context);
    NoSealRnsPoly secret_key_ntt =
        encode_no_seal_signed_values(key_context, secret_values);
    ckks_matrix::gpu::gpu_forward_seal_ntt_inplace(
        key_context, secret_key_ntt);

    const std::size_t small_dim =
        current_context.poly_modulus_degree / rows_per_ciphertext;
    std::vector<ckks_matrix::ChameleonGpuModPackSwitchingKey> keys;
    keys.reserve(rows_per_ciphertext);
    for (std::size_t component = 0; component < rows_per_ciphertext;
         ++component) {
        NoSealRnsPoly component_key_coeff(key_context.rns_word_count(), 0);
        for (std::size_t tower = 0; tower < key_context.coeff_moduli.size();
             ++tower) {
            const std::uint64_t modulus = key_context.coeff_moduli[tower];
            const std::size_t base = tower * key_context.poly_modulus_degree;
            for (std::size_t h = 0; h < small_dim; ++h) {
                const std::size_t dst = h * rows_per_ciphertext;
                const std::size_t src = dst + component;
                component_key_coeff[base + dst] =
                    no_seal_signed_to_mod(secret_values[src], modulus);
            }
        }
        ckks_matrix::gpu::gpu_forward_seal_ntt_inplace(
            key_context, component_key_coeff);
        keys.push_back(make_no_seal_development_switch_key(
            current_context, key_context, secret_key_ntt,
            component_key_coeff,
            key_seed ^ (0x4d5041434b455900ULL + component)));
    }
    ckks_matrix::preload_gpu_modpack_switching_keys(
        keys, rows_per_ciphertext);
    return keys;
}

inline std::vector<ckks_matrix::ChameleonGpuModPackSwitchingKey>
make_no_seal_development_modpack_switching_keys(
    const ckks_matrix::GpuCkksBackend& backend,
    std::size_t rows_per_ciphertext,
    std::uint64_t secret_seed,
    std::uint64_t key_seed) {
    const ckks_matrix::GpuBackendParmsId current_parms_id =
        backend.next_parms_id(backend.first_parms_id());
    const auto& current_context = backend.gpu_context(current_parms_id);
    return make_no_seal_modpack_switching_keys(
        backend, rows_per_ciphertext,
        make_no_seal_secret_values(
            current_context.poly_modulus_degree, secret_seed),
        key_seed);
}

inline NoSealRnsPoly square_no_seal_ntt_key(
    const ckks_matrix::gpu::GpuCkksContext& context,
    const NoSealRnsPoly& key_ntt) {
    if (key_ntt.size() != context.rns_word_count()) {
        throw std::invalid_argument("no-SEAL RLWE key square shape mismatch");
    }
    NoSealRnsPoly squared(context.rns_word_count(), 0);
    for (std::size_t tower = 0; tower < context.coeff_moduli.size(); ++tower) {
        const std::uint64_t modulus = context.coeff_moduli[tower];
        const std::size_t base = tower * context.poly_modulus_degree;
        for (std::size_t i = 0; i < context.poly_modulus_degree; ++i) {
            squared[base + i] = ckks_matrix::gpu::multiply_mod_u64(
                key_ntt[base + i], key_ntt[base + i], modulus);
        }
    }
    return squared;
}

inline std::vector<int> apply_no_seal_secret_galois(
    const std::vector<int>& secret_values,
    std::uint32_t galois_elt) {
    const std::size_t degree = secret_values.size();
    if (degree == 0 || (degree & (degree - 1)) != 0 ||
        (galois_elt & 1U) == 0) {
        throw std::invalid_argument("invalid no-SEAL RLWE Galois key input");
    }
    const std::uint64_t two_degree = 2ULL * degree;
    if (static_cast<std::uint64_t>(galois_elt) >= two_degree) {
        throw std::invalid_argument("no-SEAL RLWE Galois element out of range");
    }

    std::vector<int> transformed(degree, 0);
    for (std::size_t i = 0; i < degree; ++i) {
        const int coeff = secret_values[i];
        if (coeff == 0) {
            continue;
        }
        const std::uint64_t exponent =
            (static_cast<std::uint64_t>(i) *
             static_cast<std::uint64_t>(galois_elt)) %
            two_degree;
        const std::size_t dst = static_cast<std::size_t>(exponent % degree);
        transformed[dst] += exponent >= degree ? -coeff : coeff;
    }
    return transformed;
}

inline ckks_matrix::GpuRlweEvaluationKeys
make_no_seal_rlwe_evaluation_keys(
    const ckks_matrix::GpuCkksBackend& backend,
    const std::vector<std::uint32_t>& galois_elts,
    const std::vector<int>& secret_values,
    std::uint64_t key_seed) {
    const ckks_matrix::GpuBackendParmsId first_parms_id =
        backend.first_parms_id();
    const auto& first_context = backend.gpu_context(first_parms_id);
    if (secret_values.size() != first_context.poly_modulus_degree) {
        throw std::invalid_argument(
            "no-SEAL RLWE evaluation secret degree mismatch");
    }

    ckks_matrix::GpuRlweEvaluationKeys keys;
    ckks_matrix::GpuBackendParmsId current_parms_id = first_parms_id;
    while (true) {
        const auto& current_context = backend.gpu_context(current_parms_id);
        const ckks_matrix::gpu::GpuCkksContext key_context =
            make_no_seal_keyswitch_context(current_context);

        NoSealRnsPoly secret_key_ntt =
            encode_no_seal_signed_values(key_context, secret_values);
        ckks_matrix::gpu::gpu_forward_seal_ntt_inplace(
            key_context, secret_key_ntt);

        keys.relin_keys.emplace(
            current_parms_id,
            make_no_seal_development_switch_key(
                current_context, key_context, secret_key_ntt,
                square_no_seal_ntt_key(key_context, secret_key_ntt),
                key_seed ^ 0x52454c494e4b4559ULL ^
                    static_cast<std::uint64_t>(
                        current_context.coeff_moduli.size())));

        for (const std::uint32_t galois_elt : galois_elts) {
            NoSealRnsPoly galois_secret_ntt =
                encode_no_seal_signed_values(
                    key_context,
                    apply_no_seal_secret_galois(secret_values, galois_elt));
            ckks_matrix::gpu::gpu_forward_seal_ntt_inplace(
                key_context, galois_secret_ntt);
            keys.galois_keys.emplace(
                std::make_pair(current_parms_id, galois_elt),
                make_no_seal_development_switch_key(
                    current_context, key_context, secret_key_ntt,
                    galois_secret_ntt,
                    key_seed ^ (0x47414c4b45590000ULL +
                                static_cast<std::uint64_t>(galois_elt)) ^
                        static_cast<std::uint64_t>(
                            current_context.coeff_moduli.size())));
        }

        try {
            current_parms_id = backend.next_parms_id(current_parms_id);
        } catch (const std::exception&) {
            break;
        }
    }
    return keys;
}

inline ckks_matrix::GpuRlweEvaluationKeys
make_no_seal_development_rlwe_evaluation_keys(
    const ckks_matrix::GpuCkksBackend& backend,
    const std::vector<std::uint32_t>& galois_elts,
    std::uint64_t secret_seed,
    std::uint64_t key_seed) {
    const ckks_matrix::GpuBackendParmsId first_parms_id =
        backend.first_parms_id();
    const auto& first_context = backend.gpu_context(first_parms_id);
    return make_no_seal_rlwe_evaluation_keys(
        backend, galois_elts,
        make_no_seal_secret_values(
            first_context.poly_modulus_degree, secret_seed),
        key_seed);
}

}  // namespace transformer_ckks::runtime
