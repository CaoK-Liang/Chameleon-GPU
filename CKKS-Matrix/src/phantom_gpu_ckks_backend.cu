#include "phantom_gpu_ckks_backend.hpp"

#include "gpu_ckks_core.hpp"
#include "phantom_ckks_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace ckks_matrix::phantom_runtime {
namespace {

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
}

GpuBackendParmsId make_phantom_backend_parms_id(
    std::size_t poly_modulus_degree,
    const std::vector<std::uint64_t>& coeff_moduli,
    std::size_t phantom_chain_index) {
    std::uint64_t state =
        0x5048414e544f4dULL ^ static_cast<std::uint64_t>(poly_modulus_degree);
    state ^= static_cast<std::uint64_t>(phantom_chain_index) *
             0x9e3779b97f4a7c15ULL;
    for (const std::uint64_t modulus : coeff_moduli) {
        state ^= modulus + 0x9e3779b97f4a7c15ULL + (state << 6U) +
                 (state >> 2U);
    }
    GpuBackendParmsId parms_id{};
    for (std::uint64_t& word : parms_id) {
        word = splitmix64(state);
    }
    return parms_id;
}

std::vector<NativeGpuCkksLevelSpec> make_levels_from_phantom(
    const PhantomContext& context) {
    const std::size_t first_index = context.get_first_index();
    const std::size_t total = context.total_parm_size();
    if (first_index >= total) {
        throw std::runtime_error("Phantom context has no data levels");
    }

    std::vector<NativeGpuCkksLevelSpec> levels;
    levels.reserve(total - first_index);
    for (std::size_t index = first_index; index < total; ++index) {
        const auto& context_data = context.get_context_data(index);
        const auto& parms = context_data.parms();
        const auto& coeff_modulus = parms.coeff_modulus();
        NativeGpuCkksLevelSpec level;
        level.poly_modulus_degree = parms.poly_modulus_degree();
        level.coeff_moduli.reserve(coeff_modulus.size());
        for (const auto& modulus : coeff_modulus) {
            level.coeff_moduli.push_back(modulus.value());
        }
        level.chain_index = index - first_index;
        level.slot_generator = 3;
        level.parms_id = make_phantom_backend_parms_id(
            level.poly_modulus_degree, level.coeff_moduli, index);
        levels.push_back(std::move(level));
    }
    if (levels.empty()) {
        throw std::runtime_error("Phantom context produced no native GPU levels");
    }
    return levels;
}

std::size_t read_size_t(
    const std::vector<std::uint8_t>& payload,
    std::size_t& offset,
    const char* label) {
    if (payload.size() - offset < sizeof(std::size_t)) {
        throw std::runtime_error(
            std::string("truncated Phantom secret key payload before ") +
            label);
    }
    std::size_t value = 0;
    std::memcpy(&value, payload.data() + offset, sizeof(std::size_t));
    offset += sizeof(std::size_t);
    return value;
}

std::vector<std::uint64_t> extract_first_secret_power_ntt(
    const std::vector<std::uint8_t>& payload,
    std::size_t expected_degree,
    std::size_t expected_coeff_modulus_size) {
    std::size_t offset = 0;
    const std::size_t max_power = read_size_t(payload, offset, "max power");
    const std::size_t degree = read_size_t(payload, offset, "degree");
    const std::size_t coeff_modulus_size =
        read_size_t(payload, offset, "coeff modulus size");
    if (max_power == 0) {
        throw std::runtime_error("Phantom secret key payload has no key powers");
    }
    if (degree != expected_degree ||
        coeff_modulus_size != expected_coeff_modulus_size) {
        throw std::runtime_error("Phantom secret key payload shape mismatch");
    }
    const std::size_t first_power_words = degree * coeff_modulus_size;
    const std::size_t total_words = first_power_words * max_power;
    const std::size_t total_bytes = total_words * sizeof(std::uint64_t);
    if (payload.size() - offset != total_bytes) {
        throw std::runtime_error("Phantom secret key payload byte count mismatch");
    }
    std::vector<std::uint64_t> first_power(first_power_words, 0);
    std::memcpy(
        first_power.data(), payload.data() + offset,
        first_power_words * sizeof(std::uint64_t));
    return first_power;
}

int centered_residue_to_int(std::uint64_t residue, std::uint64_t modulus) {
    residue %= modulus;
    const std::uint64_t half = modulus >> 1U;
    long long centered = 0;
    if (residue <= half) {
        centered = static_cast<long long>(residue);
    } else {
        centered = -static_cast<long long>(modulus - residue);
    }
    if (std::llabs(centered) > 8) {
        throw std::runtime_error(
            "Phantom secret key inverse NTT did not recover a small ternary coefficient");
    }
    return static_cast<int>(centered);
}

std::vector<int> recover_secret_values_from_ntt(
    const gpu::GpuCkksContext& key_context,
    const std::vector<std::uint64_t>& secret_key_ntt) {
    if (secret_key_ntt.size() != key_context.rns_word_count()) {
        throw std::runtime_error("Phantom secret key RNS shape mismatch");
    }

    std::vector<std::uint64_t> coeffs = secret_key_ntt;
    gpu::gpu_inverse_seal_ntt_inplace(key_context, coeffs);

    std::vector<int> secret_values(key_context.poly_modulus_degree, 0);
    const std::uint64_t first_modulus = key_context.coeff_moduli.front();
    for (std::size_t i = 0; i < key_context.poly_modulus_degree; ++i) {
        const int value = centered_residue_to_int(coeffs[i], first_modulus);
        for (std::size_t tower = 1; tower < key_context.coeff_moduli.size();
             ++tower) {
            const std::size_t offset =
                tower * key_context.poly_modulus_degree + i;
            const int tower_value = centered_residue_to_int(
                coeffs[offset], key_context.coeff_moduli[tower]);
            if (tower_value != value) {
                throw std::runtime_error(
                    "Phantom secret key RNS towers disagree after inverse NTT");
            }
        }
        secret_values[i] = value;
    }
    return secret_values;
}

NativeGpuCkksBackend make_native_backend_from_phantom_secret(
    const std::vector<NativeGpuCkksLevelSpec>& levels,
    const gpu::GpuCkksContext& key_context,
    const std::vector<std::uint64_t>& secret_key_ntt) {
    NativeGpuCkksBackend backend(levels, levels.front().parms_id);
    for (const auto& level : levels) {
        if (level.poly_modulus_degree != key_context.poly_modulus_degree ||
            level.coeff_moduli.size() > key_context.coeff_moduli.size()) {
            throw std::runtime_error("Phantom native level is not a key prefix");
        }
        std::vector<std::uint64_t> level_key_ntt(
            level.poly_modulus_degree * level.coeff_moduli.size(), 0);
        for (std::size_t tower = 0; tower < level.coeff_moduli.size();
             ++tower) {
            if (level.coeff_moduli[tower] != key_context.coeff_moduli[tower]) {
                throw std::runtime_error(
                    "Phantom native level modulus does not match key prefix");
            }
            const std::size_t src = tower * key_context.poly_modulus_degree;
            const std::size_t dst = tower * level.poly_modulus_degree;
            std::copy(
                secret_key_ntt.begin() + static_cast<std::ptrdiff_t>(src),
                secret_key_ntt.begin() +
                    static_cast<std::ptrdiff_t>(
                        src + key_context.poly_modulus_degree),
                level_key_ntt.begin() + static_cast<std::ptrdiff_t>(dst));
        }
        backend.set_secret_key_ntt(level.parms_id, std::move(level_key_ntt));
    }
    return backend;
}

PhantomNativeGpuBackendBundle make_bundle(
    PhantomCkksParameters parameters,
    const std::vector<std::uint8_t>* serialized_secret_key) {
    parameters.generate_public_key = false;
    parameters.generate_evaluation_keys = false;
    auto runtime = std::make_shared<PhantomCkksRuntime>(parameters);
    if (serialized_secret_key != nullptr) {
        runtime->load_secret_key(*serialized_secret_key);
    }
    std::vector<std::uint8_t> payload = runtime->save_secret_key();

    const auto& key_context_data = runtime->context().key_context_data();
    const auto& key_parms = key_context_data.parms();
    const auto& key_coeff_modulus = key_parms.coeff_modulus();
    std::vector<std::uint64_t> key_moduli;
    key_moduli.reserve(key_coeff_modulus.size());
    for (const auto& modulus : key_coeff_modulus) {
        key_moduli.push_back(modulus.value());
    }
    gpu::GpuCkksContext key_context =
        gpu::make_gpu_ckks_context_from_moduli(
            key_parms.poly_modulus_degree(), key_moduli);
    std::vector<std::uint64_t> secret_key_ntt =
        extract_first_secret_power_ntt(
            payload, key_context.poly_modulus_degree,
            key_context.coeff_moduli.size());
    std::vector<NativeGpuCkksLevelSpec> levels =
        make_levels_from_phantom(runtime->context());
    std::vector<int> secret_values =
        recover_secret_values_from_ntt(key_context, secret_key_ntt);
    NativeGpuCkksBackend backend =
        make_native_backend_from_phantom_secret(
            levels, key_context, secret_key_ntt);
    return PhantomNativeGpuBackendBundle(
        std::move(runtime), std::move(backend), std::move(secret_values),
        std::move(payload));
}

}  // namespace

PhantomNativeGpuBackendBundle::PhantomNativeGpuBackendBundle(
    std::shared_ptr<PhantomCkksRuntime> runtime,
    NativeGpuCkksBackend native_backend,
    std::vector<int> recovered_secret_values,
    std::vector<std::uint8_t> secret_payload)
    : phantom_runtime(std::move(runtime)),
      backend(std::move(native_backend)),
      secret_values(std::move(recovered_secret_values)),
      serialized_secret_key(std::move(secret_payload)) {}

PhantomNativeGpuBackendBundle make_phantom_sourced_native_gpu_backend(
    PhantomCkksParameters parameters) {
    return make_bundle(std::move(parameters), nullptr);
}

PhantomNativeGpuBackendBundle make_phantom_sourced_native_gpu_backend(
    PhantomCkksParameters parameters,
    const std::vector<std::uint8_t>& serialized_secret_key) {
    return make_bundle(std::move(parameters), &serialized_secret_key);
}

}  // namespace ckks_matrix::phantom_runtime
