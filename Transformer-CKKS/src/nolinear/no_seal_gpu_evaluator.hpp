#pragma once

#include "gpu_rlwe_pipeline.hpp"
#include "modular_arith.hpp"
#if CHAMELEON_ENABLE_PHANTOM
#include "phantom_gpu_ckks_backend.hpp"
#endif

#include <algorithm>
#include <cctype>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace transformer_ckks::nolinear::no_seal_eval {

inline bool env_enabled_or_default(const char* name, bool default_value) {
    const char* env = std::getenv(name);
    if (env == nullptr) {
        return default_value;
    }
    std::string value(env);
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) {
                       return static_cast<char>(std::tolower(c));
                   });
    return !(value == "0" || value == "false" ||
             value == "off" || value == "no");
}

inline bool scalar_const_fast_path_enabled() {
    return env_enabled_or_default("CHAMELEON_SCALAR_CONST_FASTPATH", true);
}

inline bool phantom_fused_mul_rescale_enabled() {
    return env_enabled_or_default("CHAMELEON_PHANTOM_FUSED_MUL_RESCALE", true);
}

inline bool phantom_rotate_sum_fusion_enabled() {
    return env_enabled_or_default("CHAMELEON_PHANTOM_ROTATE_SUM_FUSION", true);
}

inline bool inplace_add_enabled() {
    return env_enabled_or_default("CHAMELEON_EVALUATOR_INPLACE_ADD", true);
}

#if CHAMELEON_ENABLE_PHANTOM
inline const ckks_matrix::phantom_runtime::PhantomGpuCkksBackend*
phantom_backend_or_null(const ckks_matrix::GpuCkksBackend& backend) {
    if (!env_enabled_or_default("CHAMELEON_PHANTOM_EVALUATOR", true)) {
        return nullptr;
    }
    return dynamic_cast<
        const ckks_matrix::phantom_runtime::PhantomGpuCkksBackend*>(&backend);
}
#else
inline const void* phantom_backend_or_null(
    const ckks_matrix::GpuCkksBackend&) {
    return nullptr;
}
#endif

inline std::uint32_t reverse_bits_u32(std::uint32_t value, int bit_count) {
    std::uint32_t result = 0;
    for (int i = 0; i < bit_count; ++i) {
        result = static_cast<std::uint32_t>((result << 1U) | (value & 1U));
        value >>= 1U;
    }
    return result;
}

inline int log2_power_of_two_checked(std::size_t value) {
    if (value == 0 || (value & (value - 1)) != 0) {
        throw std::invalid_argument("value must be a power of two");
    }
    int power = 0;
    while ((std::size_t{1} << power) < value) {
        ++power;
    }
    return power;
}

inline std::uint64_t pow_mod_u64(
    std::uint64_t base,
    std::uint64_t exponent,
    std::uint64_t modulus) {
    std::uint64_t result = 1;
    base %= modulus;
    while (exponent != 0) {
        if ((exponent & 1ULL) != 0) {
            result = (static_cast<unsigned __int128>(result) * base) % modulus;
        }
        exponent >>= 1ULL;
        if (exponent != 0) {
            base = (static_cast<unsigned __int128>(base) * base) % modulus;
        }
    }
    return result;
}

inline std::uint32_t galois_elt_from_step(
    std::size_t ring_degree,
    std::uint64_t slot_generator,
    int step) {
    const std::size_t slots = ring_degree / 2;
    const std::uint64_t modulus = 2ULL * ring_degree;
    long long reduced = static_cast<long long>(step % static_cast<int>(slots));
    if (reduced < 0) {
        reduced += static_cast<long long>(slots);
    }
    return static_cast<std::uint32_t>(
        pow_mod_u64(slot_generator, static_cast<std::uint64_t>(reduced),
                    modulus));
}

inline std::uint32_t conjugation_galois_elt(std::size_t ring_degree) {
    return static_cast<std::uint32_t>(2 * ring_degree - 1);
}

inline std::vector<std::uint64_t> make_galois_ntt_permutation_table(
    std::size_t degree,
    std::uint32_t galois_elt) {
    if ((galois_elt & 1U) == 0) {
        throw std::invalid_argument("Galois element is not valid");
    }
    const int degree_power = log2_power_of_two_checked(degree);
    if (static_cast<std::uint64_t>(galois_elt) >=
        (std::uint64_t{2} << degree_power)) {
        throw std::invalid_argument("Galois element is not valid for degree");
    }

    std::vector<std::uint64_t> table(degree);
    const std::uint32_t degree_minus_one =
        static_cast<std::uint32_t>(degree - 1);
    for (std::size_t i = degree; i < (degree << 1U); ++i) {
        const std::uint32_t reversed = reverse_bits_u32(
            static_cast<std::uint32_t>(i), degree_power + 1);
        std::uint64_t index_raw =
            (static_cast<std::uint64_t>(galois_elt) *
             static_cast<std::uint64_t>(reversed)) >>
            1U;
        index_raw &= degree_minus_one;
        table[i - degree] = reverse_bits_u32(
            static_cast<std::uint32_t>(index_raw), degree_power);
    }
    return table;
}

inline ckks_matrix::gpu::GpuDeviceUint64Buffer device_galois_table(
    std::size_t degree,
    std::uint32_t galois_elt) {
    return ckks_matrix::gpu::gpu_upload_u64_buffer(
        make_galois_ntt_permutation_table(degree, galois_elt));
}

inline ckks_matrix::GpuCkksPlaintext encode_constant_slots(
    const ckks_matrix::GpuCkksBackend& backend,
    ckks_matrix::GpuBackendParmsId parms_id,
    double value,
    double scale) {
    const ckks_matrix::GpuCkksLevelInfo level = backend.level_info(parms_id);
    const std::size_t slots = level.poly_modulus_degree / 2;
    return backend.encode_slots(
        parms_id, std::vector<std::complex<double>>(slots, {value, 0.0}),
        scale);
}

inline const ckks_matrix::gpu::GpuRlweSwitchKey& require_relin_key(
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    ckks_matrix::GpuBackendParmsId parms_id) {
    const auto found = evaluation_keys.relin_keys.find(parms_id);
    if (found == evaluation_keys.relin_keys.end()) {
        throw std::invalid_argument("GPU RLWE evaluation keys missing relin key");
    }
    return found->second;
}

inline const ckks_matrix::gpu::GpuRlweSwitchKey& require_galois_key(
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    ckks_matrix::GpuBackendParmsId parms_id,
    std::uint32_t galois_elt) {
    const auto found =
        evaluation_keys.galois_keys.find(std::make_pair(parms_id, galois_elt));
    if (found == evaluation_keys.galois_keys.end()) {
        throw std::invalid_argument("GPU RLWE evaluation keys missing Galois key");
    }
    return found->second;
}

inline ckks_matrix::GpuPackedRlweCiphertexts clone(
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts) {
    ckks_matrix::GpuPackedRlweCiphertexts output;
    output.parms_id = ciphertexts.parms_id;
    output.scale = ciphertexts.scale;
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument("GPU RLWE clone saw an empty ciphertext");
        }
        output.ciphertexts.push_back(
            std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                ckks_matrix::gpu::gpu_clone_rlwe_ciphertext(*ciphertext)));
    }
    return output;
}

inline ckks_matrix::GpuPackedRlweCiphertexts select(
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t index) {
    if (index >= ciphertexts.ciphertexts.size() ||
        !ciphertexts.ciphertexts[index]) {
        throw std::invalid_argument("GPU RLWE select index is invalid");
    }
    ckks_matrix::GpuPackedRlweCiphertexts output;
    output.parms_id = ciphertexts.parms_id;
    output.scale = ciphertexts.ciphertexts[index]->scale;
    output.ciphertexts.push_back(
        std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
            ckks_matrix::gpu::gpu_clone_rlwe_ciphertext(
                *ciphertexts.ciphertexts[index])));
    return output;
}

inline void set_scale(
    ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    double scale) {
    ciphertexts.clear_residency();
    ciphertexts.scale = scale;
    for (auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument("GPU RLWE scale saw an empty ciphertext");
        }
        ciphertext->scale = scale;
    }
}

inline ckks_matrix::GpuPackedRlweCiphertexts add(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& lhs,
    const ckks_matrix::GpuPackedRlweCiphertexts& rhs) {
#if CHAMELEON_ENABLE_PHANTOM
    if (const auto* phantom_backend = phantom_backend_or_null(backend)) {
        return phantom_backend->add_ciphertexts(lhs, rhs);
    }
#endif
    if (lhs.parms_id != rhs.parms_id) {
        throw std::invalid_argument("GPU RLWE add parms_id mismatch");
    }
    if (lhs.ciphertexts.size() != rhs.ciphertexts.size()) {
        throw std::invalid_argument("GPU RLWE add ciphertext count mismatch");
    }
    const auto& gpu_context = backend.gpu_context(lhs.parms_id);
    ckks_matrix::GpuPackedRlweCiphertexts output;
    output.parms_id = lhs.parms_id;
    output.scale = lhs.scale;
    output.ciphertexts.reserve(lhs.ciphertexts.size());
    for (std::size_t i = 0; i < lhs.ciphertexts.size(); ++i) {
        if (!lhs.ciphertexts[i] || !rhs.ciphertexts[i]) {
            throw std::invalid_argument("GPU RLWE add saw an empty ciphertext");
        }
        auto sum = ckks_matrix::gpu::gpu_clone_rlwe_ciphertext(
            *lhs.ciphertexts[i]);
        ckks_matrix::gpu::gpu_add_rlwe_ciphertext_inplace(
            gpu_context, sum, *rhs.ciphertexts[i]);
        output.ciphertexts.push_back(
            std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                std::move(sum)));
    }
    return output;
}

inline void add_inplace(
    const ckks_matrix::GpuCkksBackend& backend,
    ckks_matrix::GpuPackedRlweCiphertexts& lhs,
    const ckks_matrix::GpuPackedRlweCiphertexts& rhs) {
    if (!inplace_add_enabled()) {
        lhs = add(backend, lhs, rhs);
        return;
    }
#if CHAMELEON_ENABLE_PHANTOM
    if (const auto* phantom_backend = phantom_backend_or_null(backend)) {
        phantom_backend->add_ciphertexts_inplace(lhs, rhs);
        return;
    }
#endif
    if (lhs.parms_id != rhs.parms_id) {
        throw std::invalid_argument("GPU RLWE add-inplace parms_id mismatch");
    }
    if (lhs.ciphertexts.size() != rhs.ciphertexts.size()) {
        throw std::invalid_argument(
            "GPU RLWE add-inplace ciphertext count mismatch");
    }
    const auto& gpu_context = backend.gpu_context(lhs.parms_id);
    lhs.clear_residency();
    for (std::size_t i = 0; i < lhs.ciphertexts.size(); ++i) {
        if (!lhs.ciphertexts[i] || !rhs.ciphertexts[i]) {
            throw std::invalid_argument(
                "GPU RLWE add-inplace saw an empty ciphertext");
        }
        ckks_matrix::gpu::gpu_add_rlwe_ciphertext_inplace(
            gpu_context, *lhs.ciphertexts[i], *rhs.ciphertexts[i]);
    }
}

inline void add_plain_inplace(
    const ckks_matrix::GpuCkksBackend& backend,
    ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    const ckks_matrix::GpuCkksPlaintext& plain) {
    if (plain.parms_id != ciphertexts.parms_id) {
        throw std::invalid_argument("GPU RLWE add-plain parms_id mismatch");
    }
    if (!plain.is_ntt_form) {
        throw std::invalid_argument("GPU RLWE add-plain expects NTT plain");
    }
    const auto level = backend.level_info(ciphertexts.parms_id);
    if (plain.coeffs.size() !=
        level.poly_modulus_degree * level.coeff_moduli.size()) {
        throw std::invalid_argument("GPU RLWE add-plain shape mismatch");
    }
    ciphertexts.clear_residency();
    const auto& gpu_context = backend.gpu_context(ciphertexts.parms_id);
    auto device_plain = ckks_matrix::gpu::gpu_upload_rns_poly(
        gpu_context, plain.coeffs);
    for (auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument("GPU RLWE add-plain saw an empty ciphertext");
        }
        ckks_matrix::gpu::gpu_add_rns_poly_to_rlwe_c0_inplace(
            gpu_context, *ciphertext, device_plain);
    }
}

inline void sub_plain_inplace(
    const ckks_matrix::GpuCkksBackend& backend,
    ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    const ckks_matrix::GpuCkksPlaintext& plain) {
    if (plain.parms_id != ciphertexts.parms_id) {
        throw std::invalid_argument("GPU RLWE sub-plain parms_id mismatch");
    }
    if (!plain.is_ntt_form) {
        throw std::invalid_argument("GPU RLWE sub-plain expects NTT plain");
    }
    const auto level = backend.level_info(ciphertexts.parms_id);
    const std::size_t degree = level.poly_modulus_degree;
    const std::size_t tower_count = level.coeff_moduli.size();
    if (plain.coeffs.size() != degree * tower_count) {
        throw std::invalid_argument("GPU RLWE sub-plain shape mismatch");
    }
    std::vector<std::uint64_t> neg_plain(plain.coeffs.size(), 0);
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        const std::uint64_t modulus = level.coeff_moduli[tower];
        const std::size_t base = tower * degree;
        for (std::size_t i = 0; i < degree; ++i) {
            const std::uint64_t value = plain.coeffs[base + i];
            neg_plain[base + i] = value == 0 ? 0 : modulus - value;
        }
    }
    add_plain_inplace(
        backend, ciphertexts,
        ckks_matrix::GpuCkksPlaintext{
            plain.parms_id, plain.scale, true, std::move(neg_plain)});
}

inline void negate_inplace(
    const ckks_matrix::GpuCkksBackend& backend,
    ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts) {
    const auto& gpu_context = backend.gpu_context(ciphertexts.parms_id);
    ciphertexts.clear_residency();
    for (auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument("GPU RLWE negate saw an empty ciphertext");
        }
        ckks_matrix::gpu::gpu_negate_rlwe_ciphertext_inplace(
            gpu_context, *ciphertext);
    }
}

inline ckks_matrix::GpuPackedRlweCiphertexts mod_switch_to(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    ckks_matrix::GpuBackendParmsId target_parms_id) {
    ckks_matrix::GpuPackedRlweCiphertexts output = clone(ciphertexts);
    while (output.parms_id != target_parms_id) {
#if CHAMELEON_ENABLE_PHANTOM
        if (const auto* phantom_backend = phantom_backend_or_null(backend)) {
            output = phantom_backend->mod_switch_ciphertexts_to_next(output);
            continue;
        }
#endif
        const auto& gpu_context = backend.gpu_context(output.parms_id);
        ckks_matrix::GpuPackedRlweCiphertexts next;
        next.parms_id = backend.next_parms_id(output.parms_id);
        next.scale = output.scale;
        next.ciphertexts.reserve(output.ciphertexts.size());
        for (const auto& ciphertext : output.ciphertexts) {
            if (!ciphertext) {
                throw std::invalid_argument(
                    "GPU RLWE mod-switch saw an empty ciphertext");
            }
            auto dropped =
                ckks_matrix::gpu::gpu_mod_switch_drop_rlwe_ciphertext_to_next(
                    gpu_context, *ciphertext);
            dropped.scale = output.scale;
            next.ciphertexts.push_back(
                std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                    std::move(dropped)));
        }
        output = std::move(next);
    }
    return output;
}

inline ckks_matrix::GpuPackedRlweCiphertexts add_level_match(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& lhs,
    const ckks_matrix::GpuPackedRlweCiphertexts& rhs) {
    auto rhs_switched = mod_switch_to(backend, rhs, lhs.parms_id);
    set_scale(rhs_switched, lhs.scale);
    return add(backend, lhs, rhs_switched);
}

inline ckks_matrix::GpuPackedRlweCiphertexts sub_level_match(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& lhs,
    const ckks_matrix::GpuPackedRlweCiphertexts& rhs) {
    auto neg_rhs = mod_switch_to(backend, rhs, lhs.parms_id);
    set_scale(neg_rhs, lhs.scale);
    negate_inplace(backend, neg_rhs);
    return add(backend, lhs, neg_rhs);
}

inline ckks_matrix::GpuPackedRlweCiphertexts multiply_plain_ntt(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    const ckks_matrix::GpuCkksPlaintext& plain) {
    if (plain.parms_id != ciphertexts.parms_id) {
        throw std::invalid_argument("GPU RLWE multiply-plain parms_id mismatch");
    }
    if (!plain.is_ntt_form) {
        throw std::invalid_argument("GPU RLWE multiply-plain expects NTT plain");
    }
    const auto& gpu_context = backend.gpu_context(ciphertexts.parms_id);
    const auto level = backend.level_info(ciphertexts.parms_id);
    if (plain.coeffs.size() !=
        level.poly_modulus_degree * level.coeff_moduli.size()) {
        throw std::invalid_argument("GPU RLWE multiply-plain shape mismatch");
    }
    auto device_plain = ckks_matrix::gpu::gpu_upload_rns_poly(
        gpu_context, plain.coeffs);

    ckks_matrix::GpuPackedRlweCiphertexts output;
    output.parms_id = ciphertexts.parms_id;
    output.scale = ciphertexts.scale * plain.scale;
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument(
                "GPU RLWE multiply-plain saw an empty ciphertext");
        }
        auto product = ckks_matrix::gpu::gpu_clone_rlwe_ciphertext(*ciphertext);
        ckks_matrix::gpu::gpu_multiply_plain_rns_poly_inplace(
            gpu_context, product, device_plain);
        product.scale = ciphertext->scale * plain.scale;
        output.ciphertexts.push_back(
            std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                std::move(product)));
    }
    return output;
}

inline std::vector<std::uint64_t> encode_constant_tower_scalars(
    const ckks_matrix::GpuCkksBackend& backend,
    ckks_matrix::GpuBackendParmsId parms_id,
    double constant,
    double plain_scale) {
    const auto level = backend.level_info(parms_id);
    std::vector<std::uint64_t> scalars;
    scalars.reserve(level.coeff_moduli.size());
    for (const std::uint64_t modulus : level.coeff_moduli) {
        scalars.push_back(
            ckks_matrix::encode_scaled_to_mod(
                constant, static_cast<long double>(plain_scale), modulus));
    }
    return scalars;
}

inline ckks_matrix::GpuPackedRlweCiphertexts multiply_const_ntt(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    double constant,
    double plain_scale) {
    const auto& gpu_context = backend.gpu_context(ciphertexts.parms_id);
    const std::vector<std::uint64_t> scalars =
        encode_constant_tower_scalars(
            backend, ciphertexts.parms_id, constant, plain_scale);

    ckks_matrix::GpuPackedRlweCiphertexts output;
    output.parms_id = ciphertexts.parms_id;
    output.scale = ciphertexts.scale * plain_scale;
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument(
                "GPU RLWE multiply-constant saw an empty ciphertext");
        }
        if (!ciphertext->is_ntt_form) {
            throw std::invalid_argument(
                "GPU RLWE multiply-constant expects NTT input");
        }
        auto product = ckks_matrix::gpu::gpu_clone_rlwe_ciphertext(*ciphertext);
        ckks_matrix::gpu::gpu_multiply_rlwe_ciphertext_by_tower_scalars_inplace(
            gpu_context, product, scalars);
        product.scale = ciphertext->scale * plain_scale;
        output.ciphertexts.push_back(
            std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                std::move(product)));
    }
    return output;
}

inline ckks_matrix::GpuPackedRlweCiphertexts multiply_ntt(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& lhs,
    const ckks_matrix::GpuPackedRlweCiphertexts& rhs) {
#if CHAMELEON_ENABLE_PHANTOM
    if (const auto* phantom_backend = phantom_backend_or_null(backend)) {
        return phantom_backend->multiply_ciphertexts(lhs, rhs);
    }
#endif
    if (lhs.parms_id != rhs.parms_id) {
        throw std::invalid_argument("GPU RLWE multiply parms_id mismatch");
    }
    if (lhs.ciphertexts.size() != rhs.ciphertexts.size()) {
        throw std::invalid_argument("GPU RLWE multiply ciphertext count mismatch");
    }
    const auto& gpu_context = backend.gpu_context(lhs.parms_id);
    ckks_matrix::GpuPackedRlweCiphertexts output;
    output.parms_id = lhs.parms_id;
    output.scale = lhs.scale * rhs.scale;
    output.ciphertexts.reserve(lhs.ciphertexts.size());
    for (std::size_t i = 0; i < lhs.ciphertexts.size(); ++i) {
        if (!lhs.ciphertexts[i] || !rhs.ciphertexts[i]) {
            throw std::invalid_argument("GPU RLWE multiply saw an empty ciphertext");
        }
        auto product = ckks_matrix::gpu::gpu_multiply_rlwe_ciphertexts_ntt(
            gpu_context, *lhs.ciphertexts[i], *rhs.ciphertexts[i]);
        output.ciphertexts.push_back(
            std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                std::move(product)));
    }
    return output;
}

inline ckks_matrix::GpuPackedRlweCiphertexts relinearize(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys) {
#if CHAMELEON_ENABLE_PHANTOM
    if (const auto* phantom_backend = phantom_backend_or_null(backend);
        phantom_backend != nullptr &&
        phantom_backend->has_phantom_evaluation_keys()) {
        return phantom_backend->relinearize_ciphertexts(ciphertexts);
    }
#endif
    const auto& gpu_context = backend.gpu_context(ciphertexts.parms_id);
    const auto& relin_key =
        require_relin_key(evaluation_keys, ciphertexts.parms_id);
    ckks_matrix::GpuPackedRlweCiphertexts output;
    output.parms_id = ciphertexts.parms_id;
    output.scale = ciphertexts.scale;
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument(
                "GPU RLWE relinearize saw an empty ciphertext");
        }
        auto accumulator =
            ckks_matrix::gpu::gpu_relinearize_rlwe_ciphertext_ntt(
                gpu_context, *ciphertext, relin_key);
        output.ciphertexts.push_back(
            std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                std::move(accumulator)));
    }
    return output;
}

inline ckks_matrix::GpuPackedRlweCiphertexts multiply_and_relinearize_ntt(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& lhs,
    const ckks_matrix::GpuPackedRlweCiphertexts& rhs,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys) {
#if CHAMELEON_ENABLE_PHANTOM
    if (const auto* phantom_backend = phantom_backend_or_null(backend);
        phantom_backend != nullptr &&
        phantom_backend->has_phantom_evaluation_keys()) {
        return phantom_backend->multiply_and_relinearize_ciphertexts(lhs, rhs);
    }
#endif
    return relinearize(backend, multiply_ntt(backend, lhs, rhs),
                       evaluation_keys);
}

inline ckks_matrix::GpuPackedRlweCiphertexts rescale_to_next(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts) {
#if CHAMELEON_ENABLE_PHANTOM
    if (const auto* phantom_backend = phantom_backend_or_null(backend)) {
        return phantom_backend->rescale_ciphertexts_to_next(ciphertexts);
    }
#endif
    const auto level = backend.level_info(ciphertexts.parms_id);
    if (level.coeff_moduli.size() < 2) {
        throw std::invalid_argument("GPU RLWE rescale requires a next level");
    }
    const auto& gpu_context = backend.gpu_context(ciphertexts.parms_id);
    ckks_matrix::GpuPackedRlweCiphertexts output;
    output.parms_id = backend.next_parms_id(ciphertexts.parms_id);
    output.scale = ciphertexts.scale /
                   static_cast<double>(level.coeff_moduli.back());
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument("GPU RLWE rescale saw an empty ciphertext");
        }
        auto rescaled = ckks_matrix::gpu::gpu_rescale_rlwe_ciphertext_to_next(
            gpu_context, *ciphertext);
        output.ciphertexts.push_back(
            std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                std::move(rescaled)));
    }
    return output;
}

inline ckks_matrix::GpuPackedRlweCiphertexts square_rescale(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    double target_scale,
    bool force_target_scale) {
#if CHAMELEON_ENABLE_PHANTOM
    if (phantom_fused_mul_rescale_enabled()) {
        if (const auto* phantom_backend = phantom_backend_or_null(backend);
            phantom_backend != nullptr &&
            phantom_backend->has_phantom_evaluation_keys()) {
            return phantom_backend->multiply_relinearize_rescale_ciphertexts(
                ciphertexts, ciphertexts, target_scale, force_target_scale);
        }
    }
#endif
    auto squared = multiply_and_relinearize_ntt(
        backend, ciphertexts, ciphertexts, evaluation_keys);
    auto rescaled = rescale_to_next(backend, squared);
    if (force_target_scale) {
        set_scale(rescaled, target_scale);
    }
    return rescaled;
}

inline ckks_matrix::GpuPackedRlweCiphertexts multiply_rescale(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& lhs,
    const ckks_matrix::GpuPackedRlweCiphertexts& rhs,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    double target_scale,
    bool force_target_scale) {
#if CHAMELEON_ENABLE_PHANTOM
    if (phantom_fused_mul_rescale_enabled()) {
        if (const auto* phantom_backend = phantom_backend_or_null(backend);
            phantom_backend != nullptr &&
            phantom_backend->has_phantom_evaluation_keys()) {
            return phantom_backend->multiply_relinearize_rescale_ciphertexts(
                lhs, rhs, target_scale, force_target_scale);
        }
    }
#endif
    auto lhs_switched = mod_switch_to(backend, lhs, rhs.parms_id);
    auto rhs_input = clone(rhs);
    if (force_target_scale) {
        set_scale(lhs_switched, target_scale);
        set_scale(rhs_input, target_scale);
    }
    auto product = multiply_and_relinearize_ntt(
        backend, lhs_switched, rhs_input, evaluation_keys);
    auto rescaled = rescale_to_next(backend, product);
    if (force_target_scale) {
        set_scale(rescaled, target_scale);
    }
    return rescaled;
}

inline ckks_matrix::GpuPackedRlweCiphertexts multiply_plain_rescale(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    const ckks_matrix::GpuCkksPlaintext& plain,
    double target_scale,
    bool force_target_scale) {
    auto product = multiply_plain_ntt(backend, ciphertexts, plain);
    auto rescaled = rescale_to_next(backend, product);
    if (force_target_scale) {
        set_scale(rescaled, target_scale);
    }
    return rescaled;
}

inline ckks_matrix::GpuPackedRlweCiphertexts multiply_const_rescale(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    double constant,
    double plain_scale,
    double target_scale,
    bool force_target_scale) {
    if (scalar_const_fast_path_enabled()) {
        auto product = multiply_const_ntt(
            backend, ciphertexts, constant, plain_scale);
        auto rescaled = rescale_to_next(backend, product);
        if (force_target_scale) {
            set_scale(rescaled, target_scale);
        }
        return rescaled;
    }
    return multiply_plain_rescale(
        backend, ciphertexts,
        encode_constant_slots(backend, ciphertexts.parms_id, constant,
                              plain_scale),
        target_scale, force_target_scale);
}

inline void add_const_inplace(
    const ckks_matrix::GpuCkksBackend& backend,
    ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    double value,
    double plain_scale) {
    add_plain_inplace(
        backend, ciphertexts,
        encode_constant_slots(backend, ciphertexts.parms_id, value,
                              plain_scale));
}

inline void sub_const_inplace(
    const ckks_matrix::GpuCkksBackend& backend,
    ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    double value,
    double plain_scale) {
    sub_plain_inplace(
        backend, ciphertexts,
        encode_constant_slots(backend, ciphertexts.parms_id, value,
                              plain_scale));
}

inline ckks_matrix::GpuPackedRlweCiphertexts apply_galois(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    std::uint32_t galois_elt,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys) {
    const auto level = backend.level_info(ciphertexts.parms_id);
    const auto& gpu_context = backend.gpu_context(ciphertexts.parms_id);
    const auto permutation_table =
        device_galois_table(level.poly_modulus_degree, galois_elt);
    const auto& galois_key =
        require_galois_key(evaluation_keys, ciphertexts.parms_id, galois_elt);

    ckks_matrix::GpuPackedRlweCiphertexts output;
    output.parms_id = ciphertexts.parms_id;
    output.scale = ciphertexts.scale;
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument("GPU RLWE Galois saw an empty ciphertext");
        }
        auto accumulator =
            ckks_matrix::gpu::gpu_apply_galois_ntt_rlwe_keyswitched(
                gpu_context, *ciphertext, permutation_table, galois_key);
        output.ciphertexts.push_back(
            std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                std::move(accumulator)));
    }
    return output;
}

inline ckks_matrix::GpuPackedRlweCiphertexts rotate(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    int steps,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys) {
#if CHAMELEON_ENABLE_PHANTOM
    if (const auto* phantom_backend = phantom_backend_or_null(backend);
        phantom_backend != nullptr &&
        phantom_backend->has_phantom_evaluation_keys()) {
        return phantom_backend->rotate_ciphertexts(ciphertexts, steps);
    }
#endif
    const auto level = backend.level_info(ciphertexts.parms_id);
    return apply_galois(
        backend, ciphertexts,
        galois_elt_from_step(level.poly_modulus_degree, level.slot_generator,
                             steps),
        evaluation_keys);
}

inline ckks_matrix::GpuPackedRlweCiphertexts conjugate(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys) {
    const auto level = backend.level_info(ciphertexts.parms_id);
#if CHAMELEON_ENABLE_PHANTOM
    if (const auto* phantom_backend = phantom_backend_or_null(backend);
        phantom_backend != nullptr &&
        phantom_backend->has_phantom_evaluation_keys()) {
        return phantom_backend->apply_galois_ciphertexts(
            ciphertexts, conjugation_galois_elt(level.poly_modulus_degree));
    }
#endif
    return apply_galois(
        backend, ciphertexts,
        conjugation_galois_elt(level.poly_modulus_degree), evaluation_keys);
}

inline ckks_matrix::GpuPackedRlweCiphertexts real_extract(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys) {
    auto conj = conjugate(backend, ciphertexts, evaluation_keys);
    return add(backend, ciphertexts, conj);
}

inline ckks_matrix::GpuPackedRlweCiphertexts multiply_i(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts) {
    const auto level = backend.level_info(ciphertexts.parms_id);
    const auto& gpu_context = backend.gpu_context(ciphertexts.parms_id);
    ckks_matrix::GpuPackedRlweCiphertexts output;
    output.parms_id = ciphertexts.parms_id;
    output.scale = ciphertexts.scale;
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument("GPU RLWE multiply-i saw an empty ciphertext");
        }
        auto shifted =
            ckks_matrix::gpu::gpu_clone_rlwe_ciphertext(*ciphertext);
        ckks_matrix::gpu::gpu_negacyclic_shift_rlwe_ciphertext_inplace(
            gpu_context, shifted, level.poly_modulus_degree / 2);
        shifted.scale = ciphertext->scale;
        output.ciphertexts.push_back(
            std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                std::move(shifted)));
    }
    return output;
}

inline ckks_matrix::GpuPackedRlweCiphertexts rotate_add_sums(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    const std::vector<int>& steps,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys) {
#if CHAMELEON_ENABLE_PHANTOM
    if (phantom_rotate_sum_fusion_enabled()) {
        if (const auto* phantom_backend = phantom_backend_or_null(backend);
            phantom_backend != nullptr &&
            phantom_backend->has_phantom_evaluation_keys()) {
            return phantom_backend->rotate_add_sums_ciphertexts(
                ciphertexts, steps);
        }
    }
#endif
    auto sums = clone(ciphertexts);
    for (const int step : steps) {
        auto rotated = rotate(backend, sums, step, evaluation_keys);
        add_inplace(backend, sums, rotated);
    }
    return sums;
}

}  // namespace transformer_ckks::nolinear::no_seal_eval
