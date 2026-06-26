#include "native_gpu_ckks_backend.hpp"

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
#include "gpu_ckks_core.hpp"

#include <random>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ckks_matrix {
namespace {

std::uint64_t uniform_mod(std::mt19937_64& rng, std::uint64_t modulus) {
    if (modulus == 0) {
        throw std::invalid_argument("cannot sample modulo zero");
    }
    const std::uint64_t threshold = (0ULL - modulus) % modulus;
    for (;;) {
        const std::uint64_t value = rng();
        if (value >= threshold) {
            return value % modulus;
        }
    }
}

int popcount8(std::uint64_t value) {
    value &= 0xffULL;
    int count = 0;
    while (value != 0) {
        count += static_cast<int>(value & 1ULL);
        value >>= 1U;
    }
    return count;
}

int sample_centered_binomial_8(std::mt19937_64& rng) {
    const std::uint64_t bits = rng();
    return popcount8(bits) - popcount8(bits >> 8U);
}

std::uint64_t signed_to_mod(int value, std::uint64_t modulus) {
    if (value >= 0) {
        return static_cast<std::uint64_t>(value) % modulus;
    }
    const std::uint64_t magnitude =
        static_cast<std::uint64_t>(-static_cast<std::int64_t>(value)) %
        modulus;
    return magnitude == 0 ? 0 : modulus - magnitude;
}

std::mt19937_64 make_encrypt_zero_rng() {
    std::random_device rd;
    std::seed_seq seed{
        rd(), rd(), rd(), rd(), rd(), rd(), rd(), rd()};
    return std::mt19937_64(seed);
}

}  // namespace

NativeGpuCkksBackend::NativeGpuCkksBackend(
    std::vector<NativeGpuCkksLevelSpec> levels,
    GpuBackendParmsId first_parms_id)
    : first_parms_id_(first_parms_id) {
    if (levels.empty()) {
        throw std::invalid_argument("Native GPU CKKS backend needs at least one level");
    }
    for (const NativeGpuCkksLevelSpec& spec : levels) {
        if (spec.poly_modulus_degree == 0 || spec.coeff_moduli.empty()) {
            throw std::invalid_argument("Native GPU CKKS level has invalid shape");
        }
        GpuCkksLevelInfo info;
        info.parms_id = spec.parms_id;
        info.poly_modulus_degree = spec.poly_modulus_degree;
        info.coeff_moduli = spec.coeff_moduli;
        info.chain_index = spec.chain_index;
        levels_.emplace(info.parms_id, std::move(info));
    }
    require_level(first_parms_id_);
}

const char* NativeGpuCkksBackend::backend_name() const noexcept {
    return "native-gpu-ckks";
}

GpuBackendParmsId NativeGpuCkksBackend::first_parms_id() const {
    return first_parms_id_;
}

const GpuCkksLevelInfo& NativeGpuCkksBackend::require_level(
    GpuBackendParmsId parms_id) const {
    auto found = levels_.find(parms_id);
    if (found == levels_.end()) {
        throw std::invalid_argument("invalid native GPU CKKS parms_id");
    }
    return found->second;
}

GpuCkksLevelInfo NativeGpuCkksBackend::level_info(
    GpuBackendParmsId parms_id) const {
    return require_level(parms_id);
}

std::string NativeGpuCkksBackend::gpu_context_cache_key(
    const GpuCkksLevelInfo& level) const {
    std::ostringstream key;
    key << level.poly_modulus_degree;
    for (const std::uint64_t modulus : level.coeff_moduli) {
        key << ':' << modulus;
    }
    return key.str();
}

const gpu::GpuCkksContext& NativeGpuCkksBackend::gpu_context(
    GpuBackendParmsId parms_id) const {
    const auto& level = require_level(parms_id);
    const std::string key = gpu_context_cache_key(level);
    auto found = gpu_context_cache_.find(key);
    if (found != gpu_context_cache_.end()) {
        return *found->second;
    }

    auto created = std::make_shared<gpu::GpuCkksContext>(
        gpu::make_gpu_ckks_context_from_moduli(
            level.poly_modulus_degree, level.coeff_moduli));
    const auto inserted = gpu_context_cache_.emplace(key, std::move(created));
    return *inserted.first->second;
}

bool NativeGpuCkksBackend::has_secret_key() const noexcept {
    return !secret_keys_ntt_.empty();
}

void NativeGpuCkksBackend::set_secret_key_ntt(
    GpuBackendParmsId parms_id,
    std::vector<std::uint64_t> secret_key_ntt) {
    const auto& level = require_level(parms_id);
    const std::size_t word_count =
        level.poly_modulus_degree * level.coeff_moduli.size();
    if (secret_key_ntt.size() != word_count) {
        throw std::invalid_argument("native GPU CKKS secret key shape mismatch");
    }
    secret_keys_ntt_[parms_id] = std::move(secret_key_ntt);
}

gpu::GpuDeviceRnsPolynomial NativeGpuCkksBackend::upload_secret_key_ntt(
    GpuBackendParmsId parms_id) const {
    const auto& level = require_level(parms_id);
    const auto found = secret_keys_ntt_.find(parms_id);
    if (found == secret_keys_ntt_.end()) {
        throw std::logic_error("native GPU CKKS backend has no secret key for level");
    }
    const std::size_t word_count =
        level.poly_modulus_degree * level.coeff_moduli.size();
    if (found->second.size() != word_count) {
        throw std::invalid_argument("native GPU CKKS secret key shape mismatch");
    }
    return gpu::gpu_upload_rns_poly(gpu_context(parms_id), found->second);
}

GpuCkksPlaintext NativeGpuCkksBackend::encode_coefficients(
    GpuBackendParmsId parms_id,
    const std::vector<std::uint64_t>& coeffs,
    double scale,
    bool output_ntt_form) const {
    const auto& level = require_level(parms_id);
    const std::size_t word_count =
        level.poly_modulus_degree * level.coeff_moduli.size();
    if (coeffs.size() != word_count) {
        throw std::invalid_argument("native GPU CKKS coefficient encoder shape mismatch");
    }

    GpuCkksPlaintext plain;
    plain.parms_id = parms_id;
    plain.scale = scale;
    plain.is_ntt_form = output_ntt_form;
    plain.coeffs = coeffs;
    if (output_ntt_form) {
        gpu::gpu_forward_seal_ntt_inplace(gpu_context(parms_id), plain.coeffs);
    }
    return plain;
}

GpuCkksPlaintext NativeGpuCkksBackend::encode_slots(
    GpuBackendParmsId parms_id,
    const std::vector<std::complex<double>>& values,
    double scale) const {
    (void)parms_id;
    (void)values;
    (void)scale;
    throw std::logic_error(
        "native GPU CKKS slot encoder is not implemented yet");
}

std::vector<std::vector<std::uint64_t>> NativeGpuCkksBackend::encrypt_zero_rlwe(
    GpuBackendParmsId parms_id,
    double scale) const {
    (void)scale;
    const auto& level = require_level(parms_id);
    const auto found = secret_keys_ntt_.find(parms_id);
    if (found == secret_keys_ntt_.end()) {
        throw std::logic_error(
            "native GPU CKKS encrypt_zero needs a secret key for symmetric encryption");
    }

    const std::size_t degree = level.poly_modulus_degree;
    const std::size_t tower_count = level.coeff_moduli.size();
    const std::size_t word_count = degree * tower_count;
    if (found->second.size() != word_count) {
        throw std::invalid_argument(
            "native GPU CKKS encrypt_zero secret key shape mismatch");
    }

    std::mt19937_64 rng = make_encrypt_zero_rng();
    std::vector<std::uint64_t> c1_ntt(word_count, 0);
    std::vector<std::uint64_t> error_coeff(word_count, 0);
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        const std::uint64_t modulus = level.coeff_moduli[tower];
        const std::size_t base = tower * degree;
        for (std::size_t coeff = 0; coeff < degree; ++coeff) {
            c1_ntt[base + coeff] = uniform_mod(rng, modulus);
        }
    }
    for (std::size_t coeff = 0; coeff < degree; ++coeff) {
        const int noise = sample_centered_binomial_8(rng);
        for (std::size_t tower = 0; tower < tower_count; ++tower) {
            const std::uint64_t modulus = level.coeff_moduli[tower];
            error_coeff[tower * degree + coeff] =
                signed_to_mod(noise, modulus);
        }
    }

    const auto& context = gpu_context(parms_id);
    gpu::gpu_forward_seal_ntt_inplace(context, error_coeff);

    std::vector<std::uint64_t> a_times_secret_ntt = c1_ntt;
    gpu::gpu_rns_multiply_inplace(
        context, a_times_secret_ntt, found->second);
    gpu::gpu_rns_sub_inplace(context, error_coeff, a_times_secret_ntt);

    return {std::move(error_coeff), std::move(c1_ntt)};
}

void NativeGpuCkksBackend::validate_components(
    const GpuCkksLevelInfo& level,
    const std::vector<std::vector<std::uint64_t>>& components_ntt) const {
    if (components_ntt.size() < 2) {
        throw std::invalid_argument("GPU RLWE decrypt needs two components");
    }
    const std::size_t word_count =
        level.poly_modulus_degree * level.coeff_moduli.size();
    for (const auto& component : components_ntt) {
        if (component.size() != word_count) {
            throw std::invalid_argument("GPU RLWE decrypt component shape mismatch");
        }
    }
}

void NativeGpuCkksBackend::validate_device_ciphertext(
    const GpuCkksLevelInfo& level,
    const gpu::GpuDeviceRlweCiphertext& ciphertext_ntt) const {
    if (!ciphertext_ntt.is_ntt_form) {
        throw std::invalid_argument("GPU RLWE decrypt expects NTT ciphertext");
    }
    if (ciphertext_ntt.component_count() < 2 ||
        ciphertext_ntt.poly_modulus_degree() != level.poly_modulus_degree ||
        ciphertext_ntt.tower_count() != level.coeff_moduli.size()) {
        throw std::invalid_argument("GPU RLWE decrypt ciphertext shape mismatch");
    }
}

std::vector<std::uint64_t> NativeGpuCkksBackend::decrypt_rlwe_to_coeffs(
    GpuBackendParmsId parms_id,
    const std::vector<std::vector<std::uint64_t>>& components_ntt,
    double scale) const {
    const auto& level = require_level(parms_id);
    validate_components(level, components_ntt);
    auto device_ciphertext =
        gpu::gpu_upload_rlwe_ciphertext(gpu_context(parms_id), components_ntt,
                                        true, scale);
    auto device_secret_key = upload_secret_key_ntt(parms_id);
    auto device_plain = gpu::gpu_decrypt_rlwe_ciphertext_to_coeff_poly(
        gpu_context(parms_id), device_ciphertext, device_secret_key);
    return gpu::gpu_download_rns_poly(device_plain);
}

std::vector<std::uint64_t> NativeGpuCkksBackend::decrypt_rlwe_to_ntt_poly(
    GpuBackendParmsId parms_id,
    const std::vector<std::vector<std::uint64_t>>& components_ntt,
    double scale) const {
    const auto& level = require_level(parms_id);
    validate_components(level, components_ntt);
    auto device_ciphertext =
        gpu::gpu_upload_rlwe_ciphertext(gpu_context(parms_id), components_ntt,
                                        true, scale);
    return decrypt_device_rlwe_to_ntt_poly(parms_id, device_ciphertext);
}

std::vector<std::uint64_t> NativeGpuCkksBackend::decrypt_device_rlwe_to_ntt_poly(
    GpuBackendParmsId parms_id,
    const gpu::GpuDeviceRlweCiphertext& ciphertext_ntt) const {
    const auto& level = require_level(parms_id);
    validate_device_ciphertext(level, ciphertext_ntt);
    auto device_secret_key = upload_secret_key_ntt(parms_id);
    auto device_plain = gpu::gpu_decrypt_rlwe_ciphertext_to_ntt_poly(
        gpu_context(parms_id), ciphertext_ntt, device_secret_key);
    return gpu::gpu_download_rns_poly(device_plain);
}

}  // namespace ckks_matrix
#endif
