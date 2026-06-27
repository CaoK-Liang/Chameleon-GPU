#include "seal_gpu_ckks_backend.hpp"

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
#include "gpu_ckks_core.hpp"

#include <seal/version.h>

#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace ckks_matrix {
namespace {

std::vector<std::uint64_t> coeff_moduli_for(
    const seal::SEALContext::ContextData& context_data) {
    std::vector<std::uint64_t> moduli;
    moduli.reserve(context_data.parms().coeff_modulus().size());
    for (const auto& modulus : context_data.parms().coeff_modulus()) {
        moduli.push_back(modulus.value());
    }
    return moduli;
}

void validate_components(
    const GpuCkksLevelInfo& level,
    const std::vector<std::vector<std::uint64_t>>& components_ntt) {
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

void validate_device_ciphertext(
    const GpuCkksLevelInfo& level,
    const gpu::GpuDeviceRlweCiphertext& ciphertext_ntt) {
    if (!ciphertext_ntt.is_ntt_form) {
        throw std::invalid_argument("GPU RLWE decrypt expects NTT ciphertext");
    }
    if (ciphertext_ntt.component_count() < 2 ||
        ciphertext_ntt.poly_modulus_degree() != level.poly_modulus_degree ||
        ciphertext_ntt.tower_count() != level.coeff_moduli.size()) {
        throw std::invalid_argument("GPU RLWE decrypt ciphertext shape mismatch");
    }
}

}  // namespace

GpuBackendParmsId to_gpu_backend_parms_id(seal::parms_id_type parms_id) {
    GpuBackendParmsId result{};
    std::copy(parms_id.begin(), parms_id.end(), result.begin());
    return result;
}

seal::parms_id_type to_seal_parms_id(GpuBackendParmsId parms_id) {
    seal::parms_id_type result{};
    std::copy(parms_id.begin(), parms_id.end(), result.begin());
    return result;
}

std::uint64_t seal_ckks_slot_generator() noexcept {
#if defined(TRANSFORMER_CKKS_USE_EUSTON_SEAL_BS)
    return 5;
#elif defined(SEAL_VERSION_MAJOR) && defined(SEAL_VERSION_MINOR) && \
    (SEAL_VERSION_MAJOR == 4) && (SEAL_VERSION_MINOR <= 1)
    return 5;
#else
    return 3;
#endif
}

SealGpuCkksBackend::SealGpuCkksBackend(
    const seal::SEALContext& context,
    const seal::SecretKey* secret_key,
    const seal::PublicKey* public_key)
    : context_(&context), secret_key_(secret_key), public_key_(public_key) {}

const char* SealGpuCkksBackend::backend_name() const noexcept {
    return "seal-gpu-adapter";
}

GpuBackendParmsId SealGpuCkksBackend::first_parms_id() const {
    auto data = context_->first_context_data();
    if (!data) {
        throw std::invalid_argument("SEAL context has no first context data");
    }
    return to_gpu_backend_parms_id(data->parms_id());
}

GpuBackendParmsId SealGpuCkksBackend::next_parms_id(
    GpuBackendParmsId parms_id) const {
    const auto& data = require_context_data(parms_id);
    auto next = data.next_context_data();
    if (!next) {
        throw std::invalid_argument("SEAL GPU CKKS level has no next parms_id");
    }
    return to_gpu_backend_parms_id(next->parms_id());
}

const seal::SEALContext::ContextData& SealGpuCkksBackend::require_context_data(
    GpuBackendParmsId parms_id) const {
    auto data = context_->get_context_data(to_seal_parms_id(parms_id));
    if (!data) {
        throw std::invalid_argument("invalid GPU CKKS backend parms_id");
    }
    return *data;
}

GpuCkksLevelInfo SealGpuCkksBackend::level_info(GpuBackendParmsId parms_id) const {
    const auto& data = require_context_data(parms_id);
    GpuCkksLevelInfo info;
    info.parms_id = parms_id;
    info.poly_modulus_degree = data.parms().poly_modulus_degree();
    info.coeff_moduli = coeff_moduli_for(data);
    info.chain_index = data.chain_index();
    info.slot_generator = seal_ckks_slot_generator();
    return info;
}

std::string SealGpuCkksBackend::gpu_context_cache_key(
    const seal::SEALContext::ContextData& context_data) const {
    std::ostringstream key;
    key << context_data.parms().poly_modulus_degree();
    for (const auto& modulus : context_data.parms().coeff_modulus()) {
        key << ':' << modulus.value();
    }
    return key.str();
}

const gpu::GpuCkksContext& SealGpuCkksBackend::gpu_context(
    GpuBackendParmsId parms_id) const {
    const auto& data = require_context_data(parms_id);
    const std::string key = gpu_context_cache_key(data);
    auto found = gpu_context_cache_.find(key);
    if (found != gpu_context_cache_.end()) {
        return *found->second;
    }

    auto created = std::make_shared<gpu::GpuCkksContext>(
        gpu::make_gpu_ckks_context_from_moduli(
            data.parms().poly_modulus_degree(),
            coeff_moduli_for(data)));
    const auto inserted = gpu_context_cache_.emplace(key, std::move(created));
    return *inserted.first->second;
}

bool SealGpuCkksBackend::has_secret_key() const noexcept {
    return secret_key_ != nullptr;
}

const seal::SecretKey& SealGpuCkksBackend::seal_secret_key() const {
    if (secret_key_ == nullptr) {
        throw std::logic_error("GPU CKKS backend has no secret key");
    }
    return *secret_key_;
}

gpu::GpuDeviceRnsPolynomial SealGpuCkksBackend::upload_secret_key_ntt(
    GpuBackendParmsId parms_id) const {
    const auto& level = level_info(parms_id);
    const auto& key_context_data = *context_->key_context_data();
    if (key_context_data.parms().poly_modulus_degree() !=
            level.poly_modulus_degree ||
        key_context_data.parms().coeff_modulus().size() <
            level.coeff_moduli.size()) {
        throw std::invalid_argument("GPU RLWE decrypt secret key shape mismatch");
    }

    const seal::SecretKey& secret_key = seal_secret_key();
    const std::size_t word_count =
        level.poly_modulus_degree * level.coeff_moduli.size();
    if (secret_key.data().coeff_count() < word_count) {
        throw std::invalid_argument("GPU RLWE decrypt secret key is too small");
    }

    std::vector<std::uint64_t> secret_key_ntt(word_count, 0);
    const std::uint64_t* sk = secret_key.data().data();
    std::copy(sk, sk + static_cast<std::ptrdiff_t>(word_count),
              secret_key_ntt.begin());
    return gpu::gpu_upload_rns_poly(gpu_context(parms_id), secret_key_ntt);
}

GpuCkksPlaintext SealGpuCkksBackend::encode_coefficients(
    GpuBackendParmsId parms_id,
    const std::vector<std::uint64_t>& coeffs,
    double scale,
    bool output_ntt_form) const {
    const auto& level = level_info(parms_id);
    const std::size_t word_count =
        level.poly_modulus_degree * level.coeff_moduli.size();
    if (coeffs.size() != word_count) {
        throw std::invalid_argument("GPU CKKS coefficient encoder shape mismatch");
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

GpuCkksPlaintext SealGpuCkksBackend::encode_slots(
    GpuBackendParmsId parms_id,
    const std::vector<std::complex<double>>& values,
    double scale) const {
    const auto& level = level_info(parms_id);
    seal::CKKSEncoder encoder(*context_);
    seal::Plaintext plain_seal;
    encoder.encode(values, to_seal_parms_id(parms_id), scale, plain_seal);

    const std::size_t word_count =
        level.poly_modulus_degree * level.coeff_moduli.size();
    GpuCkksPlaintext plain;
    plain.parms_id = parms_id;
    plain.scale = plain_seal.scale();
    plain.is_ntt_form = plain_seal.is_ntt_form();
    plain.coeffs.assign(word_count, 0);
    const std::size_t copy_count = std::min(word_count, plain_seal.coeff_count());
    std::copy(plain_seal.data(),
              plain_seal.data() + static_cast<std::ptrdiff_t>(copy_count),
              plain.coeffs.begin());
    return plain;
}

std::vector<std::complex<double>> SealGpuCkksBackend::decode_slots_from_ntt_poly(
    GpuBackendParmsId parms_id,
    const std::vector<std::uint64_t>& plain_ntt,
    double scale) const {
    const auto& level = level_info(parms_id);
    const std::size_t word_count =
        level.poly_modulus_degree * level.coeff_moduli.size();
    if (plain_ntt.size() != word_count) {
        throw std::invalid_argument("GPU CKKS slot decoder shape mismatch");
    }

    seal::Plaintext plain;
    plain.resize(plain_ntt.size());
    std::copy(plain_ntt.begin(), plain_ntt.end(), plain.data());
    plain.parms_id() = to_seal_parms_id(parms_id);
    plain.scale() = scale;

    seal::CKKSEncoder encoder(*context_);
    std::vector<std::complex<double>> decoded;
    encoder.decode(plain, decoded);
    return decoded;
}

std::vector<std::vector<std::uint64_t>> SealGpuCkksBackend::encrypt_zero_rlwe(
    GpuBackendParmsId parms_id,
    double scale) const {
    if (public_key_ == nullptr) {
        throw std::logic_error("GPU CKKS backend has no public key");
    }
    const auto& level = level_info(parms_id);
    seal::Encryptor encryptor(*context_, *public_key_);
    seal::Ciphertext encrypted;
    encryptor.encrypt_zero(to_seal_parms_id(parms_id), encrypted);
    encrypted.scale() = scale;
    if (!encrypted.is_ntt_form()) {
        throw std::logic_error("SEAL encrypt_zero produced a non-NTT CKKS ciphertext");
    }
    if (encrypted.size() < 2 ||
        encrypted.poly_modulus_degree() != level.poly_modulus_degree ||
        encrypted.coeff_modulus_size() != level.coeff_moduli.size()) {
        throw std::logic_error("SEAL encrypt_zero produced an invalid ciphertext shape");
    }

    const std::size_t word_count =
        level.poly_modulus_degree * level.coeff_moduli.size();
    std::vector<std::vector<std::uint64_t>> components(
        encrypted.size(), std::vector<std::uint64_t>(word_count, 0));
    for (std::size_t component = 0; component < encrypted.size(); ++component) {
        const std::uint64_t* src = encrypted.data(component);
        std::copy(src, src + static_cast<std::ptrdiff_t>(word_count),
                  components[component].begin());
    }
    return components;
}

std::vector<std::uint64_t> SealGpuCkksBackend::decrypt_rlwe_to_coeffs(
    GpuBackendParmsId parms_id,
    const std::vector<std::vector<std::uint64_t>>& components_ntt,
    double scale) const {
    const auto level = level_info(parms_id);
    validate_components(level, components_ntt);
    auto device_ciphertext =
        gpu::gpu_upload_rlwe_ciphertext(gpu_context(parms_id), components_ntt,
                                        true, scale);
    auto device_secret_key = upload_secret_key_ntt(parms_id);
    auto device_plain = gpu::gpu_decrypt_rlwe_ciphertext_to_coeff_poly(
        gpu_context(parms_id), device_ciphertext, device_secret_key);
    return gpu::gpu_download_rns_poly(device_plain);
}

std::vector<std::uint64_t> SealGpuCkksBackend::decrypt_rlwe_to_ntt_poly(
    GpuBackendParmsId parms_id,
    const std::vector<std::vector<std::uint64_t>>& components_ntt,
    double scale) const {
    const auto level = level_info(parms_id);
    validate_components(level, components_ntt);
    auto device_ciphertext =
        gpu::gpu_upload_rlwe_ciphertext(gpu_context(parms_id), components_ntt,
                                        true, scale);
    return decrypt_device_rlwe_to_ntt_poly(parms_id, device_ciphertext);
}

std::vector<std::uint64_t> SealGpuCkksBackend::decrypt_device_rlwe_to_ntt_poly(
    GpuBackendParmsId parms_id,
    const gpu::GpuDeviceRlweCiphertext& ciphertext_ntt) const {
    const auto level = level_info(parms_id);
    validate_device_ciphertext(level, ciphertext_ntt);
    auto device_secret_key = upload_secret_key_ntt(parms_id);
    auto device_plain = gpu::gpu_decrypt_rlwe_ciphertext_to_ntt_poly(
        gpu_context(parms_id), ciphertext_ntt, device_secret_key);
    return gpu::gpu_download_rns_poly(device_plain);
}

}  // namespace ckks_matrix
#endif
