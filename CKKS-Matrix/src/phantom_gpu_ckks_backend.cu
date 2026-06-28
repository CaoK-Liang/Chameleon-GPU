#include "phantom_gpu_ckks_backend.hpp"

#include "gpu_ckks_core.hpp"
#include "phantom_ckks_runtime.hpp"

#include <cuda_runtime.h>
#include <evaluate.cuh>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <map>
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

void check_cuda_runtime(cudaError_t status, const char* label) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(label) + ": " + cudaGetErrorString(status));
    }
}

std::uint64_t pow_mod_u64(
    std::uint64_t base,
    std::uint64_t exponent,
    std::uint64_t modulus) {
    std::uint64_t result = 1 % modulus;
    base %= modulus;
    while (exponent != 0) {
        if ((exponent & 1ULL) != 0) {
            result = static_cast<std::uint64_t>(
                (static_cast<unsigned __int128>(result) * base) % modulus);
        }
        base = static_cast<std::uint64_t>(
            (static_cast<unsigned __int128>(base) * base) % modulus);
        exponent >>= 1ULL;
    }
    return result;
}

struct SlotMapEntry {
    std::size_t phantom_slot = 0;
    bool conjugate = false;
};

std::vector<SlotMapEntry> make_slot_map(
    std::size_t poly_modulus_degree,
    std::uint64_t from_generator,
    std::uint64_t to_generator) {
    const std::size_t slots = poly_modulus_degree / 2;
    const std::uint64_t modulus = 2ULL * poly_modulus_degree;
    std::map<std::uint64_t, SlotMapEntry> to_index;
    for (std::size_t i = 0; i < slots; ++i) {
        const std::uint64_t elt =
            pow_mod_u64(to_generator, static_cast<std::uint64_t>(i), modulus);
        to_index.emplace(elt, SlotMapEntry{i, false});
        to_index.emplace((modulus - elt) % modulus, SlotMapEntry{i, true});
    }
    std::vector<SlotMapEntry> map(slots);
    for (std::size_t i = 0; i < slots; ++i) {
        const std::uint64_t elt =
            pow_mod_u64(from_generator, static_cast<std::uint64_t>(i), modulus);
        const auto found = to_index.find(elt);
        if (found == to_index.end()) {
            throw std::runtime_error(
                "cannot map Hippo CKKS slot order to Phantom slot order");
        }
        map[i] = found->second;
    }
    return map;
}

std::vector<std::complex<double>> hippo_slots_to_phantom_slots(
    const GpuCkksLevelInfo& level,
    const std::vector<std::complex<double>>& values) {
    const std::size_t slots = level.poly_modulus_degree / 2;
    if (values.size() > slots) {
        throw std::invalid_argument("Phantom adapter slot input is too large");
    }
    constexpr std::uint64_t kPhantomSlotGenerator = 5;
    const auto map = make_slot_map(
        level.poly_modulus_degree, level.slot_generator,
        kPhantomSlotGenerator);
    std::vector<std::complex<double>> phantom_values(slots, {0.0, 0.0});
    for (std::size_t i = 0; i < values.size(); ++i) {
        phantom_values[map[i].phantom_slot] =
            map[i].conjugate ? std::conj(values[i]) : values[i];
    }
    return phantom_values;
}

std::vector<std::complex<double>> phantom_slots_to_hippo_slots(
    const GpuCkksLevelInfo& level,
    const std::vector<std::complex<double>>& values) {
    const std::size_t slots = level.poly_modulus_degree / 2;
    if (values.size() < slots) {
        throw std::invalid_argument("Phantom adapter decoded too few slots");
    }
    constexpr std::uint64_t kPhantomSlotGenerator = 5;
    const auto map = make_slot_map(
        level.poly_modulus_degree, level.slot_generator,
        kPhantomSlotGenerator);
    std::vector<std::complex<double>> hippo_values(slots, {0.0, 0.0});
    for (std::size_t i = 0; i < slots; ++i) {
        const auto value = values[map[i].phantom_slot];
        hippo_values[i] = map[i].conjugate ? std::conj(value) : value;
    }
    return hippo_values;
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
        level.chain_index = index;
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

std::vector<std::uint64_t> download_phantom_plain_prefix(
    const PhantomPlaintext& plaintext,
    std::size_t word_count) {
    std::vector<std::uint64_t> coeffs(word_count, 0);
    check_cuda_runtime(
        cudaMemcpy(
            coeffs.data(), plaintext.data(),
            word_count * sizeof(std::uint64_t),
            cudaMemcpyDeviceToHost),
        "download Phantom plaintext");
    return coeffs;
}

PhantomNativeGpuBackendBundle make_bundle(
    PhantomCkksParameters parameters,
    const std::vector<std::uint8_t>* serialized_secret_key) {
    parameters.generate_public_key = false;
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
    PhantomGpuCkksBackend runtime_backend(runtime, std::move(backend));
    return PhantomNativeGpuBackendBundle(
        std::move(runtime), std::move(runtime_backend), std::move(secret_values),
        std::move(payload));
}

}  // namespace

PhantomGpuCkksBackend::PhantomGpuCkksBackend(
    std::shared_ptr<PhantomCkksRuntime> runtime,
    NativeGpuCkksBackend native_backend)
    : runtime_(std::move(runtime)),
      native_backend_(std::move(native_backend)) {
    if (!runtime_) {
        throw std::invalid_argument("Phantom GPU CKKS backend needs a runtime");
    }
}

const char* PhantomGpuCkksBackend::backend_name() const noexcept {
    return "phantom-gpu-ckks-adapter";
}

GpuBackendParmsId PhantomGpuCkksBackend::first_parms_id() const {
    return native_backend_.first_parms_id();
}

GpuBackendParmsId PhantomGpuCkksBackend::next_parms_id(
    GpuBackendParmsId parms_id) const {
    return native_backend_.next_parms_id(parms_id);
}

GpuCkksLevelInfo PhantomGpuCkksBackend::level_info(
    GpuBackendParmsId parms_id) const {
    return native_backend_.level_info(parms_id);
}

const gpu::GpuCkksContext& PhantomGpuCkksBackend::gpu_context(
    GpuBackendParmsId parms_id) const {
    return native_backend_.gpu_context(parms_id);
}

bool PhantomGpuCkksBackend::has_secret_key() const noexcept {
    return native_backend_.has_secret_key();
}

gpu::GpuDeviceRnsPolynomial PhantomGpuCkksBackend::upload_secret_key_ntt(
    GpuBackendParmsId parms_id) const {
    return native_backend_.upload_secret_key_ntt(parms_id);
}

GpuCkksPlaintext PhantomGpuCkksBackend::encode_coefficients(
    GpuBackendParmsId parms_id,
    const std::vector<std::uint64_t>& coeffs,
    double scale,
    bool output_ntt_form) const {
    return native_backend_.encode_coefficients(
        parms_id, coeffs, scale, output_ntt_form);
}

std::size_t PhantomGpuCkksBackend::phantom_chain_index(
    GpuBackendParmsId parms_id) const {
    return native_backend_.level_info(parms_id).chain_index;
}

GpuCkksPlaintext PhantomGpuCkksBackend::encode_slots(
    GpuBackendParmsId parms_id,
    const std::vector<std::complex<double>>& values,
    double scale) const {
    const auto level = native_backend_.level_info(parms_id);
    const std::vector<std::complex<double>> phantom_values =
        hippo_slots_to_phantom_slots(level, values);
    PhantomPlaintext plaintext = runtime_->encode_complex(
        phantom_values, scale, phantom_chain_index(parms_id));

    GpuCkksPlaintext out;
    out.parms_id = parms_id;
    out.scale = scale;
    out.is_ntt_form = true;
    out.coeffs = download_phantom_plain_prefix(
        plaintext, level.poly_modulus_degree * level.coeff_moduli.size());
    return out;
}

std::vector<std::complex<double>>
PhantomGpuCkksBackend::decode_slots_from_ntt_poly(
    GpuBackendParmsId parms_id,
    const std::vector<std::uint64_t>& plain_ntt,
    double scale) const {
    const auto level = native_backend_.level_info(parms_id);
    const std::size_t word_count =
        level.poly_modulus_degree * level.coeff_moduli.size();
    if (plain_ntt.size() != word_count) {
        throw std::invalid_argument(
            "Phantom adapter plaintext decode shape mismatch");
    }

    PhantomPlaintext plaintext = runtime_->encode_complex(
        std::vector<std::complex<double>>{{0.0, 0.0}},
        scale, phantom_chain_index(parms_id));
    check_cuda_runtime(
        cudaMemcpy(
            plaintext.data(), plain_ntt.data(),
            word_count * sizeof(std::uint64_t),
            cudaMemcpyHostToDevice),
        "upload Phantom plaintext");
    std::vector<std::complex<double>> decoded =
        runtime_->decode_complex(plaintext);
    return phantom_slots_to_hippo_slots(level, decoded);
}

std::vector<std::vector<std::uint64_t>>
PhantomGpuCkksBackend::encrypt_zero_rlwe(
    GpuBackendParmsId parms_id,
    double scale) const {
    PhantomPlaintext zero = runtime_->encode_complex(
        std::vector<std::complex<double>>{{0.0, 0.0}},
        scale, phantom_chain_index(parms_id));
    PhantomCiphertext ciphertext = runtime_->encrypt_symmetric(zero);
    auto gpu_ciphertext = import_phantom_ciphertext_to_gpu(ciphertext);
    return gpu::gpu_download_rlwe_ciphertext(gpu_ciphertext);
}

std::vector<std::uint64_t> PhantomGpuCkksBackend::decrypt_rlwe_to_coeffs(
    GpuBackendParmsId parms_id,
    const std::vector<std::vector<std::uint64_t>>& components_ntt,
    double scale) const {
    std::vector<std::uint64_t> coeffs =
        decrypt_rlwe_to_ntt_poly(parms_id, components_ntt, scale);
    gpu::gpu_inverse_seal_ntt_inplace(gpu_context(parms_id), coeffs);
    return coeffs;
}

std::vector<std::uint64_t> PhantomGpuCkksBackend::decrypt_rlwe_to_ntt_poly(
    GpuBackendParmsId parms_id,
    const std::vector<std::vector<std::uint64_t>>& components_ntt,
    double scale) const {
    auto device_ciphertext = gpu::gpu_upload_rlwe_ciphertext(
        gpu_context(parms_id), components_ntt, true, scale);
    return decrypt_device_rlwe_to_ntt_poly(parms_id, device_ciphertext);
}

std::vector<std::uint64_t>
PhantomGpuCkksBackend::decrypt_device_rlwe_to_ntt_poly(
    GpuBackendParmsId parms_id,
    const gpu::GpuDeviceRlweCiphertext& ciphertext_ntt) const {
    const auto level = native_backend_.level_info(parms_id);
    PhantomCiphertext phantom_ciphertext;
    export_gpu_ciphertext_to_phantom(
        runtime_->context(), ciphertext_ntt, phantom_chain_index(parms_id),
        phantom_ciphertext);
    PhantomPlaintext plaintext = runtime_->decrypt(phantom_ciphertext);
    return download_phantom_plain_prefix(
        plaintext, level.poly_modulus_degree * level.coeff_moduli.size());
}

bool PhantomGpuCkksBackend::has_phantom_evaluation_keys() const noexcept {
    return runtime_ && runtime_->parameters().generate_evaluation_keys;
}

PhantomCiphertext PhantomGpuCkksBackend::export_ciphertext(
    GpuBackendParmsId parms_id,
    const gpu::GpuDeviceRlweCiphertext& ciphertext) const {
    PhantomCiphertext phantom_ciphertext;
    export_gpu_ciphertext_to_phantom(
        runtime_->context(), ciphertext, phantom_chain_index(parms_id),
        phantom_ciphertext);
    return phantom_ciphertext;
}

std::shared_ptr<gpu::GpuDeviceRlweCiphertext>
PhantomGpuCkksBackend::import_ciphertext(
    const PhantomCiphertext& ciphertext) const {
    return std::make_shared<gpu::GpuDeviceRlweCiphertext>(
        import_phantom_ciphertext_to_gpu(ciphertext));
}

GpuPackedRlweCiphertexts PhantomGpuCkksBackend::add_ciphertexts(
    const GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs) const {
    if (lhs.parms_id != rhs.parms_id ||
        lhs.ciphertexts.size() != rhs.ciphertexts.size()) {
        throw std::invalid_argument("Phantom add ciphertext pack mismatch");
    }
    GpuPackedRlweCiphertexts output;
    output.parms_id = lhs.parms_id;
    output.scale = lhs.scale;
    output.ciphertexts.reserve(lhs.ciphertexts.size());
    for (std::size_t i = 0; i < lhs.ciphertexts.size(); ++i) {
        if (!lhs.ciphertexts[i] || !rhs.ciphertexts[i]) {
            throw std::invalid_argument("Phantom add saw an empty ciphertext");
        }
        PhantomCiphertext sum =
            export_ciphertext(lhs.parms_id, *lhs.ciphertexts[i]);
        PhantomCiphertext rhs_ct =
            export_ciphertext(rhs.parms_id, *rhs.ciphertexts[i]);
        sum.set_scale(lhs.scale);
        rhs_ct.set_scale(lhs.scale);
        phantom::add_inplace(runtime_->context(), sum, rhs_ct);
        output.ciphertexts.push_back(import_ciphertext(sum));
    }
    if (!output.ciphertexts.empty()) {
        output.scale = output.ciphertexts.front()->scale;
    }
    return output;
}

GpuPackedRlweCiphertexts PhantomGpuCkksBackend::multiply_ciphertexts(
    const GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs) const {
    if (lhs.parms_id != rhs.parms_id ||
        lhs.ciphertexts.size() != rhs.ciphertexts.size()) {
        throw std::invalid_argument("Phantom multiply ciphertext pack mismatch");
    }
    GpuPackedRlweCiphertexts output;
    output.parms_id = lhs.parms_id;
    output.scale = lhs.scale * rhs.scale;
    output.ciphertexts.reserve(lhs.ciphertexts.size());
    for (std::size_t i = 0; i < lhs.ciphertexts.size(); ++i) {
        if (!lhs.ciphertexts[i] || !rhs.ciphertexts[i]) {
            throw std::invalid_argument(
                "Phantom multiply saw an empty ciphertext");
        }
        PhantomCiphertext product =
            export_ciphertext(lhs.parms_id, *lhs.ciphertexts[i]);
        PhantomCiphertext rhs_ct =
            export_ciphertext(rhs.parms_id, *rhs.ciphertexts[i]);
        const double common_scale = std::sqrt(lhs.scale * rhs.scale);
        product.set_scale(common_scale);
        rhs_ct.set_scale(common_scale);
        phantom::multiply_inplace(runtime_->context(), product, rhs_ct);
        output.ciphertexts.push_back(import_ciphertext(product));
    }
    if (!output.ciphertexts.empty()) {
        output.scale = output.ciphertexts.front()->scale;
    }
    return output;
}

GpuPackedRlweCiphertexts PhantomGpuCkksBackend::relinearize_ciphertexts(
    const GpuPackedRlweCiphertexts& ciphertexts) const {
    if (!has_phantom_evaluation_keys()) {
        throw std::logic_error("Phantom relinearize needs evaluation keys");
    }
    GpuPackedRlweCiphertexts output;
    output.parms_id = ciphertexts.parms_id;
    output.scale = ciphertexts.scale;
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument(
                "Phantom relinearize saw an empty ciphertext");
        }
        PhantomCiphertext relin =
            export_ciphertext(ciphertexts.parms_id, *ciphertext);
        phantom::relinearize_inplace(
            runtime_->context(), relin, runtime_->relin_key());
        output.ciphertexts.push_back(import_ciphertext(relin));
    }
    if (!output.ciphertexts.empty()) {
        output.scale = output.ciphertexts.front()->scale;
    }
    return output;
}

GpuPackedRlweCiphertexts
PhantomGpuCkksBackend::multiply_and_relinearize_ciphertexts(
    const GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs) const {
    if (!has_phantom_evaluation_keys()) {
        throw std::logic_error("Phantom multiply/relinearize needs evaluation keys");
    }
    if (lhs.parms_id != rhs.parms_id ||
        lhs.ciphertexts.size() != rhs.ciphertexts.size()) {
        throw std::invalid_argument(
            "Phantom multiply/relinearize ciphertext pack mismatch");
    }
    GpuPackedRlweCiphertexts output;
    output.parms_id = lhs.parms_id;
    output.scale = lhs.scale * rhs.scale;
    output.ciphertexts.reserve(lhs.ciphertexts.size());
    for (std::size_t i = 0; i < lhs.ciphertexts.size(); ++i) {
        if (!lhs.ciphertexts[i] || !rhs.ciphertexts[i]) {
            throw std::invalid_argument(
                "Phantom multiply/relinearize saw an empty ciphertext");
        }
        PhantomCiphertext product =
            export_ciphertext(lhs.parms_id, *lhs.ciphertexts[i]);
        PhantomCiphertext rhs_ct =
            export_ciphertext(rhs.parms_id, *rhs.ciphertexts[i]);
        const double common_scale = std::sqrt(lhs.scale * rhs.scale);
        product.set_scale(common_scale);
        rhs_ct.set_scale(common_scale);
        phantom::multiply_and_relin_inplace(
            runtime_->context(), product, rhs_ct, runtime_->relin_key());
        output.ciphertexts.push_back(import_ciphertext(product));
    }
    if (!output.ciphertexts.empty()) {
        output.scale = output.ciphertexts.front()->scale;
    }
    return output;
}

GpuPackedRlweCiphertexts PhantomGpuCkksBackend::rescale_ciphertexts_to_next(
    const GpuPackedRlweCiphertexts& ciphertexts) const {
    GpuPackedRlweCiphertexts output;
    output.parms_id = next_parms_id(ciphertexts.parms_id);
    output.scale = ciphertexts.scale;
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument("Phantom rescale saw an empty ciphertext");
        }
        PhantomCiphertext rescaled =
            export_ciphertext(ciphertexts.parms_id, *ciphertext);
        phantom::rescale_to_next_inplace(runtime_->context(), rescaled);
        output.ciphertexts.push_back(import_ciphertext(rescaled));
    }
    if (!output.ciphertexts.empty()) {
        output.scale = output.ciphertexts.front()->scale;
    }
    return output;
}

GpuPackedRlweCiphertexts
PhantomGpuCkksBackend::mod_switch_ciphertexts_to_next(
    const GpuPackedRlweCiphertexts& ciphertexts) const {
    GpuPackedRlweCiphertexts output;
    output.parms_id = next_parms_id(ciphertexts.parms_id);
    output.scale = ciphertexts.scale;
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument(
                "Phantom mod-switch saw an empty ciphertext");
        }
        PhantomCiphertext switched =
            export_ciphertext(ciphertexts.parms_id, *ciphertext);
        phantom::mod_switch_to_next_inplace(runtime_->context(), switched);
        output.ciphertexts.push_back(import_ciphertext(switched));
    }
    if (!output.ciphertexts.empty()) {
        output.scale = output.ciphertexts.front()->scale;
    }
    return output;
}

GpuPackedRlweCiphertexts PhantomGpuCkksBackend::apply_galois_ciphertexts(
    const GpuPackedRlweCiphertexts& ciphertexts,
    std::uint32_t galois_elt) const {
    if (!has_phantom_evaluation_keys()) {
        throw std::logic_error("Phantom Galois needs evaluation keys");
    }
    GpuPackedRlweCiphertexts output;
    output.parms_id = ciphertexts.parms_id;
    output.scale = ciphertexts.scale;
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument("Phantom Galois saw an empty ciphertext");
        }
        PhantomCiphertext galois =
            export_ciphertext(ciphertexts.parms_id, *ciphertext);
        phantom::apply_galois_inplace(
            runtime_->context(), galois, galois_elt, runtime_->galois_key());
        output.ciphertexts.push_back(import_ciphertext(galois));
    }
    if (!output.ciphertexts.empty()) {
        output.scale = output.ciphertexts.front()->scale;
    }
    return output;
}

GpuPackedRlweCiphertexts PhantomGpuCkksBackend::rotate_ciphertexts(
    const GpuPackedRlweCiphertexts& ciphertexts,
    int steps) const {
    if (!has_phantom_evaluation_keys()) {
        throw std::logic_error("Phantom rotate needs evaluation keys");
    }
    GpuPackedRlweCiphertexts output;
    output.parms_id = ciphertexts.parms_id;
    output.scale = ciphertexts.scale;
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument("Phantom rotate saw an empty ciphertext");
        }
        PhantomCiphertext rotated =
            export_ciphertext(ciphertexts.parms_id, *ciphertext);
        phantom::rotate_inplace(
            runtime_->context(), rotated, steps, runtime_->galois_key());
        output.ciphertexts.push_back(import_ciphertext(rotated));
    }
    if (!output.ciphertexts.empty()) {
        output.scale = output.ciphertexts.front()->scale;
    }
    return output;
}

PhantomNativeGpuBackendBundle::PhantomNativeGpuBackendBundle(
    std::shared_ptr<PhantomCkksRuntime> runtime,
    PhantomGpuCkksBackend runtime_backend,
    std::vector<int> recovered_secret_values,
    std::vector<std::uint8_t> secret_payload)
    : phantom_runtime(std::move(runtime)),
      backend(std::move(runtime_backend)),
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
