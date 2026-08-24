#include "phantom_gpu_ckks_backend.hpp"

#include "gpu_ckks_core.hpp"
#include "phantom_ckks_runtime.hpp"

#include <cuda_runtime.h>
#include <evaluate.cuh>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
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

void synchronize_per_thread_stream(const char* label) {
    check_cuda_runtime(cudaStreamSynchronize(cudaStreamPerThread), label);
}

void synchronize_legacy_stream(const char* label) {
    check_cuda_runtime(cudaStreamSynchronize(cudaStreamLegacy), label);
}

void synchronize_phantom_stream(const char* label) {
    check_cuda_runtime(cudaStreamSynchronize(cudaStreamPerThread), label);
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

struct PhantomResidentCiphertexts final : GpuPackedCiphertextResidency {
    GpuBackendParmsId parms_id{};
    double scale = 1.0;
    std::vector<PhantomCiphertext> ciphertexts;
};

const PhantomResidentCiphertexts* phantom_resident_or_null(
    const GpuPackedRlweCiphertexts& packed) {
    if (!packed.resident_ciphertexts) {
        return nullptr;
    }
    return dynamic_cast<const PhantomResidentCiphertexts*>(
        packed.resident_ciphertexts.get());
}

std::shared_ptr<PhantomResidentCiphertexts> make_phantom_resident(
    GpuBackendParmsId parms_id,
    double scale,
    std::vector<PhantomCiphertext> ciphertexts) {
    auto resident = std::make_shared<PhantomResidentCiphertexts>();
    resident->parms_id = parms_id;
    resident->scale = scale;
    resident->ciphertexts = std::move(ciphertexts);
    if (!resident->ciphertexts.empty()) {
        resident->scale = resident->ciphertexts.front().scale();
    }
    return resident;
}

bool env_enabled_or_default(const char* name, bool default_value) {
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

std::size_t env_size_or_default(const char* name, std::size_t default_value) {
    const char* env = std::getenv(name);
    if (env == nullptr || *env == '\0') {
        return default_value;
    }
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(env, &end, 10);
    if (end == env || parsed == 0) {
        return default_value;
    }
    return static_cast<std::size_t>(parsed);
}

int normalize_rotation_step(long long step, std::size_t slot_count) {
    const long long slots = static_cast<long long>(slot_count);
    long long normalized = step % slots;
    if (normalized < 0) {
        normalized += slots;
    }
    return static_cast<int>(normalized);
}

std::vector<int> expand_iterative_rotate_add_steps(
    const std::vector<int>& steps,
    std::size_t slot_count,
    std::size_t max_expanded_steps) {
    if (steps.empty() || slot_count == 0) {
        return {};
    }
    std::vector<int> offsets{0};
    for (const int step : steps) {
        const std::size_t previous_count = offsets.size();
        if (previous_count > max_expanded_steps) {
            return {};
        }
        offsets.reserve(std::min(
            max_expanded_steps + 1, previous_count * std::size_t{2}));
        for (std::size_t i = 0; i < previous_count; ++i) {
            offsets.push_back(normalize_rotation_step(
                static_cast<long long>(offsets[i]) + step, slot_count));
            if (offsets.size() > max_expanded_steps + 1) {
                return {};
            }
        }
        std::sort(offsets.begin(), offsets.end());
        const auto unique_end = std::unique(offsets.begin(), offsets.end());
        if (unique_end != offsets.end()) {
            return {};
        }
    }
    offsets.erase(
        std::remove(offsets.begin(), offsets.end(), 0), offsets.end());
    return offsets;
}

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
                "cannot map Chameleon CKKS slot order to Phantom slot order");
        }
        map[i] = found->second;
    }
    return map;
}

const std::vector<SlotMapEntry>& cached_slot_map(
    std::size_t poly_modulus_degree,
    std::uint64_t from_generator,
    std::uint64_t to_generator) {
    using SlotMapKey =
        std::tuple<std::size_t, std::uint64_t, std::uint64_t>;
    static std::mutex cache_mutex;
    static std::map<SlotMapKey, std::vector<SlotMapEntry>> cache;
    const SlotMapKey key{
        poly_modulus_degree, from_generator, to_generator};
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto found = cache.find(key);
    if (found == cache.end()) {
        found = cache.emplace(
            key,
            make_slot_map(
                poly_modulus_degree, from_generator, to_generator))
                    .first;
    }
    return found->second;
}

std::vector<std::complex<double>> chameleon_slots_to_phantom_slots(
    const GpuCkksLevelInfo& level,
    const std::vector<std::complex<double>>& values) {
    const std::size_t slots = level.poly_modulus_degree / 2;
    if (values.size() > slots) {
        throw std::invalid_argument("Phantom adapter slot input is too large");
    }
    constexpr std::uint64_t kPhantomSlotGenerator = 5;
    const auto& map = cached_slot_map(
        level.poly_modulus_degree, level.slot_generator,
        kPhantomSlotGenerator);
    std::vector<std::complex<double>> phantom_values(slots, {0.0, 0.0});
    for (std::size_t i = 0; i < values.size(); ++i) {
        phantom_values[map[i].phantom_slot] =
            map[i].conjugate ? std::conj(values[i]) : values[i];
    }
    return phantom_values;
}

std::vector<std::complex<double>> phantom_slots_to_chameleon_slots(
    const GpuCkksLevelInfo& level,
    const std::vector<std::complex<double>>& values) {
    const std::size_t slots = level.poly_modulus_degree / 2;
    if (values.size() < slots) {
        throw std::invalid_argument("Phantom adapter decoded too few slots");
    }
    constexpr std::uint64_t kPhantomSlotGenerator = 5;
    const auto& map = cached_slot_map(
        level.poly_modulus_degree, level.slot_generator,
        kPhantomSlotGenerator);
    std::vector<std::complex<double>> chameleon_values(slots, {0.0, 0.0});
    for (std::size_t i = 0; i < slots; ++i) {
        const auto value = values[map[i].phantom_slot];
        chameleon_values[i] = map[i].conjugate ? std::conj(value) : value;
    }
    return chameleon_values;
}

std::vector<std::vector<std::complex<double>>>
pack_real_slot_shares_to_phantom_order(
    const GpuCkksLevelInfo& level,
    const std::vector<std::vector<double>>& p0_slot_batches,
    const std::vector<std::vector<double>>& p1_slot_batches) {
    if (p0_slot_batches.empty() ||
        p0_slot_batches.size() != p1_slot_batches.size()) {
        throw std::invalid_argument(
            "Phantom real slot share batch shape mismatch");
    }
    const std::size_t slots = level.poly_modulus_degree / 2;
    constexpr std::uint64_t kPhantomSlotGenerator = 5;
    const auto& map = cached_slot_map(
        level.poly_modulus_degree, level.slot_generator,
        kPhantomSlotGenerator);
    std::vector<std::vector<std::complex<double>>> phantom_batches;
    phantom_batches.assign(
        p0_slot_batches.size(),
        std::vector<std::complex<double>>(slots, {0.0, 0.0}));
    for (std::size_t ct_index = 0; ct_index < p0_slot_batches.size();
         ++ct_index) {
        if (p0_slot_batches[ct_index].size() != slots ||
            p1_slot_batches[ct_index].size() != slots) {
            throw std::invalid_argument(
                "Phantom real slot share vector shape mismatch");
        }
        for (std::size_t slot = 0; slot < slots; ++slot) {
            const double value =
                p0_slot_batches[ct_index][slot] +
                p1_slot_batches[ct_index][slot];
            phantom_batches[ct_index][map[slot].phantom_slot] =
                {value, 0.0};
        }
    }
    return phantom_batches;
}

std::vector<double> phantom_slots_to_chameleon_real_slots(
    const GpuCkksLevelInfo& level,
    const std::vector<std::complex<double>>& values) {
    const std::size_t slots = level.poly_modulus_degree / 2;
    if (values.size() < slots) {
        throw std::invalid_argument("Phantom adapter decoded too few slots");
    }
    constexpr std::uint64_t kPhantomSlotGenerator = 5;
    const auto& map = cached_slot_map(
        level.poly_modulus_degree, level.slot_generator,
        kPhantomSlotGenerator);
    std::vector<double> chameleon_values(slots, 0.0);
    for (std::size_t i = 0; i < slots; ++i) {
        const auto value = values[map[i].phantom_slot];
        chameleon_values[i] = map[i].conjugate ? std::conj(value).real()
                                           : value.real();
    }
    return chameleon_values;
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
        cudaMemcpyAsync(
            coeffs.data(), plaintext.data(),
            word_count * sizeof(std::uint64_t),
            cudaMemcpyDeviceToHost,
            cudaStreamPerThread),
        "download Phantom plaintext");
    check_cuda_runtime(
        cudaStreamSynchronize(cudaStreamPerThread),
        "synchronize Phantom plaintext download");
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
        chameleon_slots_to_phantom_slots(level, values);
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
        cudaMemcpyAsync(
            plaintext.data(), plain_ntt.data(),
            word_count * sizeof(std::uint64_t),
            cudaMemcpyHostToDevice,
            cudaStreamPerThread),
        "upload Phantom plaintext");
    synchronize_per_thread_stream("synchronize Phantom plaintext upload");
    std::vector<std::complex<double>> decoded =
        runtime_->decode_complex(plaintext);
    return phantom_slots_to_chameleon_slots(level, decoded);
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

GpuPackedRlweCiphertexts PhantomGpuCkksBackend::encrypt_symmetric_slot_batch(
    GpuBackendParmsId parms_id,
    const std::vector<std::vector<std::complex<double>>>& slot_batches,
    double scale) const {
    if (slot_batches.empty()) {
        throw std::invalid_argument("Phantom slot batch must not be empty");
    }
    const auto level = native_backend_.level_info(parms_id);
    const std::size_t slots = level.poly_modulus_degree / 2;
    const std::size_t chain_index = phantom_chain_index(parms_id);

    std::vector<std::vector<std::complex<double>>> phantom_slot_batches;
    phantom_slot_batches.reserve(slot_batches.size());
    for (const auto& values : slot_batches) {
        if (values.size() != slots) {
            throw std::invalid_argument(
                "Phantom slot batch vector shape mismatch");
        }
        phantom_slot_batches.push_back(
            chameleon_slots_to_phantom_slots(level, values));
    }
    const std::vector<PhantomPlaintext> plaintexts =
        runtime_->encode_complex_batch(phantom_slot_batches, scale, chain_index);
    std::vector<PhantomCiphertext> phantom_ciphertexts =
        runtime_->encrypt_symmetric_batch(plaintexts);

    return make_packed_from_phantom(
        parms_id, scale, std::move(phantom_ciphertexts),
        "synchronize Phantom slot batch encrypt imports");
}

GpuPackedRlweCiphertexts
PhantomGpuCkksBackend::encrypt_symmetric_real_slot_share_batch(
    GpuBackendParmsId parms_id,
    const std::vector<std::vector<double>>& p0_slot_batches,
    const std::vector<std::vector<double>>& p1_slot_batches,
    double scale) const {
    const auto level = native_backend_.level_info(parms_id);
    const std::size_t chain_index = phantom_chain_index(parms_id);
    const auto phantom_slot_batches =
        pack_real_slot_shares_to_phantom_order(
            level, p0_slot_batches, p1_slot_batches);
    const std::vector<PhantomPlaintext> plaintexts =
        runtime_->encode_complex_batch(
            phantom_slot_batches, scale, chain_index);
    std::vector<PhantomCiphertext> phantom_ciphertexts =
        runtime_->encrypt_symmetric_batch(plaintexts);

    return make_packed_from_phantom(
        parms_id, scale, std::move(phantom_ciphertexts),
        "synchronize Phantom real slot share batch encrypt imports");
}

std::vector<std::vector<std::complex<double>>>
PhantomGpuCkksBackend::decrypt_decode_slot_batch(
    const GpuPackedRlweCiphertexts& ciphertexts) const {
    if (ciphertexts.ciphertexts.empty()) {
        return {};
    }
    const auto level = native_backend_.level_info(ciphertexts.parms_id);
    const std::size_t slots = level.poly_modulus_degree / 2;
    std::vector<PhantomCiphertext> phantom_ciphertexts =
        materialize_phantom_ciphertexts(
            ciphertexts, "Phantom slot batch decrypt");

    std::vector<PhantomPlaintext> plaintexts =
        runtime_->decrypt_batch(phantom_ciphertexts);
    std::vector<std::vector<std::complex<double>>> decoded_batches =
        runtime_->decode_complex_batch(plaintexts);
    for (auto& decoded : decoded_batches) {
        decoded = phantom_slots_to_chameleon_slots(level, decoded);
        if (decoded.size() != slots) {
            throw std::runtime_error(
                "Phantom slot batch decode produced the wrong slot count");
        }
    }
    return decoded_batches;
}

std::vector<std::vector<double>>
PhantomGpuCkksBackend::decrypt_decode_real_slot_batch(
    const GpuPackedRlweCiphertexts& ciphertexts) const {
    if (ciphertexts.ciphertexts.empty()) {
        return {};
    }
    const auto level = native_backend_.level_info(ciphertexts.parms_id);
    const std::size_t slots = level.poly_modulus_degree / 2;
    std::vector<PhantomCiphertext> phantom_ciphertexts =
        materialize_phantom_ciphertexts(
            ciphertexts, "Phantom real slot batch decrypt");

    std::vector<PhantomPlaintext> plaintexts =
        runtime_->decrypt_batch(phantom_ciphertexts);
    const auto decoded_batches = runtime_->decode_complex_batch(plaintexts);
    std::vector<std::vector<double>> real_batches;
    real_batches.reserve(decoded_batches.size());
    for (const auto& decoded : decoded_batches) {
        std::vector<double> real_slots =
            phantom_slots_to_chameleon_real_slots(level, decoded);
        if (real_slots.size() != slots) {
            throw std::runtime_error(
                "Phantom real slot batch decode produced the wrong slot count");
        }
        real_batches.push_back(std::move(real_slots));
    }
    return real_batches;
}

bool PhantomGpuCkksBackend::has_phantom_evaluation_keys() const noexcept {
    return runtime_ && runtime_->parameters().generate_evaluation_keys;
}

PhantomCiphertext PhantomGpuCkksBackend::export_ciphertext(
    GpuBackendParmsId parms_id,
    const gpu::GpuDeviceRlweCiphertext& ciphertext) const {
    synchronize_legacy_stream("synchronize Chameleon ciphertext producer");
    PhantomCiphertext phantom_ciphertext =
        export_ciphertext_async(parms_id, ciphertext);
    synchronize_per_thread_stream("synchronize Phantom ciphertext export");
    return phantom_ciphertext;
}

std::shared_ptr<gpu::GpuDeviceRlweCiphertext>
PhantomGpuCkksBackend::import_ciphertext(
    const PhantomCiphertext& ciphertext) const {
    auto imported = import_ciphertext_async(ciphertext);
    synchronize_per_thread_stream("synchronize Phantom ciphertext import");
    return imported;
}

PhantomCiphertext PhantomGpuCkksBackend::export_ciphertext_async(
    GpuBackendParmsId parms_id,
    const gpu::GpuDeviceRlweCiphertext& ciphertext) const {
    if (ciphertext.empty() || ciphertext.component_count() == 0) {
        throw std::invalid_argument("cannot export an empty GPU ciphertext");
    }
    PhantomCiphertext phantom_ciphertext;
    phantom_ciphertext.resize(
        runtime_->context(), phantom_chain_index(parms_id),
        ciphertext.component_count(), cudaStreamPerThread);
    phantom_ciphertext.set_scale(ciphertext.scale);
    phantom_ciphertext.set_ntt_form(ciphertext.is_ntt_form);
    check_cuda_runtime(
        cudaMemcpyAsync(
            phantom_ciphertext.data(), ciphertext.data(),
            ciphertext.word_count() * sizeof(std::uint64_t),
            cudaMemcpyDeviceToDevice, cudaStreamPerThread),
        "async copy Chameleon GPU ciphertext to Phantom ciphertext");
    return phantom_ciphertext;
}

std::shared_ptr<gpu::GpuDeviceRlweCiphertext>
PhantomGpuCkksBackend::import_ciphertext_async(
    const PhantomCiphertext& ciphertext) const {
    if (ciphertext.size() == 0 || ciphertext.data() == nullptr) {
        throw std::invalid_argument("cannot import an empty Phantom ciphertext");
    }
    auto imported = std::make_shared<gpu::GpuDeviceRlweCiphertext>(
        ciphertext.size(), ciphertext.poly_modulus_degree(),
        ciphertext.coeff_modulus_size());
    imported->is_ntt_form = ciphertext.is_ntt_form();
    imported->scale = ciphertext.scale();
    check_cuda_runtime(
        cudaMemcpyAsync(
            imported->data(), ciphertext.data(),
            imported->word_count() * sizeof(std::uint64_t),
            cudaMemcpyDeviceToDevice, cudaStreamPerThread),
        "async copy Phantom ciphertext to Chameleon GPU ciphertext");
    return imported;
}

void PhantomGpuCkksBackend::copy_ciphertext_to_existing_async(
    const PhantomCiphertext& source,
    gpu::GpuDeviceRlweCiphertext& destination) const {
    if (source.size() == 0 || source.data() == nullptr ||
        destination.empty()) {
        throw std::invalid_argument("cannot copy an empty Phantom ciphertext");
    }
    if (destination.component_count() != source.size() ||
        destination.poly_modulus_degree() != source.poly_modulus_degree() ||
        destination.tower_count() != source.coeff_modulus_size()) {
        throw std::invalid_argument(
            "Phantom ciphertext copy destination shape mismatch");
    }
    destination.is_ntt_form = source.is_ntt_form();
    destination.scale = source.scale();
    check_cuda_runtime(
        cudaMemcpyAsync(
            destination.data(), source.data(),
            destination.word_count() * sizeof(std::uint64_t),
            cudaMemcpyDeviceToDevice, cudaStreamPerThread),
        "async copy Phantom ciphertext into existing Chameleon ciphertext");
}

std::vector<PhantomCiphertext>
PhantomGpuCkksBackend::materialize_phantom_ciphertexts(
    const GpuPackedRlweCiphertexts& ciphertexts,
    const char* label) const {
    if (const auto* resident = phantom_resident_or_null(ciphertexts)) {
        if (resident->parms_id != ciphertexts.parms_id) {
            throw std::invalid_argument(
                std::string(label) + " Phantom resident parms_id mismatch");
        }
        if (!ciphertexts.ciphertexts.empty() &&
            resident->ciphertexts.size() != ciphertexts.ciphertexts.size()) {
            throw std::invalid_argument(
                std::string(label) + " Phantom resident count mismatch");
        }
        return resident->ciphertexts;
    }

    std::vector<PhantomCiphertext> phantom_ciphertexts;
    phantom_ciphertexts.reserve(ciphertexts.ciphertexts.size());
    synchronize_legacy_stream(
        (std::string("synchronize ") + label +
         " Chameleon ciphertext producers").c_str());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument(
                std::string(label) + " saw an empty ciphertext");
        }
        phantom_ciphertexts.push_back(
            export_ciphertext_async(ciphertexts.parms_id, *ciphertext));
    }
    synchronize_per_thread_stream(
        (std::string("synchronize ") + label + " Phantom exports").c_str());
    return phantom_ciphertexts;
}

void PhantomGpuCkksBackend::attach_phantom_residency(
    GpuPackedRlweCiphertexts& packed,
    std::vector<PhantomCiphertext> phantom_ciphertexts) const {
    packed.resident_ciphertexts = make_phantom_resident(
        packed.parms_id, packed.scale, std::move(phantom_ciphertexts));
    if (const auto* resident = phantom_resident_or_null(packed);
        resident != nullptr && !resident->ciphertexts.empty()) {
        packed.scale = resident->ciphertexts.front().scale();
    }
}

GpuPackedRlweCiphertexts PhantomGpuCkksBackend::make_packed_from_phantom(
    GpuBackendParmsId parms_id,
    double scale,
    std::vector<PhantomCiphertext> phantom_ciphertexts,
    const char* sync_label) const {
    GpuPackedRlweCiphertexts output;
    output.parms_id = parms_id;
    output.scale = scale;
    output.resident_ciphertexts = make_phantom_resident(
        parms_id, scale, std::move(phantom_ciphertexts));
    const auto* resident = phantom_resident_or_null(output);
    if (resident == nullptr) {
        throw std::runtime_error("failed to attach Phantom ciphertext residency");
    }
    output.ciphertexts.reserve(resident->ciphertexts.size());
    for (const auto& ciphertext : resident->ciphertexts) {
        output.ciphertexts.push_back(import_ciphertext_async(ciphertext));
    }
    synchronize_per_thread_stream(sync_label);
    if (!resident->ciphertexts.empty()) {
        output.scale = resident->ciphertexts.front().scale();
    }
    return output;
}

GpuPackedRlweCiphertexts PhantomGpuCkksBackend::add_ciphertexts(
    const GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs) const {
    if (lhs.parms_id != rhs.parms_id) {
        throw std::invalid_argument("Phantom add ciphertext pack mismatch");
    }
    std::vector<PhantomCiphertext> lhs_cts =
        materialize_phantom_ciphertexts(lhs, "Phantom add lhs");
    std::vector<PhantomCiphertext> rhs_cts =
        materialize_phantom_ciphertexts(rhs, "Phantom add rhs");
    if (lhs_cts.size() != rhs_cts.size()) {
        throw std::invalid_argument("Phantom add ciphertext count mismatch");
    }
    for (std::size_t i = 0; i < lhs_cts.size(); ++i) {
        lhs_cts[i].set_scale(lhs.scale);
        rhs_cts[i].set_scale(lhs.scale);
    }
    runtime_->add_inplace_batch(lhs_cts, rhs_cts);
    synchronize_phantom_stream("synchronize Phantom add evaluator");
    return make_packed_from_phantom(
        lhs.parms_id, lhs.scale, std::move(lhs_cts),
        "synchronize Phantom add imports");
}

void PhantomGpuCkksBackend::add_ciphertexts_inplace(
    GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs) const {
    if (lhs.parms_id != rhs.parms_id) {
        throw std::invalid_argument("Phantom add-inplace ciphertext pack mismatch");
    }
    std::vector<PhantomCiphertext> lhs_cts =
        materialize_phantom_ciphertexts(lhs, "Phantom add-inplace lhs");
    std::vector<PhantomCiphertext> rhs_cts =
        materialize_phantom_ciphertexts(rhs, "Phantom add-inplace rhs");
    if (lhs_cts.size() != rhs_cts.size()) {
        throw std::invalid_argument(
            "Phantom add-inplace ciphertext count mismatch");
    }
    for (std::size_t i = 0; i < lhs_cts.size(); ++i) {
        lhs_cts[i].set_scale(lhs.scale);
        rhs_cts[i].set_scale(lhs.scale);
    }
    runtime_->add_inplace_batch(lhs_cts, rhs_cts);
    synchronize_phantom_stream("synchronize Phantom add-inplace evaluator");
    if (lhs.ciphertexts.size() != lhs_cts.size()) {
        lhs.ciphertexts.clear();
        lhs.ciphertexts.reserve(lhs_cts.size());
        for (const auto& ciphertext : lhs_cts) {
            lhs.ciphertexts.push_back(import_ciphertext_async(ciphertext));
        }
    } else {
        for (std::size_t i = 0; i < lhs_cts.size(); ++i) {
            copy_ciphertext_to_existing_async(lhs_cts[i], *lhs.ciphertexts[i]);
        }
    }
    synchronize_per_thread_stream("synchronize Phantom add-inplace copyback");
    lhs.scale = lhs_cts.empty() ? lhs.scale : lhs_cts.front().scale();
    attach_phantom_residency(lhs, std::move(lhs_cts));
}

GpuPackedRlweCiphertexts PhantomGpuCkksBackend::multiply_ciphertexts(
    const GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs) const {
    if (lhs.parms_id != rhs.parms_id) {
        throw std::invalid_argument("Phantom multiply ciphertext pack mismatch");
    }
    std::vector<PhantomCiphertext> lhs_cts =
        materialize_phantom_ciphertexts(lhs, "Phantom multiply lhs");
    std::vector<PhantomCiphertext> rhs_cts =
        materialize_phantom_ciphertexts(rhs, "Phantom multiply rhs");
    if (lhs_cts.size() != rhs_cts.size()) {
        throw std::invalid_argument("Phantom multiply ciphertext count mismatch");
    }
    for (std::size_t i = 0; i < lhs_cts.size(); ++i) {
        const double common_scale = std::sqrt(lhs.scale * rhs.scale);
        lhs_cts[i].set_scale(common_scale);
        rhs_cts[i].set_scale(common_scale);
    }
    runtime_->multiply_inplace_batch(lhs_cts, rhs_cts);
    synchronize_phantom_stream("synchronize Phantom multiply evaluator");
    return make_packed_from_phantom(
        lhs.parms_id, lhs.scale * rhs.scale, std::move(lhs_cts),
        "synchronize Phantom multiply imports");
}

GpuPackedRlweCiphertexts PhantomGpuCkksBackend::relinearize_ciphertexts(
    const GpuPackedRlweCiphertexts& ciphertexts) const {
    if (!has_phantom_evaluation_keys()) {
        throw std::logic_error("Phantom relinearize needs evaluation keys");
    }
    std::vector<PhantomCiphertext> relin_cts =
        materialize_phantom_ciphertexts(
            ciphertexts, "Phantom relinearize");
    runtime_->relinearize_inplace_batch(relin_cts);
    synchronize_phantom_stream("synchronize Phantom relinearize evaluator");
    return make_packed_from_phantom(
        ciphertexts.parms_id, ciphertexts.scale, std::move(relin_cts),
        "synchronize Phantom relinearize imports");
}

GpuPackedRlweCiphertexts
PhantomGpuCkksBackend::multiply_and_relinearize_ciphertexts(
    const GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs) const {
    if (!has_phantom_evaluation_keys()) {
        throw std::logic_error("Phantom multiply/relinearize needs evaluation keys");
    }
    if (lhs.parms_id != rhs.parms_id) {
        throw std::invalid_argument(
            "Phantom multiply/relinearize ciphertext pack mismatch");
    }
    std::vector<PhantomCiphertext> lhs_cts =
        materialize_phantom_ciphertexts(lhs, "Phantom multiply/relinearize lhs");
    std::vector<PhantomCiphertext> rhs_cts =
        materialize_phantom_ciphertexts(rhs, "Phantom multiply/relinearize rhs");
    if (lhs_cts.size() != rhs_cts.size()) {
        throw std::invalid_argument(
            "Phantom multiply/relinearize ciphertext count mismatch");
    }
    for (std::size_t i = 0; i < lhs_cts.size(); ++i) {
        const double common_scale = std::sqrt(lhs.scale * rhs.scale);
        lhs_cts[i].set_scale(common_scale);
        rhs_cts[i].set_scale(common_scale);
    }
    runtime_->multiply_and_relin_inplace_batch(lhs_cts, rhs_cts);
    synchronize_phantom_stream("synchronize Phantom multiply/relinearize evaluator");
    return make_packed_from_phantom(
        lhs.parms_id, lhs.scale * rhs.scale, std::move(lhs_cts),
        "synchronize Phantom multiply/relinearize imports");
}

GpuPackedRlweCiphertexts
PhantomGpuCkksBackend::multiply_relinearize_rescale_ciphertexts(
    const GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs,
    double target_scale,
    bool force_target_scale) const {
    if (!has_phantom_evaluation_keys()) {
        throw std::logic_error("Phantom fused multiply/rescale needs evaluation keys");
    }
    const GpuBackendParmsId multiply_parms_id = rhs.parms_id;
    std::vector<PhantomCiphertext> lhs_cts =
        materialize_phantom_ciphertexts(lhs, "Phantom fused multiply/rescale lhs");
    std::vector<PhantomCiphertext> rhs_cts =
        materialize_phantom_ciphertexts(rhs, "Phantom fused multiply/rescale rhs");
    if (lhs_cts.size() != rhs_cts.size()) {
        throw std::invalid_argument(
            "Phantom fused multiply/rescale ciphertext count mismatch");
    }

    const std::size_t target_chain_index =
        phantom_chain_index(multiply_parms_id);
    const double common_scale =
        force_target_scale ? target_scale : std::sqrt(lhs.scale * rhs.scale);
    for (std::size_t i = 0; i < lhs_cts.size(); ++i) {
        lhs_cts[i].set_scale(common_scale);
        rhs_cts[i].set_scale(common_scale);
    }
    runtime_->multiply_relin_rescale_inplace_batch(
        lhs_cts, rhs_cts, target_scale, force_target_scale,
        target_chain_index);
    synchronize_phantom_stream(
        "synchronize Phantom fused multiply/rescale evaluator");

    return make_packed_from_phantom(
        next_parms_id(multiply_parms_id), target_scale, std::move(lhs_cts),
        "synchronize Phantom fused multiply/rescale imports");
}

GpuPackedRlweCiphertexts PhantomGpuCkksBackend::rescale_ciphertexts_to_next(
    const GpuPackedRlweCiphertexts& ciphertexts) const {
    std::vector<PhantomCiphertext> rescaled_cts =
        materialize_phantom_ciphertexts(ciphertexts, "Phantom rescale");
    runtime_->rescale_to_next_inplace_batch(rescaled_cts);
    synchronize_phantom_stream("synchronize Phantom rescale evaluator");
    return make_packed_from_phantom(
        next_parms_id(ciphertexts.parms_id), ciphertexts.scale,
        std::move(rescaled_cts), "synchronize Phantom rescale imports");
}

GpuPackedRlweCiphertexts PhantomGpuCkksBackend::rotate_add_sums_ciphertexts(
    const GpuPackedRlweCiphertexts& ciphertexts,
    const std::vector<int>& steps) const {
    if (!has_phantom_evaluation_keys()) {
        throw std::logic_error("Phantom rotate-add-sum needs evaluation keys");
    }
    std::vector<PhantomCiphertext> sum_cts =
        materialize_phantom_ciphertexts(
            ciphertexts, "Phantom rotate-add-sum");
    if (steps.empty()) {
        return make_packed_from_phantom(
            ciphertexts.parms_id, ciphertexts.scale, std::move(sum_cts),
            "synchronize Phantom rotate-add-sum clone imports");
    }

    bool used_hoisting = false;
    if (env_enabled_or_default("CHAMELEON_PHANTOM_HOISTED_ROTATE_SUM", true)) {
        const auto level = native_backend_.level_info(ciphertexts.parms_id);
        const std::size_t max_expanded_steps = env_size_or_default(
            "CHAMELEON_PHANTOM_HOISTED_ROTATE_SUM_MAX_STEPS", 512);
        std::vector<int> expanded_steps = expand_iterative_rotate_add_steps(
            steps, level.poly_modulus_degree / 2, max_expanded_steps);
        if (!expanded_steps.empty()) {
            std::vector<PhantomCiphertext> hoisted_cts = sum_cts;
            try {
                runtime_->hoisted_rotate_sum_inplace_batch(
                    hoisted_cts, expanded_steps, true);
                sum_cts = std::move(hoisted_cts);
                used_hoisting = true;
            } catch (const std::exception&) {
                used_hoisting = false;
            }
        }
    }
    if (!used_hoisting) {
        for (const int step : steps) {
            std::vector<PhantomCiphertext> rotated_cts = sum_cts;
            runtime_->rotate_inplace_batch(rotated_cts, step);
            for (std::size_t i = 0; i < sum_cts.size(); ++i) {
                rotated_cts[i].set_scale(sum_cts[i].scale());
            }
            runtime_->add_inplace_batch(sum_cts, rotated_cts);
        }
    }
    synchronize_phantom_stream(
        "synchronize Phantom rotate-add-sum evaluator");

    return make_packed_from_phantom(
        ciphertexts.parms_id, ciphertexts.scale, std::move(sum_cts),
        "synchronize Phantom rotate-add-sum imports");
}

GpuPackedRlweCiphertexts
PhantomGpuCkksBackend::mod_switch_ciphertexts_to_next(
    const GpuPackedRlweCiphertexts& ciphertexts) const {
    std::vector<PhantomCiphertext> switched_cts =
        materialize_phantom_ciphertexts(ciphertexts, "Phantom mod-switch");
    runtime_->mod_switch_to_next_inplace_batch(switched_cts);
    synchronize_phantom_stream("synchronize Phantom mod-switch evaluator");
    return make_packed_from_phantom(
        next_parms_id(ciphertexts.parms_id), ciphertexts.scale,
        std::move(switched_cts), "synchronize Phantom mod-switch imports");
}

GpuPackedRlweCiphertexts PhantomGpuCkksBackend::apply_galois_ciphertexts(
    const GpuPackedRlweCiphertexts& ciphertexts,
    std::uint32_t galois_elt) const {
    if (!has_phantom_evaluation_keys()) {
        throw std::logic_error("Phantom Galois needs evaluation keys");
    }
    std::vector<PhantomCiphertext> galois_cts =
        materialize_phantom_ciphertexts(ciphertexts, "Phantom Galois");
    runtime_->apply_galois_inplace_batch(galois_cts, galois_elt);
    synchronize_phantom_stream("synchronize Phantom Galois evaluator");
    return make_packed_from_phantom(
        ciphertexts.parms_id, ciphertexts.scale, std::move(galois_cts),
        "synchronize Phantom Galois imports");
}

GpuPackedRlweCiphertexts PhantomGpuCkksBackend::apply_galois_ciphertexts_many(
    const GpuPackedRlweCiphertexts& ciphertexts,
    const std::vector<std::uint32_t>& galois_elts) const {
    if (!has_phantom_evaluation_keys()) {
        throw std::logic_error("Phantom many-Galois needs evaluation keys");
    }
    if (ciphertexts.ciphertexts.size() != galois_elts.size()) {
        throw std::invalid_argument("Phantom many-Galois batch size mismatch");
    }
    std::vector<PhantomCiphertext> galois_cts =
        materialize_phantom_ciphertexts(ciphertexts, "Phantom many-Galois");
    runtime_->apply_galois_inplace_many(galois_cts, galois_elts);
    synchronize_phantom_stream("synchronize Phantom many-Galois evaluator");
    return make_packed_from_phantom(
        ciphertexts.parms_id, ciphertexts.scale, std::move(galois_cts),
        "synchronize Phantom many-Galois imports");
}

GpuPackedRlweCiphertexts PhantomGpuCkksBackend::rotate_ciphertexts(
    const GpuPackedRlweCiphertexts& ciphertexts,
    int steps) const {
    if (!has_phantom_evaluation_keys()) {
        throw std::logic_error("Phantom rotate needs evaluation keys");
    }
    std::vector<PhantomCiphertext> rotated_cts =
        materialize_phantom_ciphertexts(ciphertexts, "Phantom rotate");
    runtime_->rotate_inplace_batch(rotated_cts, steps);
    synchronize_phantom_stream("synchronize Phantom rotate evaluator");
    return make_packed_from_phantom(
        ciphertexts.parms_id, ciphertexts.scale, std::move(rotated_cts),
        "synchronize Phantom rotate imports");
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
