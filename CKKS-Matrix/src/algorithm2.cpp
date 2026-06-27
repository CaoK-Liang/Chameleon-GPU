#include "algorithm2.hpp"

#include "blas_ppmm.hpp"
#include "modular_arith.hpp"
#include "seal_compat.hpp"
#include "seal_helpers.hpp"
#include "timing.hpp"

#include <hexl/eltwise/eltwise-add-mod.hpp>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
#include "gpu_ckks_context.hpp"
#include "gpu_ckks_core.hpp"
#include "seal_gpu_ckks_backend.hpp"
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace ckks_matrix {
namespace {

enum class ExecutionMode { serial, openmp };

#if defined(CKKS_MATRIX_HAS_PPMM_BACKEND)

int clamp_thread_count(size_t work_items, int max_threads) {
    if (max_threads <= 1 || work_items <= 1)
        return 1;
    return std::min(max_threads, static_cast<int>(std::min<size_t>(work_items, static_cast<size_t>(max_threads))));
}

int inner_thread_count(int max_threads, int outer_threads) {
    return std::max(1, max_threads / std::max(1, outer_threads));
}

int max_openmp_threads() {
#if defined(_OPENMP)
    return std::max(1, omp_get_max_threads());
#else
    return 1;
#endif
}

class BlasThreadGuard {
public:
    BlasThreadGuard() : previous_(get_blas_thread_count()) {}

    ~BlasThreadGuard() {
        set_blas_thread_count(previous_);
    }

private:
    int previous_;
};

long double last_modulus_for_parms(const seal::SEALContext& context, seal::parms_id_type parms_id) {
    const auto moduli = coeff_moduli(context, parms_id);
    if (moduli.empty())
        throw std::invalid_argument("parms_id has no coefficient modulus");
    return static_cast<long double>(moduli.back());
}

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

uint64_t random_mod(uint64_t& state, uint64_t modulus) {
    return splitmix64(state) % modulus;
}

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
bool env_enabled_or_default(const char* name, bool default_value) {
    const char* env = std::getenv(name);
    if (env == nullptr)
        return default_value;
    std::string value(env);
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return !(value == "0" || value == "false" || value == "off" || value == "no");
}

bool cuda_device_rescale_enabled() {
    return env_enabled_or_default("HIPPO_CUDA_SEAL_NTT", true) &&
           env_enabled_or_default("HIPPO_CUDA_RESCALE_NTT", true) &&
           env_enabled_or_default("HIPPO_CUDA_DEVICE_RESCALE", true);
}

bool cuda_device_component_enabled() {
    return env_enabled_or_default("HIPPO_CUDA_SEAL_NTT", true) &&
           env_enabled_or_default("HIPPO_CUDA_DEVICE_COMPONENT", true);
}

bool cuda_device_packing_enabled() {
    return cuda_device_component_enabled() &&
           env_enabled_or_default("HIPPO_CUDA_DEVICE_PACKING", true);
}

bool cuda_ppmm_device_output_enabled() {
    return cuda_device_packing_enabled() &&
           env_enabled_or_default("HIPPO_CUDA_PPMM_DEVICE_OUTPUT", true);
}

bool cuda_mlwe_device_state_enabled() {
    return cuda_ppmm_device_output_enabled() &&
           cuda_device_rescale_enabled() &&
           env_enabled_or_default("HIPPO_CUDA_MLWE_DEVICE_STATE", true);
}

bool cuda_keyswitch_batch_enabled() {
    return env_enabled_or_default("HIPPO_CUDA_KEYSWITCH", false) &&
           env_enabled_or_default("HIPPO_CUDA_KEYSWITCH_BATCH", false);
}

bool cuda_modpack_device_keyswitch_enabled() {
    return cuda_device_packing_enabled() &&
           cuda_keyswitch_batch_enabled() &&
           env_enabled_or_default("HIPPO_CUDA_MODPACK_DEVICE_KEYSWITCH", true);
}

bool cuda_rlwe_to_mlwe_enabled() {
    return cuda_mlwe_device_state_enabled() &&
           env_enabled_or_default("HIPPO_CUDA_RLWE_TO_MLWE", true);
}

std::string gpu_context_key(const seal::SEALContext::ContextData& context_data) {
    const auto& parms = context_data.parms();
    std::ostringstream key;
    key << parms.poly_modulus_degree();
    for (const auto& modulus : parms.coeff_modulus())
        key << ':' << modulus.value();
    return key.str();
}

const gpu::GpuCkksContext& cached_algorithm_gpu_context(
    const seal::SEALContext::ContextData& context_data) {
    static std::mutex cache_mutex;
    static std::map<std::string, std::shared_ptr<gpu::GpuCkksContext>> cache;

    const std::string key = gpu_context_key(context_data);
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto found = cache.find(key);
    if (found != cache.end())
        return *found->second;

    std::vector<std::uint64_t> moduli;
    for (const auto& modulus : context_data.parms().coeff_modulus())
        moduli.push_back(modulus.value());
    auto created = std::make_shared<gpu::GpuCkksContext>(
        gpu::make_gpu_ckks_context_from_moduli(
            context_data.parms().poly_modulus_degree(), moduli));
    const auto inserted = cache.emplace(key, std::move(created));
    return *inserted.first->second;
}

seal::parms_id_type seal_parms_id(GpuBackendParmsId parms_id) {
    return to_seal_parms_id(parms_id);
}

std::shared_ptr<const std::vector<ModPackSwitchingKey>>
cached_single_kswitch_key_vector(
    const seal::KSwitchKeys& switching_keys,
    std::size_t key_index) {
    static std::mutex cache_mutex;
    static std::map<std::string, std::shared_ptr<std::vector<ModPackSwitchingKey>>> cache;

    if (key_index >= switching_keys.data().size() ||
        switching_keys.data()[key_index].empty())
        throw std::invalid_argument("requested switching key is missing");

    std::ostringstream cache_key;
    cache_key << reinterpret_cast<std::uintptr_t>(&switching_keys)
              << ':' << key_index;

    std::lock_guard<std::mutex> lock(cache_mutex);
    auto found = cache.find(cache_key.str());
    if (found != cache.end())
        return found->second;

    auto wrapped = std::make_shared<std::vector<ModPackSwitchingKey>>(1);
    (*wrapped)[0].parms_id() = switching_keys.parms_id();
    (*wrapped)[0].data().resize(1);
    (*wrapped)[0].data()[0] = switching_keys.data(key_index);

    const auto inserted = cache.emplace(cache_key.str(), std::move(wrapped));
    return inserted.first->second;
}

std::vector<std::uint64_t> coeff_moduli_values(
    const seal::SEALContext::ContextData& context_data) {
    std::vector<std::uint64_t> moduli;
    moduli.reserve(context_data.parms().coeff_modulus().size());
    for (const auto& modulus : context_data.parms().coeff_modulus())
        moduli.push_back(modulus.value());
    return moduli;
}

gpu::GpuCkksContext make_algorithm_switch_gpu_context(
    const seal::SEALContext::ContextData& current_data,
    const seal::SEALContext::ContextData& key_data) {
    std::vector<std::uint64_t> moduli = coeff_moduli_values(current_data);
    moduli.push_back(key_data.parms().coeff_modulus().back().value());
    return gpu::make_gpu_ckks_context_from_moduli(
        current_data.parms().poly_modulus_degree(), moduli);
}

ModPackSwitchingKey wrap_single_kswitch_key(
    const seal::KSwitchKeys& switching_keys,
    std::size_t key_index) {
    if (key_index >= switching_keys.data().size() ||
        switching_keys.data()[key_index].empty())
        throw std::invalid_argument("requested switching key is missing");

    ModPackSwitchingKey wrapped;
    wrapped.parms_id() = switching_keys.parms_id();
    wrapped.data().resize(1);
    wrapped.data()[0] = switching_keys.data(key_index);
    return wrapped;
}

gpu::GpuRlweSwitchKey make_gpu_rlwe_switch_key(
    const seal::SEALContext::ContextData& current_data,
    const seal::SEALContext::ContextData& key_data,
    const ModPackSwitchingKey& switching_key) {
    const std::size_t degree = current_data.parms().poly_modulus_degree();
    const std::size_t decomp_modulus_size =
        current_data.parms().coeff_modulus().size();
    const std::size_t rns_modulus_size = decomp_modulus_size + 1;
    const std::size_t key_modulus_size =
        key_data.parms().coeff_modulus().size();
    const auto& key_vector = switching_key.data()[0];
    if (key_vector.size() < decomp_modulus_size)
        throw std::invalid_argument("switching key has too few decomposition components");

    gpu::GpuRlweSwitchKey result;
    result.key_context = cached_algorithm_gpu_context(key_data);
    result.switch_context = make_algorithm_switch_gpu_context(current_data, key_data);
    result.switch_component_count = 1;
    result.key_component_count = key_vector[0].data().size();
    result.flattened_key_ntt.resize(
        decomp_modulus_size * result.key_component_count *
        rns_modulus_size * degree);

    for (std::size_t j = 0; j < decomp_modulus_size; ++j) {
        const auto& public_key_ct = key_vector[j].data();
        for (std::size_t component = 0; component < result.key_component_count;
             ++component) {
            for (std::size_t tower = 0; tower < rns_modulus_size; ++tower) {
                const std::size_t key_index =
                    tower == decomp_modulus_size ? key_modulus_size - 1 : tower;
                const std::uint64_t* src =
                    public_key_ct.data(component) + key_index * degree;
                const std::size_t dst_base =
                    ((j * result.key_component_count + component) *
                         rns_modulus_size +
                     tower) *
                    degree;
                std::copy(
                    src, src + degree,
                    result.flattened_key_ntt.begin() +
                        static_cast<std::ptrdiff_t>(dst_base));
            }
        }
    }

    return result;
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

int log2_power_of_two(std::size_t value) {
    if (value == 0 || (value & (value - 1)) != 0)
        throw std::invalid_argument("value must be a power of two");
    int power = 0;
    while ((std::size_t{1} << power) < value)
        ++power;
    return power;
}

std::vector<std::uint64_t> make_galois_ntt_permutation_table(
    std::size_t degree,
    std::uint32_t galois_elt) {
    if ((galois_elt & 1U) == 0)
        throw std::invalid_argument("Galois element is not valid");
    const int degree_power = log2_power_of_two(degree);
    if (static_cast<std::uint64_t>(galois_elt) >=
        (std::uint64_t{2} << degree_power))
        throw std::invalid_argument("Galois element is not valid for degree");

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

const gpu::GpuDeviceUint64Buffer& cached_device_galois_ntt_permutation_table(
    const seal::SEALContext::ContextData& context_data,
    std::uint32_t galois_elt) {
    static std::mutex cache_mutex;
    static std::map<std::string, std::shared_ptr<gpu::GpuDeviceUint64Buffer>> cache;

    std::ostringstream cache_key;
    cache_key << gpu_context_key(context_data) << ':' << galois_elt;

    std::lock_guard<std::mutex> lock(cache_mutex);
    auto found = cache.find(cache_key.str());
    if (found != cache.end())
        return *found->second;

    auto host_table = make_galois_ntt_permutation_table(
        context_data.parms().poly_modulus_degree(), galois_elt);
    auto device_table = std::make_shared<gpu::GpuDeviceUint64Buffer>(
        gpu::gpu_upload_u64_buffer(host_table));
    const auto inserted = cache.emplace(cache_key.str(), std::move(device_table));
    return *inserted.first->second;
}

size_t mlwe_tower_count(const MlweMatrixCiphertext& state) {
    if (state.device_state)
        return state.device_state->tower_count();
    if (!state.a_towers.empty())
        return state.a_towers.size();
    return state.b_towers.size();
}

void validate_mlwe_device_state(
    const gpu::GpuDeviceMlweMatrixCiphertext& device_state,
    size_t rows,
    size_t cols,
    size_t poly_modulus_degree,
    size_t tower_count,
    bool require_a) {
    if (device_state.rows() != rows || device_state.cols() != cols ||
        device_state.poly_modulus_degree() != poly_modulus_degree ||
        device_state.tower_count() != tower_count)
        throw std::invalid_argument("MLWE device state shape mismatch");
    if (require_a && !device_state.has_a())
        throw std::invalid_argument("MLWE device state is missing a component");
}

std::shared_ptr<gpu::GpuDeviceMlweMatrixCiphertext> upload_mlwe_state_to_device(
    const seal::SEALContext::ContextData& context_data,
    const MlweMatrixCiphertext& state) {
    const auto& gpu_context = cached_algorithm_gpu_context(context_data);
    auto uploaded = gpu::gpu_upload_mlwe_ciphertext(
        gpu_context, state.rows, state.cols, state.a_towers,
        state.b_towers, state.scale);
    return std::make_shared<gpu::GpuDeviceMlweMatrixCiphertext>(std::move(uploaded));
}

void attach_device_state_if_enabled(
    const seal::SEALContext& context,
    MlweMatrixCiphertext& state,
    bool require_a) {
    if (!cuda_mlwe_device_state_enabled() || state.device_state)
        return;
    auto context_data = context.get_context_data(state.parms_id);
    if (!context_data)
        throw std::invalid_argument("invalid MLWE parms_id");
    const size_t poly_modulus_degree = context_data->parms().poly_modulus_degree();
    const size_t tower_count = context_data->parms().coeff_modulus().size();
    if (state.b_towers.empty())
        return;
    if (require_a && state.a_towers.empty())
        return;
    state.device_state = upload_mlwe_state_to_device(*context_data, state);
    validate_mlwe_device_state(
        *state.device_state, state.rows, state.cols, poly_modulus_degree,
        tower_count, require_a);
}

MlweMatrixCiphertext materialize_host_mlwe_state(
    const MlweMatrixCiphertext& state) {
    if (!state.b_towers.empty())
        return state;
    if (!state.device_state)
        return state;
    MlweMatrixCiphertext host;
    host.parms_id = state.parms_id;
    host.scale = state.scale;
    host.rows = state.rows;
    host.cols = state.cols;
    gpu::gpu_download_mlwe_ciphertext(*state.device_state, host.a_towers, host.b_towers);
    return host;
}
#else
size_t mlwe_tower_count(const MlweMatrixCiphertext& state) {
    if (!state.a_towers.empty())
        return state.a_towers.size();
    return state.b_towers.size();
}
#endif

std::vector<uint64_t> secret_key_coefficients(const seal::SEALContext& context, const seal::SecretKey& secret_key) {
    const auto& key_context_data = *context.key_context_data();
    const size_t n = key_context_data.parms().poly_modulus_degree();
    const size_t k = key_context_data.parms().coeff_modulus().size();
    std::vector<uint64_t> secret_coeff(secret_key.data().data(), secret_key.data().data() + n * k);
    transform_poly_from_ntt_inplace(context, context.key_parms_id(), secret_coeff.data());
    return secret_coeff;
}

std::vector<int64_t> build_secret_convolution_matrix(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    size_t rows_per_ciphertext,
    size_t cols) {
    const auto& key_context_data = *context.key_context_data();
    const size_t poly_modulus_degree = key_context_data.parms().poly_modulus_degree();
    if (rows_per_ciphertext * cols != poly_modulus_degree)
        throw std::invalid_argument("rows_per_ciphertext * cols must equal ring dimension");

    const auto secret_coeff = secret_key_coefficients(context, secret_key);
    const uint64_t first_modulus = key_context_data.parms().coeff_modulus().front().value();
    std::vector<int64_t> secret_matrix(poly_modulus_degree * cols, 0);

    for (size_t component = 0; component < rows_per_ciphertext; ++component) {
        for (size_t a_degree = 0; a_degree < cols; ++a_degree) {
            const size_t left_row = component * cols + a_degree;
            for (size_t sk_degree = 0; sk_degree < cols; ++sk_degree) {
                const int64_t sk_coeff = centered_from_mod(
                    secret_coeff[sk_degree * rows_per_ciphertext + component], first_modulus);
                if (sk_coeff == 0)
                    continue;

                const size_t raw_degree = a_degree + sk_degree;
                const size_t out_degree = raw_degree >= cols ? raw_degree - cols : raw_degree;
                const int64_t sign = raw_degree >= cols ? -1 : 1;
                secret_matrix[left_row * cols + out_degree] = sign * sk_coeff;
            }
        }
    }

    return secret_matrix;
}

std::vector<uint64_t> make_ntt_poly_from_coeffs(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<uint64_t>>& coeffs,
    size_t coeff_modulus_size,
    size_t poly_modulus_degree) {
    const auto moduli = coeff_moduli(context, parms_id);
    if (coeffs.size() != coeff_modulus_size)
        throw std::invalid_argument("unexpected tower count for coefficient poly");

    std::vector<uint64_t> poly(coeff_modulus_size * poly_modulus_degree, 0);
    for (size_t tower = 0; tower < coeff_modulus_size; ++tower) {
        if (coeffs[tower].size() != poly_modulus_degree)
            throw std::invalid_argument("unexpected coefficient count for coefficient poly");
        const uint64_t modulus = moduli[tower];
        const size_t tower_base = tower * poly_modulus_degree;
        for (size_t i = 0; i < poly_modulus_degree; ++i)
            poly[tower_base + i] = coeffs[tower][i] % modulus;
    }
    transform_poly_to_ntt_inplace(context, parms_id, poly.data());
    return poly;
}

std::vector<uint64_t> make_coeff_poly_from_coeffs(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<uint64_t>>& coeffs,
    size_t coeff_modulus_size,
    size_t poly_modulus_degree) {
    const auto moduli = coeff_moduli(context, parms_id);
    if (coeffs.size() != coeff_modulus_size)
        throw std::invalid_argument("unexpected tower count for coefficient poly");

    std::vector<uint64_t> poly(coeff_modulus_size * poly_modulus_degree, 0);
    for (size_t tower = 0; tower < coeff_modulus_size; ++tower) {
        if (coeffs[tower].size() != poly_modulus_degree)
            throw std::invalid_argument("unexpected coefficient count for coefficient poly");
        const uint64_t modulus = moduli[tower];
        const size_t tower_base = tower * poly_modulus_degree;
        for (size_t i = 0; i < poly_modulus_degree; ++i)
            poly[tower_base + i] = coeffs[tower][i] % modulus;
    }
    return poly;
}

seal::Ciphertext make_ciphertext_from_ntt_polys(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    const std::vector<uint64_t>& c0_ntt,
    const std::vector<uint64_t>& c1_ntt,
    double scale) {
    auto context_data = context.get_context_data(parms_id);
    if (!context_data)
        throw std::invalid_argument("invalid parms_id for NTT ciphertext");

    const size_t poly_modulus_degree = context_data->parms().poly_modulus_degree();
    const size_t coeff_modulus_size = context_data->parms().coeff_modulus().size();
    const size_t expected_size = coeff_modulus_size * poly_modulus_degree;
    if (c0_ntt.size() != expected_size || c1_ntt.size() != expected_size)
        throw std::invalid_argument("unexpected NTT ciphertext poly size");

    seal::Ciphertext result(context, parms_id, 2);
    result.resize(context, parms_id, 2);
    std::copy(c0_ntt.begin(), c0_ntt.end(), result.data(0));
    std::copy(c1_ntt.begin(), c1_ntt.end(), result.data(1));
    result.is_ntt_form() = true;
    result.scale() = scale;
    return result;
}

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
seal::Ciphertext make_ciphertext_from_device_ntt_rlwe(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    const gpu::GpuDeviceRlweCiphertext& device_ciphertext,
    double scale) {
    if (!device_ciphertext.is_ntt_form)
        throw std::invalid_argument("device RLWE ciphertext must be in NTT form");
    auto components = gpu::gpu_download_rlwe_ciphertext(device_ciphertext);
    if (components.size() < 2)
        throw std::invalid_argument("device RLWE ciphertext must contain two components");
    auto context_data = context.get_context_data(parms_id);
    if (!context_data)
        throw std::invalid_argument("invalid parms_id for device RLWE ciphertext");
    const size_t poly_modulus_degree = context_data->parms().poly_modulus_degree();
    const size_t coeff_modulus_size = context_data->parms().coeff_modulus().size();
    const size_t expected_size = coeff_modulus_size * poly_modulus_degree;
    seal::Ciphertext result(context, parms_id, components.size());
    result.resize(context, parms_id, components.size());
    for (size_t component = 0; component < components.size(); ++component) {
        if (components[component].size() != expected_size)
            throw std::invalid_argument("unexpected device RLWE component size");
        std::copy(
            components[component].begin(), components[component].end(),
            result.data(component));
    }
    result.is_ntt_form() = true;
    result.scale() = scale;
    return result;
}
#endif

seal::Ciphertext make_rescaled_ciphertext_from_coeff_polys(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<uint64_t>>& c0_coeffs,
    const std::vector<std::vector<uint64_t>>& c1_coeffs,
    double scale,
    bool c0_is_zero,
    bool c1_is_zero,
    size_t coeff_modulus_size,
    size_t poly_modulus_degree) {
    auto context_data = context.get_context_data(parms_id);
    if (!context_data || !context_data->next_context_data())
        throw std::invalid_argument("cannot rescale ciphertext at this level");

    const auto next_parms_id = context_data->next_context_data()->parms_id();
    const size_t next_coeff_modulus_size =
        context_data->next_context_data()->parms().coeff_modulus().size();
    const size_t next_poly_size = next_coeff_modulus_size * poly_modulus_degree;
    const double next_scale =
        scale / static_cast<double>(context_data->parms().coeff_modulus().back().value());

    std::vector<uint64_t> c0_ntt(next_poly_size, 0);
    std::vector<uint64_t> c1_ntt(next_poly_size, 0);
    if (!c0_is_zero) {
        c0_ntt = rescale_ntt_poly_to_next(
            context, parms_id,
            make_ntt_poly_from_coeffs(context, parms_id, c0_coeffs, coeff_modulus_size, poly_modulus_degree));
    }
    if (!c1_is_zero) {
        c1_ntt = rescale_ntt_poly_to_next(
            context, parms_id,
            make_ntt_poly_from_coeffs(context, parms_id, c1_coeffs, coeff_modulus_size, poly_modulus_degree));
    }

    return make_ciphertext_from_ntt_polys(context, next_parms_id, c0_ntt, c1_ntt, next_scale);
}

void mod_decomp_to_coeff_view_and_b_matrix(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts,
    size_t rows,
    size_t cols,
    size_t rows_per_ciphertext,
    std::vector<seal::Ciphertext>& coeff_ciphertexts,
    std::vector<std::vector<uint64_t>>& b_matrix) {
    Timer timer("ModDecomp coefficient-view and build B");
    if (ciphertexts.empty())
        throw std::invalid_argument("No ciphertexts to decompose");
    if (rows_per_ciphertext == 0)
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");

    const auto parms_id = ciphertexts.front().parms_id();
    auto context_data = context.get_context_data(parms_id);
    if (!context_data)
        throw std::invalid_argument("invalid ciphertext parms_id");

    const size_t poly_modulus_degree = context_data->parms().poly_modulus_degree();
    if (rows_per_ciphertext * cols != poly_modulus_degree)
        throw std::invalid_argument("rows_per_ciphertext * cols must equal ring dimension");

    const auto moduli = coeff_moduli(context, parms_id);
    b_matrix.assign(moduli.size(), std::vector<uint64_t>(rows * cols, 0));
    coeff_ciphertexts.resize(ciphertexts.size());

    auto evaluator_handle = make_evaluator(context);
    seal::Evaluator& evaluator = evaluator_handle.get();
    for (size_t strip = 0; strip < ciphertexts.size(); ++strip) {
        seal::Ciphertext coeff = ciphertexts[strip];
        if (coeff.parms_id() != parms_id)
            throw std::invalid_argument("all ciphertext strips must use the same parms_id");
        if (coeff.is_ntt_form())
            evaluator.transform_from_ntt_inplace(coeff);

        const uint64_t* b = coeff.data(0);
        for (size_t tower = 0; tower < moduli.size(); ++tower) {
            const size_t tower_base = tower * poly_modulus_degree;
            for (size_t row_in_strip = 0; row_in_strip < rows_per_ciphertext; ++row_in_strip) {
                const size_t global_row = strip * rows_per_ciphertext + row_in_strip;
                if (global_row >= rows)
                    break;

                for (size_t h = 0; h < cols; ++h)
                    b_matrix[tower][global_row * cols + h] = b[tower_base + h * rows_per_ciphertext + row_in_strip];
            }
        }

        coeff_ciphertexts[strip] = std::move(coeff);
    }
}

std::vector<uint64_t> rescale_coeff_poly_to_next_coeff(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<uint64_t>>& coeffs,
    size_t coeff_modulus_size,
    size_t poly_modulus_degree) {
    auto context_data = context.get_context_data(parms_id);
    if (!context_data || !context_data->next_context_data())
        throw std::invalid_argument("cannot rescale coefficient poly at this level");
    const auto next_parms_id = context_data->next_context_data()->parms_id();

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    if (cuda_device_rescale_enabled()) {
        const auto& current_gpu_context = cached_algorithm_gpu_context(*context_data);
        const auto& next_gpu_context =
            cached_algorithm_gpu_context(*context_data->next_context_data());
        auto device_poly = gpu::gpu_upload_rns_poly(
            current_gpu_context,
            make_coeff_poly_from_coeffs(
                context, parms_id, coeffs, coeff_modulus_size, poly_modulus_degree));
        gpu::gpu_forward_seal_ntt_inplace(current_gpu_context, device_poly);
        auto device_rescaled =
            gpu::gpu_rescale_ntt_poly_to_next_device(current_gpu_context, device_poly);
        gpu::gpu_inverse_seal_ntt_inplace(next_gpu_context, device_rescaled);
        return gpu::gpu_download_rns_poly(device_rescaled);
    }
#endif

    std::vector<uint64_t> rescaled = rescale_ntt_poly_to_next(
        context, parms_id, make_ntt_poly_from_coeffs(
                               context, parms_id, coeffs, coeff_modulus_size, poly_modulus_degree));
    transform_poly_from_ntt_inplace(context, next_parms_id, rescaled.data());
    return rescaled;
}

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
std::vector<uint64_t> make_ntt_poly_from_device_coeff_poly(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    gpu::GpuDeviceRnsPolynomial device_poly) {
    auto context_data = context.get_context_data(parms_id);
    if (!context_data)
        throw std::invalid_argument("invalid parms_id for device coefficient NTT");
    const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
    gpu::gpu_forward_seal_ntt_inplace(gpu_context, device_poly);
    return gpu::gpu_download_rns_poly(device_poly);
}

gpu::GpuDeviceRnsPolynomial rescale_device_coeff_poly_to_next_coeff_device(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    gpu::GpuDeviceRnsPolynomial device_poly) {
    auto context_data = context.get_context_data(parms_id);
    if (!context_data || !context_data->next_context_data())
        throw std::invalid_argument("cannot rescale device coefficient poly at this level");
    const auto& current_gpu_context = cached_algorithm_gpu_context(*context_data);
    const auto& next_gpu_context =
        cached_algorithm_gpu_context(*context_data->next_context_data());
    gpu::gpu_forward_seal_ntt_inplace(current_gpu_context, device_poly);
    auto device_rescaled =
        gpu::gpu_rescale_ntt_poly_to_next_device(current_gpu_context, device_poly);
    gpu::gpu_inverse_seal_ntt_inplace(next_gpu_context, device_rescaled);
    return device_rescaled;
}

std::vector<uint64_t> rescale_device_coeff_poly_to_next_coeff(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    gpu::GpuDeviceRnsPolynomial device_poly) {
    auto device_rescaled =
        rescale_device_coeff_poly_to_next_coeff_device(
            context, parms_id, std::move(device_poly));
    return gpu::gpu_download_rns_poly(device_rescaled);
}

std::vector<uint64_t> make_rescaled_ntt_poly_from_device_coeff_poly(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    gpu::GpuDeviceRnsPolynomial device_poly) {
    auto context_data = context.get_context_data(parms_id);
    if (!context_data || !context_data->next_context_data())
        throw std::invalid_argument("cannot rescale device component at this level");
    const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
    gpu::gpu_forward_seal_ntt_inplace(gpu_context, device_poly);
    auto device_rescaled =
        gpu::gpu_rescale_ntt_poly_to_next_device(gpu_context, device_poly);
    return gpu::gpu_download_rns_poly(device_rescaled);
}
#endif

std::vector<uint64_t> make_ntt_poly_from_coeffs_for_component(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<uint64_t>>& coeffs,
    size_t coeff_modulus_size,
    size_t poly_modulus_degree) {
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    if (cuda_device_component_enabled()) {
        auto context_data = context.get_context_data(parms_id);
        if (!context_data)
            throw std::invalid_argument("invalid parms_id for component NTT");
        const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
        auto device_poly = gpu::gpu_upload_rns_poly(
            gpu_context,
            make_coeff_poly_from_coeffs(
                context, parms_id, coeffs, coeff_modulus_size, poly_modulus_degree));
        gpu::gpu_forward_seal_ntt_inplace(gpu_context, device_poly);
        return gpu::gpu_download_rns_poly(device_poly);
    }
#endif
    return make_ntt_poly_from_coeffs(
        context, parms_id, coeffs, coeff_modulus_size, poly_modulus_degree);
}

std::vector<uint64_t> make_rescaled_ntt_poly_from_coeffs_for_component(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<uint64_t>>& coeffs,
    size_t coeff_modulus_size,
    size_t poly_modulus_degree) {
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    if (cuda_device_component_enabled() && cuda_device_rescale_enabled()) {
        auto context_data = context.get_context_data(parms_id);
        if (!context_data || !context_data->next_context_data())
            throw std::invalid_argument("cannot rescale component at this level");
        const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
        auto device_poly = gpu::gpu_upload_rns_poly(
            gpu_context,
            make_coeff_poly_from_coeffs(
                context, parms_id, coeffs, coeff_modulus_size, poly_modulus_degree));
        gpu::gpu_forward_seal_ntt_inplace(gpu_context, device_poly);
        auto device_rescaled =
            gpu::gpu_rescale_ntt_poly_to_next_device(gpu_context, device_poly);
        return gpu::gpu_download_rns_poly(device_rescaled);
    }
#endif
    return rescale_ntt_poly_to_next(
        context, parms_id,
        make_ntt_poly_from_coeffs(
            context, parms_id, coeffs, coeff_modulus_size, poly_modulus_degree));
}

std::vector<seal::Ciphertext> build_rescaled_modpack_outputs(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<uint64_t>>& a_tower_products,
    const std::vector<std::vector<uint64_t>>& b_tower_products,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    size_t coeff_modulus_size,
    size_t poly_modulus_degree,
    size_t strip_count,
    double output_scale,
    ExecutionMode mode) {
    std::vector<seal::Ciphertext> outputs(strip_count);
    const auto output_start = std::chrono::steady_clock::now();
    auto context_data = context.get_context_data(parms_id);
    if (!context_data || !context_data->next_context_data())
        throw std::invalid_argument("cannot rescale ciphertext at this level");

    const auto next_parms_id = context_data->next_context_data()->parms_id();
    const size_t next_coeff_modulus_size =
        context_data->next_context_data()->parms().coeff_modulus().size();
    const size_t next_poly_size = next_coeff_modulus_size * poly_modulus_degree;
    const double next_scale =
        output_scale / static_cast<double>(context_data->parms().coeff_modulus().back().value());

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    std::unique_ptr<gpu::GpuDeviceMlweMatrixCiphertext> device_products;
    if (cuda_device_packing_enabled() && cuda_device_rescale_enabled()) {
        const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
        auto uploaded = gpu::gpu_upload_mlwe_ciphertext(
            gpu_context, shape.plaintext_rows, shape.ciphertext_cols,
            a_tower_products, b_tower_products, output_scale);
        device_products =
            std::make_unique<gpu::GpuDeviceMlweMatrixCiphertext>(std::move(uploaded));
    }
#endif

    auto build_one_strip = [&](size_t strip) {
        auto evaluator_handle = make_evaluator(context);
        seal::Evaluator& evaluator = evaluator_handle.get();
        std::vector<std::vector<uint64_t>> b_coeffs(
            coeff_modulus_size, std::vector<uint64_t>(poly_modulus_degree, 0));
        std::vector<std::vector<uint64_t>> component_coeffs(
            coeff_modulus_size, std::vector<uint64_t>(poly_modulus_degree, 0));

        std::vector<uint64_t> b_ntt;
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
        if (cuda_device_packing_enabled() && cuda_device_rescale_enabled()) {
            b_ntt = make_rescaled_ntt_poly_from_device_coeff_poly(
                context, parms_id,
                gpu::gpu_pack_mlwe_b_strip_to_device_coeff_poly(
                    *device_products, strip, rows_per_ciphertext));
        } else
#endif
        {
            pack_blas_ub_strip(b_tower_products, b_coeffs, strip, shape.ciphertext_cols, rows_per_ciphertext);
            b_ntt = make_rescaled_ntt_poly_from_coeffs_for_component(
                context, parms_id, b_coeffs, coeff_modulus_size, poly_modulus_degree);
        }
        std::vector<uint64_t> zero_next(next_poly_size, 0);
        seal::Ciphertext accumulator =
            make_ciphertext_from_ntt_polys(context, next_parms_id, b_ntt, zero_next, next_scale);

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
        if (cuda_keyswitch_batch_enabled()) {
            std::vector<std::vector<uint64_t>> component_ntts;
            component_ntts.reserve(rows_per_ciphertext);
            for (size_t component = 0; component < rows_per_ciphertext; ++component) {
                if (cuda_device_packing_enabled() && cuda_device_rescale_enabled()) {
                    component_ntts.push_back(
                        make_rescaled_ntt_poly_from_device_coeff_poly(
                            context, parms_id,
                            gpu::gpu_pack_mlwe_a_component_strip_to_device_coeff_poly(
                                *device_products, component, strip,
                                rows_per_ciphertext)));
                } else {
                    pack_blas_ua_component_strip(
                        a_tower_products, component_coeffs, component, strip,
                        shape.ciphertext_cols, rows_per_ciphertext, poly_modulus_degree);
                    component_ntts.push_back(
                        make_rescaled_ntt_poly_from_coeffs_for_component(
                            context, parms_id, component_coeffs, coeff_modulus_size,
                            poly_modulus_degree));
                }
            }
            switch_key_components_ntt_inplace(
                evaluator, accumulator, component_ntts, switching_keys);
        } else
#endif
        {
            for (size_t component = 0; component < rows_per_ciphertext; ++component) {
                std::vector<uint64_t> component_ntt;
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
                if (cuda_device_packing_enabled() && cuda_device_rescale_enabled()) {
                    component_ntt = make_rescaled_ntt_poly_from_device_coeff_poly(
                        context, parms_id,
                        gpu::gpu_pack_mlwe_a_component_strip_to_device_coeff_poly(
                            *device_products, component, strip,
                            rows_per_ciphertext));
                } else
#endif
                {
                    pack_blas_ua_component_strip(
                        a_tower_products, component_coeffs, component, strip,
                        shape.ciphertext_cols, rows_per_ciphertext, poly_modulus_degree);
                    component_ntt =
                        make_rescaled_ntt_poly_from_coeffs_for_component(
                            context, parms_id, component_coeffs, coeff_modulus_size,
                            poly_modulus_degree);
                }
                switch_key_component_ntt_inplace(
                    evaluator, accumulator, component_ntt.data(),
                    switching_keys[component]);
            }
        }

        outputs[strip] = std::move(accumulator);
    };

    if (mode == ExecutionMode::openmp) {
#if defined(_OPENMP)
        const int strip_threads = clamp_thread_count(strip_count, max_openmp_threads());
#pragma omp parallel for schedule(dynamic) num_threads(strip_threads)
        for (long long strip = 0; strip < static_cast<long long>(strip_count); ++strip)
            build_one_strip(static_cast<size_t>(strip));
#else
        for (size_t strip = 0; strip < strip_count; ++strip)
            build_one_strip(strip);
#endif
    }
    else {
        for (size_t strip = 0; strip < strip_count; ++strip)
            build_one_strip(strip);
    }

    print_accumulated_micros(
        mode == ExecutionMode::openmp ? "OpenMP strip output time" : "MLWE Rescale and ModPack",
        elapsed_micros(output_start));
    return outputs;
}

MlweMatrixCiphertext decompose_rlwe_to_mlwe(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts,
    const MatmulShape& first_shape,
    size_t rows_per_ciphertext,
    long long* rlwe_to_mlwe_micros = nullptr) {
    const auto decomp_start = std::chrono::steady_clock::now();
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    if (cuda_rlwe_to_mlwe_enabled()) {
        auto gpu_ciphertexts =
            upload_seal_ciphertexts_to_gpu_rlwe(context, ciphertexts);
        MlweMatrixCiphertext state = decompose_gpu_rlwe_to_mlwe_timed(
            context, gpu_ciphertexts, first_shape, rows_per_ciphertext,
            nullptr);
        if (rlwe_to_mlwe_micros != nullptr)
            *rlwe_to_mlwe_micros = elapsed_micros(decomp_start);
        return state;
    }
#endif

    MlweMatrixCiphertext state;
    state.parms_id = ciphertexts.front().parms_id();
    state.scale = ciphertexts.front().scale();
    state.rows = first_shape.shared_dim;
    state.cols = first_shape.ciphertext_cols;
    mod_decomp_to_matrices(context, ciphertexts, state.rows, state.cols, rows_per_ciphertext,
                          state.a_towers, state.b_towers);
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    attach_device_state_if_enabled(context, state, true);
#endif
    if (rlwe_to_mlwe_micros != nullptr)
        *rlwe_to_mlwe_micros = elapsed_micros(decomp_start);

    return state;
}

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
MlweMatrixCiphertext rescale_mlwe_device_products(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    const gpu::GpuDeviceMlweMatrixCiphertext& device_products,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    size_t coeff_modulus_size,
    size_t poly_modulus_degree,
    double output_scale,
    ExecutionMode mode,
    long long* rescale_micros = nullptr) {
    auto context_data = context.get_context_data(parms_id);
    if (!context_data || !context_data->next_context_data())
        throw std::invalid_argument("cannot rescale fused MLWE device state at this level");

    MlweMatrixCiphertext result;
    result.parms_id = context_data->next_context_data()->parms_id();
    result.scale = output_scale / static_cast<double>(context_data->parms().coeff_modulus().back().value());
    result.rows = shape.plaintext_rows;
    result.cols = shape.ciphertext_cols;

    const size_t next_coeff_modulus_size =
        context_data->next_context_data()->parms().coeff_modulus().size();
    const size_t strip_count = result.rows / rows_per_ciphertext;
    const bool keep_device_state = cuda_mlwe_device_state_enabled();
    if (keep_device_state) {
        auto device_result = std::make_shared<gpu::GpuDeviceMlweMatrixCiphertext>(
            result.rows, result.cols, poly_modulus_degree,
            next_coeff_modulus_size, true);
        device_result->scale = result.scale;
        gpu::gpu_zero_mlwe_ciphertext(*device_result);
        result.device_state = std::move(device_result);
    } else {
        result.a_towers.assign(
            next_coeff_modulus_size,
            std::vector<uint64_t>(result.rows * poly_modulus_degree, 0));
        result.b_towers.assign(
            next_coeff_modulus_size,
            std::vector<uint64_t>(result.rows * result.cols, 0));
    }

    const auto rescale_start = std::chrono::steady_clock::now();

    auto rescale_b_strip = [&](size_t strip) {
        auto packed = gpu::gpu_pack_mlwe_b_strip_to_device_coeff_poly(
            device_products, strip, rows_per_ciphertext);
        if (keep_device_state) {
            auto rescaled_device = rescale_device_coeff_poly_to_next_coeff_device(
                context, parms_id, std::move(packed));
            gpu::gpu_unpack_device_coeff_poly_to_mlwe_b_strip(
                rescaled_device, *result.device_state, strip, rows_per_ciphertext);
        } else {
            std::vector<uint64_t> rescaled =
                rescale_device_coeff_poly_to_next_coeff(
                    context, parms_id, std::move(packed));

            for (size_t tower = 0; tower < next_coeff_modulus_size; ++tower) {
                const size_t tower_base = tower * poly_modulus_degree;
                auto& output = result.b_towers[tower];
                for (size_t row_in_strip = 0; row_in_strip < rows_per_ciphertext; ++row_in_strip) {
                    const size_t row = strip * rows_per_ciphertext + row_in_strip;
                    for (size_t h = 0; h < result.cols; ++h)
                        output[row * result.cols + h] =
                            rescaled[tower_base + h * rows_per_ciphertext + row_in_strip];
                }
            }
        }
    };

    auto rescale_a_component = [&](size_t strip, size_t component) {
        auto packed = gpu::gpu_pack_mlwe_a_component_strip_to_device_coeff_poly(
            device_products, component, strip, rows_per_ciphertext);
        if (keep_device_state) {
            auto rescaled_device = rescale_device_coeff_poly_to_next_coeff_device(
                context, parms_id, std::move(packed));
            gpu::gpu_unpack_device_coeff_poly_to_mlwe_a_component_strip(
                rescaled_device, *result.device_state, component, strip,
                rows_per_ciphertext);
        } else {
            std::vector<uint64_t> rescaled =
                rescale_device_coeff_poly_to_next_coeff(
                    context, parms_id, std::move(packed));

            for (size_t tower = 0; tower < next_coeff_modulus_size; ++tower) {
                const size_t tower_base = tower * poly_modulus_degree;
                auto& output = result.a_towers[tower];
                for (size_t row_in_strip = 0; row_in_strip < rows_per_ciphertext; ++row_in_strip) {
                    const size_t row = strip * rows_per_ciphertext + row_in_strip;
                    const size_t output_base = row * poly_modulus_degree + component * result.cols;
                    for (size_t h = 0; h < result.cols; ++h)
                        output[output_base + h] =
                            rescaled[tower_base + h * rows_per_ciphertext + row_in_strip];
                }
            }
        }
    };

    if (mode == ExecutionMode::openmp) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) num_threads(clamp_thread_count(strip_count, max_openmp_threads()))
#endif
        for (long long strip = 0; strip < static_cast<long long>(strip_count); ++strip)
            rescale_b_strip(static_cast<size_t>(strip));

        const size_t component_tasks = strip_count * rows_per_ciphertext;
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) num_threads(clamp_thread_count(component_tasks, max_openmp_threads()))
#endif
        for (long long task = 0; task < static_cast<long long>(component_tasks); ++task) {
            const size_t strip = static_cast<size_t>(task) / rows_per_ciphertext;
            const size_t component = static_cast<size_t>(task) % rows_per_ciphertext;
            rescale_a_component(strip, component);
        }
    } else {
        for (size_t strip = 0; strip < strip_count; ++strip)
            rescale_b_strip(strip);
        for (size_t strip = 0; strip < strip_count; ++strip) {
            for (size_t component = 0; component < rows_per_ciphertext; ++component)
                rescale_a_component(strip, component);
        }
    }

    const long long micros = elapsed_micros(rescale_start);
    if (rescale_micros != nullptr)
        *rescale_micros = micros;
    print_accumulated_micros("Fused MLWE rescale", micros);
    return result;
}
#endif

MlweMatrixCiphertext rescale_mlwe_products(
    const seal::SEALContext& context,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<uint64_t>>& a_tower_products,
    const std::vector<std::vector<uint64_t>>& b_tower_products,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    size_t coeff_modulus_size,
    size_t poly_modulus_degree,
    double output_scale,
    ExecutionMode mode,
    long long* rescale_micros = nullptr) {
    auto context_data = context.get_context_data(parms_id);
    if (!context_data || !context_data->next_context_data())
        throw std::invalid_argument("cannot rescale fused MLWE state at this level");

    MlweMatrixCiphertext result;
    result.parms_id = context_data->next_context_data()->parms_id();
    result.scale = output_scale / static_cast<double>(context_data->parms().coeff_modulus().back().value());
    result.rows = shape.plaintext_rows;
    result.cols = shape.ciphertext_cols;

    const size_t next_coeff_modulus_size =
        context_data->next_context_data()->parms().coeff_modulus().size();
    const size_t strip_count = result.rows / rows_per_ciphertext;
    result.a_towers.assign(next_coeff_modulus_size, std::vector<uint64_t>(result.rows * poly_modulus_degree, 0));
    result.b_towers.assign(next_coeff_modulus_size, std::vector<uint64_t>(result.rows * result.cols, 0));

    const auto rescale_start = std::chrono::steady_clock::now();

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    std::unique_ptr<gpu::GpuDeviceMlweMatrixCiphertext> device_products;
    if (cuda_device_packing_enabled() && cuda_device_rescale_enabled()) {
        const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
        auto uploaded = gpu::gpu_upload_mlwe_ciphertext(
            gpu_context, result.rows, result.cols, a_tower_products,
            b_tower_products, output_scale);
        device_products =
            std::make_unique<gpu::GpuDeviceMlweMatrixCiphertext>(std::move(uploaded));
    }
#endif

    auto rescale_b_strip = [&](size_t strip) {
        std::vector<uint64_t> rescaled;
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
        if (cuda_device_packing_enabled() && cuda_device_rescale_enabled()) {
            rescaled = rescale_device_coeff_poly_to_next_coeff(
                context, parms_id,
                gpu::gpu_pack_mlwe_b_strip_to_device_coeff_poly(
                    *device_products, strip, rows_per_ciphertext));
        } else
#endif
        {
            std::vector<std::vector<uint64_t>> coeffs(
                coeff_modulus_size, std::vector<uint64_t>(poly_modulus_degree, 0));
            pack_blas_ub_strip(b_tower_products, coeffs, strip, result.cols, rows_per_ciphertext);
            rescaled = rescale_coeff_poly_to_next_coeff(
                context, parms_id, coeffs, coeff_modulus_size, poly_modulus_degree);
        }

        for (size_t tower = 0; tower < next_coeff_modulus_size; ++tower) {
            const size_t tower_base = tower * poly_modulus_degree;
            auto& output = result.b_towers[tower];
            for (size_t row_in_strip = 0; row_in_strip < rows_per_ciphertext; ++row_in_strip) {
                const size_t row = strip * rows_per_ciphertext + row_in_strip;
                for (size_t h = 0; h < result.cols; ++h)
                    output[row * result.cols + h] = rescaled[tower_base + h * rows_per_ciphertext + row_in_strip];
            }
        }
    };

    auto rescale_a_component = [&](size_t strip, size_t component) {
        std::vector<uint64_t> rescaled;
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
        if (cuda_device_packing_enabled() && cuda_device_rescale_enabled()) {
            rescaled = rescale_device_coeff_poly_to_next_coeff(
                context, parms_id,
                gpu::gpu_pack_mlwe_a_component_strip_to_device_coeff_poly(
                    *device_products, component, strip, rows_per_ciphertext));
        } else
#endif
        {
            std::vector<std::vector<uint64_t>> coeffs(
                coeff_modulus_size, std::vector<uint64_t>(poly_modulus_degree, 0));
            pack_blas_ua_component_strip(a_tower_products, coeffs, component, strip, result.cols,
                                         rows_per_ciphertext, poly_modulus_degree);
            rescaled = rescale_coeff_poly_to_next_coeff(
                context, parms_id, coeffs, coeff_modulus_size, poly_modulus_degree);
        }

        for (size_t tower = 0; tower < next_coeff_modulus_size; ++tower) {
            const size_t tower_base = tower * poly_modulus_degree;
            auto& output = result.a_towers[tower];
            for (size_t row_in_strip = 0; row_in_strip < rows_per_ciphertext; ++row_in_strip) {
                const size_t row = strip * rows_per_ciphertext + row_in_strip;
                const size_t output_base = row * poly_modulus_degree + component * result.cols;
                for (size_t h = 0; h < result.cols; ++h)
                    output[output_base + h] = rescaled[tower_base + h * rows_per_ciphertext + row_in_strip];
            }
        }
    };

    if (mode == ExecutionMode::openmp) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) num_threads(clamp_thread_count(strip_count, max_openmp_threads()))
#endif
        for (long long strip = 0; strip < static_cast<long long>(strip_count); ++strip)
            rescale_b_strip(static_cast<size_t>(strip));

        const size_t component_tasks = strip_count * rows_per_ciphertext;
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) num_threads(clamp_thread_count(component_tasks, max_openmp_threads()))
#endif
        for (long long task = 0; task < static_cast<long long>(component_tasks); ++task) {
            const size_t strip = static_cast<size_t>(task) / rows_per_ciphertext;
            const size_t component = static_cast<size_t>(task) % rows_per_ciphertext;
            rescale_a_component(strip, component);
        }
    }
    else {
        for (size_t strip = 0; strip < strip_count; ++strip)
            rescale_b_strip(strip);
        for (size_t strip = 0; strip < strip_count; ++strip) {
            for (size_t component = 0; component < rows_per_ciphertext; ++component)
                rescale_a_component(strip, component);
        }
    }

    const long long micros = elapsed_micros(rescale_start);
    if (rescale_micros != nullptr)
        *rescale_micros = micros;
    print_accumulated_micros("Fused MLWE rescale", micros);
    return result;
}

MlweMatrixCiphertext multiply_encoded_plain_mlwe_matrix(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const std::vector<int64_t>& encoded_u,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    ExecutionMode mode,
    PtCtTimingStats* timings = nullptr) {
    if (state.rows != shape.shared_dim || state.cols != shape.ciphertext_cols)
        throw std::invalid_argument("fused MLWE chain shape mismatch");
    if (encoded_u.size() != shape.plaintext_rows * shape.shared_dim)
        throw std::invalid_argument("encoded plaintext matrix dimensions do not match fused MLWE step");

    Timer timer(mode == ExecutionMode::openmp ? "Fused MLWE PT-CT OpenMP step" : "Fused MLWE PT-CT step");
    const auto moduli = coeff_moduli(context, state.parms_id);
    const size_t coeff_modulus_size = moduli.size();
    auto context_data = context.get_context_data(state.parms_id);
    if (!context_data)
        throw std::invalid_argument("invalid MLWE parms_id");
    const size_t poly_modulus_degree = context_data->parms().poly_modulus_degree();
    const auto reducers = build_reducers(moduli);
    const long double plain_scale = last_modulus_for_parms(context, state.parms_id);
    const double output_scale = state.scale * static_cast<double>(plain_scale);

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    std::shared_ptr<gpu::GpuDeviceMlweMatrixCiphertext> input_device_state;
    if (cuda_mlwe_device_state_enabled()) {
        if (state.device_state) {
            input_device_state = state.device_state;
        } else if (!state.b_towers.empty() && !state.a_towers.empty()) {
            input_device_state = upload_mlwe_state_to_device(*context_data, state);
        }
        if (input_device_state) {
            validate_mlwe_device_state(
                *input_device_state, state.rows, state.cols, poly_modulus_degree,
                coeff_modulus_size, true);
        }
    }

    std::unique_ptr<gpu::GpuDeviceMlweMatrixCiphertext> device_products;
    if (cuda_ppmm_device_output_enabled() && cuda_device_rescale_enabled()) {
        auto allocated = gpu::GpuDeviceMlweMatrixCiphertext(
            shape.plaintext_rows, shape.ciphertext_cols,
            poly_modulus_degree, coeff_modulus_size, true);
        allocated.scale = output_scale;
        device_products =
            std::make_unique<gpu::GpuDeviceMlweMatrixCiphertext>(std::move(allocated));
    }
#endif

    std::vector<std::vector<uint64_t>> b_tower_products(coeff_modulus_size);
    {
        const auto ub_start = std::chrono::steady_clock::now();
        if (mode == ExecutionMode::openmp) {
            BlasThreadGuard guard;
            const int tower_threads =
                clamp_thread_count(coeff_modulus_size, max_openmp_threads());
            const int blas_threads = inner_thread_count(max_openmp_threads(), tower_threads);
            set_blas_thread_count(blas_threads);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(tower_threads)
#endif
            for (long long tower_index = 0; tower_index < static_cast<long long>(coeff_modulus_size); ++tower_index) {
                const size_t tower = static_cast<size_t>(tower_index);
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
                if (device_products) {
                    if (input_device_state) {
                        compute_blas_ub_tower_device_to_device(
                            input_device_state->b_tower_data(tower), encoded_u,
                            reducers[tower], device_products->b_tower_data(tower),
                            shape.plaintext_rows, shape.shared_dim,
                            shape.ciphertext_cols);
                    } else {
                        compute_blas_ub_tower_to_device(
                            state.b_towers[tower], encoded_u, reducers[tower],
                            device_products->b_tower_data(tower),
                            shape.plaintext_rows, shape.shared_dim,
                            shape.ciphertext_cols);
                    }
                } else
#endif
                {
                    compute_blas_ub_tower(
                        state.b_towers[tower], encoded_u, reducers[tower],
                        b_tower_products[tower], shape.plaintext_rows,
                        shape.shared_dim, shape.ciphertext_cols);
                }
            }
        }
        else {
            for (size_t tower = 0; tower < coeff_modulus_size; ++tower) {
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
                if (device_products) {
                    if (input_device_state) {
                        compute_blas_ub_tower_device_to_device(
                            input_device_state->b_tower_data(tower), encoded_u,
                            reducers[tower], device_products->b_tower_data(tower),
                            shape.plaintext_rows, shape.shared_dim,
                            shape.ciphertext_cols);
                    } else {
                        compute_blas_ub_tower_to_device(
                            state.b_towers[tower], encoded_u, reducers[tower],
                            device_products->b_tower_data(tower),
                            shape.plaintext_rows, shape.shared_dim,
                            shape.ciphertext_cols);
                    }
                } else
#endif
                {
                    compute_blas_ub_tower(
                        state.b_towers[tower], encoded_u, reducers[tower],
                        b_tower_products[tower], shape.plaintext_rows,
                        shape.shared_dim, shape.ciphertext_cols);
                }
            }
        }
        const long long micros = elapsed_micros(ub_start);
        if (timings != nullptr)
            timings->ub_micros = micros;
        print_accumulated_micros("Fused MLWE UB = U * B", micros);
    }

    std::vector<std::vector<uint64_t>> a_tower_products(coeff_modulus_size);
    {
        const auto ua_start = std::chrono::steady_clock::now();
        if (mode == ExecutionMode::openmp) {
            BlasThreadGuard guard;
            const int tower_threads =
                clamp_thread_count(coeff_modulus_size, max_openmp_threads());
            const int inner_threads = inner_thread_count(max_openmp_threads(), tower_threads);
            set_blas_thread_count(inner_threads);
#if defined(_OPENMP)
            const int previous_max_active_levels = omp_get_max_active_levels();
            omp_set_max_active_levels(std::max(previous_max_active_levels, 2));
#pragma omp parallel for schedule(static) num_threads(tower_threads)
#endif
            for (long long tower_index = 0; tower_index < static_cast<long long>(coeff_modulus_size); ++tower_index) {
                const size_t tower = static_cast<size_t>(tower_index);
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
                if (device_products) {
                    if (input_device_state) {
                        compute_blas_ua_tower_device_to_device(
                            input_device_state->a_tower_data(tower), encoded_u,
                            reducers[tower], device_products->a_tower_data(tower),
                            shape.plaintext_rows, shape.shared_dim,
                            poly_modulus_degree);
                    } else {
                        compute_blas_ua_tower_to_device(
                            state.a_towers[tower], encoded_u, reducers[tower],
                            device_products->a_tower_data(tower),
                            shape.plaintext_rows, shape.shared_dim,
                            poly_modulus_degree);
                    }
                } else
#endif
                {
                    compute_blas_ua_tower_parallel(
                        state.a_towers[tower], encoded_u, reducers[tower],
                        a_tower_products[tower], shape.plaintext_rows,
                        shape.shared_dim, poly_modulus_degree, inner_threads);
                }
            }
#if defined(_OPENMP)
            omp_set_max_active_levels(previous_max_active_levels);
#endif
        }
        else {
            for (size_t tower = 0; tower < coeff_modulus_size; ++tower) {
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
                if (device_products) {
                    if (input_device_state) {
                        compute_blas_ua_tower_device_to_device(
                            input_device_state->a_tower_data(tower), encoded_u,
                            reducers[tower], device_products->a_tower_data(tower),
                            shape.plaintext_rows, shape.shared_dim,
                            poly_modulus_degree);
                    } else {
                        compute_blas_ua_tower_to_device(
                            state.a_towers[tower], encoded_u, reducers[tower],
                            device_products->a_tower_data(tower),
                            shape.plaintext_rows, shape.shared_dim,
                            poly_modulus_degree);
                    }
                } else
#endif
                {
                    compute_blas_ua_tower(
                        state.a_towers[tower], encoded_u, reducers[tower],
                        a_tower_products[tower], shape.plaintext_rows,
                        shape.shared_dim, poly_modulus_degree);
                }
            }
        }
        const long long micros = elapsed_micros(ua_start);
        if (timings != nullptr)
            timings->ua_micros = micros;
        print_accumulated_micros("Fused MLWE UA = U * A", micros);
    }

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    if (device_products) {
        return rescale_mlwe_device_products(
            context, state.parms_id, *device_products, shape, rows_per_ciphertext,
            coeff_modulus_size, poly_modulus_degree, output_scale, mode,
            timings != nullptr ? &timings->mlwe_rescale_micros : nullptr);
    }
#endif

    return rescale_mlwe_products(context, state.parms_id, a_tower_products, b_tower_products, shape,
                                 rows_per_ciphertext, coeff_modulus_size, poly_modulus_degree, output_scale,
                                 mode,
                                 timings != nullptr ? &timings->mlwe_rescale_micros : nullptr);
}

MlweMatrixCiphertext multiply_plain_mlwe_matrix(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const HostMatrix& plain_matrix,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    ExecutionMode mode,
    PtCtTimingStats* timings = nullptr) {
    if (row_count(plain_matrix) != shape.plaintext_rows || col_count(plain_matrix) != shape.shared_dim)
        throw std::invalid_argument("plaintext matrix dimensions do not match fused MLWE step");
    const long double plain_scale = last_modulus_for_parms(context, state.parms_id);
    const std::vector<int64_t> encoded_u = encode_plain_matrix_for_blas(plain_matrix, plain_scale);
    return multiply_encoded_plain_mlwe_matrix(
        context, state, encoded_u, shape, rows_per_ciphertext, mode, timings);
}

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
GpuPackedRlweCiphertexts pack_mlwe_to_gpu_rlwe_impl(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    size_t rows_per_ciphertext,
    ExecutionMode mode,
    long long* mlwe_to_rlwe_micros,
    const char* timing_label) {
    if (!cuda_modpack_device_keyswitch_enabled())
        throw std::logic_error("GPU RLWE ModPack output requires HIPPO_CUDA_KEYSWITCH=1, HIPPO_CUDA_KEYSWITCH_BATCH=1, and HIPPO_CUDA_MODPACK_DEVICE_KEYSWITCH=1");
    if (rows_per_ciphertext == 0)
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");
    if (switching_keys.size() < rows_per_ciphertext)
        throw std::invalid_argument("not enough ModPack switching keys");

    auto context_data = context.get_context_data(state.parms_id);
    if (!context_data)
        throw std::invalid_argument("invalid MLWE parms_id");
    const size_t coeff_modulus_size = context_data->parms().coeff_modulus().size();
    const size_t poly_modulus_degree = context_data->parms().poly_modulus_degree();
    if (state.rows % rows_per_ciphertext != 0)
        throw std::invalid_argument("MLWE rows must be divisible by rows_per_ciphertext");
    const size_t strip_count = state.rows / rows_per_ciphertext;

    std::shared_ptr<gpu::GpuDeviceMlweMatrixCiphertext> device_state;
    if (state.device_state) {
        device_state = state.device_state;
    } else {
        device_state = upload_mlwe_state_to_device(*context_data, state);
    }
    validate_mlwe_device_state(
        *device_state, state.rows, state.cols, poly_modulus_degree,
        coeff_modulus_size, true);

    GpuPackedRlweCiphertexts packed;
    packed.parms_id = to_gpu_backend_parms_id(state.parms_id);
    packed.scale = state.scale;
    packed.ciphertexts.resize(strip_count);
    const auto pack_start = std::chrono::steady_clock::now();

    auto pack_one_strip = [&](size_t strip) {
        auto evaluator_handle = make_evaluator(context);
        seal::Evaluator& evaluator = evaluator_handle.get();
        const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
        static thread_local gpu::GpuDeviceRnsPolynomial b_ntt_device;
        static thread_local gpu::GpuDeviceRlweCiphertext device_accumulator;
        static thread_local gpu::GpuDeviceRlweCiphertext component_ntts;

        gpu::gpu_pack_mlwe_b_strip_to_device_coeff_poly_into(
            *device_state, strip, rows_per_ciphertext, b_ntt_device);
        gpu::gpu_forward_seal_ntt_inplace(gpu_context, b_ntt_device);
        gpu::gpu_reset_rlwe_accumulator_from_c0_ntt(
            b_ntt_device, device_accumulator, 2, state.scale);
        gpu::gpu_pack_mlwe_a_strip_components_to_device_ntt_batch_into(
            gpu_context, *device_state, strip, rows_per_ciphertext,
            component_ntts);
        switch_key_components_device_ntt_inplace(
            evaluator, device_accumulator, component_ntts,
            rows_per_ciphertext, switching_keys);
        auto cloned = gpu::gpu_clone_rlwe_ciphertext(device_accumulator);
        packed.ciphertexts[strip] =
            std::make_shared<gpu::GpuDeviceRlweCiphertext>(std::move(cloned));
    };

    if (mode == ExecutionMode::openmp) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) num_threads(clamp_thread_count(strip_count, max_openmp_threads()))
#endif
        for (long long strip = 0; strip < static_cast<long long>(strip_count); ++strip)
            pack_one_strip(static_cast<size_t>(strip));
    } else {
        for (size_t strip = 0; strip < strip_count; ++strip)
            pack_one_strip(strip);
    }

    const long long micros = elapsed_micros(pack_start);
    if (mlwe_to_rlwe_micros != nullptr)
        *mlwe_to_rlwe_micros = micros;
    if (timing_label != nullptr)
        print_accumulated_micros(timing_label, micros);
    return packed;
}
#endif

std::vector<seal::Ciphertext> pack_mlwe_to_rlwe(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    size_t rows_per_ciphertext,
    ExecutionMode mode,
    long long* mlwe_to_rlwe_micros = nullptr) {
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    if (cuda_modpack_device_keyswitch_enabled()) {
        const auto pack_start = std::chrono::steady_clock::now();
        auto packed = pack_mlwe_to_gpu_rlwe_impl(
            context, state, switching_keys, rows_per_ciphertext, mode,
            nullptr, nullptr);
        auto outputs = materialize_gpu_rlwe_ciphertexts(context, packed);
        const long long micros = elapsed_micros(pack_start);
        if (mlwe_to_rlwe_micros != nullptr)
            *mlwe_to_rlwe_micros = micros;
        print_accumulated_micros("Final MLWE ModPack", micros);
        return outputs;
    }
#endif

    const auto moduli = coeff_moduli(context, state.parms_id);
    const size_t coeff_modulus_size = moduli.size();
    auto context_data = context.get_context_data(state.parms_id);
    if (!context_data)
        throw std::invalid_argument("invalid MLWE parms_id");
    const size_t poly_modulus_degree = context_data->parms().poly_modulus_degree();
    const size_t strip_count = state.rows / rows_per_ciphertext;

    std::vector<seal::Ciphertext> outputs(strip_count);
    const auto pack_start = std::chrono::steady_clock::now();

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    std::shared_ptr<gpu::GpuDeviceMlweMatrixCiphertext> device_state;
    if (cuda_device_packing_enabled()) {
        if (state.device_state) {
            device_state = state.device_state;
        } else {
            device_state = upload_mlwe_state_to_device(*context_data, state);
        }
        validate_mlwe_device_state(
            *device_state, state.rows, state.cols, poly_modulus_degree,
            coeff_modulus_size, true);
    }
#endif

    auto pack_one_strip = [&](size_t strip) {
        auto evaluator_handle = make_evaluator(context);
        seal::Evaluator& evaluator = evaluator_handle.get();
        std::vector<std::vector<uint64_t>> b_coeffs(
            coeff_modulus_size, std::vector<uint64_t>(poly_modulus_degree, 0));
        std::vector<std::vector<uint64_t>> zero(
            coeff_modulus_size, std::vector<uint64_t>(poly_modulus_degree, 0));
        std::vector<std::vector<uint64_t>> component_coeffs(
            coeff_modulus_size, std::vector<uint64_t>(poly_modulus_degree, 0));

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
        if (cuda_modpack_device_keyswitch_enabled()) {
            const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
            static thread_local gpu::GpuDeviceRnsPolynomial b_ntt_device;
            static thread_local gpu::GpuDeviceRlweCiphertext device_accumulator;
            static thread_local gpu::GpuDeviceRlweCiphertext component_ntts;
            gpu::gpu_pack_mlwe_b_strip_to_device_coeff_poly_into(
                *device_state, strip, rows_per_ciphertext, b_ntt_device);
            gpu::gpu_forward_seal_ntt_inplace(gpu_context, b_ntt_device);
            gpu::gpu_reset_rlwe_accumulator_from_c0_ntt(
                b_ntt_device, device_accumulator, 2, state.scale);
            gpu::gpu_pack_mlwe_a_strip_components_to_device_ntt_batch_into(
                gpu_context, *device_state, strip, rows_per_ciphertext,
                component_ntts);
            switch_key_components_device_ntt_inplace(
                evaluator, device_accumulator, component_ntts,
                rows_per_ciphertext, switching_keys);
            outputs[strip] = make_ciphertext_from_device_ntt_rlwe(
                context, state.parms_id, device_accumulator, state.scale);
            return;
        }
#endif

        seal::Ciphertext accumulator;
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
        if (cuda_device_packing_enabled()) {
            std::vector<uint64_t> b_ntt = make_ntt_poly_from_device_coeff_poly(
                context, state.parms_id,
                gpu::gpu_pack_mlwe_b_strip_to_device_coeff_poly(
                    *device_state, strip, rows_per_ciphertext));
            std::vector<uint64_t> zero_ntt(coeff_modulus_size * poly_modulus_degree, 0);
            accumulator =
                make_ciphertext_from_ntt_polys(context, state.parms_id, b_ntt, zero_ntt, state.scale);
        } else
#endif
        {
            pack_blas_ub_strip(state.b_towers, b_coeffs, strip, state.cols, rows_per_ciphertext);
            accumulator =
                make_ciphertext_from_coeff_polys(context, state.parms_id, b_coeffs, zero, state.scale);
        }

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
        if (cuda_keyswitch_batch_enabled()) {
            std::vector<std::vector<uint64_t>> component_ntts;
            component_ntts.reserve(rows_per_ciphertext);
            for (size_t component = 0; component < rows_per_ciphertext; ++component) {
                if (cuda_device_packing_enabled()) {
                    component_ntts.push_back(
                        make_ntt_poly_from_device_coeff_poly(
                            context, state.parms_id,
                            gpu::gpu_pack_mlwe_a_component_strip_to_device_coeff_poly(
                                *device_state, component, strip,
                                rows_per_ciphertext)));
                } else {
                    pack_blas_ua_component_strip(
                        state.a_towers, component_coeffs, component, strip,
                        state.cols, rows_per_ciphertext, poly_modulus_degree);
                    component_ntts.push_back(
                        make_ntt_poly_from_coeffs_for_component(
                            context, state.parms_id, component_coeffs,
                            coeff_modulus_size, poly_modulus_degree));
                }
            }
            switch_key_components_ntt_inplace(
                evaluator, accumulator, component_ntts, switching_keys);
        } else
#endif
        {
            for (size_t component = 0; component < rows_per_ciphertext; ++component) {
                std::vector<uint64_t> component_ntt;
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
                if (cuda_device_packing_enabled()) {
                    component_ntt = make_ntt_poly_from_device_coeff_poly(
                        context, state.parms_id,
                        gpu::gpu_pack_mlwe_a_component_strip_to_device_coeff_poly(
                            *device_state, component, strip,
                            rows_per_ciphertext));
                } else
#endif
                {
                    pack_blas_ua_component_strip(
                        state.a_towers, component_coeffs, component, strip,
                        state.cols, rows_per_ciphertext, poly_modulus_degree);
                    component_ntt =
                        make_ntt_poly_from_coeffs_for_component(
                            context, state.parms_id, component_coeffs,
                            coeff_modulus_size, poly_modulus_degree);
                }
                switch_key_component_ntt_inplace(
                    evaluator, accumulator, component_ntt.data(),
                    switching_keys[component]);
            }
        }
        outputs[strip] = std::move(accumulator);
    };

    if (mode == ExecutionMode::openmp) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) num_threads(clamp_thread_count(strip_count, max_openmp_threads()))
#endif
        for (long long strip = 0; strip < static_cast<long long>(strip_count); ++strip)
            pack_one_strip(static_cast<size_t>(strip));
    }
    else {
        for (size_t strip = 0; strip < strip_count; ++strip)
            pack_one_strip(strip);
    }

    const long long micros = elapsed_micros(pack_start);
    if (mlwe_to_rlwe_micros != nullptr)
        *mlwe_to_rlwe_micros = micros;
    print_accumulated_micros("Final MLWE ModPack", micros);
    return outputs;
}

#endif

std::vector<seal::Ciphertext> multiply_plain_matrix_cipher_matrix_impl(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts,
    const HostMatrix& plain_matrix,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    long double plain_scale,
    ExecutionMode mode) {
    if (ciphertexts.empty())
        throw std::invalid_argument("ciphertexts must not be empty");
    if (row_count(plain_matrix) != shape.plaintext_rows || col_count(plain_matrix) != shape.shared_dim)
        throw std::invalid_argument("plaintext matrix dimensions do not match MatmulShape");
    if (switching_keys.size() < rows_per_ciphertext)
        throw std::invalid_argument("not enough ModPack switching keys");

    std::vector<seal::Ciphertext> coeff_ciphertexts;
    std::vector<std::vector<uint64_t>> b_matrix;
    mod_decomp_to_coeff_view_and_b_matrix(context, ciphertexts, shape.shared_dim, shape.ciphertext_cols,
                                          rows_per_ciphertext, coeff_ciphertexts, b_matrix);

    Timer timer(mode == ExecutionMode::openmp
                    ? "Algorithm 2 OpenMP: UA/UB, MLWE Rescale, and ModPack"
                    : "Algorithm 2: UA/UB, MLWE Rescale, and ModPack");
    const auto parms_id = ciphertexts.front().parms_id();
    const auto moduli = coeff_moduli(context, parms_id);
    const size_t coeff_modulus_size = moduli.size();
    const size_t poly_modulus_degree = ciphertexts.front().poly_modulus_degree();
    const size_t strip_count = shape.plaintext_rows / rows_per_ciphertext;
    const auto reducers = build_reducers(moduli);
    const double output_scale = ciphertexts.front().scale() * static_cast<double>(plain_scale);

#if defined(CKKS_MATRIX_HAS_PPMM_BACKEND)
    const std::vector<int64_t> encoded_u = encode_plain_matrix_for_blas(plain_matrix, plain_scale);
    if (mode == ExecutionMode::openmp) {
        std::cout << "OpenMP Algorithm2 max threads: " << max_openmp_threads() << std::endl;
#if defined(CKKS_MATRIX_USE_OPENBLAS)
        std::cout << "UB backend: OpenBLAS modular PP-MM + OpenMP tower parallelism" << std::endl;
        std::cout << "UA backend: coefficient-view streaming OpenBLAS PP-MM + OpenMP tower/panel/recombine parallelism" << std::endl;
#else
        std::cout << "UB backend: CUDA modular PP-MM + OpenMP tower parallelism" << std::endl;
        std::cout << "UA backend: coefficient-view path is unavailable without OpenBLAS" << std::endl;
#endif
    }
    else {
#if defined(CKKS_MATRIX_USE_OPENBLAS)
        std::cout << "UB backend: OpenBLAS modular PP-MM" << std::endl;
        std::cout << "UA backend: coefficient-view streaming OpenBLAS PP-MM" << std::endl;
#else
        std::cout << "UB backend: CUDA modular PP-MM" << std::endl;
        std::cout << "UA backend: coefficient-view path is unavailable without OpenBLAS" << std::endl;
#endif
    }

    std::vector<std::vector<uint64_t>> b_tower_products(coeff_modulus_size);
    {
        const auto ub_start = std::chrono::steady_clock::now();
        if (mode == ExecutionMode::openmp) {
            BlasThreadGuard guard;
            const int tower_threads =
                clamp_thread_count(coeff_modulus_size, max_openmp_threads());
            const int blas_threads = inner_thread_count(max_openmp_threads(), tower_threads);
            set_blas_thread_count(blas_threads);
            std::cout << "UB adaptive threads: towerThreads=" << tower_threads
                      << ", inner backend threads=" << blas_threads << std::endl;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(tower_threads)
#endif
            for (long long tower_index = 0; tower_index < static_cast<long long>(coeff_modulus_size); ++tower_index) {
                const size_t tower = static_cast<size_t>(tower_index);
                compute_blas_ub_tower(b_matrix[tower], encoded_u, reducers[tower], b_tower_products[tower],
                                   shape.plaintext_rows, shape.shared_dim, shape.ciphertext_cols);
            }
        }
        else {
            for (size_t tower = 0; tower < coeff_modulus_size; ++tower)
                compute_blas_ub_tower(b_matrix[tower], encoded_u, reducers[tower], b_tower_products[tower],
                                   shape.plaintext_rows, shape.shared_dim, shape.ciphertext_cols);
        }
        print_accumulated_micros("UB = U * B", elapsed_micros(ub_start));
    }

    std::vector<std::vector<uint64_t>> a_tower_products(coeff_modulus_size);
    {
        const auto ua_start = std::chrono::steady_clock::now();
        if (mode == ExecutionMode::openmp) {
            BlasThreadGuard guard;
            const int tower_threads =
                clamp_thread_count(coeff_modulus_size, max_openmp_threads());
            const int inner_threads = inner_thread_count(max_openmp_threads(), tower_threads);
            set_blas_thread_count(inner_threads);
            std::cout << "UA adaptive threads: towerThreads=" << tower_threads
                      << ", inner backend threads=" << inner_threads << std::endl;
#if defined(_OPENMP)
            const int previous_max_active_levels = omp_get_max_active_levels();
            omp_set_max_active_levels(std::max(previous_max_active_levels, 2));
#pragma omp parallel for schedule(static) num_threads(tower_threads)
#endif
            for (long long tower_index = 0; tower_index < static_cast<long long>(coeff_modulus_size); ++tower_index) {
                const size_t tower = static_cast<size_t>(tower_index);
                compute_blas_ua_tower_from_coeff_view(
                    coeff_ciphertexts, encoded_u, reducers[tower], a_tower_products[tower], shape.plaintext_rows,
                    shape.shared_dim, shape.ciphertext_cols, rows_per_ciphertext, poly_modulus_degree, tower,
                    inner_threads);
            }
#if defined(_OPENMP)
            omp_set_max_active_levels(previous_max_active_levels);
#endif
        }
        else {
            for (size_t tower = 0; tower < coeff_modulus_size; ++tower)
                compute_blas_ua_tower_from_coeff_view(
                    coeff_ciphertexts, encoded_u, reducers[tower], a_tower_products[tower], shape.plaintext_rows,
                    shape.shared_dim, shape.ciphertext_cols, rows_per_ciphertext, poly_modulus_degree, tower, 1);
        }
        print_accumulated_micros("UA = U * A", elapsed_micros(ua_start));
    }

    std::vector<seal::Ciphertext> outputs = build_rescaled_modpack_outputs(
        context, parms_id, a_tower_products, b_tower_products, switching_keys, shape, rows_per_ciphertext,
        coeff_modulus_size, poly_modulus_degree, strip_count, output_scale, mode);

    if (!outputs.empty())
        print_ciphertext_chain(context, "After MLWE Rescale and ModPack strip[0]", outputs.front());
    return outputs;
#else
    (void)context;
    (void)ciphertexts;
    (void)plain_matrix;
    (void)switching_keys;
    (void)shape;
    (void)rows_per_ciphertext;
    (void)plain_scale;
    (void)mode;
    throw std::logic_error("scalar fallback is not enabled; build with a PP-MM backend");
#endif
}

}  // namespace

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
bool GpuRlweEvaluationKeys::has_relin_key(GpuBackendParmsId parms_id) const {
    return relin_keys.find(parms_id) != relin_keys.end();
}

const gpu::GpuRlweSwitchKey& GpuRlweEvaluationKeys::require_relin_key(
    GpuBackendParmsId parms_id) const {
    auto found = relin_keys.find(parms_id);
    if (found == relin_keys.end())
        throw std::invalid_argument("GPU RLWE evaluation keys missing relin key");
    return found->second;
}

bool GpuRlweEvaluationKeys::has_galois_key(
    GpuBackendParmsId parms_id,
    std::uint32_t galois_elt) const {
    return galois_keys.find(std::make_pair(parms_id, galois_elt)) !=
           galois_keys.end();
}

const gpu::GpuRlweSwitchKey& GpuRlweEvaluationKeys::require_galois_key(
    GpuBackendParmsId parms_id,
    std::uint32_t galois_elt) const {
    auto found = galois_keys.find(std::make_pair(parms_id, galois_elt));
    if (found == galois_keys.end())
        throw std::invalid_argument("GPU RLWE evaluation keys missing Galois key");
    return found->second;
}

GpuRlweEvaluationKeys make_gpu_rlwe_evaluation_keys(
    const seal::SEALContext& context,
    const seal::RelinKeys* relin_keys,
    const seal::GaloisKeys* galois_keys,
    const std::vector<std::uint32_t>& galois_elts) {
    const auto key_context_data = context.key_context_data();
    if (!key_context_data)
        throw std::invalid_argument("missing key context data for GPU RLWE evaluation keys");

    if (relin_keys != nullptr) {
        if (relin_keys->parms_id() != context.key_parms_id())
            throw std::invalid_argument("GPU RLWE relin key parms mismatch");
        if (!relin_keys->has_key(2))
            throw std::invalid_argument("GPU RLWE relin key missing s^2 key");
    }
    if (galois_keys != nullptr &&
        galois_keys->parms_id() != context.key_parms_id())
        throw std::invalid_argument("GPU RLWE Galois key parms mismatch");

    GpuRlweEvaluationKeys result;
    for (auto context_data = context.first_context_data(); context_data;
         context_data = context_data->next_context_data()) {
        const GpuBackendParmsId level_id =
            to_gpu_backend_parms_id(context_data->parms_id());
        if (relin_keys != nullptr) {
            const auto wrapped = wrap_single_kswitch_key(
                static_cast<const seal::KSwitchKeys&>(*relin_keys),
                seal::RelinKeys::get_index(2));
            result.relin_keys.emplace(
                level_id,
                make_gpu_rlwe_switch_key(
                    *context_data, *key_context_data, wrapped));
        }
        if (galois_keys != nullptr) {
            for (const std::uint32_t galois_elt : galois_elts) {
                if (!galois_keys->has_key(galois_elt))
                    throw std::invalid_argument("GPU RLWE Galois key is missing");
                const auto wrapped = wrap_single_kswitch_key(
                    static_cast<const seal::KSwitchKeys&>(*galois_keys),
                    seal::GaloisKeys::get_index(galois_elt));
                result.galois_keys.emplace(
                    std::make_pair(level_id, galois_elt),
                    make_gpu_rlwe_switch_key(
                        *context_data, *key_context_data, wrapped));
            }
        }
    }
    return result;
}

GpuRlweEvaluationKeys make_gpu_rlwe_evaluation_keys(
    const seal::SEALContext& context,
    const seal::RelinKeys& relin_keys) {
    return make_gpu_rlwe_evaluation_keys(context, &relin_keys, nullptr, {});
}

GpuRlweEvaluationKeys make_gpu_rlwe_evaluation_keys(
    const seal::SEALContext& context,
    const seal::RelinKeys& relin_keys,
    const seal::GaloisKeys& galois_keys,
    const std::vector<std::uint32_t>& galois_elts) {
    return make_gpu_rlwe_evaluation_keys(
        context, &relin_keys, &galois_keys, galois_elts);
}
#endif

std::vector<seal::Ciphertext> multiply_plain_matrix_cipher_matrix(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts,
    const HostMatrix& plain_matrix,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    long double plain_scale) {
    return multiply_plain_matrix_cipher_matrix_impl(
        context, ciphertexts, plain_matrix, switching_keys, shape, rows_per_ciphertext, plain_scale,
        ExecutionMode::serial);
}

std::vector<seal::Ciphertext> multiply_plain_matrix_cipher_matrix_parallel(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts,
    const HostMatrix& plain_matrix,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    long double plain_scale) {
#if defined(_OPENMP)
    std::cout << "OpenMP max threads=" << omp_get_max_threads()
              << "; using SEAL Algorithm2 OpenMP path" << std::endl;
#else
    std::cout << "OpenMP unavailable; running serial Algorithm 2" << std::endl;
#endif
    return multiply_plain_matrix_cipher_matrix_impl(
        context, ciphertexts, plain_matrix, switching_keys, shape, rows_per_ciphertext, plain_scale,
        ExecutionMode::openmp);
}

std::vector<seal::Ciphertext> multiply_plain_matrix_cipher_matrix_chain_fused_impl(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& initial_ciphertexts,
    const std::vector<HostMatrix>& plain_matrices,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    const std::vector<MatmulShape>& shapes,
    size_t rows_per_ciphertext,
    bool open_mp) {
#if defined(CKKS_MATRIX_HAS_PPMM_BACKEND)
    if (initial_ciphertexts.empty())
        throw std::invalid_argument("initial_ciphertexts must not be empty");
    if (plain_matrices.empty() || plain_matrices.size() != shapes.size())
        throw std::invalid_argument("plain_matrices and shapes must be non-empty and have the same size");
    if (switching_keys.size() < rows_per_ciphertext)
        throw std::invalid_argument("not enough ModPack switching keys");

    const ExecutionMode mode = open_mp ? ExecutionMode::openmp : ExecutionMode::serial;
    Timer timer(mode == ExecutionMode::openmp ? "Fused MLWE chain OpenMP" : "Fused MLWE chain");

    MlweMatrixCiphertext state = decompose_rlwe_to_mlwe(context, initial_ciphertexts, shapes.front(),
                                                        rows_per_ciphertext);
    for (size_t i = 0; i < shapes.size(); ++i) {
        std::cout << "Fused MLWE PT-CT step " << (i + 1) << "/" << shapes.size() << std::endl;
        state = multiply_plain_mlwe_matrix(context, state, plain_matrices[i], shapes[i],
                                           rows_per_ciphertext, mode);
        std::cout << "After fused MLWE step " << (i + 1)
                  << ": rows=" << state.rows << ", cols=" << state.cols
                  << ", towers=" << mlwe_tower_count(state)
                  << ", log2(scale)=" << std::log2(state.scale) << std::endl;
    }

    std::vector<seal::Ciphertext> outputs =
        pack_mlwe_to_rlwe(context, state, switching_keys, rows_per_ciphertext, mode);
    if (!outputs.empty())
        print_ciphertext_chain(context, "After final fused MLWE ModPack strip[0]", outputs.front());
    return outputs;
#else
    (void)context;
    (void)initial_ciphertexts;
    (void)plain_matrices;
    (void)switching_keys;
    (void)shapes;
    (void)rows_per_ciphertext;
    (void)open_mp;
    throw std::logic_error("fused MLWE chain requires a PP-MM backend");
#endif
}

std::vector<seal::Ciphertext> multiply_plain_matrix_cipher_matrix_chain_fused(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& initial_ciphertexts,
    const std::vector<HostMatrix>& plain_matrices,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    const std::vector<MatmulShape>& shapes,
    size_t rows_per_ciphertext,
    bool open_mp) {
    return multiply_plain_matrix_cipher_matrix_chain_fused_impl(
        context, initial_ciphertexts, plain_matrices, switching_keys, shapes, rows_per_ciphertext, open_mp);
}

MlweMatrixCiphertext decompose_rlwe_to_mlwe_timed(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts,
    const MatmulShape& first_shape,
    size_t rows_per_ciphertext,
    PtCtTimingStats* timings) {
#if defined(CKKS_MATRIX_HAS_PPMM_BACKEND)
    long long micros = 0;
    MlweMatrixCiphertext state =
        decompose_rlwe_to_mlwe(context, ciphertexts, first_shape, rows_per_ciphertext, &micros);
    if (timings != nullptr)
        timings->rlwe_to_mlwe_micros = micros;
    return state;
#else
    (void)context;
    (void)ciphertexts;
    (void)first_shape;
    (void)rows_per_ciphertext;
    (void)timings;
    throw std::logic_error("RLWE to MLWE decomposition requires a PP-MM backend");
#endif
}

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
GpuPackedRlweCiphertexts upload_seal_ciphertexts_to_gpu_rlwe(
    const seal::SEALContext& context,
    const std::vector<seal::Ciphertext>& ciphertexts) {
    if (ciphertexts.empty())
        throw std::invalid_argument("ciphertexts must not be empty");

    auto context_data = context.get_context_data(ciphertexts.front().parms_id());
    if (!context_data)
        throw std::invalid_argument("invalid ciphertext parms_id");

    const std::size_t degree = context_data->parms().poly_modulus_degree();
    const std::size_t tower_count = context_data->parms().coeff_modulus().size();
    const auto& gpu_context = cached_algorithm_gpu_context(*context_data);

    GpuPackedRlweCiphertexts packed;
    packed.parms_id = to_gpu_backend_parms_id(ciphertexts.front().parms_id());
    packed.scale = ciphertexts.front().scale();
    packed.ciphertexts.reserve(ciphertexts.size());
    for (const auto& ciphertext : ciphertexts) {
        if (ciphertext.size() < 2)
            throw std::invalid_argument("ciphertext must have two components");
        if (ciphertext.parms_id() != seal_parms_id(packed.parms_id))
            throw std::invalid_argument("ciphertext parms_id mismatch");
        if (ciphertext.poly_modulus_degree() != degree ||
            ciphertext.coeff_modulus_size() != tower_count)
            throw std::invalid_argument("ciphertext shape mismatch");

        std::vector<std::vector<std::uint64_t>> components(
            2, std::vector<std::uint64_t>(degree * tower_count));
        for (std::size_t component = 0; component < 2; ++component) {
            const std::uint64_t* src = ciphertext.data(component);
            std::copy(src, src + components[component].size(),
                      components[component].begin());
        }
        auto device_ciphertext = gpu::gpu_upload_rlwe_ciphertext(
            gpu_context, components, ciphertext.is_ntt_form(),
            ciphertext.scale());
        packed.ciphertexts.push_back(
            std::make_shared<gpu::GpuDeviceRlweCiphertext>(
                std::move(device_ciphertext)));
    }
    return packed;
}

MlweMatrixCiphertext decompose_gpu_rlwe_to_mlwe_timed(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts,
    const MatmulShape& first_shape,
    size_t rows_per_ciphertext,
    PtCtTimingStats* timings) {
#if defined(CKKS_MATRIX_HAS_PPMM_BACKEND)
    const auto decomp_start = std::chrono::steady_clock::now();
    auto context_data = context.get_context_data(seal_parms_id(ciphertexts.parms_id));
    if (!context_data)
        throw std::invalid_argument("invalid GPU RLWE parms_id");
    if (rows_per_ciphertext == 0)
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");

    std::vector<const gpu::GpuDeviceRlweCiphertext*> raw_ciphertexts;
    raw_ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext)
            throw std::invalid_argument("GPU RLWE ciphertext output is empty");
        raw_ciphertexts.push_back(ciphertext.get());
    }

    const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
    MlweMatrixCiphertext state;
    state.parms_id = seal_parms_id(ciphertexts.parms_id);
    state.scale = ciphertexts.scale;
    state.rows = first_shape.shared_dim;
    state.cols = first_shape.ciphertext_cols;
    auto device_state = gpu::gpu_decompose_rlwe_ciphertexts_to_mlwe(
        gpu_context, raw_ciphertexts, state.rows, state.cols,
        rows_per_ciphertext, state.scale);
    state.device_state =
        std::make_shared<gpu::GpuDeviceMlweMatrixCiphertext>(std::move(device_state));

    const long long micros = elapsed_micros(decomp_start);
    if (timings != nullptr)
        timings->rlwe_to_mlwe_micros = micros;
    print_accumulated_micros("GPU RLWE->MLWE decompose", micros);
    return state;
#else
    (void)context;
    (void)ciphertexts;
    (void)first_shape;
    (void)rows_per_ciphertext;
    (void)timings;
    throw std::logic_error("GPU RLWE to MLWE decomposition requires a PP-MM backend");
#endif
}
#endif

MlweMatrixCiphertext multiply_plain_mlwe_matrix_timed(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const HostMatrix& plain_matrix,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    bool open_mp,
    PtCtTimingStats* timings) {
#if defined(CKKS_MATRIX_HAS_PPMM_BACKEND)
    const ExecutionMode mode = open_mp ? ExecutionMode::openmp : ExecutionMode::serial;
    return multiply_plain_mlwe_matrix(context, state, plain_matrix, shape, rows_per_ciphertext, mode, timings);
#else
    (void)context;
    (void)state;
    (void)plain_matrix;
    (void)shape;
    (void)rows_per_ciphertext;
    (void)open_mp;
    (void)timings;
    throw std::logic_error("MLWE PT-CT multiplication requires a PP-MM backend");
#endif
}

MlweMatrixCiphertext multiply_encoded_plain_mlwe_matrix_timed(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const std::vector<int64_t>& encoded_plain_matrix,
    const MatmulShape& shape,
    size_t rows_per_ciphertext,
    bool open_mp,
    PtCtTimingStats* timings) {
#if defined(CKKS_MATRIX_HAS_PPMM_BACKEND)
    const ExecutionMode mode = open_mp ? ExecutionMode::openmp : ExecutionMode::serial;
    return multiply_encoded_plain_mlwe_matrix(
        context, state, encoded_plain_matrix, shape, rows_per_ciphertext, mode, timings);
#else
    (void)context;
    (void)state;
    (void)encoded_plain_matrix;
    (void)shape;
    (void)rows_per_ciphertext;
    (void)open_mp;
    (void)timings;
    throw std::logic_error("MLWE PT-CT multiplication requires a PP-MM backend");
#endif
}

std::vector<seal::Ciphertext> pack_mlwe_to_rlwe_timed(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    size_t rows_per_ciphertext,
    bool open_mp,
    PtCtTimingStats* timings) {
#if defined(CKKS_MATRIX_HAS_PPMM_BACKEND)
    const ExecutionMode mode = open_mp ? ExecutionMode::openmp : ExecutionMode::serial;
    long long micros = 0;
    auto outputs = pack_mlwe_to_rlwe(context, state, switching_keys, rows_per_ciphertext, mode, &micros);
    if (timings != nullptr)
        timings->mlwe_to_rlwe_micros = micros;
    return outputs;
#else
    (void)context;
    (void)state;
    (void)switching_keys;
    (void)rows_per_ciphertext;
    (void)open_mp;
    (void)timings;
    throw std::logic_error("MLWE to RLWE packing requires a PP-MM backend");
#endif
}

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
GpuPackedRlweCiphertexts pack_mlwe_to_gpu_rlwe_timed(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& state,
    const std::vector<ModPackSwitchingKey>& switching_keys,
    size_t rows_per_ciphertext,
    bool open_mp,
    PtCtTimingStats* timings) {
#if defined(CKKS_MATRIX_HAS_PPMM_BACKEND)
    const ExecutionMode mode = open_mp ? ExecutionMode::openmp : ExecutionMode::serial;
    long long micros = 0;
    auto outputs = pack_mlwe_to_gpu_rlwe_impl(
        context, state, switching_keys, rows_per_ciphertext, mode, &micros,
        "Final MLWE ModPack (GPU RLWE)");
    if (timings != nullptr)
        timings->mlwe_to_rlwe_micros = micros;
    return outputs;
#else
    (void)context;
    (void)state;
    (void)switching_keys;
    (void)rows_per_ciphertext;
    (void)open_mp;
    (void)timings;
    throw std::logic_error("GPU MLWE to RLWE packing requires a PP-MM backend");
#endif
}

std::vector<seal::Ciphertext> materialize_gpu_rlwe_ciphertexts(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& packed) {
    std::vector<seal::Ciphertext> outputs(packed.ciphertexts.size());
    for (size_t i = 0; i < packed.ciphertexts.size(); ++i) {
        if (!packed.ciphertexts[i])
            throw std::invalid_argument("GPU RLWE ciphertext output is empty");
        outputs[i] = make_ciphertext_from_device_ntt_rlwe(
            context, seal_parms_id(packed.parms_id), *packed.ciphertexts[i],
            packed.ciphertexts[i]->scale);
    }
    return outputs;
}

std::vector<std::vector<std::uint64_t>> download_gpu_rlwe_ciphertext_with_c0_ntt_mask(
    const GpuCkksBackend& backend,
    GpuBackendParmsId parms_id,
    const GpuPackedRlweCiphertexts& packed,
    std::size_t index,
    const std::vector<std::uint64_t>& c0_ntt_mask) {
    if (index >= packed.ciphertexts.size())
        throw std::out_of_range("GPU RLWE ciphertext index out of range");
    if (!packed.ciphertexts[index])
        throw std::invalid_argument("GPU RLWE ciphertext output is empty");
    if (packed.parms_id != parms_id)
        throw std::invalid_argument("GPU RLWE parms_id mismatch");

    const auto level = backend.level_info(parms_id);
    const std::size_t degree = level.poly_modulus_degree;
    const std::size_t tower_count = level.coeff_moduli.size();
    if (c0_ntt_mask.size() != degree * tower_count)
        throw std::invalid_argument("GPU RLWE c0 mask size mismatch");

    const auto& device_ciphertext = *packed.ciphertexts[index];
    if (!device_ciphertext.is_ntt_form)
        throw std::invalid_argument("GPU RLWE ciphertext must be in NTT form");
    if (device_ciphertext.component_count() < 2 ||
        device_ciphertext.poly_modulus_degree() != degree ||
        device_ciphertext.tower_count() != tower_count)
        throw std::invalid_argument("GPU RLWE ciphertext shape mismatch");

    const auto& gpu_context = backend.gpu_context(parms_id);
    auto device_mask = gpu::gpu_upload_rns_poly(gpu_context, c0_ntt_mask);
    auto masked_device = gpu::gpu_clone_rlwe_ciphertext(device_ciphertext);
    gpu::gpu_add_rns_poly_to_rlwe_c0_inplace(
        gpu_context, masked_device, device_mask);
    return gpu::gpu_download_rlwe_ciphertext(masked_device);
}

std::vector<std::vector<std::uint64_t>> download_gpu_rlwe_ciphertext_with_c0_ntt_mask(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& packed,
    std::size_t index,
    const std::vector<std::uint64_t>& c0_ntt_mask) {
    SealGpuCkksBackend backend(context);
    return download_gpu_rlwe_ciphertext_with_c0_ntt_mask(
        backend, packed.parms_id, packed, index, c0_ntt_mask);
}

seal::Ciphertext materialize_gpu_rlwe_ciphertext_with_c0_ntt_mask(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& packed,
    std::size_t index,
    const std::vector<std::uint64_t>& c0_ntt_mask) {
    auto components = download_gpu_rlwe_ciphertext_with_c0_ntt_mask(
        context, packed, index, c0_ntt_mask);
    if (components.size() < 2)
        throw std::invalid_argument("GPU RLWE ciphertext must contain two components");
    return make_ciphertext_from_ntt_polys(
        context, seal_parms_id(packed.parms_id), components[0], components[1],
        packed.scale);
}

std::vector<std::uint64_t> decrypt_rlwe_ciphertext_to_coeffs_gpu(
    const GpuCkksBackend& backend,
    GpuBackendParmsId parms_id,
    const std::vector<std::vector<std::uint64_t>>& components_ntt,
    double scale) {
    return backend.decrypt_rlwe_to_coeffs(parms_id, components_ntt, scale);
}

std::vector<std::uint64_t> decrypt_rlwe_ciphertext_to_coeffs_gpu(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<std::uint64_t>>& components_ntt,
    double scale) {
    SealGpuCkksBackend backend(context, &secret_key);
    return decrypt_rlwe_ciphertext_to_coeffs_gpu(
        backend, to_gpu_backend_parms_id(parms_id), components_ntt, scale);
}

std::vector<std::uint64_t> decrypt_rlwe_ciphertext_to_ntt_poly_gpu(
    const GpuCkksBackend& backend,
    GpuBackendParmsId parms_id,
    const std::vector<std::vector<std::uint64_t>>& components_ntt,
    double scale) {
    return backend.decrypt_rlwe_to_ntt_poly(parms_id, components_ntt, scale);
}

std::vector<std::uint64_t> decrypt_rlwe_ciphertext_to_ntt_poly_gpu(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    seal::parms_id_type parms_id,
    const std::vector<std::vector<std::uint64_t>>& components_ntt,
    double scale) {
    SealGpuCkksBackend backend(context, &secret_key);
    return decrypt_rlwe_ciphertext_to_ntt_poly_gpu(
        backend, to_gpu_backend_parms_id(parms_id), components_ntt, scale);
}

std::vector<std::uint64_t> decrypt_gpu_rlwe_ciphertext_to_ntt_poly(
    const GpuCkksBackend& backend,
    GpuBackendParmsId parms_id,
    const gpu::GpuDeviceRlweCiphertext& ciphertext_ntt) {
    return backend.decrypt_device_rlwe_to_ntt_poly(parms_id, ciphertext_ntt);
}

std::vector<std::uint64_t> decrypt_gpu_rlwe_ciphertext_to_ntt_poly(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const GpuPackedRlweCiphertexts& packed,
    std::size_t index) {
    if (index >= packed.ciphertexts.size())
        throw std::out_of_range("GPU RLWE ciphertext index out of range");
    if (!packed.ciphertexts[index])
        throw std::invalid_argument("GPU RLWE ciphertext output is empty");
    SealGpuCkksBackend backend(context, &secret_key);
    return decrypt_gpu_rlwe_ciphertext_to_ntt_poly(
        backend, packed.parms_id, *packed.ciphertexts[index]);
}

std::uint64_t gpu_rlwe_ciphertext_uncompressed_bytes(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& packed,
    std::size_t index) {
    if (index >= packed.ciphertexts.size())
        throw std::out_of_range("GPU RLWE ciphertext index out of range");
    if (!packed.ciphertexts[index])
        throw std::invalid_argument("GPU RLWE ciphertext output is empty");
    if (!context.get_context_data(seal_parms_id(packed.parms_id)))
        throw std::invalid_argument("invalid GPU RLWE parms_id");
    return static_cast<std::uint64_t>(
        packed.ciphertexts[index]->word_count() * sizeof(std::uint64_t));
}

std::uint64_t gpu_rlwe_ciphertext_uncompressed_bytes(
    const GpuPackedRlweCiphertexts& packed,
    std::size_t index) {
    if (index >= packed.ciphertexts.size())
        throw std::out_of_range("GPU RLWE ciphertext index out of range");
    if (!packed.ciphertexts[index])
        throw std::invalid_argument("GPU RLWE ciphertext output is empty");
    return static_cast<std::uint64_t>(
        packed.ciphertexts[index]->word_count() * sizeof(std::uint64_t));
}

GpuPackedRlweCiphertexts clone_gpu_rlwe_ciphertexts(
    const GpuPackedRlweCiphertexts& ciphertexts) {
    GpuPackedRlweCiphertexts output;
    output.parms_id = ciphertexts.parms_id;
    output.scale = ciphertexts.scale;
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext)
            throw std::invalid_argument("GPU RLWE clone saw an empty ciphertext");
        output.ciphertexts.push_back(
            std::make_shared<gpu::GpuDeviceRlweCiphertext>(
                gpu::gpu_clone_rlwe_ciphertext(*ciphertext)));
    }
    return output;
}

GpuPackedRlweCiphertexts select_gpu_rlwe_ciphertext(
    const GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t index) {
    if (index >= ciphertexts.ciphertexts.size())
        throw std::out_of_range("GPU RLWE ciphertext index out of range");
    if (!ciphertexts.ciphertexts[index])
        throw std::invalid_argument("GPU RLWE select saw an empty ciphertext");
    GpuPackedRlweCiphertexts output;
    output.parms_id = ciphertexts.parms_id;
    output.scale = ciphertexts.ciphertexts[index]->scale;
    output.ciphertexts.push_back(
        std::make_shared<gpu::GpuDeviceRlweCiphertext>(
            gpu::gpu_clone_rlwe_ciphertext(*ciphertexts.ciphertexts[index])));
    return output;
}

void set_gpu_rlwe_ciphertexts_scale(
    GpuPackedRlweCiphertexts& ciphertexts,
    double scale) {
    ciphertexts.scale = scale;
    for (auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext)
            throw std::invalid_argument("GPU RLWE scale saw an empty ciphertext");
        ciphertext->scale = scale;
    }
}

void negate_gpu_rlwe_ciphertexts_inplace(
    const seal::SEALContext& context,
    GpuPackedRlweCiphertexts& ciphertexts) {
    auto context_data = context.get_context_data(seal_parms_id(ciphertexts.parms_id));
    if (!context_data)
        throw std::invalid_argument("invalid GPU RLWE negate parms_id");
    const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
    for (auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext)
            throw std::invalid_argument("GPU RLWE negate saw an empty ciphertext");
        gpu::gpu_negate_rlwe_ciphertext_inplace(gpu_context, *ciphertext);
    }
}

void multiply_by_x_power_gpu_rlwe_ciphertexts_inplace(
    const seal::SEALContext& context,
    GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t shift) {
    auto context_data = context.get_context_data(seal_parms_id(ciphertexts.parms_id));
    if (!context_data)
        throw std::invalid_argument("invalid GPU RLWE negacyclic shift parms_id");
    const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
    for (auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext)
            throw std::invalid_argument("GPU RLWE negacyclic shift saw an empty ciphertext");
        gpu::gpu_negacyclic_shift_rlwe_ciphertext_inplace(
            gpu_context, *ciphertext, shift);
    }
}

void multiply_by_x_power_gpu_rlwe_ciphertexts_inplace(
    const GpuCkksBackend& backend,
    GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t shift) {
    const auto level = backend.level_info(ciphertexts.parms_id);
    (void)level;
    const auto& gpu_context = backend.gpu_context(ciphertexts.parms_id);
    for (auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext)
            throw std::invalid_argument("GPU RLWE negacyclic shift saw an empty ciphertext");
        gpu::gpu_negacyclic_shift_rlwe_ciphertext_inplace(
            gpu_context, *ciphertext, shift);
    }
}

void add_plain_to_gpu_rlwe_ciphertexts_inplace(
    const seal::SEALContext& context,
    GpuPackedRlweCiphertexts& ciphertexts,
    const seal::Plaintext& plain) {
    const auto ciphertext_parms_id = seal_parms_id(ciphertexts.parms_id);
    auto context_data = context.get_context_data(ciphertext_parms_id);
    if (!context_data)
        throw std::invalid_argument("invalid GPU RLWE add-plain parms_id");
    if (plain.parms_id() != ciphertext_parms_id)
        throw std::invalid_argument("GPU RLWE add-plain parms_id mismatch");
    const std::size_t degree = context_data->parms().poly_modulus_degree();
    const std::size_t tower_count = context_data->parms().coeff_modulus().size();
    const std::size_t expected_words = degree * tower_count;
    if (plain.coeff_count() != expected_words)
        throw std::invalid_argument("GPU RLWE add-plain shape mismatch");

    std::vector<std::uint64_t> plain_words(
        plain.data(), plain.data() + static_cast<std::ptrdiff_t>(expected_words));
    const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
    auto device_plain = gpu::gpu_upload_rns_poly(gpu_context, plain_words);
    for (auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext)
            throw std::invalid_argument("GPU RLWE add-plain saw an empty ciphertext");
        gpu::gpu_add_rns_poly_to_rlwe_c0_inplace(
            gpu_context, *ciphertext, device_plain);
    }
}

void add_plain_to_gpu_rlwe_ciphertexts_inplace(
    const GpuCkksBackend& backend,
    GpuPackedRlweCiphertexts& ciphertexts,
    const GpuCkksPlaintext& plain) {
    if (plain.parms_id != ciphertexts.parms_id)
        throw std::invalid_argument("GPU RLWE add-plain parms_id mismatch");
    if (!plain.is_ntt_form)
        throw std::invalid_argument("GPU RLWE add-plain expects NTT plaintext");
    const auto level = backend.level_info(ciphertexts.parms_id);
    const std::size_t expected_words =
        level.poly_modulus_degree * level.coeff_moduli.size();
    if (plain.coeffs.size() != expected_words)
        throw std::invalid_argument("GPU RLWE add-plain shape mismatch");

    const auto& gpu_context = backend.gpu_context(ciphertexts.parms_id);
    auto device_plain = gpu::gpu_upload_rns_poly(gpu_context, plain.coeffs);
    for (auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext)
            throw std::invalid_argument("GPU RLWE add-plain saw an empty ciphertext");
        gpu::gpu_add_rns_poly_to_rlwe_c0_inplace(
            gpu_context, *ciphertext, device_plain);
    }
}

void sub_plain_from_gpu_rlwe_ciphertexts_inplace(
    const seal::SEALContext& context,
    GpuPackedRlweCiphertexts& ciphertexts,
    const seal::Plaintext& plain) {
    const auto ciphertext_parms_id = seal_parms_id(ciphertexts.parms_id);
    auto context_data = context.get_context_data(ciphertext_parms_id);
    if (!context_data)
        throw std::invalid_argument("invalid GPU RLWE sub-plain parms_id");
    if (plain.parms_id() != ciphertext_parms_id)
        throw std::invalid_argument("GPU RLWE sub-plain parms_id mismatch");
    const std::size_t degree = context_data->parms().poly_modulus_degree();
    const std::size_t tower_count = context_data->parms().coeff_modulus().size();
    const std::size_t expected_words = degree * tower_count;
    if (plain.coeff_count() != expected_words)
        throw std::invalid_argument("GPU RLWE sub-plain shape mismatch");

    std::vector<std::uint64_t> neg_plain(expected_words, 0);
    const std::uint64_t* src = plain.data();
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        const std::uint64_t modulus =
            context_data->parms().coeff_modulus()[tower].value();
        const std::size_t base = tower * degree;
        for (std::size_t i = 0; i < degree; ++i) {
            const std::uint64_t value = src[base + i];
            neg_plain[base + i] = value == 0 ? 0 : modulus - value;
        }
    }
    const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
    auto device_plain = gpu::gpu_upload_rns_poly(gpu_context, neg_plain);
    for (auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext)
            throw std::invalid_argument("GPU RLWE sub-plain saw an empty ciphertext");
        gpu::gpu_add_rns_poly_to_rlwe_c0_inplace(
            gpu_context, *ciphertext, device_plain);
    }
}

void sub_plain_from_gpu_rlwe_ciphertexts_inplace(
    const GpuCkksBackend& backend,
    GpuPackedRlweCiphertexts& ciphertexts,
    const GpuCkksPlaintext& plain) {
    if (plain.parms_id != ciphertexts.parms_id)
        throw std::invalid_argument("GPU RLWE sub-plain parms_id mismatch");
    if (!plain.is_ntt_form)
        throw std::invalid_argument("GPU RLWE sub-plain expects NTT plaintext");
    const auto level = backend.level_info(ciphertexts.parms_id);
    const std::size_t degree = level.poly_modulus_degree;
    const std::size_t tower_count = level.coeff_moduli.size();
    const std::size_t expected_words = degree * tower_count;
    if (plain.coeffs.size() != expected_words)
        throw std::invalid_argument("GPU RLWE sub-plain shape mismatch");

    std::vector<std::uint64_t> neg_plain(expected_words, 0);
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        const std::uint64_t modulus = level.coeff_moduli[tower];
        const std::size_t base = tower * degree;
        for (std::size_t i = 0; i < degree; ++i) {
            const std::uint64_t value = plain.coeffs[base + i];
            neg_plain[base + i] = value == 0 ? 0 : modulus - value;
        }
    }

    const auto& gpu_context = backend.gpu_context(ciphertexts.parms_id);
    auto device_plain = gpu::gpu_upload_rns_poly(gpu_context, neg_plain);
    for (auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext)
            throw std::invalid_argument("GPU RLWE sub-plain saw an empty ciphertext");
        gpu::gpu_add_rns_poly_to_rlwe_c0_inplace(
            gpu_context, *ciphertext, device_plain);
    }
}

GpuPackedRlweCiphertexts mod_switch_gpu_rlwe_ciphertexts_to(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts,
    seal::parms_id_type target_parms_id) {
    if (!context.get_context_data(target_parms_id))
        throw std::invalid_argument("invalid GPU RLWE mod-switch target parms_id");
    const GpuBackendParmsId target_backend_parms_id =
        to_gpu_backend_parms_id(target_parms_id);
    GpuPackedRlweCiphertexts output = clone_gpu_rlwe_ciphertexts(ciphertexts);
    while (output.parms_id != target_backend_parms_id) {
        auto context_data = context.get_context_data(seal_parms_id(output.parms_id));
        if (!context_data || !context_data->next_context_data())
            throw std::invalid_argument("GPU RLWE mod-switch target is not below source level");
        const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
        GpuPackedRlweCiphertexts next;
        next.parms_id =
            to_gpu_backend_parms_id(context_data->next_context_data()->parms_id());
        next.scale = output.scale;
        next.ciphertexts.reserve(output.ciphertexts.size());
        for (const auto& ciphertext : output.ciphertexts) {
            if (!ciphertext)
                throw std::invalid_argument("GPU RLWE mod-switch saw an empty ciphertext");
            auto dropped = gpu::gpu_mod_switch_drop_rlwe_ciphertext_to_next(
                gpu_context, *ciphertext);
            dropped.scale = output.scale;
            next.ciphertexts.push_back(
                std::make_shared<gpu::GpuDeviceRlweCiphertext>(
                    std::move(dropped)));
        }
        output = std::move(next);
    }
    return output;
}

GpuPackedRlweCiphertexts add_gpu_rlwe_ciphertexts(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs) {
    if (lhs.parms_id != rhs.parms_id)
        throw std::invalid_argument("GPU RLWE add parms_id mismatch");
    if (lhs.ciphertexts.size() != rhs.ciphertexts.size())
        throw std::invalid_argument("GPU RLWE add ciphertext count mismatch");
    auto context_data = context.get_context_data(seal_parms_id(lhs.parms_id));
    if (!context_data)
        throw std::invalid_argument("invalid GPU RLWE add parms_id");

    const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
    GpuPackedRlweCiphertexts output;
    output.parms_id = lhs.parms_id;
    output.scale = lhs.scale;
    output.ciphertexts.reserve(lhs.ciphertexts.size());
    for (std::size_t i = 0; i < lhs.ciphertexts.size(); ++i) {
        if (!lhs.ciphertexts[i] || !rhs.ciphertexts[i])
            throw std::invalid_argument("GPU RLWE add saw an empty ciphertext");
        auto sum = gpu::gpu_clone_rlwe_ciphertext(*lhs.ciphertexts[i]);
        gpu::gpu_add_rlwe_ciphertext_inplace(
            gpu_context, sum, *rhs.ciphertexts[i]);
        output.ciphertexts.push_back(
            std::make_shared<gpu::GpuDeviceRlweCiphertext>(std::move(sum)));
    }
    return output;
}

GpuPackedRlweCiphertexts add_gpu_rlwe_ciphertexts(
    const GpuCkksBackend& backend,
    const GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs) {
    if (lhs.parms_id != rhs.parms_id)
        throw std::invalid_argument("GPU RLWE add parms_id mismatch");
    if (lhs.ciphertexts.size() != rhs.ciphertexts.size())
        throw std::invalid_argument("GPU RLWE add ciphertext count mismatch");
    const auto& gpu_context = backend.gpu_context(lhs.parms_id);

    GpuPackedRlweCiphertexts output;
    output.parms_id = lhs.parms_id;
    output.scale = lhs.scale;
    output.ciphertexts.reserve(lhs.ciphertexts.size());
    for (std::size_t i = 0; i < lhs.ciphertexts.size(); ++i) {
        if (!lhs.ciphertexts[i] || !rhs.ciphertexts[i])
            throw std::invalid_argument("GPU RLWE add saw an empty ciphertext");
        auto sum = gpu::gpu_clone_rlwe_ciphertext(*lhs.ciphertexts[i]);
        gpu::gpu_add_rlwe_ciphertext_inplace(
            gpu_context, sum, *rhs.ciphertexts[i]);
        output.ciphertexts.push_back(
            std::make_shared<gpu::GpuDeviceRlweCiphertext>(std::move(sum)));
    }
    return output;
}

GpuPackedRlweCiphertexts multiply_plain_gpu_rlwe_ciphertexts_ntt(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts,
    const seal::Plaintext& plain) {
    const auto ciphertext_parms_id = seal_parms_id(ciphertexts.parms_id);
    auto context_data = context.get_context_data(ciphertext_parms_id);
    if (!context_data)
        throw std::invalid_argument("invalid GPU RLWE multiply-plain parms_id");
    if (plain.parms_id() != ciphertext_parms_id)
        throw std::invalid_argument("GPU RLWE multiply-plain parms_id mismatch");
    if (!plain.is_ntt_form())
        throw std::invalid_argument("GPU RLWE multiply-plain expects NTT plaintext");
    const std::size_t degree = context_data->parms().poly_modulus_degree();
    const std::size_t tower_count = context_data->parms().coeff_modulus().size();
    const std::size_t expected_words = degree * tower_count;
    if (plain.coeff_count() != expected_words)
        throw std::invalid_argument("GPU RLWE multiply-plain shape mismatch");

    std::vector<std::uint64_t> plain_words(
        plain.data(), plain.data() + static_cast<std::ptrdiff_t>(expected_words));
    const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
    auto device_plain = gpu::gpu_upload_rns_poly(gpu_context, plain_words);

    GpuPackedRlweCiphertexts output;
    output.parms_id = ciphertexts.parms_id;
    output.scale = ciphertexts.scale * plain.scale();
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext)
            throw std::invalid_argument("GPU RLWE multiply-plain saw an empty ciphertext");
        auto product = gpu::gpu_clone_rlwe_ciphertext(*ciphertext);
        gpu::gpu_multiply_plain_rns_poly_inplace(
            gpu_context, product, device_plain);
        product.scale = ciphertext->scale * plain.scale();
        output.ciphertexts.push_back(
            std::make_shared<gpu::GpuDeviceRlweCiphertext>(
                std::move(product)));
    }
    return output;
}

GpuPackedRlweCiphertexts multiply_gpu_rlwe_ciphertexts_ntt(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs) {
    if (lhs.parms_id != rhs.parms_id)
        throw std::invalid_argument("GPU RLWE multiply parms_id mismatch");
    if (lhs.ciphertexts.size() != rhs.ciphertexts.size())
        throw std::invalid_argument("GPU RLWE multiply ciphertext count mismatch");
    auto context_data = context.get_context_data(seal_parms_id(lhs.parms_id));
    if (!context_data)
        throw std::invalid_argument("invalid GPU RLWE multiply parms_id");

    const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
    GpuPackedRlweCiphertexts output;
    output.parms_id = lhs.parms_id;
    output.scale = lhs.scale * rhs.scale;
    output.ciphertexts.reserve(lhs.ciphertexts.size());
    for (std::size_t i = 0; i < lhs.ciphertexts.size(); ++i) {
        if (!lhs.ciphertexts[i] || !rhs.ciphertexts[i])
            throw std::invalid_argument("GPU RLWE multiply saw an empty ciphertext");
        auto product = gpu::gpu_multiply_rlwe_ciphertexts_ntt(
            gpu_context, *lhs.ciphertexts[i], *rhs.ciphertexts[i]);
        output.ciphertexts.push_back(
            std::make_shared<gpu::GpuDeviceRlweCiphertext>(std::move(product)));
    }
    return output;
}

GpuPackedRlweCiphertexts relinearize_gpu_rlwe_ciphertexts(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts,
    const seal::RelinKeys& relin_keys) {
    return relinearize_gpu_rlwe_ciphertexts(
        context, ciphertexts, make_gpu_rlwe_evaluation_keys(context, relin_keys));
}

GpuPackedRlweCiphertexts relinearize_gpu_rlwe_ciphertexts(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts,
    const GpuRlweEvaluationKeys& evaluation_keys) {
    auto context_data = context.get_context_data(seal_parms_id(ciphertexts.parms_id));
    if (!context_data)
        throw std::invalid_argument("invalid GPU RLWE relinearize parms_id");
    const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
    const auto& relin_key =
        evaluation_keys.require_relin_key(ciphertexts.parms_id);

    GpuPackedRlweCiphertexts output;
    output.parms_id = ciphertexts.parms_id;
    output.scale = ciphertexts.scale;
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext)
            throw std::invalid_argument("GPU RLWE relinearize saw an empty ciphertext");
        auto accumulator = gpu::gpu_relinearize_rlwe_ciphertext_ntt(
            gpu_context, *ciphertext, relin_key);
        output.ciphertexts.push_back(
            std::make_shared<gpu::GpuDeviceRlweCiphertext>(
                std::move(accumulator)));
    }
    return output;
}

GpuPackedRlweCiphertexts multiply_and_relinearize_gpu_rlwe_ciphertexts_ntt(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs,
    const seal::RelinKeys& relin_keys) {
    auto product = multiply_gpu_rlwe_ciphertexts_ntt(context, lhs, rhs);
    return relinearize_gpu_rlwe_ciphertexts(context, product, relin_keys);
}

GpuPackedRlweCiphertexts multiply_and_relinearize_gpu_rlwe_ciphertexts_ntt(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs,
    const GpuRlweEvaluationKeys& evaluation_keys) {
    auto product = multiply_gpu_rlwe_ciphertexts_ntt(context, lhs, rhs);
    return relinearize_gpu_rlwe_ciphertexts(context, product, evaluation_keys);
}

GpuPackedRlweCiphertexts apply_galois_gpu_rlwe_ciphertexts(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts,
    std::uint32_t galois_elt,
    const seal::GaloisKeys& galois_keys) {
    return apply_galois_gpu_rlwe_ciphertexts(
        context, ciphertexts, galois_elt,
        make_gpu_rlwe_evaluation_keys(context, nullptr, &galois_keys,
                                      {galois_elt}));
}

GpuPackedRlweCiphertexts apply_galois_gpu_rlwe_ciphertexts(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts,
    std::uint32_t galois_elt,
    const GpuRlweEvaluationKeys& evaluation_keys) {
    auto context_data = context.get_context_data(seal_parms_id(ciphertexts.parms_id));
    if (!context_data)
        throw std::invalid_argument("invalid GPU RLWE Galois parms_id");

    const auto& permutation_table =
        cached_device_galois_ntt_permutation_table(*context_data, galois_elt);
    const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
    const auto& galois_key =
        evaluation_keys.require_galois_key(ciphertexts.parms_id, galois_elt);

    GpuPackedRlweCiphertexts output;
    output.parms_id = ciphertexts.parms_id;
    output.scale = ciphertexts.scale;
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext)
            throw std::invalid_argument("GPU RLWE Galois saw an empty ciphertext");
        auto accumulator = gpu::gpu_apply_galois_ntt_rlwe_keyswitched(
            gpu_context, *ciphertext, permutation_table, galois_key);
        output.ciphertexts.push_back(
            std::make_shared<gpu::GpuDeviceRlweCiphertext>(
                std::move(accumulator)));
    }
    return output;
}

GpuPackedRlweCiphertexts rotate_gpu_rlwe_ciphertexts(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts,
    int steps,
    const seal::GaloisKeys& galois_keys) {
    const auto key_context_data = context.key_context_data();
    if (!key_context_data)
        throw std::invalid_argument("missing key context data for GPU RLWE rotation");
    const auto* galois_tool = key_context_data->galois_tool();
    if (galois_tool == nullptr)
        throw std::invalid_argument("missing Galois tool for GPU RLWE rotation");
    return apply_galois_gpu_rlwe_ciphertexts(
        context, ciphertexts, galois_tool->get_elt_from_step(steps),
        galois_keys);
}

GpuPackedRlweCiphertexts rotate_gpu_rlwe_ciphertexts(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts,
    int steps,
    const GpuRlweEvaluationKeys& evaluation_keys) {
    const auto key_context_data = context.key_context_data();
    if (!key_context_data)
        throw std::invalid_argument("missing key context data for GPU RLWE rotation");
    const auto* galois_tool = key_context_data->galois_tool();
    if (galois_tool == nullptr)
        throw std::invalid_argument("missing Galois tool for GPU RLWE rotation");
    return apply_galois_gpu_rlwe_ciphertexts(
        context, ciphertexts, galois_tool->get_elt_from_step(steps),
        evaluation_keys);
}

GpuPackedRlweCiphertexts rescale_gpu_rlwe_ciphertexts_to_next(
    const seal::SEALContext& context,
    const GpuPackedRlweCiphertexts& ciphertexts) {
    auto context_data = context.get_context_data(seal_parms_id(ciphertexts.parms_id));
    if (!context_data || !context_data->next_context_data())
        throw std::invalid_argument("invalid GPU RLWE rescale parms_id");

    const auto& gpu_context = cached_algorithm_gpu_context(*context_data);
    GpuPackedRlweCiphertexts output;
    output.parms_id =
        to_gpu_backend_parms_id(context_data->next_context_data()->parms_id());
    output.scale =
        ciphertexts.scale /
        static_cast<double>(context_data->parms().coeff_modulus().back().value());
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext)
            throw std::invalid_argument("GPU RLWE rescale saw an empty ciphertext");
        auto rescaled =
            gpu::gpu_rescale_rlwe_ciphertext_to_next(gpu_context, *ciphertext);
        output.ciphertexts.push_back(
            std::make_shared<gpu::GpuDeviceRlweCiphertext>(std::move(rescaled)));
    }
    return output;
}
#endif

MlweMatrixCiphertext encrypt_matrix_mlwe(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const HostMatrix& matrix,
    size_t rows_per_ciphertext,
    long double scale,
    bool open_mp) {
#if defined(CKKS_MATRIX_HAS_PPMM_BACKEND)
    const size_t rows = row_count(matrix);
    const size_t cols = col_count(matrix);
    const auto context_data = context.get_context_data(context.first_parms_id());
    if (!context_data)
        throw std::invalid_argument("invalid first parms_id for MLWE encryption");
    const size_t poly_modulus_degree = context_data->parms().poly_modulus_degree();
    validate_matrix_for_packing(rows, cols, poly_modulus_degree, "MLWE plaintext matrix");
    if (rows_per_ciphertext * cols != poly_modulus_degree)
        throw std::invalid_argument("rows_per_ciphertext does not match MLWE matrix column count");

    Timer timer(open_mp ? "Pure MLWE encrypt matrix OpenMP" : "Pure MLWE encrypt matrix");
    MlweMatrixCiphertext state;
    state.parms_id = context.first_parms_id();
    state.scale = static_cast<double>(scale);
    state.rows = rows;
    state.cols = cols;

    const auto moduli = coeff_moduli(context, state.parms_id);
    const auto reducers = build_reducers(moduli);
    const std::vector<int64_t> secret_matrix =
        build_secret_convolution_matrix(context, secret_key, rows_per_ciphertext, cols);
    state.a_towers.assign(moduli.size(), std::vector<uint64_t>(rows * poly_modulus_degree, 0));
    state.b_towers.assign(moduli.size(), std::vector<uint64_t>(rows * cols, 0));

    auto encrypt_tower = [&](size_t tower) {
        const uint64_t modulus = moduli[tower];
        uint64_t seed = 0x726f6a6563745241ULL ^ (0x9e3779b97f4a7c15ULL * (tower + 1));
        auto& a_tower = state.a_towers[tower];
        for (uint64_t& value : a_tower)
            value = random_mod(seed, modulus);

        std::vector<uint64_t> inner_product;
        compute_blas_right_multiply_tower(a_tower, secret_matrix, reducers[tower], inner_product,
                                       rows, poly_modulus_degree, cols);

        auto& b_tower = state.b_towers[tower];
        for (size_t row = 0; row < rows; ++row) {
            for (size_t col = 0; col < cols; ++col) {
                const size_t index = row * cols + col;
                const uint64_t encoded = encode_scaled_to_mod(matrix[row][col], scale, modulus);
                b_tower[index] = sub_mod(encoded, inner_product[index], modulus);
            }
        }
    };

    if (open_mp) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(clamp_thread_count(moduli.size(), max_openmp_threads()))
#endif
        for (long long tower = 0; tower < static_cast<long long>(moduli.size()); ++tower)
            encrypt_tower(static_cast<size_t>(tower));
    }
    else {
        for (size_t tower = 0; tower < moduli.size(); ++tower)
            encrypt_tower(tower);
    }

    std::cout << "Pure MLWE ciphertext: rows=" << state.rows << ", cols=" << state.cols
              << ", towers=" << state.a_towers.size() << ", log2(scale)=" << std::log2(state.scale) << std::endl;
    return state;
#else
    (void)context;
    (void)secret_key;
    (void)matrix;
    (void)rows_per_ciphertext;
    (void)scale;
    (void)open_mp;
    throw std::logic_error("pure MLWE encryption requires a PP-MM backend");
#endif
}

MlweMatrixCiphertext multiply_plain_matrix_mlwe_chain(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& initial_state,
    const std::vector<HostMatrix>& plain_matrices,
    const std::vector<MatmulShape>& shapes,
    size_t rows_per_ciphertext,
    bool open_mp) {
#if defined(CKKS_MATRIX_HAS_PPMM_BACKEND)
    if (plain_matrices.empty() || plain_matrices.size() != shapes.size())
        throw std::invalid_argument("plain_matrices and shapes must be non-empty and have the same size");

    const ExecutionMode mode = open_mp ? ExecutionMode::openmp : ExecutionMode::serial;
    Timer timer(mode == ExecutionMode::openmp ? "Pure MLWE chain OpenMP" : "Pure MLWE chain");
    MlweMatrixCiphertext state = initial_state;
    for (size_t i = 0; i < shapes.size(); ++i) {
        std::cout << "Pure MLWE PT-CT step " << (i + 1) << "/" << shapes.size() << std::endl;
        state = multiply_plain_mlwe_matrix(context, state, plain_matrices[i], shapes[i],
                                           rows_per_ciphertext, mode);
        std::cout << "After pure MLWE step " << (i + 1)
                  << ": rows=" << state.rows << ", cols=" << state.cols
                  << ", towers=" << mlwe_tower_count(state)
                  << ", log2(scale)=" << std::log2(state.scale) << std::endl;
    }
    return state;
#else
    (void)context;
    (void)initial_state;
    (void)plain_matrices;
    (void)shapes;
    (void)rows_per_ciphertext;
    (void)open_mp;
    throw std::logic_error("pure MLWE chain requires a PP-MM backend");
#endif
}

HostMatrix decrypt_matrix_mlwe(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const MlweMatrixCiphertext& state,
    size_t rows_per_ciphertext) {
#if defined(CKKS_MATRIX_HAS_PPMM_BACKEND)
    const MlweMatrixCiphertext* state_ptr = &state;
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    MlweMatrixCiphertext host_state;
    if (state.b_towers.empty() && state.device_state) {
        host_state = materialize_host_mlwe_state(state);
        state_ptr = &host_state;
    }
#endif
    const MlweMatrixCiphertext& mlwe = *state_ptr;
    if (mlwe.b_towers.empty())
        throw std::invalid_argument("empty MLWE ciphertext");

    Timer timer("Pure MLWE decrypt matrix");
    const auto context_data = context.get_context_data(mlwe.parms_id);
    if (!context_data)
        throw std::invalid_argument("invalid MLWE parms_id");
    const size_t poly_modulus_degree = context_data->parms().poly_modulus_degree();
    if (rows_per_ciphertext * mlwe.cols != poly_modulus_degree)
        throw std::invalid_argument("rows_per_ciphertext does not match MLWE state column count");

    const auto moduli = coeff_moduli(context, mlwe.parms_id);
    std::vector<uint64_t> inner_product;
    const bool transparent = mlwe.a_towers.empty() || mlwe.a_towers.front().empty();
    if (transparent) {
        inner_product.assign(mlwe.rows * mlwe.cols, 0);
    }
    else {
        const MontgomeryReducer reducer(moduli.front());
        const std::vector<int64_t> secret_matrix =
            build_secret_convolution_matrix(context, secret_key, rows_per_ciphertext, mlwe.cols);
        compute_blas_right_multiply_tower(mlwe.a_towers.front(), secret_matrix, reducer, inner_product,
                                       mlwe.rows, poly_modulus_degree, mlwe.cols);
    }

    HostMatrix decoded(mlwe.rows, std::vector<double>(mlwe.cols, 0.0));
    const uint64_t modulus = moduli.front();
    const auto& b_tower = mlwe.b_towers.front();
    for (size_t row = 0; row < mlwe.rows; ++row) {
        for (size_t col = 0; col < mlwe.cols; ++col) {
            const size_t index = row * mlwe.cols + col;
            const uint64_t value = add_mod(inner_product[index], b_tower[index], modulus);
            decoded[row][col] = static_cast<double>(centered_from_mod(value, modulus)) / mlwe.scale;
        }
    }
    return decoded;
#else
    (void)context;
    (void)secret_key;
    (void)state;
    (void)rows_per_ciphertext;
    throw std::logic_error("pure MLWE decryption requires a PP-MM backend");
#endif
}

namespace {

std::vector<std::vector<uint64_t>> encode_plain_matrix_towers(
    const HostMatrix& plain_matrix,
    long double scale,
    const std::vector<uint64_t>& moduli) {
    const size_t rows = row_count(plain_matrix);
    const size_t cols = col_count(plain_matrix);
    const size_t element_count = rows * cols;

    std::vector<std::vector<uint64_t>> encoded(moduli.size(), std::vector<uint64_t>(element_count, 0));
    const bool parallel_encode = rows * moduli.size() >= 1024;

#pragma omp parallel for collapse(2) schedule(static) if(parallel_encode)
    for (size_t tower = 0; tower < moduli.size(); ++tower) {
        for (size_t row = 0; row < rows; ++row) {
            const uint64_t modulus = moduli[tower];
            auto& encoded_tower = encoded[tower];
            const auto& plain_row = plain_matrix[row];
            const size_t row_base = row * cols;
            for (size_t col = 0; col < cols; ++col)
                encoded_tower[row_base + col] = encode_scaled_to_mod(plain_row[col], scale, modulus);
        }
    }

    return encoded;
}

MlweMatrixCiphertext add_plain_matrix_to_mlwe_impl(
    const seal::SEALContext& context,
    const HostMatrix& plain_matrix,
    const MlweMatrixCiphertext& ciphertext,
    const char* timer_label) {
    const MlweMatrixCiphertext* ciphertext_ptr = &ciphertext;
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    MlweMatrixCiphertext host_ciphertext;
    if (ciphertext.b_towers.empty() && ciphertext.device_state) {
        host_ciphertext = materialize_host_mlwe_state(ciphertext);
        ciphertext_ptr = &host_ciphertext;
    }
#endif
    const MlweMatrixCiphertext& ct = *ciphertext_ptr;
    if (row_count(plain_matrix) != ct.rows || col_count(plain_matrix) != ct.cols)
        throw std::invalid_argument("plain matrix dimensions do not match MLWE ciphertext");
    if (ct.b_towers.empty())
        throw std::invalid_argument("MLWE ciphertext has no B towers");

    Timer timer(timer_label);
    const auto moduli = coeff_moduli(context, ct.parms_id);
    if (ct.b_towers.size() != moduli.size())
        throw std::invalid_argument("MLWE B tower count does not match parms_id");

    const size_t element_count = ct.rows * ct.cols;
    for (size_t tower = 0; tower < moduli.size(); ++tower) {
        if (ct.b_towers[tower].size() != element_count)
            throw std::invalid_argument("unexpected MLWE B tower size");
    }

    const auto encoded_plain = encode_plain_matrix_towers(plain_matrix, ct.scale, moduli);

    MlweMatrixCiphertext result;
    result.parms_id = ct.parms_id;
    result.scale = ct.scale;
    result.rows = ct.rows;
    result.cols = ct.cols;
    result.a_towers = ct.a_towers;
    result.b_towers.assign(moduli.size(), std::vector<uint64_t>(element_count, 0));
    const bool parallel_add = ct.rows * moduli.size() >= 1024;

#pragma omp parallel for collapse(2) schedule(static) if(parallel_add)
    for (size_t tower = 0; tower < moduli.size(); ++tower) {
        for (size_t row = 0; row < ct.rows; ++row) {
            const size_t row_base = row * ct.cols;
            intel::hexl::EltwiseAddMod(result.b_towers[tower].data() + row_base,
                                       ct.b_towers[tower].data() + row_base,
                                       encoded_plain[tower].data() + row_base,
                                       ct.cols, moduli[tower]);
        }
    }
    return result;
}

}  // namespace

MlweMatrixCiphertext add_plain_matrix_to_mlwe(
    const seal::SEALContext& context,
    const HostMatrix& plain_matrix,
    const MlweMatrixCiphertext& ciphertext) {
    return add_plain_matrix_to_mlwe_impl(context, plain_matrix, ciphertext, "MLWE PT-CT add");
}

MlweMatrixCiphertext add_mlwe_to_plain_matrix(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& ciphertext,
    const HostMatrix& plain_matrix) {
    return add_plain_matrix_to_mlwe_impl(context, plain_matrix, ciphertext, "MLWE CT-PT add");
}

MlweMatrixCiphertext add_mlwe_ciphertexts(
    const seal::SEALContext& context,
    const MlweMatrixCiphertext& lhs,
    const MlweMatrixCiphertext& rhs) {
    const MlweMatrixCiphertext* lhs_ptr = &lhs;
    const MlweMatrixCiphertext* rhs_ptr = &rhs;
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    MlweMatrixCiphertext host_lhs;
    MlweMatrixCiphertext host_rhs;
    if (lhs.b_towers.empty() && lhs.device_state) {
        host_lhs = materialize_host_mlwe_state(lhs);
        lhs_ptr = &host_lhs;
    }
    if (rhs.b_towers.empty() && rhs.device_state) {
        host_rhs = materialize_host_mlwe_state(rhs);
        rhs_ptr = &host_rhs;
    }
#endif
    const MlweMatrixCiphertext& left = *lhs_ptr;
    const MlweMatrixCiphertext& right = *rhs_ptr;
    if (left.rows != right.rows || left.cols != right.cols)
        throw std::invalid_argument("MLWE ciphertext dimensions do not match");
    if (left.parms_id != right.parms_id)
        throw std::invalid_argument("MLWE ciphertext parms_id values do not match");
    if (std::abs(std::log2(left.scale) - std::log2(right.scale)) > 1e-3)
        throw std::invalid_argument("MLWE ciphertext scales do not match");
    if (left.b_towers.empty() || right.b_towers.empty())
        throw std::invalid_argument("MLWE ciphertext has no B towers");

    Timer timer("MLWE CT-CT add");
    MlweMatrixCiphertext result;
    result.parms_id = left.parms_id;
    result.scale = left.scale;
    result.rows = left.rows;
    result.cols = left.cols;

    const auto moduli = coeff_moduli(context, left.parms_id);
    if (left.b_towers.size() != moduli.size() || right.b_towers.size() != moduli.size())
        throw std::invalid_argument("MLWE B tower count does not match parms_id");

    result.b_towers.assign(moduli.size(), std::vector<uint64_t>(left.rows * left.cols, 0));
    for (size_t tower = 0; tower < moduli.size(); ++tower) {
        if (left.b_towers[tower].size() != left.rows * left.cols ||
            right.b_towers[tower].size() != left.rows * left.cols)
            throw std::invalid_argument("unexpected MLWE B tower size");
        intel::hexl::EltwiseAddMod(result.b_towers[tower].data(), left.b_towers[tower].data(),
                                   right.b_towers[tower].data(), result.b_towers[tower].size(), moduli[tower]);
    }

    const bool lhs_has_a = !left.a_towers.empty() && !left.a_towers.front().empty();
    const bool rhs_has_a = !right.a_towers.empty() && !right.a_towers.front().empty();
    if (!lhs_has_a && !rhs_has_a)
        return result;

    const size_t poly_modulus_degree = context.get_context_data(left.parms_id)->parms().poly_modulus_degree();
    const size_t a_size = left.rows * poly_modulus_degree;
    result.a_towers.assign(moduli.size(), std::vector<uint64_t>(a_size, 0));
    for (size_t tower = 0; tower < moduli.size(); ++tower) {
        if (lhs_has_a && left.a_towers[tower].size() != a_size)
            throw std::invalid_argument("unexpected left MLWE A tower size");
        if (rhs_has_a && right.a_towers[tower].size() != a_size)
            throw std::invalid_argument("unexpected right MLWE A tower size");

        if (lhs_has_a && rhs_has_a) {
            intel::hexl::EltwiseAddMod(result.a_towers[tower].data(), left.a_towers[tower].data(),
                                       right.a_towers[tower].data(), a_size, moduli[tower]);
        }
        else if (lhs_has_a) {
            std::copy(left.a_towers[tower].begin(), left.a_towers[tower].end(), result.a_towers[tower].begin());
        }
        else {
            std::copy(right.a_towers[tower].begin(), right.a_towers[tower].end(), result.a_towers[tower].begin());
        }
    }
    return result;
}

}  // namespace ckks_matrix
