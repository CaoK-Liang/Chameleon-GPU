#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define private public
#include <seal/evaluator.h>
#include <seal/keygenerator.h>
#undef private

#include "seal_low_level.hpp"

#include "seal_compat.hpp"
#ifdef CKKS_MATRIX_USE_CUDA_SEAL_NTT
#include "gpu_ckks_context.hpp"
#include "gpu_ckks_core.hpp"
#endif

#include <seal/util/iterator.h>
#include <seal/util/ntt.h>
#include <seal/util/polycore.h>

namespace ckks_matrix {
namespace {

const seal::SEALContext::ContextData& require_context_data(const seal::SEALContext& context,
                                                         seal::parms_id_type parms_id) {
    auto data = context.get_context_data(parms_id);
    if (!data)
        throw std::invalid_argument("parms_id is not valid for this SEALContext");
    return *data;
}

#ifdef CKKS_MATRIX_USE_CUDA_SEAL_NTT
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

bool cuda_seal_ntt_enabled() {
    return env_enabled_or_default("HIPPO_CUDA_SEAL_NTT", true);
}

bool cuda_rescale_ntt_enabled() {
    return env_enabled_or_default("HIPPO_CUDA_RESCALE_NTT", true);
}

bool cuda_keyswitch_enabled() {
    return env_enabled_or_default("HIPPO_CUDA_KEYSWITCH", false);
}

bool cuda_keyswitch_batch_enabled() {
    return cuda_keyswitch_enabled() &&
           env_enabled_or_default("HIPPO_CUDA_KEYSWITCH_BATCH", false);
}

std::string gpu_context_key(const seal::SEALContext::ContextData& context_data) {
    const auto& parms = context_data.parms();
    std::ostringstream key;
    key << parms.poly_modulus_degree();
    for (const auto& modulus : parms.coeff_modulus())
        key << ':' << modulus.value();
    return key.str();
}

const gpu::GpuCkksContext& cached_gpu_context(
    const seal::SEALContext::ContextData& context_data) {
    static std::mutex cache_mutex;
    static std::map<std::string, std::shared_ptr<gpu::GpuCkksContext>> cache;

    const std::string key = gpu_context_key(context_data);
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto found = cache.find(key);
    if (found != cache.end())
        return *found->second;

    const auto& parms = context_data.parms();
    std::vector<std::uint64_t> coeff_moduli;
    coeff_moduli.reserve(parms.coeff_modulus().size());
    for (const auto& modulus : parms.coeff_modulus())
        coeff_moduli.push_back(modulus.value());

    auto created = std::make_shared<gpu::GpuCkksContext>(
        gpu::make_gpu_ckks_context_from_moduli(
            parms.poly_modulus_degree(), coeff_moduli));
    const auto inserted = cache.emplace(key, std::move(created));
    return *inserted.first->second;
}

const gpu::GpuCkksContext& cached_switch_gpu_context(
    const seal::SEALContext::ContextData& current_data,
    const seal::SEALContext::ContextData& key_data) {
    static std::mutex cache_mutex;
    static std::map<std::string, std::shared_ptr<gpu::GpuCkksContext>> cache;

    std::vector<std::uint64_t> coeff_moduli;
    for (const auto& modulus : current_data.parms().coeff_modulus())
        coeff_moduli.push_back(modulus.value());
    coeff_moduli.push_back(key_data.parms().coeff_modulus().back().value());

    std::ostringstream key;
    key << current_data.parms().poly_modulus_degree();
    for (const auto modulus : coeff_moduli)
        key << ':' << modulus;

    std::lock_guard<std::mutex> lock(cache_mutex);
    auto found = cache.find(key.str());
    if (found != cache.end())
        return *found->second;

    auto created = std::make_shared<gpu::GpuCkksContext>(
        gpu::make_gpu_ckks_context_from_moduli(
            current_data.parms().poly_modulus_degree(), coeff_moduli));
    const auto inserted = cache.emplace(key.str(), std::move(created));
    return *inserted.first->second;
}

struct FlattenedSwitchKey {
    std::size_t key_component_count = 0;
    std::vector<std::uint64_t> data;
};

struct FlattenedSwitchKeyBatch {
    std::size_t switch_component_count = 0;
    std::size_t key_component_count = 0;
    std::vector<std::uint64_t> data;
};

struct DeviceFlattenedSwitchKeyBatch {
    std::size_t switch_component_count = 0;
    std::size_t key_component_count = 0;
    std::shared_ptr<gpu::GpuDeviceUint64Buffer> data;
};

std::string flattened_switch_key_batch_cache_key(
    const std::vector<ModPackSwitchingKey>& switching_keys,
    std::size_t switch_component_count,
    const seal::SEALContext::ContextData& current_data,
    const seal::SEALContext::ContextData& key_data) {
    std::ostringstream cache_key;
    cache_key << reinterpret_cast<std::uintptr_t>(switching_keys.data())
              << '|' << switch_component_count
              << '|' << gpu_context_key(current_data)
              << '|' << gpu_context_key(key_data);
    return cache_key.str();
}

const FlattenedSwitchKey& cached_flattened_switch_key(
    const ModPackSwitchingKey& switching_key,
    const seal::SEALContext::ContextData& current_data,
    const seal::SEALContext::ContextData& key_data) {
    static std::mutex cache_mutex;
    static std::map<std::string, std::shared_ptr<FlattenedSwitchKey>> cache;

    std::ostringstream cache_key;
    cache_key << reinterpret_cast<std::uintptr_t>(&switching_key)
              << '|' << gpu_context_key(current_data)
              << '|' << gpu_context_key(key_data);

    std::lock_guard<std::mutex> lock(cache_mutex);
    auto found = cache.find(cache_key.str());
    if (found != cache.end())
        return *found->second;

    const std::size_t degree = current_data.parms().poly_modulus_degree();
    const std::size_t decomp_modulus_size = current_data.parms().coeff_modulus().size();
    const std::size_t rns_modulus_size = decomp_modulus_size + 1;
    const std::size_t key_modulus_size = key_data.parms().coeff_modulus().size();
    const auto& key_vector = switching_key.data()[0];
    if (key_vector.size() < decomp_modulus_size)
        throw std::invalid_argument("switching key has too few decomposition components");

    auto flattened = std::make_shared<FlattenedSwitchKey>();
    flattened->key_component_count = key_vector[0].data().size();
    flattened->data.resize(
        decomp_modulus_size * flattened->key_component_count * rns_modulus_size * degree);

    for (std::size_t j = 0; j < decomp_modulus_size; ++j) {
        const auto& public_key_ct = key_vector[j].data();
        for (std::size_t component = 0; component < flattened->key_component_count; ++component) {
            for (std::size_t tower = 0; tower < rns_modulus_size; ++tower) {
                const std::size_t key_index =
                    tower == decomp_modulus_size ? key_modulus_size - 1 : tower;
                const std::uint64_t* src =
                    public_key_ct.data(component) + key_index * degree;
                const std::size_t dst_base =
                    ((j * flattened->key_component_count + component) *
                         rns_modulus_size +
                     tower) *
                    degree;
                std::copy(
                    src, src + degree,
                    flattened->data.begin() + static_cast<std::ptrdiff_t>(dst_base));
            }
        }
    }

    const auto inserted = cache.emplace(cache_key.str(), std::move(flattened));
    return *inserted.first->second;
}

const FlattenedSwitchKeyBatch& cached_flattened_switch_key_batch(
    const std::vector<ModPackSwitchingKey>& switching_keys,
    std::size_t switch_component_count,
    const seal::SEALContext::ContextData& current_data,
    const seal::SEALContext::ContextData& key_data) {
    if (switch_component_count == 0)
        throw std::invalid_argument("switch component count must be non-zero");
    if (switching_keys.size() < switch_component_count)
        throw std::invalid_argument("not enough switching keys for batched key-switch");

    static std::mutex cache_mutex;
    static std::map<std::string, std::shared_ptr<FlattenedSwitchKeyBatch>> cache;

    const std::string cache_key = flattened_switch_key_batch_cache_key(
        switching_keys, switch_component_count, current_data, key_data);

    std::lock_guard<std::mutex> lock(cache_mutex);
    auto found = cache.find(cache_key);
    if (found != cache.end())
        return *found->second;

    auto flattened = std::make_shared<FlattenedSwitchKeyBatch>();
    flattened->switch_component_count = switch_component_count;
    for (std::size_t component = 0; component < switch_component_count; ++component) {
        const auto& single =
            cached_flattened_switch_key(switching_keys[component], current_data, key_data);
        if (component == 0) {
            flattened->key_component_count = single.key_component_count;
            flattened->data.reserve(single.data.size() * switch_component_count);
        } else if (single.key_component_count != flattened->key_component_count) {
            throw std::invalid_argument("batched key-switch keys have inconsistent component counts");
        }
        flattened->data.insert(
            flattened->data.end(), single.data.begin(), single.data.end());
    }

    const auto inserted = cache.emplace(cache_key, std::move(flattened));
    return *inserted.first->second;
}

const DeviceFlattenedSwitchKeyBatch& cached_device_flattened_switch_key_batch(
    const std::vector<ModPackSwitchingKey>& switching_keys,
    std::size_t switch_component_count,
    const seal::SEALContext::ContextData& current_data,
    const seal::SEALContext::ContextData& key_data) {
    const auto& host = cached_flattened_switch_key_batch(
        switching_keys, switch_component_count, current_data, key_data);

    static std::mutex cache_mutex;
    static std::map<std::string, std::shared_ptr<DeviceFlattenedSwitchKeyBatch>> cache;
    const std::string cache_key = flattened_switch_key_batch_cache_key(
        switching_keys, switch_component_count, current_data, key_data);

    std::lock_guard<std::mutex> lock(cache_mutex);
    auto found = cache.find(cache_key);
    if (found != cache.end())
        return *found->second;

    auto device = std::make_shared<DeviceFlattenedSwitchKeyBatch>();
    device->switch_component_count = host.switch_component_count;
    device->key_component_count = host.key_component_count;
    device->data = std::make_shared<gpu::GpuDeviceUint64Buffer>(
        gpu::gpu_upload_u64_buffer(host.data));
    const auto inserted = cache.emplace(cache_key, std::move(device));
    return *inserted.first->second;
}
#endif

}  // namespace

std::vector<uint64_t> coeff_moduli(const seal::SEALContext& context, seal::parms_id_type parms_id) {
    const auto& context_data = require_context_data(context, parms_id);
    std::vector<uint64_t> moduli;
    for (const auto& modulus : context_data.parms().coeff_modulus())
        moduli.push_back(modulus.value());
    return moduli;
}

void transform_poly_to_ntt_inplace(const seal::SEALContext& context, seal::parms_id_type parms_id, uint64_t* poly) {
    const auto& context_data = require_context_data(context, parms_id);
    const size_t n = context_data.parms().poly_modulus_degree();
    const size_t k = context_data.parms().coeff_modulus().size();
#ifdef CKKS_MATRIX_USE_CUDA_SEAL_NTT
    if (cuda_seal_ntt_enabled()) {
        gpu::gpu_forward_seal_ntt_inplace(cached_gpu_context(context_data), poly, n * k);
        return;
    }
#endif
    seal::util::ntt_negacyclic_harvey(seal::util::RNSIter(poly, n), k, context_data.small_ntt_tables());
}

void transform_poly_from_ntt_inplace(const seal::SEALContext& context, seal::parms_id_type parms_id, uint64_t* poly) {
    const auto& context_data = require_context_data(context, parms_id);
    const size_t n = context_data.parms().poly_modulus_degree();
    const size_t k = context_data.parms().coeff_modulus().size();
#ifdef CKKS_MATRIX_USE_CUDA_SEAL_NTT
    if (cuda_seal_ntt_enabled()) {
        gpu::gpu_inverse_seal_ntt_inplace(cached_gpu_context(context_data), poly, n * k);
        return;
    }
#endif
    seal::util::inverse_ntt_negacyclic_harvey(seal::util::RNSIter(poly, n), k, context_data.small_ntt_tables());
}

std::vector<uint64_t> rescale_ntt_poly_to_next(
    const seal::SEALContext& context, seal::parms_id_type parms_id, const std::vector<uint64_t>& poly) {
    const auto& context_data = require_context_data(context, parms_id);
    const auto next_context_data = context_data.next_context_data();
    if (!next_context_data)
        throw std::invalid_argument("end of modulus switching chain reached");

    const size_t n = context_data.parms().poly_modulus_degree();
    const size_t k = context_data.parms().coeff_modulus().size();
    const size_t next_k = next_context_data->parms().coeff_modulus().size();
    if (poly.size() != n * k)
        throw std::invalid_argument("unexpected NTT poly size for rescale");

#ifdef CKKS_MATRIX_USE_CUDA_SEAL_NTT
    if (cuda_rescale_ntt_enabled())
        return gpu::gpu_rescale_ntt_poly_to_next(cached_gpu_context(context_data), poly);
#endif

    std::vector<uint64_t> scratch(poly);
    context_data.rns_tool()->divide_and_round_q_last_ntt_inplace(
        seal::util::RNSIter(scratch.data(), n), context_data.small_ntt_tables(), seal::MemoryManager::GetPool());
    return std::vector<uint64_t>(scratch.begin(), scratch.begin() + static_cast<std::ptrdiff_t>(n * next_k));
}

std::vector<ModPackSwitchingKey> create_mod_pack_switching_keys(
    const seal::SEALContext& context, const seal::SecretKey& secret_key, size_t rows_per_ciphertext) {
    if (rows_per_ciphertext == 0)
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");

    const auto& key_context_data = *context.key_context_data();
    const size_t n = key_context_data.parms().poly_modulus_degree();
    const size_t k = key_context_data.parms().coeff_modulus().size();
    if (n % rows_per_ciphertext != 0)
        throw std::invalid_argument("rows_per_ciphertext must divide the ring dimension");

    std::vector<uint64_t> secret_coeff(secret_key.data().data(), secret_key.data().data() + n * k);
    seal::util::inverse_ntt_negacyclic_harvey(
        seal::util::RNSIter(secret_coeff.data(), n), k, key_context_data.small_ntt_tables());

    seal::KeyGenerator keygen(context, secret_key);
    std::vector<ModPackSwitchingKey> keys;
    keys.reserve(rows_per_ciphertext);

    const size_t small_dim = n / rows_per_ciphertext;
    for (size_t component = 0; component < rows_per_ciphertext; ++component) {
        std::vector<uint64_t> component_key(n * k, 0);
        for (size_t tower = 0; tower < k; ++tower) {
            const size_t tower_base = tower * n;
            for (size_t h = 0; h < small_dim; ++h)
                component_key[tower_base + h * rows_per_ciphertext] =
                    secret_coeff[tower_base + h * rows_per_ciphertext + component];
        }

        seal::util::ntt_negacyclic_harvey(
            seal::util::RNSIter(component_key.data(), n), k, key_context_data.small_ntt_tables());

        ModPackSwitchingKey key;
        key.data().resize(1);
        keygen.generate_one_kswitch_key(seal::util::ConstRNSIter(component_key.data(), n), key.data()[0], false);
        key.parms_id() = context.key_parms_id();
        keys.push_back(std::move(key));
    }

    return keys;
}

void switch_key_component_inplace(const seal::SEALContext& context,
                               seal::Ciphertext& accumulator,
                               const seal::Ciphertext& component_ciphertext,
                               const ModPackSwitchingKey& switching_key) {
    auto evaluator_handle = make_evaluator(context);
    seal::Evaluator& evaluator = evaluator_handle.get();
    switch_key_component_inplace(evaluator, accumulator, component_ciphertext, switching_key);
}

void switch_key_component_inplace(const seal::Evaluator& evaluator,
                               seal::Ciphertext& accumulator,
                               const seal::Ciphertext& component_ciphertext,
                               const ModPackSwitchingKey& switching_key) {
    if (component_ciphertext.size() < 2)
        throw std::invalid_argument("component ciphertext must contain c1");
    if (component_ciphertext.parms_id() != accumulator.parms_id())
        throw std::invalid_argument("component and accumulator levels do not match");

    const size_t n = component_ciphertext.poly_modulus_degree();
    evaluator.switch_key_inplace(
        accumulator, seal::util::ConstRNSIter(component_ciphertext.data(1), n), switching_key, 0);
}

void switch_key_component_ntt_inplace(const seal::Evaluator& evaluator,
                                   seal::Ciphertext& accumulator,
                                   const uint64_t* component_ntt,
                                   const ModPackSwitchingKey& switching_key) {
    if (component_ntt == nullptr)
        throw std::invalid_argument("component NTT pointer must not be null");

    const size_t n = accumulator.poly_modulus_degree();
#ifdef CKKS_MATRIX_USE_CUDA_SEAL_NTT
    if (cuda_keyswitch_enabled()) {
        const auto& context = evaluator.context_;
        auto current_data = context.get_context_data(accumulator.parms_id());
        auto key_data = context.key_context_data();
        if (!current_data || !key_data)
            throw std::invalid_argument("invalid context data for GPU key-switch");
        if (current_data->parms().scheme() != seal::scheme_type::ckks)
            throw std::invalid_argument("GPU key-switch stage path currently supports CKKS only");
        if (!accumulator.is_ntt_form())
            throw std::invalid_argument("GPU key-switch accumulator must be in NTT form");

        const std::size_t decomp_modulus_size =
            current_data->parms().coeff_modulus().size();
        const auto& flattened =
            cached_flattened_switch_key(switching_key, *current_data, *key_data);
        if (accumulator.size() < flattened.key_component_count)
            throw std::invalid_argument("accumulator has too few components for GPU key-switch");

        std::vector<std::uint64_t> target(
            component_ntt, component_ntt + decomp_modulus_size * n);
        std::vector<std::uint64_t> accumulator_words(
            flattened.key_component_count * decomp_modulus_size * n);
        for (std::size_t component = 0; component < flattened.key_component_count; ++component) {
            std::copy(
                accumulator.data(component),
                accumulator.data(component) + decomp_modulus_size * n,
                accumulator_words.begin() +
                    static_cast<std::ptrdiff_t>(component * decomp_modulus_size * n));
        }

        const auto& current_gpu_context = cached_gpu_context(*current_data);
        const auto& key_gpu_context = cached_gpu_context(*key_data);
        const auto& switch_gpu_context = cached_switch_gpu_context(*current_data, *key_data);
        auto stage1 = gpu::gpu_keyswitch_stage1_accumulate(
            current_gpu_context, key_gpu_context, target, flattened.data,
            flattened.key_component_count);
        auto switched = gpu::gpu_keyswitch_stage2_modswitch_accumulate(
            switch_gpu_context, current_gpu_context, stage1, accumulator_words,
            flattened.key_component_count);

        for (std::size_t component = 0; component < flattened.key_component_count; ++component) {
            std::copy(
                switched.begin() +
                    static_cast<std::ptrdiff_t>(component * decomp_modulus_size * n),
                switched.begin() +
                    static_cast<std::ptrdiff_t>((component + 1) * decomp_modulus_size * n),
                accumulator.data(component));
        }
        return;
    }
#endif
    evaluator.switch_key_inplace(accumulator, seal::util::ConstRNSIter(component_ntt, n), switching_key, 0);
}

#ifdef CKKS_MATRIX_USE_CUDA_SEAL_NTT
void switch_key_components_device_ntt_inplace(
    const seal::Evaluator& evaluator,
    gpu::GpuDeviceRlweCiphertext& accumulator_ntt,
    const gpu::GpuDeviceRlweCiphertext& component_ntts,
    std::size_t switch_component_count,
    const std::vector<ModPackSwitchingKey>& switching_keys) {
    if (switch_component_count == 0)
        return;
    if (!cuda_keyswitch_batch_enabled())
        throw std::logic_error("device batch key-switch requires HIPPO_CUDA_KEYSWITCH=1 and HIPPO_CUDA_KEYSWITCH_BATCH=1");
    if (switching_keys.size() < switch_component_count)
        throw std::invalid_argument("not enough switching keys for device component batch");

    const auto& context = evaluator.context_;
    auto key_data = context.key_context_data();
    if (!key_data)
        throw std::invalid_argument("invalid key context data for device batched GPU key-switch");

    // The device accumulator carries only layout, not parms_id. All current callers
    // build it for the evaluator's active ciphertext parms_id, passed via the target
    // component layout and switching keys.
    const std::size_t degree = accumulator_ntt.poly_modulus_degree();
    auto current_data = context.first_context_data();
    for (auto data = context.first_context_data(); data; data = data->next_context_data()) {
        if (data->parms().poly_modulus_degree() == degree &&
            data->parms().coeff_modulus().size() == accumulator_ntt.tower_count()) {
            current_data = data;
            break;
        }
    }
    if (!current_data || current_data->parms().coeff_modulus().size() != accumulator_ntt.tower_count())
        throw std::invalid_argument("invalid context data for device batched GPU key-switch");
    if (current_data->parms().scheme() != seal::scheme_type::ckks)
        throw std::invalid_argument("device batched GPU key-switch currently supports CKKS only");
    if (!accumulator_ntt.is_ntt_form || !component_ntts.is_ntt_form)
        throw std::invalid_argument("device batched GPU key-switch inputs must be in NTT form");
    if (component_ntts.component_count() < switch_component_count)
        throw std::invalid_argument("device batched GPU key-switch target batch is too small");
    if (component_ntts.poly_modulus_degree() != degree ||
        component_ntts.tower_count() != accumulator_ntt.tower_count())
        throw std::invalid_argument("device batched GPU key-switch target shape mismatch");

    const auto& flattened = cached_device_flattened_switch_key_batch(
        switching_keys, switch_component_count, *current_data, *key_data);
    if (accumulator_ntt.component_count() < flattened.key_component_count)
        throw std::invalid_argument("device accumulator has too few components for batched GPU key-switch");

    const auto& current_gpu_context = cached_gpu_context(*current_data);
    const auto& key_gpu_context = cached_gpu_context(*key_data);
    const auto& switch_gpu_context =
        cached_switch_gpu_context(*current_data, *key_data);
    gpu::gpu_keyswitch_batched_accumulate_device(
        current_gpu_context, key_gpu_context, switch_gpu_context,
        component_ntts, *flattened.data, accumulator_ntt,
        switch_component_count, flattened.key_component_count);
}
#endif

void switch_key_components_ntt_inplace(
    const seal::Evaluator& evaluator,
    seal::Ciphertext& accumulator,
    const std::vector<std::vector<uint64_t>>& component_ntts,
    const std::vector<ModPackSwitchingKey>& switching_keys) {
    if (component_ntts.empty())
        return;
    if (switching_keys.size() < component_ntts.size())
        throw std::invalid_argument("not enough switching keys for component batch");

    const std::size_t n = accumulator.poly_modulus_degree();
#ifdef CKKS_MATRIX_USE_CUDA_SEAL_NTT
    if (cuda_keyswitch_batch_enabled()) {
        const auto& context = evaluator.context_;
        auto current_data = context.get_context_data(accumulator.parms_id());
        auto key_data = context.key_context_data();
        if (!current_data || !key_data)
            throw std::invalid_argument("invalid context data for batched GPU key-switch");
        if (current_data->parms().scheme() != seal::scheme_type::ckks)
            throw std::invalid_argument("batched GPU key-switch currently supports CKKS only");
        if (!accumulator.is_ntt_form())
            throw std::invalid_argument("batched GPU key-switch accumulator must be in NTT form");

        const std::size_t decomp_modulus_size =
            current_data->parms().coeff_modulus().size();
        const std::size_t poly_words = decomp_modulus_size * n;
        const auto& flattened = cached_flattened_switch_key_batch(
            switching_keys, component_ntts.size(), *current_data, *key_data);
        if (accumulator.size() < flattened.key_component_count)
            throw std::invalid_argument("accumulator has too few components for batched GPU key-switch");

        std::vector<std::uint64_t> targets;
        targets.reserve(component_ntts.size() * poly_words);
        for (const auto& component_ntt : component_ntts) {
            if (component_ntt.size() != poly_words)
                throw std::invalid_argument("unexpected component NTT size for batched GPU key-switch");
            targets.insert(targets.end(), component_ntt.begin(), component_ntt.end());
        }

        std::vector<std::uint64_t> accumulator_words(
            flattened.key_component_count * poly_words);
        for (std::size_t component = 0;
             component < flattened.key_component_count;
             ++component) {
            std::copy(
                accumulator.data(component),
                accumulator.data(component) + poly_words,
                accumulator_words.begin() +
                    static_cast<std::ptrdiff_t>(component * poly_words));
        }

        const auto& current_gpu_context = cached_gpu_context(*current_data);
        const auto& key_gpu_context = cached_gpu_context(*key_data);
        const auto& switch_gpu_context = cached_switch_gpu_context(*current_data, *key_data);
        auto switched = gpu::gpu_keyswitch_batched_accumulate(
            current_gpu_context, key_gpu_context, switch_gpu_context,
            targets, flattened.data, accumulator_words, component_ntts.size(),
            flattened.key_component_count);

        for (std::size_t component = 0;
             component < flattened.key_component_count;
             ++component) {
            std::copy(
                switched.begin() +
                    static_cast<std::ptrdiff_t>(component * poly_words),
                switched.begin() +
                    static_cast<std::ptrdiff_t>((component + 1) * poly_words),
                accumulator.data(component));
        }
        return;
    }
#endif

    for (std::size_t component = 0; component < component_ntts.size(); ++component) {
        if (component_ntts[component].empty())
            throw std::invalid_argument("component NTT must not be empty");
        switch_key_component_ntt_inplace(
            evaluator, accumulator, component_ntts[component].data(),
            switching_keys[component]);
    }
}

}  // namespace ckks_matrix
