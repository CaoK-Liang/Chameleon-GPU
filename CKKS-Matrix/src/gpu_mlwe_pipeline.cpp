#include "gpu_mlwe_pipeline.hpp"

#include "cuda_ppmm.hpp"
#include "gpu_ckks_core.hpp"
#include "modular_arith.hpp"
#include "timing.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ckks_matrix {
namespace {

std::vector<std::int64_t> encode_plain_matrix_for_gpu_ppmm(
    const HostMatrix& plain_matrix,
    long double plain_scale) {
    const std::size_t rows = row_count(plain_matrix);
    const std::size_t cols = col_count(plain_matrix);
    std::vector<std::int64_t> encoded(rows * cols, 0);
    for (std::size_t row = 0; row < rows; ++row) {
        if (plain_matrix[row].size() != cols) {
            throw std::invalid_argument("ragged plaintext matrix");
        }
        for (std::size_t col = 0; col < cols; ++col) {
            encoded[row * cols + col] =
                encode_scaled_integer(plain_matrix[row][col], plain_scale);
        }
    }
    return encoded;
}

bool can_use_plain_encoding_cache(
    const GpuPlainMatrixEncodingCache& cache,
    const HostMatrix& plain_matrix,
    long double plain_scale,
    std::size_t rows,
    std::size_t cols) {
    return cache.source == &plain_matrix &&
           cache.plain_scale == plain_scale &&
           cache.rows == rows &&
           cache.cols == cols &&
           cache.encoded.size() == rows * cols;
}

void validate_mlwe_device_state(
    const gpu::GpuDeviceMlweMatrixCiphertext& device_state,
    std::size_t rows,
    std::size_t cols,
    std::size_t poly_modulus_degree,
    std::size_t tower_count,
    bool require_a) {
    if (device_state.rows() != rows ||
        device_state.cols() != cols ||
        device_state.poly_modulus_degree() != poly_modulus_degree ||
        device_state.tower_count() != tower_count) {
        throw std::invalid_argument("GPU MLWE device state shape mismatch");
    }
    if (require_a && !device_state.has_a()) {
        throw std::invalid_argument("GPU MLWE device state is missing a component");
    }
}

std::shared_ptr<gpu::GpuDeviceMlweMatrixCiphertext> upload_mlwe_state_to_device(
    const GpuCkksBackend& backend,
    const GpuMlweMatrixCiphertext& state) {
    const auto level = backend.level_info(state.parms_id);
    auto uploaded = gpu::gpu_upload_mlwe_ciphertext(
        backend.gpu_context(state.parms_id), state.rows, state.cols,
        state.a_towers, state.b_towers, state.scale);
    auto result =
        std::make_shared<gpu::GpuDeviceMlweMatrixCiphertext>(std::move(uploaded));
    validate_mlwe_device_state(
        *result, state.rows, state.cols, level.poly_modulus_degree,
        level.coeff_moduli.size(), true);
    return result;
}

std::shared_ptr<gpu::GpuDeviceMlweMatrixCiphertext> require_device_state(
    const GpuCkksBackend& backend,
    const GpuMlweMatrixCiphertext& state,
    bool require_a) {
    const auto level = backend.level_info(state.parms_id);
    if (state.device_state) {
        validate_mlwe_device_state(
            *state.device_state, state.rows, state.cols,
            level.poly_modulus_degree, level.coeff_moduli.size(), require_a);
        return state.device_state;
    }
    if (state.b_towers.empty() || (require_a && state.a_towers.empty())) {
        throw std::invalid_argument("GPU MLWE state has no device or host data");
    }
    return upload_mlwe_state_to_device(backend, state);
}

void validate_linear_mlwe_inputs(
    const GpuCkksLevelInfo& level,
    const GpuMlweMatrixCiphertext& state,
    const HostMatrix& plain_matrix,
    const MatmulShape& shape,
    std::size_t rows_per_ciphertext) {
    if (rows_per_ciphertext == 0) {
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");
    }
    validate_panel_matmul_shape(shape, level.poly_modulus_degree);
    if (row_count(plain_matrix) != shape.plaintext_rows ||
        col_count(plain_matrix) != shape.shared_dim) {
        throw std::invalid_argument(
            "plaintext matrix dimensions do not match GPU MLWE PT-CT step");
    }
    if (state.rows != shape.shared_dim ||
        state.cols != shape.ciphertext_cols) {
        throw std::invalid_argument("GPU MLWE PT-CT shape mismatch");
    }
}

bool same_gpu_context_moduli(
    const gpu::GpuCkksContext& lhs,
    const gpu::GpuCkksContext& rhs) {
    return lhs.poly_modulus_degree == rhs.poly_modulus_degree &&
           lhs.coeff_moduli == rhs.coeff_moduli;
}

const gpu::GpuCkksContext& effective_switch_context(
    const ChameleonGpuModPackSwitchingKey& key) {
    return key.switch_context.coeff_moduli.empty()
               ? key.key_context
               : key.switch_context;
}

bool env_enabled_or_default(const char* name, bool default_value) {
    const char* env = std::getenv(name);
    if (env == nullptr) {
        return default_value;
    }
    const std::string value(env);
    return !(value == "0" || value == "false" || value == "off" ||
             value == "no");
}

std::size_t mlwe_rescale_strip_batch_size(std::size_t strip_count) {
    if (strip_count == 0) {
        return 0;
    }
    std::size_t requested = std::min<std::size_t>(2, strip_count);
    if (const char* env = std::getenv("CHAMELEON_GPU_MLWE_RESCALE_STRIP_BATCH")) {
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(env, &end, 10);
        if (end != env) {
            requested = parsed == 0
                            ? strip_count
                            : static_cast<std::size_t>(parsed);
        }
    }
    requested = std::max<std::size_t>(requested, 1);
    return std::min(requested, strip_count);
}

const gpu::GpuDeviceUint64Buffer& upload_batched_modpack_switching_keys(
    const std::vector<ChameleonGpuModPackSwitchingKey>& switching_keys,
    std::size_t rows_per_ciphertext,
    std::size_t key_component_count,
    const gpu::GpuCkksContext& key_context,
    const gpu::GpuCkksContext& switch_context,
    bool* cache_hit) {
    if (cache_hit != nullptr) {
        *cache_hit = false;
    }
    std::size_t total_words = 0;
    for (std::size_t component = 0; component < rows_per_ciphertext;
         ++component) {
        const auto& key = switching_keys[component];
        if (key.switch_component_count != 1) {
            throw std::invalid_argument(
                "GPU MLWE ModPack expects one switching key per MLWE component");
        }
        if (key.key_component_count != key_component_count ||
            !same_gpu_context_moduli(key.key_context, key_context) ||
            !same_gpu_context_moduli(effective_switch_context(key), switch_context)) {
            throw std::invalid_argument(
                "GPU MLWE ModPack switching key contexts do not match");
        }
        total_words += key.flattened_key_ntt.size();
    }

    auto& cache_owner = switching_keys.front();
    const bool cache_enabled = gpu_modpack_device_key_cache_enabled();
    if (!cache_enabled) {
        cache_owner.device_batched_modpack_key_ntt.reset();
        cache_owner.device_batched_modpack_rows_per_ciphertext = 0;
    }
    if (cache_enabled &&
        cache_owner.device_batched_modpack_key_ntt &&
        cache_owner.device_batched_modpack_key_ntt->word_count() == total_words &&
        cache_owner.device_batched_modpack_rows_per_ciphertext ==
            rows_per_ciphertext) {
        if (cache_hit != nullptr) {
            *cache_hit = true;
        }
        return *cache_owner.device_batched_modpack_key_ntt;
    }

    std::vector<std::uint64_t> flattened_keys;
    flattened_keys.reserve(total_words);
    for (std::size_t component = 0; component < rows_per_ciphertext;
         ++component) {
        const auto& key = switching_keys[component];
        flattened_keys.insert(
            flattened_keys.end(), key.flattened_key_ntt.begin(),
            key.flattened_key_ntt.end());
    }
    cache_owner.device_batched_modpack_key_ntt =
        std::make_shared<gpu::GpuDeviceUint64Buffer>(
            gpu::gpu_upload_u64_buffer(flattened_keys));
    cache_owner.device_batched_modpack_rows_per_ciphertext =
        rows_per_ciphertext;
    return *cache_owner.device_batched_modpack_key_ntt;
}

}  // namespace

bool gpu_modpack_device_key_cache_enabled() {
    return env_enabled_or_default("CHAMELEON_MODPACK_DEVICE_KEY_CACHE", true);
}

bool gpu_modpack_device_key_preupload_enabled() {
    return gpu_modpack_device_key_cache_enabled() &&
           env_enabled_or_default("CHAMELEON_MODPACK_PREUPLOAD", true);
}

bool preload_gpu_modpack_switching_keys(
    const std::vector<ChameleonGpuModPackSwitchingKey>& switching_keys,
    std::size_t rows_per_ciphertext) {
    if (!gpu_modpack_device_key_preupload_enabled()) {
        return false;
    }
    if (rows_per_ciphertext == 0) {
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");
    }
    if (switching_keys.size() < rows_per_ciphertext) {
        throw std::invalid_argument(
            "GPU MLWE ModPack preupload requires Chameleon-owned switching keys");
    }
    const auto& first_key = switching_keys.front();
    if (first_key.switch_component_count != 1) {
        throw std::invalid_argument(
            "GPU MLWE ModPack preupload expects one switching key per MLWE component");
    }
    bool cache_hit = false;
    (void)upload_batched_modpack_switching_keys(
        switching_keys, rows_per_ciphertext, first_key.key_component_count,
        first_key.key_context, effective_switch_context(first_key),
        &cache_hit);
    return cache_hit;
}

GpuMlweMatrixCiphertext decompose_gpu_rlwe_to_mlwe_timed(
    const GpuCkksBackend& backend,
    const GpuPackedRlweCiphertexts& ciphertexts,
    const MatmulShape& first_shape,
    std::size_t rows_per_ciphertext,
    PtCtTimingStats* timings) {
    const auto decomp_start = std::chrono::steady_clock::now();
    if (ciphertexts.ciphertexts.empty()) {
        throw std::invalid_argument("GPU RLWE ciphertext batch must not be empty");
    }
    if (rows_per_ciphertext == 0) {
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");
    }

    const auto level = backend.level_info(ciphertexts.parms_id);
    validate_panel_matmul_shape(first_shape, level.poly_modulus_degree);

    std::vector<const gpu::GpuDeviceRlweCiphertext*> raw_ciphertexts;
    raw_ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument("GPU RLWE ciphertext output is empty");
        }
        raw_ciphertexts.push_back(ciphertext.get());
    }

    GpuMlweMatrixCiphertext state;
    state.parms_id = ciphertexts.parms_id;
    state.scale = ciphertexts.scale;
    state.rows = first_shape.shared_dim;
    state.cols = first_shape.ciphertext_cols;
    auto device_state = gpu::gpu_decompose_rlwe_ciphertexts_to_mlwe(
        backend.gpu_context(ciphertexts.parms_id), raw_ciphertexts,
        state.rows, state.cols, rows_per_ciphertext, state.scale);
    state.device_state =
        std::make_shared<gpu::GpuDeviceMlweMatrixCiphertext>(
            std::move(device_state));

    const long long micros = elapsed_micros(decomp_start);
    if (timings != nullptr) {
        timings->rlwe_to_mlwe_micros = micros;
    }
    print_accumulated_micros("Chameleon GPU MLWE RLWE->MLWE decompose", micros);
    return state;
}

GpuMlweMatrixCiphertext multiply_plain_mlwe_matrix_timed(
    const GpuCkksBackend& backend,
    const GpuMlweMatrixCiphertext& state,
    const HostMatrix& plain_matrix,
    const MatmulShape& shape,
    std::size_t rows_per_ciphertext,
    bool open_mp,
    GpuPlainMatrixEncodingCache* plain_cache,
    PtCtTimingStats* timings) {
    (void)open_mp;
    const auto current_level = backend.level_info(state.parms_id);
    validate_linear_mlwe_inputs(
        current_level, state, plain_matrix, shape, rows_per_ciphertext);

    if (current_level.coeff_moduli.empty()) {
        throw std::invalid_argument("GPU MLWE PT-CT level has no coefficient moduli");
    }
    const GpuBackendParmsId next_parms_id = backend.next_parms_id(state.parms_id);
    const auto next_level = backend.level_info(next_parms_id);
    if (next_level.poly_modulus_degree != current_level.poly_modulus_degree ||
        next_level.coeff_moduli.size() + 1 != current_level.coeff_moduli.size()) {
        throw std::invalid_argument("GPU MLWE PT-CT next level shape mismatch");
    }

    const long double plain_scale =
        static_cast<long double>(current_level.coeff_moduli.back());
    const auto encode_start = std::chrono::steady_clock::now();
    bool plain_cache_hit = false;
    std::vector<std::int64_t> encoded_u_storage;
    const std::vector<std::int64_t>* encoded_u = nullptr;
    if (plain_cache != nullptr &&
        can_use_plain_encoding_cache(
            *plain_cache, plain_matrix, plain_scale,
            shape.plaintext_rows, shape.shared_dim)) {
        plain_cache_hit = true;
        encoded_u = &plain_cache->encoded;
    } else {
        encoded_u_storage =
            encode_plain_matrix_for_gpu_ppmm(plain_matrix, plain_scale);
        if (plain_cache != nullptr) {
            plain_cache->source = &plain_matrix;
            plain_cache->plain_scale = plain_scale;
            plain_cache->rows = shape.plaintext_rows;
            plain_cache->cols = shape.shared_dim;
            plain_cache->encoded = encoded_u_storage;
            ++plain_cache->version;
            plain_cache->device_digit_cache = {};
            encoded_u = &plain_cache->encoded;
        } else {
            encoded_u = &encoded_u_storage;
        }
    }
    const long long encode_micros = elapsed_micros(encode_start);
    if (timings != nullptr) {
        timings->plain_encode_micros = encode_micros;
        timings->plain_encode_cache_hit = plain_cache_hit;
    }
    print_accumulated_micros(
        "Chameleon GPU MLWE encode plaintext U", encode_micros);

    const auto setup_start = std::chrono::steady_clock::now();
    const auto reducers = build_reducers(current_level.coeff_moduli);
    const auto input_device_state = require_device_state(backend, state, true);
    const long long setup_micros = elapsed_micros(setup_start);
    if (timings != nullptr) {
        timings->ppmm_setup_micros = setup_micros;
    }
    print_accumulated_micros("Chameleon GPU MLWE PP-MM setup", setup_micros);

    gpu::GpuDeviceMlweMatrixCiphertext device_products(
        shape.plaintext_rows, shape.ciphertext_cols,
        current_level.poly_modulus_degree, current_level.coeff_moduli.size(),
        true);
    const double output_scale =
        state.scale * static_cast<double>(plain_scale);
    device_products.scale = output_scale;

    {
        const auto ub_start = std::chrono::steady_clock::now();
        cuda_ppmm::compute_ub_all_towers_device_to_device(
            input_device_state->b_data(), *encoded_u, reducers,
            device_products.b_data(), current_level.coeff_moduli.size(),
            shape.plaintext_rows, shape.shared_dim,
            shape.ciphertext_cols,
            plain_cache != nullptr ? &plain_cache->device_digit_cache : nullptr,
            plain_cache != nullptr ? plain_cache->version : 0);
        const long long micros = elapsed_micros(ub_start);
        if (timings != nullptr) {
            timings->ub_micros = micros;
        }
        print_accumulated_micros("Chameleon GPU MLWE UB = U * B", micros);
    }

    {
        const auto ua_start = std::chrono::steady_clock::now();
        const std::size_t active_ua_cols = std::min(
            current_level.poly_modulus_degree,
            rows_per_ciphertext * shape.ciphertext_cols);
        cuda_ppmm::compute_ua_all_towers_device_to_device(
            input_device_state->a_data(), *encoded_u, reducers,
            device_products.a_data(), current_level.coeff_moduli.size(),
            shape.plaintext_rows, shape.shared_dim,
            current_level.poly_modulus_degree,
            plain_cache != nullptr ? &plain_cache->device_digit_cache : nullptr,
            plain_cache != nullptr ? plain_cache->version : 0,
            active_ua_cols);
        const long long micros = elapsed_micros(ua_start);
        if (timings != nullptr) {
            timings->ua_micros = micros;
        }
        std::string ua_path = cuda_ppmm::last_ua_path_label();
        if (cuda_ppmm::last_ua_used_float32()) {
            ua_path += " b=" +
                       std::to_string(cuda_ppmm::last_ua_digit_bits());
        }
        print_accumulated_micros(ua_path, micros);
    }

    GpuMlweMatrixCiphertext result;
    result.parms_id = next_parms_id;
    result.scale =
        output_scale / static_cast<double>(current_level.coeff_moduli.back());
    result.rows = shape.plaintext_rows;
    result.cols = shape.ciphertext_cols;
    result.device_state =
        std::make_shared<gpu::GpuDeviceMlweMatrixCiphertext>(
            result.rows, result.cols, next_level.poly_modulus_degree,
            next_level.coeff_moduli.size(), true);
    result.device_state->scale = result.scale;
    gpu::gpu_zero_mlwe_ciphertext(*result.device_state);

    if (result.rows % rows_per_ciphertext != 0) {
        throw std::invalid_argument(
            "GPU MLWE PT-CT result rows must be divisible by rows_per_ciphertext");
    }
    const std::size_t strip_count = result.rows / rows_per_ciphertext;
    const auto rescale_start = std::chrono::steady_clock::now();
    const auto& current_gpu_context = backend.gpu_context(state.parms_id);
    const auto& next_gpu_context = backend.gpu_context(next_parms_id);
    const std::size_t rescale_strip_batch =
        mlwe_rescale_strip_batch_size(strip_count);
    for (std::size_t first_strip = 0; first_strip < strip_count;
         first_strip += rescale_strip_batch) {
        const std::size_t batch_strips =
            std::min(rescale_strip_batch, strip_count - first_strip);
        gpu::gpu_rescale_mlwe_strip_range_to_next_batched_into(
            current_gpu_context, next_gpu_context, device_products,
            *result.device_state, first_strip, batch_strips,
            rows_per_ciphertext);
    }

    const long long rescale_micros = elapsed_micros(rescale_start);
    if (timings != nullptr) {
        timings->mlwe_rescale_micros = rescale_micros;
    }
    print_accumulated_micros("Chameleon GPU MLWE rescale", rescale_micros);
    return result;
}

GpuPackedRlweCiphertexts pack_mlwe_to_gpu_rlwe_timed(
    const GpuCkksBackend& backend,
    const GpuMlweMatrixCiphertext& state,
    const std::vector<ChameleonGpuModPackSwitchingKey>& switching_keys,
    std::size_t rows_per_ciphertext,
    bool open_mp,
    PtCtTimingStats* timings) {
    (void)open_mp;
    if (rows_per_ciphertext == 0) {
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");
    }
    if (switching_keys.size() < rows_per_ciphertext) {
        throw std::invalid_argument(
            "GPU MLWE ModPack requires Chameleon-owned switching keys");
    }
    const auto level = backend.level_info(state.parms_id);
    if (state.rows % rows_per_ciphertext != 0) {
        throw std::invalid_argument(
            "GPU MLWE rows must be divisible by rows_per_ciphertext");
    }
    const std::size_t strip_count = state.rows / rows_per_ciphertext;
    const auto device_state = require_device_state(backend, state, true);
    const auto& gpu_context = backend.gpu_context(state.parms_id);
    const auto& first_key = switching_keys.front();
    if (first_key.switch_component_count != 1) {
        throw std::invalid_argument(
            "GPU MLWE ModPack expects one switching key per MLWE component");
    }
    const std::size_t key_component_count = first_key.key_component_count;
    const auto& key_context = first_key.key_context;
    const auto& switch_context = effective_switch_context(first_key);
    const auto key_upload_start = std::chrono::steady_clock::now();
    bool modpack_key_cache_hit = false;
    const auto& batched_switching_keys = upload_batched_modpack_switching_keys(
        switching_keys, rows_per_ciphertext, key_component_count,
        key_context, switch_context, &modpack_key_cache_hit);
    const long long key_upload_micros = elapsed_micros(key_upload_start);
    if (timings != nullptr) {
        timings->modpack_key_upload_micros = key_upload_micros;
        timings->modpack_key_cache_hit = modpack_key_cache_hit;
    }
    print_accumulated_micros(
        "Chameleon GPU MLWE ModPack key upload", key_upload_micros);

    GpuPackedRlweCiphertexts packed;
    packed.parms_id = state.parms_id;
    packed.scale = state.scale;
    packed.ciphertexts.resize(strip_count);

    const auto pack_start = std::chrono::steady_clock::now();
    gpu::GpuDeviceRlweCiphertext all_strip_ntts;
    gpu::gpu_pack_mlwe_all_strips_to_device_ntt_batch_into(
        gpu_context, *device_state, rows_per_ciphertext, all_strip_ntts);
    gpu::GpuDeviceRlweCiphertext grouped_accumulators;
    const std::size_t components_per_strip = rows_per_ciphertext + 1;
    gpu::gpu_reset_grouped_rlwe_accumulators_from_components_ntt(
        all_strip_ntts, 0, components_per_strip, grouped_accumulators,
        strip_count, key_component_count, state.scale);
    gpu::gpu_keyswitch_grouped_batched_accumulate_device(
        gpu_context, key_context, switch_context, all_strip_ntts, 1,
        components_per_strip, batched_switching_keys, grouped_accumulators,
        strip_count, rows_per_ciphertext, key_component_count);
    for (std::size_t strip = 0; strip < strip_count; ++strip) {
        packed.ciphertexts[strip] =
            std::make_shared<gpu::GpuDeviceRlweCiphertext>(
                gpu::gpu_extract_rlwe_components(
                    grouped_accumulators, strip * key_component_count,
                    key_component_count));
    }

    const long long micros = elapsed_micros(pack_start);
    if (timings != nullptr) {
        timings->mlwe_to_rlwe_micros = micros;
    }
    print_accumulated_micros("Chameleon GPU MLWE ModPack", micros);
    (void)level;
    return packed;
}

}  // namespace ckks_matrix
