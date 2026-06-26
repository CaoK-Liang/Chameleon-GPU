#pragma once

#include "algorithm2.hpp"

#include <seal/seal.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace transformer_ckks::linear {

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
inline bool env_enabled_or_default(const char* name, bool default_value) {
    const char* env = std::getenv(name);
    if (env == nullptr)
        return default_value;
    std::string value(env);
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return !(value == "0" || value == "false" || value == "off" || value == "no");
}

inline bool gpu_modpack_rlwe_enabled() {
    return env_enabled_or_default("HIPPO_CUDA_SEAL_NTT", true) &&
           env_enabled_or_default("HIPPO_CUDA_DEVICE_COMPONENT", true) &&
           env_enabled_or_default("HIPPO_CUDA_DEVICE_PACKING", true) &&
           env_enabled_or_default("HIPPO_CUDA_KEYSWITCH", false) &&
           env_enabled_or_default("HIPPO_CUDA_KEYSWITCH_BATCH", false) &&
           env_enabled_or_default("HIPPO_CUDA_MODPACK_DEVICE_KEYSWITCH", true);
}

inline std::vector<seal::Ciphertext> pack_mlwe_to_rlwe_prefer_gpu(
    const seal::SEALContext& context,
    const ckks_matrix::MlweMatrixCiphertext& state,
    const std::vector<ckks_matrix::ModPackSwitchingKey>& switching_keys,
    std::size_t rows_per_ciphertext,
    bool open_mp,
    ckks_matrix::PtCtTimingStats* timings,
    ckks_matrix::GpuPackedRlweCiphertexts* gpu_output) {
    if (gpu_output != nullptr)
        *gpu_output = ckks_matrix::GpuPackedRlweCiphertexts{};
    if (!gpu_modpack_rlwe_enabled()) {
        return ckks_matrix::pack_mlwe_to_rlwe_timed(
            context, state, switching_keys, rows_per_ciphertext, open_mp, timings);
    }

    auto packed = ckks_matrix::pack_mlwe_to_gpu_rlwe_timed(
        context, state, switching_keys, rows_per_ciphertext, open_mp, timings);
    auto materialized =
        ckks_matrix::materialize_gpu_rlwe_ciphertexts(context, packed);
    if (gpu_output != nullptr)
        *gpu_output = std::move(packed);
    return materialized;
}

inline ckks_matrix::GpuPackedRlweCiphertexts move_gpu_ciphertext_range(
    ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t start,
    std::size_t count) {
    if (start + count > ciphertexts.ciphertexts.size())
        throw std::out_of_range("GPU ciphertext range exceeds vector size");
    ckks_matrix::GpuPackedRlweCiphertexts out;
    out.parms_id = ciphertexts.parms_id;
    out.scale = ciphertexts.scale;
    out.ciphertexts.reserve(count);
    auto begin = ciphertexts.ciphertexts.begin() +
                 static_cast<std::ptrdiff_t>(start);
    auto end = begin + static_cast<std::ptrdiff_t>(count);
    std::move(begin, end, std::back_inserter(out.ciphertexts));
    return out;
}
#endif

}  // namespace transformer_ckks::linear
