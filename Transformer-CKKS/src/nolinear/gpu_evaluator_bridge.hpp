#pragma once

#include "algorithm2.hpp"

#include <seal/seal.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace transformer_ckks::nolinear {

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

inline bool gpu_nonlinear_eval_enabled() {
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    return env_enabled_or_default("HIPPO_CUDA_SEAL_NTT", true) &&
           env_enabled_or_default("HIPPO_CUDA_KEYSWITCH", false) &&
           env_enabled_or_default("HIPPO_CUDA_KEYSWITCH_BATCH", false) &&
           env_enabled_or_default("HIPPO_CUDA_NOLINEAR_EVAL", true);
#else
    return false;
#endif
}

inline bool try_gpu_square_rescale_many_inplace(
    const seal::SEALContext& context,
    std::vector<seal::Ciphertext>& ciphertexts,
    const seal::RelinKeys& relin_keys,
    double target_scale,
    bool force_target_scale) {
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    if (!gpu_nonlinear_eval_enabled() || ciphertexts.empty())
        return false;
    auto packed = ckks_matrix::upload_seal_ciphertexts_to_gpu_rlwe(
        context, ciphertexts);
    auto squared = ckks_matrix::multiply_and_relinearize_gpu_rlwe_ciphertexts_ntt(
        context, packed, packed, relin_keys);
    auto rescaled = ckks_matrix::rescale_gpu_rlwe_ciphertexts_to_next(
        context, squared);
    ciphertexts = ckks_matrix::materialize_gpu_rlwe_ciphertexts(
        context, rescaled);
    if (force_target_scale) {
        for (auto& ciphertext : ciphertexts)
            ciphertext.scale() = target_scale;
    }
    return true;
#else
    (void)context;
    (void)ciphertexts;
    (void)relin_keys;
    (void)target_scale;
    (void)force_target_scale;
    return false;
#endif
}

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
inline ckks_matrix::GpuPackedRlweCiphertexts gpu_square_rescale_packed(
    const seal::SEALContext& context,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    const seal::RelinKeys& relin_keys,
    double target_scale,
    bool force_target_scale) {
    auto squared = ckks_matrix::multiply_and_relinearize_gpu_rlwe_ciphertexts_ntt(
        context, ciphertexts, ciphertexts, relin_keys);
    auto rescaled = ckks_matrix::rescale_gpu_rlwe_ciphertexts_to_next(
        context, squared);
    if (force_target_scale)
        ckks_matrix::set_gpu_rlwe_ciphertexts_scale(rescaled, target_scale);
    return rescaled;
}
#endif

inline bool try_gpu_square_rescale_inplace(
    const seal::SEALContext& context,
    seal::Ciphertext& ciphertext,
    const seal::RelinKeys& relin_keys,
    double target_scale,
    bool force_target_scale) {
    std::vector<seal::Ciphertext> batch;
    batch.push_back(ciphertext);
    if (!try_gpu_square_rescale_many_inplace(
            context, batch, relin_keys, target_scale, force_target_scale))
        return false;
    ciphertext = std::move(batch.front());
    return true;
}

inline bool try_gpu_multiply_rescale_inplace(
    const seal::SEALContext& context,
    seal::Evaluator& evaluator,
    seal::Ciphertext& lhs,
    seal::Ciphertext& rhs,
    const seal::RelinKeys& relin_keys,
    double target_scale,
    bool force_target_scale) {
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    if (!gpu_nonlinear_eval_enabled())
        return false;
    evaluator.mod_switch_to_inplace(lhs, rhs.parms_id());
    if (force_target_scale) {
        lhs.scale() = target_scale;
        rhs.scale() = target_scale;
    }
    auto lhs_gpu = ckks_matrix::upload_seal_ciphertexts_to_gpu_rlwe(
        context, std::vector<seal::Ciphertext>{lhs});
    auto rhs_gpu = ckks_matrix::upload_seal_ciphertexts_to_gpu_rlwe(
        context, std::vector<seal::Ciphertext>{rhs});
    auto product = ckks_matrix::multiply_and_relinearize_gpu_rlwe_ciphertexts_ntt(
        context, lhs_gpu, rhs_gpu, relin_keys);
    auto rescaled = ckks_matrix::rescale_gpu_rlwe_ciphertexts_to_next(
        context, product);
    auto materialized = ckks_matrix::materialize_gpu_rlwe_ciphertexts(
        context, rescaled);
    lhs = std::move(materialized.front());
    if (force_target_scale)
        lhs.scale() = target_scale;
    return true;
#else
    (void)context;
    (void)evaluator;
    (void)lhs;
    (void)rhs;
    (void)relin_keys;
    (void)target_scale;
    (void)force_target_scale;
    return false;
#endif
}

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
inline ckks_matrix::GpuPackedRlweCiphertexts gpu_multiply_rescale_packed(
    const seal::SEALContext& context,
    const ckks_matrix::GpuPackedRlweCiphertexts& lhs,
    const ckks_matrix::GpuPackedRlweCiphertexts& rhs,
    const seal::RelinKeys& relin_keys,
    double target_scale,
    bool force_target_scale) {
    auto lhs_switched = ckks_matrix::mod_switch_gpu_rlwe_ciphertexts_to(
        context, lhs, rhs.parms_id);
    auto rhs_input = ckks_matrix::clone_gpu_rlwe_ciphertexts(rhs);
    if (force_target_scale) {
        ckks_matrix::set_gpu_rlwe_ciphertexts_scale(lhs_switched, target_scale);
        ckks_matrix::set_gpu_rlwe_ciphertexts_scale(rhs_input, target_scale);
    }
    auto product = ckks_matrix::multiply_and_relinearize_gpu_rlwe_ciphertexts_ntt(
        context, lhs_switched, rhs_input, relin_keys);
    auto rescaled = ckks_matrix::rescale_gpu_rlwe_ciphertexts_to_next(
        context, product);
    if (force_target_scale)
        ckks_matrix::set_gpu_rlwe_ciphertexts_scale(rescaled, target_scale);
    return rescaled;
}

inline ckks_matrix::GpuPackedRlweCiphertexts gpu_multiply_plain_rescale_packed(
    const seal::SEALContext& context,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    const seal::Plaintext& plain,
    double target_scale,
    bool force_target_scale) {
    auto product = ckks_matrix::multiply_plain_gpu_rlwe_ciphertexts_ntt(
        context, ciphertexts, plain);
    auto rescaled = ckks_matrix::rescale_gpu_rlwe_ciphertexts_to_next(
        context, product);
    if (force_target_scale)
        ckks_matrix::set_gpu_rlwe_ciphertexts_scale(rescaled, target_scale);
    return rescaled;
}
#endif

inline bool try_gpu_rotate_add_sums_inplace(
    const seal::SEALContext& context,
    std::vector<seal::Ciphertext>& sums,
    const std::vector<int>& steps,
    const seal::GaloisKeys& galois_keys) {
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
    if (!gpu_nonlinear_eval_enabled() || sums.empty() || steps.empty())
        return false;
    auto packed = ckks_matrix::upload_seal_ciphertexts_to_gpu_rlwe(
        context, sums);
    for (int step : steps) {
        auto rotated = ckks_matrix::rotate_gpu_rlwe_ciphertexts(
            context, packed, step, galois_keys);
        packed = ckks_matrix::add_gpu_rlwe_ciphertexts(
            context, packed, rotated);
    }
    sums = ckks_matrix::materialize_gpu_rlwe_ciphertexts(context, packed);
    return true;
#else
    (void)context;
    (void)sums;
    (void)steps;
    (void)galois_keys;
    return false;
#endif
}

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
inline ckks_matrix::GpuPackedRlweCiphertexts gpu_rotate_add_sums_packed(
    const seal::SEALContext& context,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    const std::vector<int>& steps,
    const seal::GaloisKeys& galois_keys) {
    auto sums = ckks_matrix::clone_gpu_rlwe_ciphertexts(ciphertexts);
    for (int step : steps) {
        auto rotated = ckks_matrix::rotate_gpu_rlwe_ciphertexts(
            context, sums, step, galois_keys);
        sums = ckks_matrix::add_gpu_rlwe_ciphertexts(context, sums, rotated);
    }
    return sums;
}
#endif

}  // namespace transformer_ckks::nolinear
