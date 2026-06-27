#pragma once

#include "algorithm2.hpp"

#include <seal/seal.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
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

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
inline std::vector<std::uint32_t> gpu_galois_elts_for_steps(
    const seal::SEALContext& context,
    const std::vector<int>& steps) {
    const auto key_context_data = context.key_context_data();
    if (!key_context_data)
        throw std::invalid_argument("missing key context data for GPU nonlinear rotations");
    const auto* galois_tool = key_context_data->galois_tool();
    if (galois_tool == nullptr)
        throw std::invalid_argument("missing Galois tool for GPU nonlinear rotations");
    std::vector<std::uint32_t> elts;
    elts.reserve(steps.size());
    for (const int step : steps)
        elts.push_back(galois_tool->get_elt_from_step(step));
    std::sort(elts.begin(), elts.end());
    elts.erase(std::unique(elts.begin(), elts.end()), elts.end());
    return elts;
}

inline ckks_matrix::GpuRlweEvaluationKeys make_gpu_nonlinear_relin_keys(
    const seal::SEALContext& context,
    const seal::RelinKeys& relin_keys) {
    return ckks_matrix::make_gpu_rlwe_evaluation_keys(context, relin_keys);
}

inline ckks_matrix::GpuRlweEvaluationKeys make_gpu_nonlinear_rotation_keys(
    const seal::SEALContext& context,
    const seal::GaloisKeys& galois_keys,
    const std::vector<int>& steps) {
    return ckks_matrix::make_gpu_rlwe_evaluation_keys(
        context, nullptr, &galois_keys, gpu_galois_elts_for_steps(context, steps));
}

inline ckks_matrix::GpuRlweEvaluationKeys make_gpu_nonlinear_evaluation_keys(
    const seal::SEALContext& context,
    const seal::RelinKeys& relin_keys,
    const seal::GaloisKeys& galois_keys,
    const std::vector<int>& steps) {
    return ckks_matrix::make_gpu_rlwe_evaluation_keys(
        context, &relin_keys, &galois_keys,
        gpu_galois_elts_for_steps(context, steps));
}
#endif

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
inline bool try_gpu_square_rescale_many_inplace(
    const seal::SEALContext& context,
    std::vector<seal::Ciphertext>& ciphertexts,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    double target_scale,
    bool force_target_scale) {
    if (!gpu_nonlinear_eval_enabled() || ciphertexts.empty())
        return false;
    auto packed = ckks_matrix::upload_seal_ciphertexts_to_gpu_rlwe(
        context, ciphertexts);
    auto squared = ckks_matrix::multiply_and_relinearize_gpu_rlwe_ciphertexts_ntt(
        context, packed, packed, evaluation_keys);
    auto rescaled = ckks_matrix::rescale_gpu_rlwe_ciphertexts_to_next(
        context, squared);
    ciphertexts = ckks_matrix::materialize_gpu_rlwe_ciphertexts(
        context, rescaled);
    if (force_target_scale) {
        for (auto& ciphertext : ciphertexts)
            ciphertext.scale() = target_scale;
    }
    return true;
}

inline bool try_gpu_square_rescale_many_inplace(
    const seal::SEALContext& context,
    std::vector<seal::Ciphertext>& ciphertexts,
    const seal::RelinKeys& relin_keys,
    double target_scale,
    bool force_target_scale) {
    if (!gpu_nonlinear_eval_enabled())
        return false;
    return try_gpu_square_rescale_many_inplace(
        context, ciphertexts, make_gpu_nonlinear_relin_keys(context, relin_keys),
        target_scale, force_target_scale);
}

inline ckks_matrix::GpuPackedRlweCiphertexts gpu_square_rescale_packed(
    const seal::SEALContext& context,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    double target_scale,
    bool force_target_scale) {
    auto squared = ckks_matrix::multiply_and_relinearize_gpu_rlwe_ciphertexts_ntt(
        context, ciphertexts, ciphertexts, evaluation_keys);
    auto rescaled = ckks_matrix::rescale_gpu_rlwe_ciphertexts_to_next(
        context, squared);
    if (force_target_scale)
        ckks_matrix::set_gpu_rlwe_ciphertexts_scale(rescaled, target_scale);
    return rescaled;
}

inline ckks_matrix::GpuPackedRlweCiphertexts gpu_square_rescale_packed(
    const seal::SEALContext& context,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    const seal::RelinKeys& relin_keys,
    double target_scale,
    bool force_target_scale) {
    return gpu_square_rescale_packed(
        context, ciphertexts, make_gpu_nonlinear_relin_keys(context, relin_keys),
        target_scale, force_target_scale);
}

inline bool try_gpu_square_rescale_inplace(
    const seal::SEALContext& context,
    seal::Ciphertext& ciphertext,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    double target_scale,
    bool force_target_scale) {
    std::vector<seal::Ciphertext> batch;
    batch.push_back(ciphertext);
    if (!try_gpu_square_rescale_many_inplace(
            context, batch, evaluation_keys, target_scale, force_target_scale))
        return false;
    ciphertext = std::move(batch.front());
    return true;
}

inline bool try_gpu_square_rescale_inplace(
    const seal::SEALContext& context,
    seal::Ciphertext& ciphertext,
    const seal::RelinKeys& relin_keys,
    double target_scale,
    bool force_target_scale) {
    if (!gpu_nonlinear_eval_enabled())
        return false;
    return try_gpu_square_rescale_inplace(
        context, ciphertext, make_gpu_nonlinear_relin_keys(context, relin_keys),
        target_scale, force_target_scale);
}

inline bool try_gpu_multiply_rescale_inplace(
    const seal::SEALContext& context,
    seal::Evaluator& evaluator,
    seal::Ciphertext& lhs,
    seal::Ciphertext& rhs,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    double target_scale,
    bool force_target_scale) {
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
        context, lhs_gpu, rhs_gpu, evaluation_keys);
    auto rescaled = ckks_matrix::rescale_gpu_rlwe_ciphertexts_to_next(
        context, product);
    auto materialized = ckks_matrix::materialize_gpu_rlwe_ciphertexts(
        context, rescaled);
    lhs = std::move(materialized.front());
    if (force_target_scale)
        lhs.scale() = target_scale;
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
    if (!gpu_nonlinear_eval_enabled())
        return false;
    return try_gpu_multiply_rescale_inplace(
        context, evaluator, lhs, rhs,
        make_gpu_nonlinear_relin_keys(context, relin_keys), target_scale,
        force_target_scale);
}

inline ckks_matrix::GpuPackedRlweCiphertexts gpu_multiply_rescale_packed(
    const seal::SEALContext& context,
    const ckks_matrix::GpuPackedRlweCiphertexts& lhs,
    const ckks_matrix::GpuPackedRlweCiphertexts& rhs,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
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
        context, lhs_switched, rhs_input, evaluation_keys);
    auto rescaled = ckks_matrix::rescale_gpu_rlwe_ciphertexts_to_next(
        context, product);
    if (force_target_scale)
        ckks_matrix::set_gpu_rlwe_ciphertexts_scale(rescaled, target_scale);
    return rescaled;
}

inline ckks_matrix::GpuPackedRlweCiphertexts gpu_multiply_rescale_packed(
    const seal::SEALContext& context,
    const ckks_matrix::GpuPackedRlweCiphertexts& lhs,
    const ckks_matrix::GpuPackedRlweCiphertexts& rhs,
    const seal::RelinKeys& relin_keys,
    double target_scale,
    bool force_target_scale) {
    return gpu_multiply_rescale_packed(
        context, lhs, rhs, make_gpu_nonlinear_relin_keys(context, relin_keys),
        target_scale, force_target_scale);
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

inline bool try_gpu_rotate_add_sums_inplace(
    const seal::SEALContext& context,
    std::vector<seal::Ciphertext>& sums,
    const std::vector<int>& steps,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys) {
    if (!gpu_nonlinear_eval_enabled() || sums.empty() || steps.empty())
        return false;
    auto packed = ckks_matrix::upload_seal_ciphertexts_to_gpu_rlwe(
        context, sums);
    for (int step : steps) {
        auto rotated = ckks_matrix::rotate_gpu_rlwe_ciphertexts(
            context, packed, step, evaluation_keys);
        packed = ckks_matrix::add_gpu_rlwe_ciphertexts(
            context, packed, rotated);
    }
    sums = ckks_matrix::materialize_gpu_rlwe_ciphertexts(context, packed);
    return true;
}

inline bool try_gpu_rotate_add_sums_inplace(
    const seal::SEALContext& context,
    std::vector<seal::Ciphertext>& sums,
    const std::vector<int>& steps,
    const seal::GaloisKeys& galois_keys) {
    if (!gpu_nonlinear_eval_enabled())
        return false;
    return try_gpu_rotate_add_sums_inplace(
        context, sums, steps,
        make_gpu_nonlinear_rotation_keys(context, galois_keys, steps));
}

inline ckks_matrix::GpuPackedRlweCiphertexts gpu_rotate_add_sums_packed(
    const seal::SEALContext& context,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    const std::vector<int>& steps,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys) {
    auto sums = ckks_matrix::clone_gpu_rlwe_ciphertexts(ciphertexts);
    for (int step : steps) {
        auto rotated = ckks_matrix::rotate_gpu_rlwe_ciphertexts(
            context, sums, step, evaluation_keys);
        sums = ckks_matrix::add_gpu_rlwe_ciphertexts(context, sums, rotated);
    }
    return sums;
}

inline ckks_matrix::GpuPackedRlweCiphertexts gpu_rotate_add_sums_packed(
    const seal::SEALContext& context,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    const std::vector<int>& steps,
    const seal::GaloisKeys& galois_keys) {
    return gpu_rotate_add_sums_packed(
        context, ciphertexts, steps,
        make_gpu_nonlinear_rotation_keys(context, galois_keys, steps));
}
#else
inline bool try_gpu_square_rescale_many_inplace(
    const seal::SEALContext& context,
    std::vector<seal::Ciphertext>& ciphertexts,
    const seal::RelinKeys& relin_keys,
    double target_scale,
    bool force_target_scale) {
    (void)context;
    (void)ciphertexts;
    (void)relin_keys;
    (void)target_scale;
    (void)force_target_scale;
    return false;
}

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
    (void)context;
    (void)evaluator;
    (void)lhs;
    (void)rhs;
    (void)relin_keys;
    (void)target_scale;
    (void)force_target_scale;
    return false;
}

inline bool try_gpu_rotate_add_sums_inplace(
    const seal::SEALContext& context,
    std::vector<seal::Ciphertext>& sums,
    const std::vector<int>& steps,
    const seal::GaloisKeys& galois_keys) {
    (void)context;
    (void)sums;
    (void)steps;
    (void)galois_keys;
    return false;
}
#endif

}  // namespace transformer_ckks::nolinear
