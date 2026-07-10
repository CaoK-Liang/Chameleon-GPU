#pragma once

#include "gpu_mlwe_pipeline.hpp"
#include "linear/conversion_profile.hpp"
#include "linear/mpc_types.hpp"
#include "runtime/gpu_coefficient_bridge.hpp"
#include "runtime/nvtx_range.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace transformer_ckks::linear {

struct GpuLinearInputState {
    ckks_matrix::GpuPackedRlweCiphertexts input_rlwe;
    ckks_matrix::GpuMlweMatrixCiphertext input_mlwe;
    ConversionProfile input_mpc_to_coeff_rlwe;
    ckks_matrix::PtCtTimingStats decomp;
};

struct GpuLinearProjectionResult {
    MpcMatrixShares output_shares;
    ckks_matrix::GpuPackedRlweCiphertexts output_gpu_coeff_rlwe;
    ckks_matrix::PtCtTimingStats ptct;
    ConversionProfile output_rlwe_to_mpc;
    double total_ms = 0.0;
};

inline double gpu_linear_elapsed_ms(
    const std::chrono::steady_clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - start)
        .count();
}

inline void finish_conversion_profile(ConversionProfile& profile) {
    profile.total_comm_bytes =
        profile.offline_comm_bytes + profile.online_comm_bytes;
    profile.total_ms = profile.offline_ms + profile.online_ms;
}

inline GpuLinearInputState prepare_gpu_linear_input(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const MpcMatrixShares& input_shares,
    const ckks_matrix::MatmulShape& decomp_shape,
    std::size_t rows_per_ciphertext,
    long double scale) {
    transformer_ckks::runtime::ScopedNvtxRange total_range(
        "gpu_linear.prepare_input");
    GpuLinearInputState state;
    auto bridged = [&] {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "gpu_linear.MPC-to-coeff-RLWE");
        return transformer_ckks::runtime::gpu_mpc_to_coeff_rlwe_bridge(
            runtime_context, input_shares, rows_per_ciphertext, scale);
    }();
    state.input_mpc_to_coeff_rlwe = bridged.profile;
    state.input_rlwe = std::move(bridged.ciphertexts);
    if (auto* runtime = transformer_ckks::runtime::active_runtime();
        runtime && runtime->is_alice()) {
        return state;
    }
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "Chameleon GPU MLWE.RLWE-to-MLWE");
        state.input_mlwe = ckks_matrix::decompose_gpu_rlwe_to_mlwe_timed(
            runtime_context, state.input_rlwe, decomp_shape,
            rows_per_ciphertext, &state.decomp);
    }
    return state;
}

inline bool gpu_linear_current_party_is_alice() {
    auto* runtime = transformer_ckks::runtime::active_runtime();
    return runtime && runtime->is_alice();
}

inline GpuLinearProjectionResult run_gpu_linear_projection_from_mlwe(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuMlweMatrixCiphertext& input_mlwe,
    const HostMatrix& weight_transposed,
    const ckks_matrix::MatmulShape& shape,
    std::size_t rows_per_ciphertext,
    const std::vector<ckks_matrix::ChameleonGpuModPackSwitchingKey>&
        modpack_switching_keys,
    bool branch_openmp,
    std::uint64_t mask_seed,
    const ckks_matrix::PtCtTimingStats& input_decomp,
    ckks_matrix::GpuPlainMatrixEncodingCache* plain_cache) {
    transformer_ckks::runtime::ScopedNvtxRange total_range(
        "gpu_linear.projection");
    const auto total_start = std::chrono::steady_clock::now();
    GpuLinearProjectionResult result;
    result.ptct.rlwe_to_mlwe_micros = input_decomp.rlwe_to_mlwe_micros;

    ckks_matrix::GpuMlweMatrixCiphertext product_mlwe;
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "Chameleon GPU MLWE.PT-CT/UA");
        product_mlwe = ckks_matrix::multiply_plain_mlwe_matrix_timed(
            runtime_context, input_mlwe, weight_transposed, shape,
            rows_per_ciphertext, branch_openmp, plain_cache, &result.ptct);
    }
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "Chameleon GPU MLWE.ModPack");
        result.output_gpu_coeff_rlwe = ckks_matrix::pack_mlwe_to_gpu_rlwe_timed(
            runtime_context, product_mlwe, modpack_switching_keys,
            rows_per_ciphertext, branch_openmp, &result.ptct);
    }
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "gpu_linear.coeff-RLWE-to-MPC");
        result.output_shares =
            transformer_ckks::runtime::gpu_coeff_rlwe_to_mpc_gpu_local(
                runtime_context, result.output_gpu_coeff_rlwe,
                shape.plaintext_rows, shape.ciphertext_cols,
                rows_per_ciphertext, mask_seed, result.output_rlwe_to_mpc);
    }
    result.total_ms = gpu_linear_elapsed_ms(total_start);
    return result;
}

inline GpuLinearProjectionResult receive_gpu_linear_projection_two_party(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::MatmulShape& shape,
    std::size_t rows_per_ciphertext,
    std::uint64_t mask_seed) {
    transformer_ckks::runtime::ScopedNvtxRange total_range(
        "gpu_linear.receive_projection");
    const auto total_start = std::chrono::steady_clock::now();
    GpuLinearProjectionResult result;
    ckks_matrix::GpuPackedRlweCiphertexts empty_ciphertexts;
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "gpu_linear.coeff-RLWE-to-MPC");
        result.output_shares =
            transformer_ckks::runtime::gpu_coeff_rlwe_to_mpc_gpu_local(
                runtime_context, empty_ciphertexts,
                shape.plaintext_rows, shape.ciphertext_cols,
                rows_per_ciphertext, mask_seed, result.output_rlwe_to_mpc);
    }
    result.total_ms = gpu_linear_elapsed_ms(total_start);
    return result;
}

inline ckks_matrix::GpuPackedRlweCiphertexts move_gpu_ciphertext_range_no_seal(
    ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t start,
    std::size_t count) {
    if (start + count > ciphertexts.ciphertexts.size()) {
        throw std::out_of_range("GPU ciphertext range exceeds vector size");
    }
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

}  // namespace transformer_ckks::linear
