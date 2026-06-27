#include "nolinear/gelu_moai.hpp"

#include "matrix.hpp"
#include "nolinear/no_seal_gpu_evaluator.hpp"
#include "runtime/gpu_coefficient_bridge.hpp"
#include "runtime/gpu_slot_bridge.hpp"
#include "runtime/two_party_runtime.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace transformer_ckks::nolinear {
namespace {

using Clock = std::chrono::steady_clock;
using HostMatrix = linear::HostMatrix;
namespace two_party = transformer_ckks::runtime;

double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(
               Clock::now() - start)
        .count();
}

bool debug_no_seal_gelu_enabled() {
    const char* value = std::getenv("HIPPO_DEBUG_GELU_NO_SEAL");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

void debug_print_gpu_slots(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const char* label,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts) {
    if (!debug_no_seal_gelu_enabled() || ciphertexts.ciphertexts.empty() ||
        !ciphertexts.ciphertexts.front()) {
        return;
    }
    const auto components =
        ckks_matrix::gpu::gpu_download_rlwe_ciphertext(
            *ciphertexts.ciphertexts.front());
    const std::vector<std::uint64_t> plain_ntt =
        runtime_context.decrypt_rlwe_to_ntt_poly(
            ciphertexts.parms_id, components, ciphertexts.scale);
    const std::vector<std::complex<double>> decoded =
        runtime_context.decode_slots_from_ntt_poly(
            ciphertexts.parms_id, plain_ntt, ciphertexts.scale);
    double max_abs = 0.0;
    double first = 0.0;
    if (!decoded.empty()) {
        first = decoded.front().real();
    }
    for (const auto& slot : decoded) {
        max_abs = std::max(max_abs, std::abs(slot.real()));
    }
    const ckks_matrix::GpuCkksLevelInfo level =
        runtime_context.level_info(ciphertexts.parms_id);
    std::cerr << "[gelu no-seal debug] " << label
              << " cts=" << ciphertexts.ciphertexts.size()
              << " towers=" << level.coeff_moduli.size()
              << " scale=" << ciphertexts.scale
              << " first=" << first
              << " max_abs=" << max_abs << '\n';
}

double ckks_scale(const MoaiGeluConfig& config) {
    return std::ldexp(1.0, config.scale_bits);
}

std::size_t groups_per_ciphertext(const MoaiGeluConfig& config) {
    return (config.poly_modulus_degree / 2) / config.intermediate_size;
}

std::size_t slot_ciphertext_count(const MoaiGeluConfig& config) {
    const std::size_t slots = config.poly_modulus_degree / 2;
    const std::size_t values =
        config.intermediate_size * config.sequence_length;
    return (values + slots - 1) / slots;
}

void validate_moai_gelu_config(const MoaiGeluConfig& config) {
    if (config.sequence_length != 64 &&
        config.sequence_length != 128 &&
        config.sequence_length != 256) {
        throw std::invalid_argument(
            "MOAI GELU currently supports sequence length 64, 128, or 256");
    }
    if (config.intermediate_size != 3072 &&
        config.intermediate_size != 4096) {
        throw std::invalid_argument(
            "MOAI GELU currently targets intermediate_size=3072 or 4096");
    }
    if (config.poly_modulus_degree != 32768) {
        throw std::invalid_argument("MOAI GELU requires CKKS N=32768");
    }
    if (groups_per_ciphertext(config) == 0 ||
        config.intermediate_size > config.poly_modulus_degree / 2) {
        throw std::invalid_argument(
            "GELU intermediate dimension must fit in a ciphertext");
    }
    if (config.he_threads <= 0 || config.mpc_threads <= 0) {
        throw std::invalid_argument("GELU thread counts must be positive");
    }
    if (config.input_scale_factor <= 0.0) {
        throw std::invalid_argument("input_scale_factor must be positive");
    }
}

void validate_matrix_shape(const HostMatrix& matrix,
                           std::size_t rows,
                           std::size_t cols,
                           const char* label) {
    if (ckks_matrix::row_count(matrix) != rows ||
        ckks_matrix::col_count(matrix) != cols) {
        throw std::invalid_argument(std::string(label) + " shape mismatch");
    }
}

void validate_mpc_shares(const linear::MpcMatrixShares& shares,
                         const MoaiGeluConfig& config) {
    validate_matrix_shape(shares.p0, config.intermediate_size,
                          config.sequence_length, "GELU p0");
    validate_matrix_shape(shares.p1, config.intermediate_size,
                          config.sequence_length, "GELU p1");
}

const std::array<double, 25>& moai_gelu_coeff_high_to_low() {
    static const std::array<double, 25> coeffs = {
        3.18006986e-24, 5.70792114e-22, 3.97205561e-20,
        1.31854608e-18, 1.64153184e-17, -2.33052347e-16,
        -9.78309547e-15, -6.72238500e-14, 1.43093357e-12,
        2.41129634e-11, -4.00991558e-11, -3.06661368e-09,
        -1.00479838e-08, 2.05368974e-07, 1.25666834e-06,
        -7.76703686e-06, -6.75419265e-05, 1.62401656e-04,
        1.97100905e-03, -1.70511673e-03, -3.22621248e-02,
        7.22135066e-03, 3.39374355e-01, 4.92938360e-01,
        1.21149468e-02};
    return coeffs;
}

double eval_moai_poly_scalar(double x) {
    const auto& coeffs = moai_gelu_coeff_high_to_low();
    double y = 0.0;
    for (double coeff : coeffs) {
        y = y * x + coeff;
    }
    return y;
}

std::array<double, 25> scaled_moai_coefficients(double input_scale_factor) {
    std::array<double, 25> coeffs = moai_gelu_coeff_high_to_low();
    const double inv_s0 = 1.0 / input_scale_factor;
    double factor = inv_s0;
    for (int i = 23; i >= 0; --i) {
        coeffs[static_cast<std::size_t>(i)] *= factor;
        factor *= inv_s0;
    }
    return coeffs;
}

double exact_gelu_scalar(double x) {
    return 0.5 * x * (1.0 + std::tanh(
        std::sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x)));
}

void validate_runtime_context_matches_config(
    const MoaiGeluConfig& config,
    const ckks_matrix::GpuCkksBackend& runtime_context) {
    const ckks_matrix::GpuBackendParmsId parms_id =
        runtime_context.first_parms_id();
    const ckks_matrix::GpuCkksLevelInfo level =
        runtime_context.level_info(parms_id);
    if (level.poly_modulus_degree != config.poly_modulus_degree) {
        throw std::invalid_argument(
            "MOAI GELU GPU runtime poly_modulus_degree mismatch");
    }
    if (level.coeff_moduli.size() != config.coeff_modulus_bits.size()) {
        throw std::invalid_argument(
            "MOAI GELU GPU runtime modulus count mismatch");
    }
    for (std::size_t i = 0; i < level.coeff_moduli.size(); ++i) {
        if (two_party::modulus_bit_length(level.coeff_moduli[i]) !=
            config.coeff_modulus_bits[i]) {
            throw std::invalid_argument(
                "MOAI GELU GPU runtime coeff_modulus_bits mismatch");
        }
    }
    if (!runtime_context.has_secret_key()) {
        throw std::invalid_argument(
            "MOAI GELU no-SEAL runtime needs a Hippo-owned secret key");
    }
}

std::vector<std::vector<double>> pack_gelu_slots(
    const HostMatrix& matrix,
    const MoaiGeluConfig& config) {
    validate_matrix_shape(matrix, config.intermediate_size,
                          config.sequence_length, "GELU packed matrix");
    const std::size_t slots = config.poly_modulus_degree / 2;
    const std::size_t cts = slot_ciphertext_count(config);
    std::vector<std::vector<double>> packed(
        cts, std::vector<double>(slots, 0.0));

    for (std::size_t token = 0; token < config.sequence_length; ++token) {
        for (std::size_t feature = 0;
             feature < config.intermediate_size; ++feature) {
            const std::size_t linear_index =
                token * config.intermediate_size + feature;
            const std::size_t ct_index = linear_index / slots;
            const std::size_t slot = linear_index % slots;
            packed[ct_index][slot] = matrix[feature][token];
        }
    }
    return packed;
}

HostMatrix unpack_gelu_slots(
    const std::vector<std::vector<double>>& decoded,
    const MoaiGeluConfig& config) {
    if (decoded.size() != slot_ciphertext_count(config)) {
        throw std::invalid_argument("GELU decoded slot batch mismatch");
    }
    const std::size_t slots = config.poly_modulus_degree / 2;
    for (const auto& ct_slots : decoded) {
        if (ct_slots.size() != slots) {
            throw std::invalid_argument("GELU decoded slot vector mismatch");
        }
    }

    HostMatrix out(config.intermediate_size,
                   std::vector<double>(config.sequence_length, 0.0));
    for (std::size_t token = 0; token < config.sequence_length; ++token) {
        for (std::size_t feature = 0;
             feature < config.intermediate_size; ++feature) {
            const std::size_t linear_index =
                token * config.intermediate_size + feature;
            const std::size_t ct_index = linear_index / slots;
            const std::size_t slot = linear_index % slots;
            out[feature][token] = decoded[ct_index][slot];
        }
    }
    return out;
}

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double sample_mask(std::uint64_t& state) {
    const std::uint64_t bits = splitmix64(state);
    const int centered = static_cast<int>(bits % 2000001ULL) - 1000000;
    return static_cast<double>(centered) / 1000000.0;
}

ckks_matrix::GpuPackedRlweCiphertexts encrypt_slot_vectors_from_shares_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const std::vector<std::vector<double>>& p0_slots,
    const std::vector<std::vector<double>>& p1_slots,
    double scale,
    MoaiGeluStage& stage) {
    const two_party::GpuSlotRlweBridgeResult bridged =
        two_party::gpu_slot_rlwe_encrypt_shares(
            runtime_context, p0_slots, p1_slots, scale);
    stage.online_comm_bytes += bridged.profile.online_comm_bytes;
    stage.online_ms += bridged.profile.online_ms;
    return bridged.ciphertexts;
}

linear::MpcMatrixShares slot_rlwe_to_mpc_shares_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const MoaiGeluConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    MoaiGeluStage& stage) {
    const two_party::GpuSlotMpcShares slot_shares =
        two_party::gpu_slot_rlwe_to_mpc_slots(
            runtime_context, ciphertexts, slot_ciphertext_count(config),
            config.mask_seed);
    linear::MpcMatrixShares shares;
    shares.p0 = unpack_gelu_slots(slot_shares.p0_slots, config);
    shares.p1 = unpack_gelu_slots(slot_shares.p1_slots, config);
    stage.online_comm_bytes += slot_shares.profile.online_comm_bytes;
    stage.online_ms += slot_shares.profile.online_ms;
    return shares;
}

void populate_gelu_result_shape(const MoaiGeluConfig& config,
                                MoaiGeluResult& result) {
    result.groups_per_ciphertext = groups_per_ciphertext(config);
    result.slot_ciphertexts = slot_ciphertext_count(config);
    result.slot_transfer_ciphertexts = (result.slot_ciphertexts + 1) / 2;
}

ckks_matrix::GpuPackedRlweCiphertexts eval_moai_gelu_polynomial_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const MoaiGeluConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& input,
    MoaiGeluStage& stage) {
    const auto start = Clock::now();
    const double target_scale = ckks_scale(config);
    const std::array<double, 25> coeffs =
        scaled_moai_coefficients(config.input_scale_factor);
    const ckks_matrix::GpuCkksLevelInfo input_level =
        runtime_context.level_info(input.parms_id);
    const double first_plain_scale =
        target_scale *
        static_cast<double>(input_level.coeff_moduli.back()) / input.scale;

    std::vector<ckks_matrix::GpuPackedRlweCiphertexts> x_n(25);
    debug_print_gpu_slots(runtime_context, "input", input);
    x_n[1] = no_seal_eval::multiply_const_rescale(
        runtime_context, input, config.input_scale_factor, first_plain_scale,
        target_scale, true);
    debug_print_gpu_slots(runtime_context, "x1", x_n[1]);

    x_n[2] = no_seal_eval::square_rescale(
        runtime_context, x_n[1], evaluation_keys, target_scale, true);
    debug_print_gpu_slots(runtime_context, "x2", x_n[2]);
    x_n[4] = no_seal_eval::square_rescale(
        runtime_context, x_n[2], evaluation_keys, target_scale, true);
    debug_print_gpu_slots(runtime_context, "x4", x_n[4]);
    x_n[8] = no_seal_eval::square_rescale(
        runtime_context, x_n[4], evaluation_keys, target_scale, true);
    debug_print_gpu_slots(runtime_context, "x8", x_n[8]);
    x_n[16] = no_seal_eval::square_rescale(
        runtime_context, x_n[8], evaluation_keys, target_scale, true);
    debug_print_gpu_slots(runtime_context, "x16", x_n[16]);

    for (int i = 2; i < 17; i *= 2) {
        x_n[static_cast<std::size_t>(i + 1)] =
            no_seal_eval::multiply_rescale(
                runtime_context, x_n[1], x_n[static_cast<std::size_t>(i)],
                evaluation_keys, target_scale, true);
    }

    for (int i = 4; i < 17; i *= 2) {
        x_n[static_cast<std::size_t>(i + 2)] =
            no_seal_eval::multiply_rescale(
                runtime_context, x_n[2], x_n[static_cast<std::size_t>(i)],
                evaluation_keys, target_scale, true);
    }

    for (int i = 4; i < 17; i *= 2) {
        x_n[static_cast<std::size_t>(i + 3)] =
            no_seal_eval::multiply_rescale(
                runtime_context, x_n[3], x_n[static_cast<std::size_t>(i)],
                evaluation_keys, target_scale, true);
    }

    for (int i = 8; i < 17; i *= 2) {
        x_n[static_cast<std::size_t>(i + 4)] =
            no_seal_eval::multiply_rescale(
                runtime_context, x_n[4], x_n[static_cast<std::size_t>(i)],
                evaluation_keys, target_scale, true);
    }

    for (int i = 8; i < 17; i *= 2) {
        x_n[static_cast<std::size_t>(i + 5)] =
            no_seal_eval::multiply_rescale(
                runtime_context, x_n[5], x_n[static_cast<std::size_t>(i)],
                evaluation_keys, target_scale, true);
    }

    for (int i = 8; i < 17; i *= 2) {
        x_n[static_cast<std::size_t>(i + 6)] =
            no_seal_eval::multiply_rescale(
                runtime_context, x_n[6], x_n[static_cast<std::size_t>(i)],
                evaluation_keys, target_scale, true);
    }

    for (int i = 8; i < 17; i *= 2) {
        x_n[static_cast<std::size_t>(i + 7)] =
            no_seal_eval::multiply_rescale(
                runtime_context, x_n[7], x_n[static_cast<std::size_t>(i)],
                evaluation_keys, target_scale, true);
    }

    x_n[24] = no_seal_eval::multiply_rescale(
        runtime_context, x_n[8], x_n[16], evaluation_keys, target_scale,
        true);
    debug_print_gpu_slots(runtime_context, "x24", x_n[24]);

    ckks_matrix::GpuPackedRlweCiphertexts result;
    for (int i = 1; i < 25; ++i) {
        auto power = no_seal_eval::mod_switch_to(
            runtime_context, x_n[static_cast<std::size_t>(i)],
            x_n[24].parms_id);
        auto term = no_seal_eval::multiply_const_rescale(
            runtime_context, power,
            coeffs[static_cast<std::size_t>(24 - i)], power.scale,
            target_scale, true);
        if (i == 1) {
            result = std::move(term);
        } else {
            result = no_seal_eval::add(runtime_context, result, term);
        }
    }

    no_seal_eval::add_const_inplace(
        runtime_context, result, coeffs[24], result.scale);
    no_seal_eval::set_scale(result, target_scale);
    debug_print_gpu_slots(runtime_context, "result", result);
    stage.online_ms = elapsed_ms(start);
    return result;
}

}  // namespace

MoaiGeluConfig bert_large_128_moai_gelu_config() {
    MoaiGeluConfig config;
    config.sequence_length = 128;
    return config;
}

MoaiGeluConfig bert_large_256_moai_gelu_config() {
    MoaiGeluConfig config;
    config.sequence_length = 256;
    return config;
}

MoaiGeluConfig bert_base_64_moai_gelu_config() {
    MoaiGeluConfig config;
    config.sequence_length = 64;
    config.intermediate_size = 3072;
    return config;
}

MoaiGeluConfig bert_base_128_moai_gelu_config() {
    MoaiGeluConfig config;
    config.sequence_length = 128;
    config.intermediate_size = 3072;
    return config;
}

MoaiGeluResult run_moai_gelu(
    const MoaiGeluConfig& config,
    const MoaiGeluRuntimeContext& runtime_context,
    const MoaiGeluKeyBundle& key_bundle,
    const linear::MpcMatrixShares& input_transposed_shares) {
    validate_moai_gelu_config(config);
    validate_mpc_shares(input_transposed_shares, config);
    validate_runtime_context_matches_config(config, runtime_context);

    const auto total_start = Clock::now();
    MoaiGeluResult result;
    populate_gelu_result_shape(config, result);

    const std::vector<std::vector<double>> p0_slots =
        pack_gelu_slots(input_transposed_shares.p0, config);
    const std::vector<std::vector<double>> p1_slots =
        pack_gelu_slots(input_transposed_shares.p1, config);
    const ckks_matrix::GpuPackedRlweCiphertexts input_ciphertexts =
        encrypt_slot_vectors_from_shares_gpu(
            runtime_context, p0_slots, p1_slots, ckks_scale(config),
            result.mpc_to_slot_rlwe);
    const bool active_alice =
        two_party::active_runtime() &&
        two_party::active_runtime()->is_alice();
    if (!active_alice &&
        input_ciphertexts.ciphertexts.size() != result.slot_ciphertexts) {
        throw std::runtime_error(
            "GELU no-SEAL MPC-to-slot-RLWE produced the wrong count");
    }
    if (active_alice) {
        ckks_matrix::GpuPackedRlweCiphertexts empty_ciphertexts;
        result.gelu_mpc = slot_rlwe_to_mpc_shares_gpu(
            runtime_context, config, empty_ciphertexts,
            result.slot_rlwe_to_mpc);
        result.gelu = open_moai_gelu_shares(result.gelu_mpc);
        result.total_ms = elapsed_ms(total_start);
        return result;
    }

    const ckks_matrix::GpuPackedRlweCiphertexts gelu_ciphertexts =
        eval_moai_gelu_polynomial_gpu(
            runtime_context, key_bundle.evaluation_keys, config,
            input_ciphertexts, result.he_polynomial);

    result.gelu_mpc = slot_rlwe_to_mpc_shares_gpu(
        runtime_context, config, gelu_ciphertexts, result.slot_rlwe_to_mpc);
    result.gelu = open_moai_gelu_shares(result.gelu_mpc);
    result.total_ms = elapsed_ms(total_start);
    return result;
}

linear::HostMatrix open_moai_gelu_shares(
    const linear::MpcMatrixShares& shares) {
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    validate_matrix_shape(shares.p1, rows, cols, "GELU p1");
    HostMatrix opened = shares.p0;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            opened[row][col] += shares.p1[row][col];
        }
    }
    return opened;
}

linear::HostMatrix reference_moai_gelu_polynomial(
    const linear::HostMatrix& input_transposed,
    const MoaiGeluConfig& config) {
    validate_moai_gelu_config(config);
    validate_matrix_shape(input_transposed, config.intermediate_size,
                          config.sequence_length, "GELU reference input");
    HostMatrix output(config.intermediate_size,
                      std::vector<double>(config.sequence_length, 0.0));
    for (std::size_t row = 0; row < config.intermediate_size; ++row) {
        for (std::size_t col = 0; col < config.sequence_length; ++col) {
            output[row][col] = eval_moai_poly_scalar(input_transposed[row][col]);
        }
    }
    return output;
}

linear::HostMatrix reference_exact_gelu(
    const linear::HostMatrix& input_transposed,
    const MoaiGeluConfig& config) {
    validate_moai_gelu_config(config);
    validate_matrix_shape(input_transposed, config.intermediate_size,
                          config.sequence_length, "GELU exact reference input");
    HostMatrix output(config.intermediate_size,
                      std::vector<double>(config.sequence_length, 0.0));
    for (std::size_t row = 0; row < config.intermediate_size; ++row) {
        for (std::size_t col = 0; col < config.sequence_length; ++col) {
            output[row][col] = exact_gelu_scalar(input_transposed[row][col]);
        }
    }
    return output;
}

}  // namespace transformer_ckks::nolinear
