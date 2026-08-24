#include "nolinear/gelu_moai.hpp"

#include "matrix.hpp"
#include "nolinear/no_seal_gpu_evaluator.hpp"
#include "runtime/gpu_coefficient_bridge.hpp"
#include "runtime/gpu_slot_bridge.hpp"
#include "runtime/nvtx_range.hpp"
#include "runtime/two_party_runtime.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <iterator>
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
    const char* value = std::getenv("CHAMELEON_DEBUG_GELU_NO_SEAL");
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
    if (config.poly_modulus_degree != 16384 &&
        config.poly_modulus_degree != 32768) {
        throw std::invalid_argument(
            "MOAI GELU requires CKKS N=16384 or N=32768");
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
    double y = 0.0;
    for (double coeff : moai_gelu_coeff_high_to_low()) {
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
    if (config.coeff_modulus_bits.size() < 2 ||
        level.coeff_moduli.size() + 1 != config.coeff_modulus_bits.size()) {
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
            "MOAI GELU no-SEAL runtime needs a Chameleon-owned secret key");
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

using PackedRlwe = ckks_matrix::GpuPackedRlweCiphertexts;

std::vector<PackedRlwe> multiply_rescale_same_level_batch_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const std::vector<std::pair<const PackedRlwe*, const PackedRlwe*>>& pairs,
    double target_scale,
    bool force_target_scale) {
    if (pairs.empty()) {
        return {};
    }
    const PackedRlwe& first_lhs = *pairs.front().first;
    const PackedRlwe& first_rhs = *pairs.front().second;
    PackedRlwe lhs_batch;
    PackedRlwe rhs_batch;
    lhs_batch.parms_id = first_lhs.parms_id;
    lhs_batch.scale = first_lhs.scale;
    rhs_batch.parms_id = first_rhs.parms_id;
    rhs_batch.scale = first_rhs.scale;
    std::vector<std::size_t> split_sizes;
    split_sizes.reserve(pairs.size());
    for (const auto& pair : pairs) {
        if (pair.first == nullptr || pair.second == nullptr) {
            throw std::invalid_argument("GELU batched multiply saw a null pack");
        }
        const PackedRlwe& lhs = *pair.first;
        const PackedRlwe& rhs = *pair.second;
        if (lhs.parms_id != lhs_batch.parms_id ||
            rhs.parms_id != rhs_batch.parms_id ||
            lhs.scale != lhs_batch.scale ||
            rhs.scale != rhs_batch.scale ||
            lhs.ciphertexts.size() != rhs.ciphertexts.size()) {
            throw std::invalid_argument(
                "GELU batched multiply requires same-level/same-scale pairs");
        }
        split_sizes.push_back(lhs.ciphertexts.size());
        lhs_batch.ciphertexts.insert(
            lhs_batch.ciphertexts.end(), lhs.ciphertexts.begin(),
            lhs.ciphertexts.end());
        rhs_batch.ciphertexts.insert(
            rhs_batch.ciphertexts.end(), rhs.ciphertexts.begin(),
            rhs.ciphertexts.end());
    }

    PackedRlwe batched = no_seal_eval::multiply_rescale(
        runtime_context, lhs_batch, rhs_batch, evaluation_keys, target_scale,
        force_target_scale);

    std::vector<PackedRlwe> outputs;
    outputs.reserve(split_sizes.size());
    std::size_t offset = 0;
    for (const std::size_t split_size : split_sizes) {
        PackedRlwe output;
        output.parms_id = batched.parms_id;
        output.scale = batched.scale;
        output.ciphertexts.reserve(split_size);
        for (std::size_t i = 0; i < split_size; ++i) {
            if (offset >= batched.ciphertexts.size()) {
                throw std::runtime_error("GELU batched multiply split underflow");
            }
            output.ciphertexts.push_back(
                std::move(batched.ciphertexts[offset++]));
        }
        outputs.push_back(std::move(output));
    }
    if (offset != batched.ciphertexts.size()) {
        throw std::runtime_error("GELU batched multiply split overflow");
    }
    return outputs;
}

std::vector<PackedRlwe> multiply_const_terms_rescale_batch_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const std::array<double, 25>& coeffs,
    const std::vector<PackedRlwe>& powers,
    ckks_matrix::GpuBackendParmsId target_parms_id,
    double target_scale,
    MoaiGeluStage& stage) {
    if (powers.size() < 25) {
        throw std::invalid_argument("GELU polynomial powers are incomplete");
    }

    PackedRlwe batched_products;
    bool initialized = false;
    std::vector<std::size_t> split_sizes;
    split_sizes.reserve(24);
    const auto plainmul_start = Clock::now();
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "GELU.HE term modswitch/plainmul");
        for (int i = 1; i < 25; ++i) {
            PackedRlwe power = no_seal_eval::mod_switch_to(
                runtime_context, powers[static_cast<std::size_t>(i)],
                target_parms_id);
            PackedRlwe product;
            if (no_seal_eval::scalar_const_fast_path_enabled()) {
                product = no_seal_eval::multiply_const_ntt(
                    runtime_context, power,
                    coeffs[static_cast<std::size_t>(24 - i)], power.scale);
            } else {
                const ckks_matrix::GpuCkksPlaintext plain =
                    no_seal_eval::encode_constant_slots(
                        runtime_context, power.parms_id,
                        coeffs[static_cast<std::size_t>(24 - i)],
                        power.scale);
                product = no_seal_eval::multiply_plain_ntt(
                    runtime_context, power, plain);
            }
            if (!initialized) {
                batched_products.parms_id = product.parms_id;
                batched_products.scale = product.scale;
                initialized = true;
            } else if (product.parms_id != batched_products.parms_id ||
                       product.scale != batched_products.scale) {
                throw std::invalid_argument(
                    "GELU polynomial terms must share parms_id and scale");
            }
            split_sizes.push_back(product.ciphertexts.size());
            batched_products.ciphertexts.insert(
                batched_products.ciphertexts.end(),
                std::make_move_iterator(product.ciphertexts.begin()),
                std::make_move_iterator(product.ciphertexts.end()));
        }
    }
    if (!initialized) {
        return {};
    }
    stage.term_plainmul_ms = elapsed_ms(plainmul_start);

    PackedRlwe rescaled;
    const auto rescale_start = Clock::now();
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "GELU.HE term batched rescale");
        rescaled =
            no_seal_eval::rescale_to_next(runtime_context, batched_products);
        no_seal_eval::set_scale(rescaled, target_scale);
    }
    stage.term_rescale_ms = elapsed_ms(rescale_start);

    std::vector<PackedRlwe> terms;
    terms.reserve(split_sizes.size());
    std::size_t offset = 0;
    for (const std::size_t split_size : split_sizes) {
        PackedRlwe term;
        term.parms_id = rescaled.parms_id;
        term.scale = rescaled.scale;
        term.ciphertexts.reserve(split_size);
        for (std::size_t i = 0; i < split_size; ++i) {
            if (offset >= rescaled.ciphertexts.size()) {
                throw std::runtime_error("GELU term batch split underflow");
            }
            term.ciphertexts.push_back(
                std::move(rescaled.ciphertexts[offset++]));
        }
        terms.push_back(std::move(term));
    }
    if (offset != rescaled.ciphertexts.size()) {
        throw std::runtime_error("GELU term batch split overflow");
    }
    return terms;
}

ckks_matrix::GpuPackedRlweCiphertexts eval_moai_gelu_polynomial_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const MoaiGeluConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& input,
    MoaiGeluStage& stage) {
    transformer_ckks::runtime::ScopedNvtxRange total_range(
        "GELU.HE polynomial");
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
    const auto input_scale_start = Clock::now();
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "GELU.HE input scale");
        x_n[1] = no_seal_eval::multiply_const_rescale(
            runtime_context, input, config.input_scale_factor,
            first_plain_scale, target_scale, true);
    }
    stage.input_scale_ms = elapsed_ms(input_scale_start);
    debug_print_gpu_slots(runtime_context, "x1", x_n[1]);

    const auto power_ladder_start = Clock::now();
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "GELU.HE power ladder");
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
    }
    stage.power_ladder_ms = elapsed_ms(power_ladder_start);

    const auto power_cross_start = Clock::now();
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "GELU.HE cross powers");
        for (int i = 2; i < 17; i *= 2) {
            x_n[static_cast<std::size_t>(i + 1)] =
                no_seal_eval::multiply_rescale(
                    runtime_context, x_n[1],
                    x_n[static_cast<std::size_t>(i)],
                    evaluation_keys, target_scale, true);
        }

        for (int i = 4; i < 17; i *= 2) {
            x_n[static_cast<std::size_t>(i + 2)] =
                no_seal_eval::multiply_rescale(
                    runtime_context, x_n[2],
                    x_n[static_cast<std::size_t>(i)],
                    evaluation_keys, target_scale, true);
        }

        for (int i = 4; i < 17; i *= 2) {
            x_n[static_cast<std::size_t>(i + 3)] =
                no_seal_eval::multiply_rescale(
                    runtime_context, x_n[3],
                    x_n[static_cast<std::size_t>(i)],
                    evaluation_keys, target_scale, true);
        }

        x_n[12] = no_seal_eval::multiply_rescale(
            runtime_context, x_n[4], x_n[8], evaluation_keys, target_scale,
            true);
        x_n[20] = no_seal_eval::multiply_rescale(
            runtime_context, x_n[4], x_n[16], evaluation_keys, target_scale,
            true);

        std::vector<PackedRlwe> x13_to_x15 =
            multiply_rescale_same_level_batch_gpu(
                runtime_context, evaluation_keys,
                {{&x_n[5], &x_n[8]},
                 {&x_n[6], &x_n[8]},
                 {&x_n[7], &x_n[8]}},
                target_scale, true);
        x_n[13] = std::move(x13_to_x15[0]);
        x_n[14] = std::move(x13_to_x15[1]);
        x_n[15] = std::move(x13_to_x15[2]);

        std::vector<PackedRlwe> x21_to_x23 =
            multiply_rescale_same_level_batch_gpu(
                runtime_context, evaluation_keys,
                {{&x_n[5], &x_n[16]},
                 {&x_n[6], &x_n[16]},
                 {&x_n[7], &x_n[16]}},
                target_scale, true);
        x_n[21] = std::move(x21_to_x23[0]);
        x_n[22] = std::move(x21_to_x23[1]);
        x_n[23] = std::move(x21_to_x23[2]);

        x_n[24] = no_seal_eval::multiply_rescale(
            runtime_context, x_n[8], x_n[16], evaluation_keys,
            target_scale, true);
        debug_print_gpu_slots(runtime_context, "x24", x_n[24]);
    }
    stage.power_cross_ms = elapsed_ms(power_cross_start);

    std::vector<PackedRlwe> terms = multiply_const_terms_rescale_batch_gpu(
        runtime_context, coeffs, x_n, x_n[24].parms_id, target_scale, stage);
    ckks_matrix::GpuPackedRlweCiphertexts result;
    const auto term_add_start = Clock::now();
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "GELU.HE term add");
        for (std::size_t i = 0; i < terms.size(); ++i) {
            if (i == 0) {
                result = std::move(terms[i]);
            } else {
                no_seal_eval::add_inplace(runtime_context, result, terms[i]);
            }
        }
    }
    stage.term_add_ms = elapsed_ms(term_add_start);

    const auto const_add_start = Clock::now();
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "GELU.HE const add");
        no_seal_eval::add_const_inplace(
            runtime_context, result, coeffs[24], result.scale);
        no_seal_eval::set_scale(result, target_scale);
    }
    stage.const_add_ms = elapsed_ms(const_add_start);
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

MoaiGeluConfig gpt2_64_moai_gelu_config() {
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
    transformer_ckks::runtime::ScopedNvtxRange total_range("GELU");

    const auto total_start = Clock::now();
    MoaiGeluResult result;
    populate_gelu_result_shape(config, result);

    ckks_matrix::GpuPackedRlweCiphertexts input_ciphertexts;
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "GELU.MPC-to-slot-RLWE");
        const std::vector<std::vector<double>> p0_slots =
            pack_gelu_slots(input_transposed_shares.p0, config);
        const std::vector<std::vector<double>> p1_slots =
            pack_gelu_slots(input_transposed_shares.p1, config);
        input_ciphertexts =
            encrypt_slot_vectors_from_shares_gpu(
                runtime_context, p0_slots, p1_slots, ckks_scale(config),
                result.mpc_to_slot_rlwe);
    }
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
        {
            transformer_ckks::runtime::ScopedNvtxRange range(
                "GELU.slot-RLWE-to-MPC");
            result.gelu_mpc = slot_rlwe_to_mpc_shares_gpu(
                runtime_context, config, empty_ciphertexts,
                result.slot_rlwe_to_mpc);
        }
        result.gelu = open_moai_gelu_shares(result.gelu_mpc);
        result.total_ms = elapsed_ms(total_start);
        return result;
    }

    const ckks_matrix::GpuPackedRlweCiphertexts gelu_ciphertexts =
        eval_moai_gelu_polynomial_gpu(
            runtime_context, key_bundle.evaluation_keys, config,
            input_ciphertexts, result.he_polynomial);

    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "GELU.slot-RLWE-to-MPC");
        result.gelu_mpc = slot_rlwe_to_mpc_shares_gpu(
            runtime_context, config, gelu_ciphertexts,
            result.slot_rlwe_to_mpc);
    }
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
            output[row][col] =
                eval_moai_poly_scalar(input_transposed[row][col]);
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
