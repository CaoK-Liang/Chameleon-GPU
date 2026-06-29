#include "nolinear/softmax_euston.hpp"

#include "nolinear/no_seal_gpu_evaluator.hpp"
#include "runtime/gpu_coefficient_bridge.hpp"
#include "runtime/gpu_slot_bridge.hpp"
#include "runtime/nvtx_range.hpp"
#include "runtime/two_party_runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace transformer_ckks::nolinear {
namespace {

using Clock = std::chrono::steady_clock;
using HostMatrix = linear::HostMatrix;
namespace two_party = transformer_ckks::runtime;

constexpr std::array<double, 8> kCipherExp5EustonCoeffs{
    0.9999176045120705,
    0.9987416303869157,
    0.4953285812872865,
    0.159281595830637,
    0.03551592614263832,
    0.00533666218566905,
    0.00048218432821377466,
    1.9546405829954175e-05};

double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(
               Clock::now() - start)
        .count();
}

double ckks_scale(const EustonSoftmaxConfig& config) {
    return std::ldexp(1.0, config.scale_bits);
}

std::size_t softmax_groups(const EustonSoftmaxConfig& config) {
    return config.num_heads * config.sequence_length;
}

std::size_t groups_per_ciphertext(const EustonSoftmaxConfig& config) {
    return config.poly_modulus_degree / (2 * config.sequence_length);
}

std::vector<int> softmax_rotation_steps_impl(const EustonSoftmaxConfig& config) {
    const std::size_t stride = groups_per_ciphertext(config);
    std::vector<int> steps;
    for (std::size_t block = 1; block < config.sequence_length; block <<= 1) {
        steps.push_back(static_cast<int>(block * stride));
    }
    return steps;
}

void validate_config(const EustonSoftmaxConfig& config) {
    if (config.sequence_length != 64 && config.sequence_length != 128) {
        throw std::invalid_argument(
            "Euston column-packed softmax currently supports sequence length 64 or 128");
    }
    if (config.num_heads != 12 && config.num_heads != 16) {
        throw std::invalid_argument(
            "Euston column-packed softmax currently targets 12 or 16 heads");
    }
    if (config.poly_modulus_degree != 16384) {
        throw std::invalid_argument("32-full-ciphertext Euston softmax requires CKKS N=16384");
    }
    if (config.poly_modulus_degree / 2 !=
        config.sequence_length * groups_per_ciphertext(config)) {
        throw std::invalid_argument("slot count must be exactly sequence_length * groups_per_ciphertext");
    }
    if (config.he_threads <= 0 || config.mpc_threads <= 0) {
        throw std::invalid_argument("softmax thread counts must be positive");
    }
}

void validate_scores(const std::vector<HostMatrix>& scores,
                     const EustonSoftmaxConfig& config) {
    if (scores.size() != config.num_heads) {
        throw std::invalid_argument("softmax score head count mismatch");
    }
    for (const auto& head : scores) {
        if (head.size() != config.sequence_length ||
            (!head.empty() && head.front().size() != config.sequence_length)) {
            throw std::invalid_argument("softmax score shape mismatch");
        }
    }
}

void validate_score_shares(const linear::MpcScoreShares& shares,
                           const EustonSoftmaxConfig& config) {
    validate_scores(shares.p0, config);
    validate_scores(shares.p1, config);
}

void validate_runtime_context_matches_config(
    const EustonSoftmaxConfig& config,
    const ckks_matrix::GpuCkksBackend& runtime_context) {
    const ckks_matrix::GpuBackendParmsId parms_id =
        runtime_context.first_parms_id();
    const ckks_matrix::GpuCkksLevelInfo level =
        runtime_context.level_info(parms_id);
    if (level.poly_modulus_degree != config.poly_modulus_degree) {
        throw std::invalid_argument(
            "Euston Softmax GPU runtime poly_modulus_degree mismatch");
    }
    if (level.coeff_moduli.size() != config.coeff_modulus_bits.size()) {
        throw std::invalid_argument(
            "Euston Softmax GPU runtime modulus count mismatch");
    }
    for (std::size_t i = 0; i < level.coeff_moduli.size(); ++i) {
        if (two_party::modulus_bit_length(level.coeff_moduli[i]) !=
            config.coeff_modulus_bits[i]) {
            throw std::invalid_argument(
                "Euston Softmax GPU runtime coeff_modulus_bits mismatch");
        }
    }
    if (!runtime_context.has_secret_key()) {
        throw std::invalid_argument(
            "Euston Softmax no-SEAL runtime needs a Hippo-owned secret key");
    }
}

std::vector<std::vector<double>> pack_column_slots(
    const std::vector<HostMatrix>& shifted_scores,
    const EustonSoftmaxConfig& config,
    double public_exp_shift) {
    const std::size_t seq = config.sequence_length;
    const std::size_t slots = config.poly_modulus_degree / 2;
    const std::size_t groups_per_ct = groups_per_ciphertext(config);
    const std::size_t cts = softmax_groups(config) / groups_per_ct;
    std::vector<std::vector<double>> packed(
        cts, std::vector<double>(slots, 0.0));

    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < seq; ++query) {
            const std::size_t group = head * seq + query;
            const std::size_t ct_index = group / groups_per_ct;
            const std::size_t group_offset = group % groups_per_ct;
            for (std::size_t key = 0; key < seq; ++key) {
                const double value = config.transposed_scores
                    ? shifted_scores[head][key][query]
                    : shifted_scores[head][query][key];
                const std::size_t slot = key * groups_per_ct + group_offset;
                packed[ct_index][slot] =
                    config.attention_score_scale * value - public_exp_shift;
            }
        }
    }
    return packed;
}

std::vector<HostMatrix> unpack_column_real_slots(
    const std::vector<std::vector<double>>& decoded,
    const EustonSoftmaxConfig& config) {
    const std::size_t seq = config.sequence_length;
    const std::size_t groups_per_ct = groups_per_ciphertext(config);
    std::vector<HostMatrix> out(
        config.num_heads,
        HostMatrix(seq, std::vector<double>(seq, 0.0)));

    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < seq; ++query) {
            const std::size_t group = head * seq + query;
            const std::size_t ct_index = group / groups_per_ct;
            const std::size_t group_offset = group % groups_per_ct;
            for (std::size_t key = 0; key < seq; ++key) {
                const std::size_t slot = key * groups_per_ct + group_offset;
                if (config.transposed_scores) {
                    out[head][key][query] = decoded[ct_index][slot];
                } else {
                    out[head][query][key] = decoded[ct_index][slot];
                }
            }
        }
    }
    return out;
}

std::vector<HostMatrix> open_mpc_scores(
    const linear::MpcScoreShares& shares) {
    if (shares.p0.size() != shares.p1.size()) {
        throw std::invalid_argument("MPC score share head count mismatch");
    }
    std::vector<HostMatrix> out = shares.p0;
    for (std::size_t head = 0; head < out.size(); ++head) {
        if (shares.p0[head].size() != shares.p1[head].size()) {
            throw std::invalid_argument("MPC score share row count mismatch");
        }
        for (std::size_t row = 0; row < out[head].size(); ++row) {
            if (shares.p0[head][row].size() !=
                shares.p1[head][row].size()) {
                throw std::invalid_argument(
                    "MPC score share column count mismatch");
            }
            for (std::size_t col = 0; col < out[head][row].size(); ++col) {
                out[head][row][col] =
                    shares.p0[head][row][col] +
                    shares.p1[head][row][col];
            }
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

double cipher_exp_5_euston_plain(
    double x,
    const EustonSoftmaxConfig& config) {
    const double u = config.use_euston_scale_metadata_tricks
        ? 0.5 * x
        : x;
    double power = 1.0;
    double poly = kCipherExp5EustonCoeffs[0];
    for (std::size_t i = 1; i < kCipherExp5EustonCoeffs.size(); ++i) {
        power *= u;
        poly += kCipherExp5EustonCoeffs[i] * power;
    }
    return poly * poly;
}

double inverse_euston_plain(
    double sum,
    const EustonSoftmaxConfig& config) {
    const double z = config.use_euston_scale_metadata_tricks
        ? sum / config.inverse_bound
        : sum;
    double y = 1.0 - z;
    double res = 1.0 + y;
    for (int i = 0; i < config.inverse_iters; ++i) {
        y *= y;
        res *= 1.0 + y;
    }
    return config.use_euston_scale_metadata_tricks
        ? res / config.inverse_bound
        : res;
}

ckks_matrix::GpuPackedRlweCiphertexts
encrypt_slot_vectors_from_shares_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const std::vector<std::vector<double>>& p0_slots,
    const std::vector<std::vector<double>>& p1_slots,
    double scale,
    EustonSoftmaxStage& stage) {
    const two_party::GpuSlotRlweBridgeResult bridged =
        two_party::gpu_slot_rlwe_encrypt_shares(
            runtime_context, p0_slots, p1_slots, scale);
    stage.online_comm_bytes += bridged.profile.online_comm_bytes;
    stage.online_ms += bridged.profile.online_ms;
    return bridged.ciphertexts;
}

ckks_matrix::GpuPackedRlweCiphertexts
encrypt_slot_vectors_from_plain_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const std::vector<std::vector<double>>& slots,
    double scale,
    EustonSoftmaxStage& stage) {
    if (slots.empty()) {
        throw std::invalid_argument("slot-RLWE plaintext slot batch is empty");
    }
    std::vector<std::vector<double>> zeros(
        slots.size(), std::vector<double>(slots.front().size(), 0.0));
    return encrypt_slot_vectors_from_shares_gpu(
        runtime_context, slots, zeros, scale, stage);
}

linear::MpcScoreShares slot_rlwe_to_mpc_shares_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const EustonSoftmaxConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    EustonSoftmaxStage& stage) {
    const two_party::GpuSlotMpcShares slot_shares =
        two_party::gpu_slot_rlwe_to_mpc_slots(
            runtime_context, ciphertexts,
            softmax_groups(config) / groups_per_ciphertext(config),
            0x455553544f4e4d50ULL);
    linear::MpcScoreShares shares;
    shares.p0 = unpack_column_real_slots(slot_shares.p0_slots, config);
    shares.p1 = unpack_column_real_slots(slot_shares.p1_slots, config);
    stage.online_comm_bytes += slot_shares.profile.online_comm_bytes;
    stage.online_ms += slot_shares.profile.online_ms;
    return shares;
}

ckks_matrix::GpuPackedRlweCiphertexts row_sum_by_rotations_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const EustonSoftmaxConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& exp_ciphertexts,
    EustonSoftmaxStage& stage) {
    transformer_ckks::runtime::ScopedNvtxRange range(
        "softmax_euston.HE rotation sum");
    const auto start = Clock::now();
    auto sums = no_seal_eval::rotate_add_sums(
        runtime_context, exp_ciphertexts, euston_softmax_rotation_steps(config),
        evaluation_keys);
    stage.online_ms = elapsed_ms(start);
    return sums;
}

void add_scalar_plain_gpu_inplace(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    double value,
    double scale) {
    no_seal_eval::add_const_inplace(
        runtime_context, ciphertexts, value, scale);
}

void sub_scalar_plain_gpu_inplace(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    double value,
    double scale) {
    no_seal_eval::sub_const_inplace(
        runtime_context, ciphertexts, value, scale);
}

ckks_matrix::GpuPackedRlweCiphertexts multiply_const_rescale_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuPackedRlweCiphertexts& src,
    double constant,
    double target_scale,
    bool natural_scale) {
    return no_seal_eval::multiply_const_rescale(
        runtime_context, src, constant,
        natural_scale ? src.scale : target_scale, target_scale,
        !natural_scale);
}

ckks_matrix::GpuPackedRlweCiphertexts cipher_exp_5_euston_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const EustonSoftmaxConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& x,
    double target_scale) {
    auto x_eval = no_seal_eval::clone(x);
    no_seal_eval::set_scale(x_eval, x_eval.scale * 2.0);

    constexpr int degree = 8;
    const bool natural_scale = config.use_euston_scale_metadata_tricks;

    std::vector<ckks_matrix::GpuPackedRlweCiphertexts> xs(degree);
    xs[1] = no_seal_eval::clone(x_eval);
    xs[2] = no_seal_eval::square_rescale(
        runtime_context, x_eval, evaluation_keys, target_scale,
        !natural_scale);
    xs[4] = no_seal_eval::square_rescale(
        runtime_context, xs[2], evaluation_keys, target_scale,
        !natural_scale);

    for (int i : {1, 3, 5, 7}) {
        xs[static_cast<std::size_t>(i)] = multiply_const_rescale_gpu(
            runtime_context, x_eval,
            kCipherExp5EustonCoeffs[static_cast<std::size_t>(i)],
            target_scale, natural_scale);
    }

    for (int i : {3, 7}) {
        const auto x2 = no_seal_eval::clone(xs[2]);
        xs[static_cast<std::size_t>(i)] = no_seal_eval::multiply_rescale(
            runtime_context, xs[static_cast<std::size_t>(i)], x2,
            evaluation_keys, target_scale, !natural_scale);
    }

    xs[6] = multiply_const_rescale_gpu(
        runtime_context, xs[2], kCipherExp5EustonCoeffs[6], target_scale,
        natural_scale);

    for (int i : {5, 6, 7}) {
        const auto x4 = no_seal_eval::clone(xs[4]);
        xs[static_cast<std::size_t>(i)] = no_seal_eval::multiply_rescale(
            runtime_context, xs[static_cast<std::size_t>(i)], x4,
            evaluation_keys, target_scale, !natural_scale);
    }

    xs[2] = multiply_const_rescale_gpu(
        runtime_context, xs[2], kCipherExp5EustonCoeffs[2], target_scale,
        natural_scale);
    xs[4] = multiply_const_rescale_gpu(
        runtime_context, xs[4], kCipherExp5EustonCoeffs[4], target_scale,
        natural_scale);

    const auto parms_id = xs[7].parms_id;
    const double sum_scale = natural_scale ? xs[7].scale : target_scale;
    auto res = no_seal_eval::mod_switch_to(
        runtime_context, xs[1], parms_id);
    no_seal_eval::set_scale(res, sum_scale);
    for (int i = 2; i < degree; ++i) {
        auto term = no_seal_eval::mod_switch_to(
            runtime_context, xs[static_cast<std::size_t>(i)], parms_id);
        no_seal_eval::set_scale(term, sum_scale);
        res = no_seal_eval::add(runtime_context, res, term);
    }
    add_scalar_plain_gpu_inplace(
        runtime_context, res, kCipherExp5EustonCoeffs[0], res.scale);

    return no_seal_eval::square_rescale(
        runtime_context, res, evaluation_keys, target_scale,
        !natural_scale);
}

ckks_matrix::GpuPackedRlweCiphertexts eval_exp_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const EustonSoftmaxConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    EustonSoftmaxStage& stage) {
    transformer_ckks::runtime::ScopedNvtxRange range(
        "softmax_euston.HE exp approximation");
    const auto start = Clock::now();
    auto input = ciphertexts;
    const ckks_matrix::GpuCkksLevelInfo level =
        runtime_context.level_info(input.parms_id);
    if (static_cast<double>(level.coeff_moduli.back()) >
        4.0 * ckks_scale(config)) {
        input = no_seal_eval::mod_switch_to(
            runtime_context, input,
            runtime_context.next_parms_id(input.parms_id));
    }
    auto output = cipher_exp_5_euston_gpu(
        runtime_context, evaluation_keys, config, input,
        ckks_scale(config));
    stage.online_ms = elapsed_ms(start);
    return output;
}

ckks_matrix::GpuPackedRlweCiphertexts inverse_sums_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const EustonSoftmaxConfig& config,
    const ckks_matrix::GpuPackedRlweCiphertexts& sums,
    EustonSoftmaxStage& stage) {
    transformer_ckks::runtime::ScopedNvtxRange range(
        "softmax_euston.HE inverse");
    const auto start = Clock::now();
    const double scale = ckks_scale(config);

    auto z = no_seal_eval::clone(sums);
    no_seal_eval::set_scale(z, z.scale * config.inverse_bound);

    auto y = no_seal_eval::clone(z);
    sub_scalar_plain_gpu_inplace(runtime_context, y, 1.0, y.scale);
    no_seal_eval::negate_inplace(runtime_context, y);

    auto tmp = no_seal_eval::clone(y);
    add_scalar_plain_gpu_inplace(runtime_context, tmp, 1.0, y.scale);
    auto res = no_seal_eval::clone(tmp);

    for (int i = 0; i < config.inverse_iters; ++i) {
        y = no_seal_eval::square_rescale(
            runtime_context, y, evaluation_keys, scale,
            !config.use_euston_scale_metadata_tricks);
        if (!config.use_euston_scale_metadata_tricks) {
            no_seal_eval::set_scale(y, scale);
        }

        tmp = no_seal_eval::clone(y);
        add_scalar_plain_gpu_inplace(runtime_context, tmp, 1.0, y.scale);

        res = no_seal_eval::mod_switch_to(
            runtime_context, res, tmp.parms_id);
        if (!config.use_euston_scale_metadata_tricks) {
            no_seal_eval::set_scale(res, tmp.scale);
        }

        res = no_seal_eval::multiply_rescale(
            runtime_context, res, tmp, evaluation_keys, scale,
            !config.use_euston_scale_metadata_tricks);
        if (!config.use_euston_scale_metadata_tricks) {
            no_seal_eval::set_scale(res, scale);
        }
    }

    no_seal_eval::set_scale(res, res.scale * config.inverse_bound);
    stage.online_ms = elapsed_ms(start);
    return res;
}

void normalize_with_inverse_gpu_inplace(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const ckks_matrix::GpuPackedRlweCiphertexts& inverses,
    ckks_matrix::GpuPackedRlweCiphertexts& exp_ciphertexts,
    const EustonSoftmaxConfig& config,
    EustonSoftmaxStage& stage) {
    transformer_ckks::runtime::ScopedNvtxRange range(
        "softmax_euston.HE normalize");
    const auto start = Clock::now();
    const double scale = ckks_scale(config);
    exp_ciphertexts = no_seal_eval::multiply_rescale(
        runtime_context, exp_ciphertexts, inverses, evaluation_keys, scale,
        !config.use_euston_scale_metadata_tricks);
    if (!config.use_euston_scale_metadata_tricks) {
        no_seal_eval::set_scale(exp_ciphertexts, scale);
    }
    stage.online_ms = elapsed_ms(start);
}

void populate_softmax_result_shape(const EustonSoftmaxConfig& config,
                                   EustonSoftmaxResult& result) {
    result.slot_ciphertexts =
        softmax_groups(config) / groups_per_ciphertext(config);
    result.slot_transfer_ciphertexts = (result.slot_ciphertexts + 1) / 2;
    result.rotations_per_ciphertext = euston_softmax_rotation_steps(config).size();
    result.total_rotations =
        result.slot_ciphertexts * result.rotations_per_ciphertext;
}

}  // namespace

std::vector<int> euston_softmax_rotation_steps(
    const EustonSoftmaxConfig& config) {
    validate_config(config);
    return softmax_rotation_steps_impl(config);
}

EustonSoftmaxConfig bert_large_128_euston_softmax_config() {
    EustonSoftmaxConfig config;
    return config;
}

EustonSoftmaxConfig bert_base_64_euston_softmax_config() {
    EustonSoftmaxConfig config;
    config.sequence_length = 64;
    config.num_heads = 12;
    return config;
}

EustonSoftmaxConfig bert_base_128_euston_softmax_config() {
    EustonSoftmaxConfig config;
    config.sequence_length = 128;
    config.num_heads = 12;
    return config;
}

std::vector<std::uint32_t> euston_softmax_galois_elts(
    const EustonSoftmaxConfig& config) {
    validate_config(config);
    std::vector<std::uint32_t> elts;
    for (const int step : euston_softmax_rotation_steps(config)) {
        elts.push_back(no_seal_eval::galois_elt_from_step(
            config.poly_modulus_degree, 3, step));
    }
    std::sort(elts.begin(), elts.end());
    elts.erase(std::unique(elts.begin(), elts.end()), elts.end());
    return elts;
}

EustonSoftmaxResult run_euston_softmax(
    const EustonSoftmaxConfig& config,
    const EustonSoftmaxRuntimeContext& runtime_context,
    const EustonSoftmaxKeyBundle& key_bundle,
    const std::vector<linear::HostMatrix>& shifted_scores) {
    validate_config(config);
    validate_scores(shifted_scores, config);
    validate_runtime_context_matches_config(config, runtime_context);
    transformer_ckks::runtime::ScopedNvtxRange total_range(
        "softmax_euston");
    const auto total_start = Clock::now();
    EustonSoftmaxResult result;
    populate_softmax_result_shape(config, result);

    EustonSoftmaxStage input_pack_stage;
    ckks_matrix::GpuPackedRlweCiphertexts input_ciphertexts;
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "softmax_euston.plaintext-to-slot-RLWE");
        const std::vector<std::vector<double>> packed_scores =
            pack_column_slots(shifted_scores, config,
                              config.public_exp_shift);
        input_ciphertexts =
            encrypt_slot_vectors_from_plain_gpu(
                runtime_context, packed_scores, ckks_scale(config),
                input_pack_stage);
    }
    result.mpc_to_slot_rlwe = input_pack_stage;

    ckks_matrix::GpuPackedRlweCiphertexts probability_ciphertexts =
        eval_exp_gpu(runtime_context, key_bundle.evaluation_keys, config,
                     input_ciphertexts, result.he_exp);
    const ckks_matrix::GpuPackedRlweCiphertexts sums =
        row_sum_by_rotations_gpu(runtime_context, key_bundle.evaluation_keys,
                                 config, probability_ciphertexts,
                                 result.he_rotation_sum);
    const ckks_matrix::GpuPackedRlweCiphertexts inverses =
        inverse_sums_gpu(runtime_context, key_bundle.evaluation_keys, config,
                         sums, result.he_inverse);
    normalize_with_inverse_gpu_inplace(
        runtime_context, key_bundle.evaluation_keys, inverses,
        probability_ciphertexts, config, result.he_normalize);

    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "softmax_euston.slot-RLWE-to-MPC");
        result.probabilities_mpc = slot_rlwe_to_mpc_shares_gpu(
            runtime_context, config, probability_ciphertexts,
            result.slot_rlwe_to_mpc);
    }
    result.probabilities = open_mpc_scores(result.probabilities_mpc);
    result.total_ms = elapsed_ms(total_start);
    return result;
}

EustonSoftmaxResult run_euston_softmax_mpc(
    const EustonSoftmaxConfig& config,
    const EustonSoftmaxRuntimeContext& runtime_context,
    const EustonSoftmaxKeyBundle& key_bundle,
    const linear::MpcScoreShares& shifted_score_shares) {
    validate_config(config);
    validate_score_shares(shifted_score_shares, config);
    validate_runtime_context_matches_config(config, runtime_context);
    transformer_ckks::runtime::ScopedNvtxRange total_range(
        "softmax_euston");
    const auto total_start = Clock::now();
    EustonSoftmaxResult result;
    populate_softmax_result_shape(config, result);

    ckks_matrix::GpuPackedRlweCiphertexts input_ciphertexts;
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "softmax_euston.MPC-to-slot-RLWE");
        const std::vector<std::vector<double>> p0_slots =
            pack_column_slots(
                shifted_score_shares.p0, config, config.public_exp_shift);
        const std::vector<std::vector<double>> p1_slots =
            pack_column_slots(shifted_score_shares.p1, config, 0.0);
        input_ciphertexts =
            encrypt_slot_vectors_from_shares_gpu(
                runtime_context, p0_slots, p1_slots, ckks_scale(config),
                result.mpc_to_slot_rlwe);
    }
    if (two_party::active_runtime() &&
        two_party::active_runtime()->is_alice()) {
        ckks_matrix::GpuPackedRlweCiphertexts empty_ciphertexts;
        {
            transformer_ckks::runtime::ScopedNvtxRange range(
                "softmax_euston.slot-RLWE-to-MPC");
            result.probabilities_mpc = slot_rlwe_to_mpc_shares_gpu(
                runtime_context, config, empty_ciphertexts,
                result.slot_rlwe_to_mpc);
        }
        result.probabilities = open_mpc_scores(result.probabilities_mpc);
        result.total_ms = elapsed_ms(total_start);
        return result;
    }

    ckks_matrix::GpuPackedRlweCiphertexts probability_ciphertexts =
        eval_exp_gpu(runtime_context, key_bundle.evaluation_keys, config,
                     input_ciphertexts, result.he_exp);
    const ckks_matrix::GpuPackedRlweCiphertexts sums =
        row_sum_by_rotations_gpu(runtime_context, key_bundle.evaluation_keys,
                                 config, probability_ciphertexts,
                                 result.he_rotation_sum);
    const ckks_matrix::GpuPackedRlweCiphertexts inverses =
        inverse_sums_gpu(runtime_context, key_bundle.evaluation_keys, config,
                         sums, result.he_inverse);
    normalize_with_inverse_gpu_inplace(
        runtime_context, key_bundle.evaluation_keys, inverses,
        probability_ciphertexts, config, result.he_normalize);

    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "softmax_euston.slot-RLWE-to-MPC");
        result.probabilities_mpc = slot_rlwe_to_mpc_shares_gpu(
            runtime_context, config, probability_ciphertexts,
            result.slot_rlwe_to_mpc);
    }
    result.probabilities = open_mpc_scores(result.probabilities_mpc);
    result.total_ms = elapsed_ms(total_start);
    return result;
}

std::vector<linear::HostMatrix> reference_euston_softmax(
    const std::vector<linear::HostMatrix>& shifted_scores,
    const EustonSoftmaxConfig& config) {
    validate_config(config);
    validate_scores(shifted_scores, config);
    const std::size_t seq = config.sequence_length;
    std::vector<HostMatrix> out(
        config.num_heads,
        HostMatrix(seq, std::vector<double>(seq, 0.0)));

    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < seq; ++query) {
            double denom = 0.0;
            for (std::size_t key = 0; key < seq; ++key) {
                const double x = config.transposed_scores
                    ? shifted_scores[head][key][query]
                    : shifted_scores[head][query][key];
                denom += std::exp(
                    config.attention_score_scale * x -
                    config.public_exp_shift);
            }
            for (std::size_t key = 0; key < seq; ++key) {
                const double x = config.transposed_scores
                    ? shifted_scores[head][key][query]
                    : shifted_scores[head][query][key];
                const double p = std::exp(
                    config.attention_score_scale * x -
                    config.public_exp_shift) / denom;
                if (config.transposed_scores) {
                    out[head][key][query] = p;
                } else {
                    out[head][query][key] = p;
                }
            }
        }
    }
    return out;
}

std::vector<linear::HostMatrix> reference_euston_softmax_approx(
    const std::vector<linear::HostMatrix>& shifted_scores,
    const EustonSoftmaxConfig& config) {
    validate_config(config);
    validate_scores(shifted_scores, config);
    const std::size_t seq = config.sequence_length;
    std::vector<HostMatrix> out(
        config.num_heads,
        HostMatrix(seq, std::vector<double>(seq, 0.0)));

    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t query = 0; query < seq; ++query) {
            std::vector<double> exp_values(seq, 0.0);
            double sum = 0.0;
            for (std::size_t key = 0; key < seq; ++key) {
                const double score = config.transposed_scores
                    ? shifted_scores[head][key][query]
                    : shifted_scores[head][query][key];
                const double x =
                    config.attention_score_scale * score -
                    config.public_exp_shift;
                const double exp_approx =
                    cipher_exp_5_euston_plain(x, config);
                exp_values[key] = exp_approx;
                sum += exp_approx;
            }

            const double inverse = inverse_euston_plain(sum, config);
            for (std::size_t key = 0; key < seq; ++key) {
                const double p = exp_values[key] * inverse;
                if (config.transposed_scores) {
                    out[head][key][query] = p;
                } else {
                    out[head][query][key] = p;
                }
            }
        }
    }
    return out;
}

}  // namespace transformer_ckks::nolinear
