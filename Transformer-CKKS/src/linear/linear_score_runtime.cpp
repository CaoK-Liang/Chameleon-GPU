#include "linear/linear_score.hpp"

#include "linear/no_seal_sinc_runtime.hpp"
#include "matrix.hpp"
#include "modular_arith.hpp"
#if CHAMELEON_ENABLE_PHANTOM
#include "phantom_gpu_ckks_backend.hpp"
#endif
#include "runtime/gpu_coefficient_bridge.hpp"
#include "runtime/nvtx_range.hpp"
#include "runtime/two_party_runtime.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace transformer_ckks::linear {
namespace {

using Clock = std::chrono::steady_clock;
using ComplexMatrix = std::vector<std::vector<std::complex<double>>>;
namespace two_party = transformer_ckks::runtime;

constexpr std::size_t kBertLargeHiddenSize = 1024;
constexpr std::size_t kBertLargeHeads = 16;
constexpr std::size_t kBertLargeHeadDim = 64;
constexpr std::size_t kBertBaseHiddenSize = 768;
constexpr std::size_t kBertBaseHeads = 12;
constexpr std::size_t kBertBaseHeadDim = 64;
constexpr std::size_t kSincBlockDim = 64;

bool env_enabled_or_default(const char* name, bool default_value) {
    const char* env = std::getenv(name);
    if (env == nullptr) {
        return default_value;
    }
    std::string value(env);
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) {
                       return static_cast<char>(std::tolower(c));
                   });
    return !(value == "0" || value == "false" ||
             value == "off" || value == "no");
}

bool batch_cmt_native_galois_enabled() {
    return env_enabled_or_default("CHAMELEON_BATCH_CMT_NATIVE_GALOIS", false);
}

bool batch_cmt_many_galois_enabled() {
    return env_enabled_or_default("CHAMELEON_BATCH_CMT_MANY_GALOIS", false);
}

bool cmt_batched_independent_galois_enabled() {
    return env_enabled_or_default("CHAMELEON_CMT_HOISTED_GALOIS", false);
}

bool cmt_rk_direct_enabled() {
    return env_enabled_or_default("CHAMELEON_CMT_RK_DIRECT", true);
}

bool cmt_rk_batch_keys_enabled() {
    return env_enabled_or_default("CHAMELEON_CMT_RK_BATCH_KEYS", true);
}

#if CHAMELEON_ENABLE_PHANTOM
const ckks_matrix::phantom_runtime::PhantomGpuCkksBackend*
phantom_linear_backend_or_null(const ckks_matrix::GpuCkksBackend& backend) {
    if (!env_enabled_or_default("CHAMELEON_PHANTOM_EVALUATOR", true)) {
        return nullptr;
    }
    return dynamic_cast<
        const ckks_matrix::phantom_runtime::PhantomGpuCkksBackend*>(&backend);
}
#endif

bool is_power_of_two(std::size_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(
               Clock::now() - start)
        .count();
}

double elapsed_ms(const Clock::time_point& start,
                  const Clock::time_point& end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

long double ckks_scale(const LinearScoreConfig& config) {
    return std::ldexp(1.0L, config.scale_bits);
}

void add_profile(ConversionProfile& dst, const ConversionProfile& src) {
    dst.online_comm_bytes += src.online_comm_bytes;
    dst.offline_comm_bytes += src.offline_comm_bytes;
    dst.total_comm_bytes += src.total_comm_bytes;
    dst.online_ms += src.online_ms;
    dst.offline_ms += src.offline_ms;
    dst.total_ms += src.total_ms;
}

void finish_profile(ConversionProfile& profile) {
    profile.total_comm_bytes =
        profile.online_comm_bytes + profile.offline_comm_bytes;
    profile.total_ms = profile.online_ms + profile.offline_ms;
}

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double sample_mask_share(std::uint64_t& state) {
    const std::uint64_t bits = splitmix64(state);
    const int centered = static_cast<int>(bits % 2001ULL) - 1000;
    return 0.001 * static_cast<double>(centered) / 1000.0;
}

bool is_supported_sinc_ckks_params(const LinearScoreConfig& config) {
    return (config.poly_modulus_degree == 8192 &&
            config.coeff_modulus_bits == std::vector<int>{60, 40, 60} &&
            config.scale_bits == 40) ||
           (config.poly_modulus_degree == 4096 &&
            config.coeff_modulus_bits == std::vector<int>{39, 30, 39} &&
            config.scale_bits == 30) ||
           (config.poly_modulus_degree == 4096 &&
            config.coeff_modulus_bits == std::vector<int>{38, 32, 38} &&
            config.scale_bits == 32);
}

std::size_t token_block_count(const LinearScoreConfig& config) {
    if (config.sequence_length == 0 ||
        config.sequence_length % config.block_dim != 0) {
        throw std::invalid_argument(
            "linear_score requires sequence_length divisible by block_dim");
    }
    return config.sequence_length / config.block_dim;
}

std::size_t complex_block_count(const LinearScoreConfig& config) {
    const std::size_t token_blocks = token_block_count(config);
    return config.num_heads * ((token_blocks + 1) / 2) * token_blocks;
}

void validate_linear_score_config(const LinearScoreConfig& config) {
    const bool bert_large =
        config.hidden_size == kBertLargeHiddenSize &&
        config.num_heads == kBertLargeHeads &&
        config.head_dim == kBertLargeHeadDim;
    const bool bert_base =
        config.hidden_size == kBertBaseHiddenSize &&
        config.num_heads == kBertBaseHeads &&
        config.head_dim == kBertBaseHeadDim;
    if ((!bert_large && !bert_base) || config.block_dim != kSincBlockDim) {
        throw std::invalid_argument(
            "linear_score supports BERT-large 16x64 or BERT-base 12x64 heads");
    }
    if (!is_supported_sinc_ckks_params(config)) {
        throw std::invalid_argument(
            "linear_score requires one of CKKS {N=8192,{60,40,60},scale=2^40}, "
            "{N=4096,{39,30,39},scale=2^30}, or {N=4096,{38,32,38},scale=2^32}");
    }
    if (config.sequence_length != 64 &&
        config.sequence_length != 128 &&
        config.sequence_length != 256) {
        throw std::invalid_argument(
            "linear_score supports sequence length 64, 128, or 256");
    }
    if (config.num_heads * config.head_dim != config.hidden_size) {
        throw std::invalid_argument(
            "linear_score head layout does not match hidden size");
    }
    (void)complex_block_count(config);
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

void validate_mpc_shares(const MpcMatrixShares& shares,
                         std::size_t rows,
                         std::size_t cols,
                         const char* label) {
    validate_matrix_shape(shares.p0, rows, cols,
                          (std::string(label) + ".p0").c_str());
    validate_matrix_shape(shares.p1, rows, cols,
                          (std::string(label) + ".p1").c_str());
}

void validate_linear_score_inputs(
    const LinearScoreConfig& config,
    const MpcMatrixShares& q_transposed_shares,
    const MpcMatrixShares& k_transposed_shares) {
    validate_linear_score_config(config);
    validate_mpc_shares(q_transposed_shares, config.hidden_size,
                        config.sequence_length, "linear_score Q^T");
    validate_mpc_shares(k_transposed_shares, config.hidden_size,
                        config.sequence_length, "linear_score K^T");
}

void validate_runtime_context_matches_config(
    const LinearScoreConfig& config,
    const ckks_matrix::GpuCkksBackend& runtime_context) {
    const ckks_matrix::GpuBackendParmsId parms_id =
        runtime_context.first_parms_id();
    const ckks_matrix::GpuCkksLevelInfo level =
        runtime_context.level_info(parms_id);
    if (level.poly_modulus_degree != config.poly_modulus_degree) {
        throw std::invalid_argument(
            "linear_score GPU runtime poly_modulus_degree mismatch");
    }
    if (config.coeff_modulus_bits.size() < 2 ||
        level.coeff_moduli.size() + 1 != config.coeff_modulus_bits.size()) {
        throw std::invalid_argument(
            "linear_score GPU runtime modulus count mismatch");
    }
    for (std::size_t i = 0; i < level.coeff_moduli.size(); ++i) {
        if (two_party::modulus_bit_length(level.coeff_moduli[i]) !=
            config.coeff_modulus_bits[i]) {
            throw std::invalid_argument(
                "linear_score GPU runtime coeff_modulus_bits mismatch");
        }
    }
    if (!runtime_context.has_secret_key()) {
        throw std::invalid_argument(
            "linear_score no-SEAL runtime needs a Chameleon-owned secret key");
    }
}

std::size_t complex_row_count(const ComplexMatrix& matrix) {
    return matrix.size();
}

std::size_t complex_col_count(const ComplexMatrix& matrix) {
    return matrix.empty() ? 0 : matrix.front().size();
}

void validate_complex_matrix_shape(const ComplexMatrix& matrix,
                                   std::size_t rows,
                                   std::size_t cols,
                                   const char* label) {
    if (complex_row_count(matrix) != rows) {
        throw std::invalid_argument(std::string(label) + " row mismatch");
    }
    for (const auto& row : matrix) {
        if (row.size() != cols) {
            throw std::invalid_argument(std::string(label) + " column mismatch");
        }
    }
}

void validate_complex_share_batches(
    const std::vector<ComplexMatrix>& p0_blocks,
    const std::vector<ComplexMatrix>& p1_blocks,
    std::size_t matrix_dim) {
    if (p0_blocks.empty() || p0_blocks.size() != p1_blocks.size()) {
        throw std::invalid_argument("complex SinC share batch size mismatch");
    }
    for (std::size_t batch = 0; batch < p0_blocks.size(); ++batch) {
        validate_complex_matrix_shape(
            p0_blocks[batch], matrix_dim, matrix_dim,
            "complex SinC p0 block");
        validate_complex_matrix_shape(
            p1_blocks[batch], matrix_dim, matrix_dim,
            "complex SinC p1 block");
    }
}

struct SincRealDftPlan {
    std::size_t slot_count = 0;
    std::size_t subring_degree = 0;
    std::vector<double> real_weights;
    std::vector<double> imag_weights;
};

SincRealDftPlan make_sinc_real_dft_plan(std::size_t slot_count) {
    if (slot_count == 0) {
        throw std::invalid_argument("SinC DFT plan needs at least one slot");
    }
    constexpr double pi = 3.141592653589793238462643383279502884;
    SincRealDftPlan plan;
    plan.slot_count = slot_count;
    plan.subring_degree = 2 * slot_count;
    plan.real_weights.assign(plan.subring_degree * plan.slot_count, 0.0);
    plan.imag_weights.assign(plan.subring_degree * plan.slot_count, 0.0);
    for (std::size_t n = 0; n < plan.subring_degree; ++n) {
        for (std::size_t t = 0; t < plan.slot_count; ++t) {
            const double angle =
                pi * static_cast<double>((2 * t + 1) * n) /
                static_cast<double>(plan.subring_degree);
            plan.real_weights[n * plan.slot_count + t] =
                2.0 * std::cos(angle) /
                static_cast<double>(plan.subring_degree);
            plan.imag_weights[n * plan.slot_count + t] =
                2.0 * std::sin(angle) /
                static_cast<double>(plan.subring_degree);
        }
    }
    return plan;
}

void sinc_complex_slots_encode_with_plan(
    const SincRealDftPlan& plan,
    const std::vector<std::complex<double>>& slots,
    std::vector<double>& coeffs) {
    if (slots.size() > plan.slot_count) {
        throw std::invalid_argument("too many active complex SinC slots");
    }
    coeffs.assign(plan.subring_degree, 0.0);
    for (std::size_t n = 0; n < plan.subring_degree; ++n) {
        const double* real_weights =
            plan.real_weights.data() + n * plan.slot_count;
        const double* imag_weights =
            plan.imag_weights.data() + n * plan.slot_count;
        double sum = 0.0;
        for (std::size_t t = 0; t < slots.size(); ++t) {
            sum += slots[t].real() * real_weights[t] +
                   slots[t].imag() * imag_weights[t];
        }
        coeffs[n] = sum;
    }
}

std::vector<std::complex<double>> sinc_complex_slots_decode_with_plan(
    const SincRealDftPlan& plan,
    const std::vector<double>& coeffs) {
    if (coeffs.size() != plan.subring_degree) {
        throw std::invalid_argument(
            "complex SinC decode coefficient count mismatch");
    }
    std::vector<std::complex<double>> slots(
        plan.slot_count, {0.0, 0.0});
    const double decode_scale =
        static_cast<double>(plan.subring_degree) / 2.0;
    for (std::size_t t = 0; t < plan.slot_count; ++t) {
        double real = 0.0;
        double imag = 0.0;
        for (std::size_t n = 0; n < plan.subring_degree; ++n) {
            const std::size_t index = n * plan.slot_count + t;
            real += coeffs[n] * plan.real_weights[index];
            imag += coeffs[n] * plan.imag_weights[index];
        }
        slots[t] = {decode_scale * real, decode_scale * imag};
    }
    return slots;
}

struct SincPackingPrecompute {
    std::size_t matrix_dim = 0;
    std::size_t ring_degree = 0;
    std::size_t subring_degree = 0;
    std::size_t slot_count = 0;
    SincRealDftPlan dft_plan;
    std::vector<std::size_t> coeff_index_map;
};

SincPackingPrecompute make_sinc_packing_precompute(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    std::size_t matrix_dim) {
    const ckks_matrix::GpuCkksLevelInfo level =
        runtime_context.level_info(runtime_context.first_parms_id());
    SincPackingPrecompute precompute;
    precompute.matrix_dim = matrix_dim;
    precompute.ring_degree = level.poly_modulus_degree;
    if (precompute.ring_degree % matrix_dim != 0) {
        throw std::invalid_argument("matrix dimension must divide ring degree");
    }
    precompute.subring_degree = precompute.ring_degree / matrix_dim;
    precompute.slot_count = precompute.subring_degree / 2;
    precompute.dft_plan = make_sinc_real_dft_plan(precompute.slot_count);
    precompute.coeff_index_map.assign(
        matrix_dim * precompute.subring_degree, 0);
    for (std::size_t row = 0; row < matrix_dim; ++row) {
        for (std::size_t h = 0; h < precompute.subring_degree; ++h) {
            precompute.coeff_index_map[row * precompute.subring_degree + h] =
                row + h * matrix_dim;
        }
    }
    return precompute;
}

std::uint64_t encode_sinc_coeff_to_mod_checked(double value,
                                               long double scale,
                                               std::uint64_t modulus,
                                               const char* label) {
    try {
        return ckks_matrix::encode_scaled_to_mod(value, scale, modulus);
    } catch (const std::overflow_error& ex) {
        throw std::overflow_error(
            std::string("linear_score ") + label +
            " coefficient overflow: value=" + std::to_string(value) +
            ", scale=" + std::to_string(static_cast<double>(scale)) +
            ": " + ex.what());
    }
}

std::vector<std::uint64_t> encode_complex_sinc_column_coeffs(
    const ckks_matrix::GpuCkksLevelInfo& level,
    const std::vector<ComplexMatrix>& blocks,
    std::size_t matrix_dim,
    long double scale,
    const SincPackingPrecompute& precompute,
    std::size_t col,
    const char* label) {
    const std::size_t ring_degree = level.poly_modulus_degree;
    const std::vector<std::uint64_t>& moduli = level.coeff_moduli;
    std::vector<std::uint64_t> plain_coeffs(
        moduli.size() * ring_degree, 0);
    std::vector<std::complex<double>> slots(
        blocks.size(), {0.0, 0.0});
    std::vector<double> row_coeffs;
    for (std::size_t row = 0; row < matrix_dim; ++row) {
        for (std::size_t batch = 0; batch < blocks.size(); ++batch) {
            slots[batch] = blocks[batch][row][col];
        }
        sinc_complex_slots_encode_with_plan(
            precompute.dft_plan, slots, row_coeffs);
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t h = 0; h < precompute.subring_degree; ++h) {
                const std::size_t coeff_index =
                    precompute.coeff_index_map[
                        row * precompute.subring_degree + h];
                plain_coeffs[base + coeff_index] =
                    encode_sinc_coeff_to_mod_checked(
                        row_coeffs[h], scale, modulus, label);
            }
        }
    }
    return plain_coeffs;
}

std::size_t normalized_sinc_column_threads(
    int requested_threads,
    std::size_t column_count) {
    if (column_count == 0) {
        return 0;
    }
    const std::size_t requested =
        requested_threads <= 1
            ? std::size_t{1}
            : static_cast<std::size_t>(requested_threads);
    return std::max<std::size_t>(
        1, std::min<std::size_t>(requested, column_count));
}

int sinc_to_mpc_column_threads() {
    const char* env = std::getenv("CHAMELEON_SINC_TO_MPC_COLUMN_THREADS");
    if (env != nullptr && *env != '\0') {
        char* end = nullptr;
        const long parsed = std::strtol(env, &end, 10);
        if (end != env && *end == '\0' && parsed > 0) {
            return static_cast<int>(parsed);
        }
    }
    const unsigned hardware_threads = std::thread::hardware_concurrency();
    if (hardware_threads == 0) {
        return 32;
    }
    return static_cast<int>(std::min<unsigned>(32, hardware_threads));
}

std::vector<std::vector<std::uint64_t>> encode_complex_sinc_columns_ntt_batch(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    ckks_matrix::GpuBackendParmsId parms_id,
    const std::vector<ComplexMatrix>& blocks,
    std::size_t matrix_dim,
    long double scale,
    const SincPackingPrecompute& precompute,
    int column_threads,
    const char* label) {
    const ckks_matrix::GpuCkksLevelInfo level =
        runtime_context.level_info(parms_id);
    const std::size_t ring_degree = level.poly_modulus_degree;
    const std::size_t word_count = level.coeff_moduli.size() * ring_degree;
    std::vector<std::vector<std::uint64_t>> plains(matrix_dim);

    const std::size_t worker_count =
        normalized_sinc_column_threads(column_threads, matrix_dim);
    if (worker_count == 1) {
        for (std::size_t col = 0; col < matrix_dim; ++col) {
            plains[col] = encode_complex_sinc_column_coeffs(
                level, blocks, matrix_dim, scale, precompute, col, label);
        }
    } else {
        std::vector<std::future<void>> futures;
        futures.reserve(worker_count);
        for (std::size_t worker = 0; worker < worker_count; ++worker) {
            futures.push_back(std::async(
                std::launch::async,
                [&, worker]() {
                    for (std::size_t col = worker; col < matrix_dim;
                         col += worker_count) {
                        plains[col] = encode_complex_sinc_column_coeffs(
                            level, blocks, matrix_dim, scale, precompute, col,
                            label);
                    }
                }));
        }
        for (auto& future : futures) {
            future.get();
        }
    }

    std::vector<std::uint64_t> flat;
    flat.resize(matrix_dim * word_count);
    for (std::size_t col = 0; col < matrix_dim; ++col) {
        if (plains[col].size() != word_count) {
            throw std::runtime_error("SinC plaintext batch shape mismatch");
        }
        std::copy(
            plains[col].begin(), plains[col].end(),
            flat.begin() + static_cast<std::ptrdiff_t>(col * word_count));
    }
    ckks_matrix::gpu::gpu_forward_seal_ntt_batched_inplace(
        runtime_context.gpu_context(parms_id), flat, matrix_dim);
    for (std::size_t col = 0; col < matrix_dim; ++col) {
        std::copy(
            flat.begin() + static_cast<std::ptrdiff_t>(col * word_count),
            flat.begin() + static_cast<std::ptrdiff_t>((col + 1) * word_count),
            plains[col].begin());
    }
    return plains;
}

void negate_ntt_plain_inplace(
    std::vector<std::uint64_t>& plain_ntt,
    const std::vector<std::uint64_t>& moduli,
    std::size_t ring_degree) {
    if (plain_ntt.size() != moduli.size() * ring_degree) {
        throw std::invalid_argument("SinC NTT plain shape mismatch");
    }
    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
        const std::uint64_t modulus = moduli[tower];
        const std::size_t base = tower * ring_degree;
        for (std::size_t i = 0; i < ring_degree; ++i) {
            const std::uint64_t value = plain_ntt[base + i];
            plain_ntt[base + i] = value == 0 ? 0 : modulus - value;
        }
    }
}

void add_ntt_plain_inplace(
    std::vector<std::uint64_t>& lhs,
    const std::vector<std::uint64_t>& rhs,
    const std::vector<std::uint64_t>& moduli,
    std::size_t ring_degree) {
    if (lhs.size() != rhs.size() ||
        lhs.size() != moduli.size() * ring_degree) {
        throw std::invalid_argument("SinC NTT plain add shape mismatch");
    }
    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
        const std::uint64_t modulus = moduli[tower];
        const std::size_t base = tower * ring_degree;
        for (std::size_t i = 0; i < ring_degree; ++i) {
            lhs[base + i] =
                ckks_matrix::add_mod(lhs[base + i], rhs[base + i], modulus);
        }
    }
}

struct GpuComplexSincEncryption {
    ckks_matrix::GpuPackedRlweCiphertexts columns;
    ConversionProfile profile;
};

GpuComplexSincEncryption encrypt_complex_sinc_matrix_columns_from_mpc_shares_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const std::vector<ComplexMatrix>& p0_blocks,
    const std::vector<ComplexMatrix>& p1_blocks,
    std::size_t matrix_dim,
    long double scale,
    const SincPackingPrecompute& precompute,
    int column_threads) {
    validate_complex_share_batches(p0_blocks, p1_blocks, matrix_dim);
    if (p0_blocks.size() > precompute.slot_count) {
        throw std::invalid_argument(
            "complex SinC packing exceeds local slot capacity");
    }
    (void)column_threads;

    const auto total_start = Clock::now();
    const ckks_matrix::GpuBackendParmsId parms_id =
        runtime_context.first_parms_id();
    const ckks_matrix::GpuCkksLevelInfo level =
        runtime_context.level_info(parms_id);
    const std::size_t ring_degree = level.poly_modulus_degree;
    if (precompute.matrix_dim != matrix_dim ||
        precompute.ring_degree != ring_degree) {
        throw std::invalid_argument("complex SinC precompute mismatch");
    }

    GpuComplexSincEncryption result;
    result.columns.parms_id = parms_id;
    result.columns.scale = static_cast<double>(scale);
    result.columns.ciphertexts.reserve(matrix_dim);
    two_party::TwoPartyRuntime* runtime = two_party::active_runtime();

    const std::vector<std::vector<std::uint64_t>> p0_plain_ntts =
        encode_complex_sinc_columns_ntt_batch(
            runtime_context, parms_id, p0_blocks, matrix_dim, scale,
            precompute, column_threads, "SinC encryption p0");
    const std::vector<std::vector<std::uint64_t>> p1_plain_ntts =
        encode_complex_sinc_columns_ntt_batch(
            runtime_context, parms_id, p1_blocks, matrix_dim, scale,
            precompute, column_threads, "SinC encryption p1");

#if CHAMELEON_ENABLE_PHANTOM
    if (runtime == nullptr &&
        env_enabled_or_default(
            "CHAMELEON_SINC_PHANTOM_BATCH_ENCRYPT_ZERO", true)) {
        if (const auto* phantom_backend =
                phantom_linear_backend_or_null(runtime_context);
            phantom_backend != nullptr) {
            const std::size_t slot_count = ring_degree / 2;
            std::vector<std::vector<std::complex<double>>> zero_slots(
                matrix_dim,
                std::vector<std::complex<double>>(
                    slot_count, std::complex<double>{0.0, 0.0}));
            result.columns = phantom_backend->encrypt_symmetric_slot_batch(
                parms_id, zero_slots, static_cast<double>(scale));
            result.columns.clear_residency();
            if (result.columns.ciphertexts.size() != matrix_dim) {
                throw std::runtime_error(
                    "Phantom batch encrypt-zero column count mismatch");
            }
            const auto& gpu_context = runtime_context.gpu_context(parms_id);
            for (std::size_t col = 0; col < matrix_dim; ++col) {
                std::vector<std::uint64_t> combined_plain_ntt =
                    p0_plain_ntts[col];
                add_ntt_plain_inplace(
                    combined_plain_ntt, p1_plain_ntts[col],
                    level.coeff_moduli, ring_degree);
                auto device_plain = ckks_matrix::gpu::gpu_upload_rns_poly(
                    gpu_context, combined_plain_ntt);
                ckks_matrix::gpu::gpu_add_rns_poly_to_rlwe_c0_inplace(
                    gpu_context, *result.columns.ciphertexts[col],
                    device_plain);
            }
            result.profile.online_comm_bytes +=
                two_party::gpu_bridge_detail::
                    raw_rlwe_batch_wire_bytes_for_moduli(
                        matrix_dim, ring_degree, level.coeff_moduli, 2);
            result.profile.online_ms = elapsed_ms(total_start);
            finish_profile(result.profile);
            return result;
        }
    }
#endif

    if (runtime != nullptr) {
        if (runtime->is_alice()) {
            std::vector<two_party::gpu_bridge_detail::RawRlweCiphertext>
                raw_columns;
            raw_columns.reserve(matrix_dim);
            for (std::size_t col = 0; col < matrix_dim; ++col) {
                const auto online_start = Clock::now();
                std::vector<std::vector<std::uint64_t>> encrypted_components =
                    runtime_context.encrypt_zero_rlwe(
                        parms_id, static_cast<double>(scale));
                two_party::gpu_bridge_detail::add_ntt_plain_to_components_c0(
                    encrypted_components, p0_plain_ntts[col],
                    level.coeff_moduli, ring_degree);

                two_party::gpu_bridge_detail::RawRlweCiphertext raw;
                raw.parms_id = parms_id;
                raw.scale = static_cast<double>(scale);
                raw.degree = ring_degree;
                two_party::gpu_bridge_detail::set_raw_rlwe_ciphertext_moduli(
                    raw, level.coeff_moduli);
                raw.components = std::move(encrypted_components);
                raw_columns.push_back(std::move(raw));
                result.profile.online_ms += elapsed_ms(online_start);
            }
            result.profile.online_comm_bytes +=
                two_party::gpu_bridge_detail::raw_rlwe_batch_wire_bytes(
                    raw_columns);
            two_party::gpu_bridge_detail::send_raw_rlwe_ciphertext_batch(
                *runtime, raw_columns);
            result.profile.online_ms = elapsed_ms(total_start);
            finish_profile(result.profile);
            return result;
        }

        std::vector<two_party::gpu_bridge_detail::RawRlweCiphertext>
            raw_columns =
                two_party::gpu_bridge_detail::recv_raw_rlwe_ciphertext_batch(
                    *runtime);
        if (raw_columns.size() != matrix_dim) {
            throw std::runtime_error(
                "P1 received invalid GPU SinC ciphertext batch count");
        }
        result.profile.online_comm_bytes +=
            two_party::gpu_bridge_detail::raw_rlwe_batch_wire_bytes(
                raw_columns);
        for (std::size_t col = 0; col < matrix_dim; ++col) {
            const auto online_start = Clock::now();
            two_party::gpu_bridge_detail::RawRlweCiphertext& raw =
                raw_columns[col];
            if (raw.parms_id != parms_id ||
                raw.degree != ring_degree ||
                raw.tower_count != level.coeff_moduli.size()) {
                throw std::runtime_error(
                    "P1 received invalid GPU SinC ciphertext column");
            }
            two_party::gpu_bridge_detail::add_ntt_plain_to_components_c0(
                raw.components, p1_plain_ntts[col], level.coeff_moduli,
                ring_degree);
            two_party::gpu_bridge_detail::append_raw_rlwe_to_gpu_packed(
                runtime_context, result.columns, parms_id, raw.scale,
                raw.components);
            result.profile.online_ms += elapsed_ms(online_start);
        }
        result.profile.online_ms = elapsed_ms(total_start);
        finish_profile(result.profile);
        return result;
    }

    for (std::size_t col = 0; col < matrix_dim; ++col) {
        const std::vector<std::uint64_t>& p0_plain_ntt = p0_plain_ntts[col];
        const std::vector<std::uint64_t>& p1_plain_ntt = p1_plain_ntts[col];

        const auto online_start = Clock::now();
        if (runtime && !runtime->is_alice()) {
            two_party::gpu_bridge_detail::RawRlweCiphertext raw =
                two_party::gpu_bridge_detail::recv_raw_rlwe_ciphertext(
                    *runtime);
            if (raw.parms_id != parms_id ||
                raw.degree != ring_degree ||
                raw.tower_count != level.coeff_moduli.size()) {
                throw std::runtime_error(
                    "P1 received invalid GPU SinC ciphertext column");
            }
            two_party::gpu_bridge_detail::add_ntt_plain_to_components_c0(
                raw.components, p1_plain_ntt, level.coeff_moduli,
                ring_degree);
            two_party::gpu_bridge_detail::append_raw_rlwe_to_gpu_packed(
                runtime_context, result.columns, parms_id, raw.scale,
                raw.components);
        } else {
            std::vector<std::vector<std::uint64_t>> encrypted_components =
                runtime_context.encrypt_zero_rlwe(
                    parms_id, static_cast<double>(scale));
            two_party::gpu_bridge_detail::add_ntt_plain_to_components_c0(
                encrypted_components, p0_plain_ntt, level.coeff_moduli,
                ring_degree);

            two_party::gpu_bridge_detail::RawRlweCiphertext raw;
            raw.parms_id = parms_id;
            raw.scale = static_cast<double>(scale);
            raw.degree = ring_degree;
            two_party::gpu_bridge_detail::set_raw_rlwe_ciphertext_moduli(
                raw, level.coeff_moduli);
            raw.components = encrypted_components;
            result.profile.online_comm_bytes +=
                two_party::gpu_bridge_detail::
                    raw_rlwe_batch_wire_bytes_for_moduli(
                        1, ring_degree, level.coeff_moduli, 2);
            if (runtime && runtime->is_alice()) {
                two_party::gpu_bridge_detail::send_raw_rlwe_ciphertext(
                    *runtime, raw);
                result.profile.online_ms += elapsed_ms(online_start);
                continue;
            }

            two_party::gpu_bridge_detail::add_ntt_plain_to_components_c0(
                encrypted_components, p1_plain_ntt, level.coeff_moduli,
                ring_degree);
            two_party::gpu_bridge_detail::append_raw_rlwe_to_gpu_packed(
                runtime_context, result.columns, parms_id,
                static_cast<double>(scale), encrypted_components);
        }
        result.profile.online_ms += elapsed_ms(online_start);
    }

    result.profile.online_ms = elapsed_ms(total_start);
    finish_profile(result.profile);
    return result;
}

struct MpcComplexSincShares {
    std::vector<ComplexMatrix> p0;
    std::vector<ComplexMatrix> p1;
    ConversionProfile profile;
};

MpcComplexSincShares secure_complex_sinc_columns_to_mpc_shares_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuPackedRlweCiphertexts& columns,
    std::size_t matrix_dim,
    std::size_t batch_count,
    const SincPackingPrecompute& precompute,
    std::uint64_t seed) {
    const auto total_start = Clock::now();
    if (precompute.matrix_dim != matrix_dim ||
        batch_count > precompute.slot_count) {
        throw std::invalid_argument(
            "GPU SinC->MPC precompute or batch count mismatch");
    }

    MpcComplexSincShares shares;
    shares.p0.assign(
        batch_count,
        ComplexMatrix(matrix_dim,
                      std::vector<std::complex<double>>(
                          matrix_dim, {0.0, 0.0})));
    shares.p1.assign(
        batch_count,
        ComplexMatrix(matrix_dim,
                      std::vector<std::complex<double>>(
                          matrix_dim, {0.0, 0.0})));

    two_party::TwoPartyRuntime* runtime = two_party::active_runtime();
    if (runtime) {
        if (!runtime->is_alice() &&
            (columns.ciphertexts.empty() ||
             columns.ciphertexts.size() != matrix_dim)) {
            throw std::invalid_argument(
                "P1 GPU complex SinC ciphertext column shape mismatch");
        }
        if (!runtime->is_alice()) {
            for (std::size_t batch = 0; batch < batch_count; ++batch) {
                for (std::size_t row = 0; row < matrix_dim; ++row) {
                    for (std::size_t col = 0; col < matrix_dim; ++col) {
                        shares.p1[batch][row][col] = {
                            sample_mask_share(seed),
                            sample_mask_share(seed)};
                    }
                }
            }
        }

        ckks_matrix::GpuBackendParmsId p1_parms_id{};
        std::size_t p1_ring_degree = 0;
        std::vector<std::uint64_t> p1_moduli;
        double p1_active_scale = columns.scale;
        std::vector<std::vector<std::uint64_t>> neg_p1_plain_ntts;
        if (!runtime->is_alice()) {
            p1_parms_id = columns.parms_id;
            const ckks_matrix::GpuCkksLevelInfo level =
                runtime_context.level_info(p1_parms_id);
            p1_ring_degree = level.poly_modulus_degree;
            p1_moduli = level.coeff_moduli;
            if (p1_moduli.empty()) {
                throw std::invalid_argument(
                    "P1 GPU SinC->MPC saw empty modulus chain");
            }
            if (precompute.ring_degree != p1_ring_degree) {
                throw std::invalid_argument(
                    "P1 GPU SinC->MPC precompute ring mismatch");
            }
            neg_p1_plain_ntts = encode_complex_sinc_columns_ntt_batch(
                runtime_context, p1_parms_id, shares.p1, matrix_dim,
                p1_active_scale, precompute, sinc_to_mpc_column_threads(),
                "SinC-to-MPC mask");
            for (auto& plain_ntt : neg_p1_plain_ntts) {
                negate_ntt_plain_inplace(
                    plain_ntt, p1_moduli, p1_ring_degree);
            }
        }

        if (runtime->is_alice()) {
            std::vector<two_party::gpu_bridge_detail::RawRlweCiphertext>
                masked_columns =
                    two_party::gpu_bridge_detail::recv_raw_rlwe_ciphertext_batch(
                        *runtime);
            if (masked_columns.size() != matrix_dim) {
                throw std::runtime_error(
                    "GPU SinC->MPC received invalid ciphertext batch count");
            }
            shares.profile.online_comm_bytes +=
                two_party::gpu_bridge_detail::raw_rlwe_batch_wire_bytes(
                    masked_columns);
            for (std::size_t col = 0; col < matrix_dim; ++col) {
                two_party::gpu_bridge_detail::RawRlweCiphertext& masked =
                    masked_columns[col];
                const ckks_matrix::GpuCkksLevelInfo level =
                    runtime_context.level_info(masked.parms_id);
                const std::size_t ring_degree = level.poly_modulus_degree;
                const std::vector<std::uint64_t>& moduli =
                    level.coeff_moduli;
                if (moduli.empty()) {
                    throw std::invalid_argument(
                        "GPU SinC->MPC saw empty modulus chain");
                }
                if (precompute.ring_degree != ring_degree ||
                    masked.degree != ring_degree ||
                    masked.tower_count != moduli.size()) {
                    throw std::invalid_argument(
                        "raw GPU SinC->MPC ciphertext shape mismatch");
                }
                const std::vector<std::uint64_t> coeffs =
                    runtime_context.decrypt_rlwe_to_coeffs(
                        masked.parms_id, masked.components, masked.scale);
                const std::uint64_t decode_modulus = moduli.front();
                for (std::size_t row = 0; row < matrix_dim; ++row) {
                    std::vector<double> local_coeffs(
                        precompute.subring_degree, 0.0);
                    for (std::size_t h = 0; h < precompute.subring_degree;
                         ++h) {
                        const std::size_t coeff_index =
                            precompute.coeff_index_map[
                                row * precompute.subring_degree + h];
                        local_coeffs[h] =
                            static_cast<double>(
                                ckks_matrix::centered_from_mod(
                                    coeffs[coeff_index] % decode_modulus,
                                    decode_modulus)) /
                            masked.scale;
                    }
                    const std::vector<std::complex<double>> slots =
                        sinc_complex_slots_decode_with_plan(
                            precompute.dft_plan, local_coeffs);
                    for (std::size_t batch = 0; batch < batch_count; ++batch) {
                        shares.p0[batch][row][col] = slots[batch];
                    }
                }
            }
            shares.profile.online_ms = elapsed_ms(total_start);
            finish_profile(shares.profile);
            return shares;
        }

        std::vector<two_party::gpu_bridge_detail::RawRlweCiphertext>
            masked_columns;
        masked_columns.reserve(matrix_dim);
        for (std::size_t col = 0; col < matrix_dim; ++col) {
            const std::vector<std::uint64_t>& neg_p1_plain_ntt =
                neg_p1_plain_ntts[col];

            two_party::gpu_bridge_detail::RawRlweCiphertext masked;
            masked.parms_id = p1_parms_id;
            masked.scale = p1_active_scale;
            masked.degree = p1_ring_degree;
            two_party::gpu_bridge_detail::set_raw_rlwe_ciphertext_moduli(
                masked, p1_moduli);
            masked.components =
                two_party::gpu_bridge_detail::
                    download_gpu_rlwe_ciphertext_with_c0_ntt_mask(
                        runtime_context, columns, col, neg_p1_plain_ntt);
            masked_columns.push_back(std::move(masked));
        }
        shares.profile.online_comm_bytes +=
            two_party::gpu_bridge_detail::raw_rlwe_batch_wire_bytes(
                masked_columns);
        two_party::gpu_bridge_detail::send_raw_rlwe_ciphertext_batch(
            *runtime, masked_columns);

        shares.profile.online_ms = elapsed_ms(total_start);
        finish_profile(shares.profile);
        return shares;
    }

    if (columns.ciphertexts.empty() ||
        columns.ciphertexts.size() != matrix_dim) {
        throw std::invalid_argument(
            "GPU complex SinC ciphertext column shape mismatch");
    }
    const ckks_matrix::GpuBackendParmsId parms_id = columns.parms_id;
    const ckks_matrix::GpuCkksLevelInfo level =
        runtime_context.level_info(parms_id);
    const std::size_t ring_degree = level.poly_modulus_degree;
    const std::vector<std::uint64_t>& moduli = level.coeff_moduli;
    if (moduli.empty()) {
        throw std::invalid_argument("GPU SinC->MPC saw empty modulus chain");
    }
    if (precompute.ring_degree != ring_degree) {
        throw std::invalid_argument(
            "GPU SinC->MPC precompute ring mismatch");
    }

    for (std::size_t batch = 0; batch < batch_count; ++batch) {
        for (std::size_t row = 0; row < matrix_dim; ++row) {
            for (std::size_t col = 0; col < matrix_dim; ++col) {
                shares.p1[batch][row][col] = {
                    sample_mask_share(seed), sample_mask_share(seed)};
            }
        }
    }

    const double active_scale = columns.scale;
    std::vector<std::vector<std::uint64_t>> neg_p1_plain_ntts =
        encode_complex_sinc_columns_ntt_batch(
            runtime_context, parms_id, shares.p1, matrix_dim, active_scale,
            precompute, sinc_to_mpc_column_threads(), "SinC-to-MPC mask");
    for (auto& plain_ntt : neg_p1_plain_ntts) {
        negate_ntt_plain_inplace(plain_ntt, moduli, ring_degree);
    }

    for (std::size_t col = 0; col < matrix_dim; ++col) {
        const std::vector<std::uint64_t>& neg_p1_plain_ntt =
            neg_p1_plain_ntts[col];

        two_party::gpu_bridge_detail::RawRlweCiphertext masked;
        masked.parms_id = parms_id;
        masked.scale = active_scale;
        masked.degree = ring_degree;
        two_party::gpu_bridge_detail::set_raw_rlwe_ciphertext_moduli(
            masked, moduli);
        masked.components =
            two_party::gpu_bridge_detail::
                download_gpu_rlwe_ciphertext_with_c0_ntt_mask(
                    runtime_context, columns, col, neg_p1_plain_ntt);
        shares.profile.online_comm_bytes +=
            two_party::gpu_bridge_detail::
                raw_rlwe_batch_wire_bytes_for_moduli(
                    1, ring_degree, moduli, 2);

        const std::vector<std::uint64_t> coeffs =
            runtime_context.decrypt_rlwe_to_coeffs(
                parms_id, masked.components, active_scale);
        const std::uint64_t decode_modulus = moduli.front();
        for (std::size_t row = 0; row < matrix_dim; ++row) {
            std::vector<double> local_coeffs(
                precompute.subring_degree, 0.0);
            for (std::size_t h = 0; h < precompute.subring_degree; ++h) {
                const std::size_t coeff_index =
                    precompute.coeff_index_map[
                        row * precompute.subring_degree + h];
                local_coeffs[h] =
                    static_cast<double>(ckks_matrix::centered_from_mod(
                        coeffs[coeff_index] % decode_modulus,
                        decode_modulus)) /
                    active_scale;
            }
            const std::vector<std::complex<double>> slots =
                sinc_complex_slots_decode_with_plan(
                    precompute.dft_plan, local_coeffs);
            for (std::size_t batch = 0; batch < batch_count; ++batch) {
                shares.p0[batch][row][col] = slots[batch];
            }
        }
    }

    shares.profile.online_ms = elapsed_ms(total_start);
    finish_profile(shares.profile);
    return shares;
}

void append_gpu_sinc_columns(
    ckks_matrix::GpuPackedRlweCiphertexts& dst,
    ckks_matrix::GpuPackedRlweCiphertexts&& src) {
    if (src.ciphertexts.empty()) {
        return;
    }
    if (dst.ciphertexts.empty()) {
        dst.parms_id = src.parms_id;
        dst.scale = src.scale;
    } else if (dst.parms_id != src.parms_id || dst.scale != src.scale) {
        throw std::invalid_argument("GPU SinC column batch metadata mismatch");
    }
    dst.ciphertexts.reserve(dst.ciphertexts.size() + src.ciphertexts.size());
    std::move(src.ciphertexts.begin(), src.ciphertexts.end(),
              std::back_inserter(dst.ciphertexts));
}

struct KqBlockTilingIndex {
    std::size_t head = 0;
    std::size_t row_block = 0;
    std::size_t col_block = 0;
};

std::size_t real_block_count(const LinearScoreConfig& config) {
    const std::size_t token_blocks = token_block_count(config);
    return config.num_heads * token_blocks * token_blocks;
}

std::size_t real_block_index(const LinearScoreConfig& config,
                             std::size_t head,
                             std::size_t row_block,
                             std::size_t col_block) {
    const std::size_t token_blocks = token_block_count(config);
    return (head * token_blocks + row_block) * token_blocks + col_block;
}

std::vector<KqBlockTilingIndex> make_kq_block_tiling_indices(
    const LinearScoreConfig& config) {
    const std::size_t token_blocks = token_block_count(config);
    std::vector<KqBlockTilingIndex> indices;
    indices.reserve(real_block_count(config));
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t row_block = 0; row_block < token_blocks;
             ++row_block) {
            for (std::size_t col_block = 0; col_block < token_blocks;
                 ++col_block) {
                indices.push_back({head, row_block, col_block});
            }
        }
    }
    return indices;
}

void make_kq_block_batches(const HostMatrix& q_transposed,
                           const HostMatrix& k_transposed,
                           const LinearScoreConfig& config,
                           std::vector<HostMatrix>& left_blocks,
                           std::vector<HostMatrix>& right_blocks) {
    const std::vector<KqBlockTilingIndex> indices =
        make_kq_block_tiling_indices(config);
    left_blocks.clear();
    right_blocks.clear();
    left_blocks.reserve(indices.size());
    right_blocks.reserve(indices.size());
    for (const KqBlockTilingIndex& index : indices) {
        const std::size_t head_base = index.head * config.head_dim;
        HostMatrix left(
            config.block_dim,
            std::vector<double>(config.block_dim, 0.0));
        HostMatrix right(
            config.block_dim,
            std::vector<double>(config.block_dim, 0.0));
        for (std::size_t i = 0; i < config.block_dim; ++i) {
            const std::size_t key_token =
                index.row_block * config.block_dim + i;
            for (std::size_t h = 0; h < config.block_dim; ++h) {
                left[i][h] = k_transposed[head_base + h][key_token];
            }
        }
        for (std::size_t h = 0; h < config.block_dim; ++h) {
            for (std::size_t j = 0; j < config.block_dim; ++j) {
                const std::size_t query_token =
                    index.col_block * config.block_dim + j;
                right[h][j] = q_transposed[head_base + h][query_token];
            }
        }
        left_blocks.push_back(std::move(left));
        right_blocks.push_back(std::move(right));
    }
}

ComplexMatrix combine_real_imag_blocks(const HostMatrix& real_block,
                                       const HostMatrix& imag_block,
                                       std::size_t matrix_dim) {
    validate_matrix_shape(real_block, matrix_dim, matrix_dim,
                          "complex real block");
    validate_matrix_shape(imag_block, matrix_dim, matrix_dim,
                          "complex imag block");
    ComplexMatrix result(
        matrix_dim,
        std::vector<std::complex<double>>(matrix_dim, {0.0, 0.0}));
    for (std::size_t row = 0; row < matrix_dim; ++row) {
        for (std::size_t col = 0; col < matrix_dim; ++col) {
            result[row][col] = {real_block[row][col], imag_block[row][col]};
        }
    }
    return result;
}

ComplexMatrix real_block_to_complex(const HostMatrix& real_block,
                                    std::size_t matrix_dim) {
    validate_matrix_shape(real_block, matrix_dim, matrix_dim,
                          "complex source block");
    ComplexMatrix result(
        matrix_dim,
        std::vector<std::complex<double>>(matrix_dim, {0.0, 0.0}));
    for (std::size_t row = 0; row < matrix_dim; ++row) {
        for (std::size_t col = 0; col < matrix_dim; ++col) {
            result[row][col] = {real_block[row][col], 0.0};
        }
    }
    return result;
}

ComplexMatrix transpose_complex_matrix(const ComplexMatrix& matrix) {
    const std::size_t rows = complex_row_count(matrix);
    const std::size_t cols = complex_col_count(matrix);
    ComplexMatrix result(
        cols, std::vector<std::complex<double>>(rows, {0.0, 0.0}));
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            result[col][row] = matrix[row][col];
        }
    }
    return result;
}

std::vector<ComplexMatrix> transpose_complex_block_batch(
    const std::vector<ComplexMatrix>& blocks) {
    std::vector<ComplexMatrix> result;
    result.reserve(blocks.size());
    for (const ComplexMatrix& block : blocks) {
        result.push_back(transpose_complex_matrix(block));
    }
    return result;
}

void make_kq_complex_block_batches(
    const std::vector<HostMatrix>& left_blocks,
    const std::vector<HostMatrix>& right_blocks,
    const LinearScoreConfig& config,
    std::vector<ComplexMatrix>& left_complex,
    std::vector<ComplexMatrix>& right_complex) {
    if (left_blocks.size() != real_block_count(config) ||
        right_blocks.size() != real_block_count(config)) {
        throw std::invalid_argument("QK real block count mismatch");
    }
    const std::size_t token_blocks = token_block_count(config);
    left_complex.clear();
    right_complex.clear();
    left_complex.reserve(complex_block_count(config));
    right_complex.reserve(complex_block_count(config));
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t row_pair = 0;
             row_pair < (token_blocks + 1) / 2; ++row_pair) {
            const std::size_t row_even = 2 * row_pair;
            const std::size_t row_odd = row_even + 1;
            for (std::size_t col_block = 0; col_block < token_blocks;
                 ++col_block) {
                const std::size_t even_index =
                    real_block_index(config, head, row_even, col_block);
                const HostMatrix zero_block(
                    config.block_dim,
                    std::vector<double>(config.block_dim, 0.0));
                const HostMatrix& imag_block =
                    row_odd < token_blocks
                        ? left_blocks[real_block_index(
                              config, head, row_odd, col_block)]
                        : zero_block;
                left_complex.push_back(combine_real_imag_blocks(
                    left_blocks[even_index], imag_block, config.block_dim));
                right_complex.push_back(real_block_to_complex(
                    right_blocks[even_index], config.block_dim));
            }
        }
    }
}

std::vector<HostMatrix> split_kq_complex_products(
    const std::vector<ComplexMatrix>& complex_blocks,
    const LinearScoreConfig& config) {
    if (complex_blocks.size() != complex_block_count(config)) {
        throw std::invalid_argument("QK complex product count mismatch");
    }
    const std::size_t token_blocks = token_block_count(config);
    std::vector<HostMatrix> real_blocks(
        real_block_count(config),
        HostMatrix(config.block_dim,
                   std::vector<double>(config.block_dim, 0.0)));
    std::size_t complex_index = 0;
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t row_pair = 0;
             row_pair < (token_blocks + 1) / 2; ++row_pair) {
            const std::size_t row_even = 2 * row_pair;
            const std::size_t row_odd = row_even + 1;
            for (std::size_t col_block = 0; col_block < token_blocks;
                 ++col_block) {
                const ComplexMatrix& src = complex_blocks[complex_index++];
                validate_complex_matrix_shape(
                    src, config.block_dim, config.block_dim,
                    "QK complex product block");
                HostMatrix& even_dst =
                    real_blocks[real_block_index(
                        config, head, row_even, col_block)];
                HostMatrix* odd_dst =
                    row_odd < token_blocks
                        ? &real_blocks[real_block_index(
                              config, head, row_odd, col_block)]
                        : nullptr;
                for (std::size_t row = 0; row < config.block_dim; ++row) {
                    for (std::size_t col = 0; col < config.block_dim;
                         ++col) {
                        even_dst[row][col] = src[row][col].real();
                        if (odd_dst) {
                            (*odd_dst)[row][col] = src[row][col].imag();
                        }
                    }
                }
            }
        }
    }
    return real_blocks;
}

std::vector<HostMatrix> reassemble_scores(
    const std::vector<HostMatrix>& blocks,
    const LinearScoreConfig& config) {
    if (blocks.size() != real_block_count(config)) {
        throw std::invalid_argument("QK score reassemble block count mismatch");
    }
    const std::size_t token_blocks = token_block_count(config);
    std::vector<HostMatrix> scores(
        config.num_heads,
        HostMatrix(config.sequence_length,
                   std::vector<double>(config.sequence_length, 0.0)));
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        for (std::size_t row_block = 0; row_block < token_blocks;
             ++row_block) {
            for (std::size_t col_block = 0; col_block < token_blocks;
                 ++col_block) {
                const HostMatrix& src =
                    blocks[real_block_index(
                        config, head, row_block, col_block)];
                for (std::size_t row = 0; row < config.block_dim; ++row) {
                    for (std::size_t col = 0; col < config.block_dim;
                         ++col) {
                        scores[head][row_block * config.block_dim + row]
                                    [col_block * config.block_dim + col] =
                            src[row][col];
                    }
                }
            }
        }
    }
    return scores;
}

std::vector<ComplexMatrix> slice_complex_blocks(
    const std::vector<ComplexMatrix>& blocks,
    std::size_t offset,
    std::size_t count) {
    if (offset + count > blocks.size()) {
        throw std::invalid_argument("complex block slice out of range");
    }
    return std::vector<ComplexMatrix>(
        blocks.begin() + static_cast<std::ptrdiff_t>(offset),
        blocks.begin() + static_cast<std::ptrdiff_t>(offset + count));
}

std::uint64_t inverse_mod_u64(std::uint64_t value, std::uint64_t modulus) {
    if (modulus == 0) {
        throw std::invalid_argument("cannot invert modulo zero");
    }
    __int128 t = 0;
    __int128 new_t = 1;
    __int128 r = static_cast<__int128>(modulus);
    __int128 new_r = static_cast<__int128>(value % modulus);
    while (new_r != 0) {
        const __int128 quotient = r / new_r;
        const __int128 next_t = t - quotient * new_t;
        t = new_t;
        new_t = next_t;
        const __int128 next_r = r - quotient * new_r;
        r = new_r;
        new_r = next_r;
    }
    if (r != 1) {
        throw std::invalid_argument("value is not invertible modulo modulus");
    }
    if (t < 0) {
        t += static_cast<__int128>(modulus);
    }
    return static_cast<std::uint64_t>(t);
}

std::uint32_t reverse_bits_u32(std::uint32_t value, int bit_count) {
    std::uint32_t result = 0;
    for (int i = 0; i < bit_count; ++i) {
        result <<= 1U;
        result |= value & 1U;
        value >>= 1U;
    }
    return result;
}

int log2_power_of_two_checked(std::size_t value) {
    if (!is_power_of_two(value)) {
        throw std::invalid_argument("value must be a power of two");
    }
    int power = 0;
    while ((std::size_t{1} << power) < value) {
        ++power;
    }
    return power;
}

std::size_t signed_exponent(std::size_t exponent,
                            int sign,
                            std::size_t ring_degree) {
    const std::size_t modulus = 2 * ring_degree;
    const std::size_t reduced = exponent % modulus;
    if (sign >= 0 || reduced == 0) {
        return reduced;
    }
    return modulus - reduced;
}

std::vector<std::uint64_t> make_galois_ntt_permutation_table(
    std::size_t degree,
    std::uint32_t galois_elt) {
    if ((galois_elt & 1U) == 0) {
        throw std::invalid_argument("Galois element is not valid");
    }
    const int degree_power = log2_power_of_two_checked(degree);
    if (static_cast<std::uint64_t>(galois_elt) >=
        (std::uint64_t{2} << degree_power)) {
        throw std::invalid_argument("Galois element is not valid for degree");
    }

    std::vector<std::uint64_t> table(degree);
    const std::uint32_t degree_minus_one =
        static_cast<std::uint32_t>(degree - 1);
    for (std::size_t i = degree; i < (degree << 1U); ++i) {
        const std::uint32_t reversed = reverse_bits_u32(
            static_cast<std::uint32_t>(i), degree_power + 1);
        std::uint64_t index_raw =
            (static_cast<std::uint64_t>(galois_elt) *
             static_cast<std::uint64_t>(reversed)) >>
            1U;
        index_raw &= degree_minus_one;
        table[i - degree] = reverse_bits_u32(
            static_cast<std::uint32_t>(index_raw), degree_power);
    }
    return table;
}

const ckks_matrix::gpu::GpuDeviceUint64Buffer& device_galois_table(
    std::size_t degree,
    std::uint32_t galois_elt) {
    static std::mutex cache_mutex;
    static std::map<std::pair<std::size_t, std::uint32_t>,
                    std::shared_ptr<ckks_matrix::gpu::GpuDeviceUint64Buffer>>
        cache;

    const auto key = std::make_pair(degree, galois_elt);
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto found = cache.find(key);
    if (found != cache.end()) {
        return *found->second;
    }
    auto host_table = make_galois_ntt_permutation_table(degree, galois_elt);
    auto device_table =
        std::make_shared<ckks_matrix::gpu::GpuDeviceUint64Buffer>(
            ckks_matrix::gpu::gpu_upload_u64_buffer(host_table));
    const auto inserted = cache.emplace(key, std::move(device_table));
    return *inserted.first->second;
}

struct NoSealGpuRkMatrix {
    std::size_t dim = 0;
    std::size_t subring_degree = 0;
    ckks_matrix::GpuBackendParmsId parms_id{};
    std::vector<ckks_matrix::gpu::GpuDeviceUint64Buffer> towers;
};

void validate_no_seal_gpu_rk_shape(const NoSealGpuRkMatrix& matrix) {
    if (matrix.dim == 0 || matrix.subring_degree == 0 ||
        matrix.towers.empty()) {
        throw std::invalid_argument("device RK matrix is empty");
    }
    const std::size_t expected =
        matrix.dim * matrix.dim * matrix.subring_degree;
    for (const auto& tower : matrix.towers) {
        if (tower.word_count() != expected) {
            throw std::invalid_argument(
                "device RK matrix tower shape mismatch");
        }
    }
}

void validate_no_seal_gpu_rk_pair(const NoSealGpuRkMatrix& lhs,
                                  const NoSealGpuRkMatrix& rhs) {
    validate_no_seal_gpu_rk_shape(lhs);
    validate_no_seal_gpu_rk_shape(rhs);
    if (lhs.dim != rhs.dim ||
        lhs.subring_degree != rhs.subring_degree ||
        lhs.parms_id != rhs.parms_id ||
        lhs.towers.size() != rhs.towers.size()) {
        throw std::invalid_argument("device RK matrix shape mismatch");
    }
}

void validate_no_seal_gpu_packed_rlwe_columns(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& columns,
    std::size_t dim,
    std::size_t component) {
    if (!is_power_of_two(dim) || columns.ciphertexts.size() != dim) {
        throw std::invalid_argument(
            "GPU batch CCMM expects dim power-of-two columns");
    }
    if (columns.ciphertexts.empty()) {
        throw std::invalid_argument("empty GPU ciphertext matrix");
    }
    if (component >= 2) {
        throw std::invalid_argument("GPU RK component must be 0 or 1");
    }
    const ckks_matrix::GpuCkksLevelInfo level =
        backend.level_info(columns.parms_id);
    if (level.poly_modulus_degree % dim != 0) {
        throw std::invalid_argument("matrix dim must divide ring degree");
    }
    for (const auto& ciphertext : columns.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument(
                "GPU ciphertext matrix has an empty column");
        }
        if (ciphertext->component_count() <= component ||
            ciphertext->poly_modulus_degree() !=
                level.poly_modulus_degree ||
            ciphertext->tower_count() != level.coeff_moduli.size()) {
            throw std::invalid_argument(
                "GPU ciphertext column shape mismatch");
        }
    }
}

NoSealGpuRkMatrix component_to_no_seal_gpu_rk_matrix(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& columns,
    std::size_t dim,
    std::size_t component) {
    validate_no_seal_gpu_packed_rlwe_columns(
        backend, columns, dim, component);
    const ckks_matrix::GpuCkksLevelInfo level =
        backend.level_info(columns.parms_id);
    const std::size_t ring_degree = level.poly_modulus_degree;
    const std::size_t tower_count = level.coeff_moduli.size();
    const std::size_t subring_degree = ring_degree / dim;
    const auto& gpu_context = backend.gpu_context(columns.parms_id);

    std::vector<std::unique_ptr<ckks_matrix::gpu::GpuDeviceRlweCiphertext>>
        owned_coeff_columns;
    owned_coeff_columns.reserve(dim);
    std::vector<const ckks_matrix::gpu::GpuDeviceRlweCiphertext*>
        coeff_columns(dim, nullptr);
    for (std::size_t col = 0; col < dim; ++col) {
        const auto& ciphertext = *columns.ciphertexts[col];
        if (ciphertext.is_ntt_form) {
            auto coeff_ciphertext =
                std::make_unique<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                    ckks_matrix::gpu::gpu_clone_rlwe_ciphertext(ciphertext));
            ckks_matrix::gpu::gpu_inverse_seal_ntt_inplace(
                gpu_context, *coeff_ciphertext);
            coeff_columns[col] = coeff_ciphertext.get();
            owned_coeff_columns.push_back(std::move(coeff_ciphertext));
        } else {
            coeff_columns[col] = &ciphertext;
        }
    }

    NoSealGpuRkMatrix result;
    result.dim = dim;
    result.subring_degree = subring_degree;
    result.parms_id = columns.parms_id;
    const std::size_t tower_words = dim * dim * subring_degree;
    result.towers.reserve(tower_count);
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        result.towers.emplace_back(tower_words);
    }
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        for (std::size_t col = 0; col < dim; ++col) {
            ckks_matrix::gpu::gpu_copy_rlwe_component_to_rk_matrix_column(
                *coeff_columns[col], result.towers[tower], component, tower,
                dim, subring_degree, col);
        }
    }
    return result;
}

ckks_matrix::GpuPackedRlweCiphertexts make_empty_no_seal_gpu_rlwe_like(
    const ckks_matrix::GpuPackedRlweCiphertexts& input,
    std::size_t count) {
    ckks_matrix::GpuPackedRlweCiphertexts output;
    output.parms_id = input.parms_id;
    output.scale = input.scale;
    output.ciphertexts.reserve(count);
    return output;
}

ckks_matrix::GpuPackedRlweCiphertexts clone_no_seal_gpu_rlwe_ciphertext_range(
    const ckks_matrix::GpuPackedRlweCiphertexts& input,
    std::size_t begin,
    std::size_t step,
    std::size_t count) {
    ckks_matrix::GpuPackedRlweCiphertexts output =
        make_empty_no_seal_gpu_rlwe_like(input, count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t index = begin + i * step;
        if (index >= input.ciphertexts.size() || !input.ciphertexts[index]) {
            throw std::out_of_range(
                "GPU RLWE range selection out of range");
        }
        output.ciphertexts.push_back(
            std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                ckks_matrix::gpu::gpu_clone_rlwe_ciphertext(
                    *input.ciphertexts[index])));
    }
    return output;
}

ckks_matrix::GpuPackedRlweCiphertexts clone_no_seal_gpu_rlwe_ciphertexts(
    const ckks_matrix::GpuPackedRlweCiphertexts& input) {
    return clone_no_seal_gpu_rlwe_ciphertext_range(
        input, 0, 1, input.ciphertexts.size());
}

ckks_matrix::GpuPackedRlweCiphertexts select_no_seal_gpu_rlwe_ciphertext(
    const ckks_matrix::GpuPackedRlweCiphertexts& input,
    std::size_t index) {
    return clone_no_seal_gpu_rlwe_ciphertext_range(input, index, 1, 1);
}

void ensure_no_seal_gpu_rlwe_coeff_form(
    const ckks_matrix::GpuCkksBackend& backend,
    ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts) {
    const auto& gpu_context = backend.gpu_context(ciphertexts.parms_id);
    for (auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument(
                "GPU RLWE coeff conversion saw an empty ciphertext");
        }
        ckks_matrix::gpu::gpu_inverse_seal_ntt_inplace(
            gpu_context, *ciphertext);
    }
}

void ensure_no_seal_gpu_rlwe_ntt_form(
    const ckks_matrix::GpuCkksBackend& backend,
    ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts) {
    const auto& gpu_context = backend.gpu_context(ciphertexts.parms_id);
    for (auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument(
                "GPU RLWE NTT conversion saw an empty ciphertext");
        }
        ckks_matrix::gpu::gpu_forward_seal_ntt_inplace(
            gpu_context, *ciphertext);
    }
}

void multiply_monomial_inplace_gpu(
    const ckks_matrix::GpuCkksBackend& backend,
    ckks_matrix::GpuBackendParmsId parms_id,
    ckks_matrix::gpu::GpuDeviceRlweCiphertext& ciphertext,
    std::size_t exponent) {
    const ckks_matrix::GpuCkksLevelInfo level = backend.level_info(parms_id);
    const std::size_t ring_degree = level.poly_modulus_degree;
    const std::size_t exp_mod = exponent % (2 * ring_degree);
    const bool exponent_negates = exp_mod >= ring_degree;
    const std::size_t shift = exp_mod % ring_degree;
    const auto& gpu_context = backend.gpu_context(parms_id);
    if (shift != 0) {
        ckks_matrix::gpu::gpu_negacyclic_shift_rlwe_ciphertext_inplace(
            gpu_context, ciphertext, shift);
    }
    if (exponent_negates) {
        ckks_matrix::gpu::gpu_negate_rlwe_ciphertext_inplace(
            gpu_context, ciphertext);
    }
}

void multiply_monomial_inplace_gpu(
    const ckks_matrix::GpuCkksBackend& backend,
    ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t index,
    std::size_t exponent) {
    if (index >= ciphertexts.ciphertexts.size() ||
        !ciphertexts.ciphertexts[index]) {
        throw std::out_of_range("GPU RLWE monomial index out of range");
    }
    multiply_monomial_inplace_gpu(
        backend, ciphertexts.parms_id, *ciphertexts.ciphertexts[index],
        exponent);
}

void multiply_inverse_inplace_gpu(
    const ckks_matrix::GpuCkksBackend& backend,
    ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    std::uint64_t denominator) {
    const ckks_matrix::GpuCkksLevelInfo level =
        backend.level_info(ciphertexts.parms_id);
    std::vector<std::uint64_t> factors;
    factors.reserve(level.coeff_moduli.size());
    for (const std::uint64_t modulus : level.coeff_moduli) {
        factors.push_back(inverse_mod_u64(denominator, modulus));
    }
    const auto& gpu_context = backend.gpu_context(ciphertexts.parms_id);
    for (auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument(
                "GPU RLWE inverse multiply saw an empty ciphertext");
        }
        ckks_matrix::gpu::gpu_multiply_rlwe_ciphertext_by_tower_scalars_inplace(
            gpu_context, *ciphertext, factors);
    }
}

void negate_no_seal_gpu_rlwe_ciphertexts_inplace(
    const ckks_matrix::GpuCkksBackend& backend,
    ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts) {
    const auto& gpu_context = backend.gpu_context(ciphertexts.parms_id);
    for (auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument(
                "GPU RLWE negate saw an empty ciphertext");
        }
        ckks_matrix::gpu::gpu_negate_rlwe_ciphertext_inplace(
            gpu_context, *ciphertext);
    }
}

ckks_matrix::GpuPackedRlweCiphertexts add_no_seal_gpu_rlwe_ciphertexts(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& lhs,
    const ckks_matrix::GpuPackedRlweCiphertexts& rhs) {
#if CHAMELEON_ENABLE_PHANTOM
    if (const auto* phantom_backend = phantom_linear_backend_or_null(backend)) {
        return phantom_backend->add_ciphertexts(lhs, rhs);
    }
#endif
    if (lhs.parms_id != rhs.parms_id ||
        lhs.ciphertexts.size() != rhs.ciphertexts.size()) {
        throw std::invalid_argument("GPU RLWE add metadata mismatch");
    }
    ckks_matrix::GpuPackedRlweCiphertexts output =
        clone_no_seal_gpu_rlwe_ciphertexts(lhs);
    const auto& gpu_context = backend.gpu_context(lhs.parms_id);
    for (std::size_t i = 0; i < output.ciphertexts.size(); ++i) {
        if (!output.ciphertexts[i] || !rhs.ciphertexts[i]) {
            throw std::invalid_argument(
                "GPU RLWE add saw an empty ciphertext");
        }
        ckks_matrix::gpu::gpu_add_rlwe_ciphertext_inplace(
            gpu_context, *output.ciphertexts[i], *rhs.ciphertexts[i]);
    }
    output.scale = lhs.scale;
    return output;
}

ckks_matrix::GpuPackedRlweCiphertexts sub_no_seal_gpu_rlwe_ciphertexts(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& lhs,
    const ckks_matrix::GpuPackedRlweCiphertexts& rhs) {
    ckks_matrix::GpuPackedRlweCiphertexts neg_rhs =
        clone_no_seal_gpu_rlwe_ciphertexts(rhs);
    negate_no_seal_gpu_rlwe_ciphertexts_inplace(backend, neg_rhs);
    return add_no_seal_gpu_rlwe_ciphertexts(backend, lhs, neg_rhs);
}

	ckks_matrix::GpuPackedRlweCiphertexts tweak_subring_coeff_gpu_recursive(
	    const ckks_matrix::GpuCkksBackend& backend,
	    const ckks_matrix::GpuPackedRlweCiphertexts& input,
	    std::size_t subring_degree,
    int sign) {
    const std::size_t dim = input.ciphertexts.size();
    if (dim == 0 || !is_power_of_two(dim)) {
        throw std::invalid_argument(
            "GPU TWEAK subring input count must be power of two");
    }
    if (dim == 1) {
        return clone_no_seal_gpu_rlwe_ciphertexts(input);
    }
    const ckks_matrix::GpuCkksLevelInfo level =
        backend.level_info(input.parms_id);
    const std::size_t ring_degree = level.poly_modulus_degree;

	    ckks_matrix::GpuPackedRlweCiphertexts even =
	        clone_no_seal_gpu_rlwe_ciphertext_range(input, 0, 2, dim / 2);
	    ckks_matrix::GpuPackedRlweCiphertexts odd =
	        clone_no_seal_gpu_rlwe_ciphertext_range(input, 1, 2, dim / 2);
	    ckks_matrix::GpuPackedRlweCiphertexts even_aux =
	        tweak_subring_coeff_gpu_recursive(
	            backend, even, 2 * subring_degree, sign);
	    ckks_matrix::GpuPackedRlweCiphertexts odd_aux =
	        tweak_subring_coeff_gpu_recursive(
	            backend, odd, 2 * subring_degree, sign);

    ckks_matrix::GpuPackedRlweCiphertexts output =
        make_empty_no_seal_gpu_rlwe_like(input, dim);
    output.ciphertexts.resize(dim);
    for (std::size_t j = 0; j < dim / 2; ++j) {
        ckks_matrix::GpuPackedRlweCiphertexts even_term =
            select_no_seal_gpu_rlwe_ciphertext(even_aux, j);
        ckks_matrix::GpuPackedRlweCiphertexts odd_term =
            select_no_seal_gpu_rlwe_ciphertext(odd_aux, j);
        multiply_monomial_inplace_gpu(
            backend, odd_term, 0,
            signed_exponent(2 * subring_degree * j, sign, ring_degree));
        ckks_matrix::GpuPackedRlweCiphertexts sum =
            add_no_seal_gpu_rlwe_ciphertexts(backend, even_term, odd_term);
        ckks_matrix::GpuPackedRlweCiphertexts diff =
            sub_no_seal_gpu_rlwe_ciphertexts(backend, even_term, odd_term);
        output.ciphertexts[j] = std::move(sum.ciphertexts.front());
        output.ciphertexts[j + dim / 2] =
            std::move(diff.ciphertexts.front());
	    }
	    return output;
	}

	ckks_matrix::GpuPackedRlweCiphertexts tweak_subring_coeff_gpu_iterative(
	    const ckks_matrix::GpuCkksBackend& backend,
	    const ckks_matrix::GpuPackedRlweCiphertexts& input,
	    std::size_t subring_degree,
	    int sign) {
	    const std::size_t dim = input.ciphertexts.size();
	    if (dim == 0 || !is_power_of_two(dim)) {
	        throw std::invalid_argument(
	            "GPU TWEAK subring input count must be power of two");
	    }
	    if (dim == 1) {
	        return clone_no_seal_gpu_rlwe_ciphertexts(input);
	    }
	    const ckks_matrix::GpuCkksLevelInfo level =
	        backend.level_info(input.parms_id);
	    const std::size_t ring_degree = level.poly_modulus_degree;
	    const int log_dim = log2_power_of_two_checked(dim);
	    const auto& gpu_context = backend.gpu_context(input.parms_id);

	    ckks_matrix::GpuPackedRlweCiphertexts data =
	        make_empty_no_seal_gpu_rlwe_like(input, dim);
	    data.ciphertexts.resize(dim);
	    for (std::size_t i = 0; i < dim; ++i) {
	        if (!input.ciphertexts[i]) {
	            throw std::invalid_argument(
	                "GPU TWEAK iterative input has an empty ciphertext");
	        }
	        const std::size_t reversed =
	            reverse_bits_u32(static_cast<std::uint32_t>(i), log_dim);
	        data.ciphertexts[reversed] =
	            std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
	                ckks_matrix::gpu::gpu_clone_rlwe_ciphertext(
	                    *input.ciphertexts[i]));
	    }

	    for (std::size_t len = 2; len <= dim; len <<= 1U) {
	        const std::size_t half = len / 2;
	        const std::size_t stage_subring = subring_degree * (dim / len);
	        for (std::size_t base = 0; base < dim; base += len) {
	            for (std::size_t j = 0; j < half; ++j) {
	                auto& even_ptr = data.ciphertexts[base + j];
	                auto& odd_ptr = data.ciphertexts[base + half + j];
	                if (!even_ptr || !odd_ptr) {
	                    throw std::invalid_argument(
	                        "GPU TWEAK iterative saw an empty butterfly input");
	                }
	                const std::size_t exponent = signed_exponent(
	                    2 * stage_subring * j, sign, ring_degree);
	                ckks_matrix::gpu::
	                    gpu_tweak_subring_butterfly_rlwe_coeff_inplace(
	                        gpu_context, *even_ptr, *odd_ptr, exponent);
	            }
	        }
	    }
	    return data;
	}

	ckks_matrix::GpuPackedRlweCiphertexts tweak_subring_coeff_gpu(
	    const ckks_matrix::GpuCkksBackend& backend,
	    const ckks_matrix::GpuPackedRlweCiphertexts& input,
	    std::size_t subring_degree,
	    int sign) {
	    if (!env_enabled_or_default("CHAMELEON_CMT_ITERATIVE_TWEAK", true)) {
	        return tweak_subring_coeff_gpu_recursive(
	            backend, input, subring_degree, sign);
	    }
	    return tweak_subring_coeff_gpu_iterative(
	        backend, input, subring_degree, sign);
	}

NoSealGpuRkMatrix transpose_gpu_rk_matrix(
    const NoSealGpuRkMatrix& input) {
    validate_no_seal_gpu_rk_shape(input);
    NoSealGpuRkMatrix result;
    result.dim = input.dim;
    result.subring_degree = input.subring_degree;
    result.parms_id = input.parms_id;
    result.towers.reserve(input.towers.size());
    for (const auto& tower : input.towers) {
        result.towers.push_back(
            ckks_matrix::gpu::gpu_transpose_rk_matrix_tower(
                tower, input.dim, input.subring_degree));
    }
    return result;
}

NoSealGpuRkMatrix add_gpu_rk_matrix(
    const ckks_matrix::GpuCkksBackend& backend,
    const NoSealGpuRkMatrix& lhs,
    const NoSealGpuRkMatrix& rhs) {
    validate_no_seal_gpu_rk_pair(lhs, rhs);
    const ckks_matrix::GpuCkksLevelInfo level = backend.level_info(lhs.parms_id);
    if (lhs.towers.size() != level.coeff_moduli.size()) {
        throw std::invalid_argument("device RK matrix tower count mismatch");
    }
    NoSealGpuRkMatrix result;
    result.dim = lhs.dim;
    result.subring_degree = lhs.subring_degree;
    result.parms_id = lhs.parms_id;
    result.towers.reserve(lhs.towers.size());
    for (std::size_t tower = 0; tower < lhs.towers.size(); ++tower) {
        result.towers.push_back(
            ckks_matrix::gpu::gpu_add_u64_buffers_mod(
                lhs.towers[tower], rhs.towers[tower],
                level.coeff_moduli[tower]));
    }
    return result;
}

NoSealGpuRkMatrix multiply_gpu_rk_matrix(
    const ckks_matrix::GpuCkksBackend& backend,
    const NoSealGpuRkMatrix& lhs,
    const NoSealGpuRkMatrix& rhs) {
    validate_no_seal_gpu_rk_pair(lhs, rhs);
    const ckks_matrix::GpuCkksLevelInfo level = backend.level_info(lhs.parms_id);
    if (lhs.towers.size() != level.coeff_moduli.size()) {
        throw std::invalid_argument("device RK multiply tower count mismatch");
    }

    NoSealGpuRkMatrix result;
    result.dim = lhs.dim;
    result.subring_degree = lhs.subring_degree;
    result.parms_id = lhs.parms_id;
    result.towers.reserve(lhs.towers.size());
    for (std::size_t tower = 0; tower < lhs.towers.size(); ++tower) {
        const std::uint64_t modulus = level.coeff_moduli[tower];
        auto lhs_ntt = ckks_matrix::gpu::gpu_clone_u64_buffer(
            lhs.towers[tower]);
        auto rhs_ntt = ckks_matrix::gpu::gpu_clone_u64_buffer(
            rhs.towers[tower]);
        auto subring_context =
            ckks_matrix::gpu::make_gpu_ckks_context_from_moduli(
                lhs.subring_degree, {modulus});
        ckks_matrix::gpu::gpu_seal_ntt_u64_buffer_inplace(
            subring_context, lhs_ntt, false);
        ckks_matrix::gpu::gpu_seal_ntt_u64_buffer_inplace(
            subring_context, rhs_ntt, false);
        auto product_ntt = ckks_matrix::gpu::gpu_multiply_rk_matrix_tower_ntt(
            lhs_ntt, rhs_ntt, lhs.dim, lhs.subring_degree, modulus);
        ckks_matrix::gpu::gpu_seal_ntt_u64_buffer_inplace(
            subring_context, product_ntt, true);
        result.towers.push_back(std::move(product_ntt));
    }
    return result;
}

NoSealGpuRkMatrix make_empty_gpu_rk_matrix_like(
    const NoSealGpuRkMatrix& input) {
    validate_no_seal_gpu_rk_shape(input);
    NoSealGpuRkMatrix result;
    result.dim = input.dim;
    result.subring_degree = input.subring_degree;
    result.parms_id = input.parms_id;
    const std::size_t tower_words =
        input.dim * input.dim * input.subring_degree;
    result.towers.reserve(input.towers.size());
    for (std::size_t tower = 0; tower < input.towers.size(); ++tower) {
        result.towers.emplace_back(tower_words);
    }
    return result;
}

NoSealGpuRkMatrix cmt_prepare_gpu_rk_matrix(
    const ckks_matrix::GpuCkksBackend& backend,
    const NoSealGpuRkMatrix& input) {
    validate_no_seal_gpu_rk_shape(input);
    const ckks_matrix::GpuCkksLevelInfo level =
        backend.level_info(input.parms_id);
    if (input.towers.size() != level.coeff_moduli.size()) {
        throw std::invalid_argument("device RK CMT prepare tower mismatch");
    }
    const int log_dim = log2_power_of_two_checked(input.dim);
    NoSealGpuRkMatrix result;
    result.dim = input.dim;
    result.subring_degree = input.subring_degree;
    result.parms_id = input.parms_id;
    result.towers.reserve(input.towers.size());
    for (std::size_t tower = 0; tower < input.towers.size(); ++tower) {
        result.towers.push_back(
            ckks_matrix::gpu::gpu_rk_matrix_cmt_prepare_tower(
                input.towers[tower], input.dim, input.subring_degree,
                level.coeff_moduli[tower], log_dim));
    }
    return result;
}

NoSealGpuRkMatrix bit_reverse_gpu_rk_matrix(
    const ckks_matrix::GpuCkksBackend& backend,
    const NoSealGpuRkMatrix& input) {
    validate_no_seal_gpu_rk_shape(input);
    const ckks_matrix::GpuCkksLevelInfo level =
        backend.level_info(input.parms_id);
    if (input.towers.size() != level.coeff_moduli.size()) {
        throw std::invalid_argument("device RK CMT bit-reverse tower mismatch");
    }
    const int log_dim = log2_power_of_two_checked(input.dim);
    NoSealGpuRkMatrix result;
    result.dim = input.dim;
    result.subring_degree = input.subring_degree;
    result.parms_id = input.parms_id;
    result.towers.reserve(input.towers.size());
    for (const auto& tower : input.towers) {
        result.towers.push_back(
            ckks_matrix::gpu::gpu_rk_matrix_cmt_bit_reverse_tower(
                tower, input.dim, input.subring_degree, log_dim));
    }
    return result;
}

NoSealGpuRkMatrix tweak_subring_gpu_rk_matrix_stages(
    const ckks_matrix::GpuCkksBackend& backend,
    const NoSealGpuRkMatrix& bit_reversed_input,
    int sign) {
    validate_no_seal_gpu_rk_shape(bit_reversed_input);
    if (!is_power_of_two(bit_reversed_input.dim)) {
        throw std::invalid_argument(
            "GPU RK CMT tweak expects power-of-two dimension");
    }
    const ckks_matrix::GpuCkksLevelInfo level =
        backend.level_info(bit_reversed_input.parms_id);
    if (bit_reversed_input.towers.size() != level.coeff_moduli.size()) {
        throw std::invalid_argument("device RK CMT tweak tower mismatch");
    }

    NoSealGpuRkMatrix data;
    data.dim = bit_reversed_input.dim;
    data.subring_degree = bit_reversed_input.subring_degree;
    data.parms_id = bit_reversed_input.parms_id;
    data.towers.reserve(bit_reversed_input.towers.size());
    for (const auto& tower : bit_reversed_input.towers) {
        data.towers.push_back(ckks_matrix::gpu::gpu_clone_u64_buffer(tower));
    }
    for (std::size_t len = 2; len <= bit_reversed_input.dim; len <<= 1U) {
        const std::size_t stage_subring =
            bit_reversed_input.subring_degree *
            (bit_reversed_input.dim / len);
        NoSealGpuRkMatrix next;
        next.dim = bit_reversed_input.dim;
        next.subring_degree = bit_reversed_input.subring_degree;
        next.parms_id = bit_reversed_input.parms_id;
        next.towers.reserve(data.towers.size());
        for (std::size_t tower = 0; tower < data.towers.size(); ++tower) {
            next.towers.push_back(
                ckks_matrix::gpu::gpu_rk_matrix_cmt_tweak_stage_tower(
                    data.towers[tower], bit_reversed_input.dim,
                    bit_reversed_input.subring_degree,
                    level.coeff_moduli[tower], len, stage_subring, sign));
        }
        data = std::move(next);
    }
    return data;
}

NoSealGpuRkMatrix tweak_subring_gpu_rk_matrix(
    const ckks_matrix::GpuCkksBackend& backend,
    const NoSealGpuRkMatrix& input,
    int sign) {
    NoSealGpuRkMatrix bit_reversed = bit_reverse_gpu_rk_matrix(backend, input);
    return tweak_subring_gpu_rk_matrix_stages(
        backend, bit_reversed, sign);
}

NoSealGpuRkMatrix finalize_cmt_gpu_rk_matrix(
    const ckks_matrix::GpuCkksBackend& backend,
    const NoSealGpuRkMatrix& input) {
    validate_no_seal_gpu_rk_shape(input);
    const ckks_matrix::GpuCkksLevelInfo level =
        backend.level_info(input.parms_id);
    if (input.towers.size() != level.coeff_moduli.size()) {
        throw std::invalid_argument("device RK CMT finalize tower mismatch");
    }
    NoSealGpuRkMatrix result;
    result.dim = input.dim;
    result.subring_degree = input.subring_degree;
    result.parms_id = input.parms_id;
    result.towers.reserve(input.towers.size());
    for (std::size_t tower = 0; tower < input.towers.size(); ++tower) {
        result.towers.push_back(
            ckks_matrix::gpu::gpu_rk_matrix_cmt_finalize_tower(
                input.towers[tower], input.dim, input.subring_degree,
                level.coeff_moduli[tower]));
    }
    return result;
}

	ckks_matrix::gpu::GpuDeviceRlweCiphertext
	gpu_rk_matrices_column_to_rlwe(
	    const ckks_matrix::gpu::GpuCkksContext& gpu_context,
	    const NoSealGpuRkMatrix& c0,
	    const NoSealGpuRkMatrix& c1,
	    std::size_t col,
	    double scale,
	    bool output_ntt_form) {
    validate_no_seal_gpu_rk_pair(c0, c1);
    if (col >= c0.dim) {
        throw std::out_of_range("device RK matrix column out of range");
    }
    const std::size_t ring_degree = c0.dim * c0.subring_degree;
    if (ring_degree != gpu_context.poly_modulus_degree ||
        c0.towers.size() != gpu_context.coeff_moduli.size()) {
        throw std::invalid_argument(
            "device RK matrix and GPU CKKS context shape mismatch");
    }
    ckks_matrix::gpu::GpuDeviceRlweCiphertext result(
        2, ring_degree, gpu_context.coeff_moduli.size());
    result.is_ntt_form = false;
    result.scale = scale;
	    for (std::size_t tower = 0; tower < c0.towers.size(); ++tower) {
	        ckks_matrix::gpu::gpu_copy_rk_matrix_column_to_rlwe_component(
	            c0.towers[tower], result, 0, tower, c0.dim,
            c0.subring_degree, col);
        ckks_matrix::gpu::gpu_copy_rk_matrix_column_to_rlwe_component(
	            c1.towers[tower], result, 1, tower, c1.dim,
	            c1.subring_degree, col);
	    }
	    if (output_ntt_form) {
	        ckks_matrix::gpu::gpu_forward_seal_ntt_inplace(gpu_context, result);
	    }
	    return result;
	}

	ckks_matrix::GpuPackedRlweCiphertexts gpu_rk_matrices_to_packed_rlwe_ntt(
	    const ckks_matrix::GpuCkksBackend& backend,
	    const NoSealGpuRkMatrix& c0,
	    const NoSealGpuRkMatrix& c1,
	    double scale,
	    bool output_ntt_form = true) {
    validate_no_seal_gpu_rk_pair(c0, c1);
    const auto& gpu_context = backend.gpu_context(c0.parms_id);
    ckks_matrix::GpuPackedRlweCiphertexts packed;
    packed.parms_id = c0.parms_id;
    packed.scale = scale;
	    packed.ciphertexts.reserve(c0.dim);
	    for (std::size_t col = 0; col < c0.dim; ++col) {
	        auto device_ciphertext = gpu_rk_matrices_column_to_rlwe(
	            gpu_context, c0, c1, col, scale, output_ntt_form);
	        packed.ciphertexts.push_back(
	            std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
	                std::move(device_ciphertext)));
    }
    return packed;
}

void copy_gpu_rlwe_to_rk_matrix_pair_column(
    const ckks_matrix::gpu::GpuDeviceRlweCiphertext& ciphertext,
    NoSealGpuRkMatrix& c0,
    NoSealGpuRkMatrix& c1,
    std::size_t column) {
    validate_no_seal_gpu_rk_pair(c0, c1);
    if (column >= c0.dim) {
        throw std::out_of_range("device RK output column out of range");
    }
    if (ciphertext.component_count() < 2 ||
        ciphertext.poly_modulus_degree() != c0.dim * c0.subring_degree ||
        ciphertext.tower_count() != c0.towers.size()) {
        throw std::invalid_argument("RLWE to RK pair shape mismatch");
    }
    for (std::size_t tower = 0; tower < c0.towers.size(); ++tower) {
        ckks_matrix::gpu::gpu_copy_rlwe_component_to_rk_matrix_column(
            ciphertext, c0.towers[tower], 0, tower, c0.dim,
            c0.subring_degree, column);
        ckks_matrix::gpu::gpu_copy_rlwe_component_to_rk_matrix_column(
            ciphertext, c1.towers[tower], 1, tower, c1.dim,
            c1.subring_degree, column);
    }
}

std::vector<const ckks_matrix::gpu::GpuDeviceUint64Buffer*>
const_gpu_rk_tower_ptrs(const NoSealGpuRkMatrix& matrix) {
    validate_no_seal_gpu_rk_shape(matrix);
    std::vector<const ckks_matrix::gpu::GpuDeviceUint64Buffer*> ptrs;
    ptrs.reserve(matrix.towers.size());
    for (const auto& tower : matrix.towers) {
        ptrs.push_back(&tower);
    }
    return ptrs;
}

std::vector<ckks_matrix::gpu::GpuDeviceUint64Buffer*>
mutable_gpu_rk_tower_ptrs(NoSealGpuRkMatrix& matrix) {
    validate_no_seal_gpu_rk_shape(matrix);
    std::vector<ckks_matrix::gpu::GpuDeviceUint64Buffer*> ptrs;
    ptrs.reserve(matrix.towers.size());
    for (auto& tower : matrix.towers) {
        ptrs.push_back(&tower);
    }
    return ptrs;
}

const ckks_matrix::gpu::GpuRlweSwitchKey& require_no_seal_relin_key(
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    ckks_matrix::GpuBackendParmsId parms_id) {
    auto found = evaluation_keys.relin_keys.find(parms_id);
    if (found == evaluation_keys.relin_keys.end()) {
        throw std::invalid_argument(
            "GPU RLWE evaluation keys missing relin key");
    }
    return found->second;
}

const ckks_matrix::gpu::GpuRlweSwitchKey& require_no_seal_galois_key(
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    ckks_matrix::GpuBackendParmsId parms_id,
    std::uint32_t galois_elt) {
    auto found =
        evaluation_keys.galois_keys.find(std::make_pair(parms_id, galois_elt));
    if (found == evaluation_keys.galois_keys.end()) {
        throw std::invalid_argument(
            "GPU RLWE evaluation keys missing Galois key");
    }
    return found->second;
}

ckks_matrix::GpuPackedRlweCiphertexts apply_galois_gpu_rlwe_ciphertexts(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    std::uint32_t galois_elt,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys) {
#if CHAMELEON_ENABLE_PHANTOM
    const auto* phantom_backend = phantom_linear_backend_or_null(backend);
    if (!batch_cmt_native_galois_enabled() &&
        phantom_backend != nullptr &&
        phantom_backend->has_phantom_evaluation_keys()) {
        return phantom_backend->apply_galois_ciphertexts(
            ciphertexts, galois_elt);
    }
#endif
    const ckks_matrix::GpuCkksLevelInfo level =
        backend.level_info(ciphertexts.parms_id);
    const auto& gpu_context = backend.gpu_context(ciphertexts.parms_id);
    const auto& permutation_table =
        device_galois_table(level.poly_modulus_degree, galois_elt);
    const auto& galois_key = require_no_seal_galois_key(
        evaluation_keys, ciphertexts.parms_id, galois_elt);

    ckks_matrix::GpuPackedRlweCiphertexts output;
    output.parms_id = ciphertexts.parms_id;
    output.scale = ciphertexts.scale;
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument(
                "GPU RLWE Galois saw an empty ciphertext");
        }
        auto accumulator =
            ckks_matrix::gpu::gpu_apply_galois_ntt_rlwe_keyswitched(
                gpu_context, *ciphertext, permutation_table, galois_key);
        output.ciphertexts.push_back(
            std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                std::move(accumulator)));
    }
    return output;
}

	ckks_matrix::GpuPackedRlweCiphertexts cmt_subring_gpu(
	    const ckks_matrix::GpuCkksBackend& backend,
	    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
	    const ckks_matrix::GpuPackedRlweCiphertexts& columns,
	    std::size_t dim,
	    bool output_ntt_form = true) {
    validate_no_seal_gpu_packed_rlwe_columns(backend, columns, dim, 1);
    const ckks_matrix::GpuCkksLevelInfo level =
        backend.level_info(columns.parms_id);
    const std::size_t ring_degree = level.poly_modulus_degree;
    const std::size_t subring_degree = ring_degree / dim;

    ckks_matrix::GpuPackedRlweCiphertexts prepared =
        clone_no_seal_gpu_rlwe_ciphertexts(columns);
    ensure_no_seal_gpu_rlwe_coeff_form(backend, prepared);
    for (std::size_t i = 0; i < dim; ++i) {
        multiply_monomial_inplace_gpu(backend, prepared, i, i);
    }

    ckks_matrix::GpuPackedRlweCiphertexts aux =
        tweak_subring_coeff_gpu(backend, prepared, subring_degree, 1);
    ckks_matrix::GpuPackedRlweCiphertexts aux_prime =
        make_empty_no_seal_gpu_rlwe_like(aux, dim);
    aux_prime.ciphertexts.resize(dim);
    const bool use_native_batched_galois =
        cmt_batched_independent_galois_enabled();
    std::vector<std::size_t> native_galois_targets;
    std::vector<std::uint32_t> native_galois_elts;
    std::vector<const ckks_matrix::gpu::GpuRlweSwitchKey*> native_galois_keys;
    std::vector<std::shared_ptr<ckks_matrix::gpu::GpuDeviceRlweCiphertext>>
        native_galois_owned_inputs;
    std::vector<const ckks_matrix::gpu::GpuDeviceRlweCiphertext*>
        native_galois_input_ptrs;
    if (use_native_batched_galois) {
        native_galois_targets.reserve(dim - 1);
        native_galois_elts.reserve(dim - 1);
        native_galois_keys.reserve(dim - 1);
        native_galois_owned_inputs.reserve(dim - 1);
        native_galois_input_ptrs.reserve(dim - 1);
    }
#if CHAMELEON_ENABLE_PHANTOM
    const auto* phantom_backend =
        !use_native_batched_galois &&
                batch_cmt_many_galois_enabled() &&
                !batch_cmt_native_galois_enabled()
            ? phantom_linear_backend_or_null(backend)
            : nullptr;
    const bool use_phantom_many_galois =
        phantom_backend != nullptr &&
        phantom_backend->has_phantom_evaluation_keys();
    ckks_matrix::GpuPackedRlweCiphertexts batched_galois_inputs =
        make_empty_no_seal_gpu_rlwe_like(aux, dim);
    std::vector<std::size_t> batched_galois_targets;
    std::vector<std::uint32_t> batched_galois_elts;
    if (use_phantom_many_galois) {
        batched_galois_inputs.ciphertexts.reserve(dim - 1);
        batched_galois_targets.reserve(dim - 1);
        batched_galois_elts.reserve(dim - 1);
    }
#endif
    const std::uint64_t modulus =
        static_cast<std::uint64_t>(2 * ring_degree);

    for (std::size_t t = 0; t < dim; ++t) {
        const std::uint64_t galois_elt =
            static_cast<std::uint64_t>(2 * subring_degree * t + 1) %
            modulus;
        const std::uint64_t inv = inverse_mod_u64(galois_elt, modulus);
        const std::size_t source_index =
            static_cast<std::size_t>(((inv + modulus - 1) % modulus) /
                                     (2 * subring_degree));
        if (source_index >= dim) {
            throw std::logic_error("invalid GPU CMT source index");
        }

        ckks_matrix::GpuPackedRlweCiphertexts single =
            select_no_seal_gpu_rlwe_ciphertext(aux, source_index);
        multiply_inverse_inplace_gpu(
            backend, single, static_cast<std::uint64_t>(dim));
        ensure_no_seal_gpu_rlwe_ntt_form(backend, single);
        if (galois_elt != 1) {
            if (use_native_batched_galois) {
                const auto& galois_key = require_no_seal_galois_key(
                    evaluation_keys, columns.parms_id,
                    static_cast<std::uint32_t>(galois_elt));
                native_galois_targets.push_back(t);
                native_galois_elts.push_back(
                    static_cast<std::uint32_t>(galois_elt));
                native_galois_keys.push_back(&galois_key);
                auto input = std::move(single.ciphertexts.front());
                native_galois_input_ptrs.push_back(input.get());
                native_galois_owned_inputs.push_back(std::move(input));
                continue;
            }
#if CHAMELEON_ENABLE_PHANTOM
            if (use_phantom_many_galois) {
                batched_galois_targets.push_back(t);
                batched_galois_elts.push_back(
                    static_cast<std::uint32_t>(galois_elt));
                batched_galois_inputs.ciphertexts.push_back(
                    std::move(single.ciphertexts.front()));
                continue;
            }
#endif
            single = apply_galois_gpu_rlwe_ciphertexts(
                backend, single, static_cast<std::uint32_t>(galois_elt),
                evaluation_keys);
        }
        ensure_no_seal_gpu_rlwe_coeff_form(backend, single);
        aux_prime.ciphertexts[t] = std::move(single.ciphertexts.front());
    }

    if (use_native_batched_galois &&
        !native_galois_input_ptrs.empty()) {
        const auto& gpu_context = backend.gpu_context(columns.parms_id);
        ckks_matrix::gpu::GpuDeviceRlweCiphertext native_batched_outputs =
            ckks_matrix::gpu::gpu_apply_galois_ntt_rlwe_vector_keyswitched(
                gpu_context, native_galois_input_ptrs,
                native_galois_elts, native_galois_keys);
        ckks_matrix::GpuPackedRlweCiphertexts native_outputs =
            make_empty_no_seal_gpu_rlwe_like(
                aux, native_galois_input_ptrs.size());
        for (std::size_t i = 0; i < native_galois_input_ptrs.size(); ++i) {
            native_outputs.ciphertexts.push_back(
                std::make_shared<
                    ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                    ckks_matrix::gpu::gpu_extract_rlwe_components(
                        native_batched_outputs, 2 * i, 2)));
        }
        ensure_no_seal_gpu_rlwe_coeff_form(backend, native_outputs);
        for (std::size_t i = 0; i < native_galois_targets.size(); ++i) {
            aux_prime.ciphertexts[native_galois_targets[i]] =
                std::move(native_outputs.ciphertexts[i]);
        }
    }

#if CHAMELEON_ENABLE_PHANTOM
    if (use_phantom_many_galois &&
        !batched_galois_inputs.ciphertexts.empty()) {
        ckks_matrix::GpuPackedRlweCiphertexts batched_galois_outputs =
            phantom_backend->apply_galois_ciphertexts_many(
                batched_galois_inputs, batched_galois_elts);
        if (batched_galois_outputs.ciphertexts.size() !=
            batched_galois_targets.size()) {
            throw std::runtime_error("Phantom many-Galois output size mismatch");
        }
        ensure_no_seal_gpu_rlwe_coeff_form(backend, batched_galois_outputs);
        for (std::size_t i = 0; i < batched_galois_targets.size(); ++i) {
            aux_prime.ciphertexts[batched_galois_targets[i]] =
                std::move(batched_galois_outputs.ciphertexts[i]);
        }
    }
#endif

    ckks_matrix::GpuPackedRlweCiphertexts tweaked =
        tweak_subring_coeff_gpu(backend, aux_prime, subring_degree, -1);
	    for (std::size_t i = 0; i < dim; ++i) {
	        multiply_monomial_inplace_gpu(
	            backend, tweaked, i,
	            (2 * ring_degree - i) % (2 * ring_degree));
	    }
	    if (output_ntt_form) {
	        ensure_no_seal_gpu_rlwe_ntt_form(backend, tweaked);
	    }
	    return tweaked;
	}

	std::pair<NoSealGpuRkMatrix, NoSealGpuRkMatrix> cmt_subring_rk_gpu(
	    const ckks_matrix::GpuCkksBackend& backend,
	    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
	    const NoSealGpuRkMatrix& b_col,
	    const NoSealGpuRkMatrix& a_col,
	    double scale) {
	    validate_no_seal_gpu_rk_pair(b_col, a_col);
	    if (!cmt_rk_direct_enabled()) {
	        ckks_matrix::GpuPackedRlweCiphertexts ciphers =
	            gpu_rk_matrices_to_packed_rlwe_ntt(
	                backend, b_col, a_col, scale, false);
	        ckks_matrix::GpuPackedRlweCiphertexts transposed =
	            cmt_subring_gpu(
	                backend, evaluation_keys, ciphers, b_col.dim, false);
	        NoSealGpuRkMatrix b_out =
	            component_to_no_seal_gpu_rk_matrix(
	                backend, transposed, b_col.dim, 0);
	        NoSealGpuRkMatrix a_out =
	            component_to_no_seal_gpu_rk_matrix(
	                backend, transposed, b_col.dim, 1);
	        return {std::move(b_out), std::move(a_out)};
	    }

	    const ckks_matrix::GpuCkksLevelInfo level =
	        backend.level_info(b_col.parms_id);
	    const auto& gpu_context = backend.gpu_context(b_col.parms_id);
	    const std::size_t ring_degree = level.poly_modulus_degree;
	    const std::size_t dim = b_col.dim;
	    const std::size_t subring_degree = b_col.subring_degree;
	    if (ring_degree != dim * subring_degree) {
	        throw std::invalid_argument("device RK CMT degree mismatch");
	    }

	    NoSealGpuRkMatrix prepared_b =
	        cmt_prepare_gpu_rk_matrix(backend, b_col);
	    NoSealGpuRkMatrix prepared_a =
	        cmt_prepare_gpu_rk_matrix(backend, a_col);
	    NoSealGpuRkMatrix aux_b =
	        tweak_subring_gpu_rk_matrix_stages(backend, prepared_b, 1);
	    NoSealGpuRkMatrix aux_a =
	        tweak_subring_gpu_rk_matrix_stages(backend, prepared_a, 1);
	    NoSealGpuRkMatrix aux_prime_b =
	        make_empty_gpu_rk_matrix_like(aux_b);
	    NoSealGpuRkMatrix aux_prime_a =
	        make_empty_gpu_rk_matrix_like(aux_a);

	    const std::uint64_t modulus =
	        static_cast<std::uint64_t>(2 * ring_degree);
	    std::vector<std::uint64_t> inverse_dim_by_tower;
	    inverse_dim_by_tower.reserve(level.coeff_moduli.size());
	    for (const std::uint64_t coeff_modulus : level.coeff_moduli) {
	        inverse_dim_by_tower.push_back(
	            inverse_mod_u64(static_cast<std::uint64_t>(dim),
	                            coeff_modulus));
	    }

	    if (cmt_rk_batch_keys_enabled()) {
	        std::vector<std::uint32_t> trivial_sources;
	        std::vector<std::uint32_t> trivial_targets;
	        std::vector<std::uint32_t> galois_sources;
	        std::vector<std::uint32_t> galois_targets;
	        std::vector<std::uint32_t> galois_elts;
	        std::vector<const ckks_matrix::gpu::GpuRlweSwitchKey*>
	            galois_keys;
	        trivial_sources.reserve(1);
	        trivial_targets.reserve(1);
	        galois_sources.reserve(dim - 1);
	        galois_targets.reserve(dim - 1);
	        galois_elts.reserve(dim - 1);
	        galois_keys.reserve(dim - 1);

	        for (std::size_t t = 0; t < dim; ++t) {
	            const std::uint64_t galois_elt =
	                static_cast<std::uint64_t>(
	                    2 * subring_degree * t + 1) %
	                modulus;
	            const std::uint64_t inv =
	                inverse_mod_u64(galois_elt, modulus);
	            const std::size_t source_index =
	                static_cast<std::size_t>(
	                    ((inv + modulus - 1) % modulus) /
	                    (2 * subring_degree));
	            if (source_index >= dim) {
	                throw std::logic_error(
	                    "invalid GPU RK CMT source index");
	            }
	            if (galois_elt == 1) {
	                trivial_sources.push_back(
	                    static_cast<std::uint32_t>(source_index));
	                trivial_targets.push_back(static_cast<std::uint32_t>(t));
	            } else {
	                const auto& galois_key = require_no_seal_galois_key(
	                    evaluation_keys, b_col.parms_id,
	                    static_cast<std::uint32_t>(galois_elt));
	                galois_sources.push_back(
	                    static_cast<std::uint32_t>(source_index));
	                galois_targets.push_back(static_cast<std::uint32_t>(t));
	                galois_elts.push_back(
	                    static_cast<std::uint32_t>(galois_elt));
	                galois_keys.push_back(&galois_key);
	            }
	        }

	        const auto aux_b_ptrs = const_gpu_rk_tower_ptrs(aux_b);
	        const auto aux_a_ptrs = const_gpu_rk_tower_ptrs(aux_a);
	        auto out_b_ptrs = mutable_gpu_rk_tower_ptrs(aux_prime_b);
	        auto out_a_ptrs = mutable_gpu_rk_tower_ptrs(aux_prime_a);

	        if (!trivial_sources.empty()) {
	            auto trivial_batch =
	                ckks_matrix::gpu::
	                    gpu_extract_rk_pair_columns_to_rlwe_batch_coeff(
	                        gpu_context, aux_b_ptrs, aux_a_ptrs,
	                        trivial_sources, inverse_dim_by_tower, dim,
	                        subring_degree, scale);
	            ckks_matrix::gpu::
	                gpu_scatter_rlwe_batch_coeff_to_rk_pair_columns(
	                    trivial_batch, out_b_ptrs, out_a_ptrs,
	                    trivial_targets, dim, subring_degree);
	        }
	        if (!galois_sources.empty()) {
	            auto galois_batch =
	                ckks_matrix::gpu::
	                    gpu_extract_rk_pair_columns_to_rlwe_batch_coeff(
	                        gpu_context, aux_b_ptrs, aux_a_ptrs,
	                        galois_sources, inverse_dim_by_tower, dim,
	                        subring_degree, scale);
	            ckks_matrix::gpu::gpu_forward_seal_ntt_inplace(
	                gpu_context, galois_batch);
	            auto galois_outputs =
	                ckks_matrix::gpu::
	                    gpu_apply_galois_ntt_rlwe_packed_vector_keyswitched(
	                        gpu_context, galois_batch,
	                        galois_sources.size(), galois_elts,
	                        galois_keys);
	            ckks_matrix::gpu::gpu_inverse_seal_ntt_inplace(
	                gpu_context, galois_outputs);
	            ckks_matrix::gpu::
	                gpu_scatter_rlwe_batch_coeff_to_rk_pair_columns(
	                    galois_outputs, out_b_ptrs, out_a_ptrs,
	                    galois_targets, dim, subring_degree);
	        }
	    } else {
	        for (std::size_t t = 0; t < dim; ++t) {
	            const std::uint64_t galois_elt =
	                static_cast<std::uint64_t>(
	                    2 * subring_degree * t + 1) %
	                modulus;
	            const std::uint64_t inv =
	                inverse_mod_u64(galois_elt, modulus);
	            const std::size_t source_index =
	                static_cast<std::size_t>(
	                    ((inv + modulus - 1) % modulus) /
	                    (2 * subring_degree));
	            if (source_index >= dim) {
	                throw std::logic_error(
	                    "invalid GPU RK CMT source index");
	            }

	            auto device_ciphertext = gpu_rk_matrices_column_to_rlwe(
	                gpu_context, aux_b, aux_a, source_index, scale, false);
	            ckks_matrix::GpuPackedRlweCiphertexts single;
	            single.parms_id = b_col.parms_id;
	            single.scale = scale;
	            single.ciphertexts.reserve(1);
	            single.ciphertexts.push_back(
	                std::make_shared<
	                    ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
	                    std::move(device_ciphertext)));
	            multiply_inverse_inplace_gpu(
	                backend, single, static_cast<std::uint64_t>(dim));
	            ensure_no_seal_gpu_rlwe_ntt_form(backend, single);
	            if (galois_elt != 1) {
	                single = apply_galois_gpu_rlwe_ciphertexts(
	                    backend, single,
	                    static_cast<std::uint32_t>(galois_elt),
	                    evaluation_keys);
	            }
	            ensure_no_seal_gpu_rlwe_coeff_form(backend, single);
	            copy_gpu_rlwe_to_rk_matrix_pair_column(
	                *single.ciphertexts.front(), aux_prime_b, aux_prime_a,
	                t);
	        }
	    }

	    NoSealGpuRkMatrix tweaked_b =
	        tweak_subring_gpu_rk_matrix(backend, aux_prime_b, -1);
	    NoSealGpuRkMatrix tweaked_a =
	        tweak_subring_gpu_rk_matrix(backend, aux_prime_a, -1);
	    NoSealGpuRkMatrix b_out =
	        finalize_cmt_gpu_rk_matrix(backend, tweaked_b);
	    NoSealGpuRkMatrix a_out =
	        finalize_cmt_gpu_rk_matrix(backend, tweaked_a);
	    return {std::move(b_out), std::move(a_out)};
	}

std::pair<NoSealGpuRkMatrix, NoSealGpuRkMatrix> cmt_row_to_column_gpu(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const NoSealGpuRkMatrix& b_row,
    const NoSealGpuRkMatrix& a_row,
    double scale) {
	    NoSealGpuRkMatrix b_col = transpose_gpu_rk_matrix(b_row);
	    NoSealGpuRkMatrix a_col = transpose_gpu_rk_matrix(a_row);
	    return cmt_subring_rk_gpu(
	        backend, evaluation_keys, b_col, a_col, scale);
	}

ckks_matrix::gpu::GpuDeviceRlweCiphertext
gpu_rk_matrix_column_to_relin_input_ntt(
    const ckks_matrix::gpu::GpuCkksContext& gpu_context,
    const NoSealGpuRkMatrix& c2,
    std::size_t col,
    double scale) {
    validate_no_seal_gpu_rk_shape(c2);
    if (col >= c2.dim) {
        throw std::out_of_range("device RK matrix column out of range");
    }
    const std::size_t ring_degree = c2.dim * c2.subring_degree;
    if (ring_degree != gpu_context.poly_modulus_degree ||
        c2.towers.size() != gpu_context.coeff_moduli.size()) {
        throw std::invalid_argument(
            "device RK matrix and GPU CKKS context shape mismatch");
    }
    ckks_matrix::gpu::GpuDeviceRlweCiphertext result(
        3, ring_degree, gpu_context.coeff_moduli.size());
    result.is_ntt_form = false;
    result.scale = scale;
    ckks_matrix::gpu::gpu_zero_rlwe_component(result, 0);
    ckks_matrix::gpu::gpu_zero_rlwe_component(result, 1);
    for (std::size_t tower = 0; tower < c2.towers.size(); ++tower) {
        ckks_matrix::gpu::gpu_copy_rk_matrix_column_to_rlwe_component(
            c2.towers[tower], result, 2, tower, c2.dim,
            c2.subring_degree, col);
    }
    ckks_matrix::gpu::gpu_forward_seal_ntt_inplace(gpu_context, result);
    return result;
}

std::pair<NoSealGpuRkMatrix, NoSealGpuRkMatrix> relinearize_d3_gpu(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const NoSealGpuRkMatrix& d3,
    double scale) {
    const auto& gpu_context = backend.gpu_context(d3.parms_id);
    ckks_matrix::GpuPackedRlweCiphertexts relin_input;
    relin_input.parms_id = d3.parms_id;
    relin_input.scale = scale;
    relin_input.ciphertexts.reserve(d3.dim);
    for (std::size_t col = 0; col < d3.dim; ++col) {
        auto device_ciphertext = gpu_rk_matrix_column_to_relin_input_ntt(
            gpu_context, d3, col, scale);
        relin_input.ciphertexts.push_back(
            std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                std::move(device_ciphertext)));
    }

    ckks_matrix::GpuPackedRlweCiphertexts relined;
#if CHAMELEON_ENABLE_PHANTOM
    if (const auto* phantom_backend = phantom_linear_backend_or_null(backend);
        phantom_backend != nullptr &&
        phantom_backend->has_phantom_evaluation_keys()) {
        relined = phantom_backend->relinearize_ciphertexts(relin_input);
    } else
#endif
    {
        const auto& relin_key =
            require_no_seal_relin_key(evaluation_keys, d3.parms_id);
        relined.parms_id = d3.parms_id;
        relined.scale = scale;
        relined.ciphertexts.reserve(relin_input.ciphertexts.size());
        for (const auto& ciphertext : relin_input.ciphertexts) {
            if (!ciphertext) {
                throw std::invalid_argument(
                    "GPU RLWE relinearize saw an empty ciphertext");
            }
            auto accumulator =
                ckks_matrix::gpu::gpu_relinearize_rlwe_ciphertext_ntt(
                    gpu_context, *ciphertext, relin_key);
            relined.ciphertexts.push_back(
                std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                    std::move(accumulator)));
        }
    }
    NoSealGpuRkMatrix e0 =
        component_to_no_seal_gpu_rk_matrix(backend, relined, d3.dim, 0);
    NoSealGpuRkMatrix e1 =
        component_to_no_seal_gpu_rk_matrix(backend, relined, d3.dim, 1);
    return {std::move(e0), std::move(e1)};
}

ckks_matrix::GpuPackedRlweCiphertexts rescale_gpu_rlwe_ciphertexts_to_next(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts) {
#if CHAMELEON_ENABLE_PHANTOM
    if (const auto* phantom_backend = phantom_linear_backend_or_null(backend)) {
        return phantom_backend->rescale_ciphertexts_to_next(ciphertexts);
    }
#endif
    const ckks_matrix::GpuCkksLevelInfo level =
        backend.level_info(ciphertexts.parms_id);
    if (level.coeff_moduli.size() < 2) {
        throw std::invalid_argument("GPU RLWE rescale requires a next level");
    }
    const auto& gpu_context = backend.gpu_context(ciphertexts.parms_id);
    ckks_matrix::GpuPackedRlweCiphertexts output;
    output.parms_id = backend.next_parms_id(ciphertexts.parms_id);
    output.scale =
        ciphertexts.scale / static_cast<double>(level.coeff_moduli.back());
    output.ciphertexts.reserve(ciphertexts.ciphertexts.size());
    for (const auto& ciphertext : ciphertexts.ciphertexts) {
        if (!ciphertext) {
            throw std::invalid_argument(
                "GPU RLWE rescale saw an empty ciphertext");
        }
        auto rescaled = ckks_matrix::gpu::gpu_rescale_rlwe_ciphertext_to_next(
            gpu_context, *ciphertext);
        output.ciphertexts.push_back(
            std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                std::move(rescaled)));
    }
    return output;
}

ckks_matrix::GpuPackedRlweCiphertexts combine_and_rescale_gpu(
    const ckks_matrix::GpuCkksBackend& backend,
    const NoSealGpuRkMatrix& d0,
    const NoSealGpuRkMatrix& d1,
    const NoSealGpuRkMatrix& d2,
    const NoSealGpuRkMatrix& e0,
    const NoSealGpuRkMatrix& e1,
    double scale) {
    NoSealGpuRkMatrix b = add_gpu_rk_matrix(backend, d0, e0);
    NoSealGpuRkMatrix d1_plus_d2 = add_gpu_rk_matrix(backend, d1, d2);
    NoSealGpuRkMatrix a = add_gpu_rk_matrix(backend, d1_plus_d2, e1);
    if (b.dim != a.dim || b.subring_degree != a.subring_degree ||
        b.parms_id != a.parms_id) {
        throw std::invalid_argument(
            "GPU CCMM final component shape mismatch");
    }

    ckks_matrix::GpuPackedRlweCiphertexts packed =
        gpu_rk_matrices_to_packed_rlwe_ntt(backend, b, a, scale);
    return rescale_gpu_rlwe_ciphertexts_to_next(backend, packed);
}

ckks_matrix::GpuPackedRlweCiphertexts
rlwe_batch_ccmm_right_transposed_gpu_no_seal(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const ckks_matrix::GpuPackedRlweCiphertexts& left_columns,
    const ckks_matrix::GpuPackedRlweCiphertexts& right_transposed_columns,
    std::size_t matrix_dim,
    ckks_matrix::RlweBatchCcmmStats* stats) {
    validate_no_seal_gpu_packed_rlwe_columns(
        backend, left_columns, matrix_dim, 1);
    validate_no_seal_gpu_packed_rlwe_columns(
        backend, right_transposed_columns, matrix_dim, 1);
    if (left_columns.parms_id != right_transposed_columns.parms_id) {
        throw std::invalid_argument(
            "left and right-transposed ciphertext matrices must have same level");
    }
    const double product_scale =
        left_columns.scale * right_transposed_columns.scale;

    ckks_matrix::RlweBatchCcmmStats local_stats;
    NoSealGpuRkMatrix b_left_gpu =
        component_to_no_seal_gpu_rk_matrix(
            backend, left_columns, matrix_dim, 0);
    NoSealGpuRkMatrix a_left_gpu =
        component_to_no_seal_gpu_rk_matrix(
            backend, left_columns, matrix_dim, 1);
    NoSealGpuRkMatrix b_right_transposed_gpu =
        component_to_no_seal_gpu_rk_matrix(
            backend, right_transposed_columns, matrix_dim, 0);
    NoSealGpuRkMatrix a_right_transposed_gpu =
        component_to_no_seal_gpu_rk_matrix(
            backend, right_transposed_columns, matrix_dim, 1);

    const auto start = Clock::now();
    NoSealGpuRkMatrix b_right_row_gpu =
        transpose_gpu_rk_matrix(b_right_transposed_gpu);
    NoSealGpuRkMatrix a_right_row_gpu =
        transpose_gpu_rk_matrix(a_right_transposed_gpu);
    const auto after_right_layout = Clock::now();

    NoSealGpuRkMatrix c00_gpu =
        multiply_gpu_rk_matrix(backend, b_left_gpu, b_right_row_gpu);
    NoSealGpuRkMatrix c01_gpu =
        multiply_gpu_rk_matrix(backend, b_left_gpu, a_right_row_gpu);
    NoSealGpuRkMatrix c10_gpu =
        multiply_gpu_rk_matrix(backend, a_left_gpu, b_right_row_gpu);
    NoSealGpuRkMatrix c11_gpu =
        multiply_gpu_rk_matrix(backend, a_left_gpu, a_right_row_gpu);
    const auto after_ppmm = Clock::now();

    auto [d0_gpu, d1_gpu] = cmt_row_to_column_gpu(
        backend, evaluation_keys, c00_gpu, c01_gpu, product_scale);
    const auto after_first_cmt = Clock::now();
    auto [d2_gpu, d3_gpu] = cmt_row_to_column_gpu(
        backend, evaluation_keys, c10_gpu, c11_gpu, product_scale);
    const auto after_second_cmt = Clock::now();

    auto [e0_gpu, e1_gpu] =
        relinearize_d3_gpu(backend, evaluation_keys, d3_gpu, product_scale);
    const auto after_relin = Clock::now();

    auto result = combine_and_rescale_gpu(
        backend, d0_gpu, d1_gpu, d2_gpu, e0_gpu, e1_gpu, product_scale);
    const auto after_rescale = Clock::now();

    local_stats.right_cmt_ms = elapsed_ms(start, after_right_layout);
    local_stats.ppmm_ms = elapsed_ms(after_right_layout, after_ppmm);
    local_stats.first_result_cmt_ms =
        elapsed_ms(after_ppmm, after_first_cmt);
    local_stats.second_result_cmt_ms =
        elapsed_ms(after_first_cmt, after_second_cmt);
    local_stats.relin_ms = elapsed_ms(after_second_cmt, after_relin);
    local_stats.combine_rescale_ms = elapsed_ms(after_relin, after_rescale);
    if (stats != nullptr) {
        *stats = local_stats;
    }
    return result;
}

}  // namespace

std::size_t no_seal_sinc_slot_capacity(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    std::size_t matrix_dim) {
    return make_sinc_packing_precompute(runtime_context, matrix_dim).slot_count;
}

NoSealComplexSincEncryption
no_seal_encrypt_complex_sinc_matrix_columns_from_mpc_shares_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const std::vector<NoSealComplexMatrix>& p0_blocks,
    const std::vector<NoSealComplexMatrix>& p1_blocks,
    std::size_t matrix_dim,
    long double scale,
    int column_threads) {
    const SincPackingPrecompute precompute =
        make_sinc_packing_precompute(runtime_context, matrix_dim);
    GpuComplexSincEncryption internal =
        encrypt_complex_sinc_matrix_columns_from_mpc_shares_gpu(
            runtime_context, p0_blocks, p1_blocks, matrix_dim, scale,
            precompute, column_threads);
    NoSealComplexSincEncryption result;
    result.columns = std::move(internal.columns);
    result.profile = internal.profile;
    return result;
}

NoSealComplexSincShares
no_seal_secure_complex_sinc_columns_to_mpc_shares_gpu(
    const ckks_matrix::GpuCkksBackend& runtime_context,
    const ckks_matrix::GpuPackedRlweCiphertexts& columns,
    std::size_t matrix_dim,
    std::size_t batch_count,
    std::uint64_t seed) {
    const SincPackingPrecompute precompute =
        make_sinc_packing_precompute(runtime_context, matrix_dim);
    MpcComplexSincShares internal =
        secure_complex_sinc_columns_to_mpc_shares_gpu(
            runtime_context, columns, matrix_dim, batch_count, precompute,
            seed);
    NoSealComplexSincShares result;
    result.p0 = std::move(internal.p0);
    result.p1 = std::move(internal.p1);
    result.profile = internal.profile;
    return result;
}

void append_no_seal_gpu_sinc_columns(
    ckks_matrix::GpuPackedRlweCiphertexts& dst,
    ckks_matrix::GpuPackedRlweCiphertexts&& src) {
    append_gpu_sinc_columns(dst, std::move(src));
}

ckks_matrix::GpuPackedRlweCiphertexts
no_seal_rlwe_batch_ccmm_right_transposed_gpu(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuRlweEvaluationKeys& evaluation_keys,
    const ckks_matrix::GpuPackedRlweCiphertexts& left_columns,
    const ckks_matrix::GpuPackedRlweCiphertexts& right_transposed_columns,
    std::size_t matrix_dim,
    ckks_matrix::RlweBatchCcmmStats* stats) {
    return rlwe_batch_ccmm_right_transposed_gpu_no_seal(
        backend, evaluation_keys, left_columns, right_transposed_columns,
        matrix_dim, stats);
}

LinearScoreConfig bert_large_128_score_config() {
    LinearScoreConfig config;
    config.sequence_length = 128;
    return config;
}

LinearScoreConfig bert_large_256_score_config() {
    LinearScoreConfig config;
    config.sequence_length = 256;
    return config;
}

LinearScoreConfig gpt2_64_score_config() {
    LinearScoreConfig config;
    config.sequence_length = 64;
    config.hidden_size = kBertBaseHiddenSize;
    config.num_heads = kBertBaseHeads;
    config.head_dim = kBertBaseHeadDim;
    config.poly_modulus_degree = 4096;
    config.coeff_modulus_bits = {38, 32, 38};
    config.scale_bits = 32;
    return config;
}

LinearScoreConfig bert_base_128_score_config() {
    LinearScoreConfig config = gpt2_64_score_config();
    config.sequence_length = 128;
    return config;
}

std::vector<std::uint32_t> linear_score_galois_elts(
    const LinearScoreConfig& config) {
    validate_linear_score_config(config);
    if (!is_power_of_two(config.poly_modulus_degree) ||
        !is_power_of_two(config.block_dim) ||
        config.block_dim == 0 ||
        config.block_dim > config.poly_modulus_degree ||
        config.poly_modulus_degree % config.block_dim != 0) {
        throw std::invalid_argument("invalid linear_score batch CMT parameters");
    }
    const std::size_t subring_degree =
        config.poly_modulus_degree / config.block_dim;
    const std::size_t modulus = 2 * config.poly_modulus_degree;
    std::vector<std::uint32_t> elts;
    elts.reserve(config.block_dim - 1);
    for (std::size_t t = 1; t < config.block_dim; ++t) {
        elts.push_back(static_cast<std::uint32_t>(
            (2 * subring_degree * t + 1) % modulus));
    }
    return elts;
}

LinearScoreResult run_linear_score(
    const LinearScoreConfig& config,
    const LinearScoreRuntimeContext& runtime_context,
    const LinearScoreKeyBundle& key_bundle,
    const MpcMatrixShares& q_transposed_shares,
    const MpcMatrixShares& k_transposed_shares) {
    validate_linear_score_inputs(
        config, q_transposed_shares, k_transposed_shares);
    validate_runtime_context_matches_config(config, runtime_context);
    transformer_ckks::runtime::ScopedNvtxRange total_range(
        "Attention score");

    const auto total_start = Clock::now();
    const SincPackingPrecompute precompute =
        make_sinc_packing_precompute(runtime_context, config.block_dim);
    const std::size_t slot_capacity = precompute.slot_count;
    if (slot_capacity == 0) {
        throw std::invalid_argument("SinC slot capacity cannot be zero");
    }
    const ckks_matrix::GpuBackendParmsId score_parms_id =
        runtime_context.first_parms_id();
    (void)require_no_seal_relin_key(
        key_bundle.evaluation_keys, score_parms_id);
    for (const std::uint32_t galois_elt :
         linear_score_galois_elts(config)) {
        (void)require_no_seal_galois_key(
            key_bundle.evaluation_keys, score_parms_id, galois_elt);
    }
    if (!config.pretranspose_right_mpc) {
        throw std::logic_error(
            "linear_score no-SEAL encrypted batch CCMM currently requires "
            "pretranspose_right_mpc=true");
    }

    std::vector<HostMatrix> left_blocks_p0;
    std::vector<HostMatrix> right_blocks_p0;
    std::vector<HostMatrix> left_blocks_p1;
    std::vector<HostMatrix> right_blocks_p1;
    std::vector<ComplexMatrix> left_complex_p0;
    std::vector<ComplexMatrix> right_complex_p0;
    std::vector<ComplexMatrix> left_complex_p1;
    std::vector<ComplexMatrix> right_complex_p1;
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "Attention score.prepare_blocks");
        make_kq_block_batches(q_transposed_shares.p0, k_transposed_shares.p0,
                              config, left_blocks_p0, right_blocks_p0);
        make_kq_block_batches(q_transposed_shares.p1, k_transposed_shares.p1,
                              config, left_blocks_p1, right_blocks_p1);

        make_kq_complex_block_batches(left_blocks_p0, right_blocks_p0, config,
                                      left_complex_p0, right_complex_p0);
        make_kq_complex_block_batches(left_blocks_p1, right_blocks_p1, config,
                                      left_complex_p1, right_complex_p1);

        if (config.pretranspose_right_mpc) {
            right_complex_p0 = transpose_complex_block_batch(right_complex_p0);
            right_complex_p1 = transpose_complex_block_batch(right_complex_p1);
        }
    }

    LinearScoreResult result;
    std::vector<ComplexMatrix> product_complex_p0;
    std::vector<ComplexMatrix> product_complex_p1;
    product_complex_p0.reserve(complex_block_count(config));
    product_complex_p1.reserve(complex_block_count(config));

    const std::size_t total_complex_blocks = complex_block_count(config);
    for (std::size_t offset = 0; offset < total_complex_blocks;
         offset += slot_capacity) {
        const std::size_t chunk_count =
            std::min(slot_capacity, total_complex_blocks - offset);
        const auto chunk_start = Clock::now();
        transformer_ckks::runtime::ScopedNvtxRange chunk_range(
            "Attention score.chunk." + std::to_string(offset));

        LinearScoreChunkProfile chunk;
        chunk.offset = offset;
        chunk.complex_block_count = chunk_count;

        const std::vector<ComplexMatrix> left_p0 =
            slice_complex_blocks(left_complex_p0, offset, chunk_count);
        const std::vector<ComplexMatrix> left_p1 =
            slice_complex_blocks(left_complex_p1, offset, chunk_count);
        const std::vector<ComplexMatrix> right_p0 =
            slice_complex_blocks(right_complex_p0, offset, chunk_count);
        const std::vector<ComplexMatrix> right_p1 =
            slice_complex_blocks(right_complex_p1, offset, chunk_count);

        GpuComplexSincEncryption left_ct;
        {
            transformer_ckks::runtime::ScopedNvtxRange range(
                "Attention score.MPC-to-SinC.left");
            left_ct =
                encrypt_complex_sinc_matrix_columns_from_mpc_shares_gpu(
                runtime_context, left_p0, left_p1, config.block_dim,
                ckks_scale(config), precompute,
                config.sinc_pack_column_threads);
        }
        GpuComplexSincEncryption right_ct;
        {
            transformer_ckks::runtime::ScopedNvtxRange range(
                "Attention score.MPC-to-SinC.right");
            right_ct =
                encrypt_complex_sinc_matrix_columns_from_mpc_shares_gpu(
                runtime_context, right_p0, right_p1, config.block_dim,
                ckks_scale(config), precompute,
                config.sinc_pack_column_threads);
        }
        chunk.mpc_to_sinc_left = left_ct.profile;
        chunk.mpc_to_sinc_right = right_ct.profile;
        add_profile(result.mpc_to_sinc, left_ct.profile);
        add_profile(result.mpc_to_sinc, right_ct.profile);

        GpuComplexSincEncryption product_ct;
        MpcComplexSincShares product_shares;
        if (two_party::active_runtime() &&
            two_party::active_runtime()->is_alice()) {
            transformer_ckks::runtime::ScopedNvtxRange range(
                "Attention score.SinC-to-MPC");
            product_shares =
                secure_complex_sinc_columns_to_mpc_shares_gpu(
                    runtime_context, product_ct.columns, config.block_dim,
                    chunk_count, precompute,
                    config.mask_seed ^ (0x9e37ULL + offset));
        } else {
            const auto ccmm_start = Clock::now();
            {
                transformer_ckks::runtime::ScopedNvtxRange range(
                    "Attention score.batch-CCMM");
                product_ct.columns = rlwe_batch_ccmm_right_transposed_gpu_no_seal(
                    runtime_context, key_bundle.evaluation_keys, left_ct.columns,
                    right_ct.columns, config.block_dim, &chunk.ccmm_stats);
            }
            chunk.ccmm_ms = elapsed_ms(ccmm_start);
            result.total_ccmm_ms += chunk.ccmm_ms;

            {
                transformer_ckks::runtime::ScopedNvtxRange range(
                    "Attention score.SinC-to-MPC");
                product_shares =
                    secure_complex_sinc_columns_to_mpc_shares_gpu(
                    runtime_context, product_ct.columns, config.block_dim,
                    chunk_count, precompute,
                    config.mask_seed ^ (0x9e37ULL + offset));
            }
            append_gpu_sinc_columns(
                result.score_gpu_sinc_columns, std::move(product_ct.columns));
        }
        chunk.sinc_to_mpc = product_shares.profile;
        add_profile(result.sinc_to_mpc, product_shares.profile);

        product_complex_p0.insert(
            product_complex_p0.end(),
            std::make_move_iterator(product_shares.p0.begin()),
            std::make_move_iterator(product_shares.p0.end()));
        product_complex_p1.insert(
            product_complex_p1.end(),
            std::make_move_iterator(product_shares.p1.begin()),
            std::make_move_iterator(product_shares.p1.end()));
        chunk.chunk_total_ms = elapsed_ms(chunk_start);
        result.chunks.push_back(std::move(chunk));
    }

    finish_profile(result.mpc_to_sinc);
    finish_profile(result.sinc_to_mpc);
    {
        transformer_ckks::runtime::ScopedNvtxRange range(
            "Attention score.reassemble");
        result.scores.p0 = reassemble_scores(
            split_kq_complex_products(product_complex_p0, config), config);
        result.scores.p1 = reassemble_scores(
            split_kq_complex_products(product_complex_p1, config), config);
    }
    result.total_ms = elapsed_ms(total_start);
    return result;
}

LinearScoreResult run_bert_large_128_linear_score(
    const LinearScoreRuntimeContext& runtime_context,
    const LinearScoreKeyBundle& key_bundle,
    const MpcMatrixShares& q_transposed_shares,
    const MpcMatrixShares& k_transposed_shares) {
    return run_linear_score(
        bert_large_128_score_config(), runtime_context, key_bundle,
        q_transposed_shares, k_transposed_shares);
}

LinearScoreResult run_bert_large_256_linear_score(
    const LinearScoreRuntimeContext& runtime_context,
    const LinearScoreKeyBundle& key_bundle,
    const MpcMatrixShares& q_transposed_shares,
    const MpcMatrixShares& k_transposed_shares) {
    return run_linear_score(
        bert_large_256_score_config(), runtime_context, key_bundle,
        q_transposed_shares, k_transposed_shares);
}

std::vector<HostMatrix> open_score_shares(const MpcScoreShares& shares) {
    if (shares.p0.size() != shares.p1.size()) {
        throw std::invalid_argument("score share head count mismatch");
    }
    std::vector<HostMatrix> opened = shares.p0;
    for (std::size_t head = 0; head < opened.size(); ++head) {
        const std::size_t rows = ckks_matrix::row_count(opened[head]);
        const std::size_t cols = ckks_matrix::col_count(opened[head]);
        validate_matrix_shape(shares.p1[head], rows, cols, "score p1 head");
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                opened[head][row][col] += shares.p1[head][row][col];
            }
        }
    }
    return opened;
}

std::vector<HostMatrix> reference_scores_from_transposed_qk(
    const HostMatrix& q_transposed,
    const HostMatrix& k_transposed,
    const LinearScoreConfig& config) {
    validate_linear_score_config(config);
    validate_matrix_shape(q_transposed, config.hidden_size,
                          config.sequence_length, "reference Q^T");
    validate_matrix_shape(k_transposed, config.hidden_size,
                          config.sequence_length, "reference K^T");
    std::vector<HostMatrix> scores(
        config.num_heads,
        HostMatrix(config.sequence_length,
                   std::vector<double>(config.sequence_length, 0.0)));
    for (std::size_t head = 0; head < config.num_heads; ++head) {
        const std::size_t head_base = head * config.head_dim;
        for (std::size_t key = 0; key < config.sequence_length; ++key) {
            for (std::size_t feature = 0;
                 feature < config.head_dim; ++feature) {
                const double k_value =
                    k_transposed[head_base + feature][key];
                if (k_value == 0.0) {
                    continue;
                }
                for (std::size_t query = 0;
                     query < config.sequence_length; ++query) {
                    scores[head][key][query] +=
                        k_value * q_transposed[head_base + feature][query];
                }
            }
        }
    }
    return scores;
}

}  // namespace transformer_ckks::linear
