#include "native_gpu_ckks_backend.hpp"

#if defined(CKKS_MATRIX_USE_CUDA_NATIVE_NTT)
#include "gpu_ckks_core.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace ckks_matrix {
namespace {

std::uint64_t uniform_mod(std::mt19937_64& rng, std::uint64_t modulus) {
    if (modulus == 0) {
        throw std::invalid_argument("cannot sample modulo zero");
    }
    const std::uint64_t threshold = (0ULL - modulus) % modulus;
    for (;;) {
        const std::uint64_t value = rng();
        if (value >= threshold) {
            return value % modulus;
        }
    }
}

int popcount8(std::uint64_t value) {
    value &= 0xffULL;
    int count = 0;
    while (value != 0) {
        count += static_cast<int>(value & 1ULL);
        value >>= 1U;
    }
    return count;
}

int sample_centered_binomial_8(std::mt19937_64& rng) {
    const std::uint64_t bits = rng();
    return popcount8(bits) - popcount8(bits >> 8U);
}

std::uint64_t signed_to_mod(int value, std::uint64_t modulus) {
    if (value >= 0) {
        return static_cast<std::uint64_t>(value) % modulus;
    }
    const std::uint64_t magnitude =
        static_cast<std::uint64_t>(-static_cast<std::int64_t>(value)) %
        modulus;
    return magnitude == 0 ? 0 : modulus - magnitude;
}

std::mt19937_64 make_encrypt_zero_rng() {
    std::random_device rd;
    std::seed_seq seed{
        rd(), rd(), rd(), rd(), rd(), rd(), rd(), rd()};
    return std::mt19937_64(seed);
}

int get_power_of_two(std::size_t value) {
    if (value == 0 || (value & (value - 1)) != 0) {
        return -1;
    }
    int result = 0;
    while (value > 1) {
        value >>= 1U;
        ++result;
    }
    return result;
}

std::uint64_t reverse_bits(std::uint64_t value, int bit_count) {
    std::uint64_t result = 0;
    for (int i = 0; i < bit_count; ++i) {
        result <<= 1U;
        result |= value & 1ULL;
        value >>= 1U;
    }
    return result;
}

std::complex<double> complex_root(std::size_t degree, std::size_t index) {
    constexpr double kPi =
        3.1415926535897932384626433832795028842;
    index &= degree - 1;
    auto mirror = [](std::complex<double> value) {
        return std::complex<double>{value.imag(), value.real()};
    };
    if (index <= degree / 8) {
        return std::polar(
            1.0, 2.0 * kPi * static_cast<double>(index) /
                     static_cast<double>(degree));
    }
    if (index <= degree / 4) {
        return mirror(complex_root(degree, degree / 4 - index));
    }
    if (index <= degree / 2) {
        return -std::conj(complex_root(degree, degree / 2 - index));
    }
    if (index <= 3 * degree / 4) {
        return -complex_root(degree, index - degree / 2);
    }
    return std::conj(complex_root(degree, degree - index));
}

std::vector<std::size_t> make_ckks_matrix_reps_index_map(
    std::size_t degree,
    std::uint64_t generator) {
    const std::size_t slots = degree / 2;
    const int log_degree = get_power_of_two(degree);
    if (log_degree < 0) {
        throw std::invalid_argument(
            "native GPU CKKS slot encoder requires power-of-two degree");
    }
    std::vector<std::size_t> index_map(degree, 0);
    std::uint64_t pos = 1;
    const std::uint64_t m = static_cast<std::uint64_t>(degree) << 1U;
    for (std::size_t i = 0; i < slots; ++i) {
        const std::uint64_t index1 = (pos - 1) >> 1U;
        const std::uint64_t index2 = (m - pos - 1) >> 1U;
        index_map[i] = static_cast<std::size_t>(
            reverse_bits(index1, log_degree));
        index_map[slots | i] = static_cast<std::size_t>(
            reverse_bits(index2, log_degree));
        pos *= generator;
        pos &= m - 1;
    }
    return index_map;
}

std::vector<std::complex<double>> make_inverse_root_powers(
    std::size_t degree) {
    const int log_degree = get_power_of_two(degree);
    if (log_degree < 0) {
        throw std::invalid_argument(
            "native GPU CKKS slot encoder requires power-of-two degree");
    }
    std::vector<std::complex<double>> roots(degree);
    const std::size_t m = degree << 1U;
    if (m >= 8) {
        for (std::size_t i = 1; i < degree; ++i) {
            roots[i] = std::conj(complex_root(
                m, static_cast<std::size_t>(
                       reverse_bits(i - 1, log_degree)) + 1));
        }
    } else if (m == 4) {
        roots[1] = {0.0, -1.0};
    }
    return roots;
}

std::vector<std::complex<double>> make_root_powers(std::size_t degree) {
    const int log_degree = get_power_of_two(degree);
    if (log_degree < 0) {
        throw std::invalid_argument(
            "native GPU CKKS slot decoder requires power-of-two degree");
    }
    std::vector<std::complex<double>> roots(degree);
    const std::size_t m = degree << 1U;
    if (m >= 8) {
        for (std::size_t i = 1; i < degree; ++i) {
            roots[i] = complex_root(
                m, static_cast<std::size_t>(reverse_bits(i, log_degree)));
        }
    } else if (m == 4) {
        roots[1] = {0.0, 1.0};
    }
    return roots;
}

long double centered_residue_to_long_double(
    std::uint64_t value,
    std::uint64_t modulus) {
    const std::uint64_t half = modulus >> 1U;
    if (value <= half) {
        return static_cast<long double>(value);
    }
    return -static_cast<long double>(modulus - value);
}

std::uint64_t sub_mod_u64(
    std::uint64_t lhs,
    std::uint64_t rhs,
    std::uint64_t modulus) {
    return lhs >= rhs ? lhs - rhs : modulus - (rhs - lhs);
}

std::uint64_t multiply_mod_u64_local(
    std::uint64_t lhs,
    std::uint64_t rhs,
    std::uint64_t modulus) {
    return static_cast<std::uint64_t>(
        (static_cast<unsigned __int128>(lhs) * rhs) % modulus);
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

long double compose_nonnegative_rns_to_long_double(
    const std::vector<std::uint64_t>& residues,
    const std::vector<std::uint64_t>& moduli,
    const std::vector<std::vector<std::uint64_t>>& inverse_table) {
    if (residues.size() != moduli.size() || residues.empty()) {
        throw std::invalid_argument("RNS compose shape mismatch");
    }
    if (inverse_table.size() != moduli.size()) {
        throw std::invalid_argument("RNS compose inverse table mismatch");
    }

    std::vector<std::uint64_t> mixed_radix(residues.size(), 0);
    for (std::size_t k = 0; k < residues.size(); ++k) {
        const std::uint64_t modulus = moduli[k];
        std::uint64_t value = residues[k] % modulus;
        for (std::size_t i = 0; i < k; ++i) {
            value = sub_mod_u64(value, mixed_radix[i] % modulus, modulus);
            const std::uint64_t inv = inverse_table[k][i];
            value = multiply_mod_u64_local(value, inv, modulus);
        }
        mixed_radix[k] = value;
    }

    long double composed = 0.0L;
    long double radix = 1.0L;
    for (std::size_t i = 0; i < mixed_radix.size(); ++i) {
        composed += static_cast<long double>(mixed_radix[i]) * radix;
        radix *= static_cast<long double>(moduli[i]);
    }
    return composed;
}

std::vector<std::vector<std::uint64_t>> make_garner_inverse_table(
    const std::vector<std::uint64_t>& moduli) {
    std::vector<std::vector<std::uint64_t>> table(moduli.size());
    for (std::size_t k = 0; k < moduli.size(); ++k) {
        table[k].assign(k, 0);
        for (std::size_t i = 0; i < k; ++i) {
            table[k][i] = inverse_mod_u64(moduli[i] % moduli[k], moduli[k]);
        }
    }
    return table;
}

long double product_as_long_double(const std::vector<std::uint64_t>& moduli) {
    long double product = 1.0L;
    for (const std::uint64_t modulus : moduli) {
        product *= static_cast<long double>(modulus);
    }
    return product;
}

long double centered_rns_to_long_double(
    const std::vector<std::uint64_t>& residues,
    const std::vector<std::uint64_t>& moduli,
    const std::vector<std::vector<std::uint64_t>>& inverse_table,
    long double modulus_product) {
    if (residues.size() == 1) {
        return centered_residue_to_long_double(residues.front(), moduli.front());
    }

    const long double nonnegative =
        compose_nonnegative_rns_to_long_double(residues, moduli, inverse_table);
    if (nonnegative < modulus_product / 2.0L) {
        return nonnegative;
    }

    std::vector<std::uint64_t> negated(residues.size(), 0);
    for (std::size_t i = 0; i < residues.size(); ++i) {
        negated[i] = residues[i] == 0 ? 0 : moduli[i] - residues[i];
    }
    return -compose_nonnegative_rns_to_long_double(
        negated, moduli, inverse_table);
}

void transform_to_rev(
    std::vector<std::complex<double>>& values,
    const std::vector<std::complex<double>>& roots) {
    const int log_degree = get_power_of_two(values.size());
    if (log_degree < 0) {
        throw std::invalid_argument("invalid DWT decode size");
    }
    const std::size_t n = values.size();
    std::size_t root_index = 0;
    std::size_t gap = n >> 1U;
    std::size_t m = 1;

    for (; m < (n >> 1U); m <<= 1U) {
        std::size_t offset = 0;
        for (std::size_t i = 0; i < m; ++i) {
            const auto r = roots[++root_index];
            for (std::size_t j = 0; j < gap; ++j) {
                auto& x = values[offset + j];
                auto& y = values[offset + gap + j];
                const auto u = x;
                const auto v = y * r;
                x = u + v;
                y = u - v;
            }
            offset += gap << 1U;
        }
        gap >>= 1U;
    }

    for (std::size_t i = 0; i < m; ++i) {
        const auto r = roots[++root_index];
        auto& x = values[2 * i];
        auto& y = values[2 * i + 1];
        const auto u = x;
        const auto v = y * r;
        x = u + v;
        y = u - v;
    }
}

void transform_from_rev(
    std::vector<std::complex<double>>& values,
    const std::vector<std::complex<double>>& roots,
    double scalar) {
    const int log_degree = get_power_of_two(values.size());
    if (log_degree < 0) {
        throw std::invalid_argument("invalid inverse DWT size");
    }
    const std::size_t n = values.size();
    std::size_t root_index = 0;
    std::size_t gap = 1;
    std::size_t m = n >> 1U;

    for (; m > 1; m >>= 1U) {
        std::size_t offset = 0;
        for (std::size_t i = 0; i < m; ++i) {
            const auto r = roots[++root_index];
            for (std::size_t j = 0; j < gap; ++j) {
                auto& x = values[offset + j];
                auto& y = values[offset + gap + j];
                const auto u = x;
                const auto v = y;
                x = u + v;
                y = (u - v) * r;
            }
            offset += gap << 1U;
        }
        gap <<= 1U;
    }

    const auto r = roots[++root_index];
    const auto scaled_r = r * scalar;
    for (std::size_t j = 0; j < gap; ++j) {
        auto& x = values[j];
        auto& y = values[gap + j];
        const auto u = x;
        const auto v = y;
        x = (u + v) * scalar;
        y = (u - v) * scaled_r;
    }
}

std::uint64_t rounded_magnitude_mod(double magnitude, std::uint64_t modulus) {
    if (magnitude <= static_cast<double>(
            std::numeric_limits<std::uint64_t>::max())) {
        return static_cast<std::uint64_t>(magnitude) % modulus;
    }

    constexpr long double kTwoPower64 = 18446744073709551616.0L;
    const std::uint64_t two_power_64_mod =
        (std::numeric_limits<std::uint64_t>::max() % modulus + 1) % modulus;
    std::uint64_t residue = 0;
    std::uint64_t limb_weight = 1 % modulus;
    long double remaining = static_cast<long double>(magnitude);
    while (remaining >= 1.0L) {
        const std::uint64_t limb = static_cast<std::uint64_t>(
            std::fmod(remaining, kTwoPower64));
        const std::uint64_t limb_mod = limb % modulus;
        residue = gpu::add_mod_u64(
            residue,
            gpu::multiply_mod_u64(limb_mod, limb_weight, modulus),
            modulus);
        remaining = std::floor(remaining / kTwoPower64);
        limb_weight = gpu::multiply_mod_u64(
            limb_weight, two_power_64_mod, modulus);
    }
    return residue;
}

}  // namespace

NativeGpuCkksBackend::NativeGpuCkksBackend(
    std::vector<NativeGpuCkksLevelSpec> levels,
    GpuBackendParmsId first_parms_id)
    : first_parms_id_(first_parms_id) {
    if (levels.empty()) {
        throw std::invalid_argument("Native GPU CKKS backend needs at least one level");
    }
    for (const NativeGpuCkksLevelSpec& spec : levels) {
        if (spec.poly_modulus_degree == 0 || spec.coeff_moduli.empty()) {
            throw std::invalid_argument("Native GPU CKKS level has invalid shape");
        }
        if ((spec.slot_generator & 1ULL) == 0ULL) {
            throw std::invalid_argument(
                "Native GPU CKKS level needs an odd slot generator");
        }
        GpuCkksLevelInfo info;
        info.parms_id = spec.parms_id;
        info.poly_modulus_degree = spec.poly_modulus_degree;
        info.coeff_moduli = spec.coeff_moduli;
        info.chain_index = spec.chain_index;
        info.slot_generator = spec.slot_generator;
        levels_.emplace(info.parms_id, std::move(info));
    }
    require_level(first_parms_id_);
}

const char* NativeGpuCkksBackend::backend_name() const noexcept {
    return "native-gpu-ckks";
}

GpuBackendParmsId NativeGpuCkksBackend::first_parms_id() const {
    return first_parms_id_;
}

GpuBackendParmsId NativeGpuCkksBackend::next_parms_id(
    GpuBackendParmsId parms_id) const {
    const auto& current = require_level(parms_id);
    if (current.coeff_moduli.size() <= 1) {
        throw std::invalid_argument("native GPU CKKS level has no next parms_id");
    }
    for (const auto& entry : levels_) {
        const auto& candidate = entry.second;
        if (candidate.poly_modulus_degree != current.poly_modulus_degree ||
            candidate.coeff_moduli.size() + 1 != current.coeff_moduli.size()) {
            continue;
        }
        const bool prefix_matches = std::equal(
            candidate.coeff_moduli.begin(), candidate.coeff_moduli.end(),
            current.coeff_moduli.begin());
        if (prefix_matches) {
            return candidate.parms_id;
        }
    }
    throw std::invalid_argument("native GPU CKKS next parms_id is not registered");
}

const GpuCkksLevelInfo& NativeGpuCkksBackend::require_level(
    GpuBackendParmsId parms_id) const {
    auto found = levels_.find(parms_id);
    if (found == levels_.end()) {
        throw std::invalid_argument("invalid native GPU CKKS parms_id");
    }
    return found->second;
}

GpuCkksLevelInfo NativeGpuCkksBackend::level_info(
    GpuBackendParmsId parms_id) const {
    return require_level(parms_id);
}

std::string NativeGpuCkksBackend::gpu_context_cache_key(
    const GpuCkksLevelInfo& level) const {
    std::ostringstream key;
    key << level.poly_modulus_degree;
    for (const std::uint64_t modulus : level.coeff_moduli) {
        key << ':' << modulus;
    }
    return key.str();
}

const gpu::GpuCkksContext& NativeGpuCkksBackend::gpu_context(
    GpuBackendParmsId parms_id) const {
    const auto& level = require_level(parms_id);
    const std::string key = gpu_context_cache_key(level);
    auto found = gpu_context_cache_.find(key);
    if (found != gpu_context_cache_.end()) {
        return *found->second;
    }

    auto created = std::make_shared<gpu::GpuCkksContext>(
        gpu::make_gpu_ckks_context_from_moduli(
            level.poly_modulus_degree, level.coeff_moduli));
    const auto inserted = gpu_context_cache_.emplace(key, std::move(created));
    return *inserted.first->second;
}

bool NativeGpuCkksBackend::has_secret_key() const noexcept {
    return !secret_keys_ntt_.empty();
}

void NativeGpuCkksBackend::set_secret_key_ntt(
    GpuBackendParmsId parms_id,
    std::vector<std::uint64_t> secret_key_ntt) {
    const auto& level = require_level(parms_id);
    const std::size_t word_count =
        level.poly_modulus_degree * level.coeff_moduli.size();
    if (secret_key_ntt.size() != word_count) {
        throw std::invalid_argument("native GPU CKKS secret key shape mismatch");
    }
    secret_keys_ntt_[parms_id] = std::move(secret_key_ntt);
}

gpu::GpuDeviceRnsPolynomial NativeGpuCkksBackend::upload_secret_key_ntt(
    GpuBackendParmsId parms_id) const {
    const auto& level = require_level(parms_id);
    const auto found = secret_keys_ntt_.find(parms_id);
    if (found == secret_keys_ntt_.end()) {
        throw std::logic_error("native GPU CKKS backend has no secret key for level");
    }
    const std::size_t word_count =
        level.poly_modulus_degree * level.coeff_moduli.size();
    if (found->second.size() != word_count) {
        throw std::invalid_argument("native GPU CKKS secret key shape mismatch");
    }
    return gpu::gpu_upload_rns_poly(gpu_context(parms_id), found->second);
}

GpuCkksPlaintext NativeGpuCkksBackend::encode_coefficients(
    GpuBackendParmsId parms_id,
    const std::vector<std::uint64_t>& coeffs,
    double scale,
    bool output_ntt_form) const {
    const auto& level = require_level(parms_id);
    const std::size_t word_count =
        level.poly_modulus_degree * level.coeff_moduli.size();
    if (coeffs.size() != word_count) {
        throw std::invalid_argument("native GPU CKKS coefficient encoder shape mismatch");
    }

    GpuCkksPlaintext plain;
    plain.parms_id = parms_id;
    plain.scale = scale;
    plain.is_ntt_form = output_ntt_form;
    plain.coeffs = coeffs;
    if (output_ntt_form) {
        gpu::gpu_forward_seal_ntt_inplace(gpu_context(parms_id), plain.coeffs);
    }
    return plain;
}

GpuCkksPlaintext NativeGpuCkksBackend::encode_slots(
    GpuBackendParmsId parms_id,
    const std::vector<std::complex<double>>& values,
    double scale) const {
    const auto& level = require_level(parms_id);
    if (scale <= 0.0) {
        throw std::invalid_argument(
            "native GPU CKKS slot encoder needs a positive scale");
    }
    const std::size_t degree = level.poly_modulus_degree;
    const std::size_t slots = degree / 2;
    if (values.size() > slots) {
        throw std::invalid_argument(
            "native GPU CKKS slot encoder input is too large");
    }

    std::vector<std::complex<double>> conj_values(degree, {0.0, 0.0});
    const auto index_map =
        make_ckks_matrix_reps_index_map(degree, level.slot_generator);
    for (std::size_t i = 0; i < values.size(); ++i) {
        conj_values[index_map[i]] = values[i];
        conj_values[index_map[i + slots]] = std::conj(values[i]);
    }

    const double scalar = scale / static_cast<double>(degree);
    const auto inv_roots = make_inverse_root_powers(degree);
    transform_from_rev(conj_values, inv_roots, scalar);

    double max_coeff = 0.0;
    for (const auto& value : conj_values) {
        max_coeff = std::max(max_coeff, std::fabs(value.real()));
    }
    int total_modulus_bits = 0;
    for (const auto modulus : level.coeff_moduli) {
        total_modulus_bits +=
            static_cast<int>(std::floor(std::log2(
                static_cast<long double>(modulus)))) + 1;
    }
    const int max_coeff_bits =
        static_cast<int>(std::ceil(std::log2(std::max(max_coeff, 1.0)))) + 1;
    if (max_coeff_bits >= total_modulus_bits) {
        throw std::invalid_argument(
            "native GPU CKKS slot encoder values are too large");
    }

    GpuCkksPlaintext plain;
    plain.parms_id = parms_id;
    plain.scale = scale;
    plain.is_ntt_form = true;
    plain.coeffs.assign(degree * level.coeff_moduli.size(), 0);
    for (std::size_t coeff = 0; coeff < degree; ++coeff) {
        const double rounded = std::round(conj_values[coeff].real());
        const bool is_negative = std::signbit(rounded);
        const double magnitude = std::fabs(rounded);
        for (std::size_t tower = 0; tower < level.coeff_moduli.size();
             ++tower) {
            const std::uint64_t modulus = level.coeff_moduli[tower];
            std::uint64_t residue =
                rounded_magnitude_mod(magnitude, modulus);
            if (is_negative && residue != 0) {
                residue = modulus - residue;
            }
            plain.coeffs[tower * degree + coeff] = residue;
        }
    }
    gpu::gpu_forward_seal_ntt_inplace(gpu_context(parms_id), plain.coeffs);
    return plain;
}

std::vector<std::complex<double>>
NativeGpuCkksBackend::decode_slots_from_ntt_poly(
    GpuBackendParmsId parms_id,
    const std::vector<std::uint64_t>& plain_ntt,
    double scale) const {
    const auto& level = require_level(parms_id);
    if (scale <= 0.0) {
        throw std::invalid_argument(
            "native GPU CKKS slot decoder needs a positive scale");
    }
    const std::size_t degree = level.poly_modulus_degree;
    const std::size_t tower_count = level.coeff_moduli.size();
    const std::size_t word_count = degree * tower_count;
    if (plain_ntt.size() != word_count) {
        throw std::invalid_argument("native GPU CKKS slot decoder shape mismatch");
    }
    if (tower_count == 0) {
        throw std::invalid_argument("native GPU CKKS slot decoder needs moduli");
    }

    std::vector<std::uint64_t> coeffs = plain_ntt;
    gpu::gpu_inverse_seal_ntt_inplace(gpu_context(parms_id), coeffs);

    const long double inv_scale = 1.0L / static_cast<long double>(scale);
    const auto inverse_table = make_garner_inverse_table(level.coeff_moduli);
    const long double modulus_product =
        product_as_long_double(level.coeff_moduli);
    std::vector<std::uint64_t> residues(tower_count, 0);
    std::vector<std::complex<double>> values(degree, {0.0, 0.0});
    for (std::size_t coeff = 0; coeff < degree; ++coeff) {
        for (std::size_t tower = 0; tower < tower_count; ++tower) {
            residues[tower] = coeffs[tower * degree + coeff];
        }
        const long double centered =
            centered_rns_to_long_double(
                residues, level.coeff_moduli, inverse_table, modulus_product);
        values[coeff] = {
            static_cast<double>(centered * inv_scale), 0.0};
    }

    const auto roots = make_root_powers(degree);
    transform_to_rev(values, roots);

    const std::size_t slots = degree / 2;
    const auto index_map =
        make_ckks_matrix_reps_index_map(degree, level.slot_generator);
    std::vector<std::complex<double>> decoded(slots);
    for (std::size_t i = 0; i < slots; ++i) {
        decoded[i] = values[index_map[i]];
    }
    return decoded;
}

std::vector<std::vector<std::uint64_t>> NativeGpuCkksBackend::encrypt_zero_rlwe(
    GpuBackendParmsId parms_id,
    double scale) const {
    (void)scale;
    const auto& level = require_level(parms_id);
    const auto found = secret_keys_ntt_.find(parms_id);
    if (found == secret_keys_ntt_.end()) {
        throw std::logic_error(
            "native GPU CKKS encrypt_zero needs a secret key for symmetric encryption");
    }

    const std::size_t degree = level.poly_modulus_degree;
    const std::size_t tower_count = level.coeff_moduli.size();
    const std::size_t word_count = degree * tower_count;
    if (found->second.size() != word_count) {
        throw std::invalid_argument(
            "native GPU CKKS encrypt_zero secret key shape mismatch");
    }

    std::mt19937_64 rng = make_encrypt_zero_rng();
    std::vector<std::uint64_t> c1_ntt(word_count, 0);
    std::vector<std::uint64_t> error_coeff(word_count, 0);
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        const std::uint64_t modulus = level.coeff_moduli[tower];
        const std::size_t base = tower * degree;
        for (std::size_t coeff = 0; coeff < degree; ++coeff) {
            c1_ntt[base + coeff] = uniform_mod(rng, modulus);
        }
    }
    for (std::size_t coeff = 0; coeff < degree; ++coeff) {
        const int noise = sample_centered_binomial_8(rng);
        for (std::size_t tower = 0; tower < tower_count; ++tower) {
            const std::uint64_t modulus = level.coeff_moduli[tower];
            error_coeff[tower * degree + coeff] =
                signed_to_mod(noise, modulus);
        }
    }

    const auto& context = gpu_context(parms_id);
    gpu::gpu_forward_seal_ntt_inplace(context, error_coeff);

    std::vector<std::uint64_t> a_times_secret_ntt = c1_ntt;
    gpu::gpu_rns_multiply_inplace(
        context, a_times_secret_ntt, found->second);
    gpu::gpu_rns_sub_inplace(context, error_coeff, a_times_secret_ntt);

    return {std::move(error_coeff), std::move(c1_ntt)};
}

void NativeGpuCkksBackend::validate_components(
    const GpuCkksLevelInfo& level,
    const std::vector<std::vector<std::uint64_t>>& components_ntt) const {
    if (components_ntt.size() < 2) {
        throw std::invalid_argument("GPU RLWE decrypt needs two components");
    }
    const std::size_t word_count =
        level.poly_modulus_degree * level.coeff_moduli.size();
    for (const auto& component : components_ntt) {
        if (component.size() != word_count) {
            throw std::invalid_argument("GPU RLWE decrypt component shape mismatch");
        }
    }
}

void NativeGpuCkksBackend::validate_device_ciphertext(
    const GpuCkksLevelInfo& level,
    const gpu::GpuDeviceRlweCiphertext& ciphertext_ntt) const {
    if (!ciphertext_ntt.is_ntt_form) {
        throw std::invalid_argument("GPU RLWE decrypt expects NTT ciphertext");
    }
    if (ciphertext_ntt.component_count() < 2 ||
        ciphertext_ntt.poly_modulus_degree() != level.poly_modulus_degree ||
        ciphertext_ntt.tower_count() != level.coeff_moduli.size()) {
        throw std::invalid_argument("GPU RLWE decrypt ciphertext shape mismatch");
    }
}

std::vector<std::uint64_t> NativeGpuCkksBackend::decrypt_rlwe_to_coeffs(
    GpuBackendParmsId parms_id,
    const std::vector<std::vector<std::uint64_t>>& components_ntt,
    double scale) const {
    const auto& level = require_level(parms_id);
    validate_components(level, components_ntt);
    auto device_ciphertext =
        gpu::gpu_upload_rlwe_ciphertext(gpu_context(parms_id), components_ntt,
                                        true, scale);
    auto device_secret_key = upload_secret_key_ntt(parms_id);
    auto device_plain = gpu::gpu_decrypt_rlwe_ciphertext_to_coeff_poly(
        gpu_context(parms_id), device_ciphertext, device_secret_key);
    return gpu::gpu_download_rns_poly(device_plain);
}

std::vector<std::uint64_t> NativeGpuCkksBackend::decrypt_rlwe_to_ntt_poly(
    GpuBackendParmsId parms_id,
    const std::vector<std::vector<std::uint64_t>>& components_ntt,
    double scale) const {
    const auto& level = require_level(parms_id);
    validate_components(level, components_ntt);
    auto device_ciphertext =
        gpu::gpu_upload_rlwe_ciphertext(gpu_context(parms_id), components_ntt,
                                        true, scale);
    return decrypt_device_rlwe_to_ntt_poly(parms_id, device_ciphertext);
}

std::vector<std::uint64_t> NativeGpuCkksBackend::decrypt_device_rlwe_to_ntt_poly(
    GpuBackendParmsId parms_id,
    const gpu::GpuDeviceRlweCiphertext& ciphertext_ntt) const {
    const auto& level = require_level(parms_id);
    validate_device_ciphertext(level, ciphertext_ntt);
    auto device_secret_key = upload_secret_key_ntt(parms_id);
    auto device_plain = gpu::gpu_decrypt_rlwe_ciphertext_to_ntt_poly(
        gpu_context(parms_id), ciphertext_ntt, device_secret_key);
    return gpu::gpu_download_rns_poly(device_plain);
}

}  // namespace ckks_matrix
#endif
