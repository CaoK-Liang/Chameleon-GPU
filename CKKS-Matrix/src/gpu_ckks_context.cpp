#include "gpu_ckks_context.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace ckks_matrix::gpu {
namespace {

std::uint64_t ceil_power_two_bit_limit(int bits) {
    if (bits <= 1 || bits >= 63)
        throw std::invalid_argument("GPU CKKS prime bit-size must be in [2, 62]");
    return (std::uint64_t{1} << bits) - 1;
}

bool is_power_of_two(std::size_t value) {
    return value != 0 && (value & (value - 1)) == 0;
}

std::uint64_t pow_mod_internal(std::uint64_t base, std::uint64_t exponent, std::uint64_t modulus) {
    std::uint64_t result = 1 % modulus;
    std::uint64_t power = base % modulus;
    while (exponent != 0) {
        if ((exponent & 1U) != 0)
            result = multiply_mod_u64(result, power, modulus);
        exponent >>= 1U;
        if (exponent != 0)
            power = multiply_mod_u64(power, power, modulus);
    }
    return result;
}

bool miller_rabin_witness(std::uint64_t n, std::uint64_t a, std::uint64_t d, int s) {
    if (a % n == 0)
        return false;
    std::uint64_t x = pow_mod_internal(a, d, n);
    if (x == 1 || x == n - 1)
        return false;
    for (int r = 1; r < s; ++r) {
        x = multiply_mod_u64(x, x, n);
        if (x == n - 1)
            return false;
    }
    return true;
}

bool is_prime_u64(std::uint64_t n) {
    if (n < 2)
        return false;
    constexpr std::uint64_t small_primes[] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (std::uint64_t p : small_primes) {
        if (n == p)
            return true;
        if (n % p == 0)
            return false;
    }

    std::uint64_t d = n - 1;
    int s = 0;
    while ((d & 1U) == 0) {
        d >>= 1U;
        ++s;
    }

    // Deterministic bases for 64-bit integers.
    constexpr std::uint64_t bases[] = {
        2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL,
        9780504ULL, 1795265022ULL};
    for (std::uint64_t a : bases) {
        if (miller_rabin_witness(n, a, d, s))
            return false;
    }
    return true;
}

std::uint64_t find_ntt_prime(
    int bits,
    std::size_t poly_modulus_degree,
    std::unordered_set<std::uint64_t>& used) {
    const std::uint64_t modulus_factor =
        static_cast<std::uint64_t>(2 * poly_modulus_degree);
    std::uint64_t candidate = ceil_power_two_bit_limit(bits);
    candidate -= (candidate - 1) % modulus_factor;

    while (candidate > modulus_factor) {
        if (used.find(candidate) == used.end() && is_prime_u64(candidate)) {
            used.insert(candidate);
            return candidate;
        }
        candidate -= modulus_factor;
    }
    throw std::runtime_error("failed to find GPU CKKS NTT prime");
}

std::uint64_t find_primitive_2n_root(std::uint64_t modulus, std::size_t poly_modulus_degree) {
    const std::uint64_t order = static_cast<std::uint64_t>(2 * poly_modulus_degree);
    if ((modulus - 1) % order != 0)
        throw std::invalid_argument("modulus is not 1 mod 2N");
    const std::uint64_t exponent = (modulus - 1) / order;
    for (std::uint64_t base = 2; base < 1024; ++base) {
        const std::uint64_t psi = pow_mod_internal(base, exponent, modulus);
        if (pow_mod_internal(psi, poly_modulus_degree, modulus) == modulus - 1)
            return psi;
    }
    throw std::runtime_error("failed to find primitive 2N-th root");
}

std::uint64_t find_minimal_primitive_2n_root(
    std::uint64_t modulus,
    std::size_t poly_modulus_degree) {
    const std::uint64_t degree = static_cast<std::uint64_t>(2 * poly_modulus_degree);
    std::uint64_t root = find_primitive_2n_root(modulus, poly_modulus_degree);
    const std::uint64_t generator_squared = multiply_mod_u64(root, root, modulus);
    std::uint64_t current = root;
    for (std::uint64_t i = 0; i < degree; i += 2) {
        if (current < root)
            root = current;
        current = multiply_mod_u64(current, generator_squared, modulus);
    }
    return root;
}

std::vector<std::uint64_t> powers(std::uint64_t root, std::size_t count, std::uint64_t modulus) {
    std::vector<std::uint64_t> table(count);
    table[0] = 1;
    for (std::size_t i = 1; i < count; ++i)
        table[i] = multiply_mod_u64(table[i - 1], root, modulus);
    return table;
}

std::vector<std::uint32_t> make_bit_reverse(std::size_t n) {
    std::vector<std::uint32_t> reversed(n);
    std::size_t bits = 0;
    while ((std::size_t{1} << bits) < n)
        ++bits;
    for (std::size_t i = 0; i < n; ++i) {
        std::size_t value = i;
        std::size_t out = 0;
        for (std::size_t bit = 0; bit < bits; ++bit) {
            out = (out << 1U) | (value & 1U);
            value >>= 1U;
        }
        reversed[i] = static_cast<std::uint32_t>(out);
    }
    return reversed;
}

int bit_count_u64(std::uint64_t value) {
    int bits = 0;
    while (value != 0) {
        ++bits;
        value >>= 1U;
    }
    return bits;
}

GpuCkksContext build_context_from_moduli(
    std::size_t poly_modulus_degree,
    const std::vector<std::uint64_t>& coeff_moduli,
    std::vector<int> coeff_modulus_bits) {
    if (!is_power_of_two(poly_modulus_degree) || poly_modulus_degree < 2)
        throw std::invalid_argument("GPU CKKS N must be a power of two");
    if (coeff_moduli.empty())
        throw std::invalid_argument("GPU CKKS context requires at least one modulus");
    if (!coeff_modulus_bits.empty() &&
        coeff_modulus_bits.size() != coeff_moduli.size())
        throw std::invalid_argument("coeff_modulus_bits size must match coeff_moduli size");

    if (coeff_modulus_bits.empty()) {
        coeff_modulus_bits.reserve(coeff_moduli.size());
        for (const std::uint64_t modulus : coeff_moduli)
            coeff_modulus_bits.push_back(bit_count_u64(modulus));
    }

    GpuCkksContext context;
    context.poly_modulus_degree = poly_modulus_degree;
    context.coeff_modulus_bits = std::move(coeff_modulus_bits);
    context.bit_reverse = make_bit_reverse(poly_modulus_degree);

    std::unordered_set<std::uint64_t> used;
    const std::uint64_t modulus_factor =
        static_cast<std::uint64_t>(2 * poly_modulus_degree);
    for (const std::uint64_t modulus : coeff_moduli) {
        if (modulus <= modulus_factor || ((modulus - 1) % modulus_factor) != 0)
            throw std::invalid_argument("GPU CKKS modulus must be 1 mod 2N");
        if (used.find(modulus) != used.end())
            throw std::invalid_argument("GPU CKKS moduli must be distinct");
        if (!is_prime_u64(modulus))
            throw std::invalid_argument("GPU CKKS modulus must be prime");
        used.insert(modulus);

        const std::uint64_t psi =
            find_minimal_primitive_2n_root(modulus, poly_modulus_degree);
        const std::uint64_t inverse_psi =
            pow_mod_internal(psi, modulus - 2, modulus);
        const std::uint64_t omega = multiply_mod_u64(psi, psi, modulus);
        const std::uint64_t inverse_omega =
            pow_mod_internal(omega, modulus - 2, modulus);
        const std::uint64_t inverse_n =
            pow_mod_internal(static_cast<std::uint64_t>(poly_modulus_degree),
                             modulus - 2, modulus);

        context.coeff_moduli.push_back(modulus);
        context.inverse_degree_mod.push_back(inverse_n);

        auto omega_powers = powers(omega, poly_modulus_degree, modulus);
        auto inverse_omega_powers =
            powers(inverse_omega, poly_modulus_degree, modulus);
        auto psi_powers = powers(psi, poly_modulus_degree, modulus);
        auto inverse_psi_powers =
            powers(inverse_psi, poly_modulus_degree, modulus);

        context.ntt_roots.insert(
            context.ntt_roots.end(), omega_powers.begin(), omega_powers.end());
        context.inverse_ntt_roots.insert(
            context.inverse_ntt_roots.end(),
            inverse_omega_powers.begin(), inverse_omega_powers.end());
        context.twist_roots.insert(
            context.twist_roots.end(), psi_powers.begin(), psi_powers.end());
        context.inverse_twist_roots.insert(
            context.inverse_twist_roots.end(),
            inverse_psi_powers.begin(), inverse_psi_powers.end());

        std::vector<std::uint64_t> seal_forward(poly_modulus_degree);
        seal_forward[0] = 1;
        std::uint64_t power = psi;
        for (std::size_t i = 1; i < poly_modulus_degree; ++i) {
            seal_forward[context.bit_reverse[i]] = power;
            power = multiply_mod_u64(power, psi, modulus);
        }

        std::vector<std::uint64_t> seal_inverse(poly_modulus_degree);
        seal_inverse[0] = 1;
        power = inverse_psi;
        for (std::size_t i = 1; i < poly_modulus_degree; ++i) {
            seal_inverse[context.bit_reverse[i - 1] + 1] = power;
            power = multiply_mod_u64(power, inverse_psi, modulus);
        }

        context.seal_ntt_roots.insert(
            context.seal_ntt_roots.end(), seal_forward.begin(), seal_forward.end());
        context.seal_inverse_ntt_roots.insert(
            context.seal_inverse_ntt_roots.end(),
            seal_inverse.begin(), seal_inverse.end());
    }

    return context;
}

}  // namespace

std::uint64_t add_mod_u64(std::uint64_t a, std::uint64_t b, std::uint64_t modulus) {
    const std::uint64_t sum = a + b;
    return (sum >= modulus || sum < a) ? sum - modulus : sum;
}

std::uint64_t sub_mod_u64(std::uint64_t a, std::uint64_t b, std::uint64_t modulus) {
    return a >= b ? a - b : modulus - (b - a);
}

std::uint64_t multiply_mod_u64(std::uint64_t a, std::uint64_t b, std::uint64_t modulus) {
    return static_cast<std::uint64_t>(
        (static_cast<unsigned __int128>(a) * b) % modulus);
}

std::uint64_t pow_mod_u64(std::uint64_t base, std::uint64_t exponent, std::uint64_t modulus) {
    return pow_mod_internal(base, exponent, modulus);
}

GpuCkksContext make_gpu_ckks_context(
    std::size_t poly_modulus_degree,
    const std::vector<int>& coeff_modulus_bits) {
    if (!is_power_of_two(poly_modulus_degree) || poly_modulus_degree < 2)
        throw std::invalid_argument("GPU CKKS N must be a power of two");
    if (coeff_modulus_bits.empty())
        throw std::invalid_argument("GPU CKKS context requires at least one modulus");

    std::unordered_set<std::uint64_t> used;
    std::vector<std::uint64_t> moduli;
    moduli.reserve(coeff_modulus_bits.size());
    for (int bits : coeff_modulus_bits) {
        const std::uint64_t modulus =
            find_ntt_prime(bits, poly_modulus_degree, used);
        moduli.push_back(modulus);
    }

    return build_context_from_moduli(
        poly_modulus_degree, moduli, coeff_modulus_bits);
}

GpuCkksContext make_gpu_ckks_context_from_moduli(
    std::size_t poly_modulus_degree,
    const std::vector<std::uint64_t>& coeff_moduli) {
    return build_context_from_moduli(poly_modulus_degree, coeff_moduli, {});
}

GpuCkksContext make_gpu_ckks_context_from_moduli(
    std::size_t poly_modulus_degree,
    const std::vector<std::uint64_t>& coeff_moduli,
    const std::vector<int>& coeff_modulus_bits) {
    return build_context_from_moduli(
        poly_modulus_degree, coeff_moduli, coeff_modulus_bits);
}

GpuCkksContext make_gpu_ckks_context_extend_moduli(
    std::size_t poly_modulus_degree,
    const std::vector<std::uint64_t>& coeff_moduli_prefix,
    const std::vector<int>& coeff_modulus_bits_prefix,
    int extra_modulus_bits) {
    if (coeff_moduli_prefix.empty()) {
        throw std::invalid_argument("GPU CKKS context extension needs a prefix");
    }
    if (extra_modulus_bits <= 0 || extra_modulus_bits > 62) {
        throw std::invalid_argument("invalid GPU CKKS extension modulus bit count");
    }
    std::vector<int> bits = coeff_modulus_bits_prefix;
    if (bits.empty()) {
        bits.reserve(coeff_moduli_prefix.size());
        for (const std::uint64_t modulus : coeff_moduli_prefix) {
            bits.push_back(bit_count_u64(modulus));
        }
    }
    if (bits.size() != coeff_moduli_prefix.size()) {
        throw std::invalid_argument(
            "GPU CKKS extension prefix bit metadata shape mismatch");
    }

    std::unordered_set<std::uint64_t> used(
        coeff_moduli_prefix.begin(), coeff_moduli_prefix.end());
    std::vector<std::uint64_t> moduli = coeff_moduli_prefix;
    moduli.push_back(
        find_ntt_prime(extra_modulus_bits, poly_modulus_degree, used));
    bits.push_back(extra_modulus_bits);
    return build_context_from_moduli(poly_modulus_degree, moduli, bits);
}

}  // namespace ckks_matrix::gpu
