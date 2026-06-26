#include "gpu_ckks_context.hpp"
#include "gpu_ckks_core.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::vector<std::uint64_t> make_random_poly(
    const ckks_matrix::gpu::GpuCkksContext& context,
    std::uint64_t seed) {
    std::vector<std::uint64_t> poly(context.rns_word_count());
    for (std::size_t tower = 0; tower < context.coeff_moduli.size(); ++tower) {
        const std::uint64_t modulus = context.coeff_moduli[tower];
        const std::size_t base = tower * context.poly_modulus_degree;
        for (std::size_t i = 0; i < context.poly_modulus_degree; ++i)
            poly[base + i] = splitmix64(seed) % modulus;
    }
    return poly;
}

void require_equal(
    const char* name,
    const std::vector<std::uint64_t>& actual,
    const std::vector<std::uint64_t>& expected) {
    if (actual.size() != expected.size())
        throw std::runtime_error(std::string(name) + " size mismatch");
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            std::cerr << name << " mismatch at index " << i
                      << ": actual=" << actual[i]
                      << ", expected=" << expected[i] << '\n';
            throw std::runtime_error(std::string(name) + " mismatch");
        }
    }
    std::cout << name << " ok, entries=" << actual.size() << '\n';
}

std::vector<std::uint64_t> cpu_add(
    const ckks_matrix::gpu::GpuCkksContext& context,
    const std::vector<std::uint64_t>& lhs,
    const std::vector<std::uint64_t>& rhs) {
    std::vector<std::uint64_t> out(lhs.size());
    for (std::size_t tower = 0; tower < context.coeff_moduli.size(); ++tower) {
        const std::uint64_t modulus = context.coeff_moduli[tower];
        const std::size_t base = tower * context.poly_modulus_degree;
        for (std::size_t i = 0; i < context.poly_modulus_degree; ++i)
            out[base + i] = ckks_matrix::gpu::add_mod_u64(lhs[base + i], rhs[base + i], modulus);
    }
    return out;
}

std::vector<std::uint64_t> cpu_sub(
    const ckks_matrix::gpu::GpuCkksContext& context,
    const std::vector<std::uint64_t>& lhs,
    const std::vector<std::uint64_t>& rhs) {
    std::vector<std::uint64_t> out(lhs.size());
    for (std::size_t tower = 0; tower < context.coeff_moduli.size(); ++tower) {
        const std::uint64_t modulus = context.coeff_moduli[tower];
        const std::size_t base = tower * context.poly_modulus_degree;
        for (std::size_t i = 0; i < context.poly_modulus_degree; ++i)
            out[base + i] = ckks_matrix::gpu::sub_mod_u64(lhs[base + i], rhs[base + i], modulus);
    }
    return out;
}

std::vector<std::uint64_t> cpu_mul(
    const ckks_matrix::gpu::GpuCkksContext& context,
    const std::vector<std::uint64_t>& lhs,
    const std::vector<std::uint64_t>& rhs) {
    std::vector<std::uint64_t> out(lhs.size());
    for (std::size_t tower = 0; tower < context.coeff_moduli.size(); ++tower) {
        const std::uint64_t modulus = context.coeff_moduli[tower];
        const std::size_t base = tower * context.poly_modulus_degree;
        for (std::size_t i = 0; i < context.poly_modulus_degree; ++i)
            out[base + i] = ckks_matrix::gpu::multiply_mod_u64(lhs[base + i], rhs[base + i], modulus);
    }
    return out;
}

std::vector<std::uint64_t> cpu_naive_forward_negacyclic_ntt(
    const ckks_matrix::gpu::GpuCkksContext& context,
    const std::vector<std::uint64_t>& input) {
    const std::size_t n = context.poly_modulus_degree;
    std::vector<std::uint64_t> out(input.size(), 0);
    for (std::size_t tower = 0; tower < context.coeff_moduli.size(); ++tower) {
        const std::uint64_t modulus = context.coeff_moduli[tower];
        const auto* omega_powers = context.ntt_roots.data() + tower * n;
        const auto* psi_powers = context.twist_roots.data() + tower * n;
        const std::size_t base = tower * n;
        for (std::size_t j = 0; j < n; ++j) {
            std::uint64_t acc = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint64_t twisted =
                    ckks_matrix::gpu::multiply_mod_u64(input[base + i], psi_powers[i], modulus);
                const std::uint64_t omega =
                    omega_powers[(i * j) % n];
                const std::uint64_t term =
                    ckks_matrix::gpu::multiply_mod_u64(twisted, omega, modulus);
                acc = ckks_matrix::gpu::add_mod_u64(acc, term, modulus);
            }
            out[base + j] = acc;
        }
    }
    return out;
}

void test_context_summary(const ckks_matrix::gpu::GpuCkksContext& context) {
    std::cout << "GPU CKKS context N=" << context.poly_modulus_degree
              << ", towers=" << context.coeff_moduli.size() << ", moduli={";
    for (std::size_t i = 0; i < context.coeff_moduli.size(); ++i) {
        if (i != 0)
            std::cout << ",";
        std::cout << context.coeff_moduli[i];
    }
    std::cout << "}\n";
}

using RlweComponents = std::vector<std::vector<std::uint64_t>>;

std::vector<RlweComponents> make_random_rlwe_components(
    const ckks_matrix::gpu::GpuCkksContext& context,
    std::size_t strip_count,
    std::uint64_t seed) {
    std::vector<RlweComponents> ciphertexts(strip_count);
    for (std::size_t strip = 0; strip < strip_count; ++strip) {
        ciphertexts[strip].assign(2, std::vector<std::uint64_t>(context.rns_word_count()));
        for (std::size_t component = 0; component < 2; ++component) {
            for (std::size_t tower = 0; tower < context.coeff_moduli.size(); ++tower) {
                const std::uint64_t modulus = context.coeff_moduli[tower];
                const std::size_t base = tower * context.poly_modulus_degree;
                for (std::size_t i = 0; i < context.poly_modulus_degree; ++i)
                    ciphertexts[strip][component][base + i] =
                        splitmix64(seed) % modulus;
            }
        }
    }
    return ciphertexts;
}

void cpu_decompose_rlwe_to_mlwe(
    const ckks_matrix::gpu::GpuCkksContext& context,
    const std::vector<RlweComponents>& ciphertexts,
    std::size_t rows,
    std::size_t cols,
    std::size_t rows_per_ciphertext,
    std::vector<std::vector<std::uint64_t>>& a_towers,
    std::vector<std::vector<std::uint64_t>>& b_towers) {
    const std::size_t degree = context.poly_modulus_degree;
    const std::size_t tower_count = context.coeff_moduli.size();
    a_towers.assign(tower_count, std::vector<std::uint64_t>(rows * degree, 0));
    b_towers.assign(tower_count, std::vector<std::uint64_t>(rows * cols, 0));

    for (std::size_t strip = 0; strip < ciphertexts.size(); ++strip) {
        const auto& b = ciphertexts[strip][0];
        const auto& a = ciphertexts[strip][1];
        for (std::size_t tower = 0; tower < tower_count; ++tower) {
            const std::uint64_t modulus = context.coeff_moduli[tower];
            const std::size_t tower_base = tower * degree;
            for (std::size_t row_in_strip = 0;
                 row_in_strip < rows_per_ciphertext;
                 ++row_in_strip) {
                const std::size_t row = strip * rows_per_ciphertext + row_in_strip;
                if (row >= rows)
                    break;
                for (std::size_t h = 0; h < cols; ++h) {
                    b_towers[tower][row * cols + h] =
                        b[tower_base + h * rows_per_ciphertext + row_in_strip];
                }
                for (std::size_t component = 0;
                     component < rows_per_ciphertext;
                     ++component) {
                    for (std::size_t h = 0; h < cols; ++h) {
                        std::uint64_t value = 0;
                        if (row_in_strip >= component) {
                            const std::size_t src_residue = row_in_strip - component;
                            value = a[tower_base + h * rows_per_ciphertext + src_residue];
                        } else {
                            const std::size_t src_residue =
                                rows_per_ciphertext + row_in_strip - component;
                            if (h == 0) {
                                value = a[tower_base + (cols - 1) * rows_per_ciphertext +
                                          src_residue];
                                if (value != 0)
                                    value = modulus - value;
                            } else {
                                value = a[tower_base + (h - 1) * rows_per_ciphertext +
                                          src_residue];
                            }
                        }
                        a_towers[tower][row * degree + component * cols + h] = value;
                    }
                }
            }
        }
    }
}

void require_towers_equal(
    const char* name,
    const std::vector<std::vector<std::uint64_t>>& actual,
    const std::vector<std::vector<std::uint64_t>>& expected) {
    if (actual.size() != expected.size())
        throw std::runtime_error(std::string(name) + " tower count mismatch");
    std::size_t entries = 0;
    for (std::size_t tower = 0; tower < actual.size(); ++tower) {
        if (actual[tower].size() != expected[tower].size())
            throw std::runtime_error(std::string(name) + " tower size mismatch");
        entries += actual[tower].size();
        for (std::size_t i = 0; i < actual[tower].size(); ++i) {
            if (actual[tower][i] != expected[tower][i]) {
                std::cerr << name << " mismatch at tower=" << tower
                          << ", index=" << i
                          << ": actual=" << actual[tower][i]
                          << ", expected=" << expected[tower][i] << '\n';
                throw std::runtime_error(std::string(name) + " mismatch");
            }
        }
    }
    std::cout << name << " ok, entries=" << entries << '\n';
}

void run_rlwe_to_mlwe_decompose_case(
    const ckks_matrix::gpu::GpuCkksContext& context,
    bool ntt_form) {
    const std::size_t rows = 8;
    const std::size_t cols = 4;
    const std::size_t rows_per_ciphertext = 4;
    const std::size_t strip_count = rows / rows_per_ciphertext;
    auto coeff_ciphertexts = make_random_rlwe_components(
        context, strip_count, ntt_form ? 0xD1CEB00CU : 0xC0FFEEU);

    std::vector<std::vector<std::uint64_t>> expected_a;
    std::vector<std::vector<std::uint64_t>> expected_b;
    cpu_decompose_rlwe_to_mlwe(
        context, coeff_ciphertexts, rows, cols, rows_per_ciphertext,
        expected_a, expected_b);

    std::vector<ckks_matrix::gpu::GpuDeviceRlweCiphertext> device_ciphertexts;
    device_ciphertexts.reserve(strip_count);
    for (auto components : coeff_ciphertexts) {
        if (ntt_form) {
            for (auto& component : components)
                ckks_matrix::gpu::gpu_forward_seal_ntt_inplace(context, component);
        }
        device_ciphertexts.push_back(
            ckks_matrix::gpu::gpu_upload_rlwe_ciphertext(
                context, components, ntt_form, 1.0));
    }
    std::vector<const ckks_matrix::gpu::GpuDeviceRlweCiphertext*> raw;
    raw.reserve(strip_count);
    for (const auto& ciphertext : device_ciphertexts)
        raw.push_back(&ciphertext);

    auto device_mlwe = ckks_matrix::gpu::gpu_decompose_rlwe_ciphertexts_to_mlwe(
        context, raw, rows, cols, rows_per_ciphertext, 1.0);
    std::vector<std::vector<std::uint64_t>> actual_a;
    std::vector<std::vector<std::uint64_t>> actual_b;
    ckks_matrix::gpu::gpu_download_mlwe_ciphertext(
        device_mlwe, actual_a, actual_b);

    require_towers_equal(
        ntt_form ? "gpu_rlwe_to_mlwe_ntt_b" : "gpu_rlwe_to_mlwe_coeff_b",
        actual_b, expected_b);
    require_towers_equal(
        ntt_form ? "gpu_rlwe_to_mlwe_ntt_a" : "gpu_rlwe_to_mlwe_coeff_a",
        actual_a, expected_a);
}

void run_rlwe_evaluator_primitive_case(
    const ckks_matrix::gpu::GpuCkksContext& context) {
    RlweComponents lhs{
        make_random_poly(context, 0xAADD0001ULL),
        make_random_poly(context, 0xAADD0002ULL)};
    RlweComponents rhs{
        make_random_poly(context, 0xBBEE0001ULL),
        make_random_poly(context, 0xBBEE0002ULL)};

    auto d_lhs = ckks_matrix::gpu::gpu_upload_rlwe_ciphertext(
        context, lhs, true, 2.0);
    auto d_rhs = ckks_matrix::gpu::gpu_upload_rlwe_ciphertext(
        context, rhs, true, 3.0);

    auto d_sum = ckks_matrix::gpu::gpu_clone_rlwe_ciphertext(d_lhs);
    ckks_matrix::gpu::gpu_add_rlwe_ciphertext_inplace(context, d_sum, d_rhs);
    const auto sum = ckks_matrix::gpu::gpu_download_rlwe_ciphertext(d_sum);
    require_equal("gpu_rlwe_add_c0", sum[0], cpu_add(context, lhs[0], rhs[0]));
    require_equal("gpu_rlwe_add_c1", sum[1], cpu_add(context, lhs[1], rhs[1]));

    auto d_product = ckks_matrix::gpu::gpu_multiply_rlwe_ciphertexts_ntt(
        context, d_lhs, d_rhs);
    const auto product =
        ckks_matrix::gpu::gpu_download_rlwe_ciphertext(d_product);
    require_equal("gpu_rlwe_mul_c0", product[0], cpu_mul(context, lhs[0], rhs[0]));
    auto expected_c1 = cpu_add(
        context, cpu_mul(context, lhs[0], rhs[1]),
        cpu_mul(context, lhs[1], rhs[0]));
    require_equal("gpu_rlwe_mul_c1", product[1], expected_c1);
    require_equal("gpu_rlwe_mul_c2", product[2], cpu_mul(context, lhs[1], rhs[1]));

    auto d_rescaled =
        ckks_matrix::gpu::gpu_rescale_rlwe_ciphertext_to_next(context, d_lhs);
    const auto rescaled =
        ckks_matrix::gpu::gpu_download_rlwe_ciphertext(d_rescaled);
    for (std::size_t component = 0; component < lhs.size(); ++component) {
        auto d_poly = ckks_matrix::gpu::gpu_upload_rns_poly(
            context, lhs[component]);
        auto d_expected =
            ckks_matrix::gpu::gpu_rescale_ntt_poly_to_next_device(
                context, d_poly);
        const auto expected =
            ckks_matrix::gpu::gpu_download_rns_poly(d_expected);
        require_equal(component == 0 ? "gpu_rlwe_rescale_c0"
                                     : "gpu_rlwe_rescale_c1",
                      rescaled[component], expected);
    }
}

}  // namespace

int main() {
    const auto small = ckks_matrix::gpu::make_gpu_ckks_context(16, {30, 31});
    test_context_summary(small);
    const auto a = make_random_poly(small, 0xA0A0A0A0ULL);
    const auto b = make_random_poly(small, 0xB0B0B0B0ULL);

    auto gpu_add = a;
    ckks_matrix::gpu::gpu_rns_add_inplace(small, gpu_add, b);
    require_equal("gpu_rns_add", gpu_add, cpu_add(small, a, b));

    auto gpu_sub = a;
    ckks_matrix::gpu::gpu_rns_sub_inplace(small, gpu_sub, b);
    require_equal("gpu_rns_sub", gpu_sub, cpu_sub(small, a, b));

    auto gpu_mul = a;
    ckks_matrix::gpu::gpu_rns_multiply_inplace(small, gpu_mul, b);
    require_equal("gpu_rns_multiply", gpu_mul, cpu_mul(small, a, b));

    auto gpu_ntt = a;
    ckks_matrix::gpu::gpu_forward_negacyclic_ntt_inplace(small, gpu_ntt);
    require_equal("gpu_forward_negacyclic_ntt", gpu_ntt,
                  cpu_naive_forward_negacyclic_ntt(small, a));

    ckks_matrix::gpu::gpu_inverse_negacyclic_ntt_inplace(small, gpu_ntt);
    require_equal("gpu_inverse_negacyclic_ntt_roundtrip", gpu_ntt, a);
    run_rlwe_to_mlwe_decompose_case(small, false);
    run_rlwe_to_mlwe_decompose_case(small, true);
    run_rlwe_evaluator_primitive_case(small);

    const auto linear = ckks_matrix::gpu::make_gpu_ckks_context(8192, {60, 40, 60});
    test_context_summary(linear);
    auto roundtrip = make_random_poly(linear, 0xC0DEC0DEULL);
    const auto original = roundtrip;
    ckks_matrix::gpu::gpu_forward_negacyclic_ntt_inplace(linear, roundtrip);
    ckks_matrix::gpu::gpu_inverse_negacyclic_ntt_inplace(linear, roundtrip);
    require_equal("gpu_ntt_roundtrip_N8192", roundtrip, original);

    std::cout << "GPU CKKS core correctness checks passed." << std::endl;
    return 0;
}
