#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ckks_matrix::gpu {

struct GpuCkksContext {
    std::size_t poly_modulus_degree = 0;
    std::vector<int> coeff_modulus_bits;
    std::vector<std::uint64_t> coeff_moduli;
    std::vector<std::uint64_t> ntt_roots;
    std::vector<std::uint64_t> inverse_ntt_roots;
    std::vector<std::uint64_t> twist_roots;
    std::vector<std::uint64_t> inverse_twist_roots;
    std::vector<std::uint64_t> seal_ntt_roots;
    std::vector<std::uint64_t> seal_inverse_ntt_roots;
    std::vector<std::uint64_t> inverse_degree_mod;
    std::vector<std::uint32_t> bit_reverse;

    std::size_t coeff_modulus_size() const { return coeff_moduli.size(); }
    std::size_t rns_word_count() const {
        return poly_modulus_degree * coeff_moduli.size();
    }
};

struct GpuRnsPolynomial {
    std::size_t poly_modulus_degree = 0;
    std::vector<std::uint64_t> coeff_moduli;
    std::vector<std::uint64_t> coeffs;
    bool is_ntt_form = false;
};

struct GpuCiphertext {
    std::vector<GpuRnsPolynomial> components;
    double scale = 1.0;
    std::size_t chain_index = 0;
};

class GpuDeviceRnsPolynomial {
public:
    GpuDeviceRnsPolynomial() = default;
    GpuDeviceRnsPolynomial(std::size_t poly_modulus_degree, std::size_t tower_count);
    ~GpuDeviceRnsPolynomial();

    GpuDeviceRnsPolynomial(const GpuDeviceRnsPolynomial&) = delete;
    GpuDeviceRnsPolynomial& operator=(const GpuDeviceRnsPolynomial&) = delete;

    GpuDeviceRnsPolynomial(GpuDeviceRnsPolynomial&& other) noexcept;
    GpuDeviceRnsPolynomial& operator=(GpuDeviceRnsPolynomial&& other) noexcept;

    std::size_t poly_modulus_degree() const { return poly_modulus_degree_; }
    std::size_t tower_count() const { return tower_count_; }
    std::size_t word_count() const { return poly_modulus_degree_ * tower_count_; }
    std::uint64_t* data() { return data_; }
    const std::uint64_t* data() const { return data_; }
    bool empty() const { return data_ == nullptr; }

private:
    void release();

    std::size_t poly_modulus_degree_ = 0;
    std::size_t tower_count_ = 0;
    std::uint64_t* data_ = nullptr;
};

class GpuDeviceUint64Buffer {
public:
    GpuDeviceUint64Buffer() = default;
    explicit GpuDeviceUint64Buffer(std::size_t word_count);
    ~GpuDeviceUint64Buffer();

    GpuDeviceUint64Buffer(const GpuDeviceUint64Buffer&) = delete;
    GpuDeviceUint64Buffer& operator=(const GpuDeviceUint64Buffer&) = delete;

    GpuDeviceUint64Buffer(GpuDeviceUint64Buffer&& other) noexcept;
    GpuDeviceUint64Buffer& operator=(GpuDeviceUint64Buffer&& other) noexcept;

    std::size_t word_count() const { return word_count_; }
    std::uint64_t* data() { return data_; }
    const std::uint64_t* data() const { return data_; }
    bool empty() const { return data_ == nullptr; }

private:
    void release();

    std::size_t word_count_ = 0;
    std::uint64_t* data_ = nullptr;
};

class GpuDeviceRlweCiphertext {
public:
    GpuDeviceRlweCiphertext() = default;
    GpuDeviceRlweCiphertext(
        std::size_t component_count,
        std::size_t poly_modulus_degree,
        std::size_t tower_count);
    ~GpuDeviceRlweCiphertext();

    GpuDeviceRlweCiphertext(const GpuDeviceRlweCiphertext&) = delete;
    GpuDeviceRlweCiphertext& operator=(const GpuDeviceRlweCiphertext&) = delete;

    GpuDeviceRlweCiphertext(GpuDeviceRlweCiphertext&& other) noexcept;
    GpuDeviceRlweCiphertext& operator=(GpuDeviceRlweCiphertext&& other) noexcept;

    std::size_t component_count() const { return component_count_; }
    std::size_t poly_modulus_degree() const { return poly_modulus_degree_; }
    std::size_t tower_count() const { return tower_count_; }
    std::size_t words_per_component() const { return poly_modulus_degree_ * tower_count_; }
    std::size_t word_count() const { return component_count_ * words_per_component(); }
    std::uint64_t* data() { return data_; }
    const std::uint64_t* data() const { return data_; }
    std::uint64_t* component_data(std::size_t component) {
        return data_ + component * words_per_component();
    }
    const std::uint64_t* component_data(std::size_t component) const {
        return data_ + component * words_per_component();
    }
    bool empty() const { return data_ == nullptr; }
    bool is_ntt_form = false;
    double scale = 1.0;

private:
    void release();

    std::size_t component_count_ = 0;
    std::size_t poly_modulus_degree_ = 0;
    std::size_t tower_count_ = 0;
    std::uint64_t* data_ = nullptr;
};

class GpuDeviceMlweMatrixCiphertext {
public:
    GpuDeviceMlweMatrixCiphertext() = default;
    GpuDeviceMlweMatrixCiphertext(
        std::size_t rows,
        std::size_t cols,
        std::size_t poly_modulus_degree,
        std::size_t tower_count,
        bool allocate_a);
    ~GpuDeviceMlweMatrixCiphertext();

    GpuDeviceMlweMatrixCiphertext(const GpuDeviceMlweMatrixCiphertext&) = delete;
    GpuDeviceMlweMatrixCiphertext& operator=(const GpuDeviceMlweMatrixCiphertext&) = delete;

    GpuDeviceMlweMatrixCiphertext(GpuDeviceMlweMatrixCiphertext&& other) noexcept;
    GpuDeviceMlweMatrixCiphertext& operator=(GpuDeviceMlweMatrixCiphertext&& other) noexcept;

    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }
    std::size_t poly_modulus_degree() const { return poly_modulus_degree_; }
    std::size_t tower_count() const { return tower_count_; }
    std::size_t a_words_per_tower() const { return rows_ * poly_modulus_degree_; }
    std::size_t b_words_per_tower() const { return rows_ * cols_; }
    std::size_t a_word_count() const { return tower_count_ * a_words_per_tower(); }
    std::size_t b_word_count() const { return tower_count_ * b_words_per_tower(); }
    bool has_a() const { return a_data_ != nullptr; }
    std::uint64_t* a_data() { return a_data_; }
    const std::uint64_t* a_data() const { return a_data_; }
    std::uint64_t* b_data() { return b_data_; }
    const std::uint64_t* b_data() const { return b_data_; }
    std::uint64_t* a_tower_data(std::size_t tower) {
        return a_data_ + tower * a_words_per_tower();
    }
    const std::uint64_t* a_tower_data(std::size_t tower) const {
        return a_data_ + tower * a_words_per_tower();
    }
    std::uint64_t* b_tower_data(std::size_t tower) {
        return b_data_ + tower * b_words_per_tower();
    }
    const std::uint64_t* b_tower_data(std::size_t tower) const {
        return b_data_ + tower * b_words_per_tower();
    }
    double scale = 1.0;

private:
    void release();

    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::size_t poly_modulus_degree_ = 0;
    std::size_t tower_count_ = 0;
    std::uint64_t* a_data_ = nullptr;
    std::uint64_t* b_data_ = nullptr;
};

GpuCkksContext make_gpu_ckks_context(
    std::size_t poly_modulus_degree,
    const std::vector<int>& coeff_modulus_bits);

GpuCkksContext make_gpu_ckks_context_from_moduli(
    std::size_t poly_modulus_degree,
    const std::vector<std::uint64_t>& coeff_moduli);

GpuCkksContext make_gpu_ckks_context_from_moduli(
    std::size_t poly_modulus_degree,
    const std::vector<std::uint64_t>& coeff_moduli,
    const std::vector<int>& coeff_modulus_bits);

GpuCkksContext make_gpu_ckks_context_extend_moduli(
    std::size_t poly_modulus_degree,
    const std::vector<std::uint64_t>& coeff_moduli_prefix,
    const std::vector<int>& coeff_modulus_bits_prefix,
    int extra_modulus_bits);

std::uint64_t add_mod_u64(std::uint64_t a, std::uint64_t b, std::uint64_t modulus);
std::uint64_t sub_mod_u64(std::uint64_t a, std::uint64_t b, std::uint64_t modulus);
std::uint64_t multiply_mod_u64(std::uint64_t a, std::uint64_t b, std::uint64_t modulus);
std::uint64_t pow_mod_u64(std::uint64_t base, std::uint64_t exponent, std::uint64_t modulus);

}  // namespace ckks_matrix::gpu
