#include "cuda_ppmm.hpp"
#include "modular_arith.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check_cuda(cudaError_t status, const char* op) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(op) + " failed: " + cudaGetErrorString(status));
}

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

std::vector<int64_t> make_signed_values(size_t count, uint64_t seed) {
    std::vector<int64_t> values(count);
    for (size_t i = 0; i < count; ++i) {
        const uint64_t raw = splitmix64(seed);
        const int64_t centered = static_cast<int64_t>(raw % 2000001ULL) - 1000000LL;
        values[i] = centered * static_cast<int64_t>((raw >> 24) % 1024ULL + 1ULL);
    }
    return values;
}

std::vector<uint64_t> make_residue_values(size_t count, uint64_t modulus, uint64_t seed) {
    std::vector<uint64_t> values(count);
    for (size_t i = 0; i < count; ++i)
        values[i] = splitmix64(seed) % modulus;
    return values;
}

std::vector<uint64_t> exact_signed_times_unsigned(
    const std::vector<int64_t>& left,
    const std::vector<uint64_t>& right,
    const ckks_matrix::MontgomeryReducer& reducer,
    size_t rows,
    size_t shared,
    size_t cols) {
    std::vector<uint64_t> result(rows * cols, 0);
    for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < cols; ++col) {
            uint64_t acc = 0;
            for (size_t inner = 0; inner < shared; ++inner) {
                const uint64_t lhs = ckks_matrix::signed_to_mod(left[row * shared + inner], reducer.modulus);
                const uint64_t rhs = right[inner * cols + col];
                acc = ckks_matrix::add_mod(acc, reducer.multiply(lhs, rhs), reducer.modulus);
            }
            result[row * cols + col] = acc;
        }
    }
    return result;
}

std::vector<uint64_t> exact_unsigned_times_signed(
    const std::vector<uint64_t>& left,
    const std::vector<int64_t>& right,
    const ckks_matrix::MontgomeryReducer& reducer,
    size_t rows,
    size_t shared,
    size_t cols) {
    std::vector<uint64_t> result(rows * cols, 0);
    for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < cols; ++col) {
            uint64_t acc = 0;
            for (size_t inner = 0; inner < shared; ++inner) {
                const uint64_t lhs = left[row * shared + inner];
                const uint64_t rhs = ckks_matrix::signed_to_mod(right[inner * cols + col], reducer.modulus);
                acc = ckks_matrix::add_mod(acc, reducer.multiply(lhs, rhs), reducer.modulus);
            }
            result[row * cols + col] = acc;
        }
    }
    return result;
}

std::vector<uint64_t> exact_unsigned_times_unsigned(
    const std::vector<uint64_t>& left,
    const std::vector<uint64_t>& right,
    const ckks_matrix::MontgomeryReducer& reducer,
    size_t rows,
    size_t shared,
    size_t cols) {
    std::vector<uint64_t> result(rows * cols, 0);
    for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < cols; ++col) {
            uint64_t acc = 0;
            for (size_t inner = 0; inner < shared; ++inner) {
                const uint64_t lhs = left[row * shared + inner];
                const uint64_t rhs = right[inner * cols + col];
                acc = ckks_matrix::add_mod(acc, reducer.multiply(lhs, rhs), reducer.modulus);
            }
            result[row * cols + col] = acc;
        }
    }
    return result;
}

void require_equal(const char* name, const std::vector<uint64_t>& actual, const std::vector<uint64_t>& expected) {
    if (actual.size() != expected.size())
        throw std::runtime_error(std::string(name) + " size mismatch");
    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            std::cerr << name << " mismatch at index " << i
                      << ": actual=" << actual[i]
                      << ", expected=" << expected[i] << '\n';
            throw std::runtime_error(std::string(name) + " mismatch");
        }
    }
    std::cout << name << " ok, entries=" << actual.size() << '\n';
}

using DeviceSignedUnsignedFn = void (*)(
    const uint64_t*,
    const std::vector<int64_t>&,
    const ckks_matrix::MontgomeryReducer&,
    uint64_t*,
    size_t,
    size_t,
    size_t);

std::vector<uint64_t> compute_device_signed_times_unsigned(
    DeviceSignedUnsignedFn fn,
    const std::vector<uint64_t>& tower,
    const std::vector<int64_t>& encoded_u,
    const ckks_matrix::MontgomeryReducer& reducer,
    size_t rows,
    size_t shared,
    size_t cols) {
    uint64_t* d_tower = nullptr;
    uint64_t* d_result = nullptr;
    const size_t tower_bytes = tower.size() * sizeof(uint64_t);
    const size_t result_words = rows * cols;
    const size_t result_bytes = result_words * sizeof(uint64_t);
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_tower), tower_bytes), "cudaMalloc tower");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_result), result_bytes), "cudaMalloc result");
    check_cuda(cudaMemcpy(d_tower, tower.data(), tower_bytes, cudaMemcpyHostToDevice),
               "cudaMemcpy tower");
    fn(d_tower, encoded_u, reducer, d_result, rows, shared, cols);
    std::vector<uint64_t> result(result_words);
    check_cuda(cudaMemcpy(result.data(), d_result, result_bytes, cudaMemcpyDeviceToHost),
               "cudaMemcpy result");
    cudaFree(d_result);
    cudaFree(d_tower);
    return result;
}

}  // namespace

int main() {
#if !defined(CKKS_MATRIX_USE_CUDA_PPMM)
    std::cerr << "demo_cuda_ppmm_correctness requires CKKS_MATRIX_USE_CUDA_PPMM." << std::endl;
    return 1;
#else
    if (!ckks_matrix::cuda_ppmm::is_enabled()) {
        std::cerr << "CUDA PP-MM is not enabled or no CUDA device is visible." << std::endl;
        return 1;
    }

    const uint64_t modulus = 1152921504606830593ULL;
    const ckks_matrix::MontgomeryReducer reducer(modulus);

    {
        constexpr size_t rows = 9;
        constexpr size_t shared = 17;
        constexpr size_t cols = 11;
        const auto encoded_u = make_signed_values(rows * shared, 0xC001C0DEULL);
        const auto tower = make_residue_values(shared * cols, modulus, 0xA11CEULL);
        std::vector<uint64_t> actual;
        ckks_matrix::cuda_ppmm::compute_ub_tower(tower, encoded_u, reducer, actual, rows, shared, cols);
        const auto expected = exact_signed_times_unsigned(encoded_u, tower, reducer, rows, shared, cols);
        require_equal("compute_ub_tower", actual, expected);
        const auto device_actual = compute_device_signed_times_unsigned(
            ckks_matrix::cuda_ppmm::compute_ub_tower_device_to_device,
            tower, encoded_u, reducer, rows, shared, cols);
        require_equal("compute_ub_tower_device_to_device", device_actual, expected);
    }

    {
        constexpr size_t rows = 7;
        constexpr size_t shared = 13;
        constexpr size_t poly_degree = 19;
        const auto encoded_u = make_signed_values(rows * shared, 0x12345678ULL);
        const auto tower = make_residue_values(shared * poly_degree, modulus, 0x87654321ULL);
        std::vector<uint64_t> actual;
        ckks_matrix::cuda_ppmm::compute_ua_tower(tower, encoded_u, reducer, actual, rows, shared, poly_degree);
        const auto expected = exact_signed_times_unsigned(encoded_u, tower, reducer, rows, shared, poly_degree);
        require_equal("compute_ua_tower", actual, expected);
        const auto device_actual = compute_device_signed_times_unsigned(
            ckks_matrix::cuda_ppmm::compute_ua_tower_device_to_device,
            tower, encoded_u, reducer, rows, shared, poly_degree);
        require_equal("compute_ua_tower_device_to_device", device_actual, expected);
    }

    {
        constexpr size_t rows = 8;
        constexpr size_t shared = 15;
        constexpr size_t cols = 10;
        const auto left = make_residue_values(rows * shared, modulus, 0xBADC0FFEEULL);
        const auto right = make_signed_values(shared * cols, 0xFACEFEEDULL);
        std::vector<uint64_t> actual;
        ckks_matrix::cuda_ppmm::compute_right_multiply_tower(left, right, reducer, actual, rows, shared, cols);
        const auto expected = exact_unsigned_times_signed(left, right, reducer, rows, shared, cols);
        require_equal("compute_right_multiply_tower", actual, expected);
    }

    {
        constexpr size_t rows = 6;
        constexpr size_t shared = 14;
        constexpr size_t cols = 9;
        const auto left = make_residue_values(rows * shared, modulus, 0x51515151ULL);
        const auto right = make_residue_values(shared * cols, modulus, 0x61616161ULL);
        std::vector<uint64_t> actual;
        ckks_matrix::cuda_ppmm::compute_unsigned_matrix_product(left, right, reducer, actual, rows, shared, cols);
        const auto expected = exact_unsigned_times_unsigned(left, right, reducer, rows, shared, cols);
        require_equal("compute_unsigned_matrix_product", actual, expected);
    }

    std::cout << "CUDA PP-MM correctness checks passed." << std::endl;
    return 0;
#endif
}
