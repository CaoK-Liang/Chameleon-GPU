#include "gpu_ckks_core.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>

namespace ckks_matrix::gpu {
namespace {

void check_cuda(cudaError_t status, const char* op) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(op) + " failed: " + cudaGetErrorString(status));
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* name) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
        throw std::overflow_error(std::string(name) + " size overflow");
    return a * b;
}

void validate_poly_shape(const GpuCkksContext& context, const std::vector<std::uint64_t>& poly) {
    if (poly.size() != context.rns_word_count())
        throw std::invalid_argument("unexpected GPU RNS polynomial size");
}

void validate_poly_shape(const GpuCkksContext& context, std::size_t word_count) {
    if (word_count != context.rns_word_count())
        throw std::invalid_argument("unexpected GPU RNS polynomial size");
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count = 0) : count_(count) {
        if (count_ != 0) {
            check_cuda(cudaMalloc(reinterpret_cast<void**>(&ptr_),
                                  checked_mul(count_, sizeof(T), "device allocation")),
                       "cudaMalloc");
        }
    }

    ~DeviceBuffer() {
        if (ptr_ != nullptr)
            cudaFree(ptr_);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() { return ptr_; }
    const T* get() const { return ptr_; }
    std::size_t count() const { return count_; }

    void ensure(std::size_t count) {
        if (count <= count_)
            return;
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
        count_ = count;
        if (count_ != 0) {
            check_cuda(cudaMalloc(reinterpret_cast<void**>(&ptr_),
                                  checked_mul(count_, sizeof(T), "device allocation")),
                       "cudaMalloc");
        }
    }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

__device__ std::uint64_t add_mod_device(
    std::uint64_t a, std::uint64_t b, std::uint64_t modulus) {
    const std::uint64_t sum = a + b;
    return (sum >= modulus || sum < a) ? sum - modulus : sum;
}

__device__ std::uint64_t sub_mod_device(
    std::uint64_t a, std::uint64_t b, std::uint64_t modulus) {
    return a >= b ? a - b : modulus - (b - a);
}

__device__ std::uint64_t mul_mod_device(
    std::uint64_t a, std::uint64_t b, std::uint64_t modulus) {
    return static_cast<std::uint64_t>(
        (static_cast<unsigned __int128>(a) * b) % modulus);
}

__device__ std::uint32_t reverse_bits_device(
    std::uint32_t value,
    int bit_count) {
    std::uint32_t result = 0;
    for (int i = 0; i < bit_count; ++i) {
        result = static_cast<std::uint32_t>((result << 1U) | (value & 1U));
        value >>= 1U;
    }
    return result;
}

__global__ void rns_add_kernel(
    std::uint64_t* lhs,
    const std::uint64_t* rhs,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const std::uint64_t modulus = moduli[index / degree];
    lhs[index] = add_mod_device(lhs[index], rhs[index], modulus);
}

__global__ void rns_sub_kernel(
    std::uint64_t* lhs,
    const std::uint64_t* rhs,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const std::uint64_t modulus = moduli[index / degree];
    lhs[index] = sub_mod_device(lhs[index], rhs[index], modulus);
}

__global__ void rlwe_negate_kernel(
    std::uint64_t* data,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t component_words,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const std::size_t local = index % component_words;
    const std::uint64_t modulus = moduli[local / degree];
    const std::uint64_t value = data[index];
    data[index] = value == 0 ? 0 : modulus - value;
}

__global__ void negacyclic_shift_kernel(
    std::uint64_t* output,
    const std::uint64_t* input,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t shift,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const std::size_t tower = index / degree;
    const std::size_t coeff = index - tower * degree;
    std::size_t shifted = coeff + shift;
    const bool negate = shifted >= degree;
    if (negate)
        shifted -= degree;
    const std::uint64_t modulus = moduli[tower];
    const std::uint64_t value = input[index];
    output[tower * degree + shifted] =
	        (negate && value != 0) ? modulus - value : value;
	}

__global__ void tweak_subring_butterfly_coeff_kernel(
    const std::uint64_t* even,
    const std::uint64_t* odd,
    std::uint64_t* sum,
    std::uint64_t* diff,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t tower_count,
    std::size_t component_words,
    std::size_t shift,
    bool exponent_negates,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t component = index / component_words;
    const std::size_t local = index - component * component_words;
    const std::size_t tower = local / degree;
    const std::size_t coeff = local - tower * degree;
    const std::uint64_t modulus = moduli[tower];

    const bool wrapped = coeff < shift;
    const std::size_t source_coeff =
        wrapped ? (coeff + degree - shift) : (coeff - shift);
    const std::size_t odd_index =
        (component * tower_count + tower) * degree + source_coeff;

    std::uint64_t odd_value = odd[odd_index];
    if ((wrapped ^ exponent_negates) && odd_value != 0) {
        odd_value = modulus - odd_value;
    }
    const std::uint64_t even_value = even[index];
    sum[index] = add_mod_device(even_value, odd_value, modulus);
    diff[index] = sub_mod_device(even_value, odd_value, modulus);
}

__global__ void rlwe_decrypt_size2_ntt_kernel(
    std::uint64_t* out,
    const std::uint64_t* c0,
    const std::uint64_t* c1,
    const std::uint64_t* secret_key_ntt,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const std::uint64_t modulus = moduli[index / degree];
    out[index] = add_mod_device(
        c0[index], mul_mod_device(c1[index], secret_key_ntt[index], modulus),
        modulus);
}

__global__ void rlwe_multiply_size2_ntt_kernel(
    std::uint64_t* out,
    const std::uint64_t* lhs,
    const std::uint64_t* rhs,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t component_words,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const std::size_t local = index % component_words;
    const std::uint64_t modulus = moduli[local / degree];
    const std::uint64_t lhs0 = lhs[local];
    const std::uint64_t lhs1 = lhs[component_words + local];
    const std::uint64_t rhs0 = rhs[local];
    const std::uint64_t rhs1 = rhs[component_words + local];
    out[local] = mul_mod_device(lhs0, rhs0, modulus);
    out[component_words + local] = add_mod_device(
        mul_mod_device(lhs0, rhs1, modulus),
        mul_mod_device(lhs1, rhs0, modulus),
        modulus);
    out[2 * component_words + local] =
        mul_mod_device(lhs1, rhs1, modulus);
}

__global__ void rns_mul_kernel(
    std::uint64_t* lhs,
    const std::uint64_t* rhs,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const std::uint64_t modulus = moduli[index / degree];
    lhs[index] = mul_mod_device(lhs[index], rhs[index], modulus);
}

__global__ void u64_buffer_add_mod_kernel(
    std::uint64_t* output,
    const std::uint64_t* lhs,
    const std::uint64_t* rhs,
    std::uint64_t modulus,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    output[index] = add_mod_device(lhs[index], rhs[index], modulus);
}

__global__ void rk_matrix_transpose_tower_kernel(
    const std::uint64_t* input,
    std::uint64_t* output,
    std::size_t dim,
    std::size_t subring_degree,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const std::size_t coeff = index % subring_degree;
    const std::size_t matrix_index = index / subring_degree;
    const std::size_t col = matrix_index % dim;
    const std::size_t row = matrix_index / dim;
    const std::size_t output_index =
        (col * dim + row) * subring_degree + coeff;
    output[output_index] = input[index];
}

__global__ void rk_matrix_multiply_ntt_tower_kernel(
    const std::uint64_t* lhs,
    const std::uint64_t* rhs,
    std::uint64_t* output,
    std::uint64_t modulus,
    std::size_t dim,
    std::size_t subring_degree,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const std::size_t freq = index % subring_degree;
    const std::size_t matrix_index = index / subring_degree;
    const std::size_t col = matrix_index % dim;
    const std::size_t row = matrix_index / dim;

    std::uint64_t acc = 0;
    for (std::size_t k = 0; k < dim; ++k) {
        const std::size_t lhs_index =
            (row * dim + k) * subring_degree + freq;
        const std::size_t rhs_index =
            (k * dim + col) * subring_degree + freq;
        const std::uint64_t product =
            mul_mod_device(lhs[lhs_index], rhs[rhs_index], modulus);
        acc = add_mod_device(acc, product, modulus);
    }
    output[index] = acc;
}

__device__ std::uint64_t rk_matrix_shifted_column_value(
    const std::uint64_t* input,
    std::size_t dim,
    std::size_t subring_degree,
    std::uint64_t modulus,
    std::size_t column,
    std::size_t output_row,
    std::size_t output_coeff,
    std::size_t monomial_exponent) {
    const std::size_t degree = dim * subring_degree;
    const std::size_t exponent_mod = monomial_exponent % (2 * degree);
    const bool exponent_negates = exponent_mod >= degree;
    const std::size_t shift = exponent_mod % degree;
    const std::size_t output_index = output_coeff * dim + output_row;
    const bool wrapped = output_index < shift;
    const std::size_t source_index =
        wrapped ? (output_index + degree - shift) : (output_index - shift);
    const std::size_t source_row = source_index % dim;
    const std::size_t source_coeff = source_index / dim;
    const std::size_t input_index =
        (source_row * dim + column) * subring_degree + source_coeff;
    std::uint64_t value = input[input_index];
    if ((wrapped ^ exponent_negates) && value != 0)
        value = modulus - value;
    return value;
}

__global__ void rk_matrix_cmt_prepare_tower_kernel(
    const std::uint64_t* input,
    std::uint64_t* output,
    std::uint64_t modulus,
    std::size_t dim,
    std::size_t subring_degree,
    int log_dim,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const std::size_t coeff = index % subring_degree;
    const std::size_t matrix_index = index / subring_degree;
    const std::size_t output_col = matrix_index % dim;
    const std::size_t row = matrix_index / dim;
    const std::size_t input_col =
        reverse_bits_device(static_cast<std::uint32_t>(output_col), log_dim);
    output[index] = rk_matrix_shifted_column_value(
        input, dim, subring_degree, modulus, input_col, row, coeff,
        input_col);
}

__global__ void rk_matrix_cmt_bit_reverse_tower_kernel(
    const std::uint64_t* input,
    std::uint64_t* output,
    std::size_t dim,
    std::size_t subring_degree,
    int log_dim,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const std::size_t coeff = index % subring_degree;
    const std::size_t matrix_index = index / subring_degree;
    const std::size_t output_col = matrix_index % dim;
    const std::size_t row = matrix_index / dim;
    const std::size_t input_col =
        reverse_bits_device(static_cast<std::uint32_t>(output_col), log_dim);
    const std::size_t input_index =
        (row * dim + input_col) * subring_degree + coeff;
    output[index] = input[input_index];
}

__global__ void rk_matrix_cmt_tweak_stage_tower_kernel(
    const std::uint64_t* input,
    std::uint64_t* output,
    std::uint64_t modulus,
    std::size_t dim,
    std::size_t subring_degree,
    std::size_t len,
    std::size_t stage_subring_degree,
    int sign,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const std::size_t coeff = index % subring_degree;
    const std::size_t matrix_index = index / subring_degree;
    const std::size_t col = matrix_index % dim;
    const std::size_t row = matrix_index / dim;
    const std::size_t half = len / 2;
    const std::size_t base = (col / len) * len;
    const std::size_t local = col - base;
    const std::size_t j = local % half;
    const std::size_t even_col = base + j;
    const std::size_t odd_col = base + half + j;
    const std::size_t degree = dim * subring_degree;
    const std::size_t raw_exponent =
        (2 * stage_subring_degree * j) % (2 * degree);
    const std::size_t exponent =
        (sign >= 0 || raw_exponent == 0)
            ? raw_exponent
            : (2 * degree - raw_exponent);

    const std::size_t even_index =
        (row * dim + even_col) * subring_degree + coeff;
    const std::uint64_t even_value = input[even_index];
    const std::uint64_t odd_value = rk_matrix_shifted_column_value(
        input, dim, subring_degree, modulus, odd_col, row, coeff, exponent);
    output[index] =
        local < half ? add_mod_device(even_value, odd_value, modulus)
                     : sub_mod_device(even_value, odd_value, modulus);
}

__global__ void rk_matrix_cmt_finalize_tower_kernel(
    const std::uint64_t* input,
    std::uint64_t* output,
    std::uint64_t modulus,
    std::size_t dim,
    std::size_t subring_degree,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const std::size_t coeff = index % subring_degree;
    const std::size_t matrix_index = index / subring_degree;
    const std::size_t col = matrix_index % dim;
    const std::size_t row = matrix_index / dim;
    const std::size_t degree = dim * subring_degree;
    const std::size_t exponent = col == 0 ? 0 : (2 * degree - col);
    output[index] = rk_matrix_shifted_column_value(
        input, dim, subring_degree, modulus, col, row, coeff, exponent);
}

__global__ void rk_matrix_column_to_rlwe_component_kernel(
    const std::uint64_t* input,
    std::uint64_t* output,
    std::size_t component,
    std::size_t tower,
    std::size_t tower_count,
    std::size_t dim,
    std::size_t subring_degree,
    std::size_t column,
    std::size_t total) {
    const std::size_t coeff_index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (coeff_index >= total)
        return;
    const std::size_t row = coeff_index % dim;
    const std::size_t coeff = coeff_index / dim;
    const std::size_t input_index =
        (row * dim + column) * subring_degree + coeff;
    const std::size_t output_index =
        (component * tower_count + tower) * total + coeff_index;
    output[output_index] = input[input_index];
}

__global__ void rlwe_component_to_rk_matrix_column_kernel(
    const std::uint64_t* input,
    std::uint64_t* output,
    std::size_t component,
    std::size_t tower,
    std::size_t tower_count,
    std::size_t dim,
    std::size_t subring_degree,
    std::size_t column,
    std::size_t total) {
    const std::size_t coeff_index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (coeff_index >= total)
        return;
    const std::size_t row = coeff_index % dim;
    const std::size_t coeff = coeff_index / dim;
    const std::size_t input_index =
        (component * tower_count + tower) * total + coeff_index;
    const std::size_t output_index =
        (row * dim + column) * subring_degree + coeff;
    output[output_index] = input[input_index];
}

__global__ void rk_pair_columns_to_rlwe_batch_coeff_kernel(
    const std::uint64_t* const* c0_towers,
    const std::uint64_t* const* c1_towers,
    const std::uint32_t* source_columns,
    const std::uint64_t* tower_multipliers,
    std::uint64_t* output,
    const std::uint64_t* moduli,
    std::size_t dim,
    std::size_t subring_degree,
    std::size_t tower_count,
    std::size_t batch_count,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t degree = dim * subring_degree;
    const std::size_t component_words = degree * tower_count;
    const std::size_t component = index / component_words;
    const std::size_t local = index - component * component_words;
    const std::size_t tower = local / degree;
    const std::size_t coeff_index = local - tower * degree;
    const std::size_t row = coeff_index % dim;
    const std::size_t coeff = coeff_index / dim;
    const std::size_t group = component / 2;
    const std::size_t part = component - group * 2;
    if (group >= batch_count)
        return;

    const std::size_t column =
        static_cast<std::size_t>(source_columns[group]);
    const std::size_t input_index =
        (row * dim + column) * subring_degree + coeff;
    const std::uint64_t* tower_data =
        part == 0 ? c0_towers[tower] : c1_towers[tower];
    std::uint64_t value = tower_data[input_index];
    const std::uint64_t multiplier = tower_multipliers[tower];
    if (multiplier != 1) {
        value = mul_mod_device(value, multiplier, moduli[tower]);
    }
    output[index] = value;
}

__global__ void rlwe_batch_coeff_to_rk_pair_columns_kernel(
    const std::uint64_t* input,
    std::uint64_t** c0_towers,
    std::uint64_t** c1_towers,
    const std::uint32_t* target_columns,
    std::size_t dim,
    std::size_t subring_degree,
    std::size_t tower_count,
    std::size_t batch_count,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t degree = dim * subring_degree;
    const std::size_t component_words = degree * tower_count;
    const std::size_t component = index / component_words;
    const std::size_t local = index - component * component_words;
    const std::size_t tower = local / degree;
    const std::size_t coeff_index = local - tower * degree;
    const std::size_t row = coeff_index % dim;
    const std::size_t coeff = coeff_index / dim;
    const std::size_t group = component / 2;
    const std::size_t part = component - group * 2;
    if (group >= batch_count)
        return;

    const std::size_t column =
        static_cast<std::size_t>(target_columns[group]);
    const std::size_t output_index =
        (row * dim + column) * subring_degree + coeff;
    std::uint64_t* tower_data =
        part == 0 ? c0_towers[tower] : c1_towers[tower];
    tower_data[output_index] = input[index];
}

__global__ void multiply_by_table_kernel(
    std::uint64_t* poly,
    const std::uint64_t* table,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const std::size_t tower = index / degree;
    const std::size_t coeff = index - tower * degree;
    poly[index] = mul_mod_device(poly[index], table[tower * degree + coeff], moduli[tower]);
}

__global__ void multiply_by_tower_scalar_kernel(
    std::uint64_t* poly,
    const std::uint64_t* scalars,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const std::size_t tower = index / degree;
    poly[index] = mul_mod_device(poly[index], scalars[tower], moduli[tower]);
}

__global__ void bit_reverse_kernel(
    std::uint64_t* poly,
    const std::uint32_t* bit_reverse,
    std::size_t degree,
    std::size_t tower_count) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = degree * tower_count;
    if (index >= total)
        return;
    const std::size_t tower = index / degree;
    const std::size_t coeff = index - tower * degree;
    const std::size_t reversed = bit_reverse[coeff];
    if (coeff < reversed) {
        const std::size_t other = tower * degree + reversed;
        const std::uint64_t tmp = poly[index];
        poly[index] = poly[other];
        poly[other] = tmp;
    }
}

__global__ void ntt_stage_kernel(
    std::uint64_t* poly,
    const std::uint64_t* roots,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t half_size,
    std::size_t tower_count) {
    const std::size_t butterflies_per_tower = degree / 2;
    const std::size_t task = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = butterflies_per_tower * tower_count;
    if (task >= total)
        return;

    const std::size_t tower = task / butterflies_per_tower;
    const std::size_t local = task - tower * butterflies_per_tower;
    const std::size_t group = local / half_size;
    const std::size_t offset = local - group * half_size;
    const std::size_t span = half_size * 2;
    const std::size_t root_step = degree / span;
    const std::size_t left_index = tower * degree + group * span + offset;
    const std::size_t right_index = left_index + half_size;

    const std::uint64_t modulus = moduli[tower];
    const std::uint64_t w = roots[tower * degree + offset * root_step];
    const std::uint64_t u = poly[left_index];
    const std::uint64_t v = mul_mod_device(poly[right_index], w, modulus);
    poly[left_index] = add_mod_device(u, v, modulus);
    poly[right_index] = sub_mod_device(u, v, modulus);
}

__global__ void seal_forward_ntt_stage_kernel(
    std::uint64_t* poly,
    const std::uint64_t* roots,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t m,
    std::size_t gap,
    std::size_t tower_count) {
    const std::size_t butterflies_per_tower = degree / 2;
    const std::size_t task = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = butterflies_per_tower * tower_count;
    if (task >= total)
        return;

    const std::size_t tower = task / butterflies_per_tower;
    const std::size_t local = task - tower * butterflies_per_tower;
    const std::size_t group = local / gap;
    const std::size_t offset = local - group * gap;
    const std::size_t left_index = tower * degree + group * (gap << 1U) + offset;
    const std::size_t right_index = left_index + gap;

    const std::uint64_t modulus = moduli[tower];
    const std::uint64_t root = roots[tower * degree + m + group];
    const std::uint64_t u = poly[left_index];
    const std::uint64_t v = mul_mod_device(poly[right_index], root, modulus);
    poly[left_index] = add_mod_device(u, v, modulus);
    poly[right_index] = sub_mod_device(u, v, modulus);
}

__global__ void seal_inverse_ntt_stage_kernel(
    std::uint64_t* poly,
    const std::uint64_t* roots,
    const std::uint64_t* inverse_degree_mod,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t m,
    std::size_t gap,
    std::size_t tower_count) {
    const std::size_t butterflies_per_tower = degree / 2;
    const std::size_t task = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = butterflies_per_tower * tower_count;
    if (task >= total)
        return;

    const std::size_t tower = task / butterflies_per_tower;
    const std::size_t local = task - tower * butterflies_per_tower;
    const std::size_t group = local / gap;
    const std::size_t offset = local - group * gap;
    const std::size_t left_index = tower * degree + group * (gap << 1U) + offset;
    const std::size_t right_index = left_index + gap;
    const std::size_t root_index = degree - (m << 1U) + 1U + group;

    const std::uint64_t modulus = moduli[tower];
    const std::uint64_t root = roots[tower * degree + root_index];
    const std::uint64_t u = poly[left_index];
    const std::uint64_t v = poly[right_index];
    std::uint64_t sum = add_mod_device(u, v, modulus);
    std::uint64_t diff = sub_mod_device(u, v, modulus);
    diff = mul_mod_device(diff, root, modulus);

    if (m == 1) {
        const std::uint64_t scalar = inverse_degree_mod[tower];
        sum = mul_mod_device(sum, scalar, modulus);
        diff = mul_mod_device(diff, scalar, modulus);
    }

    poly[left_index] = sum;
    poly[right_index] = diff;
}

__global__ void seal_forward_ntt_stage_repeated_tables_kernel(
    std::uint64_t* poly,
    const std::uint64_t* roots,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t m,
    std::size_t gap,
    std::size_t tower_count,
    std::size_t batch_count) {
    const std::size_t butterflies_per_tower = degree / 2;
    const std::size_t task = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t towers_per_batch = butterflies_per_tower * tower_count;
    const std::size_t total = towers_per_batch * batch_count;
    if (task >= total)
        return;

    const std::size_t batch = task / towers_per_batch;
    const std::size_t batch_local = task - batch * towers_per_batch;
    const std::size_t tower = batch_local / butterflies_per_tower;
    const std::size_t local = batch_local - tower * butterflies_per_tower;
    const std::size_t group = local / gap;
    const std::size_t offset = local - group * gap;
    const std::size_t base = (batch * tower_count + tower) * degree;
    const std::size_t left_index = base + group * (gap << 1U) + offset;
    const std::size_t right_index = left_index + gap;

    const std::uint64_t modulus = moduli[tower];
    const std::uint64_t root = roots[tower * degree + m + group];
    const std::uint64_t u = poly[left_index];
    const std::uint64_t v = mul_mod_device(poly[right_index], root, modulus);
    poly[left_index] = add_mod_device(u, v, modulus);
    poly[right_index] = sub_mod_device(u, v, modulus);
}

__global__ void seal_inverse_ntt_stage_repeated_tables_kernel(
    std::uint64_t* poly,
    const std::uint64_t* roots,
    const std::uint64_t* inverse_degree_mod,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t m,
    std::size_t gap,
    std::size_t tower_count,
    std::size_t batch_count) {
    const std::size_t butterflies_per_tower = degree / 2;
    const std::size_t task = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t towers_per_batch = butterflies_per_tower * tower_count;
    const std::size_t total = towers_per_batch * batch_count;
    if (task >= total)
        return;

    const std::size_t batch = task / towers_per_batch;
    const std::size_t batch_local = task - batch * towers_per_batch;
    const std::size_t tower = batch_local / butterflies_per_tower;
    const std::size_t local = batch_local - tower * butterflies_per_tower;
    const std::size_t group = local / gap;
    const std::size_t offset = local - group * gap;
    const std::size_t base = (batch * tower_count + tower) * degree;
    const std::size_t left_index = base + group * (gap << 1U) + offset;
    const std::size_t right_index = left_index + gap;
    const std::size_t root_index = degree - (m << 1U) + 1U + group;

    const std::uint64_t modulus = moduli[tower];
    const std::uint64_t root = roots[tower * degree + root_index];
    const std::uint64_t u = poly[left_index];
    const std::uint64_t v = poly[right_index];
    std::uint64_t sum = add_mod_device(u, v, modulus);
    std::uint64_t diff = sub_mod_device(u, v, modulus);
    diff = mul_mod_device(diff, root, modulus);

    if (m == 1) {
        const std::uint64_t scalar = inverse_degree_mod[tower];
        sum = mul_mod_device(sum, scalar, modulus);
        diff = mul_mod_device(diff, scalar, modulus);
    }

    poly[left_index] = sum;
    poly[right_index] = diff;
}

__global__ void add_scalar_mod_kernel(
    std::uint64_t* poly,
    std::uint64_t scalar,
    std::uint64_t modulus,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    poly[index] = add_mod_device(poly[index], scalar, modulus);
}

__global__ void rescale_prepare_correction_kernel(
    const std::uint64_t* last_coeff,
    std::uint64_t* correction,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t tower_count,
    std::uint64_t last_modulus,
    std::uint64_t half_last_modulus) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = degree * tower_count;
    if (index >= total)
        return;

    const std::size_t tower = index / degree;
    const std::size_t coeff = index - tower * degree;
    const std::uint64_t modulus = moduli[tower];
    std::uint64_t value = last_coeff[coeff];
    if (modulus < last_modulus)
        value %= modulus;
    const std::uint64_t half_mod = half_last_modulus % modulus;
    correction[index] = sub_mod_device(value, half_mod, modulus);
}

__global__ void rescale_finish_kernel(
    const std::uint64_t* input_ntt,
    const std::uint64_t* correction_ntt,
    std::uint64_t* output_ntt,
    const std::uint64_t* inv_q_last_mod_q,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t tower = index / degree;
    const std::uint64_t modulus = moduli[tower];
    const std::uint64_t diff = sub_mod_device(input_ntt[index], correction_ntt[index], modulus);
    output_ntt[index] = mul_mod_device(diff, inv_q_last_mod_q[tower], modulus);
}

__global__ void rescale_prepare_correction_batched_kernel(
    const std::uint64_t* last_coeff,
    std::uint64_t* correction,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t tower_count,
    std::size_t batch_count,
    std::uint64_t last_modulus,
    std::uint64_t half_last_modulus) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t per_batch = degree * tower_count;
    const std::size_t total = per_batch * batch_count;
    if (index >= total)
        return;

    const std::size_t batch = index / per_batch;
    const std::size_t local = index - batch * per_batch;
    const std::size_t tower = local / degree;
    const std::size_t coeff = local - tower * degree;
    const std::uint64_t modulus = moduli[tower];
    std::uint64_t value = last_coeff[batch * degree + coeff];
    if (modulus < last_modulus)
        value %= modulus;
    const std::uint64_t half_mod = half_last_modulus % modulus;
    correction[index] = sub_mod_device(value, half_mod, modulus);
}

__global__ void rescale_finish_batched_kernel(
    const std::uint64_t* input_ntt,
    const std::uint64_t* correction_ntt,
    std::uint64_t* output_ntt,
    const std::uint64_t* inv_q_last_mod_q,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t input_tower_count,
    std::size_t tower_count,
    std::size_t batch_count) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t per_batch = degree * tower_count;
    const std::size_t total = per_batch * batch_count;
    if (index >= total)
        return;

    const std::size_t local = index % per_batch;
    const std::size_t tower = local / degree;
    const std::uint64_t modulus = moduli[tower];
    const std::size_t batch = index / per_batch;
    const std::size_t input_index =
        batch * input_tower_count * degree + tower * degree + (local - tower * degree);
    const std::uint64_t diff =
        sub_mod_device(input_ntt[input_index], correction_ntt[index], modulus);
    output_ntt[index] = mul_mod_device(diff, inv_q_last_mod_q[tower], modulus);
}

__global__ void convert_coeff_modulus_kernel(
    const std::uint64_t* input,
    std::uint64_t* output,
    std::uint64_t source_modulus,
    std::uint64_t target_modulus,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    std::uint64_t value = input[index];
    if (source_modulus > target_modulus)
        value %= target_modulus;
    output[index] = value;
}

__global__ void keyswitch_stage1_accumulate_kernel(
    const std::uint64_t* operands,
    const std::uint64_t* flattened_key,
    std::uint64_t* output,
    const std::uint64_t* output_moduli,
    std::size_t degree,
    std::size_t decomp_modulus_size,
    std::size_t rns_modulus_size,
    std::size_t key_component_count,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t coeff = index % degree;
    const std::size_t tower = (index / degree) % rns_modulus_size;
    const std::size_t component = index / (degree * rns_modulus_size);
    const std::uint64_t modulus = output_moduli[tower];

    unsigned __int128 accumulator = 0;
    for (std::size_t j = 0; j < decomp_modulus_size; ++j) {
        const std::uint64_t operand =
            operands[(tower * decomp_modulus_size + j) * degree + coeff];
        const std::uint64_t key_value =
            flattened_key[((j * key_component_count + component) * rns_modulus_size + tower) *
                          degree + coeff];
        accumulator += static_cast<unsigned __int128>(operand) * key_value;
        accumulator %= modulus;
    }
    output[index] = static_cast<std::uint64_t>(accumulator);
}

__global__ void keyswitch_stage1_fill_batched_operands_kernel(
    const std::uint64_t* targets_ntt,
    const std::uint64_t* target_coeff,
    std::uint64_t* operands,
    const std::uint64_t* current_moduli,
    const std::uint64_t* output_moduli,
    std::size_t degree,
    std::size_t decomp_modulus_size,
    std::size_t rns_modulus_size,
    std::size_t switch_component_count,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t coeff = index % degree;
    const std::size_t switch_component = (index / degree) % switch_component_count;
    const std::size_t j =
        (index / (degree * switch_component_count)) % decomp_modulus_size;
    const std::size_t tower =
        index / (degree * switch_component_count * decomp_modulus_size);

    std::uint64_t value = 0;
    if (tower == j) {
        value =
            targets_ntt[(switch_component * decomp_modulus_size + j) * degree + coeff];
    } else {
        value =
            target_coeff[(switch_component * decomp_modulus_size + j) * degree + coeff];
        const std::uint64_t source_modulus = current_moduli[j];
        const std::uint64_t target_modulus = output_moduli[tower];
        if (source_modulus > target_modulus)
            value %= target_modulus;
    }

    operands[index] = value;
}

__global__ void keyswitch_stage1_accumulate_batched_kernel(
    const std::uint64_t* operands,
    const std::uint64_t* flattened_keys,
    std::uint64_t* output,
    const std::uint64_t* output_moduli,
    std::size_t degree,
    std::size_t decomp_modulus_size,
    std::size_t rns_modulus_size,
    std::size_t switch_component_count,
    std::size_t key_component_count,
    std::size_t key_words_per_switch_component,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t coeff = index % degree;
    const std::size_t tower = (index / degree) % rns_modulus_size;
    const std::size_t key_component =
        (index / (degree * rns_modulus_size)) % key_component_count;
    const std::size_t switch_component =
        index / (degree * rns_modulus_size * key_component_count);
    const std::uint64_t modulus = output_moduli[tower];

    unsigned __int128 accumulator = 0;
    for (std::size_t j = 0; j < decomp_modulus_size; ++j) {
        const std::uint64_t operand =
            operands[((tower * decomp_modulus_size + j) * switch_component_count +
                      switch_component) *
                         degree +
                     coeff];
        const std::uint64_t key_value =
            flattened_keys[switch_component * key_words_per_switch_component +
                           ((j * key_component_count + key_component) *
                                rns_modulus_size +
                            tower) *
                               degree +
                           coeff];
        accumulator += static_cast<unsigned __int128>(operand) * key_value;
        accumulator %= modulus;
    }

    output[index] = static_cast<std::uint64_t>(accumulator);
}

__global__ void keyswitch_stage2_accumulate_batched_kernel(
    const std::uint64_t* rescaled_products,
    std::uint64_t* accumulator,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t current_modulus_size,
    std::size_t switch_component_count,
    std::size_t key_component_count,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t current_poly_words = degree * current_modulus_size;
    const std::size_t key_component = index / current_poly_words;
    const std::size_t local = index - key_component * current_poly_words;
    const std::size_t tower = local / degree;
    const std::size_t coeff = local - tower * degree;
    const std::uint64_t modulus = moduli[tower];

    std::uint64_t value = accumulator[index];
    for (std::size_t switch_component = 0;
         switch_component < switch_component_count;
         ++switch_component) {
        const std::size_t product_index =
            ((switch_component * key_component_count + key_component) *
                 current_modulus_size +
             tower) *
                degree +
            coeff;
        value = add_mod_device(value, rescaled_products[product_index], modulus);
    }
    accumulator[index] = value;
}

__global__ void copy_grouped_components_kernel(
    const std::uint64_t* source,
    std::uint64_t* output,
    std::size_t words_per_component,
    std::size_t first_component,
    std::size_t component_stride,
    std::size_t component_count,
    std::size_t group_count,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t group = index / (component_count * words_per_component);
    const std::size_t local =
        index - group * component_count * words_per_component;
    const std::size_t component = local / words_per_component;
    const std::size_t word = local - component * words_per_component;
    const std::size_t source_component =
        first_component + group * component_stride + component;
    output[index] = source[source_component * words_per_component + word];
}

__global__ void reset_grouped_accumulator_c0_kernel(
    const std::uint64_t* source,
    std::uint64_t* accumulators,
    std::size_t words_per_component,
    std::size_t source_first_component,
    std::size_t source_component_stride,
    std::size_t key_component_count,
    std::size_t group_count,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t group = index / words_per_component;
    const std::size_t word = index - group * words_per_component;
    const std::size_t source_component =
        source_first_component + group * source_component_stride;
    const std::size_t accumulator_component = group * key_component_count;
    accumulators[accumulator_component * words_per_component + word] =
        source[source_component * words_per_component + word];
}

__global__ void keyswitch_stage1_accumulate_grouped_batched_kernel(
    const std::uint64_t* operands,
    const std::uint64_t* flattened_keys,
    std::uint64_t* output,
    const std::uint64_t* output_moduli,
    std::size_t degree,
    std::size_t decomp_modulus_size,
    std::size_t rns_modulus_size,
    std::size_t group_count,
    std::size_t switch_component_count,
    std::size_t key_component_count,
    std::size_t key_words_per_switch_component,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t coeff = index % degree;
    const std::size_t tower = (index / degree) % rns_modulus_size;
    const std::size_t key_component =
        (index / (degree * rns_modulus_size)) % key_component_count;
    const std::size_t total_switch_component =
        index / (degree * rns_modulus_size * key_component_count);
    const std::size_t local_switch_component =
        total_switch_component % switch_component_count;
    const std::size_t total_switch_component_count =
        group_count * switch_component_count;
    const std::uint64_t modulus = output_moduli[tower];

    unsigned __int128 accumulator = 0;
    for (std::size_t j = 0; j < decomp_modulus_size; ++j) {
        const std::uint64_t operand =
            operands[((tower * decomp_modulus_size + j) *
                          total_switch_component_count +
                      total_switch_component) *
                         degree +
                     coeff];
        const std::uint64_t key_value =
            flattened_keys[local_switch_component * key_words_per_switch_component +
                           ((j * key_component_count + key_component) *
                                rns_modulus_size +
                            tower) *
                               degree +
                           coeff];
        accumulator += static_cast<unsigned __int128>(operand) * key_value;
        accumulator %= modulus;
    }

    output[index] = static_cast<std::uint64_t>(accumulator);
}

__global__ void keyswitch_stage1_accumulate_grouped_independent_kernel(
    const std::uint64_t* operands,
    std::uint64_t** flattened_key_ptrs,
    std::uint64_t* output,
    const std::uint64_t* output_moduli,
    std::size_t degree,
    std::size_t decomp_modulus_size,
    std::size_t rns_modulus_size,
    std::size_t group_count,
    std::size_t switch_component_count,
    std::size_t key_component_count,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t coeff = index % degree;
    const std::size_t tower = (index / degree) % rns_modulus_size;
    const std::size_t key_component =
        (index / (degree * rns_modulus_size)) % key_component_count;
    const std::size_t total_switch_component =
        index / (degree * rns_modulus_size * key_component_count);
    const std::size_t total_switch_component_count =
        group_count * switch_component_count;
    const std::uint64_t modulus = output_moduli[tower];

    const std::uint64_t* flattened_key =
        flattened_key_ptrs[total_switch_component];
    unsigned __int128 accumulator = 0;
    for (std::size_t j = 0; j < decomp_modulus_size; ++j) {
        const std::uint64_t operand =
            operands[((tower * decomp_modulus_size + j) *
                          total_switch_component_count +
                      total_switch_component) *
                         degree +
                     coeff];
        const std::uint64_t key_value =
            flattened_key[((j * key_component_count + key_component) *
                               rns_modulus_size +
                           tower) *
                              degree +
                          coeff];
        accumulator += static_cast<unsigned __int128>(operand) * key_value;
        accumulator %= modulus;
    }

    output[index] = static_cast<std::uint64_t>(accumulator);
}

__global__ void keyswitch_stage2_accumulate_grouped_batched_kernel(
    const std::uint64_t* rescaled_products,
    std::uint64_t* accumulators,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t current_modulus_size,
    std::size_t group_count,
    std::size_t switch_component_count,
    std::size_t key_component_count,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t current_poly_words = degree * current_modulus_size;
    const std::size_t words_per_group =
        key_component_count * current_poly_words;
    const std::size_t group = index / words_per_group;
    const std::size_t local = index - group * words_per_group;
    const std::size_t key_component = local / current_poly_words;
    const std::size_t poly_local = local - key_component * current_poly_words;
    const std::size_t tower = poly_local / degree;
    const std::size_t coeff = poly_local - tower * degree;
    const std::uint64_t modulus = moduli[tower];

    std::uint64_t value = accumulators[index];
    for (std::size_t switch_component = 0;
         switch_component < switch_component_count; ++switch_component) {
        const std::size_t total_switch_component =
            group * switch_component_count + switch_component;
        const std::size_t product_index =
            ((total_switch_component * key_component_count + key_component) *
                 current_modulus_size +
             tower) *
                degree +
            coeff;
        value = add_mod_device(value, rescaled_products[product_index], modulus);
    }
    accumulators[index] = value;
}

__global__ void rlwe_apply_galois_ntt_kernel(
    const std::uint64_t* input,
    std::uint64_t* output,
    const std::uint64_t* permutation_table,
    std::size_t degree,
    std::size_t tower_count,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t coeff = index % degree;
    const std::size_t table_index = static_cast<std::size_t>(permutation_table[coeff]);
    if (table_index >= degree)
        return;

    const std::size_t tower = (index / degree) % tower_count;
    const std::size_t component = index / (degree * tower_count);
    const std::size_t src_index =
        (component * tower_count + tower) * degree + table_index;
    output[index] = input[src_index];
}

__global__ void batched_galois_prepare_keyswitch_kernel(
    const std::uint64_t* input,
    const std::uint32_t* galois_elts,
    std::uint64_t* targets,
    std::uint64_t* accumulators,
    std::size_t degree,
    std::size_t tower_count,
    int degree_power,
    std::size_t group_count,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t words_per_component = degree * tower_count;
    const std::size_t group_words = 2 * words_per_component;
    const std::size_t group = index / group_words;
    const std::size_t group_local = index - group * group_words;
    const std::size_t component = group_local / words_per_component;
    const std::size_t word = group_local - component * words_per_component;
    const std::size_t tower = word / degree;
    const std::size_t coeff = word - tower * degree;

    if (group >= group_count)
        return;

    const std::uint32_t degree_minus_one =
        static_cast<std::uint32_t>(degree - 1);
    const std::uint32_t reversed = reverse_bits_device(
        static_cast<std::uint32_t>(coeff + degree), degree_power + 1);
    std::uint64_t table_index =
        (static_cast<std::uint64_t>(galois_elts[group]) * reversed) >> 1U;
    table_index &= degree_minus_one;
    table_index = reverse_bits_device(
        static_cast<std::uint32_t>(table_index), degree_power);

    const std::size_t source_component = group * 2 + component;
    const std::size_t source_index =
        (source_component * tower_count + tower) * degree + table_index;
    const std::uint64_t value = input[source_index];

    if (component == 0) {
        accumulators[group * 2 * words_per_component + word] = value;
    } else {
        targets[group * words_per_component + word] = value;
        accumulators[(group * 2 + 1) * words_per_component + word] = 0;
    }
}

__global__ void pack_blas_ub_strip_kernel(
    const std::uint64_t* tower_products,
    std::uint64_t* output_poly,
    std::size_t product_words_per_tower,
    std::size_t degree,
    std::size_t tower_count,
    std::size_t strip,
    std::size_t ciphertext_cols,
    std::size_t rows_per_ciphertext,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t tower = index / degree;
    const std::size_t coeff = index - tower * degree;
    std::uint64_t value = 0;
    if (tower < tower_count && coeff < ciphertext_cols * rows_per_ciphertext) {
        const std::size_t h = coeff / rows_per_ciphertext;
        const std::size_t row_in_strip = coeff - h * rows_per_ciphertext;
        const std::size_t out_row = strip * rows_per_ciphertext + row_in_strip;
        value = tower_products[tower * product_words_per_tower +
                               out_row * ciphertext_cols + h];
    }
    output_poly[index] = value;
}

__global__ void pack_blas_ua_component_strip_kernel(
    const std::uint64_t* tower_products,
    std::uint64_t* output_poly,
    std::size_t product_words_per_tower,
    std::size_t degree,
    std::size_t tower_count,
    std::size_t component,
    std::size_t strip,
    std::size_t ciphertext_cols,
    std::size_t rows_per_ciphertext,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t tower = index / degree;
    const std::size_t coeff = index - tower * degree;
    std::uint64_t value = 0;
    if (tower < tower_count && coeff < ciphertext_cols * rows_per_ciphertext) {
        const std::size_t h = coeff / rows_per_ciphertext;
        const std::size_t row_in_strip = coeff - h * rows_per_ciphertext;
        const std::size_t out_row = strip * rows_per_ciphertext + row_in_strip;
        value = tower_products[tower * product_words_per_tower +
                               out_row * degree + component * ciphertext_cols + h];
    }
    output_poly[index] = value;
}

__global__ void pack_mlwe_a_components_strip_batch_kernel(
    const std::uint64_t* mlwe_a,
    std::uint64_t* output_polys,
    std::size_t a_words_per_tower,
    std::size_t degree,
    std::size_t tower_count,
    std::size_t cols,
    std::size_t strip,
    std::size_t rows_per_ciphertext,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t words_per_poly = tower_count * degree;
    const std::size_t component = index / words_per_poly;
    const std::size_t local = index - component * words_per_poly;
    const std::size_t tower = local / degree;
    const std::size_t coeff = local - tower * degree;

    std::uint64_t value = 0;
    if (component < rows_per_ciphertext && tower < tower_count &&
        coeff < cols * rows_per_ciphertext) {
        const std::size_t h = coeff / rows_per_ciphertext;
        const std::size_t row_in_strip = coeff - h * rows_per_ciphertext;
        const std::size_t row = strip * rows_per_ciphertext + row_in_strip;
        value = mlwe_a[tower * a_words_per_tower +
                       row * degree + component * cols + h];
    }
    output_polys[index] = value;
}

__global__ void pack_mlwe_strip_batch_kernel(
    const std::uint64_t* mlwe_b,
    const std::uint64_t* mlwe_a,
    std::uint64_t* output_polys,
    std::size_t b_words_per_tower,
    std::size_t a_words_per_tower,
    std::size_t degree,
    std::size_t tower_count,
    std::size_t cols,
    std::size_t strip,
    std::size_t rows_per_ciphertext,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t words_per_poly = tower_count * degree;
    const std::size_t batch_component = index / words_per_poly;
    const std::size_t local = index - batch_component * words_per_poly;
    const std::size_t tower = local / degree;
    const std::size_t coeff = local - tower * degree;

    std::uint64_t value = 0;
    if (tower < tower_count && coeff < cols * rows_per_ciphertext) {
        const std::size_t h = coeff / rows_per_ciphertext;
        const std::size_t row_in_strip = coeff - h * rows_per_ciphertext;
        const std::size_t row = strip * rows_per_ciphertext + row_in_strip;
        if (batch_component == 0) {
            value = mlwe_b[tower * b_words_per_tower + row * cols + h];
        } else {
            const std::size_t component = batch_component - 1;
            if (component < rows_per_ciphertext) {
                value = mlwe_a[tower * a_words_per_tower +
                               row * degree + component * cols + h];
            }
        }
    }
    output_polys[index] = value;
}

__global__ void pack_mlwe_all_strips_batch_kernel(
    const std::uint64_t* mlwe_b,
    const std::uint64_t* mlwe_a,
    std::uint64_t* output_polys,
    std::size_t b_words_per_tower,
    std::size_t a_words_per_tower,
    std::size_t degree,
    std::size_t tower_count,
    std::size_t first_strip,
    std::size_t rows,
    std::size_t cols,
    std::size_t rows_per_ciphertext,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t words_per_poly = tower_count * degree;
    const std::size_t global_component = index / words_per_poly;
    const std::size_t local = index - global_component * words_per_poly;
    const std::size_t tower = local / degree;
    const std::size_t coeff = local - tower * degree;
    const std::size_t components_per_strip = rows_per_ciphertext + 1;
    const std::size_t local_strip = global_component / components_per_strip;
    const std::size_t strip =
        first_strip + local_strip;
    const std::size_t batch_component =
        global_component - local_strip * components_per_strip;

    std::uint64_t value = 0;
    if (tower < tower_count && coeff < cols * rows_per_ciphertext) {
        const std::size_t h = coeff / rows_per_ciphertext;
        const std::size_t row_in_strip = coeff - h * rows_per_ciphertext;
        const std::size_t row = strip * rows_per_ciphertext + row_in_strip;
        if (row < rows) {
            if (batch_component == 0) {
                value = mlwe_b[tower * b_words_per_tower + row * cols + h];
            } else {
                const std::size_t component = batch_component - 1;
                if (component < rows_per_ciphertext) {
                    value = mlwe_a[tower * a_words_per_tower +
                                   row * degree + component * cols + h];
                }
            }
        }
    }
    output_polys[index] = value;
}

__global__ void unpack_mlwe_b_strip_kernel(
    const std::uint64_t* coeff_poly,
    std::uint64_t* mlwe_b,
    std::size_t degree,
    std::size_t rows,
    std::size_t cols,
    std::size_t b_words_per_tower,
    std::size_t strip,
    std::size_t rows_per_ciphertext,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t entries_per_tower = rows_per_ciphertext * cols;
    const std::size_t tower = index / entries_per_tower;
    const std::size_t local = index - tower * entries_per_tower;
    const std::size_t h = local / rows_per_ciphertext;
    const std::size_t row_in_strip = local - h * rows_per_ciphertext;
    const std::size_t row = strip * rows_per_ciphertext + row_in_strip;
    if (row >= rows)
        return;

    mlwe_b[tower * b_words_per_tower + row * cols + h] =
        coeff_poly[tower * degree + h * rows_per_ciphertext + row_in_strip];
}

__global__ void unpack_mlwe_a_component_strip_kernel(
    const std::uint64_t* coeff_poly,
    std::uint64_t* mlwe_a,
    std::size_t degree,
    std::size_t rows,
    std::size_t cols,
    std::size_t a_words_per_tower,
    std::size_t component,
    std::size_t strip,
    std::size_t rows_per_ciphertext,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t entries_per_tower = rows_per_ciphertext * cols;
    const std::size_t tower = index / entries_per_tower;
    const std::size_t local = index - tower * entries_per_tower;
    const std::size_t h = local / rows_per_ciphertext;
    const std::size_t row_in_strip = local - h * rows_per_ciphertext;
    const std::size_t row = strip * rows_per_ciphertext + row_in_strip;
    if (row >= rows)
        return;

    mlwe_a[tower * a_words_per_tower + row * degree + component * cols + h] =
        coeff_poly[tower * degree + h * rows_per_ciphertext + row_in_strip];
}

__global__ void unpack_mlwe_strip_batch_kernel(
    const std::uint64_t* coeff_polys,
    std::uint64_t* mlwe_b,
    std::uint64_t* mlwe_a,
    std::size_t degree,
    std::size_t rows,
    std::size_t cols,
    std::size_t tower_count,
    std::size_t b_words_per_tower,
    std::size_t a_words_per_tower,
    std::size_t strip,
    std::size_t rows_per_ciphertext,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t entries_per_poly = tower_count * rows_per_ciphertext * cols;
    const std::size_t batch_component = index / entries_per_poly;
    const std::size_t local = index - batch_component * entries_per_poly;
    const std::size_t entries_per_tower = rows_per_ciphertext * cols;
    const std::size_t tower = local / entries_per_tower;
    const std::size_t tower_local = local - tower * entries_per_tower;
    const std::size_t h = tower_local / rows_per_ciphertext;
    const std::size_t row_in_strip = tower_local - h * rows_per_ciphertext;
    const std::size_t row = strip * rows_per_ciphertext + row_in_strip;
    if (tower >= tower_count || row >= rows)
        return;

    const std::size_t words_per_poly = tower_count * degree;
    const std::uint64_t value =
        coeff_polys[batch_component * words_per_poly +
                    tower * degree + h * rows_per_ciphertext + row_in_strip];
    if (batch_component == 0) {
        mlwe_b[tower * b_words_per_tower + row * cols + h] = value;
    } else {
        const std::size_t component = batch_component - 1;
        if (component < rows_per_ciphertext) {
            mlwe_a[tower * a_words_per_tower +
                   row * degree + component * cols + h] = value;
        }
    }
}

__global__ void unpack_mlwe_all_strips_batch_kernel(
    const std::uint64_t* coeff_polys,
    std::uint64_t* mlwe_b,
    std::uint64_t* mlwe_a,
    std::size_t degree,
    std::size_t rows,
    std::size_t cols,
    std::size_t tower_count,
    std::size_t b_words_per_tower,
    std::size_t a_words_per_tower,
    std::size_t first_strip,
    std::size_t rows_per_ciphertext,
    std::size_t total) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t entries_per_component =
        tower_count * rows_per_ciphertext * cols;
    const std::size_t global_component = index / entries_per_component;
    const std::size_t local = index - global_component * entries_per_component;
    const std::size_t components_per_strip = rows_per_ciphertext + 1;
    const std::size_t local_strip = global_component / components_per_strip;
    const std::size_t strip =
        first_strip + local_strip;
    const std::size_t batch_component =
        global_component - local_strip * components_per_strip;
    const std::size_t entries_per_tower = rows_per_ciphertext * cols;
    const std::size_t tower = local / entries_per_tower;
    const std::size_t tower_local = local - tower * entries_per_tower;
    const std::size_t h = tower_local / rows_per_ciphertext;
    const std::size_t row_in_strip = tower_local - h * rows_per_ciphertext;
    const std::size_t row = strip * rows_per_ciphertext + row_in_strip;
    if (tower >= tower_count || row >= rows)
        return;

    const std::size_t words_per_poly = tower_count * degree;
    const std::uint64_t value =
        coeff_polys[global_component * words_per_poly +
                    tower * degree + h * rows_per_ciphertext + row_in_strip];
    if (batch_component == 0) {
        mlwe_b[tower * b_words_per_tower + row * cols + h] = value;
    } else {
        const std::size_t component = batch_component - 1;
        if (component < rows_per_ciphertext) {
            mlwe_a[tower * a_words_per_tower +
                   row * degree + component * cols + h] = value;
        }
    }
}

__global__ void decompose_rlwe_b_to_mlwe_strip_kernel(
    const std::uint64_t* coeff_rlwe,
    std::uint64_t* mlwe_b,
    std::size_t degree,
    std::size_t rows,
    std::size_t cols,
    std::size_t tower_count,
    std::size_t b_words_per_tower,
    std::size_t strip,
    std::size_t rows_per_ciphertext,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t entries_per_tower = rows_per_ciphertext * cols;
    const std::size_t tower = index / entries_per_tower;
    const std::size_t local = index - tower * entries_per_tower;
    const std::size_t h = local / rows_per_ciphertext;
    const std::size_t row_in_strip = local - h * rows_per_ciphertext;
    const std::size_t row = strip * rows_per_ciphertext + row_in_strip;
    if (tower >= tower_count || row >= rows)
        return;

    mlwe_b[tower * b_words_per_tower + row * cols + h] =
        coeff_rlwe[tower * degree + h * rows_per_ciphertext + row_in_strip];
}

__global__ void decompose_rlwe_a_to_mlwe_strip_kernel(
    const std::uint64_t* coeff_rlwe,
    std::uint64_t* mlwe_a,
    const std::uint64_t* moduli,
    std::size_t degree,
    std::size_t rows,
    std::size_t cols,
    std::size_t tower_count,
    std::size_t a_words_per_tower,
    std::size_t strip,
    std::size_t rows_per_ciphertext,
    std::size_t total) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    const std::size_t entries_per_tower =
        rows_per_ciphertext * rows_per_ciphertext * cols;
    const std::size_t tower = index / entries_per_tower;
    const std::size_t local = index - tower * entries_per_tower;
    const std::size_t h = local % cols;
    const std::size_t component = (local / cols) % rows_per_ciphertext;
    const std::size_t row_in_strip = local / (cols * rows_per_ciphertext);
    const std::size_t row = strip * rows_per_ciphertext + row_in_strip;
    if (tower >= tower_count || row >= rows)
        return;

    std::size_t src_h = h;
    std::size_t src_residue = 0;
    bool negate = false;
    if (row_in_strip >= component) {
        src_residue = row_in_strip - component;
    } else {
        src_residue = rows_per_ciphertext + row_in_strip - component;
        if (h == 0) {
            src_h = cols - 1;
            negate = true;
        } else {
            src_h = h - 1;
        }
    }

    const std::size_t component_words = tower_count * degree;
    std::uint64_t value =
        coeff_rlwe[component_words + tower * degree +
                   src_h * rows_per_ciphertext + src_residue];
    if (negate && value != 0) {
        const std::uint64_t modulus = moduli[tower];
        value = modulus - value;
    }
    mlwe_a[tower * a_words_per_tower + row * degree + component * cols + h] =
        value;
}

void copy_to_device(const std::vector<std::uint64_t>& src, DeviceBuffer<std::uint64_t>& dst, const char* name) {
    if (src.empty())
        return;
    check_cuda(cudaMemcpy(dst.get(), src.data(), checked_mul(src.size(), sizeof(std::uint64_t), name),
                          cudaMemcpyHostToDevice),
               name);
}

void copy_to_device(const std::vector<std::uint32_t>& src, DeviceBuffer<std::uint32_t>& dst, const char* name) {
    if (src.empty())
        return;
    check_cuda(cudaMemcpy(dst.get(), src.data(), checked_mul(src.size(), sizeof(std::uint32_t), name),
                          cudaMemcpyHostToDevice),
               name);
}

struct CachedGpuTables {
    explicit CachedGpuTables(const GpuCkksContext& context)
        : degree(context.poly_modulus_degree),
          tower_count(context.coeff_moduli.size()),
          total(context.rns_word_count()),
          moduli(tower_count),
          forward_roots(total),
          inverse_roots(total),
          inverse_degree(tower_count),
          inv_q_last_mod_q(tower_count > 1 ? tower_count - 1 : 0) {
        if (context.seal_ntt_roots.size() != total ||
            context.seal_inverse_ntt_roots.size() != total ||
            context.inverse_degree_mod.size() != tower_count)
            throw std::invalid_argument("GPU CKKS context is missing cached table inputs");

        copy_to_device(context.coeff_moduli, moduli, "cache moduli");
        copy_to_device(context.seal_ntt_roots, forward_roots, "cache forward roots");
        copy_to_device(context.seal_inverse_ntt_roots, inverse_roots, "cache inverse roots");
        copy_to_device(context.inverse_degree_mod, inverse_degree, "cache inverse degree");

        if (tower_count > 1) {
            std::vector<std::uint64_t> inv_q_last(tower_count - 1);
            const std::uint64_t last_modulus = context.coeff_moduli.back();
            for (std::size_t tower = 0; tower + 1 < tower_count; ++tower) {
                const std::uint64_t modulus = context.coeff_moduli[tower];
                inv_q_last[tower] =
                    pow_mod_u64(last_modulus % modulus, modulus - 2, modulus);
            }
            copy_to_device(inv_q_last, inv_q_last_mod_q, "cache inverse q last");
        }
    }

    std::size_t degree = 0;
    std::size_t tower_count = 0;
    std::size_t total = 0;
    DeviceBuffer<std::uint64_t> moduli;
    DeviceBuffer<std::uint64_t> forward_roots;
    DeviceBuffer<std::uint64_t> inverse_roots;
    DeviceBuffer<std::uint64_t> inverse_degree;
    DeviceBuffer<std::uint64_t> inv_q_last_mod_q;
};

std::string table_cache_key(const GpuCkksContext& context) {
    std::ostringstream out;
    out << context.poly_modulus_degree;
    for (const std::uint64_t modulus : context.coeff_moduli)
        out << ':' << modulus;
    return out.str();
}

const CachedGpuTables& cached_gpu_tables(const GpuCkksContext& context) {
    static std::mutex cache_mutex;
    static std::map<std::string, std::shared_ptr<CachedGpuTables>> cache;

    const std::string key = table_cache_key(context);
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto found = cache.find(key);
    if (found != cache.end())
        return *found->second;

    auto created = std::make_shared<CachedGpuTables>(context);
    auto inserted = cache.emplace(key, std::move(created));
    return *inserted.first->second;
}

void run_rns_binary_kernel(
    const GpuCkksContext& context,
    std::vector<std::uint64_t>& lhs,
    const std::vector<std::uint64_t>& rhs,
    void (*kernel)(std::uint64_t*, const std::uint64_t*, const std::uint64_t*, std::size_t, std::size_t)) {
    validate_poly_shape(context, lhs);
    validate_poly_shape(context, rhs);

    const std::size_t total = context.rns_word_count();
    DeviceBuffer<std::uint64_t> d_lhs(total);
    DeviceBuffer<std::uint64_t> d_rhs(total);
    DeviceBuffer<std::uint64_t> d_moduli(context.coeff_moduli.size());
    copy_to_device(lhs, d_lhs, "copy lhs");
    copy_to_device(rhs, d_rhs, "copy rhs");
    copy_to_device(context.coeff_moduli, d_moduli, "copy moduli");

    constexpr int block_size = 256;
    const int grid_size = static_cast<int>((total + block_size - 1) / block_size);
    kernel<<<grid_size, block_size>>>(
        d_lhs.get(), d_rhs.get(), d_moduli.get(), context.poly_modulus_degree, total);
    check_cuda(cudaGetLastError(), "RNS binary kernel");

    check_cuda(cudaMemcpy(lhs.data(), d_lhs.get(), checked_mul(total, sizeof(std::uint64_t), "copy lhs back"),
                          cudaMemcpyDeviceToHost),
               "copy lhs back");
}

void run_ntt_stages(
    const GpuCkksContext& context,
    DeviceBuffer<std::uint64_t>& d_poly,
    const std::uint64_t* roots,
    const std::uint64_t* moduli) {
    const std::size_t degree = context.poly_modulus_degree;
    const std::size_t tower_count = context.coeff_moduli.size();
    constexpr int block_size = 256;
    const std::size_t butterflies = degree * tower_count / 2;
    const int grid_size = static_cast<int>((butterflies + block_size - 1) / block_size);
    for (std::size_t half_size = 1; half_size < degree; half_size <<= 1U) {
        ntt_stage_kernel<<<grid_size, block_size>>>(
            d_poly.get(), roots, moduli, degree, half_size, tower_count);
        check_cuda(cudaGetLastError(), "ntt_stage_kernel");
    }
}

void run_negacyclic_ntt(
    const GpuCkksContext& context,
    std::vector<std::uint64_t>& poly,
    bool inverse) {
    validate_poly_shape(context, poly);

    const std::size_t degree = context.poly_modulus_degree;
    const std::size_t tower_count = context.coeff_moduli.size();
    const std::size_t total = context.rns_word_count();
    DeviceBuffer<std::uint64_t> d_poly(total);
    DeviceBuffer<std::uint64_t> d_moduli(tower_count);
    DeviceBuffer<std::uint64_t> d_roots(total);
    DeviceBuffer<std::uint64_t> d_twist(total);
    DeviceBuffer<std::uint64_t> d_inverse_degree(tower_count);
    DeviceBuffer<std::uint32_t> d_bit_reverse(degree);

    copy_to_device(poly, d_poly, "copy poly");
    copy_to_device(context.coeff_moduli, d_moduli, "copy moduli");
    copy_to_device(inverse ? context.inverse_ntt_roots : context.ntt_roots,
                   d_roots, "copy ntt roots");
    copy_to_device(inverse ? context.inverse_twist_roots : context.twist_roots,
                   d_twist, "copy twist roots");
    copy_to_device(context.inverse_degree_mod, d_inverse_degree, "copy inverse degree");
    copy_to_device(context.bit_reverse, d_bit_reverse, "copy bit reverse");

    constexpr int block_size = 256;
    const int total_grid = static_cast<int>((total + block_size - 1) / block_size);
    const int bit_reverse_grid = static_cast<int>((total + block_size - 1) / block_size);

    if (!inverse) {
        multiply_by_table_kernel<<<total_grid, block_size>>>(
            d_poly.get(), d_twist.get(), d_moduli.get(), degree, total);
        check_cuda(cudaGetLastError(), "forward twist");
    }

    bit_reverse_kernel<<<bit_reverse_grid, block_size>>>(
        d_poly.get(), d_bit_reverse.get(), degree, tower_count);
    check_cuda(cudaGetLastError(), "bit_reverse_kernel");

    run_ntt_stages(context, d_poly, d_roots.get(), d_moduli.get());

    if (inverse) {
        multiply_by_tower_scalar_kernel<<<total_grid, block_size>>>(
            d_poly.get(), d_inverse_degree.get(), d_moduli.get(), degree, total);
        check_cuda(cudaGetLastError(), "inverse degree scale");
        multiply_by_table_kernel<<<total_grid, block_size>>>(
            d_poly.get(), d_twist.get(), d_moduli.get(), degree, total);
        check_cuda(cudaGetLastError(), "inverse twist");
    }

    check_cuda(cudaMemcpy(poly.data(), d_poly.get(), checked_mul(total, sizeof(std::uint64_t), "copy poly back"),
                          cudaMemcpyDeviceToHost),
               "copy poly back");
}

void run_seal_ntt_device(
    std::uint64_t* d_poly,
    const std::uint64_t* d_moduli,
    const std::uint64_t* d_roots,
    const std::uint64_t* d_inverse_degree,
    std::size_t degree,
    std::size_t tower_count,
    bool inverse) {
    constexpr int block_size = 256;
    const std::size_t butterflies = degree * tower_count / 2;
    const int grid_size = static_cast<int>((butterflies + block_size - 1) / block_size);
    if (!inverse) {
        std::size_t gap = degree >> 1U;
        for (std::size_t m = 1; m < degree; m <<= 1U) {
            seal_forward_ntt_stage_kernel<<<grid_size, block_size>>>(
                d_poly, d_roots, d_moduli, degree, m, gap, tower_count);
            check_cuda(cudaGetLastError(), "seal_forward_ntt_stage_kernel");
            gap >>= 1U;
        }
    } else {
        std::size_t gap = 1;
        for (std::size_t m = degree >> 1U; m >= 1; m >>= 1U) {
            seal_inverse_ntt_stage_kernel<<<grid_size, block_size>>>(
                d_poly, d_roots, d_inverse_degree, d_moduli,
                degree, m, gap, tower_count);
            check_cuda(cudaGetLastError(), "seal_inverse_ntt_stage_kernel");
            if (m == 1)
                break;
            gap <<= 1U;
        }
    }
}

void run_seal_ntt_repeated_tables_device(
    std::uint64_t* d_poly,
    const std::uint64_t* d_moduli,
    const std::uint64_t* d_roots,
    const std::uint64_t* d_inverse_degree,
    std::size_t degree,
    std::size_t tower_count,
    std::size_t batch_count,
    bool inverse) {
    if (batch_count == 0)
        return;

    constexpr int block_size = 256;
    const std::size_t butterflies = degree * tower_count * batch_count / 2;
    const int grid_size = static_cast<int>((butterflies + block_size - 1) / block_size);
    if (!inverse) {
        std::size_t gap = degree >> 1U;
        for (std::size_t m = 1; m < degree; m <<= 1U) {
            seal_forward_ntt_stage_repeated_tables_kernel<<<grid_size, block_size>>>(
                d_poly, d_roots, d_moduli, degree, m, gap,
                tower_count, batch_count);
            check_cuda(cudaGetLastError(), "seal_forward_ntt_stage_repeated_tables_kernel");
            gap >>= 1U;
        }
    } else {
        std::size_t gap = 1;
        for (std::size_t m = degree >> 1U; m >= 1; m >>= 1U) {
            seal_inverse_ntt_stage_repeated_tables_kernel<<<grid_size, block_size>>>(
                d_poly, d_roots, d_inverse_degree, d_moduli,
                degree, m, gap, tower_count, batch_count);
            check_cuda(cudaGetLastError(), "seal_inverse_ntt_stage_repeated_tables_kernel");
            if (m == 1)
                break;
            gap <<= 1U;
        }
    }
}

void run_seal_ntt(
    const GpuCkksContext& context,
    std::uint64_t* poly,
    std::size_t word_count,
    bool inverse) {
    if (poly == nullptr)
        throw std::invalid_argument("GPU SEAL NTT pointer must not be null");
    validate_poly_shape(context, word_count);
    const std::size_t total = context.rns_word_count();
    if (context.seal_ntt_roots.size() != total ||
        context.seal_inverse_ntt_roots.size() != total ||
        context.inverse_degree_mod.size() != context.coeff_moduli.size())
        throw std::invalid_argument("GPU SEAL NTT context is missing Harvey tables");

    const std::size_t degree = context.poly_modulus_degree;
    const std::size_t tower_count = context.coeff_moduli.size();
    const auto& tables = cached_gpu_tables(context);
    DeviceBuffer<std::uint64_t> d_poly(total);

    check_cuda(cudaMemcpy(d_poly.get(), poly, checked_mul(total, sizeof(std::uint64_t), "copy poly"),
                          cudaMemcpyHostToDevice),
               "copy poly");

    run_seal_ntt_device(
        d_poly.get(),
        tables.moduli.get(),
        inverse ? tables.inverse_roots.get() : tables.forward_roots.get(),
        tables.inverse_degree.get(),
        degree, tower_count, inverse);

    check_cuda(cudaMemcpy(poly, d_poly.get(), checked_mul(total, sizeof(std::uint64_t), "copy poly back"),
                          cudaMemcpyDeviceToHost),
               "copy poly back");
}

void run_seal_ntt_batched(
    const GpuCkksContext& context,
    std::uint64_t* polys,
    std::size_t word_count,
    std::size_t batch_count,
    bool inverse) {
    if (polys == nullptr)
        throw std::invalid_argument("GPU batched SEAL NTT pointer must not be null");
    if (batch_count == 0)
        return;
    const std::size_t single_word_count = context.rns_word_count();
    if (word_count != checked_mul(single_word_count, batch_count, "batched SEAL NTT words"))
        throw std::invalid_argument("GPU batched SEAL NTT shape mismatch");
    if (context.seal_ntt_roots.size() != single_word_count ||
        context.seal_inverse_ntt_roots.size() != single_word_count ||
        context.inverse_degree_mod.size() != context.coeff_moduli.size())
        throw std::invalid_argument("GPU SEAL NTT context is missing Harvey tables");

    const std::size_t degree = context.poly_modulus_degree;
    const std::size_t tower_count = context.coeff_moduli.size();
    const auto& tables = cached_gpu_tables(context);
    DeviceBuffer<std::uint64_t> d_polys(word_count);

    check_cuda(cudaMemcpy(
                   d_polys.get(), polys,
                   checked_mul(word_count, sizeof(std::uint64_t), "copy batched polys"),
                   cudaMemcpyHostToDevice),
               "copy batched polys");

    run_seal_ntt_repeated_tables_device(
        d_polys.get(),
        tables.moduli.get(),
        inverse ? tables.inverse_roots.get() : tables.forward_roots.get(),
        tables.inverse_degree.get(),
        degree, tower_count, batch_count, inverse);

    check_cuda(cudaMemcpy(
                   polys, d_polys.get(),
                   checked_mul(word_count, sizeof(std::uint64_t), "copy batched polys back"),
                   cudaMemcpyDeviceToHost),
               "copy batched polys back");
}

void validate_device_poly_shape(
    const GpuCkksContext& context,
    const GpuDeviceRnsPolynomial& poly) {
    if (poly.poly_modulus_degree() != context.poly_modulus_degree ||
        poly.tower_count() != context.coeff_moduli.size() ||
        poly.data() == nullptr)
        throw std::invalid_argument("unexpected GPU device RNS polynomial shape");
}

void validate_device_rlwe_shape(
    const GpuCkksContext& context,
    const GpuDeviceRlweCiphertext& ciphertext) {
    if (ciphertext.poly_modulus_degree() != context.poly_modulus_degree ||
        ciphertext.tower_count() != context.coeff_moduli.size() ||
        ciphertext.data() == nullptr)
        throw std::invalid_argument("unexpected GPU device RLWE ciphertext shape");
}

void run_rescale_ntt_to_next_device_into(
    const GpuCkksContext& context,
    const std::uint64_t* d_poly,
    std::uint64_t* d_output,
    std::uint64_t* d_last,
    std::uint64_t* d_correction) {
    if (d_poly == nullptr || d_output == nullptr ||
        d_last == nullptr || d_correction == nullptr)
        throw std::invalid_argument("GPU rescale device pointers must not be null");

    const std::size_t degree = context.poly_modulus_degree;
    const std::size_t tower_count = context.coeff_moduli.size();
    if (tower_count < 2)
        throw std::invalid_argument("GPU rescale requires at least two RNS towers");

    const std::size_t next_tower_count = tower_count - 1;
    const std::size_t total = context.rns_word_count();
    const std::size_t next_total = degree * next_tower_count;
    if (context.seal_ntt_roots.size() != total ||
        context.seal_inverse_ntt_roots.size() != total ||
        context.inverse_degree_mod.size() != tower_count)
        throw std::invalid_argument("GPU rescale context is missing Harvey tables");

    const std::uint64_t last_modulus = context.coeff_moduli.back();
    const std::uint64_t half_last_modulus = last_modulus >> 1U;
    const auto& tables = cached_gpu_tables(context);

    const std::size_t last_tower = tower_count - 1;
    check_cuda(cudaMemcpy(
                   d_last, d_poly + last_tower * degree,
                   checked_mul(degree, sizeof(std::uint64_t), "copy last tower"),
                   cudaMemcpyDeviceToDevice),
               "copy last tower");

    run_seal_ntt_device(
        d_last,
        tables.moduli.get() + last_tower,
        tables.inverse_roots.get() + last_tower * degree,
        tables.inverse_degree.get() + last_tower,
        degree,
        1,
        true);

    constexpr int block_size = 256;
    const int degree_grid = static_cast<int>((degree + block_size - 1) / block_size);
    add_scalar_mod_kernel<<<degree_grid, block_size>>>(
        d_last, half_last_modulus, last_modulus, degree);
    check_cuda(cudaGetLastError(), "rescale add half");

    const int next_grid = static_cast<int>((next_total + block_size - 1) / block_size);
    rescale_prepare_correction_kernel<<<next_grid, block_size>>>(
        d_last, d_correction, tables.moduli.get(), degree, next_tower_count,
        last_modulus, half_last_modulus);
    check_cuda(cudaGetLastError(), "rescale prepare correction");

    run_seal_ntt_device(
        d_correction,
        tables.moduli.get(),
        tables.forward_roots.get(),
        tables.inverse_degree.get(),
        degree,
        next_tower_count,
        false);

    rescale_finish_kernel<<<next_grid, block_size>>>(
        d_poly, d_correction, d_output, tables.inv_q_last_mod_q.get(),
        tables.moduli.get(), degree, next_total);
    check_cuda(cudaGetLastError(), "rescale finish");
}

void run_rescale_ntt_to_next_batched_device_into(
    const GpuCkksContext& context,
    const std::uint64_t* d_poly,
    std::uint64_t* d_output,
    std::uint64_t* d_last,
    std::uint64_t* d_correction,
    std::size_t batch_count) {
    if (batch_count == 0)
        return;
    if (d_poly == nullptr || d_output == nullptr ||
        d_last == nullptr || d_correction == nullptr)
        throw std::invalid_argument("GPU batched rescale device pointers must not be null");

    const std::size_t degree = context.poly_modulus_degree;
    const std::size_t tower_count = context.coeff_moduli.size();
    if (tower_count < 2)
        throw std::invalid_argument("GPU batched rescale requires at least two RNS towers");

    const std::size_t next_tower_count = tower_count - 1;
    const std::size_t next_total = degree * next_tower_count;
    const std::size_t total = context.rns_word_count();
    if (context.seal_ntt_roots.size() != total ||
        context.seal_inverse_ntt_roots.size() != total ||
        context.inverse_degree_mod.size() != tower_count)
        throw std::invalid_argument("GPU batched rescale context is missing Harvey tables");

    const std::uint64_t last_modulus = context.coeff_moduli.back();
    const std::uint64_t half_last_modulus = last_modulus >> 1U;
    const auto& tables = cached_gpu_tables(context);

    const std::size_t last_tower = tower_count - 1;
    check_cuda(cudaMemcpy2D(
                   d_last,
                   checked_mul(degree, sizeof(std::uint64_t),
                               "batched rescale last tower destination pitch"),
                   d_poly + last_tower * degree,
                   checked_mul(total, sizeof(std::uint64_t),
                               "batched rescale source pitch"),
                   checked_mul(degree, sizeof(std::uint64_t),
                               "batched rescale last tower row bytes"),
                   batch_count,
                   cudaMemcpyDeviceToDevice),
               "copy batched rescale last towers");

    run_seal_ntt_repeated_tables_device(
        d_last,
        tables.moduli.get() + last_tower,
        tables.inverse_roots.get() + last_tower * degree,
        tables.inverse_degree.get() + last_tower,
        degree,
        1,
        batch_count,
        true);

    constexpr int block_size = 256;
    const std::size_t last_total = checked_mul(
        batch_count, degree, "batched rescale last tower words");
    const int last_grid =
        static_cast<int>((last_total + block_size - 1) / block_size);
    add_scalar_mod_kernel<<<last_grid, block_size>>>(
        d_last, half_last_modulus, last_modulus, last_total);
    check_cuda(cudaGetLastError(), "batched rescale add half");

    const std::size_t correction_total = checked_mul(
        batch_count, next_total, "batched rescale correction words");
    const int correction_grid =
        static_cast<int>((correction_total + block_size - 1) / block_size);
    rescale_prepare_correction_batched_kernel<<<correction_grid, block_size>>>(
        d_last, d_correction, tables.moduli.get(), degree, next_tower_count,
        batch_count, last_modulus, half_last_modulus);
    check_cuda(cudaGetLastError(), "batched rescale prepare correction");

    run_seal_ntt_repeated_tables_device(
        d_correction,
        tables.moduli.get(),
        tables.forward_roots.get(),
        tables.inverse_degree.get(),
        degree,
        next_tower_count,
        batch_count,
        false);

    rescale_finish_batched_kernel<<<correction_grid, block_size>>>(
        d_poly, d_correction, d_output, tables.inv_q_last_mod_q.get(),
        tables.moduli.get(), degree, tower_count, next_tower_count, batch_count);
    check_cuda(cudaGetLastError(), "batched rescale finish");
}

GpuDeviceRnsPolynomial run_rescale_ntt_to_next_device(
    const GpuCkksContext& context,
    const GpuDeviceRnsPolynomial& poly) {
    validate_device_poly_shape(context, poly);
    const std::size_t degree = context.poly_modulus_degree;
    const std::size_t tower_count = context.coeff_moduli.size();
    if (tower_count < 2)
        throw std::invalid_argument("GPU rescale requires at least two RNS towers");

    const std::size_t next_tower_count = tower_count - 1;
    const std::size_t next_total = degree * next_tower_count;
    GpuDeviceRnsPolynomial output(degree, next_tower_count);
    DeviceBuffer<std::uint64_t> d_last(degree);
    DeviceBuffer<std::uint64_t> d_correction(next_total);
    run_rescale_ntt_to_next_device_into(
        context, poly.data(), output.data(), d_last.get(), d_correction.get());
    return output;
}

void validate_keyswitch_stage1_dimensions(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    std::size_t key_component_count) {
    const std::size_t degree = current_context.poly_modulus_degree;
    const std::size_t decomp_modulus_size = current_context.coeff_moduli.size();
    if (degree == 0 || key_component_count == 0)
        throw std::invalid_argument("invalid GPU keyswitch stage1 dimensions");
    if (key_context.poly_modulus_degree != degree)
        throw std::invalid_argument("current and key contexts must use the same polynomial degree");
    if (key_context.coeff_moduli.size() < decomp_modulus_size + 1)
        throw std::invalid_argument("key context must contain current moduli and a special prime");
}

std::vector<std::uint64_t> make_keyswitch_output_moduli(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context) {
    const std::size_t decomp_modulus_size = current_context.coeff_moduli.size();
    const std::size_t rns_modulus_size = decomp_modulus_size + 1;
    std::vector<std::uint64_t> output_moduli(rns_modulus_size);
    for (std::size_t i = 0; i < decomp_modulus_size; ++i)
        output_moduli[i] = key_context.coeff_moduli[i];
    output_moduli[decomp_modulus_size] = key_context.coeff_moduli.back();
    return output_moduli;
}

std::size_t keyswitch_stage1_switch_batch_size(std::size_t switch_component_count) {
    constexpr std::size_t default_batch_size = 32;
    std::size_t requested = default_batch_size;
    if (const char* env = std::getenv("CHAMELEON_CUDA_KEYSWITCH_STAGE1_BATCH")) {
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(env, &end, 10);
        if (end != env) {
            if (parsed == 0)
                return switch_component_count;
            requested = static_cast<std::size_t>(parsed);
        }
    }
    requested = std::max<std::size_t>(requested, 1);
    return std::min(requested, switch_component_count);
}

std::size_t keyswitch_group_batch_size(std::size_t group_count) {
    constexpr std::size_t default_batch_size = 2;
    std::size_t requested = default_batch_size;
    if (const char* env = std::getenv("CHAMELEON_CUDA_KEYSWITCH_GROUP_BATCH")) {
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(env, &end, 10);
        if (end != env) {
            if (parsed == 0)
                return group_count;
            requested = static_cast<std::size_t>(parsed);
        }
    }
    requested = std::max<std::size_t>(requested, 1);
    return std::min(requested, group_count);
}

std::size_t keyswitch_independent_group_batch_size(std::size_t group_count) {
    std::size_t requested = group_count;
    if (const char* env =
            std::getenv("CHAMELEON_CUDA_KEYSWITCH_INDEPENDENT_GROUP_BATCH")) {
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(env, &end, 10);
        if (end != env) {
            if (parsed == 0)
                return group_count;
            requested = static_cast<std::size_t>(parsed);
        }
    }
    requested = std::max<std::size_t>(requested, 1);
    return std::min(requested, group_count);
}

void run_keyswitch_stage1_accumulate_device(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const std::uint64_t* d_target_ntt,
    const std::uint64_t* d_flattened_key,
    std::uint64_t* d_target_coeff,
    std::uint64_t* d_operands,
    std::uint64_t* d_output,
    const std::uint64_t* d_output_moduli,
    std::size_t key_component_count) {
    if (d_target_ntt == nullptr || d_flattened_key == nullptr ||
        d_target_coeff == nullptr || d_operands == nullptr ||
        d_output == nullptr || d_output_moduli == nullptr)
        throw std::invalid_argument("GPU keyswitch stage1 device pointers must not be null");
    validate_keyswitch_stage1_dimensions(
        current_context, key_context, key_component_count);

    const std::size_t degree = current_context.poly_modulus_degree;
    const std::size_t decomp_modulus_size = current_context.coeff_moduli.size();
    const std::size_t rns_modulus_size = decomp_modulus_size + 1;
    const auto& current_tables = cached_gpu_tables(current_context);
    const auto& key_tables = cached_gpu_tables(key_context);
    const std::size_t current_total = current_context.rns_word_count();
    const std::size_t output_total = checked_mul(
        checked_mul(key_component_count, rns_modulus_size, "keyswitch output dimensions"),
        degree,
        "keyswitch output words");

    check_cuda(cudaMemcpy(
                   d_target_coeff, d_target_ntt,
                   checked_mul(current_total, sizeof(std::uint64_t),
                               "copy keyswitch target coeff scratch"),
                   cudaMemcpyDeviceToDevice),
               "copy keyswitch target coeff scratch");

    run_seal_ntt_device(
        d_target_coeff,
        current_tables.moduli.get(),
        current_tables.inverse_roots.get(),
        current_tables.inverse_degree.get(),
        degree,
        decomp_modulus_size,
        true);

    constexpr int block_size = 256;
    const int degree_grid = static_cast<int>((degree + block_size - 1) / block_size);
    for (std::size_t tower = 0; tower < rns_modulus_size; ++tower) {
        const std::size_t key_index =
            tower == decomp_modulus_size ? key_context.coeff_moduli.size() - 1 : tower;
        const std::uint64_t target_modulus = key_context.coeff_moduli[key_index];
        for (std::size_t j = 0; j < decomp_modulus_size; ++j) {
            std::uint64_t* operand =
                d_operands + (tower * decomp_modulus_size + j) * degree;
            if (tower == j) {
                check_cuda(cudaMemcpy(
                               operand, d_target_ntt + j * degree,
                               checked_mul(degree, sizeof(std::uint64_t), "copy diagonal operand"),
                               cudaMemcpyDeviceToDevice),
                           "copy diagonal operand");
                continue;
            }

            convert_coeff_modulus_kernel<<<degree_grid, block_size>>>(
                d_target_coeff + j * degree,
                operand,
                current_context.coeff_moduli[j],
                target_modulus,
                degree);
            check_cuda(cudaGetLastError(), "keyswitch convert operand modulus");
            run_seal_ntt_device(
                operand,
                key_tables.moduli.get() + key_index,
                key_tables.forward_roots.get() + key_index * degree,
                key_tables.inverse_degree.get() + key_index,
                degree,
                1,
                false);
        }
    }

    const int output_grid = static_cast<int>((output_total + block_size - 1) / block_size);
    keyswitch_stage1_accumulate_kernel<<<output_grid, block_size>>>(
        d_operands,
        d_flattened_key,
        d_output,
        d_output_moduli,
        degree,
        decomp_modulus_size,
        rns_modulus_size,
        key_component_count,
        output_total);
    check_cuda(cudaGetLastError(), "keyswitch stage1 accumulate");
}

void run_keyswitch_stage1_accumulate_batched_device(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const std::uint64_t* d_targets_ntt,
    const std::uint64_t* d_flattened_keys,
    std::uint64_t* d_target_coeff,
    std::uint64_t* d_operands,
    std::uint64_t* d_output,
    const std::uint64_t* d_output_moduli,
    std::size_t switch_component_count,
    std::size_t key_component_count) {
    if (d_targets_ntt == nullptr || d_flattened_keys == nullptr ||
        d_target_coeff == nullptr || d_operands == nullptr ||
        d_output == nullptr || d_output_moduli == nullptr)
        throw std::invalid_argument("GPU batched keyswitch stage1 device pointers must not be null");
    if (switch_component_count == 0)
        throw std::invalid_argument("GPU batched keyswitch stage1 requires at least one switch component");
    validate_keyswitch_stage1_dimensions(
        current_context, key_context, key_component_count);

    const std::size_t degree = current_context.poly_modulus_degree;
    const std::size_t decomp_modulus_size = current_context.coeff_moduli.size();
    const std::size_t rns_modulus_size = decomp_modulus_size + 1;
    const auto& current_tables = cached_gpu_tables(current_context);
    const auto& key_tables = cached_gpu_tables(key_context);
    const std::size_t current_total = current_context.rns_word_count();
    const std::size_t target_words =
        checked_mul(switch_component_count, current_total,
                    "batched keyswitch target coeff words");

    check_cuda(cudaMemcpy(
                   d_target_coeff, d_targets_ntt,
                   checked_mul(target_words, sizeof(std::uint64_t),
                               "copy batched keyswitch target coeff scratch"),
                   cudaMemcpyDeviceToDevice),
               "copy batched keyswitch target coeff scratch");

    run_seal_ntt_repeated_tables_device(
        d_target_coeff,
        current_tables.moduli.get(),
        current_tables.inverse_roots.get(),
        current_tables.inverse_degree.get(),
        degree,
        decomp_modulus_size,
        switch_component_count,
        true);

    constexpr int block_size = 256;
    const std::size_t operand_total = checked_mul(
        checked_mul(rns_modulus_size, decomp_modulus_size,
                    "batched keyswitch operand dimensions"),
        checked_mul(switch_component_count, degree,
                    "batched keyswitch operand words"),
        "batched keyswitch operand words");
    const int operand_grid =
        static_cast<int>((operand_total + block_size - 1) / block_size);
    keyswitch_stage1_fill_batched_operands_kernel<<<operand_grid, block_size>>>(
        d_targets_ntt,
        d_target_coeff,
        d_operands,
        current_tables.moduli.get(),
        d_output_moduli,
        degree,
        decomp_modulus_size,
        rns_modulus_size,
        switch_component_count,
        operand_total);
    check_cuda(cudaGetLastError(), "keyswitch stage1 fill batched operands");

    for (std::size_t tower = 0; tower < rns_modulus_size; ++tower) {
        const std::size_t key_index =
            tower == decomp_modulus_size ? key_context.coeff_moduli.size() - 1 : tower;
        for (std::size_t j = 0; j < decomp_modulus_size; ++j) {
            if (tower == j)
                continue;
            std::uint64_t* operand =
                d_operands +
                ((tower * decomp_modulus_size + j) * switch_component_count) *
                    degree;
            run_seal_ntt_repeated_tables_device(
                operand,
                key_tables.moduli.get() + key_index,
                key_tables.forward_roots.get() + key_index * degree,
                key_tables.inverse_degree.get() + key_index,
                degree,
                1,
                switch_component_count,
                false);
        }
    }

    const std::size_t key_words_per_switch_component = checked_mul(
        checked_mul(decomp_modulus_size, key_component_count,
                    "batched keyswitch key dimensions"),
        checked_mul(rns_modulus_size, degree,
                    "batched keyswitch key words"),
        "batched keyswitch key words");
    const std::size_t output_total = checked_mul(
        checked_mul(switch_component_count, key_component_count,
                    "batched keyswitch output dimensions"),
        checked_mul(rns_modulus_size, degree,
                    "batched keyswitch output words"),
        "batched keyswitch output words");
    const int output_grid =
        static_cast<int>((output_total + block_size - 1) / block_size);
    keyswitch_stage1_accumulate_batched_kernel<<<output_grid, block_size>>>(
        d_operands,
        d_flattened_keys,
        d_output,
        d_output_moduli,
        degree,
        decomp_modulus_size,
        rns_modulus_size,
        switch_component_count,
        key_component_count,
        key_words_per_switch_component,
        output_total);
    check_cuda(cudaGetLastError(), "keyswitch stage1 batched accumulate");
}

void run_keyswitch_stage1_accumulate_grouped_batched_device(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const std::uint64_t* d_targets_ntt,
    const std::uint64_t* d_flattened_keys,
    std::uint64_t* d_target_coeff,
    std::uint64_t* d_operands,
    std::uint64_t* d_output,
    const std::uint64_t* d_output_moduli,
    std::size_t group_count,
    std::size_t switch_component_count,
    std::size_t key_component_count) {
    if (d_targets_ntt == nullptr || d_flattened_keys == nullptr ||
        d_target_coeff == nullptr || d_operands == nullptr ||
        d_output == nullptr || d_output_moduli == nullptr)
        throw std::invalid_argument(
            "GPU grouped keyswitch stage1 device pointers must not be null");
    if (group_count == 0 || switch_component_count == 0)
        throw std::invalid_argument(
            "GPU grouped keyswitch stage1 requires at least one group and switch component");
    validate_keyswitch_stage1_dimensions(
        current_context, key_context, key_component_count);

    const std::size_t degree = current_context.poly_modulus_degree;
    const std::size_t decomp_modulus_size = current_context.coeff_moduli.size();
    const std::size_t rns_modulus_size = decomp_modulus_size + 1;
    const std::size_t total_switch_component_count =
        checked_mul(group_count, switch_component_count,
                    "grouped keyswitch switch component count");
    const auto& current_tables = cached_gpu_tables(current_context);
    const auto& key_tables = cached_gpu_tables(key_context);
    const std::size_t current_total = current_context.rns_word_count();
    const std::size_t target_words =
        checked_mul(total_switch_component_count, current_total,
                    "grouped keyswitch target coeff words");

    check_cuda(cudaMemcpy(
                   d_target_coeff, d_targets_ntt,
                   checked_mul(target_words, sizeof(std::uint64_t),
                               "copy grouped keyswitch target coeff scratch"),
                   cudaMemcpyDeviceToDevice),
               "copy grouped keyswitch target coeff scratch");

    run_seal_ntt_repeated_tables_device(
        d_target_coeff,
        current_tables.moduli.get(),
        current_tables.inverse_roots.get(),
        current_tables.inverse_degree.get(),
        degree,
        decomp_modulus_size,
        total_switch_component_count,
        true);

    constexpr int block_size = 256;
    const std::size_t operand_total = checked_mul(
        checked_mul(rns_modulus_size, decomp_modulus_size,
                    "grouped keyswitch operand dimensions"),
        checked_mul(total_switch_component_count, degree,
                    "grouped keyswitch operand words"),
        "grouped keyswitch operand words");
    const int operand_grid =
        static_cast<int>((operand_total + block_size - 1) / block_size);
    keyswitch_stage1_fill_batched_operands_kernel<<<operand_grid, block_size>>>(
        d_targets_ntt,
        d_target_coeff,
        d_operands,
        current_tables.moduli.get(),
        d_output_moduli,
        degree,
        decomp_modulus_size,
        rns_modulus_size,
        total_switch_component_count,
        operand_total);
    check_cuda(cudaGetLastError(), "grouped keyswitch stage1 fill operands");

    for (std::size_t tower = 0; tower < rns_modulus_size; ++tower) {
        const std::size_t key_index =
            tower == decomp_modulus_size ? key_context.coeff_moduli.size() - 1 : tower;
        for (std::size_t j = 0; j < decomp_modulus_size; ++j) {
            if (tower == j)
                continue;
            std::uint64_t* operand =
                d_operands +
                ((tower * decomp_modulus_size + j) *
                 total_switch_component_count) *
                    degree;
            run_seal_ntt_repeated_tables_device(
                operand,
                key_tables.moduli.get() + key_index,
                key_tables.forward_roots.get() + key_index * degree,
                key_tables.inverse_degree.get() + key_index,
                degree,
                1,
                total_switch_component_count,
                false);
        }
    }

    const std::size_t key_words_per_switch_component = checked_mul(
        checked_mul(decomp_modulus_size, key_component_count,
                    "grouped keyswitch key dimensions"),
        checked_mul(rns_modulus_size, degree,
                    "grouped keyswitch key words"),
        "grouped keyswitch key words");
    const std::size_t output_total = checked_mul(
        checked_mul(total_switch_component_count, key_component_count,
                    "grouped keyswitch output dimensions"),
        checked_mul(rns_modulus_size, degree,
                    "grouped keyswitch output words"),
        "grouped keyswitch output words");
    const int output_grid =
        static_cast<int>((output_total + block_size - 1) / block_size);
    keyswitch_stage1_accumulate_grouped_batched_kernel<<<output_grid, block_size>>>(
        d_operands,
        d_flattened_keys,
        d_output,
        d_output_moduli,
        degree,
        decomp_modulus_size,
        rns_modulus_size,
        group_count,
        switch_component_count,
        key_component_count,
        key_words_per_switch_component,
        output_total);
    check_cuda(cudaGetLastError(), "grouped keyswitch stage1 accumulate");
}

void run_keyswitch_stage1_accumulate_grouped_independent_device(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const std::uint64_t* d_targets_ntt,
    std::uint64_t** d_flattened_key_ptrs,
    std::uint64_t* d_target_coeff,
    std::uint64_t* d_operands,
    std::uint64_t* d_output,
    const std::uint64_t* d_output_moduli,
    std::size_t group_count,
    std::size_t switch_component_count,
    std::size_t key_component_count) {
    if (d_targets_ntt == nullptr || d_flattened_key_ptrs == nullptr ||
        d_target_coeff == nullptr || d_operands == nullptr ||
        d_output == nullptr || d_output_moduli == nullptr)
        throw std::invalid_argument(
            "GPU independent grouped keyswitch stage1 pointers must not be null");
    if (group_count == 0 || switch_component_count == 0)
        throw std::invalid_argument(
            "GPU independent grouped keyswitch stage1 requires at least one group and switch component");
    validate_keyswitch_stage1_dimensions(
        current_context, key_context, key_component_count);

    const std::size_t degree = current_context.poly_modulus_degree;
    const std::size_t decomp_modulus_size = current_context.coeff_moduli.size();
    const std::size_t rns_modulus_size = decomp_modulus_size + 1;
    const std::size_t total_switch_component_count =
        checked_mul(group_count, switch_component_count,
                    "independent grouped keyswitch switch component count");
    const auto& current_tables = cached_gpu_tables(current_context);
    const auto& key_tables = cached_gpu_tables(key_context);
    const std::size_t current_total = current_context.rns_word_count();
    const std::size_t target_words =
        checked_mul(total_switch_component_count, current_total,
                    "independent grouped keyswitch target coeff words");

    check_cuda(cudaMemcpy(
                   d_target_coeff, d_targets_ntt,
                   checked_mul(target_words, sizeof(std::uint64_t),
                               "copy independent grouped keyswitch target coeff scratch"),
                   cudaMemcpyDeviceToDevice),
               "copy independent grouped keyswitch target coeff scratch");

    run_seal_ntt_repeated_tables_device(
        d_target_coeff,
        current_tables.moduli.get(),
        current_tables.inverse_roots.get(),
        current_tables.inverse_degree.get(),
        degree,
        decomp_modulus_size,
        total_switch_component_count,
        true);

    constexpr int block_size = 256;
    const std::size_t operand_total = checked_mul(
        checked_mul(rns_modulus_size, decomp_modulus_size,
                    "independent grouped keyswitch operand dimensions"),
        checked_mul(total_switch_component_count, degree,
                    "independent grouped keyswitch operand words"),
        "independent grouped keyswitch operand words");
    const int operand_grid =
        static_cast<int>((operand_total + block_size - 1) / block_size);
    keyswitch_stage1_fill_batched_operands_kernel<<<operand_grid, block_size>>>(
        d_targets_ntt,
        d_target_coeff,
        d_operands,
        current_tables.moduli.get(),
        d_output_moduli,
        degree,
        decomp_modulus_size,
        rns_modulus_size,
        total_switch_component_count,
        operand_total);
    check_cuda(cudaGetLastError(),
               "independent grouped keyswitch stage1 fill operands");

    for (std::size_t tower = 0; tower < rns_modulus_size; ++tower) {
        const std::size_t key_index =
            tower == decomp_modulus_size ? key_context.coeff_moduli.size() - 1 : tower;
        for (std::size_t j = 0; j < decomp_modulus_size; ++j) {
            if (tower == j)
                continue;
            std::uint64_t* operand =
                d_operands +
                ((tower * decomp_modulus_size + j) *
                 total_switch_component_count) *
                    degree;
            run_seal_ntt_repeated_tables_device(
                operand,
                key_tables.moduli.get() + key_index,
                key_tables.forward_roots.get() + key_index * degree,
                key_tables.inverse_degree.get() + key_index,
                degree,
                1,
                total_switch_component_count,
                false);
        }
    }

    const std::size_t output_total = checked_mul(
        checked_mul(total_switch_component_count, key_component_count,
                    "independent grouped keyswitch output dimensions"),
        checked_mul(rns_modulus_size, degree,
                    "independent grouped keyswitch output words"),
        "independent grouped keyswitch output words");
    const int output_grid =
        static_cast<int>((output_total + block_size - 1) / block_size);
    keyswitch_stage1_accumulate_grouped_independent_kernel<<<output_grid, block_size>>>(
        d_operands,
        d_flattened_key_ptrs,
        d_output,
        d_output_moduli,
        degree,
        decomp_modulus_size,
        rns_modulus_size,
        group_count,
        switch_component_count,
        key_component_count,
        output_total);
    check_cuda(cudaGetLastError(),
               "independent grouped keyswitch stage1 accumulate");
}

std::vector<std::uint64_t> run_keyswitch_stage1_accumulate(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const std::vector<std::uint64_t>& target_ntt,
    const std::vector<std::uint64_t>& flattened_key,
    std::size_t key_component_count) {
    validate_keyswitch_stage1_dimensions(
        current_context, key_context, key_component_count);
    validate_poly_shape(current_context, target_ntt);

    const std::size_t degree = current_context.poly_modulus_degree;
    const std::size_t decomp_modulus_size = current_context.coeff_moduli.size();
    const std::size_t rns_modulus_size = decomp_modulus_size + 1;
    const std::size_t key_words = checked_mul(
        checked_mul(decomp_modulus_size, key_component_count, "keyswitch key dimensions"),
        checked_mul(rns_modulus_size, degree, "keyswitch key words"),
        "keyswitch key words");
    if (flattened_key.size() != key_words)
        throw std::invalid_argument("unexpected flattened keyswitch key size");

    const std::size_t current_total = current_context.rns_word_count();
    const std::size_t operand_total = checked_mul(
        checked_mul(rns_modulus_size, decomp_modulus_size, "keyswitch operand dimensions"),
        degree,
        "keyswitch operand words");
    const std::size_t output_total = checked_mul(
        checked_mul(key_component_count, rns_modulus_size, "keyswitch output dimensions"),
        degree,
        "keyswitch output words");

    const std::vector<std::uint64_t> output_moduli =
        make_keyswitch_output_moduli(current_context, key_context);
    DeviceBuffer<std::uint64_t> d_target_ntt(current_total);
    DeviceBuffer<std::uint64_t> d_target_coeff(current_total);
    DeviceBuffer<std::uint64_t> d_operands(operand_total);
    DeviceBuffer<std::uint64_t> d_key(flattened_key.size());
    DeviceBuffer<std::uint64_t> d_output(output_total);
    DeviceBuffer<std::uint64_t> d_output_moduli(rns_modulus_size);

    copy_to_device(target_ntt, d_target_ntt, "copy keyswitch target ntt");
    copy_to_device(flattened_key, d_key, "copy flattened keyswitch key");
    copy_to_device(output_moduli, d_output_moduli, "copy keyswitch output moduli");

    run_keyswitch_stage1_accumulate_device(
        current_context, key_context, d_target_ntt.get(), d_key.get(),
        d_target_coeff.get(), d_operands.get(), d_output.get(),
        d_output_moduli.get(), key_component_count);

    std::vector<std::uint64_t> output(output_total);
    check_cuda(cudaMemcpy(
                   output.data(), d_output.get(),
                   checked_mul(output.size(), sizeof(std::uint64_t), "copy keyswitch stage1 output"),
                   cudaMemcpyDeviceToHost),
               "copy keyswitch stage1 output");
    return output;
}

void validate_keyswitch_stage2_dimensions(
    const GpuCkksContext& switch_context,
    const GpuCkksContext& current_context,
    std::size_t key_component_count) {
    const std::size_t degree = current_context.poly_modulus_degree;
    const std::size_t decomp_modulus_size = current_context.coeff_moduli.size();
    const std::size_t rns_modulus_size = decomp_modulus_size + 1;
    if (degree == 0 || key_component_count == 0)
        throw std::invalid_argument("invalid GPU keyswitch stage2 dimensions");
    if (switch_context.poly_modulus_degree != degree ||
        switch_context.coeff_moduli.size() != rns_modulus_size)
        throw std::invalid_argument("switch context must contain current moduli plus the special prime");
    for (std::size_t i = 0; i < decomp_modulus_size; ++i) {
        if (switch_context.coeff_moduli[i] != current_context.coeff_moduli[i])
            throw std::invalid_argument("switch context current moduli do not match");
    }
}

void run_keyswitch_stage2_modswitch_accumulate_device(
    const GpuCkksContext& switch_context,
    const GpuCkksContext& current_context,
    const std::uint64_t* d_stage1_product,
    std::uint64_t* d_accumulator_ntt,
    std::uint64_t* d_product,
    std::uint64_t* d_rescaled,
    std::uint64_t* d_last,
    std::uint64_t* d_correction,
    std::size_t key_component_count) {
    if (d_stage1_product == nullptr || d_accumulator_ntt == nullptr ||
        d_product == nullptr || d_rescaled == nullptr ||
        d_last == nullptr || d_correction == nullptr)
        throw std::invalid_argument("GPU keyswitch stage2 device pointers must not be null");
    validate_keyswitch_stage2_dimensions(
        switch_context, current_context, key_component_count);

    const std::size_t switch_poly_words = switch_context.rns_word_count();
    const std::size_t current_poly_words = current_context.rns_word_count();
    const std::size_t degree = current_context.poly_modulus_degree;
    const auto& current_tables = cached_gpu_tables(current_context);

    constexpr int block_size = 256;
    const int add_grid =
        static_cast<int>((current_poly_words + block_size - 1) / block_size);
    for (std::size_t component = 0; component < key_component_count; ++component) {
        check_cuda(cudaMemcpy(
                       d_product,
                       d_stage1_product + component * switch_poly_words,
                       checked_mul(switch_poly_words, sizeof(std::uint64_t),
                                   "copy keyswitch stage1 component"),
                       cudaMemcpyDeviceToDevice),
                   "copy keyswitch stage1 component");
        run_rescale_ntt_to_next_device_into(
            switch_context, d_product, d_rescaled, d_last, d_correction);
        rns_add_kernel<<<add_grid, block_size>>>(
            d_accumulator_ntt + component * current_poly_words,
            d_rescaled,
            current_tables.moduli.get(),
            degree,
            current_poly_words);
        check_cuda(cudaGetLastError(), "keyswitch stage2 accumulator add");
    }
}

void run_keyswitch_stage2_modswitch_accumulate_batched_device(
    const GpuCkksContext& switch_context,
    const GpuCkksContext& current_context,
    const std::uint64_t* d_stage1_products,
    std::uint64_t* d_accumulator_ntt,
    std::uint64_t* d_rescaled,
    std::uint64_t* d_last,
    std::uint64_t* d_correction,
    std::size_t switch_component_count,
    std::size_t key_component_count) {
    if (switch_component_count == 0)
        return;
    if (d_stage1_products == nullptr || d_accumulator_ntt == nullptr ||
        d_rescaled == nullptr || d_last == nullptr || d_correction == nullptr)
        throw std::invalid_argument("GPU batched keyswitch stage2 device pointers must not be null");
    validate_keyswitch_stage2_dimensions(
        switch_context, current_context, key_component_count);

    const std::size_t batch_count = checked_mul(
        switch_component_count, key_component_count,
        "batched keyswitch stage2 batch dimensions");
    const std::size_t current_poly_words = current_context.rns_word_count();
    const std::size_t current_modulus_size = current_context.coeff_moduli.size();
    const std::size_t degree = current_context.poly_modulus_degree;
    const auto& current_tables = cached_gpu_tables(current_context);

    run_rescale_ntt_to_next_batched_device_into(
        switch_context, d_stage1_products, d_rescaled, d_last, d_correction,
        batch_count);

    constexpr int block_size = 256;
    const std::size_t add_total = checked_mul(
        key_component_count, current_poly_words,
        "batched keyswitch stage2 accumulator words");
    const int add_grid =
        static_cast<int>((add_total + block_size - 1) / block_size);
    keyswitch_stage2_accumulate_batched_kernel<<<add_grid, block_size>>>(
        d_rescaled, d_accumulator_ntt, current_tables.moduli.get(), degree,
        current_modulus_size, switch_component_count, key_component_count,
        add_total);
    check_cuda(cudaGetLastError(), "batched keyswitch stage2 accumulator add");
}

void run_keyswitch_stage2_modswitch_accumulate_grouped_batched_device(
    const GpuCkksContext& switch_context,
    const GpuCkksContext& current_context,
    const std::uint64_t* d_stage1_products,
    std::uint64_t* d_accumulators_ntt,
    std::uint64_t* d_rescaled,
    std::uint64_t* d_last,
    std::uint64_t* d_correction,
    std::size_t group_count,
    std::size_t switch_component_count,
    std::size_t key_component_count) {
    if (group_count == 0 || switch_component_count == 0)
        return;
    if (d_stage1_products == nullptr || d_accumulators_ntt == nullptr ||
        d_rescaled == nullptr || d_last == nullptr || d_correction == nullptr)
        throw std::invalid_argument(
            "GPU grouped keyswitch stage2 device pointers must not be null");
    validate_keyswitch_stage2_dimensions(
        switch_context, current_context, key_component_count);

    const std::size_t total_switch_component_count =
        checked_mul(group_count, switch_component_count,
                    "grouped keyswitch stage2 switch components");
    const std::size_t batch_count = checked_mul(
        total_switch_component_count, key_component_count,
        "grouped keyswitch stage2 batch dimensions");
    const std::size_t current_poly_words = current_context.rns_word_count();
    const std::size_t current_modulus_size = current_context.coeff_moduli.size();
    const std::size_t degree = current_context.poly_modulus_degree;
    const auto& current_tables = cached_gpu_tables(current_context);

    run_rescale_ntt_to_next_batched_device_into(
        switch_context, d_stage1_products, d_rescaled, d_last, d_correction,
        batch_count);

    constexpr int block_size = 256;
    const std::size_t add_total = checked_mul(
        checked_mul(group_count, key_component_count,
                    "grouped keyswitch accumulator dimensions"),
        current_poly_words,
        "grouped keyswitch accumulator words");
    const int add_grid =
        static_cast<int>((add_total + block_size - 1) / block_size);
    keyswitch_stage2_accumulate_grouped_batched_kernel<<<add_grid, block_size>>>(
        d_rescaled, d_accumulators_ntt, current_tables.moduli.get(), degree,
        current_modulus_size, group_count, switch_component_count,
        key_component_count, add_total);
    check_cuda(cudaGetLastError(), "grouped keyswitch stage2 accumulator add");
}

std::vector<std::uint64_t> run_keyswitch_stage2_modswitch_accumulate(
    const GpuCkksContext& switch_context,
    const GpuCkksContext& current_context,
    const std::vector<std::uint64_t>& stage1_product,
    const std::vector<std::uint64_t>& accumulator_ntt,
    std::size_t key_component_count) {
    validate_keyswitch_stage2_dimensions(
        switch_context, current_context, key_component_count);

    const std::size_t switch_poly_words = switch_context.rns_word_count();
    const std::size_t current_poly_words = current_context.rns_word_count();
    const std::size_t expected_stage1_words =
        checked_mul(key_component_count, switch_poly_words, "keyswitch stage2 input words");
    const std::size_t expected_acc_words =
        checked_mul(key_component_count, current_poly_words, "keyswitch accumulator words");
    if (stage1_product.size() != expected_stage1_words)
        throw std::invalid_argument("unexpected stage1 product size");
    if (accumulator_ntt.size() != expected_acc_words)
        throw std::invalid_argument("unexpected accumulator size");

    const std::size_t degree = current_context.poly_modulus_degree;
    DeviceBuffer<std::uint64_t> d_accumulator(accumulator_ntt.size());
    DeviceBuffer<std::uint64_t> d_stage1(stage1_product.size());
    DeviceBuffer<std::uint64_t> d_product(switch_poly_words);
    DeviceBuffer<std::uint64_t> d_rescaled(current_poly_words);
    DeviceBuffer<std::uint64_t> d_last(degree);
    DeviceBuffer<std::uint64_t> d_correction(current_poly_words);
    copy_to_device(stage1_product, d_stage1, "copy keyswitch stage1 product");
    copy_to_device(accumulator_ntt, d_accumulator, "copy keyswitch accumulator");

    run_keyswitch_stage2_modswitch_accumulate_device(
        switch_context, current_context, d_stage1.get(), d_accumulator.get(),
        d_product.get(), d_rescaled.get(), d_last.get(), d_correction.get(),
        key_component_count);

    std::vector<std::uint64_t> output(accumulator_ntt.size());
    check_cuda(cudaMemcpy(
                   output.data(), d_accumulator.get(),
                   checked_mul(output.size(), sizeof(std::uint64_t),
                               "copy keyswitch stage2 output"),
                   cudaMemcpyDeviceToHost),
               "copy keyswitch stage2 output");
    return output;
}

std::vector<std::uint64_t> run_keyswitch_batched_accumulate(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const GpuCkksContext& switch_context,
    const std::vector<std::uint64_t>& targets_ntt,
    const std::vector<std::uint64_t>& flattened_keys,
    const std::vector<std::uint64_t>& accumulator_ntt,
    std::size_t switch_component_count,
    std::size_t key_component_count) {
    if (switch_component_count == 0)
        return accumulator_ntt;
    validate_keyswitch_stage1_dimensions(
        current_context, key_context, key_component_count);
    validate_keyswitch_stage2_dimensions(
        switch_context, current_context, key_component_count);

    const std::size_t degree = current_context.poly_modulus_degree;
    const std::size_t decomp_modulus_size = current_context.coeff_moduli.size();
    const std::size_t rns_modulus_size = decomp_modulus_size + 1;
    const std::size_t current_total = current_context.rns_word_count();
    const std::size_t switch_poly_words = switch_context.rns_word_count();
    const std::size_t key_words_per_component = checked_mul(
        checked_mul(decomp_modulus_size, key_component_count, "batched keyswitch key dimensions"),
        checked_mul(rns_modulus_size, degree, "batched keyswitch key words"),
        "batched keyswitch key words");
    const std::size_t expected_targets = checked_mul(
        switch_component_count, current_total, "batched keyswitch target words");
    const std::size_t expected_keys = checked_mul(
        switch_component_count, key_words_per_component, "batched keyswitch key words");
    const std::size_t expected_accumulator = checked_mul(
        key_component_count, current_total, "batched keyswitch accumulator words");
    if (targets_ntt.size() != expected_targets)
        throw std::invalid_argument("unexpected batched keyswitch target size");
    if (flattened_keys.size() != expected_keys)
        throw std::invalid_argument("unexpected batched keyswitch key size");
    if (accumulator_ntt.size() != expected_accumulator)
        throw std::invalid_argument("unexpected batched keyswitch accumulator size");

    const std::size_t operand_total = checked_mul(
        checked_mul(rns_modulus_size, decomp_modulus_size, "batched keyswitch operand dimensions"),
        checked_mul(keyswitch_stage1_switch_batch_size(switch_component_count), degree,
                    "batched keyswitch operand words"),
        "batched keyswitch operand words");
    const std::size_t stage1_total = checked_mul(
        key_component_count, switch_poly_words, "batched keyswitch stage1 words");
    const std::size_t max_stage1_switch_batch =
        keyswitch_stage1_switch_batch_size(switch_component_count);

    const std::vector<std::uint64_t> output_moduli =
        make_keyswitch_output_moduli(current_context, key_context);
    DeviceBuffer<std::uint64_t> d_targets(targets_ntt.size());
    DeviceBuffer<std::uint64_t> d_keys(flattened_keys.size());
    DeviceBuffer<std::uint64_t> d_accumulator(accumulator_ntt.size());
    DeviceBuffer<std::uint64_t> d_target_coeff(
        checked_mul(max_stage1_switch_batch, current_total,
                    "batched keyswitch target coeff scratch"));
    DeviceBuffer<std::uint64_t> d_operands(operand_total);
    DeviceBuffer<std::uint64_t> d_stage1(
        checked_mul(max_stage1_switch_batch, stage1_total,
                    "batched keyswitch stage1 scratch"));
    DeviceBuffer<std::uint64_t> d_output_moduli(rns_modulus_size);
    DeviceBuffer<std::uint64_t> d_rescaled(
        checked_mul(
            checked_mul(max_stage1_switch_batch, key_component_count,
                        "batched keyswitch stage2 rescaled dimensions"),
            current_total,
            "batched keyswitch stage2 rescaled words"));
    DeviceBuffer<std::uint64_t> d_last(
        checked_mul(
            checked_mul(max_stage1_switch_batch, key_component_count,
                        "batched keyswitch stage2 last dimensions"),
            degree,
            "batched keyswitch stage2 last words"));
    DeviceBuffer<std::uint64_t> d_correction(d_rescaled.count());

    copy_to_device(targets_ntt, d_targets, "copy batched keyswitch targets");
    copy_to_device(flattened_keys, d_keys, "copy batched keyswitch keys");
    copy_to_device(accumulator_ntt, d_accumulator, "copy batched keyswitch accumulator");
    copy_to_device(output_moduli, d_output_moduli, "copy batched keyswitch output moduli");

    for (std::size_t chunk_start = 0;
         chunk_start < switch_component_count;
         chunk_start += max_stage1_switch_batch) {
        const std::size_t chunk_count = std::min(
            max_stage1_switch_batch, switch_component_count - chunk_start);
        run_keyswitch_stage1_accumulate_batched_device(
            current_context, key_context,
            d_targets.get() + chunk_start * current_total,
            d_keys.get() + chunk_start * key_words_per_component,
            d_target_coeff.get(), d_operands.get(), d_stage1.get(),
            d_output_moduli.get(), chunk_count, key_component_count);

        run_keyswitch_stage2_modswitch_accumulate_batched_device(
            switch_context, current_context, d_stage1.get(), d_accumulator.get(),
            d_rescaled.get(), d_last.get(), d_correction.get(), chunk_count,
            key_component_count);
    }

    std::vector<std::uint64_t> output(accumulator_ntt.size());
    check_cuda(cudaMemcpy(
                   output.data(), d_accumulator.get(),
                   checked_mul(output.size(), sizeof(std::uint64_t),
                               "copy batched keyswitch output"),
                   cudaMemcpyDeviceToHost),
               "copy batched keyswitch output");
    return output;
}

struct ThreadLocalBatchedKeyswitchScratch {
    DeviceBuffer<std::uint64_t> d_group_targets;
    DeviceBuffer<std::uint64_t> d_target_coeff;
    DeviceBuffer<std::uint64_t> d_operands;
    DeviceBuffer<std::uint64_t> d_stage1;
    DeviceBuffer<std::uint64_t> d_output_moduli;
    DeviceBuffer<std::uint64_t> d_rescaled;
    DeviceBuffer<std::uint64_t> d_last;
    DeviceBuffer<std::uint64_t> d_correction;
};

ThreadLocalBatchedKeyswitchScratch& thread_local_batched_keyswitch_scratch() {
    thread_local ThreadLocalBatchedKeyswitchScratch scratch;
    return scratch;
}

struct ThreadLocalMlweStripRescaleScratch {
    GpuDeviceRlweCiphertext packed_batch;
    GpuDeviceRlweCiphertext rescaled_batch;
    DeviceBuffer<std::uint64_t> d_last;
    DeviceBuffer<std::uint64_t> d_correction;
};

ThreadLocalMlweStripRescaleScratch& thread_local_mlwe_strip_rescale_scratch() {
    thread_local ThreadLocalMlweStripRescaleScratch scratch;
    return scratch;
}

void run_keyswitch_batched_accumulate_device_inputs(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const GpuCkksContext& switch_context,
    const std::uint64_t* d_targets_ntt,
    const std::uint64_t* d_flattened_keys,
    std::size_t flattened_key_words,
    std::uint64_t* d_accumulator_ntt,
    std::size_t switch_component_count,
    std::size_t key_component_count) {
    if (switch_component_count == 0)
        return;
    if (d_targets_ntt == nullptr || d_flattened_keys == nullptr ||
        d_accumulator_ntt == nullptr)
        throw std::invalid_argument("device batched keyswitch pointers must not be null");
    validate_keyswitch_stage1_dimensions(
        current_context, key_context, key_component_count);
    validate_keyswitch_stage2_dimensions(
        switch_context, current_context, key_component_count);

    const std::size_t degree = current_context.poly_modulus_degree;
    const std::size_t decomp_modulus_size = current_context.coeff_moduli.size();
    const std::size_t rns_modulus_size = decomp_modulus_size + 1;
    const std::size_t current_total = current_context.rns_word_count();
    const std::size_t switch_poly_words = switch_context.rns_word_count();
    const std::size_t key_words_per_component = checked_mul(
        checked_mul(decomp_modulus_size, key_component_count,
                    "device batched keyswitch key dimensions"),
        checked_mul(rns_modulus_size, degree,
                    "device batched keyswitch key words"),
        "device batched keyswitch key words");
    const std::size_t expected_keys = checked_mul(
        switch_component_count, key_words_per_component,
        "device batched keyswitch key words");
    if (flattened_key_words != expected_keys)
        throw std::invalid_argument("unexpected device batched keyswitch key size");

    const std::size_t max_stage1_switch_batch =
        keyswitch_stage1_switch_batch_size(switch_component_count);
    const std::size_t operand_total = checked_mul(
        checked_mul(rns_modulus_size, decomp_modulus_size,
                    "device batched keyswitch operand dimensions"),
        checked_mul(max_stage1_switch_batch, degree,
                    "device batched keyswitch operand words"),
        "device batched keyswitch operand words");
    const std::size_t stage1_total = checked_mul(
        key_component_count, switch_poly_words,
        "device batched keyswitch stage1 words");

    const std::vector<std::uint64_t> output_moduli =
        make_keyswitch_output_moduli(current_context, key_context);
    auto& scratch = thread_local_batched_keyswitch_scratch();
    scratch.d_target_coeff.ensure(
        checked_mul(max_stage1_switch_batch, current_total,
                    "device batched keyswitch target coeff scratch"));
    scratch.d_operands.ensure(operand_total);
    scratch.d_stage1.ensure(
        checked_mul(max_stage1_switch_batch, stage1_total,
                    "device batched keyswitch stage1 scratch"));
    scratch.d_output_moduli.ensure(rns_modulus_size);
    const std::size_t max_stage2_batch = checked_mul(
        max_stage1_switch_batch, key_component_count,
        "device batched keyswitch stage2 batch dimensions");
    scratch.d_rescaled.ensure(
        checked_mul(max_stage2_batch, current_total,
                    "device batched keyswitch stage2 rescaled scratch"));
    scratch.d_last.ensure(
        checked_mul(max_stage2_batch, degree,
                    "device batched keyswitch stage2 last scratch"));
    scratch.d_correction.ensure(
        checked_mul(max_stage2_batch, current_total,
                    "device batched keyswitch stage2 correction scratch"));

    copy_to_device(output_moduli, scratch.d_output_moduli,
                   "copy device batched keyswitch output moduli");

    for (std::size_t chunk_start = 0;
         chunk_start < switch_component_count;
         chunk_start += max_stage1_switch_batch) {
        const std::size_t chunk_count = std::min(
            max_stage1_switch_batch, switch_component_count - chunk_start);
        run_keyswitch_stage1_accumulate_batched_device(
            current_context, key_context,
            d_targets_ntt + chunk_start * current_total,
            d_flattened_keys + chunk_start * key_words_per_component,
            scratch.d_target_coeff.get(), scratch.d_operands.get(),
            scratch.d_stage1.get(), scratch.d_output_moduli.get(),
            chunk_count, key_component_count);

        run_keyswitch_stage2_modswitch_accumulate_batched_device(
            switch_context, current_context, scratch.d_stage1.get(),
            d_accumulator_ntt, scratch.d_rescaled.get(), scratch.d_last.get(),
            scratch.d_correction.get(), chunk_count, key_component_count);
    }
}

void run_keyswitch_grouped_batched_accumulate_device_inputs(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const GpuCkksContext& switch_context,
    const std::uint64_t* d_targets_ntt,
    std::size_t target_component_stride,
    const std::uint64_t* d_flattened_keys,
    std::size_t flattened_key_words,
    std::uint64_t* d_accumulators_ntt,
    std::size_t group_count,
    std::size_t switch_component_count,
    std::size_t key_component_count) {
    if (group_count == 0 || switch_component_count == 0)
        return;
    if (d_targets_ntt == nullptr || d_flattened_keys == nullptr ||
        d_accumulators_ntt == nullptr)
        throw std::invalid_argument("device grouped keyswitch pointers must not be null");
    validate_keyswitch_stage1_dimensions(
        current_context, key_context, key_component_count);
    validate_keyswitch_stage2_dimensions(
        switch_context, current_context, key_component_count);

    const std::size_t degree = current_context.poly_modulus_degree;
    const std::size_t decomp_modulus_size = current_context.coeff_moduli.size();
    const std::size_t rns_modulus_size = decomp_modulus_size + 1;
    const std::size_t current_total = current_context.rns_word_count();
    const std::size_t switch_poly_words = switch_context.rns_word_count();
    const std::size_t key_words_per_component = checked_mul(
        checked_mul(decomp_modulus_size, key_component_count,
                    "device grouped keyswitch key dimensions"),
        checked_mul(rns_modulus_size, degree,
                    "device grouped keyswitch key words"),
        "device grouped keyswitch key words");
    const std::size_t expected_keys = checked_mul(
        switch_component_count, key_words_per_component,
        "device grouped keyswitch key words");
    if (flattened_key_words != expected_keys)
        throw std::invalid_argument("unexpected device grouped keyswitch key size");

    const std::vector<std::uint64_t> output_moduli =
        make_keyswitch_output_moduli(current_context, key_context);
    auto& scratch = thread_local_batched_keyswitch_scratch();
    scratch.d_output_moduli.ensure(rns_modulus_size);
    copy_to_device(output_moduli, scratch.d_output_moduli,
                   "copy device grouped keyswitch output moduli");

    const std::size_t max_group_batch = keyswitch_group_batch_size(group_count);
    constexpr int block_size = 256;
    for (std::size_t group_start = 0; group_start < group_count;
         group_start += max_group_batch) {
        const std::size_t chunk_groups =
            std::min(max_group_batch, group_count - group_start);
        const std::size_t chunk_switch_components = checked_mul(
            chunk_groups, switch_component_count,
            "device grouped keyswitch chunk switch components");

        scratch.d_group_targets.ensure(
            checked_mul(chunk_switch_components, current_total,
                        "device grouped keyswitch targets"));
        scratch.d_target_coeff.ensure(
            checked_mul(chunk_switch_components, current_total,
                        "device grouped keyswitch target coeff scratch"));
        scratch.d_operands.ensure(checked_mul(
            checked_mul(rns_modulus_size, decomp_modulus_size,
                        "device grouped keyswitch operand dimensions"),
            checked_mul(chunk_switch_components, degree,
                        "device grouped keyswitch operand words"),
            "device grouped keyswitch operand words"));
        scratch.d_stage1.ensure(checked_mul(
            checked_mul(chunk_switch_components, key_component_count,
                        "device grouped keyswitch stage1 dimensions"),
            switch_poly_words,
            "device grouped keyswitch stage1 words"));
        const std::size_t stage2_batch = checked_mul(
            chunk_switch_components, key_component_count,
            "device grouped keyswitch stage2 batch");
        scratch.d_rescaled.ensure(
            checked_mul(stage2_batch, current_total,
                        "device grouped keyswitch stage2 rescaled scratch"));
        scratch.d_last.ensure(
            checked_mul(stage2_batch, degree,
                        "device grouped keyswitch stage2 last scratch"));
        scratch.d_correction.ensure(
            checked_mul(stage2_batch, current_total,
                        "device grouped keyswitch stage2 correction scratch"));

        const std::size_t copy_total = checked_mul(
            chunk_switch_components, current_total,
            "device grouped keyswitch target copy words");
        const int copy_grid =
            static_cast<int>((copy_total + block_size - 1) / block_size);
        copy_grouped_components_kernel<<<copy_grid, block_size>>>(
            d_targets_ntt, scratch.d_group_targets.get(), current_total,
            group_start * target_component_stride, target_component_stride,
            switch_component_count, chunk_groups, copy_total);
        check_cuda(cudaGetLastError(), "copy grouped keyswitch target components");

        run_keyswitch_stage1_accumulate_grouped_batched_device(
            current_context, key_context, scratch.d_group_targets.get(),
            d_flattened_keys, scratch.d_target_coeff.get(),
            scratch.d_operands.get(), scratch.d_stage1.get(),
            scratch.d_output_moduli.get(), chunk_groups,
            switch_component_count, key_component_count);

        run_keyswitch_stage2_modswitch_accumulate_grouped_batched_device(
            switch_context, current_context, scratch.d_stage1.get(),
            d_accumulators_ntt +
                group_start * key_component_count * current_total,
            scratch.d_rescaled.get(), scratch.d_last.get(),
            scratch.d_correction.get(), chunk_groups,
            switch_component_count, key_component_count);
    }
}

void run_keyswitch_grouped_independent_accumulate_device_inputs(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const GpuCkksContext& switch_context,
    const std::uint64_t* d_targets_ntt,
    std::size_t target_component_stride,
    std::uint64_t** d_flattened_key_ptrs,
    std::uint64_t* d_accumulators_ntt,
    std::size_t group_count,
    std::size_t switch_component_count,
    std::size_t key_component_count) {
    if (group_count == 0 || switch_component_count == 0)
        return;
    if (d_targets_ntt == nullptr || d_flattened_key_ptrs == nullptr ||
        d_accumulators_ntt == nullptr)
        throw std::invalid_argument(
            "device independent grouped keyswitch pointers must not be null");
    validate_keyswitch_stage1_dimensions(
        current_context, key_context, key_component_count);
    validate_keyswitch_stage2_dimensions(
        switch_context, current_context, key_component_count);

    const std::size_t degree = current_context.poly_modulus_degree;
    const std::size_t decomp_modulus_size = current_context.coeff_moduli.size();
    const std::size_t rns_modulus_size = decomp_modulus_size + 1;
    const std::size_t current_total = current_context.rns_word_count();
    const std::size_t switch_poly_words = switch_context.rns_word_count();

    const std::vector<std::uint64_t> output_moduli =
        make_keyswitch_output_moduli(current_context, key_context);
    auto& scratch = thread_local_batched_keyswitch_scratch();
    scratch.d_output_moduli.ensure(rns_modulus_size);
    copy_to_device(output_moduli, scratch.d_output_moduli,
                   "copy independent grouped keyswitch output moduli");

    const std::size_t max_group_batch =
        keyswitch_independent_group_batch_size(group_count);
    constexpr int block_size = 256;
    for (std::size_t group_start = 0; group_start < group_count;
         group_start += max_group_batch) {
        const std::size_t chunk_groups =
            std::min(max_group_batch, group_count - group_start);
        const std::size_t chunk_switch_components = checked_mul(
            chunk_groups, switch_component_count,
            "device independent grouped keyswitch chunk switch components");

        scratch.d_group_targets.ensure(
            checked_mul(chunk_switch_components, current_total,
                        "device independent grouped keyswitch targets"));
        scratch.d_target_coeff.ensure(
            checked_mul(chunk_switch_components, current_total,
                        "device independent grouped keyswitch target coeff scratch"));
        scratch.d_operands.ensure(checked_mul(
            checked_mul(rns_modulus_size, decomp_modulus_size,
                        "device independent grouped keyswitch operand dimensions"),
            checked_mul(chunk_switch_components, degree,
                        "device independent grouped keyswitch operand words"),
            "device independent grouped keyswitch operand words"));
        scratch.d_stage1.ensure(checked_mul(
            checked_mul(chunk_switch_components, key_component_count,
                        "device independent grouped keyswitch stage1 dimensions"),
            switch_poly_words,
            "device independent grouped keyswitch stage1 words"));
        const std::size_t stage2_batch = checked_mul(
            chunk_switch_components, key_component_count,
            "device independent grouped keyswitch stage2 batch");
        scratch.d_rescaled.ensure(
            checked_mul(stage2_batch, current_total,
                        "device independent grouped keyswitch stage2 rescaled scratch"));
        scratch.d_last.ensure(
            checked_mul(stage2_batch, degree,
                        "device independent grouped keyswitch stage2 last scratch"));
        scratch.d_correction.ensure(
            checked_mul(stage2_batch, current_total,
                        "device independent grouped keyswitch stage2 correction scratch"));

        const std::size_t copy_total = checked_mul(
            chunk_switch_components, current_total,
            "device independent grouped keyswitch target copy words");
        const int copy_grid =
            static_cast<int>((copy_total + block_size - 1) / block_size);
        copy_grouped_components_kernel<<<copy_grid, block_size>>>(
            d_targets_ntt, scratch.d_group_targets.get(), current_total,
            group_start * target_component_stride, target_component_stride,
            switch_component_count, chunk_groups, copy_total);
        check_cuda(cudaGetLastError(),
                   "copy independent grouped keyswitch target components");

        run_keyswitch_stage1_accumulate_grouped_independent_device(
            current_context, key_context, scratch.d_group_targets.get(),
            d_flattened_key_ptrs + group_start * switch_component_count,
            scratch.d_target_coeff.get(), scratch.d_operands.get(),
            scratch.d_stage1.get(), scratch.d_output_moduli.get(),
            chunk_groups, switch_component_count, key_component_count);

        run_keyswitch_stage2_modswitch_accumulate_grouped_batched_device(
            switch_context, current_context, scratch.d_stage1.get(),
            d_accumulators_ntt +
                group_start * key_component_count * current_total,
            scratch.d_rescaled.get(), scratch.d_last.get(),
            scratch.d_correction.get(), chunk_groups,
            switch_component_count, key_component_count);
    }
}

}  // namespace

namespace {

bool gpu_device_memory_pool_enabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("CHAMELEON_GPU_DEVICE_MEMORY_POOL");
        if (env == nullptr)
            return true;
        const std::string value(env);
        return !(value == "0" || value == "false" || value == "off" ||
                 value == "no");
    }();
    return enabled;
}

struct CachedDeviceBlock {
    void* ptr = nullptr;
    cudaEvent_t legacy_ready = nullptr;
    cudaEvent_t per_thread_ready = nullptr;
};

class DeviceMemoryPool {
public:
    ~DeviceMemoryPool() {
        for (auto& entry : free_blocks_) {
            for (auto& block : entry.second) {
                if (block.legacy_ready != nullptr)
                    cudaEventDestroy(block.legacy_ready);
                if (block.per_thread_ready != nullptr)
                    cudaEventDestroy(block.per_thread_ready);
                if (block.ptr != nullptr)
                    cudaFree(block.ptr);
            }
        }
    }

    void* acquire(std::size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto found = free_blocks_.find(bytes);
        if (found != free_blocks_.end()) {
            auto& blocks = found->second;
            for (auto it = blocks.begin(); it != blocks.end(); ++it) {
                const bool legacy_done =
                    it->legacy_ready == nullptr ||
                    cudaEventQuery(it->legacy_ready) == cudaSuccess;
                const bool per_thread_done =
                    it->per_thread_ready == nullptr ||
                    cudaEventQuery(it->per_thread_ready) == cudaSuccess;
                if (legacy_done && per_thread_done) {
                    void* ptr = it->ptr;
                    if (it->legacy_ready != nullptr)
                        cudaEventDestroy(it->legacy_ready);
                    if (it->per_thread_ready != nullptr)
                        cudaEventDestroy(it->per_thread_ready);
                    blocks.erase(it);
                    return ptr;
                }
            }
        }
        void* ptr = nullptr;
        check_cuda(cudaMalloc(&ptr, bytes), "cudaMalloc pooled device block");
        return ptr;
    }

    void release(void* ptr, std::size_t bytes) noexcept {
        if (ptr == nullptr || bytes == 0)
            return;
        cudaEvent_t legacy_ready = nullptr;
        cudaEvent_t per_thread_ready = nullptr;
        if (cudaEventCreateWithFlags(
                &legacy_ready, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(
                &per_thread_ready, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventRecord(legacy_ready, cudaStreamLegacy) != cudaSuccess ||
            cudaEventRecord(per_thread_ready, cudaStreamPerThread) !=
                cudaSuccess) {
            if (legacy_ready != nullptr)
                cudaEventDestroy(legacy_ready);
            if (per_thread_ready != nullptr)
                cudaEventDestroy(per_thread_ready);
            cudaFree(ptr);
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        free_blocks_[bytes].push_back(
            CachedDeviceBlock{ptr, legacy_ready, per_thread_ready});
    }

private:
    std::mutex mutex_;
    std::map<std::size_t, std::vector<CachedDeviceBlock>> free_blocks_;
};

DeviceMemoryPool& device_memory_pool() {
    static DeviceMemoryPool pool;
    return pool;
}

void* acquire_device_memory(std::size_t bytes, const char* label) {
    if (bytes == 0)
        return nullptr;
    if (gpu_device_memory_pool_enabled())
        return device_memory_pool().acquire(bytes);
    void* ptr = nullptr;
    check_cuda(cudaMalloc(&ptr, bytes), label);
    return ptr;
}

void release_device_memory(void* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr)
        return;
    if (gpu_device_memory_pool_enabled()) {
        device_memory_pool().release(ptr, bytes);
    } else {
        cudaFree(ptr);
    }
}

}  // namespace

GpuDeviceRnsPolynomial::GpuDeviceRnsPolynomial(
    std::size_t poly_modulus_degree,
    std::size_t tower_count)
    : poly_modulus_degree_(poly_modulus_degree), tower_count_(tower_count) {
    const std::size_t words = word_count();
    if (words == 0)
        return;
    data_ = static_cast<std::uint64_t*>(
        acquire_device_memory(
            checked_mul(words, sizeof(std::uint64_t),
                        "device RNS poly allocation"),
            "cudaMalloc device RNS poly"));
}

GpuDeviceRnsPolynomial::~GpuDeviceRnsPolynomial() {
    release();
}

GpuDeviceRnsPolynomial::GpuDeviceRnsPolynomial(
    GpuDeviceRnsPolynomial&& other) noexcept
    : poly_modulus_degree_(other.poly_modulus_degree_),
      tower_count_(other.tower_count_),
      data_(other.data_) {
    other.poly_modulus_degree_ = 0;
    other.tower_count_ = 0;
    other.data_ = nullptr;
}

GpuDeviceRnsPolynomial& GpuDeviceRnsPolynomial::operator=(
    GpuDeviceRnsPolynomial&& other) noexcept {
    if (this != &other) {
        release();
        poly_modulus_degree_ = other.poly_modulus_degree_;
        tower_count_ = other.tower_count_;
        data_ = other.data_;
        other.poly_modulus_degree_ = 0;
        other.tower_count_ = 0;
        other.data_ = nullptr;
    }
    return *this;
}

void GpuDeviceRnsPolynomial::release() {
    if (data_ != nullptr) {
        release_device_memory(
            data_, checked_mul(word_count(), sizeof(std::uint64_t),
                               "device RNS poly release"));
        data_ = nullptr;
    }
    poly_modulus_degree_ = 0;
    tower_count_ = 0;
}

GpuDeviceUint64Buffer::GpuDeviceUint64Buffer(std::size_t word_count)
    : word_count_(word_count) {
    if (word_count_ == 0)
        return;
    data_ = static_cast<std::uint64_t*>(
        acquire_device_memory(
            checked_mul(word_count_, sizeof(std::uint64_t),
                        "device uint64 buffer allocation"),
            "cudaMalloc device uint64 buffer"));
}

GpuDeviceUint64Buffer::~GpuDeviceUint64Buffer() {
    release();
}

GpuDeviceUint64Buffer::GpuDeviceUint64Buffer(
    GpuDeviceUint64Buffer&& other) noexcept
    : word_count_(other.word_count_),
      data_(other.data_) {
    other.word_count_ = 0;
    other.data_ = nullptr;
}

GpuDeviceUint64Buffer& GpuDeviceUint64Buffer::operator=(
    GpuDeviceUint64Buffer&& other) noexcept {
    if (this != &other) {
        release();
        word_count_ = other.word_count_;
        data_ = other.data_;
        other.word_count_ = 0;
        other.data_ = nullptr;
    }
    return *this;
}

void GpuDeviceUint64Buffer::release() {
    if (data_ != nullptr) {
        release_device_memory(
            data_, checked_mul(word_count_, sizeof(std::uint64_t),
                               "device uint64 buffer release"));
        data_ = nullptr;
    }
    word_count_ = 0;
}

GpuDeviceRlweCiphertext::GpuDeviceRlweCiphertext(
    std::size_t component_count,
    std::size_t poly_modulus_degree,
    std::size_t tower_count)
    : component_count_(component_count),
      poly_modulus_degree_(poly_modulus_degree),
      tower_count_(tower_count) {
    const std::size_t words = word_count();
    if (words == 0)
        return;
    data_ = static_cast<std::uint64_t*>(
        acquire_device_memory(
            checked_mul(words, sizeof(std::uint64_t),
                        "device RLWE ciphertext allocation"),
            "cudaMalloc device RLWE ciphertext"));
}

GpuDeviceRlweCiphertext::~GpuDeviceRlweCiphertext() {
    release();
}

GpuDeviceRlweCiphertext::GpuDeviceRlweCiphertext(
    GpuDeviceRlweCiphertext&& other) noexcept
    : component_count_(other.component_count_),
      poly_modulus_degree_(other.poly_modulus_degree_),
      tower_count_(other.tower_count_),
      data_(other.data_),
      is_ntt_form(other.is_ntt_form),
      scale(other.scale) {
    other.component_count_ = 0;
    other.poly_modulus_degree_ = 0;
    other.tower_count_ = 0;
    other.data_ = nullptr;
    other.is_ntt_form = false;
    other.scale = 1.0;
}

GpuDeviceRlweCiphertext& GpuDeviceRlweCiphertext::operator=(
    GpuDeviceRlweCiphertext&& other) noexcept {
    if (this != &other) {
        release();
        component_count_ = other.component_count_;
        poly_modulus_degree_ = other.poly_modulus_degree_;
        tower_count_ = other.tower_count_;
        data_ = other.data_;
        is_ntt_form = other.is_ntt_form;
        scale = other.scale;
        other.component_count_ = 0;
        other.poly_modulus_degree_ = 0;
        other.tower_count_ = 0;
        other.data_ = nullptr;
        other.is_ntt_form = false;
        other.scale = 1.0;
    }
    return *this;
}

void GpuDeviceRlweCiphertext::release() {
    if (data_ != nullptr) {
        release_device_memory(
            data_, checked_mul(word_count(), sizeof(std::uint64_t),
                               "device RLWE ciphertext release"));
        data_ = nullptr;
    }
    component_count_ = 0;
    poly_modulus_degree_ = 0;
    tower_count_ = 0;
}

GpuDeviceMlweMatrixCiphertext::GpuDeviceMlweMatrixCiphertext(
    std::size_t rows,
    std::size_t cols,
    std::size_t poly_modulus_degree,
    std::size_t tower_count,
    bool allocate_a)
    : rows_(rows),
      cols_(cols),
      poly_modulus_degree_(poly_modulus_degree),
      tower_count_(tower_count) {
    const std::size_t b_words = b_word_count();
    if (b_words != 0) {
        b_data_ = static_cast<std::uint64_t*>(
            acquire_device_memory(
                checked_mul(b_words, sizeof(std::uint64_t),
                            "device MLWE b allocation"),
                "cudaMalloc device MLWE b"));
    }
    const std::size_t a_words = a_word_count();
    if (allocate_a && a_words != 0) {
        a_data_ = static_cast<std::uint64_t*>(
            acquire_device_memory(
                checked_mul(a_words, sizeof(std::uint64_t),
                            "device MLWE a allocation"),
                "cudaMalloc device MLWE a"));
    }
}

GpuDeviceMlweMatrixCiphertext::~GpuDeviceMlweMatrixCiphertext() {
    release();
}

GpuDeviceMlweMatrixCiphertext::GpuDeviceMlweMatrixCiphertext(
    GpuDeviceMlweMatrixCiphertext&& other) noexcept
    : rows_(other.rows_),
      cols_(other.cols_),
      poly_modulus_degree_(other.poly_modulus_degree_),
      tower_count_(other.tower_count_),
      a_data_(other.a_data_),
      b_data_(other.b_data_),
      scale(other.scale) {
    other.rows_ = 0;
    other.cols_ = 0;
    other.poly_modulus_degree_ = 0;
    other.tower_count_ = 0;
    other.a_data_ = nullptr;
    other.b_data_ = nullptr;
    other.scale = 1.0;
}

GpuDeviceMlweMatrixCiphertext& GpuDeviceMlweMatrixCiphertext::operator=(
    GpuDeviceMlweMatrixCiphertext&& other) noexcept {
    if (this != &other) {
        release();
        rows_ = other.rows_;
        cols_ = other.cols_;
        poly_modulus_degree_ = other.poly_modulus_degree_;
        tower_count_ = other.tower_count_;
        a_data_ = other.a_data_;
        b_data_ = other.b_data_;
        scale = other.scale;
        other.rows_ = 0;
        other.cols_ = 0;
        other.poly_modulus_degree_ = 0;
        other.tower_count_ = 0;
        other.a_data_ = nullptr;
        other.b_data_ = nullptr;
        other.scale = 1.0;
    }
    return *this;
}

void GpuDeviceMlweMatrixCiphertext::release() {
    if (a_data_ != nullptr) {
        release_device_memory(
            a_data_, checked_mul(a_word_count(), sizeof(std::uint64_t),
                                 "device MLWE a release"));
        a_data_ = nullptr;
    }
    if (b_data_ != nullptr) {
        release_device_memory(
            b_data_, checked_mul(b_word_count(), sizeof(std::uint64_t),
                                 "device MLWE b release"));
        b_data_ = nullptr;
    }
    rows_ = 0;
    cols_ = 0;
    poly_modulus_degree_ = 0;
    tower_count_ = 0;
}

void gpu_rns_add_inplace(
    const GpuCkksContext& context,
    std::vector<std::uint64_t>& lhs,
    const std::vector<std::uint64_t>& rhs) {
    run_rns_binary_kernel(context, lhs, rhs, rns_add_kernel);
}

void gpu_rns_sub_inplace(
    const GpuCkksContext& context,
    std::vector<std::uint64_t>& lhs,
    const std::vector<std::uint64_t>& rhs) {
    run_rns_binary_kernel(context, lhs, rhs, rns_sub_kernel);
}

void gpu_rns_multiply_inplace(
    const GpuCkksContext& context,
    std::vector<std::uint64_t>& lhs,
    const std::vector<std::uint64_t>& rhs) {
    run_rns_binary_kernel(context, lhs, rhs, rns_mul_kernel);
}

void gpu_forward_negacyclic_ntt_inplace(
    const GpuCkksContext& context,
    std::vector<std::uint64_t>& poly) {
    run_negacyclic_ntt(context, poly, false);
}

void gpu_inverse_negacyclic_ntt_inplace(
    const GpuCkksContext& context,
    std::vector<std::uint64_t>& poly) {
    run_negacyclic_ntt(context, poly, true);
}

void gpu_forward_seal_ntt_inplace(
    const GpuCkksContext& context,
    std::uint64_t* poly,
    std::size_t word_count) {
    run_seal_ntt(context, poly, word_count, false);
}

void gpu_inverse_seal_ntt_inplace(
    const GpuCkksContext& context,
    std::uint64_t* poly,
    std::size_t word_count) {
    run_seal_ntt(context, poly, word_count, true);
}

void gpu_forward_seal_ntt_inplace(
    const GpuCkksContext& context,
    std::vector<std::uint64_t>& poly) {
    gpu_forward_seal_ntt_inplace(context, poly.data(), poly.size());
}

void gpu_forward_seal_ntt_batched_inplace(
    const GpuCkksContext& context,
    std::vector<std::uint64_t>& polys,
    std::size_t batch_count) {
    run_seal_ntt_batched(context, polys.data(), polys.size(), batch_count, false);
}

void gpu_inverse_seal_ntt_inplace(
    const GpuCkksContext& context,
    std::vector<std::uint64_t>& poly) {
    gpu_inverse_seal_ntt_inplace(context, poly.data(), poly.size());
}

std::vector<std::uint64_t> gpu_rescale_ntt_poly_to_next(
    const GpuCkksContext& context,
    const std::vector<std::uint64_t>& poly) {
    auto device_poly = gpu_upload_rns_poly(context, poly);
    auto device_output = gpu_rescale_ntt_poly_to_next_device(context, device_poly);
    return gpu_download_rns_poly(device_output);
}

GpuDeviceRnsPolynomial gpu_upload_rns_poly(
    const GpuCkksContext& context,
    const std::vector<std::uint64_t>& poly) {
    validate_poly_shape(context, poly);
    GpuDeviceRnsPolynomial device_poly(
        context.poly_modulus_degree, context.coeff_moduli.size());
    if (!poly.empty()) {
        check_cuda(cudaMemcpy(
                       device_poly.data(), poly.data(),
                       checked_mul(poly.size(), sizeof(std::uint64_t), "upload RNS poly"),
                       cudaMemcpyHostToDevice),
                   "upload RNS poly");
    }
    return device_poly;
}

std::vector<std::uint64_t> gpu_download_rns_poly(
    const GpuDeviceRnsPolynomial& poly) {
    std::vector<std::uint64_t> host(poly.word_count());
    if (!host.empty()) {
        check_cuda(cudaMemcpy(
                       host.data(), poly.data(),
                       checked_mul(host.size(), sizeof(std::uint64_t), "download RNS poly"),
                       cudaMemcpyDeviceToHost),
                   "download RNS poly");
    }
    return host;
}

GpuDeviceUint64Buffer gpu_upload_u64_buffer(
    const std::vector<std::uint64_t>& data) {
    GpuDeviceUint64Buffer device(data.size());
    if (!data.empty()) {
        check_cuda(cudaMemcpy(
                       device.data(), data.data(),
                       checked_mul(data.size(), sizeof(std::uint64_t),
                                   "upload uint64 buffer"),
                       cudaMemcpyHostToDevice),
                   "upload uint64 buffer");
    }
    return device;
}

std::vector<std::uint64_t> gpu_download_u64_buffer(
    const GpuDeviceUint64Buffer& buffer) {
    std::vector<std::uint64_t> host(buffer.word_count());
    if (!host.empty()) {
        check_cuda(cudaMemcpy(
                       host.data(), buffer.data(),
                       checked_mul(host.size(), sizeof(std::uint64_t),
                                   "download uint64 buffer"),
                       cudaMemcpyDeviceToHost),
                   "download uint64 buffer");
    }
    return host;
}

GpuDeviceUint64Buffer gpu_clone_u64_buffer(
    const GpuDeviceUint64Buffer& buffer) {
    GpuDeviceUint64Buffer output(buffer.word_count());
    if (buffer.word_count() != 0) {
        check_cuda(cudaMemcpy(
                       output.data(), buffer.data(),
                       checked_mul(buffer.word_count(), sizeof(std::uint64_t),
                                   "clone uint64 buffer"),
                       cudaMemcpyDeviceToDevice),
                   "clone uint64 buffer");
    }
    return output;
}

GpuDeviceUint64Buffer gpu_add_u64_buffers_mod(
    const GpuDeviceUint64Buffer& lhs,
    const GpuDeviceUint64Buffer& rhs,
    std::uint64_t modulus) {
    if (lhs.word_count() != rhs.word_count())
        throw std::invalid_argument("device uint64 add shape mismatch");
    GpuDeviceUint64Buffer output(lhs.word_count());
    if (lhs.word_count() == 0)
        return output;
    constexpr int block_size = 256;
    const int grid_size =
        static_cast<int>((lhs.word_count() + block_size - 1) / block_size);
    u64_buffer_add_mod_kernel<<<grid_size, block_size>>>(
        output.data(), lhs.data(), rhs.data(), modulus, lhs.word_count());
    check_cuda(cudaGetLastError(), "device uint64 add modulo");
    return output;
}

void gpu_seal_ntt_u64_buffer_inplace(
    const GpuCkksContext& context,
    GpuDeviceUint64Buffer& buffer,
    bool inverse) {
    if (context.poly_modulus_degree == 0 ||
        context.coeff_moduli.empty() ||
        buffer.word_count() % context.rns_word_count() != 0)
        throw std::invalid_argument("device uint64 NTT buffer shape mismatch");
    if (context.seal_ntt_roots.size() != context.rns_word_count() ||
        context.seal_inverse_ntt_roots.size() != context.rns_word_count() ||
        context.inverse_degree_mod.size() != context.coeff_moduli.size())
        throw std::invalid_argument("device uint64 NTT context is missing Harvey tables");
    const auto& tables = cached_gpu_tables(context);
    const std::size_t batch_count =
        buffer.word_count() / context.rns_word_count();
    run_seal_ntt_repeated_tables_device(
        buffer.data(), tables.moduli.get(),
        inverse ? tables.inverse_roots.get() : tables.forward_roots.get(),
        tables.inverse_degree.get(), context.poly_modulus_degree,
        context.coeff_moduli.size(), batch_count, inverse);
}

GpuDeviceUint64Buffer gpu_transpose_rk_matrix_tower(
    const GpuDeviceUint64Buffer& input,
    std::size_t dim,
    std::size_t subring_degree) {
    if (dim == 0 || subring_degree == 0)
        throw std::invalid_argument("invalid RK matrix dimensions");
    const std::size_t expected =
        checked_mul(checked_mul(dim, dim, "RK matrix dimension"),
                    subring_degree, "RK matrix tower words");
    if (input.word_count() != expected)
        throw std::invalid_argument("device RK transpose shape mismatch");
    GpuDeviceUint64Buffer output(expected);
    if (expected == 0)
        return output;
    constexpr int block_size = 256;
    const int grid_size =
        static_cast<int>((expected + block_size - 1) / block_size);
    rk_matrix_transpose_tower_kernel<<<grid_size, block_size>>>(
        input.data(), output.data(), dim, subring_degree, expected);
    check_cuda(cudaGetLastError(), "device RK matrix transpose");
    return output;
}

GpuDeviceUint64Buffer gpu_multiply_rk_matrix_tower_ntt(
    const GpuDeviceUint64Buffer& lhs_ntt,
    const GpuDeviceUint64Buffer& rhs_ntt,
    std::size_t dim,
    std::size_t subring_degree,
    std::uint64_t modulus) {
    if (dim == 0 || subring_degree == 0)
        throw std::invalid_argument("invalid RK matrix dimensions");
    const std::size_t expected =
        checked_mul(checked_mul(dim, dim, "RK matrix dimension"),
                    subring_degree, "RK matrix tower words");
    if (lhs_ntt.word_count() != expected || rhs_ntt.word_count() != expected)
        throw std::invalid_argument("device RK multiply tower shape mismatch");
    GpuDeviceUint64Buffer output(expected);
    if (expected == 0)
        return output;
    constexpr int block_size = 256;
    const int grid_size =
        static_cast<int>((expected + block_size - 1) / block_size);
    rk_matrix_multiply_ntt_tower_kernel<<<grid_size, block_size>>>(
        lhs_ntt.data(), rhs_ntt.data(), output.data(), modulus,
        dim, subring_degree, expected);
    check_cuda(cudaGetLastError(), "device RK matrix multiply NTT tower");
    return output;
}

GpuDeviceUint64Buffer gpu_rk_matrix_cmt_prepare_tower(
    const GpuDeviceUint64Buffer& input,
    std::size_t dim,
    std::size_t subring_degree,
    std::uint64_t modulus,
    int log_dim) {
    if (dim == 0 || subring_degree == 0 || log_dim < 0)
        throw std::invalid_argument("invalid RK CMT prepare dimensions");
    const std::size_t expected =
        checked_mul(checked_mul(dim, dim, "RK CMT prepare dimension"),
                    subring_degree, "RK CMT prepare words");
    if (input.word_count() != expected)
        throw std::invalid_argument("device RK CMT prepare shape mismatch");
    GpuDeviceUint64Buffer output(expected);
    constexpr int block_size = 256;
    const int grid_size =
        static_cast<int>((expected + block_size - 1) / block_size);
    rk_matrix_cmt_prepare_tower_kernel<<<grid_size, block_size>>>(
        input.data(), output.data(), modulus, dim, subring_degree, log_dim,
        expected);
    check_cuda(cudaGetLastError(), "device RK CMT prepare tower");
    return output;
}

GpuDeviceUint64Buffer gpu_rk_matrix_cmt_bit_reverse_tower(
    const GpuDeviceUint64Buffer& input,
    std::size_t dim,
    std::size_t subring_degree,
    int log_dim) {
    if (dim == 0 || subring_degree == 0 || log_dim < 0)
        throw std::invalid_argument("invalid RK CMT bit-reverse dimensions");
    const std::size_t expected =
        checked_mul(checked_mul(dim, dim, "RK CMT bit-reverse dimension"),
                    subring_degree, "RK CMT bit-reverse words");
    if (input.word_count() != expected)
        throw std::invalid_argument(
            "device RK CMT bit-reverse shape mismatch");
    GpuDeviceUint64Buffer output(expected);
    constexpr int block_size = 256;
    const int grid_size =
        static_cast<int>((expected + block_size - 1) / block_size);
    rk_matrix_cmt_bit_reverse_tower_kernel<<<grid_size, block_size>>>(
        input.data(), output.data(), dim, subring_degree, log_dim, expected);
    check_cuda(cudaGetLastError(), "device RK CMT bit-reverse tower");
    return output;
}

GpuDeviceUint64Buffer gpu_rk_matrix_cmt_tweak_stage_tower(
    const GpuDeviceUint64Buffer& input,
    std::size_t dim,
    std::size_t subring_degree,
    std::uint64_t modulus,
    std::size_t len,
    std::size_t stage_subring_degree,
    int sign) {
    if (dim == 0 || subring_degree == 0 || len == 0 ||
        len > dim || (len & (len - 1)) != 0 || dim % len != 0 ||
        (sign != 1 && sign != -1))
        throw std::invalid_argument("invalid RK CMT tweak dimensions");
    const std::size_t expected =
        checked_mul(checked_mul(dim, dim, "RK CMT tweak dimension"),
                    subring_degree, "RK CMT tweak words");
    if (input.word_count() != expected)
        throw std::invalid_argument("device RK CMT tweak shape mismatch");
    GpuDeviceUint64Buffer output(expected);
    constexpr int block_size = 256;
    const int grid_size =
        static_cast<int>((expected + block_size - 1) / block_size);
    rk_matrix_cmt_tweak_stage_tower_kernel<<<grid_size, block_size>>>(
        input.data(), output.data(), modulus, dim, subring_degree, len,
        stage_subring_degree, sign, expected);
    check_cuda(cudaGetLastError(), "device RK CMT tweak stage tower");
    return output;
}

GpuDeviceUint64Buffer gpu_rk_matrix_cmt_finalize_tower(
    const GpuDeviceUint64Buffer& input,
    std::size_t dim,
    std::size_t subring_degree,
    std::uint64_t modulus) {
    if (dim == 0 || subring_degree == 0)
        throw std::invalid_argument("invalid RK CMT finalize dimensions");
    const std::size_t expected =
        checked_mul(checked_mul(dim, dim, "RK CMT finalize dimension"),
                    subring_degree, "RK CMT finalize words");
    if (input.word_count() != expected)
        throw std::invalid_argument("device RK CMT finalize shape mismatch");
    GpuDeviceUint64Buffer output(expected);
    constexpr int block_size = 256;
    const int grid_size =
        static_cast<int>((expected + block_size - 1) / block_size);
    rk_matrix_cmt_finalize_tower_kernel<<<grid_size, block_size>>>(
        input.data(), output.data(), modulus, dim, subring_degree, expected);
    check_cuda(cudaGetLastError(), "device RK CMT finalize tower");
    return output;
}

void gpu_copy_rk_matrix_column_to_rlwe_component(
    const GpuDeviceUint64Buffer& input,
    GpuDeviceRlweCiphertext& output,
    std::size_t component,
    std::size_t tower,
    std::size_t dim,
    std::size_t subring_degree,
    std::size_t column) {
    if (dim == 0 || subring_degree == 0)
        throw std::invalid_argument("invalid RK matrix dimensions");
    if (column >= dim)
        throw std::out_of_range("RK matrix column out of range");
    if (component >= output.component_count() || tower >= output.tower_count())
        throw std::out_of_range("RLWE component or tower out of range");
    const std::size_t degree =
        checked_mul(dim, subring_degree, "RK column polynomial degree");
    if (degree != output.poly_modulus_degree())
        throw std::invalid_argument("RK column and RLWE degree mismatch");
    const std::size_t expected =
        checked_mul(checked_mul(dim, dim, "RK matrix dimension"),
                    subring_degree, "RK matrix tower words");
    if (input.word_count() != expected)
        throw std::invalid_argument("device RK column shape mismatch");
    constexpr int block_size = 256;
    const int grid_size =
        static_cast<int>((degree + block_size - 1) / block_size);
    rk_matrix_column_to_rlwe_component_kernel<<<grid_size, block_size>>>(
        input.data(), output.data(), component, tower, output.tower_count(),
        dim, subring_degree, column, degree);
    check_cuda(cudaGetLastError(), "device RK column to RLWE component");
}

void gpu_copy_rlwe_component_to_rk_matrix_column(
    const GpuDeviceRlweCiphertext& input,
    GpuDeviceUint64Buffer& output,
    std::size_t component,
    std::size_t tower,
    std::size_t dim,
    std::size_t subring_degree,
    std::size_t column) {
    if (dim == 0 || subring_degree == 0)
        throw std::invalid_argument("invalid RK matrix dimensions");
    if (column >= dim)
        throw std::out_of_range("RK matrix column out of range");
    if (component >= input.component_count() || tower >= input.tower_count())
        throw std::out_of_range("RLWE component or tower out of range");
    if (input.is_ntt_form)
        throw std::invalid_argument("RLWE to RK matrix expects coefficient form");
    const std::size_t degree =
        checked_mul(dim, subring_degree, "RK column polynomial degree");
    if (degree != input.poly_modulus_degree())
        throw std::invalid_argument("RLWE and RK column degree mismatch");
    const std::size_t expected =
        checked_mul(checked_mul(dim, dim, "RK matrix dimension"),
                    subring_degree, "RK matrix tower words");
    if (output.word_count() != expected)
        throw std::invalid_argument("device RK column output shape mismatch");
    constexpr int block_size = 256;
    const int grid_size =
        static_cast<int>((degree + block_size - 1) / block_size);
    rlwe_component_to_rk_matrix_column_kernel<<<grid_size, block_size>>>(
        input.data(), output.data(), component, tower, input.tower_count(),
        dim, subring_degree, column, degree);
    check_cuda(cudaGetLastError(), "device RLWE component to RK column");
}

GpuDeviceRlweCiphertext gpu_extract_rk_pair_columns_to_rlwe_batch_coeff(
    const GpuCkksContext& context,
    const std::vector<const GpuDeviceUint64Buffer*>& c0_towers,
    const std::vector<const GpuDeviceUint64Buffer*>& c1_towers,
    const std::vector<std::uint32_t>& source_columns,
    const std::vector<std::uint64_t>& tower_multipliers,
    std::size_t dim,
    std::size_t subring_degree,
    double scale) {
    const std::size_t batch_count = source_columns.size();
    if (batch_count == 0)
        throw std::invalid_argument("RK batch extract requires columns");
    if (dim == 0 || subring_degree == 0 ||
        context.poly_modulus_degree != dim * subring_degree)
        throw std::invalid_argument("RK batch extract shape mismatch");
    const std::size_t tower_count = context.coeff_moduli.size();
    if (c0_towers.size() != tower_count || c1_towers.size() != tower_count ||
        tower_multipliers.size() != tower_count)
        throw std::invalid_argument("RK batch extract tower mismatch");
    const std::size_t tower_words =
        checked_mul(checked_mul(dim, dim, "RK batch extract matrix"),
                    subring_degree, "RK batch extract tower words");
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        if (c0_towers[tower] == nullptr || c1_towers[tower] == nullptr ||
            c0_towers[tower]->word_count() != tower_words ||
            c1_towers[tower]->word_count() != tower_words)
            throw std::invalid_argument("RK batch extract tower shape mismatch");
    }
    for (const std::uint32_t column : source_columns) {
        if (column >= dim)
            throw std::out_of_range("RK batch extract column out of range");
    }

    GpuDeviceRlweCiphertext output(
        checked_mul(batch_count, 2, "RK batch extract components"),
        context.poly_modulus_degree, tower_count);
    output.is_ntt_form = false;
    output.scale = scale;

    std::vector<std::uint64_t*> host_c0(tower_count, nullptr);
    std::vector<std::uint64_t*> host_c1(tower_count, nullptr);
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        host_c0[tower] =
            const_cast<std::uint64_t*>(c0_towers[tower]->data());
        host_c1[tower] =
            const_cast<std::uint64_t*>(c1_towers[tower]->data());
    }
    DeviceBuffer<std::uint64_t*> d_c0(tower_count);
    DeviceBuffer<std::uint64_t*> d_c1(tower_count);
    DeviceBuffer<std::uint32_t> d_columns(batch_count);
    DeviceBuffer<std::uint64_t> d_multipliers(tower_count);
    check_cuda(cudaMemcpy(
                   d_c0.get(), host_c0.data(),
                   checked_mul(tower_count, sizeof(std::uint64_t*),
                               "copy RK batch c0 tower pointers"),
                   cudaMemcpyHostToDevice),
               "copy RK batch c0 tower pointers");
    check_cuda(cudaMemcpy(
                   d_c1.get(), host_c1.data(),
                   checked_mul(tower_count, sizeof(std::uint64_t*),
                               "copy RK batch c1 tower pointers"),
                   cudaMemcpyHostToDevice),
               "copy RK batch c1 tower pointers");
    copy_to_device(source_columns, d_columns, "copy RK batch source columns");
    copy_to_device(tower_multipliers, d_multipliers,
                   "copy RK batch tower multipliers");

    constexpr int block_size = 256;
    const std::size_t total = output.word_count();
    const int grid_size =
        static_cast<int>((total + block_size - 1) / block_size);
    const auto& tables = cached_gpu_tables(context);
    rk_pair_columns_to_rlwe_batch_coeff_kernel<<<grid_size, block_size>>>(
        d_c0.get(), d_c1.get(), d_columns.get(), d_multipliers.get(),
        output.data(), tables.moduli.get(), dim, subring_degree,
        tower_count, batch_count, total);
    check_cuda(cudaGetLastError(), "RK pair columns to RLWE batch");
    return output;
}

void gpu_scatter_rlwe_batch_coeff_to_rk_pair_columns(
    const GpuDeviceRlweCiphertext& batch_coeff,
    const std::vector<GpuDeviceUint64Buffer*>& c0_towers,
    const std::vector<GpuDeviceUint64Buffer*>& c1_towers,
    const std::vector<std::uint32_t>& target_columns,
    std::size_t dim,
    std::size_t subring_degree) {
    const std::size_t batch_count = target_columns.size();
    if (batch_count == 0)
        return;
    if (dim == 0 || subring_degree == 0 ||
        batch_coeff.is_ntt_form ||
        batch_coeff.poly_modulus_degree() != dim * subring_degree ||
        batch_coeff.component_count() != batch_count * 2)
        throw std::invalid_argument("RLWE batch scatter shape mismatch");
    const std::size_t tower_count = batch_coeff.tower_count();
    if (c0_towers.size() != tower_count || c1_towers.size() != tower_count)
        throw std::invalid_argument("RLWE batch scatter tower mismatch");
    const std::size_t tower_words =
        checked_mul(checked_mul(dim, dim, "RLWE batch scatter matrix"),
                    subring_degree, "RLWE batch scatter tower words");
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        if (c0_towers[tower] == nullptr || c1_towers[tower] == nullptr ||
            c0_towers[tower]->word_count() != tower_words ||
            c1_towers[tower]->word_count() != tower_words)
            throw std::invalid_argument("RLWE batch scatter tower shape mismatch");
    }
    for (const std::uint32_t column : target_columns) {
        if (column >= dim)
            throw std::out_of_range("RLWE batch scatter column out of range");
    }

    std::vector<std::uint64_t*> host_c0(tower_count, nullptr);
    std::vector<std::uint64_t*> host_c1(tower_count, nullptr);
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        host_c0[tower] = c0_towers[tower]->data();
        host_c1[tower] = c1_towers[tower]->data();
    }
    DeviceBuffer<std::uint64_t*> d_c0(tower_count);
    DeviceBuffer<std::uint64_t*> d_c1(tower_count);
    DeviceBuffer<std::uint32_t> d_columns(batch_count);
    check_cuda(cudaMemcpy(
                   d_c0.get(), host_c0.data(),
                   checked_mul(tower_count, sizeof(std::uint64_t*),
                               "copy RLWE batch scatter c0 tower pointers"),
                   cudaMemcpyHostToDevice),
               "copy RLWE batch scatter c0 tower pointers");
    check_cuda(cudaMemcpy(
                   d_c1.get(), host_c1.data(),
                   checked_mul(tower_count, sizeof(std::uint64_t*),
                               "copy RLWE batch scatter c1 tower pointers"),
                   cudaMemcpyHostToDevice),
               "copy RLWE batch scatter c1 tower pointers");
    copy_to_device(target_columns, d_columns,
                   "copy RLWE batch scatter target columns");

    constexpr int block_size = 256;
    const std::size_t total = batch_coeff.word_count();
    const int grid_size =
        static_cast<int>((total + block_size - 1) / block_size);
    rlwe_batch_coeff_to_rk_pair_columns_kernel<<<grid_size, block_size>>>(
        batch_coeff.data(), d_c0.get(), d_c1.get(), d_columns.get(), dim,
        subring_degree, tower_count, batch_count, total);
    check_cuda(cudaGetLastError(), "RLWE batch to RK pair columns");
}

GpuDeviceMlweMatrixCiphertext gpu_upload_mlwe_ciphertext(
    const GpuCkksContext& context,
    std::size_t rows,
    std::size_t cols,
    const std::vector<std::vector<std::uint64_t>>& a_towers,
    const std::vector<std::vector<std::uint64_t>>& b_towers,
    double scale) {
    const std::size_t tower_count = context.coeff_moduli.size();
    if (b_towers.size() != tower_count)
        throw std::invalid_argument("unexpected MLWE b tower count");
    const bool has_a = !a_towers.empty();
    if (has_a && a_towers.size() != tower_count)
        throw std::invalid_argument("unexpected MLWE a tower count");

    GpuDeviceMlweMatrixCiphertext device(
        rows, cols, context.poly_modulus_degree, tower_count, has_a);
    device.scale = scale;

    const std::size_t b_words_per_tower = rows * cols;
    std::vector<std::uint64_t> flat_b(
        checked_mul(tower_count, b_words_per_tower, "MLWE b upload words"));
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        if (b_towers[tower].size() != b_words_per_tower)
            throw std::invalid_argument("unexpected MLWE b tower size");
        std::copy(
            b_towers[tower].begin(), b_towers[tower].end(),
            flat_b.begin() + static_cast<std::ptrdiff_t>(tower * b_words_per_tower));
    }
    if (!flat_b.empty()) {
        check_cuda(cudaMemcpy(
                       device.b_data(), flat_b.data(),
                       checked_mul(flat_b.size(), sizeof(std::uint64_t),
                                   "upload MLWE b"),
                       cudaMemcpyHostToDevice),
                   "upload MLWE b");
    }

    if (has_a) {
        const std::size_t a_words_per_tower =
            rows * context.poly_modulus_degree;
        std::vector<std::uint64_t> flat_a(
            checked_mul(tower_count, a_words_per_tower, "MLWE a upload words"));
        for (std::size_t tower = 0; tower < tower_count; ++tower) {
            if (a_towers[tower].size() != a_words_per_tower)
                throw std::invalid_argument("unexpected MLWE a tower size");
            std::copy(
                a_towers[tower].begin(), a_towers[tower].end(),
                flat_a.begin() + static_cast<std::ptrdiff_t>(tower * a_words_per_tower));
        }
        if (!flat_a.empty()) {
            check_cuda(cudaMemcpy(
                           device.a_data(), flat_a.data(),
                           checked_mul(flat_a.size(), sizeof(std::uint64_t),
                                       "upload MLWE a"),
                           cudaMemcpyHostToDevice),
                       "upload MLWE a");
        }
    }

    return device;
}

void gpu_download_mlwe_ciphertext(
    const GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::vector<std::vector<std::uint64_t>>& a_towers,
    std::vector<std::vector<std::uint64_t>>& b_towers) {
    const std::size_t tower_count = ciphertext.tower_count();
    b_towers.assign(
        tower_count, std::vector<std::uint64_t>(ciphertext.b_words_per_tower()));
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        check_cuda(cudaMemcpy(
                       b_towers[tower].data(), ciphertext.b_tower_data(tower),
                       checked_mul(ciphertext.b_words_per_tower(), sizeof(std::uint64_t),
                                   "download MLWE b tower"),
                       cudaMemcpyDeviceToHost),
                   "download MLWE b tower");
    }

    if (!ciphertext.has_a()) {
        a_towers.clear();
        return;
    }
    a_towers.assign(
        tower_count, std::vector<std::uint64_t>(ciphertext.a_words_per_tower()));
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        check_cuda(cudaMemcpy(
                       a_towers[tower].data(), ciphertext.a_tower_data(tower),
                       checked_mul(ciphertext.a_words_per_tower(), sizeof(std::uint64_t),
                                   "download MLWE a tower"),
                       cudaMemcpyDeviceToHost),
                   "download MLWE a tower");
    }
}

void gpu_zero_mlwe_ciphertext(GpuDeviceMlweMatrixCiphertext& ciphertext) {
    if (ciphertext.b_data() != nullptr && ciphertext.b_word_count() != 0) {
        check_cuda(cudaMemset(
                       ciphertext.b_data(), 0,
                       checked_mul(ciphertext.b_word_count(), sizeof(std::uint64_t),
                                   "zero MLWE b")),
                   "zero MLWE b");
    }
    if (ciphertext.a_data() != nullptr && ciphertext.a_word_count() != 0) {
        check_cuda(cudaMemset(
                       ciphertext.a_data(), 0,
                       checked_mul(ciphertext.a_word_count(), sizeof(std::uint64_t),
                                   "zero MLWE a")),
                   "zero MLWE a");
    }
}

GpuDeviceMlweMatrixCiphertext gpu_decompose_rlwe_ciphertexts_to_mlwe(
    const GpuCkksContext& context,
    const std::vector<const GpuDeviceRlweCiphertext*>& ciphertexts,
    std::size_t rows,
    std::size_t cols,
    std::size_t rows_per_ciphertext,
    double scale) {
    if (ciphertexts.empty())
        throw std::invalid_argument("RLWE ciphertext batch must not be empty");
    if (rows == 0 || cols == 0 || rows_per_ciphertext == 0)
        throw std::invalid_argument("invalid RLWE to MLWE dimensions");
    if (rows_per_ciphertext * cols > context.poly_modulus_degree)
        throw std::invalid_argument("RLWE to MLWE packed dimensions exceed polynomial degree");

    const std::size_t strip_count =
        (rows + rows_per_ciphertext - 1) / rows_per_ciphertext;
    if (ciphertexts.size() < strip_count)
        throw std::invalid_argument("not enough RLWE ciphertexts for MLWE rows");

    const std::size_t degree = context.poly_modulus_degree;
    const std::size_t tower_count = context.coeff_moduli.size();
    GpuDeviceMlweMatrixCiphertext mlwe(
        rows, cols, degree, tower_count, true);
    mlwe.scale = scale;
    gpu_zero_mlwe_ciphertext(mlwe);

    const auto& tables = cached_gpu_tables(context);
    constexpr int block_size = 256;
    for (std::size_t strip = 0; strip < strip_count; ++strip) {
        const GpuDeviceRlweCiphertext* ciphertext = ciphertexts[strip];
        if (ciphertext == nullptr)
            throw std::invalid_argument("RLWE ciphertext pointer must not be null");
        if (ciphertext->component_count() < 2 ||
            ciphertext->poly_modulus_degree() != degree ||
            ciphertext->tower_count() != tower_count)
            throw std::invalid_argument("RLWE ciphertext shape mismatch for MLWE decomposition");

        auto coeff_ciphertext = gpu_clone_rlwe_ciphertext(*ciphertext);
        if (coeff_ciphertext.is_ntt_form) {
            run_seal_ntt_repeated_tables_device(
                coeff_ciphertext.data(), tables.moduli.get(),
                tables.inverse_roots.get(), tables.inverse_degree.get(),
                degree, tower_count, 2, true);
            coeff_ciphertext.is_ntt_form = false;
        }

        const std::size_t b_total = checked_mul(
            tower_count,
            checked_mul(rows_per_ciphertext, cols,
                        "RLWE to MLWE b strip dimensions"),
            "RLWE to MLWE b strip words");
        const int b_grid =
            static_cast<int>((b_total + block_size - 1) / block_size);
        decompose_rlwe_b_to_mlwe_strip_kernel<<<b_grid, block_size>>>(
            coeff_ciphertext.data(), mlwe.b_data(), degree, rows, cols,
            tower_count, mlwe.b_words_per_tower(), strip, rows_per_ciphertext,
            b_total);
        check_cuda(cudaGetLastError(), "decompose RLWE b to MLWE strip");

        const std::size_t a_total = checked_mul(
            tower_count,
            checked_mul(
                checked_mul(rows_per_ciphertext, rows_per_ciphertext,
                            "RLWE to MLWE a strip dimensions"),
                cols,
                "RLWE to MLWE a strip dimensions"),
            "RLWE to MLWE a strip words");
        const int a_grid =
            static_cast<int>((a_total + block_size - 1) / block_size);
        decompose_rlwe_a_to_mlwe_strip_kernel<<<a_grid, block_size>>>(
            coeff_ciphertext.data(), mlwe.a_data(), tables.moduli.get(),
            degree, rows, cols, tower_count, mlwe.a_words_per_tower(), strip,
            rows_per_ciphertext, a_total);
        check_cuda(cudaGetLastError(), "decompose RLWE a to MLWE strip");
    }

    return mlwe;
}

GpuDeviceRlweCiphertext gpu_upload_rlwe_ciphertext(
    const GpuCkksContext& context,
    const std::vector<std::vector<std::uint64_t>>& components,
    bool is_ntt_form,
    double scale) {
    if (components.empty())
        throw std::invalid_argument("RLWE ciphertext must have at least one component");
    const std::size_t words_per_component = context.rns_word_count();
    GpuDeviceRlweCiphertext device(
        components.size(), context.poly_modulus_degree, context.coeff_moduli.size());
    device.is_ntt_form = is_ntt_form;
    device.scale = scale;

    std::vector<std::uint64_t> flat(
        checked_mul(components.size(), words_per_component, "RLWE upload words"));
    for (std::size_t component = 0; component < components.size(); ++component) {
        if (components[component].size() != words_per_component)
            throw std::invalid_argument("unexpected RLWE component size");
        std::copy(
            components[component].begin(), components[component].end(),
            flat.begin() + static_cast<std::ptrdiff_t>(component * words_per_component));
    }
    check_cuda(cudaMemcpy(
                   device.data(), flat.data(),
                   checked_mul(flat.size(), sizeof(std::uint64_t), "upload RLWE"),
                   cudaMemcpyHostToDevice),
               "upload RLWE");
    return device;
}

std::vector<std::vector<std::uint64_t>> gpu_download_rlwe_ciphertext(
    const GpuDeviceRlweCiphertext& ciphertext) {
    std::vector<std::vector<std::uint64_t>> components(
        ciphertext.component_count(),
        std::vector<std::uint64_t>(ciphertext.words_per_component()));
    for (std::size_t component = 0; component < ciphertext.component_count(); ++component) {
        check_cuda(cudaMemcpy(
                       components[component].data(), ciphertext.component_data(component),
                       checked_mul(ciphertext.words_per_component(), sizeof(std::uint64_t),
                                   "download RLWE component"),
                       cudaMemcpyDeviceToHost),
                   "download RLWE component");
    }
    return components;
}

GpuDeviceRlweCiphertext gpu_clone_rlwe_ciphertext(
    const GpuDeviceRlweCiphertext& ciphertext) {
    if (ciphertext.empty() || ciphertext.component_count() == 0 ||
        ciphertext.poly_modulus_degree() == 0 || ciphertext.tower_count() == 0)
        throw std::invalid_argument("device RLWE ciphertext is empty");
    GpuDeviceRlweCiphertext cloned(
        ciphertext.component_count(), ciphertext.poly_modulus_degree(),
        ciphertext.tower_count());
    cloned.is_ntt_form = ciphertext.is_ntt_form;
    cloned.scale = ciphertext.scale;
    check_cuda(cudaMemcpy(
                   cloned.data(), ciphertext.data(),
                   checked_mul(ciphertext.word_count(), sizeof(std::uint64_t),
                               "clone device RLWE ciphertext"),
                   cudaMemcpyDeviceToDevice),
               "clone device RLWE ciphertext");
    return cloned;
}

GpuDeviceRlweCiphertext gpu_extract_rlwe_components(
    const GpuDeviceRlweCiphertext& ciphertext,
    std::size_t first_component,
    std::size_t component_count) {
    if (ciphertext.empty() || ciphertext.component_count() == 0)
        throw std::invalid_argument("device RLWE ciphertext is empty");
    if (component_count == 0)
        throw std::invalid_argument("component count must be non-zero");
    if (first_component > ciphertext.component_count() ||
        component_count > ciphertext.component_count() - first_component)
        throw std::out_of_range("device RLWE component slice out of range");

    GpuDeviceRlweCiphertext sliced(
        component_count, ciphertext.poly_modulus_degree(),
        ciphertext.tower_count());
    sliced.is_ntt_form = ciphertext.is_ntt_form;
    sliced.scale = ciphertext.scale;
    check_cuda(cudaMemcpy(
                   sliced.data(), ciphertext.component_data(first_component),
                   checked_mul(sliced.word_count(), sizeof(std::uint64_t),
                               "extract device RLWE components"),
                   cudaMemcpyDeviceToDevice),
               "extract device RLWE components");
    return sliced;
}

GpuDeviceRlweCiphertext gpu_apply_galois_ntt_rlwe(
    const GpuDeviceRlweCiphertext& ciphertext_ntt,
    const GpuDeviceUint64Buffer& permutation_table) {
    if (ciphertext_ntt.empty() || ciphertext_ntt.component_count() == 0)
        throw std::invalid_argument("device RLWE ciphertext is empty");
    if (!ciphertext_ntt.is_ntt_form)
        throw std::invalid_argument("device RLWE Galois expects NTT input");
    if (permutation_table.empty() ||
        permutation_table.word_count() != ciphertext_ntt.poly_modulus_degree())
        throw std::invalid_argument("device Galois permutation table shape mismatch");

    GpuDeviceRlweCiphertext output(
        ciphertext_ntt.component_count(), ciphertext_ntt.poly_modulus_degree(),
        ciphertext_ntt.tower_count());
    output.is_ntt_form = true;
    output.scale = ciphertext_ntt.scale;

    constexpr int block_size = 256;
    const std::size_t total = ciphertext_ntt.word_count();
    const int grid_size = static_cast<int>((total + block_size - 1) / block_size);
    rlwe_apply_galois_ntt_kernel<<<grid_size, block_size>>>(
        ciphertext_ntt.data(), output.data(), permutation_table.data(),
        ciphertext_ntt.poly_modulus_degree(), ciphertext_ntt.tower_count(),
        total);
    check_cuda(cudaGetLastError(), "device RLWE Galois NTT");
    return output;
}

void gpu_keyswitch_rlwe_components_ntt_inplace(
    const GpuCkksContext& current_context,
    const GpuRlweSwitchKey& switching_key,
    const GpuDeviceRlweCiphertext& targets_ntt,
    GpuDeviceRlweCiphertext& accumulator_ntt) {
    const auto& switch_context =
        switching_key.switch_context.coeff_moduli.empty()
            ? switching_key.key_context
            : switching_key.switch_context;
    if (!switching_key.device_flattened_key_ntt ||
        switching_key.device_flattened_key_ntt->word_count() !=
            switching_key.flattened_key_ntt.size()) {
        switching_key.device_flattened_key_ntt =
            std::make_shared<GpuDeviceUint64Buffer>(
                gpu_upload_u64_buffer(switching_key.flattened_key_ntt));
    }
    gpu_keyswitch_batched_accumulate_device(
        current_context, switching_key.key_context, switch_context, targets_ntt,
        *switching_key.device_flattened_key_ntt, accumulator_ntt,
        switching_key.switch_component_count,
        switching_key.key_component_count);
}

GpuDeviceRlweCiphertext gpu_relinearize_rlwe_ciphertext_ntt(
    const GpuCkksContext& current_context,
    const GpuDeviceRlweCiphertext& ciphertext_ntt,
    const GpuRlweSwitchKey& relin_key) {
    if (ciphertext_ntt.empty())
        throw std::invalid_argument("device RLWE relinearize input is empty");
    if (!ciphertext_ntt.is_ntt_form)
        throw std::invalid_argument("device RLWE relinearize expects NTT input");
    if (ciphertext_ntt.poly_modulus_degree() != current_context.poly_modulus_degree ||
        ciphertext_ntt.tower_count() != current_context.coeff_moduli.size())
        throw std::invalid_argument("device RLWE relinearize shape mismatch");
    if (ciphertext_ntt.component_count() < 2)
        throw std::invalid_argument("device RLWE relinearize input has too few components");
    if (ciphertext_ntt.component_count() == 2)
        return gpu_clone_rlwe_ciphertext(ciphertext_ntt);
    if (ciphertext_ntt.component_count() != 3)
        throw std::invalid_argument("device RLWE relinearize currently supports size-3 input");

    auto accumulator = gpu_extract_rlwe_components(ciphertext_ntt, 0, 2);
    auto target = gpu_extract_rlwe_components(ciphertext_ntt, 2, 1);
    gpu_keyswitch_rlwe_components_ntt_inplace(
        current_context, relin_key, target, accumulator);
    accumulator.scale = ciphertext_ntt.scale;
    return accumulator;
}

GpuDeviceRlweCiphertext gpu_apply_galois_ntt_rlwe_keyswitched(
    const GpuCkksContext& current_context,
    const GpuDeviceRlweCiphertext& ciphertext_ntt,
    const GpuDeviceUint64Buffer& permutation_table,
    const GpuRlweSwitchKey& galois_key) {
    if (ciphertext_ntt.empty())
        throw std::invalid_argument("device RLWE key-switched Galois input is empty");
    if (!ciphertext_ntt.is_ntt_form)
        throw std::invalid_argument("device RLWE key-switched Galois expects NTT input");
    if (ciphertext_ntt.component_count() != 2)
        throw std::invalid_argument("device RLWE key-switched Galois expects size-2 input");
    if (ciphertext_ntt.poly_modulus_degree() != current_context.poly_modulus_degree ||
        ciphertext_ntt.tower_count() != current_context.coeff_moduli.size())
        throw std::invalid_argument("device RLWE key-switched Galois shape mismatch");

    auto transformed = gpu_apply_galois_ntt_rlwe(ciphertext_ntt, permutation_table);
    auto accumulator = gpu_extract_rlwe_components(transformed, 0, 2);
    gpu_zero_rlwe_component(accumulator, 1);
    auto target = gpu_extract_rlwe_components(transformed, 1, 1);
    gpu_keyswitch_rlwe_components_ntt_inplace(
        current_context, galois_key, target, accumulator);
    accumulator.scale = ciphertext_ntt.scale;
    return accumulator;
}

GpuDeviceRlweCiphertext gpu_apply_galois_ntt_rlwe_packed_vector_keyswitched(
    const GpuCkksContext& current_context,
    const GpuDeviceRlweCiphertext& packed_ciphertexts_ntt,
    std::size_t group_count,
    const std::vector<std::uint32_t>& galois_elts,
    const std::vector<const GpuRlweSwitchKey*>& galois_keys) {
    if (group_count == 0)
        throw std::invalid_argument("device packed batched Galois input is empty");
    if (galois_elts.size() != group_count ||
        galois_keys.size() != group_count)
        throw std::invalid_argument(
            "device packed batched Galois metadata mismatch");

    const std::size_t degree = current_context.poly_modulus_degree;
    const std::size_t tower_count = current_context.coeff_moduli.size();
    if (degree == 0 || (degree & (degree - 1)) != 0)
        throw std::invalid_argument(
            "device packed batched Galois requires power-of-two degree");
    if (!packed_ciphertexts_ntt.is_ntt_form ||
        packed_ciphertexts_ntt.component_count() != group_count * 2 ||
        packed_ciphertexts_ntt.poly_modulus_degree() != degree ||
        packed_ciphertexts_ntt.tower_count() != tower_count)
        throw std::invalid_argument(
            "device packed batched Galois input shape mismatch");
    int degree_power = 0;
    while ((std::size_t{1} << degree_power) < degree)
        ++degree_power;

    const GpuRlweSwitchKey* first_key = galois_keys.front();
    if (first_key == nullptr)
        throw std::invalid_argument("device packed batched Galois key is null");
    if (first_key->switch_component_count != 1 ||
        first_key->key_component_count != 2)
        throw std::invalid_argument(
            "device packed batched Galois currently expects one switch component and two key components");
    const GpuCkksContext& key_context = first_key->key_context;
    const GpuCkksContext& switch_context =
        first_key->switch_context.coeff_moduli.empty()
            ? first_key->key_context
            : first_key->switch_context;

    std::vector<std::uint64_t*> host_key_ptrs(group_count, nullptr);
    for (std::size_t group = 0; group < group_count; ++group) {
        if ((galois_elts[group] & 1U) == 0)
            throw std::invalid_argument(
                "device packed batched Galois element must be odd");
        const GpuRlweSwitchKey* key = galois_keys[group];
        if (key == nullptr)
            throw std::invalid_argument("device packed batched Galois key is null");
        const GpuCkksContext& group_switch_context =
            key->switch_context.coeff_moduli.empty()
                ? key->key_context
                : key->switch_context;
        if (key->switch_component_count != 1 ||
            key->key_component_count != 2 ||
            key->key_context.poly_modulus_degree !=
                key_context.poly_modulus_degree ||
            key->key_context.coeff_moduli != key_context.coeff_moduli ||
            group_switch_context.poly_modulus_degree !=
                switch_context.poly_modulus_degree ||
            group_switch_context.coeff_moduli != switch_context.coeff_moduli)
            throw std::invalid_argument(
                "device packed batched Galois key shape mismatch");
        if (!key->device_flattened_key_ntt ||
            key->device_flattened_key_ntt->word_count() !=
                key->flattened_key_ntt.size()) {
            key->device_flattened_key_ntt =
                std::make_shared<GpuDeviceUint64Buffer>(
                    gpu_upload_u64_buffer(key->flattened_key_ntt));
        }
        host_key_ptrs[group] = const_cast<std::uint64_t*>(
            key->device_flattened_key_ntt->data());
    }

    DeviceBuffer<std::uint32_t> d_galois_elts(group_count);
    copy_to_device(galois_elts, d_galois_elts,
                   "copy packed batched Galois elements");
    DeviceBuffer<std::uint64_t*> d_key_ptrs(group_count);
    check_cuda(cudaMemcpy(
                   d_key_ptrs.get(), host_key_ptrs.data(),
                   checked_mul(group_count, sizeof(std::uint64_t*),
                               "copy packed batched Galois key pointers"),
                   cudaMemcpyHostToDevice),
               "copy packed batched Galois key pointers");

    GpuDeviceRlweCiphertext targets(group_count, degree, tower_count);
    targets.is_ntt_form = true;
    targets.scale = packed_ciphertexts_ntt.scale;
    GpuDeviceRlweCiphertext accumulators(
        checked_mul(group_count, 2,
                    "packed batched Galois accumulator components"),
        degree, tower_count);
    accumulators.is_ntt_form = true;
    accumulators.scale = packed_ciphertexts_ntt.scale;

    constexpr int block_size = 256;
    const std::size_t total = packed_ciphertexts_ntt.word_count();
    const int grid = static_cast<int>((total + block_size - 1) / block_size);
    batched_galois_prepare_keyswitch_kernel<<<grid, block_size>>>(
        packed_ciphertexts_ntt.data(), d_galois_elts.get(), targets.data(),
        accumulators.data(), degree, tower_count, degree_power, group_count,
        total);
    check_cuda(cudaGetLastError(),
               "device packed batched Galois prepare keyswitch");

    run_keyswitch_grouped_independent_accumulate_device_inputs(
        current_context, key_context, switch_context, targets.data(), 1,
        d_key_ptrs.get(), accumulators.data(), group_count, 1, 2);
    return accumulators;
}

GpuDeviceRlweCiphertext gpu_apply_galois_ntt_rlwe_vector_keyswitched(
    const GpuCkksContext& current_context,
    const std::vector<const GpuDeviceRlweCiphertext*>& ciphertexts_ntt,
    const std::vector<std::uint32_t>& galois_elts,
    const std::vector<const GpuRlweSwitchKey*>& galois_keys) {
    const std::size_t group_count = ciphertexts_ntt.size();
    if (group_count == 0)
        throw std::invalid_argument("device batched Galois input is empty");
    if (galois_elts.size() != group_count ||
        galois_keys.size() != group_count)
        throw std::invalid_argument("device batched Galois metadata mismatch");

    const std::size_t degree = current_context.poly_modulus_degree;
    if (degree == 0 || (degree & (degree - 1)) != 0)
        throw std::invalid_argument("device batched Galois requires power-of-two degree");
    int degree_power = 0;
    while ((std::size_t{1} << degree_power) < degree)
        ++degree_power;

    const GpuDeviceRlweCiphertext* first_ciphertext = ciphertexts_ntt.front();
    if (first_ciphertext == nullptr || first_ciphertext->empty())
        throw std::invalid_argument("device batched Galois first input is empty");
    const double scale = first_ciphertext->scale;
    const std::size_t tower_count = current_context.coeff_moduli.size();
    const std::size_t words_per_ciphertext =
        checked_mul(2, current_context.rns_word_count(),
                    "batched Galois input ciphertext words");

    const GpuRlweSwitchKey* first_key = galois_keys.front();
    if (first_key == nullptr)
        throw std::invalid_argument("device batched Galois key is null");
    if (first_key->switch_component_count != 1 ||
        first_key->key_component_count != 2)
        throw std::invalid_argument(
            "device batched Galois currently expects one switch component and two key components");
    const GpuCkksContext& key_context = first_key->key_context;
    const GpuCkksContext& switch_context =
        first_key->switch_context.coeff_moduli.empty()
            ? first_key->key_context
            : first_key->switch_context;

    GpuDeviceRlweCiphertext packed_inputs(
        checked_mul(group_count, 2, "batched Galois packed components"),
        degree, tower_count);
    packed_inputs.is_ntt_form = true;
    packed_inputs.scale = scale;

    std::vector<std::uint64_t*> host_key_ptrs(group_count, nullptr);
    for (std::size_t group = 0; group < group_count; ++group) {
        const GpuDeviceRlweCiphertext* ciphertext = ciphertexts_ntt[group];
        if (ciphertext == nullptr || ciphertext->empty())
            throw std::invalid_argument("device batched Galois input is empty");
        if (!ciphertext->is_ntt_form || ciphertext->component_count() != 2 ||
            ciphertext->poly_modulus_degree() != degree ||
            ciphertext->tower_count() != tower_count)
            throw std::invalid_argument(
                "device batched Galois input shape mismatch");
        if (ciphertext->scale != scale)
            throw std::invalid_argument(
                "device batched Galois input scale mismatch");
        if ((galois_elts[group] & 1U) == 0)
            throw std::invalid_argument(
                "device batched Galois element must be odd");
        check_cuda(cudaMemcpy(
                       packed_inputs.component_data(group * 2),
                       ciphertext->data(),
                       checked_mul(words_per_ciphertext, sizeof(std::uint64_t),
                                   "copy batched Galois input"),
                       cudaMemcpyDeviceToDevice),
                   "copy batched Galois input");

        const GpuRlweSwitchKey* key = galois_keys[group];
        if (key == nullptr)
            throw std::invalid_argument("device batched Galois key is null");
        const GpuCkksContext& group_switch_context =
            key->switch_context.coeff_moduli.empty()
                ? key->key_context
                : key->switch_context;
        if (key->switch_component_count != 1 ||
            key->key_component_count != 2 ||
            key->key_context.poly_modulus_degree != key_context.poly_modulus_degree ||
            key->key_context.coeff_moduli != key_context.coeff_moduli ||
            group_switch_context.poly_modulus_degree != switch_context.poly_modulus_degree ||
            group_switch_context.coeff_moduli != switch_context.coeff_moduli)
            throw std::invalid_argument(
                "device batched Galois key shape mismatch");
        if (!key->device_flattened_key_ntt ||
            key->device_flattened_key_ntt->word_count() !=
                key->flattened_key_ntt.size()) {
            key->device_flattened_key_ntt =
                std::make_shared<GpuDeviceUint64Buffer>(
                    gpu_upload_u64_buffer(key->flattened_key_ntt));
        }
        host_key_ptrs[group] = const_cast<std::uint64_t*>(
            key->device_flattened_key_ntt->data());
    }

    DeviceBuffer<std::uint32_t> d_galois_elts(group_count);
    check_cuda(cudaMemcpy(
                   d_galois_elts.get(), galois_elts.data(),
                   checked_mul(group_count, sizeof(std::uint32_t),
                               "copy batched Galois elements"),
                   cudaMemcpyHostToDevice),
               "copy batched Galois elements");
    DeviceBuffer<std::uint64_t*> d_key_ptrs(group_count);
    check_cuda(cudaMemcpy(
                   d_key_ptrs.get(), host_key_ptrs.data(),
                   checked_mul(group_count, sizeof(std::uint64_t*),
                               "copy batched Galois key pointers"),
                   cudaMemcpyHostToDevice),
               "copy batched Galois key pointers");

    GpuDeviceRlweCiphertext targets(group_count, degree, tower_count);
    targets.is_ntt_form = true;
    targets.scale = scale;
    GpuDeviceRlweCiphertext accumulators(
        checked_mul(group_count, 2, "batched Galois accumulator components"),
        degree, tower_count);
    accumulators.is_ntt_form = true;
    accumulators.scale = scale;

    constexpr int block_size = 256;
    const std::size_t total = packed_inputs.word_count();
    const int grid = static_cast<int>((total + block_size - 1) / block_size);
    batched_galois_prepare_keyswitch_kernel<<<grid, block_size>>>(
        packed_inputs.data(), d_galois_elts.get(), targets.data(),
        accumulators.data(), degree, tower_count, degree_power, group_count,
        total);
    check_cuda(cudaGetLastError(), "device batched Galois prepare keyswitch");

    run_keyswitch_grouped_independent_accumulate_device_inputs(
        current_context, key_context, switch_context, targets.data(), 1,
        d_key_ptrs.get(), accumulators.data(), group_count, 1, 2);
    return accumulators;
}

void gpu_zero_rlwe_component(
    GpuDeviceRlweCiphertext& ciphertext,
    std::size_t component) {
    if (ciphertext.empty() || component >= ciphertext.component_count())
        throw std::out_of_range("device RLWE component out of range");
    check_cuda(cudaMemset(
                   ciphertext.component_data(component), 0,
                   checked_mul(ciphertext.words_per_component(), sizeof(std::uint64_t),
                               "zero device RLWE component")),
               "zero device RLWE component");
}

void gpu_negate_rlwe_ciphertext_inplace(
    const GpuCkksContext& context,
    GpuDeviceRlweCiphertext& ciphertext) {
    if (ciphertext.empty() || ciphertext.component_count() == 0)
        throw std::invalid_argument("device RLWE ciphertext is empty");
    if (ciphertext.poly_modulus_degree() != context.poly_modulus_degree ||
        ciphertext.tower_count() != context.coeff_moduli.size())
        throw std::invalid_argument("device RLWE negate shape mismatch");

    const auto& tables = cached_gpu_tables(context);
    constexpr int block_size = 256;
    const std::size_t total = ciphertext.word_count();
    const int grid_size = static_cast<int>((total + block_size - 1) / block_size);
    rlwe_negate_kernel<<<grid_size, block_size>>>(
        ciphertext.data(), tables.moduli.get(), context.poly_modulus_degree,
        context.rns_word_count(), total);
    check_cuda(cudaGetLastError(), "device RLWE negate");
}

void gpu_multiply_rlwe_ciphertext_by_tower_scalars_inplace(
    const GpuCkksContext& context,
    GpuDeviceRlweCiphertext& ciphertext,
    const std::vector<std::uint64_t>& scalars) {
    if (ciphertext.empty() || ciphertext.component_count() == 0)
        throw std::invalid_argument("device RLWE ciphertext is empty");
    if (ciphertext.poly_modulus_degree() != context.poly_modulus_degree ||
        ciphertext.tower_count() != context.coeff_moduli.size())
        throw std::invalid_argument("device RLWE scalar multiply shape mismatch");
    if (scalars.size() != context.coeff_moduli.size())
        throw std::invalid_argument("unexpected RLWE scalar count");

    const auto& tables = cached_gpu_tables(context);
    DeviceBuffer<std::uint64_t> d_scalars(scalars.size());
    copy_to_device(scalars, d_scalars, "upload RLWE tower scalars");
    constexpr int block_size = 256;
    const std::size_t component_words = context.rns_word_count();
    const int grid =
        static_cast<int>((component_words + block_size - 1) / block_size);
    for (std::size_t component = 0; component < ciphertext.component_count();
         ++component) {
        multiply_by_tower_scalar_kernel<<<grid, block_size>>>(
            ciphertext.component_data(component), d_scalars.get(),
            tables.moduli.get(), context.poly_modulus_degree,
            component_words);
        check_cuda(cudaGetLastError(), "device RLWE tower scalar multiply");
    }
}

void gpu_negacyclic_shift_rlwe_ciphertext_inplace(
    const GpuCkksContext& context,
    GpuDeviceRlweCiphertext& ciphertext,
    std::size_t shift) {
    if (ciphertext.empty() || ciphertext.component_count() == 0)
        throw std::invalid_argument("device RLWE ciphertext is empty");
    if (ciphertext.poly_modulus_degree() != context.poly_modulus_degree ||
        ciphertext.tower_count() != context.coeff_moduli.size())
        throw std::invalid_argument("device RLWE negacyclic shift shape mismatch");
    shift %= context.poly_modulus_degree;
    if (shift == 0)
        return;

    const bool was_ntt = ciphertext.is_ntt_form;
    const std::size_t component_words = context.rns_word_count();
    if (was_ntt) {
        for (std::size_t component = 0; component < ciphertext.component_count();
             ++component) {
            gpu_inverse_seal_ntt_inplace(
                context, ciphertext.component_data(component), component_words);
        }
        ciphertext.is_ntt_form = false;
    }

    const auto& tables = cached_gpu_tables(context);
    DeviceBuffer<std::uint64_t> tmp(component_words);
    constexpr int block_size = 256;
    const int grid =
        static_cast<int>((component_words + block_size - 1) / block_size);
    for (std::size_t component = 0; component < ciphertext.component_count();
         ++component) {
        check_cuda(cudaMemcpy(
                       tmp.get(), ciphertext.component_data(component),
                       checked_mul(component_words, sizeof(std::uint64_t),
                                   "device RLWE negacyclic shift copy"),
                       cudaMemcpyDeviceToDevice),
                   "device RLWE negacyclic shift copy");
        negacyclic_shift_kernel<<<grid, block_size>>>(
            ciphertext.component_data(component), tmp.get(), tables.moduli.get(),
            context.poly_modulus_degree, shift, component_words);
        check_cuda(cudaGetLastError(), "device RLWE negacyclic shift");
    }

    if (was_ntt) {
        for (std::size_t component = 0; component < ciphertext.component_count();
             ++component) {
            gpu_forward_seal_ntt_inplace(
                context, ciphertext.component_data(component), component_words);
        }
        ciphertext.is_ntt_form = true;
    }
}

void gpu_add_rlwe_ciphertext_inplace(
    const GpuCkksContext& context,
    GpuDeviceRlweCiphertext& lhs,
    const GpuDeviceRlweCiphertext& rhs) {
    if (lhs.empty() || rhs.empty())
        throw std::invalid_argument("device RLWE add input is empty");
    if (lhs.component_count() != rhs.component_count() ||
        lhs.poly_modulus_degree() != context.poly_modulus_degree ||
        rhs.poly_modulus_degree() != context.poly_modulus_degree ||
        lhs.tower_count() != context.coeff_moduli.size() ||
        rhs.tower_count() != context.coeff_moduli.size())
        throw std::invalid_argument("device RLWE add shape mismatch");
    if (lhs.is_ntt_form != rhs.is_ntt_form)
        throw std::invalid_argument("device RLWE add form mismatch");

    const auto& tables = cached_gpu_tables(context);
    const std::size_t component_words = context.rns_word_count();
    constexpr int block_size = 256;
    const int grid =
        static_cast<int>((component_words + block_size - 1) / block_size);
    for (std::size_t component = 0; component < lhs.component_count(); ++component) {
        rns_add_kernel<<<grid, block_size>>>(
            lhs.component_data(component), rhs.component_data(component),
            tables.moduli.get(), context.poly_modulus_degree,
            component_words);
        check_cuda(cudaGetLastError(), "device RLWE add");
	    }
	}

std::pair<GpuDeviceRlweCiphertext, GpuDeviceRlweCiphertext>
gpu_tweak_subring_butterfly_rlwe_coeff(
    const GpuCkksContext& context,
    const GpuDeviceRlweCiphertext& even_coeff,
    const GpuDeviceRlweCiphertext& odd_coeff,
    std::size_t monomial_exponent) {
    if (even_coeff.empty() || odd_coeff.empty())
        throw std::invalid_argument("device RLWE tweak butterfly input is empty");
    if (even_coeff.component_count() != odd_coeff.component_count() ||
        even_coeff.poly_modulus_degree() != context.poly_modulus_degree ||
        odd_coeff.poly_modulus_degree() != context.poly_modulus_degree ||
        even_coeff.tower_count() != context.coeff_moduli.size() ||
        odd_coeff.tower_count() != context.coeff_moduli.size())
        throw std::invalid_argument("device RLWE tweak butterfly shape mismatch");
    if (even_coeff.is_ntt_form || odd_coeff.is_ntt_form)
        throw std::invalid_argument("device RLWE tweak butterfly expects coeff form");

    GpuDeviceRlweCiphertext sum(
        even_coeff.component_count(), even_coeff.poly_modulus_degree(),
        even_coeff.tower_count());
    GpuDeviceRlweCiphertext diff(
        even_coeff.component_count(), even_coeff.poly_modulus_degree(),
        even_coeff.tower_count());
    sum.is_ntt_form = false;
    diff.is_ntt_form = false;
    sum.scale = even_coeff.scale;
    diff.scale = even_coeff.scale;

    const std::size_t degree = context.poly_modulus_degree;
    const std::size_t exp_mod = monomial_exponent % (2 * degree);
    const bool exponent_negates = exp_mod >= degree;
    const std::size_t shift = exp_mod % degree;
    const std::size_t total = even_coeff.word_count();
    constexpr int block_size = 256;
    const int grid =
        static_cast<int>((total + block_size - 1) / block_size);
    const auto& tables = cached_gpu_tables(context);
    tweak_subring_butterfly_coeff_kernel<<<grid, block_size>>>(
        even_coeff.data(), odd_coeff.data(), sum.data(), diff.data(),
        tables.moduli.get(), degree, context.coeff_moduli.size(),
        context.rns_word_count(), shift, exponent_negates, total);
    check_cuda(cudaGetLastError(), "device RLWE tweak subring butterfly");
    return {std::move(sum), std::move(diff)};
}

void gpu_tweak_subring_butterfly_rlwe_coeff_inplace(
    const GpuCkksContext& context,
    GpuDeviceRlweCiphertext& even_coeff,
    GpuDeviceRlweCiphertext& odd_coeff,
    std::size_t monomial_exponent) {
    if (even_coeff.empty() || odd_coeff.empty())
        throw std::invalid_argument("device RLWE tweak butterfly input is empty");
    if (even_coeff.component_count() != odd_coeff.component_count() ||
        even_coeff.poly_modulus_degree() != context.poly_modulus_degree ||
        odd_coeff.poly_modulus_degree() != context.poly_modulus_degree ||
        even_coeff.tower_count() != context.coeff_moduli.size() ||
        odd_coeff.tower_count() != context.coeff_moduli.size())
        throw std::invalid_argument("device RLWE tweak butterfly shape mismatch");
    if (even_coeff.is_ntt_form || odd_coeff.is_ntt_form)
        throw std::invalid_argument("device RLWE tweak butterfly expects coeff form");

    GpuDeviceUint64Buffer odd_snapshot(odd_coeff.word_count());
    check_cuda(cudaMemcpy(
                   odd_snapshot.data(), odd_coeff.data(),
                   checked_mul(odd_coeff.word_count(), sizeof(std::uint64_t),
                               "snapshot tweak butterfly odd input"),
                   cudaMemcpyDeviceToDevice),
               "snapshot tweak butterfly odd input");

    const std::size_t degree = context.poly_modulus_degree;
    const std::size_t exp_mod = monomial_exponent % (2 * degree);
    const bool exponent_negates = exp_mod >= degree;
    const std::size_t shift = exp_mod % degree;
    const std::size_t total = even_coeff.word_count();
    constexpr int block_size = 256;
    const int grid =
        static_cast<int>((total + block_size - 1) / block_size);
    const auto& tables = cached_gpu_tables(context);
    tweak_subring_butterfly_coeff_kernel<<<grid, block_size>>>(
        even_coeff.data(), odd_snapshot.data(), even_coeff.data(),
        odd_coeff.data(), tables.moduli.get(), degree,
        context.coeff_moduli.size(), context.rns_word_count(), shift,
        exponent_negates, total);
    check_cuda(cudaGetLastError(),
               "device RLWE tweak subring butterfly inplace");
}

void gpu_multiply_plain_rns_poly_inplace(
    const GpuCkksContext& context,
    GpuDeviceRlweCiphertext& ciphertext,
    const GpuDeviceRnsPolynomial& plain) {
    if (ciphertext.empty() || plain.empty())
        throw std::invalid_argument("device RLWE multiply-plain input is empty");
    if (!ciphertext.is_ntt_form)
        throw std::invalid_argument("device RLWE multiply-plain expects NTT input");
    if (ciphertext.poly_modulus_degree() != context.poly_modulus_degree ||
        plain.poly_modulus_degree() != context.poly_modulus_degree ||
        ciphertext.tower_count() != context.coeff_moduli.size() ||
        plain.tower_count() != context.coeff_moduli.size())
        throw std::invalid_argument("device RLWE multiply-plain shape mismatch");

    const auto& tables = cached_gpu_tables(context);
    const std::size_t component_words = context.rns_word_count();
    constexpr int block_size = 256;
    const int grid =
        static_cast<int>((component_words + block_size - 1) / block_size);
    for (std::size_t component = 0; component < ciphertext.component_count();
         ++component) {
        rns_mul_kernel<<<grid, block_size>>>(
            ciphertext.component_data(component), plain.data(),
            tables.moduli.get(), context.poly_modulus_degree,
            component_words);
        check_cuda(cudaGetLastError(), "device RLWE multiply plain");
    }
}

GpuDeviceRlweCiphertext gpu_multiply_rlwe_ciphertexts_ntt(
    const GpuCkksContext& context,
    const GpuDeviceRlweCiphertext& lhs,
    const GpuDeviceRlweCiphertext& rhs) {
    if (lhs.empty() || rhs.empty())
        throw std::invalid_argument("device RLWE multiply input is empty");
    if (!lhs.is_ntt_form || !rhs.is_ntt_form)
        throw std::invalid_argument("device RLWE multiply expects NTT inputs");
    if (lhs.component_count() != 2 || rhs.component_count() != 2 ||
        lhs.poly_modulus_degree() != context.poly_modulus_degree ||
        rhs.poly_modulus_degree() != context.poly_modulus_degree ||
        lhs.tower_count() != context.coeff_moduli.size() ||
        rhs.tower_count() != context.coeff_moduli.size())
        throw std::invalid_argument("device RLWE multiply shape mismatch");

    GpuDeviceRlweCiphertext output(
        3, context.poly_modulus_degree, context.coeff_moduli.size());
    output.is_ntt_form = true;
    output.scale = lhs.scale * rhs.scale;
    const auto& tables = cached_gpu_tables(context);
    const std::size_t component_words = context.rns_word_count();
    constexpr int block_size = 256;
    const int grid =
        static_cast<int>((component_words + block_size - 1) / block_size);
    rlwe_multiply_size2_ntt_kernel<<<grid, block_size>>>(
        output.data(), lhs.data(), rhs.data(), tables.moduli.get(),
        context.poly_modulus_degree, component_words, component_words);
    check_cuda(cudaGetLastError(), "device RLWE multiply size-2 NTT");
    return output;
}

GpuDeviceRlweCiphertext gpu_rescale_rlwe_ciphertext_to_next(
    const GpuCkksContext& context,
    const GpuDeviceRlweCiphertext& ciphertext_ntt) {
    if (ciphertext_ntt.empty())
        throw std::invalid_argument("device RLWE rescale input is empty");
    if (!ciphertext_ntt.is_ntt_form)
        throw std::invalid_argument("device RLWE rescale expects NTT input");
    if (ciphertext_ntt.poly_modulus_degree() != context.poly_modulus_degree ||
        ciphertext_ntt.tower_count() != context.coeff_moduli.size())
        throw std::invalid_argument("device RLWE rescale shape mismatch");
    if (context.coeff_moduli.size() < 2)
        throw std::invalid_argument("device RLWE rescale requires at least two towers");

    const std::size_t degree = context.poly_modulus_degree;
    const std::size_t next_tower_count = context.coeff_moduli.size() - 1;
    const std::size_t component_count = ciphertext_ntt.component_count();
    GpuDeviceRlweCiphertext output(component_count, degree, next_tower_count);
    output.is_ntt_form = true;
    output.scale =
        ciphertext_ntt.scale / static_cast<double>(context.coeff_moduli.back());

    DeviceBuffer<std::uint64_t> d_last(
        checked_mul(component_count, degree, "device RLWE rescale last"));
    DeviceBuffer<std::uint64_t> d_correction(
        checked_mul(component_count,
                    checked_mul(degree, next_tower_count,
                                "device RLWE rescale correction"),
                    "device RLWE rescale correction"));
    run_rescale_ntt_to_next_batched_device_into(
        context, ciphertext_ntt.data(), output.data(), d_last.get(),
        d_correction.get(), component_count);
    return output;
}

GpuDeviceRlweCiphertext gpu_mod_switch_drop_rlwe_ciphertext_to_next(
    const GpuCkksContext& context,
    const GpuDeviceRlweCiphertext& ciphertext_ntt) {
    if (ciphertext_ntt.empty())
        throw std::invalid_argument("device RLWE mod-switch input is empty");
    if (!ciphertext_ntt.is_ntt_form)
        throw std::invalid_argument("device RLWE mod-switch expects NTT input");
    if (ciphertext_ntt.poly_modulus_degree() != context.poly_modulus_degree ||
        ciphertext_ntt.tower_count() != context.coeff_moduli.size())
        throw std::invalid_argument("device RLWE mod-switch shape mismatch");
    if (context.coeff_moduli.size() < 2)
        throw std::invalid_argument("device RLWE mod-switch requires at least two towers");

    const std::size_t degree = context.poly_modulus_degree;
    const std::size_t next_tower_count = context.coeff_moduli.size() - 1;
    const std::size_t component_count = ciphertext_ntt.component_count();
    GpuDeviceRlweCiphertext output(component_count, degree, next_tower_count);
    output.is_ntt_form = ciphertext_ntt.is_ntt_form;
    output.scale = ciphertext_ntt.scale;

    const std::size_t dst_words_per_component = output.words_per_component();
    for (std::size_t component = 0; component < component_count; ++component) {
        check_cuda(cudaMemcpy(
                       output.component_data(component),
                       ciphertext_ntt.component_data(component),
                       checked_mul(dst_words_per_component, sizeof(std::uint64_t),
                                   "device RLWE mod-switch drop copy"),
                       cudaMemcpyDeviceToDevice),
                   "device RLWE mod-switch drop copy");
    }
    return output;
}

void gpu_add_rns_poly_to_rlwe_c0_inplace(
    const GpuCkksContext& context,
    GpuDeviceRlweCiphertext& ciphertext,
    const GpuDeviceRnsPolynomial& poly) {
    if (ciphertext.empty() || ciphertext.component_count() == 0)
        throw std::invalid_argument("device RLWE ciphertext is empty");
    if (poly.empty())
        throw std::invalid_argument("device RNS polynomial is empty");
    if (ciphertext.poly_modulus_degree() != context.poly_modulus_degree ||
        ciphertext.tower_count() != context.coeff_moduli.size() ||
        poly.poly_modulus_degree() != context.poly_modulus_degree ||
        poly.tower_count() != context.coeff_moduli.size())
        throw std::invalid_argument("device RLWE/mask shape mismatch");

    const auto& tables = cached_gpu_tables(context);
    const std::size_t total = context.rns_word_count();
    constexpr int block_size = 256;
    const int grid = static_cast<int>((total + block_size - 1) / block_size);
    rns_add_kernel<<<grid, block_size>>>(
        ciphertext.component_data(0), poly.data(), tables.moduli.get(),
        context.poly_modulus_degree, total);
    check_cuda(cudaGetLastError(), "add RNS poly to device RLWE c0");
}

GpuDeviceRnsPolynomial gpu_decrypt_rlwe_ciphertext_to_coeff_poly(
    const GpuCkksContext& context,
    const GpuDeviceRlweCiphertext& ciphertext_ntt,
    const GpuDeviceRnsPolynomial& secret_key_ntt) {
    if (ciphertext_ntt.empty() || ciphertext_ntt.component_count() < 2)
        throw std::invalid_argument("device RLWE ciphertext must have two components");
    if (!ciphertext_ntt.is_ntt_form)
        throw std::invalid_argument("device RLWE decrypt expects NTT ciphertext");
    if (secret_key_ntt.empty())
        throw std::invalid_argument("device secret key polynomial is empty");
    if (ciphertext_ntt.poly_modulus_degree() != context.poly_modulus_degree ||
        ciphertext_ntt.tower_count() != context.coeff_moduli.size() ||
        secret_key_ntt.poly_modulus_degree() != context.poly_modulus_degree ||
        secret_key_ntt.tower_count() != context.coeff_moduli.size())
        throw std::invalid_argument("device RLWE decrypt shape mismatch");

    GpuDeviceRnsPolynomial plain(
        context.poly_modulus_degree, context.coeff_moduli.size());
    const auto& tables = cached_gpu_tables(context);
    const std::size_t total = context.rns_word_count();
    constexpr int block_size = 256;
    const int grid = static_cast<int>((total + block_size - 1) / block_size);
    rlwe_decrypt_size2_ntt_kernel<<<grid, block_size>>>(
        plain.data(), ciphertext_ntt.component_data(0),
        ciphertext_ntt.component_data(1), secret_key_ntt.data(),
        tables.moduli.get(), context.poly_modulus_degree, total);
    check_cuda(cudaGetLastError(), "GPU RLWE decrypt dot product");
    run_seal_ntt_repeated_tables_device(
        plain.data(), tables.moduli.get(), tables.inverse_roots.get(),
        tables.inverse_degree.get(), context.poly_modulus_degree,
        context.coeff_moduli.size(), 1, true);
    return plain;
}

GpuDeviceRnsPolynomial gpu_decrypt_rlwe_ciphertext_to_ntt_poly(
    const GpuCkksContext& context,
    const GpuDeviceRlweCiphertext& ciphertext_ntt,
    const GpuDeviceRnsPolynomial& secret_key_ntt) {
    if (ciphertext_ntt.empty() || ciphertext_ntt.component_count() < 2)
        throw std::invalid_argument("device RLWE ciphertext must have two components");
    if (!ciphertext_ntt.is_ntt_form)
        throw std::invalid_argument("device RLWE decrypt expects NTT ciphertext");
    if (secret_key_ntt.empty())
        throw std::invalid_argument("device secret key polynomial is empty");
    if (ciphertext_ntt.poly_modulus_degree() != context.poly_modulus_degree ||
        ciphertext_ntt.tower_count() != context.coeff_moduli.size() ||
        secret_key_ntt.poly_modulus_degree() != context.poly_modulus_degree ||
        secret_key_ntt.tower_count() != context.coeff_moduli.size())
        throw std::invalid_argument("device RLWE decrypt shape mismatch");

    GpuDeviceRnsPolynomial plain(
        context.poly_modulus_degree, context.coeff_moduli.size());
    const auto& tables = cached_gpu_tables(context);
    const std::size_t total = context.rns_word_count();
    constexpr int block_size = 256;
    const int grid = static_cast<int>((total + block_size - 1) / block_size);
    rlwe_decrypt_size2_ntt_kernel<<<grid, block_size>>>(
        plain.data(), ciphertext_ntt.component_data(0),
        ciphertext_ntt.component_data(1), secret_key_ntt.data(),
        tables.moduli.get(), context.poly_modulus_degree, total);
    check_cuda(cudaGetLastError(), "GPU RLWE decrypt NTT dot product");
    return plain;
}

GpuDeviceRlweCiphertext gpu_make_rlwe_accumulator_from_c0_ntt(
    const GpuDeviceRnsPolynomial& c0_ntt,
    std::size_t component_count,
    double scale) {
    GpuDeviceRlweCiphertext accumulator;
    gpu_reset_rlwe_accumulator_from_c0_ntt(
        c0_ntt, accumulator, component_count, scale);
    return accumulator;
}

void gpu_reset_rlwe_accumulator_from_c0_ntt(
    const GpuDeviceRnsPolynomial& c0_ntt,
    GpuDeviceRlweCiphertext& accumulator,
    std::size_t component_count,
    double scale) {
    if (component_count == 0)
        throw std::invalid_argument("device RLWE accumulator must have components");
    if (c0_ntt.empty())
        throw std::invalid_argument("device RLWE accumulator c0 is empty");

    if (accumulator.component_count() != component_count ||
        accumulator.poly_modulus_degree() != c0_ntt.poly_modulus_degree() ||
        accumulator.tower_count() != c0_ntt.tower_count()) {
        accumulator = GpuDeviceRlweCiphertext(
            component_count, c0_ntt.poly_modulus_degree(),
            c0_ntt.tower_count());
    }
    accumulator.is_ntt_form = true;
    accumulator.scale = scale;
    if (accumulator.word_count() != 0) {
        check_cuda(cudaMemset(
                       accumulator.data(), 0,
                       checked_mul(accumulator.word_count(), sizeof(std::uint64_t),
                                   "zero device RLWE accumulator")),
                   "zero device RLWE accumulator");
    }
    check_cuda(cudaMemcpy(
                   accumulator.component_data(0), c0_ntt.data(),
                   checked_mul(c0_ntt.word_count(), sizeof(std::uint64_t),
                               "copy device RLWE accumulator c0"),
                   cudaMemcpyDeviceToDevice),
               "copy device RLWE accumulator c0");
}

void gpu_reset_rlwe_accumulator_from_component_ntt(
    const GpuDeviceRlweCiphertext& source_ntt,
    std::size_t source_component,
    GpuDeviceRlweCiphertext& accumulator,
    std::size_t component_count,
    double scale) {
    if (component_count == 0)
        throw std::invalid_argument("device RLWE accumulator must have components");
    if (source_ntt.empty() || !source_ntt.is_ntt_form)
        throw std::invalid_argument("device RLWE accumulator source must be NTT form");
    if (source_component >= source_ntt.component_count())
        throw std::out_of_range("device RLWE accumulator source component out of range");

    if (accumulator.component_count() != component_count ||
        accumulator.poly_modulus_degree() != source_ntt.poly_modulus_degree() ||
        accumulator.tower_count() != source_ntt.tower_count()) {
        accumulator = GpuDeviceRlweCiphertext(
            component_count, source_ntt.poly_modulus_degree(),
            source_ntt.tower_count());
    }
    accumulator.is_ntt_form = true;
    accumulator.scale = scale;
    if (accumulator.word_count() != 0) {
        check_cuda(cudaMemset(
                       accumulator.data(), 0,
                       checked_mul(accumulator.word_count(), sizeof(std::uint64_t),
                                   "zero device RLWE accumulator")),
                   "zero device RLWE accumulator");
    }
    check_cuda(cudaMemcpy(
                   accumulator.component_data(0),
                   source_ntt.component_data(source_component),
                   checked_mul(source_ntt.words_per_component(),
                               sizeof(std::uint64_t),
                               "copy device RLWE accumulator component"),
                   cudaMemcpyDeviceToDevice),
               "copy device RLWE accumulator component");
}

void gpu_reset_grouped_rlwe_accumulators_from_components_ntt(
    const GpuDeviceRlweCiphertext& source_ntt,
    std::size_t source_first_component,
    std::size_t source_component_stride,
    GpuDeviceRlweCiphertext& accumulators,
    std::size_t group_count,
    std::size_t component_count,
    double scale) {
    if (group_count == 0 || component_count == 0)
        throw std::invalid_argument(
            "device grouped RLWE accumulators must have groups and components");
    if (source_ntt.empty() || !source_ntt.is_ntt_form)
        throw std::invalid_argument(
            "device grouped RLWE accumulator source must be NTT form");
    if (source_component_stride == 0)
        throw std::invalid_argument(
            "device grouped RLWE accumulator source stride must be non-zero");
    if (source_first_component >= source_ntt.component_count())
        throw std::out_of_range(
            "device grouped RLWE accumulator source component out of range");
    if ((group_count - 1) >
        (source_ntt.component_count() - source_first_component - 1) /
            source_component_stride)
        throw std::out_of_range(
            "device grouped RLWE accumulator source component out of range");

    const std::size_t accumulator_components =
        checked_mul(group_count, component_count,
                    "device grouped RLWE accumulator components");
    if (accumulators.component_count() != accumulator_components ||
        accumulators.poly_modulus_degree() != source_ntt.poly_modulus_degree() ||
        accumulators.tower_count() != source_ntt.tower_count()) {
        accumulators = GpuDeviceRlweCiphertext(
            accumulator_components, source_ntt.poly_modulus_degree(),
            source_ntt.tower_count());
    }
    accumulators.is_ntt_form = true;
    accumulators.scale = scale;
    if (accumulators.word_count() != 0) {
        check_cuda(cudaMemset(
                       accumulators.data(), 0,
                       checked_mul(accumulators.word_count(), sizeof(std::uint64_t),
                                   "zero device grouped RLWE accumulators")),
                   "zero device grouped RLWE accumulators");
    }

    constexpr int block_size = 256;
    const std::size_t copy_total =
        checked_mul(group_count, source_ntt.words_per_component(),
                    "device grouped RLWE accumulator c0 copy words");
    const int grid_size =
        static_cast<int>((copy_total + block_size - 1) / block_size);
    reset_grouped_accumulator_c0_kernel<<<grid_size, block_size>>>(
        source_ntt.data(), accumulators.data(), source_ntt.words_per_component(),
        source_first_component, source_component_stride, component_count,
        group_count, copy_total);
    check_cuda(cudaGetLastError(), "reset grouped RLWE accumulator c0");
}

GpuDeviceRnsPolynomial gpu_pack_blas_ub_strip_to_device_coeff_poly(
    const GpuCkksContext& context,
    const std::vector<std::vector<std::uint64_t>>& tower_products,
    std::size_t strip,
    std::size_t ciphertext_cols,
    std::size_t rows_per_ciphertext) {
    const std::size_t tower_count = context.coeff_moduli.size();
    if (tower_products.size() != tower_count)
        throw std::invalid_argument("unexpected UB tower product count");
    if (ciphertext_cols == 0 || rows_per_ciphertext == 0)
        throw std::invalid_argument("invalid UB packing dimensions");
    if (ciphertext_cols * rows_per_ciphertext > context.poly_modulus_degree)
        throw std::invalid_argument("UB packing dimensions exceed polynomial degree");

    const std::size_t required_words =
        checked_mul((strip + 1) * rows_per_ciphertext, ciphertext_cols,
                    "UB packed product required words");
    const std::size_t product_words_per_tower = tower_products.front().size();
    if (product_words_per_tower < required_words)
        throw std::invalid_argument("UB tower product is too small for strip");

    std::vector<std::uint64_t> flat(
        checked_mul(tower_count, product_words_per_tower, "UB product upload words"));
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        if (tower_products[tower].size() != product_words_per_tower)
            throw std::invalid_argument("inconsistent UB tower product size");
        std::copy(
            tower_products[tower].begin(), tower_products[tower].end(),
            flat.begin() + static_cast<std::ptrdiff_t>(tower * product_words_per_tower));
    }

    DeviceBuffer<std::uint64_t> d_products(flat.size());
    copy_to_device(flat, d_products, "upload UB tower products");
    GpuDeviceRnsPolynomial output(context.poly_modulus_degree, tower_count);

    constexpr int block_size = 256;
    const std::size_t total = context.rns_word_count();
    const int grid_size = static_cast<int>((total + block_size - 1) / block_size);
    pack_blas_ub_strip_kernel<<<grid_size, block_size>>>(
        d_products.get(), output.data(), product_words_per_tower,
        context.poly_modulus_degree, tower_count, strip, ciphertext_cols,
        rows_per_ciphertext, total);
    check_cuda(cudaGetLastError(), "pack UB strip kernel");
    return output;
}

GpuDeviceRnsPolynomial gpu_pack_blas_ua_component_strip_to_device_coeff_poly(
    const GpuCkksContext& context,
    const std::vector<std::vector<std::uint64_t>>& tower_products,
    std::size_t component,
    std::size_t strip,
    std::size_t ciphertext_cols,
    std::size_t rows_per_ciphertext) {
    const std::size_t tower_count = context.coeff_moduli.size();
    if (tower_products.size() != tower_count)
        throw std::invalid_argument("unexpected UA tower product count");
    if (ciphertext_cols == 0 || rows_per_ciphertext == 0)
        throw std::invalid_argument("invalid UA packing dimensions");
    if (component >= rows_per_ciphertext)
        throw std::invalid_argument("UA component out of range");
    if ((component + 1) * ciphertext_cols > context.poly_modulus_degree)
        throw std::invalid_argument("UA component dimensions exceed polynomial degree");

    const std::size_t product_words_per_tower = tower_products.front().size();
    if (product_words_per_tower % context.poly_modulus_degree != 0)
        throw std::invalid_argument("UA product tower size must be row-major polynomial rows");
    const std::size_t required_words =
        checked_mul(strip + 1, rows_per_ciphertext,
                    "UA packed product required rows") *
        context.poly_modulus_degree;
    if (product_words_per_tower < required_words)
        throw std::invalid_argument("UA tower product is too small for strip");

    std::vector<std::uint64_t> flat(
        checked_mul(tower_count, product_words_per_tower, "UA product upload words"));
    for (std::size_t tower = 0; tower < tower_count; ++tower) {
        if (tower_products[tower].size() != product_words_per_tower)
            throw std::invalid_argument("inconsistent UA tower product size");
        std::copy(
            tower_products[tower].begin(), tower_products[tower].end(),
            flat.begin() + static_cast<std::ptrdiff_t>(tower * product_words_per_tower));
    }

    DeviceBuffer<std::uint64_t> d_products(flat.size());
    copy_to_device(flat, d_products, "upload UA tower products");
    GpuDeviceRnsPolynomial output(context.poly_modulus_degree, tower_count);

    constexpr int block_size = 256;
    const std::size_t total = context.rns_word_count();
    const int grid_size = static_cast<int>((total + block_size - 1) / block_size);
    pack_blas_ua_component_strip_kernel<<<grid_size, block_size>>>(
        d_products.get(), output.data(), product_words_per_tower,
        context.poly_modulus_degree, tower_count, component, strip,
        ciphertext_cols, rows_per_ciphertext, total);
    check_cuda(cudaGetLastError(), "pack UA component strip kernel");
    return output;
}

GpuDeviceRnsPolynomial gpu_pack_mlwe_b_strip_to_device_coeff_poly(
    const GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t strip,
    std::size_t rows_per_ciphertext) {
    GpuDeviceRnsPolynomial output;
    gpu_pack_mlwe_b_strip_to_device_coeff_poly_into(
        ciphertext, strip, rows_per_ciphertext, output);
    return output;
}

void gpu_pack_mlwe_b_strip_to_device_coeff_poly_into(
    const GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t strip,
    std::size_t rows_per_ciphertext,
    GpuDeviceRnsPolynomial& output) {
    if (ciphertext.b_data() == nullptr)
        throw std::invalid_argument("MLWE b device buffer is empty");
    if (rows_per_ciphertext == 0)
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");
    if ((strip + 1) * rows_per_ciphertext > ciphertext.rows())
        throw std::invalid_argument("MLWE b strip out of range");
    if (ciphertext.cols() * rows_per_ciphertext > ciphertext.poly_modulus_degree())
        throw std::invalid_argument("MLWE b strip dimensions exceed polynomial degree");

    if (output.poly_modulus_degree() != ciphertext.poly_modulus_degree() ||
        output.tower_count() != ciphertext.tower_count()) {
        output = GpuDeviceRnsPolynomial(
            ciphertext.poly_modulus_degree(), ciphertext.tower_count());
    }
    constexpr int block_size = 256;
    const std::size_t total = output.word_count();
    const int grid_size = static_cast<int>((total + block_size - 1) / block_size);
    pack_blas_ub_strip_kernel<<<grid_size, block_size>>>(
        ciphertext.b_data(), output.data(), ciphertext.b_words_per_tower(),
        ciphertext.poly_modulus_degree(), ciphertext.tower_count(), strip,
        ciphertext.cols(), rows_per_ciphertext, total);
    check_cuda(cudaGetLastError(), "pack MLWE b strip kernel");
}

GpuDeviceRnsPolynomial gpu_pack_mlwe_a_component_strip_to_device_coeff_poly(
    const GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t component,
    std::size_t strip,
    std::size_t rows_per_ciphertext) {
    if (ciphertext.a_data() == nullptr)
        throw std::invalid_argument("MLWE a device buffer is empty");
    if (rows_per_ciphertext == 0)
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");
    if ((strip + 1) * rows_per_ciphertext > ciphertext.rows())
        throw std::invalid_argument("MLWE a strip out of range");
    if (component >= rows_per_ciphertext)
        throw std::invalid_argument("MLWE a component out of range");
    if ((component + 1) * ciphertext.cols() > ciphertext.poly_modulus_degree())
        throw std::invalid_argument("MLWE a component dimensions exceed polynomial degree");

    GpuDeviceRnsPolynomial output(
        ciphertext.poly_modulus_degree(), ciphertext.tower_count());
    constexpr int block_size = 256;
    const std::size_t total = output.word_count();
    const int grid_size = static_cast<int>((total + block_size - 1) / block_size);
    pack_blas_ua_component_strip_kernel<<<grid_size, block_size>>>(
        ciphertext.a_data(), output.data(), ciphertext.a_words_per_tower(),
        ciphertext.poly_modulus_degree(), ciphertext.tower_count(), component,
        strip, ciphertext.cols(), rows_per_ciphertext, total);
    check_cuda(cudaGetLastError(), "pack MLWE a component strip kernel");
    return output;
}

GpuDeviceRlweCiphertext gpu_pack_mlwe_a_strip_components_to_device_ntt_batch(
    const GpuCkksContext& context,
    const GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t strip,
    std::size_t rows_per_ciphertext) {
    GpuDeviceRlweCiphertext output;
    gpu_pack_mlwe_a_strip_components_to_device_ntt_batch_into(
        context, ciphertext, strip, rows_per_ciphertext, output);
    return output;
}

void gpu_pack_mlwe_a_strip_components_to_device_ntt_batch_into(
    const GpuCkksContext& context,
    const GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t strip,
    std::size_t rows_per_ciphertext,
    GpuDeviceRlweCiphertext& output) {
    if (ciphertext.a_data() == nullptr)
        throw std::invalid_argument("MLWE a device buffer is empty");
    if (rows_per_ciphertext == 0)
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");
    if ((strip + 1) * rows_per_ciphertext > ciphertext.rows())
        throw std::invalid_argument("MLWE a strip out of range");
    if (ciphertext.poly_modulus_degree() != context.poly_modulus_degree ||
        ciphertext.tower_count() != context.coeff_moduli.size())
        throw std::invalid_argument("MLWE a batch context shape mismatch");
    if (ciphertext.cols() * rows_per_ciphertext > ciphertext.poly_modulus_degree())
        throw std::invalid_argument("MLWE a batch strip dimensions exceed polynomial degree");

    if (output.component_count() != rows_per_ciphertext ||
        output.poly_modulus_degree() != ciphertext.poly_modulus_degree() ||
        output.tower_count() != ciphertext.tower_count()) {
        output = GpuDeviceRlweCiphertext(
            rows_per_ciphertext, ciphertext.poly_modulus_degree(),
            ciphertext.tower_count());
    }
    output.scale = ciphertext.scale;
    output.is_ntt_form = false;

    constexpr int block_size = 256;
    const std::size_t total = output.word_count();
    const int grid_size = static_cast<int>((total + block_size - 1) / block_size);
    pack_mlwe_a_components_strip_batch_kernel<<<grid_size, block_size>>>(
        ciphertext.a_data(), output.data(), ciphertext.a_words_per_tower(),
        ciphertext.poly_modulus_degree(), ciphertext.tower_count(),
        ciphertext.cols(), strip, rows_per_ciphertext, total);
    check_cuda(cudaGetLastError(), "pack MLWE a components strip batch kernel");

    const auto& tables = cached_gpu_tables(context);
    run_seal_ntt_repeated_tables_device(
        output.data(), tables.moduli.get(), tables.forward_roots.get(),
        tables.inverse_degree.get(), context.poly_modulus_degree,
        context.coeff_moduli.size(), rows_per_ciphertext, false);
    output.is_ntt_form = true;
}

void gpu_pack_mlwe_strip_to_device_ntt_batch_into(
    const GpuCkksContext& context,
    const GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t strip,
    std::size_t rows_per_ciphertext,
    GpuDeviceRlweCiphertext& output) {
    if (ciphertext.b_data() == nullptr || ciphertext.a_data() == nullptr)
        throw std::invalid_argument("MLWE strip device buffers are empty");
    if (rows_per_ciphertext == 0)
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");
    if ((strip + 1) * rows_per_ciphertext > ciphertext.rows())
        throw std::invalid_argument("MLWE strip out of range");
    if (ciphertext.poly_modulus_degree() != context.poly_modulus_degree ||
        ciphertext.tower_count() != context.coeff_moduli.size())
        throw std::invalid_argument("MLWE strip batch context shape mismatch");
    if (ciphertext.cols() * rows_per_ciphertext > ciphertext.poly_modulus_degree())
        throw std::invalid_argument("MLWE strip dimensions exceed polynomial degree");

    const std::size_t batch_count = rows_per_ciphertext + 1;
    if (output.component_count() != batch_count ||
        output.poly_modulus_degree() != ciphertext.poly_modulus_degree() ||
        output.tower_count() != ciphertext.tower_count()) {
        output = GpuDeviceRlweCiphertext(
            batch_count, ciphertext.poly_modulus_degree(),
            ciphertext.tower_count());
    }
    output.scale = ciphertext.scale;
    output.is_ntt_form = false;

    constexpr int block_size = 256;
    const std::size_t total = output.word_count();
    const int grid_size = static_cast<int>((total + block_size - 1) / block_size);
    pack_mlwe_strip_batch_kernel<<<grid_size, block_size>>>(
        ciphertext.b_data(), ciphertext.a_data(), output.data(),
        ciphertext.b_words_per_tower(), ciphertext.a_words_per_tower(),
        ciphertext.poly_modulus_degree(), ciphertext.tower_count(),
        ciphertext.cols(), strip, rows_per_ciphertext, total);
    check_cuda(cudaGetLastError(), "pack MLWE fused strip batch kernel");

    gpu_forward_seal_ntt_inplace(context, output);
}

void gpu_pack_mlwe_strip_range_to_device_ntt_batch_into(
    const GpuCkksContext& context,
    const GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t first_strip,
    std::size_t strip_count,
    std::size_t rows_per_ciphertext,
    GpuDeviceRlweCiphertext& output);

void gpu_pack_mlwe_all_strips_to_device_ntt_batch_into(
    const GpuCkksContext& context,
    const GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t rows_per_ciphertext,
    GpuDeviceRlweCiphertext& output) {
    if (rows_per_ciphertext == 0)
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");
    if (ciphertext.rows() == 0 || ciphertext.rows() % rows_per_ciphertext != 0)
        throw std::invalid_argument("MLWE all-strip rows must align with rows_per_ciphertext");
    const std::size_t strip_count = ciphertext.rows() / rows_per_ciphertext;
    gpu_pack_mlwe_strip_range_to_device_ntt_batch_into(
        context, ciphertext, 0, strip_count, rows_per_ciphertext, output);
}

void gpu_pack_mlwe_strip_range_to_device_ntt_batch_into(
    const GpuCkksContext& context,
    const GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t first_strip,
    std::size_t strip_count,
    std::size_t rows_per_ciphertext,
    GpuDeviceRlweCiphertext& output) {
    if (ciphertext.b_data() == nullptr || ciphertext.a_data() == nullptr)
        throw std::invalid_argument("MLWE all-strip device buffers are empty");
    if (rows_per_ciphertext == 0)
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");
    if (ciphertext.rows() == 0 || ciphertext.rows() % rows_per_ciphertext != 0)
        throw std::invalid_argument("MLWE all-strip rows must align with rows_per_ciphertext");
    const std::size_t total_strips = ciphertext.rows() / rows_per_ciphertext;
    if (strip_count == 0 || first_strip > total_strips ||
        strip_count > total_strips - first_strip)
        throw std::invalid_argument("MLWE strip range is out of bounds");
    if (ciphertext.poly_modulus_degree() != context.poly_modulus_degree ||
        ciphertext.tower_count() != context.coeff_moduli.size())
        throw std::invalid_argument("MLWE all-strip batch context shape mismatch");
    if (ciphertext.cols() * rows_per_ciphertext > ciphertext.poly_modulus_degree())
        throw std::invalid_argument("MLWE all-strip dimensions exceed polynomial degree");

    const std::size_t batch_count = strip_count * (rows_per_ciphertext + 1);
    if (output.component_count() != batch_count ||
        output.poly_modulus_degree() != ciphertext.poly_modulus_degree() ||
        output.tower_count() != ciphertext.tower_count()) {
        output = GpuDeviceRlweCiphertext(
            batch_count, ciphertext.poly_modulus_degree(),
            ciphertext.tower_count());
    }
    output.scale = ciphertext.scale;
    output.is_ntt_form = false;

    constexpr int block_size = 256;
    const std::size_t total = output.word_count();
    const int grid_size = static_cast<int>((total + block_size - 1) / block_size);
    pack_mlwe_all_strips_batch_kernel<<<grid_size, block_size>>>(
        ciphertext.b_data(), ciphertext.a_data(), output.data(),
        ciphertext.b_words_per_tower(), ciphertext.a_words_per_tower(),
        ciphertext.poly_modulus_degree(), ciphertext.tower_count(), first_strip,
        ciphertext.rows(), ciphertext.cols(), rows_per_ciphertext, total);
    check_cuda(cudaGetLastError(), "pack MLWE all-strip batch kernel");

    gpu_forward_seal_ntt_inplace(context, output);
}

void gpu_rescale_mlwe_strip_to_next_batched_into(
    const GpuCkksContext& current_context,
    const GpuCkksContext& next_context,
    const GpuDeviceMlweMatrixCiphertext& input,
    GpuDeviceMlweMatrixCiphertext& output,
    std::size_t strip,
    std::size_t rows_per_ciphertext) {
    if (input.b_data() == nullptr || input.a_data() == nullptr ||
        output.b_data() == nullptr || output.a_data() == nullptr)
        throw std::invalid_argument("MLWE strip rescale device buffers are empty");
    if (rows_per_ciphertext == 0)
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");
    if ((strip + 1) * rows_per_ciphertext > input.rows() ||
        (strip + 1) * rows_per_ciphertext > output.rows())
        throw std::invalid_argument("MLWE strip rescale strip out of range");
    if (input.rows() != output.rows() || input.cols() != output.cols() ||
        input.poly_modulus_degree() != current_context.poly_modulus_degree ||
        output.poly_modulus_degree() != next_context.poly_modulus_degree ||
        current_context.poly_modulus_degree != next_context.poly_modulus_degree ||
        input.tower_count() != current_context.coeff_moduli.size() ||
        output.tower_count() != next_context.coeff_moduli.size() ||
        current_context.coeff_moduli.size() != next_context.coeff_moduli.size() + 1)
        throw std::invalid_argument("MLWE strip rescale shape mismatch");
    if (input.cols() * rows_per_ciphertext > input.poly_modulus_degree())
        throw std::invalid_argument("MLWE strip rescale dimensions exceed polynomial degree");

    auto& scratch = thread_local_mlwe_strip_rescale_scratch();
    gpu_pack_mlwe_strip_to_device_ntt_batch_into(
        current_context, input, strip, rows_per_ciphertext,
        scratch.packed_batch);

    const std::size_t batch_count = rows_per_ciphertext + 1;
    if (scratch.rescaled_batch.component_count() != batch_count ||
        scratch.rescaled_batch.poly_modulus_degree() != output.poly_modulus_degree() ||
        scratch.rescaled_batch.tower_count() != output.tower_count()) {
        scratch.rescaled_batch = GpuDeviceRlweCiphertext(
            batch_count, output.poly_modulus_degree(), output.tower_count());
    }
    scratch.rescaled_batch.scale =
        input.scale / static_cast<double>(current_context.coeff_moduli.back());
    scratch.rescaled_batch.is_ntt_form = true;

    const std::size_t degree = current_context.poly_modulus_degree;
    scratch.d_last.ensure(
        checked_mul(batch_count, degree, "MLWE strip rescale last scratch"));
    scratch.d_correction.ensure(
        checked_mul(batch_count, next_context.rns_word_count(),
                    "MLWE strip rescale correction scratch"));
    run_rescale_ntt_to_next_batched_device_into(
        current_context, scratch.packed_batch.data(),
        scratch.rescaled_batch.data(), scratch.d_last.get(),
        scratch.d_correction.get(), batch_count);

    gpu_inverse_seal_ntt_inplace(next_context, scratch.rescaled_batch);

    constexpr int block_size = 256;
    const std::size_t total = checked_mul(
        batch_count,
        checked_mul(output.tower_count(),
                    rows_per_ciphertext * output.cols(),
                    "MLWE strip rescale unpack entries"),
        "MLWE strip rescale unpack total");
    const int grid_size = static_cast<int>((total + block_size - 1) / block_size);
    unpack_mlwe_strip_batch_kernel<<<grid_size, block_size>>>(
        scratch.rescaled_batch.data(), output.b_data(), output.a_data(),
        output.poly_modulus_degree(), output.rows(), output.cols(),
        output.tower_count(), output.b_words_per_tower(),
        output.a_words_per_tower(), strip, rows_per_ciphertext, total);
    check_cuda(cudaGetLastError(), "unpack MLWE fused strip batch kernel");
}

void gpu_rescale_mlwe_strip_range_to_next_batched_into(
    const GpuCkksContext& current_context,
    const GpuCkksContext& next_context,
    const GpuDeviceMlweMatrixCiphertext& input,
    GpuDeviceMlweMatrixCiphertext& output,
    std::size_t first_strip,
    std::size_t strip_count,
    std::size_t rows_per_ciphertext);

void gpu_rescale_mlwe_all_strips_to_next_batched_into(
    const GpuCkksContext& current_context,
    const GpuCkksContext& next_context,
    const GpuDeviceMlweMatrixCiphertext& input,
    GpuDeviceMlweMatrixCiphertext& output,
    std::size_t rows_per_ciphertext) {
    if (rows_per_ciphertext == 0)
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");
    if (input.rows() == 0 || input.rows() % rows_per_ciphertext != 0)
        throw std::invalid_argument("MLWE all-strip rescale rows must align");
    gpu_rescale_mlwe_strip_range_to_next_batched_into(
        current_context, next_context, input, output, 0,
        input.rows() / rows_per_ciphertext, rows_per_ciphertext);
}

void gpu_rescale_mlwe_strip_range_to_next_batched_into(
    const GpuCkksContext& current_context,
    const GpuCkksContext& next_context,
    const GpuDeviceMlweMatrixCiphertext& input,
    GpuDeviceMlweMatrixCiphertext& output,
    std::size_t first_strip,
    std::size_t strip_count,
    std::size_t rows_per_ciphertext) {
    if (input.b_data() == nullptr || input.a_data() == nullptr ||
        output.b_data() == nullptr || output.a_data() == nullptr)
        throw std::invalid_argument("MLWE all-strip rescale device buffers are empty");
    if (rows_per_ciphertext == 0)
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");
    if (input.rows() == 0 || input.rows() % rows_per_ciphertext != 0)
        throw std::invalid_argument("MLWE all-strip rescale rows must align");
    const std::size_t total_strips = input.rows() / rows_per_ciphertext;
    if (strip_count == 0 || first_strip > total_strips ||
        strip_count > total_strips - first_strip)
        throw std::invalid_argument("MLWE rescale strip range is out of bounds");
    if (input.rows() != output.rows() || input.cols() != output.cols() ||
        input.poly_modulus_degree() != current_context.poly_modulus_degree ||
        output.poly_modulus_degree() != next_context.poly_modulus_degree ||
        current_context.poly_modulus_degree != next_context.poly_modulus_degree ||
        input.tower_count() != current_context.coeff_moduli.size() ||
        output.tower_count() != next_context.coeff_moduli.size() ||
        current_context.coeff_moduli.size() != next_context.coeff_moduli.size() + 1)
        throw std::invalid_argument("MLWE all-strip rescale shape mismatch");
    if (input.cols() * rows_per_ciphertext > input.poly_modulus_degree())
        throw std::invalid_argument("MLWE all-strip rescale dimensions exceed polynomial degree");

    auto& scratch = thread_local_mlwe_strip_rescale_scratch();
    gpu_pack_mlwe_strip_range_to_device_ntt_batch_into(
        current_context, input, first_strip, strip_count, rows_per_ciphertext,
        scratch.packed_batch);

    const std::size_t batch_count = strip_count * (rows_per_ciphertext + 1);
    if (scratch.rescaled_batch.component_count() != batch_count ||
        scratch.rescaled_batch.poly_modulus_degree() != output.poly_modulus_degree() ||
        scratch.rescaled_batch.tower_count() != output.tower_count()) {
        scratch.rescaled_batch = GpuDeviceRlweCiphertext(
            batch_count, output.poly_modulus_degree(), output.tower_count());
    }
    scratch.rescaled_batch.scale =
        input.scale / static_cast<double>(current_context.coeff_moduli.back());
    scratch.rescaled_batch.is_ntt_form = true;

    const std::size_t degree = current_context.poly_modulus_degree;
    scratch.d_last.ensure(
        checked_mul(batch_count, degree, "MLWE all-strip rescale last scratch"));
    scratch.d_correction.ensure(
        checked_mul(batch_count, next_context.rns_word_count(),
                    "MLWE all-strip rescale correction scratch"));
    run_rescale_ntt_to_next_batched_device_into(
        current_context, scratch.packed_batch.data(),
        scratch.rescaled_batch.data(), scratch.d_last.get(),
        scratch.d_correction.get(), batch_count);

    gpu_inverse_seal_ntt_inplace(next_context, scratch.rescaled_batch);

    constexpr int block_size = 256;
    const std::size_t total = checked_mul(
        batch_count,
        checked_mul(output.tower_count(),
                    rows_per_ciphertext * output.cols(),
                    "MLWE all-strip rescale unpack entries"),
        "MLWE all-strip rescale unpack total");
    const int grid_size = static_cast<int>((total + block_size - 1) / block_size);
    unpack_mlwe_all_strips_batch_kernel<<<grid_size, block_size>>>(
        scratch.rescaled_batch.data(), output.b_data(), output.a_data(),
        output.poly_modulus_degree(), output.rows(), output.cols(),
        output.tower_count(), output.b_words_per_tower(),
        output.a_words_per_tower(), first_strip, rows_per_ciphertext, total);
    check_cuda(cudaGetLastError(), "unpack MLWE all-strip batch kernel");
}

void gpu_unpack_device_coeff_poly_to_mlwe_b_strip(
    const GpuDeviceRnsPolynomial& coeff_poly,
    GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t strip,
    std::size_t rows_per_ciphertext) {
    if (coeff_poly.poly_modulus_degree() != ciphertext.poly_modulus_degree() ||
        coeff_poly.tower_count() != ciphertext.tower_count())
        throw std::invalid_argument("MLWE b unpack shape mismatch");
    if (ciphertext.b_data() == nullptr)
        throw std::invalid_argument("MLWE b device buffer is empty");
    if (rows_per_ciphertext == 0)
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");
    if ((strip + 1) * rows_per_ciphertext > ciphertext.rows())
        throw std::invalid_argument("MLWE b strip out of range");
    if (ciphertext.cols() * rows_per_ciphertext > ciphertext.poly_modulus_degree())
        throw std::invalid_argument("MLWE b strip dimensions exceed polynomial degree");

    constexpr int block_size = 256;
    const std::size_t total =
        ciphertext.tower_count() * rows_per_ciphertext * ciphertext.cols();
    const int grid_size = static_cast<int>((total + block_size - 1) / block_size);
    unpack_mlwe_b_strip_kernel<<<grid_size, block_size>>>(
        coeff_poly.data(), ciphertext.b_data(), ciphertext.poly_modulus_degree(),
        ciphertext.rows(), ciphertext.cols(), ciphertext.b_words_per_tower(),
        strip, rows_per_ciphertext, total);
    check_cuda(cudaGetLastError(), "unpack MLWE b strip kernel");
}

void gpu_unpack_device_coeff_poly_to_mlwe_a_component_strip(
    const GpuDeviceRnsPolynomial& coeff_poly,
    GpuDeviceMlweMatrixCiphertext& ciphertext,
    std::size_t component,
    std::size_t strip,
    std::size_t rows_per_ciphertext) {
    if (coeff_poly.poly_modulus_degree() != ciphertext.poly_modulus_degree() ||
        coeff_poly.tower_count() != ciphertext.tower_count())
        throw std::invalid_argument("MLWE a unpack shape mismatch");
    if (ciphertext.a_data() == nullptr)
        throw std::invalid_argument("MLWE a device buffer is empty");
    if (rows_per_ciphertext == 0)
        throw std::invalid_argument("rows_per_ciphertext must be non-zero");
    if ((strip + 1) * rows_per_ciphertext > ciphertext.rows())
        throw std::invalid_argument("MLWE a strip out of range");
    if (component >= rows_per_ciphertext)
        throw std::invalid_argument("MLWE a component out of range");
    if ((component + 1) * ciphertext.cols() > ciphertext.poly_modulus_degree())
        throw std::invalid_argument("MLWE a component dimensions exceed polynomial degree");

    constexpr int block_size = 256;
    const std::size_t total =
        ciphertext.tower_count() * rows_per_ciphertext * ciphertext.cols();
    const int grid_size = static_cast<int>((total + block_size - 1) / block_size);
    unpack_mlwe_a_component_strip_kernel<<<grid_size, block_size>>>(
        coeff_poly.data(), ciphertext.a_data(), ciphertext.poly_modulus_degree(),
        ciphertext.rows(), ciphertext.cols(), ciphertext.a_words_per_tower(),
        component, strip, rows_per_ciphertext, total);
    check_cuda(cudaGetLastError(), "unpack MLWE a component strip kernel");
}

void gpu_forward_seal_ntt_inplace(
    const GpuCkksContext& context,
    GpuDeviceRnsPolynomial& poly) {
    validate_device_poly_shape(context, poly);
    const auto& tables = cached_gpu_tables(context);
    run_seal_ntt_device(
        poly.data(), tables.moduli.get(), tables.forward_roots.get(),
        tables.inverse_degree.get(), context.poly_modulus_degree,
        context.coeff_moduli.size(), false);
}

void gpu_inverse_seal_ntt_inplace(
    const GpuCkksContext& context,
    GpuDeviceRnsPolynomial& poly) {
    validate_device_poly_shape(context, poly);
    const auto& tables = cached_gpu_tables(context);
    run_seal_ntt_device(
        poly.data(), tables.moduli.get(), tables.inverse_roots.get(),
        tables.inverse_degree.get(), context.poly_modulus_degree,
        context.coeff_moduli.size(), true);
}

void gpu_forward_seal_ntt_inplace(
    const GpuCkksContext& context,
    GpuDeviceRlweCiphertext& ciphertext) {
    validate_device_rlwe_shape(context, ciphertext);
    if (ciphertext.is_ntt_form)
        return;
    const auto& tables = cached_gpu_tables(context);
    run_seal_ntt_repeated_tables_device(
        ciphertext.data(), tables.moduli.get(), tables.forward_roots.get(),
        tables.inverse_degree.get(), context.poly_modulus_degree,
        context.coeff_moduli.size(), ciphertext.component_count(), false);
    ciphertext.is_ntt_form = true;
}

void gpu_inverse_seal_ntt_inplace(
    const GpuCkksContext& context,
    GpuDeviceRlweCiphertext& ciphertext) {
    validate_device_rlwe_shape(context, ciphertext);
    if (!ciphertext.is_ntt_form)
        return;
    const auto& tables = cached_gpu_tables(context);
    run_seal_ntt_repeated_tables_device(
        ciphertext.data(), tables.moduli.get(), tables.inverse_roots.get(),
        tables.inverse_degree.get(), context.poly_modulus_degree,
        context.coeff_moduli.size(), ciphertext.component_count(), true);
    ciphertext.is_ntt_form = false;
}

GpuDeviceRnsPolynomial gpu_rescale_ntt_poly_to_next_device(
    const GpuCkksContext& context,
    const GpuDeviceRnsPolynomial& poly) {
    return run_rescale_ntt_to_next_device(context, poly);
}

std::vector<std::uint64_t> gpu_keyswitch_stage1_accumulate(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const std::vector<std::uint64_t>& target_ntt,
    const std::vector<std::uint64_t>& flattened_key,
    std::size_t key_component_count) {
    return run_keyswitch_stage1_accumulate(
        current_context, key_context, target_ntt, flattened_key, key_component_count);
}

std::vector<std::uint64_t> gpu_keyswitch_stage2_modswitch_accumulate(
    const GpuCkksContext& switch_context,
    const GpuCkksContext& current_context,
    const std::vector<std::uint64_t>& stage1_product,
    const std::vector<std::uint64_t>& accumulator_ntt,
    std::size_t key_component_count) {
    return run_keyswitch_stage2_modswitch_accumulate(
        switch_context, current_context, stage1_product, accumulator_ntt,
        key_component_count);
}

std::vector<std::uint64_t> gpu_keyswitch_batched_accumulate(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const GpuCkksContext& switch_context,
    const std::vector<std::uint64_t>& targets_ntt,
    const std::vector<std::uint64_t>& flattened_keys,
    const std::vector<std::uint64_t>& accumulator_ntt,
    std::size_t switch_component_count,
    std::size_t key_component_count) {
    return run_keyswitch_batched_accumulate(
        current_context, key_context, switch_context, targets_ntt, flattened_keys,
        accumulator_ntt, switch_component_count, key_component_count);
}

void gpu_keyswitch_batched_accumulate_device(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const GpuCkksContext& switch_context,
    const GpuDeviceRlweCiphertext& targets_ntt,
    const std::vector<std::uint64_t>& flattened_keys,
    GpuDeviceRlweCiphertext& accumulator_ntt,
    std::size_t switch_component_count,
    std::size_t key_component_count) {
    auto device_keys = gpu_upload_u64_buffer(flattened_keys);
    gpu_keyswitch_batched_accumulate_device(
        current_context, key_context, switch_context, targets_ntt,
        device_keys, accumulator_ntt, switch_component_count,
        key_component_count);
}

void gpu_keyswitch_batched_accumulate_device(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const GpuCkksContext& switch_context,
    const GpuDeviceRlweCiphertext& targets_ntt,
    std::size_t first_target_component,
    const GpuDeviceUint64Buffer& flattened_keys,
    GpuDeviceRlweCiphertext& accumulator_ntt,
    std::size_t switch_component_count,
    std::size_t key_component_count) {
    if (switch_component_count == 0)
        return;
    if (!targets_ntt.is_ntt_form || !accumulator_ntt.is_ntt_form)
        throw std::invalid_argument("device batched keyswitch inputs must be NTT form");
    if (flattened_keys.empty())
        throw std::invalid_argument("device batched keyswitch key buffer is empty");
    if (first_target_component > targets_ntt.component_count() ||
        switch_component_count >
            targets_ntt.component_count() - first_target_component ||
        targets_ntt.poly_modulus_degree() != current_context.poly_modulus_degree ||
        targets_ntt.tower_count() != current_context.coeff_moduli.size())
        throw std::invalid_argument("device batched keyswitch target shape mismatch");
    if (accumulator_ntt.component_count() < key_component_count ||
        accumulator_ntt.poly_modulus_degree() != current_context.poly_modulus_degree ||
        accumulator_ntt.tower_count() != current_context.coeff_moduli.size())
        throw std::invalid_argument("device batched keyswitch accumulator shape mismatch");

    run_keyswitch_batched_accumulate_device_inputs(
        current_context, key_context, switch_context,
        targets_ntt.component_data(first_target_component),
        flattened_keys.data(), flattened_keys.word_count(),
        accumulator_ntt.data(), switch_component_count, key_component_count);
}

void gpu_keyswitch_grouped_batched_accumulate_device(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const GpuCkksContext& switch_context,
    const GpuDeviceRlweCiphertext& targets_ntt,
    std::size_t first_target_component,
    std::size_t target_component_stride,
    const GpuDeviceUint64Buffer& flattened_keys,
    GpuDeviceRlweCiphertext& accumulators_ntt,
    std::size_t group_count,
    std::size_t switch_component_count,
    std::size_t key_component_count) {
    if (group_count == 0 || switch_component_count == 0)
        return;
    if (!targets_ntt.is_ntt_form || !accumulators_ntt.is_ntt_form)
        throw std::invalid_argument("device grouped keyswitch inputs must be NTT form");
    if (flattened_keys.empty())
        throw std::invalid_argument("device grouped keyswitch key buffer is empty");
    if (target_component_stride < switch_component_count)
        throw std::invalid_argument("device grouped keyswitch target stride is too small");
    if (first_target_component > targets_ntt.component_count() ||
        switch_component_count >
            targets_ntt.component_count() - first_target_component)
        throw std::invalid_argument("device grouped keyswitch target shape mismatch");
    const std::size_t last_group = group_count - 1;
    if (last_group >
        (targets_ntt.component_count() - first_target_component -
         switch_component_count) /
            target_component_stride)
        throw std::invalid_argument("device grouped keyswitch target range mismatch");
    if (targets_ntt.poly_modulus_degree() != current_context.poly_modulus_degree ||
        targets_ntt.tower_count() != current_context.coeff_moduli.size())
        throw std::invalid_argument("device grouped keyswitch target shape mismatch");
    if (accumulators_ntt.component_count() <
            checked_mul(group_count, key_component_count,
                        "device grouped keyswitch accumulator components") ||
        accumulators_ntt.poly_modulus_degree() != current_context.poly_modulus_degree ||
        accumulators_ntt.tower_count() != current_context.coeff_moduli.size())
        throw std::invalid_argument("device grouped keyswitch accumulator shape mismatch");

    run_keyswitch_grouped_batched_accumulate_device_inputs(
        current_context, key_context, switch_context,
        targets_ntt.component_data(first_target_component),
        target_component_stride, flattened_keys.data(),
        flattened_keys.word_count(), accumulators_ntt.data(), group_count,
        switch_component_count, key_component_count);
}

void gpu_keyswitch_batched_accumulate_device(
    const GpuCkksContext& current_context,
    const GpuCkksContext& key_context,
    const GpuCkksContext& switch_context,
    const GpuDeviceRlweCiphertext& targets_ntt,
    const GpuDeviceUint64Buffer& flattened_keys,
    GpuDeviceRlweCiphertext& accumulator_ntt,
    std::size_t switch_component_count,
    std::size_t key_component_count) {
    gpu_keyswitch_batched_accumulate_device(
        current_context, key_context, switch_context, targets_ntt, 0,
        flattened_keys, accumulator_ntt, switch_component_count,
        key_component_count);
}

}  // namespace ckks_matrix::gpu
