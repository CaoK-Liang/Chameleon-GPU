#include "cuda_ppmm.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace ckks_matrix::cuda_ppmm {
namespace {

constexpr uint64_t kDigitBase = 1ULL << 20;
constexpr uint32_t kDigitBits = 20;

std::mutex& cuda_mutex() {
    static std::mutex mutex;
    return mutex;
}

void check_cuda(cudaError_t status, const char* op) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(op) + " failed: " + cudaGetErrorString(status));
}

void check_cublas(cublasStatus_t status, const char* op) {
    if (status == CUBLAS_STATUS_SUCCESS)
        return;
    throw std::runtime_error(std::string(op) + " failed with cuBLAS status " + std::to_string(status));
}

int to_cublas_int(size_t value) {
    if (value > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::overflow_error("cuBLAS dimension exceeds int range");
    return static_cast<int>(value);
}

size_t checked_mul(size_t a, size_t b, const char* name) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a)
        throw std::overflow_error(std::string(name) + " size overflow");
    return a * b;
}

size_t digit_count_for_bits(uint32_t bit_count) {
    return std::max<size_t>(1, (static_cast<size_t>(bit_count) + kDigitBits - 1) / kDigitBits);
}

size_t digit_count_for_signed_values(const std::vector<int64_t>& values) {
    uint64_t max_magnitude = 0;
    for (int64_t value : values) {
        const uint64_t magnitude =
            value < 0 ? static_cast<uint64_t>(-(value + 1)) + 1 : static_cast<uint64_t>(value);
        max_magnitude = std::max(max_magnitude, magnitude);
    }

    size_t bits = 0;
    while (max_magnitude != 0) {
        ++bits;
        max_magnitude >>= 1;
    }
    return digit_count_for_bits(static_cast<uint32_t>(bits));
}

std::vector<uint64_t> build_digit_weights(const MontgomeryReducer& reducer, size_t count) {
    std::vector<uint64_t> weights(count, 1);
    if (count == 0)
        return weights;

    const uint64_t digit_base_mod = kDigitBase % reducer.modulus;
    for (size_t i = 1; i < count; ++i)
        weights[i] = reducer.multiply(weights[i - 1], digit_base_mod);
    return weights;
}

uint32_t modulus_bit_count(uint64_t modulus) {
    uint32_t bits = 0;
    while (modulus != 0) {
        ++bits;
        modulus >>= 1;
    }
    return std::max<uint32_t>(1, bits);
}

__device__ uint64_t add_mod_device(uint64_t a, uint64_t b, uint64_t modulus) {
    const uint64_t sum = a + b;
    return (sum >= modulus || sum < a) ? sum - modulus : sum;
}

__device__ uint64_t signed_to_mod_device(long long value, uint64_t modulus) {
    if (value >= 0)
        return static_cast<uint64_t>(value) % modulus;

    const uint64_t magnitude = static_cast<uint64_t>(-(value + 1)) + 1;
    const uint64_t reduced = magnitude % modulus;
    return reduced == 0 ? 0 : modulus - reduced;
}

__device__ uint64_t multiply_mod_device(uint64_t a, uint64_t b, uint64_t modulus) {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % modulus);
}

__global__ void accumulate_product_kernel(
    const double* product,
    uint64_t* result,
    size_t count,
    uint64_t modulus,
    uint64_t weight,
    bool unit_weight) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count)
        return;

    const uint64_t residue = signed_to_mod_device(llround(product[index]), modulus);
    const uint64_t weighted = unit_weight ? residue : multiply_mod_device(weight, residue, modulus);
    result[index] = add_mod_device(result[index], weighted, modulus);
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count = 0) {
        ensure(count);
    }

    ~DeviceBuffer() {
        release();
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void ensure(size_t count) {
        if (count <= count_)
            return;
        release();
        if (count != 0) {
            check_cuda(cudaMalloc(reinterpret_cast<void**>(&ptr_),
                                  checked_mul(count, sizeof(T), "device allocation")),
                       "cudaMalloc");
        }
        count_ = count;
    }

    void release() {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
            ptr_ = nullptr;
        }
        count_ = 0;
    }

    T* get() { return ptr_; }
    const T* get() const { return ptr_; }
    size_t count() const { return count_; }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

class CublasHandle {
public:
    CublasHandle() { check_cublas(cublasCreate(&handle_), "cublasCreate"); }
    ~CublasHandle() {
        if (handle_ != nullptr)
            cublasDestroy(handle_);
    }

    CublasHandle(const CublasHandle&) = delete;
    CublasHandle& operator=(const CublasHandle&) = delete;

    cublasHandle_t get() { return handle_; }

private:
    cublasHandle_t handle_ = nullptr;
};

CublasHandle& thread_local_cublas_handle() {
    thread_local CublasHandle handle;
    return handle;
}

struct UnsignedTimesSignedScratch {
    DeviceBuffer<uint64_t> d_left;
    DeviceBuffer<int64_t> d_right;
    DeviceBuffer<double> d_left_panel;
    DeviceBuffer<double> d_right_panel;
    DeviceBuffer<double> d_product;
    DeviceBuffer<uint64_t> d_result;
};

struct UnsignedTimesUnsignedScratch {
    DeviceBuffer<uint64_t> d_left;
    DeviceBuffer<uint64_t> d_right;
    DeviceBuffer<double> d_left_panel;
    DeviceBuffer<double> d_right_panel;
    DeviceBuffer<double> d_product;
    DeviceBuffer<uint64_t> d_result;
};

struct SignedTimesUnsignedScratch {
    DeviceBuffer<int64_t> d_left;
    DeviceBuffer<uint64_t> d_right;
    DeviceBuffer<double> d_left_panel;
    DeviceBuffer<double> d_left_panels;
    DeviceBuffer<double> d_right_panel;
    DeviceBuffer<double> d_product;
    DeviceBuffer<uint64_t> d_result;
};

UnsignedTimesSignedScratch& unsigned_times_signed_scratch() {
    thread_local UnsignedTimesSignedScratch scratch;
    return scratch;
}

UnsignedTimesUnsignedScratch& unsigned_times_unsigned_scratch() {
    thread_local UnsignedTimesUnsignedScratch scratch;
    return scratch;
}

SignedTimesUnsignedScratch& signed_times_unsigned_scratch() {
    thread_local SignedTimesUnsignedScratch scratch;
    return scratch;
}

struct SignedTimesUnsignedAllTowersScratch {
    DeviceBuffer<int64_t> d_left;
    DeviceBuffer<double> d_left_panels;
    DeviceBuffer<double> d_right_panels;
    DeviceBuffer<double> d_products;
};

SignedTimesUnsignedAllTowersScratch& signed_times_unsigned_all_towers_scratch() {
    thread_local SignedTimesUnsignedAllTowersScratch scratch;
    return scratch;
}

struct MultiTowerCudaResources {
    MultiTowerCudaResources() = default;

    ~MultiTowerCudaResources() {
        cleanup();
    }

    MultiTowerCudaResources(const MultiTowerCudaResources&) = delete;
    MultiTowerCudaResources& operator=(const MultiTowerCudaResources&) = delete;

    void ensure(size_t count) {
        if (streams.size() == count && handles.size() == count)
            return;
        cleanup();
        streams.assign(count, nullptr);
        handles.assign(count, nullptr);
        try {
            for (size_t tower = 0; tower < count; ++tower) {
                check_cuda(cudaStreamCreateWithFlags(&streams[tower], cudaStreamNonBlocking),
                           "cudaStreamCreateWithFlags");
                check_cublas(cublasCreate(&handles[tower]), "cublasCreate");
                check_cublas(cublasSetStream(handles[tower], streams[tower]),
                             "cublasSetStream");
            }
        } catch (...) {
            cleanup();
            throw;
        }
    }

    void synchronize() {
        for (cudaStream_t stream : streams)
            check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    }

    std::vector<cudaStream_t> streams;
    std::vector<cublasHandle_t> handles;

private:
    void cleanup() {
        for (cublasHandle_t handle : handles) {
            if (handle != nullptr)
                cublasDestroy(handle);
        }
        for (cudaStream_t stream : streams) {
            if (stream != nullptr)
                cudaStreamDestroy(stream);
        }
        std::fill(handles.begin(), handles.end(), nullptr);
        std::fill(streams.begin(), streams.end(), nullptr);
    }
};

MultiTowerCudaResources& multi_tower_cuda_resources() {
    thread_local MultiTowerCudaResources resources;
    return resources;
}

__global__ void build_unsigned_digit_panel_kernel(
    const uint64_t* src, double* dst, size_t count, uint32_t digit) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    const uint32_t shift = kDigitBits * digit;
    const uint64_t mask = kDigitBase - 1;
    dst[index] = static_cast<double>((src[index] >> shift) & mask);
}

__global__ void build_signed_digit_panel_kernel(
    const int64_t* src, double* dst, size_t count, uint32_t digit) {
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    const int64_t value = src[index];
    const bool negative = value < 0;
    const uint64_t magnitude =
        negative ? static_cast<uint64_t>(-(value + 1)) + 1 : static_cast<uint64_t>(value);
    const uint32_t shift = kDigitBits * digit;
    const uint64_t mask = kDigitBase - 1;
    const double digit_value = static_cast<double>((magnitude >> shift) & mask);
    dst[index] = negative ? -digit_value : digit_value;
}

void launch_unsigned_digit_panel(
    const uint64_t* src,
    double* dst,
    size_t count,
    uint32_t digit,
    cudaStream_t stream = nullptr) {
    constexpr int block_size = 256;
    const int grid_size = static_cast<int>((count + block_size - 1) / block_size);
    build_unsigned_digit_panel_kernel<<<grid_size, block_size, 0, stream>>>(
        src, dst, count, digit);
    check_cuda(cudaGetLastError(), "build_unsigned_digit_panel_kernel");
}

void launch_signed_digit_panel(
    const int64_t* src,
    double* dst,
    size_t count,
    uint32_t digit,
    cudaStream_t stream = nullptr) {
    constexpr int block_size = 256;
    const int grid_size = static_cast<int>((count + block_size - 1) / block_size);
    build_signed_digit_panel_kernel<<<grid_size, block_size, 0, stream>>>(
        src, dst, count, digit);
    check_cuda(cudaGetLastError(), "build_signed_digit_panel_kernel");
}

void launch_accumulate_product(
    const double* product,
    uint64_t* result,
    size_t count,
    uint64_t modulus,
    uint64_t weight,
    bool unit_weight,
    cudaStream_t stream = nullptr) {
    constexpr int block_size = 256;
    const int grid_size = static_cast<int>((count + block_size - 1) / block_size);
    accumulate_product_kernel<<<grid_size, block_size, 0, stream>>>(
        product, result, count, modulus, weight, unit_weight);
    check_cuda(cudaGetLastError(), "accumulate_product_kernel");
}

void gemm_row_major(
    cublasHandle_t handle,
    const double* left,
    const double* right,
    double* product,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols) {
    const double alpha = 1.0;
    const double beta = 0.0;

    // Row-major C = A * B is column-major C^T = B^T * A^T.
    check_cublas(cublasDgemm(
                     handle,
                     CUBLAS_OP_N,
                     CUBLAS_OP_N,
                     to_cublas_int(right_cols),
                     to_cublas_int(left_rows),
                     to_cublas_int(shared_dim),
                     &alpha,
                     right,
                     to_cublas_int(right_cols),
                     left,
                     to_cublas_int(shared_dim),
                     &beta,
                     product,
                     to_cublas_int(right_cols)),
                 "cublasDgemm");
}

void compute_unsigned_times_signed(
    const std::vector<uint64_t>& left_matrix,
    const std::vector<int64_t>& right_matrix,
    const MontgomeryReducer& reducer,
    std::vector<uint64_t>& result,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols) {
    if (left_matrix.size() != checked_mul(left_rows, shared_dim, "left matrix"))
        throw std::invalid_argument("left matrix dimensions do not match");
    if (right_matrix.size() != checked_mul(shared_dim, right_cols, "right matrix"))
        throw std::invalid_argument("right matrix dimensions do not match");

    const size_t left_size = left_matrix.size();
    const size_t right_size = right_matrix.size();
    const size_t product_size = checked_mul(left_rows, right_cols, "product");
    const size_t left_digits = digit_count_for_bits(modulus_bit_count(reducer.modulus));
    const size_t right_digits = digit_count_for_signed_values(right_matrix);
    const std::vector<uint64_t> digit_weights =
        build_digit_weights(reducer, left_digits + right_digits - 1);

    std::lock_guard<std::mutex> lock(cuda_mutex());
    CublasHandle& handle = thread_local_cublas_handle();
    auto& scratch = unsigned_times_signed_scratch();
    scratch.d_left.ensure(left_size);
    scratch.d_right.ensure(right_size);
    scratch.d_left_panel.ensure(left_size);
    scratch.d_right_panel.ensure(right_size);
    scratch.d_product.ensure(product_size);
    scratch.d_result.ensure(product_size);

    check_cuda(cudaMemcpy(scratch.d_left.get(), left_matrix.data(), checked_mul(left_size, sizeof(uint64_t), "left copy"),
                          cudaMemcpyHostToDevice),
               "cudaMemcpy left");
    check_cuda(cudaMemcpy(scratch.d_right.get(), right_matrix.data(), checked_mul(right_size, sizeof(int64_t), "right copy"),
                          cudaMemcpyHostToDevice),
               "cudaMemcpy right");

    result.assign(product_size, 0);
    check_cuda(cudaMemset(scratch.d_result.get(), 0, checked_mul(product_size, sizeof(uint64_t), "result memset")),
               "cudaMemset result");
    for (uint32_t left_digit = 0; left_digit < left_digits; ++left_digit) {
        launch_unsigned_digit_panel(scratch.d_left.get(), scratch.d_left_panel.get(), left_size, left_digit);
        for (uint32_t right_digit = 0; right_digit < right_digits; ++right_digit) {
            launch_signed_digit_panel(scratch.d_right.get(), scratch.d_right_panel.get(), right_size, right_digit);
            gemm_row_major(handle.get(), scratch.d_left_panel.get(), scratch.d_right_panel.get(), scratch.d_product.get(),
                           left_rows, shared_dim, right_cols);
            const size_t weight_index = static_cast<size_t>(left_digit) + right_digit;
            launch_accumulate_product(scratch.d_product.get(), scratch.d_result.get(), product_size, reducer.modulus,
                                      digit_weights[weight_index], weight_index == 0);
        }
    }
    check_cuda(cudaMemcpy(result.data(), scratch.d_result.get(),
                          checked_mul(product_size, sizeof(uint64_t), "result copy"),
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy result");
}

void compute_unsigned_times_unsigned(
    const std::vector<uint64_t>& left_matrix,
    const std::vector<uint64_t>& right_matrix,
    const MontgomeryReducer& reducer,
    std::vector<uint64_t>& result,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols) {
    if (left_matrix.size() != checked_mul(left_rows, shared_dim, "left matrix"))
        throw std::invalid_argument("left matrix dimensions do not match");
    if (right_matrix.size() != checked_mul(shared_dim, right_cols, "right matrix"))
        throw std::invalid_argument("right matrix dimensions do not match");

    const size_t left_size = left_matrix.size();
    const size_t right_size = right_matrix.size();
    const size_t product_size = checked_mul(left_rows, right_cols, "product");
    const size_t left_digits = digit_count_for_bits(modulus_bit_count(reducer.modulus));
    const size_t right_digits = digit_count_for_bits(modulus_bit_count(reducer.modulus));
    const std::vector<uint64_t> digit_weights =
        build_digit_weights(reducer, left_digits + right_digits - 1);

    std::lock_guard<std::mutex> lock(cuda_mutex());
    CublasHandle& handle = thread_local_cublas_handle();
    auto& scratch = unsigned_times_unsigned_scratch();
    scratch.d_left.ensure(left_size);
    scratch.d_right.ensure(right_size);
    scratch.d_left_panel.ensure(left_size);
    scratch.d_right_panel.ensure(right_size);
    scratch.d_product.ensure(product_size);
    scratch.d_result.ensure(product_size);

    check_cuda(cudaMemcpy(scratch.d_left.get(), left_matrix.data(), checked_mul(left_size, sizeof(uint64_t), "left copy"),
                          cudaMemcpyHostToDevice),
               "cudaMemcpy left");
    check_cuda(cudaMemcpy(scratch.d_right.get(), right_matrix.data(), checked_mul(right_size, sizeof(uint64_t), "right copy"),
                          cudaMemcpyHostToDevice),
               "cudaMemcpy right");

    result.assign(product_size, 0);
    check_cuda(cudaMemset(scratch.d_result.get(), 0, checked_mul(product_size, sizeof(uint64_t), "result memset")),
               "cudaMemset result");
    for (uint32_t left_digit = 0; left_digit < left_digits; ++left_digit) {
        launch_unsigned_digit_panel(scratch.d_left.get(), scratch.d_left_panel.get(), left_size, left_digit);
        for (uint32_t right_digit = 0; right_digit < right_digits; ++right_digit) {
            launch_unsigned_digit_panel(scratch.d_right.get(), scratch.d_right_panel.get(), right_size, right_digit);
            gemm_row_major(handle.get(), scratch.d_left_panel.get(), scratch.d_right_panel.get(), scratch.d_product.get(),
                           left_rows, shared_dim, right_cols);
            const size_t weight_index = static_cast<size_t>(left_digit) + right_digit;
            launch_accumulate_product(scratch.d_product.get(), scratch.d_result.get(), product_size, reducer.modulus,
                                      digit_weights[weight_index], weight_index == 0);
        }
    }
    check_cuda(cudaMemcpy(result.data(), scratch.d_result.get(),
                          checked_mul(product_size, sizeof(uint64_t), "result copy"),
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy result");
}

void compute_signed_times_unsigned(
    const std::vector<int64_t>& left_matrix,
    const std::vector<uint64_t>* right_matrix,
    const uint64_t* device_right_matrix,
    const MontgomeryReducer& reducer,
    std::vector<uint64_t>* result,
    uint64_t* device_result,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols) {
    if ((result == nullptr) == (device_result == nullptr))
        throw std::invalid_argument("exactly one signed-times-unsigned output must be provided");
    if ((right_matrix == nullptr) == (device_right_matrix == nullptr))
        throw std::invalid_argument("exactly one signed-times-unsigned right input must be provided");
    if (left_matrix.size() != checked_mul(left_rows, shared_dim, "left matrix"))
        throw std::invalid_argument("left matrix dimensions do not match");

    const size_t left_size = left_matrix.size();
    const size_t right_size = checked_mul(shared_dim, right_cols, "right matrix");
    if (right_matrix != nullptr && right_matrix->size() != right_size)
        throw std::invalid_argument("right matrix dimensions do not match");
    const size_t product_size = checked_mul(left_rows, right_cols, "product");
    const size_t left_digits = digit_count_for_signed_values(left_matrix);
    const size_t right_digits = digit_count_for_bits(modulus_bit_count(reducer.modulus));
    const std::vector<uint64_t> digit_weights =
        build_digit_weights(reducer, left_digits + right_digits - 1);

    std::lock_guard<std::mutex> lock(cuda_mutex());
    CublasHandle& handle = thread_local_cublas_handle();
    auto& scratch = signed_times_unsigned_scratch();
    scratch.d_left.ensure(left_size);
    scratch.d_right.ensure(right_matrix != nullptr ? right_size : 0);
    scratch.d_left_panels.ensure(checked_mul(left_digits, left_size, "signed left digit panels"));
    scratch.d_right_panel.ensure(right_size);
    scratch.d_product.ensure(product_size);
    scratch.d_result.ensure(device_result == nullptr ? product_size : 0);

    check_cuda(cudaMemcpy(scratch.d_left.get(), left_matrix.data(), checked_mul(left_size, sizeof(int64_t), "left copy"),
                          cudaMemcpyHostToDevice),
               "cudaMemcpy left");
    const uint64_t* right_device_ptr = device_right_matrix;
    if (right_matrix != nullptr) {
        check_cuda(cudaMemcpy(scratch.d_right.get(), right_matrix->data(),
                              checked_mul(right_size, sizeof(uint64_t), "right copy"),
                              cudaMemcpyHostToDevice),
                   "cudaMemcpy right");
        right_device_ptr = scratch.d_right.get();
    }

    uint64_t* result_device_ptr =
        device_result != nullptr ? device_result : scratch.d_result.get();
    check_cuda(cudaMemset(result_device_ptr, 0, checked_mul(product_size, sizeof(uint64_t), "result memset")),
               "cudaMemset result");

    for (uint32_t left_digit = 0; left_digit < left_digits; ++left_digit) {
        launch_signed_digit_panel(
            scratch.d_left.get(),
            scratch.d_left_panels.get() + static_cast<size_t>(left_digit) * left_size,
            left_size, left_digit);
    }
    for (uint32_t right_digit = 0; right_digit < right_digits; ++right_digit) {
        launch_unsigned_digit_panel(right_device_ptr, scratch.d_right_panel.get(), right_size, right_digit);
        for (uint32_t left_digit = 0; left_digit < left_digits; ++left_digit) {
            gemm_row_major(handle.get(),
                           scratch.d_left_panels.get() + static_cast<size_t>(left_digit) * left_size,
                           scratch.d_right_panel.get(), scratch.d_product.get(),
                           left_rows, shared_dim, right_cols);
            const size_t weight_index = static_cast<size_t>(left_digit) + right_digit;
            launch_accumulate_product(scratch.d_product.get(), result_device_ptr, product_size, reducer.modulus,
                                      digit_weights[weight_index], weight_index == 0);
        }
    }
    if (result != nullptr) {
        result->assign(product_size, 0);
        check_cuda(cudaMemcpy(result->data(), scratch.d_result.get(),
                              checked_mul(product_size, sizeof(uint64_t), "result copy"),
                              cudaMemcpyDeviceToHost),
                   "cudaMemcpy result");
    }
}

void compute_signed_times_unsigned_all_towers_device(
    const std::vector<int64_t>& left_matrix,
    const uint64_t* device_right_matrices,
    const std::vector<MontgomeryReducer>& reducers,
    uint64_t* device_results,
    size_t tower_count,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols) {
    if (device_right_matrices == nullptr)
        throw std::invalid_argument("all-tower signed-times-unsigned right input must not be null");
    if (device_results == nullptr)
        throw std::invalid_argument("all-tower signed-times-unsigned output must not be null");
    if (tower_count == 0)
        throw std::invalid_argument("all-tower signed-times-unsigned tower count must be non-zero");
    if (reducers.size() < tower_count)
        throw std::invalid_argument("all-tower signed-times-unsigned reducers missing towers");
    if (left_matrix.size() != checked_mul(left_rows, shared_dim, "left matrix"))
        throw std::invalid_argument("left matrix dimensions do not match");

    const size_t left_size = left_matrix.size();
    const size_t right_size = checked_mul(shared_dim, right_cols, "right matrix");
    const size_t product_size = checked_mul(left_rows, right_cols, "product");
    const size_t left_digits = digit_count_for_signed_values(left_matrix);
    std::vector<size_t> right_digits(tower_count, 0);
    std::vector<std::vector<uint64_t>> digit_weights(tower_count);
    size_t max_right_digits = 0;
    for (size_t tower = 0; tower < tower_count; ++tower) {
        if (reducers[tower].modulus == 0)
            throw std::invalid_argument("all-tower signed-times-unsigned modulus must be non-zero");
        right_digits[tower] =
            digit_count_for_bits(modulus_bit_count(reducers[tower].modulus));
        max_right_digits = std::max(max_right_digits, right_digits[tower]);
        digit_weights[tower] =
            build_digit_weights(reducers[tower], left_digits + right_digits[tower] - 1);
    }

    auto& scratch = signed_times_unsigned_all_towers_scratch();
    scratch.d_left.ensure(left_size);
    scratch.d_left_panels.ensure(
        checked_mul(left_digits, left_size, "all-tower left digit panels"));
    scratch.d_right_panels.ensure(
        checked_mul(tower_count, right_size, "all-tower right digit panels"));
    scratch.d_products.ensure(
        checked_mul(tower_count, product_size, "all-tower products"));

    check_cuda(cudaMemcpy(
                   scratch.d_left.get(), left_matrix.data(),
                   checked_mul(left_size, sizeof(int64_t), "left copy"),
                   cudaMemcpyHostToDevice),
               "cudaMemcpy left");
    for (uint32_t left_digit = 0; left_digit < left_digits; ++left_digit) {
        launch_signed_digit_panel(
            scratch.d_left.get(),
            scratch.d_left_panels.get() + static_cast<size_t>(left_digit) * left_size,
            left_size, left_digit);
    }
    check_cuda(cudaDeviceSynchronize(), "all-tower left digit panels synchronize");

    auto& resources = multi_tower_cuda_resources();
    resources.ensure(tower_count);
    for (size_t tower = 0; tower < tower_count; ++tower) {
        check_cuda(cudaMemsetAsync(
                       device_results + tower * product_size, 0,
                       checked_mul(product_size, sizeof(uint64_t),
                                   "all-tower result memset"),
                       resources.streams[tower]),
                   "cudaMemsetAsync all-tower result");
    }

    for (uint32_t right_digit = 0; right_digit < max_right_digits; ++right_digit) {
        for (size_t tower = 0; tower < tower_count; ++tower) {
            if (right_digit >= right_digits[tower])
                continue;
            const uint64_t* right_tower =
                device_right_matrices + tower * right_size;
            double* right_panel =
                scratch.d_right_panels.get() + tower * right_size;
            launch_unsigned_digit_panel(
                right_tower, right_panel, right_size, right_digit,
                resources.streams[tower]);
        }
        for (size_t tower = 0; tower < tower_count; ++tower) {
            if (right_digit >= right_digits[tower])
                continue;
            double* right_panel =
                scratch.d_right_panels.get() + tower * right_size;
            double* product =
                scratch.d_products.get() + tower * product_size;
            uint64_t* result =
                device_results + tower * product_size;
            for (uint32_t left_digit = 0; left_digit < left_digits; ++left_digit) {
                gemm_row_major(
                    resources.handles[tower],
                    scratch.d_left_panels.get() +
                        static_cast<size_t>(left_digit) * left_size,
                    right_panel, product, left_rows, shared_dim, right_cols);
                const size_t weight_index =
                    static_cast<size_t>(left_digit) + right_digit;
                launch_accumulate_product(
                    product, result, product_size, reducers[tower].modulus,
                    digit_weights[tower][weight_index], weight_index == 0,
                    resources.streams[tower]);
            }
        }
    }
    resources.synchronize();
}

}  // namespace

bool is_enabled() {
    const char* env = std::getenv("HIPPO_CUDA_PPMM");
    if (env != nullptr && std::string(env) == "0")
        return false;

    int device_count = 0;
    const cudaError_t status = cudaGetDeviceCount(&device_count);
    if (status != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return device_count > 0;
}

bool force_all() {
    const char* env = std::getenv("HIPPO_CUDA_PPMM");
    return env != nullptr && (std::string(env) == "1" || std::string(env) == "force" ||
                              std::string(env) == "all");
}

const char* backend_name() {
    return "CUDA cuBLAS PP-MM";
}

void compute_ub_tower(
    const std::vector<uint64_t>& b_tower_matrix,
    const std::vector<int64_t>& encoded_u,
    const MontgomeryReducer& reducer,
    std::vector<uint64_t>& result,
    size_t plaintext_rows,
    size_t shared_dim,
    size_t ciphertext_cols) {
    compute_signed_times_unsigned(encoded_u, &b_tower_matrix, nullptr, reducer, &result, nullptr,
                                  plaintext_rows, shared_dim, ciphertext_cols);
}

void compute_ub_tower_to_device(
    const std::vector<uint64_t>& b_tower_matrix,
    const std::vector<int64_t>& encoded_u,
    const MontgomeryReducer& reducer,
    uint64_t* device_result,
    size_t plaintext_rows,
    size_t shared_dim,
    size_t ciphertext_cols) {
    if (device_result == nullptr)
        throw std::invalid_argument("device UB result pointer must not be null");
    compute_signed_times_unsigned(encoded_u, &b_tower_matrix, nullptr, reducer, nullptr, device_result,
                                  plaintext_rows, shared_dim, ciphertext_cols);
}

void compute_ub_tower_device_to_device(
    const uint64_t* device_b_tower_matrix,
    const std::vector<int64_t>& encoded_u,
    const MontgomeryReducer& reducer,
    uint64_t* device_result,
    size_t plaintext_rows,
    size_t shared_dim,
    size_t ciphertext_cols) {
    if (device_b_tower_matrix == nullptr)
        throw std::invalid_argument("device UB input pointer must not be null");
    if (device_result == nullptr)
        throw std::invalid_argument("device UB result pointer must not be null");
    compute_signed_times_unsigned(encoded_u, nullptr, device_b_tower_matrix, reducer,
                                  nullptr, device_result, plaintext_rows, shared_dim,
                                  ciphertext_cols);
}

void compute_ua_tower(
    const std::vector<uint64_t>& a_tower_matrix,
    const std::vector<int64_t>& encoded_u,
    const MontgomeryReducer& reducer,
    std::vector<uint64_t>& result,
    size_t plaintext_rows,
    size_t shared_dim,
    size_t poly_modulus_degree) {
    compute_signed_times_unsigned(encoded_u, &a_tower_matrix, nullptr, reducer, &result, nullptr,
                                  plaintext_rows, shared_dim, poly_modulus_degree);
}

void compute_ua_tower_to_device(
    const std::vector<uint64_t>& a_tower_matrix,
    const std::vector<int64_t>& encoded_u,
    const MontgomeryReducer& reducer,
    uint64_t* device_result,
    size_t plaintext_rows,
    size_t shared_dim,
    size_t poly_modulus_degree) {
    if (device_result == nullptr)
        throw std::invalid_argument("device UA result pointer must not be null");
    compute_signed_times_unsigned(encoded_u, &a_tower_matrix, nullptr, reducer, nullptr, device_result,
                                  plaintext_rows, shared_dim, poly_modulus_degree);
}

void compute_ua_tower_device_to_device(
    const uint64_t* device_a_tower_matrix,
    const std::vector<int64_t>& encoded_u,
    const MontgomeryReducer& reducer,
    uint64_t* device_result,
    size_t plaintext_rows,
    size_t shared_dim,
    size_t poly_modulus_degree) {
    if (device_a_tower_matrix == nullptr)
        throw std::invalid_argument("device UA input pointer must not be null");
    if (device_result == nullptr)
        throw std::invalid_argument("device UA result pointer must not be null");
    compute_signed_times_unsigned(encoded_u, nullptr, device_a_tower_matrix, reducer,
                                  nullptr, device_result, plaintext_rows, shared_dim,
                                  poly_modulus_degree);
}

void compute_ua_all_towers_device_to_device(
    const uint64_t* device_a_tower_matrices,
    const std::vector<int64_t>& encoded_u,
    const std::vector<MontgomeryReducer>& reducers,
    uint64_t* device_result_towers,
    size_t tower_count,
    size_t plaintext_rows,
    size_t shared_dim,
    size_t poly_modulus_degree) {
    if (device_a_tower_matrices == nullptr)
        throw std::invalid_argument("device UA all-towers input pointer must not be null");
    if (device_result_towers == nullptr)
        throw std::invalid_argument("device UA all-towers result pointer must not be null");
    compute_signed_times_unsigned_all_towers_device(
        encoded_u, device_a_tower_matrices, reducers, device_result_towers,
        tower_count, plaintext_rows, shared_dim, poly_modulus_degree);
}

void compute_right_multiply_tower(
    const std::vector<uint64_t>& left_tower_matrix,
    const std::vector<int64_t>& encoded_right,
    const MontgomeryReducer& reducer,
    std::vector<uint64_t>& result,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols) {
    compute_unsigned_times_signed(left_tower_matrix, encoded_right, reducer, result,
                                  left_rows, shared_dim, right_cols);
}

void compute_unsigned_matrix_product(
    const std::vector<uint64_t>& left_matrix,
    const std::vector<uint64_t>& right_matrix,
    const MontgomeryReducer& reducer,
    std::vector<uint64_t>& result,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols) {
    compute_unsigned_times_unsigned(left_matrix, right_matrix, reducer, result,
                                    left_rows, shared_dim, right_cols);
}

}  // namespace ckks_matrix::cuda_ppmm
