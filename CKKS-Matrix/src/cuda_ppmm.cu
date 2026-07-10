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

thread_local bool g_last_ua_used_fused = false;
thread_local bool g_last_ua_used_float32 = false;
thread_local bool g_last_ua_used_grouped_gemm = false;
thread_local uint32_t g_last_ua_digit_bits = 0;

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

size_t digit_count_for_bits(uint32_t bit_count, uint32_t digit_bits) {
    if (digit_bits == 0)
        throw std::invalid_argument("digit bits must be non-zero");
    return std::max<size_t>(
        1, (static_cast<size_t>(bit_count) + digit_bits - 1) /
               static_cast<size_t>(digit_bits));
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

size_t digit_count_for_signed_values(
    const std::vector<int64_t>& values,
    uint32_t digit_bits) {
    uint64_t max_magnitude = 0;
    for (int64_t value : values) {
        const uint64_t magnitude =
            value < 0 ? static_cast<uint64_t>(-(value + 1)) + 1
                      : static_cast<uint64_t>(value);
        max_magnitude = std::max(max_magnitude, magnitude);
    }

    size_t bits = 0;
    while (max_magnitude != 0) {
        ++bits;
        max_magnitude >>= 1;
    }
    return digit_count_for_bits(static_cast<uint32_t>(bits), digit_bits);
}

size_t left_digit_gemm_batch_size(size_t left_digits) {
    if (left_digits == 0)
        return 0;
    size_t requested = std::min<size_t>(2, left_digits);
    if (const char* env = std::getenv("CHAMELEON_CUDA_PPMM_LEFT_DIGIT_BATCH")) {
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(env, &end, 10);
        if (end != env) {
            requested = parsed == 0
                            ? left_digits
                            : static_cast<size_t>(parsed);
        }
    }
    requested = std::max<size_t>(requested, 1);
    return std::min(requested, left_digits);
}

size_t left_digit_gemm_batch_size_float32(size_t left_digits) {
    if (left_digits == 0)
        return 0;
    size_t requested = std::min<size_t>(4, left_digits);
    if (const char* env =
            std::getenv("CHAMELEON_CUDA_PPMM_UA_FLOAT32_LEFT_DIGIT_BATCH")) {
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(env, &end, 10);
        if (end != env) {
            requested =
                parsed == 0 ? left_digits : static_cast<size_t>(parsed);
        }
    }
    requested = std::max<size_t>(requested, 1);
    return std::min(requested, left_digits);
}

bool env_enabled(const char* name) {
    const char* env = std::getenv(name);
    if (env == nullptr)
        return false;
    const std::string value(env);
    return !(value == "0" || value == "false" || value == "off" ||
             value == "no");
}

bool env_enabled_or_default(const char* name, bool default_value) {
    const char* env = std::getenv(name);
    if (env == nullptr)
        return default_value;
    const std::string value(env);
    return !(value == "0" || value == "false" || value == "off" ||
             value == "no");
}

bool fused_ua_enabled() {
    return env_enabled("CHAMELEON_CUDA_PPMM_UA_FUSED");
}

bool float32_ua_enabled() {
    return env_enabled_or_default("CHAMELEON_CUDA_PPMM_UA_FLOAT32", true);
}

bool grouped_ua_gemm_enabled() {
    return env_enabled_or_default("CHAMELEON_CUDA_PPMM_UA_GROUPED_GEMM", false);
}

int fused_ua_version() {
    const char* env = std::getenv("CHAMELEON_CUDA_PPMM_UA_FUSED_VERSION");
    if (env == nullptr)
        return 1;
    char* end = nullptr;
    const long parsed = std::strtol(env, &end, 10);
    if (end == env)
        return 1;
    return static_cast<int>(parsed);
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

std::vector<uint64_t> build_digit_weights(
    const MontgomeryReducer& reducer,
    size_t count,
    uint64_t digit_base) {
    std::vector<uint64_t> weights(count, 1);
    if (count == 0)
        return weights;

    const uint64_t digit_base_mod = digit_base % reducer.modulus;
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

uint32_t ceil_log2_size(size_t value) {
    if (value <= 1)
        return 0;
    --value;
    uint32_t bits = 0;
    while (value != 0) {
        ++bits;
        value >>= 1;
    }
    return bits;
}

bool fp32_digit_bits_exact(uint32_t digit_bits, size_t shared_dim) {
    return 2 * digit_bits + ceil_log2_size(shared_dim) <= 24;
}

uint32_t choose_float32_digit_bits(size_t shared_dim) {
    if (const char* env = std::getenv("CHAMELEON_CUDA_PPMM_UA_DIGIT_BITS")) {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(env, &end, 10);
        if (end != env) {
            if (parsed < 6 || parsed > 8)
                throw std::invalid_argument(
                    "CHAMELEON_CUDA_PPMM_UA_DIGIT_BITS must be 6, 7, or 8");
            const uint32_t digit_bits = static_cast<uint32_t>(parsed);
            if (!fp32_digit_bits_exact(digit_bits, shared_dim)) {
                throw std::invalid_argument(
                    "CHAMELEON_CUDA_PPMM_UA_DIGIT_BITS is too large for exact "
                    "FP32 accumulation at this shared dimension");
            }
            return digit_bits;
        }
    }

    for (uint32_t digit_bits : {8U, 7U, 6U}) {
        if (fp32_digit_bits_exact(digit_bits, shared_dim))
            return digit_bits;
    }
    return 0;
}

__device__ uint64_t add_mod_device(uint64_t a, uint64_t b, uint64_t modulus) {
    const uint64_t sum = a + b;
    return (sum >= modulus || sum < a) ? sum - modulus : sum;
}

__device__ uint64_t signed_to_mod_device(long long value, uint64_t modulus) {
    if (value >= 0) {
        const uint64_t unsigned_value = static_cast<uint64_t>(value);
        return unsigned_value < modulus ? unsigned_value : unsigned_value % modulus;
    }

    const uint64_t magnitude = static_cast<uint64_t>(-(value + 1)) + 1;
    const uint64_t reduced = magnitude < modulus ? magnitude : magnitude % modulus;
    return reduced == 0 ? 0 : modulus - reduced;
}

__device__ uint64_t multiply_mod_device(uint64_t a, uint64_t b, uint64_t modulus) {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % modulus);
}

__device__ uint64_t montgomery_reduce_device(
    unsigned __int128 value,
    uint64_t modulus,
    uint64_t neg_inverse) {
    const uint64_t m = static_cast<uint64_t>(value) * neg_inverse;
    const auto t =
        (value + static_cast<unsigned __int128>(m) * modulus) >> 64;
    uint64_t reduced = static_cast<uint64_t>(t);
    if (reduced >= modulus)
        reduced -= modulus;
    return reduced;
}

__device__ uint64_t multiply_by_converted_scalar_device(
    uint64_t converted_scalar,
    uint64_t value,
    uint64_t modulus,
    uint64_t neg_inverse,
    bool montgomery) {
    if (!montgomery)
        return multiply_mod_device(converted_scalar, value, modulus);
    return montgomery_reduce_device(
        static_cast<unsigned __int128>(converted_scalar) * value,
        modulus, neg_inverse);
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

__global__ void accumulate_product_strided_kernel(
    const double* product,
    uint64_t* result,
    size_t rows,
    size_t cols,
    size_t result_col_stride,
    uint64_t modulus,
    uint64_t weight,
    bool unit_weight) {
    const size_t index =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t count = rows * cols;
    if (index >= count)
        return;

    const size_t row = index / cols;
    const size_t col = index - row * cols;
    const uint64_t residue = signed_to_mod_device(llround(product[index]), modulus);
    const uint64_t weighted =
        unit_weight ? residue : multiply_mod_device(weight, residue, modulus);
    const size_t output_index = row * result_col_stride + col;
    result[output_index] = add_mod_device(result[output_index], weighted, modulus);
}

__global__ void accumulate_product_float_kernel(
    const float* product,
    uint64_t* result,
    size_t count,
    uint64_t modulus,
    uint64_t weight,
    bool unit_weight) {
    const size_t index =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count)
        return;

    const uint64_t residue =
        signed_to_mod_device(llroundf(product[index]), modulus);
    const uint64_t weighted =
        unit_weight ? residue : multiply_mod_device(weight, residue, modulus);
    result[index] = add_mod_device(result[index], weighted, modulus);
}

__global__ void accumulate_product_float_strided_kernel(
    const float* product,
    uint64_t* result,
    size_t rows,
    size_t cols,
    size_t result_col_stride,
    uint64_t modulus,
    uint64_t weight,
    bool unit_weight) {
    const size_t index =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t count = rows * cols;
    if (index >= count)
        return;

    const size_t row = index / cols;
    const size_t col = index - row * cols;
    const uint64_t residue =
        signed_to_mod_device(llroundf(product[index]), modulus);
    const uint64_t weighted =
        unit_weight ? residue : multiply_mod_device(weight, residue, modulus);
    const size_t output_index = row * result_col_stride + col;
    result[output_index] = add_mod_device(result[output_index], weighted, modulus);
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
    DeviceBuffer<int64_t> d_left_values;
    DeviceBuffer<double> d_left_panels;
    DeviceBuffer<double> d_right_panels;
    DeviceBuffer<double> d_products;
    DeviceBuffer<float> d_left_panels_f32;
    DeviceBuffer<float> d_right_panels_f32;
    DeviceBuffer<float> d_products_f32;
    DeviceBuffer<uint64_t> d_moduli;
    DeviceBuffer<uint64_t> d_neg_inverses;
    DeviceBuffer<uint64_t> d_digit_weights;
    DeviceBuffer<uint32_t> d_right_digits;
    DeviceBuffer<uint32_t> d_montgomery_flags;
    size_t product_digit_batch = 0;
};

SignedTimesUnsignedAllTowersScratch& signed_times_unsigned_all_towers_scratch() {
    thread_local SignedTimesUnsignedAllTowersScratch scratch;
    return scratch;
}

struct SignedMatrixDeviceCacheImpl {
    DeviceBuffer<int64_t> d_left;
    DeviceBuffer<double> d_left_panels;
    DeviceBuffer<float> d_left_panels_f32;
    const std::vector<int64_t>* d_left_source = nullptr;
    uint64_t d_left_source_version = 0;
    size_t d_left_size = 0;
    const std::vector<int64_t>* f32_source = nullptr;
    uint64_t f32_source_version = 0;
    size_t f32_left_size = 0;
    size_t f32_left_digits = 0;
    uint32_t f32_digit_bits = 0;
};

SignedMatrixDeviceCacheImpl& signed_matrix_device_cache_impl(
    SignedMatrixDeviceCache& cache) {
    if (!cache.impl) {
        cache.impl = std::make_shared<SignedMatrixDeviceCacheImpl>();
    }
    return *std::static_pointer_cast<SignedMatrixDeviceCacheImpl>(cache.impl);
}

bool signed_matrix_device_cache_valid(
    const SignedMatrixDeviceCache& cache,
    const std::vector<int64_t>& left_matrix,
    uint64_t source_version,
    size_t left_size,
    size_t left_digits) {
    return cache.impl &&
           cache.source == &left_matrix &&
           cache.source_version == source_version &&
           cache.left_size == left_size &&
           cache.left_digits == left_digits;
}

bool signed_matrix_device_cache_valid_float32(
    const SignedMatrixDeviceCache& cache,
    const std::vector<int64_t>& left_matrix,
    uint64_t source_version,
    size_t left_size,
    size_t left_digits,
    uint32_t digit_bits) {
    if (!cache.impl)
        return false;
    const auto& impl =
        *std::static_pointer_cast<SignedMatrixDeviceCacheImpl>(cache.impl);
    return impl.f32_source == &left_matrix &&
           impl.f32_source_version == source_version &&
           impl.f32_left_size == left_size &&
           impl.f32_left_digits == left_digits &&
           impl.f32_digit_bits == digit_bits;
}

bool signed_left_device_cache_valid(
    const SignedMatrixDeviceCacheImpl& impl,
    const std::vector<int64_t>& left_matrix,
    uint64_t source_version,
    size_t left_size) {
    return impl.d_left_source == &left_matrix &&
           impl.d_left_source_version == source_version &&
           impl.d_left_size == left_size;
}

void ensure_signed_left_device_uploaded(
    DeviceBuffer<int64_t>& d_left,
    SignedMatrixDeviceCacheImpl* impl,
    const std::vector<int64_t>& left_matrix,
    uint64_t source_version,
    size_t left_size,
    const char* copy_label) {
    if (impl != nullptr &&
        signed_left_device_cache_valid(
            *impl, left_matrix, source_version, left_size)) {
        return;
    }
    d_left.ensure(left_size);
    check_cuda(cudaMemcpy(
                   d_left.get(), left_matrix.data(),
                   checked_mul(left_size, sizeof(int64_t), copy_label),
                   cudaMemcpyHostToDevice),
               "cudaMemcpy signed left");
    if (impl != nullptr) {
        impl->d_left_source = &left_matrix;
        impl->d_left_source_version = source_version;
        impl->d_left_size = left_size;
    }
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

__global__ void build_unsigned_digit_panel_float_kernel(
    const uint64_t* src,
    float* dst,
    size_t count,
    uint32_t digit,
    uint32_t digit_bits,
    uint64_t mask) {
    const size_t index =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    const uint32_t shift = digit_bits * digit;
    const uint64_t value = shift >= 64 ? 0 : ((src[index] >> shift) & mask);
    dst[index] = static_cast<float>(value);
}

__global__ void build_signed_digit_panel_float_kernel(
    const int64_t* src,
    float* dst,
    size_t count,
    uint32_t digit,
    uint32_t digit_bits,
    uint64_t mask) {
    const size_t index =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    const int64_t value = src[index];
    const bool negative = value < 0;
    const uint64_t magnitude =
        negative ? static_cast<uint64_t>(-(value + 1)) + 1
                 : static_cast<uint64_t>(value);
    const uint32_t shift = digit_bits * digit;
    const uint64_t raw_digit = shift >= 64 ? 0 : ((magnitude >> shift) & mask);
    const float digit_value = static_cast<float>(raw_digit);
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

void launch_unsigned_digit_panel_float32(
    const uint64_t* src,
    float* dst,
    size_t count,
    uint32_t digit,
    uint32_t digit_bits,
    cudaStream_t stream = nullptr) {
    constexpr int block_size = 256;
    const int grid_size = static_cast<int>((count + block_size - 1) / block_size);
    const uint64_t mask = (1ULL << digit_bits) - 1ULL;
    build_unsigned_digit_panel_float_kernel<<<grid_size, block_size, 0, stream>>>(
        src, dst, count, digit, digit_bits, mask);
    check_cuda(cudaGetLastError(), "build_unsigned_digit_panel_float_kernel");
}

void launch_signed_digit_panel_float32(
    const int64_t* src,
    float* dst,
    size_t count,
    uint32_t digit,
    uint32_t digit_bits,
    cudaStream_t stream = nullptr) {
    constexpr int block_size = 256;
    const int grid_size = static_cast<int>((count + block_size - 1) / block_size);
    const uint64_t mask = (1ULL << digit_bits) - 1ULL;
    build_signed_digit_panel_float_kernel<<<grid_size, block_size, 0, stream>>>(
        src, dst, count, digit, digit_bits, mask);
    check_cuda(cudaGetLastError(), "build_signed_digit_panel_float_kernel");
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

void launch_accumulate_product_strided(
    const double* product,
    uint64_t* result,
    size_t rows,
    size_t cols,
    size_t result_col_stride,
    uint64_t modulus,
    uint64_t weight,
    bool unit_weight,
    cudaStream_t stream = nullptr) {
    constexpr int block_size = 256;
    const size_t count = checked_mul(rows, cols, "strided product entries");
    const int grid_size =
        static_cast<int>((count + block_size - 1) / block_size);
    accumulate_product_strided_kernel<<<grid_size, block_size, 0, stream>>>(
        product, result, rows, cols, result_col_stride, modulus, weight,
        unit_weight);
    check_cuda(cudaGetLastError(), "accumulate_product_strided_kernel");
}

void launch_accumulate_product_float32(
    const float* product,
    uint64_t* result,
    size_t count,
    uint64_t modulus,
    uint64_t weight,
    bool unit_weight,
    cudaStream_t stream = nullptr) {
    constexpr int block_size = 256;
    const int grid_size = static_cast<int>((count + block_size - 1) / block_size);
    accumulate_product_float_kernel<<<grid_size, block_size, 0, stream>>>(
        product, result, count, modulus, weight, unit_weight);
    check_cuda(cudaGetLastError(), "accumulate_product_float_kernel");
}

void launch_accumulate_product_float32_strided(
    const float* product,
    uint64_t* result,
    size_t rows,
    size_t cols,
    size_t result_col_stride,
    uint64_t modulus,
    uint64_t weight,
    bool unit_weight,
    cudaStream_t stream = nullptr) {
    constexpr int block_size = 256;
    const size_t count = checked_mul(rows, cols, "strided product entries");
    const int grid_size =
        static_cast<int>((count + block_size - 1) / block_size);
    accumulate_product_float_strided_kernel<<<grid_size, block_size, 0, stream>>>(
        product, result, rows, cols, result_col_stride, modulus, weight,
        unit_weight);
    check_cuda(cudaGetLastError(), "accumulate_product_float_strided_kernel");
}

constexpr int kUaTileRows = 8;
constexpr int kUaTileCols = 16;
constexpr int kUaTileK = 32;
constexpr int kMaxFusedDigits = 4;
constexpr int kUaV2KGroup = 4;
constexpr int kUaV2ColsPerWarp = 4;
constexpr int kUaV2RowsPerWarp = 2;
constexpr int kUaV2WarpsPerBlock = 4;
constexpr int kUaV2BlockThreads = 32 * kUaV2WarpsPerBlock;
constexpr int kUaV2TileRows = kUaV2RowsPerWarp * kUaV2WarpsPerBlock;
constexpr int kUaV2TileCols = kUaV2ColsPerWarp;
constexpr int kUaV3KGroup = 8;
constexpr int kUaV3ColsPerWarp = 4;
constexpr int kUaV3WarpsPerBlock = 8;
constexpr int kUaV3BlockThreads = 32 * kUaV3WarpsPerBlock;
constexpr int kUaV3TileRows = kUaV3WarpsPerBlock;
constexpr int kUaV3TileCols = kUaV3ColsPerWarp;

__global__ void fused_ua_rns_tiled_kernel(
    const int64_t* left,
    const uint64_t* right_towers,
    uint64_t* result_towers,
    const uint64_t* moduli,
    const uint64_t* neg_inverses,
    const uint64_t* digit_weights,
    const uint32_t* right_digits,
    const uint32_t* montgomery_flags,
    uint32_t left_digits,
    uint32_t max_weight_count,
    size_t tower_count,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols,
    size_t right_row_stride,
    size_t result_col_stride,
    size_t right_tower_stride,
    size_t result_tower_stride) {
    const size_t tower = static_cast<size_t>(blockIdx.z);
    if (tower >= tower_count)
        return;

    const int local_col = static_cast<int>(threadIdx.x);
    const int local_row = static_cast<int>(threadIdx.y);
    const size_t row =
        static_cast<size_t>(blockIdx.y) * kUaTileRows + local_row;
    const size_t col =
        static_cast<size_t>(blockIdx.x) * kUaTileCols + local_col;

    __shared__ int64_t left_tile[kUaTileRows][kUaTileK];
    __shared__ uint64_t right_tile[kUaTileK][kUaTileCols];

    int64_t digit_sums[kMaxFusedDigits][kMaxFusedDigits];
    #pragma unroll
    for (int i = 0; i < kMaxFusedDigits; ++i) {
        #pragma unroll
        for (int j = 0; j < kMaxFusedDigits; ++j) {
            digit_sums[i][j] = 0;
        }
    }

    const uint32_t tower_right_digits = right_digits[tower];
    const uint64_t* right_base = right_towers + tower * right_tower_stride;
    for (size_t k_base = 0; k_base < shared_dim; k_base += kUaTileK) {
        const size_t remaining = shared_dim - k_base;
        const int active_k =
            static_cast<int>(remaining < kUaTileK ? remaining : kUaTileK);
        const int linear_thread =
            local_row * kUaTileCols + local_col;
        for (int index = linear_thread;
             index < kUaTileRows * kUaTileK;
             index += kUaTileRows * kUaTileCols) {
            const int tile_row = index / kUaTileK;
            const int tile_k = index - tile_row * kUaTileK;
            const size_t global_row =
                static_cast<size_t>(blockIdx.y) * kUaTileRows + tile_row;
            const size_t global_k = k_base + tile_k;
            left_tile[tile_row][tile_k] =
                (global_row < left_rows && tile_k < active_k)
                    ? left[global_row * shared_dim + global_k]
                    : 0;
        }
        for (int index = linear_thread;
             index < kUaTileK * kUaTileCols;
             index += kUaTileRows * kUaTileCols) {
            const int tile_k = index / kUaTileCols;
            const int tile_col = index - tile_k * kUaTileCols;
            const size_t global_k = k_base + tile_k;
            const size_t global_col =
                static_cast<size_t>(blockIdx.x) * kUaTileCols + tile_col;
            right_tile[tile_k][tile_col] =
                (tile_k < active_k && global_col < right_cols)
                    ? right_base[global_k * right_row_stride + global_col]
                    : 0;
        }
        __syncthreads();

        if (row < left_rows && col < right_cols) {
            for (int tile_k = 0; tile_k < active_k; ++tile_k) {
                const int64_t signed_left = left_tile[local_row][tile_k];
                const bool negative = signed_left < 0;
                const uint64_t left_abs =
                    negative
                        ? static_cast<uint64_t>(-(signed_left + 1)) + 1
                        : static_cast<uint64_t>(signed_left);
                const uint64_t right_value = right_tile[tile_k][local_col];
                #pragma unroll
                for (int left_digit = 0; left_digit < kMaxFusedDigits;
                     ++left_digit) {
                    if (static_cast<uint32_t>(left_digit) >= left_digits)
                        continue;
                    const uint64_t left_part =
                        (left_abs >> (kDigitBits * left_digit)) &
                        (kDigitBase - 1);
                    if (left_part == 0)
                        continue;
                    const int64_t signed_left_part =
                        negative ? -static_cast<int64_t>(left_part)
                                 : static_cast<int64_t>(left_part);
                    #pragma unroll
                    for (int right_digit = 0;
                         right_digit < kMaxFusedDigits; ++right_digit) {
                        if (static_cast<uint32_t>(right_digit) >=
                            tower_right_digits)
                            continue;
                        const uint64_t right_part =
                            (right_value >> (kDigitBits * right_digit)) &
                            (kDigitBase - 1);
                        digit_sums[left_digit][right_digit] +=
                            signed_left_part *
                            static_cast<int64_t>(right_part);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row >= left_rows || col >= right_cols)
        return;

    const uint64_t modulus = moduli[tower];
    const uint64_t neg_inverse = neg_inverses[tower];
    const bool montgomery = montgomery_flags[tower] != 0;
    uint64_t acc = 0;
    #pragma unroll
    for (int left_digit = 0; left_digit < kMaxFusedDigits; ++left_digit) {
        if (static_cast<uint32_t>(left_digit) >= left_digits)
            continue;
        #pragma unroll
        for (int right_digit = 0; right_digit < kMaxFusedDigits;
             ++right_digit) {
            if (static_cast<uint32_t>(right_digit) >= tower_right_digits)
                continue;
            const int64_t sum = digit_sums[left_digit][right_digit];
            if (sum == 0)
                continue;
            const size_t weight_index =
                static_cast<size_t>(left_digit + right_digit);
            const uint64_t residue = signed_to_mod_device(sum, modulus);
            const uint64_t weighted =
                weight_index == 0
                    ? residue
                    : multiply_by_converted_scalar_device(
                          digit_weights[tower * max_weight_count +
                                        weight_index],
                          residue, modulus, neg_inverse, montgomery);
            acc = add_mod_device(acc, weighted, modulus);
        }
    }

    result_towers[tower * result_tower_stride +
                  row * result_col_stride + col] = acc;
}

__device__ long long warp_group_sum_i64(long long value) {
    #pragma unroll
    for (int offset = kUaV2KGroup / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(
            0xffffffffU, value, offset, kUaV2KGroup);
    }
    return value;
}

template <int KGroup>
__device__ long long warp_group_sum_i64_width(long long value) {
    #pragma unroll
    for (int offset = KGroup / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffU, value, offset, KGroup);
    }
    return value;
}

__global__ void fused_ua_rns_kparallel_kernel(
    const int64_t* left,
    const uint64_t* right_towers,
    uint64_t* result_towers,
    const uint64_t* moduli,
    const uint64_t* neg_inverses,
    const uint64_t* digit_weights,
    const uint32_t* right_digits,
    const uint32_t* montgomery_flags,
    uint32_t left_digits,
    uint32_t max_weight_count,
    size_t tower_count,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols,
    size_t right_row_stride,
    size_t result_col_stride,
    size_t right_tower_stride,
    size_t result_tower_stride) {
    const size_t tower = static_cast<size_t>(blockIdx.z);
    if (tower >= tower_count)
        return;

    const int thread = static_cast<int>(threadIdx.x);
    const int warp = thread >> 5;
    const int lane = thread & 31;
    const int output_in_warp = lane / kUaV2KGroup;
    const int group_lane = lane - output_in_warp * kUaV2KGroup;
    const int local_row =
        warp * kUaV2RowsPerWarp + output_in_warp / kUaV2ColsPerWarp;
    const int local_col = output_in_warp - 
                          (output_in_warp / kUaV2ColsPerWarp) *
                              kUaV2ColsPerWarp;
    const size_t row =
        static_cast<size_t>(blockIdx.y) * kUaV2TileRows + local_row;
    const size_t col =
        static_cast<size_t>(blockIdx.x) * kUaV2TileCols + local_col;

    long long digit_sums[kMaxFusedDigits][kMaxFusedDigits];
    #pragma unroll
    for (int i = 0; i < kMaxFusedDigits; ++i) {
        #pragma unroll
        for (int j = 0; j < kMaxFusedDigits; ++j) {
            digit_sums[i][j] = 0;
        }
    }

    const uint32_t tower_right_digits = right_digits[tower];
    const uint64_t* right_base = right_towers + tower * right_tower_stride;
    if (row < left_rows && col < right_cols) {
        for (size_t k = static_cast<size_t>(group_lane);
             k < shared_dim; k += kUaV2KGroup) {
            const int64_t signed_left = left[row * shared_dim + k];
            const bool negative = signed_left < 0;
            const uint64_t left_abs =
                negative
                    ? static_cast<uint64_t>(-(signed_left + 1)) + 1
                    : static_cast<uint64_t>(signed_left);
            const uint64_t right_value =
                right_base[k * right_row_stride + col];
            #pragma unroll
            for (int left_digit = 0; left_digit < kMaxFusedDigits;
                 ++left_digit) {
                if (static_cast<uint32_t>(left_digit) >= left_digits)
                    continue;
                const uint64_t left_part =
                    (left_abs >> (kDigitBits * left_digit)) &
                    (kDigitBase - 1);
                if (left_part == 0)
                    continue;
                const long long signed_left_part =
                    negative ? -static_cast<long long>(left_part)
                             : static_cast<long long>(left_part);
                #pragma unroll
                for (int right_digit = 0; right_digit < kMaxFusedDigits;
                     ++right_digit) {
                    if (static_cast<uint32_t>(right_digit) >=
                        tower_right_digits)
                        continue;
                    const uint64_t right_part =
                        (right_value >> (kDigitBits * right_digit)) &
                        (kDigitBase - 1);
                    digit_sums[left_digit][right_digit] +=
                        signed_left_part *
                        static_cast<long long>(right_part);
                }
            }
        }
    }

    const bool writer =
        group_lane == 0 && row < left_rows && col < right_cols;
    const uint64_t modulus = moduli[tower];
    const uint64_t neg_inverse = neg_inverses[tower];
    const bool montgomery = montgomery_flags[tower] != 0;
    uint64_t acc = 0;
    #pragma unroll
    for (int left_digit = 0; left_digit < kMaxFusedDigits; ++left_digit) {
        if (static_cast<uint32_t>(left_digit) >= left_digits)
            continue;
        #pragma unroll
        for (int right_digit = 0; right_digit < kMaxFusedDigits;
             ++right_digit) {
            if (static_cast<uint32_t>(right_digit) >= tower_right_digits)
                continue;
            const long long sum =
                warp_group_sum_i64(digit_sums[left_digit][right_digit]);
            if (!writer || sum == 0)
                continue;
            const size_t weight_index =
                static_cast<size_t>(left_digit + right_digit);
            const uint64_t residue = signed_to_mod_device(sum, modulus);
            const uint64_t weighted =
                weight_index == 0
                    ? residue
                    : multiply_by_converted_scalar_device(
                          digit_weights[tower * max_weight_count +
                                        weight_index],
                          residue, modulus, neg_inverse, montgomery);
            acc = add_mod_device(acc, weighted, modulus);
        }
    }

    if (writer) {
        result_towers[tower * result_tower_stride +
                      row * result_col_stride + col] = acc;
    }
}

__global__ void fused_ua_rns_warp_kparallel_v3_kernel(
    const int64_t* left,
    const uint64_t* right_towers,
    uint64_t* result_towers,
    const uint64_t* moduli,
    const uint64_t* neg_inverses,
    const uint64_t* digit_weights,
    const uint32_t* right_digits,
    const uint32_t* montgomery_flags,
    uint32_t left_digits,
    uint32_t max_weight_count,
    size_t tower_count,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols,
    size_t right_row_stride,
    size_t result_col_stride,
    size_t right_tower_stride,
    size_t result_tower_stride) {
    const size_t tower = static_cast<size_t>(blockIdx.z);
    if (tower >= tower_count)
        return;

    const int thread = static_cast<int>(threadIdx.x);
    const int warp = thread >> 5;
    const int lane = thread & 31;
    const int output_in_warp = lane / kUaV3KGroup;
    const int group_lane = lane - output_in_warp * kUaV3KGroup;
    const int local_row = warp;
    const int local_col = output_in_warp;
    const size_t row =
        static_cast<size_t>(blockIdx.y) * kUaV3TileRows + local_row;
    const size_t col =
        static_cast<size_t>(blockIdx.x) * kUaV3TileCols + local_col;

    long long digit_sums[kMaxFusedDigits][kMaxFusedDigits];
    #pragma unroll
    for (int i = 0; i < kMaxFusedDigits; ++i) {
        #pragma unroll
        for (int j = 0; j < kMaxFusedDigits; ++j) {
            digit_sums[i][j] = 0;
        }
    }

    const uint32_t tower_right_digits = right_digits[tower];
    const uint64_t* right_base = right_towers + tower * right_tower_stride;
    if (row < left_rows && col < right_cols) {
        for (size_t k = static_cast<size_t>(group_lane);
             k < shared_dim; k += kUaV3KGroup) {
            const int64_t signed_left = left[row * shared_dim + k];
            const bool negative = signed_left < 0;
            const uint64_t left_abs =
                negative
                    ? static_cast<uint64_t>(-(signed_left + 1)) + 1
                    : static_cast<uint64_t>(signed_left);
            const uint64_t right_value =
                right_base[k * right_row_stride + col];
            #pragma unroll
            for (int left_digit = 0; left_digit < kMaxFusedDigits;
                 ++left_digit) {
                if (static_cast<uint32_t>(left_digit) >= left_digits)
                    continue;
                const uint64_t left_part =
                    (left_abs >> (kDigitBits * left_digit)) &
                    (kDigitBase - 1);
                if (left_part == 0)
                    continue;
                const long long signed_left_part =
                    negative ? -static_cast<long long>(left_part)
                             : static_cast<long long>(left_part);
                #pragma unroll
                for (int right_digit = 0; right_digit < kMaxFusedDigits;
                     ++right_digit) {
                    if (static_cast<uint32_t>(right_digit) >=
                        tower_right_digits)
                        continue;
                    const uint64_t right_part =
                        (right_value >> (kDigitBits * right_digit)) &
                        (kDigitBase - 1);
                    digit_sums[left_digit][right_digit] +=
                        signed_left_part *
                        static_cast<long long>(right_part);
                }
            }
        }
    }

    const bool writer =
        group_lane == 0 && row < left_rows && col < right_cols;
    const uint64_t modulus = moduli[tower];
    const uint64_t neg_inverse = neg_inverses[tower];
    const bool montgomery = montgomery_flags[tower] != 0;
    uint64_t acc = 0;
    #pragma unroll
    for (int left_digit = 0; left_digit < kMaxFusedDigits; ++left_digit) {
        if (static_cast<uint32_t>(left_digit) >= left_digits)
            continue;
        #pragma unroll
        for (int right_digit = 0; right_digit < kMaxFusedDigits;
             ++right_digit) {
            if (static_cast<uint32_t>(right_digit) >= tower_right_digits)
                continue;
            const long long sum =
                warp_group_sum_i64_width<kUaV3KGroup>(
                    digit_sums[left_digit][right_digit]);
            if (!writer || sum == 0)
                continue;
            const size_t weight_index =
                static_cast<size_t>(left_digit + right_digit);
            const uint64_t residue = signed_to_mod_device(sum, modulus);
            const uint64_t weighted =
                weight_index == 0
                    ? residue
                    : multiply_by_converted_scalar_device(
                          digit_weights[tower * max_weight_count +
                                        weight_index],
                          residue, modulus, neg_inverse, montgomery);
            acc = add_mod_device(acc, weighted, modulus);
        }
    }

    if (writer) {
        result_towers[tower * result_tower_stride +
                      row * result_col_stride + col] = acc;
    }
}

bool try_compute_ua_all_towers_fused_device_to_device(
    const uint64_t* device_a_tower_matrices,
    const std::vector<int64_t>& encoded_u,
    const std::vector<MontgomeryReducer>& reducers,
    uint64_t* device_result_towers,
    size_t tower_count,
    size_t left_rows,
    size_t shared_dim,
    size_t active_cols,
    size_t poly_modulus_degree) {
    if (!fused_ua_enabled())
        return false;
    if (device_a_tower_matrices == nullptr || device_result_towers == nullptr)
        return false;
    if (tower_count == 0 || reducers.size() < tower_count ||
        active_cols == 0 || active_cols > poly_modulus_degree)
        return false;
    if (encoded_u.size() != checked_mul(left_rows, shared_dim, "UA fused left"))
        throw std::invalid_argument("UA fused left matrix dimensions do not match");

    const size_t left_digits = digit_count_for_signed_values(encoded_u);
    if (left_digits == 0 || left_digits > kMaxFusedDigits)
        return false;

    std::vector<uint32_t> right_digits(tower_count, 0);
    std::vector<uint64_t> moduli(tower_count, 0);
    std::vector<uint64_t> neg_inverses(tower_count, 0);
    std::vector<uint32_t> montgomery_flags(tower_count, 0);
    size_t max_right_digits = 0;
    for (size_t tower = 0; tower < tower_count; ++tower) {
        if (reducers[tower].modulus == 0)
            throw std::invalid_argument("UA fused modulus must be non-zero");
        moduli[tower] = reducers[tower].modulus;
        neg_inverses[tower] = reducers[tower].neg_inverse;
        montgomery_flags[tower] = reducers[tower].montgomery ? 1U : 0U;
        right_digits[tower] =
            static_cast<uint32_t>(digit_count_for_bits(
                modulus_bit_count(reducers[tower].modulus)));
        if (right_digits[tower] > kMaxFusedDigits)
            return false;
        max_right_digits = std::max<size_t>(max_right_digits, right_digits[tower]);
    }
    const size_t max_weight_count = left_digits + max_right_digits - 1;
    std::vector<uint64_t> flat_digit_weights(
        checked_mul(tower_count, max_weight_count, "UA fused digit weights"),
        1);
    for (size_t tower = 0; tower < tower_count; ++tower) {
        const std::vector<uint64_t> weights =
            build_digit_weights(reducers[tower], max_weight_count);
        for (size_t index = 0; index < weights.size(); ++index) {
            flat_digit_weights[tower * max_weight_count + index] =
                reducers[tower].montgomery
                    ? reducers[tower].convert_scalar(weights[index])
                    : weights[index] % reducers[tower].modulus;
        }
    }

    auto& scratch = signed_times_unsigned_all_towers_scratch();
    scratch.d_left_values.ensure(encoded_u.size());
    scratch.d_moduli.ensure(tower_count);
    scratch.d_neg_inverses.ensure(tower_count);
    scratch.d_right_digits.ensure(tower_count);
    scratch.d_montgomery_flags.ensure(tower_count);
    scratch.d_digit_weights.ensure(flat_digit_weights.size());

    check_cuda(cudaMemcpy(
                   scratch.d_left_values.get(), encoded_u.data(),
                   checked_mul(encoded_u.size(), sizeof(int64_t),
                               "UA fused left upload"),
                   cudaMemcpyHostToDevice),
               "cudaMemcpy UA fused left");
    check_cuda(cudaMemcpy(
                   scratch.d_moduli.get(), moduli.data(),
                   checked_mul(moduli.size(), sizeof(uint64_t),
                               "UA fused moduli upload"),
                   cudaMemcpyHostToDevice),
               "cudaMemcpy UA fused moduli");
    check_cuda(cudaMemcpy(
                   scratch.d_neg_inverses.get(), neg_inverses.data(),
                   checked_mul(neg_inverses.size(), sizeof(uint64_t),
                               "UA fused Montgomery inverse upload"),
                   cudaMemcpyHostToDevice),
               "cudaMemcpy UA fused Montgomery inverses");
    check_cuda(cudaMemcpy(
                   scratch.d_right_digits.get(), right_digits.data(),
                   checked_mul(right_digits.size(), sizeof(uint32_t),
                               "UA fused right digit upload"),
                   cudaMemcpyHostToDevice),
               "cudaMemcpy UA fused right digits");
    check_cuda(cudaMemcpy(
                   scratch.d_montgomery_flags.get(), montgomery_flags.data(),
                   checked_mul(montgomery_flags.size(), sizeof(uint32_t),
                               "UA fused Montgomery flags upload"),
                   cudaMemcpyHostToDevice),
               "cudaMemcpy UA fused Montgomery flags");
    check_cuda(cudaMemcpy(
                   scratch.d_digit_weights.get(), flat_digit_weights.data(),
                   checked_mul(flat_digit_weights.size(), sizeof(uint64_t),
                               "UA fused digit weights upload"),
                   cudaMemcpyHostToDevice),
               "cudaMemcpy UA fused digit weights");

    const size_t right_tower_stride =
        checked_mul(shared_dim, poly_modulus_degree,
                    "UA fused right tower stride");
    const size_t result_tower_stride =
        checked_mul(left_rows, poly_modulus_degree,
                    "UA fused result tower stride");
    check_cuda(cudaMemset(
                   device_result_towers, 0,
                   checked_mul(
                       checked_mul(tower_count, result_tower_stride,
                                   "UA fused result words"),
                       sizeof(uint64_t), "UA fused result bytes")),
               "cudaMemset UA fused results");

    const int ua_version = fused_ua_version();
    if (ua_version == 3 && shared_dim >= 1024) {
        const dim3 block(kUaV3BlockThreads);
        const dim3 grid(
            static_cast<unsigned int>((active_cols + kUaV3TileCols - 1) /
                                      kUaV3TileCols),
            static_cast<unsigned int>((left_rows + kUaV3TileRows - 1) /
                                      kUaV3TileRows),
            static_cast<unsigned int>(tower_count));
        fused_ua_rns_warp_kparallel_v3_kernel<<<grid, block>>>(
            scratch.d_left_values.get(), device_a_tower_matrices,
            device_result_towers, scratch.d_moduli.get(),
            scratch.d_neg_inverses.get(), scratch.d_digit_weights.get(),
            scratch.d_right_digits.get(), scratch.d_montgomery_flags.get(),
            static_cast<uint32_t>(left_digits),
            static_cast<uint32_t>(max_weight_count), tower_count, left_rows,
            shared_dim, active_cols, poly_modulus_degree,
            poly_modulus_degree, right_tower_stride, result_tower_stride);
        check_cuda(cudaGetLastError(),
                   "fused_ua_rns_warp_kparallel_v3_kernel");
    } else if (ua_version == 2) {
        const dim3 block(kUaV2BlockThreads);
        const dim3 grid(
            static_cast<unsigned int>((active_cols + kUaV2TileCols - 1) /
                                      kUaV2TileCols),
            static_cast<unsigned int>((left_rows + kUaV2TileRows - 1) /
                                      kUaV2TileRows),
            static_cast<unsigned int>(tower_count));
        fused_ua_rns_kparallel_kernel<<<grid, block>>>(
            scratch.d_left_values.get(), device_a_tower_matrices,
            device_result_towers, scratch.d_moduli.get(),
            scratch.d_neg_inverses.get(), scratch.d_digit_weights.get(),
            scratch.d_right_digits.get(), scratch.d_montgomery_flags.get(),
            static_cast<uint32_t>(left_digits),
            static_cast<uint32_t>(max_weight_count), tower_count, left_rows,
            shared_dim, active_cols, poly_modulus_degree,
            poly_modulus_degree, right_tower_stride, result_tower_stride);
        check_cuda(cudaGetLastError(), "fused_ua_rns_kparallel_kernel");
    } else {
        const dim3 block(kUaTileCols, kUaTileRows);
        const dim3 grid(
            static_cast<unsigned int>((active_cols + kUaTileCols - 1) /
                                      kUaTileCols),
            static_cast<unsigned int>((left_rows + kUaTileRows - 1) /
                                      kUaTileRows),
            static_cast<unsigned int>(tower_count));
        fused_ua_rns_tiled_kernel<<<grid, block>>>(
            scratch.d_left_values.get(), device_a_tower_matrices,
            device_result_towers, scratch.d_moduli.get(),
            scratch.d_neg_inverses.get(), scratch.d_digit_weights.get(),
            scratch.d_right_digits.get(), scratch.d_montgomery_flags.get(),
            static_cast<uint32_t>(left_digits),
            static_cast<uint32_t>(max_weight_count), tower_count, left_rows,
            shared_dim, active_cols, poly_modulus_degree,
            poly_modulus_degree, right_tower_stride, result_tower_stride);
        check_cuda(cudaGetLastError(), "fused_ua_rns_tiled_kernel");
    }
    check_cuda(cudaDeviceSynchronize(), "fused UA synchronize");
    return true;
}

void gemm_row_major_strided_right(
    cublasHandle_t handle,
    const double* left,
    const double* right,
    double* product,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols,
    size_t right_row_stride) {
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
                     to_cublas_int(right_row_stride),
                     left,
                     to_cublas_int(shared_dim),
                     &beta,
                     product,
                     to_cublas_int(right_cols)),
                 "cublasDgemm");
}

void gemm_row_major_strided_right_float32(
    cublasHandle_t handle,
    const float* left,
    const float* right,
    float* product,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols,
    size_t right_row_stride) {
    const float alpha = 1.0F;
    const float beta = 0.0F;

    check_cublas(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH),
                 "cublasSetMathMode CUBLAS_PEDANTIC_MATH");
    // Row-major C = A * B is column-major C^T = B^T * A^T.
    check_cublas(cublasGemmEx(
                     handle,
                     CUBLAS_OP_N,
                     CUBLAS_OP_N,
                     to_cublas_int(right_cols),
                     to_cublas_int(left_rows),
                     to_cublas_int(shared_dim),
                     &alpha,
                     right,
                     CUDA_R_32F,
                     to_cublas_int(right_row_stride),
                     left,
                     CUDA_R_32F,
                     to_cublas_int(shared_dim),
                     &beta,
                     product,
                     CUDA_R_32F,
                     to_cublas_int(right_cols),
                     CUBLAS_COMPUTE_32F_PEDANTIC,
                     CUBLAS_GEMM_DEFAULT),
                 "cublasGemmEx FP32 pedantic");
}

void gemm_row_major_strided_right_float32_batched(
    cublasHandle_t handle,
    const float* left,
    const float* right,
    float* product,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols,
    size_t right_row_stride,
    size_t right_batch_stride,
    size_t product_batch_stride,
    size_t batch_count) {
    if (batch_count == 0)
        return;

    const float alpha = 1.0F;
    const float beta = 0.0F;

    check_cublas(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH),
                 "cublasSetMathMode CUBLAS_PEDANTIC_MATH");
    // Row-major C = A * B is column-major C^T = B^T * A^T.
    // The same left digit panel is multiplied by each tower's right panel.
    check_cublas(cublasGemmStridedBatchedEx(
                     handle,
                     CUBLAS_OP_N,
                     CUBLAS_OP_N,
                     to_cublas_int(right_cols),
                     to_cublas_int(left_rows),
                     to_cublas_int(shared_dim),
                     &alpha,
                     right,
                     CUDA_R_32F,
                     to_cublas_int(right_row_stride),
                     static_cast<long long>(right_batch_stride),
                     left,
                     CUDA_R_32F,
                     to_cublas_int(shared_dim),
                     0,
                     &beta,
                     product,
                     CUDA_R_32F,
                     to_cublas_int(right_cols),
                     static_cast<long long>(product_batch_stride),
                     to_cublas_int(batch_count),
                     CUBLAS_COMPUTE_32F_PEDANTIC,
                     CUBLAS_GEMM_DEFAULT),
                 "cublasGemmStridedBatchedEx FP32 pedantic");
}

void gemm_row_major(
    cublasHandle_t handle,
    const double* left,
    const double* right,
    double* product,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols) {
    gemm_row_major_strided_right(
        handle, left, right, product, left_rows, shared_dim, right_cols,
        right_cols);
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

bool compute_signed_times_unsigned_all_towers_device_float32(
    const std::vector<int64_t>& left_matrix,
    const uint64_t* device_right_matrices,
    const std::vector<MontgomeryReducer>& reducers,
    uint64_t* device_results,
    size_t tower_count,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols,
    size_t right_row_stride,
    size_t result_col_stride,
    SignedMatrixDeviceCache* left_cache,
    uint64_t left_cache_version) {
    if (!float32_ua_enabled())
        return false;
    const uint32_t digit_bits = choose_float32_digit_bits(shared_dim);
    if (digit_bits == 0)
        return false;

    if (device_right_matrices == nullptr)
        throw std::invalid_argument("all-tower FP32 signed-times-unsigned right input must not be null");
    if (device_results == nullptr)
        throw std::invalid_argument("all-tower FP32 signed-times-unsigned output must not be null");
    if (tower_count == 0)
        throw std::invalid_argument("all-tower FP32 signed-times-unsigned tower count must be non-zero");
    if (reducers.size() < tower_count)
        throw std::invalid_argument("all-tower FP32 signed-times-unsigned reducers missing towers");
    if (left_matrix.size() != checked_mul(left_rows, shared_dim, "left matrix"))
        throw std::invalid_argument("left matrix dimensions do not match");
    if (right_cols == 0 || right_row_stride < right_cols ||
        result_col_stride < right_cols)
        throw std::invalid_argument("invalid all-tower FP32 signed-times-unsigned column strides");

    const size_t left_size = left_matrix.size();
    const size_t right_size =
        checked_mul(shared_dim, right_row_stride, "right matrix");
    const size_t product_size = checked_mul(left_rows, right_cols, "product");
    const size_t result_size =
        checked_mul(left_rows, result_col_stride, "result matrix");
    const size_t left_digits =
        digit_count_for_signed_values(left_matrix, digit_bits);
    const size_t left_digit_batch =
        left_digit_gemm_batch_size_float32(left_digits);
    const uint64_t digit_base = 1ULL << digit_bits;

    std::vector<size_t> right_digits(tower_count, 0);
    std::vector<std::vector<uint64_t>> digit_weights(tower_count);
    size_t max_right_digits = 0;
    for (size_t tower = 0; tower < tower_count; ++tower) {
        if (reducers[tower].modulus == 0)
            throw std::invalid_argument("all-tower FP32 signed-times-unsigned modulus must be non-zero");
        right_digits[tower] = digit_count_for_bits(
            modulus_bit_count(reducers[tower].modulus), digit_bits);
        max_right_digits = std::max(max_right_digits, right_digits[tower]);
        digit_weights[tower] = build_digit_weights(
            reducers[tower], left_digits + right_digits[tower] - 1,
            digit_base);
    }

    auto& scratch = signed_times_unsigned_all_towers_scratch();
    scratch.d_right_panels_f32.ensure(
        checked_mul(tower_count, right_size,
                    "all-tower FP32 right digit panels"));
    scratch.d_products_f32.ensure(checked_mul(
        checked_mul(tower_count, left_digit_batch,
                    "all-tower FP32 product digit batch"),
        product_size, "all-tower FP32 products"));
    scratch.product_digit_batch = left_digit_batch;

    const float* left_panels = nullptr;
    if (left_cache != nullptr &&
        signed_matrix_device_cache_valid_float32(
            *left_cache, left_matrix, left_cache_version, left_size,
            left_digits, digit_bits)) {
        const auto& impl = signed_matrix_device_cache_impl(*left_cache);
        left_panels = impl.d_left_panels_f32.get();
    } else {
        DeviceBuffer<int64_t>* d_left = nullptr;
        DeviceBuffer<float>* d_left_panels = nullptr;
        SignedMatrixDeviceCacheImpl* impl_for_metadata = nullptr;
        if (left_cache != nullptr) {
            auto& impl = signed_matrix_device_cache_impl(*left_cache);
            d_left = &impl.d_left;
            d_left_panels = &impl.d_left_panels_f32;
            impl_for_metadata = &impl;
        } else {
            d_left = &scratch.d_left;
            d_left_panels = &scratch.d_left_panels_f32;
        }
        d_left->ensure(left_size);
        d_left_panels->ensure(
            checked_mul(left_digits, left_size,
                        "all-tower FP32 left digit panels"));
        ensure_signed_left_device_uploaded(
            *d_left, impl_for_metadata, left_matrix, left_cache_version,
            left_size, "FP32 left copy");
        for (uint32_t left_digit = 0; left_digit < left_digits; ++left_digit) {
            launch_signed_digit_panel_float32(
                d_left->get(),
                d_left_panels->get() +
                    static_cast<size_t>(left_digit) * left_size,
                left_size, left_digit, digit_bits);
        }
        check_cuda(cudaDeviceSynchronize(),
                   "all-tower FP32 left digit panels synchronize");
        left_panels = d_left_panels->get();
        if (impl_for_metadata != nullptr) {
            impl_for_metadata->f32_source = &left_matrix;
            impl_for_metadata->f32_source_version = left_cache_version;
            impl_for_metadata->f32_left_size = left_size;
            impl_for_metadata->f32_left_digits = left_digits;
            impl_for_metadata->f32_digit_bits = digit_bits;
        }
    }

    auto& resources = multi_tower_cuda_resources();
    resources.ensure(tower_count);
    if (grouped_ua_gemm_enabled()) {
        cudaStream_t stream = resources.streams.front();
        cublasHandle_t handle = resources.handles.front();
        check_cublas(cublasSetStream(handle, stream),
                     "cublasSetStream grouped FP32 UA");
        check_cuda(cudaMemsetAsync(
                       device_results, 0,
                       checked_mul(
                           checked_mul(tower_count, result_size,
                                       "all-tower grouped FP32 result words"),
                           sizeof(uint64_t),
                           "all-tower grouped FP32 result bytes"),
                       stream),
                   "cudaMemsetAsync all-tower grouped FP32 result");
        for (uint32_t right_digit = 0; right_digit < max_right_digits;
             ++right_digit) {
            for (size_t tower = 0; tower < tower_count; ++tower) {
                if (right_digit >= right_digits[tower])
                    continue;
                const uint64_t* right_tower =
                    device_right_matrices + tower * right_size;
                float* right_panel =
                    scratch.d_right_panels_f32.get() + tower * right_size;
                launch_unsigned_digit_panel_float32(
                    right_tower, right_panel, right_size, right_digit,
                    digit_bits, stream);
            }
            for (size_t left_digit_start = 0;
                 left_digit_start < left_digits;
                 left_digit_start += left_digit_batch) {
                const size_t chunk_digits = std::min<size_t>(
                    left_digit_batch, left_digits - left_digit_start);
                gemm_row_major_strided_right_float32_batched(
                    handle,
                    left_panels +
                        static_cast<size_t>(left_digit_start) * left_size,
                    scratch.d_right_panels_f32.get(),
                    scratch.d_products_f32.get(),
                    checked_mul(left_rows, chunk_digits,
                                "batched FP32 left digit GEMM rows"),
                    shared_dim, right_cols, right_row_stride, right_size,
                    checked_mul(left_digit_batch, product_size,
                                "grouped FP32 product tower stride"),
                    tower_count);
                for (size_t tower = 0; tower < tower_count; ++tower) {
                    if (right_digit >= right_digits[tower])
                        continue;
                    float* product =
                        scratch.d_products_f32.get() +
                        tower * left_digit_batch * product_size;
                    uint64_t* result = device_results + tower * result_size;
                    for (size_t chunk_digit = 0;
                         chunk_digit < chunk_digits; ++chunk_digit) {
                        const size_t left_digit =
                            left_digit_start + chunk_digit;
                        const size_t weight_index =
                            left_digit + right_digit;
                        if (result_col_stride == right_cols) {
                            launch_accumulate_product_float32(
                                product + chunk_digit * product_size, result,
                                product_size, reducers[tower].modulus,
                                digit_weights[tower][weight_index],
                                weight_index == 0, stream);
                        } else {
                            launch_accumulate_product_float32_strided(
                                product + chunk_digit * product_size, result,
                                left_rows, right_cols, result_col_stride,
                                reducers[tower].modulus,
                                digit_weights[tower][weight_index],
                                weight_index == 0, stream);
                        }
                    }
                }
            }
        }
        check_cuda(cudaStreamSynchronize(stream),
                   "grouped all-tower FP32 UA synchronize");
        g_last_ua_used_grouped_gemm = true;
    } else {
        for (size_t tower = 0; tower < tower_count; ++tower) {
            check_cuda(cudaMemsetAsync(
                           device_results + tower * result_size, 0,
                           checked_mul(result_size, sizeof(uint64_t),
                                       "all-tower FP32 result memset"),
                           resources.streams[tower]),
                       "cudaMemsetAsync all-tower FP32 result");
        }

        for (uint32_t right_digit = 0; right_digit < max_right_digits;
             ++right_digit) {
            for (size_t tower = 0; tower < tower_count; ++tower) {
                if (right_digit >= right_digits[tower])
                    continue;
                const uint64_t* right_tower =
                    device_right_matrices + tower * right_size;
                float* right_panel =
                    scratch.d_right_panels_f32.get() + tower * right_size;
                launch_unsigned_digit_panel_float32(
                    right_tower, right_panel, right_size, right_digit,
                    digit_bits, resources.streams[tower]);
            }
            for (size_t tower = 0; tower < tower_count; ++tower) {
                if (right_digit >= right_digits[tower])
                    continue;
                float* right_panel =
                    scratch.d_right_panels_f32.get() + tower * right_size;
                float* product =
                    scratch.d_products_f32.get() +
                    tower * left_digit_batch * product_size;
                uint64_t* result = device_results + tower * result_size;
                for (size_t left_digit_start = 0;
                     left_digit_start < left_digits;
                     left_digit_start += left_digit_batch) {
                    const size_t chunk_digits = std::min<size_t>(
                        left_digit_batch, left_digits - left_digit_start);
                    gemm_row_major_strided_right_float32(
                        resources.handles[tower],
                        left_panels +
                            static_cast<size_t>(left_digit_start) * left_size,
                        right_panel, product,
                        checked_mul(left_rows, chunk_digits,
                                    "batched FP32 left digit GEMM rows"),
                        shared_dim, right_cols, right_row_stride);
                    for (size_t chunk_digit = 0; chunk_digit < chunk_digits;
                         ++chunk_digit) {
                        const size_t left_digit =
                            left_digit_start + chunk_digit;
                        const size_t weight_index = left_digit + right_digit;
                        if (result_col_stride == right_cols) {
                            launch_accumulate_product_float32(
                                product + chunk_digit * product_size, result,
                                product_size, reducers[tower].modulus,
                                digit_weights[tower][weight_index],
                                weight_index == 0, resources.streams[tower]);
                        } else {
                            launch_accumulate_product_float32_strided(
                                product + chunk_digit * product_size, result,
                                left_rows, right_cols, result_col_stride,
                                reducers[tower].modulus,
                                digit_weights[tower][weight_index],
                                weight_index == 0, resources.streams[tower]);
                        }
                    }
                }
            }
        }
        resources.synchronize();
    }
    g_last_ua_used_float32 = true;
    g_last_ua_digit_bits = digit_bits;
    return true;
}

void compute_signed_times_unsigned_all_towers_device(
    const std::vector<int64_t>& left_matrix,
    const uint64_t* device_right_matrices,
    const std::vector<MontgomeryReducer>& reducers,
    uint64_t* device_results,
    size_t tower_count,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols,
    size_t right_row_stride,
    size_t result_col_stride,
    SignedMatrixDeviceCache* left_cache,
    uint64_t left_cache_version) {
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
    if (right_cols == 0 || right_row_stride < right_cols ||
        result_col_stride < right_cols)
        throw std::invalid_argument("invalid all-tower signed-times-unsigned column strides");

    const size_t left_size = left_matrix.size();
    const size_t right_size =
        checked_mul(shared_dim, right_row_stride, "right matrix");
    const size_t product_size = checked_mul(left_rows, right_cols, "product");
    const size_t result_size =
        checked_mul(left_rows, result_col_stride, "result matrix");
    const size_t left_digits = digit_count_for_signed_values(left_matrix);
    const size_t left_digit_batch = left_digit_gemm_batch_size(left_digits);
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
    scratch.d_right_panels.ensure(
        checked_mul(tower_count, right_size, "all-tower right digit panels"));
    scratch.d_products.ensure(checked_mul(
        checked_mul(tower_count, left_digit_batch,
                    "all-tower product digit batch"),
        product_size, "all-tower products"));
    scratch.product_digit_batch = left_digit_batch;

    const double* left_panels = nullptr;
    if (left_cache != nullptr &&
        signed_matrix_device_cache_valid(
            *left_cache, left_matrix, left_cache_version,
            left_size, left_digits)) {
        const auto& impl = signed_matrix_device_cache_impl(*left_cache);
        left_panels = impl.d_left_panels.get();
    } else {
        DeviceBuffer<int64_t>* d_left = nullptr;
        DeviceBuffer<double>* d_left_panels = nullptr;
        SignedMatrixDeviceCacheImpl* impl_for_metadata = nullptr;
        if (left_cache != nullptr) {
            auto& impl = signed_matrix_device_cache_impl(*left_cache);
            d_left = &impl.d_left;
            d_left_panels = &impl.d_left_panels;
            impl_for_metadata = &impl;
        } else {
            d_left = &scratch.d_left;
            d_left_panels = &scratch.d_left_panels;
        }
        d_left->ensure(left_size);
        d_left_panels->ensure(
            checked_mul(left_digits, left_size,
                        "all-tower left digit panels"));
        ensure_signed_left_device_uploaded(
            *d_left, impl_for_metadata, left_matrix, left_cache_version,
            left_size, "left copy");
        for (uint32_t left_digit = 0; left_digit < left_digits; ++left_digit) {
            launch_signed_digit_panel(
                d_left->get(),
                d_left_panels->get() +
                    static_cast<size_t>(left_digit) * left_size,
                left_size, left_digit);
        }
        check_cuda(cudaDeviceSynchronize(),
                   "all-tower left digit panels synchronize");
        left_panels = d_left_panels->get();
        if (left_cache != nullptr) {
            left_cache->source = &left_matrix;
            left_cache->source_version = left_cache_version;
            left_cache->left_size = left_size;
            left_cache->left_digits = left_digits;
        }
    }

    auto& resources = multi_tower_cuda_resources();
    resources.ensure(tower_count);
    for (size_t tower = 0; tower < tower_count; ++tower) {
        check_cuda(cudaMemsetAsync(
                       device_results + tower * result_size, 0,
                       checked_mul(result_size, sizeof(uint64_t),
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
                scratch.d_products.get() +
                tower * left_digit_batch * product_size;
            uint64_t* result =
                device_results + tower * result_size;
            for (size_t left_digit_start = 0;
                 left_digit_start < left_digits;
                 left_digit_start += left_digit_batch) {
                const size_t chunk_digits = std::min<size_t>(
                    left_digit_batch, left_digits - left_digit_start);
                gemm_row_major_strided_right(
                    resources.handles[tower],
                    left_panels +
                        static_cast<size_t>(left_digit_start) * left_size,
                    right_panel, product,
                    checked_mul(left_rows, chunk_digits,
                                "batched left digit GEMM rows"),
                    shared_dim, right_cols, right_row_stride);
                for (size_t chunk_digit = 0; chunk_digit < chunk_digits;
                     ++chunk_digit) {
                    const size_t left_digit =
                        left_digit_start + chunk_digit;
                    const size_t weight_index = left_digit + right_digit;
                    if (result_col_stride == right_cols) {
                        launch_accumulate_product(
                            product + chunk_digit * product_size, result,
                            product_size, reducers[tower].modulus,
                            digit_weights[tower][weight_index],
                            weight_index == 0, resources.streams[tower]);
                    } else {
                        launch_accumulate_product_strided(
                            product + chunk_digit * product_size, result,
                            left_rows, right_cols, result_col_stride,
                            reducers[tower].modulus,
                            digit_weights[tower][weight_index],
                            weight_index == 0, resources.streams[tower]);
                    }
                }
            }
        }
    }
    resources.synchronize();
}

void compute_signed_times_unsigned_all_towers_device(
    const std::vector<int64_t>& left_matrix,
    const uint64_t* device_right_matrices,
    const std::vector<MontgomeryReducer>& reducers,
    uint64_t* device_results,
    size_t tower_count,
    size_t left_rows,
    size_t shared_dim,
    size_t right_cols,
    SignedMatrixDeviceCache* left_cache,
    uint64_t left_cache_version) {
    compute_signed_times_unsigned_all_towers_device(
        left_matrix, device_right_matrices, reducers, device_results,
        tower_count, left_rows, shared_dim, right_cols, right_cols, right_cols,
        left_cache, left_cache_version);
}

}  // namespace

bool is_enabled() {
    const char* env = std::getenv("CHAMELEON_CUDA_PPMM");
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
    const char* env = std::getenv("CHAMELEON_CUDA_PPMM");
    return env != nullptr && (std::string(env) == "1" || std::string(env) == "force" ||
                              std::string(env) == "all");
}

const char* backend_name() {
    return "CUDA cuBLAS PP-MM";
}

bool last_ua_used_fused() {
    return g_last_ua_used_fused;
}

bool last_ua_used_float32() {
    return g_last_ua_used_float32;
}

bool last_ua_used_grouped_gemm() {
    return g_last_ua_used_grouped_gemm;
}

uint32_t last_ua_digit_bits() {
    return g_last_ua_digit_bits;
}

const char* last_ua_path_label() {
    if (g_last_ua_used_fused)
        return "Chameleon GPU MLWE UA = U * A [fused integer/RNS]";
    if (g_last_ua_used_float32 && g_last_ua_used_grouped_gemm)
        return "Chameleon GPU MLWE UA = U * A [digit-panel cuBLAS batched SGEMM FP32]";
    if (g_last_ua_used_float32)
        return "Chameleon GPU MLWE UA = U * A [digit-panel cuBLAS SGEMM FP32]";
    return "Chameleon GPU MLWE UA = U * A [digit-panel cuBLAS DGEMM]";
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

void compute_ub_all_towers_device_to_device(
    const uint64_t* device_b_tower_matrices,
    const std::vector<int64_t>& encoded_u,
    const std::vector<MontgomeryReducer>& reducers,
    uint64_t* device_result_towers,
    size_t tower_count,
    size_t plaintext_rows,
    size_t shared_dim,
    size_t ciphertext_cols,
    SignedMatrixDeviceCache* left_cache,
    uint64_t left_cache_version) {
    if (device_b_tower_matrices == nullptr)
        throw std::invalid_argument("device UB all-towers input pointer must not be null");
    if (device_result_towers == nullptr)
        throw std::invalid_argument("device UB all-towers result pointer must not be null");
    compute_signed_times_unsigned_all_towers_device(
        encoded_u, device_b_tower_matrices, reducers, device_result_towers,
        tower_count, plaintext_rows, shared_dim, ciphertext_cols,
        left_cache, left_cache_version);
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
    size_t poly_modulus_degree,
    SignedMatrixDeviceCache* left_cache,
    uint64_t left_cache_version,
    size_t active_poly_cols) {
    if (device_a_tower_matrices == nullptr)
        throw std::invalid_argument("device UA all-towers input pointer must not be null");
    if (device_result_towers == nullptr)
        throw std::invalid_argument("device UA all-towers result pointer must not be null");
    const size_t active_cols =
        active_poly_cols == 0
            ? poly_modulus_degree
            : std::min(active_poly_cols, poly_modulus_degree);
    g_last_ua_used_fused = false;
    g_last_ua_used_float32 = false;
    g_last_ua_used_grouped_gemm = false;
    g_last_ua_digit_bits = 0;
    if (try_compute_ua_all_towers_fused_device_to_device(
            device_a_tower_matrices, encoded_u, reducers, device_result_towers,
            tower_count, plaintext_rows, shared_dim, active_cols,
            poly_modulus_degree)) {
        g_last_ua_used_fused = true;
        return;
    }
    if (compute_signed_times_unsigned_all_towers_device_float32(
            encoded_u, device_a_tower_matrices, reducers, device_result_towers,
            tower_count, plaintext_rows, shared_dim, active_cols,
            poly_modulus_degree, poly_modulus_degree, left_cache,
            left_cache_version)) {
        return;
    }
    compute_signed_times_unsigned_all_towers_device(
        encoded_u, device_a_tower_matrices, reducers, device_result_towers,
        tower_count, plaintext_rows, shared_dim, active_cols,
        poly_modulus_degree, poly_modulus_degree, left_cache,
        left_cache_version);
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
