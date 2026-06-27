#pragma once

#include "native_gpu_ckks_backend.hpp"
#include "phantom_ckks_parameters.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace ckks_matrix::phantom_runtime {

class PhantomCkksRuntime;

struct PhantomNativeGpuBackendBundle {
    std::shared_ptr<PhantomCkksRuntime> phantom_runtime;
    NativeGpuCkksBackend backend;
    std::vector<int> secret_values;
    std::vector<std::uint8_t> serialized_secret_key;

    PhantomNativeGpuBackendBundle(
        std::shared_ptr<PhantomCkksRuntime> runtime,
        NativeGpuCkksBackend native_backend,
        std::vector<int> recovered_secret_values,
        std::vector<std::uint8_t> secret_payload);
};

PhantomNativeGpuBackendBundle make_phantom_sourced_native_gpu_backend(
    PhantomCkksParameters parameters);

PhantomNativeGpuBackendBundle make_phantom_sourced_native_gpu_backend(
    PhantomCkksParameters parameters,
    const std::vector<std::uint8_t>& serialized_secret_key);

}  // namespace ckks_matrix::phantom_runtime
