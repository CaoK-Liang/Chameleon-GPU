#pragma once

#include "gpu_ckks_context.hpp"

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ckks_matrix {

using GpuBackendParmsId = std::array<std::uint64_t, 4>;

struct GpuCkksLevelInfo {
    GpuBackendParmsId parms_id{};
    std::size_t poly_modulus_degree = 0;
    std::vector<std::uint64_t> coeff_moduli;
    std::size_t chain_index = 0;
    std::uint64_t slot_generator = 3;
};

struct GpuCkksPlaintext {
    GpuBackendParmsId parms_id{};
    double scale = 1.0;
    bool is_ntt_form = false;
    std::vector<std::uint64_t> coeffs;
};

class GpuCkksBackend {
public:
    virtual ~GpuCkksBackend() = default;

    virtual const char* backend_name() const noexcept = 0;

    virtual GpuBackendParmsId first_parms_id() const = 0;
    virtual GpuBackendParmsId next_parms_id(GpuBackendParmsId parms_id) const = 0;
    virtual GpuCkksLevelInfo level_info(GpuBackendParmsId parms_id) const = 0;
    virtual const gpu::GpuCkksContext& gpu_context(GpuBackendParmsId parms_id) const = 0;

    virtual bool has_secret_key() const noexcept = 0;
    virtual gpu::GpuDeviceRnsPolynomial upload_secret_key_ntt(
        GpuBackendParmsId parms_id) const = 0;

    virtual GpuCkksPlaintext encode_coefficients(
        GpuBackendParmsId parms_id,
        const std::vector<std::uint64_t>& coeffs,
        double scale,
        bool output_ntt_form) const = 0;

    virtual GpuCkksPlaintext encode_slots(
        GpuBackendParmsId parms_id,
        const std::vector<std::complex<double>>& values,
        double scale) const = 0;

    virtual std::vector<std::complex<double>> decode_slots_from_ntt_poly(
        GpuBackendParmsId parms_id,
        const std::vector<std::uint64_t>& plain_ntt,
        double scale) const = 0;

    virtual std::vector<std::vector<std::uint64_t>> encrypt_zero_rlwe(
        GpuBackendParmsId parms_id,
        double scale) const = 0;

    virtual std::vector<std::uint64_t> decrypt_rlwe_to_coeffs(
        GpuBackendParmsId parms_id,
        const std::vector<std::vector<std::uint64_t>>& components_ntt,
        double scale) const = 0;

    virtual std::vector<std::uint64_t> decrypt_rlwe_to_ntt_poly(
        GpuBackendParmsId parms_id,
        const std::vector<std::vector<std::uint64_t>>& components_ntt,
        double scale) const = 0;

    virtual std::vector<std::uint64_t> decrypt_device_rlwe_to_ntt_poly(
        GpuBackendParmsId parms_id,
        const gpu::GpuDeviceRlweCiphertext& ciphertext_ntt) const = 0;
};

std::string gpu_backend_parms_id_to_string(GpuBackendParmsId parms_id);

}  // namespace ckks_matrix
