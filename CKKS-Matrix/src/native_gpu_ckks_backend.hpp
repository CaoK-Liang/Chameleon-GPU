#pragma once

#include "gpu_ckks_backend.hpp"

#include <map>
#include <memory>
#include <string>

namespace ckks_matrix {

struct NativeGpuCkksLevelSpec {
    GpuBackendParmsId parms_id{};
    std::size_t poly_modulus_degree = 0;
    std::vector<std::uint64_t> coeff_moduli;
    std::size_t chain_index = 0;
    std::uint64_t slot_generator = 3;
};

class NativeGpuCkksBackend final : public GpuCkksBackend {
public:
    NativeGpuCkksBackend(
        std::vector<NativeGpuCkksLevelSpec> levels,
        GpuBackendParmsId first_parms_id);

    const char* backend_name() const noexcept override;

    GpuBackendParmsId first_parms_id() const override;
    GpuBackendParmsId next_parms_id(GpuBackendParmsId parms_id) const override;
    GpuCkksLevelInfo level_info(GpuBackendParmsId parms_id) const override;
    const gpu::GpuCkksContext& gpu_context(GpuBackendParmsId parms_id) const override;

    bool has_secret_key() const noexcept override;
    void set_secret_key_ntt(
        GpuBackendParmsId parms_id,
        std::vector<std::uint64_t> secret_key_ntt);
    gpu::GpuDeviceRnsPolynomial upload_secret_key_ntt(
        GpuBackendParmsId parms_id) const override;

    GpuCkksPlaintext encode_coefficients(
        GpuBackendParmsId parms_id,
        const std::vector<std::uint64_t>& coeffs,
        double scale,
        bool output_ntt_form) const override;

    GpuCkksPlaintext encode_slots(
        GpuBackendParmsId parms_id,
        const std::vector<std::complex<double>>& values,
        double scale) const override;

    std::vector<std::complex<double>> decode_slots_from_ntt_poly(
        GpuBackendParmsId parms_id,
        const std::vector<std::uint64_t>& plain_ntt,
        double scale) const override;

    std::vector<std::vector<std::uint64_t>> encrypt_zero_rlwe(
        GpuBackendParmsId parms_id,
        double scale) const override;

    std::vector<std::uint64_t> decrypt_rlwe_to_coeffs(
        GpuBackendParmsId parms_id,
        const std::vector<std::vector<std::uint64_t>>& components_ntt,
        double scale) const override;

    std::vector<std::uint64_t> decrypt_rlwe_to_ntt_poly(
        GpuBackendParmsId parms_id,
        const std::vector<std::vector<std::uint64_t>>& components_ntt,
        double scale) const override;

    std::vector<std::uint64_t> decrypt_device_rlwe_to_ntt_poly(
        GpuBackendParmsId parms_id,
        const gpu::GpuDeviceRlweCiphertext& ciphertext_ntt) const override;

private:
    const GpuCkksLevelInfo& require_level(GpuBackendParmsId parms_id) const;
    std::string gpu_context_cache_key(const GpuCkksLevelInfo& level) const;
    void validate_components(
        const GpuCkksLevelInfo& level,
        const std::vector<std::vector<std::uint64_t>>& components_ntt) const;
    void validate_device_ciphertext(
        const GpuCkksLevelInfo& level,
        const gpu::GpuDeviceRlweCiphertext& ciphertext_ntt) const;

    GpuBackendParmsId first_parms_id_{};
    std::map<GpuBackendParmsId, GpuCkksLevelInfo> levels_;
    std::map<GpuBackendParmsId, std::vector<std::uint64_t>> secret_keys_ntt_;
    mutable std::map<std::string, std::shared_ptr<gpu::GpuCkksContext>> gpu_context_cache_;
};

}  // namespace ckks_matrix
