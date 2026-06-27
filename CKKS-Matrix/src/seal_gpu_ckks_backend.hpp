#pragma once

#include "gpu_ckks_backend.hpp"

#include <seal/seal.h>

#include <map>
#include <memory>
#include <string>

namespace ckks_matrix {

GpuBackendParmsId to_gpu_backend_parms_id(seal::parms_id_type parms_id);
seal::parms_id_type to_seal_parms_id(GpuBackendParmsId parms_id);
std::uint64_t seal_ckks_slot_generator() noexcept;

class SealGpuCkksBackend final : public GpuCkksBackend {
public:
    SealGpuCkksBackend(
        const seal::SEALContext& context,
        const seal::SecretKey* secret_key = nullptr,
        const seal::PublicKey* public_key = nullptr);

    const char* backend_name() const noexcept override;

    GpuBackendParmsId first_parms_id() const override;
    GpuBackendParmsId next_parms_id(GpuBackendParmsId parms_id) const override;
    GpuCkksLevelInfo level_info(GpuBackendParmsId parms_id) const override;
    const gpu::GpuCkksContext& gpu_context(GpuBackendParmsId parms_id) const override;

    bool has_secret_key() const noexcept override;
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

    const seal::SEALContext& seal_context() const { return *context_; }
    const seal::SecretKey& seal_secret_key() const;

private:
    const seal::SEALContext::ContextData& require_context_data(
        GpuBackendParmsId parms_id) const;
    std::string gpu_context_cache_key(
        const seal::SEALContext::ContextData& context_data) const;

    const seal::SEALContext* context_;
    const seal::SecretKey* secret_key_;
    const seal::PublicKey* public_key_;
    mutable std::map<std::string, std::shared_ptr<gpu::GpuCkksContext>> gpu_context_cache_;
};

}  // namespace ckks_matrix
