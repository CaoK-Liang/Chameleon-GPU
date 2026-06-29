#pragma once

#include "gpu_ckks_backend.hpp"
#include "gpu_ckks_core.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace ckks_matrix {

struct GpuPackedCiphertextResidency {
    virtual ~GpuPackedCiphertextResidency() = default;
};

struct GpuPackedRlweCiphertexts {
    GpuBackendParmsId parms_id{};
    double scale = 1.0;
    std::vector<std::shared_ptr<gpu::GpuDeviceRlweCiphertext>> ciphertexts;
    std::shared_ptr<GpuPackedCiphertextResidency> resident_ciphertexts;

    void clear_residency() { resident_ciphertexts.reset(); }
};

struct GpuRlweEvaluationKeys {
    std::map<GpuBackendParmsId, gpu::GpuRlweSwitchKey> relin_keys;
    std::map<std::pair<GpuBackendParmsId, std::uint32_t>,
             gpu::GpuRlweSwitchKey> galois_keys;

    bool has_relin_key(GpuBackendParmsId parms_id) const;
    const gpu::GpuRlweSwitchKey& require_relin_key(
        GpuBackendParmsId parms_id) const;
    bool has_galois_key(
        GpuBackendParmsId parms_id,
        std::uint32_t galois_elt) const;
    const gpu::GpuRlweSwitchKey& require_galois_key(
        GpuBackendParmsId parms_id,
        std::uint32_t galois_elt) const;
};

std::vector<std::vector<std::uint64_t>> download_gpu_rlwe_ciphertext_with_c0_ntt_mask(
    const GpuCkksBackend& backend,
    GpuBackendParmsId parms_id,
    const GpuPackedRlweCiphertexts& packed,
    std::size_t index,
    const std::vector<std::uint64_t>& c0_ntt_mask);

std::vector<std::uint64_t> decrypt_rlwe_ciphertext_to_coeffs_gpu(
    const GpuCkksBackend& backend,
    GpuBackendParmsId parms_id,
    const std::vector<std::vector<std::uint64_t>>& components_ntt,
    double scale);

std::vector<std::uint64_t> decrypt_rlwe_ciphertext_to_ntt_poly_gpu(
    const GpuCkksBackend& backend,
    GpuBackendParmsId parms_id,
    const std::vector<std::vector<std::uint64_t>>& components_ntt,
    double scale);

std::vector<std::uint64_t> decrypt_gpu_rlwe_ciphertext_to_ntt_poly(
    const GpuCkksBackend& backend,
    GpuBackendParmsId parms_id,
    const gpu::GpuDeviceRlweCiphertext& ciphertext_ntt);

std::uint64_t gpu_rlwe_ciphertext_uncompressed_bytes(
    const GpuPackedRlweCiphertexts& packed,
    std::size_t index);

GpuPackedRlweCiphertexts add_gpu_rlwe_ciphertexts(
    const GpuCkksBackend& backend,
    const GpuPackedRlweCiphertexts& lhs,
    const GpuPackedRlweCiphertexts& rhs);

GpuPackedRlweCiphertexts clone_gpu_rlwe_ciphertexts(
    const GpuPackedRlweCiphertexts& ciphertexts);

GpuPackedRlweCiphertexts select_gpu_rlwe_ciphertext(
    const GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t index);

void set_gpu_rlwe_ciphertexts_scale(
    GpuPackedRlweCiphertexts& ciphertexts,
    double scale);

void multiply_by_x_power_gpu_rlwe_ciphertexts_inplace(
    const GpuCkksBackend& backend,
    GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t shift);

void add_plain_to_gpu_rlwe_ciphertexts_inplace(
    const GpuCkksBackend& backend,
    GpuPackedRlweCiphertexts& ciphertexts,
    const GpuCkksPlaintext& plain);

void sub_plain_from_gpu_rlwe_ciphertexts_inplace(
    const GpuCkksBackend& backend,
    GpuPackedRlweCiphertexts& ciphertexts,
    const GpuCkksPlaintext& plain);

}  // namespace ckks_matrix
