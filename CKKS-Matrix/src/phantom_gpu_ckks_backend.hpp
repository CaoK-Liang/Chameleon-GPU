#pragma once

#include "native_gpu_ckks_backend.hpp"
#include "phantom_ckks_parameters.hpp"
#include "gpu_rlwe_pipeline.hpp"

#include <complex>
#include <cstdint>
#include <memory>
#include <vector>

class PhantomCiphertext;

namespace ckks_matrix::phantom_runtime {

class PhantomCkksRuntime;

class PhantomGpuCkksBackend final : public GpuCkksBackend {
public:
    PhantomGpuCkksBackend(
        std::shared_ptr<PhantomCkksRuntime> runtime,
        NativeGpuCkksBackend native_backend);

    const char* backend_name() const noexcept override;

    GpuBackendParmsId first_parms_id() const override;
    GpuBackendParmsId next_parms_id(GpuBackendParmsId parms_id) const override;
    GpuCkksLevelInfo level_info(GpuBackendParmsId parms_id) const override;
    const gpu::GpuCkksContext& gpu_context(
        GpuBackendParmsId parms_id) const override;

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

    GpuPackedRlweCiphertexts encrypt_symmetric_slot_batch(
        GpuBackendParmsId parms_id,
        const std::vector<std::vector<std::complex<double>>>& slot_batches,
        double scale) const;
    GpuPackedRlweCiphertexts encrypt_symmetric_real_slot_share_batch(
        GpuBackendParmsId parms_id,
        const std::vector<std::vector<double>>& p0_slot_batches,
        const std::vector<std::vector<double>>& p1_slot_batches,
        double scale) const;
    std::vector<std::vector<std::complex<double>>> decrypt_decode_slot_batch(
        const GpuPackedRlweCiphertexts& ciphertexts) const;
    std::vector<std::vector<double>> decrypt_decode_real_slot_batch(
        const GpuPackedRlweCiphertexts& ciphertexts) const;

    bool has_phantom_evaluation_keys() const noexcept;

    GpuPackedRlweCiphertexts add_ciphertexts(
        const GpuPackedRlweCiphertexts& lhs,
        const GpuPackedRlweCiphertexts& rhs) const;
    void add_ciphertexts_inplace(
        GpuPackedRlweCiphertexts& lhs,
        const GpuPackedRlweCiphertexts& rhs) const;

    GpuPackedRlweCiphertexts multiply_ciphertexts(
        const GpuPackedRlweCiphertexts& lhs,
        const GpuPackedRlweCiphertexts& rhs) const;

    GpuPackedRlweCiphertexts relinearize_ciphertexts(
        const GpuPackedRlweCiphertexts& ciphertexts) const;

    GpuPackedRlweCiphertexts multiply_and_relinearize_ciphertexts(
        const GpuPackedRlweCiphertexts& lhs,
        const GpuPackedRlweCiphertexts& rhs) const;

    GpuPackedRlweCiphertexts multiply_relinearize_rescale_ciphertexts(
        const GpuPackedRlweCiphertexts& lhs,
        const GpuPackedRlweCiphertexts& rhs,
        double target_scale,
        bool force_target_scale) const;

    GpuPackedRlweCiphertexts rescale_ciphertexts_to_next(
        const GpuPackedRlweCiphertexts& ciphertexts) const;

    GpuPackedRlweCiphertexts mod_switch_ciphertexts_to_next(
        const GpuPackedRlweCiphertexts& ciphertexts) const;

    GpuPackedRlweCiphertexts apply_galois_ciphertexts(
        const GpuPackedRlweCiphertexts& ciphertexts,
        std::uint32_t galois_elt) const;
    GpuPackedRlweCiphertexts apply_galois_ciphertexts_many(
        const GpuPackedRlweCiphertexts& ciphertexts,
        const std::vector<std::uint32_t>& galois_elts) const;

    GpuPackedRlweCiphertexts rotate_ciphertexts(
        const GpuPackedRlweCiphertexts& ciphertexts,
        int steps) const;

    GpuPackedRlweCiphertexts rotate_add_sums_ciphertexts(
        const GpuPackedRlweCiphertexts& ciphertexts,
        const std::vector<int>& steps) const;

private:
    std::size_t phantom_chain_index(GpuBackendParmsId parms_id) const;
    PhantomCiphertext export_ciphertext(
        GpuBackendParmsId parms_id,
        const gpu::GpuDeviceRlweCiphertext& ciphertext) const;
    std::shared_ptr<gpu::GpuDeviceRlweCiphertext> import_ciphertext(
        const PhantomCiphertext& ciphertext) const;
    PhantomCiphertext export_ciphertext_async(
        GpuBackendParmsId parms_id,
        const gpu::GpuDeviceRlweCiphertext& ciphertext) const;
    std::shared_ptr<gpu::GpuDeviceRlweCiphertext> import_ciphertext_async(
        const PhantomCiphertext& ciphertext) const;
    void copy_ciphertext_to_existing_async(
        const PhantomCiphertext& source,
        gpu::GpuDeviceRlweCiphertext& destination) const;
    std::vector<PhantomCiphertext> materialize_phantom_ciphertexts(
        const GpuPackedRlweCiphertexts& ciphertexts,
        const char* label) const;
    GpuPackedRlweCiphertexts make_packed_from_phantom(
        GpuBackendParmsId parms_id,
        double scale,
        std::vector<PhantomCiphertext> phantom_ciphertexts,
        const char* sync_label) const;
    void attach_phantom_residency(
        GpuPackedRlweCiphertexts& packed,
        std::vector<PhantomCiphertext> phantom_ciphertexts) const;

    std::shared_ptr<PhantomCkksRuntime> runtime_;
    NativeGpuCkksBackend native_backend_;
};

struct PhantomNativeGpuBackendBundle {
    std::shared_ptr<PhantomCkksRuntime> phantom_runtime;
    PhantomGpuCkksBackend backend;
    std::vector<int> secret_values;
    std::vector<std::uint8_t> serialized_secret_key;

    PhantomNativeGpuBackendBundle(
        std::shared_ptr<PhantomCkksRuntime> runtime,
        PhantomGpuCkksBackend runtime_backend,
        std::vector<int> recovered_secret_values,
        std::vector<std::uint8_t> secret_payload);
};

PhantomNativeGpuBackendBundle make_phantom_sourced_native_gpu_backend(
    PhantomCkksParameters parameters);

PhantomNativeGpuBackendBundle make_phantom_sourced_native_gpu_backend(
    PhantomCkksParameters parameters,
    const std::vector<std::uint8_t>& serialized_secret_key);

}  // namespace ckks_matrix::phantom_runtime
