#pragma once

#include "gpu_ckks_context.hpp"
#include "gpu_ckks_core.hpp"
#include "phantom_ckks_parameters.hpp"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "phantom.h"

namespace ckks_matrix::phantom_runtime {

phantom::EncryptionParameters make_phantom_ckks_encryption_parameters(
    const PhantomCkksParameters& parameters);

class PhantomCkksRuntime {
public:
    explicit PhantomCkksRuntime(const PhantomCkksParameters& parameters);

    const PhantomCkksParameters& parameters() const { return parameters_; }
    PhantomContext& context() { return context_; }
    const PhantomContext& context() const { return context_; }
    PhantomSecretKey& secret_key() { return secret_key_; }
    const PhantomSecretKey& secret_key() const { return secret_key_; }
    PhantomPublicKey& public_key() { return public_key_; }
    PhantomRelinKey& relin_key() { return relin_key_; }
    const PhantomRelinKey& relin_key() const { return relin_key_; }
    PhantomGaloisKey& galois_key() { return galois_key_; }
    const PhantomGaloisKey& galois_key() const { return galois_key_; }
    PhantomCKKSEncoder& encoder() { return encoder_; }
    const PhantomCKKSEncoder& encoder() const { return encoder_; }

    std::size_t slot_count() const;
    std::vector<std::uint32_t> galois_elts_for_rotation_steps() const;

    PhantomPlaintext encode(
        const std::vector<double>& values,
        double scale,
        std::size_t chain_index = 1);
    PhantomPlaintext encode_complex(
        const std::vector<std::complex<double>>& values,
        double scale,
        std::size_t chain_index = 1);
    std::vector<PhantomPlaintext> encode_complex_batch(
        const std::vector<std::vector<std::complex<double>>>& batches,
        double scale,
        std::size_t chain_index = 1);
    std::vector<double> decode(const PhantomPlaintext& plaintext);
    std::vector<std::complex<double>> decode_complex(
        const PhantomPlaintext& plaintext);
    std::vector<std::vector<std::complex<double>>> decode_complex_batch(
        const std::vector<PhantomPlaintext>& plaintexts);
    PhantomCiphertext encrypt_symmetric(const PhantomPlaintext& plaintext) const;
    std::vector<PhantomCiphertext> encrypt_symmetric_batch(
        const std::vector<PhantomPlaintext>& plaintexts) const;
    PhantomCiphertext encrypt_asymmetric(const PhantomPlaintext& plaintext);
    PhantomPlaintext decrypt(const PhantomCiphertext& ciphertext);
    std::vector<PhantomPlaintext> decrypt_batch(
        const std::vector<PhantomCiphertext>& ciphertexts);
    std::vector<double> decrypt_decode(const PhantomCiphertext& ciphertext);

    void add_inplace_batch(
        std::vector<PhantomCiphertext>& lhs,
        const std::vector<PhantomCiphertext>& rhs) const;
    void multiply_inplace_batch(
        std::vector<PhantomCiphertext>& lhs,
        const std::vector<PhantomCiphertext>& rhs) const;
    void relinearize_inplace_batch(
        std::vector<PhantomCiphertext>& ciphertexts) const;
    void multiply_and_relin_inplace_batch(
        std::vector<PhantomCiphertext>& lhs,
        const std::vector<PhantomCiphertext>& rhs) const;
    void multiply_relin_rescale_inplace_batch(
        std::vector<PhantomCiphertext>& lhs,
        std::vector<PhantomCiphertext>& rhs,
        double target_scale,
        bool force_target_scale,
        std::size_t target_chain_index) const;
    void rescale_to_next_inplace_batch(
        std::vector<PhantomCiphertext>& ciphertexts) const;
    void mod_switch_to_next_inplace_batch(
        std::vector<PhantomCiphertext>& ciphertexts) const;
    void apply_galois_inplace_batch(
        std::vector<PhantomCiphertext>& ciphertexts,
        std::uint32_t galois_elt) const;
    void apply_galois_inplace_many(
        std::vector<PhantomCiphertext>& ciphertexts,
        const std::vector<std::uint32_t>& galois_elts) const;
    void rotate_inplace_batch(
        std::vector<PhantomCiphertext>& ciphertexts,
        int steps) const;
    void hoisted_rotate_sum_inplace_batch(
        std::vector<PhantomCiphertext>& ciphertexts,
        const std::vector<int>& steps,
        bool add_original) const;

    std::vector<std::uint8_t> save_secret_key() const;
    void load_secret_key(const std::vector<std::uint8_t>& payload);

private:
    PhantomCkksParameters parameters_;
    phantom::EncryptionParameters encryption_parameters_;
    PhantomContext context_;
    PhantomSecretKey secret_key_;
    PhantomPublicKey public_key_;
    PhantomRelinKey relin_key_;
    PhantomGaloisKey galois_key_;
    PhantomCKKSEncoder encoder_;
};

gpu::GpuCkksContext make_gpu_ckks_context_from_phantom(
    const PhantomContext& context,
    std::size_t chain_index);

gpu::GpuDeviceRlweCiphertext import_phantom_ciphertext_to_gpu(
    const PhantomCiphertext& ciphertext);

void export_gpu_ciphertext_to_phantom(
    const PhantomContext& context,
    const gpu::GpuDeviceRlweCiphertext& ciphertext,
    std::size_t chain_index,
    PhantomCiphertext& destination);

}  // namespace ckks_matrix::phantom_runtime
