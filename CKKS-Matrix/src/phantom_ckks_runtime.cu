#include "phantom_ckks_runtime.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <complex>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>

namespace ckks_matrix::phantom_runtime {
namespace {

void check_cuda_runtime(cudaError_t status, const char* label) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(label) + ": " + cudaGetErrorString(status));
    }
}

std::vector<std::uint32_t> make_galois_elts(
    std::size_t poly_modulus_degree,
    const std::vector<int>& rotation_steps) {
    std::vector<std::uint32_t> elts;
    elts.reserve(rotation_steps.size());
    for (const int step : rotation_steps) {
        elts.push_back(phantom::util::get_elt_from_step(
            step, poly_modulus_degree));
    }
    std::sort(elts.begin(), elts.end());
    elts.erase(std::unique(elts.begin(), elts.end()), elts.end());
    return elts;
}

std::vector<std::uint32_t> make_configured_galois_elts(
    const PhantomCkksParameters& parameters) {
    std::vector<std::uint32_t> elts =
        make_galois_elts(parameters.poly_modulus_degree,
                         parameters.rotation_steps);
    elts.insert(elts.end(), parameters.galois_elts.begin(),
                parameters.galois_elts.end());
    if (parameters.generate_evaluation_keys) {
        elts.push_back(static_cast<std::uint32_t>(
            2 * parameters.poly_modulus_degree - 1));
    }
    std::sort(elts.begin(), elts.end());
    elts.erase(std::unique(elts.begin(), elts.end()), elts.end());
    return elts;
}

}  // namespace

phantom::EncryptionParameters make_phantom_ckks_encryption_parameters(
    const PhantomCkksParameters& parameters) {
    if (parameters.poly_modulus_degree == 0) {
        throw std::invalid_argument("poly_modulus_degree must be non-zero");
    }
    if (parameters.coeff_modulus_bits.size() < 2) {
        throw std::invalid_argument("CKKS requires at least two coefficient moduli");
    }
    if (parameters.special_modulus_size >= parameters.coeff_modulus_bits.size()) {
        throw std::invalid_argument(
            "special_modulus_size must be smaller than coeff_modulus_bits size");
    }

    phantom::EncryptionParameters parms(phantom::scheme_type::ckks);
    parms.set_poly_modulus_degree(parameters.poly_modulus_degree);
    parms.set_coeff_modulus(phantom::arith::CoeffModulus::Create(
        parameters.poly_modulus_degree, parameters.coeff_modulus_bits));
    parms.set_special_modulus_size(parameters.special_modulus_size);
    parms.set_galois_elts(make_configured_galois_elts(parameters));
    return parms;
}

PhantomCkksRuntime::PhantomCkksRuntime(
    const PhantomCkksParameters& parameters)
    : parameters_(parameters),
      encryption_parameters_(make_phantom_ckks_encryption_parameters(parameters)),
      context_(encryption_parameters_),
      secret_key_(context_),
      encoder_(context_) {
    if (parameters_.generate_public_key) {
        public_key_ = secret_key_.gen_publickey(context_);
    }
    if (parameters_.generate_evaluation_keys) {
        relin_key_ = secret_key_.gen_relinkey(context_);
        galois_key_ = secret_key_.create_galois_keys(context_);
    }
}

std::size_t PhantomCkksRuntime::slot_count() const {
    return encoder_.slot_count();
}

std::vector<std::uint32_t> PhantomCkksRuntime::galois_elts_for_rotation_steps()
    const {
    return make_galois_elts(
        parameters_.poly_modulus_degree, parameters_.rotation_steps);
}

PhantomPlaintext PhantomCkksRuntime::encode(
    const std::vector<double>& values,
    double scale,
    std::size_t chain_index) {
    PhantomPlaintext plaintext;
    encoder_.encode(context_, values, scale, plaintext, chain_index);
    return plaintext;
}

PhantomPlaintext PhantomCkksRuntime::encode_complex(
    const std::vector<std::complex<double>>& values,
    double scale,
    std::size_t chain_index) {
    std::vector<cuDoubleComplex> phantom_values;
    phantom_values.reserve(values.size());
    for (const auto& value : values) {
        phantom_values.push_back(
            make_cuDoubleComplex(value.real(), value.imag()));
    }
    PhantomPlaintext plaintext;
    encoder_.encode(context_, phantom_values, scale, plaintext, chain_index);
    return plaintext;
}

std::vector<PhantomPlaintext> PhantomCkksRuntime::encode_complex_batch(
    const std::vector<std::vector<std::complex<double>>>& batches,
    double scale,
    std::size_t chain_index) {
    std::vector<PhantomPlaintext> plaintexts;
    plaintexts.reserve(batches.size());
    for (const auto& values : batches) {
        plaintexts.push_back(encode_complex(values, scale, chain_index));
    }
    return plaintexts;
}

std::vector<double> PhantomCkksRuntime::decode(
    const PhantomPlaintext& plaintext) {
    std::vector<double> values;
    encoder_.decode(context_, plaintext, values);
    return values;
}

std::vector<std::complex<double>> PhantomCkksRuntime::decode_complex(
    const PhantomPlaintext& plaintext) {
    std::vector<cuDoubleComplex> phantom_values;
    encoder_.decode(context_, plaintext, phantom_values);
    std::vector<std::complex<double>> values;
    values.reserve(phantom_values.size());
    for (const auto& value : phantom_values) {
        values.emplace_back(value.x, value.y);
    }
    return values;
}

std::vector<std::vector<std::complex<double>>>
PhantomCkksRuntime::decode_complex_batch(
    const std::vector<PhantomPlaintext>& plaintexts) {
    std::vector<std::vector<std::complex<double>>> batches;
    batches.reserve(plaintexts.size());
    for (const auto& plaintext : plaintexts) {
        batches.push_back(decode_complex(plaintext));
    }
    return batches;
}

PhantomCiphertext PhantomCkksRuntime::encrypt_symmetric(
    const PhantomPlaintext& plaintext) const {
    PhantomCiphertext ciphertext;
    secret_key_.encrypt_symmetric(context_, plaintext, ciphertext);
    return ciphertext;
}

std::vector<PhantomCiphertext> PhantomCkksRuntime::encrypt_symmetric_batch(
    const std::vector<PhantomPlaintext>& plaintexts) const {
    std::vector<PhantomCiphertext> ciphertexts;
    ciphertexts.reserve(plaintexts.size());
    for (const auto& plaintext : plaintexts) {
        ciphertexts.push_back(encrypt_symmetric(plaintext));
    }
    return ciphertexts;
}

PhantomCiphertext PhantomCkksRuntime::encrypt_asymmetric(
    const PhantomPlaintext& plaintext) {
    PhantomCiphertext ciphertext;
    public_key_.encrypt_asymmetric(context_, plaintext, ciphertext);
    return ciphertext;
}

PhantomPlaintext PhantomCkksRuntime::decrypt(
    const PhantomCiphertext& ciphertext) {
    PhantomPlaintext plaintext;
    secret_key_.decrypt(context_, ciphertext, plaintext);
    return plaintext;
}

std::vector<PhantomPlaintext> PhantomCkksRuntime::decrypt_batch(
    const std::vector<PhantomCiphertext>& ciphertexts) {
    std::vector<PhantomPlaintext> plaintexts;
    plaintexts.reserve(ciphertexts.size());
    for (const auto& ciphertext : ciphertexts) {
        plaintexts.push_back(decrypt(ciphertext));
    }
    return plaintexts;
}

std::vector<double> PhantomCkksRuntime::decrypt_decode(
    const PhantomCiphertext& ciphertext) {
    return decode(decrypt(ciphertext));
}

void PhantomCkksRuntime::add_inplace_batch(
    std::vector<PhantomCiphertext>& lhs,
    const std::vector<PhantomCiphertext>& rhs) const {
    if (lhs.size() != rhs.size()) {
        throw std::invalid_argument("Phantom add batch size mismatch");
    }
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        phantom::add_inplace(context_, lhs[i], rhs[i]);
    }
}

void PhantomCkksRuntime::multiply_inplace_batch(
    std::vector<PhantomCiphertext>& lhs,
    const std::vector<PhantomCiphertext>& rhs) const {
    if (lhs.size() != rhs.size()) {
        throw std::invalid_argument("Phantom multiply batch size mismatch");
    }
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        phantom::multiply_inplace(context_, lhs[i], rhs[i]);
    }
}

void PhantomCkksRuntime::relinearize_inplace_batch(
    std::vector<PhantomCiphertext>& ciphertexts) const {
    for (auto& ciphertext : ciphertexts) {
        phantom::relinearize_inplace(context_, ciphertext, relin_key_);
    }
}

void PhantomCkksRuntime::multiply_and_relin_inplace_batch(
    std::vector<PhantomCiphertext>& lhs,
    const std::vector<PhantomCiphertext>& rhs) const {
    if (lhs.size() != rhs.size()) {
        throw std::invalid_argument(
            "Phantom multiply/relinearize batch size mismatch");
    }
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        phantom::multiply_and_relin_inplace(
            context_, lhs[i], rhs[i], relin_key_);
    }
}

void PhantomCkksRuntime::multiply_relin_rescale_inplace_batch(
    std::vector<PhantomCiphertext>& lhs,
    std::vector<PhantomCiphertext>& rhs,
    double target_scale,
    bool force_target_scale,
    std::size_t target_chain_index) const {
    if (lhs.size() != rhs.size()) {
        throw std::invalid_argument(
            "Phantom multiply/relinearize/rescale batch size mismatch");
    }
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        if (lhs[i].chain_index() != target_chain_index) {
            phantom::mod_switch_to_inplace(
                context_, lhs[i], target_chain_index);
        }
        if (force_target_scale) {
            lhs[i].set_scale(target_scale);
            rhs[i].set_scale(target_scale);
        }
        phantom::multiply_and_relin_inplace(
            context_, lhs[i], rhs[i], relin_key_);
        phantom::rescale_to_next_inplace(context_, lhs[i]);
        if (force_target_scale) {
            lhs[i].set_scale(target_scale);
        }
    }
}

void PhantomCkksRuntime::rescale_to_next_inplace_batch(
    std::vector<PhantomCiphertext>& ciphertexts) const {
    for (auto& ciphertext : ciphertexts) {
        phantom::rescale_to_next_inplace(context_, ciphertext);
    }
}

void PhantomCkksRuntime::mod_switch_to_next_inplace_batch(
    std::vector<PhantomCiphertext>& ciphertexts) const {
    for (auto& ciphertext : ciphertexts) {
        phantom::mod_switch_to_next_inplace(context_, ciphertext);
    }
}

void PhantomCkksRuntime::apply_galois_inplace_batch(
    std::vector<PhantomCiphertext>& ciphertexts,
    std::uint32_t galois_elt) const {
    for (auto& ciphertext : ciphertexts) {
        phantom::apply_galois_inplace(
            context_, ciphertext, galois_elt, galois_key_);
    }
}

void PhantomCkksRuntime::apply_galois_inplace_many(
    std::vector<PhantomCiphertext>& ciphertexts,
    const std::vector<std::uint32_t>& galois_elts) const {
    if (ciphertexts.size() != galois_elts.size()) {
        throw std::invalid_argument("Phantom many-Galois batch size mismatch");
    }
    for (std::size_t i = 0; i < ciphertexts.size(); ++i) {
        phantom::apply_galois_inplace(
            context_, ciphertexts[i], galois_elts[i], galois_key_);
    }
}

void PhantomCkksRuntime::rotate_inplace_batch(
    std::vector<PhantomCiphertext>& ciphertexts,
    int steps) const {
    for (auto& ciphertext : ciphertexts) {
        phantom::rotate_inplace(context_, ciphertext, steps, galois_key_);
    }
}

void PhantomCkksRuntime::hoisted_rotate_sum_inplace_batch(
    std::vector<PhantomCiphertext>& ciphertexts,
    const std::vector<int>& steps,
    bool add_original) const {
    if (steps.empty()) {
        return;
    }
    for (auto& ciphertext : ciphertexts) {
        PhantomCiphertext original;
        if (add_original) {
            original = ciphertext;
        }
        phantom::hoisting_inplace(
            context_, ciphertext, galois_key_, steps);
        if (add_original) {
            original.set_scale(ciphertext.scale());
            phantom::add_inplace(context_, ciphertext, original);
        }
    }
}

std::vector<std::uint8_t> PhantomCkksRuntime::save_secret_key() const {
    std::ostringstream stream(std::ios::out | std::ios::binary);
    secret_key_.save(stream);
    const std::string payload = stream.str();
    return std::vector<std::uint8_t>(payload.begin(), payload.end());
}

void PhantomCkksRuntime::load_secret_key(
    const std::vector<std::uint8_t>& payload) {
    const std::string bytes(payload.begin(), payload.end());
    std::istringstream stream(bytes, std::ios::in | std::ios::binary);
    secret_key_.load(stream);
    if (!stream) {
        throw std::runtime_error("failed to load Phantom secret key payload");
    }
    if (parameters_.generate_public_key) {
        public_key_ = secret_key_.gen_publickey(context_);
    }
    if (parameters_.generate_evaluation_keys) {
        relin_key_ = secret_key_.gen_relinkey(context_);
        galois_key_ = secret_key_.create_galois_keys(context_);
    }
}

gpu::GpuCkksContext make_gpu_ckks_context_from_phantom(
    const PhantomContext& context,
    std::size_t chain_index) {
    const auto& context_data = context.get_context_data(chain_index);
    const auto& parms = context_data.parms();
    const auto& coeff_modulus = parms.coeff_modulus();

    std::vector<std::uint64_t> coeff_moduli;
    coeff_moduli.reserve(coeff_modulus.size());
    for (const auto& modulus : coeff_modulus) {
        coeff_moduli.push_back(modulus.value());
    }
    return gpu::make_gpu_ckks_context_from_moduli(
        parms.poly_modulus_degree(), coeff_moduli);
}

gpu::GpuDeviceRlweCiphertext import_phantom_ciphertext_to_gpu(
    const PhantomCiphertext& ciphertext) {
    if (ciphertext.size() == 0 || ciphertext.data() == nullptr) {
        throw std::invalid_argument("cannot import an empty Phantom ciphertext");
    }
    gpu::GpuDeviceRlweCiphertext imported(
        ciphertext.size(),
        ciphertext.poly_modulus_degree(),
        ciphertext.coeff_modulus_size());
    imported.is_ntt_form = ciphertext.is_ntt_form();
    imported.scale = ciphertext.scale();
    check_cuda_runtime(
        cudaMemcpyAsync(
            imported.data(),
            ciphertext.data(),
            imported.word_count() * sizeof(std::uint64_t),
            cudaMemcpyDeviceToDevice,
            cudaStreamPerThread),
        "copy Phantom ciphertext to Chameleon GPU ciphertext");
    check_cuda_runtime(
        cudaStreamSynchronize(cudaStreamPerThread),
        "synchronize Phantom ciphertext import");
    return imported;
}

void export_gpu_ciphertext_to_phantom(
    const PhantomContext& context,
    const gpu::GpuDeviceRlweCiphertext& ciphertext,
    std::size_t chain_index,
    PhantomCiphertext& destination) {
    if (ciphertext.empty() || ciphertext.component_count() == 0) {
        throw std::invalid_argument("cannot export an empty GPU ciphertext");
    }
    check_cuda_runtime(
        cudaStreamSynchronize(cudaStreamLegacy),
        "synchronize Chameleon ciphertext producer");
    destination.resize(
        context, chain_index, ciphertext.component_count(), cudaStreamPerThread);
    destination.set_scale(ciphertext.scale);
    destination.set_ntt_form(ciphertext.is_ntt_form);
    check_cuda_runtime(
        cudaMemcpyAsync(
            destination.data(),
            ciphertext.data(),
            ciphertext.word_count() * sizeof(std::uint64_t),
            cudaMemcpyDeviceToDevice,
            cudaStreamPerThread),
        "copy Chameleon GPU ciphertext to Phantom ciphertext");
    check_cuda_runtime(
        cudaStreamSynchronize(cudaStreamPerThread),
        "synchronize Phantom ciphertext export");
}

}  // namespace ckks_matrix::phantom_runtime
