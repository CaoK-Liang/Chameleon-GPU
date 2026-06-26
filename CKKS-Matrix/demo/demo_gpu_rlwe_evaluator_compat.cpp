#include "algorithm2.hpp"
#include "native_gpu_ckks_backend.hpp"
#include "seal_gpu_ckks_backend.hpp"

#include <seal/seal.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

seal::SEALContext make_context() {
    seal::EncryptionParameters parms(seal::scheme_type::ckks);
    parms.set_poly_modulus_degree(8192);
    parms.set_coeff_modulus(
        seal::CoeffModulus::Create(8192, {60, 40, 40, 60}));
    return seal::SEALContext(parms, true, seal::sec_level_type::none);
}

seal::Ciphertext encrypt_test_vector(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    double scale,
    double offset) {
    seal::CKKSEncoder encoder(context);
    std::vector<double> values(encoder.slot_count(), 0.0);
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = std::sin(static_cast<double>(i) * 0.03125 + offset) * 0.5;
    }

    seal::Plaintext plain;
    encoder.encode(values, scale, plain);
    seal::Encryptor encryptor(context, public_key);
    seal::Ciphertext encrypted;
    encryptor.encrypt(plain, encrypted);
    return encrypted;
}

void require_ciphertext_equal(
    const std::string& name,
    const seal::Ciphertext& actual,
    const seal::Ciphertext& expected) {
    if (actual.size() != expected.size())
        throw std::runtime_error(name + " component count mismatch");
    if (actual.parms_id() != expected.parms_id())
        throw std::runtime_error(name + " parms_id mismatch");
    if (actual.is_ntt_form() != expected.is_ntt_form())
        throw std::runtime_error(name + " NTT form mismatch");
    if (actual.poly_modulus_degree() != expected.poly_modulus_degree() ||
        actual.coeff_modulus_size() != expected.coeff_modulus_size())
        throw std::runtime_error(name + " shape mismatch");
    if (actual.scale() != expected.scale())
        throw std::runtime_error(name + " scale mismatch");

    const std::size_t words =
        actual.poly_modulus_degree() * actual.coeff_modulus_size();
    for (std::size_t component = 0; component < actual.size(); ++component) {
        const auto* a = actual.data(component);
        const auto* e = expected.data(component);
        for (std::size_t i = 0; i < words; ++i) {
            if (a[i] != e[i]) {
                std::cerr << name << " mismatch at component=" << component
                          << ", word=" << i << ": actual=" << a[i]
                          << ", expected=" << e[i] << '\n';
                throw std::runtime_error(name + " data mismatch");
            }
        }
    }
    std::cout << name << " ok, components=" << actual.size()
              << ", words_per_component=" << words << '\n';
}

void require_vector_equal(
    const std::string& name,
    const std::vector<std::uint64_t>& actual,
    const std::vector<std::uint64_t>& expected) {
    if (actual.size() != expected.size()) {
        throw std::runtime_error(name + " size mismatch");
    }
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            std::cerr << name << " mismatch at word=" << i
                      << ": actual=" << actual[i]
                      << ", expected=" << expected[i] << '\n';
            throw std::runtime_error(name + " data mismatch");
        }
    }
    std::cout << name << " ok, words=" << actual.size() << '\n';
}

}  // namespace

int main() {
    setenv("HIPPO_CUDA_SEAL_NTT", "1", 1);
    setenv("HIPPO_CUDA_KEYSWITCH", "1", 1);
    setenv("HIPPO_CUDA_KEYSWITCH_BATCH", "1", 1);

    auto context = make_context();
    seal::KeyGenerator keygen(context);
    seal::SecretKey secret_key = keygen.secret_key();
    seal::PublicKey public_key;
    keygen.create_public_key(public_key);
    seal::RelinKeys relin_keys;
    keygen.create_relin_keys(relin_keys);

    const auto* galois_tool = context.key_context_data()->galois_tool();
    const std::uint32_t rotate_one_elt = galois_tool->get_elt_from_step(1);
    seal::GaloisKeys galois_keys;
    keygen.create_galois_keys(std::vector<std::uint32_t>{rotate_one_elt}, galois_keys);

    const double scale = std::pow(2.0, 40);
    auto lhs = encrypt_test_vector(context, public_key, scale, 0.0);
    auto rhs = encrypt_test_vector(context, public_key, scale, 0.7);

    seal::Evaluator evaluator(context);
    seal::Ciphertext expected_product;
    evaluator.multiply(lhs, rhs, expected_product);
    evaluator.relinearize_inplace(expected_product, relin_keys);

    auto gpu_lhs = ckks_matrix::upload_seal_ciphertexts_to_gpu_rlwe(context, {lhs});
    auto gpu_rhs = ckks_matrix::upload_seal_ciphertexts_to_gpu_rlwe(context, {rhs});
    const auto backend_parms_id =
        ckks_matrix::to_gpu_backend_parms_id(gpu_lhs.parms_id);
    auto context_data = context.get_context_data(gpu_lhs.parms_id);
    if (!context_data) {
        throw std::runtime_error("invalid GPU lhs parms_id");
    }
    ckks_matrix::NativeGpuCkksLevelSpec native_level;
    native_level.parms_id = backend_parms_id;
    native_level.poly_modulus_degree =
        context_data->parms().poly_modulus_degree();
    native_level.coeff_moduli =
        ckks_matrix::coeff_moduli(context, gpu_lhs.parms_id);
    native_level.chain_index = context_data->chain_index();
    ckks_matrix::NativeGpuCkksBackend native_backend(
        {native_level}, backend_parms_id);
    const std::size_t secret_key_words =
        native_level.poly_modulus_degree * native_level.coeff_moduli.size();
    std::vector<std::uint64_t> secret_key_ntt(secret_key_words, 0);
    std::copy(secret_key.data().data(),
              secret_key.data().data() +
                  static_cast<std::ptrdiff_t>(secret_key_words),
              secret_key_ntt.begin());
    native_backend.set_secret_key_ntt(backend_parms_id, secret_key_ntt);
    ckks_matrix::SealGpuCkksBackend seal_backend(
        context, &secret_key, &public_key);
    const auto zero_components =
        seal_backend.encrypt_zero_rlwe(backend_parms_id, scale);
    if (zero_components.size() < 2 ||
        zero_components.front().size() != secret_key_words) {
        throw std::runtime_error("seal GPU backend encrypt_zero shape mismatch");
    }
    std::cout << "seal_gpu_backend_encrypt_zero ok, components="
              << zero_components.size() << ", words_per_component="
              << zero_components.front().size() << '\n';
    const auto seal_decrypted_ntt =
        ckks_matrix::decrypt_gpu_rlwe_ciphertext_to_ntt_poly(
            seal_backend, backend_parms_id, *gpu_lhs.ciphertexts.front());
    const auto native_decrypted_ntt =
        ckks_matrix::decrypt_gpu_rlwe_ciphertext_to_ntt_poly(
            native_backend, backend_parms_id, *gpu_lhs.ciphertexts.front());
    require_vector_equal(
        "native_gpu_backend_decrypt_ntt", native_decrypted_ntt,
        seal_decrypted_ntt);

    auto gpu_product = ckks_matrix::multiply_and_relinearize_gpu_rlwe_ciphertexts_ntt(
        context, gpu_lhs, gpu_rhs, relin_keys);
    auto actual_products =
        ckks_matrix::materialize_gpu_rlwe_ciphertexts(context, gpu_product);
    require_ciphertext_equal(
        "gpu_multiply_relinearize", actual_products.front(), expected_product);

    seal::Ciphertext expected_rotation;
    evaluator.rotate_vector(lhs, 1, galois_keys, expected_rotation);
    auto gpu_rotation = ckks_matrix::rotate_gpu_rlwe_ciphertexts(
        context, gpu_lhs, 1, galois_keys);
    auto actual_rotations =
        ckks_matrix::materialize_gpu_rlwe_ciphertexts(context, gpu_rotation);
    require_ciphertext_equal(
        "gpu_rotate_vector_step_1", actual_rotations.front(), expected_rotation);

    seal::Ciphertext expected_mod_switch;
    evaluator.mod_switch_to_next(lhs, expected_mod_switch);
    auto gpu_mod_switched = ckks_matrix::mod_switch_gpu_rlwe_ciphertexts_to(
        context, gpu_lhs, expected_mod_switch.parms_id());
    auto actual_mod_switched =
        ckks_matrix::materialize_gpu_rlwe_ciphertexts(context, gpu_mod_switched);
    require_ciphertext_equal(
        "gpu_mod_switch_to_next", actual_mod_switched.front(),
        expected_mod_switch);

    seal::CKKSEncoder encoder(context);
    seal::Plaintext constant_plain;
    encoder.encode(0.125, lhs.parms_id(), lhs.scale(), constant_plain);
    seal::Ciphertext expected_plain_product;
    evaluator.multiply_plain(lhs, constant_plain, expected_plain_product);
    evaluator.rescale_to_next_inplace(expected_plain_product);
    auto gpu_plain_product =
        ckks_matrix::multiply_plain_gpu_rlwe_ciphertexts_ntt(
            context, gpu_lhs, constant_plain);
    auto gpu_plain_rescaled =
        ckks_matrix::rescale_gpu_rlwe_ciphertexts_to_next(
            context, gpu_plain_product);
    auto actual_plain_products =
        ckks_matrix::materialize_gpu_rlwe_ciphertexts(
            context, gpu_plain_rescaled);
    require_ciphertext_equal(
        "gpu_multiply_plain_rescale", actual_plain_products.front(),
        expected_plain_product);

    std::cout << "GPU RLWE evaluator compatibility checks passed.\n";
    return 0;
}
