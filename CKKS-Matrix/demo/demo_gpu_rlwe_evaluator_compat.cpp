#include "algorithm2.hpp"
#include "native_gpu_ckks_backend.hpp"
#include "seal_gpu_ckks_backend.hpp"

#include <seal/seal.h>
#include <seal/util/ntt.h>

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

seal::SEALContext make_softmax_like_context() {
    seal::EncryptionParameters parms(seal::scheme_type::ckks);
    parms.set_poly_modulus_degree(16384);
    parms.set_coeff_modulus(seal::CoeffModulus::Create(
        16384, {58, 40, 41, 41, 41, 41, 41, 42, 39, 39, 39, 58}));
    return seal::SEALContext(parms, true, seal::sec_level_type::none);
}

seal::SEALContext make_layernorm_like_context() {
    seal::EncryptionParameters parms(seal::scheme_type::ckks);
    parms.set_poly_modulus_degree(16384);
    parms.set_coeff_modulus(seal::CoeffModulus::Create(
        16384, {58, 42, 42, 42, 42, 42, 42, 53, 53, 40, 58}));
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

std::uint64_t centered_abs(std::uint64_t value, std::uint64_t modulus) {
    if (value > modulus / 2) {
        return modulus - value;
    }
    return value;
}

std::uint64_t modular_distance(
    std::uint64_t lhs,
    std::uint64_t rhs,
    std::uint64_t modulus) {
    const std::uint64_t diff =
        lhs >= rhs ? lhs - rhs : modulus - (rhs - lhs);
    return centered_abs(diff, modulus);
}

void require_small_native_zero_noise(
    const std::string& name,
    const std::vector<std::uint64_t>& coeffs,
    const std::vector<std::uint64_t>& moduli,
    std::size_t degree,
    std::uint64_t bound) {
    if (coeffs.size() != degree * moduli.size()) {
        throw std::runtime_error(name + " shape mismatch");
    }
    std::uint64_t max_abs = 0;
    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
        const std::uint64_t modulus = moduli[tower];
        const std::size_t base = tower * degree;
        for (std::size_t coeff = 0; coeff < degree; ++coeff) {
            max_abs = std::max(
                max_abs, centered_abs(coeffs[base + coeff], modulus));
        }
    }
    if (max_abs > bound) {
        std::cerr << name << " max_abs_noise=" << max_abs
                  << " bound=" << bound << '\n';
        throw std::runtime_error(name + " noise bound exceeded");
    }
    std::cout << name << " ok, max_abs_noise=" << max_abs << '\n';
}

void require_plaintext_plus_native_zero(
    const std::string& name,
    const std::vector<std::uint64_t>& actual_coeffs,
    const std::vector<std::uint64_t>& expected_coeffs,
    const std::vector<std::uint64_t>& moduli,
    std::size_t degree,
    std::uint64_t bound) {
    if (actual_coeffs.size() != expected_coeffs.size() ||
        actual_coeffs.size() != degree * moduli.size()) {
        throw std::runtime_error(name + " shape mismatch");
    }
    std::uint64_t max_error = 0;
    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
        const std::uint64_t modulus = moduli[tower];
        const std::size_t base = tower * degree;
        for (std::size_t coeff = 0; coeff < degree; ++coeff) {
            max_error = std::max(
                max_error,
                modular_distance(actual_coeffs[base + coeff],
                                 expected_coeffs[base + coeff], modulus));
        }
    }
    if (max_error > bound) {
        std::cerr << name << " max_error=" << max_error
                  << " bound=" << bound << '\n';
        throw std::runtime_error(name + " error bound exceeded");
    }
    std::cout << name << " ok, max_error=" << max_error << '\n';
}

void require_decoded_slots_close(
    const std::string& name,
    const seal::SEALContext& context,
    ckks_matrix::GpuBackendParmsId parms_id,
    const ckks_matrix::GpuCkksPlaintext& plain,
    const std::vector<std::complex<double>>& expected,
    double tolerance) {
    seal::Plaintext seal_plain;
    seal_plain.resize(plain.coeffs.size());
    std::copy(plain.coeffs.begin(), plain.coeffs.end(), seal_plain.data());
    seal_plain.parms_id() = ckks_matrix::to_seal_parms_id(parms_id);
    seal_plain.scale() = plain.scale;

    seal::CKKSEncoder encoder(context);
    std::vector<std::complex<double>> decoded;
    encoder.decode(seal_plain, decoded);
    if (decoded.size() < expected.size()) {
        throw std::runtime_error(name + " decoded slot count mismatch");
    }

    double max_error = 0.0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        max_error = std::max(max_error, std::abs(decoded[i] - expected[i]));
    }
    if (max_error > tolerance) {
        std::cerr << name << " max_error=" << max_error
                  << " tolerance=" << tolerance << '\n';
        std::size_t max_decoded_index = 0;
        double max_decoded_abs = 0.0;
        for (std::size_t i = 0; i < decoded.size(); ++i) {
            const double magnitude = std::abs(decoded[i]);
            if (magnitude > max_decoded_abs) {
                max_decoded_abs = magnitude;
                max_decoded_index = i;
            }
        }
        std::cerr << "  max_decoded slot[" << max_decoded_index
                  << "]=" << decoded[max_decoded_index]
                  << " abs=" << max_decoded_abs << '\n';
        for (std::size_t i = 0; i < std::min<std::size_t>(4, expected.size());
             ++i) {
            std::cerr << "  slot[" << i << "] decoded=" << decoded[i]
                      << " expected=" << expected[i] << '\n';
        }
        throw std::runtime_error(name + " decoded error too large");
    }
    std::cout << name << " ok, max_error=" << max_error << '\n';
}

void require_backend_decoded_slots_close(
    const std::string& name,
    const ckks_matrix::GpuCkksBackend& backend,
    ckks_matrix::GpuBackendParmsId parms_id,
    const ckks_matrix::GpuCkksPlaintext& plain,
    const std::vector<std::complex<double>>& expected,
    double tolerance) {
    const auto decoded = backend.decode_slots_from_ntt_poly(
        parms_id, plain.coeffs, plain.scale);
    if (decoded.size() < expected.size()) {
        throw std::runtime_error(name + " backend decoded slot count mismatch");
    }

    double max_error = 0.0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        max_error = std::max(max_error, std::abs(decoded[i] - expected[i]));
    }
    if (max_error > tolerance) {
        std::cerr << name << " max_error=" << max_error
                  << " tolerance=" << tolerance << '\n';
        for (std::size_t i = 0; i < std::min<std::size_t>(4, expected.size());
             ++i) {
            std::cerr << "  slot[" << i << "] decoded=" << decoded[i]
                      << " expected=" << expected[i] << '\n';
        }
        throw std::runtime_error(name + " backend decoded error too large");
    }
    std::cout << name << " ok, max_error=" << max_error << '\n';
}

std::vector<std::complex<double>> decode_ntt_plain(
    const seal::SEALContext& context,
    ckks_matrix::GpuBackendParmsId parms_id,
    double scale,
    const std::vector<std::uint64_t>& plain_ntt) {
    seal::Plaintext plain;
    plain.resize(plain_ntt.size());
    std::copy(plain_ntt.begin(), plain_ntt.end(), plain.data());
    plain.parms_id() = ckks_matrix::to_seal_parms_id(parms_id);
    plain.scale() = scale;
    seal::CKKSEncoder encoder(context);
    std::vector<std::complex<double>> decoded;
    encoder.decode(plain, decoded);
    return decoded;
}

std::vector<double> make_half_pack_imag_signs(std::size_t ring_degree) {
    const std::size_t slots = ring_degree / 2;
    const std::uint64_t m = static_cast<std::uint64_t>(ring_degree) << 1U;
    const std::uint64_t generator = ckks_matrix::seal_ckks_slot_generator();
    std::uint64_t pos = 1;
    std::vector<double> signs(slots, 1.0);
    for (std::size_t i = 0; i < slots; ++i) {
        signs[i] = (pos % 4 == 1) ? 1.0 : -1.0;
        pos = (pos * generator) % m;
    }
    return signs;
}

std::uint64_t splitmix64_for_test(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double sample_unit_mask_for_test(std::uint64_t& state) {
    const std::uint64_t bits = splitmix64_for_test(state);
    const int centered = static_cast<int>(bits % 2000001ULL) - 1000000;
    return static_cast<double>(centered) / 1000000.0;
}

void require_half_packed_bridge_close(
    const std::string& name,
    const seal::SEALContext& context,
    const ckks_matrix::GpuCkksBackend& backend,
    const seal::PublicKey& public_key,
    ckks_matrix::GpuBackendParmsId parms_id,
    const std::vector<double>& real_values,
    const std::vector<double>& imag_values,
    const std::vector<double>& real_masks,
    const std::vector<double>& imag_masks,
    double scale,
    double tolerance) {
    if (real_values.size() != imag_values.size() ||
        real_values.size() != real_masks.size() ||
        real_values.size() != imag_masks.size()) {
        throw std::invalid_argument("half-packed test vector size mismatch");
    }
    const auto level = backend.level_info(parms_id);
    const std::size_t slots = level.poly_modulus_degree / 2;
    if (real_values.size() != slots) {
        throw std::invalid_argument("half-packed test slot count mismatch");
    }

    seal::CKKSEncoder encoder(context);
    seal::Encryptor encryptor(context, public_key);
    seal::Plaintext real_plain;
    seal::Plaintext imag_plain;
    encoder.encode(real_values, ckks_matrix::to_seal_parms_id(parms_id),
                   scale, real_plain);
    encoder.encode(imag_values, ckks_matrix::to_seal_parms_id(parms_id),
                   scale, imag_plain);
    seal::Ciphertext real_ct;
    seal::Ciphertext imag_ct;
    encryptor.encrypt(real_plain, real_ct);
    encryptor.encrypt(imag_plain, imag_ct);
    auto gpu_pair = ckks_matrix::upload_seal_ciphertexts_to_gpu_rlwe(
        context, {real_ct, imag_ct});

    auto packed = ckks_matrix::select_gpu_rlwe_ciphertext(gpu_pair, 0);
    std::vector<std::complex<double>> real_mask_slots(slots);
    std::vector<std::complex<double>> imag_mask_slots(slots);
    for (std::size_t i = 0; i < slots; ++i) {
        real_mask_slots[i] = {real_masks[i], 0.0};
        imag_mask_slots[i] = {imag_masks[i], 0.0};
    }
    const auto real_mask_plain =
        backend.encode_slots(parms_id, real_mask_slots, scale);
    ckks_matrix::add_plain_to_gpu_rlwe_ciphertexts_inplace(
        backend, packed, real_mask_plain);

    auto masked_imag = ckks_matrix::select_gpu_rlwe_ciphertext(gpu_pair, 1);
    const auto imag_mask_plain =
        backend.encode_slots(parms_id, imag_mask_slots, scale);
    ckks_matrix::add_plain_to_gpu_rlwe_ciphertexts_inplace(
        backend, masked_imag, imag_mask_plain);
    ckks_matrix::multiply_by_x_power_gpu_rlwe_ciphertexts_inplace(
        backend, masked_imag, level.poly_modulus_degree / 2);
    packed = ckks_matrix::add_gpu_rlwe_ciphertexts(
        backend, packed, masked_imag);

    const auto plain_ntt = ckks_matrix::decrypt_gpu_rlwe_ciphertext_to_ntt_poly(
        backend, parms_id, *packed.ciphertexts.front());
    const auto decoded = decode_ntt_plain(context, parms_id, scale, plain_ntt);
    const auto imag_signs =
        make_half_pack_imag_signs(level.poly_modulus_degree);

    double max_error = 0.0;
    for (std::size_t i = 0; i < slots; ++i) {
        const double opened_real = decoded[i].real() - real_masks[i];
        const double opened_imag =
            imag_signs[i] * decoded[i].imag() - imag_masks[i];
        max_error = std::max(
            max_error, std::abs(opened_real - real_values[i]));
        max_error = std::max(
            max_error, std::abs(opened_imag - imag_values[i]));
    }
    if (max_error > tolerance) {
        std::cerr << name << " max_error=" << max_error
                  << " tolerance=" << tolerance
                  << " first_decoded=" << decoded.front() << '\n';
        throw std::runtime_error(name + " half-packed bridge mismatch");
    }
    std::cout << name << " ok, max_error=" << max_error << '\n';
}

ckks_matrix::NativeGpuCkksBackend make_native_backend_from_context(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key) {
    std::vector<ckks_matrix::NativeGpuCkksLevelSpec> levels;
    ckks_matrix::GpuBackendParmsId first_parms_id{};
    for (auto context_data = context.first_context_data(); context_data;
         context_data = context_data->next_context_data()) {
        ckks_matrix::GpuBackendParmsId parms_id =
            ckks_matrix::to_gpu_backend_parms_id(context_data->parms_id());
        if (levels.empty()) {
            first_parms_id = parms_id;
        }
        ckks_matrix::NativeGpuCkksLevelSpec level;
        level.parms_id = parms_id;
        level.poly_modulus_degree =
            context_data->parms().poly_modulus_degree();
        level.chain_index = context_data->chain_index();
        level.slot_generator = ckks_matrix::seal_ckks_slot_generator();
        for (const auto& modulus : context_data->parms().coeff_modulus()) {
            level.coeff_moduli.push_back(modulus.value());
        }
        levels.push_back(std::move(level));
    }
    ckks_matrix::NativeGpuCkksBackend backend(levels, first_parms_id);
    for (const auto& level : levels) {
        const std::size_t words =
            level.poly_modulus_degree * level.coeff_moduli.size();
        std::vector<std::uint64_t> secret_key_ntt(words, 0);
        std::copy(secret_key.data().data(),
                  secret_key.data().data() +
                      static_cast<std::ptrdiff_t>(words),
                  secret_key_ntt.begin());
        backend.set_secret_key_ntt(level.parms_id, std::move(secret_key_ntt));
    }
    return backend;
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
    native_level.slot_generator = ckks_matrix::seal_ckks_slot_generator();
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
    std::vector<std::uint64_t> ntt_probe(secret_key_words, 0);
    for (std::size_t tower = 0; tower < native_level.coeff_moduli.size();
         ++tower) {
        const auto modulus = native_level.coeff_moduli[tower];
        const std::size_t base = tower * native_level.poly_modulus_degree;
        for (std::size_t coeff = 0; coeff < native_level.poly_modulus_degree;
             ++coeff) {
            ntt_probe[base + coeff] =
                (static_cast<std::uint64_t>(coeff * 17 + tower * 29 + 3) %
                 modulus);
        }
    }
    const auto native_ntt_probe =
        native_backend.encode_coefficients(
            backend_parms_id, ntt_probe, scale, true).coeffs;
    auto cpu_ntt_probe = ntt_probe;
    seal::util::ntt_negacyclic_harvey(
        seal::util::RNSIter(
            cpu_ntt_probe.data(), native_level.poly_modulus_degree),
        native_level.coeff_moduli.size(),
        context_data->small_ntt_tables());
    require_vector_equal(
        "native_gpu_backend_encode_coefficients_ntt", native_ntt_probe,
        cpu_ntt_probe);
    std::vector<std::complex<double>> slot_values(
        native_level.poly_modulus_degree / 2, {0.0, 0.0});
    for (std::size_t i = 0; i < slot_values.size(); ++i) {
        const double x = static_cast<double>(i);
        slot_values[i] = {
            std::sin(x * 0.017 + 0.2) * 0.25,
            std::cos(x * 0.013 - 0.4) * 0.125};
    }
    const auto seal_slots =
        seal_backend.encode_slots(backend_parms_id, slot_values, scale);
    const auto native_slots =
        native_backend.encode_slots(backend_parms_id, slot_values, scale);
    if (native_slots.parms_id != seal_slots.parms_id ||
        native_slots.scale != seal_slots.scale ||
        native_slots.is_ntt_form != seal_slots.is_ntt_form) {
        throw std::runtime_error("native GPU slot encoder metadata mismatch");
    }
    require_decoded_slots_close(
        "native_gpu_backend_encode_slots", context, backend_parms_id,
        native_slots, slot_values, 1e-6);
    const auto native_zero_components =
        native_backend.encrypt_zero_rlwe(backend_parms_id, scale);
    if (native_zero_components.size() != 2 ||
        native_zero_components.front().size() != secret_key_words ||
        native_zero_components.back().size() != secret_key_words) {
        throw std::runtime_error(
            "native GPU backend encrypt_zero shape mismatch");
    }
    const auto native_zero_coeffs =
        native_backend.decrypt_rlwe_to_coeffs(
            backend_parms_id, native_zero_components, scale);
    require_small_native_zero_noise(
        "native_gpu_backend_encrypt_zero", native_zero_coeffs,
        native_level.coeff_moduli, native_level.poly_modulus_degree, 8);
    std::vector<std::uint64_t> message_coeffs(secret_key_words, 0);
    for (std::size_t coeff = 0; coeff < native_level.poly_modulus_degree;
         ++coeff) {
        const int signed_value =
            static_cast<int>(coeff % 17) - 8;
        for (std::size_t tower = 0; tower < native_level.coeff_moduli.size();
             ++tower) {
            const auto modulus = native_level.coeff_moduli[tower];
            const auto magnitude = static_cast<std::uint64_t>(
                std::abs(signed_value)) % modulus;
            message_coeffs[tower * native_level.poly_modulus_degree + coeff] =
                signed_value >= 0 || magnitude == 0 ? magnitude
                                                    : modulus - magnitude;
        }
    }
    const auto message_ntt =
        native_backend.encode_coefficients(
            backend_parms_id, message_coeffs, scale, true).coeffs;
    auto native_message_components = native_zero_components;
    for (std::size_t tower = 0; tower < native_level.coeff_moduli.size();
         ++tower) {
        const auto modulus = native_level.coeff_moduli[tower];
        const std::size_t base = tower * native_level.poly_modulus_degree;
        for (std::size_t coeff = 0; coeff < native_level.poly_modulus_degree;
             ++coeff) {
            const std::size_t index = base + coeff;
            native_message_components[0][index] += message_ntt[index];
            if (native_message_components[0][index] >= modulus ||
                native_message_components[0][index] < message_ntt[index]) {
                native_message_components[0][index] -= modulus;
            }
        }
    }
    const auto native_message_coeffs =
        native_backend.decrypt_rlwe_to_coeffs(
            backend_parms_id, native_message_components, scale);
    require_plaintext_plus_native_zero(
        "native_gpu_backend_encrypt_zero_plus_plain", native_message_coeffs,
        message_coeffs, native_level.coeff_moduli,
        native_level.poly_modulus_degree, 8);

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

    {
        auto softmax_context = make_softmax_like_context();
        seal::KeyGenerator softmax_keygen(softmax_context);
        const seal::SecretKey softmax_secret_key =
            softmax_keygen.secret_key();
        seal::PublicKey softmax_public_key;
        softmax_keygen.create_public_key(softmax_public_key);
        ckks_matrix::SealGpuCkksBackend softmax_seal_backend(
            softmax_context, &softmax_secret_key, nullptr);
        auto softmax_native_backend = make_native_backend_from_context(
            softmax_context, softmax_secret_key);
        const double softmax_scale = std::pow(2.0, 38);
        seal::CKKSEncoder softmax_encoder(softmax_context);
        std::vector<double> decrypt_probe_values(
            softmax_encoder.slot_count(), 0.0);
        for (std::size_t i = 0; i < decrypt_probe_values.size(); ++i) {
            decrypt_probe_values[i] =
                std::sin(static_cast<double>(i) * 0.005 + 0.4) * 0.25;
        }
        seal::Plaintext decrypt_probe_plain;
        softmax_encoder.encode(
            decrypt_probe_values, softmax_scale, decrypt_probe_plain);
        seal::Encryptor softmax_encryptor(
            softmax_context, softmax_public_key);
        seal::Evaluator softmax_evaluator(softmax_context);
        seal::Ciphertext decrypt_probe_ct;
        softmax_encryptor.encrypt(decrypt_probe_plain, decrypt_probe_ct);
        for (auto context_data = softmax_context.first_context_data();
             context_data; context_data = context_data->next_context_data()) {
            const auto parms_id =
                ckks_matrix::to_gpu_backend_parms_id(context_data->parms_id());
            const std::size_t slots =
                context_data->parms().poly_modulus_degree() / 2;
            std::vector<std::complex<double>> softmax_slots(
                slots, {0.0, 0.0});
            for (std::size_t i = 0; i < slots; ++i) {
                const double x = static_cast<double>(i);
                softmax_slots[i] = {
                    std::sin(x * 0.007 + 0.1) * 0.75,
                    std::cos(x * 0.011 - 0.3) * 0.5};
            }
            const auto seal_plain = softmax_seal_backend.encode_slots(
                parms_id, softmax_slots, softmax_scale);
            const auto native_plain = softmax_native_backend.encode_slots(
                parms_id, softmax_slots, softmax_scale);
            if (native_plain.parms_id != seal_plain.parms_id ||
                native_plain.scale != seal_plain.scale ||
                native_plain.is_ntt_form != seal_plain.is_ntt_form) {
                throw std::runtime_error(
                    "softmax-like native slot encoder metadata mismatch");
            }
            require_decoded_slots_close(
                "native_gpu_backend_encode_slots_softmax_like",
                softmax_context, parms_id, native_plain, softmax_slots, 1e-6);
            require_backend_decoded_slots_close(
                "seal_gpu_backend_decode_slots_softmax_like",
                softmax_seal_backend, parms_id, seal_plain, softmax_slots, 1e-6);
            require_backend_decoded_slots_close(
                "native_gpu_backend_decode_slots_softmax_like",
                softmax_native_backend, parms_id, native_plain, softmax_slots,
                1e-6);
            seal::Ciphertext switched_probe = decrypt_probe_ct;
            softmax_evaluator.mod_switch_to_inplace(
                switched_probe, context_data->parms_id());
            auto gpu_probe =
                ckks_matrix::upload_seal_ciphertexts_to_gpu_rlwe(
                    softmax_context, {switched_probe});
            const auto seal_decrypted =
                ckks_matrix::decrypt_gpu_rlwe_ciphertext_to_ntt_poly(
                    softmax_seal_backend, parms_id,
                    *gpu_probe.ciphertexts.front());
            const auto native_decrypted =
                ckks_matrix::decrypt_gpu_rlwe_ciphertext_to_ntt_poly(
                    softmax_native_backend, parms_id,
                    *gpu_probe.ciphertexts.front());
            require_vector_equal(
                "native_gpu_backend_decrypt_ntt_softmax_like",
                native_decrypted, seal_decrypted);
        }
        auto last_context_data = softmax_context.first_context_data();
        while (last_context_data && last_context_data->next_context_data()) {
            last_context_data = last_context_data->next_context_data();
        }
        if (!last_context_data) {
            throw std::runtime_error("softmax-like context has no last level");
        }
        const auto last_parms_id =
            ckks_matrix::to_gpu_backend_parms_id(
                last_context_data->parms_id());
        const std::size_t half_pack_slots =
            last_context_data->parms().poly_modulus_degree() / 2;
        std::vector<double> real_values(half_pack_slots, 0.0);
        std::vector<double> imag_values(half_pack_slots, 0.0);
        std::vector<double> real_masks(half_pack_slots, 0.0);
        std::vector<double> imag_masks(half_pack_slots, 0.0);
        std::uint64_t mask_seed = 0x455553544f4e4d50ULL;
        for (std::size_t i = 0; i < half_pack_slots; ++i) {
            const double x = static_cast<double>(i);
            real_values[i] = std::sin(x * 0.003 + 0.2) * 0.025;
            imag_values[i] = std::cos(x * 0.004 - 0.1) * 0.02;
            real_masks[i] = sample_unit_mask_for_test(mask_seed);
            imag_masks[i] = sample_unit_mask_for_test(mask_seed);
        }
        const double half_pack_scale = std::pow(2.0, 42.0011);
        std::vector<std::complex<double>> real_mask_slots(
            half_pack_slots, {0.0, 0.0});
        std::vector<std::complex<double>> imag_mask_slots(
            half_pack_slots, {0.0, 0.0});
        for (std::size_t i = 0; i < half_pack_slots; ++i) {
            real_mask_slots[i] = {real_masks[i], 0.0};
            imag_mask_slots[i] = {imag_masks[i], 0.0};
        }
        require_decoded_slots_close(
            "native_gpu_backend_encode_softmax_real_mask_2p42",
            softmax_context, last_parms_id,
            softmax_native_backend.encode_slots(
                last_parms_id, real_mask_slots, half_pack_scale),
            real_mask_slots, 1e-6);
        require_decoded_slots_close(
            "native_gpu_backend_encode_softmax_imag_mask_2p42",
            softmax_context, last_parms_id,
            softmax_native_backend.encode_slots(
                last_parms_id, imag_mask_slots, half_pack_scale),
            imag_mask_slots, 1e-6);
        const double observed_softmax_scale = 4.40144586655144238e+12;
        require_decoded_slots_close(
            "native_gpu_backend_encode_softmax_real_mask_observed_scale",
            softmax_context, last_parms_id,
            softmax_native_backend.encode_slots(
                last_parms_id, real_mask_slots, observed_softmax_scale),
            real_mask_slots, 1e-6);
        require_decoded_slots_close(
            "native_gpu_backend_encode_softmax_imag_mask_observed_scale",
            softmax_context, last_parms_id,
            softmax_native_backend.encode_slots(
                last_parms_id, imag_mask_slots, observed_softmax_scale),
            imag_mask_slots, 1e-6);
        require_half_packed_bridge_close(
            "seal_gpu_backend_half_packed_bridge", softmax_context,
            softmax_seal_backend, softmax_public_key, last_parms_id,
            real_values, imag_values, real_masks, imag_masks,
            half_pack_scale, 1e-5);
        require_half_packed_bridge_close(
            "native_gpu_backend_half_packed_bridge", softmax_context,
            softmax_native_backend, softmax_public_key, last_parms_id,
            real_values, imag_values, real_masks, imag_masks,
            half_pack_scale, 1e-5);
    }
    {
        auto layernorm_context = make_layernorm_like_context();
        seal::KeyGenerator layernorm_keygen(layernorm_context);
        const seal::SecretKey layernorm_secret_key =
            layernorm_keygen.secret_key();
        ckks_matrix::SealGpuCkksBackend layernorm_seal_backend(
            layernorm_context, &layernorm_secret_key, nullptr);
        auto layernorm_native_backend = make_native_backend_from_context(
            layernorm_context, layernorm_secret_key);
        auto high_scale_context_data = layernorm_context.first_context_data();
        for (int i = 0; i < 7 && high_scale_context_data; ++i) {
            high_scale_context_data = high_scale_context_data->next_context_data();
        }
        if (!high_scale_context_data) {
            throw std::runtime_error(
                "layernorm-like context has no high-scale decode level");
        }
        const auto parms_id =
            ckks_matrix::to_gpu_backend_parms_id(
                high_scale_context_data->parms_id());
        const std::size_t slots =
            high_scale_context_data->parms().poly_modulus_degree() / 2;
        std::vector<std::complex<double>> layernorm_slots(
            slots, {0.0, 0.0});
        for (std::size_t i = 0; i < slots; ++i) {
            const double x = static_cast<double>(i);
            layernorm_slots[i] = {
                std::sin(x * 0.005 + 0.2) * 1.5,
                std::cos(x * 0.007 - 0.1) * 1.25};
        }
        const double layernorm_scale = std::ldexp(1.0, 114);
        const auto seal_plain = layernorm_seal_backend.encode_slots(
            parms_id, layernorm_slots, layernorm_scale);
        const auto native_plain = layernorm_native_backend.encode_slots(
            parms_id, layernorm_slots, layernorm_scale);
        require_backend_decoded_slots_close(
            "seal_gpu_backend_decode_slots_layernorm_high_scale",
            layernorm_seal_backend, parms_id, seal_plain, layernorm_slots, 1e-6);
        require_backend_decoded_slots_close(
            "native_gpu_backend_decode_slots_layernorm_high_scale",
            layernorm_native_backend, parms_id, native_plain, layernorm_slots,
            1e-6);
    }

    std::cout << "GPU RLWE evaluator compatibility checks passed.\n";
    return 0;
}
