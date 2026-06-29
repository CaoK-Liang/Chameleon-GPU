#pragma once

#include "gpu_ckks_core.hpp"
#include "gpu_rlwe_pipeline.hpp"
#if HIPPO_ENABLE_PHANTOM
#include "phantom_gpu_ckks_backend.hpp"
#endif
#include "runtime/gpu_coefficient_bridge.hpp"
#include "runtime/two_party_runtime.hpp"

#include <chrono>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace transformer_ckks::runtime {

struct GpuSlotBridgeProfile {
    std::uint64_t online_comm_bytes = 0;
    double online_ms = 0.0;
};

struct GpuSlotRlweBridgeResult {
    ckks_matrix::GpuPackedRlweCiphertexts ciphertexts;
    GpuSlotBridgeProfile profile;
};

struct GpuSlotMpcShares {
    std::vector<std::vector<double>> p0_slots;
    std::vector<std::vector<double>> p1_slots;
    GpuSlotBridgeProfile profile;
};

namespace gpu_slot_bridge_detail {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(
               Clock::now() - start)
        .count();
}

inline std::vector<std::complex<double>> real_slots_to_complex(
    const std::vector<double>& slots) {
    std::vector<std::complex<double>> out(slots.size());
    for (std::size_t i = 0; i < slots.size(); ++i) {
        out[i] = {slots[i], 0.0};
    }
    return out;
}

inline bool env_enabled_or_default(const char* name, bool default_value) {
    const char* env = std::getenv(name);
    if (env == nullptr) {
        return default_value;
    }
    const std::string value(env);
    return !(value == "0" || value == "false" || value == "off" ||
             value == "no");
}

inline bool standalone_slot_fastpath_enabled() {
    return env_enabled_or_default("HIPPO_SLOT_BRIDGE_STANDALONE_FASTPATH",
                                  true);
}

inline bool phantom_slot_bridge_batch_enabled() {
    return env_enabled_or_default("HIPPO_PHANTOM_SLOT_BRIDGE_BATCH", true);
}

inline bool raw_rlwe_batch_wire_enabled() {
    return env_enabled_or_default("HIPPO_RAW_RLWE_BATCH_WIRE", true);
}

inline std::uint64_t raw_rlwe_wire_bytes_for_shape(
    std::size_t degree,
    std::size_t tower_count,
    std::size_t component_count) {
    std::uint64_t bytes = sizeof(std::uint64_t);
    bytes += sizeof(ckks_matrix::GpuBackendParmsId);
    bytes += sizeof(double);
    bytes += 3 * sizeof(std::uint64_t);
    bytes += static_cast<std::uint64_t>(
        component_count * degree * tower_count * sizeof(std::uint64_t));
    return bytes;
}

#if HIPPO_ENABLE_PHANTOM
inline const ckks_matrix::phantom_runtime::PhantomGpuCkksBackend*
phantom_backend_or_null(const ckks_matrix::GpuCkksBackend& backend) {
    if (!phantom_slot_bridge_batch_enabled()) {
        return nullptr;
    }
    return dynamic_cast<
        const ckks_matrix::phantom_runtime::PhantomGpuCkksBackend*>(&backend);
}
#else
inline const void* phantom_backend_or_null(
    const ckks_matrix::GpuCkksBackend&) {
    return nullptr;
}
#endif

}  // namespace gpu_slot_bridge_detail

inline GpuSlotRlweBridgeResult gpu_slot_rlwe_encrypt_shares(
    const ckks_matrix::GpuCkksBackend& backend,
    const std::vector<std::vector<double>>& p0_slots,
    const std::vector<std::vector<double>>& p1_slots,
    double scale) {
    if (p0_slots.empty() || p0_slots.size() != p1_slots.size()) {
        throw std::invalid_argument("GPU slot-RLWE share batch mismatch");
    }

    const auto start = gpu_slot_bridge_detail::Clock::now();
    const ckks_matrix::GpuBackendParmsId parms_id =
        backend.first_parms_id();
    const ckks_matrix::GpuCkksLevelInfo level =
        backend.level_info(parms_id);
    const std::size_t slots = level.poly_modulus_degree / 2;
    const std::size_t ring_degree = level.poly_modulus_degree;
    TwoPartyRuntime* runtime = active_runtime();

    GpuSlotRlweBridgeResult result;
    result.ciphertexts.parms_id = parms_id;
    result.ciphertexts.scale = scale;
    result.ciphertexts.ciphertexts.reserve(p0_slots.size());

    if (runtime == nullptr &&
        gpu_slot_bridge_detail::standalone_slot_fastpath_enabled()) {
        for (std::size_t ct_index = 0; ct_index < p0_slots.size(); ++ct_index) {
            if (p0_slots[ct_index].size() != slots ||
                p1_slots[ct_index].size() != slots) {
                throw std::invalid_argument(
                    "GPU slot-RLWE slot vector shape mismatch");
            }
        }
#if HIPPO_ENABLE_PHANTOM
        if (const auto* phantom_backend =
                gpu_slot_bridge_detail::phantom_backend_or_null(backend)) {
            result.ciphertexts =
                phantom_backend->encrypt_symmetric_real_slot_share_batch(
                    parms_id, p0_slots, p1_slots, scale);
            result.profile.online_comm_bytes =
                static_cast<std::uint64_t>(p0_slots.size()) *
                gpu_slot_bridge_detail::raw_rlwe_wire_bytes_for_shape(
                    ring_degree, level.coeff_moduli.size(), 2);
            result.profile.online_ms =
                gpu_slot_bridge_detail::elapsed_ms(start);
            return result;
        }
#endif
    }

    if (runtime && gpu_slot_bridge_detail::raw_rlwe_batch_wire_enabled()) {
        std::vector<ckks_matrix::GpuCkksPlaintext> local_plaintexts;
        local_plaintexts.reserve(p0_slots.size());
        const auto& local_slots =
            runtime->is_alice() ? p0_slots : p1_slots;
        for (std::size_t ct_index = 0; ct_index < p0_slots.size();
             ++ct_index) {
            if (p0_slots[ct_index].size() != slots ||
                p1_slots[ct_index].size() != slots) {
                throw std::invalid_argument(
                    "GPU slot-RLWE slot vector shape mismatch");
            }
            local_plaintexts.push_back(
                backend.encode_slots(
                    parms_id,
                    gpu_slot_bridge_detail::real_slots_to_complex(
                        local_slots[ct_index]),
                    scale));
        }

        if (!runtime->is_alice()) {
            std::vector<gpu_bridge_detail::RawRlweCiphertext> raw_batch =
                gpu_bridge_detail::recv_raw_rlwe_ciphertext_batch(*runtime);
            if (raw_batch.size() != p0_slots.size()) {
                throw std::runtime_error(
                    "P1 received the wrong GPU slot-RLWE batch size");
            }
            result.profile.online_comm_bytes +=
                gpu_bridge_detail::raw_rlwe_batch_wire_bytes(raw_batch);
            for (std::size_t ct_index = 0; ct_index < raw_batch.size();
                 ++ct_index) {
                auto& raw = raw_batch[ct_index];
                if (raw.parms_id != parms_id ||
                    raw.degree != ring_degree ||
                    raw.tower_count != level.coeff_moduli.size()) {
                    throw std::runtime_error(
                        "P1 received invalid GPU slot-RLWE ciphertext");
                }
                gpu_bridge_detail::add_ntt_plain_to_components_c0(
                    raw.components, local_plaintexts[ct_index].coeffs,
                    level.coeff_moduli, ring_degree);
                gpu_bridge_detail::append_raw_rlwe_to_gpu_packed(
                    backend, result.ciphertexts, parms_id, raw.scale,
                    raw.components);
            }
        } else {
            std::vector<gpu_bridge_detail::RawRlweCiphertext> raw_batch;
            raw_batch.reserve(p0_slots.size());
            for (std::size_t ct_index = 0; ct_index < p0_slots.size();
                 ++ct_index) {
                std::vector<std::vector<std::uint64_t>> encrypted_components =
                    backend.encrypt_zero_rlwe(parms_id, scale);
                gpu_bridge_detail::add_ntt_plain_to_components_c0(
                    encrypted_components, local_plaintexts[ct_index].coeffs,
                    level.coeff_moduli, ring_degree);

                gpu_bridge_detail::RawRlweCiphertext raw;
                raw.parms_id = parms_id;
                raw.scale = scale;
                raw.degree = ring_degree;
                raw.tower_count = level.coeff_moduli.size();
                raw.components = std::move(encrypted_components);
                raw_batch.push_back(std::move(raw));
            }
            result.profile.online_comm_bytes +=
                gpu_bridge_detail::raw_rlwe_batch_wire_bytes(raw_batch);
            gpu_bridge_detail::send_raw_rlwe_ciphertext_batch(
                *runtime, raw_batch);
        }
        result.profile.online_ms =
            gpu_slot_bridge_detail::elapsed_ms(start);
        return result;
    }

    for (std::size_t ct_index = 0; ct_index < p0_slots.size(); ++ct_index) {
        if (p0_slots[ct_index].size() != slots ||
            p1_slots[ct_index].size() != slots) {
            throw std::invalid_argument(
                "GPU slot-RLWE slot vector shape mismatch");
        }
        if (runtime == nullptr &&
            gpu_slot_bridge_detail::standalone_slot_fastpath_enabled()) {
            std::vector<std::complex<double>> combined(slots);
            for (std::size_t slot = 0; slot < slots; ++slot) {
                combined[slot] =
                    {p0_slots[ct_index][slot] + p1_slots[ct_index][slot],
                     0.0};
            }
            const ckks_matrix::GpuCkksPlaintext plain =
                backend.encode_slots(parms_id, combined, scale);
            std::vector<std::vector<std::uint64_t>> encrypted_components =
                backend.encrypt_zero_rlwe(parms_id, scale);
            gpu_bridge_detail::add_ntt_plain_to_components_c0(
                encrypted_components, plain.coeffs, level.coeff_moduli,
                ring_degree);

            gpu_bridge_detail::RawRlweCiphertext raw;
            raw.parms_id = parms_id;
            raw.scale = scale;
            raw.degree = ring_degree;
            raw.tower_count = level.coeff_moduli.size();
            raw.components = encrypted_components;
            result.profile.online_comm_bytes +=
                gpu_bridge_detail::raw_rlwe_wire_bytes(raw);
            gpu_bridge_detail::append_raw_rlwe_to_gpu_packed(
                backend, result.ciphertexts, parms_id, scale,
                encrypted_components);
            continue;
        }
        const ckks_matrix::GpuCkksPlaintext p0_plain =
            backend.encode_slots(
                parms_id,
                gpu_slot_bridge_detail::real_slots_to_complex(
                    p0_slots[ct_index]),
                scale);
        const ckks_matrix::GpuCkksPlaintext p1_plain =
            backend.encode_slots(
                parms_id,
                gpu_slot_bridge_detail::real_slots_to_complex(
                    p1_slots[ct_index]),
                scale);

        const auto online_start = gpu_slot_bridge_detail::Clock::now();
        if (runtime && !runtime->is_alice()) {
            gpu_bridge_detail::RawRlweCiphertext raw =
                gpu_bridge_detail::recv_raw_rlwe_ciphertext(*runtime);
            if (raw.parms_id != parms_id ||
                raw.degree != ring_degree ||
                raw.tower_count != level.coeff_moduli.size()) {
                throw std::runtime_error(
                    "P1 received invalid GPU slot-RLWE ciphertext");
            }
            gpu_bridge_detail::add_ntt_plain_to_components_c0(
                raw.components, p1_plain.coeffs, level.coeff_moduli,
                ring_degree);
            gpu_bridge_detail::append_raw_rlwe_to_gpu_packed(
                backend, result.ciphertexts, parms_id, raw.scale,
                raw.components);
        } else {
            std::vector<std::vector<std::uint64_t>> encrypted_components =
                backend.encrypt_zero_rlwe(parms_id, scale);
            gpu_bridge_detail::add_ntt_plain_to_components_c0(
                encrypted_components, p0_plain.coeffs, level.coeff_moduli,
                ring_degree);

            gpu_bridge_detail::RawRlweCiphertext raw;
            raw.parms_id = parms_id;
            raw.scale = scale;
            raw.degree = ring_degree;
            raw.tower_count = level.coeff_moduli.size();
            raw.components = encrypted_components;
            result.profile.online_comm_bytes +=
                gpu_bridge_detail::raw_rlwe_wire_bytes(raw);
            if (runtime && runtime->is_alice()) {
                gpu_bridge_detail::send_raw_rlwe_ciphertext(*runtime, raw);
                result.profile.online_ms +=
                    gpu_slot_bridge_detail::elapsed_ms(online_start);
                continue;
            }

            gpu_bridge_detail::add_ntt_plain_to_components_c0(
                encrypted_components, p1_plain.coeffs, level.coeff_moduli,
                ring_degree);
            gpu_bridge_detail::append_raw_rlwe_to_gpu_packed(
                backend, result.ciphertexts, parms_id, scale,
                encrypted_components);
        }
        result.profile.online_ms +=
            gpu_slot_bridge_detail::elapsed_ms(online_start);
    }

    result.profile.online_ms =
        gpu_slot_bridge_detail::elapsed_ms(start);
    return result;
}

inline GpuSlotMpcShares gpu_slot_rlwe_to_mpc_slots(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t expected_count,
    std::uint64_t seed) {
    const auto start = gpu_slot_bridge_detail::Clock::now();
    const ckks_matrix::GpuCkksLevelInfo first_level =
        backend.level_info(backend.first_parms_id());
    const std::size_t slots = first_level.poly_modulus_degree / 2;
    TwoPartyRuntime* runtime = active_runtime();

    if (!runtime &&
        (ciphertexts.ciphertexts.empty() ||
         ciphertexts.ciphertexts.size() != expected_count)) {
        throw std::invalid_argument(
            "GPU slot-RLWE-to-MPC ciphertext count mismatch");
    }
    if (runtime && !runtime->is_alice() &&
        ciphertexts.ciphertexts.size() != expected_count) {
        throw std::invalid_argument(
            "P1 GPU slot-RLWE-to-MPC ciphertext count mismatch");
    }

    GpuSlotMpcShares shares;
    shares.p0_slots.assign(
        expected_count, std::vector<double>(slots, 0.0));
    shares.p1_slots.assign(
        expected_count, std::vector<double>(slots, 0.0));

    if (runtime == nullptr &&
        gpu_slot_bridge_detail::standalone_slot_fastpath_enabled()) {
        const ckks_matrix::GpuBackendParmsId parms_id = ciphertexts.parms_id;
        const ckks_matrix::GpuCkksLevelInfo level =
            backend.level_info(parms_id);
        const std::size_t ring_degree = level.poly_modulus_degree;
        if (ring_degree / 2 != slots) {
            throw std::invalid_argument(
                "GPU slot-RLWE-to-MPC ring degree mismatch");
        }
#if HIPPO_ENABLE_PHANTOM
        if (const auto* phantom_backend =
                gpu_slot_bridge_detail::phantom_backend_or_null(backend)) {
            const auto decoded_batches =
                phantom_backend->decrypt_decode_real_slot_batch(ciphertexts);
            if (decoded_batches.size() != expected_count) {
                throw std::runtime_error(
                    "Phantom slot batch decode count mismatch");
            }
            for (std::size_t ct_index = 0; ct_index < expected_count;
                 ++ct_index) {
                if (decoded_batches[ct_index].size() != slots) {
                    throw std::runtime_error(
                        "Phantom slot batch decoded slot count mismatch");
                }
                for (std::size_t i = 0; i < slots; ++i) {
                    shares.p0_slots[ct_index][i] =
                        decoded_batches[ct_index][i];
                }
            }
            shares.profile.online_comm_bytes =
                static_cast<std::uint64_t>(expected_count) *
                gpu_slot_bridge_detail::raw_rlwe_wire_bytes_for_shape(
                    ring_degree, level.coeff_moduli.size(), 2);
            shares.profile.online_ms =
                gpu_slot_bridge_detail::elapsed_ms(start);
            return shares;
        }
#endif
    }

    if (runtime && gpu_slot_bridge_detail::raw_rlwe_batch_wire_enabled()) {
        if (runtime->is_alice()) {
            std::vector<gpu_bridge_detail::RawRlweCiphertext> masked_batch =
                gpu_bridge_detail::recv_raw_rlwe_ciphertext_batch(*runtime);
            if (masked_batch.size() != expected_count) {
                throw std::runtime_error(
                    "P0 received the wrong GPU slot-RLWE-to-MPC batch size");
            }
            shares.profile.online_comm_bytes +=
                gpu_bridge_detail::raw_rlwe_batch_wire_bytes(masked_batch);
            for (std::size_t ct_index = 0; ct_index < expected_count;
                 ++ct_index) {
                const auto& masked = masked_batch[ct_index];
                const ckks_matrix::GpuCkksLevelInfo level =
                    backend.level_info(masked.parms_id);
                if (level.poly_modulus_degree / 2 != slots ||
                    masked.degree != level.poly_modulus_degree ||
                    masked.tower_count != level.coeff_moduli.size()) {
                    throw std::invalid_argument(
                        "raw GPU slot-RLWE-to-MPC ciphertext shape mismatch");
                }
                const std::vector<std::uint64_t> plain_ntt =
                    backend.decrypt_rlwe_to_ntt_poly(
                        masked.parms_id, masked.components, masked.scale);
                const std::vector<std::complex<double>> decoded =
                    backend.decode_slots_from_ntt_poly(
                        masked.parms_id, plain_ntt, masked.scale);
                for (std::size_t i = 0; i < slots; ++i) {
                    shares.p0_slots[ct_index][i] = decoded[i].real();
                }
            }
        } else {
            const ckks_matrix::GpuBackendParmsId parms_id =
                ciphertexts.parms_id;
            const ckks_matrix::GpuCkksLevelInfo level =
                backend.level_info(parms_id);
            const std::size_t ring_degree = level.poly_modulus_degree;
            if (ring_degree / 2 != slots) {
                throw std::invalid_argument(
                    "GPU slot-RLWE-to-MPC ring degree mismatch");
            }
            std::vector<gpu_bridge_detail::RawRlweCiphertext> masked_batch;
            masked_batch.reserve(expected_count);
            for (std::size_t ct_index = 0; ct_index < expected_count;
                 ++ct_index) {
                std::vector<std::complex<double>> mask_complex(slots);
                for (std::size_t i = 0; i < slots; ++i) {
                    const double mask =
                        gpu_bridge_detail::sample_bounded_real_mask(seed);
                    mask_complex[i] = {mask, 0.0};
                    shares.p1_slots[ct_index][i] = -mask;
                }
                const ckks_matrix::GpuCkksPlaintext mask_plain =
                    backend.encode_slots(
                        parms_id, mask_complex, ciphertexts.scale);

                gpu_bridge_detail::RawRlweCiphertext masked;
                masked.parms_id = parms_id;
                masked.scale = ciphertexts.scale;
                masked.degree = ring_degree;
                masked.tower_count = level.coeff_moduli.size();
                masked.components =
                    gpu_bridge_detail::
                        download_gpu_rlwe_ciphertext_with_c0_ntt_mask(
                            backend, ciphertexts, ct_index,
                            mask_plain.coeffs);
                masked_batch.push_back(std::move(masked));
            }
            shares.profile.online_comm_bytes +=
                gpu_bridge_detail::raw_rlwe_batch_wire_bytes(masked_batch);
            gpu_bridge_detail::send_raw_rlwe_ciphertext_batch(
                *runtime, masked_batch);
        }
        shares.profile.online_ms =
            gpu_slot_bridge_detail::elapsed_ms(start);
        return shares;
    }

    for (std::size_t ct_index = 0; ct_index < expected_count; ++ct_index) {
        if (runtime && runtime->is_alice()) {
            gpu_bridge_detail::RawRlweCiphertext masked =
                gpu_bridge_detail::recv_raw_rlwe_ciphertext(*runtime);
            shares.profile.online_comm_bytes +=
                gpu_bridge_detail::raw_rlwe_wire_bytes(masked);
            const ckks_matrix::GpuCkksLevelInfo level =
                backend.level_info(masked.parms_id);
            if (level.poly_modulus_degree / 2 != slots ||
                masked.degree != level.poly_modulus_degree ||
                masked.tower_count != level.coeff_moduli.size()) {
                throw std::invalid_argument(
                    "raw GPU slot-RLWE-to-MPC ciphertext shape mismatch");
            }
            const std::vector<std::uint64_t> plain_ntt =
                backend.decrypt_rlwe_to_ntt_poly(
                    masked.parms_id, masked.components, masked.scale);
            const std::vector<std::complex<double>> decoded =
                backend.decode_slots_from_ntt_poly(
                    masked.parms_id, plain_ntt, masked.scale);
            for (std::size_t i = 0; i < slots; ++i) {
                shares.p0_slots[ct_index][i] = decoded[i].real();
            }
            continue;
        }

        const ckks_matrix::GpuBackendParmsId parms_id =
            ciphertexts.parms_id;
        const ckks_matrix::GpuCkksLevelInfo level =
            backend.level_info(parms_id);
        const std::size_t ring_degree = level.poly_modulus_degree;
        if (ring_degree / 2 != slots) {
            throw std::invalid_argument(
                "GPU slot-RLWE-to-MPC ring degree mismatch");
        }

        if (runtime == nullptr &&
            gpu_slot_bridge_detail::standalone_slot_fastpath_enabled()) {
            if (ct_index >= ciphertexts.ciphertexts.size() ||
                !ciphertexts.ciphertexts[ct_index]) {
                throw std::invalid_argument(
                    "GPU slot-RLWE-to-MPC ciphertext index is invalid");
            }
            gpu_bridge_detail::RawRlweCiphertext raw;
            raw.parms_id = parms_id;
            raw.scale = ciphertexts.scale;
            raw.degree = ring_degree;
            raw.tower_count = level.coeff_moduli.size();
            raw.components = ckks_matrix::gpu::gpu_download_rlwe_ciphertext(
                *ciphertexts.ciphertexts[ct_index]);
            shares.profile.online_comm_bytes +=
                gpu_bridge_detail::raw_rlwe_wire_bytes(raw);
            const std::vector<std::uint64_t> plain_ntt =
                backend.decrypt_rlwe_to_ntt_poly(
                    parms_id, raw.components, raw.scale);
            const std::vector<std::complex<double>> decoded =
                backend.decode_slots_from_ntt_poly(
                    parms_id, plain_ntt, raw.scale);
            for (std::size_t i = 0; i < slots; ++i) {
                shares.p0_slots[ct_index][i] = decoded[i].real();
            }
            continue;
        }

        std::vector<std::complex<double>> mask_complex(slots);
        for (std::size_t i = 0; i < slots; ++i) {
            const double mask =
                gpu_bridge_detail::sample_bounded_real_mask(seed);
            mask_complex[i] = {mask, 0.0};
            shares.p1_slots[ct_index][i] = -mask;
        }
        const ckks_matrix::GpuCkksPlaintext mask_plain =
            backend.encode_slots(parms_id, mask_complex, ciphertexts.scale);

        gpu_bridge_detail::RawRlweCiphertext masked;
        masked.parms_id = parms_id;
        masked.scale = ciphertexts.scale;
        masked.degree = ring_degree;
        masked.tower_count = level.coeff_moduli.size();
        masked.components =
            gpu_bridge_detail::
                download_gpu_rlwe_ciphertext_with_c0_ntt_mask(
                    backend, ciphertexts, ct_index, mask_plain.coeffs);
        shares.profile.online_comm_bytes +=
            gpu_bridge_detail::raw_rlwe_wire_bytes(masked);

        if (runtime && !runtime->is_alice()) {
            gpu_bridge_detail::send_raw_rlwe_ciphertext(*runtime, masked);
            continue;
        }

        const std::vector<std::uint64_t> plain_ntt =
            backend.decrypt_rlwe_to_ntt_poly(
                parms_id, masked.components, masked.scale);
        const std::vector<std::complex<double>> decoded =
            backend.decode_slots_from_ntt_poly(
                parms_id, plain_ntt, masked.scale);
        for (std::size_t i = 0; i < slots; ++i) {
            shares.p0_slots[ct_index][i] = decoded[i].real();
        }
    }

    shares.profile.online_ms =
        gpu_slot_bridge_detail::elapsed_ms(start);
    return shares;
}

}  // namespace transformer_ckks::runtime
