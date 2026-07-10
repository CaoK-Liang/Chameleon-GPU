#pragma once

#include "gpu_ckks_core.hpp"
#include "gpu_rlwe_pipeline.hpp"
#if CHAMELEON_ENABLE_PHANTOM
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
    return env_enabled_or_default("CHAMELEON_SLOT_BRIDGE_STANDALONE_FASTPATH",
                                  true);
}

inline bool phantom_slot_bridge_batch_enabled() {
    return env_enabled_or_default("CHAMELEON_PHANTOM_SLOT_BRIDGE_BATCH", true);
}

inline bool raw_rlwe_batch_wire_enabled() {
    return env_enabled_or_default("CHAMELEON_RAW_RLWE_BATCH_WIRE", true);
}

inline bool slot_bridge_half_pack_enabled() {
    return env_enabled_or_default("CHAMELEON_GPU_SLOT_BRIDGE_HALF_PACK", true);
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

inline std::size_t half_packed_transfer_count(std::size_t logical_count) {
    return (logical_count + 1) / 2;
}

inline std::uint32_t conjugation_galois_elt(std::size_t ring_degree) {
    return static_cast<std::uint32_t>(2 * ring_degree - 1);
}

inline std::vector<double> make_x_n_over_2_imag_signs(
    std::size_t ring_degree,
    std::uint64_t slot_generator) {
    const std::size_t slots = ring_degree / 2;
    const std::uint64_t m = static_cast<std::uint64_t>(ring_degree) << 1;
    std::uint64_t pos = 1;
    std::vector<double> signs(slots, 1.0);
    for (std::size_t i = 0; i < slots; ++i) {
        signs[i] = (pos % 4 == 1) ? 1.0 : -1.0;
        pos = (pos * slot_generator) % m;
    }
    return signs;
}

inline std::vector<std::complex<double>> half_pack_slot_pair(
    const std::vector<std::vector<double>>& slots_batch,
    std::size_t real_index,
    const std::vector<double>& imag_signs) {
    const std::size_t slots = imag_signs.size();
    const std::size_t imag_index = real_index + 1;
    const bool has_imag = imag_index < slots_batch.size();
    if (slots_batch[real_index].size() != slots ||
        (has_imag && slots_batch[imag_index].size() != slots)) {
        throw std::invalid_argument("GPU slot half-pack vector shape mismatch");
    }
    std::vector<std::complex<double>> packed(slots, {0.0, 0.0});
    const double real_factor = has_imag ? 0.5 : 1.0;
    for (std::size_t slot = 0; slot < slots; ++slot) {
        packed[slot].real(real_factor * slots_batch[real_index][slot]);
        if (has_imag) {
            packed[slot].imag(
                0.5 * imag_signs[slot] * slots_batch[imag_index][slot]);
        }
    }
    return packed;
}

#if CHAMELEON_ENABLE_PHANTOM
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

inline bool slot_half_pack_split_available(
    const ckks_matrix::GpuCkksBackend& backend) {
    if (!slot_bridge_half_pack_enabled()) {
        return false;
    }
#if CHAMELEON_ENABLE_PHANTOM
    const auto* phantom_backend = phantom_backend_or_null(backend);
    return phantom_backend != nullptr &&
           phantom_backend->has_phantom_evaluation_keys();
#else
    (void)backend;
    return false;
#endif
}

inline ckks_matrix::GpuPackedRlweCiphertexts
split_half_packed_slot_ciphertexts(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& transfers,
    std::size_t logical_count) {
    const std::size_t transfer_count = half_packed_transfer_count(logical_count);
    if (transfers.ciphertexts.size() != transfer_count) {
        throw std::invalid_argument(
            "GPU slot half-pack transfer count mismatch");
    }
#if CHAMELEON_ENABLE_PHANTOM
    const auto* phantom_backend = phantom_backend_or_null(backend);
    if (phantom_backend == nullptr ||
        !phantom_backend->has_phantom_evaluation_keys()) {
        throw std::logic_error(
            "GPU slot half-pack needs Phantom Galois/evaluation keys");
    }
    const ckks_matrix::GpuCkksLevelInfo level =
        backend.level_info(transfers.parms_id);
    ckks_matrix::GpuPackedRlweCiphertexts conjugated =
        phantom_backend->apply_galois_ciphertexts(
            transfers, conjugation_galois_elt(level.poly_modulus_degree));
    if (conjugated.ciphertexts.size() != transfers.ciphertexts.size()) {
        throw std::runtime_error("GPU slot half-pack conjugation count mismatch");
    }

    ckks_matrix::GpuPackedRlweCiphertexts output;
    output.parms_id = transfers.parms_id;
    output.scale = transfers.scale;
    output.ciphertexts.reserve(logical_count);
    const auto& gpu_context = backend.gpu_context(transfers.parms_id);
    for (std::size_t transfer = 0; transfer < transfer_count; ++transfer) {
        if (!transfers.ciphertexts[transfer]) {
            throw std::invalid_argument(
                "GPU slot half-pack transfer ciphertext is null");
        }
        const std::size_t real_index = transfer * 2;
        const std::size_t imag_index = real_index + 1;
        const bool has_imag = imag_index < logical_count;
        if (!has_imag) {
            auto real_only = ckks_matrix::gpu::gpu_clone_rlwe_ciphertext(
                *transfers.ciphertexts[transfer]);
            real_only.scale = transfers.scale;
            output.ciphertexts.push_back(
                std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                    std::move(real_only)));
            continue;
        }
        if (!conjugated.ciphertexts[transfer]) {
            throw std::invalid_argument(
                "GPU slot half-pack conjugated ciphertext is null");
        }

        auto real_ct = ckks_matrix::gpu::gpu_clone_rlwe_ciphertext(
            *transfers.ciphertexts[transfer]);
        ckks_matrix::gpu::gpu_add_rlwe_ciphertext_inplace(
            gpu_context, real_ct, *conjugated.ciphertexts[transfer]);
        real_ct.scale = transfers.scale;
        output.ciphertexts.push_back(
            std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                std::move(real_ct)));

        auto imag_ct = ckks_matrix::gpu::gpu_clone_rlwe_ciphertext(
            *conjugated.ciphertexts[transfer]);
        auto neg_original = ckks_matrix::gpu::gpu_clone_rlwe_ciphertext(
            *transfers.ciphertexts[transfer]);
        ckks_matrix::gpu::gpu_negate_rlwe_ciphertext_inplace(
            gpu_context, neg_original);
        ckks_matrix::gpu::gpu_add_rlwe_ciphertext_inplace(
            gpu_context, imag_ct, neg_original);
        ckks_matrix::gpu::gpu_negacyclic_shift_rlwe_ciphertext_inplace(
            gpu_context, imag_ct, level.poly_modulus_degree / 2);
        imag_ct.scale = transfers.scale;
        output.ciphertexts.push_back(
            std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
                std::move(imag_ct)));
    }
    return output;
#else
    (void)backend;
    (void)transfers;
    (void)logical_count;
    throw std::logic_error("GPU slot half-pack requires Phantom support");
#endif
}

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
    const bool use_half_pack =
        gpu_slot_bridge_detail::slot_half_pack_split_available(backend);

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
        if (use_half_pack) {
            const std::vector<double> imag_signs =
                gpu_slot_bridge_detail::make_x_n_over_2_imag_signs(
                    ring_degree, level.slot_generator);
            const std::size_t transfer_count =
                gpu_slot_bridge_detail::half_packed_transfer_count(
                    p0_slots.size());
            std::vector<std::vector<double>> combined_slots(
                p0_slots.size(), std::vector<double>(slots, 0.0));
            for (std::size_t ct_index = 0; ct_index < p0_slots.size();
                 ++ct_index) {
                for (std::size_t slot = 0; slot < slots; ++slot) {
                    combined_slots[ct_index][slot] =
                        p0_slots[ct_index][slot] + p1_slots[ct_index][slot];
                }
            }

            ckks_matrix::GpuPackedRlweCiphertexts transfer_ciphertexts;
            transfer_ciphertexts.parms_id = parms_id;
            transfer_ciphertexts.scale = scale;
            transfer_ciphertexts.ciphertexts.reserve(transfer_count);
            for (std::size_t transfer = 0; transfer < transfer_count;
                 ++transfer) {
                const std::size_t real_index = transfer * 2;
                const ckks_matrix::GpuCkksPlaintext plain =
                    backend.encode_slots(
                        parms_id,
                        gpu_slot_bridge_detail::half_pack_slot_pair(
                            combined_slots, real_index, imag_signs),
                        scale);
                std::vector<std::vector<std::uint64_t>>
                    encrypted_components =
                        backend.encrypt_zero_rlwe(parms_id, scale);
                gpu_bridge_detail::add_ntt_plain_to_components_c0(
                    encrypted_components, plain.coeffs, level.coeff_moduli,
                    ring_degree);
                gpu_bridge_detail::append_raw_rlwe_to_gpu_packed(
                    backend, transfer_ciphertexts, parms_id, scale,
                    encrypted_components);
            }
            result.ciphertexts =
                gpu_slot_bridge_detail::split_half_packed_slot_ciphertexts(
                    backend, transfer_ciphertexts, p0_slots.size());
            result.profile.online_comm_bytes =
                gpu_bridge_detail::raw_rlwe_batch_wire_bytes_for_moduli(
                    transfer_count, ring_degree, level.coeff_moduli, 2);
            result.profile.online_ms =
                gpu_slot_bridge_detail::elapsed_ms(start);
            return result;
        }
#if CHAMELEON_ENABLE_PHANTOM
        if (const auto* phantom_backend =
                gpu_slot_bridge_detail::phantom_backend_or_null(backend)) {
            result.ciphertexts =
                phantom_backend->encrypt_symmetric_real_slot_share_batch(
                    parms_id, p0_slots, p1_slots, scale);
            result.profile.online_comm_bytes =
                gpu_bridge_detail::raw_rlwe_batch_wire_bytes_for_moduli(
                    p0_slots.size(), ring_degree, level.coeff_moduli, 2);
            result.profile.online_ms =
                gpu_slot_bridge_detail::elapsed_ms(start);
            return result;
        }
#endif
    }

    if (runtime && gpu_slot_bridge_detail::raw_rlwe_batch_wire_enabled()) {
        const std::size_t transfer_count =
            use_half_pack
                ? gpu_slot_bridge_detail::half_packed_transfer_count(
                      p0_slots.size())
                : p0_slots.size();
        const std::vector<double> imag_signs =
            use_half_pack
                ? gpu_slot_bridge_detail::make_x_n_over_2_imag_signs(
                      ring_degree, level.slot_generator)
                : std::vector<double>();
        std::vector<ckks_matrix::GpuCkksPlaintext> local_plaintexts;
        local_plaintexts.reserve(transfer_count);
        const auto& local_slots =
            runtime->is_alice() ? p0_slots : p1_slots;
        for (std::size_t ct_index = 0; ct_index < p0_slots.size();
             ++ct_index) {
            if (p0_slots[ct_index].size() != slots ||
                p1_slots[ct_index].size() != slots) {
                throw std::invalid_argument(
                    "GPU slot-RLWE slot vector shape mismatch");
            }
        }
        if (use_half_pack) {
            for (std::size_t transfer = 0; transfer < transfer_count;
                 ++transfer) {
                local_plaintexts.push_back(
                    backend.encode_slots(
                        parms_id,
                        gpu_slot_bridge_detail::half_pack_slot_pair(
                            local_slots, transfer * 2, imag_signs),
                        scale));
            }
        } else {
            for (std::size_t ct_index = 0; ct_index < p0_slots.size();
                 ++ct_index) {
                local_plaintexts.push_back(
                    backend.encode_slots(
                        parms_id,
                        gpu_slot_bridge_detail::real_slots_to_complex(
                            local_slots[ct_index]),
                        scale));
            }
        }

        if (!runtime->is_alice()) {
            std::vector<gpu_bridge_detail::RawRlweCiphertext> raw_batch =
                gpu_bridge_detail::recv_raw_rlwe_ciphertext_batch(*runtime);
            if (raw_batch.size() != transfer_count) {
                throw std::runtime_error(
                    "P1 received the wrong GPU slot-RLWE batch size");
            }
            result.profile.online_comm_bytes +=
                gpu_bridge_detail::raw_rlwe_batch_wire_bytes(raw_batch);
            ckks_matrix::GpuPackedRlweCiphertexts transfer_ciphertexts;
            if (use_half_pack) {
                transfer_ciphertexts.parms_id = parms_id;
                transfer_ciphertexts.scale = scale;
                transfer_ciphertexts.ciphertexts.reserve(transfer_count);
            }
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
                if (use_half_pack) {
                    gpu_bridge_detail::append_raw_rlwe_to_gpu_packed(
                        backend, transfer_ciphertexts, parms_id, raw.scale,
                        raw.components);
                } else {
                    gpu_bridge_detail::append_raw_rlwe_to_gpu_packed(
                        backend, result.ciphertexts, parms_id, raw.scale,
                        raw.components);
                }
            }
            if (use_half_pack) {
                result.ciphertexts =
                    gpu_slot_bridge_detail::split_half_packed_slot_ciphertexts(
                        backend, transfer_ciphertexts, p0_slots.size());
            }
        } else {
            std::vector<gpu_bridge_detail::RawRlweCiphertext> raw_batch;
            raw_batch.reserve(transfer_count);
            for (std::size_t transfer = 0; transfer < transfer_count;
                 ++transfer) {
                std::vector<std::vector<std::uint64_t>> encrypted_components =
                    backend.encrypt_zero_rlwe(parms_id, scale);
                gpu_bridge_detail::add_ntt_plain_to_components_c0(
                    encrypted_components, local_plaintexts[transfer].coeffs,
                    level.coeff_moduli, ring_degree);

                gpu_bridge_detail::RawRlweCiphertext raw;
                raw.parms_id = parms_id;
                raw.scale = scale;
                raw.degree = ring_degree;
                gpu_bridge_detail::set_raw_rlwe_ciphertext_moduli(
                    raw, level.coeff_moduli);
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
            gpu_bridge_detail::set_raw_rlwe_ciphertext_moduli(
                raw, level.coeff_moduli);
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
            gpu_bridge_detail::set_raw_rlwe_ciphertext_moduli(
                raw, level.coeff_moduli);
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
    const bool use_half_pack =
        gpu_slot_bridge_detail::slot_bridge_half_pack_enabled();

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

    if (runtime == nullptr && !use_half_pack &&
        gpu_slot_bridge_detail::standalone_slot_fastpath_enabled()) {
        const ckks_matrix::GpuBackendParmsId parms_id = ciphertexts.parms_id;
        const ckks_matrix::GpuCkksLevelInfo level =
            backend.level_info(parms_id);
        const std::size_t ring_degree = level.poly_modulus_degree;
        if (ring_degree / 2 != slots) {
            throw std::invalid_argument(
                "GPU slot-RLWE-to-MPC ring degree mismatch");
        }
#if CHAMELEON_ENABLE_PHANTOM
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
                gpu_bridge_detail::raw_rlwe_batch_wire_bytes_for_moduli(
                    expected_count, ring_degree, level.coeff_moduli, 2);
            shares.profile.online_ms =
                gpu_slot_bridge_detail::elapsed_ms(start);
            return shares;
        }
#endif
    }

    if (use_half_pack &&
        ((runtime && gpu_slot_bridge_detail::raw_rlwe_batch_wire_enabled()) ||
         (runtime == nullptr &&
          gpu_slot_bridge_detail::standalone_slot_fastpath_enabled()))) {
        const std::size_t transfer_count =
            gpu_slot_bridge_detail::half_packed_transfer_count(expected_count);
        const std::vector<double> imag_signs =
            gpu_slot_bridge_detail::make_x_n_over_2_imag_signs(
                first_level.poly_modulus_degree, first_level.slot_generator);

        auto decode_half_packed_batch =
            [&](const std::vector<gpu_bridge_detail::RawRlweCiphertext>&
                    masked_batch) {
                if (masked_batch.size() != transfer_count) {
                    throw std::runtime_error(
                        "GPU slot half-pack received wrong batch size");
                }
                for (std::size_t transfer = 0; transfer < transfer_count;
                     ++transfer) {
                    const auto& masked = masked_batch[transfer];
                    const ckks_matrix::GpuCkksLevelInfo level =
                        backend.level_info(masked.parms_id);
                    if (level.poly_modulus_degree / 2 != slots ||
                        masked.degree != level.poly_modulus_degree ||
                        masked.tower_count != level.coeff_moduli.size()) {
                        throw std::invalid_argument(
                            "raw GPU slot half-pack ciphertext shape mismatch");
                    }
                    const std::vector<std::uint64_t> plain_ntt =
                        backend.decrypt_rlwe_to_ntt_poly(
                            masked.parms_id, masked.components, masked.scale);
                    const std::vector<std::complex<double>> decoded =
                        backend.decode_slots_from_ntt_poly(
                            masked.parms_id, plain_ntt, masked.scale);
                    const std::size_t real_index = transfer * 2;
                    const std::size_t imag_index = real_index + 1;
                    const bool has_imag = imag_index < expected_count;
                    for (std::size_t i = 0; i < slots; ++i) {
                        shares.p0_slots[real_index][i] = decoded[i].real();
                        if (has_imag) {
                            shares.p0_slots[imag_index][i] =
                                imag_signs[i] * decoded[i].imag();
                        }
                    }
                }
            };

        if (runtime && runtime->is_alice()) {
            std::vector<gpu_bridge_detail::RawRlweCiphertext> masked_batch =
                gpu_bridge_detail::recv_raw_rlwe_ciphertext_batch(*runtime);
            shares.profile.online_comm_bytes +=
                gpu_bridge_detail::raw_rlwe_batch_wire_bytes(masked_batch);
            decode_half_packed_batch(masked_batch);
            shares.profile.online_ms =
                gpu_slot_bridge_detail::elapsed_ms(start);
            return shares;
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
        std::vector<gpu_bridge_detail::RawRlweCiphertext> masked_batch;
        masked_batch.reserve(transfer_count);
        const auto& gpu_context = backend.gpu_context(parms_id);
        for (std::size_t transfer = 0; transfer < transfer_count;
             ++transfer) {
            const std::size_t real_index = transfer * 2;
            const std::size_t imag_index = real_index + 1;
            const bool has_imag = imag_index < expected_count;

            std::vector<std::complex<double>> real_mask_complex(slots);
            std::vector<std::complex<double>> imag_mask_complex(
                slots, {0.0, 0.0});
            for (std::size_t i = 0; i < slots; ++i) {
                const double real_mask =
                    gpu_bridge_detail::sample_bounded_real_mask(seed);
                real_mask_complex[i] = {real_mask, 0.0};
                shares.p1_slots[real_index][i] = -real_mask;
                if (has_imag) {
                    const double imag_mask =
                        gpu_bridge_detail::sample_bounded_real_mask(seed);
                    imag_mask_complex[i] = {imag_mask, 0.0};
                    shares.p1_slots[imag_index][i] = -imag_mask;
                }
            }

            const ckks_matrix::GpuCkksPlaintext real_mask_plain =
                backend.encode_slots(
                    parms_id, real_mask_complex, ciphertexts.scale);
            auto packed =
                gpu_bridge_detail::clone_gpu_rlwe_ciphertext_with_c0_ntt_mask(
                    backend, ciphertexts, real_index, real_mask_plain.coeffs);

            if (has_imag) {
                const ckks_matrix::GpuCkksPlaintext imag_mask_plain =
                    backend.encode_slots(
                        parms_id, imag_mask_complex, ciphertexts.scale);
                auto masked_imag =
                    gpu_bridge_detail::
                        clone_gpu_rlwe_ciphertext_with_c0_ntt_mask(
                            backend, ciphertexts, imag_index,
                            imag_mask_plain.coeffs);
                ckks_matrix::gpu::gpu_negacyclic_shift_rlwe_ciphertext_inplace(
                    gpu_context, masked_imag, ring_degree / 2);
                ckks_matrix::gpu::gpu_add_rlwe_ciphertext_inplace(
                    gpu_context, packed, masked_imag);
            }

            gpu_bridge_detail::RawRlweCiphertext masked;
            masked.parms_id = parms_id;
            masked.scale = ciphertexts.scale;
            masked.degree = ring_degree;
            gpu_bridge_detail::set_raw_rlwe_ciphertext_moduli(
                masked, level.coeff_moduli);
            masked.components =
                ckks_matrix::gpu::gpu_download_rlwe_ciphertext(packed);
            masked_batch.push_back(std::move(masked));
        }
        shares.profile.online_comm_bytes +=
            gpu_bridge_detail::raw_rlwe_batch_wire_bytes(masked_batch);
        if (runtime && !runtime->is_alice()) {
            gpu_bridge_detail::send_raw_rlwe_ciphertext_batch(
                *runtime, masked_batch);
        } else {
            decode_half_packed_batch(masked_batch);
        }
        shares.profile.online_ms =
            gpu_slot_bridge_detail::elapsed_ms(start);
        return shares;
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
                gpu_bridge_detail::set_raw_rlwe_ciphertext_moduli(
                    masked, level.coeff_moduli);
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
            gpu_bridge_detail::set_raw_rlwe_ciphertext_moduli(
                raw, level.coeff_moduli);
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
        gpu_bridge_detail::set_raw_rlwe_ciphertext_moduli(
            masked, level.coeff_moduli);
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
