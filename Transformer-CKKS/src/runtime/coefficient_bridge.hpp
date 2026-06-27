#pragma once

#include "algorithm2.hpp"
#include "gpu_ckks_backend.hpp"
#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
#include "gpu_ckks_core.hpp"
#include "seal_gpu_ckks_backend.hpp"
#endif
#include "linear/linear_QKV.hpp"
#include "modular_arith.hpp"
#include "runtime/sci_bridge.hpp"
#include "runtime/two_party_runtime_seal_compat.hpp"
#include "seal_helpers.hpp"

#include <seal/seal.h>

#include <chrono>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace transformer_ckks::runtime {

struct CoeffRlweBridgeResult {
    std::vector<seal::Ciphertext> ciphertexts;
    linear::ConversionProfile profile;
};

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
struct GpuCoeffRlweBridgeResult {
    ckks_matrix::GpuPackedRlweCiphertexts ciphertexts;
    linear::ConversionProfile profile;
};
#endif

namespace detail {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

inline std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline std::uint64_t sample_modulus_element(std::uint64_t& state,
                                            std::uint64_t modulus) {
    return splitmix64(state) % modulus;
}

struct LocalRingShareVectors {
    std::vector<std::int64_t> p0;
    std::vector<std::int64_t> p1;
    std::uint64_t comm_bytes = 0;
};

inline LocalRingShareVectors field_to_ring_plain_shares(
    const std::vector<std::uint64_t>& p0_q,
    const std::vector<std::uint64_t>& p1_q,
    std::uint64_t modulus) {
    if (p0_q.size() != p1_q.size()) {
        throw std::invalid_argument("field-to-ring share size mismatch");
    }
    LocalRingShareVectors result;
    result.p0.resize(p0_q.size());
    result.p1.resize(p1_q.size());
    for (std::size_t i = 0; i < p0_q.size(); ++i) {
        const std::uint64_t combined =
            ckks_matrix::add_mod(p0_q[i], p1_q[i], modulus);
        const std::int64_t centered_combined =
            ckks_matrix::centered_from_mod(combined, modulus);
        result.p1[i] = ckks_matrix::centered_from_mod(p1_q[i], modulus);
        result.p0[i] = centered_combined - result.p1[i];
    }
    return result;
}

inline int f2r_output_bits_for_scale(double active_scale,
                                     std::uint64_t modulus,
                                     int share_integer_bits) {
    if (!(active_scale > 0.0)) {
        throw std::invalid_argument("field-to-ring saw a non-positive CKKS scale");
    }
    if (share_integer_bits < 1 || share_integer_bits > 22) {
        throw std::invalid_argument("field-to-ring share_integer_bits out of range");
    }
    // Keep the ring just wide enough for the scaled CKKS message plus a
    // conservative value headroom. Larger rings create huge local shares;
    // those shares cancel only after CKKS addition and can destroy precision
    // in later MPC->RLWE bridges.
    const int modulus_bits = modulus_bit_length(modulus);
    const int scale_bits = std::max(0, static_cast<int>(std::llround(std::log2(active_scale))));
    return std::max(1, std::min({63, modulus_bits, scale_bits + share_integer_bits + 1}));
}

inline void add_ntt_plain_to_ct0(seal::Ciphertext& ciphertext,
                                 const std::vector<std::uint64_t>& plain_ntt,
                                 const std::vector<std::uint64_t>& moduli,
                                 std::size_t ring_degree) {
    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
        const std::uint64_t modulus = moduli[tower];
        const std::size_t base = tower * ring_degree;
        for (std::size_t i = 0; i < ring_degree; ++i) {
            ciphertext.data(0)[base + i] =
                ckks_matrix::add_mod(ciphertext.data(0)[base + i],
                                     plain_ntt[base + i], modulus);
        }
    }
}

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
inline void add_ntt_plain_to_raw_c0(
    std::vector<std::vector<std::uint64_t>>& components,
    const std::vector<std::uint64_t>& plain_ntt,
    const std::vector<std::uint64_t>& moduli,
    std::size_t ring_degree) {
    if (components.empty()) {
        throw std::invalid_argument("raw RLWE ciphertext has no components");
    }
    if (components[0].size() != plain_ntt.size()) {
        throw std::invalid_argument("raw RLWE c0/plain shape mismatch");
    }
    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
        const std::uint64_t modulus = moduli[tower];
        const std::size_t base = tower * ring_degree;
        for (std::size_t i = 0; i < ring_degree; ++i) {
            components[0][base + i] =
                ckks_matrix::add_mod(components[0][base + i],
                                     plain_ntt[base + i], modulus);
        }
    }
}

inline void append_raw_rlwe_to_gpu_packed(
    const ckks_matrix::GpuCkksBackend& backend,
    ckks_matrix::GpuPackedRlweCiphertexts& output,
    ckks_matrix::GpuBackendParmsId parms_id,
    double scale,
    const std::vector<std::vector<std::uint64_t>>& components_ntt) {
    if (output.ciphertexts.empty()) {
        output.parms_id = parms_id;
        output.scale = scale;
    } else if (output.parms_id != parms_id || output.scale != scale) {
        throw std::invalid_argument("GPU MPC->coeff RLWE output metadata mismatch");
    }
    auto device_ciphertext = ckks_matrix::gpu::gpu_upload_rlwe_ciphertext(
        backend.gpu_context(parms_id), components_ntt, true, scale);
    output.ciphertexts.push_back(
        std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
            std::move(device_ciphertext)));
}
#endif

struct RawRlweCiphertext {
    ckks_matrix::GpuBackendParmsId parms_id{};
    double scale = 1.0;
    std::size_t degree = 0;
    std::size_t tower_count = 0;
    std::vector<std::vector<std::uint64_t>> components;
};

template <typename T>
inline void append_trivial(std::vector<std::uint8_t>& out, const T& value) {
    static_assert(std::is_trivially_copyable<T>::value,
                  "append_trivial expects a trivially copyable value");
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(&value);
    out.insert(out.end(), bytes, bytes + sizeof(T));
}

template <typename T>
inline T read_trivial(const std::vector<std::uint8_t>& bytes,
                      std::size_t& offset) {
    static_assert(std::is_trivially_copyable<T>::value,
                  "read_trivial expects a trivially copyable value");
    if (bytes.size() - offset < sizeof(T)) {
        throw std::runtime_error("raw RLWE payload is truncated");
    }
    T value{};
    std::memcpy(&value, bytes.data() + offset, sizeof(T));
    offset += sizeof(T);
    return value;
}

inline std::uint64_t raw_rlwe_wire_bytes(const RawRlweCiphertext& ciphertext) {
    std::uint64_t bytes = sizeof(std::uint64_t);  // send_bytes length prefix
    bytes += sizeof(ckks_matrix::GpuBackendParmsId);
    bytes += sizeof(double);
    bytes += 3 * sizeof(std::uint64_t);
    const std::uint64_t words_per_component =
        static_cast<std::uint64_t>(ciphertext.degree * ciphertext.tower_count);
    bytes += static_cast<std::uint64_t>(ciphertext.components.size()) *
             words_per_component * sizeof(std::uint64_t);
    return bytes;
}

inline std::vector<std::uint8_t> pack_raw_rlwe_ciphertext(
    const RawRlweCiphertext& ciphertext) {
    if (ciphertext.degree == 0 || ciphertext.tower_count == 0 ||
        ciphertext.components.size() < 2) {
        throw std::invalid_argument("raw RLWE ciphertext has invalid shape");
    }
    const std::size_t words_per_component =
        ciphertext.degree * ciphertext.tower_count;
    std::vector<std::uint8_t> payload;
    payload.reserve(static_cast<std::size_t>(
        raw_rlwe_wire_bytes(ciphertext) - sizeof(std::uint64_t)));
    const auto* parms_bytes =
        reinterpret_cast<const std::uint8_t*>(&ciphertext.parms_id);
    payload.insert(payload.end(), parms_bytes,
                   parms_bytes + sizeof(ckks_matrix::GpuBackendParmsId));
    append_trivial(payload, ciphertext.scale);
    append_trivial(payload, static_cast<std::uint64_t>(ciphertext.degree));
    append_trivial(payload, static_cast<std::uint64_t>(ciphertext.tower_count));
    append_trivial(payload,
                   static_cast<std::uint64_t>(ciphertext.components.size()));
    for (const auto& component : ciphertext.components) {
        if (component.size() != words_per_component) {
            throw std::invalid_argument("raw RLWE component shape mismatch");
        }
        const auto* component_bytes =
            reinterpret_cast<const std::uint8_t*>(component.data());
        payload.insert(
            payload.end(), component_bytes,
            component_bytes + component.size() * sizeof(std::uint64_t));
    }
    return payload;
}

inline RawRlweCiphertext unpack_raw_rlwe_ciphertext(
    const std::vector<std::uint8_t>& payload) {
    std::size_t offset = 0;
    RawRlweCiphertext ciphertext;
    if (payload.size() - offset < sizeof(ckks_matrix::GpuBackendParmsId)) {
        throw std::runtime_error("raw RLWE payload is truncated");
    }
    std::memcpy(&ciphertext.parms_id, payload.data() + offset,
                sizeof(ckks_matrix::GpuBackendParmsId));
    offset += sizeof(ckks_matrix::GpuBackendParmsId);
    ciphertext.scale = read_trivial<double>(payload, offset);
    ciphertext.degree = static_cast<std::size_t>(
        read_trivial<std::uint64_t>(payload, offset));
    ciphertext.tower_count = static_cast<std::size_t>(
        read_trivial<std::uint64_t>(payload, offset));
    const std::size_t component_count = static_cast<std::size_t>(
        read_trivial<std::uint64_t>(payload, offset));
    if (ciphertext.degree == 0 || ciphertext.tower_count == 0 ||
        component_count < 2) {
        throw std::runtime_error("raw RLWE payload has invalid shape");
    }
    const std::size_t words_per_component =
        ciphertext.degree * ciphertext.tower_count;
    ciphertext.components.assign(
        component_count, std::vector<std::uint64_t>(words_per_component, 0));
    for (auto& component : ciphertext.components) {
        const std::size_t byte_count =
            words_per_component * sizeof(std::uint64_t);
        if (payload.size() - offset < byte_count) {
            throw std::runtime_error("raw RLWE payload is truncated");
        }
        std::memcpy(component.data(), payload.data() + offset, byte_count);
        offset += byte_count;
    }
    if (offset != payload.size()) {
        throw std::runtime_error("raw RLWE payload has trailing bytes");
    }
    return ciphertext;
}

inline void send_raw_rlwe_ciphertext(TwoPartyRuntime& runtime,
                                     const RawRlweCiphertext& ciphertext) {
    runtime.send_bytes(pack_raw_rlwe_ciphertext(ciphertext));
}

inline RawRlweCiphertext recv_raw_rlwe_ciphertext(TwoPartyRuntime& runtime) {
    return unpack_raw_rlwe_ciphertext(runtime.recv_bytes());
}

}  // namespace detail

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
inline GpuCoeffRlweBridgeResult mpc_to_coeff_rlwe_bridge(
    const ckks_matrix::GpuCkksBackend& backend,
    const linear::MpcMatrixShares& shares,
    std::size_t rows_per_ct,
    long double scale) {
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    if (ckks_matrix::row_count(shares.p1) != rows ||
        ckks_matrix::col_count(shares.p1) != cols) {
        throw std::invalid_argument("GPU MPC->coeff-RLWE share shape mismatch");
    }
    if (rows == 0 || cols == 0) {
        throw std::invalid_argument("GPU MPC->coeff-RLWE input cannot be empty");
    }

    const auto start = detail::Clock::now();
    const auto parms_id = backend.first_parms_id();
    const auto level = backend.level_info(parms_id);
    const std::size_t ring_degree = level.poly_modulus_degree;
    if (rows_per_ct == 0 || rows_per_ct * cols > ring_degree) {
        throw std::invalid_argument("invalid rows_per_ciphertext for GPU MPC->coeff-RLWE");
    }
    if (level.coeff_moduli.empty()) {
        throw std::invalid_argument("GPU MPC->coeff-RLWE saw empty modulus chain");
    }

    const std::size_t strip_count = (rows + rows_per_ct - 1) / rows_per_ct;
    GpuCoeffRlweBridgeResult result;
    result.ciphertexts.parms_id = parms_id;
    result.ciphertexts.scale = static_cast<double>(scale);
    result.ciphertexts.ciphertexts.reserve(strip_count);
    TwoPartyRuntime* runtime = active_runtime();

    for (std::size_t strip = 0; strip < strip_count; ++strip) {
        std::vector<std::uint64_t> p0_coeffs(
            level.coeff_moduli.size() * ring_degree, 0);
        std::vector<std::uint64_t> p1_coeffs(
            level.coeff_moduli.size() * ring_degree, 0);
        for (std::size_t tower = 0; tower < level.coeff_moduli.size(); ++tower) {
            const std::uint64_t modulus = level.coeff_moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t r = 0; r < rows_per_ct; ++r) {
                const std::size_t row = strip * rows_per_ct + r;
                if (row >= rows) {
                    break;
                }
                for (std::size_t col = 0; col < cols; ++col) {
                    const std::size_t coeff_index = col * rows_per_ct + r;
                    p0_coeffs[base + coeff_index] =
                        ckks_matrix::encode_scaled_to_mod(
                            shares.p0[row][col], scale, modulus);
                    p1_coeffs[base + coeff_index] =
                        ckks_matrix::encode_scaled_to_mod(
                            shares.p1[row][col], scale, modulus);
                }
            }
        }

        const std::vector<std::uint64_t> p0_plain_ntt =
            backend.encode_coefficients(
                parms_id, p0_coeffs, static_cast<double>(scale), true).coeffs;
        const std::vector<std::uint64_t> p1_plain_ntt =
            backend.encode_coefficients(
                parms_id, p1_coeffs, static_cast<double>(scale), true).coeffs;

        const auto online_start = detail::Clock::now();
        if (runtime && !runtime->is_alice()) {
            detail::RawRlweCiphertext raw =
                detail::recv_raw_rlwe_ciphertext(*runtime);
            if (raw.parms_id != parms_id ||
                raw.degree != ring_degree ||
                raw.tower_count != level.coeff_moduli.size()) {
                throw std::runtime_error(
                    "P1 received invalid GPU MPC->coeff-RLWE ciphertext");
            }
            detail::add_ntt_plain_to_raw_c0(
                raw.components, p1_plain_ntt, level.coeff_moduli, ring_degree);
            detail::append_raw_rlwe_to_gpu_packed(
                backend, result.ciphertexts, parms_id, raw.scale,
                raw.components);
        } else {
            std::vector<std::vector<std::uint64_t>> encrypted_components =
                backend.encrypt_zero_rlwe(parms_id, static_cast<double>(scale));
            detail::add_ntt_plain_to_raw_c0(
                encrypted_components, p0_plain_ntt, level.coeff_moduli,
                ring_degree);

            detail::RawRlweCiphertext raw;
            raw.parms_id = parms_id;
            raw.scale = static_cast<double>(scale);
            raw.degree = ring_degree;
            raw.tower_count = level.coeff_moduli.size();
            raw.components = encrypted_components;
            result.profile.online_comm_bytes +=
                detail::raw_rlwe_wire_bytes(raw);
            if (runtime && runtime->is_alice()) {
                detail::send_raw_rlwe_ciphertext(*runtime, raw);
                result.profile.online_ms += detail::elapsed_ms(online_start);
                continue;
            }

            detail::add_ntt_plain_to_raw_c0(
                encrypted_components, p1_plain_ntt, level.coeff_moduli,
                ring_degree);
            detail::append_raw_rlwe_to_gpu_packed(
                backend, result.ciphertexts, parms_id, static_cast<double>(scale),
                encrypted_components);
        }
        result.profile.online_ms += detail::elapsed_ms(online_start);
    }

    result.profile.total_ms = detail::elapsed_ms(start);
    result.profile.online_ms = result.profile.total_ms;
    result.profile.total_comm_bytes =
        result.profile.offline_comm_bytes + result.profile.online_comm_bytes;
    return result;
}
#endif

inline CoeffRlweBridgeResult mpc_to_coeff_rlwe_bridge(
    const seal::SEALContext& context,
    const seal::PublicKey& public_key,
    const linear::MpcMatrixShares& shares,
    std::size_t rows_per_ct,
    long double scale) {
    const std::size_t rows = ckks_matrix::row_count(shares.p0);
    const std::size_t cols = ckks_matrix::col_count(shares.p0);
    if (ckks_matrix::row_count(shares.p1) != rows ||
        ckks_matrix::col_count(shares.p1) != cols) {
        throw std::invalid_argument("MPC->coeff-RLWE share shape mismatch");
    }
    if (rows == 0 || cols == 0) {
        throw std::invalid_argument("MPC->coeff-RLWE input cannot be empty");
    }

    const auto start = detail::Clock::now();
    const auto parms_id = context.first_parms_id();
    const auto data = context.get_context_data(parms_id);
    if (!data) {
        throw std::invalid_argument("invalid first parms_id for MPC->coeff-RLWE");
    }
    const std::size_t ring_degree = data->parms().poly_modulus_degree();
    if (rows_per_ct == 0 || rows_per_ct * cols > ring_degree) {
        throw std::invalid_argument("invalid rows_per_ciphertext for MPC->coeff-RLWE");
    }
    const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
    if (moduli.empty()) {
        throw std::invalid_argument("MPC->coeff-RLWE saw empty modulus chain");
    }

    seal::Encryptor encryptor(context, public_key);
    const std::size_t strip_count = (rows + rows_per_ct - 1) / rows_per_ct;
    CoeffRlweBridgeResult result;
    result.ciphertexts.reserve(strip_count);
    TwoPartyRuntime* runtime = active_runtime();

    for (std::size_t strip = 0; strip < strip_count; ++strip) {
        std::vector<std::uint64_t> p0_plain_ntt(moduli.size() * ring_degree, 0);
        std::vector<std::uint64_t> p1_plain_ntt(moduli.size() * ring_degree, 0);
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t r = 0; r < rows_per_ct; ++r) {
                const std::size_t row = strip * rows_per_ct + r;
                if (row >= rows) {
                    break;
                }
                for (std::size_t col = 0; col < cols; ++col) {
                    const std::size_t coeff_index = col * rows_per_ct + r;
                    p0_plain_ntt[base + coeff_index] =
                        ckks_matrix::encode_scaled_to_mod(
                            shares.p0[row][col], scale, modulus);
                    p1_plain_ntt[base + coeff_index] =
                        ckks_matrix::encode_scaled_to_mod(
                            shares.p1[row][col], scale, modulus);
                }
            }
        }

        ckks_matrix::transform_poly_to_ntt_inplace(
            context, parms_id, p0_plain_ntt.data());
        ckks_matrix::transform_poly_to_ntt_inplace(
            context, parms_id, p1_plain_ntt.data());

        const auto online_start = detail::Clock::now();
        if (runtime && !runtime->is_alice()) {
            seal::Ciphertext encrypted =
                transformer_ckks::runtime::recv_seal_object<seal::Ciphertext>(*runtime, context);
            if (!encrypted.is_ntt_form()) {
                throw std::runtime_error("P1 received non-NTT MPC->coeff-RLWE ciphertext");
            }
            detail::add_ntt_plain_to_ct0(encrypted, p1_plain_ntt, moduli, ring_degree);
            result.ciphertexts.push_back(std::move(encrypted));
        } else {
            seal::Ciphertext encrypted;
            encryptor.encrypt_zero(parms_id, encrypted);
            encrypted.scale() = static_cast<double>(scale);
            detail::add_ntt_plain_to_ct0(encrypted, p0_plain_ntt, moduli, ring_degree);
            result.profile.online_comm_bytes += static_cast<std::uint64_t>(
                encrypted.save_size(seal::compr_mode_type::none));
            if (runtime && runtime->is_alice()) {
                transformer_ckks::runtime::send_seal_object(*runtime, encrypted);
                result.profile.online_ms += detail::elapsed_ms(online_start);
                continue;
            }
            detail::add_ntt_plain_to_ct0(encrypted, p1_plain_ntt, moduli, ring_degree);
            result.ciphertexts.push_back(std::move(encrypted));
        }
        result.profile.online_ms += detail::elapsed_ms(online_start);
    }

    result.profile.total_ms = detail::elapsed_ms(start);
    result.profile.online_ms = result.profile.total_ms;
    result.profile.total_comm_bytes =
        result.profile.offline_comm_bytes + result.profile.online_comm_bytes;
    return result;
}

inline linear::MpcMatrixShares coeff_rlwe_to_mpc_bridge(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const std::vector<seal::Ciphertext>& ciphertexts,
    std::size_t rows,
    std::size_t cols,
    std::size_t rows_per_ct,
    std::uint64_t seed,
    linear::ConversionProfile& profile,
    int share_integer_bits = 20) {
    TwoPartyRuntime* runtime = active_runtime();
    if (!runtime) {
        throw std::invalid_argument(
            "coeff_rlwe_to_mpc_bridge standalone path should use the local implementation");
    }

    const auto start = detail::Clock::now();
    linear::MpcMatrixShares shares;
    shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    shares.p1.assign(rows, std::vector<double>(cols, 0.0));

    const std::size_t expected_count = (rows + rows_per_ct - 1) / rows_per_ct;
    if (!runtime->is_alice() && ciphertexts.size() != expected_count) {
        throw std::invalid_argument("P1 CKKScoeff->MPC ciphertext count mismatch");
    }

    struct PendingFieldToRing {
        double active_scale = 0.0;
        std::uint64_t modulus = 0;
        std::vector<std::uint64_t> q_share;
        std::vector<std::pair<std::size_t, std::size_t>> indices;
    };
    struct BatchedFieldToRingEntry {
        double active_scale = 0.0;
        std::size_t row = 0;
        std::size_t col = 0;
    };
    struct BatchedFieldToRingGroup {
        std::uint64_t modulus = 0;
        int bit_out = 0;
        std::vector<std::uint64_t> q_share;
        std::vector<BatchedFieldToRingEntry> entries;
    };

    std::vector<PendingFieldToRing> pending(expected_count);

    for (std::size_t strip = 0; strip < expected_count; ++strip) {
        if (runtime->is_alice()) {
            seal::Ciphertext masked =
                transformer_ckks::runtime::recv_seal_object<seal::Ciphertext>(*runtime, context);
            const auto parms_id = masked.parms_id();
            const auto data = context.get_context_data(parms_id);
            if (!data) {
                throw std::invalid_argument("invalid masked parms_id in CKKScoeff->MPC");
            }
            const std::size_t ring_degree = data->parms().poly_modulus_degree();
            const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
            if (moduli.empty()) {
                throw std::invalid_argument("CKKScoeff->MPC saw empty modulus chain");
            }
            const std::uint64_t modulus = moduli.front();
            const double active_scale = masked.scale();
            if (rows_per_ct * cols > ring_degree) {
                throw std::invalid_argument("coefficient-packed matrix shape exceeds ring degree");
            }
            PendingFieldToRing& strip_pending = pending[strip];
            strip_pending.active_scale = active_scale;
            strip_pending.modulus = modulus;
            strip_pending.indices.reserve(rows_per_ct * cols);
            strip_pending.q_share.reserve(rows_per_ct * cols);

            seal::Decryptor decryptor(context, secret_key);
            seal::Plaintext plain;
            decryptor.decrypt(masked, plain);
            std::vector<std::uint64_t> coeffs(
                plain.data(), plain.data() + plain.coeff_count());
            ckks_matrix::transform_poly_from_ntt_inplace(context, parms_id, coeffs.data());
            for (std::size_t row_in_strip = 0; row_in_strip < rows_per_ct; ++row_in_strip) {
                const std::size_t row = strip * rows_per_ct + row_in_strip;
                if (row >= rows) {
                    break;
                }
                for (std::size_t col = 0; col < cols; ++col) {
                    const std::size_t coeff_index = col * rows_per_ct + row_in_strip;
                    strip_pending.indices.emplace_back(row, col);
                    strip_pending.q_share.push_back(coeffs[coeff_index] % modulus);
                }
            }
        } else {
            const seal::Ciphertext& ct = ciphertexts[strip];
            if (!ct.is_ntt_form()) {
                throw std::invalid_argument("P1 CKKScoeff->MPC expects NTT ciphertexts");
            }
            const auto parms_id = ct.parms_id();
            const auto data = context.get_context_data(parms_id);
            if (!data) {
                throw std::invalid_argument("invalid parms_id in P1 CKKScoeff->MPC");
            }
            const std::size_t ring_degree = data->parms().poly_modulus_degree();
            const auto moduli = ckks_matrix::coeff_moduli(context, parms_id);
            std::vector<std::uint64_t> mask_coeffs;
            mask_coeffs.assign(moduli.size() * ring_degree, 0);
            for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
                const std::uint64_t modulus = moduli[tower];
                const std::size_t base = tower * ring_degree;
                for (std::size_t i = 0; i < ring_degree; ++i) {
                    mask_coeffs[base + i] =
                        detail::sample_modulus_element(seed, modulus);
                }
            }
            std::vector<std::uint64_t> mask_ntt = mask_coeffs;
            ckks_matrix::transform_poly_to_ntt_inplace(context, parms_id, mask_ntt.data());
            seal::Ciphertext masked = ct;
            detail::add_ntt_plain_to_ct0(masked, mask_ntt, moduli, ring_degree);
            profile.online_comm_bytes += static_cast<std::uint64_t>(
                masked.save_size(seal::compr_mode_type::none));
            transformer_ckks::runtime::send_seal_object(*runtime, masked);

            const std::uint64_t modulus = moduli.front();
            PendingFieldToRing& strip_pending = pending[strip];
            strip_pending.active_scale = ct.scale();
            strip_pending.modulus = modulus;
            strip_pending.indices.reserve(rows_per_ct * cols);
            strip_pending.q_share.reserve(rows_per_ct * cols);
            for (std::size_t row_in_strip = 0; row_in_strip < rows_per_ct; ++row_in_strip) {
                const std::size_t row = strip * rows_per_ct + row_in_strip;
                if (row >= rows) {
                    break;
                }
                for (std::size_t col = 0; col < cols; ++col) {
                    const std::size_t coeff_index = col * rows_per_ct + row_in_strip;
                    const std::uint64_t mask_q = mask_coeffs[coeff_index] % modulus;
                    const std::uint64_t p1_q = mask_q == 0 ? 0 : modulus - mask_q;
                    strip_pending.indices.emplace_back(row, col);
                    strip_pending.q_share.push_back(p1_q);
                }
            }
        }
    }

    std::vector<BatchedFieldToRingGroup> f2r_groups;
    for (const PendingFieldToRing& strip_pending : pending) {
        if (strip_pending.q_share.empty()) {
            continue;
        }
        const int bit_out = detail::f2r_output_bits_for_scale(
            strip_pending.active_scale, strip_pending.modulus,
            share_integer_bits);
        BatchedFieldToRingGroup* group = nullptr;
        for (auto& candidate : f2r_groups) {
            if (candidate.modulus == strip_pending.modulus &&
                candidate.bit_out == bit_out) {
                group = &candidate;
                break;
            }
        }
        if (!group) {
            f2r_groups.push_back({strip_pending.modulus, bit_out, {}, {}});
            group = &f2r_groups.back();
        }
        if (strip_pending.q_share.size() != strip_pending.indices.size()) {
            throw std::runtime_error("CKKScoeff->MPC has mismatched pending F2R metadata");
        }
        group->q_share.reserve(group->q_share.size() + strip_pending.q_share.size());
        group->entries.reserve(group->entries.size() + strip_pending.indices.size());
        for (std::size_t i = 0; i < strip_pending.q_share.size(); ++i) {
            const auto [row, col] = strip_pending.indices[i];
            group->q_share.push_back(strip_pending.q_share[i]);
            group->entries.push_back({strip_pending.active_scale, row, col});
        }
    }

    for (const BatchedFieldToRingGroup& group : f2r_groups) {
        const FieldToRingResult ring = field_to_ring_local_share(
            group.q_share, group.modulus, group.bit_out);
        if (ring.ring_share.size() != group.entries.size()) {
            throw std::runtime_error("SCI field-to-ring returned an invalid share count");
        }
        profile.online_comm_bytes += ring.comm_bytes;
        profile.online_ms += ring.wall_ms;
        for (std::size_t i = 0; i < group.entries.size(); ++i) {
            const BatchedFieldToRingEntry& entry = group.entries[i];
            const double value =
                static_cast<double>(ring.ring_share[i]) /
                entry.active_scale;
            if (runtime->is_alice()) {
                shares.p0[entry.row][entry.col] = value;
            } else {
                shares.p1[entry.row][entry.col] = value;
            }
        }
    }
    profile.total_ms = detail::elapsed_ms(start);
    profile.online_ms = profile.total_ms;
    profile.total_comm_bytes = profile.offline_comm_bytes + profile.online_comm_bytes;
    return shares;
}

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
inline linear::MpcMatrixShares coeff_rlwe_to_mpc_bridge(
    const ckks_matrix::GpuCkksBackend& gpu_backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t rows,
    std::size_t cols,
    std::size_t rows_per_ct,
    std::uint64_t seed,
    linear::ConversionProfile& profile,
    int share_integer_bits = 20) {
    TwoPartyRuntime* runtime = active_runtime();
    if (!runtime) {
        throw std::invalid_argument(
            "GPU coeff_rlwe_to_mpc_bridge standalone path should use the local implementation");
    }

    const auto start = detail::Clock::now();
    linear::MpcMatrixShares shares;
    shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    shares.p1.assign(rows, std::vector<double>(cols, 0.0));

    const std::size_t expected_count = (rows + rows_per_ct - 1) / rows_per_ct;
    if (!runtime->is_alice() && ciphertexts.ciphertexts.size() != expected_count) {
        throw std::invalid_argument("P1 GPU CKKScoeff->MPC ciphertext count mismatch");
    }

    struct PendingFieldToRing {
        double active_scale = 0.0;
        std::uint64_t modulus = 0;
        std::vector<std::uint64_t> q_share;
        std::vector<std::pair<std::size_t, std::size_t>> indices;
    };
    struct BatchedFieldToRingEntry {
        double active_scale = 0.0;
        std::size_t row = 0;
        std::size_t col = 0;
    };
    struct BatchedFieldToRingGroup {
        std::uint64_t modulus = 0;
        int bit_out = 0;
        std::vector<std::uint64_t> q_share;
        std::vector<BatchedFieldToRingEntry> entries;
    };

    std::vector<PendingFieldToRing> pending(expected_count);

    for (std::size_t strip = 0; strip < expected_count; ++strip) {
        if (runtime->is_alice()) {
            detail::RawRlweCiphertext masked =
                detail::recv_raw_rlwe_ciphertext(*runtime);
            const auto backend_parms_id = masked.parms_id;
            const auto level = gpu_backend.level_info(backend_parms_id);
            const std::size_t ring_degree = level.poly_modulus_degree;
            const auto moduli = level.coeff_moduli;
            if (moduli.empty()) {
                throw std::invalid_argument("GPU CKKScoeff->MPC saw empty modulus chain");
            }
            if (masked.degree != ring_degree ||
                masked.tower_count != moduli.size()) {
                throw std::invalid_argument("raw GPU CKKScoeff->MPC shape mismatch");
            }
            const std::uint64_t modulus = moduli.front();
            const double active_scale = masked.scale;
            if (rows_per_ct * cols > ring_degree) {
                throw std::invalid_argument("coefficient-packed matrix shape exceeds ring degree");
            }
            PendingFieldToRing& strip_pending = pending[strip];
            strip_pending.active_scale = active_scale;
            strip_pending.modulus = modulus;
            strip_pending.indices.reserve(rows_per_ct * cols);
            strip_pending.q_share.reserve(rows_per_ct * cols);

            std::vector<std::uint64_t> coeffs =
                ckks_matrix::decrypt_rlwe_ciphertext_to_coeffs_gpu(
                    gpu_backend, backend_parms_id, masked.components,
                    masked.scale);
            for (std::size_t row_in_strip = 0; row_in_strip < rows_per_ct; ++row_in_strip) {
                const std::size_t row = strip * rows_per_ct + row_in_strip;
                if (row >= rows) {
                    break;
                }
                for (std::size_t col = 0; col < cols; ++col) {
                    const std::size_t coeff_index = col * rows_per_ct + row_in_strip;
                    strip_pending.indices.emplace_back(row, col);
                    strip_pending.q_share.push_back(coeffs[coeff_index] % modulus);
                }
            }
        } else {
            const auto backend_parms_id = ciphertexts.parms_id;
            const auto level = gpu_backend.level_info(backend_parms_id);
            const std::size_t ring_degree = level.poly_modulus_degree;
            const auto moduli = level.coeff_moduli;
            if (moduli.empty()) {
                throw std::invalid_argument("P1 GPU CKKScoeff->MPC saw empty modulus chain");
            }
            if (rows_per_ct * cols > ring_degree) {
                throw std::invalid_argument("coefficient-packed matrix shape exceeds ring degree");
            }

            std::vector<std::uint64_t> mask_coeffs;
            mask_coeffs.assign(moduli.size() * ring_degree, 0);
            for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
                const std::uint64_t modulus = moduli[tower];
                const std::size_t base = tower * ring_degree;
                for (std::size_t i = 0; i < ring_degree; ++i) {
                    mask_coeffs[base + i] =
                        detail::sample_modulus_element(seed, modulus);
                }
            }
            std::vector<std::uint64_t> mask_ntt =
                gpu_backend.encode_coefficients(
                    backend_parms_id, mask_coeffs, ciphertexts.scale, true).coeffs;
            detail::RawRlweCiphertext masked;
            masked.parms_id = backend_parms_id;
            masked.scale = ciphertexts.scale;
            masked.degree = ring_degree;
            masked.tower_count = moduli.size();
            masked.components =
                ckks_matrix::download_gpu_rlwe_ciphertext_with_c0_ntt_mask(
                    gpu_backend, backend_parms_id, ciphertexts, strip, mask_ntt);
            profile.online_comm_bytes += detail::raw_rlwe_wire_bytes(masked);
            detail::send_raw_rlwe_ciphertext(*runtime, masked);

            const std::uint64_t modulus = moduli.front();
            PendingFieldToRing& strip_pending = pending[strip];
            strip_pending.active_scale = masked.scale;
            strip_pending.modulus = modulus;
            strip_pending.indices.reserve(rows_per_ct * cols);
            strip_pending.q_share.reserve(rows_per_ct * cols);
            for (std::size_t row_in_strip = 0; row_in_strip < rows_per_ct; ++row_in_strip) {
                const std::size_t row = strip * rows_per_ct + row_in_strip;
                if (row >= rows) {
                    break;
                }
                for (std::size_t col = 0; col < cols; ++col) {
                    const std::size_t coeff_index = col * rows_per_ct + row_in_strip;
                    const std::uint64_t mask_q = mask_coeffs[coeff_index] % modulus;
                    const std::uint64_t p1_q = mask_q == 0 ? 0 : modulus - mask_q;
                    strip_pending.indices.emplace_back(row, col);
                    strip_pending.q_share.push_back(p1_q);
                }
            }
        }
    }

    std::vector<BatchedFieldToRingGroup> f2r_groups;
    for (const PendingFieldToRing& strip_pending : pending) {
        if (strip_pending.q_share.empty()) {
            continue;
        }
        const int bit_out = detail::f2r_output_bits_for_scale(
            strip_pending.active_scale, strip_pending.modulus,
            share_integer_bits);
        BatchedFieldToRingGroup* group = nullptr;
        for (auto& candidate : f2r_groups) {
            if (candidate.modulus == strip_pending.modulus &&
                candidate.bit_out == bit_out) {
                group = &candidate;
                break;
            }
        }
        if (!group) {
            f2r_groups.push_back({strip_pending.modulus, bit_out, {}, {}});
            group = &f2r_groups.back();
        }
        if (strip_pending.q_share.size() != strip_pending.indices.size()) {
            throw std::runtime_error("GPU CKKScoeff->MPC has mismatched pending F2R metadata");
        }
        group->q_share.reserve(group->q_share.size() + strip_pending.q_share.size());
        group->entries.reserve(group->entries.size() + strip_pending.indices.size());
        for (std::size_t i = 0; i < strip_pending.q_share.size(); ++i) {
            const auto [row, col] = strip_pending.indices[i];
            group->q_share.push_back(strip_pending.q_share[i]);
            group->entries.push_back({strip_pending.active_scale, row, col});
        }
    }

    for (const BatchedFieldToRingGroup& group : f2r_groups) {
        const FieldToRingResult ring = field_to_ring_local_share(
            group.q_share, group.modulus, group.bit_out);
        if (ring.ring_share.size() != group.entries.size()) {
            throw std::runtime_error("SCI field-to-ring returned an invalid share count");
        }
        profile.online_comm_bytes += ring.comm_bytes;
        profile.online_ms += ring.wall_ms;
        for (std::size_t i = 0; i < group.entries.size(); ++i) {
            const BatchedFieldToRingEntry& entry = group.entries[i];
            const double value =
                static_cast<double>(ring.ring_share[i]) /
                entry.active_scale;
            if (runtime->is_alice()) {
                shares.p0[entry.row][entry.col] = value;
            } else {
                shares.p1[entry.row][entry.col] = value;
            }
        }
    }
    profile.total_ms = detail::elapsed_ms(start);
    profile.online_ms = profile.total_ms;
    profile.total_comm_bytes = profile.offline_comm_bytes + profile.online_comm_bytes;
    return shares;
}

inline linear::MpcMatrixShares coeff_rlwe_to_mpc_bridge(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t rows,
    std::size_t cols,
    std::size_t rows_per_ct,
    std::uint64_t seed,
    linear::ConversionProfile& profile,
    int share_integer_bits = 20) {
    ckks_matrix::SealGpuCkksBackend gpu_backend(context, &secret_key);
    return coeff_rlwe_to_mpc_bridge(
        gpu_backend, ciphertexts, rows, cols, rows_per_ct, seed, profile,
        share_integer_bits);
}

inline linear::MpcMatrixShares coeff_rlwe_to_mpc_gpu_local(
    const ckks_matrix::GpuCkksBackend& gpu_backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t rows,
    std::size_t cols,
    std::size_t rows_per_ct,
    std::uint64_t seed,
    linear::ConversionProfile& profile) {
    if (ciphertexts.ciphertexts.empty()) {
        throw std::invalid_argument("GPU CKKScoeff->MPC conversion needs ciphertexts");
    }
    const std::size_t expected_count = (rows + rows_per_ct - 1) / rows_per_ct;
    if (ciphertexts.ciphertexts.size() != expected_count) {
        throw std::invalid_argument("GPU CKKScoeff->MPC ciphertext count mismatch");
    }

    const auto start = detail::Clock::now();
    struct CoeffShareEntry {
        std::size_t row;
        std::size_t col;
        std::uint64_t p0_q;
        std::uint64_t p1_q;
    };

    linear::MpcMatrixShares shares;
    shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    shares.p1.assign(rows, std::vector<double>(cols, 0.0));
    std::vector<CoeffShareEntry> entries;
    entries.reserve(rows * cols);

    std::uint64_t active_modulus = 0;
    double active_scale = 0.0;
    std::uint64_t masked_ciphertext_comm_bytes = 0;

    for (std::size_t strip = 0; strip < expected_count; ++strip) {
        const auto backend_parms_id = ciphertexts.parms_id;
        const auto level = gpu_backend.level_info(backend_parms_id);
        const std::size_t ring_degree = level.poly_modulus_degree;
        const auto moduli = level.coeff_moduli;
        if (moduli.empty()) {
            throw std::invalid_argument("GPU CKKScoeff->MPC conversion saw empty modulus chain");
        }
        if (rows_per_ct * cols > ring_degree) {
            throw std::invalid_argument("coefficient-packed matrix shape exceeds ring degree");
        }
        if (active_modulus == 0) {
            active_modulus = moduli.front();
            active_scale = ciphertexts.scale;
        } else if (active_modulus != moduli.front()) {
            throw std::invalid_argument("GPU CKKScoeff->MPC conversion saw inconsistent moduli");
        }

        std::vector<std::uint64_t> mask_coeffs(moduli.size() * ring_degree, 0);
        for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
            const std::uint64_t modulus = moduli[tower];
            const std::size_t base = tower * ring_degree;
            for (std::size_t i = 0; i < ring_degree; ++i) {
                mask_coeffs[base + i] =
                    detail::sample_modulus_element(seed, modulus);
            }
        }

        std::vector<std::uint64_t> mask_ntt =
            gpu_backend.encode_coefficients(
                backend_parms_id, mask_coeffs, ciphertexts.scale, true).coeffs;
        detail::RawRlweCiphertext masked;
        masked.parms_id = backend_parms_id;
        masked.scale = ciphertexts.scale;
        masked.degree = ring_degree;
        masked.tower_count = moduli.size();
        masked.components =
            ckks_matrix::download_gpu_rlwe_ciphertext_with_c0_ntt_mask(
                gpu_backend, backend_parms_id, ciphertexts, strip, mask_ntt);
        masked_ciphertext_comm_bytes += detail::raw_rlwe_wire_bytes(masked);
        if (active_scale == 0.0) {
            active_scale = masked.scale;
        }

        std::vector<std::uint64_t> masked_coeffs =
            ckks_matrix::decrypt_rlwe_ciphertext_to_coeffs_gpu(
                gpu_backend, backend_parms_id, masked.components,
                masked.scale);

        const std::uint64_t modulus = moduli.front();
        for (std::size_t row_in_strip = 0; row_in_strip < rows_per_ct; ++row_in_strip) {
            const std::size_t row = strip * rows_per_ct + row_in_strip;
            if (row >= rows) {
                break;
            }
            for (std::size_t col = 0; col < cols; ++col) {
                const std::size_t coeff_index = col * rows_per_ct + row_in_strip;
                const std::uint64_t p0_q = masked_coeffs[coeff_index] % modulus;
                const std::uint64_t mask_q = mask_coeffs[coeff_index] % modulus;
                const std::uint64_t p1_q = mask_q == 0 ? 0 : modulus - mask_q;
                entries.push_back({row, col, p0_q, p1_q});
            }
        }
    }

    std::vector<std::uint64_t> p0_q(entries.size(), 0);
    std::vector<std::uint64_t> p1_q(entries.size(), 0);
    for (std::size_t i = 0; i < entries.size(); ++i) {
        p0_q[i] = entries[i].p0_q;
        p1_q[i] = entries[i].p1_q;
    }
    const detail::LocalRingShareVectors ring_shares =
        detail::field_to_ring_plain_shares(p0_q, p1_q, active_modulus);

    profile.online_comm_bytes += masked_ciphertext_comm_bytes + ring_shares.comm_bytes;
    profile.total_comm_bytes =
        profile.offline_comm_bytes + profile.online_comm_bytes;
    profile.total_ms = detail::elapsed_ms(start);
    profile.online_ms = profile.total_ms;

    for (std::size_t i = 0; i < entries.size(); ++i) {
        shares.p0[entries[i].row][entries[i].col] =
            static_cast<double>(ring_shares.p0[i]) / active_scale;
        shares.p1[entries[i].row][entries[i].col] =
            static_cast<double>(ring_shares.p1[i]) / active_scale;
    }
    return shares;
}

inline linear::MpcMatrixShares coeff_rlwe_to_mpc_gpu_local(
    const seal::SEALContext& context,
    const seal::SecretKey& secret_key,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t rows,
    std::size_t cols,
    std::size_t rows_per_ct,
    std::uint64_t seed,
    linear::ConversionProfile& profile) {
    ckks_matrix::SealGpuCkksBackend gpu_backend(context, &secret_key);
    return coeff_rlwe_to_mpc_gpu_local(
        gpu_backend, ciphertexts, rows, cols, rows_per_ct, seed, profile);
}
#endif

}  // namespace transformer_ckks::runtime
