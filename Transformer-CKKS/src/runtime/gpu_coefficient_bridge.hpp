#pragma once

#include "gpu_ckks_core.hpp"
#include "gpu_rlwe_pipeline.hpp"
#include "linear/conversion_profile.hpp"
#include "linear/mpc_types.hpp"
#include "modular_arith.hpp"
#include "runtime/sci_bridge.hpp"
#include "runtime/two_party_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace transformer_ckks::runtime {

struct GpuCoeffRlweBridgeResult {
    ckks_matrix::GpuPackedRlweCiphertexts ciphertexts;
    linear::ConversionProfile profile;
};

namespace gpu_bridge_detail {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(const Clock::time_point& start) {
    return std::chrono::duration<double, std::milli>(
               Clock::now() - start)
        .count();
}

inline std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline std::uint64_t sample_modulus_element(
    std::uint64_t& state,
    std::uint64_t modulus) {
    return splitmix64(state) % modulus;
}

inline double sample_bounded_real_mask(std::uint64_t& state) {
    const std::uint64_t bits = splitmix64(state);
    const int centered = static_cast<int>(bits % 2000001ULL) - 1000000;
    return static_cast<double>(centered) / 1000000.0;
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
    result.p1.resize(p0_q.size());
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

inline int f2r_output_bits_for_scale(
    double active_scale,
    std::uint64_t modulus,
    int share_integer_bits) {
    if (!(active_scale > 0.0)) {
        throw std::invalid_argument("field-to-ring saw a non-positive CKKS scale");
    }
    if (share_integer_bits < 1 || share_integer_bits > 22) {
        throw std::invalid_argument("field-to-ring share_integer_bits out of range");
    }
    const int modulus_bits = modulus_bit_length(modulus);
    const int scale_bits =
        std::max(0, static_cast<int>(std::llround(std::log2(active_scale))));
    return std::max(
        1, std::min({63, modulus_bits, scale_bits + share_integer_bits + 1}));
}

inline int gpu_coeff_f2r_share_integer_bits() {
    constexpr int kDefaultShareIntegerBits = 20;
    const char* value =
        std::getenv("CHAMELEON_GPU_COEFF_F2R_SHARE_INTEGER_BITS");
    if (value == nullptr || *value == '\0') {
        return kDefaultShareIntegerBits;
    }
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || parsed < 1 || parsed > 22) {
        throw std::invalid_argument(
            "CHAMELEON_GPU_COEFF_F2R_SHARE_INTEGER_BITS must be in [1,22]");
    }
    return static_cast<int>(parsed);
}

inline void add_ntt_plain_to_components_c0(
    std::vector<std::vector<std::uint64_t>>& components,
    const std::vector<std::uint64_t>& plain_ntt,
    const std::vector<std::uint64_t>& moduli,
    std::size_t ring_degree) {
    if (components.empty()) {
        throw std::invalid_argument("raw RLWE ciphertext has no components");
    }
    if (components.front().size() != plain_ntt.size()) {
        throw std::invalid_argument("raw RLWE c0/plain shape mismatch");
    }
    for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
        const std::uint64_t modulus = moduli[tower];
        const std::size_t base = tower * ring_degree;
        for (std::size_t i = 0; i < ring_degree; ++i) {
            components[0][base + i] =
                ckks_matrix::add_mod(
                    components[0][base + i], plain_ntt[base + i], modulus);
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
        throw std::invalid_argument("GPU MPC->coeff RLWE metadata mismatch");
    }
    auto device_ciphertext = ckks_matrix::gpu::gpu_upload_rlwe_ciphertext(
        backend.gpu_context(parms_id), components_ntt, true, scale);
    output.ciphertexts.push_back(
        std::make_shared<ckks_matrix::gpu::GpuDeviceRlweCiphertext>(
            std::move(device_ciphertext)));
}

struct RawRlweCiphertext {
    ckks_matrix::GpuBackendParmsId parms_id{};
    double scale = 1.0;
    std::size_t degree = 0;
    std::size_t tower_count = 0;
    std::vector<std::vector<std::uint64_t>> components;
};

constexpr std::uint64_t kRawRlweCompactBatchMagic =
    0x4348414d524c5745ULL;  // "CHAMRLWE"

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

inline std::uint64_t raw_rlwe_wire_bytes(
    const RawRlweCiphertext& ciphertext) {
    std::uint64_t bytes = sizeof(std::uint64_t);
    bytes += sizeof(ckks_matrix::GpuBackendParmsId);
    bytes += sizeof(double);
    bytes += 3 * sizeof(std::uint64_t);
    bytes += static_cast<std::uint64_t>(
        ciphertext.components.size() * ciphertext.degree *
        ciphertext.tower_count * sizeof(std::uint64_t));
    return bytes;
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

inline void set_raw_rlwe_ciphertext_moduli(
    RawRlweCiphertext& ciphertext,
    const std::vector<std::uint64_t>& coeff_moduli) {
    ciphertext.tower_count = coeff_moduli.size();
}

inline bool raw_rlwe_batch_has_shared_shape(
    const std::vector<RawRlweCiphertext>& ciphertexts) {
    if (ciphertexts.empty()) {
        return false;
    }
    const auto& first = ciphertexts.front();
    if (first.degree == 0 || first.tower_count == 0 ||
        first.components.size() < 2) {
        return false;
    }
    for (const auto& ciphertext : ciphertexts) {
        if (ciphertext.parms_id != first.parms_id ||
            ciphertext.scale != first.scale ||
            ciphertext.degree != first.degree ||
            ciphertext.tower_count != first.tower_count ||
            ciphertext.components.size() != first.components.size()) {
            return false;
        }
        const std::size_t words_per_component =
            ciphertext.degree * ciphertext.tower_count;
        for (const auto& component : ciphertext.components) {
            if (component.size() != words_per_component) {
                return false;
            }
        }
    }
    return true;
}

inline std::uint64_t raw_rlwe_compact_batch_wire_bytes_for_shape(
    std::size_t ciphertext_count,
    std::size_t degree,
    std::size_t tower_count,
    std::size_t component_count) {
    std::uint64_t bytes = sizeof(std::uint64_t);  // send_bytes length prefix
    bytes += sizeof(std::uint64_t);               // compact batch magic
    bytes += sizeof(std::uint64_t);               // ciphertext count
    bytes += sizeof(ckks_matrix::GpuBackendParmsId);
    bytes += sizeof(double);
    bytes += 3 * sizeof(std::uint64_t);
    bytes += static_cast<std::uint64_t>(
        ciphertext_count * component_count * degree * tower_count *
        sizeof(std::uint64_t));
    return bytes;
}

inline std::uint64_t raw_rlwe_batch_wire_bytes_for_moduli(
    std::size_t ciphertext_count,
    std::size_t degree,
    const std::vector<std::uint64_t>& coeff_moduli,
    std::size_t component_count) {
    if (ciphertext_count == 0) {
        return 2 * sizeof(std::uint64_t);
    }
    return raw_rlwe_compact_batch_wire_bytes_for_shape(
        ciphertext_count, degree, coeff_moduli.size(), component_count);
}

inline std::uint64_t raw_rlwe_batch_wire_bytes_for_shape(
    std::size_t ciphertext_count,
    std::size_t degree,
    std::size_t tower_count,
    std::size_t component_count) {
    if (ciphertext_count == 0) {
        return 2 * sizeof(std::uint64_t);
    }
    return raw_rlwe_compact_batch_wire_bytes_for_shape(
        ciphertext_count, degree, tower_count, component_count);
}

inline void append_raw_rlwe_ciphertext_payload(
    std::vector<std::uint8_t>& payload,
    const RawRlweCiphertext& ciphertext) {
    if (ciphertext.degree == 0 || ciphertext.tower_count == 0 ||
        ciphertext.components.size() < 2) {
        throw std::invalid_argument("raw RLWE ciphertext has invalid shape");
    }
    const std::size_t words_per_component =
        ciphertext.degree * ciphertext.tower_count;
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
}

inline std::vector<std::uint8_t> pack_raw_rlwe_ciphertext(
    const RawRlweCiphertext& ciphertext) {
    std::vector<std::uint8_t> payload;
    payload.reserve(static_cast<std::size_t>(
        raw_rlwe_wire_bytes(ciphertext) - sizeof(std::uint64_t)));
    append_raw_rlwe_ciphertext_payload(payload, ciphertext);
    return payload;
}

inline RawRlweCiphertext unpack_raw_rlwe_ciphertext_payload_at(
    const std::vector<std::uint8_t>& payload,
    std::size_t& offset) {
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
    return ciphertext;
}

inline RawRlweCiphertext unpack_raw_rlwe_ciphertext(
    const std::vector<std::uint8_t>& payload) {
    std::size_t offset = 0;
    RawRlweCiphertext ciphertext =
        unpack_raw_rlwe_ciphertext_payload_at(payload, offset);
    if (offset != payload.size()) {
        throw std::runtime_error("raw RLWE payload has trailing bytes");
    }
    return ciphertext;
}

inline std::uint64_t raw_rlwe_batch_wire_bytes(
    const std::vector<RawRlweCiphertext>& ciphertexts) {
    if (raw_rlwe_batch_has_shared_shape(ciphertexts)) {
        const auto& first = ciphertexts.front();
        return raw_rlwe_compact_batch_wire_bytes_for_shape(
            ciphertexts.size(), first.degree, first.tower_count,
            first.components.size());
    }
    std::uint64_t bytes = sizeof(std::uint64_t);
    bytes += sizeof(std::uint64_t);
    for (const auto& ciphertext : ciphertexts) {
        bytes += raw_rlwe_wire_bytes(ciphertext) - sizeof(std::uint64_t);
    }
    return bytes;
}

inline void append_raw_rlwe_ciphertext_components(
    std::vector<std::uint8_t>& payload,
    const RawRlweCiphertext& ciphertext) {
    const std::size_t words_per_component =
        ciphertext.degree * ciphertext.tower_count;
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
}

inline std::vector<std::uint8_t> pack_raw_rlwe_ciphertext_batch(
    const std::vector<RawRlweCiphertext>& ciphertexts) {
    std::vector<std::uint8_t> payload;
    payload.reserve(static_cast<std::size_t>(
        raw_rlwe_batch_wire_bytes(ciphertexts) - sizeof(std::uint64_t)));
    if (raw_rlwe_batch_has_shared_shape(ciphertexts)) {
        const auto& first = ciphertexts.front();
        append_trivial(payload, kRawRlweCompactBatchMagic);
        append_trivial(
            payload, static_cast<std::uint64_t>(ciphertexts.size()));
        const auto* parms_bytes =
            reinterpret_cast<const std::uint8_t*>(&first.parms_id);
        payload.insert(payload.end(), parms_bytes,
                       parms_bytes + sizeof(ckks_matrix::GpuBackendParmsId));
        append_trivial(payload, first.scale);
        append_trivial(payload, static_cast<std::uint64_t>(first.degree));
        append_trivial(payload, static_cast<std::uint64_t>(first.tower_count));
        append_trivial(
            payload, static_cast<std::uint64_t>(first.components.size()));
        for (const auto& ciphertext : ciphertexts) {
            append_raw_rlwe_ciphertext_components(payload, ciphertext);
        }
        return payload;
    }
    append_trivial(
        payload, static_cast<std::uint64_t>(ciphertexts.size()));
    for (const auto& ciphertext : ciphertexts) {
        append_raw_rlwe_ciphertext_payload(payload, ciphertext);
    }
    return payload;
}

inline std::vector<RawRlweCiphertext> unpack_raw_rlwe_ciphertext_batch_legacy(
    const std::vector<std::uint8_t>& payload,
    std::size_t& offset,
    std::uint64_t count) {
    if (count > static_cast<std::uint64_t>(
                    std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("raw RLWE batch is too large");
    }
    std::vector<RawRlweCiphertext> ciphertexts;
    ciphertexts.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
        ciphertexts.push_back(
            unpack_raw_rlwe_ciphertext_payload_at(payload, offset));
    }
    return ciphertexts;
}

inline std::vector<RawRlweCiphertext> unpack_raw_rlwe_ciphertext_batch_compact(
    const std::vector<std::uint8_t>& payload,
    std::size_t& offset) {
    const std::uint64_t count = read_trivial<std::uint64_t>(payload, offset);
    if (count > static_cast<std::uint64_t>(
                    std::numeric_limits<std::size_t>::max())) {
        throw std::runtime_error("compact raw RLWE batch is too large");
    }
    RawRlweCiphertext shared;
    if (payload.size() - offset < sizeof(ckks_matrix::GpuBackendParmsId)) {
        throw std::runtime_error("compact raw RLWE batch is truncated");
    }
    std::memcpy(&shared.parms_id, payload.data() + offset,
                sizeof(ckks_matrix::GpuBackendParmsId));
    offset += sizeof(ckks_matrix::GpuBackendParmsId);
    shared.scale = read_trivial<double>(payload, offset);
    shared.degree = static_cast<std::size_t>(
        read_trivial<std::uint64_t>(payload, offset));
    shared.tower_count = static_cast<std::size_t>(
        read_trivial<std::uint64_t>(payload, offset));
    const std::size_t component_count = static_cast<std::size_t>(
        read_trivial<std::uint64_t>(payload, offset));
    if (shared.degree == 0 || shared.tower_count == 0 ||
        component_count < 2) {
        throw std::runtime_error("compact raw RLWE batch has invalid shape");
    }

    const std::size_t words_per_component =
        shared.degree * shared.tower_count;
    const std::size_t component_bytes =
        words_per_component * sizeof(std::uint64_t);
    std::vector<RawRlweCiphertext> ciphertexts;
    ciphertexts.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
        RawRlweCiphertext ciphertext;
        ciphertext.parms_id = shared.parms_id;
        ciphertext.scale = shared.scale;
        ciphertext.degree = shared.degree;
        ciphertext.tower_count = shared.tower_count;
        ciphertext.components.assign(
            component_count,
            std::vector<std::uint64_t>(words_per_component, 0));
        for (auto& component : ciphertext.components) {
            if (payload.size() - offset < component_bytes) {
                throw std::runtime_error(
                    "compact raw RLWE batch is truncated");
            }
            std::memcpy(component.data(), payload.data() + offset,
                        component_bytes);
            offset += component_bytes;
        }
        ciphertexts.push_back(std::move(ciphertext));
    }
    return ciphertexts;
}

inline std::vector<RawRlweCiphertext> unpack_raw_rlwe_ciphertext_batch(
    const std::vector<std::uint8_t>& payload) {
    std::size_t offset = 0;
    const std::uint64_t first_word =
        read_trivial<std::uint64_t>(payload, offset);
    std::vector<RawRlweCiphertext> ciphertexts;
    if (first_word == kRawRlweCompactBatchMagic) {
        ciphertexts =
            unpack_raw_rlwe_ciphertext_batch_compact(payload, offset);
    } else {
        ciphertexts =
            unpack_raw_rlwe_ciphertext_batch_legacy(
                payload, offset, first_word);
    }
    if (offset != payload.size()) {
        throw std::runtime_error("raw RLWE batch payload has trailing bytes");
    }
    return ciphertexts;
}

inline void send_raw_rlwe_ciphertext(TwoPartyRuntime& runtime,
                                     const RawRlweCiphertext& ciphertext) {
    runtime.send_bytes(pack_raw_rlwe_ciphertext(ciphertext));
}

inline RawRlweCiphertext recv_raw_rlwe_ciphertext(TwoPartyRuntime& runtime) {
    return unpack_raw_rlwe_ciphertext(runtime.recv_bytes());
}

inline void send_raw_rlwe_ciphertext_batch(
    TwoPartyRuntime& runtime,
    const std::vector<RawRlweCiphertext>& ciphertexts) {
    runtime.send_bytes(pack_raw_rlwe_ciphertext_batch(ciphertexts));
}

inline std::vector<RawRlweCiphertext> recv_raw_rlwe_ciphertext_batch(
    TwoPartyRuntime& runtime) {
    return unpack_raw_rlwe_ciphertext_batch(runtime.recv_bytes());
}

inline std::vector<std::vector<std::uint64_t>>
download_gpu_rlwe_ciphertext_with_c0_ntt_mask(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& packed,
    std::size_t index,
    const std::vector<std::uint64_t>& c0_ntt_mask) {
    if (index >= packed.ciphertexts.size() || !packed.ciphertexts[index]) {
        throw std::invalid_argument("GPU RLWE ciphertext index is invalid");
    }
    auto clone = ckks_matrix::gpu::gpu_clone_rlwe_ciphertext(
        *packed.ciphertexts[index]);
    auto mask = ckks_matrix::gpu::gpu_upload_rns_poly(
        backend.gpu_context(packed.parms_id), c0_ntt_mask);
    ckks_matrix::gpu::gpu_add_rns_poly_to_rlwe_c0_inplace(
        backend.gpu_context(packed.parms_id), clone, mask);
    return ckks_matrix::gpu::gpu_download_rlwe_ciphertext(clone);
}

inline ckks_matrix::gpu::GpuDeviceRlweCiphertext
clone_gpu_rlwe_ciphertext_with_c0_ntt_mask(
    const ckks_matrix::GpuCkksBackend& backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& packed,
    std::size_t index,
    const std::vector<std::uint64_t>& c0_ntt_mask) {
    if (index >= packed.ciphertexts.size() || !packed.ciphertexts[index]) {
        throw std::invalid_argument("GPU RLWE ciphertext index is invalid");
    }
    auto clone = ckks_matrix::gpu::gpu_clone_rlwe_ciphertext(
        *packed.ciphertexts[index]);
    auto mask = ckks_matrix::gpu::gpu_upload_rns_poly(
        backend.gpu_context(packed.parms_id), c0_ntt_mask);
    ckks_matrix::gpu::gpu_add_rns_poly_to_rlwe_c0_inplace(
        backend.gpu_context(packed.parms_id), clone, mask);
    return clone;
}

}  // namespace gpu_bridge_detail

inline GpuCoeffRlweBridgeResult gpu_mpc_to_coeff_rlwe_bridge(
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

    const auto start = gpu_bridge_detail::Clock::now();
    const auto parms_id = backend.first_parms_id();
    const auto level = backend.level_info(parms_id);
    const std::size_t ring_degree = level.poly_modulus_degree;
    if (rows_per_ct == 0 || rows_per_ct * cols > ring_degree) {
        throw std::invalid_argument(
            "invalid rows_per_ciphertext for GPU MPC->coeff-RLWE");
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
        for (std::size_t tower = 0; tower < level.coeff_moduli.size();
             ++tower) {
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

        const auto p0_plain_ntt =
            backend.encode_coefficients(
                parms_id, p0_coeffs, static_cast<double>(scale), true).coeffs;
        const auto p1_plain_ntt =
            backend.encode_coefficients(
                parms_id, p1_coeffs, static_cast<double>(scale), true).coeffs;

        const auto online_start = gpu_bridge_detail::Clock::now();
        if (runtime && !runtime->is_alice()) {
            gpu_bridge_detail::RawRlweCiphertext raw =
                gpu_bridge_detail::recv_raw_rlwe_ciphertext(*runtime);
            if (raw.parms_id != parms_id || raw.degree != ring_degree ||
                raw.tower_count != level.coeff_moduli.size()) {
                throw std::runtime_error(
                    "P1 received invalid GPU MPC->coeff-RLWE ciphertext");
            }
            gpu_bridge_detail::add_ntt_plain_to_components_c0(
                raw.components, p1_plain_ntt, level.coeff_moduli, ring_degree);
            gpu_bridge_detail::append_raw_rlwe_to_gpu_packed(
                backend, result.ciphertexts, parms_id, raw.scale,
                raw.components);
        } else {
            auto encrypted_components =
                backend.encrypt_zero_rlwe(parms_id, static_cast<double>(scale));
            gpu_bridge_detail::add_ntt_plain_to_components_c0(
                encrypted_components, p0_plain_ntt, level.coeff_moduli,
                ring_degree);

            gpu_bridge_detail::RawRlweCiphertext raw;
            raw.parms_id = parms_id;
            raw.scale = static_cast<double>(scale);
            raw.degree = ring_degree;
            gpu_bridge_detail::set_raw_rlwe_ciphertext_moduli(
                raw, level.coeff_moduli);
            raw.components = encrypted_components;
            if (runtime && runtime->is_alice()) {
                result.profile.online_comm_bytes +=
                    gpu_bridge_detail::raw_rlwe_wire_bytes(raw);
                gpu_bridge_detail::send_raw_rlwe_ciphertext(*runtime, raw);
                result.profile.online_ms +=
                    gpu_bridge_detail::elapsed_ms(online_start);
                continue;
            }

            if (runtime == nullptr) {
                result.profile.online_comm_bytes +=
                    gpu_bridge_detail::raw_rlwe_wire_bytes(raw);
            }

            gpu_bridge_detail::add_ntt_plain_to_components_c0(
                encrypted_components, p1_plain_ntt, level.coeff_moduli,
                ring_degree);
            gpu_bridge_detail::append_raw_rlwe_to_gpu_packed(
                backend, result.ciphertexts, parms_id,
                static_cast<double>(scale), encrypted_components);
        }
        result.profile.online_ms +=
            gpu_bridge_detail::elapsed_ms(online_start);
    }

    result.profile.total_ms = gpu_bridge_detail::elapsed_ms(start);
    result.profile.online_ms = result.profile.total_ms;
    result.profile.total_comm_bytes =
        result.profile.offline_comm_bytes + result.profile.online_comm_bytes;
    return result;
}

inline linear::MpcMatrixShares gpu_coeff_rlwe_to_mpc_gpu_local(
    const ckks_matrix::GpuCkksBackend& gpu_backend,
    const ckks_matrix::GpuPackedRlweCiphertexts& ciphertexts,
    std::size_t rows,
    std::size_t cols,
    std::size_t rows_per_ct,
    std::uint64_t seed,
    linear::ConversionProfile& profile) {
    TwoPartyRuntime* runtime = active_runtime();
    if (runtime) {
        const auto start = gpu_bridge_detail::Clock::now();
        linear::MpcMatrixShares shares;
        shares.p0.assign(rows, std::vector<double>(cols, 0.0));
        shares.p1.assign(rows, std::vector<double>(cols, 0.0));

        const std::size_t expected_count =
            (rows + rows_per_ct - 1) / rows_per_ct;
        if (!runtime->is_alice() &&
            ciphertexts.ciphertexts.size() != expected_count) {
            throw std::invalid_argument(
                "P1 GPU CKKScoeff->MPC ciphertext count mismatch");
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
                gpu_bridge_detail::RawRlweCiphertext masked =
                    gpu_bridge_detail::recv_raw_rlwe_ciphertext(*runtime);
                const auto backend_parms_id = masked.parms_id;
                const auto level = gpu_backend.level_info(backend_parms_id);
                const std::size_t ring_degree = level.poly_modulus_degree;
                const auto moduli = level.coeff_moduli;
                if (moduli.empty()) {
                    throw std::invalid_argument(
                        "GPU CKKScoeff->MPC saw empty modulus chain");
                }
                if (masked.degree != ring_degree ||
                    masked.tower_count != moduli.size()) {
                    throw std::invalid_argument(
                        "raw GPU CKKScoeff->MPC shape mismatch");
                }
                if (rows_per_ct * cols > ring_degree) {
                    throw std::invalid_argument(
                        "coefficient-packed matrix shape exceeds ring degree");
                }

                PendingFieldToRing& strip_pending = pending[strip];
                strip_pending.active_scale = masked.scale;
                strip_pending.modulus = moduli.front();
                strip_pending.indices.reserve(rows_per_ct * cols);
                strip_pending.q_share.reserve(rows_per_ct * cols);

                const std::vector<std::uint64_t> coeffs =
                    gpu_backend.decrypt_rlwe_to_coeffs(
                        backend_parms_id, masked.components, masked.scale);
                for (std::size_t row_in_strip = 0;
                     row_in_strip < rows_per_ct; ++row_in_strip) {
                    const std::size_t row =
                        strip * rows_per_ct + row_in_strip;
                    if (row >= rows) {
                        break;
                    }
                    for (std::size_t col = 0; col < cols; ++col) {
                        const std::size_t coeff_index =
                            col * rows_per_ct + row_in_strip;
                        strip_pending.indices.emplace_back(row, col);
                        strip_pending.q_share.push_back(
                            coeffs[coeff_index] % strip_pending.modulus);
                    }
                }
            } else {
                const auto backend_parms_id = ciphertexts.parms_id;
                const auto level = gpu_backend.level_info(backend_parms_id);
                const std::size_t ring_degree = level.poly_modulus_degree;
                const auto moduli = level.coeff_moduli;
                if (moduli.empty()) {
                    throw std::invalid_argument(
                        "P1 GPU CKKScoeff->MPC saw empty modulus chain");
                }
                if (rows_per_ct * cols > ring_degree) {
                    throw std::invalid_argument(
                        "coefficient-packed matrix shape exceeds ring degree");
                }

                std::vector<std::uint64_t> mask_coeffs(
                    moduli.size() * ring_degree, 0);
                for (std::size_t tower = 0; tower < moduli.size(); ++tower) {
                    const std::uint64_t modulus = moduli[tower];
                    const std::size_t base = tower * ring_degree;
                    for (std::size_t i = 0; i < ring_degree; ++i) {
                        mask_coeffs[base + i] =
                            gpu_bridge_detail::sample_modulus_element(
                                seed, modulus);
                    }
                }

                const std::vector<std::uint64_t> mask_ntt =
                    gpu_backend.encode_coefficients(
                        backend_parms_id, mask_coeffs, ciphertexts.scale,
                        true).coeffs;
                gpu_bridge_detail::RawRlweCiphertext masked;
                masked.parms_id = backend_parms_id;
                masked.scale = ciphertexts.scale;
                masked.degree = ring_degree;
                gpu_bridge_detail::set_raw_rlwe_ciphertext_moduli(
                    masked, moduli);
                masked.components =
                    gpu_bridge_detail::
                        download_gpu_rlwe_ciphertext_with_c0_ntt_mask(
                            gpu_backend, ciphertexts, strip, mask_ntt);
                profile.online_comm_bytes +=
                    gpu_bridge_detail::raw_rlwe_wire_bytes(masked);
                gpu_bridge_detail::send_raw_rlwe_ciphertext(
                    *runtime, masked);

                PendingFieldToRing& strip_pending = pending[strip];
                strip_pending.active_scale = masked.scale;
                strip_pending.modulus = moduli.front();
                strip_pending.indices.reserve(rows_per_ct * cols);
                strip_pending.q_share.reserve(rows_per_ct * cols);
                for (std::size_t row_in_strip = 0;
                     row_in_strip < rows_per_ct; ++row_in_strip) {
                    const std::size_t row =
                        strip * rows_per_ct + row_in_strip;
                    if (row >= rows) {
                        break;
                    }
                    for (std::size_t col = 0; col < cols; ++col) {
                        const std::size_t coeff_index =
                            col * rows_per_ct + row_in_strip;
                        const std::uint64_t mask_q =
                            mask_coeffs[coeff_index] %
                            strip_pending.modulus;
                        const std::uint64_t p1_q =
                            mask_q == 0 ? 0 : strip_pending.modulus - mask_q;
                        strip_pending.indices.emplace_back(row, col);
                        strip_pending.q_share.push_back(p1_q);
                    }
                }
            }
        }

        std::vector<BatchedFieldToRingGroup> f2r_groups;
        const int share_integer_bits =
            gpu_bridge_detail::gpu_coeff_f2r_share_integer_bits();
        for (const PendingFieldToRing& strip_pending : pending) {
            if (strip_pending.q_share.empty()) {
                continue;
            }
            const int bit_out =
                gpu_bridge_detail::f2r_output_bits_for_scale(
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
                f2r_groups.push_back(
                    {strip_pending.modulus, bit_out, {}, {}});
                group = &f2r_groups.back();
            }
            if (strip_pending.q_share.size() !=
                strip_pending.indices.size()) {
                throw std::runtime_error(
                    "GPU CKKScoeff->MPC has mismatched pending F2R metadata");
            }
            group->q_share.reserve(
                group->q_share.size() + strip_pending.q_share.size());
            group->entries.reserve(
                group->entries.size() + strip_pending.indices.size());
            for (std::size_t i = 0; i < strip_pending.q_share.size(); ++i) {
                const auto [row, col] = strip_pending.indices[i];
                group->q_share.push_back(strip_pending.q_share[i]);
                group->entries.push_back(
                    {strip_pending.active_scale, row, col});
            }
        }

        for (const BatchedFieldToRingGroup& group : f2r_groups) {
            const FieldToRingResult ring =
                field_to_ring_local_share(
                    group.q_share, group.modulus, group.bit_out);
            if (ring.ring_share.size() != group.entries.size()) {
                throw std::runtime_error(
                    "SCI field-to-ring returned an invalid share count");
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
        profile.total_ms = gpu_bridge_detail::elapsed_ms(start);
        profile.online_ms = profile.total_ms;
        profile.total_comm_bytes =
            profile.offline_comm_bytes + profile.online_comm_bytes;
        return shares;
    }

    if (ciphertexts.ciphertexts.empty()) {
        throw std::invalid_argument("GPU CKKScoeff->MPC conversion needs ciphertexts");
    }
    const std::size_t expected_count = (rows + rows_per_ct - 1) / rows_per_ct;
    if (ciphertexts.ciphertexts.size() != expected_count) {
        throw std::invalid_argument("GPU CKKScoeff->MPC ciphertext count mismatch");
    }

    const auto start = gpu_bridge_detail::Clock::now();
    linear::MpcMatrixShares shares;
    shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    shares.p1.assign(rows, std::vector<double>(cols, 0.0));

    double active_scale = ciphertexts.scale;

    for (std::size_t strip = 0; strip < expected_count; ++strip) {
        const auto backend_parms_id = ciphertexts.parms_id;
        const auto level = gpu_backend.level_info(backend_parms_id);
        const std::size_t ring_degree = level.poly_modulus_degree;
        const auto moduli = level.coeff_moduli;
        if (moduli.empty()) {
            throw std::invalid_argument(
                "GPU CKKScoeff->MPC conversion saw empty modulus chain");
        }
        if (rows_per_ct * cols > ring_degree) {
            throw std::invalid_argument(
                "coefficient-packed matrix shape exceeds ring degree");
        }
        const std::uint64_t modulus = moduli.front();
        const auto components =
            ckks_matrix::gpu::gpu_download_rlwe_ciphertext(
                *ciphertexts.ciphertexts[strip]);
        profile.online_comm_bytes +=
            gpu_bridge_detail::raw_rlwe_wire_bytes_for_shape(
                ring_degree, moduli.size(), components.size());
        const std::vector<std::uint64_t> coeffs =
            gpu_backend.decrypt_rlwe_to_coeffs(
                backend_parms_id, components, ciphertexts.scale);
        for (std::size_t row_in_strip = 0; row_in_strip < rows_per_ct;
             ++row_in_strip) {
            const std::size_t row = strip * rows_per_ct + row_in_strip;
            if (row >= rows) {
                break;
            }
            for (std::size_t col = 0; col < cols; ++col) {
                const std::size_t coeff_index =
                    col * rows_per_ct + row_in_strip;
                const std::int64_t centered =
                    ckks_matrix::centered_from_mod(
                        coeffs[coeff_index] % modulus, modulus);
                const double opened =
                    static_cast<double>(centered) / active_scale;
                const double mask =
                    gpu_bridge_detail::sample_bounded_real_mask(seed);
                shares.p1[row][col] = mask;
                shares.p0[row][col] = opened - mask;
            }
        }
    }

    profile.total_comm_bytes =
        profile.offline_comm_bytes + profile.online_comm_bytes;
    profile.total_ms = gpu_bridge_detail::elapsed_ms(start);
    profile.online_ms = profile.total_ms;
    return shares;
}

}  // namespace transformer_ckks::runtime
