#pragma once

#include "runtime/two_party_runtime.hpp"

#include <seal/seal.h>

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace transformer_ckks::runtime {
namespace seal_compat_detail {

inline void append_u64(std::vector<std::uint8_t>& out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<std::uint8_t>((value >> (8 * i)) & 0xffU));
    }
}

inline std::uint64_t read_u64(const std::vector<std::uint8_t>& in,
                              std::size_t& offset) {
    if (in.size() - offset < 8) {
        throw std::runtime_error("batched SEAL payload is missing a length field");
    }
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
        value |= static_cast<std::uint64_t>(in[offset++]) << (8 * i);
    }
    return value;
}

}  // namespace seal_compat_detail

template <typename SealObject>
inline void send_seal_object(TwoPartyRuntime& runtime,
                             const SealObject& object) {
    std::ostringstream stream(std::ios::binary);
    object.save(stream, seal::compr_mode_type::none);
    const std::string payload = stream.str();
    runtime.send_bytes(std::vector<std::uint8_t>(payload.begin(), payload.end()));
}

template <typename SealObject>
inline SealObject recv_seal_object(TwoPartyRuntime& runtime,
                                   const seal::SEALContext& context) {
    SealObject object;
    const std::vector<std::uint8_t> bytes = runtime.recv_bytes();
    const std::string payload(bytes.begin(), bytes.end());
    std::istringstream stream(payload, std::ios::binary);
    object.load(context, stream);
    return object;
}

template <typename SealObject>
inline void send_seal_vector(TwoPartyRuntime& runtime,
                             const std::vector<SealObject>& objects) {
    std::vector<std::uint8_t> packed;
    seal_compat_detail::append_u64(
        packed, static_cast<std::uint64_t>(objects.size()));
    for (const SealObject& object : objects) {
        std::ostringstream stream(std::ios::binary);
        object.save(stream, seal::compr_mode_type::none);
        const std::string payload = stream.str();
        seal_compat_detail::append_u64(
            packed, static_cast<std::uint64_t>(payload.size()));
        packed.insert(packed.end(), payload.begin(), payload.end());
    }
    runtime.send_bytes(packed);
}

template <typename SealObject>
inline std::vector<SealObject> recv_seal_vector(
    TwoPartyRuntime& runtime,
    const seal::SEALContext& context) {
    const std::vector<std::uint8_t> packed = runtime.recv_bytes();
    std::size_t offset = 0;
    const std::uint64_t count =
        seal_compat_detail::read_u64(packed, offset);
    std::vector<SealObject> objects;
    objects.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
        const std::uint64_t size =
            seal_compat_detail::read_u64(packed, offset);
        if (size > packed.size() - offset) {
            throw std::runtime_error("batched SEAL payload is truncated");
        }
        SealObject object;
        const std::string payload(
            reinterpret_cast<const char*>(packed.data() + offset),
            static_cast<std::size_t>(size));
        std::istringstream stream(payload, std::ios::binary);
        object.load(context, stream);
        objects.push_back(std::move(object));
        offset += static_cast<std::size_t>(size);
    }
    if (offset != packed.size()) {
        throw std::runtime_error("batched SEAL payload has trailing bytes");
    }
    return objects;
}

template <typename SealObject>
inline void sync_seal_object_from_alice(TwoPartyRuntime* runtime,
                                        const seal::SEALContext& context,
                                        SealObject& object) {
    if (!runtime) {
        return;
    }
    if (runtime->is_alice()) {
        send_seal_object(*runtime, object);
    } else {
        object = recv_seal_object<SealObject>(*runtime, context);
    }
}

template <typename SealObject>
inline void sync_seal_vector_from_alice(TwoPartyRuntime* runtime,
                                        const seal::SEALContext& context,
                                        std::vector<SealObject>& objects) {
    if (!runtime) {
        return;
    }
    if (runtime->is_alice()) {
        send_seal_vector(*runtime, objects);
    } else {
        objects = recv_seal_vector<SealObject>(*runtime, context);
    }
}

}  // namespace transformer_ckks::runtime
