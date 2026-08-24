#pragma once

#include <cstdint>

namespace transformer_ckks::linear {

struct ConversionProfile {
    // Per-party sent payload bytes only. Receive-side bytes are never added;
    // Alice + Bob therefore gives the protocol's aggregate payload traffic.
    std::uint64_t online_comm_bytes = 0;
    std::uint64_t offline_comm_bytes = 0;
    std::uint64_t total_comm_bytes = 0;
    double online_ms = 0.0;
    double offline_ms = 0.0;
    double total_ms = 0.0;
};

}  // namespace transformer_ckks::linear
