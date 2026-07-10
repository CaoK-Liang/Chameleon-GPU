#pragma once

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstddef>
#include <string>
#include <utility>

#if CHAMELEON_ENABLE_NVTX
#if CHAMELEON_NVTX_USE_LEGACY
#define NVTX_SUPPRESS_V2_DEPRECATION_WARNING
#include <nvToolsExt.h>
#else
#include <nvtx3/nvToolsExt.h>
#endif
#endif

namespace transformer_ckks::runtime {

inline bool nvtx_ranges_enabled() {
#if CHAMELEON_ENABLE_NVTX
    static const bool enabled = [] {
        const char* value = std::getenv("CHAMELEON_NVTX");
        if (value == nullptr) {
            return true;
        }
        std::string normalized(value);
        std::transform(normalized.begin(), normalized.end(),
                       normalized.begin(), [](unsigned char c) {
                           return static_cast<char>(std::tolower(c));
                       });
        return !(normalized == "0" || normalized == "false" ||
                 normalized == "off" || normalized == "no");
    }();
    return enabled;
#else
    return false;
#endif
}

class ScopedNvtxRange {
public:
    explicit ScopedNvtxRange(const char* name) {
        push(name);
    }

    explicit ScopedNvtxRange(std::string name) : owned_name_(std::move(name)) {
        push(owned_name_.c_str());
    }

    ScopedNvtxRange(const ScopedNvtxRange&) = delete;
    ScopedNvtxRange& operator=(const ScopedNvtxRange&) = delete;

    ~ScopedNvtxRange() {
#if CHAMELEON_ENABLE_NVTX
        if (active_) {
            nvtxRangePop();
        }
#endif
    }

private:
    void push(const char* name) {
#if CHAMELEON_ENABLE_NVTX
        if (nvtx_ranges_enabled()) {
            nvtxRangePushA(name);
            active_ = true;
        }
#else
        (void)name;
#endif
    }

    std::string owned_name_;
    bool active_ = false;
};

inline std::string nvtx_encoder_layer_name(std::size_t layer) {
    return "encoder.layer." + std::to_string(layer);
}

inline std::string nvtx_encoder_stage_name(std::size_t layer,
                                           const char* stage) {
    return nvtx_encoder_layer_name(layer) + "." + stage;
}

}  // namespace transformer_ckks::runtime
