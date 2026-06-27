#pragma once

#include "linear/mpc_types.hpp"
#include "matrix.hpp"
#include "runtime/two_party_runtime.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace transformer_ckks::runtime {

struct MatrixShareRefreshResult {
    linear::MpcMatrixShares shares;
    double wall_ms = 0.0;
    std::uint64_t comm_bytes = 0;
};

inline std::uint64_t share_refresh_splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline double share_refresh_bounded_mask(std::uint64_t& state,
                                         double amplitude) {
    const std::uint64_t bits = share_refresh_splitmix64(state);
    const int centered = static_cast<int>(bits % 2001ULL) - 1000;
    return amplitude * static_cast<double>(centered) / 1000.0;
}

inline double center_wrapped_share_value(double value,
                                         double wrap_period,
                                         double wrap_threshold) {
    if (wrap_period <= 0.0 || wrap_threshold <= 0.0) {
        return value;
    }
    double period = wrap_period;
    double centered = std::remainder(value, period);
    while (std::abs(centered) > wrap_threshold &&
           period > 2.0 * wrap_threshold) {
        period *= 0.5;
        centered = std::remainder(centered, period);
    }
    return centered;
}

inline MatrixShareRefreshResult refresh_matrix_shares_two_party(
    TwoPartyRuntime* runtime,
    const linear::MpcMatrixShares& local_shares,
    std::uint64_t seed,
    double mask_amplitude,
    double wrap_period,
    double wrap_threshold) {
    const auto start = std::chrono::steady_clock::now();
    const std::uint64_t comm_before =
        runtime ? runtime->comm_bytes() : 0;

    const std::size_t rows = ckks_matrix::row_count(local_shares.p0);
    const std::size_t cols = ckks_matrix::col_count(local_shares.p0);
    if (ckks_matrix::row_count(local_shares.p1) != rows ||
        ckks_matrix::col_count(local_shares.p1) != cols) {
        throw std::invalid_argument("matrix share refresh shape mismatch");
    }

    MatrixShareRefreshResult result;
    result.shares.p0.assign(rows, std::vector<double>(cols, 0.0));
    result.shares.p1.assign(rows, std::vector<double>(cols, 0.0));

    if (runtime && runtime->enabled()) {
        if (runtime->is_alice()) {
            ckks_matrix::HostMatrix correction(
                rows, std::vector<double>(cols, 0.0));
            for (std::size_t r = 0; r < rows; ++r) {
                for (std::size_t c = 0; c < cols; ++c) {
                    const double new_p0 =
                        share_refresh_bounded_mask(seed, mask_amplitude);
                    result.shares.p0[r][c] = new_p0;
                    correction[r][c] = local_shares.p0[r][c] - new_p0;
                }
            }
            runtime->send_matrix(correction);
        } else {
            const ckks_matrix::HostMatrix correction =
                runtime->recv_matrix();
            if (ckks_matrix::row_count(correction) != rows ||
                ckks_matrix::col_count(correction) != cols) {
                throw std::runtime_error(
                    "matrix share refresh correction shape mismatch");
            }
            for (std::size_t r = 0; r < rows; ++r) {
                for (std::size_t c = 0; c < cols; ++c) {
                    const double refreshed =
                        local_shares.p1[r][c] + correction[r][c];
                    result.shares.p1[r][c] =
                        center_wrapped_share_value(
                            refreshed, wrap_period, wrap_threshold);
                }
            }
        }
    } else {
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                const double opened =
                    center_wrapped_share_value(
                        local_shares.p0[r][c] + local_shares.p1[r][c],
                        wrap_period, wrap_threshold);
                const double new_p0 =
                    share_refresh_bounded_mask(seed, mask_amplitude);
                result.shares.p0[r][c] = new_p0;
                result.shares.p1[r][c] = opened - new_p0;
            }
        }
    }

    result.comm_bytes =
        runtime ? runtime->comm_bytes() - comm_before : 0;
    result.wall_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
    return result;
}

}  // namespace transformer_ckks::runtime
