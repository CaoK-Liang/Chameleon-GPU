#pragma once

namespace ckks_matrix {

struct PtCtTimingStats {
    long long rlwe_to_mlwe_micros = 0;
    long long ub_micros = 0;
    long long ua_micros = 0;
    long long mlwe_rescale_micros = 0;
    long long mlwe_to_rlwe_micros = 0;
};

}  // namespace ckks_matrix
