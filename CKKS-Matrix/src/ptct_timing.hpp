#pragma once

namespace ckks_matrix {

struct PtCtTimingStats {
    long long rlwe_to_mlwe_micros = 0;
    long long plain_encode_micros = 0;
    bool plain_encode_cache_hit = false;
    long long ppmm_setup_micros = 0;
    long long ub_micros = 0;
    long long ua_micros = 0;
    long long mlwe_rescale_micros = 0;
    long long modpack_key_upload_micros = 0;
    bool modpack_key_cache_hit = false;
    long long mlwe_to_rlwe_micros = 0;
};

}  // namespace ckks_matrix
