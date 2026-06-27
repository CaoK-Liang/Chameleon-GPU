#pragma once

#include <string>
#include <vector>

namespace ckks_matrix {

struct RlweBatchCcmmStats {
    double right_cmt_ms = 0.0;
    double ppmm_ms = 0.0;
    double first_result_cmt_ms = 0.0;
    double second_result_cmt_ms = 0.0;
    double relin_ms = 0.0;
    double combine_rescale_ms = 0.0;
};

struct RlweBatchCcmmPrecision {
    double max_abs_error = 0.0;
    double relative_accuracy_bits = 0.0;
    double mse = 0.0;
    double max_reference = 0.0;
};

struct RlweBatchCcmmProbeStage {
    std::string name;
    RlweBatchCcmmPrecision precision;
};

struct RlweBatchCcmmProbeReport {
    std::vector<RlweBatchCcmmProbeStage> stages;
    RlweBatchCcmmStats full_ccmm_stats;
};

}  // namespace ckks_matrix
