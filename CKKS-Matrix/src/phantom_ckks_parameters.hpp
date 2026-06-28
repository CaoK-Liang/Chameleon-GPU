#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ckks_matrix::phantom_runtime {

struct PhantomCkksParameters {
    std::size_t poly_modulus_degree = 8192;
    std::vector<int> coeff_modulus_bits{60, 40, 40, 60};
    std::size_t special_modulus_size = 1;
    std::vector<int> rotation_steps{1};
    std::vector<std::uint32_t> galois_elts;
    double scale = 1099511627776.0;
    bool generate_public_key = true;
    bool generate_evaluation_keys = true;
};

}  // namespace ckks_matrix::phantom_runtime
