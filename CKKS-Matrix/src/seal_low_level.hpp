#pragma once

#include <seal/seal.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ckks_matrix {

using ModPackSwitchingKey = seal::KSwitchKeys;

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
namespace gpu {
class GpuDeviceRlweCiphertext;
}
#endif

std::vector<uint64_t> coeff_moduli(const seal::SEALContext& context, seal::parms_id_type parms_id);

void transform_poly_to_ntt_inplace(const seal::SEALContext& context, seal::parms_id_type parms_id, uint64_t* poly);
void transform_poly_from_ntt_inplace(const seal::SEALContext& context, seal::parms_id_type parms_id, uint64_t* poly);
std::vector<uint64_t> rescale_ntt_poly_to_next(
    const seal::SEALContext& context, seal::parms_id_type parms_id, const std::vector<uint64_t>& poly);

std::vector<ModPackSwitchingKey> create_mod_pack_switching_keys(
    const seal::SEALContext& context, const seal::SecretKey& secret_key, size_t rows_per_ciphertext);

void switch_key_component_inplace(const seal::SEALContext& context,
                               seal::Ciphertext& accumulator,
                               const seal::Ciphertext& component_ciphertext,
                               const ModPackSwitchingKey& switching_key);

void switch_key_component_inplace(const seal::Evaluator& evaluator,
                               seal::Ciphertext& accumulator,
                               const seal::Ciphertext& component_ciphertext,
                               const ModPackSwitchingKey& switching_key);

void switch_key_component_ntt_inplace(const seal::Evaluator& evaluator,
                                   seal::Ciphertext& accumulator,
                                   const uint64_t* component_ntt,
                                   const ModPackSwitchingKey& switching_key);

void switch_key_components_ntt_inplace(
    const seal::Evaluator& evaluator,
    seal::Ciphertext& accumulator,
    const std::vector<std::vector<uint64_t>>& component_ntts,
    const std::vector<ModPackSwitchingKey>& switching_keys);

#if defined(CKKS_MATRIX_USE_CUDA_SEAL_NTT)
void switch_key_components_device_ntt_inplace(
    const seal::Evaluator& evaluator,
    gpu::GpuDeviceRlweCiphertext& accumulator_ntt,
    const gpu::GpuDeviceRlweCiphertext& component_ntts,
    std::size_t switch_component_count,
    const std::vector<ModPackSwitchingKey>& switching_keys);
#endif

}  // namespace ckks_matrix
