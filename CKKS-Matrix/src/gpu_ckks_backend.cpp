#include "gpu_ckks_backend.hpp"

#include <sstream>

namespace ckks_matrix {

std::string gpu_backend_parms_id_to_string(GpuBackendParmsId parms_id) {
    std::ostringstream out;
    for (std::size_t i = 0; i < parms_id.size(); ++i) {
        if (i != 0) {
            out << ':';
        }
        out << parms_id[i];
    }
    return out.str();
}

}  // namespace ckks_matrix
