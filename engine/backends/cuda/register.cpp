// The CUDA backend's entry in the backend registry (core/registry.h); register_builtin() (generated from
// backends/register_all.cpp.in) calls it when the build links this backend
#include "backends/cuda/cuda.h"
#include "core/registry.h"

namespace tona::cuda {

void register_backend() {
    namespace reg = backend::registry;
    reg::add({"cuda",
              probe,
              {{ArchId::Qwen35Moe, reg::QuantSet(weight_types()), reg::Tier::Experimental},
               {ArchId::Qwen4Exp, reg::QuantSet(weight_types()), reg::Tier::Experimental},
               {ArchId::NemotronHMoe, reg::QuantSet(weight_types()), reg::Tier::Experimental}},
              create_any});
}

}  // namespace tona::cuda
