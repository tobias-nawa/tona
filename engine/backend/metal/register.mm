// The Metal backend's entry in the backend registry (backend/registry.h); register_builtin() (generated from
// backend/register_all.cpp.in) calls it when the build links this backend
#include "backend/metal/metal.h"
#include "backend/registry.h"
#include "model/qwen4exp.h"

namespace tona::metal {

void register_backend() {
    namespace reg = backend::registry;
    reg::add(
        {"metal",
         probe,
         {{ArchId::Qwen4Exp, reg::QuantSet(weight_types()), reg::Tier::Three}},
         [](const ModelBase& m, const backend::CreateOptions& o) { return create(model_as<Qwen4ExpModel>(m), o); }});
}

}  // namespace tona::metal
