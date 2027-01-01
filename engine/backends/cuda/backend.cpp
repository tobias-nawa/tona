// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA backend entry points: device probe, supported quant set, and model dispatch.
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "backends/cuda/cuda.h"
#include "backends/cuda/plan.h"

namespace tona::cuda {

bool probe(std::string& why) {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        why = cudaGetErrorString(err);
        return false;
    }
    if (count <= 0) {
        why = "no CUDA device";
        return false;
    }
    return true;
}

std::set<uint32_t> weight_types() { return supported_weight_types(); }

std::unique_ptr<backend::Backend> create_any(const ModelBase& m, const backend::CreateOptions& o) {
    if (const auto* q35 = dynamic_cast<const Qwen35MoeModel*>(&m)) return create(*q35, o);
    if (const auto* q4 = dynamic_cast<const Qwen4ExpModel*>(&m)) return create(*q4, o);
    if (const auto* nh = dynamic_cast<const NemotronHMoeModel*>(&m)) return create(*nh, o);
    if (const auto* ik = dynamic_cast<const Inkling2LoopModel*>(&m)) return create(*ik, o);
    if (const auto* kb = dynamic_cast<const Kolibri1Model*>(&m)) return create(*kb, o);
    if (const auto* m3 = dynamic_cast<const Mistral3Model*>(&m)) return create(*m3, o);
    if (const auto* gd = dynamic_cast<const GraniteDoclingModel*>(&m)) return create(*gd, o);
    throw std::runtime_error("CUDA backend: unsupported model architecture");
}

}  // namespace tona::cuda
