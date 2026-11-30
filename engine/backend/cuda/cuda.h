// CUDA backend entry point for engine/backend/builtin.h (NVIDIA Ampere sm_80, Ada sm_89, Blackwell sm_120).
#pragma once
#include <cstdint>
#include <memory>
#include <set>
#include <string>

#include "backend/registry.h"
#include "model/inkling2_loop.h"
#include "model/nemotron_h_moe.h"
#include "model/qwen35moe.h"
#include "model/qwen4exp.h"

namespace tona::cuda {

bool probe(std::string& why);
std::set<uint32_t> weight_types();
std::unique_ptr<backend::Backend> create(const Qwen35MoeModel& m, const backend::CreateOptions& o);
std::unique_ptr<backend::Backend> create(const Qwen4ExpModel& m, const backend::CreateOptions& o);
std::unique_ptr<backend::Backend> create(const NemotronHMoeModel& m, const backend::CreateOptions& o);
std::unique_ptr<backend::Backend> create(const Inkling2LoopModel& m, const backend::CreateOptions& o);
std::unique_ptr<backend::Backend> create_any(const ModelBase& m, const backend::CreateOptions& o);

}  // namespace tona::cuda
