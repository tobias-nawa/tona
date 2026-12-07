// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The `cpu` backend: the Backend interface on top of the CPU reference (cpu/ref.h), on every platform. It exists so
// that the whole path (setup, start, chat, stop) runs without a GPU in CI and on any developer machine; speed is
// secondary. It is never chosen by "auto": a user names it (--backend cpu).
#pragma once
#include <memory>
#include <set>
#include <string>

#include "core/options.h"
#include "core/registry.h"

namespace tona::backend::cpu {

bool probe(std::string& why);
// The ggml types the CPU reference dequantizes (model/quant.cpp)
std::set<uint32_t> weight_types();
std::unique_ptr<Backend> create(const ModelBase& m, const CreateOptions& o);

}  // namespace tona::backend::cpu
