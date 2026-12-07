// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HIP Backend wrapper for mistral3 (Ministral 3 14B Instruct).
#pragma once

#include <cstdint>
#include <memory>

#include "core/backend.h"
#include "models/ministral3/ministral3.h"

namespace tona::gpu::ministral3 {

std::unique_ptr<backend::Backend> create(const Mistral3Model& m, int64_t max_ctx);

}  // namespace tona::gpu::ministral3
