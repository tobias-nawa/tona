// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The measured miss curve of Ornith-1.5-35B Q4_K_M (miss_curve.h). Empty until measured on a card: no misses are
// priced, so the cache rule moves nothing and the context stays as asked.
#pragma once

#include "models/qwen35moe/miss_curve.h"

namespace tona::qwen35moe {

inline const MissCurve kOrnithMissCurve{};

}  // namespace tona::qwen35moe
