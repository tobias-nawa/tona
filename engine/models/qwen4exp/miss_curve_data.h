// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The miss curve of the Qwen4 family on the qwen4exp backend (models/miss_curve.h). Empty until replayed from a routing
// trace: no misses are priced, so the cache rule moves nothing and the context stays as asked.
#pragma once

#include "models/miss_curve.h"

namespace tona {

inline const MissCurve kQwen4ExpMissCurve{};

}  // namespace tona
