// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The miss curve of Bolt (nemotron_h) (models/miss_curve.h). Empty until replayed from a routing trace: no misses are
// priced, so the cache rule moves nothing and the context stays as asked.
#pragma once

#include "models/miss_curve.h"

namespace tona {

inline const MissCurve kNemotronHMissCurve{};

}  // namespace tona
