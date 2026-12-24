// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The miss curve of the Qwen4 family on the qwen4exp backend (models/miss_curve.h): the share of the picks of a decode
// pass whose expert is not in the slots of its layer. Source: LRU replay (tools/cache_sim/curve.py) of the routing
// trace of the Coder IQ1_M with its MTP head, 4 cold prompts of about 3,950 tokens and 128 new tokens each (202 decode
// passes, 2026-12-24), 10 experts per token.
#pragma once

#include "models/miss_curve.h"

namespace tona {

inline const MissCurve kQwen4ExpMissCurve{{12, 0.5368}, {40, 0.2150},  {69, 0.1141},
                                          {99, 0.0629}, {139, 0.0269}, {200, 0.0052}};

}  // namespace tona
