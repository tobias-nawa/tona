// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#pragma once

#include <memory>

#include "models/mineru/engine.h"

namespace tona::mineru {

// The FP32 reference compute path; the weights stay in the mapped files
std::unique_ptr<Engine> make_oracle_engine(const TextHparams& text, const TextWeights& tw, const VisionHparams& vision,
                                           const VisionWeights& vw, int threads);

}  // namespace tona::mineru
