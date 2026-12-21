// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#pragma once

#include <memory>

#include "models/mineru/engine.h"
#include "models/mineru/oracle_ops.h"

namespace tona::mineru {

// The compute path of the kernels given: the plain FP32 loops (default) or the fast ones; weights stay in the mapped
// files
std::unique_ptr<Engine> make_oracle_engine(const TextHparams& text, const TextWeights& tw, const VisionHparams& vision,
                                           const VisionWeights& vw, int threads, const ref::Kernels& kernels = {});

}  // namespace tona::mineru
