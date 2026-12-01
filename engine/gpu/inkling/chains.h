// The matvecs of one visit that share their inputs, as one MatvecChain phase each (one launch for all of them): the
// projections of Q, R, sink, K, V, the output gate and, in global layers, the dynamic taps. The inputs and outputs are
// the forward pass's fixed buffers, so a chain is built once per (layer, with or without messages).
#pragma once

#include <map>
#include <memory>
#include <utility>

#include "gpu/inkling/weights.h"
#include "gpu/matvec.h"

namespace tona::gpu::inkling {

struct Chains {
    std::map<std::pair<const DevLayer*, bool>, std::unique_ptr<MatvecChain>> qkv;
};

}  // namespace tona::gpu::inkling
