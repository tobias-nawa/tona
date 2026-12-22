// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The wave-level store of one value into the int8 KV row lives in backends/hip/kernels/kv8_store.h (shared with the
// other models); the Inkling kernels use it under their own namespace.
#pragma once

#include "backends/hip/kernels/kv8_store.h"

namespace tona::gpu::inkling {

using tona::gpu::kv8_store_wave;
using tona::gpu::Kv8Dst;

}  // namespace tona::gpu::inkling
