// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The store of the memory a load takes outside the engine's buffers is shared code (core/memory/start_outside.h); the
// CUDA engine uses it under its own namespace.
#pragma once

#include "core/memory/start_outside.h"

namespace tona::cuda {
using backend::kOutsideMaxEntries;
using backend::outside_below_reserve;
using backend::outside_load;
using backend::outside_measured;
using backend::outside_read;
using backend::outside_record;
using backend::outside_store_dir;
using backend::OutsideEntry;
using backend::OutsideKey;
}  // namespace tona::cuda
