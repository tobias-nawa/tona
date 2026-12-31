// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The page reader's entry in the reader registry (core/registry.h), implemented with the model code in
// models/mineru/reader.cpp. register_backend() calls it.
#pragma once

namespace tona::gpu {

void add_mineru_reader();

}  // namespace tona::gpu
