// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The HIP backend's entry in the backend registry (core/registry.h): probe, the architectures with their weight
// types (the lists the megakernel has kernels for) and tiers, and the constructor. register_builtin() (generated from
// backends/register_all.cpp.in) calls register_backend() when the build links this backend.
#pragma once

namespace tona::gpu {

void register_backend();

}  // namespace tona::gpu
