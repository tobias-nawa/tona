// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Terms of the CUDA engine's start that every model on the card shares, so that the setup counts them once for all.
#pragma once

#include <cstdint>

namespace tona::backend {

// CUDA: device memory the context takes before the engine plans (nvidia-smi shows the card before it): 136 MiB in
// three starts of 2026-12-24 on an RTX 5060 Ti, sm120, driver 580 (the idle start: 15,848 MiB free before and 15,711
// at the plan; the start beside a process holding 2 GiB: that process's own context was 2,184 - 2,048 = 136 MiB; the
// int8 start: 15,702), rounded up to 144 MiB. Other cards and drivers are not measured.
inline constexpr int64_t kCudaContextBytes = 144ll << 20;

}  // namespace tona::backend
