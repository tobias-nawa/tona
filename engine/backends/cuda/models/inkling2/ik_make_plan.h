// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The VRAM budget and plan of the Inkling CUDA backend, the choice of the prefill chunk, and the choice of the drafter
// (what the load of ik_backend.cu asks before it allocates anything).
#pragma once
#include "backends/cuda/device.h"
#include "backends/cuda/models/inkling2/ik_forward.h"
#include "backends/cuda/models/inkling2/ik_vram_plan.h"
#include "models/inkling/inkling2_loop.h"

namespace tona::cuda {

IkVramBudget ik_make_budget(const Inkling2LoopModel& m, const DeviceInfo& dev, int64_t wanted, int pass,
                            bool has_drafter = false);
IkVramPlan ik_make_plan(const Inkling2LoopModel& m, const DeviceInfo& dev, int64_t wanted, int pass,
                        bool has_drafter = false);
bool ik_enable_drafter(const Inkling2LoopModel& m, const DeviceInfo& dev, int64_t wanted, bool requested);
int ik_choose_pass(const Inkling2LoopModel& m, const DeviceInfo& dev, int64_t wanted, bool has_drafter = false);

}  // namespace tona::cuda
