// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The price of a decode step of the Ornith family (moe_price.h) from the weights and hyperparameters of the file.
#pragma once

#include "backends/cuda/cache_rule/moe_price.h"
#include "models/qwen35moe/qwen35moe.h"

namespace tona::cuda {

inline StepShape ornith_step_shape(const WeightPlan& wp, const Qwen35Hparams& hp, size_t kv_row, double device_bytes_s,
                                   double host_read_bytes_s, double host_copy_bytes_s) {
    return moe_step_shape(wp, static_cast<int>(hp.n_expert), kv_row, device_bytes_s, host_read_bytes_s,
                          host_copy_bytes_s);
}

}  // namespace tona::cuda
