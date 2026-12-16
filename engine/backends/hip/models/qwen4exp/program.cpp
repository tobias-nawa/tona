// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Coder as an ArchProgram: construction.
#include "backends/hip/models/qwen4exp/program.h"

#include <stdexcept>

#include "backends/hip/kernels/mega_ops.h"
#include "backends/hip/models/qwen4exp/shape_check.h"
#include "backends/hip/runtime/mega_util.h"
#include "base/env.h"

namespace tona::gpu {

// The kernels assume fixed shapes of the model
void qwen4exp_check_shapes(const Qwen4ExpModel& m, const backend::ExpertLayout& experts) {
    if (!qwen4exp_fixed_shapes_ok(m.hp(), experts.max_experts()))
        throw std::runtime_error("gpu::Mega: shapes do not match the fixed kernel assumptions");
    if (!qwen4exp_attention_shapes_ok(m.hp()))
        throw std::runtime_error("gpu::Mega: attention or PLE do not match the fixed kernel assumptions");
}

Qwen4ExpProgram::Qwen4ExpProgram(ProgramBuilder& pb)
    : pb_(pb),
      g_(pb.mega()),
      h_(pb.hparams()),
      m_(pb.model()),
      dm_(dims_of(pb.hparams())),
      hc8_(pb.mega().int8_ && !env::flag("TONA_MEGA_HC_BF16")) {}

}  // namespace tona::gpu
