// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Coder as an ArchProgram: construction.
#include "backends/hip/models/qwen4exp/program.h"

#include <stdexcept>

#include "backends/hip/kernels/mega_ops.h"
#include "backends/hip/models/qwen4exp/shape_check.h"
#include "backends/hip/runtime/mega_tap.h"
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
      hc8_(pb.mega().int8_ && !env::flag("TONA_MEGA_HC_BF16")),
      hc2_(hc8_ && hc_planes_fit(dm_, h_.hc_rank, pb.model().gguf())) {}

void Qwen4ExpProgram::tap() {
    static const char* const out = env::text("TONA_TAP_OUT");
    if (!out) return;
    if (!g_.tap_) {
        g_.tap_ = new MegaTap;
        g_.tap_->d = (int)dm_.hd_all;
        g_.tap_->fp = std::fopen(out, "wb");
        if (!g_.tap_->fp) throw std::runtime_error(std::string("TONA_TAP_OUT: cannot open ") + out);
    }
    float* buf = g_.alloc_b(dm_.hd_all);
    g_.tap_->bufs.push_back(buf);
    // OP_COMBINE_NORM without y and without a gain is a plain copy of R
    pb_.op(OP_COMBINE_NORM, {b_.R[cur_], nullptr, nullptr, buf, nullptr, nullptr, nullptr, nullptr}, {dm_.hc, dm_.d},
           {dm_.eps});
}

}  // namespace tona::gpu
