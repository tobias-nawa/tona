// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The expert part of a layer of the offloaded Coder: GPU experts of a range of the work list, combine
#include "backends/cuda/kernels/decode_fast.h"
#include "backends/cuda/kernels/matvec.h"
#include "backends/cuda/kernels/moe_ops.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/q4_ops.h"
#include "backends/cuda/models/qwen4exp/q4_dense_mv.h"
#include "backends/cuda/models/qwen4exp/q4_runner.h"

namespace tona::cuda {

// Work items [first, first + count) of the layer's list: every kernel works per item (row reduction order per item
// is fixed), so two ranges give the same bits as one launch over all of them. The activations are quantized per item
// into their own buffers (sc_.xq still holds the input of the later range), offsets first * eff and first * eff / 32.
void Q4Runner::encode_moe_offload_gpu(uint32_t l, int nb, int count, int first) {
    if (count <= 0) return;
    cudaStream_t st = stream_.get();
    const DevMoe& moe = w_.layers()[l].moe;
    const float* mx = sc_.mixed.as<float>();
    const int eff = static_cast<int>(h_.expert_ff);
    const int d = static_cast<int>(h_.d);
    const int64_t fe = static_cast<int64_t>(first) * eff;
    kern::MatvecArgs ga = q4_dense_mv(moe.gate_exps, sc_, mx, sc_.exp_g.as<float>() + fe, nb);
    ga.exp_ids = offload_->d_gpu_slots() + first;
    ga.work_x_idx = offload_->d_gpu_xidx() + first;
    ga.exp_bytes = moe.gate_exps.exp_bytes;
    ga.n_work = count;
    const kern::ExpPairArgs ep{ga,
                               moe.up_exps.ptr(),
                               sc_.exp_u.as<float>() + fe,
                               moe.up_exps.row_bytes,
                               moe.up_exps.exp_bytes,
                               static_cast<int>(moe.up_exps.out_rows)};
    if (!kern::launch_sb256_exp_w32_pair(moe.gate_exps.type, moe.up_exps.type, ep, st)) {
        kern::launch_matvec_pair(moe.gate_exps.type, moe.up_exps.type,
                                 {ga, moe.up_exps.ptr(), sc_.exp_u.as<float>() + fe, moe.up_exps.row_bytes,
                                  moe.up_exps.exp_bytes, static_cast<int>(moe.up_exps.out_rows)},
                                 st);
    }
    int8_t* xq = sc_.exp_aq.as<int8_t>() + fe;
    kern::Q8Meta* xm = sc_.exp_am.as<kern::Q8Meta>() + fe / 32;
    kern::launch_silu_mul_q8(
        true,
        {sc_.exp_g.as<float>() + fe, sc_.exp_u.as<float>() + fe, sc_.exp_act.as<float>() + fe, xq, xm, eff, count}, st);
    kern::MatvecArgs da = q4_dense_mv(moe.down_exps, sc_, sc_.exp_act.as<float>() + fe,
                                      sc_.exp_down.as<float>() + static_cast<int64_t>(first) * d, nb);
    da.xq = xq;
    da.meta = xm;
    da.exp_ids = offload_->d_gpu_slots() + first;
    da.exp_bytes = moe.down_exps.exp_bytes;
    da.n_work = count;
    da.x_div = 1;
    kern::launch_matvec(moe.down_exps.type, da, st);
}

void Q4Runner::launch_moe_combine(uint32_t l, int nb, bool has_cpu) {
    cudaStream_t st = stream_.get();
    const DevMoe& moe = w_.layers()[l].moe;
    const int d = static_cast<int>(h_.d);
    kern::MoeCombineArgs mc{sc_.y.as<float>(),
                            sc_.exp_down.as<float>(),
                            sc_.exp_w.as<float>(),
                            offload_->d_tok_map(),
                            has_cpu ? offload_->d_cpu_fix() : nullptr,
                            sc_.sh_down.as<float>(),
                            moe.shexp_gate_inp.as<float>(),
                            sc_.mixed.as<float>(),
                            d,
                            static_cast<int>(h_.n_expert_used),
                            true};
    kern::k_moe_combine<<<dim3(nb, (d + 255) / 256), 256, 0, st>>>(mc);
    kern::k_hc_combine<<<dim3((d + 255) / 256, nb), 256, 0, st>>>(
        sc_.R.as<float>(), sc_.y.as<float>(), sc_.inject.as<float>(), d, static_cast<int>(h_.n_hc), nb);
}

}  // namespace tona::cuda
