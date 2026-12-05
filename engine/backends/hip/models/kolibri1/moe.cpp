// Kolibri 1.1 MoE layers: raw-logit sigmoid+bias router (no renormalization, scale 1.0), SwiGLU routed experts
// through Mega's expert cache / CPU experts, and ungated shared expert.
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "backends/hip/kernels/mega_ops.h"
#include "backends/hip/models/kolibri1/prefill.h"
#include "backends/hip/models/kolibri1/program.h"
#include "backends/hip/runtime/mega_util.h"
#include "gguf/quant.h"

namespace tona::gpu {

// F32 router weights (0.19 GB/pass across 48 layers) are converted to F16 on load (halves bandwidth, frees 94 MB VRAM,
// and keeps 10 mantissa bits for exact top-6 routing).
std::pair<const void*, uint32_t> Kolibri1Program::router_weights(uint32_t ord) {
    if (router_dev_[ord].first) return router_dev_[ord];
    const TensorInfo& t = *m_.moe_weights(ord).router;
    if (t.type == 0 && t.data) {
        const size_t n = t.elements();
        std::vector<uint16_t> fp16(n);
        bool ok = true;
        for (size_t i = 0; i < n; ++i) {
            float v = 0.0f;
            std::memcpy(&v, t.data + i * sizeof(float), sizeof(float));
            if (!std::isfinite(v) || std::fabs(v) > 65504.0f) {
                ok = false;
                break;
            }
            fp16[i] = tona::fp32_to_fp16(v);
        }
        if (ok) {
            router_dev_[ord] = {pb_.dev_buf(fp16.data(), fp16.size() * sizeof(uint16_t)), 1u};
            return router_dev_[ord];
        }
    }
    const void* w = g_.upload(t);
    router_dev_[ord] = {w, g_.weight_type(t, w)};
    return router_dev_[ord];
}

void Kolibri1Program::set_route_policy(uint32_t ord, const MoeWeights& W) {
    const TensorInfo& t = *W.router_bias;
    if (t.type != 0 || !t.data || t.elements() != h_.n_expert)
        throw std::runtime_error("gpu::Mega: Kolibri 1.1 router_bias is not F32[n_expert]");
    LayerCache& C = g_.cache_[ord];
    if (res_->router_bias_host.size() <= ord) res_->router_bias_host.resize(g_.cache_.size());
    auto& host_bias = res_->router_bias_host[ord];
    host_bias.resize(h_.n_expert);
    std::memcpy(host_bias.data(), t.data, h_.n_expert * sizeof(float));
    C.route = {backend::Gate::SigmoidRaw, 1.0f, host_bias.data()};
    res_->router_bias[ord] = g_.upload_f32(t);
}

void Kolibri1Program::shared(uint32_t l, uint32_t ord, const MoeWeights& S) {
    PfLayer& F = g_.pf_[l];
    F.moe.sh_gate = pb_.pw(*S.shexp_gate, g_.upload(*S.shexp_gate));
    F.moe.sh_up = pb_.pw(*S.shexp_up, g_.upload(*S.shexp_up));
    (void)ord;
    if (!g_.share_wait_) return;
    pb_.program().ops->back().nobar = 1;  // overlap shared expert with host.wait
    pb_.mv_begin();
    pb_.addw(*S.shexp_gate, F.moe.sh_gate.w, b_.xn, &b_.qxn, b_.eg + UMAX * dm_.ff);
    pb_.addw(*S.shexp_up, F.moe.sh_up.w, b_.xn, &b_.qxn, b_.eu + UMAX * dm_.ff);
    pb_.mv_end("moe.shared");
    pb_.program().ops->back().i[7] = 1;
    pb_.program().ops->back().f[3] = HOST_WAIT_MS + 200;
}

void Kolibri1Program::layer_moe(uint32_t l, uint32_t ord, const Kolibri1Layer& S) {
    const MoeWeights& W = S.moe;
    PfLayer& F = g_.pf_[l];
    const LayerCache& C = g_.cache_[ord];
    set_route_policy(ord, W);
    const uint32_t n_moe = h_.n_layer - h_.n_dense;
    const bool pre = g_.cpu_mode_ && g_.prefetch_n_ > 0 && ord + 1 < n_moe;
    const auto [rw, rtype] = router_weights(ord);
    const int64_t rin = (int64_t)W.router->dims[0], rrows = (int64_t)W.router->elements() / rin;
    F.moe.router = PfW{rtype, rin, rrows, rw};
    pb_.mv_begin();
    pb_.add({rtype, rin, rrows, rw, b_.xn, &b_.qxn, b_.router_out});
    if (pre) {
        const TensorInfo& nt = *m_.moe_weights(ord + 1).router;
        const auto [nw, ntype] = router_weights(ord + 1);
        const int64_t nin = (int64_t)nt.dims[0];
        pb_.add({ntype, nin, (int64_t)nt.elements() / nin, nw, b_.xn, &b_.qxn, b_.pred_out});
    }
    pb_.mv_end("router");
    if (g_.cpu_mode_)
        pb_.op(OP_HOST_WAIT,
               {g_.mbox_dev_, b_.router_out, b_.qxn.q, b_.qxn.meta, g_.cpu_io_dev_, g_.cpu_io_dev_ + g_.cpu_xm_off_,
                pre ? b_.pred_out : nullptr},
               {(int)ord, dm_.d, (int)g_.experts_.experts(ord)});
    else {
        int32_t* const smap = g_.gpu_hit_bypass_ ? g_.slot_map_dev_ + (size_t)ord * g_.experts_.max_experts() : nullptr;
        pb_.op(OP_HOST_WAIT, {g_.mbox_dev_, b_.router_out, nullptr, nullptr, smap, (void*)res_->router_bias[ord]},
               {(int)ord, 0, (int)g_.experts_.experts(ord), (int)h_.n_expert_used});
    }
    pb_.program().ops->back().f[3] = HOST_WAIT_MS + 200;
    shared(l, ord, W);
    pb_.op(OP_EXPERT_COPY, {g_.cpu_mode_ ? g_.fill_dev_ + ord * g_.fill_stride_ : g_.staging_dev_, C.slots},
           {(int)C.slot_bytes, g_.cpu_mode_ ? (int)(g_.fill_stride_ / 2 / C.slot_bytes) : 0});
    const int d = dm_.d, ff = dm_.ff;
    pb_.mv_begin();
    pb_.group({W.gate_exps->type, d, ff, C.slots, b_.xn, &b_.qxn, b_.eg}, (int64_t)C.slot_bytes, 0, ff);
    pb_.group({W.up_exps->type, d, ff, C.slots + C.off_up, b_.xn, &b_.qxn, b_.eu}, (int64_t)C.slot_bytes, 0, ff);
    if (!g_.share_wait_) {
        pb_.addw(*W.shexp_gate, F.moe.sh_gate.w, b_.xn, &b_.qxn, b_.eg + UMAX * ff);
        pb_.addw(*W.shexp_up, F.moe.sh_up.w, b_.xn, &b_.qxn, b_.eu + UMAX * ff);
    }
    pb_.mv_end("moe.gate_up");
    if (g_.cpu_mode_) pb_.program().ops->back().f[3] = HOST_WAIT_MS;
    pb_.op(OP_ACT_QUANT, {b_.eg, b_.eu, b_.act, b_.q_act.q, b_.q_act.meta}, {b_.act_n, ff});
    pb_.mv_begin();
    pb_.group({W.down_exps->type, ff, d, C.slots + C.off_down, b_.act, &b_.q_act, b_.ed}, (int64_t)C.slot_bytes, ff, d);
    const Q8Vec xs{b_.q_act.q + UMAX * ff, b_.q_act.meta + UMAX * ff / 32};
    F.moe.sh_down = pb_.pw(*W.shexp_down, g_.upload(*W.shexp_down));
    pb_.addw(*W.shexp_down, F.moe.sh_down.w, b_.act + UMAX * ff, &xs, b_.sh_d);
    pb_.program().tasks->back().wide = 0;
    pb_.mv_end("moe.down");
    if (g_.cpu_mode_) pb_.program().ops->back().f[3] = HOST_WAIT_MS;
    if (g_.cpu_mode_) {
        pb_.op(OP_HOST_Y, {g_.mbox_dev_}, {(int)ord});
        pb_.program().ops->back().f[3] = HOST_WAIT_MS + 200;
    }
    pb_.op(OP_MOE_SUM_UNGATED, {b_.ed, b_.sh_d, b_.y, g_.cpu_mode_ ? (void*)(g_.cpu_io_dev_ + g_.cpu_y_off_) : nullptr},
           {UMAX, dm_.d});
}

}  // namespace tona::gpu
