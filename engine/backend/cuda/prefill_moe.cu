// MoE prefill bucketing, VRAM expert Tensor-Core GEMMs, and double-buffered async PCIe expert streaming.
#include <algorithm>
#include <cstring>

#include "backend/cuda/kernels/dequant_elem.h"
#include "backend/cuda/kernels/ops.h"
#include "backend/cuda/kernels/prefill_ops.h"
#include "backend/cuda/prefill.h"

namespace tona::cuda {

namespace {

constexpr int kStageBatch = 8;

}  // namespace

void PrefillEngine::run_one_expert(const DevMoe& moe, const ExpPtrs& ep, const ExpBucket& bk, cudaStream_t st) {
    const int nt = static_cast<int>(bk.toks.size());
    if (nt <= 0) return;
    const int d = static_cast<int>(h_.d);
    const int eff = static_cast<int>(h_.expert_ff);
    const int32_t* tidx = d_all_idx_.as<int32_t>() + bk.offset;
    const float* tw = d_all_w_.as<float>() + bk.offset;
    kern::k_moe_gather_f16<<<dim3((d + 255) / 256, nt), 256, 0, st>>>(d_xn_f16_.as<__half>(), tidx,
                                                                      d_a_f16_.as<__half>(), d, nt);
    gemm_raw({moe.gate_exps.type, ep.g, moe.gate_exps.row_bytes, eff, d}, d_a_f16_.as<__half>(), d_y0_.as<float>(), nt,
             st);
    gemm_raw({moe.up_exps.type, ep.u, moe.up_exps.row_bytes, eff, d}, d_a_f16_.as<__half>(), d_y1_.as<float>(), nt, st);
    kern::k_silu_mul_to_f16<<<(nt * eff + 255) / 256, 256, 0, st>>>(d_y0_.as<float>(), d_y1_.as<float>(),
                                                                    d_a_f16_.as<__half>(), nt * eff);
    gemm_raw({moe.down_exps.type, ep.d, moe.down_exps.row_bytes, d, eff}, d_a_f16_.as<__half>(), d_y0_.as<float>(), nt,
             st);
    kern::k_moe_scatter_add<<<dim3((d + 255) / 256, nt), 256, 0, st>>>(d_y0_.as<float>(), tidx, tw,
                                                                       d_moe_acc_.as<int64_t>(), d, nt);
}

void PrefillEngine::enqueue_host_batch(const HostLayerExps& he, const std::vector<int>& host_exps, size_t start,
                                       size_t cnt, int buf_idx) {
    cudaStream_t cst = copy_stream_.get();
    uint8_t* base = stage_raw_[buf_idx].as<uint8_t>();
    for (size_t i = 0; i < cnt; ++i) {
        const int e = host_exps[start + i];
        uint8_t* dst = base + i * stage_exp_stride_;
        cuda_check(cudaMemcpyAsync(dst, he.gate + static_cast<int64_t>(e) * he.gate_eb, he.gate_eb,
                                   cudaMemcpyHostToDevice, cst),
                   "pf h2d gate");
        cuda_check(cudaMemcpyAsync(dst + stage_up_off_, he.up + static_cast<int64_t>(e) * he.up_eb, he.up_eb,
                                   cudaMemcpyHostToDevice, cst),
                   "pf h2d up");
        cuda_check(cudaMemcpyAsync(dst + stage_down_off_, he.down + static_cast<int64_t>(e) * he.down_eb, he.down_eb,
                                   cudaMemcpyHostToDevice, cst),
                   "pf h2d down");
    }
    cuda_check(cudaEventRecord(ev_stage_[buf_idx], cst), "pf ev_stage");
}

void PrefillEngine::build_buckets(uint32_t l, int n_tok, OffloadEngine* offload,
                                  std::vector<std::pair<int, int>>& vram_exps, std::vector<int>& host_exps,
                                  cudaStream_t st) {
    for (auto& b : buckets_) {
        b.toks.clear();
        b.ws.clear();
        b.offset = 0;
    }
    const int n_used = static_cast<int>(h_.n_expert_used);
    const int* ids = h_exp_ids_.as<int>();
    const float* ew = h_exp_w_.as<float>();
    for (int t = 0; t < n_tok; ++t) {
        for (int k = 0; k < n_used; ++k) {
            const int e = ids[t * n_used + k];
            buckets_[e].toks.push_back(t);
            buckets_[e].ws.push_back(ew[t * n_used + k]);
        }
    }
    int32_t* flat_i = h_all_idx_.as<int32_t>();
    float* flat_w = h_all_w_.as<float>();
    int off = 0;
    for (int e = 0; e < static_cast<int>(h_.n_expert); ++e) {
        auto& bk = buckets_[e];
        if (bk.toks.empty()) continue;
        bk.offset = off;
        std::memcpy(flat_i + off, bk.toks.data(), bk.toks.size() * sizeof(int32_t));
        std::memcpy(flat_w + off, bk.ws.data(), bk.ws.size() * sizeof(float));
        off += static_cast<int>(bk.toks.size());
        const int slot = w_.resident() ? e : offload->lookup_slot(l, e);
        if (slot >= 0) {
            vram_exps.emplace_back(e, slot);
        } else {
            host_exps.push_back(e);
        }
    }
    if (off > 0) {
        cuda_check(cudaMemcpyAsync(d_all_idx_.raw(), flat_i, static_cast<size_t>(off) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st),
                   "pf flat idx");
        cuda_check(cudaMemcpyAsync(d_all_w_.raw(), flat_w, static_cast<size_t>(off) * sizeof(float),
                                   cudaMemcpyHostToDevice, st),
                   "pf flat w");
    }
}

void PrefillEngine::run_moe_layer(uint32_t l, int n_tok, OffloadEngine* offload, cudaStream_t st) {
    kern::upload_quant_tables();
    const DevMoe& moe = w_.layers()[l].moe;
    const int d = static_cast<int>(h_.d);
    const int n_used = static_cast<int>(h_.n_expert_used);
    const int sff = static_cast<int>(h_.shexp_ff);

    gemm_mat(moe.router, d_xn_f16_.as<__half>(), d_router_.as<float>(), n_tok, st);
    kern::RouterArgs ra{d_router_.as<float>(), d_exp_ids_.as<int>(),          d_exp_w_.as<float>(),
                        d_nan_.as<int>(),      static_cast<int>(h_.n_expert), n_used};
    kern::k_router_topk<<<n_tok, 256, 0, st>>>(ra);
    const size_t total_nu = static_cast<size_t>(n_tok) * n_used;
    cuda_check(
        cudaMemcpyAsync(h_exp_ids_.as<int>(), d_exp_ids_.raw(), total_nu * sizeof(int), cudaMemcpyDeviceToHost, st),
        "pf d2h ids");
    cuda_check(
        cudaMemcpyAsync(h_exp_w_.as<float>(), d_exp_w_.raw(), total_nu * sizeof(float), cudaMemcpyDeviceToHost, st),
        "pf d2h w");
    gemm_mat(moe.shexp_gate, d_xn_f16_.as<__half>(), d_y0_.as<float>(), n_tok, st);
    gemm_mat(moe.shexp_up, d_xn_f16_.as<__half>(), d_y1_.as<float>(), n_tok, st);
    kern::k_silu_mul_to_f16<<<(n_tok * sff + 255) / 256, 256, 0, st>>>(d_y0_.as<float>(), d_y1_.as<float>(),
                                                                       d_a_f16_.as<__half>(), n_tok * sff);
    gemm_mat(moe.shexp_down, d_a_f16_.as<__half>(), d_q_.as<float>(), n_tok, st);
    cuda_check(cudaMemsetAsync(d_moe_acc_.raw(), 0, static_cast<size_t>(n_tok) * d * sizeof(int64_t), st),
               "pf zero acc");
    cuda_check(cudaStreamSynchronize(st), "pf sync route");

    std::vector<std::pair<int, int>> vram_exps;
    std::vector<int> host_exps;
    build_buckets(l, n_tok, offload, vram_exps, host_exps, st);

    // Overlap first host expert batch PCIe transfer with all VRAM-resident expert GEMMs.
    const HostLayerExps& he = w_.layers()[l].host_exps;
    if (!host_exps.empty()) {
        enqueue_host_batch(he, host_exps, 0, std::min<size_t>(kStageBatch, host_exps.size()), 0);
    }
    for (const auto& [e, slot] : vram_exps) {
        const ExpPtrs ep{moe.gate_exps.ptr() + static_cast<int64_t>(slot) * moe.gate_exps.exp_bytes,
                         moe.up_exps.ptr() + static_cast<int64_t>(slot) * moe.up_exps.exp_bytes,
                         moe.down_exps.ptr() + static_cast<int64_t>(slot) * moe.down_exps.exp_bytes};
        run_one_expert(moe, ep, buckets_[e], st);
    }
    for (size_t base = 0; base < host_exps.size(); base += kStageBatch) {
        const int cur = static_cast<int>((base / kStageBatch) & 1);
        const int nxt = cur ^ 1;
        const size_t cnt = std::min<size_t>(kStageBatch, host_exps.size() - base);
        const size_t next_base = base + kStageBatch;
        if (next_base < host_exps.size()) {
            if (base >= kStageBatch) {
                cuda_check(cudaStreamWaitEvent(copy_stream_.get(), ev_free_[nxt], 0), "pf wait free");
            }
            enqueue_host_batch(he, host_exps, next_base, std::min<size_t>(kStageBatch, host_exps.size() - next_base),
                               nxt);
        }
        cuda_check(cudaStreamWaitEvent(st, ev_stage_[cur], 0), "pf wait stage");
        const uint8_t* raw = stage_raw_[cur].as<uint8_t>();
        for (size_t i = 0; i < cnt; ++i) {
            const uint8_t* ep_base = raw + i * stage_exp_stride_;
            run_one_expert(moe, {ep_base, ep_base + stage_up_off_, ep_base + stage_down_off_},
                           buckets_[host_exps[base + i]], st);
        }
        cuda_check(cudaEventRecord(ev_free_[cur], st), "pf ev_free");
    }
    kern::k_moe_prefill_finish<<<n_tok, 256, 0, st>>>(d_H_.as<float>(), d_moe_acc_.as<int64_t>(), d_q_.as<float>(),
                                                      moe.shexp_gate_inp.as<float>(), d_xn_f32_.as<float>(), d);
}

}  // namespace tona::cuda
