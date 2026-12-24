// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Latent MoE prefill bucketing, double-buffered PCIe expert streaming, and tiled NLL for nemotron_h_moe.
#include <algorithm>
#include <cstring>

#include "backends/cuda/kernels/nh_ops.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/prefill_ops.h"
#include "backends/cuda/models/nemotron_h/nh_prefill.h"
#include "base/env.h"
#include "core/host_logits.h"

namespace tona::cuda {

namespace {

constexpr int kNhStageBatch = 8;

static __global__ void k_nh_fix_to_f32_f16(const int64_t* __restrict__ acc, float* __restrict__ f32,
                                           __half* __restrict__ f16, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = kern::det_from_fix(acc[i]);
    if (f32) f32[i] = v;
    if (f16) f16[i] = __float2half_rn(v);
}

static __global__ void k_nh_add2(float* __restrict__ dst, const float* __restrict__ a, const float* __restrict__ b,
                                 int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += a[i] + b[i];
}

// The up and down matrices of the experts of one layer for the grouped kernels (no gate: relu^2 experts)
GxWeights gx_nh_weights(const NhDevMoe& dm, const uint8_t* up, const uint8_t* down, int64_t eb_up, int64_t eb_down) {
    return {nullptr,          up, down, dm.up_exps.row_bytes, eb_up, dm.down_exps.row_bytes, eb_down, dm.up_exps.type,
            dm.down_exps.type};
}

// (expert, stage slot) of the staged experts host_exps[base .. base + cnt)
std::vector<std::pair<int, int>> staged_batch(const std::vector<int>& host_exps, size_t base, size_t cnt) {
    std::vector<std::pair<int, int>> batch;
    for (size_t i = 0; i < cnt; ++i) batch.emplace_back(host_exps[base + i], static_cast<int>(i));
    return batch;
}

}  // namespace

void NhPrefillEngine::run_one_expert(const NhDevMoe& dm, const ExpPtrs& ep, const ExpBucket& bk, cudaStream_t st) {
    const int nt = static_cast<int>(bk.toks.size());
    if (nt <= 0) return;
    const int lat = static_cast<int>(h_.latent ? h_.latent : h_.d);
    const int eff = static_cast<int>(dm.expert_ff);
    const int32_t* tidx = m_.all_idx + bk.offset;
    const float* tw = m_.all_w + bk.offset;
    kern::k_moe_gather_f16<<<dim3((lat + 255) / 256, nt), 256, 0, st>>>(m_.xl16, tidx, m_.a_f16, lat, nt);
    gemm_raw({dm.up_exps.type, ep.u, dm.up_exps.row_bytes, eff, lat}, m_.a_f16, m_.y0, nt, st);
    kern::k_relu_sq_to_f16<<<(nt * eff + 255) / 256, 256, 0, st>>>(m_.y0, m_.a_f16, nt * eff);
    gemm_raw({dm.down_exps.type, ep.d, dm.down_exps.row_bytes, lat, eff}, m_.a_f16, m_.y0, nt, st);
    kern::k_moe_scatter_add<<<dim3((lat + 255) / 256, nt), 256, 0, st>>>(m_.y0, tidx, tw, m_.moe_acc, lat, nt);
}

// The experts of one call (VRAM slots or a staged batch) through the grouped kernels; false: not taken
bool NhPrefillEngine::run_grouped(const NhDevMoe& dm, const GxWeights& gw,
                                  const std::vector<std::pair<int, int>>& experts, cudaStream_t st) {
    if (!own_moe_ || experts.empty()) return false;
    std::vector<int> counts, offsets;
    gx_counts(buckets_, counts, offsets);
    const int lat = static_cast<int>(h_.latent ? h_.latent : h_.d);
    const GxShape shape{lat, static_cast<int>(dm.expert_ff), lat};
    return gx_.run({gw, shape, m_.xl16, m_.all_idx, m_.all_w, m_.moe_acc, &experts, &counts, &offsets}, st);
}

void NhPrefillEngine::enqueue_host_batch(const NhHostMoeExps& he, const std::vector<int>& host_exps, size_t start,
                                         size_t cnt, int buf_idx) {
    cudaStream_t cst = copy_stream_.get();
    uint8_t* base = m_.stage_raw[buf_idx];
    for (size_t i = 0; i < cnt; ++i) {
        const int e = host_exps[start + i];
        uint8_t* dst = base + i * stage_exp_stride_;
        cuda_check(
            cudaMemcpyAsync(dst, he.up + static_cast<int64_t>(e) * he.up_eb, he.up_eb, cudaMemcpyHostToDevice, cst),
            "nh pf up");
        cuda_check(cudaMemcpyAsync(dst + stage_down_off_, he.down + static_cast<int64_t>(e) * he.down_eb, he.down_eb,
                                   cudaMemcpyHostToDevice, cst),
                   "nh pf down");
    }
    cuda_check(cudaEventRecord(ev_stage_[buf_idx], cst), "nh pf ev_stage");
}

void NhPrefillEngine::build_buckets(int moe_idx, int n_tok, NhOffloadEngine* offload,
                                    std::vector<std::pair<int, int>>& vram_exps, std::vector<int>& host_exps,
                                    cudaStream_t st) {
    const NhDevMoe& dm = w_.layers()[w_.moe_blocks()[moe_idx]].moe;
    const int ne = static_cast<int>(dm.n_expert);
    const int nu = static_cast<int>(dm.n_used);
    for (int e = 0; e < ne; ++e) {
        buckets_[e].toks.clear();
        buckets_[e].ws.clear();
        buckets_[e].offset = 0;
    }
    const int* ids = h_exp_ids_.as<int>();
    const float* ew = h_exp_w_.as<float>();
    for (int t = 0; t < n_tok; ++t) {
        for (int k = 0; k < nu; ++k) {
            const int e = ids[t * nu + k];
            buckets_[e].toks.push_back(t);
            buckets_[e].ws.push_back(ew[t * nu + k]);
        }
    }
    int32_t* flat_i = h_all_idx_.as<int32_t>();
    float* flat_w = h_all_w_.as<float>();
    int off = 0;
    for (int e = 0; e < ne; ++e) {
        auto& bk = buckets_[e];
        if (bk.toks.empty()) continue;
        bk.offset = off;
        std::memcpy(flat_i + off, bk.toks.data(), bk.toks.size() * sizeof(int32_t));
        std::memcpy(flat_w + off, bk.ws.data(), bk.ws.size() * sizeof(float));
        off += static_cast<int>(bk.toks.size());
        const int slot = w_.resident() ? e : offload->lookup_slot(moe_idx, e);
        if (slot >= 0) {
            vram_exps.emplace_back(e, slot);
        } else {
            host_exps.push_back(e);
        }
    }
    if (off > 0) {
        cuda_check(
            cudaMemcpyAsync(m_.all_idx, flat_i, static_cast<size_t>(off) * sizeof(int32_t), cudaMemcpyHostToDevice, st),
            "nh pf idx");
        cuda_check(
            cudaMemcpyAsync(m_.all_w, flat_w, static_cast<size_t>(off) * sizeof(float), cudaMemcpyHostToDevice, st),
            "nh pf w");
    }
}

void NhPrefillEngine::run_one_expert_slice(const NhDevMoe& dm, const ExpJob& job, int s_idx, size_t max_slice_a) {
    const int lat = static_cast<int>(h_.latent ? h_.latent : h_.d);
    const int eff = static_cast<int>(dm.expert_ff);
    const ExpBucket& bk = buckets_[job.exp];
    const int nt = static_cast<int>(bk.toks.size());
    cudaStream_t wst = moe_streams_[s_idx].get();
    __half* w_s = m_.w_f16 + static_cast<size_t>(s_idx) * static_cast<size_t>(eff) * lat;
    __half* a_s = m_.a_f16 + static_cast<size_t>(s_idx) * max_slice_a;
    float* y_s = m_.y0 + static_cast<size_t>(s_idx) * max_slice_a;
    const int32_t* tidx = m_.all_idx + bk.offset;
    const float* tw = m_.all_w + bk.offset;
    kern::k_moe_gather_f16<<<dim3((lat + 255) / 256, nt), 256, 0, wst>>>(m_.xl16, tidx, a_s, lat, nt);
    const __half* uw16 = (dm.up_exps.type == 1) ? reinterpret_cast<const __half*>(job.ep.u) : w_s;
    if (dm.up_exps.type != 1) {
        kern::launch_dequant_to_f16({dm.up_exps.type, job.ep.u, w_s, dm.up_exps.row_bytes, eff, lat}, wst);
    }
    dense_gemm(f16_mat(uw16, eff, lat), a_s, y_s, nt, wst, nullptr);
    kern::k_relu_sq_to_f16<<<(nt * eff + 255) / 256, 256, 0, wst>>>(y_s, a_s, nt * eff);
    const __half* dw16 = (dm.down_exps.type == 1) ? reinterpret_cast<const __half*>(job.ep.d) : w_s;
    if (dm.down_exps.type != 1) {
        kern::launch_dequant_to_f16({dm.down_exps.type, job.ep.d, w_s, dm.down_exps.row_bytes, lat, eff}, wst);
    }
    dense_gemm(f16_mat(dw16, lat, eff), a_s, y_s, nt, wst, nullptr);
    kern::k_moe_scatter_add_atomic<<<dim3((lat + 255) / 256, nt), 256, 0, wst>>>(y_s, tidx, tw, m_.moe_acc, lat, nt);
}

void NhPrefillEngine::run_experts_parallel(const NhDevMoe& dm, const std::vector<ExpJob>& jobs, cudaStream_t st) {
    const int lat = static_cast<int>(h_.latent ? h_.latent : h_.d);
    const int eff = static_cast<int>(dm.expert_ff);
    const size_t exp_w_elems = static_cast<size_t>(eff) * lat;
    const size_t stride_dim = static_cast<size_t>(std::max(lat, eff));
    const size_t slice_cap = std::min(a_f16_elems_, y0_elems_) / kExpertStreams;
    const int max_slice_nt = static_cast<int>(slice_cap / stride_dim);
    const bool use_par = jobs.size() >= 4 && (exp_w_elems * kExpertStreams <= w_f16_elems_) && max_slice_nt >= 64;
    if (!use_par) {
        for (const ExpJob& job : jobs) run_one_expert(dm, job.ep, buckets_[job.exp], st);
        return;
    }
    const size_t max_slice_a = static_cast<size_t>(max_slice_nt) * stride_dim;
    for (const ExpJob& job : jobs) {
        if (static_cast<int>(buckets_[job.exp].toks.size()) > max_slice_nt) {
            run_one_expert(dm, job.ep, buckets_[job.exp], st);
        }
    }
    cuda_check(cudaEventRecord(ev_moe_start_, st), "nh pf moe start");
    for (int s_idx = 0; s_idx < kExpertStreams; ++s_idx) {
        cuda_check(cudaStreamWaitEvent(moe_streams_[s_idx].get(), ev_moe_start_, 0), "nh pf moe wait start");
    }
    size_t par_idx = 0;
    for (const ExpJob& job : jobs) {
        const int nt = static_cast<int>(buckets_[job.exp].toks.size());
        if (nt <= 0 || nt > max_slice_nt) continue;
        run_one_expert_slice(dm, job, static_cast<int>((par_idx++) % kExpertStreams), max_slice_a);
    }
    for (int s_idx = 0; s_idx < kExpertStreams; ++s_idx) {
        cuda_check(cudaEventRecord(ev_moe_done_[s_idx], moe_streams_[s_idx].get()), "nh pf moe done");
        cuda_check(cudaStreamWaitEvent(st, ev_moe_done_[s_idx], 0), "nh pf moe join");
    }
}

void NhPrefillEngine::run_moe_layer(uint32_t l, int n_tok, NhOffloadEngine* offload, cudaStream_t st) {
    const NhDevLayer& dl = w_.layers()[l];
    const NhDevMoe& dm = dl.moe;
    const int d = static_cast<int>(h_.d);
    const int lat = static_cast<int>(h_.latent ? h_.latent : h_.d);
    const int sff = static_cast<int>(h_.shexp_ff);
    const int nu = static_cast<int>(dm.n_used);

    gemm_mat(dm.router, m_.xn16, m_.router, n_tok, st);
    kern::SigmoidRouterArgs ra{m_.router, dm.router_bias.as<float>(),    m_.exp_ids, m_.exp_w,
                               m_.nan,    static_cast<int>(dm.n_expert), nu,         h_.expert_scale};
    kern::k_router_sigmoid_topk<<<n_tok, 256, 0, st>>>(ra);
    const size_t total_nu = static_cast<size_t>(n_tok) * nu;
    cuda_check(cudaMemcpyAsync(h_exp_ids_.as<int>(), m_.exp_ids, total_nu * sizeof(int), cudaMemcpyDeviceToHost, st),
               "nh pf d2h ids");
    cuda_check(cudaMemcpyAsync(h_exp_w_.as<float>(), m_.exp_w, total_nu * sizeof(float), cudaMemcpyDeviceToHost, st),
               "nh pf d2h w");

    if (dm.latent_down.ptr()) {
        gemm_mat(dm.latent_down, m_.xn16, m_.xl, n_tok, st);
        kern::k_f32_to_f16<<<(n_tok * lat + 255) / 256, 256, 0, st>>>(m_.xl, m_.xl16, n_tok * lat);
    } else {
        cuda_check(cudaMemcpyAsync(m_.xl16, m_.xn16, static_cast<size_t>(n_tok) * d * sizeof(__half),
                                   cudaMemcpyDeviceToDevice, st),
                   "nh pf xl16");
    }
    gemm_mat(dm.shexp_up, m_.xn16, m_.y0, n_tok, st);
    kern::k_relu_sq_to_f16<<<(n_tok * sff + 255) / 256, 256, 0, st>>>(m_.y0, m_.a_f16, n_tok * sff);
    gemm_mat(dm.shexp_down, m_.a_f16, m_.sh_down, n_tok, st);
    cuda_check(cudaMemsetAsync(m_.moe_acc, 0, static_cast<size_t>(n_tok) * lat * sizeof(int64_t), st), "nh pf zero");
    cuda_check(cudaStreamSynchronize(st), "nh pf sync route");

    std::vector<std::pair<int, int>> vram_exps;
    std::vector<int> host_exps;
    build_buckets(dl.moe_idx, n_tok, offload, vram_exps, host_exps, st);

    const NhHostMoeExps& he = dm.host_exps;
    if (!host_exps.empty()) {
        enqueue_host_batch(he, host_exps, 0, std::min<size_t>(kNhStageBatch, host_exps.size()), 0);
    }
    const auto res_w =
        gx_nh_weights(dm, dm.up_exps.ptr(), dm.down_exps.ptr(), dm.up_exps.exp_bytes, dm.down_exps.exp_bytes);
    if (run_grouped(dm, res_w, vram_exps, st)) vram_exps.clear();
    std::vector<ExpJob> jobs;
    jobs.reserve(vram_exps.size());
    for (const auto& [e, slot] : vram_exps) {
        jobs.push_back({e,
                        {dm.up_exps.ptr() + static_cast<int64_t>(slot) * dm.up_exps.exp_bytes,
                         dm.down_exps.ptr() + static_cast<int64_t>(slot) * dm.down_exps.exp_bytes}});
    }
    run_experts_parallel(dm, jobs, st);
    for (size_t base = 0; base < host_exps.size(); base += kNhStageBatch) {
        const int cur = static_cast<int>((base / kNhStageBatch) & 1);
        const int nxt = cur ^ 1;
        const size_t cnt = std::min<size_t>(kNhStageBatch, host_exps.size() - base);
        const size_t next_base = base + kNhStageBatch;
        if (next_base < host_exps.size()) {
            if (base >= kNhStageBatch) {
                cuda_check(cudaStreamWaitEvent(copy_stream_.get(), ev_free_[nxt], 0), "nh pf wait free");
            }
            enqueue_host_batch(he, host_exps, next_base, std::min<size_t>(kNhStageBatch, host_exps.size() - next_base),
                               nxt);
        }
        cuda_check(cudaStreamWaitEvent(st, ev_stage_[cur], 0), "nh pf wait stage");
        const uint8_t* raw = m_.stage_raw[cur];
        const auto batch = staged_batch(host_exps, base, cnt);
        const int64_t sb = static_cast<int64_t>(stage_exp_stride_);
        if (!run_grouped(dm, gx_nh_weights(dm, raw, raw + stage_down_off_, sb, sb), batch, st)) {
            jobs.clear();
            for (size_t i = 0; i < cnt; ++i) {
                const uint8_t* ep_base = raw + i * stage_exp_stride_;
                jobs.push_back({host_exps[base + i], {ep_base, ep_base + stage_down_off_}});
            }
            run_experts_parallel(dm, jobs, st);
        }
        cuda_check(cudaEventRecord(ev_free_[cur], st), "nh pf ev_free");
    }

    finish_moe_layer(dm, n_tok, st);
}

// The fixed-point sum of the experts back to F32 (through the latent up projection when there is one), added to the
// residual with the shared expert
void NhPrefillEngine::finish_moe_layer(const NhDevMoe& dm, int n_tok, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const int lat = static_cast<int>(h_.latent ? h_.latent : h_.d);
    if (dm.latent_up.ptr()) {
        k_nh_fix_to_f32_f16<<<(n_tok * lat + 255) / 256, 256, 0, st>>>(m_.moe_acc, nullptr, m_.xl16, n_tok * lat);
        gemm_mat(dm.latent_up, m_.xl16, m_.xn, n_tok, st);
        k_nh_add2<<<(n_tok * d + 255) / 256, 256, 0, st>>>(m_.R, m_.xn, m_.sh_down, n_tok * d);
    } else {
        k_nh_fix_to_f32_f16<<<(n_tok * d + 255) / 256, 256, 0, st>>>(m_.moe_acc, m_.xn, nullptr, n_tok * d);
        k_nh_add2<<<(n_tok * d + 255) / 256, 256, 0, st>>>(m_.R, m_.xn, m_.sh_down, n_tok * d);
    }
}

void NhPrefillEngine::compute_chunk_nll(int n_tok, int global_off, int total_n, const int32_t* all_toks,
                                        std::vector<float>& nll, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const int vocab = static_cast<int>(h_.vocab);
    kern::k_rmsnorm_to_f16<<<n_tok, 256, 0, st>>>(m_.R, w_.output_norm().as<float>(), m_.xn16, nullptr, d, h_.rms_eps);
    const size_t avail_f = static_cast<size_t>(m_.y0 - m_.sh_down);
    const int fit_t = static_cast<int>(avail_f / static_cast<size_t>(vocab));
    const int sub_t = std::min(n_tok, std::max(1, std::min(16, fit_t)));
    DevBuf fallback;
    float* sub_ptr = m_.sh_down;
    if (fit_t < 1) {
        fallback.alloc(static_cast<size_t>(vocab) * sizeof(float));
        sub_ptr = fallback.as<float>();
    }
    std::vector<float> h_lg(static_cast<size_t>(sub_t) * vocab);
    const int row_tile = 4096;
    for (int t0 = 0; t0 < n_tok; t0 += sub_t) {
        const int nt = std::min(sub_t, n_tok - t0);
        if (global_off + t0 + 1 >= total_n) break;
        for (int r0 = 0; r0 < vocab; r0 += row_tile) {
            const int nr = std::min(row_tile, vocab - r0);
            const RawMat rm{w_.output().type, w_.output().ptr() + static_cast<int64_t>(r0) * w_.output().row_bytes,
                            w_.output().row_bytes, nr, d};
            gemm_raw(rm, m_.xn16 + static_cast<int64_t>(t0) * d, m_.y0, nt, st);
            for (int b = 0; b < nt; ++b) {
                cuda_check(cudaMemcpyAsync(sub_ptr + static_cast<int64_t>(b) * vocab + r0,
                                           m_.y0 + static_cast<int64_t>(b) * nr, nr * sizeof(float),
                                           cudaMemcpyDeviceToDevice, st),
                           "nh pf nll");
            }
        }
        cuda_check(cudaMemcpyAsync(h_lg.data(), sub_ptr, static_cast<size_t>(nt) * vocab * sizeof(float),
                                   cudaMemcpyDeviceToHost, st),
                   "nh pf d2h nll");
        cuda_check(cudaStreamSynchronize(st), "nh pf sync nll");
        for (int b = 0; b < nt && global_off + t0 + b + 1 < total_n; ++b) {
            const int32_t target = all_toks[global_off + t0 + b + 1];
            if (backend::is_virtual_token(target)) continue;  // an image row is no token to predict
            nll[global_off + t0 + b] =
                static_cast<float>(backend::neg_log_p(h_lg.data() + static_cast<size_t>(b) * vocab, vocab, target));
        }
    }
}

}  // namespace tona::cuda
