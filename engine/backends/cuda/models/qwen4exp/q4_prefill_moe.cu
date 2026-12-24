// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// MoE prefill bucketing, double-buffered PCIe expert streaming, batched MTP KV prefill, and NLL for qwen4exp.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "backends/cuda/gemm/moe_tc_weights.h"
#include "backends/cuda/kernels/ops.h"
#include "backends/cuda/kernels/prefill_ops.h"
#include "backends/cuda/kernels/q4_ops.h"
#include "backends/cuda/kernels/q4_qsa_score.h"
#include "backends/cuda/models/qwen4exp/q4_prefill.h"
#include "core/host_logits.h"

namespace tona::cuda {

namespace {

const int kQ4StageBatch = q4_stage_batch();

struct Q4MoeFinishArgs {
    float* R;
    const int64_t* moe_acc;
    const float* sh_down;
    const float* sh_gate_inp;
    const float* mixed;
    const float* inject;
    int d;
    int n_hc;
};

static __global__ void k_q4_moe_finish(Q4MoeFinishArgs a) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* mxb = a.mixed + static_cast<int64_t>(t) * a.d;
    float dot = 0.0f;
    for (int i = tid; i < a.d; i += blockDim.x) dot = fmaf(a.sh_gate_inp[i], mxb[i], dot);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    __shared__ float ws[8];
    if ((tid & 31) == 0) ws[tid / 32] = dot;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int k = 0; k < 8; ++k) tot += ws[k];
        ws[0] = kern::op_sigmoid(tot);
    }
    __syncthreads();
    const float sg = ws[0];
    const int64_t base = static_cast<int64_t>(t) * a.d;
    const float inv_hc = 1.0f / static_cast<float>(a.n_hc);
    const float* inj = a.inject + static_cast<int64_t>(t) * a.n_hc;
    float* rb = a.R + static_cast<int64_t>(t) * a.n_hc * a.d;
    for (int i = tid; i < a.d; i += blockDim.x) {
        const float y = kern::det_from_fix(a.moe_acc[base + i]) + sg * a.sh_down[base + i];
        for (int c = 0; c < a.n_hc; ++c)
            rb[static_cast<int64_t>(c) * a.d + i] += y * (2.0f * kern::op_sigmoid(inj[c] * inv_hc));
    }
}

struct Q4MtpPfInArgs {
    const uint8_t* emb_table;
    uint32_t emb_type;
    int64_t emb_row_bytes;
    const float* enorm;
    const float* hnorm;
    const float* R;
    const float* h0;
    const int32_t* toks;
    __half* out_f16;
    int d;
    int n_hc;
    int nt;
    float eps;
};

static __global__ void k_q4_mtp_in_batch(Q4MtpPfInArgs a) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    if (t >= a.nt || c >= a.n_hc) return;
    __shared__ float s_emb[kQ4MtpMaxDim];
    const uint8_t* row = a.emb_table + static_cast<int64_t>(a.toks[t]) * a.emb_row_bytes;
    for (int i = tid; i < a.d; i += blockDim.x) s_emb[i] = kern::dequant_elem(a.emb_type, row, i);
    __syncthreads();
    const float inv_e = kern::q4_blk_rms_inv(s_emb, a.d, a.eps);
    __half* dst = a.out_f16 + (static_cast<int64_t>(t) * a.n_hc + c) * (2 * a.d);
    for (int i = tid; i < a.d; i += blockDim.x) {
        dst[i] = __float2half_rn(s_emb[i] * inv_e * (a.enorm ? a.enorm[i] : 1.0f));
    }
    const float* h_tok = (t == 0) ? a.h0 : (a.R + static_cast<int64_t>(t - 1) * a.n_hc * a.d);
    if (!h_tok) {
        for (int i = tid; i < a.d; i += blockDim.x) dst[a.d + i] = __float2half_rn(0.0f);
        return;
    }
    const float* hc = h_tok + static_cast<int64_t>(c) * a.d;
    const float* hn = a.hnorm ? (a.hnorm + static_cast<int64_t>(c) * a.d) : nullptr;
    const float inv_h = kern::q4_blk_rms_inv(hc, a.d, a.eps);
    for (int i = tid; i < a.d; i += blockDim.x) {
        dst[a.d + i] = __float2half_rn(hc[i] * inv_h * (hn ? hn[i] : 1.0f));
    }
}

}  // namespace

void Q4PrefillEngine::run_one_expert(const DevMoe& moe, const ExpPtrs& ep, const ExpBucket& bk, cudaStream_t st) {
    const int nt = static_cast<int>(bk.toks.size());
    if (nt <= 0) return;
    const int d = static_cast<int>(h_.d);
    const int eff = static_cast<int>(h_.expert_ff);
    const int32_t* tidx = m_.all_idx + bk.offset;
    const float* tw = m_.all_w + bk.offset;
    kern::k_moe_gather_f16<<<dim3((d + 255) / 256, nt), 256, 0, st>>>(m_.mixed16, tidx, m_.a_f16, d, nt);
    gemm_raw({moe.gate_exps.type, ep.g, moe.gate_exps.row_bytes, eff, d}, m_.a_f16, m_.y0, nt, st);
    gemm_raw({moe.up_exps.type, ep.u, moe.up_exps.row_bytes, eff, d}, m_.a_f16, m_.y1, nt, st);
    kern::k_silu_mul_to_f16<<<(nt * eff + 255) / 256, 256, 0, st>>>(m_.y0, m_.y1, m_.a_f16, nt * eff);
    gemm_raw({moe.down_exps.type, ep.d, moe.down_exps.row_bytes, d, eff}, m_.a_f16, m_.y0, nt, st);
    kern::k_moe_scatter_add<<<dim3((d + 255) / 256, nt), 256, 0, st>>>(m_.y0, tidx, tw, m_.moe_acc, d, nt);
}

// The experts of one call (VRAM slots or a staged batch) through the grouped kernels; false: not taken, the caller runs
// them one by one
bool Q4PrefillEngine::run_grouped(const DevMoe& moe, const GxWeights& gw,
                                  const std::vector<std::pair<int, int>>& experts, cudaStream_t st) {
    (void)moe;
    if (!own_moe_ || experts.empty()) return false;
    std::vector<int> counts, offsets;
    gx_counts(buckets_, counts, offsets);
    const GxShape shape{static_cast<int>(h_.d), static_cast<int>(h_.expert_ff), static_cast<int>(h_.d)};
    return gx_.run({gw, shape, m_.mixed16, m_.all_idx, m_.all_w, m_.moe_acc, &experts, &counts, &offsets}, st);
}

void Q4PrefillEngine::enqueue_host_batch(const HostLayerExps& he, const std::vector<int>& host_exps, size_t start,
                                         size_t cnt, int buf_idx) {
    cudaStream_t cst = copy_stream_.get();
    uint8_t* base = m_.stage_raw[buf_idx];
    for (size_t i = 0; i < cnt; ++i) {
        const int e = host_exps[start + i];
        uint8_t* dst = base + i * stage_exp_stride_;
        cuda_check(cudaMemcpyAsync(dst, he.gate + static_cast<int64_t>(e) * he.gate_eb, he.gate_eb,
                                   cudaMemcpyHostToDevice, cst),
                   "q4 pf g");
        cuda_check(cudaMemcpyAsync(dst + stage_up_off_, he.up + static_cast<int64_t>(e) * he.up_eb, he.up_eb,
                                   cudaMemcpyHostToDevice, cst),
                   "q4 pf u");
        cuda_check(cudaMemcpyAsync(dst + stage_down_off_, he.down + static_cast<int64_t>(e) * he.down_eb, he.down_eb,
                                   cudaMemcpyHostToDevice, cst),
                   "q4 pf d");
    }
    cuda_check(cudaEventRecord(ev_stage_[buf_idx], cst), "q4 pf ev_stage");
}

void Q4PrefillEngine::build_buckets(uint32_t l, int n_tok, Q4OffloadEngine* offload,
                                    std::vector<std::pair<int, int>>& vram_exps, std::vector<int>& host_exps,
                                    cudaStream_t st) {
    for (auto& b : buckets_) {
        b.toks.clear();
        b.ws.clear();
        b.offset = 0;
    }
    const int n_used = static_cast<int>(h_.n_expert_used);
    const int* ids = lane_[cur_].h_ids.as<int>();
    const float* ew = lane_[cur_].h_w.as<float>();
    for (int t = 0; t < n_tok; ++t) {
        for (int k = 0; k < n_used; ++k) {
            const int e = ids[t * n_used + k];
            buckets_[e].toks.push_back(t);
            buckets_[e].ws.push_back(ew[t * n_used + k]);
        }
    }
    int32_t* flat_i = lane_[cur_].h_all_idx.as<int32_t>();
    float* flat_w = lane_[cur_].h_all_w.as<float>();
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
    if (off > 0 && !pf_mapped_) {
        cuda_check(
            cudaMemcpyAsync(m_.all_idx, flat_i, static_cast<size_t>(off) * sizeof(int32_t), cudaMemcpyHostToDevice, st),
            "q4 pf idx");
        cuda_check(
            cudaMemcpyAsync(m_.all_w, flat_w, static_cast<size_t>(off) * sizeof(float), cudaMemcpyHostToDevice, st),
            "q4 pf w");
    }
}

// Router and shared expert; the routing result goes to the host and an event marks it
void Q4PrefillEngine::moe_route(const DevMoe& moe, int n_tok, cudaStream_t st) {
    const int n_used = static_cast<int>(h_.n_expert_used);
    const int sff = static_cast<int>(h_.shexp_ff);
    gemm_mat(moe.router, m_.mixed16, m_.router, n_tok, st);
    kern::RouterArgs ra{m_.router, m_.exp_ids, m_.exp_w, m_.nan, static_cast<int>(h_.n_expert), n_used};
    kern::k_router_topk<<<n_tok, 32, 0, st>>>(ra);
    const size_t total_nu = static_cast<size_t>(n_tok) * n_used;
    cuda_check(
        cudaMemcpyAsync(lane_[cur_].h_ids.as<int>(), m_.exp_ids, total_nu * sizeof(int), cudaMemcpyDeviceToHost, st),
        "q4 pf d2h ids");
    cuda_check(
        cudaMemcpyAsync(lane_[cur_].h_w.as<float>(), m_.exp_w, total_nu * sizeof(float), cudaMemcpyDeviceToHost, st),
        "q4 pf d2h w");
    gemm_mat(moe.shexp_gate, m_.mixed16, m_.y0, n_tok, st);
    gemm_mat(moe.shexp_up, m_.mixed16, m_.y1, n_tok, st);
    kern::k_silu_mul_to_f16<<<(n_tok * sff + 255) / 256, 256, 0, st>>>(m_.y0, m_.y1, m_.a_f16, n_tok * sff);
    gemm_mat(moe.shexp_down, m_.a_f16, m_.sh_down, n_tok, st);
    cuda_check(cudaEventRecord(lane_[cur_].routed, st), "q4 pf routed rec");
}

// The host experts that are not in the ring, in staged batches double-buffered on the copy stream
void Q4PrefillEngine::run_staged_experts(const DevMoe& moe, const HostLayerExps& he, const std::vector<int>& host_exps,
                                         cudaStream_t st) {
    GxWeights gw{};
    for (size_t base = 0; base < host_exps.size(); base += kQ4StageBatch) {
        const int cur = static_cast<int>((base / kQ4StageBatch) & 1);
        const int nxt = cur ^ 1;
        const size_t cnt = std::min<size_t>(kQ4StageBatch, host_exps.size() - base);
        const size_t next_base = base + kQ4StageBatch;
        if (next_base < host_exps.size()) {
            // always: with sweeps the kernels of the call before may still read this buffer (a wait on an event that
            // was never recorded returns at once)
            cuda_check(cudaStreamWaitEvent(copy_stream_.get(), ev_free_[nxt], 0), "q4 pf wait free");
            enqueue_host_batch(he, host_exps, next_base, std::min<size_t>(kQ4StageBatch, host_exps.size() - next_base),
                               nxt);
        }
        cuda_check(cudaStreamWaitEvent(st, ev_stage_[cur], 0), "q4 pf wait stage");
        const uint8_t* raw = m_.stage_raw[cur];
        std::vector<std::pair<int, int>> batch;
        for (size_t i = 0; i < cnt; ++i) batch.emplace_back(host_exps[base + i], static_cast<int>(i));
        if (gx_from_tc(tc_weights_staged(moe, raw, stage_exp_stride_, stage_up_off_, stage_down_off_), gw) &&
            run_grouped(moe, gw, batch, st)) {
            cuda_check(cudaEventRecord(ev_free_[cur], st), "q4 pf ev_free");
            continue;
        }
        for (size_t i = 0; i < cnt; ++i) {
            const uint8_t* ep_base = raw + i * stage_exp_stride_;
            run_one_expert(moe, {ep_base, ep_base + stage_up_off_, ep_base + stage_down_off_},
                           buckets_[host_exps[base + i]], st);
        }
        cuda_check(cudaEventRecord(ev_free_[cur], st), "q4 pf ev_free");
    }
}

// The ring buffer of this layer when it holds every host expert of the call (batch: expert, index in the buffer)
const uint8_t* Q4PrefillEngine::ring_batch_of(const std::vector<int>& host_exps,
                                              std::vector<std::pair<int, int>>& batch) {
    const uint8_t* buf = ring_on_ ? ring_.buffer(step_) : nullptr;
    if (!buf) return nullptr;
    const auto& idx = ring_.index(step_);
    for (int e : host_exps) {
        if (idx[static_cast<size_t>(e)] < 0) return nullptr;
        batch.emplace_back(e, idx[static_cast<size_t>(e)]);
    }
    return buf;
}

// The expert half of a layer for one chunk, after its router result is on the host (the attention half and moe_route
// ran before, possibly followed by the attention half of the next chunk)
void Q4PrefillEngine::moe_experts(uint32_t l, int n_tok, Q4OffloadEngine* offload, cudaStream_t st) {
    kern::upload_quant_tables();
    const DevMoe& moe = w_.layers()[l].moe;
    const int d = static_cast<int>(h_.d);

    const auto t_s0 = std::chrono::steady_clock::now();
    cuda_check(cudaEventSynchronize(lane_[cur_].routed), "q4 pf sync");
    const auto t_s1 = std::chrono::steady_clock::now();
    cuda_check(cudaMemsetAsync(m_.moe_acc, 0, static_cast<size_t>(n_tok) * d * sizeof(int64_t), st), "q4 pf zero");

    std::vector<std::pair<int, int>> vram_exps;
    std::vector<int> host_exps;
    build_buckets(l, n_tok, offload, vram_exps, host_exps, st);
    const auto t_s2 = std::chrono::steady_clock::now();
    if (pf_diag_) diag_layer(l, offload, {host_exps.size(), vram_exps.size(), t_s0, t_s1, t_s2}, st);

    const HostLayerExps& he = w_.layers()[l].host_exps;
    std::vector<std::pair<int, int>> ring_batch;
    const uint8_t* ring_buf = ring_batch_of(host_exps, ring_batch);
    if (!host_exps.empty() && !ring_buf) {
        cuda_check(cudaStreamWaitEvent(copy_stream_.get(), ev_free_[0], 0), "q4 pf wait free");
        enqueue_host_batch(he, host_exps, 0, std::min<size_t>(kQ4StageBatch, host_exps.size()), 0);
    }
    GxWeights gw{};
    if (gx_from_tc(tc_weights_resident(moe), gw) && run_grouped(moe, gw, vram_exps, st)) vram_exps.clear();
    for (const auto& [e, slot] : vram_exps) {
        const ExpPtrs ep{moe.gate_exps.ptr() + static_cast<int64_t>(slot) * moe.gate_exps.exp_bytes,
                         moe.up_exps.ptr() + static_cast<int64_t>(slot) * moe.up_exps.exp_bytes,
                         moe.down_exps.ptr() + static_cast<int64_t>(slot) * moe.down_exps.exp_bytes};
        run_one_expert(moe, ep, buckets_[e], st);
    }
    if (ring_buf) {
        run_ring_experts(moe, ring_buf, ring_batch, st);
        host_exps.clear();
    }
    if (ring_on_ && ring_last_chunk_) ring_.release(step_, st);
    run_staged_experts(moe, he, host_exps, st);
    moe_finish(moe, n_tok, st);
    if (pf_diag_) cudaEventRecord(pf_diag_->ev.back().second, st);
}

// The residual streams of the chunk in m_.R plus the experts' and the shared expert's output
void Q4PrefillEngine::moe_finish(const DevMoe& moe, int n_tok, cudaStream_t st) {
    k_q4_moe_finish<<<n_tok, 256, 0, st>>>({m_.R, m_.moe_acc, m_.sh_down, moe.shexp_gate_inp.as<float>(), m_.mixed,
                                            m_.inject, static_cast<int>(h_.d), static_cast<int>(h_.n_hc)});
}

void Q4PrefillEngine::run_mtp_kv_batch(int slot, const int32_t* toks, int n_tok, int64_t pos0, Q4MtpEngine& mtp,
                                       cudaStream_t st) {
    q4_check_mtp_prefill_shapes(h_);
    const Q4DevMtp& dm = w_.mtp();
    const DevQsa& qsa = dm.layer.qsa;
    const int d = static_cast<int>(h_.d);
    const int hc = static_cast<int>(h_.n_hc);
    const int nh = static_cast<int>(h_.n_head);
    const int nkv = static_cast<int>(h_.n_head_kv);
    const int hd = static_cast<int>(h_.head_dim);
    // Process in sub-chunks of chunk_size_ / n_hc so [sub, hc, d] fits inside m_.y0 (T * d).
    const int sub_max = std::max(1, chunk_size_ / std::max(1, hc));
    float* mtp_R = m_.y0;  // [sub, hc, d] inside Phase C
    for (int t0 = 0; t0 < n_tok; t0 += sub_max) {
        const int sub = std::min(sub_max, n_tok - t0);
        const float* h0 = (t0 == 0) ? mtp.prefill_h0(slot, pos0) : (m_.R + static_cast<int64_t>(t0 - 1) * hc * d);
        k_q4_mtp_in_batch<<<dim3(hc, sub), 256, 0, st>>>(
            {w_.tok_embd().ptr(), w_.tok_embd().type, w_.tok_embd().row_bytes, dm.enorm.as<float>(),
             dm.hnorm.as<float>(), m_.R + static_cast<int64_t>(t0) * hc * d, h0, toks + t0, m_.a_f16, d, hc, sub,
             h_.rms_eps});
        gemm_mat(dm.eh_proj, m_.a_f16, mtp_R, sub * hc, st);
        // Mix MTP R -> m_.mixed16 using Phase C disjoint scratch: norm into m_.xn, lo into m_.router, gate into
        // m_.moe_acc.
        kern::k_hc_norm<<<dim3(hc, sub), 256, 0, st>>>(mtp_R, dm.layer.gr_attn.norm.as<float>(), m_.xn, m_.a_f16, d,
                                                       h_.rms_eps);
        gemm_mat(dm.layer.gr_attn.down, m_.a_f16, m_.router, sub, st);
        kern::k_hc_silu_div<<<(sub * static_cast<int>(h_.hc_rank) + 255) / 256, 256, 0, st>>>(
            m_.router, m_.a_f16, sub * static_cast<int>(h_.hc_rank), 1.0f / static_cast<float>(hc));
        float* gate_f = reinterpret_cast<float*>(m_.moe_acc);
        gemm_mat(dm.layer.gr_attn.up, m_.a_f16, gate_f, sub, st);
        kern::k_hc_mix_gate<<<dim3((d + 255) / 256, sub), 256, 0, st>>>(m_.xn, gate_f, m_.mixed, m_.mixed16, d, hc);

        float* mtp_k = reinterpret_cast<float*>(m_.moe_acc);
        float* mtp_v = mtp_k + static_cast<int64_t>(sub) * nkv * hd;
        gemm_mat(qsa.idx_k, m_.mixed16, m_.y1, sub, st);
        gemm_mat(qsa.k, m_.mixed16, mtp_k, sub, st);
        gemm_mat(qsa.v, m_.mixed16, mtp_v, sub, st);

        mtp.ensure_kv(slot, pos0 + t0 + sub, st);
        if (mtp.slot_kv_cap(slot) < pos0 + t0 + sub)
            throw std::logic_error("CUDA qwen4exp prefill: the MTP head's KV is too small for the batch");
        kern::StepParams sp{};
        sp.pos = static_cast<int32_t>(pos0 + t0);
        sp.nb = sub;
        cuda_check(cudaMemcpyAsync(m_.step, &sp, sizeof(sp), cudaMemcpyHostToDevice, st), "q4 pf mtp step");
        kern::QsaIdxUpdateArgs ua{m_.y1,
                                  qsa.idx_k_norm.as<float>(),
                                  dm.rope_inv_freq.as<double>(),
                                  static_cast<const kern::StepParams*>(m_.step),
                                  mtp.slot_idx_raw(slot),
                                  mtp.slot_idx_pool(slot),
                                  static_cast<int>(h_.idx_dim),
                                  static_cast<int>(h_.idx_block),
                                  static_cast<int>(h_.rope_dims),
                                  dm.rope_mscale,
                                  h_.rms_eps,
                                  mtp.idx_raw_ring_cap()};
        kern::launch_qsa_idx_update_batch(ua, pos0 + t0, sub, st);
        kern::AttnPrepArgs pa{nullptr,
                              mtp_k,
                              mtp_v,
                              nullptr,
                              qsa.k_norm.as<float>(),
                              dm.rope_inv_freq.as<double>(),
                              static_cast<const kern::StepParams*>(m_.step),
                              nullptr,
                              nullptr,
                              mtp.slot_kv_k(slot),
                              mtp.slot_kv_v(slot),
                              nh,
                              nkv,
                              hd,
                              static_cast<int>(h_.rope_dims),
                              dm.rope_mscale,
                              h_.rms_eps};
        pa.kv_row8 = mtp.slot_kv_row8();
        kern::k_attn_prep_kv<<<dim3(nkv, sub), 256, 0, st>>>(pa);
    }
    mtp.finish_prefill_kv(slot, pos0 + n_tok, m_.R + static_cast<int64_t>(n_tok - 1) * hc * d, st);
}

void Q4PrefillEngine::compute_chunk_nll(int n_tok, int global_off, int total_n, const int32_t* all_toks,
                                        std::vector<float>& nll, cudaStream_t st) {
    const int d = static_cast<int>(h_.d);
    const int vocab = static_cast<int>(h_.vocab);
    run_gr(w_.gr_head(), m_.R, nullptr, n_tok, st);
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
            gemm_raw(rm, m_.mixed16 + static_cast<int64_t>(t0) * d, m_.y0, nt, st);
            for (int b = 0; b < nt; ++b) {
                cuda_check(cudaMemcpyAsync(sub_ptr + static_cast<int64_t>(b) * vocab + r0,
                                           m_.y0 + static_cast<int64_t>(b) * nr, nr * sizeof(float),
                                           cudaMemcpyDeviceToDevice, st),
                           "q4 pf nll");
            }
        }
        cuda_check(cudaMemcpyAsync(h_lg.data(), sub_ptr, static_cast<size_t>(nt) * vocab * sizeof(float),
                                   cudaMemcpyDeviceToHost, st),
                   "q4 pf d2h nll");
        cuda_check(cudaStreamSynchronize(st), "q4 pf sync nll");
        for (int b = 0; b < nt && global_off + t0 + b + 1 < total_n; ++b) {
            nll[global_off + t0 + b] = static_cast<float>(backend::neg_log_p(
                h_lg.data() + static_cast<size_t>(b) * vocab, vocab, all_toks[global_off + t0 + b + 1]));
        }
    }
}

}  // namespace tona::cuda
