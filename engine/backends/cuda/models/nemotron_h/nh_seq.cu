// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

#include "backends/cuda/attn_calib.h"
#include "backends/cuda/diag/route_trace.h"
#include "backends/cuda/kernels/attn.h"
#include "backends/cuda/kv_pieces.h"
#include "backends/cuda/kv_realloc.h"
#include "backends/cuda/miss_promote.h"
#include "backends/cuda/models/nemotron_h/nh_seq.h"
#include "backends/cuda/offload_split.h"
#include "base/env.h"

namespace tona::cuda {

namespace {

using Clock = std::chrono::steady_clock;

void init_nh_views(NhRecurrentViews& v, const NhSeqLayout& l, cudaStream_t st) {
    v.blob.alloc(l.recurrent);
    v.blob.zero(st);
    v.ssm.resize(l.n_mamba);
    v.conv.resize(l.n_mamba);
    uint8_t* p = v.blob.as<uint8_t>();
    for (uint32_t i = 0; i < l.n_mamba; ++i) {
        v.ssm[i] = reinterpret_cast<float*>(p);
        p += l.ssm_one;
        v.conv[i] = reinterpret_cast<float*>(p);
        p += l.conv_one;
    }
}

void nh_choose_fills(LruCache& cache, int fill_k, const std::vector<int>& cpu_exps, std::vector<uint8_t>& pinned_mask,
                     LayerWorkPlan& plan) {
    const int n_fill = std::min(fill_k, static_cast<int>(cpu_exps.size()));
    std::vector<uint8_t> taken(static_cast<size_t>(cache.n_slots()), 0);
    for (int i = 0; i < n_fill; ++i) {
        const int v = cache.pick_victim(pinned_mask, &taken);
        if (v < 0) break;
        taken[v] = 1;
        const int old_e = cache.slot_expert(v);
        if (old_e >= 0) pinned_mask[old_e] = 1;
        plan.fill_exps.push_back(cpu_exps[i]);
        plan.fill_slots.push_back(v);
    }
}

void nh_fill_cpu_weights(const int* ids, const float* ew, const std::vector<int>& miss_pos, int nb, int nu,
                         LayerWorkPlan& plan) {
    plan.n_cpu_exps = static_cast<int>(plan.cpu_exps.size());
    plan.cpu_w.assign(static_cast<size_t>(nb) * plan.n_cpu_exps, 0.0f);
    for (int b = 0; b < nb; ++b) {
        for (int k = 0; k < nu; ++k) {
            const int e = ids[b * nu + k];
            if (miss_pos[e] >= 0) plan.cpu_w[b * plan.n_cpu_exps + miss_pos[e]] = ew[b * nu + k];
        }
    }
}

}  // namespace

// The attention layers of one model have the same cell size; the steps need that (one size per growth)
bool nh_kv_steps(const NhSeqLayout& l) {
    return l.n_attn > 0 &&
           std::all_of(l.kv_k_cell.begin(), l.kv_k_cell.end(), [&](size_t c) { return c == l.kv_k_cell[0]; }) &&
           std::all_of(l.kv_v_cell.begin(), l.kv_v_cell.end(), [&](size_t c) { return c == l.kv_v_cell[0]; });
}

bool ensure_nh_seq_kv(NhSeqState& s, const NhSeqLayout& l, int64_t needed_pos, int64_t max_ctx, cudaStream_t st) {
    if (needed_pos <= s.kv_cap || !nh_kv_steps(l)) return false;
    const int64_t new_cap = backend::kv_next_step(s.kv_cap, needed_pos, max_ctx, kv_step_init_env());
    if (new_cap <= s.kv_cap) return false;
    const int64_t live_pos = std::min(s.kv_cap, backend::live_kv_pos({s.pos, s.snap_pos, s.has_saved}));
    const size_t cells = static_cast<size_t>(std::min(new_cap, s.kv_hot));
    const size_t live = static_cast<size_t>(std::clamp<int64_t>(live_pos, 0, s.kv_hot));
    const KvGrowSpec spec{l.n_attn,
                          new_cap,
                          cells * l.kv_k_cell[0],
                          live * l.kv_k_cell[0],
                          cells * l.kv_v_cell[0],
                          live * l.kv_v_cell[0]};
    const bool vram_grows = !s.kv_k.empty() && s.kv_k[0].bytes() < spec.new_bytes;
    grow_kv_layers(
        s.kv_k, s.kv_v, s.kv_cap, spec, [](size_t bytes) { return DevBuf(bytes); },
        [st](DevBuf& dst, const DevBuf& src, size_t bytes, bool is_k) {
            cuda_check(cudaMemcpyAsync(dst.raw(), src.raw(), bytes, cudaMemcpyDeviceToDevice, st),
                       is_k ? "grow nh kv_k" : "grow nh kv_v");
            cuda_check(cudaStreamSynchronize(st), "grow nh kv sync");
        });
    return vram_grows;
}

// Only reset() may call this: it has cleared the saved point, the pass and the tokens, so no cell is live.
bool shrink_nh_seq_kv(NhSeqState& s, const NhSeqLayout& l, int64_t max_ctx) {
    if (!nh_kv_steps(l)) return false;
    const int64_t init_cap = backend::kv_step_init(max_ctx, kv_step_init_env());
    const size_t cells = static_cast<size_t>(std::min(init_cap, s.kv_hot));
    const KvShrinkSpec spec{init_cap, cells * l.kv_k_cell[0], cells * l.kv_v_cell[0]};
    return shrink_kv_layers(s.kv_k, s.kv_v, s.kv_cap, spec, [](size_t bytes) { return DevBuf(bytes); });
}

NhSeqState make_nh_seq(const NemotronHparams&, const NhSeqLayout& layout, int64_t max_ctx, cudaStream_t st) {
    NhSeqState s;
    init_nh_views(s.live, layout, st);
    init_nh_views(s.backup, layout, st);
    init_nh_views(s.saved, layout, st);
    s.kv_k.resize(layout.n_attn);
    s.kv_v.resize(layout.n_attn);
    s.kv_hot = std::max<int64_t>(0, layout.kv_hot);
    s.kv_row8 = layout.kv_row8;
    s.kv_cap = nh_kv_steps(layout) ? backend::kv_step_init(max_ctx, kv_step_init_env()) : max_ctx;
    for (uint32_t i = 0; i < layout.n_attn; ++i) {
        const size_t cells = static_cast<size_t>(std::min(s.kv_cap, s.kv_hot));
        s.kv_k[i].alloc(cells * layout.kv_k_cell[i]);
        s.kv_v[i].alloc(cells * layout.kv_v_cell[i]);
    }
    if (s.kv_hot < max_ctx)
        alloc_kv_cold_layers(s.kv_k_cold, s.kv_v_cold, layout.kv_k_cell, layout.kv_v_cell, max_ctx - s.kv_hot);
    return s;
}

void copy_nh_recurrent(const NhRecurrentViews& src, NhRecurrentViews& dst, cudaStream_t st) {
    if (src.blob.bytes() == 0) return;
    cuda_check(cudaMemcpyAsync(dst.blob.raw(), src.blob.raw(), src.blob.bytes(), cudaMemcpyDeviceToDevice, st),
               "nh copy recurrent");
}

void clear_nh_seq(NhSeqState& s, cudaStream_t st) {
    s.live.blob.zero(st);
    s.backup.blob.zero(st);
    s.saved.blob.zero(st);
    s.pos = 0;
    s.snap_pos = 0;
    s.has_saved = false;
    s.pending_nb = 0;
    s.tokens.clear();
    s.snap_tokens.clear();
}

std::vector<KvPlane> nh_kv_planes(const NhSeqState& s, const NhSeqLayout& layout) {
    return kv_planes_of(
        s, layout.n_attn, [&](size_t i) { return layout.kv_k_cell[i]; }, [&](size_t i) { return layout.kv_v_cell[i]; });
}

void stash_nh_seq_head(const NhSeqState& s, const NemotronHparams&, const NhSeqLayout& layout, backend::HostSnap& out,
                       cudaStream_t st) {
    if (!s.has_saved) throw std::logic_error("CUDA nemotron_h_moe: stash without save_state");
    out.pos = s.snap_pos;
    out.tokens = s.snap_tokens;
    out.state.resize(layout.recurrent);
    if (layout.recurrent > 0) {
        cuda_check(cudaMemcpyAsync(out.state.data(), s.saved.blob.raw(), layout.recurrent, cudaMemcpyDeviceToHost, st),
                   "nh stash state");
        cuda_check(cudaStreamSynchronize(st), "nh stash state sync");
    }
    out.kv.clear();
    out.dring.clear();
    out.pool.clear();
}

// Per layer: the K plane, then the V plane (empty for int8 rows)
void stash_nh_seq(const NhSeqState& s, const NemotronHparams& h, const NhSeqLayout& layout, backend::HostSnap& out,
                  cudaStream_t st) {
    stash_nh_seq_head(s, h, layout, out, st);
    out.kv.resize(static_cast<size_t>(s.snap_pos) * layout.kv_row_bytes);
    kv_planes_read(nh_kv_planes(s, layout), static_cast<size_t>(s.snap_pos), out.kv.data(), st);
}

void unstash_nh_seq(NhSeqState& s, const NemotronHparams& h, const NhSeqLayout& layout, const backend::HostSnap& in,
                    int64_t max_ctx, cudaStream_t st) {
    if (!snap_fits_nh_seq(h, layout, in, max_ctx)) throw std::runtime_error("CUDA nemotron_h_moe: incompatible snap");
    if (layout.recurrent > 0) {
        cuda_check(cudaMemcpyAsync(s.saved.blob.raw(), in.state.data(), layout.recurrent, cudaMemcpyHostToDevice, st),
                   "nh unstash state");
        copy_nh_recurrent(s.saved, s.live, st);
    }
    kv_planes_write(nh_kv_planes(s, layout), static_cast<size_t>(in.pos), in.kv_data(), st, in.kv_view != nullptr);
    cuda_check(cudaStreamSynchronize(st), "nh unstash sync");
    s.pos = in.pos;
    s.tokens = in.tokens;
    s.has_saved = true;
    s.snap_pos = in.pos;
    s.snap_tokens = in.tokens;
    s.pending_nb = 0;
}

bool snap_fits_nh_seq(const NemotronHparams&, const NhSeqLayout& layout, const backend::HostSnap& in, int64_t max_ctx) {
    if (in.pos < 0 || in.pos > max_ctx || in.tokens.size() != static_cast<size_t>(in.pos)) return false;
    return in.state.size() == layout.recurrent && in.kv_size() == static_cast<size_t>(in.pos) * layout.kv_row_bytes;
}

NhScratch alloc_nh_scratch(const NemotronHparams& h, const NhScratchSizes& sz, cudaStream_t st) {
    NhScratch s;
    const auto kv = std::find_if(h.n_head_kv.begin(), h.n_head_kv.end(), [](uint32_t n) { return n > 0; });
    if (kv != h.n_head_kv.end()) calibrate_dense_splits(h.n_head, *kv, h.head_dim);  // before the scratch is sized
    const size_t B = backend::BMAX;
    const size_t d = h.d;
    const size_t lat = h.latent ? h.latent : d;
    const Mamba2Dims m = h.mamba2();
    const size_t aq = static_cast<size_t>(h.n_head) * h.head_dim;
    const size_t akv = static_cast<size_t>(std::max(1, sz.max_nkv)) * h.head_dim;
    const size_t xq_cap =
        std::max({B * d, B * static_cast<size_t>(m.inner), B * aq, B * static_cast<size_t>(sz.max_used) * sz.max_eff,
                  B * static_cast<size_t>(h.shexp_ff)});
    auto a = [&](DevBuf& buf, size_t bytes) {
        buf.alloc(bytes);
        s.total_bytes += buf.bytes();
    };
    a(s.step, sz.step_bytes);
    a(s.R, B * d * sizeof(float));
    a(s.xn, B * d * sizeof(float));
    a(s.y, B * d * sizeof(float));
    a(s.xq, xq_cap);
    a(s.xmeta, (xq_cap / 32) * sz.meta_bytes);
    a(s.zxbcdt, B * m.in_proj_dim() * sizeof(float));
    a(s.conv_out, B * m.conv_dim() * sizeof(float));
    a(s.ssm_y, B * m.inner * sizeof(float));
    a(s.q, B * aq * sizeof(float));
    a(s.k, B * akv * sizeof(float));
    a(s.v, B * akv * sizeof(float));
    a(s.attn_out, B * aq * sizeof(float));
    a(s.part_o, B * h.n_head * kern::attn_splits() * h.head_dim * sizeof(float));
    a(s.part_ml, B * h.n_head * kern::attn_splits() * 2 * sizeof(float));
    a(s.router, B * sz.max_exp * sizeof(float));
    a(s.xl, B * lat * sizeof(float));
    a(s.xl_xq, B * lat);
    a(s.xl_xmeta, B * (lat / 32) * sz.meta_bytes);
    a(s.exp_u, B * sz.max_used * sz.max_eff * sizeof(float));
    a(s.exp_act, B * sz.max_used * sz.max_eff * sizeof(float));
    a(s.exp_down, B * sz.max_used * lat * sizeof(float));
    a(s.y_lat, B * lat * sizeof(float));
    a(s.y_lat_xq, B * lat);
    a(s.y_lat_xmeta, B * (lat / 32) * sz.meta_bytes);
    a(s.y_up, B * d * sizeof(float));
    a(s.sh_u, B * h.shexp_ff * sizeof(float));
    a(s.sh_act, B * h.shexp_ff * sizeof(float));
    a(s.sh_xq, B * h.shexp_ff);
    a(s.sh_xmeta, B * (h.shexp_ff / 32) * sz.meta_bytes);
    a(s.sh_down, B * d * sizeof(float));
    a(s.exp_ids, B * sz.max_used * sizeof(int));
    a(s.exp_w, B * sz.max_used * sizeof(float));
    a(s.nan_rows, sizeof(int));
    s.nan_rows.zero(st);
    a(s.logits, B * h.vocab * sizeof(float));
    return s;
}

NhOffloadEngine::NhOffloadEngine(const NhWeights& w, const NemotronHparams& h)
    : w_(w), h_(h), lat_(h.latent ? h.latent : h.d) {
    fill_k_ = static_cast<int>(std::clamp<int64_t>(env::integer("TONA_CUDA_FILL_K", 2), 0, 8));
    // Pinned experts: an expert crosses PCIe 4.0 x8 in ~0.1 ms, its CPU compute took 0.3 ms (EPYC 7742, 24 threads)
    // and costs a layer's launch latency in the width-1 pass; promoting every miss took the pass from 33.7 to 19.2 ms
    // (research/measurements/2026-11-29-cuda-5060ti-bolt-dflash.md). Unpinned experts keep the CPU path.
    cpu_keep_ = static_cast<int>(env::integer("TONA_CUDA_CPU_KEEP", w_.experts_pinned() ? kKeepAuto : -1));
    const size_t nm = w_.moe_blocks().size();
    ev_moe_done_.resize(nm);
    ev_fill_done_.resize(nm);
    caches_.reserve(nm);
    for (size_t i = 0; i < nm; ++i) {
        const NhDevMoe& dm = w_.layers()[w_.moe_blocks()[i]].moe;
        caches_.emplace_back(static_cast<int>(dm.n_expert), dm.slots);
        w_.expert_seed().seed_cache(caches_.back(), i);
    }
    const size_t B = backend::BMAX;
    work_cap_ = B * std::max<uint32_t>(1, w_.plan().max_n_used);
    h_exp_ids_.alloc(work_cap_ * sizeof(int));
    h_exp_w_.alloc(work_cap_ * sizeof(float));
    h_xq_.alloc(B * lat_);
    h_xmeta_.alloc(B * (lat_ / 32) * sizeof(cpu::Q8Meta));
    h_work_.alloc(3 * work_cap_ * sizeof(int));
    h_cpu_fix_.alloc(B * lat_ * sizeof(int64_t));
    la_.init(B, h_.n_expert_max);
    pf_max_ = static_cast<int>(env::integer("TONA_PREFETCH", kPrefetchBolt));
    if (env::integer("TONA_CUDA_PREFETCH_GATE", 1) == 0) pf_gate_.disable();
    pf_rank_ = static_cast<int>(env::integer("TONA_CUDA_PREFETCH_RANK", 8));
    pf_mask_.assign(h_.n_expert_max, 0);
    pf_seen_.assign(h_.n_expert_max, 0);
    d_work_.alloc(3 * work_cap_ * sizeof(int));
    d_cpu_fix_.alloc(B * lat_ * sizeof(int64_t));
    dev_bytes_ = d_work_.bytes() + d_cpu_fix_.bytes();
    pinned_mask_.assign(h_.n_expert_max, 0);
    miss_pos_.assign(h_.n_expert_max, -1);
    promoter_.init(h_.n_expert_max);
    if (cpu_keep_ == kKeepAuto) calibrate_share();
}

NhOffloadEngine::~NhOffloadEngine() { (void)cudaStreamSynchronize(copy_stream_.get()); }

void NhOffloadEngine::copy_route_d2h(int moe_idx, const NhRouteCopy& rc, int nb, cudaStream_t compute_st,
                                     bool lookahead) {
    const NhDevMoe& dm = w_.layers()[w_.moe_blocks()[moe_idx]].moe;
    const size_t nu = static_cast<size_t>(nb) * dm.n_used;
    cuda_check(cudaMemcpyAsync(h_exp_ids_.as<int>(), rc.exp_ids, nu * sizeof(int), cudaMemcpyDeviceToHost, compute_st),
               "nh d2h ids");
    cuda_check(cudaMemcpyAsync(h_exp_w_.as<float>(), rc.exp_w, nu * sizeof(float), cudaMemcpyDeviceToHost, compute_st),
               "nh d2h w");
    cuda_check(
        cudaMemcpyAsync(h_xq_.as<int8_t>(), rc.xq, static_cast<size_t>(nb) * lat_, cudaMemcpyDeviceToHost, compute_st),
        "nh d2h xq");
    cuda_check(cudaMemcpyAsync(h_xmeta_.as<cpu::Q8Meta>(), rc.xmeta,
                               static_cast<size_t>(nb) * (lat_ / 32) * sizeof(cpu::Q8Meta), cudaMemcpyDeviceToHost,
                               compute_st),
               "nh d2h xm");
    la_.d2h(nb, lookahead, compute_st);
    cuda_check(cudaEventRecord(ev_route_, compute_st), "nh rec route");
}

void NhOffloadEngine::plan_layer(int moe_idx, int nb, LayerWorkPlan& plan, cudaStream_t compute_st) {
    route_wait_.measure([&] { cuda_check(cudaEventSynchronize(ev_route_), "nh sync route"); });
    pf_gate_.tick(static_cast<uint32_t>(moe_idx), nb, steady_ms());
    const NhDevMoe& dm = w_.layers()[w_.moe_blocks()[moe_idx]].moe;
    const int nu = static_cast<int>(dm.n_used);
    const int ne = static_cast<int>(dm.n_expert);
    const int* ids = h_exp_ids_.as<int>();
    const float* ew = h_exp_w_.as<float>();
    int* tmap = h_work_.as<int>();
    int* g_slots = tmap + work_cap_;
    int* g_xidx = tmap + 2 * work_cap_;
    LruCache& cache = caches_[moe_idx];
    trace_route(static_cast<uint32_t>(moe_idx), nb, nu, ids, cache, la_.candidates(static_cast<uint32_t>(moe_idx), nb));
    la_.observe(static_cast<uint32_t>(moe_idx), nb, nu, ids, cache);

    std::fill(pinned_mask_.begin(), pinned_mask_.begin() + ne, 0);
    std::fill(miss_pos_.begin(), miss_pos_.begin() + ne, -1);
    plan.n_gpu_work = 0;
    plan.cpu_exps.clear();
    plan.fill_exps.clear();
    plan.fill_slots.clear();
    const auto miss0 = stats_.misses;
    for (int b = 0; b < nb; ++b) {
        for (int k = 0; k < nu; ++k) {
            const int e = ids[b * nu + k];
            const int slot = cache.lookup(e);
            if (slot >= 0) {
                pinned_mask_[e] = 1;
                cache.touch_slot(slot);
                const int widx = plan.n_gpu_work++;
                g_slots[widx] = slot;
                g_xidx[widx] = b;
                tmap[b * nu + k] = widx;
                ++stats_.hits;
            } else {
                tmap[b * nu + k] = -1;
                ++stats_.misses;
                if (miss_pos_[e] < 0) {
                    miss_pos_[e] = static_cast<int>(plan.cpu_exps.size());
                    plan.cpu_exps.push_back(e);
                }
            }
        }
    }
    mark_hit_work(plan, compute_st, ev_fill_done_[moe_idx]);
    const int n_miss = static_cast<int>(plan.cpu_exps.size());
    price_.plan();
    int keep = choose_keep(cpu_keep_, live_share(), n_miss, tokens_per_miss(stats_.misses - miss0, n_miss), nb);
    if (cpu_keep_ == kKeepAuto && keep == 0 && n_miss > 0 && price_.probe_due()) {
        keep = 1;
        price_.probed();
    }  // measure the CPU again
    if (keep >= 0 && n_miss > keep) promote_misses(moe_idx, nb, nu, keep, plan);
    nh_fill_cpu_weights(ids, ew, miss_pos_, nb, nu, plan);
    stats_.cpu_experts += plan.n_cpu_exps;
    const int eff_fill_k = cache.has_empty() ? std::max(fill_k_, 8) : fill_k_;
    nh_choose_fills(cache, eff_fill_k, plan.cpu_exps, pinned_mask_, plan);
    prefetch_next(moe_idx, nb);
    cuda_check(cudaMemcpyAsync(d_work_.raw(), h_work_.as<int>(), 3 * work_cap_ * sizeof(int), cudaMemcpyHostToDevice,
                               compute_st),
               "nh h2d work");
}

void NhOffloadEngine::wait_promoted(int moe_idx, cudaStream_t compute_st) {
    wait_fill(compute_st, ev_fill_done_[moe_idx]);
}

void NhOffloadEngine::calibrate_share() {
    const NhHostMoeExps& he = w_.layers()[w_.moe_blocks()[0]].moe.host_exps;
    const size_t n_exp = w_.layers()[w_.moe_blocks()[0]].moe.n_expert;
    DevBuf scratch(static_cast<size_t>(he.up_eb + he.down_eb));
    cudaStream_t cst = copy_stream_.get();
    std::memset(h_xq_.as<int8_t>(), 0, h_xq_.bytes());
    std::memset(h_xmeta_.as<cpu::Q8Meta>(), 0, h_xmeta_.bytes());
    share_ = measure_share(
        [&](int i) {
            const int64_t e = static_cast<int64_t>(i) % static_cast<int64_t>(n_exp);
            cuda_check(cudaMemcpyAsync(scratch.raw(), he.up + e * he.up_eb, he.up_eb, cudaMemcpyHostToDevice, cst),
                       "nh calibrate up");
            cuda_check(cudaMemcpyAsync(scratch.as<uint8_t>() + he.up_eb, he.down + e * he.down_eb, he.down_eb,
                                       cudaMemcpyHostToDevice, cst),
                       "nh calibrate down");
        },
        [&](int n, int nb, int t) {
            LayerWorkPlan lp;
            fill_calibration_experts(lp.cpu_exps, n, n_exp);
            lp.n_cpu_exps = static_cast<int>(lp.cpu_exps.size());
            calibration_weights(lp, lp.n_cpu_exps, nb, t);
            run_cpu_misses(0, nb, lp);
        },
        cst);
    stats_.cpu_s = 0.0;
    log_share("nemotron_h", share_);
}

void NhOffloadEngine::promote_misses(int moe_idx, int nb, int nu, int keep, LayerWorkPlan& plan) {
    const NhDevMoe& dm = w_.layers()[w_.moe_blocks()[moe_idx]].moe;
    const NhHostMoeExps& he = dm.host_exps;
    cudaStream_t cst = copy_stream_.get();
    int* tmap = h_work_.as<int>();
    const PromoteView view{caches_[moe_idx],     pinned_mask_, miss_pos_, h_exp_ids_.as<int>(), tmap, tmap + work_cap_,
                           tmap + 2 * work_cap_, nb,           nu};
    const int moved = promoter_.run(view, keep, plan, [&](int e, int slot) {
        cuda_check(cudaMemcpyAsync(dm.up_exps.mut_ptr() + static_cast<int64_t>(slot) * he.up_eb,
                                   he.up + static_cast<int64_t>(e) * he.up_eb, he.up_eb, cudaMemcpyHostToDevice, cst),
                   "nh promote up");
        cuda_check(
            cudaMemcpyAsync(dm.down_exps.mut_ptr() + static_cast<int64_t>(slot) * he.down_eb,
                            he.down + static_cast<int64_t>(e) * he.down_eb, he.down_eb, cudaMemcpyHostToDevice, cst),
            "nh promote down");
    });
    stats_.promoted += moved;
    stats_.upload_bytes += static_cast<double>(moved) * static_cast<double>(he.up_eb + he.down_eb);
    if (moved > 0) cuda_check(cudaEventRecord(ev_fill_done_[moe_idx], cst), "nh rec promote");
}

void NhOffloadEngine::run_cpu_misses(int moe_idx, int nb, const LayerWorkPlan& plan) {
    if (plan.n_cpu_exps == 0) return;
    const auto t0 = Clock::now();
    const NhDevMoe& dm = w_.layers()[w_.moe_blocks()[moe_idx]].moe;
    const NhHostMoeExps& he = dm.host_exps;
    cpu_ew_.resize(plan.n_cpu_exps);
    for (int i = 0; i < plan.n_cpu_exps; ++i) {
        const int e = plan.cpu_exps[i];
        cpu_ew_[i] = {0,
                      he.t_up,
                      he.t_down,
                      nullptr,
                      he.up + static_cast<int64_t>(e) * he.up_eb,
                      he.down + static_cast<int64_t>(e) * he.down_eb};
    }
    const cpu::FfnArgs args{cpu_ew_,
                            static_cast<int64_t>(lat_),
                            static_cast<int64_t>(dm.expert_ff),
                            h_xq_.as<int8_t>(),
                            h_xmeta_.as<cpu::Q8Meta>(),
                            nb,
                            plan.cpu_w.data()};
    cpu::experts_ffn_fix(args, h_cpu_fix_.as<int64_t>(), cpu_scratch_);
    stats_.cpu_s += std::chrono::duration<double>(Clock::now() - t0).count();
    price_.observe(1000.0 * std::chrono::duration<double>(Clock::now() - t0).count(),
                   base_share().cpu_call(plan.n_cpu_exps, tokens_per_miss(pairs_of(plan.cpu_w), plan.n_cpu_exps), nb));
}

void NhOffloadEngine::finish_layer(int moe_idx, int nb, const LayerWorkPlan& plan, cudaStream_t compute_st) {
    cuda_check(cudaEventRecord(ev_moe_done_[moe_idx], compute_st), "nh rec moe");
    if (plan.n_cpu_exps > 0) {
        const size_t bytes = static_cast<size_t>(nb) * lat_ * sizeof(int64_t);
        cuda_check(
            cudaMemcpyAsync(d_cpu_fix_.raw(), h_cpu_fix_.as<int64_t>(), bytes, cudaMemcpyHostToDevice, compute_st),
            "nh h2d cfix");
    }
    if (plan.fill_exps.empty()) return;
    cudaStream_t cst = copy_stream_.get();
    cuda_check(cudaStreamWaitEvent(cst, ev_moe_done_[moe_idx], 0), "nh copy wait");
    const NhDevMoe& dm = w_.layers()[w_.moe_blocks()[moe_idx]].moe;
    const NhHostMoeExps& he = dm.host_exps;
    for (size_t i = 0; i < plan.fill_exps.size(); ++i) {
        const int e = plan.fill_exps[i];
        const int slot = plan.fill_slots[i];
        cuda_check(cudaMemcpyAsync(dm.up_exps.mut_ptr() + static_cast<int64_t>(slot) * he.up_eb,
                                   he.up + static_cast<int64_t>(e) * he.up_eb, he.up_eb, cudaMemcpyHostToDevice, cst),
                   "nh fill up");
        cuda_check(
            cudaMemcpyAsync(dm.down_exps.mut_ptr() + static_cast<int64_t>(slot) * he.down_eb,
                            he.down + static_cast<int64_t>(e) * he.down_eb, he.down_eb, cudaMemcpyHostToDevice, cst),
            "nh fill down");
        caches_[moe_idx].install(slot, e);
        stats_.fills += 1;
        stats_.upload_bytes += static_cast<double>(he.up_eb + he.down_eb);
    }
    cuda_check(cudaEventRecord(ev_fill_done_[moe_idx], cst), "nh rec fill");
}

void NhOffloadEngine::sync_copies() { copy_stream_.sync(); }

void NhOffloadEngine::evict_layers(int first, int count) {
    sync_copies();
    const int nm = static_cast<int>(caches_.size());
    for (int i = std::max(0, first); i < std::min(nm, first + count); ++i) caches_[i].invalidate_all();
}

void NhOffloadEngine::evict_tail_layers(int n_tail) {
    const int nm = static_cast<int>(caches_.size());
    evict_layers(std::max(0, nm - n_tail), n_tail);
}

}  // namespace tona::cuda
