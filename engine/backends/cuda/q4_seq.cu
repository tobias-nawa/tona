#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "backends/cuda/attn_calib.h"
#include "backends/cuda/kernels/attn.h"
#include "backends/cuda/miss_promote.h"
#include "backends/cuda/offload_split.h"
#include "backends/cuda/q4_seq.h"
#include "backends/cuda/route_trace.h"
#include "base/env.h"
#include "core/memory/snap_layout.h"
#include "gguf/quant.h"
#include "models/qwen4exp/ple.h"

namespace tona::cuda {
namespace {

using Clock = std::chrono::steady_clock;

DevBuf q4_alloc(size_t bytes, size_t& total) {
    DevBuf b(bytes);
    total += bytes;
    return b;
}

Q4Recurrent alloc_q4_recurrent(const Q4SeqLayout& l) {
    Q4Recurrent r;
    r.blob.alloc(l.recurrent);
    r.dn_state.resize(l.n_dn, nullptr);
    r.dn_conv.resize(l.n_dn, nullptr);
    r.idx_raw.resize(l.n_qsa, nullptr);
    uint8_t* p = r.blob.as<uint8_t>();
    for (uint32_t i = 0; i < l.n_dn; ++i) {
        r.dn_state[i] = reinterpret_cast<float*>(p);
        p += l.dn_state_one;
        r.dn_conv[i] = reinterpret_cast<float*>(p);
        p += l.dn_conv_one;
    }
    r.ple_hist = reinterpret_cast<float*>(p);
    p += l.ple_hist_bytes;
    for (uint32_t i = 0; i < l.n_qsa; ++i) {
        r.idx_raw[i] = reinterpret_cast<float*>(p);
        p += l.idx_raw_one;
    }
    return r;
}

void q4_choose_fills(LruCache& cache, int fill_k, const std::vector<int>& cpu_exps, std::vector<uint8_t>& pinned_mask,
                     LayerWorkPlan& plan) {
    const int n_fill = std::min(fill_k, static_cast<int>(cpu_exps.size()));
    for (int i = 0; i < n_fill; ++i) {
        const int v = cache.pick_victim(pinned_mask);
        if (v < 0) break;
        const int old_e = cache.slot_expert(v);
        if (old_e >= 0) pinned_mask[old_e] = 1;
        plan.fill_exps.push_back(cpu_exps[i]);
        plan.fill_slots.push_back(v);
    }
}

void q4_fill_cpu_w(const int* ids, const float* ew, const std::vector<int>& miss_pos, int nb, int nu,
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

void alloc_q4_scratch_moe(Q4Scratch& sc, const Hparams& h, const Q4ScratchCfg& cfg) {
    size_t& tot = sc.total_bytes;
    const size_t B = backend::BMAX;
    const size_t d = h.d;
    sc.router = q4_alloc(B * static_cast<size_t>(cfg.max_exp) * sizeof(float), tot);
    sc.exp_ids = q4_alloc(B * static_cast<size_t>(cfg.max_used) * sizeof(int), tot);
    sc.exp_w = q4_alloc(B * static_cast<size_t>(cfg.max_used) * sizeof(float), tot);
    sc.exp_g = q4_alloc(B * static_cast<size_t>(cfg.max_used) * h.expert_ff * sizeof(float), tot);
    sc.exp_u = q4_alloc(B * static_cast<size_t>(cfg.max_used) * h.expert_ff * sizeof(float), tot);
    sc.exp_act = q4_alloc(B * static_cast<size_t>(cfg.max_used) * h.expert_ff * sizeof(float), tot);
    sc.exp_down = q4_alloc(B * static_cast<size_t>(cfg.max_used) * d * sizeof(float), tot);
    // Quantized expert activations: apart from xq, which the gate and up kernels of a later work range still read
    sc.exp_aq = q4_alloc(std::max<size_t>(32, B * cfg.max_used * h.expert_ff), tot);
    sc.exp_am = q4_alloc(std::max<size_t>(1, (B * cfg.max_used * h.expert_ff) / 32) * cfg.meta_bytes, tot);
    sc.sh_g = q4_alloc(B * h.shexp_ff * sizeof(float), tot);
    sc.sh_u = q4_alloc(B * h.shexp_ff * sizeof(float), tot);
    sc.sh_act = q4_alloc(B * h.shexp_ff * sizeof(float), tot);
    sc.sh_xq = q4_alloc(std::max<size_t>(32, B * h.shexp_ff), tot);
    sc.sh_xmeta = q4_alloc(std::max<size_t>(1, (B * h.shexp_ff) / 32) * cfg.meta_bytes, tot);
    sc.sh_down = q4_alloc(B * d * sizeof(float), tot);
    sc.logits = q4_alloc(B * h.vocab * sizeof(float), tot);
}

}  // namespace

Q4Scratch alloc_q4_scratch(const Hparams& h, const Q4ScratchCfg& cfg, cudaStream_t st) {
    Q4Scratch sc;
    calibrate_qsa_splits(h.n_head, h.n_head_kv, h.head_dim, h.idx_block, h.idx_top_k, h.idx_top_k + h.idx_block);
    size_t& tot = sc.total_bytes;
    const size_t B = backend::BMAX;
    const size_t d = h.d;
    const size_t hcd = static_cast<size_t>(h.n_hc) * d;
    const size_t kd = h.dn_k_dim();
    const size_t vd = h.dn_v_dim();
    const size_t ch = 2 * kd + vd;
    const size_t aq = static_cast<size_t>(h.n_head) * h.head_dim;
    const size_t akv = static_cast<size_t>(h.n_head_kv) * h.head_dim;
    const size_t max_q = std::max(
        {B * hcd, B * vd, B * aq, B * static_cast<size_t>(cfg.max_used) * h.expert_ff, B * h.shexp_ff, B * h.hc_rank});

    sc.step = q4_alloc(cfg.step_bytes, tot);
    sc.nan_rows = q4_alloc(sizeof(int), tot);
    sc.nan_rows.zero(st);
    sc.emb = q4_alloc(B * d * sizeof(float), tot);
    sc.ple_emb = q4_alloc(B * d * sizeof(float), tot);
    sc.R = q4_alloc(B * hcd * sizeof(float), tot);
    sc.xn = q4_alloc(B * hcd * sizeof(float), tot);
    sc.hc_lo = q4_alloc(B * h.hc_rank * sizeof(float), tot);
    sc.hc_gate = q4_alloc(B * hcd * sizeof(float), tot);
    sc.mixed = q4_alloc(B * d * sizeof(float), tot);
    sc.inject = q4_alloc(B * h.n_hc * sizeof(float), tot);
    sc.y = q4_alloc(B * d * sizeof(float), tot);
    sc.xq = q4_alloc(std::max<size_t>(32, max_q), tot);
    sc.xmeta = q4_alloc(std::max<size_t>(1, max_q / 32) * cfg.meta_bytes, tot);

    sc.ple_key = q4_alloc(B * hcd * sizeof(float), tot);
    sc.ple_val = q4_alloc(B * d * sizeof(float), tot);
    sc.ple_gated = q4_alloc(B * hcd * sizeof(float), tot);
    sc.ple_normed = q4_alloc(B * hcd * sizeof(float), tot);

    sc.qkv = q4_alloc(B * ch * sizeof(float), tot);
    sc.conv = q4_alloc(B * ch * sizeof(float), tot);
    sc.dn_q = q4_alloc(B * kd * sizeof(float), tot);
    sc.dn_k = q4_alloc(B * kd * sizeof(float), tot);
    sc.dn_v = q4_alloc(B * vd * sizeof(float), tot);
    sc.dn_z = q4_alloc(B * vd * sizeof(float), tot);
    sc.dn_beta = q4_alloc(B * h.dn_v_heads * sizeof(float), tot);
    sc.dn_alpha = q4_alloc(B * h.dn_v_heads * sizeof(float), tot);
    sc.dn_out = q4_alloc(B * vd * sizeof(float), tot);

    sc.qfull = q4_alloc(B * 2 * aq * sizeof(float), tot);
    sc.q = q4_alloc(B * aq * sizeof(float), tot);
    sc.gate = q4_alloc(B * aq * sizeof(float), tot);
    sc.k = q4_alloc(B * akv * sizeof(float), tot);
    sc.v = q4_alloc(B * akv * sizeof(float), tot);
    sc.attn_out = q4_alloc(B * aq * sizeof(float), tot);
    sc.part_o = q4_alloc(B * h.n_head * kern::attn_splits() * h.head_dim * sizeof(float), tot);
    sc.part_ml = q4_alloc(B * h.n_head * kern::attn_splits() * 2 * sizeof(float), tot);

    sc.score_stride = static_cast<int>(std::max<int64_t>(1, cfg.max_ctx) / std::max<uint32_t>(1, h.idx_block) + 1);
    sc.max_cells = static_cast<int>(h.idx_top_k + h.idx_block);
    sc.idx_k_raw = q4_alloc(B * h.idx_dim * sizeof(float), tot);
    sc.idx_q = q4_alloc(B * h.idx_heads * h.idx_dim * sizeof(float), tot);
    sc.idx_scores = q4_alloc(B * static_cast<size_t>(sc.score_stride) * sizeof(float), tot);
    sc.idx_cells = q4_alloc(B * static_cast<size_t>(sc.max_cells) * sizeof(int32_t), tot);
    sc.idx_ncells = q4_alloc(B * sizeof(int32_t), tot);
    alloc_q4_scratch_moe(sc, h, cfg);
    return sc;
}

Q4SeqState make_q4_seq(const Hparams& h, const Q4SeqLayout& l, int64_t max_ctx, cudaStream_t st) {
    Q4SeqState s;
    s.live = alloc_q4_recurrent(l);
    s.backup = alloc_q4_recurrent(l);
    s.saved = alloc_q4_recurrent(l);
    s.kv_k.resize(l.n_qsa);
    s.kv_v.resize(l.n_qsa);
    s.idx_pool.resize(l.n_qsa);
    const size_t kv_bytes = static_cast<size_t>(max_ctx) * l.kv_half_one;
    const size_t pool_bytes =
        static_cast<size_t>(max_ctx / std::max<uint32_t>(1, h.idx_block) + 1) * h.idx_dim * sizeof(float);
    for (uint32_t i = 0; i < l.n_qsa; ++i) {
        s.kv_k[i].alloc(kv_bytes);
        s.kv_v[i].alloc(kv_bytes);
        s.idx_pool[i].alloc(pool_bytes);
    }
    clear_q4_seq(s, st);
    return s;
}

void clear_q4_seq(Q4SeqState& s, cudaStream_t st) {
    s.live.blob.zero(st);
    s.backup.blob.zero(st);
    s.saved.blob.zero(st);
    s.pos = 0;
    s.tokens.clear();
    s.has_saved = false;
    s.snap_pos = 0;
    s.snap_tokens.clear();
    s.pending_nb = 0;
}

void copy_q4_recurrent(const Q4Recurrent& from, Q4Recurrent& to, cudaStream_t st) {
    if (from.blob.bytes() == 0) return;
    cuda_check(cudaMemcpyAsync(to.blob.raw(), from.blob.raw(), from.blob.bytes(), cudaMemcpyDeviceToDevice, st),
               "q4 copy_recurrent");
}

void stash_q4_seq(const Q4SeqState& s, const Hparams& h, const Q4SeqLayout& l, backend::HostSnap& out,
                  cudaStream_t st) {
    if (!s.has_saved) throw std::runtime_error("CUDA q4 stash: no save_state() active");
    out.pos = s.snap_pos;
    out.tokens = s.snap_tokens;
    out.commit = 0;
    out.parity = 0;
    out.dring.clear();
    out.state.resize(l.recurrent);
    if (l.recurrent > 0) {
        cuda_check(cudaMemcpyAsync(out.state.data(), s.saved.blob.raw(), l.recurrent, cudaMemcpyDeviceToHost, st),
                   "q4 stash state");
    }
    const size_t kv_one = static_cast<size_t>(s.snap_pos) * l.kv_half_one;
    out.kv.resize(static_cast<size_t>(l.n_qsa) * 2 * kv_one);
    uint8_t* kv_dst = out.kv.data();
    const size_t pool_one = backend::snap_pool_bytes(s.snap_pos, h.idx_block, h.idx_dim);
    out.pool.resize(static_cast<size_t>(l.n_qsa) * pool_one);
    uint8_t* p_dst = out.pool.data();
    for (uint32_t i = 0; i < l.n_qsa; ++i) {
        if (kv_one > 0) {
            cuda_check(cudaMemcpyAsync(kv_dst, s.kv_k[i].raw(), kv_one, cudaMemcpyDeviceToHost, st), "q4 stash k");
            kv_dst += kv_one;
            cuda_check(cudaMemcpyAsync(kv_dst, s.kv_v[i].raw(), kv_one, cudaMemcpyDeviceToHost, st), "q4 stash v");
            kv_dst += kv_one;
        }
        if (pool_one > 0) {
            cuda_check(cudaMemcpyAsync(p_dst, s.idx_pool[i].raw(), pool_one, cudaMemcpyDeviceToHost, st),
                       "q4 stash pool");
            p_dst += pool_one;
        }
    }
    cuda_check(cudaStreamSynchronize(st), "q4 stash sync");
}

bool snap_fits_q4_seq(const Hparams& h, const Q4SeqLayout& l, const backend::HostSnap& in, int64_t max_ctx) {
    if (!backend::snap_pos_ok(in, max_ctx)) return false;
    if (in.state.size() != l.recurrent) return false;
    const size_t kv_tot = static_cast<size_t>(in.pos) * l.kv_row();
    const size_t pool_tot = static_cast<size_t>(l.n_qsa) * backend::snap_pool_bytes(in.pos, h.idx_block, h.idx_dim);
    return backend::snap_kv_pool_ok(in, kv_tot, pool_tot) && in.dring.empty();
}

void unstash_q4_seq(Q4SeqState& s, const Hparams& h, const Q4SeqLayout& l, const backend::HostSnap& in, int64_t max_ctx,
                    cudaStream_t st) {
    if (!snap_fits_q4_seq(h, l, in, max_ctx)) throw std::runtime_error("CUDA q4 unstash: snapshot mismatch");
    if (l.recurrent > 0) {
        cuda_check(cudaMemcpyAsync(s.saved.blob.raw(), in.state.data(), l.recurrent, cudaMemcpyHostToDevice, st),
                   "q4 unstash state");
        copy_q4_recurrent(s.saved, s.live, st);
    }
    const size_t kv_one = static_cast<size_t>(in.pos) * l.kv_half_one;
    const uint8_t* kv_src = in.kv.data();
    const size_t pool_one = backend::snap_pool_bytes(in.pos, h.idx_block, h.idx_dim);
    const uint8_t* p_src = in.pool.data();
    for (uint32_t i = 0; i < l.n_qsa; ++i) {
        if (kv_one > 0) {
            cuda_check(cudaMemcpyAsync(s.kv_k[i].raw(), kv_src, kv_one, cudaMemcpyHostToDevice, st), "q4 unstash k");
            kv_src += kv_one;
            cuda_check(cudaMemcpyAsync(s.kv_v[i].raw(), kv_src, kv_one, cudaMemcpyHostToDevice, st), "q4 unstash v");
            kv_src += kv_one;
        }
        if (pool_one > 0) {
            cuda_check(cudaMemcpyAsync(s.idx_pool[i].raw(), p_src, pool_one, cudaMemcpyHostToDevice, st),
                       "q4 unstash pool");
            p_src += pool_one;
        }
    }
    cuda_check(cudaStreamSynchronize(st), "q4 unstash sync");
    s.pos = in.pos;
    s.tokens = in.tokens;
    s.has_saved = true;
    s.snap_pos = in.pos;
    s.snap_tokens = in.tokens;
    s.pending_nb = 0;
}

void fill_ple_host(const Qwen4ExpModel& m, const std::vector<int32_t>& prefix, const int32_t* tokens, int n,
                   float* out) {
    const Hparams& h = m.hp();
    const TensorInfo& tbl = *m.ple_embd();
    const size_t keep = std::min<size_t>(prefix.size(), h.ple_ngram);
    std::vector<int32_t> seq(keep + static_cast<size_t>(n));
    if (keep > 0) std::memcpy(seq.data(), prefix.data() + (prefix.size() - keep), keep * sizeof(int32_t));
    std::memcpy(seq.data() + keep, tokens, static_cast<size_t>(n) * sizeof(int32_t));

    const int64_t d = static_cast<int64_t>(h.d);
    const int64_t pdim = static_cast<int64_t>(h.ple_dim);
    const uint32_t nheads = h.ple_heads;
    for (int i = 0; i < n; ++i) {
        int64_t rows[32];
        ple::rows_at(h, seq.data(), static_cast<int64_t>(keep) + i, rows);
        float* dst = out + static_cast<int64_t>(i) * d;
        for (uint32_t hh = 0; hh < nheads; ++hh) {
            dequantize_rows(tbl.type, tbl.data, rows[hh], 1, pdim, dst + static_cast<int64_t>(hh) * pdim);
        }
    }
}

Q4OffloadEngine::Q4OffloadEngine(const Q4Weights& w, const Hparams& h) : w_(w), h_(h) {
    fill_k_ = static_cast<int>(std::clamp<int64_t>(env::integer("TONA_CUDA_FILL_K", 2), 0, 8));
    // Pinned experts: every miss crosses PCIe into a slot and the GPU computes it, instead of the CPU (Bolt:
    // research/measurements/2026-11-29-cuda-5060ti-bolt-dflash.md); TONA_CUDA_CPU_KEEP=-1 keeps the CPU path
    cpu_keep_ = static_cast<int>(env::integer("TONA_CUDA_CPU_KEEP", w_.experts_pinned() ? kKeepAuto : -1));
    cuda_check(cudaEventCreateWithFlags(&ev_route_, cudaEventDisableTiming), "q4 ev_route");
    ev_moe_done_.resize(h_.n_layer, nullptr);
    ev_fill_done_.resize(h_.n_layer, nullptr);
    caches_.reserve(h_.n_layer);
    for (uint32_t l = 0; l < h_.n_layer; ++l) {
        cuda_check(cudaEventCreateWithFlags(&ev_moe_done_[l], cudaEventDisableTiming), "q4 ev_moe");
        cuda_check(cudaEventCreateWithFlags(&ev_fill_done_[l], cudaEventDisableTiming), "q4 ev_fill");
        caches_.emplace_back(static_cast<int>(h_.n_expert), w_.slots_per_layer());
    }
    const size_t B = backend::BMAX;
    work_cap_ = B * h_.n_expert_used;
    h_exp_ids_.alloc(work_cap_ * sizeof(int));
    h_exp_w_.alloc(work_cap_ * sizeof(float));
    h_xq_.alloc(B * h_.d);
    h_xmeta_.alloc(B * (h_.d / 32) * sizeof(cpu::Q8Meta));
    h_work_.alloc(3 * work_cap_ * sizeof(int));
    h_cpu_fix_.alloc(B * h_.d * sizeof(int64_t));
    la_.init(B, h_.n_expert);
    pf_max_ = static_cast<int>(env::integer("TONA_CUDA_PREFETCH", kPrefetchCoder));
    if (env::integer("TONA_CUDA_PREFETCH_GATE", 1) == 0) pf_gate_.disable();
    pf_rank_ = static_cast<int>(env::integer("TONA_CUDA_PREFETCH_RANK", 8));
    pf_mask_.assign(h_.n_expert, 0);
    pf_seen_.assign(h_.n_expert, 0);
    d_work_.alloc(3 * work_cap_ * sizeof(int));
    d_cpu_fix_.alloc(B * h_.d * sizeof(int64_t));
    dev_bytes_ = d_work_.bytes() + d_cpu_fix_.bytes();
    pinned_mask_.assign(h_.n_expert, 0);
    miss_pos_.assign(h_.n_expert, -1);
    promoter_.init(h_.n_expert);
    if (cpu_keep_ == kKeepAuto) calibrate_share();
}

Q4OffloadEngine::~Q4OffloadEngine() {
    (void)cudaStreamSynchronize(copy_stream_.get());
    if (ev_route_) cudaEventDestroy(ev_route_);
    for (cudaEvent_t e : ev_moe_done_)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : ev_fill_done_)
        if (e) cudaEventDestroy(e);
}

void Q4OffloadEngine::copy_route_d2h(const int* d_exp_ids, const float* d_exp_w, const int8_t* d_xq,
                                     const void* d_xmeta, int nb, cudaStream_t compute_st) {
    const size_t nu = static_cast<size_t>(nb) * h_.n_expert_used;
    cuda_check(cudaMemcpyAsync(h_exp_ids_.as<int>(), d_exp_ids, nu * sizeof(int), cudaMemcpyDeviceToHost, compute_st),
               "q4 d2h ids");
    cuda_check(cudaMemcpyAsync(h_exp_w_.as<float>(), d_exp_w, nu * sizeof(float), cudaMemcpyDeviceToHost, compute_st),
               "q4 d2h w");
    cuda_check(
        cudaMemcpyAsync(h_xq_.as<int8_t>(), d_xq, static_cast<size_t>(nb) * h_.d, cudaMemcpyDeviceToHost, compute_st),
        "q4 d2h xq");
    cuda_check(cudaMemcpyAsync(h_xmeta_.as<cpu::Q8Meta>(), d_xmeta,
                               static_cast<size_t>(nb) * (h_.d / 32) * sizeof(cpu::Q8Meta), cudaMemcpyDeviceToHost,
                               compute_st),
               "q4 d2h xmeta");
    cuda_check(cudaEventRecord(ev_route_, compute_st), "q4 ev_route");
}

void Q4OffloadEngine::plan_layer(uint32_t l, int nb, LayerWorkPlan& plan, cudaStream_t compute_st) {
    route_wait_.measure([&] { cuda_check(cudaEventSynchronize(ev_route_), "q4 sync ev_route"); });
    pf_gate_.tick(l, nb, steady_ms());
    const int nu = static_cast<int>(h_.n_expert_used);
    const int* ids = h_exp_ids_.as<int>();
    const float* ew = h_exp_w_.as<float>();
    int* tmap = h_work_.as<int>();
    int* g_slots = tmap + work_cap_;
    int* g_xidx = tmap + 2 * work_cap_;
    LruCache& cache = caches_[l];
    trace_route(l, nb, nu, ids, cache, la_.candidates(l, nb));
    la_.observe(l, nb, nu, ids, cache);

    std::fill(pinned_mask_.begin(), pinned_mask_.end(), 0);
    std::fill(miss_pos_.begin(), miss_pos_.end(), -1);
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
    mark_hit_work(plan, compute_st, ev_fill_done_[l]);
    const int n_miss = static_cast<int>(plan.cpu_exps.size());
    price_.plan();
    int keep = choose_keep(cpu_keep_, live_share(), n_miss, tokens_per_miss(stats_.misses - miss0, n_miss), nb);
    if (cpu_keep_ == kKeepAuto && keep == 0 && n_miss > 0 && price_.probe_due()) {
        keep = 1;
        price_.probed();
    }  // measure the CPU again
    if (keep >= 0 && n_miss > keep) promote_misses(l, nb, nu, keep, plan);
    q4_fill_cpu_w(ids, ew, miss_pos_, nb, nu, plan);
    stats_.cpu_experts += plan.n_cpu_exps;
    const int eff_fill_k = cache.has_empty() ? std::max(fill_k_, 8) : fill_k_;
    q4_choose_fills(cache, eff_fill_k, plan.cpu_exps, pinned_mask_, plan);
    prefetch_next(l, nb);
    cuda_check(cudaMemcpyAsync(d_work_.raw(), h_work_.as<int>(), 3 * work_cap_ * sizeof(int), cudaMemcpyHostToDevice,
                               compute_st),
               "q4 h2d work");
}

void Q4OffloadEngine::wait_promoted(uint32_t l, cudaStream_t compute_st) { wait_fill(compute_st, ev_fill_done_[l]); }

void Q4OffloadEngine::run_cpu_misses(uint32_t l, int nb, const LayerWorkPlan& plan) {
    if (plan.n_cpu_exps == 0) return;
    const auto t0 = Clock::now();
    const HostLayerExps& he = w_.layers()[l].host_exps;
    cpu_ew_.resize(plan.n_cpu_exps);
    for (int i = 0; i < plan.n_cpu_exps; ++i) {
        const int e = plan.cpu_exps[i];
        cpu_ew_[i] = {he.t_gate,
                      he.t_up,
                      he.t_down,
                      he.gate + static_cast<int64_t>(e) * he.gate_eb,
                      he.up + static_cast<int64_t>(e) * he.up_eb,
                      he.down + static_cast<int64_t>(e) * he.down_eb};
    }
    const cpu::FfnArgs args{cpu_ew_,
                            static_cast<int64_t>(h_.d),
                            static_cast<int64_t>(h_.expert_ff),
                            h_xq_.as<int8_t>(),
                            h_xmeta_.as<cpu::Q8Meta>(),
                            nb,
                            plan.cpu_w.data()};
    cpu::experts_ffn_fix(args, h_cpu_fix_.as<int64_t>(), cpu_scratch_);
    stats_.cpu_s += std::chrono::duration<double>(Clock::now() - t0).count();
    price_.observe(1000.0 * std::chrono::duration<double>(Clock::now() - t0).count(),
                   base_share().cpu_call(plan.n_cpu_exps, tokens_per_miss(pairs_of(plan.cpu_w), plan.n_cpu_exps), nb));
}

void Q4OffloadEngine::finish_layer(uint32_t l, int nb, const LayerWorkPlan& plan, cudaStream_t compute_st) {
    cuda_check(cudaEventRecord(ev_moe_done_[l], compute_st), "q4 ev_moe");
    if (plan.n_cpu_exps > 0) {
        const size_t bytes = static_cast<size_t>(nb) * h_.d * sizeof(int64_t);
        cuda_check(
            cudaMemcpyAsync(d_cpu_fix_.raw(), h_cpu_fix_.as<int64_t>(), bytes, cudaMemcpyHostToDevice, compute_st),
            "q4 h2d fix");
    }
    if (plan.fill_exps.empty()) return;
    cudaStream_t cst = copy_stream_.get();
    cuda_check(cudaStreamWaitEvent(cst, ev_moe_done_[l], 0), "q4 copy wait");
    const DevMoe& dm = w_.layers()[l].moe;
    const HostLayerExps& he = w_.layers()[l].host_exps;
    for (size_t i = 0; i < plan.fill_exps.size(); ++i) {
        const int e = plan.fill_exps[i];
        const int slot = plan.fill_slots[i];
        cuda_check(
            cudaMemcpyAsync(dm.gate_exps.mut_ptr() + static_cast<int64_t>(slot) * he.gate_eb,
                            he.gate + static_cast<int64_t>(e) * he.gate_eb, he.gate_eb, cudaMemcpyHostToDevice, cst),
            "q4 fill g");
        cuda_check(cudaMemcpyAsync(dm.up_exps.mut_ptr() + static_cast<int64_t>(slot) * he.up_eb,
                                   he.up + static_cast<int64_t>(e) * he.up_eb, he.up_eb, cudaMemcpyHostToDevice, cst),
                   "q4 fill u");
        cuda_check(
            cudaMemcpyAsync(dm.down_exps.mut_ptr() + static_cast<int64_t>(slot) * he.down_eb,
                            he.down + static_cast<int64_t>(e) * he.down_eb, he.down_eb, cudaMemcpyHostToDevice, cst),
            "q4 fill d");
        caches_[l].install(slot, e);
        stats_.fills += 1;
        stats_.upload_bytes += static_cast<double>(he.gate_eb + he.up_eb + he.down_eb);
    }
    cuda_check(cudaEventRecord(ev_fill_done_[l], cst), "q4 ev_fill");
}

void Q4OffloadEngine::sync_copies() { copy_stream_.sync(); }

void Q4OffloadEngine::evict_tail_layers(int n_tail) {
    sync_copies();
    const int nl = static_cast<int>(caches_.size());
    const int first = std::max(0, nl - n_tail);
    for (int l = first; l < nl; ++l) caches_[l].invalidate_all();
}

}  // namespace tona::cuda
