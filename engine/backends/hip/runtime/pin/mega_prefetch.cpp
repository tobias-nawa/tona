// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CPU experts and prefetching: after the router message the CPU computes the experts the GPU does not, copies pinned
// experts of the next layer into VRAM ahead of time, and refills the cache.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <numeric>

#include "backends/hip/runtime/mega.h"
#include "backends/hip/runtime/mega_util.h"
#include "backends/hip/runtime/pin/expert_parts.h"
#include "base/env.h"
#include "base/nan_guard.h"
#include "cpu/experts/experts.h"

namespace tona::gpu {

namespace {

// TONA_CPU_COST_LOG=file (measuring mode): one line per call, wall-clock seconds, experts, elapsed us, estimate ratio
void log_cpu_cost(size_t n, double elapsed_us, double ratio) {
    static FILE* const f = [] {
        const char* path = env::text("TONA_CPU_COST_LOG");
        FILE* const fp = path ? std::fopen(path, "w") : nullptr;
        if (fp) std::setvbuf(fp, nullptr, _IOLBF, 0);
        return fp;
    }();
    if (!f) return;
    const double now = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    std::fprintf(f, "%.3f %zu %.1f %.2f\n", now, n, elapsed_us, ratio);
}
}  // namespace

void Mega::compute_cpu_experts(uint32_t l, int nb) {
    if (cpu_list_.empty()) return;
    const MoeWeights& S = moe_.moe_weights(l);
    const LayerCache& C = cache_[l];
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<cpu::ExpertW> E;
    int n_pinned = 0;
    // From the layer's tensors: the width in (the latent space for Bolt) and the expert width, and no gate part for an
    // ungated layer (the slot has up | down then)
    const TensorInfo* gate = S.gate_exps;
    const int64_t d = (int64_t)S.up_exps->dims[0], ff = (int64_t)S.up_exps->dims[1];
    const uint32_t t_gate = gate ? gate->type : 0;
    for (int e : cpu_list_) {
        const int j = pin_.empty() ? -1 : pin_[l].idx[e];
        if (j >= 0) {  // pinned: from there, it was dropped from the page cache
            n_pinned++;
            const uint8_t* b = pin_[l].host + j * C.slot_bytes;
            E.push_back({t_gate, S.up_exps->type, S.down_exps->type, gate ? b : nullptr, b + C.off_up, b + C.off_down});
        } else {
            E.push_back({t_gate, S.up_exps->type, S.down_exps->type,
                         gate ? gate->data + e * bytes_per_expert(gate) : nullptr,
                         S.up_exps->data + e * bytes_per_expert(S.up_exps),
                         S.down_exps->data + e * bytes_per_expert(S.down_exps)});
        }
    }
    // Measuring mode TONA_CPU_FAKE=1: do not compute the CPU experts (upper bound for faster CPU kernels; the output is
    // meaningless)
    static const bool fake_cpu = env::text("TONA_CPU_FAKE") != nullptr;
    if (!fake_cpu)
        cpu::experts_ffn_fix({E, d, ff, reinterpret_cast<const int8_t*>(cpu_io_),
                              reinterpret_cast<const cpu::Q8Meta*>(cpu_io_ + cpu_xm_off_), nb, cpu_w_.data()},
                             reinterpret_cast<int64_t*>(cpu_io_ + cpu_y_off_), *cpu_scratch_);
    const double dt = seconds_since<std::chrono::steady_clock>(t0);
    stats_.cpu_s += dt;
    // Experts that are read from the page cache would count their page faults as slowness of the CPU
    if (!fake_cpu && n_pinned == (int)E.size()) cpu_cost_.observe(n_pinned, dt * 1e6, nb);
    log_cpu_cost(E.size(), dt * 1e6, cpu_cost_.ratio());
}

namespace {

struct ProbeBufs {
    std::vector<int8_t> xq;
    std::vector<cpu::Q8Meta> xm;
    std::vector<float> w;
    std::vector<int64_t> y;
    bool warmed = false;

    double time_us(const std::vector<cpu::ExpertW>& E, int64_t d, int64_t ff, int nb, cpu::ExpertScratch& scratch) {
        const size_t n = E.size();
        const size_t nd = (size_t)nb * (size_t)d;
        if (xq.size() < nd) xq.assign(nd, 0);
        if (xm.size() < nd / 32) xm.assign(nd / 32, {0.01f, 0, 0});
        if (w.size() < (size_t)nb * n) w.assign((size_t)nb * n, 0.25f);
        if (y.size() < nd) y.assign(nd, 0);
        const cpu::FfnArgs args{E, d, ff, xq.data(), xm.data(), nb, w.data()};
        const auto t0 = std::chrono::steady_clock::now();
        cpu::experts_ffn_fix(args, y.data(), scratch);
        return seconds_since<std::chrono::steady_clock>(t0) * 1e6 / (double)n;
    }

    bool probe_layer(const MoeWeights& S, const LayerCache& C, const PinLayer& P, cpu::ExpertScratch& scratch,
                     std::pair<double, double>& out);
};

std::vector<cpu::ExpertW> pick_pinned_batch(const MoeWeights& S, const LayerCache& C, const PinLayer& P, size_t skip,
                                            size_t want) {
    std::vector<cpu::ExpertW> E;
    const TensorInfo* gate = S.gate_exps;
    const uint32_t t_gate = gate ? gate->type : 0;
    size_t seen = 0;
    for (size_t e = 0; e < P.idx.size() && E.size() < want; e++) {
        const int j = P.idx[e];
        if (j < 0) continue;
        if (seen++ < skip) continue;
        const uint8_t* b = P.host + (size_t)j * C.slot_bytes;
        E.push_back({t_gate, S.up_exps->type, S.down_exps->type, gate ? b : nullptr, b + C.off_up, b + C.off_down});
    }
    return E;
}

bool should_calibrate_cpu_cost() {
    if (env::text("TONA_CPU_US") || env::text("TONA_PLAN") || env::text("TONA_CPU_FAKE")) return false;
    const int64_t adapt = env::integer("TONA_CPU_ADAPT", 1);
    return adapt == 2 || (adapt != 0 && !backend::deterministic());
}

bool ProbeBufs::probe_layer(const MoeWeights& S, const LayerCache& C, const PinLayer& P, cpu::ExpertScratch& scratch,
                            std::pair<double, double>& out) {
    const int64_t d = (int64_t)S.up_exps->dims[0], ff = (int64_t)S.up_exps->dims[1];
    if (!warmed) {
        const auto Ew = pick_pinned_batch(S, C, P, 0, 4);
        if (!Ew.empty()) {
            time_us(Ew, d, ff, 1, scratch);
            time_us(Ew, d, ff, 4, scratch);
            warmed = true;
        }
    }
    auto E1 = pick_pinned_batch(S, C, P, 4, 4);
    if (E1.empty()) E1 = pick_pinned_batch(S, C, P, 0, 4);
    if (E1.empty()) return false;
    auto E4 = pick_pinned_batch(S, C, P, 8, 4);
    if (E4.empty()) E4 = E1;
    const double u1 = time_us(E1, d, ff, 1, scratch);
    const double u4 = time_us(E4, d, ff, 4, scratch);
    out = {u1, std::max(0.0, (u4 - u1) / 3.0)};
    return true;
}

}  // namespace

// Startup CPU expert probe across evenly spaced MoE layers using distinct pinned host experts per call (cold from RAM,
// no L3 cache reuse and no page faults) to replace the stale 60 us constant with this machine's real cost at nb = 1
// and per-token slope (Issues #176, #98).
void Mega::calibrate_cpu_cost() {
    if (!cpu_mode_ || fake_experts() || pin_.empty() || !cpu_scratch_ || !should_calibrate_cpu_cost()) return;
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t nl = h_.n_layer;
    constexpr int kSamples = 5;
    std::vector<double> u1s, slopes;
    ProbeBufs bufs;
    for (int s = 0; s < kSamples; s++) {
        const uint32_t l = (uint32_t)((size_t)s * nl / kSamples);
        if (l >= nl || !pin_[l].host) continue;
        std::pair<double, double> sample;
        if (bufs.probe_layer(moe_.moe_weights(l), cache_[l], pin_[l], *cpu_scratch_, sample))
            u1s.push_back(sample.first), slopes.push_back(sample.second);
    }
    if (u1s.empty()) return;
    std::sort(u1s.begin(), u1s.end());
    std::sort(slopes.begin(), slopes.end());
    c_cpu_us_ = std::clamp(u1s[u1s.size() / 2], 5.0, 500.0);
    const double per_tok = std::clamp(slopes[slopes.size() / 2], 0.0, 200.0);
    cpu_cost_ = backend::CpuCost(c_cpu_us_, true, per_tok);
    const double ms = seconds_since<std::chrono::steady_clock>(t0) * 1e3;
    std::fprintf(stderr,
                 "CPU expert calibration: %.1f us/expert (+%.1f us/extra token) across %zu layer(s) in %.1f ms "
                 "(TONA_CPU_US overrides)\n",
                 c_cpu_us_, per_tok, u1s.size(), ms);
}

// Refill while the GPU finishes the layer; entered in the next pass
void Mega::refill_cache(uint32_t l) {
    const MoeWeights& S = moe_.moe_weights(l);
    LayerCache& C = cache_[l];
    const ExpertParts P = expert_parts(S, C);
    const auto& parts = P.t;
    const auto& offs = P.off;
    C.fill_half ^= 1;
    uint8_t* dst = fill_ + l * fill_stride_ + C.fill_half * (fill_stride_ / 2 / C.slot_bytes) * C.slot_bytes;
    const auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < (int)fill_choice_.size(); i++)
        for (int k = 0; k < P.n; k++) {
            const int e = fill_choice_[i];
            const int j = pin_.empty() ? -1 : pin_[l].idx[e];
            const uint8_t* src =
                j >= 0 ? pin_[l].host + j * C.slot_bytes + offs[k] : parts[k]->data + e * bytes_per_expert(parts[k]);
            std::memcpy(dst + i * C.slot_bytes + offs[k], src, bytes_per_expert(parts[k]));
        }
    stats_.fill_s += seconds_since<std::chrono::steady_clock>(t0);
    stats_.upload_bytes += (double)fill_choice_.size() * C.slot_bytes;
    C.pending = fill_choice_;
}

void Mega::cpu_experts(uint32_t l, int nb) {
    const uint32_t want = (uint32_t)(seq_ + l + 1);
    compute_cpu_experts(l, nb);
    __atomic_store_n(&mbox_host_->cpu_done, want, __ATOMIC_RELEASE);
    // Candidates only now: before, the GPU waited for this computation (mailbox); it is needed only now
    prefetch_choose(l, nb);
    prefetch_issue(l);
    if (!fill_choice_.empty()) refill_cache(l);
}

// Wait for all copies (before prefill, reset, after an abort)
void Mega::prefetch_drain() {
    if (!pre_st_) return;
    HIPCHECK(hipStreamSynchronize(pre_st_));
    std::fill(pre_busy_.begin(), pre_busy_.end(), 0);
    for (auto& g : pre_got_) g.clear();
}

// TONA_PREFETCH_CHECK: compare the copies byte for byte with the RAM
void Mega::prefetch_check(uint32_t l) {
    const LayerCache& C = cache_[l];
    std::vector<uint8_t, PinnedAlloc<uint8_t>>& buf = pre_check_buf_;  // allocated at load time (hipHostMalloc blocks)
    for (int e : pre_got_[l]) {
        auto it = C.where.find(e);
        if (it == C.where.end()) continue;  // evicted again
        // Not hipMemcpy: it waits for the running Mega kernel, which waits for us (GPU hang 2026-10-24)
        HIPCHECK(hipMemcpyAsync(buf.data(), C.slots + (size_t)it->second.first * C.slot_bytes, C.slot_bytes,
                                hipMemcpyDeviceToHost, pre_st_));
        HIPCHECK(hipStreamSynchronize(pre_st_));
        if (std::memcmp(buf.data(), pin_[l].host + (size_t)pin_[l].idx[e] * C.slot_bytes, C.slot_bytes) != 0)
            throw std::runtime_error(std::format("prefetch: layer {} expert {} wrong in the slot", l, e));
        stats_.prefetch_checked++;
    }
}

void Mega::prefetch_settle(uint32_t l, const std::vector<int>& uni) {
    if (pre_busy_.empty() || !pre_busy_[l]) return;
    const auto t0 = std::chrono::steady_clock::now();
    HIPCHECK(hipEventSynchronize(pre_ev_[l]));
    const double waited = seconds_since<std::chrono::steady_clock>(t0);
    stats_.prefetch_wait_s += waited;
    stats_.prefetch_waits++;
    // Over 50 ms is a copy that waited for a kernel yield (100 ms of kernel time, seen complete after about 200 ms on
    // the Windows card of #1316), not for the PCIe transfer (a slot takes well under 1 ms)
    stats_.prefetch_slow_waits += waited > 0.05;
    pre_busy_[l] = 0;
    static const bool check = env::text("TONA_PREFETCH_CHECK") != nullptr;
    if (check) prefetch_check(l);
    for (int e : pre_got_[l]) stats_.prefetch_used += std::find(uni.begin(), uni.end(), e) != uni.end();
    pre_got_[l].clear();
}

// Per token the top 16 of the predicted router: votes and best logit per expert
void Mega::vote_predicted(int nb, std::vector<int>& cnt, std::vector<float>& best) const {
    // The GPU clamps the copy in the mailbox (op_host_wait); clean_one keeps the comparison valid for NaN anyway
    vote_predicted_rows(nb, 16, [&](int b) { return mrows_.pred_row(b); }, tona::nan::clean_one, cnt, best);
}

// Pinned in RAM, not in the cache and not already queued for a refill
bool Mega::is_prefetchable(uint32_t layer, int e) const {
    const LayerCache& N = cache_[layer];
    return !N.where.contains(e) && pin_[layer].idx[e] >= 0 &&
           std::find(N.pending.begin(), N.pending.end(), e) == N.pending.end();
}

// Candidates for layer l + 1: per token the top 16 of the predicted router, by the number of tokens, then logit
void Mega::prefetch_choose(uint32_t l, int nb) {
    pre_cand_.clear();
    if (prefetch_n_ <= 0 || l + 1 >= h_.n_layer || pin_.empty()) return;
    const int E = (int)experts_.experts(l + 1);
    std::vector<int> cnt(E, 0);
    std::vector<float> best(E, -INFINITY);
    vote_predicted(nb, cnt, best);
    const LayerCache& N = cache_[l + 1];
    // Predicted ones already in the cache: prefetching must not evict them (TONA_PRE_KEEP=0: it may)
    static const bool keep_on = env::integer("TONA_PRE_KEEP", 1) != 0;
    pre_keep_.clear();
    for (int e = 0; e < E && keep_on; e++)
        if (cnt[e] && N.where.contains(e)) pre_keep_.insert(e);
    for (int e = 0; e < E; e++)
        if (cnt[e] && is_prefetchable(l + 1, e)) pre_cand_.push_back(e);
    std::sort(pre_cand_.begin(), pre_cand_.end(),
              [&](int a, int c) { return cnt[a] > cnt[c] || (cnt[a] == cnt[c] && best[a] > best[c]); });
    if ((int)pre_cand_.size() > prefetch_n_) pre_cand_.resize(prefetch_n_);
}

// Copies of the candidates into slots of l + 1 (free or at the end of the LRU list); layer l + 1 runs only after the
// next router, the GPU does not read its slots now
void Mega::prefetch_issue(uint32_t l) {
    if (pre_cand_.empty() || !pre_st_) return;
    const uint32_t n = l + 1;
    LayerCache& N = cache_[n];
    // Prefetched ones go to the back of the LRU list: a good half is never needed and leaves first instead of
    // evicting useful ones (server decode rust +3 %, research/measurements/2026-10-24-misses); TONA_PRE_BACK=0 to the
    // front. Choose the slots first so that no prefetched expert evicts another of the same round
    static const bool back = env::integer("TONA_PRE_BACK", 1) != 0;
    std::vector<int> slots;
    for (size_t i = 0; i < pre_cand_.size(); i++) {
        const int s = N.take_slot(&pre_keep_);
        if (s < 0) {
            pre_cand_.resize(i);
            break;
        }
        slots.push_back(s);
    }
    for (size_t i = 0; i < pre_cand_.size(); i++) {
        const int e = pre_cand_[i], slot = slots[i];
        elastic_.require_live(N, (int)n, slot);
        // Enqueue first, then register: if the copy fails, where must not claim an expert in an empty slot
        if (hipMemcpyAsync(N.slots + (size_t)slot * N.slot_bytes, pin_[n].host + (size_t)pin_[n].idx[e] * N.slot_bytes,
                           N.slot_bytes, hipMemcpyHostToDevice, pre_st_) != hipSuccess) {
            for (size_t k = i; k < slots.size(); k++) N.free_slots.push_back(slots[k]);
            pre_cand_.clear();
            throw std::runtime_error("gpu::Mega: prefetching failed");
        }
        if (back)
            N.add_back(e, slot);
        else
            N.add_front(e, slot);
        pre_got_[n].push_back(e);
    }
    HIPCHECK(hipEventRecord(pre_ev_[n], pre_st_));
    pre_busy_[n] = 1;
    stats_.prefetched += (int64_t)pre_cand_.size();
    stats_.upload_bytes += (double)pre_cand_.size() * N.slot_bytes;
    pre_cand_.clear();
}

// TONA_PREDICT_STATS: top 32 experts of layer l + 1 from its router on the x the CPU received for layer l
void Mega::predict_next(uint32_t l, int nb) {
    const int E = (int)experts_.experts(l + 1), d = (int)h_.d;
    if (router_f_.empty()) router_f_.resize(h_.n_layer);
    auto& W = router_f_[l + 1];
    if (W.empty()) {
        const TensorInfo& t = *moe_.moe_weights(l + 1).router;
        W.resize((size_t)E * d);
        for (int e = 0; e < E; e++)
            dequantize_row(t.type, t.data + (size_t)e * type_row_bytes(t.type, d), W.data() + (size_t)e * d, d);
    }
    const int8_t* q = reinterpret_cast<const int8_t*>(cpu_io_);
    const auto* meta = reinterpret_cast<const cpu::Q8Meta*>(cpu_io_ + cpu_xm_off_);
    pred_.assign(nb, {});
    std::vector<float> x(d), lg(E);
    for (int b = 0; b < nb; b++) {
        for (int i = 0; i < d; i++) x[i] = q[(size_t)b * d + i] * meta[((size_t)b * d + i) / 32].d;
        for (int e = 0; e < E; e++) {
            const float* w = W.data() + (size_t)e * d;
            float s = 0;
            for (int i = 0; i < d; i++) s += w[i] * x[i];
            lg[e] = s;
        }
        tona::nan::report("predicted router logits", tona::nan::clean(lg.data(), lg.size()),
                          std::format("layer {}", l + 1));
        auto& p = pred_[b];
        p.resize(E);
        std::iota(p.begin(), p.end(), 0);
        const int top = clamp_topk(32, p.size());
        std::partial_sort(p.begin(), p.begin() + top, p.end(), [&](int a, int c) { return lg[a] > lg[c]; });
        p.resize(top);
    }
    pred_layer_ = l + 1;
}

}  // namespace tona::gpu
