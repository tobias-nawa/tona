// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Mid-group layer-boundary and group-boundary yielding for layered prefill (#205): saves the live residual (and tapped
// drafter features) to host memory, returns the borrowed expert slots so other conversations can decode, and re-borrows
// and resumes cleanly at layer l + 1 without shrinking the chunk size.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <utility>

#include "backends/hip/kernels/prefill_run.h"
#include "backends/hip/runtime/mega_util.h"
#include "base/env.h"
#include "base/progress.h"

namespace tona::gpu {

namespace {

double pf_now_ms(const backend::PrefillYield& y) {
    if (y.clock_ms) return y.clock_ms();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

// Saves Mega's per-prefill host state and clears pf_yield_ across a yield callback so a short request admitted at the
// yield boundary cannot recursively yield or clobber slot/progress bookkeeping.
struct PrefillRun::YieldScope {
    Mega& m;
    int slot;
    int64_t prog_base;
    int last_chunk, last_group;
    const backend::ImageRows* image_rows;
    backend::PrefillYield yield;
    bool restored = false;

    explicit YieldScope(Mega& mega)
        : m(mega),
          slot(mega.cur_slot_),
          prog_base(mega.pf_prog_base_),
          last_chunk(mega.pf_last_chunk_),
          last_group(mega.pf_last_group_),
          image_rows(mega.image_rows_),
          yield(std::exchange(mega.pf_yield_, {})) {}

    void restore() {
        m.use_slot(slot);
        m.pf_prog_base_ = prog_base;
        m.pf_last_chunk_ = last_chunk;
        m.pf_last_group_ = last_group;
        m.image_rows_ = image_rows;
        m.pf_yield_ = std::move(yield);
        m.pf_pass_ = 0;
        restored = true;
    }

    ~YieldScope() {
        if (restored) return;
        try {
            restore();
        } catch (...) {
            m.pf_yield_ = std::move(yield);
            m.image_rows_ = image_rows;
        }
    }
};

bool Mega::supports_prefill_layer_yield() const {
    return pf_chunk_ > 0 && tona::env::integer("TONA_PF_LAYER_YIELD", 1) != 0;
}

double Mega::prefill_pause_ms() const { return backend::kPrefillPauseMs; }

PrefillRun::YieldBackup::~YieldBackup() {
    if (pinned) (void)hipHostFree(pinned);
}

uint8_t* PrefillRun::YieldBackup::ensure(size_t bytes, bool& is_pinned) {
    if (bytes == 0) {
        is_pinned = false;
        return nullptr;
    }
    if (pinned && pinned_cap >= bytes) {
        is_pinned = true;
        return pinned;
    }
    if (pinned) {
        (void)hipHostFree(pinned);
        pinned = nullptr;
        pinned_cap = 0;
    }
    // Non-coherent pinned RAM transfers at full PCIe DMA speed without zero-filling; fall back to uninitialized
    // pageable RAM when pinned memory is tight on small-RAM systems.
    if (hipHostMalloc(reinterpret_cast<void**>(&pinned), bytes, hipHostMallocNonCoherent) == hipSuccess) {
        pinned_cap = bytes;
        fallback.clear();
        is_pinned = true;
        return pinned;
    }
    pinned = nullptr;
    fallback.resize(bytes);
    is_pinned = false;
    return fallback.data();
}

uint32_t PrefillRun::next_moe_ordinal(uint32_t after_layer) const {
    return pf_next_moe_ordinal(M.moe_.n_blocks(), after_layer, M.h_.n_layer,
                               [&](uint32_t b) { return M.moe_.moe_ordinal(b); });
}

void PrefillRun::save_layer_state(bool save_feat, bool& is_pinned) {
    const size_t bytes =
        pf_residual_save_bytes(job_.n, C, D.hcd, D.nfeat, save_feat, [&](int j) { return Fp[j] != nullptr; });
    uint8_t* dst = ybuf_.ensure(bytes, is_pinned);
    size_t off = 0;
    for (int j = 0; j < nsub; j++) {
        const size_t nj = (size_t)std::min(C, job_.n - j * C);
        const size_t rb = nj * (size_t)D.hcd * sizeof(float);
        HIPCHECK(hipMemcpyAsync(dst + off, Rp[j], rb, hipMemcpyDeviceToHost, st));
        off += rb;
        if (save_feat && D.nfeat > 0 && Fp[j]) {
            const size_t fb = nj * (size_t)D.nfeat * sizeof(float);
            HIPCHECK(hipMemcpyAsync(dst + off, Fp[j], fb, hipMemcpyDeviceToHost, st));
            off += fb;
        }
    }
    HIPCHECK(hipStreamSynchronize(st));
}

void PrefillRun::restore_layer_state(bool save_feat, bool is_pinned) {
    const uint8_t* src = is_pinned ? ybuf_.pinned : ybuf_.fallback.data();
    size_t off = 0;
    for (int j = 0; j < nsub; j++) {
        const size_t nj = (size_t)std::min(C, job_.n - j * C);
        const size_t rb = nj * (size_t)D.hcd * sizeof(float);
        HIPCHECK(hipMemcpyAsync(Rp[j], src + off, rb, hipMemcpyHostToDevice, st));
        off += rb;
        if (save_feat && D.nfeat > 0 && Fp[j]) {
            const size_t fb = nj * (size_t)D.nfeat * sizeof(float);
            HIPCHECK(hipMemcpyAsync(Fp[j], src + off, fb, hipMemcpyHostToDevice, st));
            off += fb;
        }
    }
}

// The stop predicate said stop after layer l of a layered group. pos_ and tokens_ still show the group's start but the
// recurrent state of the slot is part-way: the slot is reset (the server resets a cancelled request's slot anyway).
void PrefillRun::abort_after_layer() {
    prefill_sequence(M.m_).end_chunk(*this);
    stop_layer_loader();
    if (job_.pause_emb) (*job_.pause_emb)();
    HIPCHECK(hipStreamSynchronize(st));
    if (M.pf_cs_) HIPCHECK(hipStreamSynchronize(M.pf_cs_));
    M.pf_return_loans();
    M.reset();
    throw backend::PrefillAborted();
}

bool PrefillRun::try_yield_after_layer(uint32_t l, bool done) {
    if (layered && done && M.prefill_abort_requested()) abort_after_layer();
    if (!layered || !done || !job_.yield_state || !job_.yield_state->enabled()) return false;
    const uint32_t nblocks = M.moe_.n_blocks();
    if (l < 1 || l + 1 >= nblocks) return false;
    const bool next_tail = l + 2 == nblocks && is_tail(l + 1);
    // The mean layer time since the last pause is the guess for the next layer, as on CUDA: a pause ends inside the
    // budget instead of one layer after it
    const double now = pf_now_ms(M.pf_yield_);
    const double mean_layer_ms = (now - job_.yield_state->slice_start_ms) / (job_.yield_state->layers_since_yield + 1);
    if (!job_.yield_state->should_yield_layer(now, l, nblocks, next_tail, mean_layer_ms)) {
        job_.yield_state->note_layer();
        return false;
    }
    yield_between_layers(l);
    return true;
}

void PrefillRun::yield_between_layers(uint32_t l) {
    const double t_ovh0 = pf_now_ms(M.pf_yield_);
    prefill_sequence(M.m_).end_chunk(*this);
    stop_layer_loader();
    if (job_.pause_emb) (*job_.pause_emb)();
    HIPCHECK(hipStreamSynchronize(st));
    if (M.pf_cs_) HIPCHECK(hipStreamSynchronize(M.pf_cs_));
    const bool save_feat = M.drafter_ && D.nfeat > 0 && pf_has_tapped_features(M.feat_layers_, l);
    bool is_pinned = false;
    save_layer_state(save_feat, is_pinned);
    M.pf_return_loans();
    const double t_cb0 = pf_now_ms(M.pf_yield_);
    const double took_ms = t_cb0 - job_.yield_state->slice_start_ms;
    {
        YieldScope scope(M);
        if (scope.yield.fn) scope.yield.fn(scope.yield.fixed_window ? 0.0 : took_ms);
        scope.restore();
    }
    const double t_cb1 = pf_now_ms(M.pf_yield_);
    M.prefetch_drain();
    wc_reset();
    borrow_slots();
    carve_buffers();
    restore_layer_state(save_feat, is_pinned);
    const uint32_t next_ord = next_moe_ordinal(l);
    issue_layer(next_ord);
    issue_layer(next_ord + 1);
    resumed_after_yield_ = true;
    const double t_done = pf_now_ms(M.pf_yield_);
    const double ovh_ms = (t_cb0 - t_ovh0) + (t_done - t_cb1);
    job_.yield_state->note_yield(t_cb1, ovh_ms);
    if (job_.total_n > 0) {
        const int64_t at = M.pf_prog_base_ + (int64_t)job_.n * (l + 1) / M.moe_.n_blocks();
        progress::prefill(at, job_.total_n);
    }
    if (tona::env::flag("TONA_PF_DEBUG"))
        std::fprintf(stderr,
                     "Prefill layer yield at pos %lld layer %u/%u: slice %.0f ms, others %.0f ms, ovh %.0f ms\n",
                     (long long)pos_all, l + 1, M.moe_.n_blocks(), took_ms, t_cb1 - t_cb0, ovh_ms);
}

void PrefillRun::yield_between_groups(Mega& m, const PfJob& all, int group_i) {
    if (!all.yield_state || !all.yield_state->should_yield_group(pf_now_ms(m.pf_yield_))) return;
    const double t_ovh0 = pf_now_ms(m.pf_yield_);
    if (all.pause_emb) (*all.pause_emb)();
    m.pf_return_loans();
    if (!all.plan.layered) PrefillRun::extras_back(m);
    const double t_cb0 = pf_now_ms(m.pf_yield_);
    const double took_ms = t_cb0 - all.yield_state->slice_start_ms;
    {
        YieldScope scope(m);
        if (scope.yield.fn) scope.yield.fn(scope.yield.fixed_window ? 0.0 : took_ms);
        scope.restore();
    }
    const double t_cb1 = pf_now_ms(m.pf_yield_);
    m.prefetch_drain();
    if (!all.plan.layered) PrefillRun::extras_out(m, all.plan, all.n);
    all.yield_state->note_yield(t_cb1, t_cb0 - t_ovh0);
    if (all.total_n > 0) progress::prefill(group_i, all.total_n);
    if (tona::env::flag("TONA_PF_DEBUG"))
        std::fprintf(stderr, "Prefill group yield at token %d/%d: slice %.0f ms, others %.0f ms\n", group_i,
                     all.total_n, took_ms, t_cb1 - t_cb0);
}

}  // namespace tona::gpu
