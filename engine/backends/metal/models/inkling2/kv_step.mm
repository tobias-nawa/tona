// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/metal/models/inkling2/kv_step.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <format>
#include <stdexcept>

#include "backends/metal/models/inkling2/dspark.h"
#include "backends/metal/models/inkling2/pass.h"
#include "backends/metal/models/inkling2/runner.h"
#include "base/env.h"
#include "core/memory/budget.h"
#include "core/memory/kv_dynamic.h"
#include "models/inkling/kv_format.h"

namespace tona::metal::ink {

namespace {

int64_t step_init() { return env::integer("TONA_KV_STEP_INIT", backend::kDefaultKvStepInit); }

// A buffer of `bytes` holding the first `keep` bytes of b, which is released first: one buffer's extra peak at a time.
// A buffer already that large was grown by an earlier call that failed at a later buffer.
void regrow(Device& dev, Buf& b, uint64_t bytes, uint64_t keep) {
    const uint64_t floats = (bytes + 3) / 4;
    if (b.b && b.b.length >= floats * 4) return;
    Buf next = dev.floats(floats);  // zeroed
    if (keep > 0) std::memcpy(next.b.contents, b.b.contents, std::min<uint64_t>(keep, b.b.length));
    dev.release(b);
    b = std::move(next);
}

}  // namespace

int64_t kv_first_step(int64_t max_ctx) { return backend::kv_step_init(max_ctx, step_init()); }

uint64_t Pass::kv_visit_bytes(int64_t rows) const {
    return (uint64_t)std::max<int64_t>(rows, 0) * inkling::visit_row_bytes(h_, inkling::kv_format_for(h_));
}

void Pass::grow_kv(State& s, int64_t cap, int64_t live) {
    if (cap <= s.kv_cap) return;
    const uint64_t keep = kv_visit_bytes(std::clamp<int64_t>(live, 0, s.kv_cap));
    for (Buf& b : s.global_kv) regrow(dev_, b, kv_visit_bytes(cap), keep);
    s.kv_cap = cap;
}

void Pass::shrink_kv(State& s, int64_t cap) {
    if (s.kv_cap <= cap) return;
    for (Buf& b : s.global_kv) {
        dev_.release(b);
        b = dev_.floats((kv_visit_bytes(cap) + 3) / 4);
    }
    s.kv_cap = cap;
}

void DSpark::grow_kv(int64_t cap, int64_t live) {
    if (cap <= kv_cap_) return;
    const uint64_t row = (uint64_t)(nkv_ * hd_) * sizeof(uint16_t);
    const uint64_t keep = (uint64_t)std::clamp<int64_t>(live, 0, kv_cap_) * row;
    for (Layer& L : layers_) {
        if (L.is_swa) continue;
        regrow(dev_, L.K_cache, (uint64_t)cap * row, keep);
        regrow(dev_, L.V_cache, (uint64_t)cap * row, keep);
    }
    kv_cap_ = cap;
}

void DSpark::shrink_kv(int64_t cap) {
    if (kv_cap_ <= cap) return;
    const uint64_t floats = ((uint64_t)cap * (uint64_t)(nkv_ * hd_) * sizeof(uint16_t) + 3) / 4;
    for (Layer& L : layers_) {
        if (L.is_swa) continue;
        dev_.release(L.K_cache), L.K_cache = dev_.floats(floats);
        dev_.release(L.V_cache), L.V_cache = dev_.floats(floats);
    }
    kv_cap_ = cap;
}

int64_t Runner::kv_cap(int s) const {
    const int64_t own = at(s).st.kv_cap;
    return dspark_ ? std::min(own, dspark_->kv_cap()) : own;  // the drafter keeps the engine to one slot
}

uint64_t Runner::kv_bytes(int s) const {
    uint64_t b = (uint64_t)at(s).st.kv_cap * layout_.kv_row();
    if (dspark_ && s == 0) b += (uint64_t)dspark_->kv_cap() * dspark_->kv_row_bytes();
    return b;
}

// The growth to cap must fit into the RAM that can still be taken: the new rows plus the largest buffer that exists
// twice during its copy. The working-set limit does not count: Inkling's weights alone pass it on 16 GB Macs.
bool Runner::kv_fits(int slot, int64_t cap) const {
    const Slot& s = at(slot);
    uint64_t grow = (uint64_t)std::max<int64_t>(cap - s.st.kv_cap, 0) * layout_.kv_row();
    uint64_t one = pass_.kv_visit_bytes(cap);
    if (dspark_) {
        grow += (uint64_t)std::max<int64_t>(cap - dspark_->kv_cap(), 0) * dspark_->kv_row_bytes();
        one = std::max<uint64_t>(one, (uint64_t)cap * dspark_->kv_row_bytes() / 2);
    }
    return (double)(grow + one) <= backend::free_ram_bytes();
}

void Runner::grow_kv(int slot, int64_t cap) {
    Slot& s = *slots_[slot];
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t live = s.snap ? std::max(s.pos, s.snap_pos) : s.pos;
    pass_.grow_kv(s.st, cap, live);
    if (dspark_) dspark_->grow_kv(cap, live);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "KV of slot %d grows to %lld positions (%.0f MB, %.0f ms)\n", slot, (long long)cap,
                 (double)kv_bytes(slot) / 1e6, ms);
}

bool Runner::kv_reserve(int64_t positions) {
    const int64_t need = std::clamp<int64_t>(positions, 0, max_ctx_);
    const int64_t have = kv_cap(cur_);
    if (need <= have) return true;
    // The full step; on too little RAM halfway between the present rows and it, down to the positions themselves
    // Never below a quarter of the present rows more: each new row then costs at most 4 copied rows, so the copies
    // stay linear in the positions instead of one copy of everything per pass
    const int64_t least = std::min(max_ctx_, std::max(need, have + have / 4));
    int64_t cap = backend::kv_next_step(have, need, max_ctx_, step_init());
    while (!kv_fits(cur_, cap)) {
        if (cap <= least) {
            std::fprintf(stderr, "KV of slot %d cannot grow to %lld positions: %.2f GB of RAM free\n", cur_,
                         (long long)need, backend::free_ram_bytes() / 1e9);
            return false;
        }
        cap = std::max(least, have + (cap - have) / 2);
    }
    try {
        grow_kv(cur_, cap);
    } catch (const std::runtime_error& e) {
        std::fprintf(stderr, "KV of slot %d cannot grow to %lld positions: %s\n", cur_, (long long)cap, e.what());
        return false;
    }
    return true;
}

void Runner::ensure_kv(int slot, int64_t need) {
    const int64_t have = kv_cap(slot);
    if (need <= have || need > max_ctx_) return;  // past max_ctx the pass refuses it ("context full")
    const int64_t cap = backend::kv_next_step(have, need, max_ctx_, step_init());
    if (!kv_fits(slot, cap))
        throw std::runtime_error(std::format("Metal: no RAM left for the KV of {} positions ({:.2f} GB free)", cap,
                                             backend::free_ram_bytes() / 1e9));
    grow_kv(slot, cap);
}

void Runner::shrink_kv(int slot) {
    const int64_t first = kv_first_step(max_ctx_);
    pass_.shrink_kv(slots_[slot]->st, first);
    if (dspark_) dspark_->shrink_kv(first);
}

}  // namespace tona::metal::ink
