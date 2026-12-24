// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The slots of nemotron_h on Metal: storage made on first use and given back when the server parks a conversation, and
// K and V planes that grow in steps (backends/metal/slot_kv.h). The DFlash ring of a slot is made with its storage.
#include <algorithm>
#include <stdexcept>
#include <string>

#include "backends/metal/models/nemotron_h/runner.h"
#include "backends/metal/slot_kv.h"
#include "core/memory/kv_dynamic.h"

namespace tona::metal::nh {

// A conversation's recurrent state, the first step of its planes and its DFlash ring
size_t Runner::alloc_slot(int s) {
    const uint64_t before = dev_.allocated();
    slots_[s]->st = pass_.make_state(first_cells(s));
    if (dflash_) slots_[s]->dflash = dflash_->make_slot();
    return dev_.allocated() - before;
}

void Runner::free_slot(int s) {
    State& st = slots_[s]->st;
    for (Recurrent* r : {&st.live, &st.backup, &st.saved})
        for (std::vector<Buf>* v : {&r->state, &r->win})
            for (Buf& b : *v) dev_.release(b);
    for (std::vector<Buf>* v : {&st.keep_zx, &st.kv_k, &st.kv_v})
        for (Buf& b : *v) dev_.release(b);
    DFlashSlot& f = slots_[s]->dflash;
    for (std::vector<Buf>* v : {&f.ring_k, &f.ring_v, &f.saved_ring_k, &f.saved_ring_v})
        for (Buf& b : *v) dev_.release(b);
    for (Buf* b : {&f.g_ring, &f.saved_g_ring, &f.feat_keep}) dev_.release(*b);
    *slots_[s] = Slot{};
}

uint64_t Runner::planned_bytes() const {
    const uint64_t grow = pass_.kv_planes_bytes(max_ctx_) - pass_.kv_planes_bytes(at(0).st.kv_cap);
    return dev_.allocated() + grow + (uint64_t)(seqs() - life_.active_count()) * cold_bytes();
}

int64_t Runner::first_cells(int s) const {
    return s > 0 && seq_step_ > 0 ? std::min(max_ctx_, seq_step_) : slot_kv_first(max_ctx_);
}

// What a further conversation takes on its first use: slot 0's storage at its start, with the planes of the further
// conversations' first step (second_chat.h) instead of slot 0's
uint64_t Runner::cold_bytes() const {
    const auto planes = [&](int64_t c) { return (uint64_t)(pass_.kv_planes_bytes(c)); };
    return life_.held_bytes(0) - planes(first_cells(0)) + planes(first_cells(1));
}

bool Runner::deactivate_slot(int s) {
    bool busy = false;
    for (const auto& x : slots_) busy |= !x->pass.empty();
    if (!life_.release(s, busy, [&](int k) { free_slot(k); })) return false;
    if (cur_ == s) cur_ = 0;
    if (cur_ == 0) lc_valid_ = false;
    return true;
}

// The new planes beside what is held, and the largest plane of the new size more while the old one is copied
bool Runner::grow_fits(int64_t have, int64_t cap, uint64_t extra) const {
    const uint64_t next = pass_.kv_planes_bytes(cap), now = pass_.kv_planes_bytes(have);
    return slot_kv_fits(dev_, mapped_, extra + next - now + next / std::max<uint64_t>(1, at(0).st.kv_k.size() * 2));
}

bool Runner::kv_fits(const Slot& s, int64_t cap) const { return grow_fits(s.st.kv_cap, cap, 0); }

// What kv_reserve on `slot` would get, changing nothing: a cold slot first takes the storage slot 0 took at its start
// (its first step); then the step down to the least kv_reserve accepts
bool Runner::slot_fits(int slot, int64_t positions) const {
    if (slot < 0 || slot >= seqs()) return false;
    const bool cold = !life_.active(slot);
    const int64_t have = cold ? first_cells(slot) : kv_cap(slot);
    const uint64_t extra = cold ? cold_bytes() : 0;
    const int64_t need = std::clamp<int64_t>(positions, 0, max_ctx_);
    if (need <= have) return extra == 0 || slot_kv_fits(dev_, mapped_, extra);
    return grow_fits(have, std::min(max_ctx_, std::max(need, have + have / 4)), extra);
}

void Runner::ensure_kv(Slot& s, int64_t need) {
    if (need <= s.st.kv_cap || need > max_ctx_) return;  // past max_ctx the pass refuses it ("context full")
    const int64_t cap = backend::kv_next_step(s.st.kv_cap, need, max_ctx_, slot_kv_step_init());
    if (!kv_fits(s, cap))
        throw std::runtime_error("Metal: no GPU memory left for the KV of " + std::to_string(cap) + " positions");
    pass_.grow_kv(s.st, cap, s.snap ? std::max(s.pos, s.snap_pos) : s.pos);
}

// The full step; on too little memory halfway between the present cells and it, down to the positions themselves,
// never below a quarter more than now (each new row then costs at most 4 copied rows). Too little even then: the
// other conversation whose planes are largest is in the way (kv_blocker)
bool Runner::kv_reserve(int64_t positions) {
    Slot& s = cur();
    const int64_t need = std::clamp<int64_t>(positions, 0, max_ctx_), have = s.st.kv_cap;
    blocker_ = -1;
    if (need <= have) return true;
    const int64_t least = std::min(max_ctx_, std::max(need, have + have / 4));
    int64_t cap = backend::kv_next_step(have, need, max_ctx_, slot_kv_step_init());
    while (!kv_fits(s, cap)) {
        if (cap <= least) {
            for (int i = 0; i < seqs(); i++)
                if (i != cur_ && life_.active(i) && (blocker_ < 0 || kv_cap(i) > kv_cap(blocker_))) blocker_ = i;
            return false;
        }
        cap = std::max(least, have + (cap - have) / 2);
    }
    pass_.grow_kv(s.st, cap, s.snap ? std::max(s.pos, s.snap_pos) : s.pos);
    return true;
}

}  // namespace tona::metal::nh
