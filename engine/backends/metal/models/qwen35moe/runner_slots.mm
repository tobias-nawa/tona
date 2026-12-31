// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The slots of qwen35moe on Metal: storage made on first use and given back when the server parks a conversation, and
// K and V planes that grow in steps (backends/metal/slot_kv.h)
#include <algorithm>
#include <stdexcept>
#include <string>

#include "backends/metal/models/qwen35moe/runner.h"
#include "backends/metal/slot_kv.h"
#include "core/memory/kv_dynamic.h"

namespace tona::metal::q35 {

// A conversation's recurrent state and the first step of its planes
size_t Runner::alloc_slot(int s, int64_t cells) {
    const uint64_t before = dev_.allocated();
    slots_[s]->st = pass_.make_state(cells);
    return dev_.allocated() - before;
}

void Runner::free_slot(int s) {
    State& st = slots_[s]->st;
    for (Recurrent* r : {&st.live, &st.backup, &st.saved})
        for (std::vector<Buf>* v : {&r->state, &r->win})
            for (Buf& b : *v) dev_.release(b);
    for (std::vector<Buf>* v : {&st.keep_qkv, &st.keep_alpha, &st.keep_beta, &st.kv_k, &st.kv_v})
        for (Buf& b : *v) dev_.release(b);
    if (fw_.s == slots_[s].get()) fw_ = {};
    *slots_[s] = Slot{};
}

uint64_t Runner::planned_bytes() const {
    const State& st = at(0).st;
    const uint64_t grow = st.kv_k.size() * 2 * (pass_.kv_plane_bytes(max_ctx_) - pass_.kv_plane_bytes(st.kv_cap));
    // A no-reserve plan (seq_step_ == 0) holds no cold slots up front; activate_slot admits them on demand
    const uint64_t cold = seq_step_ > 0 ? (uint64_t)(seqs() - life_.active_count()) * cold_bytes() : 0;
    return dev_.allocated() + grow + cold;
}

int64_t Runner::first_cells(int s) const {
    return s > 0 && seq_step_ > 0 ? std::min(max_ctx_, seq_step_) : slot_kv_first(max_ctx_);
}

uint64_t Runner::cold_bytes_for(int64_t cells) const {
    const auto planes = [&](int64_t c) { return (uint64_t)(at(0).st.kv_k.size() * 2 * pass_.kv_plane_bytes(c)); };
    return life_.held_bytes(0) - planes(first_cells(0)) + planes(cells);
}

// What a further conversation takes on its first use: slot 0's storage at its start, with the planes of the further
// conversations' first step (second_chat.h) instead of slot 0's
uint64_t Runner::cold_bytes() const { return cold_bytes_for(first_cells(1)); }

int64_t Runner::admit_cold_step(int s) const {
    const auto planes = [&](int64_t c) { return (int64_t)(at(0).st.kv_k.size() * 2 * pass_.kv_plane_bytes(c)); };
    const int64_t state = (int64_t)life_.held_bytes(0) - planes(first_cells(0)) + planes(0);
    const int64_t cell = (planes(1024) - planes(0)) / 1024;
    return slot_kv_admit_step(dev_, mapped_, state, cell, first_cells(s));
}

void Runner::activate_slot(int s) {
    if (life_.active(s)) return;
    const int64_t step = admit_cold_step(s);
    if (step <= 0) throw std::runtime_error("Metal: no GPU memory left for another conversation");
    life_.ensure(s, [&](int k) { return alloc_slot(k, std::min(max_ctx_, step)); });
}

bool Runner::deactivate_slot(int s) {
    bool busy = false;
    for (const auto& x : slots_) busy |= !x->pass.empty();
    if (!life_.release(s, busy, [&](int k) { free_slot(k); })) return false;
    if (cur_ == s) cur_ = 0;
    return true;
}

// The new planes beside what is held, and one plane of the new size more while the old one is copied
bool Runner::grow_fits(int64_t have, int64_t cap, uint64_t extra) const {
    const uint64_t planes = at(0).st.kv_k.size() * 2, now = pass_.kv_plane_bytes(have);
    const uint64_t next = pass_.kv_plane_bytes(cap);
    return slot_kv_fits(dev_, mapped_, extra + (next - now) * planes + next);
}

bool Runner::kv_fits(const Slot& s, int64_t cap) const { return grow_fits(s.st.kv_cap, cap, 0); }

// What kv_reserve on `slot` would get, changing nothing: a cold slot first checks admit_second_chat, then grows
bool Runner::slot_fits(int slot, int64_t positions) const {
    if (slot < 0 || slot >= seqs()) return false;
    const bool cold = !life_.active(slot);
    const int64_t have = cold ? admit_cold_step(slot) : kv_cap(slot);
    if (cold && have <= 0) return false;
    const uint64_t extra = cold ? cold_bytes_for(have) : 0;
    const int64_t need = std::clamp<int64_t>(positions, 0, max_ctx_);
    if (need <= have) return true;
    return grow_fits(have, std::min(max_ctx_, std::max(need, have + have / 4)), extra);
}

void Runner::ensure_kv(Slot& s, int64_t need) {
    if (need <= s.st.kv_cap || need > max_ctx_) return;  // past max_ctx the pass refuses it ("context full")
    const int64_t cap = backend::kv_next_step(s.st.kv_cap, need, max_ctx_, slot_kv_step_init());
    if (!kv_fits(s, cap))
        throw std::runtime_error("Metal: no GPU memory left for the KV of " + std::to_string(cap) + " positions");
    pass_.grow_kv(s.st, cap, backend::live_kv_pos({s.pos, s.snap_pos, s.snap, has_mtp(), s.mtp.pos, s.mtp.nb}));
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
    pass_.grow_kv(s.st, cap, backend::live_kv_pos({s.pos, s.snap_pos, s.snap, has_mtp(), s.mtp.pos, s.mtp.nb}));
    return true;
}

}  // namespace tona::metal::q35
