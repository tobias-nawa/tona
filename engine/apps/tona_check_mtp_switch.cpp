// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona-check --mtp ... --mtp-prompt switch: a conversation that leaves its slot and comes back (stash, another chat
// on the slot, unstash) must continue like one that never left: the same trunk tokens, the same picks of the head,
// the same number of head passes and no entry computed with h = 0. Before the head's rows went into the stash the
// restore computed them again from position 0, pos / BMAX passes with h = 0 for all but the last. With a real model
// run it with TONA_MTP_DYN=0: the dynamic rows of a truncated head are shared by all chats, so the other chat's words
// change the rows the head may propose and with them the picks (the target checks every token; a set per chat would
// cost memory per chat for no measured gain).
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "apps/tona_check_mtp.h"

namespace tona::check {

namespace {

struct Counts {
    int64_t passes = 0, stale = 0;
};

Counts counts(const backend::Backend& be) { return {be.stats().mtp_passes, be.stats().mtp_stale}; }

int32_t argmax(const float* lg, size_t vocab) { return static_cast<int32_t>(std::max_element(lg, lg + vocab) - lg); }

// What a continuation of the conversation produced
struct Run {
    std::vector<int32_t> trunk, picks;
    Counts passes_and_stale;
};

// The current slot: tokens `toks` one by one with the head's entry after each (mtp_fill(-1): every entry has its h),
// except the last `lag` tokens, which the head has not seen when the restore point is made; returns the trunk's argmax
// after the last one
int32_t feed(backend::Backend& be, const std::vector<int32_t>& toks, size_t vocab, size_t lag) {
    int32_t next = -1;
    for (size_t i = 0; i < toks.size(); i++) {
        const float* lg = be.forward(&toks[i], 1);
        be.commit(1);
        next = argmax(lg, vocab);
        if (i + lag < toks.size()) be.mtp_fill(-1);
    }
    return next;
}

// n trunk tokens from `first` on the current slot: each with the fill after it and `steps` chained steps; `forced`
// (when set) gives the trunk tokens, so the second run sees the inputs of the first
Run continue_with(backend::Backend& be, int32_t first, int n, int steps, size_t vocab,
                  const std::vector<int32_t>* forced) {
    Run r;
    const Counts before = counts(be);
    int32_t t = first;
    for (int i = 0; i < n; i++) {
        const float* lg = be.forward(&t, 1);
        be.commit(1);
        const int32_t own = argmax(lg, vocab);
        r.trunk.push_back(own);
        const int32_t next = forced ? (*forced)[static_cast<size_t>(i)] : own;
        backend::MtpPick pk = be.mtp_fill(next);
        r.picks.push_back(pk.token);
        for (int k = 0; k < steps; k++) {
            pk = be.mtp_step(pk.token);
            r.picks.push_back(pk.token);
        }
        t = next;
    }
    const Counts after = counts(be);
    r.passes_and_stale = {after.passes - before.passes, after.stale - before.stale};
    return r;
}

// What the two runs share
struct SwitchIn {
    std::vector<int32_t> a, b;
    int n, steps;
    size_t vocab;
};

// The sizes a checkpoint file is checked against when it is read (server/checkpoint_file.cpp): a backend whose snapshot
// has other sizes writes files that it refuses later
bool sizes_as_announced(const backend::Backend& be, const backend::HostSnap& snap) {
    size_t row = 0;
    for (const size_t b : be.snap_layout().kv_plane_bytes) row += b;
    const bool ok =
        snap.state.size() == be.state_bytes() && (row == 0 || snap.kv_size() == static_cast<size_t>(snap.pos) * row);
    if (!ok)
        std::fprintf(stderr, "MTP switch: snapshot of %zu state and %zu KV bytes, the backend announces %zu and %zu\n",
                     snap.state.size(), snap.kv_size(), be.state_bytes(), static_cast<size_t>(snap.pos) * row);
    return ok;
}

// The pooled indexer rows of the complete blocks, plane by plane: the row of the block in progress is never written
// and holds what the device had there, in the trunk's pool as well
bool pool_blocks_equal(const backend::HostSnap& a, const backend::HostSnap& b, const backend::SnapLayout& l) {
    if (a.pool.size() != b.pool.size() || a.pos != b.pos) return false;
    if (l.pool_planes == 0) return true;
    const size_t rows = a.pool.size() / (l.pool_planes * l.pool_row_bytes);
    const size_t done = static_cast<size_t>(a.pos) / l.pool_block;
    for (size_t p = 0; p < l.pool_planes; ++p) {
        const size_t off = p * rows * l.pool_row_bytes;
        if (std::memcmp(a.pool.data() + off, b.pool.data() + off, done * l.pool_row_bytes) != 0) return false;
    }
    return true;
}

// A conversation that leaves its slot at a restore point where the head has computed all entries but the last `lag`,
// and comes back, against one that stayed (lag > 0: what the snapshot says the head has computed matters)
int switch_once(backend::Backend& be, const SwitchIn& in, size_t lag) {
    const size_t vocab = in.vocab;
    be.use_slot(0);
    be.reset();
    const int32_t first = feed(be, in.a, vocab, lag);
    be.save_state();
    backend::HostSnap snap;
    be.stash(snap);
    const bool sizes = sizes_as_announced(be, snap);
    const Run stay = continue_with(be, first, in.n, in.steps, vocab, nullptr);
    backend::HostSnap end_stay;  // the conversation at its end, to compare the bytes of the two histories
    be.save_state();
    be.stash(end_stay);

    be.use_slot(1);
    be.reset();
    feed(be, in.b, vocab, 0);
    be.use_slot(0);
    be.reset();
    be.unstash(snap);
    if (static_cast<size_t>(be.pos()) != in.a.size())
        throw std::runtime_error("switch: unstash lands at the wrong place");
    const Run back = continue_with(be, first, in.n, in.steps, vocab, &stay.trunk);
    backend::HostSnap end_back;
    be.save_state();
    be.stash(end_back);
    // Entries the head computed again after the switch are the bytes it computed the first time (the rows from
    // the saved valid on are zero in a snapshot on every backend, so checkpoints of one prefix can share the head's
    // planes; dring holds the head's part on Metal)
    const bool same_bytes = end_stay.state == end_back.state && end_stay.kv == end_back.kv &&
                            pool_blocks_equal(end_stay, end_back, be.snap_layout()) && end_stay.dring == end_back.dring;

    const bool same_tokens = stay.trunk == back.trunk;
    const bool same_picks = stay.picks == back.picks;
    const bool same_passes = stay.passes_and_stale.passes == back.passes_and_stale.passes;
    // With the head behind, the entries it never computed are stale in the stayed run as well: the switch must not
    // change that
    const bool no_stale =
        stay.passes_and_stale.stale == back.passes_and_stale.stale && (lag > 0 || stay.passes_and_stale.stale == 0);
    std::fprintf(
        stderr,
        "MTP switch: %zu prompt tokens (head behind by %zu), %d tokens after; picks %s, head passes %lld "
        "without the switch and %lld after it, entries with h = 0: %lld and %lld, snapshot bytes at the end "
        "%s\n",
        in.a.size(), lag, in.n, same_picks ? "equal" : "DIFFER", static_cast<long long>(stay.passes_and_stale.passes),
        static_cast<long long>(back.passes_and_stale.passes), static_cast<long long>(stay.passes_and_stale.stale),
        static_cast<long long>(back.passes_and_stale.stale), same_bytes ? "equal" : "DIFFER");
    return sizes && same_tokens && same_picks && same_passes && no_stale && same_bytes ? 0 : 1;
}

}  // namespace

int mtp_switch_check(backend::Backend& be, const Tokenizer& tok, const MtpOptions& o, size_t vocab) {
    if (be.seqs() < 2) throw std::runtime_error("--mtp-prompt switch: needs two slots (TONA_SEQS=2)");
    be.mtp_keep_logits(true);
    const SwitchIn in{tok.encode(o.prompt), tok.encode("Another conversation on the same slot, with other words."),
                      std::max(o.n_gen, 8), o.steps, vocab};
    // The head up to date at the restore point, and three entries behind: the snapshot has to say which
    return switch_once(be, in, 0) | switch_once(be, in, 3);
}

}  // namespace tona::check
