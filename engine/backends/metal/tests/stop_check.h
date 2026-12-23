// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A prompt stopped at every stop question of a backend (Backend::set_prefill_abort), on a mini model: wherever the
// stop comes, the slot is at a chunk boundary with the state of a prompt that ended there (save_state and stash byte
// for byte), and the rest of the prompt gives the logits of a fresh one. Used by the stop tests of the models whose
// buffer count per chunk varies (attention slices), so the questions are counted, not the buffers.
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

#include "core/backend.h"

namespace stop_check {

struct Ref {
    std::vector<int32_t> seq;                 // prompt and one token after it
    std::vector<float> fresh;                 // logits of that token after the whole prompt
    std::vector<tona::backend::HostSnap> at;  // at[c]: the state after c chunks
    int chunk = 0, prompt = 0;
};

inline tona::backend::HostSnap snap_of(tona::backend::Backend& be) {
    be.save_state();
    tona::backend::HostSnap s;
    be.stash(s);
    return s;
}

inline bool same(const tona::backend::HostSnap& a, const tona::backend::HostSnap& b) {
    return a.state == b.state && a.kv == b.kv && a.pool == b.pool;
}

inline Ref reference(tona::backend::Backend& be, size_t vocab, int chunk, int prompt) {
    Ref r;
    r.chunk = chunk, r.prompt = prompt;
    r.seq.resize(prompt + 1);
    for (int i = 0; i <= prompt; i++) r.seq[i] = (i * 13 + 3) % (int)vocab;
    be.reset();
    be.prefill(r.seq.data(), prompt, nullptr);
    const float* lg = be.forward(&r.seq[prompt], 1);
    r.fresh.assign(lg, lg + vocab);
    be.commit(1);
    r.at.resize(prompt / chunk + 1);
    for (int c = 1; c <= prompt / chunk; c++) {
        be.reset();
        be.prefill(r.seq.data(), c * chunk, nullptr);
        r.at[c] = snap_of(be);
    }
    return r;
}

inline bool stopped(tona::backend::Backend& be, const int32_t* from, int n) {
    try {
        be.prefill(from, n, nullptr);
        return false;
    } catch (const tona::backend::PrefillAborted&) {
        return true;
    }
}

// The prompt with the stop from the stop-th question on; the position it stopped at; *asks: the questions asked
inline int64_t stopped_at(tona::backend::Backend& be, const Ref& r, int stop, int* asks = nullptr) {
    int asked = 0;
    be.set_prefill_abort([&] { return ++asked >= stop; });
    be.reset();
    stopped(be, r.seq.data(), r.prompt);
    be.set_prefill_abort({});
    if (asks) *asks = asked;
    return be.pos();
}

// After a stop at pos: the boundary state, and the rest of the prompt gives the fresh logits
inline bool resumes(tona::backend::Backend& be, const Ref& r, int64_t pos) {
    if (pos % r.chunk != 0 || pos > r.prompt) return false;
    if (pos > 0 && !same(snap_of(be), r.at[pos / r.chunk])) return false;
    be.prefill(r.seq.data() + pos, r.prompt - (int)pos, nullptr);
    const float* lg = be.forward(&r.seq[r.prompt], 1);
    const bool eq = std::memcmp(lg, r.fresh.data(), r.fresh.size() * 4) == 0;
    be.commit(1);
    return eq;
}

struct Result {
    int asks = 0;            // questions over the whole prompt
    int wrong = 0;           // stops whose state or continuation differed
    int inside_chunk2 = -1;  // where a stop asked at the second question of chunk 2 landed
};

// Every stop question in turn
inline Result check_every_stop(tona::backend::Backend& be, const Ref& r) {
    Result out;
    stopped_at(be, r, 1 << 30, &out.asks);
    int chunk1 = 0;  // questions until chunk 2 starts: the first stop that keeps chunk 1
    for (int k = 1; k <= out.asks; k++) {
        const int64_t pos = stopped_at(be, r, k);
        if (chunk1 == 0 && pos >= r.chunk) chunk1 = k;
        if (!resumes(be, r, pos)) out.wrong++;
    }
    if (chunk1 > 0 && chunk1 + 1 <= out.asks) out.inside_chunk2 = (int)stopped_at(be, r, chunk1 + 1);
    return out;
}

}  // namespace stop_check
