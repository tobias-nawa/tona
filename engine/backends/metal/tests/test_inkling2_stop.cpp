// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A prompt stopped inside a chunk on Metal (models/inkling2/runner_stop.mm), on the mini Inkling2 model: a stop after
// buffer 1, 5 and the one before the last leaves the slot at the chunk's start (state and rings byte for byte as a
// prompt that ended there), a stop after the last buffer keeps the whole chunk, the same prompt continued gives the
// logits of a fresh one, and a chunk without free rows for the copy runs to its end.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <string>
#include <vector>

#include "backends/metal/metal.h"
#include "backends/metal/tests/mini_inkling2.h"
#include "core/backend.h"
#include "core/registry.h"
#include "models/inkling/inkling2_loop.h"

namespace {

int g_fail = 0;
#define EXPECT(c)                                                                       \
    do {                                                                                \
        if (!(c)) {                                                                     \
            fprintf(stderr, "%s:%d: expectation failed: %s\n", __FILE__, __LINE__, #c); \
            g_fail++;                                                                   \
        }                                                                               \
    } while (0)

constexpr int kChunk = 32, kPrompt = 96;  // three chunks (TONA_PREFILL_CHUNK below)

std::vector<int32_t> prompt(size_t vocab) {
    std::vector<int32_t> seq(kPrompt + 1);
    for (int i = 0; i <= kPrompt; i++) seq[i] = (i * 13 + 3) % (int)vocab;
    return seq;
}

tona::backend::HostSnap snap_of(tona::backend::Backend& be) {
    be.save_state();
    tona::backend::HostSnap s;
    be.stash(s);
    return s;
}

bool same(const tona::backend::HostSnap& a, const tona::backend::HostSnap& b) {
    return a.state == b.state && a.kv == b.kv && a.pool == b.pool;
}

// The prefill of n tokens from `from`; true when the stop ended it
bool stopped(tona::backend::Backend& be, const int32_t* from, int n) {
    try {
        be.prefill(from, n, nullptr);
        return false;
    } catch (const tona::backend::PrefillAborted&) {
        return true;
    }
}

// The prompt with the stop asked from the stop-th question on; the position it stopped at (kPrompt: not stopped)
int64_t stopped_at(tona::backend::Backend& be, const std::vector<int32_t>& seq, int stop, int* asks = nullptr) {
    int asked = 0;
    be.set_prefill_abort([&] { return ++asked >= stop; });
    be.reset();
    stopped(be, seq.data(), kPrompt);
    be.set_prefill_abort({});
    if (asks) *asks = asked;
    return be.pos();
}

// The prompt, the logits after it and the state at each chunk boundary, from runs without a stop
struct Ref {
    std::vector<int32_t> seq;
    std::vector<float> fresh;
    std::vector<tona::backend::HostSnap> at;  // at[c]: after c chunks
    int nv = 0;                               // visits, one per buffer (TONA_TEST_STOP_VISITS)
};

Ref reference(const tona::Inkling2LoopModel& model, tona::backend::Backend& be) {
    Ref r;
    const size_t V = model.hp().vocab_real;
    r.seq = prompt(V), r.nv = (int)model.hp().n_visits();
    be.reset();
    be.prefill(r.seq.data(), kPrompt, nullptr);
    const float* lg = be.forward(&r.seq[kPrompt], 1);
    r.fresh.assign(lg, lg + V);
    be.commit(1);
    r.at.resize(kPrompt / kChunk + 1);
    for (int c = 1; c <= kPrompt / kChunk; c++) {
        be.reset();
        be.prefill(r.seq.data(), c * kChunk, nullptr);
        r.at[c] = snap_of(be);
    }
    return r;
}

// After a stop at `pos`: the state of a prompt that ended at `pos`, and the rest of the prompt gives the fresh logits
void check_resume(tona::backend::Backend& be, const Ref& r, int64_t pos, const tona::backend::HostSnap& at_pos) {
    EXPECT(same(snap_of(be), at_pos));
    be.prefill(r.seq.data() + pos, kPrompt - (int)pos, nullptr);
    const float* lg = be.forward(&r.seq[kPrompt], 1);
    EXPECT(std::memcmp(lg, r.fresh.data(), r.fresh.size() * 4) == 0);
    be.commit(1);
}

// Questions of a stoppable chunk: one at its start, one before each buffer (the first waits for the copy); chunk 2
// starts after the nv + 1 of chunk 1. Without room only the starts ask, so each stop lands at a boundary.
int first_of_chunk2(const Ref& r) { return r.nv + 2; }

void check_inside(tona::backend::Backend& be, const Ref& r, bool room) {
    int asks = 0;
    EXPECT(stopped_at(be, r.seq, 1 << 30, &asks) == kPrompt);
    printf("  room %d: %d questions over the whole prompt\n", room, asks);
    EXPECT(asks == (room ? kPrompt / kChunk * (r.nv + 1) : kPrompt / kChunk));
    for (const int b : {1, 5, r.nv - 1}) {
        const int64_t pos = stopped_at(be, r.seq, first_of_chunk2(r) + 1 + b);
        printf("  room %d: stop before buffer %d of chunk 2 at position %lld\n", room, b + 1, (long long)pos);
        EXPECT(room ? pos == kChunk : pos == int64_t{2} * kChunk || pos == kPrompt);
        if (room && pos == kChunk) check_resume(be, r, pos, r.at[1]);
    }
}

// A restore point at the chunk's start: the stop leaves it, and load_state still returns to it
void check_restore_point(tona::backend::Backend& be, const Ref& r) {
    int asked = 0;
    be.reset();
    be.prefill(r.seq.data(), kChunk, nullptr);
    be.save_state();
    be.set_prefill_abort([&] { return ++asked >= 3; });  // start of chunk 2, then before its buffer 2
    EXPECT(stopped(be, r.seq.data() + kChunk, kPrompt - kChunk));
    be.set_prefill_abort({});
    EXPECT(be.pos() == kChunk);
    be.load_state();
    tona::backend::HostSnap back;
    be.stash(back);
    EXPECT(same(back, r.at[1]));
}

// A stop asked after the last buffer comes at the next chunk's start: the chunk is whole
void check_after_last(tona::backend::Backend& be, const Ref& r) {
    const int64_t pos = stopped_at(be, r.seq, first_of_chunk2(r) + 1 + r.nv);
    printf("  stop after the last buffer of chunk 2 at position %lld\n", (long long)pos);
    EXPECT(pos == int64_t{2} * kChunk);
    if (pos == int64_t{2} * kChunk) check_resume(be, r, pos, r.at[2]);
}

void check_stops(const tona::Inkling2LoopModel& model, tona::backend::Backend& be, bool room) {
    const Ref r = reference(model, be);
    check_inside(be, r, room);
    if (!room) return;
    check_restore_point(be, r);
    check_after_last(be, r);
}

}  // namespace

int run() {
    setenv("TONA_DETERMINISTIC", "1", 1);
    setenv("TONA_KV_FORMAT", "int8", 1);
    setenv("TONA_SEQS", "1", 1);
    setenv("TONA_PREFILL_CHUNK", std::to_string(kChunk).c_str(), 1);
    setenv("TONA_TEST_STOP_VISITS", "1", 1);
    const std::string path = "tona_test_mini_inkling2_stop.gguf";
    mini_ink::write_mini_inkling(path);
    {
        tona::metal::register_backend();
        const tona::Inkling2LoopModel model(path);
        for (const bool room : {true, false}) {
            tona::backend::CreateOptions co;
            // with room: the rows behind chunk 2 hold the copy; without: the context ends with the prompt
            co.max_ctx = room ? 4096 : kPrompt + 1;
            auto be = tona::backend::registry::create("metal", model, co);
            check_stops(model, *be, room);
        }
    }
    std::remove(path.c_str());
    if (g_fail != 0) {
        fprintf(stderr, "inkling2_stop: %d failure(s)\n", g_fail);
        return 1;
    }
    printf("inkling2_stop: ok\n");
    return 0;
}

int main() {
    try {
        return run();
    } catch (const std::exception& e) {
        fprintf(stderr, "inkling2_stop: %s\n", e.what());
        return 1;
    }
}
