// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// End-to-end Metal GPU verification for Inkling-2-Mini (ArchId::Inkling2Loop):
//   1. Synthesizes a mini 8-layer looped Inkling2 GGUF (local + global + dynamic conv + 3 core passes + non-empty bank
//      + depth attention + SITU MoE + softcap + vocab_real padding + tau > 1 for pos >= 8)
//   2. Verifies Metal decode against CPU Inkling2Oracle (int8 KV with TONA_REF_KV8=1, F16 with TONA_KV_FORMAT=f16)
//   3. Verifies width 1..8 bit-identity, rollback, save/load, stash/unstash, byte-equal prefill cuts, 2-slot multi
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "backends/metal/metal.h"
#include "backends/metal/tests/mini_inkling2.h"
#include "core/backend.h"
#include "core/registry.h"
#include "models/inkling/inkling2_loop.h"
#include "models/inkling/ref/ref_inkling2_loop.h"

namespace {

int g_fail = 0;
#define EXPECT(c)                                                                       \
    do {                                                                                \
        if (!(c)) {                                                                     \
            fprintf(stderr, "%s:%d: expectation failed: %s\n", __FILE__, __LINE__, #c); \
            g_fail++;                                                                   \
        }                                                                               \
    } while (0)
using namespace mini_ink;  // NOLINT(google-build-using-namespace): the builder of this test's mini model

double rel_dev(const float* a, const float* b, size_t n) {
    double md = 0.0, mr = 0.0;
    for (size_t i = 0; i < n; i++)
        md = std::max(md, (double)std::fabs(a[i] - b[i])), mr = std::max(mr, (double)std::fabs(b[i]));
    return md / std::max(mr, 1e-30);
}

void check_oracle_and_widths(const tona::Inkling2LoopModel& model, tona::backend::Backend& be) {
    const size_t V = model.hp().vocab_real, VR = model.hp().vocab_real;
    const int N = 64;
    std::vector<int32_t> seq(N);
    for (int i = 0; i < N; i++) seq[i] = (i * 13 + 3) % (int)VR;

    tona::ref::Inkling2Oracle oracle(model);
    be.reset();
    std::vector<std::vector<float>> w1(N);
    int top1_ok = 0;
    double worst_rel = 0.0;
    for (int i = 0; i < N; i++) {
        const float* lg = be.forward(&seq[i], 1);
        be.commit(1);
        w1[i].assign(lg, lg + V);
        const std::vector<float> ref = oracle.step(seq[i]);
        top1_ok += argmax(lg, VR) == argmax(ref.data(), VR);
        worst_rel = std::max(worst_rel, rel_dev(lg, ref.data(), VR));
    }
    printf("  oracle: %d/%d top-1 equal, worst rel dev %.2e\n", top1_ok, N, worst_rel);
    EXPECT(top1_ok == N);
    EXPECT(worst_rel < 5e-3);

    be.reset();
    std::mt19937 rng(7);
    int pos = 0, bit_diffs = 0;
    bool did_snap = false;
    while (pos < N) {
        if (!did_snap && pos >= 28) {
            be.save_state();
            tona::backend::HostSnap snap;
            be.stash(snap);
            be.reset();
            be.unstash(snap);
            did_snap = true;
        }
        const int nb = std::min<int>((int)(rng() % 8) + 1, N - pos);
        const float* lg = be.forward(seq.data() + pos, nb);
        for (int b = 0; b < nb; b++)
            if (std::memcmp(lg + (size_t)b * V, w1[pos + b].data(), V * 4) != 0) bit_diffs++;
        const int acc = (pos + nb < N && nb > 1) ? (int)(rng() % (uint32_t)nb) + 1 : nb;
        be.commit(acc);
        pos += acc;
    }
    printf("  widths (1..8 + rollback + stash): %d bit-diffs over %d tokens\n", bit_diffs, N);
    EXPECT(bit_diffs == 0);
}

tona::backend::HostSnap snap_prefill_cuts(tona::backend::Backend& be, const std::vector<int32_t>& seq,
                                          const std::vector<int>& cuts) {
    be.reset();
    int off = 0;
    for (int n : cuts) {
        be.prefill(seq.data() + off, n, nullptr);
        off += n;
    }
    be.save_state();
    tona::backend::HostSnap snap;
    be.stash(snap);
    return snap;
}

bool snaps_equal(const tona::backend::HostSnap& a, const tona::backend::HostSnap& b) {
    return a.state == b.state && a.kv == b.kv && a.pool == b.pool;
}

// Decode logits of seq0 and seq1 one token at a time, the reference of the prefill and the two-slot checks
struct Decoded {
    std::vector<int32_t> seq0, seq1;
    std::vector<std::vector<float>> dec0, dec1;
};

constexpr int kSeqN = 64;

Decoded decode_both(const tona::Inkling2LoopModel& model, tona::backend::Backend& be) {
    const size_t V = model.hp().vocab_real;
    const int N = kSeqN;
    Decoded d;
    d.seq0.resize(N), d.seq1.resize(N);
    for (int i = 0; i < N; i++) d.seq0[i] = (i * 13 + 3) % (int)V, d.seq1[i] = (i * 19 + 7) % (int)V;
    be.use_slot(0), be.reset();
    d.dec0.resize(N), d.dec1.resize(N);
    for (int i = 0; i < N; i++) {
        const float* lg = be.forward(&d.seq0[i], 1);
        be.commit(1);
        d.dec0[i].assign(lg, lg + V);
    }
    be.reset();
    for (int i = 0; i < N; i++) {
        const float* lg = be.forward(&d.seq1[i], 1);
        be.commit(1);
        d.dec1[i].assign(lg, lg + V);
    }
    return d;
}

void check_prefill_cuts(const tona::Inkling2LoopModel& model, tona::backend::Backend& be, const Decoded& d) {
    const size_t VR = model.hp().vocab_real;
    const int N = kSeqN, P = 56;
    const std::vector<int32_t>& seq0 = d.seq0;
    const std::vector<std::vector<float>>& dec0 = d.dec0;

    const auto snap1 = snap_prefill_cuts(be, seq0, {P});
    const auto snap3 = snap_prefill_cuts(be, seq0, {13, 21, P - 34});
    // Cuts with pos0 > 0 and nb in [BMAX + 1, hcap] = {9, 10, 11} (short-conv ring wrap boundary)
    const auto snap_ring = snap_prefill_cuts(be, seq0, {6, 9, 10, 11, P - 36});

    const bool cuts_eq = snaps_equal(snap1, snap3) && snaps_equal(snap1, snap_ring);
    int pf_top1 = 0;
    double pf_rel = 0.0;
    for (int i = P; i < N; i++) {
        const float* lg = be.forward(&seq0[i], 1);
        be.commit(1);
        pf_top1 += argmax(lg, VR) == argmax(dec0[i].data(), VR);
        pf_rel = std::max(pf_rel, rel_dev(lg, dec0[i].data(), VR));
    }
    printf("  prefill cuts byte-equal: %s; post-prefill %d/%d top-1, worst rel %.2e\n", cuts_eq ? "yes" : "no", pf_top1,
           N - P, pf_rel);
    EXPECT(cuts_eq);
    EXPECT(pf_top1 == N - P);
    EXPECT(pf_rel < 5e-3);
}

void check_two_slots(const tona::Inkling2LoopModel& model, tona::backend::Backend& be, const Decoded& d) {
    const size_t V = model.hp().vocab_real;
    const int N = kSeqN;
    const std::vector<int32_t>&seq0 = d.seq0, &seq1 = d.seq1;
    const std::vector<std::vector<float>>&dec0 = d.dec0, &dec1 = d.dec1;
    be.use_slot(0), be.reset();
    be.use_slot(1), be.reset();
    int p0 = 0, p1 = 0, m_diffs = 0;
    std::mt19937 rng(19);
    while (p0 < N && p1 < N) {
        const int n0 = std::min<int>((int)(rng() % 4) + 1, N - p0);
        const int n1 = std::min<int>((int)(rng() % 4) + 1, N - p1);
        const int slots[2] = {0, 1}, ns[2] = {n0, n1};
        std::vector<int32_t> tok;
        tok.insert(tok.end(), seq0.begin() + p0, seq0.begin() + p0 + n0);
        tok.insert(tok.end(), seq1.begin() + p1, seq1.begin() + p1 + n1);
        const float* lg = be.forward_multi(slots, ns, 2, tok.data());
        for (int b = 0; b < n0; b++)
            if (std::memcmp(lg + (size_t)b * V, dec0[p0 + b].data(), V * 4) != 0) m_diffs++;
        for (int b = 0; b < n1; b++)
            if (std::memcmp(lg + (size_t)(n0 + b) * V, dec1[p1 + b].data(), V * 4) != 0) m_diffs++;
        be.use_slot(0), be.commit(n0);
        be.use_slot(1), be.commit(n1);
        p0 += n0, p1 += n1;
    }
    printf("  2-slot forward_multi: %d bit-diffs\n", m_diffs);
    EXPECT(m_diffs == 0);
}

}  // namespace

int run() {
    setenv("TONA_DETERMINISTIC", "1", 1);
    // The mini check runs int8 (or the F16 control with TONA_KV_FORMAT=f16) and the oracle rounds the same way. Not
    // the 4-bit default: on the random mini weights 15 levels move the logits by a relative 1.4, so top-1 cannot tell a
    // right row from a wrong one; the 4-bit row is proven by test_ink_kv_row and by NLL on the real model
    const char* kvf = std::getenv("TONA_KV_FORMAT");
    const bool f16 = kvf != nullptr && std::string(kvf) == "f16";
    if (!f16) setenv("TONA_KV_FORMAT", "int8", 1);
    setenv(f16 ? "TONA_REF_F16KV" : "TONA_REF_KV8", "1", 1);
    setenv("TONA_SEQS", "2", 1);
    setenv("TONA_PREFILL_CHUNK", "256", 1);
    const std::string path = "tona_test_mini_inkling2.gguf";
    write_mini_inkling(path);
    {
        tona::metal::register_backend();
        const tona::Inkling2LoopModel model(path);
        tona::backend::CreateOptions co;
        co.max_ctx = 128;
        auto be = tona::backend::registry::create("metal", model, co);
        check_oracle_and_widths(model, *be);
        const Decoded d = decode_both(model, *be);
        check_prefill_cuts(model, *be, d);
        check_two_slots(model, *be, d);
    }
    std::remove(path.c_str());
    if (g_fail != 0) {
        fprintf(stderr, "inkling2_metal: %d failure(s)\n", g_fail);
        return 1;
    }
    printf("inkling2_metal: ok\n");
    return 0;
}

int main() {
    try {
        return run();
    } catch (const std::exception& e) {
        fprintf(stderr, "inkling2_metal: %s\n", e.what());
        return 1;
    }
}
