// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests for Metal split-K partition sizing and qwen4exp PLE ring rollback (no Metal SDK required).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "backends/metal/arena_txn.h"
#include "backends/metal/attn_slice.h"
#include "backends/metal/auto_ctx_plan.h"
#include "backends/metal/kernels/params.h"
#include "backends/metal/switches.h"
#include "testing/test_support.h"

namespace test_metal_params {

inline void test_attn_gparts_boundaries() {
    using namespace tona::metal;
    // Sweep across n = 2048*k boundaries where attn_gpart_size(n) steps up and parts drops from 64 to 33.
    const uint32_t centers[] = {1u, 32u, 2048u, 4096u, 6144u, 8192u, 16384u};
    for (uint32_t base : centers) {
        const uint32_t lo = base > 8u ? base - 8u : 1u;
        for (uint32_t ncells = lo; ncells <= base + 8u; ++ncells) {
            for (uint32_t nb = 1u; nb <= 8u; ++nb) {
                const AttnGParams p{16u, 4u, 128u, ncells, ATTN_GPARTS, nb, 2048u, 0.088388f};
                const uint32_t got = attn_gparts_of(p);
                uint32_t want = 0u;
                for (uint32_t t = 0u; t < nb; ++t) {
                    const uint32_t n = ncells + t;
                    const uint32_t ps = attn_gpart_size(n);
                    const uint32_t parts = (n + ps - 1u) / ps;
                    EXPECT(got >= parts);
                    if (parts > want) want = parts;
                }
                EXPECT(got == want);
                EXPECT(got <= ATTN_GPARTS);
            }
        }
    }
    // Concrete regression case: ncells = 2048 (64 parts), nb = 2 -> token 1 has n = 2049 (33 parts).
    const AttnGParams crossing{16u, 4u, 128u, 2048u, ATTN_GPARTS, 2u, 2048u, 0.088388f};
    EXPECT(attn_gparts_of(crossing) == 64u);
    const AttnGParams empty{16u, 4u, 128u, 2048u, ATTN_GPARTS, 0u, 2048u, 0.088388f};
    EXPECT(attn_gparts_of(empty) == 0u);
}

inline void check_ink_parts(uint32_t pos0, uint32_t nb, uint32_t win, uint32_t local) {
    using namespace tona::metal;
    const uint32_t got = ink_attn_max_parts(pos0, nb, win, local);
    uint32_t want = 0u;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint32_t pos = pos0 + b;
        const uint32_t c0 = (local && pos + 1u > win) ? (pos + 1u - win) : 0u;
        const uint32_t n = pos - c0 + 1u;
        const uint32_t ps = ink_attn_part_size(n);
        const uint32_t parts = (n + ps - 1u) / ps;
        EXPECT(got >= parts);
        if (parts > want) want = parts;
    }
    EXPECT(got == want);
    EXPECT(got <= INK_ATTN_PARTS);
}

inline void sweep_ink_window(uint32_t win, uint32_t local) {
    const uint32_t centers[] = {0u, 2047u, 4095u, 6143u};
    for (uint32_t base : centers) {
        const uint32_t lo = base > 8u ? base - 8u : 0u;
        for (uint32_t pos0 = lo; pos0 <= base + 8u; ++pos0) {
            for (uint32_t nb = 1u; nb <= 8u; ++nb) check_ink_parts(pos0, nb, win, local);
        }
    }
}

inline void test_ink_attn_max_parts_boundaries() {
    using namespace tona::metal;
    const uint32_t windows[] = {1024u, 2048u, 4096u};
    for (uint32_t local = 0u; local <= 1u; ++local) {
        for (uint32_t win : windows) sweep_ink_window(win, local);
    }
    // Global layer crossing 2048 -> 2049 cells: pos0 = 2047 (n = 2048, 64 parts), nb = 4 (last token n = 2051, 33).
    EXPECT(ink_attn_max_parts(2047u, 4u, 1024u, 0u) == 64u);
    EXPECT(ink_attn_max_parts(2047u, 0u, 1024u, 0u) == 0u);
}

inline void check_dflash_parts(uint32_t pos, uint32_t nb, uint32_t swa) {
    using namespace tona::metal;
    const uint32_t got = dflash_max_parts(pos, nb, swa);
    uint32_t want = 0u;
    for (uint32_t t = 0u; t < nb; ++t) {
        const uint32_t c0 = dflash_attn_c0(pos, swa, t);
        const uint32_t n_tot = (pos > c0 ? (pos - c0) : 0u) + nb;
        const uint32_t ps = dflash_part_size(n_tot);
        const uint32_t parts = (n_tot + ps - 1u) / ps;
        EXPECT(got >= parts);
        if (parts > want) want = parts;
    }
    EXPECT(got == want);
    EXPECT(got <= DF_ATTN_PARTS);
}

inline void sweep_dflash_swa(uint32_t swa) {
    const uint32_t centers[] = {0u, 4096u, 8192u, 12288u};
    for (uint32_t base : centers) {
        const uint32_t lo = base > 8u ? base - 8u : 0u;
        for (uint32_t pos = lo; pos <= base + 8u; ++pos) {
            for (uint32_t nb = 1u; nb <= 8u; ++nb) check_dflash_parts(pos, nb, swa);
        }
    }
}

inline void test_dflash_max_parts_boundaries() {
    using namespace tona::metal;
    // Sweep across n_tot = 4096*k boundaries where dflash_part_size(n) jumps 64 -> 128 and parts drops 64 -> 33.
    const uint32_t swas[] = {0u, 4096u, 8192u};
    for (uint32_t swa : swas) sweep_dflash_swa(swa);
    // Concrete SWA regression: pos = 4096, nb = 8, swa = 4096 -> t = 0 has n_tot = 4103 (33 parts), t = 7 has 4096
    // (64).
    EXPECT(dflash_max_parts(4096u, 8u, 4096u) == 64u);
    EXPECT(dflash_max_parts(4096u, 0u, 4096u) == 0u);
}

// Reference step for ple_mix ring read/write + conv output for a single channel.
inline float ple_step_one(std::vector<float>& ring, uint32_t& start, uint32_t kconv, uint32_t dil, float normed,
                          const float* conv_w) {
    using namespace tona::metal;
    const uint32_t cap = static_cast<uint32_t>(ring.size());
    float acc = 0.0f;
    for (uint32_t k = 0u; k < kconv; ++k) {
        const uint32_t back = (kconv - 1u - k) * dil;
        const float x = (back == 0u) ? normed : ring[ple_ring_back_slot(start, back, cap)];
        acc += conv_w[k] * x;
    }
    ring[start] = normed;
    start = ple_ring_slot(start, 1u, cap);
    return acc;
}

inline void test_ple_ring_rollback_matches_single_token() {
    using namespace tona::metal;
    constexpr uint32_t kConv = 4u;
    constexpr uint32_t kDil = 2u;  // hist = (4 - 1) * 2 = 6 < BMAX = 8
    constexpr uint32_t kBmax = 8u;
    const uint32_t cap = ple_ring_cap(kConv, kDil, kBmax);
    EXPECT(cap == 14u);
    EXPECT(ple_ring_cap(1u, kDil, kBmax) == kBmax);

    const float conv_w[kConv] = {0.25f, -0.5f, 0.75f, 1.25f};
    const std::vector<float> prefix = {1.1f, -2.2f, 3.3f, -4.4f, 5.5f, -6.6f, 7.7f, -8.8f, 9.9f};
    const std::vector<float> draft = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f, 70.0f, 80.0f};
    const std::vector<float> suffix = {-1.5f, 2.5f, -3.5f, 4.5f, -5.5f, 6.5f, -7.5f, 8.5f};

    for (uint32_t m = 1u; m < kBmax; ++m) {
        // Reference: token-by-token (nb = 1) over prefix + draft[0..m) + suffix.
        std::vector<float> ref_ring(cap, 0.0f);
        uint32_t ref_start = 0u;
        for (float v : prefix) (void)ple_step_one(ref_ring, ref_start, kConv, kDil, v, conv_w);
        std::vector<float> ref_out;
        ref_out.reserve(m + suffix.size());
        for (uint32_t t = 0u; t < m; ++t)
            ref_out.push_back(ple_step_one(ref_ring, ref_start, kConv, kDil, draft[t], conv_w));
        const uint32_t ref_start_after_m = ref_start;
        for (float v : suffix) ref_out.push_back(ple_step_one(ref_ring, ref_start, kConv, kDil, v, conv_w));

        // Speculative verify of nb = 8 followed by restore_after(m, nb, cap) and suffix.
        std::vector<float> live_ring(cap, 0.0f);
        uint32_t live_start = 0u;
        for (float v : prefix) (void)ple_step_one(live_ring, live_start, kConv, kDil, v, conv_w);
        const std::vector<float> backup_ring = live_ring;
        const uint32_t backup_start = live_start;

        std::vector<float> got_out;
        got_out.reserve(m + suffix.size());
        for (uint32_t t = 0u; t < kBmax; ++t) {
            const float y = ple_step_one(live_ring, live_start, kConv, kDil, draft[t], conv_w);
            if (t < m) got_out.push_back(y);
        }
        // Mirror seq.mm restore_after(cb, s, m, nb, ring_cap).
        for (uint32_t t = m; t < kBmax; ++t) {
            const uint32_t slot = ple_ring_slot(backup_start, t, cap);
            live_ring[slot] = backup_ring[slot];
        }
        live_start = ple_ring_slot(backup_start, m, cap);
        EXPECT(live_start == ref_start_after_m);
        for (float v : suffix) got_out.push_back(ple_step_one(live_ring, live_start, kConv, kDil, v, conv_w));
        EXPECT(live_start == ref_start);

        EXPECT(got_out.size() == ref_out.size());
        for (size_t i = 0; i < ref_out.size(); ++i) EXPECT(got_out[i] == ref_out[i]);
        for (size_t i = 0; i < cap; ++i) EXPECT(live_ring[i] == ref_ring[i]);
    }
}

inline void test_attn_slice_alignment_and_env() {
    using tona::metal::attn_slice_from_env;
    using tona::metal::AttnSliceSizer;

    EXPECT(AttnSliceSizer::align_fixed(0u) == 0u);
    const struct {
        uint32_t in;
        uint32_t want;
    } cases[] = {
        {1u, 16u},  {8u, 16u},   {15u, 16u},   {16u, 16u},   {17u, 16u},     {31u, 16u},
        {32u, 32u}, {100u, 96u}, {512u, 512u}, {513u, 512u}, {2048u, 2048u}, {4096u, 2048u},
    };
    for (const auto& c : cases) {
        EXPECT(AttnSliceSizer::align_fixed(c.in) == c.want);
        const AttnSliceSizer s(c.in);
        const uint32_t got = s.next(0, AttnSliceSizer::kMaxSlice);
        EXPECT(got == c.want);
        EXPECT(got % AttnSliceSizer::kAlign == 0u);
        EXPECT(got >= AttnSliceSizer::kAlign && got <= AttnSliceSizer::kMaxSlice);
        // Partial final chunk smaller than kAlign returns rem directly.
        EXPECT(s.next(64, 7) == 7u);
    }

    tona::test::unset_env("TONA_METAL_ATTN_SLICE");
    EXPECT(attn_slice_from_env() == 0u);
    tona::test::set_env("TONA_METAL_ATTN_SLICE", "0");
    EXPECT(attn_slice_from_env() == 0u);
    tona::test::set_env("TONA_METAL_ATTN_SLICE", "-5");
    EXPECT(attn_slice_from_env() == 0u);
    tona::test::set_env("TONA_METAL_ATTN_SLICE", "1");
    EXPECT(attn_slice_from_env() == 16u);
    tona::test::set_env("TONA_METAL_ATTN_SLICE", "100");
    EXPECT(attn_slice_from_env() == 96u);
    tona::test::set_env("TONA_METAL_ATTN_SLICE", "513");
    EXPECT(attn_slice_from_env() == 512u);
    tona::test::set_env("TONA_METAL_ATTN_SLICE", "999999");
    EXPECT(attn_slice_from_env() == AttnSliceSizer::kMaxSlice);
    tona::test::unset_env("TONA_METAL_ATTN_SLICE");
}

// Every slice opens its own "attend" part, and after the last slice exactly one kAfterAttend part follows, so the work
// after the attention never lands in a buffer the sizer reads; with one slice too
inline void test_attn_slice_after_attend() {
    using namespace tona::metal;
    for (const uint32_t nb : {200u, 10u}) {
        const AttnSliceSizer s(64);
        std::vector<std::string> opened;
        uint32_t covered = 0, slices = 0;
        for_each_attn_slice(
            s, 1000, nb, [&](const char* n, uint64_t, uint32_t) { opened.emplace_back(n); },
            [&](uint32_t t, uint32_t sl) {
                EXPECT(t == covered);
                covered += sl, ++slices;
            });
        EXPECT(covered == nb);
        EXPECT(opened.size() == slices + 1u);
        EXPECT(opened.back() == kAfterAttend);
        for (uint32_t i = 0; i < slices; ++i) EXPECT(opened[i] == kAttend);
    }
}

// The automatic context with Ornith's trial numbers on the M1 Max (21.70 GB mapped, 0.97 GB fixed, 22,528 bytes per
// position; research/measurements/2026-12-24-mac-auto-context.md): beside 3.6 GB of other programs 9,216 positions,
// on an idle desktop the 143,360 asked; whole K, never above the ask, one grain when nothing fits
inline void test_auto_ctx_fit() {
    using namespace tona::metal;
    const CtxCost ornith{972000000, 22528};
    const int64_t held = 21703000000;
    EXPECT(fit_ctx(143360, ornith, held, 22919000000) == 9216);  // 10 grains fit, one is the margin
    EXPECT(fit_ctx(143360, ornith, held, 25936000000) == 143360);
    EXPECT(fit_ctx(143360, ornith, held, 20000000000) == kCtxGrain);
    EXPECT(fit_ctx(143360, CtxCost{972000000, 0}, held, 1) == 143360);
    for (int64_t usable = 22000000000; usable < 27000000000; usable += 333333333) {
        const int64_t c = fit_ctx(262144, ornith, held, usable);
        EXPECT(c % kCtxGrain == 0 && c <= 262144);
        EXPECT(c == kCtxGrain || held + ornith.fixed + (c + kCtxGrain) * ornith.per_pos <= usable);
    }
}

// A cancelled command buffer shrinks the next slice at that depth below the 0.25 s target, from the first sample on
// and after a learned rate that predicted it short
inline void test_attn_slice_failed() {
    using tona::metal::AttnSliceSizer;
    AttnSliceSizer fresh;
    fresh.failed(65536, 2048, 2.175);  // a 2.2 s buffer at 64K, 4 times the 0.5 s limit
    const uint32_t a = fresh.next(65536, 2048);
    EXPECT(a <= 2048.0 * 0.25 / 2.175 + AttnSliceSizer::kAlign && a >= AttnSliceSizer::kMinSlice);
    AttnSliceSizer learned;
    learned.observe(1024, 2048, 0.001);  // fast at a shallow depth: the next would be a full slice
    EXPECT(learned.next(65536, 2048) == 2048u);
    learned.failed(65536, 2048, std::nan(""));  // no GPU time from the failed buffer: 0.8 s assumed
    EXPECT(learned.next(65536, 2048) <= 2048.0 * 0.25 / 0.8);
}

inline void test_mv_experts_params() {
    using tona::metal::make_mv_experts_params;
    using tona::metal::MvExpertsSpec;
    using tona::metal::MvParams;

    // Ungrouped routed expert dispatch: use_ids = 1, tokens = 0.
    const MvParams ungrouped = make_mv_experts_params(MvExpertsSpec{
        .rows = 1024u,
        .k = 2048u,
        .row_bytes = 1152u,
        .ebytes = 1179648u,
        .xstride = 2048u,
        .xdiv = 8u,
        .mvg_split = 0u,
    });
    EXPECT(ungrouped.rows == 1024u && ungrouped.k == 2048u && ungrouped.row_bytes == 1152u);
    EXPECT(ungrouped.ebytes == 1179648u && ungrouped.xstride == 2048u);
    EXPECT(ungrouped.use_ids == 1u && ungrouped.xdiv == 8u && ungrouped.tokens == 0u);

    // Grouped dispatch (mvg / mvg_swiglu_q4k): use_ids stays 1 and mvg_split goes into tokens (never swapped).
    const MvParams grouped = make_mv_experts_params(MvExpertsSpec{
        .rows = 1024u,
        .k = 2048u,
        .row_bytes = 1152u,
        .ebytes = 1179648u,
        .xstride = 2048u,
        .xdiv = 8u,
        .mvg_split = 2u,
    });
    EXPECT(grouped.rows == 1024u && grouped.k == 2048u && grouped.row_bytes == 1152u);
    EXPECT(grouped.ebytes == 1179648u && grouped.xstride == 2048u);
    EXPECT(grouped.use_ids == 1u && grouped.xdiv == 8u && grouped.tokens == 2u);

    // Mirror mvg_swiglu_q4k slice indexing over P.tokens: 5 slots for one expert split into 3 disjoint glist entries.
    const int off0 = 10;
    const int off1 = 15;
    const int split = static_cast<int>(grouped.tokens);
    int covered = 0;
    for (int chunk = 0; chunk < 3; ++chunk) {
        const int at = off0 + chunk * split;
        const int end = split ? std::min(off1, at + split) : off1;
        EXPECT(at == off0 + covered);
        covered += end - at;
    }
    EXPECT(covered == off1 - off0);
}

inline tona::metal::ArenaLru make_test_arena_lru() {
    tona::metal::ArenaLru cache;
    cache.reset(2, 8, 2);
    for (uint32_t l = 0; l < 2; ++l)
        for (int s = 0; s < 2; ++s) cache.coff[(size_t)l * 2 + (size_t)s] = 1000ull + l * 100ull + (uint64_t)s * 10ull;
    return cache;
}

inline void test_arena_txn_lru_rollback() {
    using namespace tona::metal;
    ArenaLru cache = make_test_arena_lru();
    int ev0 = -1, ev1 = -1;
    uint64_t at0 = 0, at1 = 0;
    const int s0 = cache.stage_slot(0, 1, &ev0, &at0);
    const int s1 = cache.stage_slot(0, 1, &ev1, &at1);
    EXPECT(s0 == 0);
    EXPECT(s1 == 1);
    EXPECT(ev0 == -1);
    EXPECT(ev1 == -1);
    EXPECT(at0 == 1000ull);
    EXPECT(at1 == 1010ull);
    // Before commit, staged experts must not be visible as cache hits.
    EXPECT(cache.lookup(0, 3) == -1);
    EXPECT(cache.lookup(0, 5) == -1);
    EXPECT(cache.cexp[0] == -1);
    EXPECT(cache.cexp[1] == -1);
    // Failed read_pieces() rolls back: slots become free and immediately reusable.
    cache.rollback({{0, 3, s0, at0}, {0, 5, s1, at1}});
    EXPECT(cache.lookup(0, 3) == -1);
    EXPECT(cache.lookup(0, 5) == -1);
    EXPECT(cache.ctick[0] == 0);
    EXPECT(cache.ctick[1] == 0);
}

inline void test_arena_txn_lru_commit_and_evict_rollback() {
    using namespace tona::metal;
    ArenaLru cache = make_test_arena_lru();
    int ev0 = -1, ev1 = -1;
    uint64_t at0 = 0, at1 = 0;
    const int c0 = cache.stage_slot(0, 2, &ev0, &at0);
    const int c1 = cache.stage_slot(0, 2, &ev1, &at1);
    cache.commit({{0, 3, c0, at0}, {0, 5, c1, at1}}, 2);
    EXPECT(cache.lookup(0, 3) == 0);
    EXPECT(cache.lookup(0, 5) == 1);
    EXPECT(cache.cexp[0] == 3);
    EXPECT(cache.cexp[1] == 5);

    // Touch expert 3, then simulate failed prefetch of expert 7 displacing expert 5 (slot 1).
    EXPECT(cache.touch(0, 3, 3) == 1000ull);
    int evicted = -1;
    uint64_t at2 = 0;
    const int v = cache.stage_slot(0, 3, &evicted, &at2);
    EXPECT(v == 1);
    EXPECT(evicted == 5);
    EXPECT(at2 == 1010ull);
    EXPECT(cache.lookup(0, 5) == -1);
    EXPECT(cache.lookup(0, 7) == -1);
    EXPECT(cache.lookup(0, 3) == 0);
    cache.rollback({{0, 7, v, at2}});
    EXPECT(cache.lookup(0, 7) == -1);
    EXPECT(cache.lookup(0, 5) == -1);
    EXPECT(cache.lookup(0, 3) == 0);
    EXPECT(cache.cexp[1] == -1);
    EXPECT(cache.ctick[1] == 0);
}

inline void test_arena_abort_table_and_pin_commit() {
    using namespace tona::metal;
    constexpr uint32_t kLayers = 2, kExperts = 4;
    std::vector<uint64_t> tab((size_t)kLayers * 3u * kExperts, 0x123456789abcdef0ull);
    arena_zero_table(tab.data(), kLayers, kExperts);
    for (uint64_t addr : tab) EXPECT(addr == 0u);
    arena_zero_table(nullptr, kLayers, kExperts);

    std::vector<uint8_t> pin_ok = {0, 0, 1, 0};
    EXPECT(pin_ok[0] == 0);
    EXPECT(pin_ok[1] == 0);
    EXPECT(pin_ok[2] == 1);
    EXPECT(pin_ok[3] == 0);
    arena_commit_pins(pin_ok, {0, 3, -1, 99});
    EXPECT(pin_ok[0] == 1);
    EXPECT(pin_ok[1] == 0);
    EXPECT(pin_ok[2] == 1);
    EXPECT(pin_ok[3] == 1);
}

inline void run_all() {
    test_attn_gparts_boundaries();
    test_ink_attn_max_parts_boundaries();
    test_dflash_max_parts_boundaries();
    test_ple_ring_rollback_matches_single_token();
    test_attn_slice_alignment_and_env();
    test_attn_slice_failed();
    test_attn_slice_after_attend();
    test_auto_ctx_fit();
    test_mv_experts_params();
    test_arena_txn_lru_rollback();
    test_arena_txn_lru_commit_and_evict_rollback();
    test_arena_abort_table_and_pin_commit();
}

}  // namespace test_metal_params
