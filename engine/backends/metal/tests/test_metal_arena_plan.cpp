// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests (Linux and macOS, no Metal SDK required) for Metal expert-arena planning convergence,
// staging buffer bounds checks, and Metal DFlash / LiLiCorr GGUF hyperparameter validation.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/metal/arena_plan.h"
#include "backends/metal/models/nemotron_h/dflash_hparams.h"
#include "gguf/gguf.h"
#include "testing/test_support.h"

namespace {

using tona::metal::arena_alloc_staging;
using tona::metal::ArenaPlan;
using tona::metal::ArenaPlanInput;
using tona::metal::PieceWindow;
using tona::metal::plan_arena;
using tona::metal::plan_drop_cache_end;
using tona::metal::plan_piece_window;
using tona::metal::nh::DF_BMAX;
using tona::metal::nh::read_metal_dflash_hparams;
using tona::metal::nh::read_metal_lilicorr_params;
using tona::metal::nh::validate_metal_lilicorr_dims;
using tona::test::GgufWriter;
using tona::test::TempDir;
using tona::test::throws;

void verify_plan_invariants(const ArenaPlanInput& in, const ArenaPlan& p) {
    std::vector<size_t> pinned(in.layers, 0);
    std::vector<uint8_t> seen((size_t)in.layers * in.experts, 0);
    uint64_t pin_bytes = 0;
    for (const auto& [l, e] : p.pins) {
        EXPECT(l < in.layers && e >= 0 && (uint32_t)e < in.experts);
        const size_t idx = (size_t)l * in.experts + (size_t)e;
        EXPECT(!seen[idx]);
        seen[idx] = 1;
        pinned[l]++;
        pin_bytes += in.span[l];
    }
    EXPECT(p.pinned_bytes == pin_bytes);
    uint64_t need_staging = 0, max_layer = 0;
    for (uint32_t l = 0; l < in.layers; l++) {
        const size_t cold = in.all_cold ? (size_t)in.experts : (size_t)in.experts - pinned[l];
        need_staging = std::max<uint64_t>(need_staging, (uint64_t)cold * in.span[l]);
        max_layer = std::max<uint64_t>(max_layer, (uint64_t)in.experts * in.span[l]);
    }
    EXPECT(p.staging_bytes == need_staging);
    if (in.budget >= 0 && (uint64_t)in.budget >= p.cache_bytes + max_layer)
        EXPECT(p.total_bytes() <= (uint64_t)in.budget);
}

void test_uniform_48x512_near_full() {
    constexpr uint32_t L = 48, E = 512;
    constexpr uint64_t S = 2ull << 20;
    const uint64_t all_pins = (uint64_t)L * E * S;

    // Budget 10*S below all_pins (lru = 0): fixed-point loop stalls on layer 47; monotonic trim must converge
    ArenaPlanInput in0{
        L, E,    std::vector<uint64_t>(L, S), std::vector<uint32_t>((size_t)L * E, 1), (int64_t)(all_pins - 10 * S),
        0, false};
    const ArenaPlan p0 = plan_arena(in0);
    verify_plan_invariants(in0, p0);
    EXPECT(p0.total_bytes() <= (uint64_t)in0.budget);
    EXPECT(p0.staging_bytes == E * S);
    EXPECT(p0.pins.size() == (size_t)(L - 1) * E - 10);

    // Same with non-zero LRU cache (4 slots/layer -> cache 192*S < 512*S so lru stays 4)
    const uint64_t cache4 = (uint64_t)L * 4 * S;
    ArenaPlanInput in4{L,
                       E,
                       std::vector<uint64_t>(L, S),
                       std::vector<uint32_t>((size_t)L * E, 1),
                       (int64_t)(all_pins + cache4 - 10 * S),
                       4,
                       false};
    const ArenaPlan p4 = plan_arena(in4);
    verify_plan_invariants(in4, p4);
    EXPECT(p4.lru == 4 && p4.cache_bytes == cache4);
    EXPECT(p4.total_bytes() <= (uint64_t)in4.budget);
    EXPECT(p4.staging_bytes == E * S);
    EXPECT(p4.pins.size() == (size_t)(L - 1) * E - 10);
}

void test_concentrated_tail_and_heterogeneous() {
    constexpr uint32_t L = 48, E = 512;
    constexpr uint64_t S = 2ull << 20;
    std::vector<uint32_t> profile((size_t)L * E, 10000);
    // Concentrate the least-used tail in layer 3 so trimming drops layer 3's pins first
    for (uint32_t e = 0; e < E; e++) profile[(size_t)3 * E + e] = 1 + e;
    const uint64_t all_pins = (uint64_t)L * E * S;
    const uint64_t cache4 = (uint64_t)L * 4 * S;
    ArenaPlanInput in{L, E, std::vector<uint64_t>(L, S), profile, (int64_t)(all_pins + cache4 - 10 * S), 4, false};
    const ArenaPlan p = plan_arena(in);
    verify_plan_invariants(in, p);
    EXPECT(p.total_bytes() <= (uint64_t)in.budget);
    EXPECT(p.staging_bytes == E * S);
    for (const auto& [l, e] : p.pins) EXPECT(l != 3);

    // Heterogeneous per-layer spans with skewed per-layer counts
    const std::vector<uint64_t> spans = {1ull << 20, 3ull << 20, 2ull << 20, 4ull << 20};
    std::vector<uint32_t> hprof(size_t{4} * 32, 0);
    for (uint32_t l = 0; l < 4; l++)
        for (uint32_t e = 0; e < 32; e++) hprof[(size_t)l * 32 + e] = (l == 3 ? 1u : 100u) + e;
    uint64_t sum = 0;
    for (uint64_t sp : spans) sum += 32 * sp;
    ArenaPlanInput hin{4, 32, spans, hprof, (int64_t)(sum - (5ull << 20)), 0, false};
    const ArenaPlan hp = plan_arena(hin);
    verify_plan_invariants(hin, hp);
    EXPECT(hp.total_bytes() <= (uint64_t)hin.budget);
}

void test_tiny_budget_and_all_cold() {
    constexpr uint32_t L = 4, E = 16;
    const std::vector<uint64_t> spans = {1024, 4096, 2048, 8192};
    const std::vector<uint32_t> prof((size_t)L * E, 1);

    for (int64_t b : {(int64_t)-1, (int64_t)0, (int64_t)((uint64_t)E * 4096ull)}) {
        ArenaPlanInput in{L, E, spans, prof, b, 2, false};
        const ArenaPlan p = plan_arena(in);
        verify_plan_invariants(in, p);
        EXPECT(p.pins.empty() && p.staging_bytes == (uint64_t)E * 8192ull);
    }

    ArenaPlanInput ac{L, E, spans, prof, (int64_t)((uint64_t)E * 8192ull + 6ull * 4096ull), 0, true};
    const ArenaPlan pac = plan_arena(ac);
    verify_plan_invariants(ac, pac);
    EXPECT(pac.staging_bytes == (uint64_t)E * 8192ull && pac.total_bytes() <= (uint64_t)ac.budget);
}

void test_staging_alloc_bounds() {
    constexpr uint64_t kCap = 3ull * 256ull;
    uint64_t staging = 1000;
    EXPECT(arena_alloc_staging(staging, 1000, kCap, 256) == 1000);
    EXPECT(arena_alloc_staging(staging, 1000, kCap, 256) == 1256);
    EXPECT(arena_alloc_staging(staging, 1000, kCap, 256) == 1512);
    EXPECT(staging == 1768);
    // Overflow must throw before advancing staging
    EXPECT(throws([&] { (void)arena_alloc_staging(staging, 1000, kCap, 256); }));
    EXPECT(staging == 1768);
    uint64_t low = 999;
    EXPECT(throws([&] { (void)arena_alloc_staging(low, 1000, kCap, 256); }));
    uint64_t zero = 1000;
    EXPECT(throws([&] { (void)arena_alloc_staging(zero, 1000, 0, 256); }));
}

void test_piece_window_clamping() {
    constexpr uint64_t kPage = 16384;
    const auto mslot_for = [](uint64_t expert_bytes) { return ((expert_bytes + kPage - 1) / kPage) * kPage + kPage; };

    // Non-page-aligned shard where the final expert ends at EOF (file_size % 16384 != 0).
    constexpr uint64_t kUnalignedEof = 3 * kPage + 848;  // 50000
    constexpr uint64_t kExpertBytes = 10000;
    constexpr uint64_t kAtEof = kUnalignedEof - kExpertBytes;
    const PieceWindow eof = plan_piece_window(kAtEof, kExpertBytes, kPage, kUnalignedEof);
    EXPECT(eof.file_at == 2 * kPage && eof.file_at % kPage == 0);
    EXPECT(eof.file_at + eof.bytes == kUnalignedEof);
    EXPECT(eof.skew == kAtEof - eof.file_at);
    EXPECT(eof.bytes >= eof.skew + kExpertBytes);
    EXPECT(eof.bytes <= mslot_for(kExpertBytes));

    // Expert ending within < kPage of non-page-aligned EOF clamps to file_size.
    const PieceWindow near_eof = plan_piece_window(kAtEof, 9500, kPage, kUnalignedEof);
    EXPECT(near_eof.file_at == 2 * kPage && near_eof.file_at + near_eof.bytes == kUnalignedEof);
    EXPECT(near_eof.bytes >= near_eof.skew + 9500 && near_eof.bytes <= mslot_for(9500));

    // Sub-page shard clamps to file_size without exceeding mslot.
    const PieceWindow sub = plan_piece_window(1024, 3072, kPage, 4096);
    EXPECT(sub.file_at == 0 && sub.bytes == 4096 && sub.skew == 1024);
    EXPECT(sub.bytes <= mslot_for(3072));

    // Page-aligned EOF and mid-file experts keep the unchanged full page-rounded window.
    const PieceWindow aligned = plan_piece_window(40000, 4 * kPage - 40000, kPage, 4 * kPage);
    EXPECT(aligned.file_at == 2 * kPage && aligned.bytes == 2 * kPage && aligned.skew == 40000 - 2 * kPage);
    const PieceWindow mid = plan_piece_window(40000, kExpertBytes, kPage, 8 * kPage);
    EXPECT(mid.file_at == 2 * kPage && mid.bytes == 2 * kPage && mid.skew == 40000 - 2 * kPage);

    // Near UINT64_MAX must not overflow when rounding up.
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const PieceWindow hi = plan_piece_window(kMax - 100, 100, kPage, kMax);
    EXPECT(hi.file_at % kPage == 0 && hi.file_at + hi.bytes == kMax && hi.skew + 100 == hi.bytes);

    // Out-of-bounds or invalid page size throws.
    EXPECT(throws([&] { (void)plan_piece_window(0, 100, 0, 1000); }));
    EXPECT(throws([&] { (void)plan_piece_window(1001, 0, kPage, 1000); }));
    EXPECT(throws([&] { (void)plan_piece_window(900, 101, kPage, 1000); }));
    EXPECT(throws([&] { (void)plan_piece_window(kMax - 10, 20, kPage, kMax); }));
}

void test_drop_cache_end() {
    constexpr uint64_t kPage = 16384;
    // Sub-page EOF window: no inner whole page, zero unsigned underflow.
    EXPECT(plan_drop_cache_end(0, 4096, kPage) == 0);
    // Single-page windows at offset 0 and at a non-zero page exclude the single (possibly shared) page.
    EXPECT(plan_drop_cache_end(0, kPage, kPage) == 0);
    EXPECT(plan_drop_cache_end(2 * kPage, kPage, kPage) == 2 * kPage);
    // Multi-page page-aligned window excludes the final page.
    EXPECT(plan_drop_cache_end(2 * kPage, 3 * kPage, kPage) == 4 * kPage);
    // Multi-page clamped non-page-aligned EOF window stays page-aligned and excludes the partial final page.
    const uint64_t eof_end = plan_drop_cache_end(2 * kPage, kPage + 848, kPage);
    EXPECT(eof_end == 3 * kPage && eof_end % kPage == 0);
    // Two-page partial window from offset 0 drops only page 0.
    EXPECT(plan_drop_cache_end(0, kPage + 3616, kPage) == kPage);
    // Partial final page at non-zero page excludes that page cleanly.
    EXPECT(plan_drop_cache_end(3 * kPage, 848, kPage) == 3 * kPage);
    // Degenerate inputs return 0 without overflow or division by zero.
    EXPECT(plan_drop_cache_end(0, 100, 0) == 0);
    EXPECT(plan_drop_cache_end(2 * kPage, 0, kPage) == 0);
    EXPECT(plan_drop_cache_end(std::numeric_limits<uint64_t>::max() - 10, 20, kPage) == 0);
}

void kv_u64(GgufWriter& w, const std::string& k, uint64_t v) {
    w.str(k);
    w.put<uint32_t>(10);  // GGUF_TYPE_UINT64
    w.put<uint64_t>(v);
}

struct DraftMeta {
    std::string arch = "dflash";
    uint64_t d = 256, n_head = 2, n_kv = 1, hd = 128, ff = 256, swa = 16;
    uint64_t block_size = 8, conv_k = 2, group = 16, rank = 0;
    std::vector<int32_t> target_layers{0, 1};
    uint64_t lc_hidden = 128, lc_topk = 8, lc_heads = 1, lc_layers = 2, lc_factor = 128, lc_mlp = 256;
};

std::string write_meta_gguf(const TempDir& dir, const std::string& file, const DraftMeta& m) {
    GgufWriter w;
    w.header(0, 20);
    w.kv_str("general.architecture", m.arch);
    kv_u64(w, "dflash.embedding_length", m.d);
    kv_u64(w, "dflash.attention.head_count", m.n_head);
    kv_u64(w, "dflash.attention.head_count_kv", m.n_kv);
    kv_u64(w, "dflash.attention.key_length", m.hd);
    kv_u64(w, "dflash.feed_forward_length", m.ff);
    kv_u64(w, "dflash.attention.sliding_window", m.swa);
    kv_u64(w, "dflash.block_size", m.block_size);
    kv_u64(w, "dflash.conv_kernel_size", m.conv_k);
    kv_u64(w, "dflash.conv_group_size", m.group);
    kv_u64(w, "dflash.selector_rank", m.rank);
    w.kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_f32("dflash.rope.freq_base", 10000.0f);
    w.kv_arr_i32("dflash.target_layers", m.target_layers);
    kv_u64(w, "lilicorr.hidden_size", m.lc_hidden);
    kv_u64(w, "lilicorr.candidate_topk", m.lc_topk);
    kv_u64(w, "lilicorr.num_heads", m.lc_heads);
    kv_u64(w, "lilicorr.num_layers", m.lc_layers);
    kv_u64(w, "lilicorr.factor_dim", m.lc_factor);
    kv_u64(w, "lilicorr.mlp_hidden_size", m.lc_mlp);
    w.align();
    const std::string path = (dir.path() / file).string();
    w.save(path);
    return path;
}

void test_metal_dflash_hparams_validation(const TempDir& dir) {
    const DraftMeta ok;
    const tona::Gguf g_ok(write_meta_gguf(dir, "df_ok.gguf", ok));
    const auto h = read_metal_dflash_hparams(g_ok, 256);
    EXPECT(h.n_head == 2 && h.n_kv == 1 && h.hd == 128 && h.block_size == 8 && h.has_lilicorr);

    const auto bad_df = [&](const std::string& name, auto mutate) {
        DraftMeta m = ok;
        mutate(m);
        const tona::Gguf g(write_meta_gguf(dir, name, m));
        EXPECT(throws([&] { (void)read_metal_dflash_hparams(g, 256); }));
    };
    bad_df("df_nh0.gguf", [](DraftMeta& m) { m.n_head = 0; });
    bad_df("df_nkv0.gguf", [](DraftMeta& m) { m.n_kv = 0; });
    bad_df("df_nkv_rem.gguf", [](DraftMeta& m) { m.n_head = 3, m.n_kv = 2; });
    bad_df("df_gqa33.gguf", [](DraftMeta& m) { m.n_head = 33, m.n_kv = 1; });
    bad_df("df_hd0.gguf", [](DraftMeta& m) { m.hd = 0; });
    bad_df("df_hd3.gguf", [](DraftMeta& m) { m.hd = 3; });
    bad_df("df_hd64.gguf", [](DraftMeta& m) { m.hd = 64; });
    bad_df("df_bs0.gguf", [](DraftMeta& m) { m.block_size = 0; });
    bad_df("df_bs1.gguf", [](DraftMeta& m) { m.block_size = 1; });
    bad_df("df_bs9.gguf", [](DraftMeta& m) { m.block_size = (uint64_t)DF_BMAX + 1; });
    bad_df("df_bs_u64.gguf", [](DraftMeta& m) { m.block_size = (1ull << 32) + 4ull; });
    bad_df("df_nh_hi.gguf", [](DraftMeta& m) { m.n_head = 0x8000000000000002ull; });
    bad_df("df_grp0.gguf", [](DraftMeta& m) { m.group = 0; });
    bad_df("df_tl0.gguf", [](DraftMeta& m) { m.target_layers.clear(); });

    using tona::metal::nh::check_dflash_target_layers;
    check_dflash_target_layers({0, 1, 3}, 4);
    check_dflash_target_layers({3, 0}, 4);
    EXPECT(throws([&] { check_dflash_target_layers({}, 4); }));
    EXPECT(throws([&] { check_dflash_target_layers({0}, 0); }));
    EXPECT(throws([&] { check_dflash_target_layers({-1, 1}, 4); }));
    EXPECT(throws([&] { check_dflash_target_layers({0, 4}, 4); }));
    EXPECT(throws([&] { check_dflash_target_layers({0, 99}, 4); }));
    EXPECT(throws([&] { check_dflash_target_layers({1, 1}, 4); }));
    EXPECT(throws([&] { check_dflash_target_layers({0, 2, 0}, 4); }));
}

void test_metal_lilicorr_hparams_validation(const TempDir& dir) {
    const DraftMeta ok;
    const tona::Gguf g_ok(write_meta_gguf(dir, "lc_ok.gguf", ok));
    const auto p = read_metal_lilicorr_params(g_ok, 256, 2, 8, 1e-6f);
    EXPECT(p.top_k == 8 && p.heads == 1 && p.hidden == 128 && p.slots() == 7);
    EXPECT(throws([&] { (void)read_metal_lilicorr_params(g_ok, 256, 2, 1, 1e-6f); }));
    EXPECT(throws([&] { (void)read_metal_lilicorr_params(g_ok, 256, 2, DF_BMAX + 1, 1e-6f); }));

    const auto bad_lc = [&](const std::string& name, auto mutate) {
        DraftMeta m = ok;
        mutate(m);
        const tona::Gguf g(write_meta_gguf(dir, name, m));
        EXPECT(throws([&] { (void)read_metal_lilicorr_params(g, 256, 2, 8, 1e-6f); }));
    };
    bad_lc("lc_k0.gguf", [](DraftMeta& m) { m.lc_topk = 0; });
    bad_lc("lc_k17.gguf", [](DraftMeta& m) { m.lc_topk = tona::metal::LC_TOPK_MAX + 1; });
    bad_lc("lc_k_u64.gguf", [](DraftMeta& m) { m.lc_topk = std::numeric_limits<uint64_t>::max(); });
    bad_lc("lc_h0.gguf", [](DraftMeta& m) { m.lc_heads = 0; });
    bad_lc("lc_hid0.gguf", [](DraftMeta& m) { m.lc_hidden = 0; });
    bad_lc("lc_hrem.gguf", [](DraftMeta& m) { m.lc_hidden = 128, m.lc_heads = 3; });
    bad_lc("lc_hd64.gguf", [](DraftMeta& m) { m.lc_hidden = 64, m.lc_heads = 1; });
    bad_lc("lc_l0.gguf", [](DraftMeta& m) { m.lc_layers = 0; });
    bad_lc("lc_f0.gguf", [](DraftMeta& m) { m.lc_factor = 0; });
    bad_lc("lc_mlp0.gguf", [](DraftMeta& m) { m.lc_mlp = 0; });
    bad_lc("lc_hid_u64.gguf", [](DraftMeta& m) { m.lc_hidden = 0x8000000000000080ull; });

    validate_metal_lilicorr_dims(p, p.top_k);
    validate_metal_lilicorr_dims(p, 131072);
    EXPECT(throws([&] { validate_metal_lilicorr_dims(p, 0); }));
    EXPECT(throws([&] { validate_metal_lilicorr_dims(p, -1); }));
    EXPECT(throws([&] { validate_metal_lilicorr_dims(p, p.top_k - 1); }));
    EXPECT(throws([&] { validate_metal_lilicorr_dims(p, (int64_t)std::numeric_limits<int32_t>::max() + 1); }));
    auto p_bad = p;
    p_bad.top_k = 0;
    EXPECT(throws([&] { validate_metal_lilicorr_dims(p_bad, 128); }));
    p_bad.top_k = tona::metal::LC_TOPK_MAX + 1;
    EXPECT(throws([&] { validate_metal_lilicorr_dims(p_bad, 128); }));
}

}  // namespace

int main() {
    return tona::test::run("metal_arena_plan", [] {
        const TempDir dir("metal_arena_plan");
        test_uniform_48x512_near_full();
        test_concentrated_tail_and_heterogeneous();
        test_tiny_budget_and_all_cold();
        test_staging_alloc_bounds();
        test_piece_window_clamping();
        test_drop_cache_end();
        test_metal_dflash_hparams_validation(dir);
        test_metal_lilicorr_hparams_validation(dir);
    });
}
