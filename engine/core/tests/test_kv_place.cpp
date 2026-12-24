// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// backend/kv_place.h: how much of the KV cache sits in VRAM, by position, for a budget, and what that leaves in RAM
#include "core/memory/kv_place.h"
#include "testing/test_support.h"

namespace {

using namespace tona::backend;
constexpr int64_t ctx = 262144;
constexpr int64_t G = 1000000000, reserve = 1073741824;

void test_plan_shapes() {
    // Rows of Ornith (2 KV heads of 256): int8 with scales on HIP, F16 on CUDA
    EXPECT(kv_row_int8(2, 256) == 1152);
    EXPECT(kv_row_f16(2, 256) == 2048);
    EXPECT(kv_row_f16(2, 256) * 9 == kv_row_int8(2, 256) * 16);  // F16 is 1.78 times the int8 row

    const size_t row8 = kv_row_int8(2, 256);
    const size_t buf8 = (size_t)ctx * row8;
    KvSplit p = KvSplit::plan({10, 1, ctx, row8}, 11 * buf8);
    EXPECT(p.hot == ctx && !p.mtp_host && p.host_frac == 0.0 && p.fast_ctx(ctx) == ctx);

    p = KvSplit::plan({10, 1, ctx, row8}, 2400000000ull);
    EXPECT(!p.mtp_host && p.hot % 256 == 0 && p.hot > 160000 && p.hot < 190000);
    EXPECT((size_t)p.hot * row8 * 10 + buf8 <= 2400000000ull);
    EXPECT(p.cells_in_vram(3, 10, ctx) == p.hot && p.cells_in_vram(10, 10, ctx) == ctx);

    p = KvSplit::plan({10, 1, ctx, row8}, buf8 / 2);
    EXPECT(p.mtp_host && p.hot > 0 && p.cells_in_vram(10, 10, ctx) == 0);
    p = KvSplit::plan({10, 0, ctx, row8}, (size_t)10 * 1000 * row8);
    EXPECT(p.hot == 0 && p.host_frac == 1.0 && p.fast_ctx(ctx) == 0);
    EXPECT(KvSplit::plan({0, 0, ctx, row8}, 1).host_frac == 0.0);
    EXPECT(!KvSplit{}.planned() && KvSplit{}.fast_ctx(ctx) == ctx);
}

void test_policy_budgets() {
    const size_t row8 = kv_row_int8(2, 256), row16 = kv_row_f16(2, 256);
    // The Ornith-family budget on a 16 GB card (13.9 GB free after the reserve): the same VRAM, the two rows
    const KvPolicy pol = kOrnithFamilyKvPolicy;
    const size_t b8 = KvSplit::default_budget({10, 1, ctx, row8}, 15 * G, reserve, pol);
    EXPECT(b8 == ((size_t)10 * 128000 + (size_t)ctx) * row8);
    const KvSplit h8 = KvSplit::plan({10, 1, ctx, row8}, b8);
    EXPECT(h8.hot >= 127744 && h8.hot <= 128000 && !h8.mtp_host);
    // The same card in F16 (CUDA before int8): the 13.5 % cap holds 1.78 times fewer cells, and the whole MTP layer
    // takes 0.54 GB of it. 16 GB card (13.9 GB free after the reserve): 65,536 cells against HIP's 128,000
    const size_t b16 = KvSplit::default_budget({10, 1, ctx, row16}, 15 * G, reserve, pol);
    const KvSplit h16 = KvSplit::plan({10, 1, ctx, row16}, b16);
    EXPECT(b16 == (size_t)(0.135 * (15 * G - reserve)) && h16.hot == 65536);
    // 24 GB and more (cap above the want of 3.16 GB): F16 covers the 128,000 cells too, with 1.78 times the VRAM
    const size_t b24 = KvSplit::default_budget({10, 1, ctx, row16}, 30 * G, reserve, pol);
    EXPECT(b24 == ((size_t)10 * 128000 + (size_t)ctx) * row16);
    EXPECT(KvSplit::plan({10, 1, ctx, row16}, b24).hot >= 127744);
    // Under the cap the same VRAM holds 9/16 of the cells in F16 (8 GB card)
    const size_t c8 = KvSplit::default_budget({10, 1, ctx, row8}, 8 * G, reserve, pol);
    const size_t c16 = KvSplit::default_budget({10, 1, ctx, row16}, 8 * G, reserve, pol);
    EXPECT(c8 == c16 && c8 == (size_t)(0.135 * (8 * G - reserve)));
    const KvSplit s8 = KvSplit::plan({10, 1, ctx, row8}, c8), s16 = KvSplit::plan({10, 1, ctx, row16}, c16);
    EXPECT(s8.hot == 54784 && s16.hot == 19200);  // the MTP layer is a larger share of the F16 budget
    EXPECT(KvSplit::default_budget({10, 1, ctx, row8}, 500000000, reserve, pol) == 0);
    EXPECT(KvSplit::default_budget({10, 1, 70000, row16}, 15 * G, reserve, pol) == (size_t)11 * 70000 * row16);
}

void test_pinned_ram() {
    const size_t row16 = kv_row_f16(2, 256);
    const KvPolicy pol = kOrnithFamilyKvPolicy;
    const size_t b16 = KvSplit::default_budget({10, 1, ctx, row16}, 15 * G, reserve, pol);
    const KvSplit h16 = KvSplit::plan({10, 1, ctx, row16}, b16);
    // Pinned RAM of the cold cells, and the context a RAM budget allows
    const KvLayout lay{10, 1, ctx, row16};
    EXPECT(h16.cold_bytes(lay) == (size_t)10 * (ctx - h16.hot) * row16);
    EXPECT(KvSplit::plan({10, 1, ctx, row16}, 11 * (size_t)ctx * row16).cold_bytes(lay) == 0);
    EXPECT(max_ctx_for_cold_ram(lay, h16.hot, 100 * (size_t)G, ctx) == ctx);
    const int64_t fit = max_ctx_for_cold_ram(lay, h16.hot, 4 * (size_t)G, ctx);  // 4 GB: 195K cold cells
    EXPECT(fit > h16.hot && fit < ctx && fit % 256 == 0);
    EXPECT(h16.cold_bytes({10, 1, fit, row16}) <= 4 * (size_t)G);
    EXPECT(max_ctx_for_cold_ram(lay, h16.hot, 0, ctx) == h16.hot / 256 * 256);
    EXPECT(max_ctx_for_cold_ram({0, 0, ctx, row16}, 0, 0, ctx) == ctx);
}

// int8 rows next to an MTP cache that keeps F16 rows (CUDA): the MTP bytes use their own row
void test_mtp_row() {
    const size_t row8 = kv_row_int8(2, 256), row16 = kv_row_f16(2, 256);
    const KvLayout same{10, 1, ctx, row8}, own{10, 1, ctx, row8, row16};
    EXPECT(same.mtp_bytes_per_cell() == row8 && own.mtp_bytes_per_cell() == row16);
    const KvPolicy pol{128000, 0.135};
    const size_t want_same = KvSplit::default_budget(same, 100 * G, 0, pol);
    const size_t want_own = KvSplit::default_budget(own, 100 * G, 0, pol);
    EXPECT(want_own - want_same == (size_t)ctx * (row16 - row8));
    EXPECT(KvSplit::plan(own, want_own).hot >= 128000 && KvSplit::plan(same, want_same).hot >= 128000);
    EXPECT(max_ctx_for_cold_ram(own, 0, 2 * (size_t)G, ctx) < max_ctx_for_cold_ram(same, 0, 2 * (size_t)G, ctx));
}

}  // namespace

int main() {
    test_plan_shapes();
    test_policy_budgets();
    test_pinned_ram();
    test_mtp_row();
    return tona::test::finish("kv_place");
}
