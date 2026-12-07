// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host unit tests for mid-group layer-boundary yielding (#205): safe points, resume-input flags, next MoE
// ordinal across uniform/hybrid/leading-dense architectures, residual + feature save sizing, and deadline cadence.
#include <cstdint>
#include <vector>

#include "backends/hip/kernels/prefill_order.h"
#include "backends/hip/kernels/prefill_yield.h"
#include "testing/test_support.h"

namespace {

using namespace tona::gpu;

void test_safe_points_and_resume() {
    // 5 layers, 3 chunks, layered: safe points are after layer 1, 2, 3 complete across all chunks (never 0 or last)
    const auto order3 = pf_layer_order(5, 3, true);
    std::vector<size_t> safe;
    for (size_t i = 0; i < order3.size(); i++)
        if (pf_layer_safe_point(order3, i, 5, true)) safe.push_back(i);
    // order3: (0,0),(1,0),(0,1),(1,1),(0,2),(1,2), (2,0),(2,1),(2,2), (3,0),(3,1),(3,2), (4,0),(4,1),(4,2)
    EXPECT((safe == std::vector<size_t>{5, 8, 11}));
    // (1,0) at index 1 is NOT a safe point because chunks 1 and 2 have not finished layer 1 yet
    EXPECT(!pf_layer_done(order3, 1));
    EXPECT(!pf_layer_safe_point(order3, 1, 5, true));
    // Non-layered runs never report mid-group layer safe points
    const auto chunked = pf_layer_order(5, 3, false);
    for (size_t i = 0; i < chunked.size(); i++) EXPECT(!pf_layer_safe_point(chunked, i, 5, false));

    // Single-chunk layered prefill (e.g. 6144 tokens at depth): safe points after layers 1, 2, 3
    const auto order1 = pf_layer_order(5, 1, true);
    safe.clear();
    for (size_t i = 0; i < order1.size(); i++)
        if (pf_layer_safe_point(order1, i, 5, true)) safe.push_back(i);
    EXPECT((safe == std::vector<size_t>{1, 2, 3}));
    // Without yield, single-chunk step 2 does not need resume; right after a yield, it MUST remake B.mixed16
    EXPECT(!pf_needs_resume(order1, 2, false));
    EXPECT(pf_needs_resume(order1, 2, true));
    // Layer 0 starts from embeddings and never needs resume even if after_yield were set
    EXPECT(!pf_needs_resume(order1, 0, true));
    // 2-layer model has no mid-group safe point (layer 1 is the last layer)
    const auto order2l = pf_layer_order(2, 2, true);
    for (size_t i = 0; i < order2l.size(); i++) EXPECT(!pf_layer_safe_point(order2l, i, 2, true));
    // Out-of-bounds index is rejected safely
    EXPECT(!pf_layer_safe_point(order1, order1.size(), 5, true));
}

void test_next_moe_ordinal() {
    // Uniform MoE (Ornith, Coder): every block b has ordinal b
    auto uniform = [](uint32_t b) { return (int)b; };
    EXPECT(pf_next_moe_ordinal(48, 1, 48, uniform) == 2);
    EXPECT(pf_next_moe_ordinal(48, 16, 48, uniform) == 17);
    EXPECT(pf_next_moe_ordinal(48, 47, 48, uniform) == 48);

    // Hybrid blocks (Bolt): MoE only at blocks 1, 4, 6, 7 (ordinals 0, 1, 2, 3)
    const std::vector<int> bolt = {-1, 0, -1, -1, 1, -1, 2, 3};
    auto bolt_ord = [&](uint32_t b) { return bolt[b]; };
    EXPECT(pf_next_moe_ordinal(8, 1, 4, bolt_ord) == 1);
    EXPECT(pf_next_moe_ordinal(8, 2, 4, bolt_ord) == 1);
    EXPECT(pf_next_moe_ordinal(8, 3, 4, bolt_ord) == 1);
    EXPECT(pf_next_moe_ordinal(8, 4, 4, bolt_ord) == 2);
    EXPECT(pf_next_moe_ordinal(8, 6, 4, bolt_ord) == 3);
    EXPECT(pf_next_moe_ordinal(8, 7, 4, bolt_ord) == 4);

    // Leading dense layers (Kolibri1): blocks 0..2 dense (-1), blocks 3..5 MoE (0..2)
    auto kolibri = [](uint32_t b) { return b < 3 ? -1 : (int)(b - 3); };
    EXPECT(pf_next_moe_ordinal(6, 1, 3, kolibri) == 0);
    EXPECT(pf_next_moe_ordinal(6, 2, 3, kolibri) == 0);
    EXPECT(pf_next_moe_ordinal(6, 3, 3, kolibri) == 1);
    EXPECT(pf_next_moe_ordinal(6, 5, 3, kolibri) == 3);
}

void test_save_bytes_and_feature_taps() {
    const std::vector<int64_t> fl = {2, 10, 20};
    EXPECT(!pf_has_tapped_features(fl, 1));
    EXPECT(pf_has_tapped_features(fl, 2));
    EXPECT(pf_has_tapped_features(fl, 15));
    EXPECT(!pf_has_tapped_features({}, 10));

    // 10000 tokens in chunks of 6144 -> chunk 0 has 6144 tokens, chunk 1 has 3856 tokens (only chunk 1 in drafter win)
    const int64_t hcd = 2048, nfeat = 3 * 2048;
    const auto has_fp = [](int j) { return j == 1; };
    const size_t r_only = pf_residual_save_bytes(10000, 6144, hcd, nfeat, false, has_fp);
    EXPECT(r_only == 10000ULL * hcd * sizeof(float));
    const size_t with_f = pf_residual_save_bytes(10000, 6144, hcd, nfeat, true, has_fp);
    EXPECT(with_f == 10000ULL * hcd * sizeof(float) + 3856ULL * nfeat * sizeof(float));
    EXPECT(pf_residual_save_bytes(0, 6144, hcd, nfeat, true, has_fp) == 0);
    EXPECT(pf_residual_save_bytes(100, 0, hcd, nfeat, true, has_fp) == 0);
}

void test_yield_state_cadence() {
    // Disabled state never triggers
    PrefillYieldState off;
    EXPECT(!off.enabled());
    EXPECT(!off.should_yield_layer(10000.0, 5, 48, false));
    EXPECT(!off.should_yield_group(10000.0));

    // Deadline-driven yielding
    PrefillYieldState st;
    st.budget_ms = 1000.0;
    st.slice_start_ms = 500.0;
    st.has_callback = true;
    EXPECT(st.enabled());
    EXPECT(!st.should_yield_layer(1499.9, 10, 48, false));
    st.note_layer();
    EXPECT(st.layers_since_yield == 1);
    EXPECT(st.should_yield_layer(1500.0, 11, 48, false));
    // Skip yielding right before a lone tail layer (only writes KV, cheaper than loan return)
    EXPECT(!st.should_yield_layer(2000.0, 46, 48, true));
    // Do NOT skip when the final layer is not a tail layer (e.g. NLL check or full compute)
    EXPECT(st.should_yield_layer(2000.0, 46, 48, false));
    // Never yield after the final layer itself (group finishes)
    EXPECT(!st.should_yield_layer(2000.0, 47, 48, false));
    // Group boundary trigger
    EXPECT(!st.should_yield_group(1499.0));
    EXPECT(st.should_yield_group(1500.0));

    st.note_yield(2500.0, 120.0);
    EXPECT(st.slice_start_ms == 2500.0 && st.layers_since_yield == 0 && st.yields == 1 && st.overhead_ms == 120.0);
    EXPECT(!st.should_yield_layer(3400.0, 20, 48, false));
    EXPECT(st.should_yield_layer(3500.0, 21, 48, false));

    // Diagnostic test_every mode works without a callback
    PrefillYieldState diag;
    diag.test_every = 3;
    EXPECT(diag.enabled());
    EXPECT(!diag.should_yield_group(99999.0));  // group yields only with a real callback
    EXPECT(!diag.should_yield_layer(0.0, 1, 10, false));
    diag.note_layer();
    EXPECT(!diag.should_yield_layer(0.0, 2, 10, false));
    diag.note_layer();
    EXPECT(diag.should_yield_layer(0.0, 3, 10, false));
    diag.note_yield(0.0, 5.0);
    EXPECT(diag.layers_since_yield == 0 && diag.yields == 1);
}

// Simulated multi-layer driver verifying that resuming after mid-group yields executes every (layer, chunk) step
// exactly once in order, returns and re-borrows loans cleanly, and triggers resume() on the exact resume step.
void test_simulated_layered_driver() {
    constexpr uint32_t nblocks = 12;
    for (int nsub : {1, 3}) {
        const auto order = pf_layer_order(nblocks, nsub, true);
        PrefillYieldState st;
        st.budget_ms = 100.0;
        st.slice_start_ms = 0.0;
        st.has_callback = true;
        double clock_ms = 0.0;
        bool loans_held = true;
        bool resumed_after_yield = false;
        int resume_after_yield_calls = 0;
        std::vector<PfStep> executed;
        std::vector<uint32_t> yield_layers;

        for (size_t i = 0; i < order.size(); i++) {
            const auto [l, j] = order[i];
            EXPECT(loans_held);
            const bool after_y = std::exchange(resumed_after_yield, false);
            if (pf_needs_resume(order, i, after_y) && after_y) resume_after_yield_calls++;
            executed.push_back(order[i]);
            clock_ms += 35.0;  // 1 chunk: ~35 ms/layer; 3 chunks: ~105 ms/layer
            if (pf_layer_safe_point(order, i, nblocks, true)) {
                if (st.should_yield_layer(clock_ms, l, nblocks, false)) {
                    loans_held = false;  // return loans
                    EXPECT(!loans_held);
                    yield_layers.push_back(l);
                    clock_ms += 10.0;  // other conversations decode
                    st.note_yield(clock_ms, 2.0);
                    loans_held = true;  // re-borrow loans
                    resumed_after_yield = true;
                } else {
                    st.note_layer();
                }
            }
        }
        EXPECT(executed == order);
        EXPECT(!yield_layers.empty());
        EXPECT(resume_after_yield_calls == (int)yield_layers.size());
        EXPECT(st.yields == (int)yield_layers.size());
    }
}

}  // namespace

int main() {
    return tona::test::run("prefill_yield", [] {
        test_safe_points_and_resume();
        test_next_moe_ordinal();
        test_save_bytes_and_feature_taps();
        test_yield_state_cadence();
        test_simulated_layered_driver();
    });
}
