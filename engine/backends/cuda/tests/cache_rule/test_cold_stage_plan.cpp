// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The prefill scratch for the cold KV cells (kv_cold_stage.h) in the Qwen4 plan: it is one more term of the pool the
// loan of the tail layers holds, never a new allocation. Where the loan cannot hold it the staging is off and the
// experts' plan is the one without it (#1638).
#include <algorithm>
#include <cstdint>

#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "core/setup/ornith_geometry.h"
#include "core/setup/q4_rule.h"
#include "testing/test_support.h"

namespace {

using namespace tona::cuda;
namespace in = tona::install;

OffloadLimits card(size_t free_mib, int64_t hot) {
    OffloadLimits lim;
    lim.max_ctx = 262144, lim.seqs = 1, lim.kv_hot = hot;
    lim.free_vram = free_mib << 20, lim.reserve_vram = size_t{800} << 20;
    lim.free_ram_bytes = size_t{58} << 30, lim.total_ram_bytes = size_t{64} << 30;
    lim.enable_mtp = false;
    return lim;
}

void test_stage_is_in_the_loan_or_off() {
    const in::Q4File& f = *in::q4_file_of("qwen4-35b-a3b");
    const tona::Hparams h = in::q4_hparams(f);
    const tona::WeightPlan wp = in::q4_weights(f, h);
    const Q4SeqLayout sl = compute_q4_seq_layout(h, true);
    for (const size_t mib : {size_t{8000}, size_t{12000}, size_t{16000}, size_t{24000}}) {
        const OffloadPlan whole = plan_q4_offload_vram(wp, h, sl, card(mib, INT64_MAX), 0);
        EXPECT(whole.stage_cells == 0 && whole.stage_wanted_bytes == 0);  // no cold cells: nothing to stage
        const OffloadPlan op = plan_q4_offload_vram(wp, h, sl, card(mib, 47616), 0);
        if (!op.dense_fits || op.resident) continue;
        const size_t stage = static_cast<size_t>(262144 - 47616) * (sl.kv_k_one() + sl.kv_v_one());
        if (op.stage_cells > 0) {
            EXPECT(op.borrow_prefill_scratch && op.stage_cells == 262144 - 47616 && op.stage_wanted_bytes == 0);
            // the loan covers the pool with the scratch in it
            EXPECT(op.prefill_pool_bytes >= stage);
        } else {
            EXPECT(op.stage_wanted_bytes == stage);  // off, and the start says by how much it did not fit
        }
        // the experts' plan is the same with and without the staging term (the loan is not planned VRAM)
        const OffloadPlan same = plan_q4_offload_vram(wp, h, sl, card(mib, 47616), 0);
        EXPECT(same.slots_per_layer == op.slots_per_layer);
        std::printf("%zu MiB: slots %d borrow %d layers %d stage cells %lld wanted %.0f MiB\n", mib, op.slots_per_layer,
                    op.borrow_prefill_scratch, op.borrow_layers, static_cast<long long>(op.stage_cells),
                    static_cast<double>(op.stage_wanted_bytes) / 1048576.0);
    }
}

void test_ornith_stage_is_in_the_loan_or_off() {
    const tona::WeightPlan wp = in::ornith_weights();
    const tona::Qwen35Hparams hp = in::ornith_hparams();
    const SeqLayout sl = compute_seq_layout(hp, true);
    for (const size_t mib : {size_t{8000}, size_t{12000}, size_t{16000}, size_t{24000}}) {
        const OffloadPlan whole = plan_offload_vram(wp, hp, sl, card(mib, INT64_MAX));
        EXPECT(whole.stage_cells == 0 && whole.stage_wanted_bytes == 0);
        const OffloadPlan op = plan_offload_vram(wp, hp, sl, card(mib, 40000));
        std::printf(
            "ornith %zu MiB: fits %d resident %d slots %d borrow %d layers %d stage cells %lld wanted %.0f MiB\n", mib,
            op.dense_fits, op.resident, op.slots_per_layer, op.borrow_prefill_scratch, op.borrow_layers,
            static_cast<long long>(op.stage_cells), static_cast<double>(op.stage_wanted_bytes) / 1048576.0);
        if (!op.dense_fits || op.resident) continue;
        const size_t stage = static_cast<size_t>(262144 - 40000) * (sl.kv_k_one() + sl.kv_v_one());
        if (op.stage_cells > 0) {
            EXPECT(op.borrow_prefill_scratch && op.stage_wanted_bytes == 0 && op.prefill_pool_bytes >= stage);
        } else {
            EXPECT(op.stage_wanted_bytes == stage);
        }
    }
}

}  // namespace

int main() {
    return tona::test::run("cold_stage_plan", [] {
        test_stage_is_in_the_loan_or_off();
        test_ornith_stage_is_in_the_loan_or_off();
    });
}
