// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The setup's context plan (installer/core/setup/kv_plan.cpp) against the planners of the engine, on cards of 8 to 32
// GB and 1 to 4 agents: what the setup recommends must start (#1638).
//   rows      the KV rows of core/memory/kv_rows.h equal what the engine computes from its own hparams
//   cuda      plan_offload_vram (Ornith geometry) accepts the setup's context and agents with the experts' minimum
//   slots inkling   models/inkling/vram_plan.h plan_vram keeps the setup's context (its offload branch, 25 % cap)
//   lowering  plan_lowering_ctx lowers a request that does not fit to one that does, and leaves a fitting one alone
// The dense numbers of the engine side are the Ornith geometry of test_cuda_plan.cpp; the installer's memory table is
// the more cautious of the two, so the engine accepts with room. Source files of the installer are compiled in.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

#include "backends/cuda/ctx_fit.h"
#include "backends/cuda/plan.h"
#include "core/context_plan.h"
#include "core/memory/kv_rows.h"
#include "core/model_memory.h"
#include "core/setup/kv_plan.h"
#include "models/inkling/vram_plan.h"
#include "testing/test_support.h"

namespace {

using namespace tona::cuda;
namespace in = tona::install;
namespace kv = tona::kvrows;

constexpr int64_t kGiB = 1024ll * 1024 * 1024;
constexpr double kMemoryOfCard = 1.073741824;
constexpr const char* kOrnith = "ornith-1.5-35b-a3b";

tona::Qwen35Hparams ornith_hp() {
    tona::Qwen35Hparams h;
    h.n_layer = 40, h.d = 2048, h.full_attn_interval = 4;
    h.dn_k_heads = 16, h.dn_v_heads = 32, h.dn_head_dim = 128, h.dn_conv = 4;
    h.n_head = 16, h.n_head_kv = 2, h.head_dim = 256, h.rope_dims = 64;
    h.n_expert = 256, h.n_expert_used = 8, h.expert_ff = 512, h.shexp_ff = 512, h.vocab = 248320;
    return h;
}

tona::WeightPlan ornith_weights() {
    tona::WeightPlan wp;
    wp.embedding = 300ull * 1024 * 1024;
    wp.dense = 1400ull * 1024 * 1024;
    wp.expert_bytes = 2039808ull;
    wp.experts = wp.expert_bytes * 40 * 256;
    return wp;
}

in::Settings setup_of(const std::string& backend, const std::string& model, double card_gb, int seqs) {
    in::Settings s;
    s.backend = backend, s.model = model;
    s.vram_gb = std::floor((card_gb * kMemoryOfCard - 1.0) * 10) / 10;
    s.ram_gb = 58, s.seqs = seqs;
    s.drafter = model == kOrnith ? "mtp" : "dflash";
    s.seqs = in::fit_agents(backend, s, seqs);
    s.ctx = in::plan_kv_context(backend, s);
    return s;
}

OffloadLimits limits_of(const in::Settings& s, double card_gb) {
    OffloadLimits lim;
    lim.max_ctx = s.ctx, lim.seqs = s.seqs;
    lim.free_vram = static_cast<size_t>(card_gb * static_cast<double>(kGiB)) - 400ull * 1024 * 1024;  // desktop
    lim.vram_cap_bytes = static_cast<size_t>(s.vram_gb * 1e9);  // the setup writes the card limit as TONA_VRAM_GB
    lim.free_ram_bytes = 58ull * kGiB, lim.total_ram_bytes = 64ull * kGiB;
    return lim;
}

void test_rows_equal_the_engine() {
    const SeqLayout l = compute_seq_layout(ornith_hp());
    EXPECT(static_cast<int64_t>(l.kv_row()) == kv::model_of(kOrnith).cuda.pos_bytes);
    EXPECT(kv::model_of(kOrnith).cuda.drafter_bytes ==
           static_cast<int64_t>(2 * ornith_hp().n_head_kv * ornith_hp().head_dim * 2));
}

void test_cuda_plan_accepts_the_setup() {
    const tona::Qwen35Hparams hp = ornith_hp();
    const SeqLayout sl = compute_seq_layout(hp);
    const tona::WeightPlan wp = ornith_weights();
    for (double card : {8.0, 12.0, 16.0, 24.0, 32.0})
        for (int want = 1; want <= 4; want++) {
            const in::Settings s = setup_of("cuda", kOrnith, card, want);
            if (s.vram_gb < in::model_memory_of(kOrnith).vram_min_gb(1) + 0.5)
                continue;  // no start at all: check() says so
            const OffloadPlan op = plan_offload_vram(wp, hp, sl, limits_of(s, card));
            EXPECT(op.dense_fits);
            EXPECT(op.resident || op.slots_per_layer >= in::model_memory_of(kOrnith).min_slots);
        }
}

void test_inkling_planner_keeps_the_context() {
    const in::ModelMemoryProfile& mem = in::model_memory_of("inkling-2-mini-iq3_s");
    for (const char* backend : {"hip", "cuda"})
        for (double card : {8.0, 12.0, 16.0, 24.0, 32.0}) {
            const in::Settings s = setup_of(backend, "inkling-2-mini-iq3_s", card, 1);
            if (s.vram_gb < mem.vram_min_gb(1) + 0.5) continue;
            tona::inkling::VramBudget b;
            b.free_vram = static_cast<int64_t>((s.vram_gb + 1.0) * 1e9), b.reserve = static_cast<int64_t>(1.0e9);
            b.non_expert_weights = static_cast<int64_t>(mem.vram_base_gb * 1e9);
            b.expert_weights = static_cast<int64_t>(mem.experts_gb * 1e9);
            b.drafter_bytes = 0;
            b.bytes_per_pos = static_cast<int64_t>(kv::model_of("inkling-2-mini-iq3_s").hip.pos_bytes);
            b.wanted_ctx = s.ctx, b.n_expert = 128;
            const tona::inkling::VramPlan p = tona::inkling::plan_vram(b);
            EXPECT(p.max_ctx >= std::min<int64_t>(s.ctx, 4096));
            EXPECT(p.max_ctx >= s.ctx || s.ctx < in::kContextFloor || s.vram_gb < 10);
        }
}

void test_lowering() {
    const tona::Qwen35Hparams hp = ornith_hp();
    const SeqLayout sl = compute_seq_layout(hp);
    const tona::WeightPlan wp = ornith_weights();
    in::Settings s = setup_of("cuda", kOrnith, 12, 2);
    OffloadLimits lim = limits_of(s, 12);
    lim.max_ctx = 262144, lim.seqs = 2;  // what the old setup asked for
    const auto plan = [&](const OffloadLimits& l) { return plan_offload_vram(wp, hp, sl, l); };
    EXPECT(!plan(lim).dense_fits);
    const OffloadPlan op = plan_lowering_ctx(lim, plan, [](const OffloadPlan& p) { return p.dense_fits; });
    EXPECT(op.dense_fits && lim.max_ctx < 262144 && lim.max_ctx >= kMinFitCtx && lim.max_ctx % kFitCtxGrain == 0);
    OffloadLimits more = lim;
    more.max_ctx += kFitCtxGrain * 2;
    EXPECT(!plan(more).dense_fits || more.max_ctx > 262144);
    OffloadLimits fits = limits_of(s, 12);
    const int64_t asked = fits.max_ctx;
    plan_lowering_ctx(fits, plan, [](const OffloadPlan& p) { return p.dense_fits; });
    EXPECT(fits.max_ctx == asked);
    OffloadLimits none = limits_of(s, 12);
    none.max_ctx = 262144, none.free_vram = 1 * kGiB, none.vram_cap_bytes = 0;
    const OffloadPlan nope = plan_lowering_ctx(none, plan, [](const OffloadPlan& p) { return p.dense_fits; });
    EXPECT(!nope.dense_fits && none.max_ctx == 262144);
}

}  // namespace

int main() {
    return tona::test::run("setup_plan_matrix", [] {
        test_rows_equal_the_engine();
        test_cuda_plan_accepts_the_setup();
        test_inkling_planner_keeps_the_context();
        test_lowering();
    });
}
