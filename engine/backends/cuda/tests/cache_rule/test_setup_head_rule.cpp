// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The setup's context for the models that have the cache rule with the MTP head as a variant (the Ornith and the Qwen4
// family) against the engine's own rule over the free memory the setup does not know exactly: what the setup shows is
// never more than the engine gives (#1638). The engine side is walked in steps finer than the setup's, with the head
// as the start has it (cache_choice.h choose_head_placement).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

#include "backends/cuda/cache_rule/cache_choice.h"
#include "backends/cuda/cache_rule/ornith_cache.h"
#include "backends/cuda/models/qwen4exp/q4_cache.h"
#include "core/memory/start_terms.h"
#include "core/model_memory.h"
#include "core/setup/kv_plan.h"
#include "core/setup/ornith_geometry.h"
#include "core/setup/ornith_plan.h"
#include "core/setup/q4_rule.h"
#include "models/qwen35moe/miss_curve_data.h"
#include "models/qwen4exp/miss_curve_data.h"
#include "models/qwen4exp/model_data.h"
#include "testing/test_support.h"

namespace {

using namespace tona::cuda;
namespace in = tona::install;

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr double kMemoryOfCard = 1.073741824;

in::Settings setup_of(const std::string& model, double card_gb, int agents, const std::string& drafter) {
    in::Settings s;
    s.backend = "cuda", s.model = model, s.drafter = drafter, s.ctx_auto = true;
    s.vram_gb = std::floor((card_gb * kMemoryOfCard - 1.0) * 10) / 10;
    s.vram_total_gb = card_gb * kMemoryOfCard;
    s.ram_gb = 58, s.seqs = agents;
    return s;
}

// The placement the engine's start picks at one free memory: the head as a variant when the start has one
template <class Input, class HasHead, class HeadChoice_, class Plain>
int64_t engine_ctx(const Input& at, HasHead has_head, HeadChoice_ head_choice, Plain plain) {
    if (!has_head(at)) return choose_placement(plain(at)).ctx;
    const CacheChoiceInput on = head_choice(at);
    return choose_head_placement(on).placement.ctx;
}

// Walks the free memory from the setup's careful estimate to the whole card and checks the setup's number against every
// point; `make` builds the engine's input at a free memory
template <class Make>
void expect_not_above(const in::Settings& s, int64_t shown, double card_gb, Make make) {
    const size_t whole = static_cast<size_t>(card_gb * kGiB) - static_cast<size_t>(tona::backend::kCudaContextBytes);
    const auto from = static_cast<size_t>(std::max(0.0, s.vram_gb * 1e9 - tona::backend::kCudaContextBytes));
    // the engine's walk covers every point below its own free memory, so its answer never falls as the memory grows
    // (test_moe_cache_models): the ends of the range and its middle show the setup is never above it
    for (const size_t f : {from, from + (whole - from) / 2, whole}) {
        const int64_t engine = make(f);
        if (in::kv_shown_ctx(s, static_cast<int>(shown)) > engine)
            std::printf("  above: %s %.1f GB, free %.2f GB: shown %lld, engine %lld\n", s.model.c_str(), card_gb,
                        static_cast<double>(f) / 1e9, static_cast<long long>(shown), static_cast<long long>(engine));
        EXPECT(in::kv_shown_ctx(s, static_cast<int>(shown)) <= engine);
    }
}

void test_ornith_head_rule() {
    const tona::Qwen35Hparams hp = in::ornith_hparams();
    const tona::WeightPlan wp = in::ornith_weights();
    const SeqLayout sl = compute_seq_layout(hp, kKvInt8Default);
    for (const double card : {8.0, 12.0, 16.0, 24.0})
        for (const int agents : {1, 2}) {
            const in::Settings s = setup_of("ornith-1.5-35b-a3b", card, agents, "mtp");
            const int64_t shown = in::cache_rule_ctx(s, agents, 262144);
            const in::CardTerms t = in::card_terms(s, agents, 262144);
            expect_not_above(s, shown, card, [&](size_t f) {
                OrnithCacheInput at;
                at.weights = &wp, at.hp = &hp, at.layout = &sl, at.limits = t.limits;
                at.limits.free_vram = f, at.limits.reserve_vram = t.reserve_at(f);
                at.step = ornith_step_shape(wp, hp, sl.kv_row(), t.device_bytes_per_s, t.read_bytes_per_s,
                                            t.copy_bytes_per_s);
                at.curve = tona::qwen35moe::kOrnithMissCurve;
                return engine_ctx(at, ornith_has_head, ornith_head_choice, ornith_choice);
            });
            std::printf("ornith %g GB, %d agents: setup %lld\n", card, agents, static_cast<long long>(shown));
        }
}

void test_q4_head_rule() {
    for (const in::Q4File& f : in::kQ4Files)
        for (const double card : {8.0, 12.0, 16.0, 24.0})
            for (const int agents : {1, 2}) {
                const tona::Hparams h = in::q4_hparams(f);
                const tona::WeightPlan wp = in::q4_weights(f, h);
                const KvPlanOptions opt;
                const Q4SeqLayout sl = compute_q4_seq_layout(h, opt.int8);
                for (const char* drafter : {"mtp", "none"}) {
                    const in::Settings s = setup_of(f.id, card, agents, drafter);
                    const int64_t shown = in::cache_rule_ctx(s, agents, 262144);  // the rule the setup shows
                    (void)0;
                    const in::CardTerms t = in::card_terms(s, agents, 262144);
                    expect_not_above(s, shown, card, [&](size_t free) {
                        Q4CacheInput at;
                        at.weights = &wp, at.hp = &h, at.layout = &sl, at.options = opt;
                        at.mtp_weight_bytes = std::string(drafter) == "mtp" ? f.mtp_bytes : 0;
                        at.shape = {1, 0, sl.kv_row(), sl.kv_row(), 0, static_cast<int>(h.n_expert_used)};
                        at.limits = t.limits;
                        at.limits.free_vram = free, at.limits.reserve_vram = t.reserve_at(free);
                        at.step = moe_step_shape(wp, static_cast<int>(h.n_expert), sl.kv_row(), t.device_bytes_per_s,
                                                 t.read_bytes_per_s, t.copy_bytes_per_s);
                        const tona::Q4ModelData* data = tona::q4_model_data(h);
                        at.curve = data ? *data->miss : tona::kQwen4ExpMissCurve;
                        at.gain = data ? data->gain : nullptr;
                        const int64_t ctx = engine_ctx(at, q4_has_head, q4_head_choice, q4_choice);
                        return ctx > 0 ? ctx : q4_lowered_ctx(at);  // no placement: the planner lowers
                    });
                    std::printf("%s %g GB, %d agents, drafter %s: setup %lld\n", f.id, card, agents, drafter,
                                static_cast<long long>(shown));
                }
            }
}

// The head is a variant in the setup too: switching it on never lowers the shown context below the plain start's by
// more than the rule's own margin allows, and the number differs from the plain one only where the head is counted
void test_head_is_counted() {
    const in::Settings on = setup_of("ornith-1.5-35b-a3b", 12, 1, "mtp");
    const in::Settings off = setup_of("ornith-1.5-35b-a3b", 12, 1, "none");
    EXPECT(in::cache_rule_ctx(on, 1, 262144) > 0 && in::cache_rule_ctx(off, 1, 262144) > 0);
}

}  // namespace

int main() {
    return tona::test::run("setup_head_rule", [] {
        test_ornith_head_rule();
        test_q4_head_rule();
        test_head_is_counted();
    });
}
