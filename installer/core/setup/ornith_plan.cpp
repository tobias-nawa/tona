// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/ornith_plan.h"

#include <algorithm>

#include "backends/cuda/cache_rule/ornith_cache.h"
#include "core/memory/start_terms.h"
#include "core/pcie_rate.h"
#include "core/setup/kv_plan.h"
#include "core/setup/ornith_geometry.h"
#include "core/setup/q4_rule.h"
#include "core/setup/rule_memory.h"
#include "models/inkling/vram_constants.h"

namespace tona::install {

bool ornith_rule_applies(const std::string& backend, const std::string& model) {
    return backend == "cuda" && model == "ornith-1.5-35b-a3b";
}

namespace {

// The shipped file as the engine's planner takes it
struct OrnithShape {
    tona::WeightPlan wp = ornith_weights();
    tona::Qwen35Hparams hp = ornith_hparams();
    tona::cuda::SeqLayout sl = tona::cuda::compute_seq_layout(hp, tona::cuda::kKvInt8Default);
};

// The card, the file and the rates of the setup as the engine's planner takes them
tona::cuda::OrnithCacheInput ornith_input(const CardTerms& t, const OrnithShape& f,
                                          const tona::qwen35moe::MissCurve& curve) {
    tona::cuda::OrnithCacheInput in;
    in.weights = &f.wp, in.hp = &f.hp, in.layout = &f.sl;
    in.limits = t.limits;
    in.step = tona::cuda::ornith_step_shape(f.wp, f.hp, f.sl.kv_row(), t.device_bytes_per_s, t.read_bytes_per_s,
                                            t.copy_bytes_per_s);
    in.curve = curve;
    return in;
}

}  // namespace

int64_t ornith_rule_ctx(const Settings& s, int agents, int64_t asked, const tona::qwen35moe::MissCurve& curve) {
    if (!ornith_rule_applies(s.backend, s.model) || !s.ctx_auto) return asked;
    const OrnithShape f;
    const CardTerms t = card_terms(s, agents, asked);
    const tona::cuda::OrnithCacheInput in = ornith_input(t, f, curve);  // outlives `choice`
    // the head as a variant where the engine's start has one, the free memory within the range the setup knows
    const bool head = tona::cuda::ornith_has_head(in);
    tona::cuda::CacheChoiceInput choice = head ? tona::cuda::ornith_head_choice(in) : tona::cuda::ornith_choice(in);
    // the engine's reserve is adaptive: the lowest free memory, where the setup takes its estimate, has the largest
    if (t.reserve_at) choice.limits.reserve_vram = t.reserve_at(choice.limits.free_vram);
    return remembered(rule_key(s.model, &curve, head, t), [&] {
        return head ? tona::cuda::lowest_head_placement(choice, t.whole_card).ctx
                    : tona::cuda::lowest_placement(choice, t.whole_card).ctx;
    });
}

std::optional<LoneCost> ornith_lone_cost(const Settings& s, int agents, int64_t asked) {
    const OrnithShape f;
    const CardTerms t1 = card_terms(s, 1, asked), tn = card_terms(s, agents, asked);
    tona::cuda::OrnithCacheInput one = ornith_input(t1, f, tona::qwen35moe::kOrnithMissCurve);
    tona::cuda::OrnithCacheInput many = ornith_input(tn, f, tona::qwen35moe::kOrnithMissCurve);
    const bool h1 = tona::cuda::ornith_has_head(one), hn = tona::cuda::ornith_has_head(many);
    RuleStart a{h1 ? tona::cuda::ornith_head_choice(one) : tona::cuda::ornith_choice(one), h1, &one.limits};
    RuleStart b{hn ? tona::cuda::ornith_head_choice(many) : tona::cuda::ornith_choice(many), hn, &many.limits};
    // the engine's reserve is adaptive: at the card's free memory it is the setup's estimate (as ornith_rule_ctx)
    if (t1.reserve_at) a.choice.limits.reserve_vram = t1.reserve_at(a.choice.limits.free_vram);
    if (tn.reserve_at) b.choice.limits.reserve_vram = tn.reserve_at(b.choice.limits.free_vram);
    return lone_cost_of(a, b, agents, asked);
}

std::string ornith_second_chat_note(const std::string& backend, const Settings& s) {
    if (!ornith_rule_applies(backend, s.model) || s.seqs < 2) return "";
    const OrnithShape f;
    tona::cuda::OrnithCacheInput in = ornith_input(card_terms(s, s.seqs, s.ctx), f, tona::qwen35moe::kOrnithMissCurve);
    tona::cuda::KvPlanOptions opt;
    tona::cuda::ornith_apply(in, s.ctx_auto, in.limits, opt);  // as the engine's start does, before the reserve
    const auto plan = [&](const tona::cuda::OffloadLimits& l) {
        return tona::cuda::plan_offload_vram_split(f.wp, f.hp, f.sl, l, opt);
    };
    const auto c = tona::cuda::choose_seq_step(in.limits, plan, nullptr, kContextLossShare, false);
    return std::string("with ") + std::to_string(s.seqs) + " agents: " + tona::backend::second_chat_text(c);
}

}  // namespace tona::install
