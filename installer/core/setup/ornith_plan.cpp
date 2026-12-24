// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/ornith_plan.h"

#include <algorithm>

#include "backends/cuda/cache_rule/ornith_cache.h"
#include "core/memory/start_terms.h"
#include "core/pcie_rate.h"
#include "core/setup/kv_plan.h"
#include "core/setup/ornith_geometry.h"
#include "models/inkling/vram_constants.h"

namespace tona::install {

namespace {
constexpr double GB = 1e9;
}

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
tona::cuda::OrnithCacheInput ornith_input(const Settings& s, int agents, int64_t asked, const OrnithShape& f,
                                          const tona::qwen35moe::MissCurve& curve) {
    const tona::WeightPlan& wp = f.wp;
    const tona::Qwen35Hparams& hp = f.hp;
    const tona::cuda::SeqLayout& sl = f.sl;
    tona::cuda::OrnithCacheInput in;
    in.weights = &wp, in.hp = &hp, in.layout = &sl;
    const auto reserve = static_cast<size_t>(engine_reserve_gb(s) * GB);
    // the card as the engine has it: the setup's limit less the driver's context, then the engine's own reserve
    const auto card = static_cast<size_t>(std::max(0.0, s.vram_gb * GB - tona::backend::kCudaContextBytes));
    in.limits.max_ctx = asked, in.limits.seqs = agents;
    in.limits.free_vram = card, in.limits.reserve_vram = reserve;
    in.limits.free_ram_bytes = in.limits.total_ram_bytes = static_cast<size_t>(s.ram_gb * GB);
    // the card's own link is measured by the engine at its start; the setup takes the link the card reports (the
    // reference link when it does not) times the share of it that a kernel reads at
    const double link = s.host_link_gbs > 0
                            ? s.host_link_gbs * GB
                            : pcie_bytes_per_s(inkling::kCudaReferenceLinkGen, inkling::kCudaReferenceLinkWidth);
    const double device = (s.gpu_gbs > 0 ? s.gpu_gbs : inkling::kCudaReferenceDeviceGbs) * GB;
    in.step = tona::cuda::ornith_step_shape(wp, hp, sl.kv_row(), device, link * inkling::kCudaMappedReadLinkShare,
                                            link * inkling::kCudaCopyLinkShare);
    in.curve = curve;
    return in;
}

}  // namespace

int64_t ornith_rule_ctx(const Settings& s, int agents, int64_t asked, const tona::qwen35moe::MissCurve& curve) {
    if (!ornith_rule_applies(s.backend, s.model) || !s.ctx_auto) return asked;
    const OrnithShape f;
    const tona::cuda::OrnithCacheInput in = ornith_input(s, agents, asked, f, curve);  // outlives `choice`
    tona::cuda::CacheChoiceInput choice = tona::cuda::ornith_choice(in);
    const auto total = static_cast<size_t>(s.vram_total_gb * GB);
    if (total > 0) {  // the engine's reserve is adaptive: it follows the free memory the card turns out to have
        choice.reserve_at = [total](size_t free_vram) {
            return tona::cuda::cuda_startup_reserve_bytes(free_vram, total, false, false);
        };
    }
    // The free memory is known within a range: the setup's careful estimate up to the whole card
    const auto whole_card = static_cast<size_t>(std::max(0.0, s.vram_total_gb * GB - tona::backend::kCudaContextBytes));
    return tona::cuda::lowest_placement(choice, whole_card).ctx;
}

std::string ornith_second_chat_note(const std::string& backend, const Settings& s) {
    if (!ornith_rule_applies(backend, s.model) || s.seqs < 2) return "";
    const OrnithShape f;
    tona::cuda::OrnithCacheInput in = ornith_input(s, s.seqs, s.ctx, f, tona::qwen35moe::kOrnithMissCurve);
    tona::cuda::KvPlanOptions opt;
    tona::cuda::ornith_apply(in, s.ctx_auto, in.limits, opt);  // as the engine's start does, before the reserve
    const auto plan = [&](const tona::cuda::OffloadLimits& l) {
        return tona::cuda::plan_offload_vram_split(f.wp, f.hp, f.sl, l, opt);
    };
    const auto c = tona::cuda::choose_seq_step(in.limits, plan, nullptr, kContextLossShare, false);
    return std::string("with ") + std::to_string(s.seqs) + " agents: " + tona::backend::second_chat_text(c);
}

}  // namespace tona::install
