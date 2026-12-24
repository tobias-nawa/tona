// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/unified_second_chat.h"

#include <algorithm>
#include <string>

#include "core/backend_types.h"
#include "core/memory/kv_dynamic.h"
#include "core/memory/unified_pool.h"
#include "core/setup/kv_plan.h"
#include "core/setup/ornith_geometry.h"
#include "models/context_floors.h"
#include "models/nemotron_h/slot_state.h"
#include "models/qwen35moe/slot_state.h"

namespace tona::install {

namespace {

constexpr double GB = 1e9;

const BoltFile* bolt_file_for(const std::string& model) {
    for (const BoltFile& f : kBoltFiles)
        if (model == f.id) return &f;
    return nullptr;
}

constexpr const char* kOrnith = "ornith-1.5-35b-a3b";

}  // namespace

bool unified_stepped_model(const std::string& model) { return model == kOrnith || bolt_file_for(model); }

tona::NemotronHparams bolt_hparams(const BoltFile& f) {
    tona::NemotronHparams h;
    h.n_layer = f.u[0], h.d = f.u[1], h.vocab = f.u[2], h.n_head = f.u[3], h.head_dim = f.u[4];
    h.ssm_inner = f.u[5], h.ssm_heads = f.u[6], h.ssm_state = f.u[7], h.ssm_groups = f.u[8], h.ssm_conv = f.u[9];
    h.latent = f.u[10], h.shexp_ff = f.u[11], h.n_expert_max = f.u[12];
    return h;
}

int64_t unified_agent_state(const std::string& model, const std::string& drafter, int64_t ctx) {
    if (model == kOrnith)
        return static_cast<int64_t>(tona::qwen35moe::slot_state_bytes(ornith_hparams(), tona::backend::BMAX));
    const BoltFile* f = bolt_file_for(model);
    if (!f) return 0;
    uint64_t mamba = 0;  // BoltBlockKind::Mamba2 is 0 in the file's kind array
    for (uint32_t i = 0; i < f->u[0]; i++) mamba += f->kind[i] == 0;
    uint64_t bytes = tona::nemotron_h::slot_state_bytes(bolt_hparams(*f), mamba, tona::backend::BMAX);
    if (drafter == "dflash") {
        const tona::nemotron_h::DflashRing ring{f->u[15], f->u[16], f->u[17], f->u[18], f->u[19], f->u[14], f->u[13]};
        bytes += tona::nemotron_h::dflash_slot_bytes(ring, ctx);
    }
    return static_cast<int64_t>(bytes);
}

std::optional<tona::backend::UnifiedPlan> unified_second_chat_plan(const Settings& s, double resident_gb,
                                                                   int64_t asked) {
    if (!unified_stepped_model(s.model)) return std::nullopt;
    // Ornith's MTP layer is in the model file and runs unless TONA_NO_MTP: its planes grow with the chat whatever the
    // drafter of the settings says (metal/models/qwen35moe/runner.mm)
    const double pos = kv_bytes_per_pos("metal", s.model, s.model == kOrnith ? "mtp" : s.drafter);
    if (pos <= 0) return std::nullopt;
    const int64_t usable = static_cast<int64_t>(unified_room_gb(s) * GB);
    const tona::backend::UnifiedStart q{asked,
                                        static_cast<int64_t>(resident_gb * GB - kMacAnchorCtx * pos),
                                        usable,
                                        {0, static_cast<int64_t>(pos)},
                                        unified_agent_state(s.model, s.drafter, asked),
                                        std::max(1, s.seqs)};
    const tona::backend::UnifiedPlan plan =
        tona::backend::plan_unified_second_chat(q, tona::kContextLossShare, tona::backend::kv_step_init(asked));
    // The start builds one grain where nothing fits and warns or refuses (pool_check.h); the setup says: no start
    if (plan.lone_ctx <= tona::backend::kUnifiedCtxGrain) return tona::backend::UnifiedPlan{};
    return plan;
}

std::string unified_second_chat_note(const Settings& s, double resident_gb) {
    if (s.seqs < 2 || resident_gb <= 0) return "";
    const auto plan = unified_second_chat_plan(s, resident_gb, s.ctx > 0 ? s.ctx : 262144);
    if (!plan) return "";
    return "with " + std::to_string(s.seqs) + " agents: " + tona::backend::second_chat_text(plan->chat);
}

}  // namespace tona::install
