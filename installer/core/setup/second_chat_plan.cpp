// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/second_chat_plan.h"

#include <algorithm>
#include <deque>
#include <string>
#include <vector>

#include "backends/cuda/cache_rule/start_terms.h"
#include "backends/cuda/kv_plan.h"
#include "backends/cuda/models/kolibri1/plan.h"
#include "backends/cuda/models/nemotron_h/nh_draft_plan.h"
#include "backends/cuda/models/nemotron_h/nh_plan.h"
#include "backends/cuda/models/qwen4exp/q4_plan.h"
#include "core/memory/kv_rows.h"
#include "core/memory/second_chat.h"
#include "core/setup/bolt_files.h"
#include "core/setup/host_note.h"
#include "core/setup/kolibri_files.h"
#include "core/setup/kv_plan.h"
#include "core/setup/ornith_plan.h"
#include "core/setup/q4_files.h"
#include "core/setup/q4_rule.h"

namespace tona::install {

namespace {

constexpr double GB = 1e9;

// The card as the engine's start has it: the setup's limit less the driver's context, the engine's own reserve
tona::cuda::OffloadLimits limits_of(const Settings& s) {
    tona::cuda::OffloadLimits lim;
    lim.max_ctx = s.ctx, lim.seqs = s.seqs;
    lim.free_vram = static_cast<size_t>(std::max(0.0, s.vram_gb * GB - tona::backend::kCudaContextBytes));
    lim.reserve_vram = static_cast<size_t>(engine_reserve_gb(s) * GB);
    lim.free_ram_bytes = static_cast<size_t>(s.ram_gb * GB);
    lim.total_ram_bytes = static_cast<size_t>(machine_ram_gb(s) * GB);  // R grows with the machine, as in the engine
    lim.priority = tona::backend::priority_of(s.priority);
    return lim;
}

std::string note_of(const Settings& s, const tona::backend::SecondChat& c) {
    return "with " + std::to_string(s.seqs) + " agents: " + tona::backend::second_chat_text(c);
}

std::string q4_note(const Settings& s, const Q4File& f) {
    using namespace tona::cuda;
    const tona::Hparams h = q4_hparams(f);
    const tona::WeightPlan wp = q4_weights(f, h);
    const KvPlanOptions opt;  // the engine's default: int8 rows, the split on when the cache does not fit
    const Q4SeqLayout sl = compute_q4_seq_layout(h, opt.int8);
    const size_t mtp = s.drafter == "mtp" ? f.mtp_bytes : 0;
    const KvShape shape{1, 0, sl.kv_row(), sl.kv_row(), 0, static_cast<int>(h.n_expert_used)};
    const auto plan = [&](const OffloadLimits& l) {
        return plan_kv_split<OffloadPlan>(
            shape, l, opt, [&](const OffloadLimits& x) { return plan_q4_offload_vram(wp, h, sl, x, mtp); });
    };
    OffloadLimits lim = limits_of(s);
    return note_of(s, choose_seq_step(lim, plan, nullptr, kContextLossShare, false));
}

const BoltFile* bolt_file_of(const std::string& model) {
    for (const BoltFile& f : kBoltFiles)
        if (model == f.id) return &f;
    return nullptr;
}

// The blocks of the file as the planner walks them; the tensors only carry the bytes the planner reads
struct BoltShape {
    tona::NemotronHparams hp;
    tona::WeightPlan wp;
    std::vector<tona::NemotronLayer> layers;
    std::deque<tona::TensorInfo> tensors;
};

BoltShape bolt_shape(const BoltFile& f) {
    BoltShape b;
    b.hp = bolt_hparams(f);
    const tona::NemotronHparams& h = b.hp;
    b.wp.dense = f.w[0], b.wp.embedding = f.w[1], b.wp.experts = f.w[2], b.wp.expert_bytes = f.w[3];
    b.wp.dense_lm_head = f.w[4], b.wp.experts_per_token = f.w[5];
    for (uint32_t i = 0; i < h.n_layer; i++) {
        tona::NemotronLayer L;
        L.kind = static_cast<tona::BoltBlockKind>(f.kind[i] == 1 ? 1 : f.kind[i] == 2 ? 2 : 0);
        L.n_kv = f.n_kv[i], L.n_expert = f.n_expert[i], L.n_used = f.n_used[i], L.expert_ff = f.expert_ff[i];
        if (L.kind == tona::BoltBlockKind::Moe) {
            b.tensors.emplace_back().bytes = f.up_bytes[i];
            L.moe.up_exps = &b.tensors.back();
            b.tensors.emplace_back().bytes = f.down_bytes[i];
            L.moe.down_exps = &b.tensors.back();
        }
        b.layers.push_back(L);
    }
    return b;
}

// What the engine's start reserves for the LiLiCorr drafter in every plan (nh_backend.cu dr_res)
size_t bolt_drafter_reserve(const BoltFile& f) {
    return tona::cuda::nh_drafter_reserve(tona::cuda::nh_drafter_estimate(f.w[6], f.u[13], f.u[14]));
}

std::string bolt_note(const Settings& s, const BoltFile& f) {
    using namespace tona::cuda;
    const BoltShape b = bolt_shape(f);
    const KvPlanOptions opt;
    const NhSeqLayout sl = compute_nh_seq_layout(b.hp, b.layers, opt.int8);
    int used = 0;  // experts a token uses in the MoE blocks
    for (const tona::NemotronLayer& l : b.layers) used = std::max<int>(used, static_cast<int>(l.n_used));
    const KvShape shape{1, 0, sl.kv_row_bytes, sl.kv_row_bytes, 0, used};
    const auto plan = [&](const OffloadLimits& l) {
        return plan_kv_split<NhOffloadPlan>(
            shape, l, opt, [&](const OffloadLimits& x) { return plan_nh_offload_vram(b.wp, b.hp, b.layers, sl, x); });
    };
    OffloadLimits lim = limits_of(s);
    if (s.drafter == "dflash") lim.reserve_vram += bolt_drafter_reserve(f);
    return note_of(s, choose_seq_step(lim, plan, nullptr, kContextLossShare, false));
}

const KolibriFile* kolibri_file_of(const std::string& model) {
    for (const KolibriFile& f : kKolibriFiles)
        if (model == f.id) return &f;
    return nullptr;
}

tona::Kolibri1Hparams kolibri_hparams(const KolibriFile& f) {
    tona::Kolibri1Hparams h;
    h.n_layer = f.u[0], h.d = f.u[1], h.vocab = f.u[2], h.n_head = f.u[3], h.n_head_kv = f.u[4];
    h.head_dim = f.u[5], h.window = f.u[6], h.n_dense = f.u[7], h.dense_ff = f.u[8];
    h.n_expert = f.u[9], h.n_expert_used = f.u[10], h.expert_ff = f.u[11], h.shexp_ff = f.u[12];
    h.index_topk = f.u[13], h.pool_block = f.u[14], h.pool_blocks = f.u[15];
    for (uint32_t l = 0; l < h.n_layer; l++) {
        h.is_window.push_back(static_cast<uint8_t>(f.is_window[l]));
        h.is_pool_source.push_back(static_cast<uint8_t>(f.is_pool_source[l]));
        h.kv_source.push_back(f.kv_source[l]);
    }
    return h;
}

// The cache is in the plan's state size, with no split: the engine's start calls the same two functions
std::string kolibri_note(const Settings& s, const KolibriFile& f) {
    const tona::Kolibri1Hparams h = kolibri_hparams(f);
    tona::WeightPlan wp;
    wp.dense = f.w[0], wp.embedding = f.w[1], wp.experts = f.w[2], wp.expert_bytes = f.w[3];
    wp.dense_lm_head = f.w[4], wp.experts_per_token = f.w[5];
    const tona::cuda::kolibri::KolibriSeqLayout sl = tona::cuda::kolibri::compute_kolibri_seq_layout(h, s.ctx);
    tona::cuda::OffloadLimits lim = limits_of(s);
    const auto plan = [&](const tona::cuda::OffloadLimits& l) {
        return tona::cuda::kolibri::plan_kolibri_offload_vram(wp, h, sl, l);
    };
    return note_of(s, choose_seq_step(lim, plan, nullptr, tona::kContextLossShare, false));
}

}  // namespace

namespace {

// The models of the HIP Mega: its slot table keeps a further chat cold, so the plan counts the first chat's cache
// whole and for the others only what they commit when they start (core/memory/slot_patch.h deferred_vram_bytes)
bool hip_mega_model(const std::string& model) {
    return model == "ornith-1.5-35b-a3b" || q4_file_of(model) || bolt_file_of(model) || kolibri_file_of(model);
}

}  // namespace

bool kv_is_stepped(const std::string& backend, const std::string& model) {
    if (backend == "metal") return unified_stepped_model(model);
    if (backend == "hip") return hip_mega_model(model);
    return backend == "cuda" &&
           (ornith_rule_applies(backend, model) || q4_file_of(model) || bolt_file_of(model) || kolibri_file_of(model));
}

int kv_full_copies(const std::string& backend, const std::string& model, int agents) {
    // regions of one cache (core/memory/kv_regions.h): a second chat takes rows of the same cache, not a copy of it
    const kvrows::Backend b = backend == "cuda"    ? kvrows::Backend::Cuda
                              : backend == "metal" ? kvrows::Backend::Metal
                                                   : kvrows::Backend::Hip;
    const bool regions = kvrows::one_cache_for_all(model, b);
    return kv_is_stepped(backend, model) || regions ? 1 : std::max(1, agents);
}

std::string second_chat_note(const std::string& backend, const Settings& s) {
    if (backend == "metal") return unified_second_chat_note(s);
    if (backend == "hip" && s.seqs >= 2 && hip_mega_model(s.model))
        return "with " + std::to_string(s.seqs) +
               " agents: a second chat starts at once and takes some speed from the first while both run";
    if (backend != "cuda" || s.seqs < 2) return "";
    if (const std::string o = ornith_second_chat_note(backend, s); !o.empty()) return o;
    if (const Q4File* f = q4_file_of(s.model)) return q4_note(s, *f);
    if (const BoltFile* f = bolt_file_of(s.model)) return bolt_note(s, *f);
    if (const KolibriFile* f = kolibri_file_of(s.model)) return kolibri_note(s, *f);
    return "";
}

}  // namespace tona::install
