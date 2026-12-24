// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/q4_rule.h"

#include <algorithm>

#include "backends/cuda/cache_rule/cache_choice.h"
#include "backends/cuda/models/qwen4exp/q4_cache.h"
#include "core/memory/start_terms.h"
#include "core/pcie_rate.h"
#include "core/setup/host_note.h"
#include "core/setup/kv_plan.h"
#include "core/setup/ornith_plan.h"
#include "core/setup/rule_memory.h"
#include "models/inkling/vram_constants.h"
#include "models/qwen4exp/miss_curve_data.h"
#include "models/qwen4exp/model_data.h"

namespace tona::install {

namespace {
constexpr double GB = 1e9;
}

const Q4File* q4_file_of(const std::string& model) {
    for (const Q4File& f : kQ4Files)
        if (model == f.id) return &f;
    return nullptr;
}

tona::Hparams q4_hparams(const Q4File& f) {
    tona::Hparams h;
    h.n_layer = f.n_layer, h.d = f.d, h.vocab = f.vocab, h.full_attn_interval = f.full_attn_interval;
    h.n_hc = f.n_hc, h.hc_rank = f.hc_rank;
    h.dn_k_heads = f.dn_k_heads, h.dn_v_heads = f.dn_v_heads, h.dn_head_dim = f.dn_head_dim, h.dn_conv = f.dn_conv;
    h.n_head = f.n_head, h.n_head_kv = f.n_head_kv, h.head_dim = f.head_dim, h.rope_dims = f.rope_dims;
    h.idx_heads = f.idx_heads, h.idx_dim = f.idx_dim, h.idx_top_k = f.idx_top_k, h.idx_block = f.idx_block;
    h.n_expert = f.n_expert, h.n_expert_used = f.n_expert_used, h.expert_ff = f.expert_ff, h.shexp_ff = f.shexp_ff;
    h.ple_heads = f.ple_heads, h.ple_dim = f.ple_dim, h.ple_ngram = f.ple_ngram, h.ple_conv = f.ple_conv;
    return h;
}

tona::WeightPlan q4_weights(const Q4File& f, const tona::Hparams& h) {
    tona::WeightPlan w;
    w.dense = f.dense, w.embedding = f.embedding, w.experts = f.experts, w.expert_bytes = f.expert_bytes;
    w.dense_lm_head = f.dense_lm_head, w.dense_hc = f.dense_hc, w.ple_table = f.ple_table;
    w.ple_row_bytes = f.ple_row_bytes;
    w.experts_per_token = w.expert_bytes * h.n_expert_used * h.n_layer;
    return w;
}

CardTerms card_terms(const Settings& s, int agents, int64_t asked) {
    CardTerms t;
    // the card as the engine has it: the setup's limit less the driver's context, then the engine's own reserve
    const auto card = static_cast<size_t>(std::max(0.0, s.vram_gb * GB - tona::backend::kCudaContextBytes));
    t.limits.max_ctx = asked, t.limits.seqs = agents;
    t.limits.free_vram = card, t.limits.reserve_vram = static_cast<size_t>(engine_reserve_gb(s) * GB);
    t.limits.free_ram_bytes = static_cast<size_t>(s.ram_gb * GB);
    t.limits.total_ram_bytes =
        static_cast<size_t>(machine_ram_gb(s) * GB);  // R grows with the machine, as in the engine
    t.limits.priority = tona::backend::priority_of(s.priority);
    t.limits.enable_mtp = s.drafter == "mtp";
    // the card's own link is measured by the engine at its start; the setup takes the link the card reports (the
    // reference link when it does not) times the share of it that a kernel reads at
    const double link = s.host_link_gbs > 0
                            ? s.host_link_gbs * GB
                            : pcie_bytes_per_s(inkling::kCudaReferenceLinkGen, inkling::kCudaReferenceLinkWidth);
    t.device_bytes_per_s = (s.gpu_gbs > 0 ? s.gpu_gbs : inkling::kCudaReferenceDeviceGbs) * GB;
    t.read_bytes_per_s = link * inkling::kCudaMappedReadLinkShare;
    t.copy_bytes_per_s = link * inkling::kCudaCopyLinkShare;
    const auto total = static_cast<size_t>(s.vram_total_gb * GB);
    if (total > 0) {
        const tona::backend::Priority prio = tona::backend::priority_of(s.priority);
        t.reserve_at = [total, prio](size_t free_vram) {
            return tona::cuda::cuda_startup_reserve_bytes(free_vram, total, false, false, prio);
        };
    }
    t.whole_card = static_cast<size_t>(std::max(0.0, s.vram_total_gb * GB - tona::backend::kCudaContextBytes));
    return t;
}

bool cache_rule_applies(const std::string& backend, const std::string& model) {
    return ornith_rule_applies(backend, model) || (backend == "cuda" && q4_file_of(model) != nullptr);
}

namespace {

// The lowest context over the free memory between the setup's careful estimate and the whole card; with the head as a
// variant where the engine's start has one
int64_t lowest_ctx(tona::cuda::CacheChoiceInput choice, const CardTerms& t, bool head) {
    if (t.reserve_at) choice.limits.reserve_vram = t.reserve_at(choice.limits.free_vram);  // as in ornith_plan.cpp
    return head ? tona::cuda::lowest_head_placement(choice, t.whole_card).ctx
                : tona::cuda::lowest_placement(choice, t.whole_card).ctx;
}

}  // namespace

int64_t q4_rule_ctx(const Settings& s, const Q4File& f, int agents, int64_t asked) {
    using namespace tona::cuda;
    const tona::Hparams h = q4_hparams(f);
    const tona::WeightPlan wp = q4_weights(f, h);
    const KvPlanOptions opt;  // the engine's default: int8 rows, the split on when the cache does not fit
    const Q4SeqLayout sl = compute_q4_seq_layout(h, opt.int8);
    const CardTerms t = card_terms(s, agents, asked);
    Q4CacheInput in;
    in.weights = &wp, in.hp = &h, in.layout = &sl, in.mtp_weight_bytes = s.drafter == "mtp" ? f.mtp_bytes : 0;
    in.shape = {1, 0, sl.kv_row(), sl.kv_row(), 0, static_cast<int>(h.n_expert_used)};
    in.limits = t.limits, in.options = opt;
    in.step = moe_step_shape(wp, static_cast<int>(h.n_expert), sl.kv_row(), t.device_bytes_per_s, t.read_bytes_per_s,
                             t.copy_bytes_per_s);
    const Q4ModelData* data = q4_model_data(h);
    in.curve = data ? *data->miss : tona::kQwen4ExpMissCurve;
    in.gain = data ? data->gain : nullptr;
    const bool head = q4_has_head(in);
    return remembered(rule_key(f.id, data, head, t), [&] {
        const int64_t ctx = lowest_ctx(head ? q4_head_choice(in) : q4_choice(in), t, head);
        if (ctx > 0) return ctx;
        // no placement: the start's planner lowers the context at the lowest free memory, the setup shows that
        if (t.reserve_at) in.limits.reserve_vram = t.reserve_at(in.limits.free_vram);
        return q4_lowered_ctx(in);
    });
}

int64_t cache_rule_ctx(const Settings& s, int agents, int64_t asked) {
    if (!cache_rule_applies(s.backend, s.model) || !s.ctx_auto) return asked;
    const Q4File* q4 = q4_file_of(s.model);
    const int64_t ctx = q4 ? q4_rule_ctx(s, *q4, agents, asked) : ornith_rule_ctx(s, agents, asked);
    // no placement at the lowest free memory: the engine's start does not apply the rule then (the planner lowers the
    // context or says why), and the setup's own estimate stands
    return ctx > 0 ? ctx : asked;
}

}  // namespace tona::install
