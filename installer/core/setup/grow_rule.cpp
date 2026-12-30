// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/grow_rule.h"

#include <algorithm>
#include <deque>
#include <vector>

#include "backends/cuda/cache_rule/ornith_cache.h"
#include "backends/cuda/models/nemotron_h/nh_cache.h"
#include "backends/cuda/models/nemotron_h/nh_draft_plan.h"
#include "backends/cuda/models/qwen4exp/q4_cache.h"
#include "core/memory/grow_plan.h"
#include "core/memory/slot_record.h"
#include "core/setup/kv_plan.h"
#include "core/setup/ornith_geometry.h"
#include "core/setup/ornith_plan.h"
#include "core/setup/q4_rule.h"
#include "core/setup/unified_second_chat.h"
#include "models/nemotron_h/miss_curve_data.h"
#include "models/qwen35moe/miss_curve_data.h"
#include "models/qwen4exp/miss_curve_data.h"
#include "models/qwen4exp/model_data.h"

namespace tona::install {
namespace {

constexpr size_t kRecordAlign = 16;

// Worst-case record stride when only the summed expert bytes are stored (three aligned parts: gate, up, down).
size_t conservative_gud_stride(size_t expert_bytes) {
    return tona::backend::align_up(expert_bytes, kRecordAlign) + 2 * kRecordAlign;
}

const BoltFile* bolt_file_by_id(const std::string& model) {
    for (const BoltFile& f : kBoltFiles)
        if (model == f.id) return &f;
    return nullptr;
}

int64_t eval_grow_choice(const tona::cuda::CacheChoiceInput& on, const tona::backend::PageShape& pages, int min_slots,
                         int64_t first_step, int64_t asked) {
    tona::backend::GrowRule rule;
    rule.first_step = first_step;
    rule.min_slots = min_slots;
    const bool has_head = on.price_without_head.has_value();
    const tona::cuda::CacheChoiceInput off = tona::cuda::without_head(on);
    const tona::backend::CacheModel m_on =
        tona::backend::paged_model(tona::backend::detail::cache_model(on), pages, on.slot_step_bytes);
    const tona::backend::CacheModel m_off =
        tona::backend::paged_model(tona::backend::detail::cache_model(off), pages, on.slot_step_bytes);
    const tona::backend::GrowChoice g =
        has_head ? tona::backend::grow_choose(m_on, m_off, rule, asked)
                 : tona::backend::GrowChoice{tona::backend::grow_plan(m_on, rule, asked), false};
    return g.plan.ctx;
}

struct BoltGrowShape {
    tona::NemotronHparams hp;
    tona::WeightPlan wp;
    std::vector<tona::NemotronLayer> layers;
    std::deque<tona::TensorInfo> tensors;
    int max_used = 1;
    size_t sum_exp = 0;
};

BoltGrowShape build_bolt_shape(const BoltFile& f) {
    BoltGrowShape b;
    b.hp = bolt_hparams(f);
    b.wp.dense = f.w[0], b.wp.embedding = f.w[1], b.wp.experts = f.w[2], b.wp.expert_bytes = f.w[3];
    b.wp.dense_lm_head = f.w[4], b.wp.experts_per_token = f.w[5];
    for (uint32_t i = 0; i < b.hp.n_layer; ++i) {
        tona::NemotronLayer l;
        l.kind = static_cast<tona::BoltBlockKind>(f.kind[i] == 1 ? 1 : f.kind[i] == 2 ? 2 : 0);
        l.n_kv = f.n_kv[i], l.n_expert = f.n_expert[i], l.n_used = f.n_used[i], l.expert_ff = f.expert_ff[i];
        if (l.kind == tona::BoltBlockKind::Moe && l.n_expert > 0) {
            b.tensors.emplace_back().bytes = f.up_bytes[i];
            l.moe.up_exps = &b.tensors.back();
            b.tensors.emplace_back().bytes = f.down_bytes[i];
            l.moe.down_exps = &b.tensors.back();
            b.sum_exp += tona::cuda::nh_align256(f.up_bytes[i] / l.n_expert) +
                         tona::cuda::nh_align256(f.down_bytes[i] / l.n_expert);
        }
        b.max_used = std::max<int>(b.max_used, static_cast<int>(l.n_used));
        b.layers.push_back(l);
    }
    return b;
}

}  // namespace

int64_t ornith_grow_ctx(const Settings& s, int agents, int64_t asked, size_t granule) {
    if (!ornith_rule_applies(s.backend, s.model) || !s.ctx_auto) return asked;
    const tona::WeightPlan wp = ornith_weights();
    const tona::Qwen35Hparams hp = ornith_hparams();
    const tona::cuda::SeqLayout sl = tona::cuda::compute_seq_layout(hp, tona::cuda::kKvInt8Default);
    const CardTerms t = card_terms(s, agents, asked);
    tona::cuda::OrnithCacheInput in;
    in.weights = &wp, in.hp = &hp, in.layout = &sl, in.limits = t.limits;
    if (t.reserve_at) in.limits.reserve_vram = t.reserve_at(in.limits.free_vram);
    in.step = tona::cuda::ornith_step_shape(wp, hp, sl.kv_row(), t.device_bytes_per_s, t.read_bytes_per_s,
                                            t.copy_bytes_per_s);
    in.curve = tona::qwen35moe::kOrnithMissCurve;
    const int ranges = sl.kv_v_one() > 0 ? 2 : 1;
    const tona::backend::PageShape pages{granule,
                                         static_cast<int>(hp.n_layer),
                                         1,
                                         conservative_gud_stride(wp.expert_bytes),
                                         static_cast<int>(sl.n_attn) * ranges,
                                         (sl.kv_k_one() + sl.kv_v_one()) / static_cast<size_t>(ranges),
                                         true};
    const tona::cuda::CacheChoiceInput on =
        tona::cuda::ornith_has_head(in) ? tona::cuda::ornith_head_choice(in) : tona::cuda::ornith_choice(in);
    return eval_grow_choice(on, pages, static_cast<int>(hp.n_expert_used), in.limits.env.kv_step_init, asked);
}

int64_t q4_grow_ctx(const Settings& s, const Q4File& f, int agents, int64_t asked, size_t granule) {
    if (s.backend != "cuda" || !s.ctx_auto) return asked;
    const tona::Hparams h = q4_hparams(f);
    const tona::WeightPlan wp = q4_weights(f, h);
    const tona::cuda::Q4SeqLayout sl = tona::cuda::compute_q4_seq_layout(h, tona::cuda::KvPlanOptions{}.int8);
    const CardTerms t = card_terms(s, agents, asked);
    tona::cuda::Q4CacheInput in;
    in.weights = &wp, in.hp = &h, in.layout = &sl;
    in.mtp_weight_bytes = s.drafter == "mtp" ? f.mtp_bytes : 0;
    in.shape = {1, 0, sl.kv_row(), sl.kv_row(), 0, static_cast<int>(h.n_expert_used)};
    in.limits = t.limits;
    if (t.reserve_at) in.limits.reserve_vram = t.reserve_at(in.limits.free_vram);
    in.step = tona::backend::moe_step_shape(wp, static_cast<int>(h.n_expert), sl.kv_row(), t.device_bytes_per_s,
                                            t.read_bytes_per_s, t.copy_bytes_per_s);
    const Q4ModelData* data = q4_model_data(h);
    in.curve = data ? *data->miss : tona::kQwen4ExpMissCurve;
    in.gain = data ? data->gain : nullptr;
    const int ranges = sl.kv_v_one() > 0 ? 2 : 1;
    const tona::backend::PageShape pages{granule,
                                         static_cast<int>(h.n_layer),
                                         1,
                                         conservative_gud_stride(wp.expert_bytes),
                                         static_cast<int>(sl.n_qsa) * ranges,
                                         (sl.kv_k_one() + sl.kv_v_one()) / static_cast<size_t>(ranges),
                                         true};
    const tona::cuda::CacheChoiceInput on =
        tona::cuda::q4_has_head(in) ? tona::cuda::q4_head_choice(in) : tona::cuda::q4_choice(in);
    return eval_grow_choice(on, pages, static_cast<int>(h.n_expert_used), in.limits.env.kv_step_init, asked);
}

int64_t bolt_grow_ctx(const Settings& s, const BoltFile& f, int agents, int64_t asked, size_t granule) {
    if (s.backend != "cuda" || !s.ctx_auto) return asked;
    const BoltGrowShape b = build_bolt_shape(f);
    const tona::cuda::NhSeqLayout sl =
        tona::cuda::compute_nh_seq_layout(b.hp, b.layers, tona::cuda::KvPlanOptions{}.int8);
    if (sl.n_moe == 0 || sl.n_attn == 0) return 0;
    const CardTerms t = card_terms(s, agents, asked);
    tona::cuda::NhCacheInput in;
    in.weights = &b.wp, in.hp = &b.hp, in.layers = &b.layers, in.layout = &sl;
    in.shape = {1, 0, sl.kv_row_bytes, sl.kv_row_bytes, 0, b.max_used};
    in.limits = t.limits;
    if (t.reserve_at) in.limits.reserve_vram = t.reserve_at(in.limits.free_vram);
    if (s.drafter == "dflash")
        in.limits.reserve_vram +=
            tona::cuda::nh_drafter_reserve(tona::cuda::nh_drafter_estimate(f.w[6], f.u[13], f.u[14]));
    in.step = tona::backend::moe_step_shape(b.wp, static_cast<int>(b.hp.n_expert_max), sl.kv_row_bytes,
                                            t.device_bytes_per_s, t.read_bytes_per_s, t.copy_bytes_per_s);
    in.curve = tona::kNemotronHMissCurve;
    const int ranges = sl.kv_v_cell[0] > 0 ? 2 : 1;
    const int n_buf = static_cast<int>(sl.n_attn) * ranges;
    const tona::backend::PageShape pages{granule, static_cast<int>(sl.n_moe),
                                         1,       b.sum_exp / sl.n_moe,
                                         n_buf,   sl.kv_row_bytes / static_cast<size_t>(n_buf),
                                         true};
    tona::cuda::CacheChoiceInput c = tona::cuda::nh_choice(in);
    if (b.sum_exp > 0) c.slot_step_bytes = b.sum_exp;
    return eval_grow_choice(c, pages, b.max_used, in.limits.env.kv_step_init, asked);
}

int64_t grow_rule_ctx(const Settings& s, int agents, int64_t asked, bool vmm_supported, bool windows, size_t granule) {
    if (s.backend != "cuda" || !s.ctx_auto) return asked;
    if (!setup_pages_move(vmm_supported, windows)) return cache_rule_ctx(s, agents, asked);
    if (ornith_rule_applies(s.backend, s.model)) return ornith_grow_ctx(s, agents, asked, granule);
    if (const Q4File* q4 = q4_file_of(s.model)) return q4_grow_ctx(s, *q4, agents, asked, granule);
    if (const BoltFile* bolt = bolt_file_by_id(s.model)) return bolt_grow_ctx(s, *bolt, agents, asked, granule);
    return cache_rule_ctx(s, agents, asked);
}

}  // namespace tona::install
