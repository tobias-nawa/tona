// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Parity and platform-gate checks for installer/core/setup/grow_rule.{h,cpp}:
// - Windows and non-VMM/fallback paths stay on the fixed-split cache rule.
// - On Linux with VMM moving pages, setup context (rounded down for display) is <= engine start context across
//   8, 12, 16, 24, and 32 GB cards, 1 to 2 agents, and free-memory points from the careful estimate to the whole card.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <string>
#include <vector>

#include "backends/cuda/cache_rule/ornith_cache.h"
#include "backends/cuda/cache_rule/start_terms.h"
#include "backends/cuda/models/nemotron_h/nh_cache.h"
#include "backends/cuda/models/nemotron_h/nh_draft_plan.h"
#include "backends/cuda/models/qwen4exp/q4_cache.h"
#include "backends/cuda/vmm/pool_support.h"
#include "core/setup/bolt_files.h"
#include "core/setup/grow_rule.h"
#include "core/setup/kv_plan.h"
#include "core/setup/ornith_geometry.h"
#include "core/setup/q4_rule.h"
#include "core/setup/unified_second_chat.h"
#include "models/nemotron_h/miss_curve_data.h"
#include "models/qwen35moe/miss_curve_data.h"
#include "models/qwen4exp/miss_curve_data.h"
#include "models/qwen4exp/model_data.h"
#include "testing/test_support.h"

namespace {

using namespace tona::cuda;
namespace in = tona::install;

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr double kMemoryOfCard = 1.073741824;
constexpr int64_t kAsked = 262144;
constexpr size_t kGranule = in::kSetupDefaultPageGranule;

in::Settings settings_of(const std::string& model, double card_gb, int agents, const std::string& drafter) {
    in::Settings s;
    s.backend = "cuda", s.model = model, s.drafter = drafter, s.ctx_auto = true;
    s.vram_gb = std::floor((card_gb * kMemoryOfCard - 1.0) * 10) / 10;
    s.vram_total_gb = card_gb * kMemoryOfCard;
    s.ram_gb = 58, s.seqs = agents;
    return s;
}

void check_points(const in::Settings& s, int64_t setup_ctx, double card_gb, auto engine_fn) {
    if (setup_ctx <= 0) return;
    const int shown = in::kv_shown_ctx(s, static_cast<int>(setup_ctx));
    const size_t whole = static_cast<size_t>(card_gb * kGiB) - static_cast<size_t>(tona::backend::kCudaContextBytes);
    const auto from = static_cast<size_t>(std::max(0.0, s.vram_gb * 1e9 - tona::backend::kCudaContextBytes));
    for (const size_t free_vram : {from, from + (whole - from) / 2, whole}) {
        const int64_t eng = engine_fn(free_vram);
        if (shown > eng) {
            std::printf("  above: %s %.0f GB free %.2f GB: setup %lld (shown %d) > engine %lld\n", s.model.c_str(),
                        card_gb, static_cast<double>(free_vram) / 1e9, static_cast<long long>(setup_ctx), shown,
                        static_cast<long long>(eng));
        }
        EXPECT(shown <= eng);
    }
}

void test_platform_gate_and_fallback() {
    EXPECT(tona::backend::pages_move(true, false) && !tona::backend::pages_move(false, false) &&
           !tona::backend::pages_move(true, true));
    EXPECT(!in::setup_pages_move(false, false));
    EXPECT(!in::setup_pages_move(true, true));
    EXPECT(!in::setup_pages_move(false, true));
    EXPECT(in::setup_pages_move(true, false));

    for (const char* model : {"ornith-1.5-35b-a3b", "coder-iq1_m", "qwen4-35b-a3b"}) {
        const in::Settings s = settings_of(model, 12.0, 1, "mtp");
        const int64_t fixed = in::cache_rule_ctx(s, 1, kAsked);
        EXPECT(in::grow_rule_ctx(s, 1, kAsked, false, false) == fixed);
        EXPECT(in::grow_rule_ctx(s, 1, kAsked, true, true) == fixed);
        EXPECT(in::grow_rule_ctx(s, 1, kAsked, false, true) == fixed);
    }
    const in::Settings bolt = settings_of("nemotron-bolt-74b-a9b-24gb", 16.0, 1, "dflash");
    EXPECT(in::grow_rule_ctx(bolt, 1, kAsked, false, false) == kAsked);
    EXPECT(in::grow_rule_ctx(bolt, 1, kAsked, true, true) == kAsked);

    in::Settings manual = settings_of("ornith-1.5-35b-a3b", 12.0, 1, "mtp");
    manual.ctx_auto = false;
    EXPECT(in::grow_rule_ctx(manual, 1, 65536, true, false) == 65536);
}

void test_ornith_grow_setup_not_above_engine() {
    const tona::Qwen35Hparams hp = in::ornith_hparams();
    const tona::WeightPlan wp = in::ornith_weights();
    const SeqLayout sl = compute_seq_layout(hp, kKvInt8Default);
    const int ranges = sl.kv_v_one() > 0 ? 2 : 1;
    const tona::backend::PageShape pages{kGranule,
                                         static_cast<int>(hp.n_layer),
                                         1,
                                         wp.expert_bytes,
                                         static_cast<int>(sl.n_attn) * ranges,
                                         (sl.kv_k_one() + sl.kv_v_one()) / static_cast<size_t>(ranges),
                                         true};
    for (const double card : {8.0, 12.0, 16.0, 24.0, 32.0}) {
        for (const int agents : {1, 2}) {
            const in::Settings s = settings_of("ornith-1.5-35b-a3b", card, agents, "mtp");
            const int64_t setup = in::grow_rule_ctx(s, agents, kAsked, true, false, kGranule);
            const in::CardTerms t = in::card_terms(s, agents, kAsked);
            check_points(s, setup, card, [&](size_t f) {
                OrnithCacheInput at;
                at.weights = &wp, at.hp = &hp, at.layout = &sl, at.limits = t.limits;
                at.limits.free_vram = f, at.limits.reserve_vram = t.reserve_at(f);
                at.step = ornith_step_shape(wp, hp, sl.kv_row(), t.device_bytes_per_s, t.read_bytes_per_s,
                                            t.copy_bytes_per_s);
                at.curve = tona::qwen35moe::kOrnithMissCurve;
                OffloadLimits lim = at.limits;
                KvPlanOptions opt;
                return ornith_apply_grow(at, true, pages, lim, opt) ? lim.max_ctx : int64_t{0};
            });
            std::printf("ornith %.0f GB %d agents: setup grow %lld\n", card, agents, static_cast<long long>(setup));
        }
    }
}

void check_q4_grow_case(const in::Q4File& f, const tona::backend::PageShape& pages, double card, int agents,
                        const char* drafter) {
    const tona::Hparams h = in::q4_hparams(f);
    const tona::WeightPlan wp = in::q4_weights(f, h);
    const KvPlanOptions opt;
    const Q4SeqLayout sl = compute_q4_seq_layout(h, opt.int8);
    const in::Settings s = settings_of(f.id, card, agents, drafter);
    const int64_t setup = in::grow_rule_ctx(s, agents, kAsked, true, false, kGranule);
    const in::CardTerms t = in::card_terms(s, agents, kAsked);
    check_points(s, setup, card, [&](size_t free_vram) {
        Q4CacheInput at;
        at.weights = &wp, at.hp = &h, at.layout = &sl, at.options = opt;
        at.mtp_weight_bytes = std::string(drafter) == "mtp" ? f.mtp_bytes : 0;
        at.shape = {1, 0, sl.kv_row(), sl.kv_row(), 0, static_cast<int>(h.n_expert_used)};
        at.limits = t.limits;
        at.limits.free_vram = free_vram, at.limits.reserve_vram = t.reserve_at(free_vram);
        at.step = tona::backend::moe_step_shape(wp, static_cast<int>(h.n_expert), sl.kv_row(), t.device_bytes_per_s,
                                                t.read_bytes_per_s, t.copy_bytes_per_s);
        const tona::Q4ModelData* data = tona::q4_model_data(h);
        at.curve = data ? *data->miss : tona::kQwen4ExpMissCurve;
        at.gain = data ? data->gain : nullptr;
        OffloadLimits lim = at.limits;
        KvPlanOptions out_opt = opt;
        return q4_apply_grow(at, true, pages, lim, out_opt) ? lim.max_ctx : int64_t{0};
    });
}

void test_q4_grow_setup_not_above_engine() {
    for (const in::Q4File& f : in::kQ4Files) {
        const tona::Hparams h = in::q4_hparams(f);
        const tona::WeightPlan wp = in::q4_weights(f, h);
        const KvPlanOptions opt;
        const Q4SeqLayout sl = compute_q4_seq_layout(h, opt.int8);
        const int ranges = sl.kv_v_one() > 0 ? 2 : 1;
        const tona::backend::PageShape pages{kGranule,
                                             static_cast<int>(h.n_layer),
                                             1,
                                             wp.expert_bytes,
                                             static_cast<int>(sl.n_qsa) * ranges,
                                             (sl.kv_k_one() + sl.kv_v_one()) / static_cast<size_t>(ranges),
                                             true};
        for (const double card : {8.0, 12.0, 16.0, 24.0, 32.0}) {
            for (const int agents : {1, 2}) {
                for (const char* drafter : {"mtp", "none"}) {
                    check_q4_grow_case(f, pages, card, agents, drafter);
                }
            }
        }
    }
}

void test_bolt_grow_setup_not_above_engine() {
    const in::BoltFile& f = in::kBoltFiles[0];
    const tona::NemotronHparams hp = in::bolt_hparams(f);
    tona::WeightPlan wp;
    wp.dense = f.w[0], wp.embedding = f.w[1], wp.experts = f.w[2], wp.expert_bytes = f.w[3];
    wp.dense_lm_head = f.w[4], wp.experts_per_token = f.w[5];
    std::vector<tona::NemotronLayer> layers;
    std::deque<tona::TensorInfo> tensors;
    int max_used = 1;
    size_t sum_exp = 0;
    for (uint32_t i = 0; i < hp.n_layer; ++i) {
        tona::NemotronLayer l;
        l.kind = static_cast<tona::BoltBlockKind>(f.kind[i] == 1 ? 1 : f.kind[i] == 2 ? 2 : 0);
        l.n_kv = f.n_kv[i], l.n_expert = f.n_expert[i], l.n_used = f.n_used[i], l.expert_ff = f.expert_ff[i];
        if (l.kind == tona::BoltBlockKind::Moe && l.n_expert > 0) {
            tensors.emplace_back().bytes = f.up_bytes[i];
            l.moe.up_exps = &tensors.back();
            tensors.emplace_back().bytes = f.down_bytes[i];
            l.moe.down_exps = &tensors.back();
            sum_exp += nh_align256(f.up_bytes[i] / l.n_expert) + nh_align256(f.down_bytes[i] / l.n_expert);
        }
        max_used = std::max<int>(max_used, static_cast<int>(l.n_used));
        layers.push_back(l);
    }
    const KvPlanOptions opt;
    const NhSeqLayout sl = compute_nh_seq_layout(hp, layers, opt.int8);
    const int ranges = sl.kv_v_cell[0] > 0 ? 2 : 1;
    const int n_buf = static_cast<int>(sl.n_attn) * ranges;
    EXPECT(sl.n_moe > 0 && n_buf > 0);
    if (sl.n_moe == 0 || n_buf == 0) return;
    const tona::backend::PageShape pages{kGranule, static_cast<int>(sl.n_moe),
                                         1,        sum_exp / sl.n_moe,
                                         n_buf,    sl.kv_row_bytes / static_cast<size_t>(n_buf),
                                         true};
    for (const double card : {8.0, 12.0, 16.0, 24.0, 32.0}) {
        for (const char* drafter : {"dflash", "none"}) {
            const in::Settings s = settings_of(f.id, card, 1, drafter);
            const int64_t setup = in::grow_rule_ctx(s, 1, kAsked, true, false, kGranule);
            const in::CardTerms t = in::card_terms(s, 1, kAsked);
            const size_t dr_res = std::string(drafter) == "dflash"
                                      ? nh_drafter_reserve(nh_drafter_estimate(f.w[6], f.u[13], f.u[14]))
                                      : 0;
            check_points(s, setup, card, [&](size_t free_vram) {
                NhCacheInput at;
                at.weights = &wp, at.hp = &hp, at.layers = &layers, at.layout = &sl, at.options = opt;
                at.shape = {1, 0, sl.kv_row_bytes, sl.kv_row_bytes, 0, max_used};
                at.limits = t.limits;
                at.limits.free_vram = free_vram, at.limits.reserve_vram = t.reserve_at(free_vram) + dr_res;
                at.step = tona::backend::moe_step_shape(wp, static_cast<int>(hp.n_expert_max), sl.kv_row_bytes,
                                                        t.device_bytes_per_s, t.read_bytes_per_s, t.copy_bytes_per_s);
                at.curve = tona::kNemotronHMissCurve;
                OffloadLimits lim = at.limits;
                KvPlanOptions out_opt = opt;
                return nh_apply_grow(at, true, pages, lim, out_opt) ? lim.max_ctx : int64_t{0};
            });
            std::printf("bolt %.0f GB drafter %s: setup grow %lld\n", card, drafter, static_cast<long long>(setup));
        }
    }
}

}  // namespace

int main() {
    return tona::test::run("setup_grow_rule", [] {
        test_platform_gate_and_fallback();
        test_ornith_grow_setup_not_above_engine();
        test_q4_grow_setup_not_above_engine();
        test_bolt_grow_setup_not_above_engine();
    });
}
