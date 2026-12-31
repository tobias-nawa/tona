// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// core/memory/grow_plan.h with the planners of Ornith, Coder and Bolt as the setup builds them (no model file needed:
// the shapes come from installer/core/setup/*_files.h) on 8, 12, 16 and 24 GB cards, 1 to 3 agents: today's start
// (the cache rule, then the reserve of the second chat) beside the start of a pool where the chat holds the cells it
// uses and the pages are counted. Bolt's miss curve is MADE UP here (no measured curve exists yet; the common card test
// replaces it with the miss rates of a run of Bolt with TONA_ROUTE_TRACE), so its prices only show the direction.
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>

#include "backends/cuda/cache_rule/ornith_cache.h"
#include "backends/cuda/cache_rule/ornith_price.h"
#include "backends/cuda/models/nemotron_h/nh_cache.h"
#include "backends/cuda/models/nemotron_h/nh_draft_plan.h"
#include "backends/cuda/models/qwen4exp/q4_cache.h"
#include "core/memory/grow_plan.h"
#include "core/setup/bolt_files.h"
#include "core/setup/kv_plan.h"
#include "core/setup/ornith_geometry.h"
#include "core/setup/q4_rule.h"
#include "core/setup/unified_second_chat.h"
#include "models/qwen35moe/miss_curve_data.h"
#include "models/qwen4exp/miss_curve_data.h"
#include "models/qwen4exp/model_data.h"
#include "testing/test_support.h"

namespace {

using namespace tona::cuda;
namespace bk = tona::backend;
namespace in = tona::install;
constexpr int64_t kAsked = 262144;
constexpr double kCards[] = {8.0, 12.0, 16.0, 24.0};
constexpr double kMemoryOfCard = 1.073741824;  // GB of the card name to GiB, as the setup counts
constexpr size_t kGranule = size_t{2} << 20;   // the usual granule; the card test queries it

in::Settings settings_of(const std::string& model, double card, int agents) {
    in::Settings s;
    s.backend = "cuda", s.model = model;
    s.vram_gb = std::floor((card * kMemoryOfCard - 1.0) * 10) / 10;
    s.vram_total_gb = card * kMemoryOfCard;
    s.ram_gb = 58, s.seqs = agents, s.drafter = "mtp", s.ctx = kAsked, s.ctx_auto = true;
    return s;
}

// One model on one card for some agents: everything the rule reads, alive as long as the case
struct Case {
    tona::WeightPlan wp;
    tona::Qwen35Hparams hp;
    SeqLayout sl;
    tona::Hparams q4h;
    Q4SeqLayout q4sl;
    OrnithCacheInput oin;
    Q4CacheInput qin;
    NhCacheInput nin;
    tona::NemotronHparams nhp;
    std::vector<tona::NemotronLayer> layers;
    std::deque<tona::TensorInfo> tensors;
    NhSeqLayout nsl;
    CacheChoiceInput choice, off;  // the start with its head and without it (the model of the rule keeps no copy)
    bk::PageShape pages;
    size_t slot_bytes = 0;  // the planner's bytes of one slot of every layer
    int min_slots = 1;
    bool head = false;
};

void make_ornith(Case& c, const in::CardTerms& t) {
    c.wp = in::ornith_weights(), c.hp = in::ornith_hparams();
    c.sl = compute_seq_layout(c.hp, kKvInt8Default);
    OrnithCacheInput& o = c.oin;
    o.weights = &c.wp, o.hp = &c.hp, o.layout = &c.sl, o.limits = t.limits;
    o.step = ornith_step_shape(c.wp, c.hp, c.sl.kv_row(), t.device_bytes_per_s, t.read_bytes_per_s, t.copy_bytes_per_s);
    o.curve = tona::qwen35moe::kOrnithMissCurve;
    c.head = ornith_has_head(o);
    c.choice = c.head ? ornith_head_choice(o) : ornith_choice(o);
    c.min_slots = static_cast<int>(c.hp.n_expert_used);
    c.slot_bytes = c.wp.expert_bytes * c.hp.n_layer;
    c.pages = {kGranule,
               static_cast<int>(c.hp.n_layer),
               3,
               c.wp.expert_bytes / 3,
               static_cast<int>(c.sl.n_attn),
               c.sl.kv_k_one() + c.sl.kv_v_one()};
}

bool make_coder(Case& c, const in::CardTerms& t) {
    const in::Q4File* f = in::q4_file_of("coder-iq1_m");
    if (f == nullptr) return false;
    c.q4h = in::q4_hparams(*f), c.wp = in::q4_weights(*f, c.q4h);
    c.q4sl = compute_q4_seq_layout(c.q4h, KvPlanOptions{}.int8);
    Q4CacheInput& q = c.qin;
    q.weights = &c.wp, q.hp = &c.q4h, q.layout = &c.q4sl, q.mtp_weight_bytes = f->mtp_bytes;
    q.shape = {1, 0, c.q4sl.kv_row(), c.q4sl.kv_row(), 0, static_cast<int>(c.q4h.n_expert_used)};
    q.limits = t.limits;
    q.step = bk::moe_step_shape(c.wp, static_cast<int>(c.q4h.n_expert), c.q4sl.kv_row(), t.device_bytes_per_s,
                                t.read_bytes_per_s, t.copy_bytes_per_s);
    const tona::Q4ModelData* data = q4_model_data(c.q4h);
    q.curve = data ? *data->miss : tona::kQwen4ExpMissCurve;
    q.gain = data ? data->gain : nullptr;
    c.head = q4_has_head(q);
    c.choice = c.head ? q4_head_choice(q) : q4_choice(q);
    c.min_slots = static_cast<int>(c.q4h.n_expert_used);
    c.slot_bytes = c.wp.expert_bytes * c.q4h.n_layer;
    c.pages = {kGranule, static_cast<int>(c.q4h.n_layer), 3, c.wp.expert_bytes / 3, t.limits.seqs, c.q4sl.kv_row()};
    return true;
}

void make_bolt(Case& c, const in::CardTerms& t, const in::Settings& s) {
    const in::BoltFile& f = in::kBoltFiles[0];
    c.nhp = in::bolt_hparams(f);
    c.wp.dense = f.w[0], c.wp.embedding = f.w[1], c.wp.experts = f.w[2], c.wp.expert_bytes = f.w[3];
    c.wp.dense_lm_head = f.w[4], c.wp.experts_per_token = f.w[5];
    int used = 0;
    for (uint32_t i = 0; i < c.nhp.n_layer; i++) {
        tona::NemotronLayer l;
        l.kind = static_cast<tona::BoltBlockKind>(f.kind[i] == 1 ? 1 : f.kind[i] == 2 ? 2 : 0);
        l.n_kv = f.n_kv[i], l.n_expert = f.n_expert[i], l.n_used = f.n_used[i], l.expert_ff = f.expert_ff[i];
        if (l.kind == tona::BoltBlockKind::Moe) {
            c.tensors.emplace_back().bytes = f.up_bytes[i];
            l.moe.up_exps = &c.tensors.back();
            c.tensors.emplace_back().bytes = f.down_bytes[i];
            l.moe.down_exps = &c.tensors.back();
        }
        used = std::max<int>(used, static_cast<int>(l.n_used));
        c.layers.push_back(l);
    }
    c.nsl = compute_nh_seq_layout(c.nhp, c.layers, KvPlanOptions{}.int8);
    NhCacheInput& n = c.nin;
    n.weights = &c.wp, n.hp = &c.nhp, n.layers = &c.layers, n.layout = &c.nsl;
    n.shape = {1, 0, c.nsl.kv_row_bytes, c.nsl.kv_row_bytes, 0, used};
    n.limits = t.limits;
    n.limits.reserve_vram = static_cast<size_t>(in::engine_reserve_gb(s) * 1e9) +
                            nh_drafter_reserve(nh_drafter_estimate(f.w[6], f.u[13], f.u[14]));
    n.step = bk::moe_step_shape(c.wp, static_cast<int>(c.nhp.n_expert_max), c.nsl.kv_row_bytes, t.device_bytes_per_s,
                                t.read_bytes_per_s, t.copy_bytes_per_s);
    n.curve = tona::MissCurve{{static_cast<int>(c.nhp.n_expert_max) / 4, 0.40}};  // made up, see the top of the file
    c.choice = nh_choice(n);
    c.min_slots = used;
    c.slot_bytes = c.wp.expert_bytes * c.nhp.n_layer;
    c.pages = {kGranule, static_cast<int>(c.nhp.n_layer), 2, c.wp.expert_bytes / 2, t.limits.seqs, c.nsl.kv_row_bytes};
}

std::unique_ptr<Case> make(const std::string& model, double card, int agents) {
    auto c = std::make_unique<Case>();
    const in::Settings s = settings_of(model, card, agents);
    in::CardTerms t = in::card_terms(s, agents, kAsked);
    bool ok = true;
    if (model == "ornith-1.5-35b-a3b")
        make_ornith(*c, t);
    else if (model == "coder-iq1_m")
        ok = make_coder(*c, t);
    else
        make_bolt(*c, t, s);
    if (!ok) return nullptr;
    if (t.reserve_at && model != "nemotron-bolt-74b-a9b-24gb")
        c->choice.limits.reserve_vram = t.reserve_at(c->choice.limits.free_vram);
    c->off = bk::without_head(c->choice);
    return c;
}

bk::CacheModel model_of(const Case& c, bool head) {
    const bk::CacheModel m = bk::detail::cache_model(head ? c.choice : c.off);
    return bk::paged_model(m, c.pages, c.slot_bytes);
}

// The pool's start with the head as a variant, as the engine would pick it
struct Start {
    bk::GrowPlan plan;
    bk::CacheModel model;  // of the variant that won
    bool head = false;
};

Start start_of(const Case& c, const bk::GrowRule& gr) {
    const bk::CacheModel on = model_of(c, true), off = model_of(c, false);
    const bk::GrowChoice g = bk::grow_choose(on, off, gr, kAsked);
    if (std::getenv("GROW_DEBUG")) {
        const bk::GrowPlan a = bk::grow_plan(on, gr, kAsked), b = bk::grow_plan(off, gr, kAsked);
        std::printf(
            "  variants: head on ctx %lld first %d slots %.2f ms full %d slots %.2f ms | off ctx %lld first %d slots "
            "%.2f ms "
            "full %d slots %.2f ms\n",
            static_cast<long long>(a.ctx), a.slots_first, a.first_ms, a.slots_full, a.full_ms,
            static_cast<long long>(b.ctx), b.slots_first, b.first_ms, b.slots_full, b.full_ms);
    }
    if (std::getenv("GROW_DEBUG") && g.plan.ctx > 0) {
        for (int64_t len = 4096; len <= g.plan.ctx; len += 4096) {
            const bk::CachePlacement a = bk::detail::best_hot(on, gr, g.plan.ctx, len);
            const bk::CachePlacement b = bk::detail::best_hot(off, gr, g.plan.ctx, len);
            if (a.slots > 0 && b.slots > 0 && !bk::drafter_keeps(a.short_ms, b.short_ms)) {
                std::printf("  drafter crossover: from chat length %lld the head costs more (%.2f vs %.2f ms)\n",
                            static_cast<long long>(len), a.short_ms, b.short_ms);
                break;
            }
        }
    }
    return {g.plan, g.head ? on : off, g.head};
}

struct OldStart {
    bk::CachePlacement place;
    const bk::CacheChoiceInput* in;  // the variant that won: its price is the one to read the placement with
    bool head = false;
};

OldStart old_start(const Case& c) {
    if (!c.head) return {bk::choose_placement(c.choice), &c.choice, false};
    const bk::HeadChoice h = bk::choose_head_placement(c.choice);
    return {h.placement, h.head ? &c.choice : &c.off, h.head};
}

// The price of a chat of length len in today's start: its slots, and the cells past the head read cold
double old_ms(const bk::CacheChoiceInput& in, const bk::CachePlacement& p, int64_t len) {
    const double cells = static_cast<double>(std::max<int64_t>(0, len - p.hot));
    const double cap = in.price.cold_cell_cap;
    return in.price.step_ms(p.slots) + in.price.cold_ms_per_cell * (cap > 0.0 ? std::min(cells, cap) : cells);
}

// A pool never gives a chat a longer pass than today's start does at the same length, for every length up to today's
// context. `ladder` counts the lengths checked and `worse` those where it does.
void compare_lengths(const bk::CacheModel& m, const bk::GrowPlan& g, const OldStart& o, bk::GrowRule gr, int& ladder,
                     int& worse) {
    const bk::CachePlacement& old = o.place;
    const int64_t top = std::min(old.ctx, g.ctx);
    for (int64_t len = 4096; len <= top; len += 4096) {
        const bk::CachePlacement now = bk::detail::best_hot(m, gr, g.ctx, len);
        ++ladder;
        if ((now.slots <= 0 || now.short_ms > old_ms(*o.in, old, len) * (1.0 + 1e-9)) && worse++ < 3 &&
            std::getenv("GROW_DEBUG")) {
            std::printf("  len %lld: pool hot %lld slots %d %.2f ms; old hot %lld slots %d %.2f ms\n",
                        static_cast<long long>(len), static_cast<long long>(now.hot), now.slots, now.short_ms,
                        static_cast<long long>(old.hot), old.slots, old_ms(*o.in, old, len));
        }
    }
}

const char* pages_mode_name(int mode) {
    if (mode == 0) return "3 range";
    if (mode == 1) return "record";
    return mode == 3 ? "split" : "no page";
}

void lone_row(const char* name, double card, int pages_mode) {
    auto c = make(name, card, 1);
    if (!c) return;
    if (pages_mode == 1 || pages_mode == 3) c->pages.slot_ranges = 1, c->pages.slot_range_bytes = c->wp.expert_bytes;
    if (pages_mode == 3) c->pages.split = true;
    if (pages_mode == 2) c->pages.granule = 0;
    bk::GrowRule gr;
    gr.min_slots = c->min_slots;
    const OldStart os = old_start(*c);
    const bk::CachePlacement& old = os.place;
    const Start st = start_of(*c, gr);
    const bk::CacheModel& m = st.model;
    const bk::GrowPlan& g = st.plan;
    int ladder = 0, worse = 0;
    if (old.slots > 0 && g.ctx > 0) compare_lengths(m, g, os, gr, ladder, worse);
    std::printf(
        "| %-12.12s | %2.0f GB | %-6s | %7lld | %3d | %6.2f | %7lld | %3d | %3d | %6.2f | %6.2f | %3d of %3d |\n", name,
        card, pages_mode_name(pages_mode), static_cast<long long>(old.ctx), old.slots,
        old_ms(*os.in, old, gr.first_step), static_cast<long long>(g.ctx), g.slots_first, g.slots_full, g.first_ms,
        g.full_ms, worse, ladder);
    if (old.slots >= gr.min_slots) EXPECT(g.ctx >= old.ctx);
    // the owner's rule: while one chat runs it loses at most the share against the fastest start of a lone chat
    // under the same page layout (unpaged 3-range comparison hides 2 MiB rounding across gate/up/down ranges).
    const double base = bk::detail::head_base_ms(model_of(*c, true), model_of(*c, false), kAsked);
    if (base > 0.0 && g.ctx > 0) EXPECT(g.first_ms <= base / (1.0 - tona::kContextLossShare) * (1.0 + 1e-9));
    // Fixed max_ctx allocations (such as MTP KV) grow with g.ctx, so equal-ctx comparison isolates pool behavior.
    if (pages_mode == 2 && st.head == os.head && g.ctx == old.ctx) EXPECT(worse == 0);
}

void agents_row(const char* name, double card, int agents) {
    auto lone = make(name, card, 1);
    auto many = make(name, card, agents);
    if (!lone || !many) return;
    bk::GrowRule gr;
    gr.min_slots = lone->min_slots;
    const Start s1 = start_of(*lone, gr), sn = start_of(*many, gr);
    const bk::CacheModel& mn = sn.model;
    const bk::GrowPlan& g1 = s1.plan;
    // another chat starts: its first step and its state come out of the pool; the first chat keeps the context it has
    const bool together = g1.ctx > 0 && bk::detail::hot_most(mn, gr, g1.ctx) >= g1.hot_first;
    const bk::CachePlacement after = bk::detail::best_hot(mn, gr, g1.ctx, std::min(g1.ctx, gr.first_step));
    std::printf("| %-12.12s | %2.0f GB | %d | %7lld | %3d | %6.2f | %-9s | %3d | %6.2f | %+5.1f%% |\n", name, card,
                agents, static_cast<long long>(g1.ctx), g1.slots_first, g1.first_ms, together ? "together" : "turns",
                after.slots, after.short_ms, after.slots > 0 ? (after.short_ms / g1.first_ms - 1.0) * 100.0 : 0.0);
}

void test_best_hot_tie_breaks_larger_hot() {
    bk::GrowRule gr;
    gr.first_step = 16384;
    gr.min_slots = 1;
    gr.grain = 1024;
    bk::CacheModel m;
    m.price.step_ms = [](int) { return 10.0; };
    m.price.cold_ms_per_cell = 0.01;
    m.price.cold_cell_cap = 2048.0;
    m.slots = [](int64_t, int64_t hot) { return hot <= 8192 ? 16 : 0; };
    m.hot_of = [](int64_t) { return int64_t{4096}; };
    // Sparse attention cap flattens cold cost for hot <= 14336; equal ms prefers larger hot (8192 over 4096).
    const bk::CachePlacement sparse = bk::detail::best_hot(m, gr, 16384);
    EXPECT(sparse.slots == 16 && sparse.hot == 8192);
    // Flat zero cold cost across all hot values picks the largest admissible hot.
    m.price.cold_ms_per_cell = 0.0;
    m.slots = [](int64_t, int64_t hot) { return hot <= 12288 ? 16 : 0; };
    const bk::CachePlacement capped = bk::detail::best_hot(m, gr, 16384);
    EXPECT(capped.slots == 16 && capped.hot == 12288);
}

void test_split_slots_kv_granule_rounding() {
    // 12 KV buffers with 2 MiB granule: 12 KiB total still rounds each buffer to 1 granule (24 MiB total).
    const bk::PageShape p{kGranule, 4, 1, kGranule / 2, 12, 1024, true};
    EXPECT(bk::detail::split_slots(p, 10, 12 * kGranule, size_t{12} * 1024) == 0);
    // Each of the 4 slot layers requires at least 1 page (4 slot pages = 8 MiB -> 16 granules total).
    EXPECT(bk::detail::split_slots(p, 10, 14 * kGranule, size_t{12} * 1024) == 0);
    EXPECT(bk::detail::split_slots(p, 10, 16 * kGranule, size_t{12} * 1024) == 2);
    // Non-divisible kv_bytes rounds per-buffer up across the granule boundary (12 -> 24 KV pages).
    EXPECT(bk::detail::split_slots(p, 10, 16 * kGranule, 12 * kGranule + 1) == 0);
}

void test_best_hot_separates_pool_ctx() {
    bk::GrowRule gr;
    gr.first_step = 16384;
    gr.min_slots = 4;
    gr.grain = 1024;
    bk::CacheModel m;
    m.price.step_ms = [](int slots) { return 100.0 - static_cast<double>(slots); };
    m.price.cold_ms_per_cell = 0.001;
    m.price.cold_cell_cap = 0.0;
    // Fixed max_ctx pool overhead (like qwen4exp idx_pool): slots drop by 1 per 16K of pool_ctx, independent of hot.
    m.slots = [](int64_t pool_ctx, int64_t hot) {
        const int idx_cost = static_cast<int>(pool_ctx / 16384);
        const int kv_cost = static_cast<int>(hot / 32768);
        return std::max(0, 20 - idx_cost - kv_cost);
    };
    m.hot_of = [](int64_t len) { return len; };

    // Asked 131072: at pool_ctx = 131072, idx_cost = 8, kv_cost(131072) = 4 -> 8 slots (>= 4); at first = 16384,
    // kv_cost(16384) = 0 -> 12 slots (NOT 19 slots from pricing idx_pool at pool_ctx = 16384).
    const bk::GrowPlan g = bk::grow_plan(m, gr, 131072);
    EXPECT(g.ctx == 131072);
    EXPECT(g.slots_first == 12);
    EXPECT(g.hot_first == 16384);
    EXPECT(g.slots_full == 8);
    EXPECT(g.hot_full == 131072);
    EXPECT(bk::detail::best_hot(m, gr, 131072, 16384).slots == 12);
    EXPECT(bk::detail::best_hot(m, gr, 16384, 16384).slots == 19);

    // Cold-cell pricing uses len (32768), not pool_ctx (131072): at hot = 16384, cold = 16384 * 0.001 = 16.384 ms.
    const bk::CachePlacement p = bk::detail::best_hot(m, gr, 131072, 32768);
    EXPECT(p.ctx == 32768 && p.hot == 32768 && p.slots == 11);

    // grow_fits rejects ctx when slots(ctx, first) < min_slots even though slots(first, first) >= min_slots.
    m.slots = [](int64_t pool_ctx, int64_t) { return pool_ctx <= 65536 ? 10 : 2; };
    EXPECT(bk::detail::grow_fits(m, gr, 65536));
    EXPECT(!bk::detail::grow_fits(m, gr, 131072));
}

}  // namespace

int main() {
    return tona::test::guard("grow_plan", [] {
        test_best_hot_tie_breaks_larger_hot();
        test_split_slots_kv_granule_rounding();
        test_best_hot_separates_pool_ctx();
        const char* names[] = {"ornith-1.5-35b-a3b", "coder-iq1_m", "nemotron-bolt-74b-a9b-24gb"};
        std::puts(
            "one agent, ms per decode token of the planner's price; `slots` per layer; `worse`: chat lengths (steps of "
            "4096 up to today's context) where the pool is slower than today's start");
        std::puts(
            "| model | card | pages | old ctx | old slots | old ms (16K chat) | new ctx | slots first | slots full | "
            "first ms | full ms | worse |");
        std::puts("|---|---|---|---|---|---|---|---|---|---|---|---|");
        for (const char* n : names)
            for (const double card : kCards)
                for (const int mode : {0, 1, 3, 2}) lone_row(n, card, mode);
        std::puts("\nmore agents: the first chat before another starts is the one-agent row; after it starts:");
        std::puts(
            "| model | card | agents | ctx | slots first | first ms | second chat | slots after | ms after | first "
            "chat "
            "loses |");
        std::puts("|---|---|---|---|---|---|---|---|---|---|");
        for (const char* n : names)
            for (const double card : kCards)
                for (int agents = 2; agents <= 3; ++agents) agents_row(n, card, agents);
        return tona::test::finish("grow_plan");
    });
}
