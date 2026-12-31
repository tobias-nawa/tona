// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// backends/cuda/models/qwen4exp/q4_cache.h and nemotron_h/nh_cache.h: the cache rule with the planner of Coder
// (qwen4exp) and Bolt (nemotron_h) on the real files when TONA_TEST_QWEN4_GGUF / TONA_TEST_BOLT_GGUF name them, with a
// made-up miss curve (the measured ones are properties of the models, models/*/miss_curve_data.h). Without a file the
// case prints that it did not run.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <tuple>

#include "backends/cuda/cache_rule/ornith_cache.h"
#include "backends/cuda/cache_rule/start_terms.h"
#include "backends/cuda/models/nemotron_h/nh_cache.h"
#include "backends/cuda/models/qwen4exp/q4_cache.h"
#include "core/setup/ornith_geometry.h"
#include "models/nemotron_h/nemotron_h_moe.h"
#include "models/qwen35moe/drafter_gain_data.h"
#include "models/qwen35moe/miss_curve_data.h"
#include "models/qwen4exp/model_data.h"
#include "models/qwen4exp/qwen4exp.h"
#include "testing/test_support.h"

namespace {

using namespace tona::cuda;
constexpr int64_t kMiB = 1 << 20;

// The limits of a start on a card of `card_mib` with nothing else on it: the driver's context off the free memory and
// the engine's own reserve function (plan.h), the MTP head counted as the engine does (read_limits)
OffloadLimits limits_of(int card_mib, int seqs, int64_t ctx) {
    OffloadLimits lim;
    lim.max_ctx = ctx, lim.seqs = seqs, lim.enable_mtp = true;
    const size_t total = static_cast<size_t>(card_mib) * kMiB;
    lim.free_vram = total - static_cast<size_t>(tona::backend::kCudaContextBytes);
    lim.reserve_vram = cuda_startup_reserve_bytes(lim.free_vram, total, false, false);
    lim.free_ram_bytes = size_t{200} << 30, lim.total_ram_bytes = size_t{256} << 30;
    return lim;
}

// Made up: 40 % of the picks miss with a quarter of the experts, a line to none with all of them
tona::MissCurve curve_of(int n_expert) { return {{n_expert / 4, 0.40}, {n_expert / 2, 0.15}}; }

void expect_sane(const tona::backend::CachePlacement& c, const tona::backend::CachePlacement& p, int64_t asked) {
    EXPECT(c.ctx <= asked);
    EXPECT(p.ctx == asked || p.slots == 0);
}

// Cells of the limit test by outcome; every skipped cell has one reason
struct LimitCounts {
    int checked = 0;         // placement above the base context, compared with the base
    int at_base = 0;         // the rule stays at the base context: nothing to compare
    int base_not_whole = 0;  // no whole cache at the base context: the rule is undecided there and so is the engine's
                             // choose_cache (it measures against a whole base), the planner decides
    int no_placement = 0;    // the rule gave no placement although a whole base fits (a failure, counted as one)
};
LimitCounts g_counts;

// The loss limit: what a chat at the base context takes on the same card and request, whole cache, the same head. A
// placement the rule hands out must stay within kContextLossShare of it (a context at or below the base is the base).
void expect_limit(double base_ms, const tona::backend::CachePlacement& c) {
    // the base of the rule: the fastest admissible start at the base context (base_price). Where it does not fit, the
    // rule is undecided and so is the engine's choose_cache, the planner decides (it may still start with a split head)
    if (base_ms <= 0.0) {
        ++g_counts.base_not_whole;
        std::printf("  skipped (no whole base at the base context): placement %d slots\n", c.slots);
        EXPECT(c.slots <= 0);  // undecided, as the engine's rule is when no whole base fits
        return;
    }
    if (c.slots <= 0) {
        ++g_counts.no_placement;
        EXPECT(false);
        return;
    }
    if (c.ctx <= tona::kSmallestOfferedCtx) {
        ++g_counts.at_base;
        return;
    }
    ++g_counts.checked;
    const bool ok = c.short_ms <= base_ms / (1.0 - tona::kContextLossShare) * (1.0 + 1e-9);
    if (!ok)
        std::printf("  LIMIT BROKEN: %lld cells %d slots %.2f ms, base %.2f ms\n", static_cast<long long>(c.ctx),
                    c.slots, c.short_ms, base_ms);
    EXPECT(ok);
}

void print_counts(const char* model) {
    std::printf("%s limit test: %d checked, %d at the base context, %d without a whole base, %d without placement\n",
                model, g_counts.checked, g_counts.at_base, g_counts.base_not_whole, g_counts.no_placement);
    g_counts = {};
}

// What q4_mtp_weight_bytes (qwen4exp/q4_weights.cu) counts: every tensor of the head but the shared embedding and
// output
size_t mtp_weight_bytes(const char* path, const tona::Hparams& hp) {
    const tona::MtpHead head(path, hp);
    size_t total = 0;
    for (const auto& t : head.gguf.tensors())
        if (t.name != "token_embd.weight" && t.name != "output.weight") total += t.bytes;
    return total;
}

// The head as a variant of the rule: the winner stays within the loss share of the faster start of the card at the
// base context (head or not), and a head that was requested is kept unless plain decode is more than the margin faster
void expect_head_choice(const CacheChoiceInput& plain, int n_expert, int card, int seqs) {
    CacheChoiceInput on = plain;
    on.price = tona::backend::drafter_price(plain.price, n_expert, tona::kQwen4ExpDrafterGain);
    on.price_without_head = plain.price;  // as q4_apply builds it
    const CacheChoiceInput off = without_head(on);
    EXPECT(off.price.step_ms(40) == plain.price.step_ms(40));  // the plain variant is priced plain, not with the head
    if (card == 16000 && seqs == 1) {
        // a head that yields 9 tokens a pass is far faster per token than the plain start with its extra slots
        CacheChoiceInput fast = on;
        fast.price = tona::backend::drafter_price(plain.price, n_expert, tona::DrafterGain{5, 9.0, 1.0, 80, "test"});
        EXPECT(choose_with_head(fast, without_head(fast), false).head);
    }
    const HeadChoice h = choose_with_head(on, off, false);
    const int64_t base = tona::kSmallestOfferedCtx;
    CacheChoiceInput b_on = on, b_off = off;
    b_on.limits.max_ctx = b_off.limits.max_ctx = base;
    const double ms_on = base_ms_of(b_on), ms_off = base_ms_of(b_off);
    double base_ms = 1e300;
    if (ms_on > 0.0) base_ms = std::min(base_ms, ms_on);
    if (ms_off > 0.0) base_ms = std::min(base_ms, ms_off);
    std::printf("head choice card %d MiB, %d agent(s): %s, ctx %lld, %d slots, %.2f ms/token (base %.2f)\n", card, seqs,
                h.head ? "head on" : "head off", static_cast<long long>(h.placement.ctx), h.placement.slots,
                h.placement.short_ms, base_ms);
    if (h.placement.slots <= 0 || h.placement.ctx <= base) return;
    EXPECT(h.placement.short_ms <= base_ms / (1.0 - tona::kContextLossShare) * (1.0 + 1e-9));
}

// lowest_head_placement is at most the head choice at every free memory of its range (the setup's promise)
void expect_lowest_head(const CacheChoiceInput& plain, int n_expert, int card) {
    CacheChoiceInput on = plain;
    on.price = tona::backend::drafter_price(plain.price, n_expert, tona::kQwen4ExpDrafterGain);
    on.price_without_head = plain.price;
    const size_t hi = on.limits.free_vram, lo = hi - (size_t{1} << 30);  // a range of 1 GiB below the whole card
    on.limits.free_vram = lo;
    const auto low = lowest_head_placement(on, hi);
    constexpr int kPoints = 33;
    for (int k = 0; k < kPoints; ++k) {
        CacheChoiceInput at = on;
        at.limits.free_vram = lo + (hi - lo) / (kPoints - 1) * k;
        const auto c = choose_head_placement(at);
        if (c.placement.slots > 0 && low.slots > 0 && low.ctx > c.placement.ctx)
            std::printf("  LOWEST BROKEN card %d point %d: lowest %lld, here %lld (head %d)\n", card, k,
                        static_cast<long long>(low.ctx), static_cast<long long>(c.placement.ctx), c.head ? 1 : 0);
        if (c.placement.slots > 0 && low.slots > 0) EXPECT(low.ctx <= c.placement.ctx);
    }
    std::printf("lowest with head, card %d MiB: ctx %lld\n", card, static_cast<long long>(low.ctx));
}

void test_qwen4exp(const char* path) {
    const tona::Qwen4ExpModel m(path);
    const tona::WeightPlan wp = m.plan();
    const Q4SeqLayout sl = compute_q4_seq_layout(m.hp(), true);
    // The head the engine loads with --mtp (TONA_TEST_QWEN4_MTP_GGUF): its weights come off the card before the slots
    const char* mtp_path = std::getenv("TONA_TEST_QWEN4_MTP_GGUF");
    const size_t mtp_bytes = mtp_path ? mtp_weight_bytes(mtp_path, m.hp()) : 0;
    if (!mtp_path) std::puts("qwen4exp: TONA_TEST_QWEN4_MTP_GGUF not set, the head is not counted");
    for (int card = 6000; card <= 32000; card += 2000) {
        for (const int seqs : {1, 2}) {
            for (const bool head : {true, false}) {
                Q4CacheInput i;
                i.weights = &wp, i.hp = &m.hp(), i.layout = &sl;
                i.shape = {
                    static_cast<size_t>(seqs), 0, sl.kv_row(), sl.kv_row(), 0, static_cast<int>(m.hp().n_expert_used)};
                i.mtp_weight_bytes = mtp_bytes;
                i.limits = limits_of(card, seqs, 262144);
                i.limits.enable_mtp = head;
                i.step = moe_step_shape(wp, static_cast<int>(m.hp().n_expert), sl.kv_row(), 448e9, 10e9, 8e9);
                i.curve = curve_of(static_cast<int>(m.hp().n_expert));
                size_t made_at = 0;
                int made_seqs = 0;
                const auto c = choose_placement(q4_choice(i), &made_at, &made_seqs);
                const auto p = place_placement(q4_choice(i));
                std::printf(
                    "qwen4exp card %d MiB, %d agent(s): auto %lld (hot %lld, %d slots), by number %lld (%d slots)\n",
                    card, seqs, static_cast<long long>(c.ctx), static_cast<long long>(c.hot), c.slots,
                    static_cast<long long>(p.ctx), p.slots);
                expect_sane(c, p, 262144);
                Q4CacheInput at_base = i;  // the choice owns no copy of its input: keep it alive
                at_base.limits.max_ctx = tona::kSmallestOfferedCtx;
                at_base.limits.free_vram = made_at;  // the loss limit holds on the card the placement was made for
                at_base.limits.seqs = made_seqs;
                expect_limit(base_ms_of(q4_choice(at_base)), c);
                if (head && mtp_bytes > 0 && seqs == 1 && card % 4000 == 0)
                    expect_lowest_head(q4_choice(i), static_cast<int>(m.hp().n_expert), card);
                if (head && mtp_bytes > 0)
                    expect_head_choice(q4_choice(i), static_cast<int>(m.hp().n_expert), card, seqs);
            }
        }
    }
    print_counts("qwen4exp");
}

// A larger card never gives less context: for 1 to 3 agents, from 6 to 32 GB in steps of half a GB, with the head and
// without it. `ctx_of(card, seqs, head)` is the engine's own choice (the start's free memory, then the best of it and
// of every smaller one); 0: the model does not start there.
void expect_never_less(const char* model, const std::function<int64_t(int, int, bool)>& ctx_of) {
    for (const bool head : {true, false}) {
        for (int seqs = 1; seqs <= 3; ++seqs) {
            int64_t best = 0;
            for (int card = 6000; card <= 32000; card += 500) {
                const int64_t ctx = ctx_of(card, seqs, head);
                if (ctx > 0 && ctx < best)
                    std::printf("  FALLS %s, %d agent(s), head %d: %lld at %d MiB after %lld\n", model, seqs,
                                head ? 1 : 0, static_cast<long long>(ctx), card, static_cast<long long>(best));
                if (ctx > 0) EXPECT(ctx >= best);
                best = std::max(best, ctx);
            }
        }
    }
    std::printf("%s: the context never falls with a larger card (6 to 32 GB, 1 to 3 agents, head and plain)\n", model);
}

// The head as q4_apply and ornith_apply build it: the plain price kept for the variant without it
CacheChoiceInput with_head_price(CacheChoiceInput c, int n_expert, const tona::DrafterGain& g) {
    c.price_without_head = c.price;
    c.price = tona::backend::drafter_price(c.price, n_expert, g);
    return c;
}

// Qwen4-35B-A3B on the 16 GB card of the runs: 262,144 with the head and the cache split, as measured fastest at every
// prompt length (whole cache 108 slots, split 142 slots)
void expect_split_start_on_16gb(const CacheChoiceInput& on) {
    const HeadChoice h = choose_head_placement(on);
    std::printf("16 GB card: head %d, ctx %lld, hot %lld, %d slots\n", h.head ? 1 : 0,
                static_cast<long long>(h.placement.ctx), static_cast<long long>(h.placement.hot), h.placement.slots);
    EXPECT(h.head);
    EXPECT(h.placement.ctx == 262144);
    EXPECT(h.placement.hot < h.placement.ctx);
}

// The promise of the head as a variant (core/memory/cache_choice.h): the chosen start loses at most kContextLossShare
// of its short-chat speed against the fastest admissible start of both variants at the base context, on the card the
// choice was made at. A faster base with the head can lower the context of a plain start (known consequence, see
// docs/backends/cuda.md); the speed promise holds all the same. `make_on` builds the input with the head's price and
// hands it to `visit` while its model stays alive.
using Visit = std::function<void(const CacheChoiceInput&)>;

// The walk over the free memory without the shortcut of tona::backend::detail::reach_of: every point priced in full
template <class Choose>
HeadChoice unpruned(const CacheChoiceInput& in, Choose choose) {
    return tona::backend::detail::best_at_or_below(
        in, tona::backend::detail::most_agents(in), choose,
        [](const CacheChoiceInput&, int64_t) { return tona::backend::detail::Reach::kMore; });
}

// The shortcut must give the very choice of the full walk, with the head as a variant and without, at the same point
void expect_same_as_unpruned(const char* model, int card, int seqs, const CacheChoiceInput& on) {
    const HeadChoice full =
        unpruned(on, [](const CacheChoiceInput& at) { return choose_with_head(at, without_head(at), false); });
    const HeadChoice cut = tona::backend::detail::best_at_or_below(
        on, tona::backend::detail::most_agents(on),
        [](const CacheChoiceInput& at) { return choose_with_head(at, without_head(at), false); },
        [](const CacheChoiceInput& at, int64_t best) { return tona::backend::detail::reach_with_head(at, best); });
    const HeadChoice plain_full = unpruned(on, [](const CacheChoiceInput& at) {
        return HeadChoice{tona::backend::detail::choose_here(at), true, 0.0, 0.0, 0};
    });
    const HeadChoice plain_cut = tona::backend::detail::best_at_or_below(
        on, tona::backend::detail::most_agents(on),
        [](const CacheChoiceInput& at) {
            return HeadChoice{tona::backend::detail::choose_here(at), true, 0.0, 0.0, 0};
        },
        [](const CacheChoiceInput& at, int64_t best) { return tona::backend::detail::reach_here(at, best); });
    const auto same = [](const HeadChoice& a, const HeadChoice& b) {
        return a.placement.ctx == b.placement.ctx && a.placement.hot == b.placement.hot &&
               a.placement.slots == b.placement.slots && a.head == b.head && a.free_vram == b.free_vram &&
               a.seqs == b.seqs;
    };
    if (!same(full, cut) || !same(plain_full, plain_cut))
        std::printf("  SHORTCUT DIFFERS %s card %d, %d agent(s): head variant %lld vs %lld cells, plain %lld vs %lld\n",
                    model, card, seqs, static_cast<long long>(cut.placement.ctx),
                    static_cast<long long>(full.placement.ctx), static_cast<long long>(plain_cut.placement.ctx),
                    static_cast<long long>(plain_full.placement.ctx));
    EXPECT(same(full, cut));
    EXPECT(same(plain_full, plain_cut));
}
bool check_head_promise_at(const char* model, int card, int seqs, const CacheChoiceInput& on) {
    const HeadChoice h = choose_head_placement(on);
    // 12 and 24 GB with one and three agents: the full walk takes about a second a point
    if (card % 12000 == 0 && seqs != 2) expect_same_as_unpruned(model, card, seqs, on);
    if (h.placement.slots <= 0 || h.placement.ctx <= tona::kSmallestOfferedCtx) return false;
    CacheChoiceInput at = on;
    at.limits.max_ctx = tona::kSmallestOfferedCtx;
    at.limits.free_vram = h.free_vram, at.limits.seqs = h.seqs;
    const double ms_on = base_ms_of(at), ms_off = base_ms_of(without_head(at));
    double base = std::max(ms_on, ms_off);
    if (ms_on > 0.0 && ms_off > 0.0) base = std::min(ms_on, ms_off);
    const bool ok = h.placement.short_ms <= base / (1.0 - tona::kContextLossShare) * (1.0 + 1e-9);
    if (!ok)
        std::printf("  PROMISE BROKEN %s card %d, %d agent(s): head %d, %lld cells, %.3f ms, base %.3f ms\n", model,
                    card, seqs, h.head ? 1 : 0, static_cast<long long>(h.placement.ctx), h.placement.short_ms, base);
    EXPECT(ok);
    return true;
}

void expect_head_promise(const char* model, const std::function<void(int, int, const Visit&)>& make_on) {
    int checked = 0;
    for (int card = 6000; card <= 32000; card += 1000) {
        for (int seqs = 1; seqs <= 3; ++seqs) {
            make_on(card, seqs, [&](const CacheChoiceInput& on) {
                if (check_head_promise_at(model, card, seqs, on)) ++checked;
            });
        }
    }
    std::printf("%s head promise: %d choices within the loss share of the fastest start of both variants\n", model,
                checked);
    EXPECT(checked > 0);
}

void test_never_less_qwen4exp(const char* path, const char* mtp_path) {
    const tona::Qwen4ExpModel m(path);
    const tona::Q4ModelData* data = tona::q4_model_data(m.hp());
    if (data == nullptr || data->gain == nullptr || mtp_path == nullptr) {
        std::puts("qwen4exp never-less: no measured entry or no head file for this model, not run");
        return;
    }
    const tona::WeightPlan wp = m.plan();
    const Q4SeqLayout sl = compute_q4_seq_layout(m.hp(), true);
    const size_t mtp_bytes = mtp_weight_bytes(mtp_path, m.hp());
    const auto build = [&](int card, int seqs, bool head, Q4CacheInput& i) {
        i.weights = &wp, i.hp = &m.hp(), i.layout = &sl, i.mtp_weight_bytes = mtp_bytes;
        i.shape = {static_cast<size_t>(seqs), 0, sl.kv_row(), sl.kv_row(), 0, static_cast<int>(m.hp().n_expert_used)};
        i.limits = limits_of(card, seqs, 262144);
        i.limits.enable_mtp = head;
        i.step = moe_step_shape(wp, static_cast<int>(m.hp().n_expert), sl.kv_row(), 448e9, 12.8e9, 14e9);
        i.curve = *data->miss;
    };
    expect_never_less(data->name, [&](int card, int seqs, bool head) {
        Q4CacheInput i;
        build(card, seqs, head, i);
        const CacheChoiceInput c = q4_choice(i);
        const CacheChoiceInput on = with_head_price(c, static_cast<int>(m.hp().n_expert), *data->gain);
        const HeadChoice h = head ? choose_head_placement(on) : HeadChoice{choose_placement(c), false, 0.0, 0.0};
        return h.placement.slots > 0 ? h.placement.ctx : int64_t{0};
    });
    expect_head_promise(data->name, [&](int card, int seqs, const Visit& visit) {
        Q4CacheInput i;
        build(card, seqs, true, i);
        visit(with_head_price(q4_choice(i), static_cast<int>(m.hp().n_expert), *data->gain));
    });
    if (std::string(data->name) == "qwen4-35b-a3b") {
        Q4CacheInput i;
        build(16000, 1, true, i);
        expect_split_start_on_16gb(with_head_price(q4_choice(i), static_cast<int>(m.hp().n_expert), *data->gain));
    }
}

void test_never_less_ornith() {
    const tona::WeightPlan wp = tona::install::ornith_weights();
    const tona::Qwen35Hparams hp = tona::install::ornith_hparams();
    const SeqLayout sl = compute_seq_layout(hp, true);
    expect_never_less("ornith", [&](int card, int seqs, bool head) {
        OrnithCacheInput i;
        i.weights = &wp, i.hp = &hp, i.layout = &sl;
        i.limits = limits_of(card, seqs, 262144);
        i.limits.enable_mtp = head;
        i.step = ornith_step_shape(wp, hp, sl.kv_row(), 448e9, 12.8e9, 14e9);
        i.curve = tona::qwen35moe::kOrnithMissCurve;
        const CacheChoiceInput c = ornith_choice(i);
        const CacheChoiceInput on = with_head_price(c, static_cast<int>(hp.n_expert), tona::kQwen35MoeDrafterGain);
        const HeadChoice h = head ? choose_head_placement(on) : HeadChoice{choose_placement(c), false, 0.0, 0.0};
        return h.placement.slots > 0 ? h.placement.ctx : int64_t{0};
    });
    expect_head_promise("ornith", [&](int card, int seqs, const Visit& visit) {
        OrnithCacheInput i;
        i.weights = &wp, i.hp = &hp, i.layout = &sl;
        i.limits = limits_of(card, seqs, 262144);
        i.step = ornith_step_shape(wp, hp, sl.kv_row(), 448e9, 12.8e9, 14e9);
        i.curve = tona::qwen35moe::kOrnithMissCurve;
        visit(with_head_price(ornith_choice(i), static_cast<int>(hp.n_expert), tona::kQwen35MoeDrafterGain));
    });
}

void test_nemotron_h(const char* path) {
    const tona::NemotronHMoeModel m(path);
    const tona::WeightPlan wp = m.plan();
    const NhSeqLayout sl = compute_nh_seq_layout(m.hp(), m.layers(), true);
    int used = 0;
    for (const auto& l : m.layers()) used = std::max<int>(used, static_cast<int>(l.n_used));
    for (int card = 6000; card <= 32000; card += 2000) {
        for (const int seqs : {1, 2}) {
            NhCacheInput i;
            i.weights = &wp, i.hp = &m.hp(), i.layers = &m.layers(), i.layout = &sl;
            i.shape = {static_cast<size_t>(seqs), 0, sl.kv_row_bytes, sl.kv_row_bytes, 0, used};
            i.limits = limits_of(card, seqs, 262144);
            i.step = moe_step_shape(wp, static_cast<int>(m.hp().n_expert_max), sl.kv_row_bytes, 448e9, 10e9, 8e9);
            i.curve = curve_of(static_cast<int>(m.hp().n_expert_max));
            size_t made_at = 0;
            int made_seqs = 0;
            const auto c = choose_placement(nh_choice(i), &made_at, &made_seqs);
            const auto p = place_placement(nh_choice(i));
            std::printf(
                "nemotron_h card %d MiB, %d agent(s): auto %lld (hot %lld, %d slots), by number %lld (%d slots)\n",
                card, seqs, static_cast<long long>(c.ctx), static_cast<long long>(c.hot), c.slots,
                static_cast<long long>(p.ctx), p.slots);
            expect_sane(c, p, 262144);
            NhCacheInput at_base = i;
            at_base.limits.max_ctx = tona::kSmallestOfferedCtx;
            at_base.limits.free_vram = made_at;
            at_base.limits.seqs = made_seqs;
            expect_limit(base_ms_of(nh_choice(at_base)), c);
        }
    }
    print_counts("nemotron_h");
}

}  // namespace

int main() {
    return tona::test::run("moe_cache_models", [] {
        const char* q4 = std::getenv("TONA_TEST_QWEN4_GGUF");
        const char* nh = std::getenv("TONA_TEST_BOLT_GGUF");
        if (q4 != nullptr)
            test_qwen4exp(q4);
        else
            std::puts("qwen4exp: TONA_TEST_QWEN4_GGUF not set, case not run");
        if (q4 != nullptr) test_never_less_qwen4exp(q4, std::getenv("TONA_TEST_QWEN4_MTP_GGUF"));
        if (const char* a3b = std::getenv("TONA_TEST_QWEN4A3B_GGUF"))
            test_never_less_qwen4exp(a3b, std::getenv("TONA_TEST_QWEN4A3B_MTP_GGUF"));
        test_never_less_ornith();
        if (nh != nullptr)
            test_nemotron_h(nh);
        else
            std::puts("nemotron_h: TONA_TEST_BOLT_GGUF not set, case not run");
    });
}
