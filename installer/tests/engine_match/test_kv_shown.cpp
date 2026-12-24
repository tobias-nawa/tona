// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The context the setup shows for an automatic setting (core/setup/kv_plan.cpp kv_shown_ctx), and the CUDA work buffers
// the planner counts (models/inkling/vram_geometry.h cuda_work_bytes) against the sizes the 16 GB card allocated.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include "core/experts/inkling_mini_profile.h"
#include "core/experts/pick_order.h"
#include "core/flow.h"
#include "core/memory/start_terms.h"
#include "core/model_memory.h"
#include "core/module.h"
#include "core/setup/inkling_geometry.h"
#include "core/setup/kv_plan.h"
#include "models/context_floors.h"
#include "models/inkling/host_read_price.h"
#include "models/inkling/vram_constants.h"
#include "models/inkling/vram_geometry.h"
#include "models/inkling/vram_plan.h"
#include "testing/test_support.h"

namespace in = tona::install;
using namespace tona::test;

namespace {

// The shown context of an automatic setting is the engine's value rounded down to a step; the engine's plan for the
// shown value is at least the shown value; a number of the user's own is shown unchanged. Cards of 6 to 24 GB in steps
// of 0.5 GB (the loss rule is not monotone in one request, so a coarse grid hid two cases), both KV formats (int8 and
// int4 rows), both backends.
void test_shown_context_never_above_the_engine() {
    const std::string kInkling = "inkling-2-mini-iq3_s";
    const int step = static_cast<int>(tona::kContextDisplayStep);
    for (const char* backend : {"hip", "cuda"})
        for (double card = 6.0; card <= 24.0; card += 0.5)
            for (const int64_t row : {18432, 10240}) {
                in::Settings s;
                s.backend = backend, s.model = kInkling, s.seqs = 1, s.ram_gb = 58, s.ctx_auto = true;
                s.drafter = in::default_drafter(s.model, s);
                s.vram_total_gb = card * 1.073741824, s.vram_used_gb = 1.2;
                s.vram_gb = std::floor((s.vram_total_gb - s.vram_used_gb) * 10) / 10;
                const int engine = static_cast<int>(in::kv_engine_ctx(backend, s, 262144, row));
                const int shown = in::kv_shown_ctx(s, engine);
                if (engine < step) continue;
                EXPECT(shown % step == 0 && shown <= engine && shown > engine - step);
                EXPECT(in::kv_engine_ctx(backend, s, shown, row) >= shown);
                s.ctx_auto = false;
                EXPECT(in::kv_shown_ctx(s, engine) == engine);
            }
}

// Inkling int8 with the drafter on the 16 GB card, work buffers at a pass of 512, 1,024 and 2,048 tokens: 231, 450 and
// 887 MiB, each the sum of the buffers the load listed
void test_cuda_work_bytes_against_the_card() {
    const in::InklingFiles& f = in::kInklingFiles;
    EXPECT(f.drafter_targets == tona::inkling::kDsparkTargets);
    const struct {
        int pass;
        double mib;
    } measured[] = {{512, 231}, {1024, 450}, {2048, 887}};
    for (const auto& m : measured) {
        const double mib = static_cast<double>(tona::inkling::cuda_work_bytes(f.shape, m.pass, 4)) / (1 << 20);
        EXPECT(std::abs(mib / m.mib - 1.0) < 0.01);
    }
}

}  // namespace

tona::inkling::HostReadShape inkling_read_shape();

// The setup counts the whole runtime figure in the card it plans with; the engine measures the card after its probe (so
// the probe's part is gone from the free memory) and counts the late part itself. Both ways plan the same positions on
// 8, 12, 16 and 24 GB cards, with the share of picks of the profile that ships with the model.
void test_runtime_split_between_setup_and_engine() {
    const in::InklingFiles& f = in::kInklingFiles;
    const std::vector<double> cold =
        tona::backend::default_pick_order(tona::backend::inkling_mini_profile().key,
                                          tona::backend::inkling_mini_profile(), [](const std::string&) {})
            .cold_share;
    EXPECT(cold.size() == static_cast<size_t>(f.n_expert) + 1);
    const int64_t probe = tona::backend::kHipRuntimeBytes - tona::backend::kHipLateRuntimeBytes;
    for (const double card_gib : {8.0, 12.0, 16.0, 24.0}) {
        tona::inkling::VramBudget b;
        b.reserve = 1 << 30, b.non_expert_weights = f.dense_bytes, b.n_expert = f.n_expert, b.n_layer = f.n_layer;
        for (const int64_t e : f.layer_expert_bytes) b.expert_weights += e;
        b.layer_expert_bytes.assign(f.layer_expert_bytes.begin(), f.layer_expert_bytes.end());
        b.loop_start = f.loop_start, b.loop_end = f.loop_end, b.fixed_buffers = 1 << 30;
        b.bytes_per_pos = b.cap_bytes_per_pos = 10240, b.wanted_ctx = 262144, b.free_host_ram = 64ll << 30;
        b.auto_ctx = true, b.cold_share = cold;
        b.decode_loss = tona::inkling::make_decode_loss(inkling_read_shape(), 315e9, 55.7e9, cold);
        const int64_t card = static_cast<int64_t>(card_gib * (1 << 30));
        tona::inkling::VramBudget setup = b, engine = b;
        setup.free_vram = card, setup.runtime_bytes = tona::backend::kHipRuntimeBytes;
        engine.free_vram = card - probe, engine.runtime_bytes = tona::backend::kHipLateRuntimeBytes;
        EXPECT(tona::inkling::plan_vram(setup).max_ctx == tona::inkling::plan_vram(engine).max_ctx);
        EXPECT(tona::inkling::plan_vram(setup).max_ctx >= 2048);
    }
}

// Lasting choices follow from the card, not from the memory free while the setup runs: a card of 16 GB with another
// program holding 15.8 GB gives the drafter and the agents of the idle card, and only the shown context differs.
// Cards of 8 to 24 GB as the old rule (no drafter below 14 GB free) would have seen them.
void test_lasting_choices_ignore_what_is_free() {
    for (double total : {8.0, 10.0, 12.0, 14.0, 16.0, 24.0}) {
        in::Settings idle;
        idle.backend = "cuda", idle.model = "inkling-2-mini-iq3_s", idle.vram_total_gb = total;
        idle.vram_gb = total - 0.2, idle.vram_used_gb = 0.2, idle.ram_gb = 48;
        in::Settings busy = idle;
        busy.vram_gb = 0.2, busy.vram_used_gb = total - 0.2;
        idle.drafter = in::default_drafter(idle.model, idle), busy.drafter = in::default_drafter(busy.model, busy);
        EXPECT(idle.drafter == (total < 14.0 ? "none" : "dflash"));
        EXPECT(idle.drafter == busy.drafter);
        EXPECT(in::fit_agents("cuda", in::idle_card(idle), 2) == in::fit_agents("cuda", in::idle_card(busy), 2));
    }
}

// The exact rule of "auto" (vram_plan.h plan_exact_context): the loss recomputed from the final allocation stays within
// the limit (kContextLossShare of decode speed beyond the placement at the base context), for cards of 8, 12 and 16 GB,
// with a table where a double count of the cold share would show (the coldest expert takes no picks at all) and without
// one.
void test_auto_context_keeps_the_loss_within_the_limit() {
    const in::InklingFiles& f = in::kInklingFiles;
    const tona::inkling::HostReadShape shape = inkling_read_shape();
    std::vector<double> zero_first(129);
    for (int n = 0; n <= 128; n++)
        zero_first[(size_t)n] = n <= 1 ? 0.0 : (n - 1) / 127.0 * 1.0;  // the coldest takes nothing
    for (const std::vector<double>& cold : {std::vector<double>{}, zero_first}) {
        for (const double gb : {8.0, 12.0, 16.0}) {
            tona::inkling::VramBudget b;
            b.free_vram = static_cast<int64_t>(gb * 1e9), b.reserve = 1ll << 30;
            b.non_expert_weights = f.dense_bytes, b.fixed_buffers = 1ll << 30, b.drafter_bytes = 640ll << 20;
            b.expert_weights = std::accumulate(f.layer_expert_bytes.begin(), f.layer_expert_bytes.end(), int64_t{0});
            b.bytes_per_pos = 22526, b.wanted_ctx = 262144, b.n_expert = f.n_expert, b.n_layer = f.n_layer;
            b.loop_start = f.loop_start, b.loop_end = f.loop_end;
            b.layer_expert_bytes.assign(f.layer_expert_bytes.begin(), f.layer_expert_bytes.end());
            b.cold_share = cold, b.auto_ctx = true;
            b.decode_loss = tona::inkling::make_decode_loss(shape, 448e9, 5.3e9, cold);
            const tona::inkling::VramPlan p = tona::inkling::plan_vram(b);
            // the base: the context at which every expert is resident, at least the smallest offered one
            const int64_t avail = b.free_vram - b.reserve - b.non_expert_weights - b.fixed_buffers - b.drafter_bytes;
            const int64_t base = std::max<int64_t>(tona::kSmallestOfferedCtx,
                                                   (avail - tona::inkling::expert_total_bytes(b)) / b.bytes_per_pos);
            tona::inkling::VramBudget at_base = b;
            at_base.auto_ctx = false, at_base.wanted_ctx = base;
            const double base_loss = b.decode_loss(tona::inkling::plan_vram(at_base).vram_experts);
            // the rule at this card's memory is the floor of the plan; where the plan equals it, the loss is within the
            // limit
            tona::inkling::detail::Placer placer(f.n_layer, f.n_expert, f.loop_start, f.loop_end);
            const int64_t at_card = tona::inkling::detail::exact_context_at(
                b, avail, tona::inkling::detail::resolve_per_expert_bytes(b, f.n_layer), placer);
            EXPECT(p.max_ctx >= at_card);
            if (p.max_ctx == at_card)
                EXPECT(1.0 - b.decode_loss(p.vram_experts) >=
                       (1.0 - base_loss) * (1.0 - tona::inkling::kContextLossShare) - 1e-9);
            EXPECT(p.max_ctx >= base);
        }
    }
}

// Slots per layer of the plan's core-first allocation with `total` expert slots on the card: the looped core fills
// first
std::vector<int> core_first_slots(const tona::inkling::HostReadShape& s, int total) {
    return tona::inkling::allocate_core_first(s.n_layer, s.n_expert, s.loop_start, s.loop_end, total);
}

tona::inkling::HostReadShape inkling_read_shape() {
    const in::InklingFiles& f = in::kInklingFiles;
    tona::inkling::HostReadShape s;
    s.n_layer = f.n_layer, s.loop_start = f.loop_start, s.loop_end = f.loop_end, s.loop_count = f.loop_count;
    s.n_expert = f.n_expert, s.n_used = static_cast<int>(f.shape.n_used), s.dense_bytes = f.dense_bytes;
    s.layer_expert_bytes.assign(f.layer_expert_bytes.begin(), f.layer_expert_bytes.end());
    return s;
}

// The price of a missing expert from the shapes (models/inkling/host_read_price.h): experts of the core layers (visited
// loop_count times per token) cost loop_count times those of the outer layers, and the core-first allocation lets the
// outer ones leave first.
void test_host_read_price_core_costs_more() {
    const tona::inkling::HostReadShape s = inkling_read_shape();
    const double bw = 448e9, host = 11e9;
    std::vector<int> outer = std::vector<int>((size_t)s.n_layer, s.n_expert), core = outer;
    for (int l = 0; l < s.n_layer; l++) {
        const bool in_core = l >= s.loop_start && l < s.loop_end;
        // the same experts missing: 16 in each of 12 layers, outer layers in one case, core layers in the other
        if (!in_core) outer[(size_t)l] -= 16;
        if (in_core) core[(size_t)l] -= 16;
    }
    const double a = tona::inkling::host_bytes_per_token(s, outer), c = tona::inkling::host_bytes_per_token(s, core);
    double core_bytes = 0, outer_bytes = 0;
    for (int l = 0; l < s.n_layer; l++)
        (l >= s.loop_start && l < s.loop_end ? core_bytes : outer_bytes) += (double)s.layer_expert_bytes[(size_t)l];
    // per byte of missing experts the core costs loop_count times the outer layers
    EXPECT(std::abs((c / core_bytes) / (a / outer_bytes) - (double)s.loop_count) < 0.01 * s.loop_count);
    EXPECT(tona::inkling::decode_loss(s, outer, bw, host) < tona::inkling::decode_loss(s, core, bw, host));
    // the allocation takes the outer experts first: 1,800 slots keeps the core whole and loses only outer experts
    const std::vector<int> plan = core_first_slots(s, 1800);
    for (int l = s.loop_start; l < s.loop_end; l++) EXPECT(plan[(size_t)l] == s.n_expert);
    EXPECT(tona::inkling::host_bytes_per_token(s, plan) > 0.0);
    EXPECT(tona::inkling::decode_loss(s, std::vector<int>((size_t)s.n_layer, s.n_expert), bw, host) == 0.0);
}

// The two starts of the 16 GB NVIDIA card (PCIe 4.0 x8, 15.75 GB/s per direction, 448 GB/s, index order): 4 GiB held,
// 85 slots per layer on average, 54.7 ms per pass at 1.26 tokens; 8 GiB held, 48 slots, drafter off, 77.5 ms per
// pass at 1.02 tokens. The host read rate that each implies must stay under what the link carries.
void test_host_read_rate_of_the_two_starts() {
    const tona::inkling::HostReadShape s = inkling_read_shape();
    const double bw = 448e9;
    const double resident = tona::inkling::resident_seconds_per_token(s, bw);
    EXPECT(std::abs(resident - 0.0131) < 0.0015);
    auto rate = [&](int slots_total, double seconds_per_token) {
        const double bytes = tona::inkling::host_bytes_per_token(s, core_first_slots(s, slots_total));
        return bytes / (seconds_per_token - resident);
    };
    const double r4 = rate(85 * 24, 54.7e-3 / 1.26), r8 = rate(48 * 24, 77.5e-3 / 1.02);
    EXPECT(r4 > 0 && r8 > 0 && r4 < 15.75e9 && r8 < 15.75e9);
    // the cleanest point: at 85 slots per layer every added draft position costs 35 ms per pass (decode-width run at
    // widths 2, 4 and 7 on one line), whatever the tokens per pass; its bytes are those of one more token's missing
    // picks
    const double slope_rate = tona::inkling::host_bytes_per_token(s, core_first_slots(s, 85 * 24)) / 35e-3;
    EXPECT(std::abs(slope_rate / 15.754e9 -
                    tona::inkling::kCudaMappedReadLinkShare * tona::inkling::kDecodeBandwidthShare) < 0.02);
    EXPECT(slope_rate > 0 && slope_rate < 15.75e9);
}

// The recommendation for every model on one machine plans each model's context once; a setup that took more than a
// moment here would hang for the user (the sort once called the planner in every comparison). The bound is generous for
// a slow machine: kTimeFactor times what this machine needs.
void test_recommendation_is_quick() {
    constexpr double kSecondsHere = 0.2, kTimeFactor = 10.0;
    for (const in::HwBudget& budget : {in::HwBudget{16.0, 32.0, false, true}, in::HwBudget{8.0, 16.0, false, true},
                                       in::HwBudget{24.0, 64.0, false, true}}) {
        const auto t0 = std::chrono::steady_clock::now();
        for (const char* task : {"coding", "knowledge", "documents"}) (void)in::fitting_models(task, budget);
        (void)in::default_selection(budget);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        EXPECT(s < kSecondsHere * kTimeFactor);
    }
}

// The engine against the setup on the same card and settings: the farm's 16,311 MiB card with 600 MiB held by the
// driver (15,711 MiB free), headless floor, Inkling with the drafter, int8 rows, the pass the engine chose (1,024), no
// automatic rule. The engine planned 139,851 positions and gave 138,625 after loading (alloc9 stage log of 2026-12-23,
// the farm's run of build 77d4263a); the setup plans from the same functions, so it may not give more than the engine
// plans, and it stays within 3 % of it.
void test_card_against_the_engine_plan() {
    // The cards of the farm's starts (stage logs of 2026-12-23, build of 9a18fa30): the memory the engine saw free, the
    // drafter, the pass it chose, and the positions its plan gave. The 8 GiB held start is at the planner's smallest
    // offered context (65,536) with experts moved to host RAM.
    struct Start {
        double free_mib;
        bool drafter;
        int pass;
        int64_t engine_planned;
    };
    for (const Start& st : {Start{15711, true, 1024, 139851}, Start{7386, false, 1024, 65536}}) {
        in::Settings s;
        s.backend = "cuda", s.model = "inkling-2-mini-iq3_s", s.seqs = 1, s.ram_gb = 58, s.ctx_auto = false;
        s.drafter = st.drafter ? in::default_drafter(s.model, s) : "none";
        s.vram_total_gb = 16311.0 * 1.048576 / 1000;
        s.vram_used_gb = (16311.0 - st.free_mib) * 1.048576 / 1000, s.vram_headless = true;
        s.vram_gb = s.vram_total_gb - s.vram_used_gb;  // the cap the engine plans with: the free memory
        const int64_t ctx = in::kv_engine_ctx("cuda", s, 262144, 18432, st.pass);
        EXPECT(ctx <= st.engine_planned);
        EXPECT(ctx >= st.engine_planned * 0.97);
    }
}

// The pass the engine chooses (the real planner path of the setup, models/inkling/pass_choice.h) at three cards of the
// 16 GB class with the drafter on and the wanted context at its top: the wide pass pays at 7,386 and 9,434 MiB free,
// far from any edge, and at the measured card (11,482 MiB, 4 GiB held), where its context costs less than the prefill
// it saves
void test_pass_choice_on_the_engines_path() {
    for (const double free_mib : {7386.0, 9434.0, 11482.0}) {
        in::Settings s;
        s.backend = "cuda", s.model = "inkling-2-mini-iq3_s", s.seqs = 1, s.ram_gb = 58, s.ctx_auto = false;
        s.drafter = in::default_drafter(s.model, s);
        s.vram_total_gb = 16311.0 * 1.048576 / 1000;
        s.vram_used_gb = (16311.0 - free_mib) * 1.048576 / 1000, s.vram_headless = true;
        s.vram_gb = s.vram_total_gb - s.vram_used_gb;
        const int64_t chosen = in::kv_engine_ctx("cuda", s, 262144, 18432, 0);
        const int64_t narrow = in::kv_engine_ctx("cuda", s, 262144, 18432, 512);
        const int64_t wide = in::kv_engine_ctx("cuda", s, 262144, 18432, 1024);
        EXPECT(chosen == wide);
        EXPECT(wide <= narrow);
        if (free_mib > 11000.0) EXPECT(wide < narrow);  // the choice is not the one the cards of the table cannot tell
    }
}

// The starts the engine made on the RTX 5060 Ti (16,311 MiB, 464 MiB reserved by the driver) with Inkling, one
// conversation, auto context, 262,144 requested: nvidia-smi's free memory before the start and the context the engine
// gave (farm, 2026-12-24, binary d5d176d7). What the setup shows must not be above it, and not far below it.
void test_shown_context_against_the_engines_starts() {
    struct Start {
        const char* model;
        double used_mib;
        int64_t given;
        int64_t row_bytes;  // 0: the start format of the platform
    };
    // Inkling (int8 rows, its start format on that day) idle and beside a program holding 2 GiB (with the DFlash
    // drafter the setup writes); Ministral idle (15,848 MiB free). The engine's starts of 2026-12-24 on the 16 GB card
    // with the 10% rule. The setup plans with the start value of the link (10 GB/s mapped read), the engine
    // measured 12.6 to 13.0, so the setup stays up to 5% below.
    constexpr double kStartValueSlack = 0.95;
    for (const Start& st :
         {Start{"inkling-2-mini-iq3_s", 0.0, 164597, 18432}, Start{"inkling-2-mini-iq3_s", 2184.0, 96868, 18432},
          Start{"ministral-3-14b", 0.0, 93955, 0}}) {
        in::Settings s;
        s.backend = "cuda", s.model = st.model, s.seqs = 1, s.ram_gb = 58, s.ctx_auto = true;
        s.drafter = in::default_drafter(s.model, s);
        const double mib = 1.048576e6 / 1e9;  // GB per MiB
        s.vram_total_gb = 16311.0 * mib, s.vram_reserved_gb = 464.0 * mib, s.vram_used_gb = st.used_mib * mib;
        s.vram_headless = true;
        s.vram_gb = s.vram_total_gb - s.vram_reserved_gb - s.vram_used_gb;
        const int64_t shown = in::kv_engine_ctx("cuda", s, 262144, st.row_bytes, 0);
        EXPECT(shown <= st.given);
        EXPECT(static_cast<double>(shown) >= kStartValueSlack * static_cast<double>(st.given));
        const in::Settings idle = in::idle_card(s);  // the reserved memory is not the card's to give, even when idle
        EXPECT(idle.vram_gb < s.vram_total_gb - s.vram_reserved_gb + 0.1);
    }
}

// A larger card never gets less in total (conversations x positions) at the same RAM, for every model on both vendors,
// among the cards the setup offers the model on
void test_larger_card_never_gets_less_context() {
    const char* models[] = {"inkling-2-mini-iq3_s",       "ornith-1.5-35b-a3b", "qwen4-35b-a3b",        "coder-iq1_m",
                            "nemotron-bolt-74b-a9b-24gb", "ministral-3-14b",    "bienenelfe-1.1-iq2_xs"};
    for (const char* backend : {"hip", "cuda"})
        for (const char* model : models)
            for (const double ram : {16.0, 32.0, 64.0})
                for (const int asked : {1, 2, 4}) {
                    double before = 0;
                    int agents_before = 0;
                    for (const double card : {8.0, 12.0, 16.0, 24.0}) {
                        in::Settings s;
                        s.backend = backend, s.model = model, s.ram_gb = in::engine_ram_limit_gb(ram * 1.073741824);
                        s.vram_total_gb = card * 1.073741824;
                        s.vram_gb = std::floor(s.vram_total_gb * 10) / 10, s.vram_used_gb = 0;
                        s.vram_headless = std::string(backend) == "cuda";
                        s.drafter = in::default_drafter(s.model, s);
                        s.seqs = in::fit_agents(backend, in::idle_card(s), asked);
                        s.ctx = in::plan_kv_context(backend, s);
                        const int engine = in::kv_expected_ctx(backend, s);
                        const bool offered = engine >= in::kContextUseful && s.vram_gb - in::engine_reserve_gb(s) >=
                                                                                 in::model_memory_of(s).vram_min_gb(1);
                        if (!offered) continue;
                        // A card that makes the second chat cost a short chat more than the loss share gives up the
                        // agent (lone_cost.h), so the total starts again there
                        if (s.seqs < agents_before) before = 0;
                        agents_before = s.seqs;
                        const double total = static_cast<double>(s.seqs) * engine;
                        // One conversation more or less moves the total by up to one grain per conversation: the
                        // fourth conversation drops out when it would fall below kAgentContextMin
                        EXPECT(total + s.seqs * in::kContextGrain >= before);
                        before = std::max(before, total);
                    }
                }
}

// A settings file without a graphics memory size (vram_gb 0, as after `tona config set` on a file that has none) is an
// unknown card, not a card too small: the RAM decides for any number of agents. The reference is the RAM plan itself,
// the largest whole grain that the RAM above the pinned experts holds for all agents.
void test_unknown_card_gets_the_context_of_the_ram() {
    for (const char* model : {"coder-iq1_m", "qwen4-35b-a3b", "ornith-1.5-35b-a3b"})
        for (const int agents : {1, 2, 4}) {
            in::Settings s;
            s.backend = "hip", s.model = model, s.ram_gb = 34, s.vram_gb = 0, s.vram_total_gb = 0;
            s.drafter = in::default_drafter(s.model, s);
            s.seqs = agents;
            const double room = (s.ram_gb - in::model_memory_of(s).pin_all_gb()) * 1e9;
            const double row = in::kv_bytes_per_pos("hip", s.model, s.drafter) * agents;
            const int fit = static_cast<int>(room / row) / in::kContextGrain * in::kContextGrain;
            EXPECT(in::plan_kv_context("hip", s) == std::clamp(fit, in::kContextFloor, 262144));
        }
}

int main() {
    return tona::test::guard("kv_shown", [&] {
        return run("kv_shown", [&] {
            test_shown_context_never_above_the_engine();
            test_cuda_work_bytes_against_the_card();
            test_runtime_split_between_setup_and_engine();
            test_lasting_choices_ignore_what_is_free();
            test_auto_context_keeps_the_loss_within_the_limit();
            test_host_read_price_core_costs_more();
            test_host_read_rate_of_the_two_starts();
            test_recommendation_is_quick();
            test_card_against_the_engine_plan();
            test_pass_choice_on_the_engines_path();
            test_shown_context_against_the_engines_starts();
            test_larger_card_never_gets_less_context();
            test_unknown_card_gets_the_context_of_the_ram();
        });
    });
}
