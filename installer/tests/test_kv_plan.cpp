// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The automatic context and the agents of the setup (core/setup/kv_plan.cpp) over every model with a KV row, HIP, CUDA
// and the Mac's rows, cards of 8 to 32 GB, RAM of 16 to 64 GB and one to four agents. Properties, not numbers: the plan
// fits the card, leaves the experts the slots the engine needs, never shrinks when memory grows or agents leave, and
// starts (the same arithmetic as the engine for the dense weights and the cache: backends/cuda/plan.h
// plan_offload_vram, models/inkling/vram_plan.h; the engine side of that comparison is
// engine/backends/cuda/tests/test_setup_plan_matrix.cpp).
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "backends/metal/host_math.h"
#include "core/catalog.h"
#include "core/context_plan.h"
#include "core/flow.h"
#include "core/memory/kv_rows.h"
#include "core/memory/unified_pool.h"
#include "core/model_memory.h"
#include "core/module.h"
#include "core/setup/inkling_geometry.h"
#include "core/setup/kv_plan.h"
#include "models/inkling/vram_geometry.h"
#include "testing/test_support.h"

namespace in = tona::install;
namespace kv = tona::kvrows;
using namespace tona::test;

namespace {

constexpr double GB = 1e9;
constexpr double kGiB = 1.073741824;

in::Settings settings(const std::string& backend, const std::string& model, double card_gb, double ram_gb, int seqs) {
    in::Settings s;
    s.backend = backend, s.model = model;
    // as the modules recommend: the card's memory less 1 GB (the cap total - 1.0)
    s.vram_gb = std::floor((card_gb * kGiB - 1.0) * 10) / 10;
    s.ram_gb = ram_gb - 6;
    s.seqs = seqs;
    s.drafter = in::default_drafter(model, s);
    return s;
}

// Graphics memory the engine has left for experts after the dense weights, the conversations' state and their cache
double expert_room_gb(const in::Settings& s) {
    const in::ModelMemoryProfile& mem = in::model_memory_of(s.model);
    // the context the engine gives, not the one asked for
    const double kv =
        s.seqs * in::kv_expected_ctx(s.backend, s) * in::kv_bytes_per_pos(s.backend, s.model, s.drafter) / GB;
    return s.vram_gb - mem.vram_base_gb - (s.seqs - 1) * mem.vram_seq_gb - kv;
}

bool in_vram(const std::string& backend, const std::string& model) {
    const kv::BackendRow& r =
        kv::row_for(kv::model_of(model), backend == "cuda" ? kv::Backend::Cuda : kv::Backend::Hip);
    return r.placement == kv::Placement::Vram;
}

bool plan_in_range(int ctx) { return ctx >= 4096 && ctx <= 262144; }

// One setup of the matrix: the plan is in range, a further agent keeps what a coding agent needs, the engine starts
// with the dense weights and the cache in the card and the experts keep their minimum slots
void check_one_setup(const char* backend, const std::string& model, double card, double ram, int want) {
    const in::ModelMemoryProfile& mem = in::model_memory_of(model);
    in::Settings s = settings(backend, model, card, ram, want);
    s.seqs = in::fit_agents(backend, s, want);
    s.ctx = in::plan_kv_context(backend, s);
    EXPECT(s.seqs >= 1 && s.seqs <= std::min(want, in::kv_max_agents(backend, model)));
    EXPECT(plan_in_range(s.ctx));
    if (in_vram(backend, model) && s.seqs > 1) EXPECT(in::kv_expected_ctx(backend, s) >= in::kAgentContextMin);
    if (!in_vram(backend, model) || s.vram_gb < mem.vram_min_gb(1) + 0.5) return;
    EXPECT(expert_room_gb(s) >= mem.min_slots * mem.vram_slot_gb - 1e-9);
    // a recommended context is the floor or more whenever the card can hold it for one agent
    if (s.seqs == 1 && s.vram_gb - mem.vram_min_gb(1) >= 0.5) EXPECT(s.ctx >= 4096);
}

void test_plan_fits_and_leaves_the_experts_their_slots() {
    for (const kv::Model& m : kv::kModels)
        for (const char* backend : {"hip", "cuda"})
            for (double card : {8.0, 12.0, 16.0, 24.0, 32.0})
                for (double ram : {16.0, 32.0, 64.0})
                    for (int want = 1; want <= 4; want++) check_one_setup(backend, std::string(m.id), card, ram, want);
}

// What the user gets must never fall when memory grows or agents leave. The request that the setup writes can fall:
// for Inkling the planner asks for the largest request that fits the card whole when that gives more than the engine's
// own lowering of the top request (engine_request), and the top request otherwise, so the number written moves while
// the context the engine realizes (kv_expected_ctx) only grows.
int realized(const char* backend, in::Settings& s) {
    s.ctx = in::plan_kv_context(backend, s);
    return in::kv_expected_ctx(backend, s);
}

void test_plan_is_monotonic() {
    for (const kv::Model& m : kv::kModels) {
        const std::string model(m.id);
        for (const char* backend : {"hip", "cuda"}) {
            int prev_card = 0;
            for (double card : {8.0, 12.0, 16.0, 24.0, 32.0}) {
                in::Settings s = settings(backend, model, card, 64, 1);
                const int got = realized(backend, s);
                EXPECT(got >= prev_card);
                prev_card = got;
            }
            int prev_ram = 0;
            for (double ram : {16.0, 32.0, 64.0, 128.0}) {
                in::Settings s = settings(backend, model, 16, ram, 1);
                const int got = realized(backend, s);
                EXPECT(got >= prev_ram);
                prev_ram = got;
            }
            int prev_agents = 1 << 30;
            for (int n = 1; n <= 4; n++) {
                in::Settings s = settings(backend, model, 16, 64, n);
                s.seqs = std::min(n, in::kv_max_agents(backend, model));
                const int got = realized(backend, s);
                EXPECT(got <= prev_agents);
                prev_agents = got;
            }
        }
    }
}

// The cases of #1638 point 1: a 12 GB card with 64 GB RAM must not get 256K and two agents for Ornith, and the agents
// of Inkling and Ministral are one.
void test_the_cases_of_the_audit() {
    in::Settings s = settings("cuda", "ornith-1.5-35b-a3b", 12, 64, 2);
    s.seqs = in::fit_agents("cuda", s, 2);
    s.ctx = in::plan_kv_context("cuda", s);
    // The cache of the Ornith family is a VRAM head plus pinned RAM, so the card does not cut the context: two agents
    // of the planned context take s.seqs * ctx * 11,520 B (kv_rows.h) of RAM, which the 58 GB of the setup hold, and
    // the experts keep their slots
    EXPECT(plan_in_range(s.ctx));
    EXPECT(s.seqs * static_cast<double>(s.ctx) * kv::model_of("ornith-1.5-35b-a3b").cuda.pos_bytes / GB <= s.ram_gb);
    EXPECT(expert_room_gb(s) >= 8 * 0.068);
    for (const char* backend : {"hip", "cuda"})
        for (const char* model : {"inkling-2-mini-iq3_s", "ministral-3-14b"})
            EXPECT(in::kv_max_agents(backend, model) == 1);
    EXPECT(in::kv_max_agents("metal", "inkling-2-mini-iq3_s") == in::kMaxAgents);
    EXPECT(in::kv_max_agents("metal", "ministral-3-14b") == in::kMaxAgents);
    // Ornith keeps its cache in RAM on HIP: the card does not limit the context there
    in::Settings hip = settings("hip", "ornith-1.5-35b-a3b", 8, 64, 1);
    EXPECT(in::plan_kv_context("hip", hip) == 262144);
}

// #1638: the installer must not cut below what the engine can give. Today's setup asked for the top and let the
// engine lower it; the plan never gives less than the engine's own planner returns for that request, and shows the
// number the engine will give.
void test_plan_never_below_the_engine_of_today() {
    int compared = 0;
    for (const char* model : {"inkling-2-mini-iq3_s", "ministral-3-14b"})
        for (const char* backend : {"hip", "cuda"})
            for (double card : {8.0, 12.0, 16.0, 24.0, 32.0})
                for (double ram : {16.0, 32.0, 64.0}) {
                    in::Settings s = settings(backend, model, card, ram, 1);
                    const int64_t today = in::kv_engine_ctx(backend, s, 262144);
                    s.ctx = in::plan_kv_context(backend, s);
                    const int64_t now = in::kv_engine_ctx(backend, s, s.ctx);
                    if (today > 0) {
                        EXPECT(now >= today);
                        compared++;
                    } else {
                        EXPECT(plan_in_range(s.ctx));
                    }
                    EXPECT(in::kv_expected_ctx(backend, s) == now);
                }
    EXPECT(compared > 10);
}

// Measured on a 16 GB Radeon (HIP, one sequence, startup log): the context the engine gave for the F16 and the int8
// cache, with and without the drafter. The usable memory there is the card less the engine's 1 GiB reserve (15.95 GB).
in::Hardware pc(bool nvidia, double card_gib);

void test_measured_16gb_card() {
    struct Case {
        bool drafter;
        int64_t row;
        int64_t measured;
    };
    const Case cases[] = {{true, 32768, 101106}, {true, 18432, 179721}, {false, 32768, 130040}, {false, 18432, 231183}};
    // The card as the engine finds it: 17.02 GB free at its start; the setup writes no limit, it plans with the free
    // memory the hardware reports and the engine's own reserve
    in::Hardware h = pc(false, 16);
    // the engine's 17.02 GB are free after its runtime loaded: the card the setup sees holds that runtime as well
    h.gpus[0].vram_total = static_cast<int64_t>(17.17e9) + tona::inkling::kHipRuntimeBytes;
    h.gpus[0].vram_used = static_cast<int64_t>(0.15e9);
    const in::Module* m = in::find_module(h);
    EXPECT(m != nullptr);
    if (!m) return;
    in::Settings s = m->recommend(h);
    EXPECT(!s.vram_limit && std::abs(s.vram_gb - 17.2) < 0.1);
    s.model = "inkling-2-mini-iq3_s", s.seqs = 1, s.ram_gb = 58;
    s.ctx_auto = false;  // these were measured with the full request, not the loss rule
    for (const Case& c : cases) {
        s.drafter = c.drafter ? in::default_drafter(s.model, s) : "none";
        EXPECT(c.drafter == (s.drafter != "none"));
        const double got = static_cast<double>(in::kv_engine_ctx("hip", s, 262144, c.row));
        // below what the engine gave, by at most 5 %: the fit takes 78 to 85 MiB of positions off the plan since these
        // starts, and the setup counts it (kHipPlanShortfallBytes), so it is never above
        EXPECT(got <= static_cast<double>(c.measured) && got >= 0.95 * static_cast<double>(c.measured));
    }
}

// The coarse steps lost a third of the context on a 16 GB AMD card for Inkling: 64K written where the engine gives
// about 90K. The plan never asks for less than the engine gives for the top request, and says what it gives.
// The row of Inkling per platform in the table is the platform's default format (models/inkling/kv_platform.h): 4 bit
// on HIP and Metal (10,240 bytes over 8 visits), int8 on CUDA (18,432) until its own proof is in. On cards of 8 to
// 32 GiB as the setup configures them (the free memory of the card, the engine keeps its own reserve) the plan the
// setup writes equals what the engine gives for that request, and the HIP plan never gives less than the int8 row gave.
// TONA_KV_FORMAT=int8 stays possible: the same call with its row (the `row_bytes` argument) gives the int8 context.
// The numbers are the planner's (calculated); the context a card really gets is measured in the measurement file.
void test_inkling_default_format_per_platform() {
    const kv::Model& m = kv::model_of("inkling-2-mini-iq3_s");
    EXPECT(m.hip.pos_bytes == 10240);
    EXPECT(m.cuda.pos_bytes == 18432);
    EXPECT(m.metal.pos_bytes == 10240);
    struct Want {
        double card_gib;
        int64_t int4_full_request, int8_full_request, planned_int4;
    };
    // "auto" (the setup's default): the engine takes the context at which every expert fits (or the smallest offered
    // one) plus what 2.9 % of decode speed pays for on top of the loss there, priced per layer and visit on the card's
    // memory and link (vram_plan.h plan_exact_context), and never less than a smaller card gets
    // Windows plans with 124 MiB of runtime memory (13 + 111), Linux with 169 MiB (kHipRuntimeBytes) and the fit's 104
    constexpr bool win = tona::inkling::kHipLateRuntimeBytes > 0;
    const Want want[] = {{8, win ? 91663 : 90827, win ? 79967 : 79689, 262144},
                         {12, win ? 114004 : 112226, 94270, 262144},
                         {16, 262144, win ? 211569 : 204633, 262144},
                         {24, 262144, 262144, 262144},
                         {32, 262144, 262144, 262144}};
    for (const Want& w : want) {
        in::Hardware hw = pc(false, w.card_gib);
        hw.gpus[0].vram_used = static_cast<int64_t>(0.15e9);
        const in::Module* mod = in::find_module(hw);
        EXPECT(mod != nullptr);
        if (!mod) continue;
        in::Settings s = mod->recommend(hw);
        s.model = "inkling-2-mini-iq3_s", s.seqs = 1, s.ram_gb = 58;
        s.drafter = in::default_drafter(s.model, s);
        const int64_t four = in::kv_engine_ctx("hip", s, 262144), eight = in::kv_engine_ctx("hip", s, 262144, 18432);
        EXPECT(four == w.int4_full_request);
        EXPECT(eight == w.int8_full_request);
        EXPECT(four >= eight);
        s.ctx = in::plan_kv_context("hip", s);
        EXPECT(s.ctx == w.planned_int4);
        // the drafter is charged per planned position, so a smaller request never gives more than the top request: the
        // setup writes the top request and the engine lowers it to what the card holds
        EXPECT(in::kv_expected_ctx("hip", s) == w.int4_full_request);
        EXPECT(in::kv_engine_ctx("hip", s, s.ctx) == w.int4_full_request);
        in::Settings c = s;
        c.backend = "cuda";
        EXPECT(in::kv_engine_ctx("cuda", c, 262144) == in::kv_engine_ctx("cuda", c, 262144, 18432));
    }
}

void test_inkling_on_16_gb() {
    in::Settings s = settings("hip", "inkling-2-mini-iq3_s", 16, 64, 1);
    s.ctx = in::plan_kv_context("hip", s);
    const int shown = in::kv_expected_ctx("hip", s);
    // 4 bit rows (the HIP default): the card holds nearly the model's whole native context; the engine's fit takes 78
    // to 85 MiB of positions off the plan, so the shown one is a little below it (measured 255,913 to 256,455 of
    // 262,144)
    EXPECT(shown <= 262144 && shown >= 0.97 * 262144);
    EXPECT(shown >= in::kv_engine_ctx("hip", s, 262144));
    // TONA_KV_FORMAT=int8 on the same card: the context of the int8 row, below the native one
    const int64_t int8_ctx = in::kv_engine_ctx("hip", s, 262144, 18432);
    EXPECT(int8_ctx > 65536 && int8_ctx < 262144);
    in::Settings c = settings("cuda", "inkling-2-mini-iq3_s", 16, 64, 1);
    c.ctx = in::plan_kv_context("cuda", c);
    EXPECT(in::kv_expected_ctx("cuda", c) > 65536);
}

in::Hardware pc(bool nvidia, double card_gib) {
    in::Hardware h;
    h.os = "linux", h.cpu_vendor = "AuthenticAMD", h.cpu_family = 26, h.avx2 = h.avx512 = h.avx512_vnni = true;
    h.ram_total = int64_t{64} << 30, h.disk_free = static_cast<int64_t>(1.2e12), h.kfd_access = true;
    in::Gpu g;
    g.vendor = nvidia ? "NVIDIA" : "AMD", g.arch = nvidia ? "sm89" : "gfx1200";
    g.vram_total = static_cast<int64_t>(card_gib * 1073741824.0);
    h.gpus = {g};
    return h;
}

// What the notes of a model on a card say: a warning that names the graphics memory under 8K, a note for chat and
// documents from 8K to 32K
void check_notes_of(const in::Settings& s) {
    const int ctx = in::kv_expected_ctx(s.backend, s);
    bool warned = false, says_memory = false, says_chat = false;
    for (const in::Note& n : in::kv_context_notes(s.backend, s)) {
        warned |= n.warn;
        says_memory |= n.warn && n.text.contains("GB") && n.text.contains("graphics memory");
        says_chat |= !n.warn && n.text.contains("enough for chat and documents");
    }
    EXPECT(warned == (ctx < in::kContextUseful));
    EXPECT(!warned || says_memory);
    EXPECT(says_chat == (ctx >= in::kContextUseful && ctx < in::kContextFloor));
}

// A model that does not start (under 8K) is never recommended, and chosen by hand it is refused in plain words: the
// notes say how much graphics memory it needs and what the card gives. From 8K to 32K it stays, with a note (#1638)
void test_models_that_do_not_start() {
    for (bool nvidia : {false, true})
        for (double card : {8.0, 12.0, 16.0, 24.0, 32.0}) {
            const in::Hardware h = pc(nvidia, card);
            const in::Module* m = in::find_module(h);
            EXPECT(m != nullptr);
            if (!m) continue;
            const in::Settings rec = m->recommend(h);
            EXPECT(in::kv_expected_ctx(rec.backend, rec) >= in::kContextUseful);
            for (const kv::Model& k : kv::kModels) {
                in::Settings s = rec;
                s.model = std::string(k.id), s.drafter = in::default_drafter(s.model, s);
                s.seqs = in::fit_agents(s.backend, s, 1), s.ctx = in::plan_kv_context(s.backend, s);
                if (in_vram(s.backend, s.model)) check_notes_of(s);
            }
        }
}

// One agent first, a second only if both keep 65,536
void test_agents_against_context() {
    for (double card : {12.0, 16.0, 24.0, 32.0}) {
        in::Settings s = settings("cuda", "ornith-1.5-35b-a3b", card, 64, 4);
        const int n = in::fit_agents("cuda", s, 4);
        s.seqs = n;
        s.ctx = in::plan_kv_context("cuda", s);
        EXPECT(n == 1 || in::kv_expected_ctx("cuda", s) >= in::kAgentContextMin);
        if (n == 1) {
            s.seqs = 2;
            EXPECT(in::kv_expected_ctx("cuda", s) < in::kAgentContextMin || in::kv_max_agents("cuda", s.model) < 2);
        }
    }
    // The cache is in RAM on CUDA too: the card does not limit the agents, the RAM does (ram_ctx), so a second agent is
    // kept exactly when two agents keep a usable context
    in::Settings tiny = settings("cuda", "ornith-1.5-35b-a3b", 8, 64, 2);
    const int fitted = in::fit_agents("cuda", tiny, 2);
    tiny.seqs = 2, tiny.ctx = in::plan_kv_context("cuda", tiny);
    EXPECT((fitted == 2) == (tiny.ctx >= in::kAgentContextMin));
    // A model whose cache is in the card names the way to more agents and what it costs
    for (const kv::Model& m : kv::kModels) {
        if (!in_vram("cuda", std::string(m.id)) || in::kv_max_agents("cuda", std::string(m.id)) < 2) continue;
        in::Settings one = settings("cuda", std::string(m.id), 16, 64, 1);
        one.ctx = in::plan_kv_context("cuda", one);
        bool says_cost = false;
        for (const in::Note& n : in::kv_context_notes("cuda", one)) says_cost |= n.text.contains("each get about");
        EXPECT(says_cost);
    }
}

// A row is the one number the setup and the engine tests read. int8 row of one layer = n_kv * 2 * head_dim bytes of
// values + n_kv * 2 * (head_dim / 32) * 4 bytes of scales: 2 heads of 256 give 1,024 + 128 = 1,152; 2 heads of 128 give
// 512 + 64 = 576; 8 heads of 128 give 2,048 + 256 = 2,304. Times the layers that keep a cache: Ornith 10 * 1,152,
// Coder 12 * 1,152, Bolt 8 * 576, Inkling 8 visits * 2,304, Ministral 40 * 2,304 (int8) or 40 * 1,792 (K8V4, HIP and
// CUDA)
void test_rows_follow_the_layouts() {
    EXPECT(kv::model_of("ornith-1.5-35b-a3b").cuda.pos_bytes == 11520);
    EXPECT(kv::model_of("ornith-1.5-35b-a3b").hip.pos_bytes == 11520);
    EXPECT(kv::model_of("coder-iq1_m").cuda.pos_bytes == 13824 && kv::model_of("coder-iq1_m").hip.pos_bytes == 13824);
    EXPECT(kv::model_of("nemotron-bolt-74b-a9b-24gb").hip.pos_bytes == 4608);
    EXPECT(kv::model_of("nemotron-bolt-74b-a9b-24gb").cuda.pos_bytes == 4608);
    EXPECT(kv::model_of("inkling-2-mini-iq3_s").cuda.pos_bytes == 18432);
    EXPECT(kv::model_of("ministral-3-14b").hip.pos_bytes == 71680);  // K8V4 on HIP and CUDA
    EXPECT(kv::model_of("ministral-3-14b").cuda.pos_bytes == 71680);
    // Bolt runs one conversation with its drafter on HIP and CUDA (runtime/mega_build_slots.cpp,
    // nemotron_h/nh_backend.cu)
    EXPECT(in::kv_max_agents("cuda", "nemotron-bolt-74b-a9b-24gb") == 1);
    EXPECT(in::kv_max_agents("hip", "nemotron-bolt-74b-a9b-24gb") == 1);
}

}  // namespace

// An int8 row shrinks the cache, not the dense weights and the experts one token reads: the card still has to hold
// vram_min_gb (3.4 + 8 * 0.055 = 3.84 GB for Inkling, plus the engine's reserve), as the preflight asks. The engine's
// own planner starts on a smaller card, but nobody measured its speed there, so the setup offers no context.
void test_no_context_below_the_expert_floor() {
    const std::string kInkling = "inkling-2-mini-iq3_s";
    const double need = in::model_memory_of(kInkling).vram_min_gb(1) + in::engine_reserve_gb(in::Settings{});
    for (double card : {3.0, 4.0, 5.0, 6.0, 8.0}) {
        const bool holds = std::floor(card * 1.073741824 * 10) / 10 >= need;
        EXPECT((in::kv_card_context(kInkling, "none", card, 32) > 0) == holds);
    }
    EXPECT(in::kv_card_context(kInkling, "none", 4, 32) == 0);
    EXPECT(in::kv_card_context(kInkling, "none", 6, 32) >= in::kContextUseful);
}

// The setup counts the card as the engine does at its start: the larger of the floor and the open programs' use plus
// the margin. With nothing open it is the floor; on a Mac (no total) it is the floor; it never shrinks with more use.
void test_reserve_follows_the_desktop_use() {
    const std::string kInkling = "inkling-2-mini-iq3_s";
    const double floor_gb = in::engine_reserve_gb(in::Settings{});
    for (double card : {8.0, 12.0, 16.0, 24.0}) {
        double last_ctx = 1e9, last_reserve = 0;
        for (double used : {0.0, 1.5, 2.5}) {
            in::Settings s;
            s.backend = "hip", s.model = kInkling, s.seqs = 1, s.ram_gb = 58, s.drafter = "none";
            s.vram_total_gb = card * 1.073741824, s.vram_used_gb = used;
            s.vram_gb = std::floor((s.vram_total_gb - used) * 10) / 10;
            const double reserve = in::engine_reserve_gb(s);
            if (used == 0.0) EXPECT(std::abs(reserve - floor_gb) < 1e-9);
            EXPECT(reserve >= last_reserve && reserve >= floor_gb);
            s.ctx = in::plan_kv_context("hip", s);
            const int ctx = in::kv_expected_ctx("hip", s);
            EXPECT(ctx <= last_ctx);
            std::fprintf(stderr, "reserve table: card %.0f GB, open programs %.1f GB: reserve %.2f GB, context %d\n",
                         card, used, reserve, ctx);
            last_ctx = ctx, last_reserve = reserve;
            EXPECT(in::desktop_use_note(s).empty() == (used < 2 * floor_gb));
        }
    }
    // The CUDA engine keeps 768 MiB on a card without a screen and 1 GiB with one
    in::Settings nv;
    nv.backend = "cuda", nv.vram_total_gb = 16.0, nv.vram_used_gb = 0.5;
    const double shown = in::engine_reserve_gb(nv);
    nv.vram_headless = true;
    EXPECT(std::abs(shown * 768 / 1024 - in::engine_reserve_gb(nv)) < 1e-9);
    in::Settings mac;
    mac.backend = "metal", mac.vram_gb = 24;
    EXPECT(std::abs(in::engine_reserve_gb(mac) - floor_gb / tona::backend::kUnifiedMarginDivisor) < 1e-9 &&
           in::desktop_use_note(mac).empty());
}

// A real 16,311 MiB NVIDIA card with nothing open (measured: the engine plans 238,903 positions for int8 rows with
// its headless floor of 768 MiB). The setup's floor is 1 GiB (the watchdog case). That plan was made before the plan
// counted the graphs, the trail rows of the state, the drafter's snapshot copy and the allocation rounding (stage log
// of the card, 2026-12-23: about 290 MiB, 12.7K positions); the setup now gives 209,341 at the engine's base pass of
// 512 tokens, 12 % under the old engine number (the floors differ as before; the engine's new number is read from its
// next start). A wider pass costs state, so the context never grows with it. Int4 rows reach the 262,144 cap.
void test_card_check() {
    in::Settings s;
    s.backend = "cuda", s.model = "inkling-2-mini-iq3_s", s.seqs = 1, s.ram_gb = 58;
    s.drafter = in::default_drafter(s.model, s);
    s.vram_total_gb = 16311.0 * 1.048576 / 1000, s.vram_used_gb = 0, s.vram_gb = s.vram_total_gb;
    s.ctx_auto = false;  // the measured plan is the one for the number asked, not the automatic rule
    int64_t last = 1ll << 40;
    for (const int pass : {512, 1024, 2048}) {
        const int64_t int8 = in::kv_engine_ctx("cuda", s, 262144, 18432, pass);
        EXPECT(int8 <= last);
        EXPECT(in::kv_engine_ctx("cuda", s, 262144, 10240, pass) >= int8);
        last = int8;
    }
    // the automatic rule gives at least what the request alone gives (it may let the coldest experts leave for more)
    const int64_t fixed = in::kv_engine_ctx("cuda", s, 262144, 18432, 512);
    s.ctx_auto = true;
    EXPECT(in::kv_engine_ctx("cuda", s, 262144, 18432, 512) >= fixed);
}

// The Metal load of Inkling with the first KV step (16,384 positions) at the pass width of a 32 GB Mac, summed from
// the pieces the planner counts, against the loaded size the Mac run printed (13.92 GB at 262,144 with the first step).
// The pool of a 16 GB Mac (13 GB) is below it, and the engine says so in one sentence.
void test_metal_load_against_the_measured_one() {
    const in::InklingFiles& f = in::kInklingFiles;
    int64_t experts = 0;
    for (const int64_t b : f.layer_expert_bytes) experts += b;
    const int64_t first_step = 16384;
    const int64_t drafter = tona::inkling::dspark_estimate_bytes(
        f.drafter_weights, f.drafter_kv_heads, f.drafter_key_length, f.drafter_window, f.drafter_max_block, first_step);
    const tona::inkling::DsparkShape dr{f.drafter_ff, f.drafter_targets, f.drafter_kv_heads * f.drafter_key_length,
                                        f.drafter_key_length};
    const int64_t scratch_all = tona::inkling::metal_dspark_scratch_bytes(f.shape, dr, 2048);
    const int64_t features = dr.targets * 2048 * f.shape.d * 4;  // the Mac run: 0.0755 GB
    EXPECT(std::abs(static_cast<double>(scratch_all - features) / 0.0431e9 - 1.0) < 0.03);
    EXPECT(std::abs(static_cast<double>(features) / 0.0755e9 - 1.0) < 0.01);
    const int64_t load = f.dense_bytes + experts + tona::inkling::metal_embedding_bytes(f.shape) +
                         tona::inkling::metal_fixed_buffer_bytes(f.shape, 2048) +
                         static_cast<int64_t>(tona::metal::kDequantGemmLimitBytes) + drafter -
                         tona::inkling::kDsparkScratchEstimate + scratch_all + first_step * 10240;
    // The terms one by one against the Mac run: mapped weights 11.413 GB (every tensor of the file, the embedding
    // included), the buffers outside the KV and the drafter 1.693 GB, the DSpark weights 0.492 GB
    EXPECT(f.dense_bytes + experts + tona::inkling::metal_embedding_bytes(f.shape) == 11413281792);
    const double fixed = static_cast<double>(tona::inkling::metal_fixed_buffer_bytes(f.shape, 2048) +
                                             static_cast<int64_t>(tona::metal::kDequantGemmLimitBytes));
    EXPECT(std::abs(fixed / 1.693e9 - 1.0) < 0.03);
    EXPECT(f.drafter_weights == 491956352 && f.drafter_weights == tona::inkling::kCudaDrafterWeightBytes);
    EXPECT(std::abs(static_cast<double>(load) / 13.92e9 - 1.0) < 0.01);  // 13.92 GB on the Mac at 262,144
    const int64_t pool16 = tona::inkling::unified_pool_bytes(
        static_cast<int64_t>(13.4e9), static_cast<int64_t>(17.18e9), static_cast<int64_t>(3.44e9));
    EXPECT(pool16 == static_cast<int64_t>(13.4e9) && tona::inkling::unified_pool_short(load, pool16));
    EXPECT(!tona::inkling::unified_pool_short(load, 20ll << 30));
}

int main() {
    return tona::test::guard("kv_plan", [&] {
        return run("kv_plan", [&] {
            test_rows_follow_the_layouts();
            test_the_cases_of_the_audit();
            test_plan_never_below_the_engine_of_today();
            test_inkling_on_16_gb();
            test_inkling_default_format_per_platform();
            test_measured_16gb_card();
            test_agents_against_context();
            test_models_that_do_not_start();
            test_plan_fits_and_leaves_the_experts_their_slots();
            test_plan_is_monotonic();
            test_no_context_below_the_expert_floor();
            test_reserve_follows_the_desktop_use();
            test_card_check();
            test_metal_load_against_the_measured_one();
        });
    });
}
