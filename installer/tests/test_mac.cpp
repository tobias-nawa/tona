// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Mac in the installer: the Metal module on an invented Apple silicon machine, the Mac's catalog entries (a file
// that comes from another repository under the name the split loader needs, an entry not yet published is refused)
// and the drafter that follows the model. Against a local server; nothing leaves the machine. Usage: test_mac REPO
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <regex>
#include <set>
#include <string>
#include <vector>

#include "core/catalog.h"
#include "core/config.h"
#include "core/describe.h"
#include "core/flow.h"
#include "core/module.h"
#include "core/release/model_fetch.h"
#include "core/release/release_steps.h"
#include "core/report.h"
#include "core/room.h"
#include "core/setup/kv_plan.h"
#include "core/setup/unified_second_chat.h"
#include "testing/test_support.h"
#include "update/tests/update_testkit.h"

namespace fs = std::filesystem;
namespace in = tona::install;
using namespace tona::test;

namespace {

in::Hardware mac(double ram_gib) {
    in::Hardware h;
    h.os = "macos", h.distro_name = "macOS 27.0.1", h.cpu = "Apple M1 Max", h.cpu_vendor = "Apple";
    h.ram_total = static_cast<int64_t>(ram_gib * (1LL << 30)), h.disk_free = static_cast<int64_t>(500e9);
    in::Gpu g;
    g.vendor = "Apple", g.name = "Apple M1 Max", g.arch = "apple-m1-max";
    g.vram_total = h.ram_total / 100 * 78;
    h.gpus = {g};
    return h;
}

bool has_error(const in::Module& m, const in::Hardware& h) {
    for (const in::Note& n : m.check(h, m.recommend(h)))
        if (n.warn) return true;
    return false;
}

// The hardware line says when the working set is the setup's estimate, not the device's number
void test_estimated_working_set() {
    in::Hardware h = mac(32);
    EXPECT(!in::hardware_text(h, in::find_module(h)).contains("estimated"));
    h.gpus[0].vram_estimated = true;
    EXPECT(in::hardware_text(h, in::find_module(h)).contains("GPU working set 26.8 GB (estimated: 78% of the RAM)"));
}

void test_module() {
    const in::Hardware h = mac(32);
    const in::Module* m = in::find_module(h);
    EXPECT(m && m->name() == "metal");
    if (!m) return;
    const in::Settings s = m->recommend(h);
    EXPECT(!s.model.empty() && s.seqs == 1 && s.ctx == m->auto_context(s) && s.ctx >= 32768);
    const in::CatalogEntry* chosen = in::find_entry(s.model);
    EXPECT(chosen && in::pinned(*chosen));
    if (s.drafter != "none") {
        const in::CatalogEntry* head = in::find_entry(in::drafter_entry_id(s.drafter, s.model));
        EXPECT(head && in::pinned(*head));
    }
    // the pre-tiled pair is taken when both entries can be installed; otherwise falls back to the first installable
    // card
    const auto only = [](std::set<std::string> ids) {
        return [ids = std::move(ids)](const std::string& id) { return ids.contains(id); };
    };
    EXPECT(in::metal_apple_model(only({"coder-dmt-164", "mtp-164"})) == "coder-dmt-164");
    EXPECT(in::metal_apple_model(only({"coder-dmt-164", "ornith-1.5-35b-a3b"})) == "ornith-1.5-35b-a3b");
    EXPECT(in::metal_apple_model(only({"mtp-164"})).empty());
    EXPECT(!has_error(*m, h) && !has_error(*m, mac(24)) && !has_error(*m, mac(16)) && has_error(*m, mac(8)));
    // the planner gives Inkling no position on 16 GB (test_inkling_4bit_context), so the setup recommends another model
    EXPECT(m->recommend(mac(16)).model != "inkling-2-mini-iq3_s" && !m->recommend(mac(16)).model.empty());
    in::Hardware old = h;
    old.distro_name = "macOS 14.6";
    EXPECT(has_error(*m, old));
    in::Hardware linux_box = h;  // an Apple GPU name alone is not a Mac
    linux_box.os = "linux";
    EXPECT(!in::metal_apple_module().pick(linux_box));
}

bool holds(const in::Range& r, double v) { return r.lo <= v && v <= r.hi; }

// The pages offer what the module allows: stepped dynamic KV unlocks up to kMaxAgents and standard context steps,
// while "auto" stays off and recommend() still starts conservatively at 1 agent / 32K.
void test_limits() {
    const in::Hardware h = mac(32);
    const in::Module* m = in::find_module(h);
    EXPECT(m != nullptr);
    if (!m) return;
    const in::Limits l = m->limits();
    EXPECT(l.max_agents == in::kMaxAgents && l.auto_context && l.contexts.empty());
    in::Settings s = m->recommend(h);
    in::resolve_context(m, s);
    // The start takes the planner's context ("auto"), at least the measured 32K: the cache grows on demand
    EXPECT(s.seqs == 1 && s.ctx_auto && s.ctx == m->auto_context(s) && s.ctx >= 32768);
    // only a count above the measured one draws the note
    const auto unmeasured = [&](int seqs) {
        in::Settings x = s;
        x.seqs = seqs;
        for (const in::Note& n : m->check(h, x))
            if (n.text.contains("not measured")) return true;
        return false;
    };
    EXPECT(!unmeasured(s.seqs) && unmeasured(s.seqs + 1));
    const std::string conf = in::render(s, "/nonexistent");
    EXPECT(conf.contains(std::format("TONA_CTX='{}'", s.ctx)) && conf.contains("TONA_CTX_AUTO='1'") &&
           conf.contains("TONA_SEQS='1'"));
}

// The Inkling row on Metal is 4 bit by default (models/inkling/kv_platform.h, 10,240 bytes per position over 8 global
// visits; int8 18,432). The setup still writes 32K on a Mac (TONA_CTX_AUTO=0), so the default changes only the room:
// what the engine would give for the full native request, pinned per Mac class with the drafter of the recommended
// setup (DSpark). The weights, buffers and cache share one room, the smaller of the GPU working set and the RAM limit
// less what other programs hold and the margin (core/memory/unified_pool.h): a 16 GB Mac has too little of it for the
// weights and buffers with the drafter, so the engine does not start there (0; the offer data starts at 32 GB). From
// 24 GB on the 4-bit row reaches the native 262,144; int8 reaches 254,587 there. TONA_KV_FORMAT=int8 stays possible:
// the same call with its row gives the int8 context. Calculated by
// the planner; the measured run is in research/measurements/2026-12-23-mac-inkling-kv-int4.md.
void test_inkling_4bit_context() {
    struct Want {
        double gib;
        int64_t int4, int8;
    };
    const Want want[] = {{16, 0, 0}, {24, 262144, 254587}, {32, 262144, 262144}, {64, 262144, 262144}};
    for (const Want& w : want) {
        const in::Hardware h = mac(w.gib);
        in::Settings s = in::metal_apple_module().recommend(h);
        s.model = "inkling-2-mini-iq3_s", s.seqs = 1;
        s.drafter = in::default_drafter(s.model, s);
        const int64_t four = in::kv_engine_ctx("metal", s, 262144),
                      eight = in::kv_engine_ctx("metal", s, 262144, 18432);
        EXPECT(four == w.int4 && eight == w.int8 && four >= eight);
    }
}

// "auto" over the Mac classes (16, 24, 32, 64 GB) and every model with a Mac anchor: a step of the usual sizes, never
// below the floor, never more than the room above the resident weights holds, more room never gives less context, more
// agents never give more.
void test_auto_context() {
    const std::vector<std::string> models = {"coder-dmt-164",
                                             "coder-iq1_m",
                                             "ornith-1.5-35b-a3b",
                                             "qwen4-35b-a3b",
                                             "nemotron-bolt-74b-a9b-24gb",
                                             "inkling-2-mini-iq3_s",
                                             "bienenelfe-1.1-iq2_xs",
                                             "ministral-3-14b"};
    for (const std::string& model : models) {
        int prev_ctx = 0;
        for (const double gib : {16.0, 24.0, 32.0, 64.0}) {
            const in::Hardware h = mac(gib);
            const in::Module* m = in::find_module(h);
            EXPECT(m != nullptr);
            if (!m) return;
            in::Settings s = m->recommend(h);
            s.model = model;
            int prev_seq_ctx = 1 << 30;
            for (int seqs = 1; seqs <= in::kMaxAgents; seqs++) {
                s.seqs = seqs;
                const int ctx = m->auto_context(s);
                // the engine's plan where the weights stay in the GPU (exact positions), else steps of the grain
                EXPECT(ctx == in::kContextFloor || (ctx > 0 && ctx <= in::context_steps().back()));
                // more agents never give more, except where the rule stops reserving for them and they take turns
                // (Ornith and Bolt: core/memory/unified_second_chat.h): the lone chat then keeps the whole pool
                EXPECT(ctx <= prev_seq_ctx || in::unified_stepped_model(model));
                prev_seq_ctx = ctx;
                if (ctx > in::kContextFloor) {
                    const double room_gb = std::min(s.vram_gb, s.ram_gb) * 1e9;
                    EXPECT(static_cast<double>(ctx) * in::kv_bytes_per_pos("metal", s.model, s.drafter) * seqs <=
                           room_gb);
                }
            }
            s.seqs = 1;
            const int one = m->auto_context(s);
            EXPECT(one >= prev_ctx);  // more memory, never less context
            prev_ctx = one;
        }
    }
    // on a 64 GB Mac the small models get past the floor, on 16 GB nothing does
    const in::Hardware big = mac(64), tiny = mac(16);
    in::Settings s = in::find_module(big)->recommend(big);
    s.model = "ornith-1.5-35b-a3b";
    EXPECT(in::find_module(big)->auto_context(s) > in::kContextFloor);
    in::Settings t = in::find_module(tiny)->recommend(tiny);
    t.model = "ornith-1.5-35b-a3b";
    EXPECT(in::find_module(tiny)->auto_context(t) == in::kContextFloor);
    // resolve_context applies it: "auto" set on the Mac is kept and the context follows the plan
    in::Settings r = s;
    r.ctx_auto = true;
    in::resolve_context(in::find_module(big), r);
    EXPECT(r.ctx_auto && r.ctx == in::find_module(big)->auto_context(s));
}

// The M1 Max 32 GB is the anchor: its range holds the measured rates, plus or minus 15 % with the drive known
void test_estimates() {
    in::Hardware h = mac(32);
    h.disk_speed = {true, 0, 0, 7550, "", 6700};  // what the setup probe measures on the anchor (metal_apple.cpp)
    const in::Module* m = in::find_module(h);
    EXPECT(m != nullptr);
    if (!m) return;
    const in::Settings s = m->recommend(h);
    const in::Estimate iq1 = m->estimate(h, s, "coder-iq1_m");
    EXPECT(holds(iq1.decode, 17.9) && holds(iq1.prefill, 136.2) && iq1.context_tokens == 16000);
    EXPECT(std::abs(iq1.width - 0.15) < 1e-9 && iq1.unknown.empty() && iq1.anchor == "M1 Max 32 GB");
    EXPECT(std::abs((iq1.decode.lo + iq1.decode.hi) / 2 - 17.9) < 0.5);
    EXPECT(holds(m->estimate(h, s, "coder-dmt-164").decode, 35.1));
    EXPECT(std::regex_match(in::speed_text(iq1), std::regex("1[45]–2[01] (tok|Token)/s")));
    // no drive speed measured: still the anchor's centre, a wider range, and it says what is missing
    const in::Estimate blind = m->estimate(mac(32), s, "coder-iq1_m");
    EXPECT(holds(blind.decode, 17.9) && blind.width > iq1.width && blind.unknown.size() == 1);
    // The anchor's own hardware with the default settings gives the anchor's rate, whatever else the drive test says: a
    // single sequential read (here 3 GB/s, a fraction of what the expert reads reach) must not slow the estimate
    in::Hardware slow_seq = mac(32);
    slow_seq.disk_speed = {true, 0, 0, 3000, ""};
    EXPECT(holds(m->estimate(slow_seq, s, "coder-iq1_m").decode, 17.9));
    EXPECT(holds(m->estimate(h, m->recommend(h), "coder-iq1_m").decode, 17.9) && iq1.width < 0.151);
    // Longer contexts shrink the Metal expert arena (FP16 QSA KV + indexer #308): decode still drops monotonically
    // from 16K -> 64K -> 128K while staying faster than f32 KV at long context.
    in::Settings s16 = s, s64 = s, s128 = s;
    s16.ctx = 16384, s64.ctx = 65536, s128.ctx = 131072;
    const in::Estimate e16 = m->estimate(h, s16, "coder-iq1_m");
    const in::Estimate e64 = m->estimate(h, s64, "coder-iq1_m");
    const in::Estimate e128 = m->estimate(h, s128, "coder-iq1_m");
    EXPECT(e16.per_agent.lo + e16.per_agent.hi > e64.per_agent.lo + e64.per_agent.hi &&
           e64.per_agent.lo + e64.per_agent.hi > e128.per_agent.lo + e128.per_agent.hi && e128.per_agent.lo > 0);
    // another chip of the backend: plus or minus 30 %, and a lower centre with less memory bandwidth
    in::Hardware pro = h;
    pro.cpu = "Apple M4 Pro";
    const in::Estimate other = m->estimate(pro, s, "coder-iq1_m");
    EXPECT(std::abs(other.width - 0.30) < 1e-9 && other.decode.hi > 0);
    in::Hardware base = h;
    base.cpu = "Apple M1";
    EXPECT(m->estimate(base, s, "coder-iq1_m").decode.hi < iq1.decode.hi);
    // a chip not in the table, a model nobody measured on the Mac: no number
    in::Hardware future = h;
    future.cpu = "Apple M9";
    EXPECT(m->estimate(future, s, "coder-iq1_m").decode.hi == 0 &&
           !m->estimate(future, s, "coder-iq1_m").setup.empty());
    EXPECT(m->estimate(h, s, "unknown-model").decode.hi == 0);
}

// Ornith and Bolt have M1 Max 32 GB anchors and scale down with longer context
void test_ornith_bolt_estimates() {
    in::Hardware h = mac(32);
    h.disk_speed = {true, 0, 0, 7550, "", 6700};
    const in::Module* m = in::find_module(h);
    EXPECT(m != nullptr);
    if (!m) return;
    in::Settings s = m->recommend(h);
    s.ctx = 32768;  // the context of the anchors; the planner's start is longer
    const in::Estimate orn = m->estimate(h, s, "ornith-1.5-35b-a3b");
    const in::Estimate bolt = m->estimate(h, s, "nemotron-bolt-74b-a9b-24gb");
    const in::Estimate qwen4 = m->estimate(h, s, "qwen4-35b-a3b");
    EXPECT(holds(orn.decode, 62.7) && holds(orn.prefill, 617.3) && orn.context_tokens == 4096);
    EXPECT(holds(bolt.decode, 32.1) && holds(bolt.prefill, 214.3) && bolt.context_tokens == 4096);
    EXPECT(holds(qwen4.decode, 49.6) && holds(qwen4.prefill, 422.3) && qwen4.context_tokens == 4096);
    in::Settings s64 = s;
    s64.ctx = 65536;
    EXPECT(m->estimate(h, s64, "ornith-1.5-35b-a3b").per_agent.hi < orn.per_agent.hi);
    EXPECT(m->estimate(h, s64, "nemotron-bolt-74b-a9b-24gb").per_agent.hi < bolt.per_agent.hi);
}

// engine/gguf/gguf.cpp opens part i of a split as <prefix of part 1>-<i>-of-<n>.gguf (tests/test_gguf.cpp)
void test_split_names() {
    static const std::regex re(R"((.*)-(\d{5})-of-(\d{5})\.gguf$)");
    for (const in::CatalogEntry& e : in::embedded_catalog()) {
        if (e.files.size() < 2) continue;
        std::smatch m;
        const std::string first = e.files[0].name();
        // An entry whose first file is no split part carries companion files (a vision projector), not shards
        if (!first.contains("-00001-of-")) continue;
        EXPECT(std::regex_match(first, m, re));
        for (size_t i = 1; i < e.files.size(); i++)
            EXPECT(e.files[i].name() == std::format("{}-{:05}-of-{:05}.gguf", m[1].str(), i + 1, e.files.size()));
    }
}

void test_mac_entries() {
    const in::CatalogEntry* d = in::find_entry("coder-dmt-164");
    const in::CatalogEntry* ref = in::find_entry("coder-iq1_m");
    EXPECT(d && ref && d->files.size() == 2 && !in::pinned(*d) && in::pinned(*ref));
    if (!d || !ref || d->files.size() != 2) return;
    const in::ModelFile& p2 = d->files[1];
    EXPECT(p2.name() == "coder-DMT-164e-00002-of-00002.gguf" && p2.sha256 == ref->files[1].sha256);
    EXPECT(in::model_url({}, *d, p2) == in::model_url({}, *ref, ref->files[1]));  // the pinned ISTA file
    EXPECT(in::drafter_entry_id("mtp", "coder-dmt-164") == "mtp-164" &&
           in::drafter_entry_id("dflash", "coder-dmt-164") == "dflash-q8_0");
    const in::CatalogEntry* mtp = in::find_entry("mtp-164");
    EXPECT(mtp && mtp->kind == "drafter" && !in::pinned(*mtp));
}

void test_unpublished_is_refused(const fs::path& dir) {
    const in::CatalogEntry* d = in::find_entry("coder-dmt-164");
    TestServer srv;
    in::ModelSource src;
    src.base = "http://127.0.0.1:" + std::to_string(srv.port());
    src.fetch.allow_http_loopback = true;
    const std::string err = d ? in::fetch_model(*d, (dir / "m").string(), src, "", [](const std::string&) {}) : "";
    EXPECT(err.contains("not published") && !fs::exists(dir / "m"));
}

std::string sha_of(const std::string& s) {
    tona::update::Sha256 h;
    h.update(s.data(), s.size());
    const auto d = h.finish();
    return tona::update::to_hex(d.data(), d.size());
}

// Part 2 from another repository and revision, saved under part 1's prefix; an existing download under its
// repository name is linked
void test_file_from_other_repo(const fs::path& dir) {
    const std::string a(5000, 'a'), b(7000, 'b'), ra(40, '1'), rb(40, '2');
    in::CatalogEntry e;
    e.id = "two", e.kind = "model", e.repo = "org/mine", e.revision = ra;
    e.files = {{"m-00001-of-00002.gguf", a.size(), sha_of(a), "", "", ""},
               {"Q/up-00002-of-00002.gguf", b.size(), sha_of(b), "up/stream", rb, "m-00002-of-00002.gguf"}};
    TestServer srv;
    srv.set("/org/mine/resolve/" + ra + "/m-00001-of-00002.gguf", Route(a));
    srv.set("/up/stream/resolve/" + rb + "/Q/up-00002-of-00002.gguf", Route(b));
    in::ModelSource src;
    src.base = "http://127.0.0.1:" + std::to_string(srv.port());
    src.fetch.allow_http_loopback = true;
    const std::string models = (dir / "models").string();
    EXPECT(in::fetch_model(e, models, src, "", [](const std::string&) {}).empty());
    EXPECT(read_file((dir / "models/two/m-00002-of-00002.gguf").string()) == b && in::model_present(models, e));
    fs::create_directories(dir / "have");
    std::ofstream(dir / "have/up-00002-of-00002.gguf", std::ios::binary) << b;
    std::ofstream(dir / "have/m-00001-of-00002.gguf", std::ios::binary) << a;
    const std::string linked = (dir / "linked").string();
    EXPECT(in::fetch_model(e, linked, src, (dir / "have").string(), [](const std::string&) {}).empty());
#ifdef _WIN32
    EXPECT(fs::exists(dir / "linked/two/m-00002-of-00002.gguf") && in::model_present(linked, e));
#else
    EXPECT(fs::is_symlink(dir / "linked/two/m-00002-of-00002.gguf") && in::model_present(linked, e));
#endif
}

void test_mac_plan(const fs::path& dir, const std::string& repo) {
    in::Target t = in::release_target((dir / "root").string());
    const in::Settings s = in::metal_apple_module().recommend(mac(32));
    const std::vector<in::Step> st = in::plan_release_steps({}, s, t, {});
    const auto has_model =
        std::any_of(st.begin(), st.end(), [&](const in::Step& step) { return step.title.contains(s.model); });
    EXPECT(st.size() > 3 && has_model);
    for (const in::Step& step : st) EXPECT(!step.title.contains("coder-dmt-164"));
    const in::UnitSpec u = in::unit_spec(s, t);
    EXPECT(!u.model_file.empty());
    // a checkout reads the catalog through tools/get_model.py --list
    const std::string conf = in::render(s, repo);
    EXPECT(conf.contains("TONA_MODEL="));
}

// Context "auto" on a Mac for the models that keep their weights in the GPU: the setup writes the engine's plan, the
// offer lists count the same plan, and the settings page shows that number (16 to 64 GB, balanced, desktop use);
// TONA_RAM_GB is what Tona takes with the context full. With priority "work" the share still limits the context.
void test_written_planned_shown() {
    const bool print = std::getenv("TONA_PRINT_TABLE") != nullptr;
    for (const double gib : {16.0, 18.0, 24.0, 32.0, 64.0})
        for (const char* id :
             {"inkling-2-mini-iq3_s", "ministral-3-14b", "ornith-1.5-35b-a3b", "nemotron-bolt-74b-a9b-24gb"}) {
            const in::Hardware h = mac(gib);
            const in::HwBudget b = in::budget_of(h);
            in::Settings s = in::metal_apple_module().recommend(h);
            s.model = id, s.seqs = 1, s.drafter = in::default_drafter(id, s), s.ctx_auto = true;
            in::apply_room(s, in::room_plan(h, false, in::Priority::Balanced, s.vram_gb), false,
                           in::Priority::Balanced);
            in::resolve_context(&in::metal_apple_module(), s);
            const int planned = in::kv_unified_context(id, s.drafter, b.vram_gb, b.ram_gb, in::metal_resident_gb(id));
            const std::string page = in::settings_text(s);
            const bool shown = page.contains(std::format("Context          {} per agent", in::context_text(s.ctx)));
            EXPECT(planned == 0 ? s.ctx == in::kContextFloor : s.ctx == planned);
            EXPECT(shown && page.contains("Tona takes ") && page.contains(std::format("of {:.0f} GB", gib)) &&
                   page.contains("GB stay for other programs"));
            EXPECT(s.ram_gb >= in::metal_resident_gb(id));  // the written limit holds what the engine loads
            if (print)
                std::printf("Mac %.0f GB %s: planned %d, written %d, TONA_RAM_GB %g\n", gib, id, planned, s.ctx,
                            s.ram_gb);
        }
    // "work": the share limits the cache; Ornith's weights alone exceed it on 32 GB and the page says so
    const in::Hardware h = mac(32);
    in::Settings w = in::metal_apple_module().recommend(h);
    w.model = "ornith-1.5-35b-a3b", w.seqs = 1, w.ctx_auto = true;
    in::apply_room(w, in::room_plan(h, false, in::Priority::Work, w.vram_gb), false, in::Priority::Work);
    in::resolve_context(&in::metal_apple_module(), w);
    EXPECT(w.ctx == in::kContextFloor && in::settings_text(w).contains("weights alone take"));
}

}  // namespace

int main(int argc, char** argv) {
    return tona::test::guard("mac", [&] {
        const std::string repo = argc > 1 ? argv[1] : ".";
        return run("mac", [&] {
            TempDir dir("mac");
            test_module();
            test_estimated_working_set();
            test_estimates();
            test_ornith_bolt_estimates();
            test_limits();
            test_auto_context();
            test_inkling_4bit_context();
            test_written_planned_shown();
            test_split_names();
            test_mac_entries();
            test_unpublished_is_refused(dir.path());
            test_file_from_other_repo(dir.path());
            test_mac_plan(dir.path(), repo);
        });
    });
}
