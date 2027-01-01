// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The flow of the installer without a screen: pages, pre-selection per task, language and hardware class, tasks that
// are only coming, room proposals, space options, the command line and the exit codes. No network, no model files.
#ifdef _WIN32
#include <process.h>
#include <windows.h>
#include <winioctl.h>
#else
#include <unistd.h>
#endif

#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>

#include "core/catalog.h"
#include "core/cli_args.h"
#include "core/cli_plan.h"
#include "core/config.h"
#include "core/context_plan.h"
#include "core/describe.h"
#include "core/exit_codes.h"
#include "core/flow.h"
#include "core/model_memory.h"
#include "core/module.h"
#include "core/release/pkgs.h"
#include "core/release/release_steps.h"
#include "core/room.h"
#include "core/service/port.h"
#include "core/space.h"
#include "core/unit.h"
#include "port_guard.h"
#include "sized_file.h"

using namespace tona::install;

namespace {

using StrVec = std::vector<std::string>;
int fails = 0;
void expect(bool ok, const char* what) {
    if (!ok) std::fprintf(stderr, "FAIL: %s\n", what), fails++;
}

constexpr const char* kClass = "pc-16gb-vram-64gb-ram";

Hardware ref_pc(double ram_gib, double vram_gib) {
    Hardware h;
    h.os = "linux", h.cpu_vendor = "AuthenticAMD", h.cpu_family = 26;
    h.avx2 = true, h.avx512 = true, h.avx512_vnni = true;
    h.ram_total = static_cast<int64_t>(ram_gib * 1073741824.0), h.disk_free = static_cast<int64_t>(1.2e12);
    Gpu g;
    g.vendor = "AMD", g.arch = "gfx1200", g.vram_total = static_cast<int64_t>(vram_gib * 1073741824.0);
    h.gpus = {g};
    return h;
}

void test_hardware_class() {
    const HwMatch ref = match_hw_class(ref_pc(62.2, 16)), ram32 = match_hw_class(ref_pc(31.0, 16));
    expect(ref.exact && ref.cls == kClass, "64 GB / 16 GB PC is the measured class");
    expect(ram32.exact && ram32.cls == "pc-16gb-vram-32gb-ram", "32 GB / 16 GB PC matches pc-16gb-vram-32gb-ram");
    const HwMatch pc12 = match_hw_class(ref_pc(30, 12)), tiny = match_hw_class(ref_pc(16, 8));
    expect(pc12.exact && pc12.cls == "pc-12gb-vram-32gb-ram", "12 GB / 32 GB PC matches pc-12gb-vram-32gb-ram");
    expect(!tiny.exact && tiny.cls.empty() && !tiny.no_gpu, "unclassed 8 GB / 16 GB PC does not fall back");
    expect(default_selection(pc12.budget).models == StrVec{"inkling-2-mini-iq3_s", "ornith-1.5-35b-a3b"}, "PC 12/30");
}

// #132: a PC without a GPU (the Linux and Windows CI runners: 16 GB RAM, no GPU) was reported as the class with 16 GB
// VRAM and 64 GB RAM. A class is a VRAM size and a RAM size: without VRAM there is none.
Hardware no_gpu_pc(const char* os, double ram_gib) {
    Hardware h = ref_pc(ram_gib, 16);
    h.os = os, h.gpus.clear();
    return h;
}

void test_no_gpu_has_no_class() {
    for (const char* os : {"linux", "windows"}) {
        const HwMatch m = match_hw_class(no_gpu_pc(os, 16));
        expect(m.cls.empty() && !m.exact && m.no_gpu, "a PC without a GPU has no class (and not the 64 GB one)");
        expect(default_selection(m.cls).models.empty(), "no class, no model offered");
    }
    // A GPU that is listed but whose memory size is unknown counts the same way; an iGPU does not make a class either
    Hardware unknown = ref_pc(62.2, 0);
    expect(match_hw_class(unknown).no_gpu, "a GPU of unknown memory size gives no class");
    Hardware igpu = ref_pc(62.2, 2);
    igpu.gpus[0].integrated = true;
    expect(match_hw_class(igpu).no_gpu, "an integrated GPU only gives no class");
    expect(!match_hw_class(ref_pc(62.2, 16)).no_gpu, "the reference machine keeps its class");
    const std::string text = plan_text(make_plan(no_gpu_pc("linux", 16), nullptr, {}, {}, false, "/nonexistent"));
    expect(text.contains("Class:   none (no GPU") && !text.contains("16 GB VRAM"), "the plan says there is no class");
    const std::string json = plan_json(make_plan(no_gpu_pc("windows", 16), nullptr, {}, {}, false, "/nonexistent"));
    expect(json.contains(R"("class": "none")") && json.contains(R"("no_gpu": true)") &&
               json.contains(R"("class_exact": false)"),
           "the JSON says: class none, no_gpu true");
}

Hardware mac_hw(double ram_gib, const char* chip) {
    Hardware h;
    h.os = "macos", h.cpu = chip, h.cpu_vendor = "Apple", h.disk_free = static_cast<int64_t>(500e9);
    h.ram_total = static_cast<int64_t>(ram_gib * 1073741824.0);
    Gpu g;
    g.vendor = "Apple", g.arch = "apple-m1-max", g.vram_total = h.ram_total / 100 * 78;
    h.gpus = {g};
    return h;
}

void test_mac_class() {
    for (const auto& [ram, cls] :
         {std::pair{32.0, "mac-32gb"}, {48.0, "mac-32gb"}, {64.0, "mac-64gb"}, {128.0, "mac-64gb"}}) {
        const HwMatch m = match_hw_class(mac_hw(ram, "Apple M1 Max"));
        expect(m.exact && m.cls == cls, "a Mac gets the class of its memory");
    }
    const HwMatch tiny = match_hw_class(mac_hw(16, "Apple M2"));
    expect(!tiny.exact && tiny.cls.empty() && !tiny.no_gpu, "16 GB Mac does not fall back to mac-32gb");
    expect(match_hw_class(ref_pc(128, 16)).cls == kClass, "a PC never gets a Mac class");
    const Selection sel32 = default_selection("mac-32gb");
    expect(sel32.tasks == StrVec{"coding", "knowledge"} &&
               sel32.models == StrVec{"inkling-2-mini-iq3_s", "ornith-1.5-35b-a3b"},
           "32 GB Mac recommends Inkling Mini and Ornith continuously");
    const std::string text = plan_text(make_plan(mac_hw(16, "Apple M2"), nullptr, {}, {}, true, "/nonexistent"));
    expect(text.contains("Class:   continuous fit (16 GB unified memory)") && !text.contains("this PC"), "16 GB Mac");
}

void test_continuous_hw_fit() {
    auto check = [](const Hardware& h, const std::vector<std::string>& want, const char* msg) {
        const HwMatch m = match_hw_class(h);
        const Selection sel = default_selection(m.budget);
        expect(sel.models == want, msg);
        for (const std::string& id : sel.models) {
            const auto* c = tona::offer::model_card(id);
            expect(c && model_fit(*c, m.budget) != list::Fit::TooLarge, msg);
        }
    };
    const StrVec i_only{"inkling-2-mini-iq3_s"};
    const StrVec io{"inkling-2-mini-iq3_s", "ornith-1.5-35b-a3b"}, iq{"inkling-2-mini-iq3_s", "qwen4-35b-a3b"};
    for (double v : {4.0, 8.0, 12.0}) check(ref_pc(16, v), v < 5 ? StrVec{} : i_only, "PC 4-12/16 (4: below experts)");
    check(ref_pc(24.0, 16), io, "PC 16/24");
    check(ref_pc(32.0, 16), iq, "PC 16/32");
    for (double v : {16.0, 24.0, 32.0}) check(ref_pc(64, v), iq, "PC 64 GB");
    // the engine's planner gives Inkling no position on 16 GB (the pool holds less than its weights), so the 16 GB Mac
    // gets the knowledge model that fits; 24 GB holds Inkling
    check(mac_hw(16.0, "Apple M3"), StrVec{"ministral-3-14b"}, "Mac 16");
    check(mac_hw(24.0, "Apple M3"), i_only, "Mac 24");
    for (double r : {32.0, 36.0}) check(mac_hw(r, "Apple M3 Max"), io, "Mac 32-36");
    for (double r : {48.0, 64.0, 96.0}) check(mac_hw(r, "Apple M3 Max"), iq, "Mac 48-96");
    for (double r : {32.0, 64.0})
        expect(contains(fitting_models("knowledge", budget_of(mac_hw(r, "Apple M2 Max"))), "bienenelfe-1.1-iq2_xs"),
               "Mac32/64");
    expect(contains(fitting_models("coding", budget_of(mac_hw(96, "Apple M3 Max"))), "coder-iq1_m"), "Mac96");
}

Estimate coder_at(const Hardware& h, const Module& m, int agents, int ctx, double ram_gb,
                  const char* model = "coder-iq1_m") {
    Settings s = m.recommend(h);
    s.seqs = agents, s.ctx = ctx, s.ctx_auto = false, s.ram_gb = ram_gb;
    return m.estimate(h, s, model);
}

// The rate follows the agents and the context: lower for each agent with more agents (the union of experts and every
// KV cache), lower with a longer context, and it drops further where the KV cache pushes the experts out of RAM
void test_load_speed() {
    Hardware h = ref_pc(62.2, 16);
    h.ram_gbs = 72, h.disk_speed = {true, 0, 0, 2650, ""};
    h.gpus[0].pci_device = 0x7590;  // the RX 9060 XT, the card of the module's table
    const Module* m = find_module(h);
    expect(m != nullptr, "the reference PC has a module");
    if (!m) return;
    const Estimate one = coder_at(h, *m, 1, 65536, 58), four = coder_at(h, *m, 4, 65536, 58);
    expect(one.per_agent.hi > 0 && one.agents == 1 && four.agents == 4 && four.load_context == 65536,
           "the estimate names agents and context");
    expect(four.per_agent.hi < one.per_agent.hi, "each agent gets less with more agents");
    expect(four.together.hi > one.together.hi, "but all agents together get more");
    expect(four.width_load > one.width_load, "the band is wider for the unmeasured agents");
    // Ornith's decode falls with the context (114 to 65 tok/s from 2K to 64K); the Coder's is flat there
    const char* ornith = "ornith-1.5-35b-a3b";
    const Estimate short_ctx = coder_at(h, *m, 1, 32768, 58, ornith), long_ctx = coder_at(h, *m, 1, 262144, 58, ornith);
    expect(long_ctx.per_agent.hi < short_ctx.per_agent.hi, "a longer context is slower");
    // 4 agents at 256K with 36 GB: the KV cache (15 GB) takes the room of the pinned experts, the rate falls far below
    // the same agents at 64K
    const Estimate pushed = coder_at(h, *m, 4, 262144, 36), fits = coder_at(h, *m, 4, 65536, 36);
    expect(pushed.per_agent.hi < 0.8 * fits.per_agent.hi, "KV that pushes the experts out of RAM makes a step");
    expect(one.decode.hi > 0 && one.context_tokens == 16000, "the rate at the measured point stays");
}

// The reference PC with the default settings gives the card's rate (the anchor), within the stated range
void test_pc_anchor() {
    Hardware h = ref_pc(62.2, 16);
    h.ram_gbs = 72, h.disk_speed = {true, 0, 0, 2650, ""};
    h.gpus[0].pci_device = 0x7590;
    const Module* m = find_module(h);
    expect(m != nullptr, "the reference PC has a module");
    if (!m) return;
    const Estimate e = m->estimate(h, m->recommend(h), "coder-iq1_m");
    expect(e.decode.lo <= 95.1 && 95.1 <= e.decode.hi && e.width < 0.151, "the anchor machine gets the anchor's rate");
}

void test_port_and_updates() {
    set_port_probe([](int p) { return p == 8662 ? PortState::Busy : p == 8664 ? PortState::Ours : PortState::Free; });
    expect(next_free_port(8662) == 8663, "a taken port proposes the next free one");
    expect(next_free_port(8664) == 8664, "a port of our own server is free");
    tona::test::use_test_port_probe();
    Options o;
    std::string err;
    const char* ok[] = {"setup", "--port", "9100"};
    expect(parse_args(3, ok, o, err) && o.port == "9100", "--port is parsed");
    Options bad;
    const char* low[] = {"setup", "--port", "80"};
    expect(!parse_args(3, low, bad, err), "a port below 1024 is refused");
    Settings s;
    s.port = 9100;
    expect(render(s, "/nonexistent").contains("TONA_PORT='9100'"), "the port goes into tona.conf");
}

void test_defaults_and_toggles() {
    Selection sel = default_selection(kClass);
    expect(sel.tasks == StrVec{"coding", "knowledge"}, "coding and knowledge are on by default");
    expect(sel.models == StrVec{"inkling-2-mini-iq3_s", "qwen4-35b-a3b"}, "the recommendations are on");
    expect(!contains(sel.models, "coder-iq1_m"), "the alternative stays off");
    expect(primary_model(sel) == "inkling-2-mini-iq3_s", "Inkling Mini starts the server");
    expect(toggle_task(sel, "documents", kClass) && contains(sel.models, "mineru-2.5-pro"), "reader on");
    expect(!toggle_task(sel, "nonsense", kClass), "an unknown task cannot be switched on");
    expect(toggle_model(sel, "coder-iq1_m", kClass) && contains(sel.models, "coder-iq1_m"), "coding model chosen");
    toggle_task(sel, "coding", kClass);
    expect(!contains(sel.models, "coder-iq1_m"), "switching coding off drops coding-only models");
    expect(contains(sel.models, "qwen4-35b-a3b"), "and keeps the models of the other task");
    expect(toggle_model(sel, "ministral-3-14b", kClass) && contains(sel.models, "ministral-3-14b"), "catalog model");
    toggle_model(sel, "ministral-3-14b", kClass);
    expect(!toggle_model(sel, "nonexistent-model", kClass), "an unknown model cannot be chosen");
    expect(default_drafter("coder-iq1_m") == "mtp" && default_drafter("qwen4-35b-a3b") == "mtp" &&
               default_drafter("inkling-2-mini-iq3_s") == "dflash" && default_drafter("ornith-1.5-35b-a3b") == "none",
           "drafters");
    toggle_model(sel, "inkling-2-mini-iq3_s", kClass);
    const Settings k = apply_selection({}, sel);
    expect(k.model == "qwen4-35b-a3b" && k.drafter == "mtp", "knowledge only");
}

void test_pages() {
    const Selection sel = default_selection(kClass);
    expect(page_order(sel).size() == 2 && page_order(sel).front() == Page::Tasks, "normal 2-step flow");
    expect(page_order(sel, true).size() == 3 && page_order(sel, true).front() == Page::Machine, "warning + Machine");
    expect(next_page(Page::Tasks, sel) == Page::Review && next_page(Page::Review, sel) == Page::Review, "next");
    expect(prev_page(Page::Review, sel) == Page::Tasks && prev_page(Page::Tasks, sel) == Page::Tasks, "prev");
}

void test_languages() {
    Selection sel = default_selection(kClass);
    toggle_language(sel, "rust");
    toggle_language(sel, "python");
    const std::vector<LanguageProposal> p = language_proposals(sel, kClass);
    expect(p.size() == 2 && p[0].language == "python" && p[0].model == "inkling-2-mini-iq3_s", "Python: Inkling");
    expect(p[1].language == "rust" && p[1].model == "inkling-2-mini-iq3_s" && p[1].level == tona::offer::Level::Strong,
           "Rust: Inkling is strong");
    expect(models_to_consider(sel, kClass).empty(), "Inkling already covers Rust and Python");
    toggle_language(sel, "java");
    expect(language_proposals(sel, kClass).back().level == tona::offer::Level::Open, "unmeasured stays open");
}

void test_proposed_models() {
    Selection sel = default_selection(kClass);
    toggle_language(sel, "python");
    toggle_language(sel, "rust");
    toggle_language(sel, "go");
    const StrVec p = proposed_models(sel, kClass);
    expect(p == StrVec{"inkling-2-mini-iq3_s", "ornith-1.5-35b-a3b"}, "Python/Rust/Go + EN proposed");
    toggle_knowledge_language(sel, "de");
    toggle_knowledge_language(sel, "fr");
    const StrVec p_eu = proposed_models(sel, kClass);
    expect(p_eu.size() == 2 && contains(p_eu, "inkling-2-mini-iq3_s"), "DE/EN/FR covered by 1 coding + 1 knowledge");
    toggle_task(sel, "coding", kClass);
    toggle_task(sel, "knowledge", kClass);
    expect(proposed_models(sel, kClass).empty(), "without active tasks nothing is proposed");
}

void test_names() {
    Selection sel;
    FlowError err;
    expect(selection_from_names({{"coding"}, {"rust"}, {}}, kClass, sel, err) && sel.models.size() == 1 &&
               sel.languages.size() == 1,
           "--task coding --lang rust");
    expect(selection_from_names({{}, {}, {"coder", "bolt"}}, kClass, sel, err) && sel.tasks.size() == 2 &&
               sel.models.size() == 2,
           "--models coder,bolt");
    expect(selection_from_names({{}, {}, {"ornith"}}, kClass, sel, err) && sel.models == StrVec{"ornith-1.5-35b-a3b"},
           "--models ornith");
    expect(selection_from_names({{"documents"}, {}, {}}, kClass, sel, err) && sel.tasks.size() == 1, "documents");
    expect(!selection_from_names({{"coding"}, {"klingon"}, {}}, kClass, sel, err) && err.code == kExitUsage, "lang");
    expect(!selection_from_names({{}, {}, {"gpt"}}, kClass, sel, err) && err.code == kExitUsage, "bad model");
    expect(resolve_model("Coder") == "coder-iq1_m" && resolve_model("Qwen3.8 Flash Next Coder") == "coder-iq1_m" &&
               resolve_model("qwen4") == "qwen4-35b-a3b" &&
               resolve_model("nemotron-bolt") == "nemotron-bolt-74b-a9b-24gb" &&
               resolve_model("inkling") == "inkling-2-mini-iq3_s" && resolve_model("ministral") == "ministral-3-14b" &&
               resolve_model("bienenelfe") == "bienenelfe-1.1-iq2_xs",
           "v1.0 model names resolve");
}

void test_selection_from_settings() {
    Settings custom;
    custom.model = "coder-iq1_m", custom.models = {"coder-iq1_m", "bienenelfe-1.1-iq2_xs"};
    custom.languages = {"rust", "cpp"}, custom.knowledge_languages = {"de", "fr"};
    const Selection sel = selection_from_settings(custom, kClass);
    expect(sel.tasks == StrVec{"coding", "knowledge"} && sel.models == StrVec{"coder-iq1_m", "bienenelfe-1.1-iq2_xs"},
           "settings round-trip tasks and custom models");
    expect(sel.languages == StrVec{"rust", "cpp"} && sel.knowledge_languages == StrVec{"de", "fr"} &&
               primary_model(sel) == "coder-iq1_m",
           "settings round-trip coding/knowledge languages and primary model");

    Settings audio;
    audio.model = "", audio.models = {"parakeet-ultra"}, audio.languages = {};
    const Selection asel = selection_from_settings(audio, kClass);
    expect(asel.tasks == StrVec{"transcription"} && asel.models == StrVec{"parakeet-ultra"}, "audio-only settings");
    expect(asel.languages.empty() && primary_model(asel).empty(), "audio-only has no coding lang or primary LLM");
}

void test_args() {
    Options o;
    std::string error;
    const char* argv[] = {"tona setup", "--task", "coding,knowledge", "--lang", "rust", "--models", "coder,bolt",
                          "--yes",      "--json"};
    expect(parse_args(9, argv, o, error) && o.named.tasks.size() == 2 && o.named.models.size() == 2 && o.yes && o.json,
           "options parse");
    const char* bad[] = {"tona setup", "--priority", "never"};
    Options b;
    expect(!parse_args(3, bad, b, error), "a wrong priority is a usage error");
    const char *off[] = {"tona setup", "--updates", "off"}, *wrong[] = {"tona setup", "--updates", "maybe"};
    Options u, w;
    expect(parse_args(3, off, u, error) && u.updates == "off", "--updates off parses");
    expect(!parse_args(3, wrong, w, error) && error.contains("on or off"), "--updates takes on or off only");
    expect(Options{}.updates.empty() && Settings{}.update_checks, "update checks are on unless the user says no");
    const char* missing[] = {"tona setup", "--task"};
    Options m;
    expect(!parse_args(2, missing, m, error), "a missing value is a usage error");
}

void test_room() {
    const Hardware h = ref_pc(62.2, 16);
    const std::vector<RoomPlan> p = room_proposals(h, false, 14.5);
    expect(p.size() == 3 && p[1].ram_total == 64 && p[1].tona == 40 && p[1].programs == 20 && p[1].system == 4,
           "balanced on 64 GB: Tona 40, programs 20, system 4");
    expect(p[0].tona < p[1].tona && p[1].tona < p[2].tona, "work first keeps more for the user than Tona first");
    expect(p[0].tona >= model_memory_of("coder-iq1_m").pin_all_gb(), "Tona keeps enough to pin all experts at 64 GB");
    expect(room_plan(h, true, Priority::Balanced, 14.5).programs == kServerProgramsGb, "server programs");
    expect(room_plan(ref_pc(8, 16), false, Priority::Work, 14.5).tona >= kMinTonaGb, "never below the minimum");
    Settings s;
    apply_room(s, p[2], false, Priority::Tona);
    expect(s.priority == "tona" && s.use == "desktop" && s.ram_gb == p[2].tona, "the choice lands in the settings");
}

void test_space() {
    Settings s = apply_selection({}, default_selection(kClass));
    const uint64_t ink = entry_bytes("inkling-2-mini-iq3_s");
    expect(ink > 10'000'000'000ULL, "the catalog knows Inkling Mini's size");
    expect(bytes_to_load(s, "/nonexistent") > ink, "both models and the drafter count");
    expect(fits(s, "/nonexistent", 1'000'000'000'000ULL) && !fits(s, "/nonexistent", 25'000'000'000ULL), "fits");
    SpaceContext ctx;
    ctx.free_bytes = 25'000'000'000ULL, ctx.models_dir = "/nonexistent", ctx.places = {{"/data", 900'000'000'000ULL}};
    const std::vector<SpaceOption> o = space_options(s, default_selection(kClass), kClass, ctx);
    bool shorter = false, place = false;
    for (const SpaceOption& x : o)
        shorter |= x.selection.models.size() == 1 && x.place.empty(), place |= x.place == "/data/tona";
    expect(shorter && place, "too little space: a shorter list and another place are offered");
    expect(duration_text(6000) == "≈ 1 h 40 min" && duration_text(10) == "< 1 min", "duration text");
    expect(size_text(1.2e12) == "1.2 TB" && size_text(55e9) == "55.0 GB" && size_text(62.46e9) == "62.5 GB", "size");
}

// Files with the pinned size are "here" (the install step verifies them, it does not fetch them); the sizes of a row
// include the drafter, and the parts add up
void present_files_body() {
#ifdef _WIN32
    const auto pid = static_cast<long>(_getpid());
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / std::format("tona-test-space-{}", pid);
#else
    const std::filesystem::path dir = std::filesystem::path(getenv("TMPDIR") ? getenv("TMPDIR") : "/var/tmp") /
                                      std::format("tona-test-space-{}", static_cast<long>(getpid()));
#endif
    std::filesystem::remove_all(dir);
    expect(model_bytes("coder-iq1_m") ==
               entry_bytes("coder-iq1_m") + entry_bytes("mtp-q8_0") + entry_bytes("coder-iq1_m-mmproj"),
           "the size of the Coder row includes its drafter and vision tower");
    const LoadSplit none = model_split("coder-iq1_m", dir.string());
    expect(none.download == model_bytes("coder-iq1_m") && none.here == 0, "nothing there: all to download");
    for (const char* id : {"coder-iq1_m", "mtp-q8_0", "coder-iq1_m-mmproj"}) {
        const CatalogEntry* e = find_entry(id);
        for (const ModelFile& f : e->files) {
            const auto out_dir = model_dir(dir.string(), *e);
            std::filesystem::create_directories(out_dir);
            tona::test::make_sized_file(out_dir / f.name(), f.size);  // sparse: no disk used
        }
    }
    const LoadSplit all = model_split("coder-iq1_m", dir.string());
    expect(all.download == 0 && all.here == model_bytes("coder-iq1_m"), "files of the pinned size are already here");
    Selection cb_sel = default_selection(kClass);
    cb_sel.models = {"coder-iq1_m", "nemotron-bolt-74b-a9b-24gb"};
    Settings s = apply_selection({}, cb_sel);
    const LoadSplit both = load_split(s, dir.string());
    expect(both.here == model_bytes("coder-iq1_m") && both.download == model_bytes("nemotron-bolt-74b-a9b-24gb"),
           "only what is missing counts as download");
    expect(load_text(both).contains("already here, verified on install"), "the text says so");
    const Step model{"Fetch and verify model coder-iq1_m (SHA-256)", "", false, {}};
    const Step drafter{"Fetch and verify drafter mtp-q8_0", "", false, {}};
    const std::string here = step_text(model, dir.string());
    expect(here.contains("Verify: Qwen3.8 Flash Next Coder") && here.contains("(already here)"),
           "the Go page says verify and already here for files that are there");
    expect(step_text(drafter, dir.string()).empty() &&
               step_text(model, "/nonexistent").starts_with("Download and verify: Qwen3.8 Flash Next Coder"),
           "the drafter has no line of its own; missing files say download");
    std::filesystem::remove_all(dir);
}

void test_present_files() {
    try {
        present_files_body();
    } catch (const std::exception& e) {
        expect(false, e.what());
    }
}

void test_plan_and_codes() {
    const Selection sel = default_selection(kClass);
    Settings s = apply_selection({}, sel);
    s.ram_gb = 40, s.vram_gb = 14.5;
    const PlanDoc ok = make_plan(ref_pc(62.2, 16), nullptr, sel, s, false, "/nonexistent");
    expect(plan_exit_code(ok) == kExitNoHardware && plan_json(ok).contains("\"exit_code\": 3"), "no backend: exit 3");
    expect(plan_text(ok).contains("ERROR: no backend runs on this hardware") && !plan_text(ok).contains("Coder"),
           "no backend: error plan, no model");
    expect(plan_json(ok).contains(R"("speed": "unknown")"), "no backend: speed unknown");
}

// A release install builds nothing: no compiler, CMake or just may stop it (exit 7 on a Mac without Homebrew)
void test_release_needs_no_build_tools() {
    const Hardware h = ref_pc(62.2, 16);
    auto required = [](const std::vector<Package>& all, const std::string& id) {
        for (const Package& p : all)
            if (p.id == id) return p.required;
        return false;
    };
    expect(required(check_packages(h, {}, false), "cmake"), "a source install needs CMake");
    const std::vector<Package> rel = check_packages(h, {Package{.id = "/dev/kfd", .purpose = "GPU"}}, true);
    bool any_common = false;
    for (const Package& p : rel) any_common = any_common || (p.required && p.id != "/dev/kfd");
    expect(!any_common && required(rel, "/dev/kfd"), "a release install keeps only the module's checks as required");
}

void test_config_round_trip() {
    Settings s = apply_selection({}, default_selection(kClass));
    s.priority = "work", s.use = "server", s.languages = {"rust"};
    const std::string text = render(s, "/nonexistent");
    expect(text.contains("TONA_PRIORITY='work'") && text.contains("TONA_USE='server'"), "priority and use are written");
    expect(text.contains("TONA_MODELS='inkling-2-mini-iq3_s,qwen4-35b-a3b'"), "all chosen models are written");
}

void test_dynamic_kv_plan_and_unit_priority() {
    // 4 agents with 5 GB KV headroom and 15 KB/pos: static fits 81K (83,333 positions each, rounded down to a K),
    // dynamic stepped fits the top (256K, 4.6 GB)
    const ContextBudget static_b{40.0, 35.0, 15000.0, 4, false}, dyn_b{40.0, 35.0, 15000.0, 4, true};
    expect(plan_context(static_b) == 81 * kContextGrain && plan_context(dyn_b) == 262144, "static 81K vs dynamic 256K");
    expect(kv_budget_bytes(dyn_b, 262144) < kv_budget_bytes(static_b, 262144), "dynamic budget is smaller");

    Settings s = apply_selection({}, default_selection(kClass));
    s.priority = "work";
    const ServerLaunch launch = server_launch(unit_spec(s, release_target("/tmp/tona-rel")), false);
    bool saw_prio = false;
    for (const auto& [k, v] : launch.env)
        if (k == "TONA_PRIORITY" && v == "work") saw_prio = true;
    expect(saw_prio, "server_launch forwards TONA_PRIORITY");
}

}  // namespace

int main() {
    test_hardware_class();
    test_no_gpu_has_no_class();
    test_mac_class();
    test_continuous_hw_fit();
    test_load_speed();
    test_pc_anchor();
    test_port_and_updates();
    test_defaults_and_toggles();
    test_pages();
    test_languages();
    test_proposed_models();
    test_names();
    test_selection_from_settings();
    test_args();
    test_room();
    test_space();
    test_present_files();
    test_plan_and_codes();
    test_release_needs_no_build_tools();
    test_config_round_trip();
    test_dynamic_kv_plan_and_unit_priority();
    if (fails) return 1;
    std::puts("flow: all passed");
    return 0;
}
