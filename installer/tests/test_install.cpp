// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Tests of the installer core without hardware: recommendation and checks for invented machines, the configuration
// there and back. Usage: test_install REPO
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "core/config.h"
#include "core/context_plan.h"
#include "core/describe.h"
#include "core/model_memory.h"
#include "core/module.h"
#include "core/release/pkgs.h"
#include "core/release/release_steps.h"
#include "core/room.h"
#include "core/setup/kv_plan.h"
#include "core/steps.h"
#include "core/sys.h"
#include "core/unit.h"
#include "testing/test_support.h"

using namespace tona::install;

namespace {

int fails = 0;
void expect(bool ok, const char* what) {
    if (!ok) std::fprintf(stderr, "FAIL: %s\n", what), fails++;
}

Hardware ref_pc(double ram_gb) {
    Hardware h;
    h.os = "linux", h.distro = "fedora", h.cpu = "AMD Ryzen 9 9950X", h.cpu_vendor = "AuthenticAMD", h.cpu_family = 26;
    h.avx2 = true, h.avx512 = true, h.avx512_vnni = true;
    h.ram_total = (int64_t)(ram_gb * 1e9), h.ram_gbs = 72, h.kfd_access = true, h.disk_free = (int64_t)500e9;
    Gpu g;
    g.pci_vendor = 0x1002, g.pci_device = 0x7590, g.vendor = "AMD", g.arch = "gfx1200";
    g.vram_total = (int64_t)17.1e9, g.vram_used = (int64_t)1.6e9;
    h.gpus = {g};
    return h;
}

bool has_error(const Module& m, const Hardware& h, const Settings& s) {
    for (const Note& n : m.check(h, s))
        if (n.warn) return true;
    return false;
}

constexpr const char* CODER = "coder-iq1_m";

double mid(const Range& r) { return (r.lo + r.hi) / 2; }

void test_recommendation(const Module& m) {
    const Hardware big = ref_pc(66), tiny = ref_pc(33.6);
    const Settings sb = m.recommend(big), ss = m.recommend(tiny);
    expect(sb.ram_gb == 58 && ss.ram_gb == 26, "RAM limit: installed minus the engine reserve, rounded down");
    expect(sb.vram_gb > 15.4 && sb.vram_gb < 15.6 && !sb.vram_limit, "VRAM: what is free, no limit written");
    expect(sb.ctx_auto && ss.ctx_auto, "the context is auto by default");
    // the recommended model (Inkling) keeps its cache in graphics memory and runs one conversation (kv_plan.h)
    expect(sb.ctx == plan_kv_context("hip", sb) && ss.ctx >= kContextFloor, "auto: the plan of the model's cache row");
    expect(sb.seqs == kv_max_agents("hip", sb.model) && ss.seqs == sb.seqs, "agents as the model runs");
    Settings coder = sb;
    coder.model = CODER, coder.seqs = 2, coder.ctx = plan_kv_context("hip", coder);
    expect(coder.ctx == 262144, "Coder (cache in RAM): 256K at 64 GB");
}

// "auto" keeps the experts pinned first (limit above pin_all_gb), then takes the largest context for all agents
void test_auto_context(const Module& m) {
    Settings s = m.recommend(ref_pc(66));
    s.model = CODER;
    const double pin = model_memory_of(s).pin_all_gb();
    for (double ram : {pin + 26, pin + 8, pin + 6, pin + 2, pin + 1, pin, pin - 3}) {
        s.ram_gb = ram, s.seqs = 2, s.ctx_auto = true;
        resolve_context(&m, s);
        const double kv = s.ctx * kv_bytes_per_pos("hip", CODER, s.drafter) * s.seqs / 1e9;
        expect(ram < pin || s.ctx == kContextFloor || ram - kv >= pin, "auto keeps the experts pinned");
    }
    const double row = kv_bytes_per_pos("hip", CODER, s.drafter);
    auto expected = [&](double ram, int agents) {
        const int fit = static_cast<int>((ram - pin) * 1e9 / (row * agents)) / kContextGrain * kContextGrain;
        return std::clamp(fit, kContextFloor, 262144);
    };
    const double probe = pin + 6.4;  // room for the experts, not for 256K x 2
    for (int agents : {1, 2, 4})
        s.ram_gb = probe, s.seqs = agents, resolve_context(&m, s),
        expect(s.ctx == expected(probe, agents), "the largest context with the experts pinned");
    s.ram_gb = pin - 3, resolve_context(&m, s);
    expect(s.ctx == kContextFloor, "below the pin limit: the floor");
    s.ctx_auto = false, s.ctx = 262144, s.ram_gb = probe, s.seqs = 2, resolve_context(&m, s);
    expect(s.ctx == 262144, "a fixed size stays");
    const Hardware h = ref_pc(66);
    expect(m.estimate(h, s, CODER).pinned == false, "a fixed 256K x 2 does not pin the experts");
    s.ctx_auto = true, resolve_context(&m, s);
    expect(m.estimate(h, s, CODER).pinned, "auto pins them");
    expect(mid(m.estimate(h, s, CODER).decode) > 0, "the speed range follows");
    expect(context_text(131072) == "128K" && parse_context("128K") == 131072 && parse_context("64k") == 65536 &&
               parse_context("auto") == 0 && parse_context("12") == 0 && parse_context("K") == 0,
           "context sizes as text");
}

void test_checks(const Module& m) {
    const Hardware big = ref_pc(66);
    const Settings sb = m.recommend(big);
    expect(!has_error(m, big, sb), "recommendation on the reference PC has no error");
    Hardware avx2_only = big;
    avx2_only.cpu = "Intel Core i7-13700K", avx2_only.cpu_vendor = "GenuineIntel", avx2_only.cpu_family = 6;
    avx2_only.avx2 = true, avx2_only.avx512 = false, avx2_only.avx512_vnni = false;
    expect(!has_error(m, avx2_only, sb), "AVX2 CPU without AVX-512: allowed (AVX2 fallback)");
    bool has_avx2_note = false;
    for (const Note& n : m.check(avx2_only, sb)) has_avx2_note |= !n.warn && n.text.contains("AVX2");
    expect(has_avx2_note, "AVX2-only CPU gets a non-blocking note about the AVX2 fallback");
    Hardware no_avx2 = avx2_only;
    no_avx2.avx2 = false;
    expect(has_error(m, no_avx2, sb), "CPU without AVX2: error (x86-64-v3 required)");
    Hardware gfx1201 = big;
    gfx1201.gpus[0].pci_device = 0x7550, gfx1201.gpus[0].arch = "gfx1201";
    expect(find_module(gfx1201) && find_module(gfx1201)->name() == "hip-gfx1200", "gfx1201 is picked by hip module");
    expect(!has_error(m, gfx1201, sb), "gfx1201 check passes cleanly");
    Settings low = sb;
    low.vram_gb = 3;
    expect(has_error(m, big, low), "VRAM limit below the minimum: error");
}

bool contains(const Range& r, double v) { return r.lo <= v && v <= r.hi; }

// The reference PC: the range of every model contains the rate on its card, plus or minus 15 %, and its anchor names
// the reference PC
void test_estimate_contains_the_card(const Module& m) {
    const Hardware big = ref_pc(66);
    Settings s = m.recommend(big);
    // the setup of the card measurements: two conversations at 256K (hip_gfx1200.cpp REFERENCE_RAM_FOR_EXPERTS_GB)
    s.seqs = 2, s.ctx = 262144, s.vram_used_gb = 0;  // the card's rates: nothing else open
    for (const tona::offer::ModelCard& c : tona::offer::model_cards()) {
        const tona::offer::Rate* r = c.rate_at(kListContext);
        if (!r || !r->decode_tps) continue;
        const Estimate e = m.estimate(big, s, c.id);
        expect(e.model == c.id && e.context_tokens == r->context_tokens, "estimate names the card's model and context");
        expect(contains(e.decode, *r->decode_tps), "decode range contains the card's rate");
        expect(std::abs(mid(e.decode) / *r->decode_tps - 1) < 0.02,
               "the centre is the card's rate on the reference PC");
        expect(std::abs(e.width - 0.15) < 1e-9 && e.unknown.empty(), "same class: plus or minus 15 %, nothing unknown");
        expect(!r->prefill_tps || contains(e.prefill, *r->prefill_tps), "prefill range contains the card's rate");
        expect(e.anchor.contains("9950X") && !e.anchor.contains("9600"), "the anchor names the reference PC");
    }
}

// Less memory bandwidth, less RAM, a slower drive: a lower range
void test_estimate_follows_the_machine(const Module& m) {
    const Hardware big = ref_pc(66), tiny = ref_pc(33.6);
    const Settings sb = m.recommend(big), ss = m.recommend(tiny);
    const Estimate eb = m.estimate(big, sb, CODER), es = m.estimate(tiny, ss, CODER);
    expect(mid(eb.decode) > mid(es.decode), "less RAM: slower");
    Hardware slow_ram = big;
    slow_ram.ram_gbs = big.ram_gbs / 2;
    const Estimate er = m.estimate(slow_ram, sb, CODER);
    expect(mid(er.decode) < mid(eb.decode) && er.width > eb.width,
           "half the RAM bandwidth: a lower range, another class");
    Hardware low = ref_pc(26), low_sata = low;
    low_sata.disk_speed = {true, 132000, 242, 552, ""};
    expect(mid(m.estimate(low_sata, m.recommend(low_sata), CODER).decode) <
               mid(m.estimate(low, m.recommend(low), CODER).decode),
           "experts from a SATA drive: slower than from NVMe");
}

// An input the detection did not find widens the range; no GPU bandwidth, no estimate
void test_estimate_with_missing_inputs(const Module& m) {
    const Hardware big = ref_pc(66);
    const Settings s = m.recommend(big);
    const Estimate known = m.estimate(big, s, CODER);
    Hardware no_ram = big;
    no_ram.ram_gbs = 0;
    const Estimate e = m.estimate(no_ram, s, CODER);
    expect(e.width > known.width && e.unknown == std::vector<std::string>{"ram-bandwidth"},
           "unknown RAM bandwidth: wider");
    expect(contains(e.decode, mid(known.decode)), "the wider range still holds the known one's centre");
    Hardware other_gpu = big;
    other_gpu.gpus[0].pci_device = 0x1234;
    const Estimate none = m.estimate(other_gpu, s, CODER);
    expect(none.decode.hi == 0 && none.prefill.hi == 0 && !none.unknown.empty() && !none.setup.empty(),
           "a GPU of unknown bandwidth: no estimate, and why");
    expect(speed_text(none) == "unknown" || speed_text(none) == "unbekannt", "the screens say unknown");
}

// A model without a card gets no numbers
void test_estimate_without_card(const Module& m) {
    const Hardware big = ref_pc(66);
    for (const char* id : {"no-such-model", "coder-dmt-164"}) {
        const Estimate e = m.estimate(big, m.recommend(big), id);
        expect(e.decode.hi == 0 && e.prefill.hi == 0 && e.load_s == 0, "no card: no numbers");
    }
}

// Drives emulated as in research/measurements/2026-10-27-ram-limit.md: a HDD cannot serve unpinned experts, with
// pins it only starts slowly.
void test_drive(const Module& m) {
    const Hardware big = ref_pc(66), tiny = ref_pc(33.6);
    Settings sb = m.recommend(big), ss = m.recommend(tiny);
    sb.model = CODER, ss.model = CODER;
    Hardware hdd_small = tiny, hdd_big = big;
    hdd_small.disk_speed = hdd_big.disk_speed = {true, 200, 160000, 87, ""};
    expect(has_error(m, hdd_small, ss), "HDD below the pin limit: error");
    expect(!has_error(m, hdd_big, sb), "HDD with all experts pinned: no error");
    expect(m.estimate(hdd_big, sb, CODER).load_s > 600, "HDD: start takes over 10 minutes");
    expect(m.estimate(big, sb, CODER).load_s < 60, "NVMe with pins: start under a minute");
}

// A model step of a checkout and of a release install names the model as the model page does
void test_step_texts(const Module& m, const std::string& repo) {
    const Hardware h = ref_pc(66);
    Settings s = m.recommend(h);
    s.service = true, s.models = {"coder-iq1_m", "ornith-1.5-35b-a3b"};
    Target checkout;
    checkout.repo = repo;
    for (const Target& t : {checkout, release_target("/nonexistent/tona")}) {
        std::string all;
        for (const Step& st : plan_steps(h, s, t)) all += step_text(st) + "\n";
        expect(all.contains("Download and verify: Qwen3.8 Flash Next Coder · ") &&
                   all.contains("Expert profile: Ornith 1.5 35B") && !all.contains("coder-iq1_m"),
               "model steps name the model as the model page does");
    }
}

// A release plan lists only steps that do something: no profile line for a model that ships none, and the step that
// starts tona-agent at login says so
void test_release_plan_lists_only_real_steps(const Module& m) {
    Settings s = m.recommend(ref_pc(66));
    s.service = false, s.models = {"inkling-2-mini-iq3_s", "cohere-transcribe-2.0", "nemotron-3-diarization"};
    Target mac = release_target("/nonexistent/tona");
    mac.macos = true;
    std::string all;
    for (const Step& st : plan_steps(ref_pc(66), s, mac)) {
        all += step_text(st) + "\n";
        expect(!st.done || !st.title.starts_with("Expert profile"), "no profile step that is done before it starts");
    }
    expect(!all.contains("Expert profile"), "no profile line for models without a profile");
    expect(!all.contains("No autostart"), "no step that only says what does not happen");
    expect(all.contains("Start the background helper at every login (schedules, reminders, and phone app)"),
           "the step that starts tona-agent at login names it");
    s.models = {"ornith-1.5-35b-a3b", "cohere-transcribe-2.0"};
    all.clear();
    for (const Step& st : plan_steps(ref_pc(66), s, mac)) all += step_text(st) + "\n";
    expect(all.contains("Expert profile: Ornith 1.5 35B") && !all.contains("Expert profile: Cohere"),
           "a profile line only for the model that ships one");
}

void test_config(const Module& m, const std::string& repo) {
    Settings c = m.recommend(ref_pc(66));
    c.model = CODER, c.ram_gb = 26.5, c.oea = false, c.drafter = "dflash", c.port = 9000,
    c.role_effort = "subagent=low", c.clock_hold = true;
    c.model_from = "/some/download";
    const std::string text = render(c, repo);
    expect(!text.contains("/some/download"), "model_from is not written to work/tona.conf");
    const std::string tmp = (std::filesystem::temp_directory_path() / "tona-setup-test.conf").string();
    {
        FILE* f = std::fopen(tmp.c_str(), "w");
        expect(f != nullptr, "the temporary config file can be written");
        if (!f) return;
        std::fputs(text.c_str(), f);
        std::fclose(f);
    }
    const Settings r = load(tmp, Settings{});
    std::filesystem::remove(tmp);
    expect(!load(tmp, Settings{}).clock_hold && !Settings{}.clock_hold, "the GPU hold is off by default");
    expect(r.ram_gb == 26.5 && !r.oea && r.drafter == "dflash" && r.port == 9000 && r.role_effort == "subagent=low" &&
               r.clock_hold && r.model == "coder-iq1_m" && r.model_from.empty(),
           "work/tona.conf there and back");
}

void test_config_single_quote_round_trip(const Module& m) {
    tona::test::TempDir dir("config-quotes");
    const std::string repo = dir.path().string();
    const std::string path = conf_path(repo);
    const std::string path_val = "/Users/O'Brien/models";
    const std::string tricky_val = "a'b''c";
    expect(set_values(path, {{"TONA_MODELS_DIR", path_val}, {"TONA_CUSTOM", tricky_val}}).empty(),
           "initial set_values with apostrophes succeeds");
    for (int i = 0; i < 3; i++) {
        const Values v = read_values(path);
        expect(v.contains("TONA_MODELS_DIR") && v.at("TONA_MODELS_DIR") == path_val,
               "single-quoted path with apostrophe survives read_values");
        expect(v.contains("TONA_CUSTOM") && v.at("TONA_CUSTOM") == tricky_val,
               "repeated apostrophes survive read_values");
        Settings s = m.recommend(ref_pc(66));
        s.models_dir = v.at("TONA_MODELS_DIR");
        expect(save(s, repo), "save preserves single-quoted paths and custom keys");
        expect(set_values(path, {{"TONA_CUSTOM", v.at("TONA_CUSTOM")}}).empty(),
               "set_values round-trips apostrophes without exponential escaping");
    }
    const Values dq = parse_values("A=\"hello world\"\nB=''\nC=" + quote("'") + "\n");
    expect(dq.at("A") == "hello world" && dq.at("B").empty() && dq.at("C") == "'",
           "double quotes, empty single quotes, and bare apostrophe unquote cleanly");
}

void test_config_write_failure_names_the_reason() {
    tona::test::TempDir dir("config-write-reason");
    const std::filesystem::path blocker = dir.path() / "blocker";
    std::ofstream(blocker) << "a file where the folder should be";
    const std::string err = set_values((blocker / "tona.conf").string(), {{"TONA_PORT", "9000"}});
    const std::string head = (blocker / "tona.conf").string() + ": cannot write: ";
    expect(err.starts_with(head) && err.size() > head.size(), "a failed write names the path and the system's reason");
}

void test_config_rejects_non_finite_and_garbage() {
    tona::test::TempDir dir("config-numbers");
    const std::string path = (dir.path() / "tona.conf").string();
    const Settings def;
    {
        std::ofstream(path) << "TONA_PORT=nan\nTONA_CTX=inf\nTONA_SEQS=-inf\n"
                               "TONA_RAM_GB=nan\nTONA_VRAM_GB=inf\nTONA_PROMPT_CACHE_GB=-inf\n";
        const Settings r = load(path, def);
        expect(r.port == def.port && r.ctx == def.ctx && r.seqs == def.seqs && r.ram_gb == def.ram_gb &&
                   r.vram_gb == def.vram_gb && r.prompt_cache_gb == def.prompt_cache_gb,
               "nan and inf values in tona.conf keep defaults");
    }
    {
        std::ofstream(path) << "TONA_PORT=123abc\nTONA_CTX=65536xyz\nTONA_SEQS=2x\nTONA_RAM_GB=32gb\n";
        const Settings r = load(path, def);
        expect(r.port == def.port && r.ctx == def.ctx && r.seqs == def.seqs && r.ram_gb == def.ram_gb,
               "trailing non-numeric characters in tona.conf keep defaults");
    }
    {
        std::ofstream(path) << "TONA_PORT=1e30\nTONA_CTX=-1e30\n";
        const Settings r = load(path, def);
        expect(r.port == def.port && r.ctx == def.ctx, "out-of-range integral values keep defaults");
    }
    {
        std::ofstream(path) << "TONA_PORT=8777\nTONA_CTX=131072\nTONA_SEQS=3\nTONA_RAM_GB=32.5\n";
        const Settings r = load(path, def);
        expect(r.port == 8777 && r.ctx == 131072 && r.seqs == 3 && r.ram_gb == 32.5,
               "valid numeric values in tona.conf still load");
    }
    {
        // #1339: a 0 GB limit is "not set", so the recommendation passed in as the default stays
        Settings rec;
        rec.ram_gb = 54, rec.vram_gb = 15.3;
        std::ofstream(path) << "TONA_RAM_GB='0'\nTONA_VRAM_GB='0'\n";
        const Settings r = load(path, rec);
        expect(r.ram_gb == 54 && r.vram_gb == 15.3, "a 0 GB memory limit in tona.conf keeps the recommendation");
        std::ofstream(path) << "TONA_RAM_GB=-3\nTONA_VRAM_GB=12.5\n";
        const Settings n = load(path, rec);
        expect(n.ram_gb == 54 && n.vram_gb == 12.5, "a negative limit keeps it, a positive one replaces it");
    }
}

void test_package_manager() {
    const Hardware big = ref_pc(66);
    Hardware deb = big;
    deb.distro = "ubuntu", deb.distro_like = "debian";
    expect(package_manager(deb) == "apt" && package_manager(big) == "dnf", "package manager by distribution");
}

void test_audit_modules_and_room() {
    // hip_gfx1200 supports gfx1101 and gfx1201 in addition to gfx1200, picking largest discrete GPU
    Hardware h = ref_pc(66);
    h.gpus[0].arch = "gfx1201", h.gpus[0].pci_device = 0x7550;
    expect(find_module(h) && find_module(h)->name() == "hip-gfx1200", "gfx1201 matches hip module");
    h.gpus[0].arch = "gfx1101";
    expect(find_module(h) && find_module(h)->name() == "hip-gfx1200", "gfx1101 matches hip module");

    // room_plan picks the largest discrete GPU, not the first
    Hardware multi = ref_pc(66);
    Gpu tiny = multi.gpus[0];
    tiny.vram_total = static_cast<int64_t>(8LL << 30);
    Gpu big = multi.gpus[0];
    big.vram_total = static_cast<int64_t>(24LL << 30);
    multi.gpus = {tiny, big};
    expect(room_plan(multi, false, Priority::Balanced, 20).vram_total == 24, "room_plan picks largest discrete GPU");
    // From a byte count, as a running server reports it: the size on the box
    expect(nominal_ram_gb(static_cast<uint64_t>(62.2 * 1073741824.0)) == 64, "RAM on the box");
    expect(nominal_vram_gb(17163091968ULL) == 16 && nominal_vram_gb(25757220864ULL) == 24, "16 and 24 GB cards");

    // CUDA module returns real RTX 4090 measured anchors
    Hardware nv = ref_pc(66);
    nv.gpus = {Gpu{0x10de, 0x2684, "NVIDIA", "RTX 4090", "sm89", static_cast<int64_t>(24e9), 0, false}};
    const Module* cm = find_module(nv);
    expect(cm && cm->name() == "cuda", "RTX 4090 picks cuda module");
    if (cm) {
        const Settings cs = cm->recommend(nv);
        const Estimate ce = cm->estimate(nv, cs, "ornith-1.5-35b-a3b");
        expect(ce.decode.hi > 100 && ce.setup.empty(), "CUDA estimate uses measured RTX 4090 anchors");
        expect(cm->estimate(nv, cs, "qwen4-35b-a3b").decode.hi > 100, "CUDA estimates Qwen4 35B-A3B");
    }

    // Metal module estimates Inkling-2-Mini, Bienenelfe 1.1, and Qwen4 35B-A3B
    Hardware mac = ref_pc(66);
    mac.os = "macos", mac.cpu = "Apple M1 Max";
    mac.gpus = {Gpu{0, 0, "Apple", "Apple M1 Max", "apple-m1-max", static_cast<int64_t>(50e9), 0, false}};
    const Module* mm = find_module(mac);
    expect(mm && mm->name() == "metal", "Apple M1 Max picks metal module");
    if (mm) {
        const Settings ms = mm->recommend(mac);
        expect(mm->estimate(mac, ms, "inkling-2-mini-iq3_s").decode.hi > 0, "Metal estimates Inkling-2-Mini");
        expect(mm->estimate(mac, ms, "bienenelfe-1.1-iq2_xs").decode.hi > 0, "Metal estimates Bienenelfe 1.1 IQ2_XS");
        expect(mm->estimate(mac, ms, "qwen4-35b-a3b").decode.hi > 0, "Metal estimates Qwen4 35B-A3B");
    }

    // server_launch forwards gpu_index, omp_threads, and TONA_BACKEND
    UnitSpec u;
    u.root = "/opt/tona", u.model_file = "/opt/tona/m.gguf", u.gpu_index = 2, u.omp_threads = 8, u.backend = "hip";
    const ServerLaunch lin = server_launch(u, false, false);
    expect(std::find(lin.env.begin(), lin.env.end(),
                     std::pair<std::string, std::string>{"ROCR_VISIBLE_DEVICES", "2"}) != lin.env.end(),
           "Linux server_launch uses UnitSpec::gpu_index");
    expect(std::find(lin.env.begin(), lin.env.end(), std::pair<std::string, std::string>{"TONA_BACKEND", "hip"}) !=
               lin.env.end(),
           "server_launch forwards TONA_BACKEND");
    const auto has_env = [](const ServerLaunch& l, const std::string& name) {
        return std::ranges::any_of(l.env, [&](const auto& kv) { return kv.first == name; });
    };
    expect(!has_env(lin, "TONA_RAM_GB") && !has_env(lin, "TONA_VRAM_GB"),
           "without a limit the server gets no TONA_RAM_GB or TONA_VRAM_GB (a present 0 is a 0 GB limit)");
    UnitSpec limited = u;
    limited.ram_gb = 54, limited.vram_gb = 15.3;
    const ServerLaunch lim = server_launch(limited, false, false);
    expect(std::find(lim.env.begin(), lim.env.end(), std::pair<std::string, std::string>{"TONA_VRAM_GB", "15.3"}) !=
               lim.env.end(),
           "server_launch forwards a set VRAM limit");
    const ServerLaunch mac_l = server_launch(u, true, false);
    expect(std::find(mac_l.env.begin(), mac_l.env.end(), std::pair<std::string, std::string>{"OMP_NUM_THREADS", "8"}) !=
               mac_l.env.end(),
           "macOS server_launch uses UnitSpec::omp_threads");
}

void test_load_catalog_wrong_types() {
    const tona::test::TempDir tmp("install-catalog-typed");
    const std::filesystem::path script = tmp.path() / "tools" / "get_model.py";
    std::filesystem::create_directories(script.parent_path());
    std::ofstream(script) << "import json\n"
                             "print(json.dumps([\n"
                             "    None,\n"
                             "    {'id': 'm1', 'title': 42, 'kind': None, 'license': True, 'quality': [], "
                             "'first_file': {}, 'size_gb': 'big', 'tested': 'yes', 'present': 1},\n"
                             "    {'id': 'm2', 'title': 'M2', 'kind': 'audio', 'license': 'MIT', 'quality': 'good', "
                             "'first_file': 'a.gguf', 'size_gb': 2.5, 'tested': True, 'present': True},\n"
                             "]))\n";
    const std::vector<ModelInfo> cat = load_catalog(tmp.path().string());
    expect(cat.size() == 2, "load_catalog skips non-object entries without throwing");
    if (cat.size() == 2) {
        expect(cat[0].id == "m1" && cat[0].title.empty() && cat[0].kind == "model" && cat[0].size_gb == 0.0 &&
                   !cat[0].tested && !cat[0].present,
               "load_catalog falls back safely on wrong-typed JSON fields");
        expect(cat[1].id == "m2" && cat[1].title == "M2" && cat[1].kind == "audio" && cat[1].license == "MIT" &&
                   cat[1].quality == "good" && cat[1].first_file == "a.gguf" && cat[1].size_gb == 2.5 &&
                   cat[1].tested && cat[1].present,
               "load_catalog parses valid fields");
    }
}

// A drafter whose file is not on disk would stop the model from loading: the unit starts without it
void test_unit_spec_drafter_needs_its_file() {
    const tona::test::TempDir dir("unit-spec-drafter");
    Settings s;
    s.model = "coder-iq1_m", s.drafter = "dflash";
    const Target t = release_target((dir.path() / "root").string());
    const UnitSpec absent = unit_spec(s, t);
    expect(absent.drafter_flag.empty() && absent.drafter_file.empty(), "a missing drafter file sets no flag");
    expect(absent.drafter_missing.contains("dflash-q8_0"), "the missing drafter file is named");
    std::filesystem::create_directories(std::filesystem::path(absent.drafter_missing).parent_path());
    std::ofstream(absent.drafter_missing) << "x";
    const UnitSpec present = unit_spec(s, t);
    expect(present.drafter_flag == "--dflash" && present.drafter_file == absent.drafter_missing,
           "a present file is used");
    expect(present.drafter_missing.empty(), "nothing is missing then");
    s.drafter = "none";
    expect(unit_spec(s, t).drafter_flag.empty(), "no drafter, no flag");
}

}  // namespace

int main(int argc, char** argv) {
    return tona::test::guard("install", [&] {
        const std::string repo = argc > 1 ? argv[1] : ".";
        const Module* m = find_module(ref_pc(66));
        expect(m && m->name() == "hip-gfx1200", "reference PC finds the module hip-gfx1200");
        if (!m) return 1;
        test_recommendation(*m);
        test_checks(*m);
        test_auto_context(*m);
        test_estimate_contains_the_card(*m);
        test_estimate_follows_the_machine(*m);
        test_estimate_with_missing_inputs(*m);
        test_estimate_without_card(*m);
        test_drive(*m);
        test_step_texts(*m, repo);
        test_release_plan_lists_only_real_steps(*m);
        test_config(*m, repo);
        test_config_single_quote_round_trip(*m);
        test_config_write_failure_names_the_reason();
        test_config_rejects_non_finite_and_garbage();
        test_package_manager();
        test_audit_modules_and_room();
        test_load_catalog_wrong_types();
        test_unit_spec_drafter_needs_its_file();
        if (!fails) std::printf("ok\n");
        return fails ? 1 : 0;
    });
}
