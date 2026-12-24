// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// A second `tona setup` starts from the choices of the first: what tona.conf (or the marker of a run that did not end)
// says, and nothing of a first run's defaults where it says otherwise. The options page states what is true for the
// current setting.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>

#include "core/config.h"
#include "core/preflight.h"
#include "core/release_steps.h"
#include "core/setup/kv_plan.h"
#include "core/setup/recommend.h"
#include "ftxui/screen/string.hpp"
#include "tests/tui_driver.h"

using namespace tona::test;
using namespace tona::test::tui;
namespace fs = std::filesystem;

namespace {

// What a first run wrote: English, no coding language, the model for audio and no speaker labels
constexpr const char* kFirstRun =
    "TONA_PORT=8662\nTONA_MODEL_ID=ornith-1.5-35b-a3b\nTONA_MODELS='ornith-1.5-35b-a3b,cohere-transcribe-2.0'\nTONA_"
    "LANGS=\nTONA_KNOWLEDGE_LANGS=en\nTONA_DOCUMENTS=off\n";

// The target takes its config path from HOME, so HOME must point into the test's own folder first. Made while HOME
// still named the previous test's folder, it wrote its files there again after that folder was removed.
in::Target target_in(const fs::path& dir) {
    set_home(dir);
    return in::release_target((dir / "root").string());
}

// The wizard as `tona setup` starts it on a target with `conf` (and the marker of an unfinished run) in place
struct Run {
    explicit Run(const std::string& name, const std::string& conf, const std::string& marker = "",
                 const in::Hardware& h = amd_pc())
        : dir(name), target(target_in(dir.path())) {
        set_env("LC_ALL", "en_US.UTF-8");  // the first-run spoken languages come from the locale
        st.h = h;
        st.module = in::find_module(h);
        st.match = in::match_hw_class(h);
        st.recommended = st.module->recommend(h);
        write(target.conf_file, conf);
        write(in::unfinished_path(target), marker);
        in::FlowError err;
        EXPECT(in::start_from_files(st, target, in::Options{}, err));
        w = std::make_unique<in::Wizard>(st, in::Options{}, target);
        in::PathEnv env;
        env.home = dir.path().string(), env.shell = "/bin/zsh", env.path = "/usr/bin";
        w->set_path_env(env);
        w->set_step_runner([this](const in::Step&, const std::string&, const in::LineFn& l) {
            l("(test)");
            return status;
        });
    }
    ~Run() { w->wait_installed(); }
    static void write(const std::string& path, const std::string& text) {
        if (text.empty()) return;
        fs::create_directories(fs::path(path).parent_path());
        std::ofstream(path) << text;
    }
    Run& keys(const std::string& k) {
        for (const ftxui::Event& e : parse_keys(k)) w->press(e);
        return *this;
    }
    bool marker() const { return fs::exists(in::unfinished_path(target)); }

    TempDir dir;
    in::Target target;
    in::Start st;
    std::unique_ptr<in::Wizard> w;
    int status = 0;
};

bool has(const std::vector<std::string>& v, const std::string& id) { return in::contains(v, id); }

bool shows(Run& r, const std::string& text) { return r.w->screen_text().contains(text); }

void test_first_run_answers_come_back() {
    Run r("second-none", kFirstRun);
    const in::Selection& sel = r.st.selection;
    EXPECT(has(sel.models, "ornith-1.5-35b-a3b") && has(sel.models, "cohere-transcribe-2.0"));
    EXPECT(!has(sel.models, "nemotron-3-diarization") && sel.models.size() == 2);
    EXPECT(sel.languages.empty() && !has(sel.tasks, "coding"));
    EXPECT(in::coding_chip_on(sel, 5));  // the chip "None"
    EXPECT(sel.knowledge_languages == std::vector<std::string>{"en"});
    EXPECT(shows(r, "[x] None"));
    // the model page keeps the unticked model unticked and lists no coding group
    r.keys("enter");
    EXPECT(shows(r, "[ ] Speaker labels") && !shows(r, "[x] Speaker labels"));
    EXPECT(shows(r, "[x] Ornith 1.5 35B") && shows(r, "[x] Cohere Transcribe 2.0"));
    EXPECT(!shows(r, "Coding"));
    EXPECT(r.w->settings().models.size() == 2);
}

void test_coding_and_spoken_languages_come_back() {
    Run r("second-langs",
          "TONA_MODEL_ID=ornith-1.5-35b-a3b\nTONA_MODELS='ornith-1.5-35b-a3b'\nTONA_LANGS='python,rust'\nTONA_"
          "KNOWLEDGE_LANGS='en,de'\n");
    const in::Selection& sel = r.st.selection;
    EXPECT(sel.languages == (std::vector<std::string>{"python", "rust"}) && has(sel.tasks, "coding"));
    EXPECT(in::coding_chip_on(sel, 0) && in::coding_chip_on(sel, 2) && !in::coding_chip_on(sel, 5));
    EXPECT(sel.knowledge_languages == (std::vector<std::string>{"en", "de"}));
    EXPECT(shows(r, "[x] Deutsch") && shows(r, "[x] Python") && shows(r, "[x] Rust"));
}

void test_a_ticked_speaker_model_stays_ticked() {
    Run r("second-speaker",
          "TONA_MODEL_ID=ornith-1.5-35b-a3b\nTONA_MODELS='ornith-1.5-35b-a3b,cohere-transcribe-2.0,nemotron-3-"
          "diarization'\n"
          "TONA_LANGS=\nTONA_KNOWLEDGE_LANGS=en\nTONA_DOCUMENTS=off\n");
    r.keys("enter");
    EXPECT(shows(r, "[x] Speaker labels") && r.w->settings().models.size() == 3);
}

void test_a_config_without_models_gets_the_first_run_defaults() {
    Run r("second-nomodels", "TONA_PORT=8671\n");
    EXPECT(!r.st.conf_models);
    r.keys("enter");
    EXPECT(has(r.w->settings().models, "nemotron-3-diarization"));  // on a small screen the row is below the fold
}

void test_switches_come_back() {
    Run r("second-switches",
          "TONA_MODEL_ID=ornith-1.5-35b-a3b\nTONA_MODELS='ornith-1.5-35b-a3b'\nTONA_LANGS=\nTONA_API_KEY_FILE=none\n"
          "TONA_USE=server\nTONA_PRIORITY=work\nTONA_NETWORK=0\n");
    EXPECT(!r.st.settings.api_key && !r.st.settings.network);
    EXPECT(r.st.settings.use == "server" && r.st.settings.priority == "work");
    Run lan(
        "second-lan",
        "TONA_MODEL_ID=ornith-1.5-35b-a3b\nTONA_MODELS='ornith-1.5-35b-a3b'\nTONA_NETWORK=1\nTONA_API_KEY_FILE=none\n");
    EXPECT(lan.st.settings.network && lan.st.settings.api_key);  // the LAN needs a key
}

void test_an_unfinished_run_is_said_and_taken_up() {
    // stopped before it wrote tona.conf: the marker alone holds the choices
    Run r("second-stopped", "", kFirstRun);
    EXPECT(r.st.unfinished && r.st.had_conf);
    EXPECT(shows(r, "The last setup did not finish. This one goes on with the same choices."));
    EXPECT(shows(r, "[x] None"));
    r.keys("enter");
    EXPECT(shows(r, "[ ] Speaker labels") && shows(r, "[x] Cohere Transcribe 2.0"));
    // the marker wins over a tona.conf of an older, finished setup
    Run both("second-both", "TONA_MODEL_ID=ornith-1.5-35b-a3b\nTONA_MODELS='ornith-1.5-35b-a3b'\nTONA_LANGS='go'\n",
             kFirstRun);
    EXPECT(both.st.selection.languages.empty() && both.st.selection.models.size() == 2);
    Run done("second-done", kFirstRun);
    EXPECT(!done.st.unfinished && !shows(done, "did not finish"));
}

void test_the_marker_lives_while_the_run_is_open() {
    Run r("second-marker", kFirstRun);
    EXPECT(!r.marker());
    r.status = 1;  // a step fails: the run does not end
    r.keys("enter enter");
    r.w->wait_installed();
    EXPECT(r.marker());
    const in::Values saved = in::read_values(in::unfinished_path(r.target));
    EXPECT(saved.at("TONA_MODELS") == "ornith-1.5-35b-a3b,cohere-transcribe-2.0");
    Run ok("second-marker-ok", kFirstRun);
    ok.keys("enter enter");
    ok.w->wait_installed();
    EXPECT(!ok.marker());
}

void test_the_options_page_says_only_what_is_true() {
    Run r("second-options",
          "TONA_MODEL_ID=ornith-1.5-35b-a3b\nTONA_MODELS='ornith-1.5-35b-a3b'\nTONA_LANGS=\nTONA_API_KEY_FILE=none\n");
    r.keys("enter o down down down down down down down down");
    const std::string off = r.w->screen_text();
    EXPECT(off.contains("none, this PC only") && !off.contains("saved in ~/.config/tona/api-key"));
    EXPECT(off.contains("No key: every program on this PC can use the API."));
    r.keys("space");  // key on
    const std::string on = r.w->screen_text();
    EXPECT(on.contains("saved in ~/.config/tona/api-key") && !on.contains("No key:"));
    // no line is wider than the 80 columns of the smallest terminal
    r.w->set_size(80, 24);
    for (const std::string& view : {off, r.w->screen_text()}) {
        std::istringstream lines(view);
        for (std::string line; std::getline(lines, line);) EXPECT(ftxui::string_width(line) <= 80);
    }
}

// A first run on a busy card wrote a VRAM limit the model cannot start with: a later run takes what is free now. A
// limit the model starts with stays, also when it is below what is free.
void test_a_vram_limit_from_a_busy_card_gives_way() {
    Run busy("second-vram-busy", std::string(kFirstRun) + "TONA_VRAM_GB=0.4\n");
    EXPECT(busy.st.settings.vram_gb == busy.st.recommended.vram_gb && busy.st.recommended.vram_gb > 10);
    Run lower("second-vram-lower", std::string(kFirstRun) + "TONA_VRAM_GB=8\n");
    EXPECT(lower.st.settings.vram_gb == 8);
}

// The settings of a run as the file would hold them: the key is in it only for a limit the user chose
std::string conf_of(const Run& r) { return in::render(r.st.settings, r.target.repo); }

bool says_decided(const Run& r) {
    for (const in::Note& n : r.st.module->check(r.st.h, r.st.settings))
        if (n.text == in::kVramDecidedNote) return true;
    return false;
}

// An older setup wrote floor((total - 1) * 10) / 10, a number of the card alone: the new run drops it, says once that
// Tona decides by itself, and writes no limit. A limit that came from the free memory then, or from the user, stays.
void test_an_old_card_cap_is_dropped_and_other_limits_stay() {
    const double total_gb = static_cast<double>(amd_pc().gpus[0].vram_total) / 1e9;
    const std::string cap = std::format("{:g}", std::floor((total_gb - 1.0) * 10) / 10);
    Run old("second-vram-cap", std::string(kFirstRun) + "TONA_VRAM_GB=" + cap + "\n");
    EXPECT(!old.st.settings.vram_limit && old.st.settings.vram_dropped);
    EXPECT(old.st.settings.vram_gb == old.st.recommended.vram_gb && says_decided(old));
    EXPECT(!conf_of(old).contains("TONA_VRAM_GB"));
    // dropping it never costs context: the engine had the cap less its own reserve, now the free memory less the
    // reserve
    in::Settings capped = old.st.settings, dropped = old.st.settings;
    capped.vram_gb = std::min(std::stod(cap), old.st.recommended.vram_gb),
    capped.vram_limit = true;  // the engine caps the free memory
    capped.model = dropped.model = "inkling-2-mini-iq3_s", capped.seqs = dropped.seqs = 1;
    capped.drafter = dropped.drafter = "none";
    EXPECT(in::kv_engine_ctx("hip", dropped, 262144) >= in::kv_engine_ctx("hip", capped, 262144));
    Run own("second-vram-own", std::string(kFirstRun) + "TONA_VRAM_GB=14.8\n");
    EXPECT(own.st.settings.vram_limit && own.st.settings.vram_gb == 14.8 && !says_decided(own));
    EXPECT(conf_of(own).contains("TONA_VRAM_GB="));
    // an old file with a limit the model starts with: nothing in the check blocks the start
    for (const in::Note& n : own.st.module->check(own.st.h, own.st.settings)) EXPECT(!n.warn);
    // a file without a limit stays without one
    Run none("second-vram-none", kFirstRun);
    EXPECT(!none.st.settings.vram_limit && !says_decided(none) && !conf_of(none).contains("TONA_VRAM_GB"));
}

// The case the 0.64 GB term answered: a setup run while another program holds the card. It writes no limit, so a later
// start on the free card is not held back, and on the busy card the engine's planner gives a smaller context.
void test_a_busy_card_writes_nothing_that_blocks_a_later_start() {
    in::Hardware busy = amd_pc();
    busy.gpus[0].vram_used = static_cast<int64_t>(9e9);
    Run first("second-busy-first", kFirstRun, "", busy);
    EXPECT(!first.st.settings.vram_limit && !conf_of(first).contains("TONA_VRAM_GB"));
    Run later("second-busy-later", conf_of(first));
    EXPECT(!later.st.settings.vram_limit && later.st.settings.vram_gb == later.st.recommended.vram_gb);
    EXPECT(later.st.settings.vram_gb > first.st.settings.vram_gb + 5);
    in::Settings on_busy = first.st.settings, on_free = later.st.settings;
    on_busy.model = on_free.model = "inkling-2-mini-iq3_s", on_busy.seqs = on_free.seqs = 1;
    on_busy.drafter = on_free.drafter = "none";
    const int64_t tiny = in::kv_engine_ctx("hip", on_busy, 262144), large = in::kv_engine_ctx("hip", on_free, 262144);
    EXPECT(tiny < large);  // the engine's reserve is 9 GB and a half of the card at most: it may give nothing
}

// A Mac with 32 GB unified memory (GPU working set 78%)
in::Hardware mac32() {
    in::Hardware h;
    h.os = "macos", h.cpu = "Apple M1 Max", h.cpu_vendor = "Apple";
    h.ram_total = 32LL << 30, h.disk_free = static_cast<int64_t>(500e9);
    in::Gpu g;
    g.vendor = "Apple", g.name = "Apple M1 Max", g.arch = "apple-m1-max", g.vram_total = h.ram_total / 100 * 78;
    h.gpus = {g};
    return h;
}

// The Metal server reads no VRAM limit: a value in the file (from a PC or by hand) gives way to the working set, low or
// high, so the estimates are the ones of the machine
void test_a_mac_keeps_no_vram_limit() {
    for (const char* v : {"0.4", "8", "99"}) {
        Run r(std::string("second-mac-vram-") + v, std::string(kFirstRun) + "TONA_VRAM_GB=" + v + "\n", "", mac32());
        EXPECT(!r.st.module->limits().vram_limit);
        EXPECT(r.st.settings.vram_gb == r.st.recommended.vram_gb && r.st.recommended.vram_gb > 20);
    }
}

// An old file that names no models starts from the first-run defaults: the coding model is ticked and the Coding table
// is there. A file with models but no coding language: page 1 and page 2 say the same, no Coding table
void test_an_old_config_has_no_coding_table_without_a_language() {
    Run r("second-old", "TONA_PORT=8662\nTONA_RAM_GB='0'\nTONA_PRIORITY=balanced\n");
    EXPECT(!has(r.st.selection.models, "ornith-1.5-35b-a3b") && has(r.st.selection.tasks, "coding"));
    r.keys("enter");
    EXPECT(shows(r, "[x] Inkling 2 Mini"));
    // models without TONA_LANGS: the same answer, the models stay chosen
    Run m("second-old-models", "TONA_MODEL_ID=ornith-1.5-35b-a3b\nTONA_MODELS='ornith-1.5-35b-a3b'\n");
    EXPECT(shows(m, "[x] None") && !has(m.st.selection.tasks, "coding"));
    m.keys("enter");
    EXPECT(!shows(m, "Coding") && shows(m, "[x] Ornith 1.5 35B"));
}

// A chosen model that only coding offers keeps its table, and page 1 ticks the languages that made it
void test_a_coding_only_model_ticks_its_languages() {
    Run r("second-coder", "TONA_MODEL_ID=coder-iq1_m\nTONA_MODELS='coder-iq1_m'\n");
    EXPECT(has(r.st.selection.tasks, "coding") && !r.st.selection.languages.empty());
    EXPECT(!shows(r, "[x] None"));
    r.keys("enter");
    EXPECT(shows(r, "Coding") && shows(r, "[x] Qwen3.8 Flash Next Coder"));
}

// The page says which version is installed, and the Advanced rows say what a value is
void test_a_second_run_shows_what_is_installed() {
    TempDir dir("second-version");
    fs::create_directories(dir.path() / "root/versions/1.2.3");
    fs::create_symlink(dir.path() / "root/versions/1.2.3", dir.path() / "root/current");
    in::Target t = in::release_target((dir.path() / "root").string());
    EXPECT(in::installed_version(t) == "1.2.3");
    EXPECT(in::installed_version(in::release_target((dir.path() / "none").string())).empty());
    set_home(dir.path());
    in::Start st;
    const in::Hardware h = amd_pc();
    st.h = h, st.module = in::find_module(h), st.match = in::match_hw_class(h),
    st.recommended = st.module->recommend(h);
    in::FlowError err;
    EXPECT(in::start_from_files(st, t, in::Options{}, err));
    in::Wizard w(st, in::Options{}, t);
    EXPECT(w.screen_text().contains("Installed: tona 1.2.3"));
}

void test_advanced_names_the_drafter_and_explains_the_ram_limit() {
    Run r("second-advanced",
          "TONA_MODEL_ID=inkling-2-mini-iq3_s\nTONA_MODELS='inkling-2-mini-iq3_s'\nTONA_DRAFTER=dflash\nTONA_RAM_GB='"
          "58'\n"
          "TONA_PRIORITY=balanced\nTONA_LANGS=\n");
    r.keys("enter e");
    const std::string adv = r.w->screen_text();
    EXPECT(adv.contains("small helper model for Inkling 2 Mini") && !adv.contains("dflash"));
    EXPECT(adv.contains("RAM limit of the engine     58 GB (balanced would give "));
    r.keys("down down");  // from Parallel agents past Context per agent to the RAM limit
    EXPECT(r.w->screen_text().contains("the room choice (balanced) would give"));
}

// The reader and the audio defaults of a conf written before the reader existed (no TONA_DOCUMENTS): the answer to
// "ticked unless the user unticked it" must hold through every change of page 1 and back-and-forth navigation
constexpr const char* kPreReader =
    "TONA_PORT=8662\nTONA_MODEL_ID=ornith-1.5-35b-a3b\nTONA_MODELS='ornith-1.5-35b-a3b,cohere-transcribe-2.0'\nTONA_"
    "LANGS=\nTONA_KNOWLEDGE_LANGS=en\n";

bool reader_ticked(Run& r) { return has(r.w->settings().models, "mineru-2.5-pro"); }

void test_the_reader_survives_toggling_a_task_on_page_1() {
    Run r("second-reader-task", kPreReader);
    EXPECT(has(r.st.selection.models, "mineru-2.5-pro"));
    // Python on (coding), knowledge off and on again: the task toggles filter the model list
    r.keys("down down down down down down space down down down down down down space space");
    EXPECT(has(r.w->settings().models, "mineru-2.5-pro"));
    r.keys("enter");
    EXPECT(reader_ticked(r));
}

void test_the_reader_and_labels_survive_going_back_and_changing_page_1() {
    Run r("second-reader-back", kPreReader);
    r.keys("enter esc down space enter");
    EXPECT(reader_ticked(r) && has(r.w->settings().models, "nemotron-3-diarization"));
}

void test_an_unticked_reader_stays_unticked_after_going_back() {
    Run r("second-reader-off", kPreReader);
    r.keys("enter");
    EXPECT(reader_ticked(r));
    r.keys("down down down down down down down down down down down down down down down down down down space");
    EXPECT(!reader_ticked(r));
    r.keys("esc down space enter");
    EXPECT(!reader_ticked(r));
    // an answer an earlier setup recorded stays too
    Run rec("second-reader-recorded", std::string(kPreReader) + "TONA_DOCUMENTS=off\n");
    rec.keys("enter esc down space enter");
    EXPECT(!reader_ticked(rec));
}

// A marker from a version that recorded no answer about the reader does not inherit the answer of the file it replaces
void test_a_marker_without_an_answer_leaves_the_reader_open() {
    const std::string newer = std::string(kPreReader) + "TONA_DOCUMENTS=off\n";
    Run old("second-reader-marker", newer, kPreReader);
    EXPECT(!old.st.settings.documents_known && has(old.st.selection.models, "mineru-2.5-pro"));
    old.keys("enter");
    EXPECT(reader_ticked(old));
    Run none("second-reader-marker-only", "", kPreReader);
    none.keys("enter");
    EXPECT(reader_ticked(none));
}

}  // namespace

int main() {
    return run("second_run", [] {
        test_first_run_answers_come_back();
        test_coding_and_spoken_languages_come_back();
        test_a_ticked_speaker_model_stays_ticked();
        test_a_config_without_models_gets_the_first_run_defaults();
        test_switches_come_back();
        test_an_unfinished_run_is_said_and_taken_up();
        test_the_marker_lives_while_the_run_is_open();
        test_the_options_page_says_only_what_is_true();
        test_a_vram_limit_from_a_busy_card_gives_way();
        test_an_old_card_cap_is_dropped_and_other_limits_stay();
        test_a_busy_card_writes_nothing_that_blocks_a_later_start();
        test_a_mac_keeps_no_vram_limit();
        test_an_old_config_has_no_coding_table_without_a_language();
        test_a_coding_only_model_ticks_its_languages();
        test_a_second_run_shows_what_is_installed();
        test_advanced_names_the_drafter_and_explains_the_ram_limit();
        test_the_reader_survives_toggling_a_task_on_page_1();
        test_the_reader_and_labels_survive_going_back_and_changing_page_1();
        test_an_unticked_reader_stays_unticked_after_going_back();
        test_a_marker_without_an_answer_leaves_the_reader_open();
    });
}
