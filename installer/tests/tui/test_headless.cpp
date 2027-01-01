// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// `tona setup` without a screen: the reason of an abort stands above "Aborted" for every exit code that can stop it,
// a model that is no longer chosen is named with its size and the key that removes its files, step numbers, the
// selection of --yes against the guided pages, and leaving with q. Usage: test_headless
#include <algorithm>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include "core/exit_codes.h"
#include "core/release/release_steps.h"
#include "core/space.h"
#include "core/steps.h"
#include "core/sys.h"
#include "headless.h"
#include "tests/tui/tui_driver.h"

namespace fs = std::filesystem;
using namespace tona::test;
using namespace tona::test::tui;

namespace {

constexpr const char* kOrnith = "ornith-1.5-35b-a3b";

struct Run {
    in::Start st;
    in::Options o;
    in::Target t;
    in::PlanDoc plan;
};

// A plan of the invented PC with `free` bytes under the models folder, Ornith chosen alone
Run make_run(const TempDir& dir, int64_t free) {
    Run r;
    r.st.h = amd_pc();
    r.st.h.disk_free = free;
    r.st.module = in::find_module(r.st.h);
    r.st.match = in::match_hw_class(r.st.h);
    r.st.recommended = r.st.module->recommend(r.st.h);
    r.st.selection = in::default_selection(r.st.match.budget);
    r.st.settings = in::apply_selection(r.st.recommended, r.st.selection);
    r.st.settings.model = kOrnith, r.st.settings.models = {kOrnith};
    r.t = in::release_target((dir.path() / "root").string());
    r.plan = in::make_plan(r.st.h, r.st.module, r.st.selection, r.st.settings, true, in::models_dir_of(r.t));
    return r;
}

// What the run prints to its error stream
std::string stderr_of(Run& r, bool dry, int& code) {
    std::FILE* f = std::tmpfile();
    if (!f) {  // no temporary file: the caller's expectations on the text fail
        code = -1;
        return {};
    }
    code = in::run_headless_plan(r.o, r.t, r.st, r.plan, dry, f);
    std::string out;
    std::fseek(f, 0, SEEK_SET);
    size_t n = 0;
    char buf[512];
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
    std::fclose(f);
    return out;
}

// The reason stands in the last lines: above "Aborted" in a real run, at the end of a dry run
void expect_reason(const std::string& err, const std::string& reason, bool dry) {
    const size_t at = err.find(reason), aborted = err.find("Aborted: fix the errors above first");
    EXPECT(at != std::string::npos);
    EXPECT(dry ? aborted == std::string::npos : at < aborted);
}

void test_no_space() {
    const TempDir dir("headless-space");
    for (const bool dry : {true, false}) {
        Run r = make_run(dir, static_cast<int64_t>(1e9));
        int code = 0;
        const std::string err = stderr_of(r, dry, code);
        EXPECT(code == in::kExitNoSpace);
        expect_reason(err,
                      "Not enough space in " + in::native_path(in::models_dir_of(r.t)) +
                          ": need 27.6 GB (download 22.6 GB + buffer 5.0 GB), free 1.0 GB",
                      dry);
        EXPECT(err.contains("--models") && err.contains("--models-dir DIR"));
    }
    Run checkout = make_run(dir, static_cast<int64_t>(1e9));
    checkout.t.release = false;
    int code = 0;
    const std::string err = stderr_of(checkout, true, code);
    EXPECT(code == in::kExitNoSpace && err.contains("Install fewer models with --models, or free up space."));
    EXPECT(!err.contains("--models-dir"));
}

// Ctrl+C during a download: the transfer is asked to stop, the steps end, one line says the partial file stays and the
// program is still there to say it. Without a signal the line stays away.
void test_ctrl_c_stops_the_download_and_says_so() {
    bool second_ran = false;
    const std::vector<in::Step> steps = {
        {"Fetch a model", "", false,
         [](const in::LineFn&) {
             std::raise(SIGINT);
             return in::download_stop().load() ? 1 : 0;  // what a download does when the flag is set
         }},
        {"Next step", "", false, [&](const in::LineFn&) { return second_ran = true, 0; }},
    };
    std::FILE* f = std::tmpfile();
    EXPECT(f != nullptr);
    if (!f) return;
    EXPECT(in::run_steps_stoppable(steps, "", f) != in::kExitOk);
    std::string out;
    std::fseek(f, 0, SEEK_SET);
    char chunk[512];
    for (size_t n = std::fread(chunk, 1, sizeof chunk, f); n > 0; n = std::fread(chunk, 1, sizeof chunk, f))
        out.append(chunk, n);
    std::fclose(f);
    EXPECT(out.contains("Stopped. Finished downloads and the part already downloaded stay"));
    EXPECT(!second_ran);
    in::download_stop() = false;

    const std::vector<in::Step> failing = {{"Broken", "", false, [](const in::LineFn&) { return 1; }}};
    std::FILE* g = std::tmpfile();
    if (!g) return;
    EXPECT(in::run_steps_stoppable(failing, "", g) != in::kExitOk);
    std::fseek(g, 0, SEEK_SET);
    char buf[512] = {};
    const size_t n = std::fread(buf, 1, sizeof buf - 1, g);
    std::fclose(g);
    EXPECT(!std::string(buf, n).contains("Stopped."));
}

void test_no_backend() {
    const TempDir dir("headless-nohw");
    for (const bool dry : {true, false}) {
        Run r = make_run(dir, static_cast<int64_t>(500e9));
        r.st.module = nullptr;
        r.plan = in::make_plan(r.st.h, nullptr, r.st.selection, r.st.settings, true, in::models_dir_of(r.t));
        int code = 0;
        const std::string err = stderr_of(r, dry, code);
        EXPECT(code == in::kExitNoHardware);
        expect_reason(err, "No backend runs on this hardware, so there is nothing to install.", dry);
    }
}

void test_missing_tools_and_plan_errors() {
    const TempDir dir("headless-tools");
    Run r = make_run(dir, static_cast<int64_t>(500e9));
    in::Package cmake;
    cmake.id = "cmake", cmake.required = true, cmake.found = false;
    r.plan.packages = {cmake};
    int code = 0;
    std::string err = stderr_of(r, false, code);
    EXPECT(code == in::kExitMissingTools);
    expect_reason(err, "Required programs are missing: cmake.", false);

    Run bad = make_run(dir, static_cast<int64_t>(500e9));
    bad.plan.packages.clear();
    bad.plan.notes = {{false, "just a note"}, {true, "the port is taken"}};
    err = stderr_of(bad, false, code);
    EXPECT(code == in::kExitFailed);
    expect_reason(err, "ERROR: the port is taken", false);
    EXPECT(!err.contains("just a note"));
}

// A model that stays on disk but is not chosen any more is named with its size and the key to remove it, in the plan
// text and in the JSON; nothing is deleted and a half download is not listed
void test_kept_models() {
    namespace fs = std::filesystem;
    const TempDir dir("headless-kept");
    Run r = make_run(dir, static_cast<int64_t>(500e9));
    const std::string models = in::models_dir_of(r.t);
    put_model_files(models, "nemotron-3-diarization");
    put_model_files(models, "parakeet-ultra");
    put_model_files(models, kOrnith);  // chosen: not kept
    const in::CatalogEntry* half = in::find_entry("ministral-3-14b");
    fs::create_directories(in::model_dir(models, *half));
    std::ofstream(in::model_dir(models, *half) / half->files.front().name()) << "partial";

    const std::vector<in::KeptModel> kept = in::kept_models(r.st.settings, models);
    EXPECT(kept.size() == 2);
    r.plan = in::make_plan(r.st.h, r.st.module, r.st.selection, r.st.settings, true, models);
    const std::string text = in::plan_text(r.plan);
    EXPECT(text.contains("Kept, not chosen: Nemotron 3 Diarization (0.1 GB). Remove: tona, 2, then x."));
    EXPECT(text.contains("Kept, not chosen: Moondream Parakeet Ultra (0.7 GB)"));
    EXPECT(!text.contains("Kept, not chosen: Ornith") && !text.contains("Kept, not chosen: Ministral"));
    const std::string json = in::plan_json(r.plan);
    EXPECT(json.contains("\"kept_models\"") && json.contains("\"nemotron-3-diarization\"") &&
           json.contains("\"parakeet-ultra\""));
    int code = 0;
    const std::string err = stderr_of(r, true, code);
    EXPECT(code == in::kExitOk && err.empty());
    EXPECT(fs::exists(in::model_dir(models, *in::find_entry("parakeet-ultra"))));  // never deleted

    r.st.settings.models = {kOrnith, "parakeet-ultra"};
    EXPECT(in::kept_models(r.st.settings, models).size() == 1);
    EXPECT(in::kept_models(r.st.settings, "").empty());
}

// A step that fails names its reason (the last line it said) in the failure line, not the description of the step
void test_step_failure_names_reason() {
    in::Step st;
    st.title = "Fetch and verify the model";
    st.cmd = "(download of 21.7 GB, resumable)";
    st.action = [](const in::LineFn& out) {
        out("Fetching 21.7 GB");
        out("Cannot write /models/x: no space left on device\n\n");
        return 1;
    };
    std::FILE* f = std::tmpfile();
    EXPECT(f != nullptr);
    if (!f) return;
    EXPECT(in::run_steps({st}, "", f) == in::kExitDownload);
    in::Step quiet = st;
    quiet.action = [](const in::LineFn&) { return 1; };
    EXPECT(in::run_steps({quiet}, "", f) == in::kExitDownload);
    std::string out;
    std::fseek(f, 0, SEEK_SET);
    char buf[512];
    for (size_t n = 0; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) out.append(buf, n);
    std::fclose(f);
    EXPECT(out.contains("Step failed (status 1): Cannot write /models/x: no space left on device\n"));
    EXPECT(
        out.contains("Step failed (status 1): (download of 21.7 GB, resumable)\n"));  // nothing said: the description
}

std::string read_file_text(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// The release steps up to the first model download and the settings step, with the models folder below a plain file
// (it cannot be created, as with a folder without permission)
std::vector<in::Step> blocked_models_steps(const TempDir& dir, const in::Settings& s, const fs::path& conf) {
    std::ofstream(dir.path() / "blocker") << "x";
    in::Target t = in::release_target((dir.path() / "root").string());
    t.models_dir = (dir.path() / "blocker" / "models").string();
    t.conf_file = conf.string();
    t.unit_dir = (dir.path() / "u").string();
    t.macos = false, t.windows = false;
    std::vector<in::Step> keep;
    for (in::Step& st : in::plan_release_steps({}, s, t, {}))
        if (st.title.starts_with("Fetch and verify") || st.title.starts_with(in::kReleaseConfTitle))
            keep.push_back(std::move(st));
    return keep;
}

// A failed model step leaves tona.conf as it was: the old file stays byte for byte, and a first run writes none
void test_failed_step_keeps_settings() {
    const TempDir dir("headless-keep");
    const fs::path conf = dir.path() / "tona.conf";
    in::Settings s;
    s.model = kOrnith, s.models = {kOrnith};
    std::FILE* sink = std::tmpfile();
    EXPECT(sink != nullptr);
    if (!sink) return;
    std::vector<in::Step> steps = blocked_models_steps(dir, s, conf);
    EXPECT(steps.size() >= 2 && steps.back().title.starts_with(in::kReleaseConfTitle));
    EXPECT(in::run_steps(steps, "", sink) != in::kExitOk);
    EXPECT(!fs::exists(conf));  // first install: no file, the next run starts fresh
    const std::string before = "TONA_MODELS_DIR='/old/models'\nTONA_MODELS='old'\n";
    std::ofstream(conf, std::ios::binary) << before;  // binary: Windows would write \r\n and the bytes would differ
    steps = blocked_models_steps(dir, s, conf);
    EXPECT(in::run_steps(steps, "", sink) != in::kExitOk);
    EXPECT(read_file_text(conf) == before);
    std::fseek(sink, 0, SEEK_SET);
    char buf[1024];
    const std::string said(buf, std::fread(buf, 1, sizeof buf, sink));
    std::fclose(sink);
    EXPECT(said.contains("Settings left as they were."));
}

// A step that is done keeps its number: the lines of the steps that run count on without a gap
void test_step_numbers_have_no_gap() {
    in::Step done, todo;
    done.title = "Fetch the signed release", done.done = true;
    todo.title = "Command tona";
    EXPECT(in::step_header(0, 8, done) == "\n== 1/8 Fetch the signed release (already done)\n");
    EXPECT(in::step_header(1, 8, todo) == "\n== 2/8 Command tona\n");
}

// `tona setup --yes` starts from the selection the guided pages start from: coding is on and knowledge is off, the
// recording model and the speaker labels are on, and the models of both are the same
void test_yes_selects_what_the_pages_select() {
    const TempDir dir("headless-yes");
    const ScopedEnv home_guard("HOME", dir.path().string());  // no settings file of an earlier test
    in::Start st;
    st.h = amd_pc();
    st.module = in::find_module(st.h);
    st.match = in::match_hw_class(st.h);
    st.recommended = st.module->recommend(st.h);
    const in::Target t = in::release_target((dir.path() / "root").string());
    in::FlowError err;
    EXPECT(in::start_from_files(st, t, in::Options{}, err));
    EXPECT(in::contains(st.selection.tasks, "coding"));
    EXPECT(!in::contains(st.selection.tasks, "knowledge"));
    EXPECT(!st.selection.knowledge_languages.empty());
    EXPECT(in::audio_text_ticked(st.selection));
    const std::vector<std::string> headless = st.settings.models;
    Session s(amd_pc());
    s.keys("enter");  // the pages, untouched, to the review
    EXPECT(s.wizard().settings().models == headless);
}

// q before the installation started leaves with exit code 1 and says nothing was installed; after it, q is no failure
void test_quit_before_install() {
    Session s(amd_pc());
    s.keys("q");
    EXPECT(s.wizard().done());
    EXPECT(s.wizard().exit_code() == 1);
    EXPECT(s.wizard().exit_message() == "Nothing was installed.");
    Session after(amd_pc());
    after.keys("enter enter");
    after.wizard().wait_installed();
    after.keys("enter q");
    EXPECT(after.wizard().exit_code() == 0);
    EXPECT(after.wizard().exit_message().empty());
}

// w on the model page lists the steps before Enter starts them; Esc and w go back
void test_steps_before_install() {
    Session s(amd_pc());
    s.keys("enter");
    SEE(s, "w steps");
    s.keys("w");
    SEE(s, "What setup will do");
    SEE(s, " 1. Download, verify and install the signed release");
    SEE(s, "Then the last page asks about the desktop launcher");
    NOT_SEE(s, "Setting up Tona");
    s.keys("esc");
    NOT_SEE(s, "What setup will do");
    s.keys("w w");
    NOT_SEE(s, "What setup will do");
    EXPECT(!s.wizard().done());
}

// Coding is on from the start with one recommended model; ticking Knowledge on the first page adds its table and its
// recommended model, and both are in the plan
void test_coding_and_knowledge_from_the_pages() {
    Session s(amd_pc());
    SEE(s, "Knowledge (optional - for app usage)");
    SEE(s, "[ ] General questions and research");
    s.keys("down down down space");  // the Knowledge row is the last one of the page
    SEE(s, "[x] General questions and research");
    s.keys("enter");
    SEE(s, "Coding  ");
    SEE(s, "Knowledge  ");
    SEE(s, "[x] Inkling 2 Mini");
    NOT_SEE(s, "[x] Qwen4");
    s.keys("w");
    SEE(s, "Download and verify: Inkling 2 Mini");
    SEE(s, "Download and verify: Ornith 1.5 35B");
    s.keys("esc esc down down down space");  // back on the first page, Knowledge off again: its model leaves the plan
    SEE(s, "[ ] General questions and research");
    s.keys("enter w");
    NOT_SEE(s, "Download and verify: Ornith 1.5 35B");
}

// One coding model is ticked on the first run, on every class: the first of the offer for the machine
void test_one_coding_model_by_default() {
    Session s(amd_pc());
    s.keys("enter");
    SEE(s, "[x] Inkling 2 Mini");
    SEE(s, "[ ] Ornith 1.5 35B");
    const std::vector<std::string>& models = s.wizard().settings().models;
    EXPECT(std::count(models.begin(), models.end(), std::string("ornith-1.5-35b-a3b")) == 0);
}

// Lists are read as words: "coding, knowledge", not "coding,knowledge"
void test_tasks_line_has_spaces() {
    const TempDir dir("headless-tasks");
    Run r = make_run(dir, static_cast<int64_t>(500e9));
    r.st.selection.tasks = {"coding", "knowledge"};
    const in::PlanDoc plan =
        in::make_plan(r.st.h, r.st.module, r.st.selection, r.st.settings, true, in::models_dir_of(r.t));
    EXPECT(in::plan_text(plan).contains("Tasks:   coding, knowledge\n"));
}

}  // namespace

int main() {
    return run("headless", [] {
        test_no_space();
        test_ctrl_c_stops_the_download_and_says_so();
        test_no_backend();
        test_missing_tools_and_plan_errors();
        test_kept_models();
        test_step_failure_names_reason();
        test_failed_step_keeps_settings();
        test_step_numbers_have_no_gap();
        test_yes_selects_what_the_pages_select();
        test_quit_before_install();
        test_tasks_line_has_spaces();
        test_steps_before_install();
        test_coding_and_knowledge_from_the_pages();
        test_one_coding_model_by_default();
        return 0;
    });
}
