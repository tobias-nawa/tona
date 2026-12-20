// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// `tona setup` without a screen: the reason of an abort stands above "Aborted" for every exit code that can stop it,
// and a model that is no longer chosen is named with its size and the key that removes its files. Usage: test_headless
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include "core/exit_codes.h"
#include "core/release_steps.h"
#include "core/space.h"
#include "core/steps.h"
#include "core/sys.h"
#include "headless.h"
#include "tests/tui_driver.h"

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
                          ": need 26.7 GB (download 21.7 GB + buffer 5.0 GB), free 1.0 GB",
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

}  // namespace

int main() {
    return run("headless", [] {
        test_no_space();
        test_no_backend();
        test_missing_tools_and_plan_errors();
        test_kept_models();
        test_step_failure_names_reason();
        test_failed_step_keeps_settings();
        return 0;
    });
}
