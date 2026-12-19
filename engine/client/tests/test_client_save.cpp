// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Saving settings must not undo what changed in the file since the load (a model switch), must not point the server at
// a drafter that is not on disk, must survive two writers, and a quit must not wait for a download. Server text in
// `tona ocr` errors must reach the terminal without escape sequences.
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <sys/stat.h>
#endif

#include "client/app.h"
#include "client/control.h"
#include "client/foreground.h"
#include "client/history.h"
#include "client/settings.h"
#include "client/tests/client_testkit.h"
#include "client/tests/ocr_testkit.h"
#include "core/catalog.h"
#include "core/config.h"
#include "core/release_steps.h"
#include "third_party/nlohmann/json.hpp"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;

namespace tona::client {

// Friend of Center: the actions the keys reach
struct CenterProbe {
    static void quit_remembering(Center& c, bool stop) { c.do_quit(stop, "remember"); }
    static void download(Center& c, const std::string& id) { c.do_download(id); }
    static void stop_threads(Center& c) { c.stop_threads(); }
    static void request_quit(Center& c) { c.request_quit(); }
    static void drain(Center& c) { c.drain_posted(); }
    static bool busy(const Center& c) { return c.busy_; }
};

}  // namespace tona::client

namespace {

constexpr const char* kModel = "coder-iq1_m";
constexpr const char* kOther = "ornith-1.5-35b-a3b";

Env release_in(const TempDir& dir) {
    Env env = Env::for_release((dir.path() / "root").string());
    env.conf = (dir.path() / "tona.conf").string();
    env.state_dir = (dir.path() / "state").string();
    env.models_dir = (dir.path() / "models").string();
    return env;
}

// A downloaded model: a sparse file of the pinned size and the verification mark the downloader leaves next to it
void put_model_file(const Env& env, const std::string& id) {
    const tona::install::CatalogEntry* e = tona::install::find_entry(id);
    EXPECT(e != nullptr);
    if (!e) return;
    for (const tona::install::ModelFile& mf : e->files) {
        const fs::path f = tona::install::model_dir(env.models_dir, *e) / mf.name();
        fs::create_directories(f.parent_path());
        std::ofstream(f).close();
        fs::resize_file(f, mf.size);
#ifndef _WIN32
        struct stat st{};
        EXPECT(::stat(f.c_str(), &st) == 0);
#ifdef __APPLE__
        const timespec& mt = st.st_mtimespec;
#else
        const timespec& mt = st.st_mtim;
#endif
        const int64_t mtime_ns = static_cast<int64_t>(mt.tv_sec) * 1000000000 + mt.tv_nsec;
        std::ofstream(f.string() + ".sha256ok")
            << nlohmann::json(
                   {{"size", static_cast<int64_t>(st.st_size)}, {"mtime_ns", mtime_ns}, {"sha256", mf.sha256}})
                   .dump();
#endif
    }
}

std::string model_in_file(const Env& env) {
    const auto v = tona::install::read_values(env.conf);
    return v.contains("TONA_MODEL_ID") ? v.at("TONA_MODEL_ID") : "";
}

// Another process switched the model after this one loaded its settings; saving a change must keep the switch
void test_save_keeps_a_model_switched_after_the_load() {
    TempDir dir("save-switch");
    const Env env = release_in(dir);
    tona::install::Settings s;
    s.model = kModel;
    EXPECT(save_settings(env, s).empty());
    Config c = load_config(env);  // the centre loaded model A at its start

    s.model = kOther;  // `tona use` or the app wrote model B meanwhile
    EXPECT(save_settings(env, s).empty());
    EXPECT(model_in_file(env) == kOther);

    EXPECT(set_value(c, "close", "stop").empty());
    EXPECT(set_value(c, "port", "9123").empty());
    EXPECT(save_config(env, c).empty());
    EXPECT(model_in_file(env) == kOther);
    EXPECT(get_value(c, "port") == "9123" && c.s.model == kOther);
    const auto v = tona::install::read_values(env.conf);
    EXPECT(v.at("TONA_PORT") == "9123" && v.at("TONA_CLOSE") == "stop");
}

// The same through the action of the Close dialog ("remember" + Enter)
void test_quit_remember_keeps_the_switched_model() {
    TempDir dir("save-quit");
    const Env env = release_in(dir);
    tona::install::Settings s;
    s.model = kModel;
    EXPECT(save_settings(env, s).empty());
    CenterOptions o;
    o.url = "http://127.0.0.1:8680";
    Center center(env, o, nullptr);
    s.model = kOther;
    EXPECT(save_settings(env, s).empty());
    CenterProbe::quit_remembering(center, false);
    EXPECT(model_in_file(env) == kOther);
    EXPECT(tona::install::read_values(env.conf).at("TONA_CLOSE") == "keep");
}

void test_unchanged_keys_follow_the_file() {
    TempDir dir("save-follow");
    const Env env = release_in(dir);
    tona::install::Settings s;
    s.model = kModel;
    EXPECT(save_settings(env, s).empty());
    Config c = load_config(env);
    s.port = 9555;  // written elsewhere; this Config did not touch the port
    s.model = kOther;
    EXPECT(save_settings(env, s).empty());
    EXPECT(set_value(c, "oea", c.s.oea ? "off" : "on").empty());
    EXPECT(save_config(env, c).empty());
    EXPECT(tona::install::read_values(env.conf).at("TONA_PORT") == "9555");
}

#ifndef _WIN32
// A drafter whose file is missing is refused when set, and left off the server command line when the file is gone
void test_drafter_needs_its_file() {
    TempDir dir("save-drafter");
    Env env = release_in(dir);
    put_model_file(env, kModel);
    tona::install::Settings s;
    s.model = kModel;
    s.drafter = "mtp";
    EXPECT(save_settings(env, s).empty());
    const tona::install::CatalogEntry* m = tona::install::find_entry(kModel);
    EXPECT(m && !m->mtp.empty() && !m->dflash.empty());
    if (!m) return;
    put_model_file(env, m->mtp);

    Config c = load_config(env);
    EXPECT(set_value(c, "drafter", "dflash").empty());
    const std::string err = save_config(env, c);
    EXPECT(err.contains("not installed"));
    EXPECT(tona::install::read_values(env.conf).at("TONA_DRAFTER") == "mtp");

    put_model_file(env, m->dflash);
    EXPECT(save_config(env, c).empty());
    EXPECT(tona::install::read_values(env.conf).at("TONA_DRAFTER") == "dflash");

    // The file goes away after the setting was made: the server starts without it
    fs::remove_all(fs::path(env.models_dir) / m->dflash);
    const ForegroundPlan p = plan_foreground(env);
    EXPECT(p.error.empty());
    for (const std::string& a : p.launch.argv) EXPECT(a != "--dflash");
    EXPECT(p.note.contains("drafter") && p.note.contains("missing"));
}

#endif

// Two writers of tona.conf: every key of every writer is there afterwards, and no temporary file stays. The lock
// waits about 10 s before a writer goes on without it; 90 writes took 15 s on a Windows runner, so a writer could
// outwait it. 6 x 5 writes stay far inside the wait.
void test_concurrent_writers_keep_every_key() {
    TempDir dir("save-lock");
    const std::string conf = (dir.path() / "tona.conf").string();
    constexpr int kThreads = 6, kRounds = 5;
    std::vector<std::thread> ts;
    std::atomic<int> failed{0};
    ts.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t)
        ts.emplace_back([&, t] {
            for (int r = 0; r < kRounds; ++r) {
                const std::string key = "TONA_T" + std::to_string(t) + "_" + std::to_string(r);
                if (!tona::install::set_values(conf, {{key, std::string(200 + t * 50, 'v')}}).empty()) failed++;
            }
        });
    for (std::thread& t : ts) t.join();
    EXPECT(failed == 0);
    const auto v = tona::install::read_values(conf);
    EXPECT(v.size() == static_cast<size_t>(kThreads * kRounds));
    int stray = 0;
    for (const auto& e : fs::directory_iterator(dir.path()))
        if (e.path().filename().string().contains(".new")) stray++;
    EXPECT(stray == 0);
    EXPECT(tona::install::unique_tmp_path(conf) != tona::install::unique_tmp_path(conf));
}

void test_launch_history_writers() {
    TempDir dir("save-history");
    std::vector<std::thread> ts;
    ts.reserve(4);
    for (int t = 0; t < 4; ++t)
        ts.emplace_back([&, t] {
            for (int r = 0; r < 2; ++r)
                EXPECT(record_launch(dir.path().string(), {"agent", "p" + std::to_string(t), "m", r}).empty());
        });
    for (std::thread& t : ts) t.join();
    // 8 entries stay below kMaxLaunches: a lost update shows as fewer
    EXPECT(load_launches(dir.path().string()).size() == 8);
}

struct BlockingControl : Control {
    std::atomic<bool> cancelled{false}, started{false};
    std::string start() override { return {}; }
    std::string stop() override { return {}; }
    std::string restart() override { return {}; }
    std::string remove(const std::string&) override { return {}; }
    void cancel_downloads() override { cancelled = true; }
    std::string download(const std::string&, const std::string&, const LineFn&) override {
        started = true;
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(20);
        while (!cancelled && std::chrono::steady_clock::now() < limit)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return cancelled ? "cancelled" : "";
    }
};

// Leaving the centre must not wait for a model download
void test_quit_does_not_wait_for_a_download() {
    TempDir dir("save-cancel");
    const Env env = release_in(dir);
    auto control = std::make_unique<BlockingControl>();
    BlockingControl* blocking = control.get();
    CenterOptions o;
    o.url = "http://127.0.0.1:8680";
    Center center(env, o, std::move(control));
    CenterProbe::download(center, kModel);
    const auto t0 = std::chrono::steady_clock::now();
    while (!blocking->started && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5))
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    EXPECT(blocking->started);
    const auto t1 = std::chrono::steady_clock::now();
    CenterProbe::request_quit(center);
    CenterProbe::stop_threads(center);
    EXPECT(std::chrono::steady_clock::now() - t1 < std::chrono::seconds(5));
    EXPECT(blocking->cancelled);
}

const char* const kEscape = "\x1b]52;c;ZXZpbA==\x07\x1b[2Jbad request";

void check_clean(const std::string& text) {
    EXPECT(!text.contains('\x1b') && !text.contains('\x07'));
    EXPECT(text.contains("bad request"));
}

void test_ocr_error_text_is_sanitized() {
    TempDir dir("save-ocr");
    const fs::path png = dir.path() / "a.png";
    write_tiny_png(png);
    OcrCapture cap;
    cap.status = 400, cap.error_msg = kEscape;
    ScopedOcrServer srv("127.0.0.1",
                        [&](const httplib::Request& req, httplib::Response& res) { cap.handle(req, res); });
    EXPECT(srv.port > 0);
    Env env = Env::for_checkout(dir.path().string());
    env.port = srv.port;
    const OcrRunResult r = exec_ocr_cmd({"ocr", png.string()}, env);
    EXPECT(r.code == kExitFailed);
    check_clean(r.err);
}

}  // namespace

int main() {
    return run("client_save", [] {
        test_save_keeps_a_model_switched_after_the_load();
        test_quit_remember_keeps_the_switched_model();
        test_unchanged_keys_follow_the_file();
#ifndef _WIN32
        test_drafter_needs_its_file();
#endif
        test_concurrent_writers_keep_every_key();
        test_launch_history_writers();
        test_quit_does_not_wait_for_a_download();
        test_ocr_error_text_is_sanitized();
    });
}
