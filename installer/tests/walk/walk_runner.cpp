// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One run of the wizard and its steps: the signed release and the model download of a fault run the real code against
// the servers of the world; every other step only reports (the real ones would write services and links of a machine).
#include <atomic>
#include <chrono>
#include <cstdio>
#include <format>
#include <fstream>
#include <stdexcept>
#include <thread>

#include "core/config.h"
#include "core/describe.h"
#include "core/release/licence.h"
#include "core/release/model_fetch.h"
#include "core/space.h"
#include "core/sys.h"
#include "core/ui/progress.h"
#include "offer/offer.h"
#include "testing/test_support.h"
#include "tests/walk/walk_tree.h"
#include "tests/walk/walk_world.h"
#include "update/layout.h"

namespace tona::walk {

namespace fs = std::filesystem;
using tona::test::Route;

namespace {

std::atomic<int> g_sandboxes{0};

bool is_release(const in::Step& st) { return st.title.starts_with("Fetch the signed release"); }

// "Fetch and verify <id> (SHA-256)": the id; empty for the drafter steps and every other step
std::string model_id_of(const in::Step& st) {
    const std::string head = "Fetch and verify ";
    if (!st.title.starts_with(head) || st.title.starts_with(head + "drafter")) return "";
    const size_t end = st.title.find(" (SHA-256)");
    return end == std::string::npos ? "" : st.title.substr(head.size(), end - head.size());
}

// The folder of a rig and the port of a server differ from run to run: a kept answer holds a placeholder for them
std::string replace_all(std::string text, const std::string& from, const std::string& to) {
    for (size_t at = text.find(from); !from.empty() && at != std::string::npos; at = text.find(from, at + to.size()))
        text.replace(at, from.size(), to);
    return text;
}

constexpr const char* kRoot = "\x01";

// A line of the model download with the sizes of the real model instead of those of the 60 MB fixture: the first
// line of a file names its size, each progress line (a line per 10 %) the next tenth of it
std::string scaled_model_line(const std::string& l, uint64_t real_total, int& tenth) {
    const std::string full = in::size_text(static_cast<double>(real_total));
    if (l.starts_with("fetching ")) {
        tenth = l.contains(", resuming") ? 5 : 0;
        const size_t open = l.rfind(" (", l.find(')'));
        const size_t close = l.find(')');
        if (open == std::string::npos || close == std::string::npos) return l;
        return l.substr(0, open + 2) + full + l.substr(close);
    }
    const size_t colon = l.find(": "), slash = l.rfind(" / ");
    if (!l.starts_with("  ") || colon == std::string::npos || slash == std::string::npos || slash < colon) return l;
    const double part = static_cast<double>(real_total) * std::min(tenth++, 10) / 10.0;
    return l.substr(0, colon + 2) + in::size_text(part) + " / " + full;
}

}  // namespace

Sandbox::Sandbox() {
    if (g_sandboxes++ != 0) {
        std::fputs("two rigs at once: they share one folder\n", stderr);
        std::abort();
    }
    const fs::path base = fs::exists("/tmp") ? fs::path("/tmp") : fs::temp_directory_path();
    path_ = base / std::format("tw{:04x}", static_cast<unsigned>(tona::test::pid()) & 0xffffu);
    std::error_code ec;
    fs::remove_all(path_, ec);
    fs::create_directories(path_);
    fs::permissions(path_, fs::perms::owner_all);  // the install root must not be open to others
}

Sandbox::~Sandbox() {
    std::error_code ec;
    fs::remove_all(path_, ec);
    g_sandboxes--;
}

Rig::Rig(World& w, in::Hardware h, Net n, const std::string& conf, const std::string& unfinished)
    : world_(w), hw_(h), net_(n) {
    // Every file the steps write (settings, key, services, links) goes below this folder, the wizard reads it
    tona::test::set_home(dir_.path());
    tona::test::set_env("LC_ALL",
                        "en_US.UTF-8");  // the first-run spoken languages come from the locale, not from this machine
    w.terms_mode = Terms::None;
    in::Start st;
    st.h = std::move(h);
    st.module = in::find_module(st.h);
    st.match = in::match_hw_class(st.h);
    if (st.module) st.recommended = st.module->recommend(st.h);
    st.selection = in::default_selection(st.match.budget);
    st.settings = in::apply_selection(st.recommended, st.selection);
    in::Target target = in::release_target(root());
    target.macos = st.h.os == "macos";  // the machine decides, on whatever host the walk runs
    if (!conf.empty() || !unfinished.empty()) {
        // The same start as `tona setup` makes from the files of the target
        if (!conf.empty()) {
            fs::create_directories(fs::path(target.conf_file).parent_path());
            std::ofstream(target.conf_file) << conf;
        }
        if (!unfinished.empty()) {
            fs::create_directories(fs::path(in::unfinished_path(target)).parent_path());
            std::ofstream(in::unfinished_path(target)) << unfinished;
        }
        in::FlowError err;
        tona::test::check(in::start_from_files(st, target, in::Options{}, err), __FILE__, __LINE__, "start");
    }
    wizard_ = std::make_unique<in::Wizard>(std::move(st), in::Options{}, std::move(target));
    in::PathEnv env;
    env.home = dir_.path().string(), env.shell = "/bin/zsh", env.path = "/usr/bin";
    wizard_->set_path_env(env);
    // a fixed drive, never the real one; the full one of ModelFull once the model failed
    wizard_->set_free_disk_probe([this] { return drive_full_ ? int64_t{1'000'000'000} : World::kFreeBytes; },
                                 std::chrono::milliseconds(5000));
    // a fixed list of other drives (none), never the mounts of this machine: "Another place" shows where one has room
    wizard_->set_places_probe([](const std::string&) { return std::vector<in::Place>{}; });
    wizard_->set_size(w.width, w.height);
    in::ModelSource terms_source;
    terms_source.base = "http://127.0.0.1:" + std::to_string(w.terms().port());
    terms_source.fetch.allow_http_loopback = true;
    terms_source.fetch.connect_seconds = 3, terms_source.fetch.read_seconds = 5, terms_source.attempts = 1;
    wizard_->set_policy_model_source(terms_source);
    wizard_->set_step_runner(
        [this](const in::Step& st, const std::string&, const in::LineFn& out) { return run_step(st, out); });
}

Rig::~Rig() {
    gate_->release();
    wizard_->wait_installed();
}

void Rig::terms(Terms t) {
    world_.terms_mode = t;
    Route page(kTermsPage);
    if (t == Terms::Slow) page.delay_ms = 1500;  // the page is on its way while the screen is looked at
    world_.terms().set("/terms", page);
}

void Rig::settle() {
    // The steps end or wait on the gate: both leave the screen as it stays. The wizard has no signal for it.
    // A step that has not settled is a broken world or a very slow machine; a screen taken before it settled would be
    // reported as findings of the screen, so the wait ends in an error with the screen, not in a silent return. The
    // limit is a deadline, not a count of polls: a loaded machine runs fewer polls in the same time.
    constexpr std::chrono::seconds kSettleLimit{120};
    const auto deadline = std::chrono::steady_clock::now() + kSettleLimit;
    while (std::chrono::steady_clock::now() < deadline) {
        const std::string text = wizard_->screen_text();
        // a verification follows its finished download on the screen: the first frame must not end the wait
        const bool waiting = phase_ == in::Phase::Verify
                                 ? text.contains("verifying SHA-256")
                                 : text.contains("downloading") || text.contains("verifying SHA-256");
        if (hold_ ? waiting : !text.contains("Setting up Tona")) return;
        // a held run never stops on its own: a stop is a broken test world, reported at once with the screen
        if (hold_ && text.contains("Stopped, see the log")) throw std::runtime_error("the held run stopped:\n" + text);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    throw std::runtime_error("the step did not settle in time:\n" + wizard_->screen_text());
}

void Rig::finish() {
    gate_->release();
    wizard_->wait_installed();
    // The release carries tona-agent; the fake one has no file for it, and the last page offers its row only where
    // the binary is
    std::error_code ec;
    const fs::path bin = fs::path(root()) / "current/bin";
    if (fs::is_directory(bin, ec)) std::ofstream(bin / "tona-agent") << "#!/bin/sh\n";
}

std::string Rig::update_platform() const { return in::release_platform(hw_, wizard_->settings()); }

void Rig::preinstall() {
    const in::Target t = in::release_target(root());
    const std::vector<in::Step> real =
        in::plan_release_steps(hw_, wizard_->settings(), t, world_.sources(Net::Ok, root(), update_platform()));
    release_replayed([](const std::string&) {}, real.front().action);
}

// The release step of the real net: the first run in a state of the install root fetches and verifies the release
// (about 40 MB through the test server); a later run in the same state replays its lines and writes its files back
int Rig::release_replayed(const in::LineFn& out, const std::function<int(const in::LineFn&)>& run) {
    const Listing before = list_tree(home());
    const std::string key = "release|ok|" + update_platform() + "|" + listing_key(before);
    const bool known = world_.cache().contains(key);
    in::StepFailure none;
    const int status = cached_step(
        key, out,
        [&](const in::LineFn& line) {
            const int got = run(line);
            world_.trees()[key] = record_tree(home(), before);
            return got;
        },
        none);
    if (known) replay_tree(home(), world_.trees()[key]);
    return status;
}

void Rig::models_on_disk(const std::vector<std::string>& ids) const {
    for (const std::string& id : ids) tt::put_model_files(in::models_dir_of(in::release_target(root())), id);
}

int Rig::cached_step(const std::string& key, const in::LineFn& out, const std::function<int(const in::LineFn&)>& run,
                     in::StepFailure& kind) {
    const std::string dir = dir_.path().string();
    if (const auto it = world_.cache().find(key); it != world_.cache().end()) {
        for (const std::string& l : it->second.lines) out(replace_all(l, kRoot, dir));
        kind = it->second.kind;
        if (net_ == Net::ModelFull) drive_full_ = true;  // a replayed failure leaves the same full drive behind
        return it->second.status;
    }
    World::Outcome got;
    got.status = run([&](const std::string& l) {
        got.lines.push_back(replace_all(l, dir, kRoot));
        out(l);
    });
    got.kind = kind;
    world_.cache()[key] = got;
    return got.status;
}

int Rig::fetch_small(const std::string& id, const in::LineFn& out, int call, in::StepFailure& kind) {
    const in::CatalogEntry e = world_.small_entry(id);
    const std::string& body = World::small_body();
    Route route(body);
    if (net_ == Net::ModelBytes) route = Route(std::string(body.size(), 'x'));
    if (net_ == Net::ModelCut && call == 0) route.cut_after = body.size() / 2;
    if (net_ == Net::ModelGated) route.status = 401;
    world_.models().set(world_.model_path(e), route);
    // the hub's LICENSE file: the walk never reaches for the publisher's page on the internet
    world_.models().set("/" + e.repo + "/resolve/" + e.revision + "/LICENSE", Route("The licence text of the walk.\n"));
    const fs::path models = fs::path(root()) / "models";
    if (net_ == Net::ModelDenied) {
        // a folder nobody may write to
        std::error_code ec;
        fs::create_directories(models / e.id, ec);
        fs::permissions(models / e.id, fs::perms::owner_read | fs::perms::owner_exec, fs::perm_options::replace, ec);
    }
    in::ModelSource ms = world_.sources(Net::Ok, root(), update_platform()).models;
    tona::test::check(ms.free_bytes != nullptr, __FILE__, __LINE__, "the walk reads the real disk");
    // the drive has 1 GB free: less than the model and the buffer that stays free
    if (net_ == Net::ModelFull)
        drive_full_ = true, ms.free_bytes = [](const fs::path&) { return int64_t{1'000'000'000}; };
    // the fixture file is 60 MB; the lines name the size of the real model, as the step title does
    uint64_t real_total = 0;
    for (const in::ModelFile& f : in::find_entry(id)->files) real_total += f.size;
    int tenth = 0;
    const in::LineFn shown = [&](const std::string& l) { out(scaled_model_line(l, real_total, tenth)); };
    const in::FetchOutcome r = in::fetch_model_outcome(e, models.string(), ms, "", shown);
    kind = {r.kind, r.plain};
    // the licence text comes from the walk's own hub, never from the publisher's page on the internet
    if (r.error.empty())
        tona::test::check(in::licence_text(models.string(), e).contains("The licence text of the walk."), __FILE__,
                          __LINE__, "the stored licence is not the walk's own");
    if (net_ == Net::ModelDenied) {
        std::error_code ec;
        fs::permissions(models / e.id, fs::perms::owner_all, fs::perm_options::replace,
                        ec);  // the folder is removed later
    }
    if (!r.error.empty()) out("Failed: " + r.error);
    return r.error.empty() ? 0 : 1;
}

int Rig::run_step(const in::Step& st, const in::LineFn& out) {
    if (is_release(st)) {
        const Net release_net = is_model_fault(net_) ? Net::Ok : net_;
        const in::Target t = in::release_target(root());
        const in::ReleaseSources src = release_net == Net::DevBuild
                                           ? in::ReleaseSources{}
                                           : world_.sources(release_net, root(), update_platform());
        const auto run = [&](const in::LineFn& line) {
            return in::plan_release_steps(hw_, wizard_->settings(), t, src).front().action(line);
        };
        if (release_net == Net::Ok) return release_replayed(out, run);
        in::StepFailure none;
        return cached_step("release|" + std::to_string(static_cast<int>(release_net)), out, run, none);
    }
    const std::string id = model_id_of(st);
    if (id.empty()) {
        // The real step writes a random key; the page shows it, so the walk writes one that never changes
        if (st.title == "API key") {
            std::error_code ec;
            fs::create_directories(fs::path(tona::install::config_dir()), ec);
            std::ofstream(fs::path(tona::install::config_dir()) / "api-key") << "tona-test-key-0123456789abcdef\n";
        }
        out("(test) " + in::step_text(st));
        return 0;
    }
    if (is_model_fault(net_) && (fault_model_.empty() || fault_model_ == id)) {
        fault_model_ = id;
        const std::string key =
            "model|" + std::to_string(static_cast<int>(net_)) + "|" + id + "|" + std::to_string(model_calls_);
        const int call = model_calls_++;
        in::StepFailure kind;
        const int status =
            cached_step(key, out, [&](const in::LineFn& line) { return fetch_small(id, line, call, kind); }, kind);
        if (st.failure) *st.failure = kind;
        return status;
    }
    const offer::ModelCard* card = offer::model_card(id);
    const in::CatalogEntry* entry = in::find_entry(id);  // a drafter has no card: its title says what it is
    out("fetching " + (card ? card->name : entry ? entry->title : id));
    // the share of this model's size; a verification follows a finished download, as in a real run
    const uint64_t total = in::entry_split(id, (fs::path(root()) / "models").string()).download;
    const uint64_t done = total * static_cast<uint64_t>(percent_) / 100;
    if (phase_ == in::Phase::Verify) in::report_progress({in::Phase::Download, total, total});
    in::report_progress({phase_, done, total});
    if (hold_) gate_->wait();
    return 0;
}

}  // namespace tona::walk
