// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the screen walker of `tona setup` runs on: servers that answer like the release page and the model hub (and
// misbehave on request), machines to run the wizard on, and one run of the wizard in a sandbox home. Nothing here
// touches the home or the services of the machine the test runs on, and the port probe is the one of
// tests/port_guard.h (every port free), so the ports of the machine do not change a page.
#pragma once

#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "core/release/release_steps.h"
#include "tests/tui/tui_driver.h"
#include "tests/walk/walk_tree.h"
#include "update/tests/update_testkit.h"

namespace tona::walk {

namespace in = tona::install;
namespace tt = tona::test::tui;

// The page of the publishers' terms and its text as the policy hash sees it
inline constexpr const char* kTermsText = "Use this model responsibly and follow local laws.";
inline constexpr const char* kTermsPage =
    "<html><body><main><p>Use this model responsibly and follow local laws.</p></main></body></html>";

// What the network does for the release and the model download
enum class Net {
    Ok,            // the release installs, the models are not fetched (the step reports and succeeds)
    NotFound,      // the release page answers 404
    Down,          // nothing listens on the address
    Slow,          // the server answers after the read timeout
    BadSignature,  // the manifest is signed with a key this build does not trust
    WrongAsset,    // a file of the release has the right size and other bytes
    ModelBytes,    // the model file has other bytes than the catalog says
    ModelCut,      // the model download breaks half way; a second try gets all of it
    ModelDenied,   // the folder of the model cannot be written (no permission)
    ModelFull,     // the drive has too little free space for the model
    ModelGated,    // the hub asks for the user's own acceptance (401)
    DevBuild,      // this build of setup has no release to install (a checkout)
};

// What the publishers' terms of a model do: the offer data has no use policy today, so the walker sets one
enum class Terms { None, Reachable, Slow, Unreachable };

// Opens and closes: a step waits on it so that a screen of "running" stays what it is
class Gate {
public:
    void release() {
        std::lock_guard lk(mu_);
        open_ = true;
        cv_.notify_all();
    }
    void wait() {
        std::unique_lock lk(mu_);
        cv_.wait(lk, [this] { return open_; });
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    bool open_ = false;
};

// The servers: one for the release page, one for the model hub, one for the publishers' terms
class World {
public:
    explicit World(std::string shims);
    ~World();
    World(const World&) = delete;
    World& operator=(const World&) = delete;
    std::atomic<Terms> terms_mode{Terms::None};
    int width = 120, height = 40;  // the size every rig starts with
    // The routes for `net` (every rig sets its own before it runs a step)
    void serve(const tona::test::FakeRelease& r, Net net);
    // The free space every walk reads (fetch precheck and wizard probe), unless a case fakes a full drive
    static constexpr int64_t kFreeBytes = 500'000'000'000;
    in::ReleaseSources sources(Net net, const std::filesystem::path& root, const std::string& platform);
    const tona::test::FakeRelease& release() const { return release_; }
    tona::test::TestServer& models() { return models_; }
    tona::test::TestServer& terms() { return terms_; }
    // A model entry as small as a test file, named like the real one
    in::CatalogEntry small_entry(const std::string& id) const;
    // 60 MB: the progress lines show real digits ("60 of 60 MB", "0.1 GB"), and a walk sandbox stays small
    static const std::string& small_body() {
        static const std::string body = [] {
            std::string s;
            for (int i = 0; i < 10; i++) s.append(6'000'000, 'm');
            return s;
        }();
        return body;
    }
    std::string model_path(const in::CatalogEntry& e) const;
    // The result of a step that went to a server, kept so that a screen reached again does not wait for the server
    // again
    struct Outcome {
        int status = 0;
        std::vector<std::string> lines;
        in::StepFailure kind;  // what the step reported when it failed
    };
    std::map<std::string, Outcome>& cache() { return cache_; }
    // The files a release step wrote in a state, by the key of that state (walk_tree.h)
    std::map<std::string, std::vector<TreeEntry>>& trees() { return trees_; }
    std::string terms_url() const;

private:
    tona::test::TestServer releases_, models_, terms_;
    tona::test::FakeRelease release_;
    std::string shims_;
    std::map<std::string, Outcome> cache_;
    std::map<std::string, std::vector<TreeEntry>> trees_;
    std::map<std::string, tona::test::FakeRelease> padded_;  // the release as each platform sees it
    std::string served_;                                     // platform and net the release server answers for now
};

inline bool is_model_fault(Net n) {
    return n == Net::ModelBytes || n == Net::ModelCut || n == Net::ModelDenied || n == Net::ModelFull ||
           n == Net::ModelGated;
}

// The folder of one rig (home and install root). Its path has the same length on every run, so a path that wraps on a
// screen wraps in the same place everywhere; one rig at a time uses it.
class Sandbox {
public:
    Sandbox();
    ~Sandbox();
    Sandbox(const Sandbox&) = delete;
    Sandbox& operator=(const Sandbox&) = delete;
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

// One run of the wizard: its own folder (home, install root), its machine and the way its steps behave
class Rig {
public:
    // `conf`: the text of an existing tona.conf the wizard starts from (an install that was there before)
    // `unfinished`: the text of the file an interrupted setup left (its choices, in the format of tona.conf)
    Rig(World& world, in::Hardware h, Net net = Net::Ok, const std::string& conf = "",
        const std::string& unfinished = "");
    ~Rig();
    Rig(const Rig&) = delete;
    Rig& operator=(const Rig&) = delete;

    Rig& keys(const std::string& k) {
        for (const ftxui::Event& e : tt::parse_keys(k)) wizard_->press(e);
        return *this;
    }
    in::Wizard& wizard() { return *wizard_; }
    const std::filesystem::path& home() const { return dir_.path(); }
    std::string root() const { return (dir_.path() / "root").string(); }
    std::string screen() { return wizard_->screen_text(); }
    // The installation thread has run all it will: the steps are over, or the running one waits on the gate
    void settle();
    // Lets the waiting step go on and waits for the installation thread
    void finish();
    // The model step reports this share of the model's own size (percent) and then waits (hold) instead of ending
    void hold_at(in::Phase phase, int percent) { phase_ = phase, percent_ = percent, hold_ = true; }
    // The terms of the publishers (the offer data names none, so the walker supplies them)
    void terms(Terms t);
    // An install that was there before: the signed release is in place
    void preinstall();
    // The files of these models are in the models folder with their sizes (sparse): a second run finds them on disk
    void models_on_disk(const std::vector<std::string>& ids) const;

private:
    int run_step(const in::Step& st, const in::LineFn& out);
    int fetch_small(const std::string& id, const in::LineFn& out, int call, in::StepFailure& kind);
    std::string update_platform() const;
    int release_replayed(const in::LineFn& out, const std::function<int(const in::LineFn&)>& run);
    int cached_step(const std::string& key, const in::LineFn& out, const std::function<int(const in::LineFn&)>& run,
                    in::StepFailure& kind);

    World& world_;
    in::Hardware hw_;
    Net net_;
    Sandbox dir_;
    std::unique_ptr<in::Wizard> wizard_;
    std::shared_ptr<Gate> gate_ = std::make_shared<Gate>();
    in::Phase phase_ = in::Phase::Download;
    int percent_ = 57;
    std::string fault_model_;
    bool hold_ = false;
    std::atomic<bool> drive_full_ = false;  // ModelFull: the drive reports 1 GB free once the model failed
    int model_calls_ = 0;
};

using Reach = std::function<std::unique_ptr<Rig>(World&)>;

}  // namespace tona::walk
