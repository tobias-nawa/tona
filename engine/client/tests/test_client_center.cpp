// The control centre without a terminal: the start on a free port ends in a restart of the program on the new port.
// The server is a fake; nothing listens, so any port above 8670 will do (8662 is never used).
#include <chrono>
#include <filesystem>
#include <thread>

#include "client/app.h"
#include "client/control.h"
#include "client/env.h"
#include "client/tests/client_testkit.h"
#include "core/policy/use_policy.h"
#include "core/sys.h"
#include "offer/offer.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;

namespace tona::client {

// Friend of Center: reaches the private action and the state it leaves behind
struct CenterProbe {
    static void start_on(Center& c, int port) {
        c.ui_.free_port = port;
        c.do_start(true);
    }
    static void wait_idle_and_drain(Center& c) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (c.busy_ && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        c.drain_posted();
    }
    static std::vector<std::string> accepted(const Center& c) { return c.accepted_policies(); }
    static UiState& ui(Center& c) { return c.ui_; }
    static void fetch_policy(Center& c, const std::string& id) {
        c.do_fetch_policy(id);
        for (std::thread& t : c.workers_) t.join();
        c.workers_.clear();
        c.drain_posted();
    }
    static void accept_policy(Center& c, const std::string& id) {
        c.do_accept_policy(id);
        wait_idle_and_drain(c);
    }
    static bool quit(const Center& c) { return c.quit_; }
    static const std::vector<std::string>& argv(const Center& c) { return c.exec_.argv; }
    static const Env& env(const Center& c) { return c.env_; }
};

}  // namespace tona::client

namespace {

constexpr int kOldPort = 8680, kNewPort = 8681;

struct FakeControl : Control {
    std::string start_error;
    std::vector<std::string> downloads;
    std::string start() override { return start_error; }
    std::string stop() override { return ""; }
    std::string restart() override { return ""; }
    std::string download(const std::string& id, const std::string&, const LineFn&) override {
        return downloads.push_back(id), "";
    }
    std::string remove(const std::string&) override { return ""; }
};

Env checkout_on(const TempDir& dir) {
    fs::create_directories(dir.path() / "work");
    Env env = Env::for_checkout(dir.path().string());
    env.port = kOldPort;
    return env;
}

// A url that is not local: the centre starts no updater and no network thread
CenterOptions remote() {
    CenterOptions o;
    o.url = "http://example.invalid:8680";
    return o;
}

void test_free_port_restarts_the_program_on_the_new_port() {
    TempDir dir("center-restart");
    Center center(checkout_on(dir), remote(), std::make_unique<FakeControl>());
    CenterProbe::start_on(center, kNewPort);
    CenterProbe::wait_idle_and_drain(center);
    EXPECT(CenterProbe::quit(center));
    const std::vector<std::string>& argv = CenterProbe::argv(center);
    EXPECT(argv.size() == 3);
    if (argv.size() != 3) return;
    EXPECT(argv[0] == tona::install::self_exe());
    EXPECT(argv[1] == "--url");
    EXPECT(argv[2] == "http://127.0.0.1:" + std::to_string(kNewPort));
    EXPECT(CenterProbe::env(center).port == kNewPort);
}

void test_failed_start_does_not_restart() {
    TempDir dir("center-no-restart");
    auto control = std::make_unique<FakeControl>();
    control->start_error = "port busy";
    Center center(checkout_on(dir), remote(), std::move(control));
    CenterProbe::start_on(center, kNewPort);
    CenterProbe::wait_idle_and_drain(center);
    EXPECT(!CenterProbe::quit(center));
    EXPECT(CenterProbe::argv(center).empty());
}

// A synthetic policy for the first catalog entry that the offer data also knows (no card carries a policy yet); the
// address refuses at once, so the live text never arrives
const char* const kPolicyUrl = "https://127.0.0.1:1/policy";

std::string policy_model() {
    for (const tona::offer::ModelCard& m : tona::offer::model_cards())
        if (tona::install::find_entry(m.id)) return m.id;
    return "";
}

struct PolicyOn {
    explicit PolicyOn(const std::string& id) {
        tona::install::set_policy_source([id](const tona::install::CatalogEntry& e) {
            return e.id == id ? tona::install::UsePolicy{"Test policy", kPolicyUrl, "", "2026-01-01"}
                              : tona::install::UsePolicy{};
        });
    }
    ~PolicyOn() { tona::install::set_policy_source({}); }
};

// The centre reads acceptances from the record only; an accepted live text is recorded, then the download starts
void test_policy_accept_records_and_downloads() {
    const std::string id = policy_model();
    EXPECT(!id.empty());
    PolicyOn on(id);
    TempDir dir("center-policy");
    auto control = std::make_unique<FakeControl>();
    FakeControl* fake = control.get();
    Center center(checkout_on(dir), remote(), std::move(control));
    EXPECT(CenterProbe::accepted(center).empty());

    UiState& ui = CenterProbe::ui(center);
    ui.modal = Modal::Policy, ui.ask_arg = id;
    CenterProbe::fetch_policy(center, id);  // the page cannot be reached: the dialog says so
    EXPECT(ui.policy.state == PolicyView::State::Failed);

    CenterProbe::accept_policy(center, id);  // no live text was read: nothing is recorded, nothing downloads
    EXPECT(fake->downloads.empty());
    ui.policy = {PolicyView::State::Ready, "the text", tona::install::policy_hash("the text"), false};
    CenterProbe::accept_policy(center, id);
    EXPECT(fake->downloads.size() == 1 && fake->downloads[0] == id);
    EXPECT(CenterProbe::accepted(center) == std::vector<std::string>{id});
}

// Without an accepted policy neither a start nor a switch to the model goes ahead, and neither asks the network
void test_policy_stops_start_and_switch() {
    const std::string id = policy_model();
    PolicyOn on(id);
    TempDir dir("control-policy");
    const Env env = checkout_on(dir);
    tona::install::Settings settings = load_settings(env);
    settings.model = id;
    EXPECT(save_settings(env, settings).empty());
    const std::string started = system_control(env)->start();
    EXPECT(has(started, "tona accept " + id));
    EXPECT(has(prepare_switch(env, {info(id, "model.gguf", true)}, id), "tona accept " + id));
}

}  // namespace

int main() {
    return run("client_center", [] {
        test_free_port_restarts_the_program_on_the_new_port();
        test_failed_start_does_not_restart();
        test_policy_accept_records_and_downloads();
        test_policy_stops_start_and_switch();
    });
}
