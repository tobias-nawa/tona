// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// `tona models get`: the licence question, --yes, the JSON events, and the space check before the first byte
#include <csignal>
#include <sstream>

#include "client/commands/commands.h"
#include "client/tests/client_testkit.h"
#include "client/tests/commands_rig.h"
#include "third_party/nlohmann/json.hpp"

using namespace tona::client;
using namespace tona::test;

namespace {

// The offer of the test with a licence on Bolt, the model that is not on the disk
void licence_on_bolt(Rig& r) {
    r.svc.offer = [] {
        tona::client::Offer o = test_offer();
        for (auto& c : o.cards)
            if (c.id == "nemotron-bolt-74b-a9b-24gb")
                c.license_name = "NVIDIA Open Model License", c.license_url = "https://example.org/licence",
                c.license_note = "Commercial use allowed";
        return o;
    };
}

void test_models_get() {
    Rig r("cmd-models-get");
    licence_on_bolt(r);
    const std::string bolt = "nemotron-bolt-74b-a9b-24gb";
    // No terminal and no --yes: the licence is shown, nothing is fetched
    EXPECT(r.run({"models", "get", "Bolt"}) == kExitNeedsConfirm && r.control.calls.empty());
    EXPECT(has(r.out.str(), "NVIDIA Open Model License") && has(r.out.str(), "Commercial use allowed"));
    EXPECT(has(r.err.str(), "--yes"));
    // The user says no, then yes
    r.ask_with("n");
    EXPECT(r.run({"models", "get", bolt}) == kExitNeedsConfirm && r.control.calls.empty());
    r.ask_with("y");
    EXPECT(r.run({"models", "get", bolt}) == kExitOk && has(r.question, "Bolt"));
    EXPECT(r.control.calls.size() == 1 && r.control.calls[0].starts_with("download " + bolt));
    EXPECT(has(r.out.str(), "fetching " + bolt + " 50 %") && has(r.out.str(), "is downloaded"));
    // --yes needs no question
    r.io.ask = nullptr, r.control.calls.clear();
    EXPECT(r.run({"models", "get", bolt, "--yes"}) == kExitOk && r.control.calls.size() == 1);
    // A failed download is exit 1 with the reason
    r.control.download_error = "disk full";
    EXPECT(r.run({"models", "get", bolt, "--yes"}) == kExitFailed && has(r.err.str(), "disk full"));
    r.control.download_error.clear(), r.control.calls.clear();
    // Installed, unknown and coming models fetch nothing
    EXPECT(r.run({"models", "get", "coder-iq1_m"}) == kExitOk && has(r.out.str(), "installed already"));
    EXPECT(r.run({"models", "get", "gpt-9", "--yes"}) == kExitUsage);
    EXPECT(r.run({"models", "get", "qwen3.8 27b", "--yes"}) == kExitUsage);
    EXPECT(r.run({"models", "get"}) == kExitUsage && r.control.calls.empty());
}

// A download that does not fit is refused before the first byte, with the numbers; the spare stays free
void test_space_error() {
    constexpr uint64_t gb = 1'000'000'000ULL;
    EXPECT(space_error("bolt", 40 * gb, 100 * gb).empty());
    EXPECT(space_error("bolt", 0, 0).empty());              // nothing to fetch
    EXPECT(space_error("bolt", 40 * gb, 45 * gb).empty());  // exactly the spare stays
    const std::string e = space_error("bolt", 40 * gb, 44 * gb);
    EXPECT(has(e, "not enough free space for bolt") && has(e, "40.0 GB needed") && has(e, "44.0 GB free") &&
           has(e, "5.0 GB must stay free"));
    EXPECT(!space_error("bolt", 40 * gb, 10 * gb).empty());
}

std::vector<nlohmann::json> events(const std::string& text) {
    std::vector<nlohmann::json> out;
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) out.push_back(nlohmann::json::parse(line));
    return out;
}

void test_models_get_json() {
    Rig r("cmd-models-get-json");
    licence_on_bolt(r);
    const std::string bolt = "nemotron-bolt-74b-a9b-24gb";
    // Without --yes a program gets the licence and "needs_confirm"; it asks its user and calls again with --yes
    EXPECT(r.run({"models", "get", bolt, "--json"}) == kExitNeedsConfirm && r.control.calls.empty());
    auto ev = events(r.out.str());
    EXPECT(ev.size() == 2 && ev[0]["event"] == "licence" && ev[1]["event"] == "needs_confirm");
    EXPECT(ev[0]["licence"]["name"] == "NVIDIA Open Model License" && ev[0]["size_gb"] == 41);
    EXPECT(r.run({"models", "get", bolt, "--json", "--yes"}) == kExitOk);
    ev = events(r.out.str());
    EXPECT(ev.size() == 3 && ev[1]["event"] == "progress" && ev[1]["line"] == "fetching " + bolt + " 50 %");
    EXPECT(ev[2]["event"] == "done" && ev[2]["id"] == bolt);
    r.control.download_error = "no network";
    EXPECT(r.run({"models", "get", bolt, "--json", "--yes"}) == kExitFailed);
    ev = events(r.out.str());
    EXPECT(ev.back()["event"] == "error" && ev.back()["message"] == "no network");
    EXPECT(r.run({"models", "get", "coder-iq1_m", "--json"}) == kExitOk);
    EXPECT(events(r.out.str())[0]["already_installed"] == true);
}

// Ctrl+C during a download ends it with one line that names the resume, and the process lives on to say it
void test_models_get_ctrl_c_keeps_the_partial_file() {
    Rig r("cmd-models-get-ctrl-c");
    licence_on_bolt(r);
    const std::string bolt = "nemotron-bolt-74b-a9b-24gb";
    r.control.download_error = "cancelled";
    r.control.signal_during_download = SIGINT;
    EXPECT(r.run({"models", "get", bolt, "--yes"}) == kExitFailed);
    EXPECT(r.err.str().contains("Stopped. The part already downloaded stays; run the same command to continue."));
    EXPECT(!r.err.str().contains("tona models get: cancelled"));
    EXPECT(r.run({"models", "get", bolt, "--json", "--yes"}) == kExitFailed);
    EXPECT(events(r.out.str()).back()["event"] == "stopped");
    r.control.signal_during_download = 0;  // the next run starts clean and is not "stopped" by the old request
    r.control.download_error = "no network";
    EXPECT(r.run({"models", "get", bolt, "--yes"}) == kExitFailed);
    EXPECT(r.err.str().contains("tona models get: no network"));
}

}  // namespace

int main(int argc, char** argv) {
    g_data = argc > 1 ? argv[1] : ".";
    return run("client_models_get", [] {
        test_models_get();
        test_models_get_json();
        test_models_get_ctrl_c_keeps_the_partial_file();
        test_space_error();
    });
}
