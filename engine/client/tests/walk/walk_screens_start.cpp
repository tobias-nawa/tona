// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The Start page and its states: first start, server running (idle, busy, loading, failed, unloaded), the update
// notices, the planned restart, the server that is not running, a remote server, and the too-small page.
#include <algorithm>

#include "client/tests/walk/walk_screens.h"

namespace tona::walk {

using namespace tona::client;

void apply_toggle_log(UiState& s, const Action& a) {
    if (a.kind != ActionKind::ToggleLog) return;
    s.show_log = !s.show_log;
    s.log_source = "journalctl --user -u tona-server";
    s.log = {"Dec 17 09:02:11 tona-server: model loaded in 93 s",
             "Dec 17 09:02:12 tona-server: listening on 127.0.0.1:8662",
             "Dec 17 09:14:40 tona-server: request 1 done, 612 tokens"};
}

namespace {

UiState with_log(UiState s) {
    apply_toggle_log(s, press(s, "l"));
    return s;
}

UiState loading(const World& w, const char* error = nullptr) {
    UiState s = w.running("status-loading.json");
    if (error) {
        nlohmann::json d = w.status("status-loading.json");
        d["error"] = error;
        s.server = parse_status(d, true, "");
    }
    return s;
}

UiState update_state(const World& w, const std::string& what) {
    UiState s = w.running("status-idle.json");
    UpdateInfo& u = s.update;
    u.enabled = true, u.checks_on = true, u.version = "1.0.1";
    if (what == "checking") u.checking = true, u.user_requested = true;
    if (what == "downloading") u.downloading = true, u.fraction = 0.42, u.download_mb = 310;
    if (what == "ready" || what == "security") u.available = true, u.security = what == "security", u.download_mb = 310;
    if (what == "failed") u.failed = true, u.user_requested = true, u.message = "No update information found.";
    return s;
}

std::vector<Screen> running_screens() {
    return {
        {"start/idle", [](const World& w) { return w.running("status-idle.json"); }},
        {"start/busy", [](const World& w) { return w.running(); }},
        {"start/busy-log", [](const World& w) { return with_log(w.running()); }},
        {"start/busy-one-project",
         [](const World& w) {
             UiState s = w.running();
             press(s, "p");
             return s;
         }},
        {"start/busy-job",
         [](const World& w) {
             UiState s = w.running();
             s.job = "Download …";
             return s;
         }},
        {"start/loading", [](const World& w) { return loading(w); }},
        {"start/load-failed-other",
         [](const World& w) { return loading(w, "DFlash: target_layers entry out of range"); },
         true,
         {"Read the log (key l)."}},
        {"start/load-failed",
         [](const World& w) { return loading(w, "not enough memory for the model"); },
         true,
         {"not enough memory for the model"}},
        {"start/unloaded",
         [](const World& w) {
             UiState s = w.running("status-idle.json");
             s.server = parse_status({{"ready", false}, {"state", "unloaded"}}, true, "");
             return s;
         }},
        {"start/restarting",
         [](const World& w) {
             UiState s = w.down("");
             s.restarting = true;
             return s;
         }},
    };
}

std::vector<Screen> update_screens() {
    return {
        {"start/update-checking", [](const World& w) { return update_state(w, "checking"); }},
        {"start/update-downloading", [](const World& w) { return update_state(w, "downloading"); }},
        {"start/update-ready", [](const World& w) { return update_state(w, "ready"); }},
        {"start/update-security", [](const World& w) { return update_state(w, "security"); }},
        {"start/update-failed",
         [](const World& w) { return update_state(w, "failed"); },
         true,
         {"No update information found."}},
    };
}

// The server ended with an error while it loaded the model: the log of its last start says so
UiState failed_start(const World& w) {
    UiState s = w.down("connection refused");
    s.checks.push_back({"last_start", false, "Error: DFlash: target_layers entry out of range", "read the log"});
    return s;
}

// The message of a model file that cannot be read, as the server writes it, with the real path
constexpr const char* kLongFailure =
    "Error: /home/user/.local/share/tona/models/inkling-2-mini-iq3_s/dspark-inkling-2-mini-q8_0.gguf: file ends in the "
    "middle of the header";

UiState long_failed_start(const World& w) {
    UiState s = w.down("connection refused");
    s.checks.push_back({"last_start", false, kLongFailure, "read the log"});
    return s;
}

// A model folder several levels deep (a shared folder of a team): the message is much longer than a screen is wide
UiState deep_failed_start(const World& w) {
    UiState s = w.down("connection refused");
    s.checks.push_back({"last_start", false,
                        "Error: /home/firstname.lastname/Library/Application "
                        "Support/tona/shared-models-for-the-whole-team/shared-models-for-the-whole-team/"
                        "shared-models-for-the-whole-team/shared-models-for-the-whole-team/"
                        "shared-models-for-the-whole-team/shared-models-for-the-whole-team/inkling-2-mini-iq3_s/"
                        "inkling-2-mini-iq3_s/inkling-2-mini-iq3_s/inkling-2-mini-iq3_s/inkling-2-mini-iq3_s/"
                        "inkling-2-mini-iq3_s/dspark-inkling-2-mini-q8_0.gguf: file ends in the middle of the header",
                        "read the log"});
    return s;
}

// Another program holds the configured port; 8663 is the next one nobody holds
UiState busy_port(const World& w) {
    UiState s = w.down("connection refused");
    for (Check& c : s.checks)
        if (c.name == "port")
            c = {"port", false, "8662 busy", "another program holds port 8662: tona config set port 8663"};
    s.free_port = 8663;
    return s;
}

// A failed start with the message of a real model file, at the sizes where the choices must stay on the screen
std::vector<Screen> failed_start_screens() {
    return {
        {"start/down-failed-start-long",
         [](const World& w) { return long_failed_start(w); },
         true,
         {"The last start failed: …/dspark-inkling-2-mini-q8_0.gguf", "Try again"}},
        {"start/down-failed-start-deep",
         [](const World& w) { return deep_failed_start(w); },
         true,
         {"The last start failed: …/dspark-inkling-2-mini-q8_0.gguf", "Try again"}},
        {"start/down-failed-start-long-log",
         [](const World& w) {
             UiState s = long_failed_start(w);
             press(s, kDown);
             UiState log = with_log(s);
             log.log_source = "/home/user/.local/state/tona/server.log";
             log.log = {"Tona (tona-server) on http://127.0.0.1:8662 (loading ...)", kLongFailure};
             return log;
         }},
    };
}

// The down page with another program on the port, and after a server that was not stopped
std::vector<Screen> down_port_screens() {
    return {
        {"start/down-port-busy",
         [](const World& w) { return busy_port(w); },
         true,
         {"8662 busy", "instead (changes tona.conf)"}},
        {"start/down-failed-start-port-busy",
         [](const World& w) {
             UiState s = busy_port(w);
             s.checks.push_back({"last_start", false, "Error: cannot listen on 127.0.0.1:8662", "read the log"});
             return s;
         },
         true,
         {"The last start failed: cannot listen on 127.0.0.1:8662", "Try again", "instead (changes tona.conf)"}},
        {"start/down-ended",
         [](const World& w) {
             UiState s = w.down("connection refused");
             s.ended_without_stop = true;
             return s;
         },
         true,
         {"The server ended later without a stop"}},
    };
}

std::vector<Screen> down_screens() {
    return {
        {"start/down",
         [](const World& w) { return w.down("connection refused"); },
         true,
         {"cannot be reached", "connection refused"}},
        {"start/down-no-checks",
         [](const World& w) {
             UiState s = w.down("");
             s.checks.clear();
             return s;
         }},
        {"start/down-failed-start",
         [](const World& w) { return failed_start(w); },
         true,
         {"The last start failed: DFlash: target_layers entry out of range", "Try again"}},
        {"start/down-failed-start-log",
         [](const World& w) {
             UiState s = failed_start(w);
             press(s, kDown);
             UiState log = with_log(s);
             log.log_source = "~/.local/state/tona/server.log";
             log.log = {"loading model", "Error: DFlash: target_layers entry out of range"};
             return log;
         }},
        {"start/down-retry",
         [](const World& w) {
             UiState s = w.down("");
             press(s, kDown);
             return s;
         }},
        {"start/down-log",
         [](const World& w) {
             UiState s = w.down("");
             press(s, "jj");
             return with_log(s);
         }},
        {"start/remote-busy",
         [](const World& w) {
             UiState s = w.running();
             s.local = false;
             return s;
         }},
        {"start/remote-message",
         [](const World& w) {
             UiState s = w.running();
             s.local = false;
             press(s, "r");
             return s;
         }},
        {"start/remote-down",
         [](const World& w) {
             UiState s = w.down("connection refused");
             s.local = false;
             return s;
         },
         true,
         {"cannot be reached"}},
        {"start/too-small",
         [](const World& w) {
             UiState s = w.running();
             return s;
         },
         false,
         {},
         79,
         23},
    };
}

}  // namespace

std::vector<Screen> start_screens() {
    std::vector<Screen> out = {
        {"start/first-start", [](const World& w) { return w.empty(); }},
        {"start/first-start-partial",
         [](const World& w) {
             UiState s = w.empty();
             if (const ModelCard* rec = recommended_card(s))
                 for (install::ModelInfo& m : s.catalog)
                     if (m.id == rec->id && m.kind == "model") m.partial_bytes = 12'400'000'000;
             return s;
         }},
        {"start/first-start-download",
         [](const World& w) {
             UiState s = w.empty();
             press(s, kDown);
             return s;
         }},
    };
    for (auto part : {running_screens(), update_screens(), down_screens(), down_port_screens(), failed_start_screens()})
        for (Screen& screen : part) out.push_back(std::move(screen));
    return out;
}

}  // namespace tona::walk
