// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The screens of a server or a release page that misbehaves, reached through the fake server: the real poller and the
// real updater read it, nothing is typed into the state by hand
#include "client/control.h"
#include "client/tests/walk/walk_faults.h"
#include "client/tests/walk/walk_screens.h"

namespace tona::walk {

using namespace tona::client;

namespace {

Screen server_fault(Fault fault, std::vector<std::string> what) {
    return {std::string("faults/server-") + name_of(fault),
            [fault](const World& w) {
                UiState s = w.down("");
                poll_fault(s, fault, w.status("status-decode.json").dump());
                return s;
            },
            true, std::move(what)};
}

// The checks of `tona doctor` for an install whose model file is gone: the facts of a release install on a 64 GB PC
// (a fixed machine, so the screen is the same everywhere), run through the real checks
std::vector<Check> checks_without_model(const World& w) {
    Facts f;
    f.release = true, f.server_binary = "~/.local/share/tona/current/bin/tona-server", f.server_binary_exists = true;
    f.model_id = w.loaded_id, f.drafter_id = "mtp-q8_0", f.model_present = false, f.drafter_present = true;
    f.key_path = "~/.config/tona/api-key", f.key_needed = f.key_exists = true;
    f.port = 8662, f.port_state = PortState::Free, f.unit_state = "inactive";
    f.ram_total_gb = 64, f.vram_total_gb = 16, f.ram_limit_gb = 48, f.vram_limit_gb = 14;
    return run_checks(f);
}

}  // namespace

std::vector<Screen> fault_screens() {
    return {
        server_fault(Fault::Down, {"cannot be reached"}),
        server_fault(Fault::Slow, {"cannot be reached"}),
        server_fault(Fault::Http500, {"500"}),
        server_fault(Fault::BadJson, {"cannot be reached"}),
        server_fault(Fault::NotObject, {"cannot be reached"}),
        server_fault(Fault::TooBig, {"cannot be reached"}),
        {"faults/model-file-missing",
         [](const World& w) {
             UiState s = w.down("");
             s.checks = checks_without_model(w);
             return s;
         },
         true,
         {"missing", "tona models"}},
        {"faults/model-unknown",
         [](const World& w) {
             UiState s = w.running();
             nlohmann::json d = w.status("status-decode.json");
             d["config"]["model"] = "Vendor-Unknown-Model-Q4_K_M-00001-of-00002.gguf";
             s.server = parse_status(d, true, "");
             s.loaded_id = model_id_of_file(s.catalog, s.server.model_file);
             return s;
         }},
        {"faults/update-404",
         [](const World& w) {
             UiState s = w.running("status-idle.json");
             check_update_fault(s, 404);
             return s;
         },
         true,
         {"No update information found."}},
    };
}

}  // namespace tona::walk
