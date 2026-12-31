// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona doctor: what is wrong, with the fix for each line. `gather_facts` looks at the machine, `run_checks` is a pure
// function of the facts (unit-tested); the screen "server not running" shows the same lines.
#pragma once

#include <string>
#include <vector>

#include "client/env.h"
#include "core/module.h"
#include "core/plan.h"
#include "core/service/port.h"

namespace tona::client {

using install::PortState;  // core/port.h: the setup asks the same question

struct Facts {
    // Ordered by size (clang-analyzer padding check): doubles, strings, then the small fields
    double ram_total_gb = 0, vram_total_gb = 0;  // RAM: the size on the box; graphics memory: as the card reports it
    double vram_shown_gb = 0;  // the card's size on the box, for the line of the check (the limits stay in reported GB)
    double ram_limit_gb = 0, vram_limit_gb = 0;  // from the settings, 0 = unset
    double vram_free_gb = 0;                     // free on the card now, 0 = unknown or the server of ours holds it
    std::vector<std::string> bad_values;         // hand-edited numbers of the settings file that are not taken
    std::string server_binary;
    std::string toolchain_path;
    std::string model_id, drafter_id;
    std::string profile_path;
    std::string unit_state;          // "active", "inactive", "failed", "" (no systemd)
    std::string key_path;            // where the key file is, as the user reads it
    std::string last_error;          // the log ends in this "Error ..." line: the last start failed; "" otherwise
    int agents = 0, agents_max = 0;  // parallel agents set, and what the backend allows (0: no module)
    int ctx = 0, ctx_fit = 0;        // context per agent set, and the largest the RAM limit holds for these agents
    bool ctx_auto = true;
    int port = tona::kDefaultPort;
    int running_port = 0;  // a server that still runs on the port from before a saved port change; 0: none
    PortState port_state = PortState::Free;
    bool release = false;
    bool server_binary_exists = false;
    bool toolchain_needed = false, toolchain_exists = false;
    bool model_present = false, drafter_present = false;
    // files of the model are there but do not check out (a cut download, a damaged file): not "missing"
    bool model_damaged = false, drafter_damaged = false;
    // the files are there but this user cannot read them (permissions): named so, not "missing"
    bool model_unreadable = false, drafter_unreadable = false;
    bool models_installed = false;  // some model is installed, whatever the settings name
    bool profile_needed = false, profile_exists = false;
    // no service manager on this platform: the server is a process of the user (macOS, Windows)
    bool background = false;
    bool unified_memory = false;
    bool key_needed = false, key_exists = false;
    bool windows = false;
};

struct Check {
    std::string name;    // "binaries", "models", ...
    bool ok = true;      // false = warn
    std::string detail;  // what was found
    std::string fix;     // what to do (only when not ok)
};

// The ROCm toolchain in work/ belongs to the HIP backend only: a source install on another backend (CUDA, Metal) or on
// a machine without a module has none to check
bool toolchain_needed(bool release, const install::Module* module);

Facts gather_facts(const Env& env, const install::Settings& s);
void apply_hw_facts(const install::Hardware& h, Facts& f);
// Parallel agents, context and free graphics memory against the backend's limits and the card as it is now
void apply_plan_facts(const install::Hardware& h, const install::Settings& s, Facts& f);
std::vector<Check> run_checks(const Facts& f);
using install::probe_port;

}  // namespace tona::client
