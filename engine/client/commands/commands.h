// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The commands without a screen: tona status | models | use | config | doctor. Plain text when nothing else is asked,
// --json for data; the exit codes are fixed (below). They work over SSH and in scripts and share the logic of the
// screens: the same ServerView, offer, settings table and checks.
#pragma once

#include <functional>
#include <iosfwd>
#include <span>
#include <string>
#include <vector>

#include "client/commands/doctor.h"
#include "client/control.h"
#include "client/offer.h"
#include "client/reach.h"
#include "client/settings.h"
#include "client/views/server_view.h"
#include "core/flow.h"

namespace tona::client {

// Exit codes, documented in docs/use/client.md
enum ExitCode {
    kExitOk = 0,
    kExitFailed = 1,        // the action failed (message on stderr)
    kExitUsage = 2,         // unknown command, option or value
    kExitServerDown = 3,    // status: the server does not answer
    kExitNeedsConfirm = 4,  // use: conversations are running and neither --yes nor an answer was given
    kExitWarnings = 5       // doctor: at least one check is not ok
};

// What the commands need from the outside; tests replace each part
struct Services {
    Control* control = nullptr;
    std::function<ServerView()> status;                                  // GET /status once
    std::function<std::vector<Check>(const install::Settings&)> doctor;  // facts and checks
    // tona doctor --answers: five questions to the loaded model, a verdict each; empty in tests that do not ask
    std::function<std::vector<Check>()> answers;
    std::function<Offer()> offer;  // the offer, with the installed flags in the catalog
    std::function<std::vector<install::ModelInfo>()> catalog;
    // The error line the last start left in the server log; empty when none or when the log ends otherwise
    std::function<std::string()> start_error;
    // Memory of this machine as the setup lists judge it; empty: every model counts as fitting
    std::function<install::HwBudget()> budget;
    std::function<void(install::Settings&)> resolve;  // the context of "auto"; empty: this machine's backend module
    // Live in-process switch via POST /admin/switch; empty in tests that exercise restart fallback directly
    std::function<LiveSwitchResult(const std::string&)> live_switch;
};

struct Io {
    std::ostream* out = nullptr;
    std::ostream* err = nullptr;
    // Asks a yes/no question; empty function = no terminal to ask on
    std::function<bool(const std::string&)> ask;
    // True when stderr is an interactive terminal (enables the one-line cached update notice)
    bool err_tty = false;
    // The running version for the update notice; empty = from the program path, then the build version (tests set it
    // because a release-configured test binary carries a build version of its own)
    std::string running_version{};
};

// args without the program name ("status", "--json", ...). Returns an ExitCode.
int run_command(const std::vector<std::string>& args, const Env& env, Services& svc, Io& io);

// The words that run_command knows ("status", "models", "use", "config", "doctor", "help", ...)
std::span<const char* const> command_words();
bool is_command(const std::string& word);

// The words of the lifecycle commands (start, stop, restart, autostart, update, uninstall)
std::span<const char* const> lifecycle_words();
bool is_lifecycle(const std::string& word);

// Every word the program dispatches on: commands, lifecycle commands, agents, app, backup, setup. Each needs a row in
// help.cpp, or `tona WORD` answers "unknown command" (tests/test_client_help.cpp walks this list).
std::vector<std::string> dispatch_words();

// The real services of this machine
Services system_services(const Env& env, Control& control);

// GET /status of a server once; `up` false when it does not answer. A refused connection leaves `error` empty ("not
// running"); a connection that is accepted and not answered within `read_s` seconds sets `silent` and says so in
// `error`
ServerView fetch_server_view(const std::string& url, const std::string& api_key = "", int read_s = 2);

// The same, but a server that accepts and does not answer is waited for: up to `max_s` seconds in windows of
// `window_s`, with `say` called once with the line that tells what is waited for. Ends with `silent` and the busy
// message when no answer came, so "not running" is only ever said for a refused connection.
ServerView fetch_server_view_waiting(const std::string& url, const std::string& api_key, int max_s, int window_s,
                                     const std::function<void(const std::string&)>& say);

// Exit code of a request without an answer: a server that accepts and stays silent is busy (failed), nothing listening
// is down (kExitServerDown)
inline int exit_for_no_answer(const httplib::Result& res, int port = 0) {
    return reach_of(res, port) == Reach::Silent ? kExitFailed : kExitServerDown;
}

// The usage text
std::string usage_text();

}  // namespace tona::client
