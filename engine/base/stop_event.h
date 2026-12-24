// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Windows only: how `tona stop` and the updater ask the server to stop before they end it. Windows has no SIGTERM for
// a process without a console, and the server runs without one. The supervisor of `tona start --foreground` creates a
// named manual-reset event `Local\TonaStop-<its pid>` and gives that name to the server in TONA_STOP_EVENT; whoever
// sets the event asks both to stop. The name is in the session namespace of the user and the event has the default
// security of its creator, so another user of the PC can neither open nor set it.
#pragma once

namespace tona::base {

// How long the supervisor lets the server finish after a stop request before it ends it, and how long whoever asked
// the supervisor waits for it: the second is longer, so the asker sees the supervisor go and does not end it while it
// still waits for the server. `tona stop` and the updater wait 30 s in all (background.cpp, script_service.h).
inline constexpr int kServerStopGraceMs = 20000;
inline constexpr int kServerKillWaitMs = 5000;  // after the grace the supervisor ends the server and waits this long
inline constexpr int kAskedStopWaitMs = kServerStopGraceMs + kServerKillWaitMs;

// The one source of the time a stop may take: the supervisor's grace above, the `TimeoutStopSec` of the systemd unit
// and the `ExitTimeOut` of the launchd agent (installer/core/unit.cpp, autostart.cpp), which are the grace plus the
// wait after it, in seconds. The server spends a sixth of its grace on the rest of the teardown (VRAM, threads) and the
// other five sixths on saving its conversations (server/cache/stop_save.h).
inline constexpr int kServiceStopTimeoutS = kAskedStopWaitMs / 1000;
inline constexpr double kSaveShareOfGrace = 5.0 / 6.0;
inline constexpr double stop_save_budget_s(double grace_ms = kServerStopGraceMs) {
    return grace_ms / 1000.0 * kSaveShareOfGrace;
}

}  // namespace tona::base

#ifdef _WIN32
#include <windows.h>

#include <cstdlib>
#include <string>

namespace tona::base {

inline constexpr const char* kStopEventEnv = "TONA_STOP_EVENT";
inline constexpr const wchar_t* kStopEventPrefix = L"Local\\TonaStop-";

inline std::wstring stop_event_name(unsigned long pid) { return kStopEventPrefix + std::to_wstring(pid); }

// The supervisor: creates the event of its own pid (not set)
inline HANDLE create_stop_event(unsigned long pid) {
    return CreateEventW(nullptr, TRUE, FALSE, stop_event_name(pid).c_str());
}

// `tona stop` and the updater: sets the event of the supervisor `pid`; false when there is none (an older server, or a
// process that is no supervisor), and the caller ends the process as before
inline bool request_stop(unsigned long pid) {
    HANDLE ev = OpenEventW(EVENT_MODIFY_STATE, FALSE, stop_event_name(pid).c_str());
    if (!ev) return false;
    const bool ok = SetEvent(ev) != FALSE;
    CloseHandle(ev);
    return ok;
}

// The server: opens the event named by TONA_STOP_EVENT, nullptr when the variable is not set or names anything but a
// stop event of this scheme
inline HANDLE open_stop_event_from_env() {
    const char* name = std::getenv(kStopEventEnv);
    if (!name) return nullptr;
    const std::string n = name;
    const std::string prefix = "Local\\TonaStop-";
    if (n.size() <= prefix.size() || n.compare(0, prefix.size(), prefix) != 0 ||
        n.find_first_not_of("0123456789", prefix.size()) != std::string::npos)
        return nullptr;
    return OpenEventW(SYNCHRONIZE, FALSE, std::wstring(n.begin(), n.end()).c_str());
}

}  // namespace tona::base
#endif
