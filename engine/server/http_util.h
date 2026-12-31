// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Small helpers shared by the HTTP routes and the engine thread
#pragma once

#include <chrono>
#include <functional>
#include <string>
#include <string_view>
#include <thread>

#include "base/utf8_sanitize.h"
#include "models/chat/chat.h"
#include "server/job.h"

namespace tona::server {

// SSE comment keepalive emitted while a stream is parked (prevents agent read timeouts without altering output)
inline constexpr std::string_view kParkedSse = ": parked\n\n";

// Neutral fallback when GGUF metadata omits general.name or before a model loads
inline constexpr const char* kDefaultModelId = "local-model";
inline constexpr const char* kDefaultModelDisplayName = "Local model (tona)";
// Id and display name of the Coder: clients (tona, harness configs) address it by this id, so it never changes
inline constexpr const char* kModelName = "qwen3.8-flash-next-coder";
inline constexpr const char* kCoderGgufName = "Qwen3.8-Flash-Next GSQ-RCO Coder";

struct ModelIdentity {
    std::string id, display_name;
};
// The names the API reports for a model whose GGUF says general.name = gguf_name. The Coder keeps its fixed id; a
// file without a name uses kDefaultModelId / kDefaultModelDisplayName; any other model gets a lowercase slug id and
// "<name> (local)" as display name.
ModelIdentity identity_of(const std::string& gguf_name);
// Set once while the model loads, before the routes answer; read by every response that names the model
void set_model_identity(ModelIdentity id);
std::string model_id();
std::string model_display_name();

std::string rand_id(const char* prefix);
// Wall-clock time for the log (HH:MM:SS), to line up with scripts/gpu-watch.sh
std::string hms();
// TONA_DUMP_DIR: writes each incoming request body to a timestamped JSON file for replay and analysis
void dump_request(const httplib::Request& req);
// One server-sent event; an empty event name gives a bare data line
std::string sse(const std::string& event, const json& data);
json anthropic_error(const std::string& type, const std::string& msg);

// Output of a job piece by piece until it is done; on_piece(text) returning false cancels.
// alive: is the client still there? Asked every 0.5 s at most, also when nothing is emitted (without streaming, or
// while the parser holds back a long tool call): otherwise the engine keeps computing for minutes after ESC.
// on_parked: optional keepalive emitted while live_state == 3 (parked); returning false cancels.
void drain(Job& j, const std::function<bool(const std::string&)>& on_piece, const std::function<bool()>& alive,
           const std::function<bool()>& on_parked = {});

// How long a client may be gone before the engine notices (drain and wait_started probe the connection this often) and
// how often a stream that has not started sends its keepalive: clients give up after 300 s without bytes and resend the
// request (Claude Code, Codex, OpenCode; research/07-harnesses.md)
inline constexpr std::chrono::milliseconds kAliveCheckInterval{500};
inline constexpr std::chrono::milliseconds kStreamPingInterval{5000};

// Waits until the prefill is done. alive() every kAliveCheckInterval without sending a byte
// (httplib's is_connection_closed peeks at the socket and never reads a pipelined request away), ping() every
// kStreamPingInterval. If either says the client is gone: mark the job cancelled so that the prefill stops at its next
// chunk boundary. Neither is called once the job has started.
// The probe of a connection for wait_started: a copy of the request's own function (it holds the socket by value), so
// it also works in a content provider that runs after the handler returned
std::function<bool()> client_alive(const httplib::Request& req);
bool wait_started(Job& j, const std::function<bool()>& ping, const std::function<bool()>& alive,
                  std::chrono::milliseconds check = kAliveCheckInterval,
                  std::chrono::milliseconds ping_every = kStreamPingInterval);

// Installs SIGINT/SIGTERM (POSIX self-pipe) or SetConsoleCtrlHandler and the stop event of the supervisor (Windows) and
// invokes on_stop() from a watcher thread so HTTP shutdown and RAII teardown run cleanly without blocking inside a
// signal handler.
// A second signal while the first one is handled calls `on_second` (the stop is to end at once).
// The seconds a stop may spend saving: the share of the grace of base/stop_event.h; at the end of a Windows session
// (logoff, shutdown, closed console) the time the system gives a process, from its own setting
double stop_budget_s();

class SignalStopGuard {
public:
    explicit SignalStopGuard(std::function<void()> on_stop, std::function<void()> on_second = {});
    ~SignalStopGuard();
    SignalStopGuard(const SignalStopGuard&) = delete;
    SignalStopGuard& operator=(const SignalStopGuard&) = delete;

private:
    std::function<void()> on_stop_, on_second_;
    std::thread watcher_;
#ifdef _WIN32
    void* event_ = nullptr;
#else
    int pipe_fd_[2] = {-1, -1};
#endif
};

}  // namespace tona::server
