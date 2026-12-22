// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Small helpers shared by the HTTP routes and the engine thread
#pragma once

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

// Waits until the prefill is done. ping() every 5 s: clients give up after 300 s without bytes and resend the request
// (Claude Code, Codex, OpenCode; research/07-harnesses.md). If ping returns false the client is gone: mark the job
// cancelled; the prefill still runs to the end and leaves its checkpoint behind.
bool wait_started(Job& j, const std::function<bool()>& ping);

// Installs SIGINT/SIGTERM (POSIX self-pipe) or SetConsoleCtrlHandler and the stop event of the supervisor (Windows) and
// invokes on_stop() from a watcher thread so HTTP shutdown and RAII teardown run cleanly without blocking inside a
// signal handler.
class SignalStopGuard {
public:
    explicit SignalStopGuard(std::function<void()> on_stop);
    ~SignalStopGuard();
    SignalStopGuard(const SignalStopGuard&) = delete;
    SignalStopGuard& operator=(const SignalStopGuard&) = delete;

private:
    std::function<void()> on_stop_;
    std::thread watcher_;
#ifdef _WIN32
    void* event_ = nullptr;
#else
    int pipe_fd_[2] = {-1, -1};
#endif
};

}  // namespace tona::server
