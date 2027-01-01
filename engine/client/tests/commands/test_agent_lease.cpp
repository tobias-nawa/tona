// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for coding-agent PID leases and stopping `tona-server` when the native `tona app` window closes.
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>

#include "client/agents/agent_lease.h"
#include "client/commands/app_cmd.h"
#include "client/tests/client_testkit.h"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;

namespace {

void touch_file(const fs::path& p, const std::string& content = "stub") {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << content;
}

void test_parse_lease_pid() {
    EXPECT(parse_lease_pid("1").value_or(-1) == 1);
    EXPECT(parse_lease_pid("123456").value_or(-1) == 123456);
    EXPECT(parse_lease_pid("2147483647").value_or(-1) == 2147483647);

    EXPECT(!parse_lease_pid("").has_value());
    EXPECT(!parse_lease_pid("0").has_value());
    EXPECT(!parse_lease_pid("0123").has_value());
    EXPECT(!parse_lease_pid("-1").has_value());
    EXPECT(!parse_lease_pid("+42").has_value());
    EXPECT(!parse_lease_pid("12abc").has_value());
    EXPECT(!parse_lease_pid("2147483648").has_value());
    EXPECT(!parse_lease_pid("99999999999").has_value());
}

int64_t find_dead_pid() {
#ifndef _WIN32
    const pid_t child = ::fork();
    if (child == 0) ::_exit(0);
    if (child > 0) {
        int status = 0;
        (void)::waitpid(child, &status, 0);
        return static_cast<int64_t>(child);
    }
#endif
    return 2147483000;
}

void test_agent_lease_lifecycle_and_pruning() {
    TempDir dir("agent-lease");
    const std::string state_dir = dir.path().string();

    EXPECT(!has_live_coding_agent(""));
    EXPECT(!has_live_coding_agent(state_dir));

    // Empty state_dir lease is a safe no-op
    {
        const AgentLease empty_lease("");
        EXPECT(!empty_lease.active());
    }

    // Active lease is detected and cleaned up on destruction (including across moves)
    fs::path marker;
    {
        AgentLease lease(state_dir);
        EXPECT(lease.active());
        marker = lease.path();
        EXPECT(fs::is_regular_file(marker));
        EXPECT(has_live_coding_agent(state_dir));

        AgentLease moved(std::move(lease));
        EXPECT(moved.active() && moved.path() == marker);
        EXPECT(fs::is_regular_file(marker));
        EXPECT(has_live_coding_agent(state_dir));
    }
    EXPECT(!fs::exists(marker));
    EXPECT(!has_live_coding_agent(state_dir));

    // Dead PID markers are pruned automatically; non-PID files are ignored and untouched
    const int64_t dead_pid = find_dead_pid();
    const fs::path stale = dir.path() / "active-agents" / std::to_string(dead_pid);
    const fs::path noise = dir.path() / "active-agents" / "notes.txt";
    touch_file(stale, "");
    touch_file(noise, "keep");
    EXPECT(fs::exists(stale) && fs::exists(noise));
    EXPECT(!has_live_coding_agent(state_dir));
    EXPECT(!fs::exists(stale));
    EXPECT(fs::exists(noise));

    // Stale PID is pruned even while a live agent holds a lease
    touch_file(stale, "");
    {
        const AgentLease live(state_dir);
        EXPECT(has_live_coding_agent(state_dir));
        EXPECT(!fs::exists(stale));
        EXPECT(fs::exists(live.path()));
    }
    EXPECT(!has_live_coding_agent(state_dir));
}

void test_should_stop_server_on_app_close_matrix() {
    ServerView idle;
    idle.up = true;
    idle.ready = true;

    // Idle server, no live agent: stops unless policy is "keep"
    EXPECT(should_stop_server_on_app_close("ask", false, idle));
    EXPECT(should_stop_server_on_app_close("stop", false, idle));
    EXPECT(should_stop_server_on_app_close("", false, idle));
    EXPECT(!should_stop_server_on_app_close("keep", false, idle));

    // Unloaded server that is still up also stops when idle and no agent
    ServerView unloaded;
    unloaded.up = true;
    unloaded.unloaded = true;
    EXPECT(should_stop_server_on_app_close("ask", false, unloaded));

    // Live coding agent keeps server running regardless of close policy
    EXPECT(!should_stop_server_on_app_close("ask", true, idle));
    EXPECT(!should_stop_server_on_app_close("stop", true, idle));
    EXPECT(!should_stop_server_on_app_close("keep", true, idle));

    // Server already down or silent (unresponsive/busy) -> never stop
    ServerView down;
    down.up = false;
    EXPECT(!should_stop_server_on_app_close("ask", false, down));
    down.silent = true;
    EXPECT(!should_stop_server_on_app_close("ask", false, down));

    // Active decoding request -> keep running
    ServerView decoding = idle;
    Conversation decode_conv;
    decode_conv.agent = "api";
    decode_conv.state = "decode";
    decoding.running.push_back(decode_conv);
    EXPECT(!should_stop_server_on_app_close("ask", false, decoding));
    EXPECT(!should_stop_server_on_app_close("stop", false, decoding));

    // Active prefill or waiting request -> keep running
    ServerView waiting = idle;
    Conversation wait_conv;
    wait_conv.agent = "api";
    wait_conv.state = "waiting";
    waiting.running.push_back(wait_conv);
    EXPECT(!should_stop_server_on_app_close("ask", false, waiting));

    // Queued request -> keep running
    ServerView queued = idle;
    queued.queue = 1;
    EXPECT(!should_stop_server_on_app_close("ask", false, queued));
}

#ifndef _WIN32
void test_app_cmd_native_close_callback() {
    TempDir dir("app-cmd-close-cb");
    const fs::path bin_dir = dir.path() / "bin";
    const fs::path self_exe = bin_dir / "tona";
    const fs::path app_exe = bin_dir / "tona-app";
    const fs::path term_file = dir.path() / "term.log";
    touch_file(app_exe,
               "#!/bin/sh\n"
               "trap 'echo term > \"" +
                   term_file.string() +
                   "\"; exit 0' TERM\n"
                   "echo 'Sign in: http://127.0.0.1:8668/#token=deadbeef'\n"
                   "while :; do sleep 0.05 >/dev/null 2>&1; done\n");
    fs::permissions(app_exe, fs::perms::owner_all);

    const Env env = Env::for_release(dir.path().string());
    int close_calls = 0;
    bool app_stopped_before_cb = false;
    AppRuntime rt;
    rt.display = window::DisplayEnv{.is_linux = true, .has_display = true};
    rt.open_window = [](const window::Spec&, std::string&) { return window::Result::Closed; };
    rt.on_window_closed = [&](const Env& cb_env) {
        close_calls++;
        app_stopped_before_cb = fs::exists(term_file);
        EXPECT(cb_env.state_dir == env.state_dir);
    };

    std::ostringstream err;
    EXPECT(run_app_command_with(env, {}, err, self_exe, rt) == 0);
    EXPECT(close_calls == 1 && app_stopped_before_cb);

    // Result::Failed must NOT trigger on_window_closed
    close_calls = 0;
    rt.open_window = [](const window::Spec&, std::string& reason) {
        reason = "simulated failure";
        return window::Result::Failed;
    };
    EXPECT(run_app_command_with(env, {}, err, self_exe, rt) == 1);
    EXPECT(close_calls == 0);

    // Result::Unavailable (fallback to browser exiting 0) must NOT trigger on_window_closed
    touch_file(app_exe, "#!/bin/sh\necho 'Sign in: http://127.0.0.1:8668/#token=cafebabe'\nexit 0\n");
    fs::permissions(app_exe, fs::perms::owner_all);
    close_calls = 0;
    rt.open_window = [](const window::Spec&, std::string& reason) {
        reason = "missing webkit";
        return window::Result::Unavailable;
    };
    rt.open_browser = [](const std::string&) { return true; };
    EXPECT(run_app_command_with(env, {}, err, self_exe, rt) == 0);
    EXPECT(close_calls == 0);

    // Non-native flags (--no-open, --server-only, --browser) must NOT trigger on_window_closed
    touch_file(app_exe, "#!/bin/sh\nexit 0\n");
    fs::permissions(app_exe, fs::perms::owner_all);
    rt.open_window = [](const window::Spec&, std::string&) { return window::Result::Closed; };
    for (const char* flag : {"--no-open", "--server-only", "--browser"}) {
        close_calls = 0;
        EXPECT(run_app_command_with(env, {flag}, err, self_exe, rt) == 0);
        EXPECT(close_calls == 0);
    }
}
#endif

}  // namespace

int main() {
    return run("agent_lease", [] {
        test_parse_lease_pid();
        test_agent_lease_lifecycle_and_pruning();
        test_should_stop_server_on_app_close_matrix();
#ifndef _WIN32
        test_app_cmd_native_close_callback();
#endif
    });
}
