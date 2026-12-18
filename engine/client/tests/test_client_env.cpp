// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for TONA_PORT validation across environment variables and tona.conf.
#ifndef _WIN32
#include <unistd.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "client/commands/service_cmd.h"
#include "client/control.h"
#include "client/env.h"
#include "client/tests/client_testkit.h"
#include "core/sys.h"
#include "testing/test_support.h"
#include "third_party/nlohmann/json.hpp"

using namespace tona::client;
using namespace tona::test;
namespace fs = std::filesystem;

namespace {

class ScopedEnvVar {
public:
    ScopedEnvVar(const char* name, const char* value) : name_(name) {
        if (const char* old = std::getenv(name_)) old_ = old;
        apply(name_, value);
    }

    ~ScopedEnvVar() { apply(name_, old_ ? old_->c_str() : nullptr); }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

private:
    static void apply(const char* name, const char* value) {
        if (value != nullptr)
            set_env(name, value);
        else
            unset_env(name);
    }

    const char* name_;
    std::optional<std::string> old_;
};

class ScopedPortEnv {
public:
    explicit ScopedPortEnv(const char* value) : guard_("TONA_PORT", value) {}

private:
    ScopedEnvVar guard_;
};

#ifndef _WIN32
class StderrCapture {
public:
    explicit StderrCapture(fs::path file) : file_(std::move(file)) {
        std::fflush(stderr);
        saved_fd_ = ::dup(::fileno(stderr));
        if (FILE* tmp = std::fopen(file_.string().c_str(), "wb")) {
            ::dup2(::fileno(tmp), ::fileno(stderr));
            std::fclose(tmp);
        }
    }

    ~StderrCapture() { finish(); }

    StderrCapture(const StderrCapture&) = delete;
    StderrCapture& operator=(const StderrCapture&) = delete;

    std::string finish() {
        if (saved_fd_ >= 0) {
            std::fflush(stderr);
            ::dup2(saved_fd_, ::fileno(stderr));
            ::close(saved_fd_);
            saved_fd_ = -1;
        }
        return read_text(file_.string());
    }

private:
    fs::path file_;
    int saved_fd_ = -1;
};
#endif

void write_conf(const fs::path& repo, const std::string& content) {
    fs::create_directories(repo / "work");
    std::ofstream(repo / "work" / "tona.conf") << content;
}

void test_valid_ports_env_and_conf() {
    TempDir dir("client-env-valid");
    const fs::path repo = dir.path() / "repo";
    fs::create_directories(repo / "work");

    // Default port when neither env nor conf sets TONA_PORT
    {
        const ScopedPortEnv guard(nullptr);
        EXPECT(Env::for_checkout(repo.string()).port == tona::kDefaultPort);
    }

    // Valid TONA_PORT in tona.conf including lower and upper bounds
    for (const int port : {1, 8665, 65535}) {
        write_conf(repo, "TONA_PORT=" + std::to_string(port) + "\n");
        const ScopedPortEnv guard(nullptr);
        EXPECT(Env::for_checkout(repo.string()).port == port);
    }

    // Empty env var is treated as unset and falls back to tona.conf silently
    write_conf(repo, "TONA_PORT=8671\n");
    {
        const ScopedPortEnv guard("");
        EXPECT(Env::for_checkout(repo.string()).port == 8671);
    }

    // Valid env TONA_PORT wins over tona.conf
    for (const int port : {1, 8672, 65535}) {
        const std::string text = std::to_string(port);
        const ScopedPortEnv guard(text.c_str());
        EXPECT(Env::for_checkout(repo.string()).port == port);
    }
}

void test_invalid_conf_falls_back_to_default() {
    TempDir dir("client-env-bad-conf");
    const fs::path repo = dir.path() / "repo";
    const ScopedPortEnv guard(nullptr);

    for (const char* bad : {"", "abc", "8662abc", "0", "-1", "65536", "99999999999999999999", "+8662", " 8662"}) {
        write_conf(repo, std::string("TONA_PORT=") + bad + "\n");
        EXPECT(Env::for_checkout(repo.string()).port == tona::kDefaultPort);
    }
}

void test_invalid_env_warns_and_falls_back() {
    TempDir dir("client-env-bad-env");
    const fs::path repo = dir.path() / "repo";
    write_conf(repo, "TONA_PORT=8675\n");

    const char* bad_values[] = {"abc", "8662abc", "0", "-1", "65536", "99999999999999999999", "+8662", "8662 "};
    for (const char* bad : bad_values) {
        const ScopedPortEnv guard(bad);
#ifndef _WIN32
        StderrCapture cap(dir.path() / "err.log");
#endif
        const Env env = Env::for_checkout(repo.string());
#ifndef _WIN32
        const std::string err = cap.finish();
        EXPECT(has(err, "TONA_PORT:") && has(err, bad) && has(err, "8675"));
#endif
        EXPECT(env.port == 8675);
    }

    // Invalid env with invalid tona.conf falls back to kDefaultPort and warns with 8662
    write_conf(repo, "TONA_PORT=65536\n");
    {
        const ScopedPortEnv guard("abc");
#ifndef _WIN32
        StderrCapture cap(dir.path() / "err-default.log");
#endif
        const Env env = Env::for_checkout(repo.string());
#ifndef _WIN32
        const std::string err = cap.finish();
        EXPECT(has(err, "TONA_PORT:") && has(err, "\"abc\"") && has(err, std::to_string(tona::kDefaultPort)));
#endif
        EXPECT(env.port == tona::kDefaultPort);
    }
}

void test_checkout_commands_and_argv_quoting() {
    const ScopedEnvVar no_custom_start("TONA_START_CMD", nullptr);
    const std::string win_repo = R"(C:\Users\A & B\tona|repo)";
    Env env = Env::for_checkout(win_repo);
    env.port = 8677;

    const std::string justfile = win_repo + "/justfile";
    const std::string start_cmd = env.start_command();
    const std::string stop_cmd = env.stop_command();
    EXPECT(start_cmd == std::format("just -f {} port=8677 start", tona::install::shell_arg(justfile)));
    EXPECT(stop_cmd == std::format("just -f {} port=8677 stop", tona::install::shell_arg(justfile)));
#ifdef _WIN32
    // Windows cmd.exe treats single quotes literally; checkout commands must double-quote instead.
    EXPECT(!start_cmd.contains('\'') && !stop_cmd.contains('\''));
    EXPECT(has(start_cmd, "\"" + justfile + "\"") && has(stop_cmd, "\"" + justfile + "\""));
#endif
    // Cross-platform check of the Windows cmd.exe and CreateProcessW quoting helpers with metacharacters.
    const std::string cmd_arg = tona::install::quote_cmd_arg(justfile);
    EXPECT(cmd_arg == "\"" + justfile + "\"" && !cmd_arg.contains('\''));

    // Direct argv builders pass paths verbatim with zero shell quoting or `cd ... &&` chains.
    const std::vector<std::string> start_argv = env.just_argv("start");
    const std::vector<std::string> stop_argv = env.just_argv("stop");
    EXPECT(start_argv == (std::vector<std::string>{"just", "-f", justfile, "port=8677", "start"}));
    EXPECT(stop_argv == (std::vector<std::string>{"just", "-f", justfile, "port=8677", "stop"}));
    const std::string win_just_cmdline = tona::install::join_win_cmdline(start_argv);
    EXPECT(!win_just_cmdline.contains('\'') && has(win_just_cmdline, "\"" + justfile + "\""));

    const std::vector<std::string> win_fetch = checkout_fetch_argv(win_repo, "coder-iq1_m", true);
    EXPECT(win_fetch == (std::vector<std::string>{"python", "-I", win_repo + "/tools/get_model.py", "coder-iq1_m"}));
    const std::string win_fetch_cmdline = tona::install::join_win_cmdline(win_fetch);
    EXPECT(!win_fetch_cmdline.contains('\'') && !has(win_fetch_cmdline, "python3") && !has(win_fetch_cmdline, "&&"));

    const std::vector<std::string> posix_fetch = checkout_fetch_argv("/tmp/a & b", "coder-iq1_m", false);
    EXPECT(posix_fetch == (std::vector<std::string>{"python3", "-I", "/tmp/a & b/tools/get_model.py", "coder-iq1_m"}));
}

// Checkout SystemControl::download must invoke tools/get_model.py directly via argv without a shell or cd, so spaces
// and `&` in the checkout path stay literal on both POSIX and Windows.
void test_checkout_fetch_direct_argv_with_metacharacters() {
    TempDir dir("client-env-fetch-meta");
    const fs::path repo = dir.path() / "repo with spaces & amp";
    fs::create_directories(repo / "work");
    fs::create_directories(repo / "tools");
    const fs::path marker = repo / "work" / "fetched.txt";
    std::ofstream(repo / "tools" / "get_model.py")
        << "import pathlib, sys\n"
        << "print('fetched-line')\n"
        << "pathlib.Path(" << nlohmann::json(marker.string()).dump() << ").write_text('\\n'.join(sys.argv[1:]))\n";

    Env env = Env::for_checkout(repo.string());
    std::vector<std::string> lines;
    const std::string err =
        system_control(env)->download("mini", "", [&](const std::string& l) { lines.push_back(l); });
    EXPECT(err.empty());
    EXPECT(read_text(marker.string()) == "mini");
    EXPECT(!lines.empty() && lines[0] == "fetched-line");
}

#ifndef _WIN32
// Checkout start/stop/restart (both run_service_command and SystemControl) invoke `just` directly without a shell, so
// spaces, `&`, `|`, and `'` in the checkout path are passed verbatim as a single argv entry.
void test_checkout_service_direct_argv_with_metacharacters() {
    TempDir dir("client-env-just-meta");
    const fs::path bin = dir.path() / "bin";
    const fs::path repo = dir.path() / "a & b | c'd";
    const fs::path args_log = dir.path() / "just-args.txt";
    fs::create_directories(bin);
    fs::create_directories(repo / "work");

    const fs::path fake_just = bin / "just";
    std::ofstream(fake_just) << "#!/bin/sh\nprintf '%s\\n' \"$@\" >> " << tona::install::quote(args_log.string())
                             << "\necho just-ok\n";
    fs::permissions(fake_just, fs::perms::owner_all);

    const char* old_path = std::getenv("PATH");
    const std::string new_path = bin.string() + ":" + (old_path ? old_path : "");
    const ScopedEnvVar path_guard("PATH", new_path.c_str());
    const ScopedEnvVar no_custom_start("TONA_START_CMD", nullptr);

    Env env = Env::for_checkout(repo.string());
    env.port = 8678;
    const std::string want_prefix = "-f\n" + repo.string() + "/justfile\nport=8678\n";
    auto reset_log = [&] {
        std::error_code ec;
        fs::remove(args_log, ec);
    };

    std::ostringstream out;
    reset_log();
    EXPECT(run_service_command(env, "start", out) == 0 && has(out.str(), "just-ok"));
    EXPECT(read_text(args_log.string()) == want_prefix + "start\n");

    reset_log();
    EXPECT(run_service_command(env, "stop", out) == 0);
    EXPECT(read_text(args_log.string()) == want_prefix + "stop\n");

    reset_log();
    EXPECT(run_service_command(env, "restart", out) == 0);
    EXPECT(read_text(args_log.string()) == want_prefix + "stop\n" + want_prefix + "start\n");

    auto ctrl = system_control(env);
    reset_log();
    EXPECT(ctrl->stop().empty() && read_text(args_log.string()) == want_prefix + "stop\n");
    reset_log();
    EXPECT(ctrl->start().empty() && read_text(args_log.string()) == want_prefix + "start\n");

    // Help and an unknown argument never reach `just`
    for (const char* action : {"start", "stop", "restart"}) {
        reset_log();
        std::ostringstream o, e;
        EXPECT(run_service_args(env, action, {"--help"}, o, e) == 0 &&
               has(o.str(), std::string("usage: tona ") + action));
        EXPECT(run_service_args(env, action, {"-h"}, o, e) == 0 && e.str().empty());
        EXPECT(run_service_args(env, action, {"xyz"}, o, e) == 2 && has(e.str(), "unexpected argument 'xyz'") &&
               has(e.str(), "usage: tona "));
        EXPECT(!fs::exists(args_log));
    }
    {
        std::ostringstream o, e;
        EXPECT(run_service_args(env, "stop", {}, o, e) == 0 && has(o.str(), "just-ok"));
        EXPECT(read_text(args_log.string()) == want_prefix + "stop\n");
    }

    const ScopedEnvVar custom_start("TONA_START_CMD", "echo custom-override");
    out.str("");
    EXPECT(run_service_command(env, "start", out) == 0 && has(out.str(), "custom-override"));
}
#endif

}  // namespace

int main() {
    return run("client_env", [] {
        test_valid_ports_env_and_conf();
        test_invalid_conf_falls_back_to_default();
        test_invalid_env_warns_and_falls_back();
        test_checkout_commands_and_argv_quoting();
        test_checkout_fetch_direct_argv_with_metacharacters();
#ifndef _WIN32
        test_checkout_service_direct_argv_with_metacharacters();
#endif
    });
}
