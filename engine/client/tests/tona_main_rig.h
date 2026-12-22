// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The rig of the tests that run the program itself, as a user runs it: the built `tona` copied into a release layout
// in a temporary directory, started with its own HOME, PATH and install folder, against a stub server on a free port
// (the test port of this work; the server on 8662 is never touched). stdin and stdout are no terminal.
#pragma once

#ifdef _WIN32
#include <windows.h>
#include <winsock2.h>
#else
#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#endif

#include <cstdlib>
#include <iterator>
#include <sstream>
#include <thread>

#include "base/io/httplib_include.h"
#include "client/commands/help.h"
#include "client/tests/client_testkit.h"
#include "core/catalog.h"
#include "core/hw.h"
#include "core/module.h"
#include "core/release_steps.h"
#include "update/fsutil.h"
#include "update/manifest.h"

namespace tona::test::main_rig {

namespace fs = std::filesystem;

// A port nobody listens on, taken once per process: other test runs on the machine (another checkout, a parallel
// ctest) use the same program and a fixed port made the stub of one answer for the "server is down" cases of another
inline int test_port() {
    static const int port = [] {
        httplib::Server probe;
        return probe.bind_to_any_port("127.0.0.1");
    }();
    return port;
}
inline std::string g_tona;  // the built program, first argument of this test

inline std::string url() { return "http://127.0.0.1:" + std::to_string(test_port()); }

class StubServer {
public:
    StubServer() {
        svr_.Get("/status", [](const httplib::Request&, httplib::Response& res) {
            res.set_content(R"({"ready": true, "engine": {"state": "idle"}})", "application/json");
        });
        svr_.Get("/health", [](const httplib::Request&, httplib::Response& res) {
            res.set_content(R"({"n_ctx": 131072})", "application/json");
        });
        thread_ = std::thread([this] { svr_.listen("127.0.0.1", test_port()); });
        svr_.wait_until_ready();
    }
    ~StubServer() {
        svr_.stop();
        if (thread_.joinable()) thread_.join();
    }
    StubServer(const StubServer&) = delete;
    StubServer& operator=(const StubServer&) = delete;

private:
    httplib::Server svr_;
    std::thread thread_;
};

struct Result {
    int code = -1;
    std::string out, err;
};

struct Rig {
    TempDir dir;
    fs::path root, program, bin;

    explicit Rig(const std::string& name) : dir(name) {
        root = dir.path() / "share/tona", bin = dir.path() / "fakebin";
        const fs::path versioned = root / "versions/0.0.1/bin";
        fs::create_directories(versioned), fs::create_directories(bin), fs::create_directories(dir.path() / "home");
#ifdef _WIN32
        program = versioned / "tona.exe";
        fs::copy_file(g_tona, program);
        tona::update::set_symlink_atomic("versions/0.0.1", (root / "current").string());
#else
        fs::copy_file(g_tona, versioned / "tona");
        program = versioned / "tona";
        fs::create_directory_symlink("versions/0.0.1", root / "current");
        for (const char* name_ : {"claude", "systemctl", "launchctl"}) {
            std::ofstream(bin / name_) << "#!/bin/sh\necho \"" << name_ << " $*\" >> " << dir.path() / "calls.log"
                                       << "\npwd -P >> " << dir.path() / "calls.log" << "\nexit 0\n";
            fs::permissions(bin / name_, fs::perms::owner_all);
        }
#endif
    }
    std::string calls() const { return read_text((dir.path() / "calls.log").string()); }

    Result run(const std::string& args, const fs::path& exe = {}, const fs::path& install = {}, bool with_dbus = false,
               bool with_install_env = true) const {
        const fs::path target = exe.empty() ? program : exe;
        const fs::path root_dir = install.empty() ? root : install;
#ifdef _WIN32
        (void)with_dbus;
        return run_win32(args, target, root_dir, with_install_env);
#else
        return run_posix(args, target, root_dir, with_dbus, with_install_env);
#endif
    }

    // A run against the stub server that must find it up. The program waits 1 s for the connection and 2 s for the
    // answer of the server it probes; on a machine under load (CI, several builds) the stub thread can miss that, and
    // "not answering" is then the correct answer of the program, so the run is repeated a few times before it counts
    Result run_up(const std::string& args, const fs::path& exe = {}, const fs::path& install = {},
                  bool with_install_env = true) const {
        constexpr int kTries = 6;
        Result r;
        for (int i = 0; i < kTries && r.code != 0; ++i) r = run(args, exe, install, false, with_install_env);
        return r;
    }

#ifdef _WIN32
    Result run_win32(const std::string& args, const fs::path& target, const fs::path& root_dir,
                     bool with_install_env = true) const {
        const fs::path out = dir.path() / "stdout", err = dir.path() / "stderr";
        SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
        HANDLE nul_h = CreateFileA("NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING,
                                   FILE_ATTRIBUTE_NORMAL, nullptr);
        HANDLE out_h = CreateFileA(out.string().c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS,
                                   FILE_ATTRIBUTE_NORMAL, nullptr);
        HANDLE err_h = CreateFileA(err.string().c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS,
                                   FILE_ATTRIBUTE_NORMAL, nullptr);
        STARTUPINFOA si{};
        si.cb = sizeof si;
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = nul_h, si.hStdOutput = out_h, si.hStdError = err_h;
        std::string cmd = "\"" + target.string() + "\"" + (args.empty() ? "" : " " + args);
        const char* sysroot = std::getenv("SystemRoot");
        const char* cur_path = std::getenv("PATH");
        std::vector<std::string> env_lines = {
            "HOME=" + (dir.path() / "home").string(),
            "LOCALAPPDATA=" + (dir.path() / "home/AppData/Local").string(),
            "PATH=" + bin.string() + (cur_path ? std::string(";") + cur_path : ""),
            "XDG_STATE_HOME=" + (dir.path() / "state").string(),
            "TONA_PORT=" + std::to_string(test_port()),
            "TONA_APP_NO_WINDOW=1",
            std::string("SystemRoot=") + (sysroot ? sysroot : "C:\\Windows"),
        };
        if (with_install_env) env_lines.push_back("TONA_INSTALL_DIR=" + root_dir.string());
        std::vector<char> env_block;
        for (const std::string& line : env_lines) {
            env_block.insert(env_block.end(), line.begin(), line.end());
            env_block.push_back('\0');
        }
        env_block.push_back('\0');
        PROCESS_INFORMATION pi{};
        int code = -1;
        if (CreateProcessA(target.string().c_str(), cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                           env_block.data(), nullptr, &si, &pi)) {
            WaitForSingleObject(pi.hProcess, 30000);
            DWORD ec = 1;
            GetExitCodeProcess(pi.hProcess, &ec);
            code = static_cast<int>(ec);
            CloseHandle(pi.hThread), CloseHandle(pi.hProcess);
        }
        for (HANDLE h : {nul_h, out_h, err_h})
            if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        auto strip_cr = [](std::string s) {
            std::erase(s, '\r');
            return s;
        };
        return {code, strip_cr(read_text(out.string())), strip_cr(read_text(err.string()))};
    }
#else
    Result run_posix(const std::string& args, const fs::path& target, const fs::path& root_dir, bool with_dbus = false,
                     bool with_install_env = true) const {
        const fs::path out = dir.path() / "stdout", err = dir.path() / "stderr";
        // posix_spawn, not system(): no shell parses the arguments, and the child gets exactly this environment
        std::vector<std::string> argv = {"env",
                                         "-i",
                                         "HOME=" + (dir.path() / "home").string(),
                                         "PATH=" + bin.string() + ":/usr/bin:/bin",
                                         "XDG_STATE_HOME=" + (dir.path() / "state").string(),
                                         "TONA_PORT=" + std::to_string(test_port()),
                                         "TONA_APP_NO_WINDOW=1"};
        if (with_install_env) argv.push_back("TONA_INSTALL_DIR=" + root_dir.string());
        if (with_dbus) argv.emplace_back("DBUS_SESSION_BUS_ADDRESS=unix:path=/dev/null");
        argv.push_back(target.string());
        std::istringstream words(args);
        argv.insert(argv.end(), std::istream_iterator<std::string>(words), std::istream_iterator<std::string>());
        std::vector<char*> raw;
        raw.reserve(argv.size() + 1);
        for (std::string& a : argv) raw.push_back(a.data());
        raw.push_back(nullptr);
        posix_spawn_file_actions_t actions;
        posix_spawn_file_actions_init(&actions);
        posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0);
        posix_spawn_file_actions_addopen(&actions, 1, out.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        posix_spawn_file_actions_addopen(&actions, 2, err.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        char* no_env[] = {nullptr};
        pid_t pid = 0;
        int status = -1;
        if (posix_spawn(&pid, "/usr/bin/env", &actions, nullptr, raw.data(), no_env) == 0) waitpid(pid, &status, 0);
        posix_spawn_file_actions_destroy(&actions);
        return {WIFEXITED(status) ? WEXITSTATUS(status) : -1, read_text(out.string()), read_text(err.string())};
    }
#endif
};

#ifndef _WIN32
// What `tona start --foreground` needs to get as far as the server: tona.conf, the model file the settings name and a
// stand-in tona-server whose script is `body`. Returns the model file.
inline fs::path install_server(const Rig& rig, const std::string& body, in::Settings settings = {}) {
    settings.model = "coder-iq1_m", settings.drafter = "none", settings.port = test_port(), settings.api_key = false;
    const in::CatalogEntry* model = in::find_entry(settings.model);
    if (!model) return {};
    const fs::path file = in::model_dir((rig.root / "models").string(), *model) / model->files[0].name();
    fs::create_directories(file.parent_path());
    std::ofstream(file) << "x";
    fs::create_directories(config_dir_of(rig.dir.path() / "home"));
    std::ofstream(config_dir_of(rig.dir.path() / "home") / "tona.conf") << in::render_release_conf(settings);
    const fs::path server = rig.root / "versions/0.0.1/bin/tona-server";
    std::ofstream(server) << "#!/bin/sh\n" << body;
    fs::permissions(server, fs::perms::owner_all);
    return file;
}
#endif

}  // namespace tona::test::main_rig
