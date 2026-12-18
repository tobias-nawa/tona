// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The program itself, as a user runs it: the built `tona` copied into a release layout in a temporary directory,
// started with its own HOME, PATH and install folder, against a stub server on port 8677 (the test port of this work;
// the server on 8662 is never touched). stdin and stdout are no terminal, so the control centre falls back to its text.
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

using namespace tona::test;
namespace fs = std::filesystem;

namespace {

constexpr int kPort = 8677;
std::string g_tona;  // the built program, first argument of this test

class StubServer {
public:
    StubServer() {
        svr_.Get("/status", [](const httplib::Request&, httplib::Response& res) {
            res.set_content(R"({"ready": true, "engine": {"state": "idle"}})", "application/json");
        });
        svr_.Get("/health", [](const httplib::Request&, httplib::Response& res) {
            res.set_content(R"({"n_ctx": 131072})", "application/json");
        });
        thread_ = std::thread([this] { svr_.listen("127.0.0.1", kPort); });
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
            "TONA_PORT=" + std::to_string(kPort),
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
                                         "TONA_PORT=" + std::to_string(kPort),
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
fs::path install_server(const Rig& rig, const std::string& body, in::Settings settings = {}) {
    settings.model = "coder-iq1_m", settings.drafter = "none", settings.port = kPort, settings.api_key = false;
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

void test_usage_and_unknown_commands() {
    Rig rig("main-usage");
    const Result unknown = rig.run("frobnicate");
    EXPECT(unknown.code == 2 && has(unknown.err, "tona: unknown command 'frobnicate'") && has(unknown.err, "tona app"));
    const Result bad = rig.run("--bogus");
    EXPECT(bad.code == 2 && has(bad.err, "Usage: tona") && has(bad.err, "tona app"));
    for (const char* url_args :
         {"--url ftp://127.0.0.1:8662", "top --url ftp://127.0.0.1:8662", "--url http://", "--url 127.0.0.1:8662"}) {
        const Result bad_url = rig.run(url_args);
        EXPECT(bad_url.code == 2 && has(bad_url.err, "invalid --url"));
    }
    const Result help = rig.run("help");
    EXPECT(help.code == 0 && has(help.out, "tona app") && has(help.out, "tona setup") &&
           has(help.out, "tona uninstall"));
    for (const char* gone : {"install-service", "start-server", "--foreground"}) EXPECT(!has(help.out, gone));
}

// Every word of the table answers --help and -h through the program itself: exit 0, its usage, nothing started
void test_every_subcommand_answers_help() {
    Rig rig("main-help");
    for (const std::string& word : tona::client::command_names())
        for (const char* flag : {"--help", "-h"}) {
            const Result r = rig.run(word + " " + flag);
            EXPECT(r.code == 0 && !r.out.empty() && r.err.empty());
            if (word != "setup") EXPECT(r.out == tona::client::command_usage(word));
        }
    EXPECT(rig.calls().empty());
    const Result bad = rig.run("status --bogus");
    EXPECT(bad.code == 2 && has(bad.err, "tona status: unexpected argument '--bogus'") &&
           has(bad.err, "usage: tona status"));
}

// A path that is no folder stops before the server or the agent starts
void test_a_path_that_is_no_folder_is_an_error() {
    Rig rig("main-badpath");
    const std::string missing = (rig.dir.path() / "nowhere").string();
    const Result gone = rig.run("claude " + missing);
    EXPECT(gone.code == 2 && has(gone.err, "tona claude: no such folder: " + missing) &&
           has(gone.err, "usage: tona claude"));
    const fs::path file = rig.dir.path() / "notes.txt";
    std::ofstream(file) << "x";
    const Result is_file = rig.run("claude " + file.string());
    EXPECT(is_file.code == 2 && has(is_file.err, file.string() + " is a file, give the project folder"));
    EXPECT(rig.calls().empty() && gone.out.empty());
}

void test_without_a_terminal_the_centre_prints_the_status() {
    Rig rig("main-status");
    for (const char* args : {"", "top --tab models", "--url http://127.0.0.1:8677 --tab start --start", "status"}) {
        const Result down = rig.run(args);
        EXPECT(down.code == 3);  // the server does not answer: status exits 3
        EXPECT(has(down.out, "http://127.0.0.1:8677"));
    }
    StubServer stub;
    const Result up = rig.run("status");
    EXPECT(up.code == 0 && has(up.out, "8677"));
}

#ifndef _WIN32
void test_an_agent_and_the_service_commands() {
    Rig rig("main-agent");
    StubServer stub;
    // The test splits its command line at spaces, so the folder has none
    fs::create_directories(rig.dir.path() / "myproject");
    const Result run = rig.run("claude " + (rig.dir.path() / "myproject").string() + " -p hi");
    EXPECT(run.code == 0);
    EXPECT(has(rig.calls(), "claude --permission-mode acceptEdits"));
    EXPECT(has(rig.calls(), (rig.dir.path() / "myproject").string()));  // the folder it ran in
    EXPECT(fs::exists(rig.dir.path() / "state/tona/agent-hint.md"));  // the release keeps its state in the user's home

#ifdef __APPLE__
    // macOS has no systemd: `tona start` runs the real `tona start --foreground` in the background, which writes
    // server.pid before it becomes the server (here a stand-in that ends at once)
    install_server(rig, "exit 0\n");
    const fs::path pid_file = rig.dir.path() / "state/tona/server.pid";
    const Result start = rig.run("start");
    EXPECT(start.code == 0 && has(start.out, "started on port 8677") && fs::exists(pid_file));
    const Result restart = rig.run("restart");  // the pid names nothing that runs: "not running", then a start
    EXPECT(restart.code == 0 && has(restart.out, "started on port 8677") && fs::exists(pid_file));
    EXPECT(!has(rig.calls(), "systemctl"));
#else
    std::error_code ec;
    const bool host_has_systemd = fs::is_directory("/run/systemd/system", ec);
    if (host_has_systemd) {
        const Result start = rig.run("start", {}, {}, true);
        EXPECT(start.code == 0 && has(start.out, "started on port 8677"));
        EXPECT(has(rig.calls(), "systemctl --user start tona-server"));
        const Result restart = rig.run("restart", {}, {}, true);
        EXPECT(restart.code == 0 && has(rig.calls(), "systemctl --user restart tona-server"));
    }
    // Without a live systemd --user bus (default WSL2 / container): falls back to background PID lifecycle
    install_server(rig, "trap 'kill $p 2>/dev/null; exit 0' TERM\nsleep 30 &\np=$!\nwait $p\n");
    const fs::path pid_file = rig.dir.path() / "state/tona/server.pid";
    const Result bg_start = rig.run("start");
    EXPECT(bg_start.code == 0 && has(bg_start.out, "started on port 8677") && fs::exists(pid_file));
    const Result bg_stop = rig.run("stop");
    EXPECT(bg_stop.code == 0 && !fs::exists(pid_file));
#endif
    const Result gone = rig.run("install-service");  // a `just` recipe of a checkout now
    EXPECT(gone.code == 2 && has(gone.err, "unknown command 'install-service'"));
}
#endif

void test_version_and_nothing_installed() {
    Rig rig("main-version");
    const Result v = rig.run("--version");
    EXPECT(v.code == 0);
    EXPECT(v.out.starts_with("tona 0.0.1 ") && has(v.out, std::string(tona::update::kPlatform)));
    // the backend module the setup picks for this machine's GPU: a machine without a supported one says so
    const tona::install::Module* module = tona::install::find_module(tona::install::detect("."));
    const std::string backend =
        module ? (!module->alias().empty() ? module->alias() : module->name()) : "no supported GPU";
    EXPECT(v.out == "tona 0.0.1 " + std::string(tona::update::kPlatform) + " " + backend + "\n");
    // A tona that is not in an installation and finds none: no centre without a terminal, a pointer to setup
    Rig empty("main-empty");
    fs::remove(empty.root / "current");
    const Result r = empty.run("");
    EXPECT(r.code == 1 && has(r.err, "tona setup"));
    EXPECT(empty.run("start").code == 1);
}

#ifndef _WIN32
// `tona start --foreground`: the settings of tona.conf become the arguments and the environment of the server, which
// replaces the process (a stand-in that writes them down)
void test_start_foreground_runs_the_server_with_the_settings() {
    Rig rig("main-foreground");
    in::Settings settings;
    settings.ram_gb = 40, settings.vram_gb = 14, settings.ctx = 65536;
    const fs::path record = rig.dir.path() / "server.txt";
    const fs::path file = install_server(
        rig,
        "echo \"$@\" > " + record.string() + "\necho \"ram=$TONA_RAM_GB cwd=$(pwd -P)\" >> " + record.string() + "\n",
        settings);
    EXPECT(!file.empty());
    if (file.empty()) return;
    const Result r = rig.run("start --foreground");
    EXPECT(r.code == 0);
    const std::string seen = read_text(record.string());
    EXPECT(has(seen, file.string() + " --port " + std::to_string(kPort) + " --ctx 65536"));
    EXPECT(!has(seen, "--api-key-file") && !has(seen, "--mtp"));
    EXPECT(has(seen, "ram=40 cwd=" + fs::canonical(rig.root).string()));
    // Without the model file nothing starts, and the message says what to do
    fs::remove(file);
    const Result missing = rig.run("start --foreground");
    EXPECT(missing.code == 1 && has(missing.err, "model file missing") && has(missing.err, "tona setup"));
}

// A fake HOME and install folder: nothing outside them is touched, the models stay unless asked for
void test_uninstall_removes_the_installation_only() {
    Rig rig("main-uninstall");
    fs::create_directories(rig.root / "models/coder");
    std::ofstream(rig.root / "models/coder/m.gguf") << "model";
    const fs::path home = rig.dir.path() / "home";
    fs::create_directories(home / ".local/bin"), fs::create_directories(config_dir_of(home));
    fs::create_directories(home / ".config/systemd/user"), fs::create_directories(home / "Library/LaunchAgents");
    std::ofstream(home / "Library/LaunchAgents/com.tobiasnawa.tona.plist") << "<plist/>\n";
    std::ofstream(home / "Library/LaunchAgents/com.tobiasnawa.tona.agent.plist") << "<plist/>\n";
    fs::create_symlink(rig.root / "current/bin/tona", home / ".local/bin/tona");
    std::ofstream(config_dir_of(home) / "tona.conf") << "TONA_PORT=1\n";
    std::ofstream(home / ".config/systemd/user/tona-server.service") << "[Unit]\n";
    std::ofstream(home / ".config/systemd/user/tona-agent.service") << "[Unit]\n";
    fs::create_directories(home / ".local/share/applications");
    fs::create_directories(home / ".local/share/icons/hicolor/scalable/apps");
    std::ofstream(home / ".local/share/applications/tona.desktop") << "[Desktop Entry]\nStartupWMClass=tona\n";
    std::ofstream(home / ".local/share/icons/hicolor/scalable/apps/tona.svg") << "<svg/>\n";
    fs::create_directories(home / "Applications/tona.app/Contents");
    std::ofstream(home / "Applications/tona.app/Contents/Info.plist") << "<string>dev.tona.app</string>\n";
    std::ofstream(home / "mine.txt") << "keep";
    // the PATH block of setup goes with the installation, the rest of the profile stays
    std::ofstream(home / ".zshrc") << "# mine\n\n# >>> tona >>>\nexport PATH=x\n# <<< tona <<<\n";
    const Result no_terminal = rig.run("uninstall");
    EXPECT(no_terminal.code == 4 && fs::exists(rig.root / "versions"));
    EXPECT(has(no_terminal.err, "settings and the API key"));  // asks (nobody can answer) and names what goes
    const Result r = rig.run("uninstall --yes", {}, {}, true);
    EXPECT(r.code == 0 && has(r.out, "the models stay"));
    EXPECT(!fs::exists(rig.root / "versions") && !fs::exists(rig.root / "current"));
    EXPECT(fs::exists(rig.root / "models/coder/m.gguf") && fs::exists(home / "mine.txt"));
    EXPECT(!fs::is_symlink(home / ".local/bin/tona") && !fs::exists(config_dir_of(home)));
    EXPECT(std::string(std::istreambuf_iterator<char>(std::ifstream(home / ".zshrc").rdbuf()), {}) == "# mine\n" &&
           has(r.out, "removed the PATH block from"));
#ifdef __APPLE__
    // The LaunchAgents and ~/Applications/tona.app are removed; there is no unit and no systemctl
    EXPECT(!fs::exists(home / "Library/LaunchAgents/com.tobiasnawa.tona.plist"));
    EXPECT(!fs::exists(home / "Library/LaunchAgents/com.tobiasnawa.tona.agent.plist"));
    EXPECT(!fs::exists(home / "Applications/tona.app"));
    EXPECT(!has(rig.calls(), "systemctl"));
    EXPECT(fs::exists(home / ".config/systemd/user/tona-server.service"));  // not ours on a Mac: left alone
#else
    EXPECT(!fs::exists(home / ".config/systemd/user/tona-server.service"));
    EXPECT(!fs::exists(home / ".config/systemd/user/tona-agent.service"));
    EXPECT(!fs::exists(home / ".local/share/applications/tona.desktop"));
    EXPECT(!fs::exists(home / ".local/share/icons/hicolor/scalable/apps/tona.svg"));
    std::error_code ec;
    if (fs::is_directory("/run/systemd/system", ec)) {
        EXPECT(has(rig.calls(), "systemctl --user stop tona-server") &&
               has(rig.calls(), "systemctl --user disable --now tona-server") &&
               has(rig.calls(), "systemctl --user disable --now tona-agent"));
    }
    EXPECT(fs::exists(home / "Library/LaunchAgents/com.tobiasnawa.tona.plist"));  // not ours on Linux: left alone
#endif
}

void test_uninstall_with_models() {
    Rig rig("main-uninstall-models");
    fs::create_directories(rig.root / "models/coder");
    std::ofstream(rig.root / "models/coder/m.gguf") << "model";
    const Result r = rig.run("uninstall --yes --models");
    EXPECT(r.code == 0 && has(r.out, "with the models") && !fs::exists(rig.root));
}
#endif

void test_a_copy_outside_any_installation_says_so() {
    Rig rig("main-lone");
    fs::create_directories(rig.dir.path() / "lone");
#ifdef _WIN32
    const fs::path copy = rig.dir.path() / "lone/tona.exe";
#else
    const fs::path copy = rig.dir.path() / "lone/tona";
#endif
    fs::copy_file(g_tona, copy);
    const Result r = rig.run("start", copy, rig.dir.path() / "empty");
    EXPECT(r.code == 1 && has(r.err, "neither a checkout nor a release installation"));
    EXPECT(rig.calls().empty());  // nothing was started
}

void test_app_command() {
    Rig rig("main-app");
    // Missing tona-app prints a clear error and exits 1 (without requiring the server)
    const Result missing = rig.run("app");
    EXPECT(missing.code == 1 && has(missing.err, "tona-app not found next to tona"));
#ifndef _WIN32
    const fs::path fake_app = rig.root / "versions/0.0.1/bin/tona-app";
    std::ofstream(fake_app) << "#!/bin/sh\necho \"app:$*\"\nexit 0\n";
    fs::permissions(fake_app, fs::perms::owner_all);
    const Result bare = rig.run("app");
    EXPECT(bare.code == 0 && bare.out == "app:--open --engine http://127.0.0.1:8677\n");
    const Result browser = rig.run("app --browser");
    EXPECT(browser.code == 0 && browser.out == "app:--open --engine http://127.0.0.1:8677\n");
    const Result no_open = rig.run("app --no-open --port 8669");
    EXPECT(no_open.code == 0 && no_open.out == "app:--engine http://127.0.0.1:8677 --port 8669\n");
    const Result explicit_eng = rig.run("app --engine http://127.0.0.1:9000");
    EXPECT(explicit_eng.code == 0 && explicit_eng.out == "app:--open --engine http://127.0.0.1:9000\n");
    const Result url = rig.run("app url");
    EXPECT(url.code == 0 && url.out == "app:url\n");
#endif
}

// A custom --install-dir works without TONA_INSTALL_DIR exported: tona derives root from its executable path.
void test_custom_install_dir_without_env() {
    Rig rig("main-custom-root");
    StubServer stub;
    const Result up = rig.run("status", {}, {}, false, false);
    EXPECT(up.code == 0 && has(up.out, "8677"));
    const Result ver = rig.run("--version", {}, {}, false, false);
    EXPECT(ver.code == 0 && ver.out.starts_with("tona 0.0.1 "));
#ifndef _WIN32
    const fs::path record = rig.dir.path() / "custom-server.txt";
    const fs::path file = install_server(rig, "pwd -P > " + record.string() + "\n");
    EXPECT(!file.empty());
    if (!file.empty()) {
        const Result fg = rig.run("start --foreground", {}, {}, false, false);
        EXPECT(fg.code == 0 && has(read_text(record.string()), fs::canonical(rig.root).string()));
    }
#endif
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return std::fputs("usage: test_tona_main <path of tona>\n", stderr), 2;
    g_tona = argv[1];
    return run("tona_main", [] {
        test_usage_and_unknown_commands();
        test_app_command();
        test_every_subcommand_answers_help();
        test_a_path_that_is_no_folder_is_an_error();
        test_without_a_terminal_the_centre_prints_the_status();
        test_custom_install_dir_without_env();
#ifndef _WIN32
        test_an_agent_and_the_service_commands();
#endif
        test_a_copy_outside_any_installation_says_so();
        test_version_and_nothing_installed();
#ifndef _WIN32
        test_start_foreground_runs_the_server_with_the_settings();
        test_uninstall_removes_the_installation_only();
        test_uninstall_with_models();
#endif
    });
}
