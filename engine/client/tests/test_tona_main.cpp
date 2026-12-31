// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The program itself, as a user runs it: the built `tona` copied into a release layout in a temporary directory,
// started with its own HOME, PATH and install folder, against a stub server on a free port
// (the server on 8662 is never touched). stdin and stdout are no terminal, so the control centre falls back to its
// text.
#include "client/tests/tona_main_rig.h"

using namespace tona::test;
using namespace tona::test::main_rig;

namespace {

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

void test_without_a_terminal_the_centre_prints_the_status() {
    Rig rig("main-status");
    for (const std::string& args :
         std::vector<std::string>{"", "top --tab models", "--url " + rig.url() + " --tab start --start", "status"}) {
        const Result down = rig.run(args);
        EXPECT(down.code == 3);  // the server does not answer: status exits 3
        EXPECT(has(down.out, rig.url()));
    }
    StubServer stub;
    rig.port = stub.port();
    const Result up = rig.run("status");
    EXPECT(up.code == 0 && has(up.out, std::to_string(stub.port())));
}

#ifndef _WIN32
#ifdef __APPLE__
// macOS has no systemd: `tona start` runs the real `tona start --foreground` in the background, which writes
// server.pid before it becomes the server. The stand-in stays until it is stopped, because a server that ends at once
// counts as "did not start" (watch_start in commands/service_cmd.cpp).
void check_macos_service(Rig& rig) {
    install_server(rig, "trap 'exit 0' TERM\nwhile :; do sleep 0.05; done\n");
    const fs::path pid_file = rig.dir.path() / "state/tona/server.pid";
    const std::string started = "started on port " + std::to_string(rig.port);
    const Result start = rig.run("start");
    EXPECT(start.code == 0 && has(start.out, started) && fs::exists(pid_file));
    if (!has(start.out, started)) std::fprintf(stderr, "tona start said: %s\n", start.out.c_str());
    const Result restart = rig.run("restart");  // a real restart of the running stand-in
    EXPECT(restart.code == 0 && has(restart.out, started) && fs::exists(pid_file));
    if (!has(restart.out, started)) std::fprintf(stderr, "tona restart said: %s\n", restart.out.c_str());
    const Result stop = rig.run("stop");
    EXPECT(stop.code == 0 && !fs::exists(pid_file));
    if (stop.code != 0 || fs::exists(pid_file)) std::fprintf(stderr, "tona stop said: %s\n", stop.out.c_str());
    EXPECT(!has(rig.calls(), "systemctl"));
}
#endif

void test_an_agent_and_the_service_commands() {
    Rig rig("main-agent");
    StubServer stub;
    rig.port = stub.port();
    // The test splits its command line at spaces, so the folder has none
    fs::create_directories(rig.dir.path() / "myproject");
    const Result run = rig.run("claude " + (rig.dir.path() / "myproject").string() + " -p hi");
    EXPECT(run.code == 0);
    EXPECT(has(rig.calls(), "claude --permission-mode acceptEdits"));
    EXPECT(has(rig.calls(), (rig.dir.path() / "myproject").string()));  // the folder it ran in
    EXPECT(fs::exists(rig.dir.path() / "state/tona/agent-hint.md"));  // the release keeps its state in the user's home

#ifdef __APPLE__
    check_macos_service(rig);
#else
    std::error_code ec;
    const bool host_has_systemd = fs::is_directory("/run/systemd/system", ec);
    if (host_has_systemd) {
        const Result start = rig.run("start", {}, {}, true);
        EXPECT(start.code == 0 && has(start.out, "started on port " + std::to_string(rig.port)));
        EXPECT(has(rig.calls(), "systemctl --user start tona-server"));
        const Result restart = rig.run("restart", {}, {}, true);
        EXPECT(restart.code == 0 && has(rig.calls(), "systemctl --user restart tona-server"));
    }
    // Without a live systemd --user bus (default WSL2 / container): falls back to background PID lifecycle
    install_server(rig, "trap 'exit 0' TERM\nwhile :; do sleep 0.05; done\n");
    const fs::path pid_file = rig.dir.path() / "state/tona/server.pid";
    const Result bg_start = rig.run("start");
    EXPECT(bg_start.code == 0 && has(bg_start.out, "started on port " + std::to_string(rig.port)) &&
           fs::exists(pid_file));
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
    EXPECT(has(seen, file.string() + " --port " + std::to_string(rig.port) + " --ctx 65536"));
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
    EXPECT(bare.code == 0 && bare.out == "app:--open --engine " + rig.url() + "\n");
    const Result browser = rig.run("app --browser");
    EXPECT(browser.code == 0 && browser.out == "app:--open --engine " + rig.url() + "\n");
    const Result no_open = rig.run("app --no-open --port 8669");
    EXPECT(no_open.code == 0 && no_open.out == "app:--engine " + rig.url() + " --port 8669\n");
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
    rig.port = stub.port();
    const Result up = rig.run("status", {}, {}, false, false);
    EXPECT(up.code == 0 && has(up.out, std::to_string(stub.port())));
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
