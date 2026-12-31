// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona: the one program of the user. It opens the control centre, runs the guided setup, answers the commands without a
// screen, starts the coding agents against the server and runs the server in the background (docs/use/client.md):
//   tona [top] [--url URL] [--tab start|models|settings]
//       the centre with three pages: Start, Models, Settings; starts the server if none runs (a terminal is
//       needed; without one: status). When nothing is installed yet: the guided setup.
//   tona setup ...                              the guided setup and its options (installer/)
//   tona status|models|use|config|doctor ...    the same logic without a screen, plain text or --json
//   tona detect <file|->                         does a text carry the Tona mark (docs/use/text-mark.md)
//   tona claude|opencode|junie|pi [folder] [agent options]
//   tona start|stop|restart|update|autostart|uninstall|--version
// Variables: TONA_PORT, TONA_START_CMD, TONA_TOOLS, TONA_EFFORT and more; see docs/use/environment.md.
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <io.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>

#include "client/agents/agent_launch.h"
#include "client/app.h"
#include "client/background.h"
#include "client/commands/app_cmd.h"
#include "client/commands/commands.h"
#include "client/commands/help.h"
#include "client/commands/manage_cmd.h"
#include "client/commands/service_cmd.h"
#include "client/commands/update_cmd.h"
#include "client/commands/update_notice.h"
#include "client/control.h"
#include "client/foreground.h"
#include "core/sys.h"
#include "media/audio/aac_helper.h"
#include "media/audio/aac_proto.h"
#include "setup.h"

namespace {

using namespace tona::client;

constexpr const char* kUsage =
    "Usage: tona [top] [--url http://127.0.0.1:8662] [--tab start|models|settings]\n"
    "       tona app [--browser] [--no-open] [--server-only] [--lan] [url] [app options]\n"
    "       tona backup create|verify|restore [flags]\n"
    "       tona setup | status | api | models | licence | accept | use | config | doctor | detect | transcribe |\n"
    "                ocr | cache ... (tona help)\n"
    "       tona claude|opencode|junie|pi [folder] [agent options]\n"
    "       tona start | stop | restart | update | autostart on|off|status | uninstall | completions | --version\n"
    "       tona log [-n LINES]\n"
    "       tona <command> --help for the options of one command\n";

bool has_terminal() {
#ifdef _WIN32
    return _isatty(_fileno(stdin)) != 0 && _isatty(_fileno(stdout)) != 0;
#else
    return isatty(STDIN_FILENO) && isatty(STDOUT_FILENO);
#endif
}

bool has_stderr_tty() {
#ifdef _WIN32
    return _isatty(_fileno(stderr)) != 0;
#else
    return isatty(STDERR_FILENO) != 0;
#endif
}

bool ask_yes_no(const std::string& question) {
    std::cout << question << " [y/N] " << std::flush;
    std::string answer;
    std::getline(std::cin, answer);
    return answer == "y" || answer == "Y" || answer == "yes";
}

int run_screenless(const std::vector<std::string>& args, const Env& env) {
    std::unique_ptr<Control> control = system_control(env);
    Services svc = system_services(env, *control);
    Io io;
    io.out = &std::cout, io.err = &std::cerr;
    io.err_tty = has_stderr_tty();
    if (has_terminal()) io.ask = ask_yes_no;
    return run_command(args, env, svc, io);
}

// The control centre. `tona` and `tona top` start the server when none answers; the bare options (--url, --tab) as the
// screenshots and `just tona` give them do so only with --start.
int run_center(const std::vector<std::string>& args, const Env& env, bool autostart) {
    CenterOptions opts;
    opts.url = following_running_server(env).url();  // a server that still runs on the port before a saved change
    opts.autostart = autostart;
    for (size_t i = 0; i < args.size(); i++) {
        if (args[i] == "--url" && i + 1 < args.size())
            opts.url = args[++i];
        else if (args[i] == "--tab" && i + 1 < args.size())
            opts.tab = args[++i];
        else if (args[i] == "--start")
            opts.autostart = true;
        else
            return std::fputs(kUsage, stderr), 2;
    }
    if (!is_http_url(opts.url)) {
        std::cerr << "tona: invalid --url '" << opts.url << "' (expected http:// or https:// URL with a host)\n";
        return 2;
    }
    if (!has_terminal()) return run_screenless({"status"}, env);  // no screen: the text
    return Center(env, opts).run();
}

int run_agent_command(const std::vector<std::string>& args, const Env& env) {
    std::unique_ptr<Control> control = system_control(env);
    LaunchIo io;
    io.out = &std::cout, io.err = &std::cerr;
    // As the shell's `read -p`: the prompt only on a terminal; the end of input counts as no answer
    io.ask = [](const std::string& prompt) {
#ifdef _WIN32
        if (_isatty(_fileno(stdin))) std::cerr << prompt << std::flush;
#else
        if (isatty(STDIN_FILENO)) std::cerr << prompt << std::flush;
#endif
        std::string answer;
        std::getline(std::cin, answer);
        return answer;
    };
    const int rc = run_agent(env, *control, args, io);
    maybe_emit_update_notice(args, env, std::cerr, has_stderr_tty());
    return rc;
}

// Nothing installed yet: no checkout, and no version in the install folder
bool not_installed(const Env& env) {
    std::error_code ec;
    return env.release && !std::filesystem::exists(std::filesystem::path(env.root) / "current", ec);
}

int dispatch_lifecycle(const std::string& word, const std::vector<std::string>& rest, const Env& env, Control& control,
                       Io& io) {
    if (word == "update") return run_update_command(env, rest, io);
    if (word == "uninstall") return run_uninstall(env, control, rest, io);
    if (word == "start" && !rest.empty() && rest[0] == "--foreground") return run_foreground(env, std::cerr);
    // the commands that Env::start_command and stop_command give on Windows (no service manager there)
    if (word == "start" && !rest.empty() && rest[0] == "--detach") return start_background(env, std::cout);
    if (word == "stop" && !rest.empty() && rest[0] == "--detach") return stop_background(env, std::cout);
    if (word == "autostart") return run_autostart_command(env, rest.empty() ? "" : rest[0], std::cout, std::cerr);
    return run_service_args(env, word, rest, std::cout, std::cerr);
}

int run_lifecycle(const std::string& word, const std::vector<std::string>& args, const Env& env) {
    std::unique_ptr<Control> control = system_control(env);
    Io io;
    io.out = &std::cout, io.err = &std::cerr;
    if (has_terminal()) io.ask = ask_yes_no;
    const std::vector<std::string> rest(args.begin() + 1, args.end());
    const int rc = dispatch_lifecycle(word, rest, env, *control, io);
    if (rc != kExitUsage) maybe_emit_update_notice(args, env, std::cerr, has_stderr_tty());
    return rc;
}

int run_default(const std::vector<std::string>& args, const Env& env) {
    if (not_installed(env))
        return has_terminal() ? tona::install::run_setup({})
                              : (std::cerr << "tona: Tona is not installed yet. Run tona setup.\n", 1);
    return run_center(args.empty() ? args : std::vector<std::string>(args.begin() + 1, args.end()), env, true);
}

// `tona <word> --help` and a word that is no subcommand, before any parser runs; -1: go on. A word is a subcommand only
// with a row in client/commands/help.cpp, which holds its usage; tests/test_client_help.cpp walks that table.
int answer_early(const std::vector<std::string>& args, const std::string& word) {
    if (answer_help(args, std::cout)) return 0;
    // "--url ..." opens the control center; a single-dash word is no option of tona and no agent either
    if (word.empty() || word == "help" || word == "-h" || word.starts_with("--") || !command_usage(word).empty())
        return -1;
    std::cerr << "tona: unknown command '" << word << "'. Commands: tona";
    for (const std::string& name : command_names()) std::cerr << " | tona " << name;
    std::cerr << " | tona --version\ntona <command> --help prints the options of one command\n";
    return 2;
}

int run_app(int argc, char** argv) {
    const Env env = Env::detect();
    const std::vector<std::string> args(argv + 1, argv + argc);
    const std::string word = args.empty() ? "" : args[0];
    if (word == "--version") return std::fputs(version_line(tona::install::self_exe()).c_str(), stdout), 0;
    if (const int rc = answer_early(args, word); rc >= 0) return rc;
    if (word == "setup") return tona::install::run_setup(std::vector<std::string>(args.begin() + 1, args.end()));
    if (word == "app") {
        const int rc = run_app_command(env, std::vector<std::string>(args.begin() + 1, args.end()), std::cerr);
        if (rc != kExitUsage) maybe_emit_update_notice(args, env, std::cerr, has_stderr_tty());
        return rc;
    }
    if (word == "backup") return run_app_command(env, args, std::cerr);
    if (is_command(word)) return run_screenless(args, env);
    if (word.empty() || word == "top") return run_default(args, env);
    if (word.starts_with("--")) return run_center(args, env, false);
    if (const std::string err = layout_error(env); !err.empty()) return std::cerr << "tona: " << err << "\n", 1;
    if (is_lifecycle(word)) return run_lifecycle(word, args, env);
    return run_agent_command(args, env);
}

}  // namespace

int main(int argc, char** argv) {
    // The AAC helper mode (media/audio/aac_helper.h): first, before anything else is initialized. It ends without exit
    // handlers: they would run under its limits and system call filter, after it has read the untrusted audio.
    if (argc >= 2 && std::strcmp(argv[1], tona::audio::aac::kHelperArg) == 0)
        std::_Exit(tona::audio::aac::aac_helper_main(argc, argv));
#ifdef _WIN32
    // Prevent DLL search-order hijacking from the current working directory.
    (void)SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    // Microsoft Learn (SetErrorMode): every program calls this at startup, so that no error dialog nobody sees hangs a
    // service, and a child (the AAC helper) inherits it: a DLL that fails to load ends the child at once.
    SetErrorMode(GetErrorMode() | SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
#endif
    try {
        return run_app(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
