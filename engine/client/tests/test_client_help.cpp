// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Every subcommand of `tona` answers --help and -h with its own short usage and exit code 0 and acts on nothing; an
// unknown option prints one error line and that usage (exit 2); `tona log` prints the end of the server log. The walk
// is over the table in commands/help.cpp, which is also what makes a word a subcommand (apps/tona.cpp), so a command
// added without a usage fails here or is unknown in the program.
#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "client/agents/agent.h"
#include "client/agents/agent_folder.h"
#include "client/commands/commands.h"
#include "client/commands/help.h"
#include "client/tests/client_testkit.h"
#include "testing/test_support.h"

using namespace tona::client;
using namespace tona::test;

namespace {

struct Run {
    int code = 0;
    std::string out, err;
};

// Services without a function: a command that reaches for the server, the offer or the settings throws
Run exec(const std::vector<std::string>& args, const Env& env = Env()) {
    Services svc;
    std::ostringstream out, err;
    Io io;
    io.out = &out, io.err = &err;
    const int code = run_command(args, env, svc, io);
    return {code, out.str(), err.str()};
}

size_t lines_of(const std::string& text) { return (size_t)std::count(text.begin(), text.end(), '\n'); }

void test_every_subcommand_has_a_short_usage() {
    EXPECT(command_names().size() >= 25);
    for (const std::string& word : command_names()) {
        const std::string usage = command_usage(word);
        EXPECT(usage.starts_with(word == "top" ? "usage: tona [top]" : "usage: tona " + word));
        EXPECT(usage.contains("Example: tona"));
        EXPECT(lines_of(usage) <= 12);
    }
    EXPECT(command_usage("license") == command_usage("licence"));
    EXPECT(command_usage("nothing").empty());
    // The words of the other dispatch tables have a row
    for (const char* agent : {"claude", "opencode", "junie", "pi"})
        EXPECT(is_agent(agent) && !command_usage(agent).empty());
    for (const char* w : {"start", "stop", "restart", "autostart", "update", "uninstall", "app", "backup", "setup"})
        EXPECT(!command_usage(w).empty());
    for (const std::string& word : command_names())
        if (is_command(word) && word != "top") EXPECT(command_usage(word).starts_with("usage: tona " + word));
}

void test_help_prints_the_usage_and_acts_on_nothing() {
    for (const std::string& word : command_names()) {
        if (word == "setup" || is_agent(word)) continue;  // answered by the installer and the agent launcher
        for (const char* flag : {"--help", "-h"}) {
            const Run r = exec({word, flag});
            EXPECT(r.code == kExitOk);
            EXPECT(r.out == command_usage(word));
            EXPECT(r.err.empty());
        }
        // anywhere in the arguments, so that an action that follows is never taken
        const Run late = exec({word, "--yes", "-h"});
        EXPECT(late.code == kExitOk && late.out == command_usage(word) && late.err.empty());
    }
    const Run models_get = exec({"models", "get", "--help"});
    EXPECT(models_get.code == kExitOk && models_get.out.contains("tona models get"));
}

void test_an_unknown_option_is_one_line_and_the_usage() {
    const std::vector<std::vector<std::string>> bad = {{"status", "--bogus"},
                                                       {"api", "--bogus"},
                                                       {"models", "--bogus"},
                                                       {"licence", "a", "b"},
                                                       {"accept"},
                                                       {"use", "a", "b"},
                                                       {"config", "bogus"},
                                                       {"doctor", "--bogus"},
                                                       {"cache", "bogus"},
                                                       {"completions"},
                                                       {"log", "--bogus"},
                                                       {"log", "-n", "x"},
                                                       {"detect", "--bogus"},
                                                       {"transcribe", "--bogus"},
                                                       {"ocr", "--bogus"}};
    for (const std::vector<std::string>& args : bad) {
        const Run r = exec(args);
        EXPECT(r.code == kExitUsage);
        EXPECT(r.out.empty());
        EXPECT(r.err.starts_with("tona " + args[0] + ": "));
        const size_t first = r.err.find('\n');
        EXPECT(r.err.substr(first + 1) == command_usage(args[0]));  // one error line, then the usage
    }
}

void test_which_arguments_are_paths() {
    for (const char* path : {"/a/b", "~/x", "./x", "..", "a/b", "C:\\x", "C:/x"}) EXPECT(looks_like_path(path));
    // words keep their meaning: a prompt, an option, a slash command
    for (const char* word : {"fix", "fix the bug in a/b", "-p", "/init", ""}) EXPECT(!looks_like_path(word));
    std::ostringstream err;
    EXPECT(folder_error("fix", err, "pi") == -1 && folder_error("/init", err, "pi") == -1 && err.str().empty());
    EXPECT(folder_error(".", err, "pi") == -1);  // a folder that exists
    EXPECT(folder_error("/nonexistent/x", err, "pi") == kExitUsage);
    EXPECT(err.str().starts_with("tona pi: no such folder: /nonexistent/x\nusage: tona pi"));
}

void test_log_prints_the_end_of_the_server_log() {
    TempDir dir("client-log");
    Env env;
    env.no_systemd = true;  // a background server: the log is the file
    env.state_dir = dir.path().string();
    const Run none = exec({"log"}, env);
    EXPECT(none.code == kExitFailed && none.out.empty() && none.err.contains("no log lines yet"));
    std::ofstream log(dir.path() / "server.log");
    for (int i = 1; i <= 100; i++) log << "line " << i << "\n";
    log.close();
    const Run last = exec({"log"}, env);
    EXPECT(last.code == kExitOk && lines_of(last.out) == 40);
    EXPECT(last.out.starts_with("line 61\n") && last.out.ends_with("line 100\n"));
    const Run five = exec({"log", "-n", "5"}, env);
    EXPECT(five.out == "line 96\nline 97\nline 98\nline 99\nline 100\n");
}

}  // namespace

int main() {
    return run("client_help", [] {
        test_every_subcommand_has_a_short_usage();
        test_help_prints_the_usage_and_acts_on_nothing();
        test_an_unknown_option_is_one_line_and_the_usage();
        test_which_arguments_are_paths();
        test_log_prints_the_end_of_the_server_log();
    });
}
