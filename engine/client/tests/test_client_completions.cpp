// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// `tona completions`: shell completion scripts for bash, zsh, fish and PowerShell, plus usage errors.
#include <sstream>
#include <string>
#include <vector>

#include "client/commands/commands.h"
#include "testing/test_support.h"

using namespace tona::client;

namespace {

struct Run {
    int code = 0;
    std::string out, err;
};

Run exec(const std::vector<std::string>& args) {
    Env env;
    Services svc;
    std::ostringstream out, err;
    Io io;
    io.out = &out, io.err = &err;
    const int code = run_command(args, env, svc, io);
    return {code, out.str(), err.str()};
}

void expect_core_commands(const std::string& script) {
    for (const char* cmd : {"setup", "status", "api", "models", "use", "config", "doctor", "transcribe", "ocr", "cache",
                            "backup", "update", "completions"})
        EXPECT(script.contains(cmd));
    // Every word the program dispatches on is completed (the license spelling is an alias of licence)
    for (const std::string& word : dispatch_words())
        if (word != "license") EXPECT(script.contains(word));
}

void test_shells() {
    EXPECT(is_command("completions"));

    const Run bash = exec({"completions", "bash"});
    EXPECT(bash.code == kExitOk);
    EXPECT(bash.err.empty());
    EXPECT(bash.out.contains("complete -F _tona_completions tona"));
    EXPECT(bash.out.contains("--check"));
    expect_core_commands(bash.out);

    const Run zsh = exec({"completions", "zsh"});
    EXPECT(zsh.code == kExitOk);
    EXPECT(zsh.err.empty());
    EXPECT(zsh.out.starts_with("#compdef tona\n"));
    EXPECT(zsh.out.contains("compdef _tona tona"));
    EXPECT(zsh.out.contains("--check"));
    expect_core_commands(zsh.out);

    const Run fish = exec({"completions", "fish"});
    EXPECT(fish.code == kExitOk);
    EXPECT(fish.err.empty());
    EXPECT(fish.out.contains("complete -c tona"));
    EXPECT(fish.out.contains("-l check"));
    expect_core_commands(fish.out);

    const Run pwsh = exec({"completions", "powershell"});
    EXPECT(pwsh.code == kExitOk);
    EXPECT(pwsh.err.empty());
    EXPECT(pwsh.out.contains("Register-ArgumentCompleter -Native -CommandName tona"));
    EXPECT(pwsh.out.contains("--check"));
    expect_core_commands(pwsh.out);
}

void test_errors() {
    const Run missing = exec({"completions"});
    EXPECT(missing.code == kExitUsage);
    EXPECT(missing.out.empty());
    EXPECT(missing.err.contains("usage: tona completions"));

    const Run extra = exec({"completions", "bash", "zsh"});
    EXPECT(extra.code == kExitUsage);
    EXPECT(extra.out.empty());
    EXPECT(extra.err.contains("usage: tona completions"));

    const Run unknown = exec({"completions", "tcsh"});
    EXPECT(unknown.code == kExitUsage);
    EXPECT(unknown.out.empty());
    EXPECT(unknown.err.contains("unknown shell 'tcsh'"));

    EXPECT(usage_text().contains("tona completions bash|zsh|fish|powershell"));
}

}  // namespace

int main() {
    return tona::test::run("test_client_completions", [] {
        test_shells();
        test_errors();
    });
}
