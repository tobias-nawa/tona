// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The program itself and its help: every subcommand answers --help and -h, the three forms of the global help, and
// words that are neither a command nor a folder.
#include "client/tests/tona_main_rig.h"

using namespace tona::test;
using namespace tona::test::main_rig;

namespace {

// Every word of the table answers --help and -h through the program itself: exit 0, its usage, nothing started
void test_every_subcommand_answers_help() {
    Rig rig("main-help");
    for (const std::string& word : tona::client::command_names())
        for (const char* flag : {"--help", "-h"}) {
            const Result r = rig.run(word + " " + flag);
            EXPECT(r.code == 0 && !r.out.empty() && r.err.empty());
            if (word != "setup") EXPECT(r.out == tona::client::command_usage(word));
        }
    for (const char* help : {"-h", "--help", "help"}) EXPECT(has(rig.run(help).out, "usage: tona [command]"));
    // A single-dash word is no option of tona and must not be taken for an agent name
    EXPECT(has(rig.run("-x").err, "tona: unknown command '-x'"));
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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return std::fputs("usage: test_tona_main_help <path of tona>\n", stderr), 2;
    g_tona = argv[1];
    return run("tona_main_help", [] {
        test_every_subcommand_answers_help();
        test_a_path_that_is_no_folder_is_an_error();
    });
}
