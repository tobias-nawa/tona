// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The help page of the wizard of `tona setup` lists the keys of the page it was opened from, and the line under every
// page names keys that help explains. Usage: test_tui_help
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

#include "tests/tui/tui_driver.h"

using namespace tona::test;
using namespace tona::test::tui;

namespace {

// The last non-empty line of the screen: the key line
std::string footer_of(Session& s) {
    std::istringstream in(s.screen());
    std::string line, last;
    while (std::getline(in, line))
        if (line.find_first_not_of(' ') != std::string::npos) last = line;
    return last;
}

// Every key the line under the page names is on the help page opened from that page
void expect_footer_keys_in_help(Session& s, const std::string& where) {
    const std::string footer = footer_of(s);
    s.keys("?");
    const std::string help = s.screen();
    // The key of each piece is its first word; pieces are separated by two spaces
    std::vector<std::string> keys;
    for (size_t at = 0; at < footer.size();) {
        const size_t end = footer.find("  ", at);
        const std::string piece = footer.substr(at, end == std::string::npos ? std::string::npos : end - at);
        const size_t sp = piece.find(' ');
        if (!piece.empty()) keys.push_back(piece.substr(0, sp));
        at = end == std::string::npos ? footer.size() : footer.find_first_not_of(' ', end);
    }
    for (const std::string& k : keys) {
        std::string token;
        std::istringstream parts(k);
        while (std::getline(parts, token, '/'))
            if (!token.empty() && !help.contains(token)) {
                std::fprintf(stderr, "%s: the footer names \"%s\" but the help does not\n", where.c_str(),
                             token.c_str());
                EXPECT(false);
            }
    }
    s.keys("?");
}

void test_help_follows_the_page() {
    Session tasks(amd_pc());
    expect_footer_keys_in_help(tasks, "languages");
    tasks.keys("?");
    SEE(tasks, "tick or untick a choice");
    NOT_SEE(tasks, "Words");
    NOT_SEE(tasks, "show the log");
    NOT_SEE(tasks, "install what is ticked");
    tasks.keys("?");

    Session models(amd_pc());
    models.keys("enter");
    expect_footer_keys_in_help(models, "models");
    models.keys("?");
    SEE(models, "install what is ticked");
    SEE(models, "details of the model");
    SEE(models, "Words");
    NOT_SEE(models, "show the API key");
    NOT_SEE(models, "go on to the models");
}

void test_help_of_the_views() {
    Session options(amd_pc());
    options.keys("enter o");
    expect_footer_keys_in_help(options, "options");
    options.keys("?");
    SEE(options, "advanced engine tuning");
    NOT_SEE(options, "install what is ticked");
    NOT_SEE(options, "Words");

    Session advanced(amd_pc());
    advanced.keys("enter e ?");
    SEE(advanced, "type a number");
    NOT_SEE(advanced, "install what is ticked");

    Session no_gpu(nvidia_pc());
    expect_footer_keys_in_help(no_gpu, "no card");
    no_gpu.keys("?");
    SEE(no_gpu, "report for developers");
    NOT_SEE(no_gpu, "tick or untick");
}

// The line under the model page names details, help and quit; no key of the model list of `tona` is in it
void test_footers_name_what_acts() {
    Session s(amd_pc());
    s.keys("enter");
    const std::string footer = footer_of(s);
    for (const char* key : {"Enter install", "Space tick", "o options", "i details", "? help", "q quit"})
        EXPECT(footer.contains(key));
    for (const char* gone : {"search", "sort"}) EXPECT(!footer.contains(gone));
    Session first(amd_pc());
    EXPECT(footer_of(first).contains("? help"));
}

// A small terminal cuts the tables: the page says how many rows are hidden, below and (once scrolled) above
void test_a_cut_list_says_so() {
    Session s(amd_pc());
    s.wizard().set_size(80, 24);
    s.keys("down down down space enter");  // coding and knowledge on: three tables do not fit 24 rows
    SEE(s, "more below");
    NOT_SEE(s, "more above");
    SEE(s, "Enter install");  // the footer is still there
    for (int i = 0; i < 14; i++) s.keys("down");
    SEE(s, "more above");
    s.wizard().set_size(100, 60);
    NOT_SEE(s, "more below");  // everything fits: no cue
    NOT_SEE(s, "more above");
}

}  // namespace

int main() {
    return run("tui_help", [] {
        test_help_follows_the_page();
        test_help_of_the_views();
        test_footers_name_what_acts();
        test_a_cut_list_says_so();
        return 0;
    });
}
