// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// base/unknown_env.h: the line for a TONA_* variable that nothing reads. The wrong names are built from parts so that
// the scan of tools/known_env.py does not count this file as a reader of them.
#include <string>

#include "base/unknown_env.h"
#include "testing/test_support.h"

namespace {

std::vector<std::string> lines_for(const std::vector<std::string>& entries) {
    std::vector<const char*> env;
    env.reserve(entries.size() + 1);
    for (const std::string& e : entries) env.push_back(e.c_str());
    env.push_back(nullptr);
    return tona::env::unknown_lines(env.data());
}

void test_known_names_are_silent() {
    EXPECT(tona::env::is_known("TONA_PORT") && tona::env::is_known("TONA_KV_FORMAT"));
    EXPECT(lines_for({"TONA_PORT=8662", "TONA_KV_FORMAT=int8"}).empty());
    EXPECT(std::is_sorted(std::begin(tona::env::kKnownNames), std::end(tona::env::kKnownNames),
                          [](const char* a, const char* b) { return std::strcmp(a, b) < 0; }));
}

void test_other_components_and_other_prefixes_are_not_reported() {
    // the client, the app, the installer, test hooks, and anything that is not ours
    EXPECT(lines_for({"TONA_START_CMD=x", "TONA_PARENT_PIPE=5", "TONA_TEST_VALUE=1", "HOME=/x", "PATH=/bin"}).empty());
    EXPECT(lines_for({"TONA_=1", "TONA", "NOT_TONA_X=1"}).empty());
}

void test_an_unknown_name_is_reported_without_its_value() {
    const std::string old_name = std::string("TONA_INKLING_") + "KV";
    const auto lines = lines_for({old_name + "=secret-value"});
    EXPECT(lines.size() == 1);
    EXPECT(lines[0] == "Unknown setting " + old_name + ": ignored (see docs/use/environment.md)");
    EXPECT(!lines[0].contains("secret"));
}

void test_a_typo_names_the_close_match() {
    const std::string typo = std::string("TONA_KV_") + "FORMAT_";
    const auto lines = lines_for({typo + "=1"});
    EXPECT(lines.size() == 1 && lines[0].contains("did you mean TONA_KV_FORMAT?"));
    EXPECT(tona::env::close_match(std::string("TONA_KV_") + "FROMAT") == "TONA_KV_FORMAT");  // two letters swapped
}

void test_many_unknown_names_end_in_one_summary_line() {
    std::vector<std::string> entries;
    entries.reserve(12);
    for (int i = 0; i < 12; ++i) entries.push_back(std::string("TONA_ZZZ_NOTHING_") + std::to_string(i) + "=1");
    const auto lines = lines_for(entries);
    EXPECT(lines.size() == 9 && lines.back() == "and 4 more unknown TONA_ settings: ignored");
}

}  // namespace

int main() {
    return tona::test::run("test_unknown_env", [] {
        test_known_names_are_silent();
        test_other_components_and_other_prefixes_are_not_reported();
        test_an_unknown_name_is_reported_without_its_value();
        test_a_typo_names_the_close_match();
        test_many_unknown_names_end_in_one_summary_line();
    });
}
