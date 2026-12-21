// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Progress of the download and the check (sizes, rate, remaining time, the sink) and the final page "What next"
// (fixed columns, PATH hint). No network, no model files. Usage: test_progress
#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "core/describe.h"
#include "core/progress.h"
#include "core/release_steps.h"
#include "core/space.h"
#include "testing/test_support.h"
#include "tui.h"

namespace in = tona::install;
using namespace tona::test;

namespace {

void test_formatting() {
    EXPECT(in::size_text(58e9) == "58.0 GB");
    EXPECT(in::size_text(12.34e9) == "12.3 GB");
    EXPECT(in::rate_text(45'200'000) == "45.2 MB/s");
    EXPECT(in::remaining_text(35) == "35 s");
    EXPECT(in::remaining_text(247) == "4 min 07 s");
    EXPECT(in::remaining_text(7380) == "2 h 03 min");
    const in::Progress p{in::Phase::Download, 29'000'000'000ULL, 58'000'000'000ULL};
    EXPECT(in::percent_of(p) == 50);
    EXPECT(in::percent_of({}) == 0);
}

void test_rate_and_eta() {
    in::RateMeter m;
    const uint64_t total = 100'000'000;
    for (int t = 0; t < 3; t++) m.add(t, static_cast<uint64_t>(t) * 10'000'000);
    EXPECT(m.rate() == 0 && m.remaining(total) < 0);  // 2 s of samples: not stable yet
    EXPECT(!in::progress_text({in::Phase::Download, 20'000'000, total}, m).contains("MB/s"));
    m.add(3, 30'000'000);
    EXPECT(m.rate() == 10'000'000);
    EXPECT(m.remaining(total) == 7);
    EXPECT(in::progress_text({in::Phase::Download, 30'000'000, total}, m) == "0.0 GB of 0.1 GB  10.0 MB/s  7 s left");
    // the window forgets the old speed: 30 s at 1 MB/s after the burst
    for (int s = 4; s <= 34; s++) m.add(s, 30'000'000 + static_cast<uint64_t>(s - 3) * 1'000'000);
    EXPECT(m.rate() < 1'100'000 && m.rate() > 900'000);
    m.add(35, 0);  // a restart from zero drops the samples
    EXPECT(m.rate() == 0);
    m.reset();
    EXPECT(m.rate() == 0);
}

void test_sink() {
    int n = 0;
    in::report_progress({});  // no sink: nothing happens
    in::set_progress_sink([&](const in::Progress& p) { n += static_cast<int>(p.done); });
    in::report_progress({in::Phase::Verify, 5, 10});
    EXPECT(n == 5);
    in::set_progress_sink({});
    in::report_progress({in::Phase::Verify, 5, 10});
    EXPECT(n == 5);
}

// Nothing started the server: the first row says how
void test_what_next_server_down() {
    const std::vector<std::string> down = in::what_next_lines({}, {"claude", "pi"}, false, false);
    EXPECT(down.size() == 8 && down[0].starts_with("tona start ") && down[1].starts_with("tona "));
}

// Agents that are not there share one line: one row each pushed the path hint off 24 rows
void test_what_next_missing_agents() {
    const std::vector<std::string> all = in::what_next_lines({}, {"claude", "opencode", "junie", "pi"});
    EXPECT(all.size() == 8 && all[7].ends_with("Pi"));
    const std::vector<std::string> with_app = in::what_next_lines({}, {"claude", "pi"}, true);
    EXPECT(with_app.size() == 8 && with_app[0].starts_with("tona app "));
    const std::vector<std::string> none = in::what_next_lines({}, {});
    // a release user has no checkout: the documentation is a link
    EXPECT(none.size() == 6 &&
           none[4] == "No coding agent found (Claude Code, OpenCode, Junie, Pi). Install one first:");
    EXPECT(none[5].starts_with("https://") && none[5].contains("docs/use/client.md"));
    for (const std::string& line : none) EXPECT(line.size() <= 78);
}

// The speed lines say what a person feels (writing, reading) and none of what the number was built from
void test_speed_detail_lines() {
    in::Estimate e;
    e.decode = {62, 85}, e.prefill = {1700, 2900}, e.context_tokens = 16384, e.width = 0.15;
    e.anchor = "RX 9060 XT 16 GB", e.inputs = {{"gpu-bandwidth", 315.0}};
    const std::vector<std::string> lines = in::speed_detail_lines(e);
    EXPECT(lines.size() == 2 && lines[0] == "Writing speed: 62–85 tok/s at 16K context");
    EXPECT(lines[1] == "Reading speed: 1700–2900 tok/s");
    e.decode = {}, e.unknown = {"gpu-bandwidth"};
    const std::vector<std::string> none = in::speed_detail_lines(e);
    EXPECT(none.size() == 2 && none[0] == "Writing speed: not known for this machine");
    EXPECT(none[1] == "Tona could not read the GPU memory bandwidth.");
    EXPECT(in::hour_text(17.0) == "~3.5 min" && in::hour_text(0) == "–");
}

void test_what_next() {
    const std::vector<std::string> plain = in::what_next_lines({}, {"claude", "pi"});
    EXPECT(plain.size() == 7);
    EXPECT(plain[0].starts_with("tona ") && plain[1].starts_with("tona status") && plain[2].starts_with("tona api") &&
           plain[3] == "Code with an agent against Tona");
    EXPECT(plain[4].starts_with("tona claude ~/project ") && plain[4].ends_with("Claude Code"));
    EXPECT(plain[5].ends_with("Pi") && plain[6] == "Not installed: OpenCode, Junie");
    // every description starts in the same column
    for (size_t i : {0, 1, 2, 4, 5}) EXPECT(plain[i].size() > 24 && plain[i][23] == ' ' && plain[i][24] != ' ');
    const std::vector<std::string> hint = in::path_hint("/home/u/.local/bin", "/usr/bin");
    EXPECT(!hint.empty());
    const std::vector<std::string> with = in::what_next_lines(hint, {"claude"});
    EXPECT(with.size() == 6 + 1 + hint.size() && with[6].empty() && with[7] == hint[0]);
    // the lookup uses PATH: a fake folder with one executable
    TempDir agents("agents");
    const std::string dir = agents.path().string();
#ifdef _WIN32
    std::ofstream(agents.path() / "opencode.exe") << "stub";
#else
    std::ofstream(dir + "/opencode") << "#!/bin/sh\n";
    ::chmod((dir + "/opencode").c_str(), 0755);
#endif
    set_env("PATH", dir.c_str());
    EXPECT(in::installed_agents() == std::vector<std::string>{"opencode"});
    EXPECT(in::path_hint("/home/u/.local/bin", "/usr/bin:/home/u/.local/bin").empty());
}

}  // namespace

int main() {
    return run("progress", [] {
        test_formatting();
        test_rate_and_eta();
        test_sink();
        test_what_next();
        test_speed_detail_lines();
        test_what_next_missing_agents();
        test_what_next_server_down();
        return 0;
    });
}
