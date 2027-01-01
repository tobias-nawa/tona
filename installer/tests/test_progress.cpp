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
#include "core/release/release_steps.h"
#include "core/space.h"
#include "core/ui/progress.h"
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

in::NextInfo next_info(bool has_app, bool server_up, bool command, bool agents, const std::string& path = "") {
    in::NextInfo i;
    i.has_app = has_app, i.server_up = server_up, i.tona_command = command, i.coding_agents = agents;
    i.tona_path = path;
    return i;
}

// Nothing started the server: the first row says how
void test_what_next_server_down() {
    const std::vector<std::string> down =
        in::what_next_lines({}, {"claude", "pi"}, next_info(false, false, true, true));
    EXPECT(down.size() == 8 && down[0].starts_with("tona start ") && down[1].starts_with("tona "));
}

// Agents that are not there share one line: one row each pushed the path hint off 24 rows
void test_what_next_missing_agents() {
    const std::vector<std::string> all = in::what_next_lines({}, {"claude", "opencode", "junie", "pi"});
    EXPECT(all.size() == 8 && all[7].ends_with("Pi"));
    const std::vector<std::string> with_app =
        in::what_next_lines({}, {"claude", "pi"}, next_info(true, true, true, true));
    EXPECT(with_app.size() == 8 && with_app[0].starts_with("tona app "));
    const std::vector<std::string> none = in::what_next_lines({}, {});
    // a release user has no checkout: the documentation is a link
    EXPECT(none.size() == 6 &&
           none[4] == "No coding agent found (Claude Code, OpenCode, Junie, Pi). Install one first:");
    EXPECT(none[5].starts_with("https://") && none[5].contains("docs/use/client.md"));
    for (const std::string& line : none) EXPECT(line.size() <= 78);
}

// Command tona off: no `tona ...` row works, so the page names the program instead; no agent block either
void test_what_next_without_command() {
    const std::vector<std::string> v =
        in::what_next_lines({}, {"claude"}, next_info(false, true, false, true, "/opt/tona/current/bin/tona"));
    EXPECT(v.size() == 2 && v[0].contains("Command tona is off") && v[1] == "/opt/tona/current/bin/tona status");
    for (const std::string& line : v) EXPECT(!line.starts_with("tona ") && !line.contains("Code with an agent"));
    const std::vector<std::string> down =
        in::what_next_lines({}, {}, next_info(false, false, false, true, "/opt/tona/current/bin/tona"));
    EXPECT(down.size() == 2 && down[1] == "/opt/tona/current/bin/tona start");
}

// A knowledge or audio install has no use for coding agents
void test_what_next_without_agents() {
    const std::vector<std::string> v = in::what_next_lines({}, {"claude"}, next_info(false, true, true, false));
    EXPECT(v.size() == 3 && v[0].starts_with("tona ") && v[2].starts_with("tona api"));
    for (const std::string& line : v) EXPECT(!line.contains("Claude") && !line.contains("agent against"));
}

// The last page names what runs: the chat model, the other ones that were downloaded, the audio models
void test_ready_models() {
    in::Settings s;
    s.model = "ornith-1.5-35b-a3b", s.models = {"ornith-1.5-35b-a3b", "cohere-transcribe-2.0"};
    const in::ReadyModels both = in::ready_models(s);
    EXPECT(both.also.empty() && both.audio.size() == 1 && !both.chat.empty());
    EXPECT(in::ready_headline_text(both, "http://h:1", true) == "Server http://h:1 · Model " + both.chat);
    // chat + audio: one line that fits a row, no mark of the server model (there is only one chat model)
    EXPECT(in::ready_model_rows(both).size() == 1 &&
           in::ready_model_rows(both)[0] == "Also downloaded: Cohere Transcribe 2.0");
    EXPECT(in::ready_model_rows(both)[0].size() <= 78);
    s.models = {"ornith-1.5-35b-a3b", "qwen4-35b-a3b", "cohere-transcribe-2.0"};
    const std::vector<std::string> rows = in::ready_model_rows(in::ready_models(s));
    EXPECT(rows.size() == 1 && rows[0].starts_with(both.chat + " starts with the server. Also downloaded: "));
    EXPECT(rows[0].ends_with("Cohere Transcribe 2.0"));
    // audio only: no chat model, so no "Model" with an empty name
    s.model.clear(), s.models = {"cohere-transcribe-2.0", "nemotron-3-diarization"};
    const in::ReadyModels audio = in::ready_models(s);
    EXPECT(audio.chat.empty() && audio.audio.size() == 2);
    EXPECT(in::ready_headline_text(audio, "http://h:1", true) == "Server http://h:1 · Audio to text only");
    EXPECT(in::ready_headline_text(audio, "http://h:1", false) == "Audio to text only · server not started yet");
    EXPECT(!in::ready_headline_text(audio, "http://h:1", false).contains("Model "));
    EXPECT(in::ready_model_rows(audio).size() == 1 && in::ready_model_rows(audio)[0].starts_with("Models: "));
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
    // the PATH note comes first: the commands below it work only once it is done
    EXPECT(with.size() == hint.size() + 6 && with[0] == hint[0] && with[hint.size()].starts_with("tona "));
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
        test_what_next_without_command();
        test_what_next_without_agents();
        test_ready_models();
        return 0;
    });
}
