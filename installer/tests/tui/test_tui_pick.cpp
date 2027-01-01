// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The model page of `tona setup` (Step 2): two winners for two languages, a red language with its mark, one tick across
// tables, no score on screen, 80 and 160 columns, NO_COLOR, mouse and keys.
#include <algorithm>
#include <memory>
#include <regex>
#include <string>
#include <vector>

#include "tests/tui/tui_driver.h"

namespace tt = tona::test::tui;
namespace in = tona::install;
using namespace tona::test;
using tt::Session;

namespace {

size_t line_count(const std::string& s) { return static_cast<size_t>(std::count(s.begin(), s.end(), '\n')); }

// The screen has no line wider than `cols` glyphs
bool lines_fit(const std::string& s, int cols) {
    size_t from = 0;
    while (from <= s.size()) {
        const size_t to = s.find('\n', from);
        const std::string line = s.substr(from, to == std::string::npos ? std::string::npos : to - from);
        int w = 0;
        for (const char c : line) w += (static_cast<unsigned char>(c) & 0xC0) != 0x80;
        if (w > cols) return false;
        if (to == std::string::npos) break;
        from = to + 1;
    }
    return true;
}

// Python and C# chosen: Inkling wins Python, Ornith wins C#, both are recommended and ticked
void test_two_winners() {
    Session s(tt::amd_pc());
    s.keys("down space down space enter");
    SEE(s, "You chose  Spoken: English  ·  Coding: Python, C#");
    const std::string screen = s.screen();
    const size_t coding = screen.find("Coding  ");
    const size_t audio = screen.find("Audio to text  ", coding);
    EXPECT(coding != std::string::npos && audio != std::string::npos);
    const std::string table = screen.substr(coding, audio - coding);
    EXPECT(std::regex_search(table, std::regex("\\[x\\] Inkling 2 Mini +Recommended")));
    EXPECT(std::regex_search(table, std::regex("\\[x\\] Ornith 1.5 35B +Recommended")));
    EXPECT(std::regex_search(table, std::regex("\\[ \\] Qwen4 35B +[0-9.]+ GB")));
}

// Rust chosen: the Coder solved 0 of 10, far behind the best model: red, and marked so that NO_COLOR shows it too
void test_red_language_has_a_mark() {
    Session s(tt::amd_pc());
    s.keys("down right right space enter");
    SEE(s, "Coding: Rust");
    s.keys("down down down");  // the Coder is the last row of the coding table
    SEE(s, "Qwen3.8 Flash Next Coder · Qwen, compressed by ISTA-DASLab");
    SEE(s, "Rust 0% ✗");
    NOT_SEE(s, "Python 72% ✗");
    // The colors: Rust red, the other tested languages grey
    const ftxui::Screen img = s.wizard().screen_image();
    bool red_found = false;
    for (int y = 0; y < img.dimy(); y++)
        for (int x = 0; x + 5 < img.dimx(); x++)
            if (img.PixelAt(x, y).character == "R" && img.PixelAt(x + 1, y).character == "u" &&
                img.PixelAt(x + 2, y).character == "s")
                red_found |= img.PixelAt(x, y).foreground_color == ftxui::Color::Red;
    EXPECT(red_found);
    // NO_COLOR: no color anywhere, the mark stays
    set_env("NO_COLOR", "1");
    SEE(s, "Rust 0% ✗");
    const ftxui::Screen mono = s.wizard().screen_image();
    bool any = false;
    for (int y = 0; y < mono.dimy(); y++)
        for (int x = 0; x < mono.dimx(); x++)
            any |= mono.PixelAt(x, y).foreground_color != ftxui::Color::Default ||
                   mono.PixelAt(x, y).background_color != ftxui::Color::Default;
    unset_env("NO_COLOR");
    EXPECT(!any);
}

// A model in two tables has one tick: ticking it in the first shows it in the second
void test_one_tick_across_tables() {
    // Coding and knowledge both chosen (the settings of an earlier setup): the pages keep both tables
    const TempDir dir("tui-pick-both");
    in::Start st;
    st.h = tt::amd_pc();
    st.module = in::find_module(st.h);
    st.match = in::match_hw_class(st.h);
    st.recommended = st.module->recommend(st.h);
    st.selection = in::default_selection(st.match.budget);
    st.settings = in::apply_selection(st.recommended, st.selection);
    st.had_conf = true;
    in::Wizard w(std::move(st), in::Options{}, in::release_target((dir.path() / "root").string()));
    const auto keys = [&w](const std::string& k) {
        for (const ftxui::Event& e : tt::parse_keys(k)) w.press(e);
    };
    w.set_size(80, 40);
    for (int i = 0; i < 3 && !w.screen_text().contains("You chose"); i++) keys("enter");
    const std::string before = w.screen_text();
    EXPECT(before.contains("[x] Inkling 2 Mini"));
    keys("space");  // cursor on Inkling (the first row) -> untick
    const std::string after = w.screen_text();
    EXPECT(after.contains("[ ] Inkling 2 Mini") && !after.contains("[x] Inkling 2 Mini"));  // in both tables
    keys("space");
    EXPECT(!w.screen_text().contains("[ ] Inkling 2 Mini"));
}

void test_no_score_and_speaker_row() {
    Session s(tt::amd_pc());
    s.wizard().set_size(80, 40);
    s.keys("down space enter");
    const std::string screen = s.screen();
    EXPECT(!screen.contains("Score") && !screen.contains("score") &&
           !std::regex_search(screen, std::regex("[0-9]+/[0-9]+")));
    EXPECT(screen.contains("Speaker labels (Nemotron 3 Diarization)"));
    s.keys("down down down down down down down down down down down down down down down up");  // the last row, then the
                                                                                              // speaker row above it
    SEE(s, "Nemotron 3 Diarization · NVIDIA · OpenMDW-1.1");
    SEE(s, "[x] Speaker labels");  // ticked from the start, with the model for the text
    s.keys("space");
    SEE(s, "[ ] Speaker labels");
    s.keys("space");
    SEE(s, "[x] Speaker labels");
    // Without a model for the text there is nothing to label: the tick goes with it and does not come back alone
    s.keys("up up space");
    SEE(s, "[ ] Cohere Transcribe 2.0");
    SEE(s, "[ ] Speaker labels");
    s.keys("down down space");
    SEE(s, "Speaker labels need a model for audio to text.");
    SEE(s, "[ ] Speaker labels");
}

void test_widths() {
    for (const int cols : {80, 160}) {
        Session s(tt::amd_pc());
        s.wizard().set_size(cols, 40);
        s.keys("down space down space enter");
        const std::string screen = s.screen();
        EXPECT(line_count(screen) == 40 && lines_fit(screen, cols));
        EXPECT(screen.contains("Audio to text") && screen.contains("1 h of audio takes") &&
               screen.contains("Speaker labels (Nemotron 3 Diarization)"));
        // The tables use the whole width: the speed column ends at the right edge
        if (cols == 160) {
            EXPECT(std::regex_search(screen, std::regex("~[0-9]+ tok/s\\n")));
            EXPECT(std::regex_search(screen, std::regex("Qwen3.8 Flash Next Coder +[0-9.]+ GB")));
        }
    }
}

// Click on the tick of a row ticks it; a click on the name only moves the focus; keys do the same
void test_mouse_and_keys() {
    using ftxui::Event;
    Session s(tt::amd_pc());
    s.keys("down space enter");
    const auto click = [&](int x, int y) {
        ftxui::Mouse m;
        m.button = ftxui::Mouse::Left, m.motion = ftxui::Mouse::Pressed, m.x = x, m.y = y;
        s.wizard().press(Event::Mouse("", m));
    };
    const std::string screen = s.screen();
    // find the line of Qwen4 in the coding table
    int row = 0, y = 0;
    for (size_t from = 0, to; (to = screen.find('\n', from)) != std::string::npos; from = to + 1, y++)
        if (screen.substr(from, to - from).contains("Qwen4 35B")) {
            row = y;
            break;
        }
    EXPECT(row > 0);
    click(20, row);  // the name: focus only
    EXPECT(s.screen().contains("▸ [ ] Qwen4 35B"));
    click(3, row);  // the tick
    EXPECT(s.screen().contains("[x] Qwen4 35B"));
    s.keys("space");
    EXPECT(s.screen().contains("[ ] Qwen4 35B"));
}

// The wizard over the settings of an earlier setup that chose `models`; `named` are the models of the command line
std::unique_ptr<in::Wizard> second_run(const TempDir& dir, std::vector<std::string> models, bool named) {
    in::Start st;
    st.h = tt::amd_pc();
    st.module = in::find_module(st.h);
    st.match = in::match_hw_class(st.h);
    st.recommended = st.module->recommend(st.h);
    st.selection = in::default_selection(st.match.budget);
    st.selection.models = models;
    st.settings = in::apply_selection(st.recommended, st.selection);
    st.had_conf = true;
    in::Options o;
    if (named) o.named.models = std::move(models);
    return std::make_unique<in::Wizard>(std::move(st), o, in::release_target((dir.path() / "root").string()));
}

// Settings of an earlier setup without audio models still start with both ticked; models named on the command line are
// taken as they are
void test_audio_ticked_over_earlier_settings() {
    const TempDir dir("tui-pick-second-run");
    const auto step2 = [](in::Wizard& w) {
        w.set_size(80, 40);
        for (int i = 0; i < 3 && !w.screen_text().contains("You chose"); i++) w.press(ftxui::Event::Return);
        return w.screen_text();
    };
    const std::string earlier = step2(*second_run(dir, {"inkling-2-mini-iq3_s"}, false));
    // a file without models of its own gets the first-run defaults, so the audio models are ticked
    EXPECT(earlier.contains("[x] Cohere Transcribe 2.0") && earlier.contains("[x] Speaker labels"));
    const std::string named = step2(*second_run(dir, {"inkling-2-mini-iq3_s"}, true));
    EXPECT(named.contains("[x] Inkling 2 Mini") && named.contains("[ ] Cohere Transcribe 2.0") &&
           named.contains("[ ] Speaker labels"));
}

}  // namespace

int main() {
    return run("tui_pick", [] {
        test_two_winners();
        test_red_language_has_a_mark();
        test_one_tick_across_tables();
        test_no_score_and_speaker_row();
        test_audio_ticked_over_earlier_settings();
        test_widths();
        test_mouse_and_keys();
        return 0;
    });
}
