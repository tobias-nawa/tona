// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Snapshots of the 2-step wizard (Languages & Coding, Recommended + More models inline, model details, options,
// advanced, running) on an invented reference PC at 80 x 24 and 120 x 32. Usage: test_tui
#include <filesystem>
#include <memory>
#include <regex>
#include <string>

#include "core/flow.h"
#include "core/module.h"
#include "core/report.h"
#include "core/ui/theme.h"
#include "testing/test_support.h"
#include "tui.h"

namespace in = tona::install;
namespace fs = std::filesystem;
using namespace tona::test;

namespace {

in::Hardware ref_pc() {
    in::Hardware h;
    h.os = "linux", h.distro = "fedora", h.cpu = "AMD Ryzen 9 9950X", h.cpu_vendor = "AuthenticAMD", h.cpu_family = 26;
    h.avx2 = true, h.avx512 = true, h.avx512_vnni = true;
    h.cores = 16, h.threads = 32, h.ram_total = static_cast<int64_t>(64e9), h.ram_avail = static_cast<int64_t>(50e9),
    h.ram_gbs = 72;
    h.kfd_access = true, h.disk_free = static_cast<int64_t>(500e9);
    in::Gpu g;
    g.pci_vendor = 0x1002, g.pci_device = 0x7590, g.vendor = "AMD", g.arch = "gfx1200";
    g.vram_total = static_cast<int64_t>(17.1e9), g.vram_used = static_cast<int64_t>(1.6e9);
    h.gpus = {g};
    return h;
}

std::string page(const std::string& dump, const std::string& name) {
    const size_t a = dump.find("=== " + name + "\n");
    if (a == std::string::npos) return {};
    const size_t b = dump.find("\n=== ", a + 1);
    return dump.substr(a, b == std::string::npos ? std::string::npos : b - a);
}

std::string dump_of(const fs::path& root, double disk_free = 500e9) {
    in::Start st;
    st.h = ref_pc();
    st.h.disk_free = static_cast<int64_t>(disk_free);
    st.module = in::find_module(st.h);
    st.match = in::match_hw_class(st.h);
    st.recommended = st.module->recommend(st.h);
    st.selection = in::default_selection(st.match.cls);
    st.settings = in::apply_selection(st.recommended, st.selection);
    in::Wizard w(std::move(st), in::Options{}, in::release_target(root.string()));
    return w.dump_all();
}

size_t count(const std::string& text, const std::regex& re) {
    return static_cast<size_t>(
        std::distance(std::sregex_iterator(text.begin(), text.end(), re), std::sregex_iterator()));
}

size_t line_count(const std::string& text) { return count(text, std::regex("\n")); }

bool lines_fit(const std::string& text, int width) {
    size_t from = 0;
    while (from < text.size()) {
        const size_t nl = text.find('\n', from);
        const std::string line = text.substr(from, nl - from);
        if (tona::install::list::text_width(line) > width) return false;
        from = nl + 1;
    }
    return true;
}

bool has_range(const std::string& text, const std::string& unit) {
    return count(text, std::regex("[0-9]+–[0-9]+ " + unit)) > 0;
}

void test_step1_page(const std::string& step1) {
    for (const char* s : {"Set up tona", "1 / 2", "Spoken languages", "English", "Deutsch", "Français", "Español",
                          "Italiano", "+ More", "Coding languages (optional)", "Python", "JS / TS", "Rust", "Go", "C#",
                          "None", "Enter continue", "Space toggle", "q quit"})
        EXPECT(step1.contains(s));
    EXPECT(!step1.contains("Other"));
    EXPECT(!step1.contains("Matched for your setup"));
    EXPECT(!step1.contains("Local AI models"));
    EXPECT(count(step1, std::regex("Set up tona")) == 1);
    EXPECT(!step1.contains("free"));  // disk space belongs on Step 2 next to Download size, not Step 1
}

void test_step2_page(const std::string& step2) {
    // One table per chosen task, the recommended models ticked, nothing else on the page
    for (const char* s :
         {"Set up tona", "2 / 2", "You chose", "Coding", "Audio to text", "Download", "Speed", "Recommended",
          "[x] Inkling 2 Mini", "Download: ", "500.0 GB free", "Enter install", "Space tick", "o options", "i details"})
        EXPECT(step2.contains(s));
    EXPECT(!step2.contains("…"));
    EXPECT(!step2.contains("OpenAI & Anthropic API") && !step2.contains("Estimated for this machine") &&
           !step2.contains("── More models") && !step2.contains("Recommended: fewest") &&
           !step2.contains("Recommended for") && !step2.contains("Score") && !step2.contains("not tested yet"));
    EXPECT(!step2.contains("Local only") && !step2.contains("c all models"));
}

void test_details_page(const std::string& details, const std::string& unit) {
    EXPECT(count(details, std::regex("[0-9]+–[0-9]+ " + unit)) == 2 && has_range(details, unit));
    EXPECT(details.contains("Writing speed: ") && details.contains("Reading speed: "));
    // what the number was built from is not for this page
    for (const char* internal : {"Anchor", "Inputs", "Range", "±", "[measured]", "--thinking"})
        EXPECT(!details.contains(internal));
    EXPECT(details.contains("License: ") && !details.contains("Licence"));
}

void test_running_page(const std::string& run, const std::string& plan_page) {
#ifdef _WIN32
    constexpr const char* kExpectedStep = "step 4 of ";
#else
    constexpr const char* kExpectedStep = "step 5 of ";
#endif
    EXPECT(run.contains("Setting up Tona") && run.contains(kExpectedStep) && !run.contains("tona setup"));
    EXPECT(run.contains("✓  Download, verify and install the signed release"));
    EXPECT(run.contains("▸  Download and verify: Cohere"));
    EXPECT(std::regex_search(run, std::regex("downloading +[█▒░]+ [0-9]+%")));
    // the total is the download of the plan the page above lists, not a constant of the staging
    std::smatch total, planned;
    EXPECT(std::regex_search(run, total, std::regex("\nTotal +[█▒░]+ [0-9]+%  [0-9.]+ GB of ([0-9.]+) GB  .* left\n")));
    EXPECT(std::regex_search(plan_page, planned, std::regex("Download: ([0-9.]+) GB")));
    EXPECT(total.size() > 1 && planned.size() > 1 && total[1] == planned[1]);
    EXPECT(run.contains("Ctrl+C stops now; finished downloads stay, the next run goes on"));
}

void test_options_page(const std::string& options, const std::string& advanced) {
    EXPECT(!options.contains("Parallel agents") && options.contains("Context per agent") && options.contains("Room") &&
           options.contains("Directory"));
    EXPECT(options.contains("Start at login") && options.contains("[ ] off"));
    EXPECT(options.contains("Unload when idle") && options.contains("[x] on"));
    EXPECT(options.contains("Server access") && options.contains("This PC (127.0.0.1)") &&
           options.contains("Network / LAN (0.0.0.0)"));
    EXPECT(options.contains("Port") && options.contains("API key"));
    EXPECT(options.contains("(•) auto") && options.contains("256K"));
    EXPECT(advanced.contains("Parallel agents"));
    EXPECT(!advanced.contains("Context per agent") && !advanced.contains("Port") && !advanced.contains("API key"));
    EXPECT(advanced.contains("Agent thinking effort") && !advanced.contains("Effort for Claude Code"));
    EXPECT(advanced.contains("Shared experts") && !advanced.contains("(OEA)"));
    EXPECT(advanced.contains("Keep the GPU clock up"));
}

std::unique_ptr<in::Wizard> wizard_on_step2() {
    in::Start st;
    st.h = ref_pc();
    st.module = in::find_module(st.h);
    st.match = in::match_hw_class(st.h);
    st.recommended = st.module->recommend(st.h);
    st.selection = in::default_selection(st.match.budget);
    st.settings = in::apply_selection(st.recommended, st.selection);
    auto w = std::make_unique<in::Wizard>(std::move(st), in::Options{},
                                          in::release_target((fs::temp_directory_path() / "tona-test-tui").string()));
    w->press(ftxui::Event::ArrowDown);       // Python chip
    w->press(ftxui::Event::Character(' '));  // select Python
    w->press(ftxui::Event::Return);          // Step 1 -> Step 2
    return w;
}

void test_step2_detail_line_and_no_color() {
    using ftxui::Event;
    auto w = wizard_on_step2();
    const std::string first = w->screen_text();
    EXPECT(line_count(first) == 24 && lines_fit(first, 80));
    EXPECT(first.contains("Inkling 2 Mini · Thinking Machines Lab · Apache-2.0"));
    EXPECT(first.contains("Tona coding test: Python 89%") && first.contains("TypeScript 90%") &&
           first.contains("Go 80%"));
    w->press(Event::ArrowDown);  // move focus to Ornith
    const std::string second = w->screen_text();
    EXPECT(second.contains("Ornith 1.5 35B · ornith-ai · MIT") && second.contains("Tona coding test: Python 67%"));

    // NO_COLOR: no color in any cell, cursor row uses reverse video, text identical
    const auto colors = [](in::Wizard& wz, bool& inverse) {
        const ftxui::Screen s = wz.screen_image();
        bool any = false;
        for (int y = 0; y < s.dimy(); y++)
            for (int x = 0; x < s.dimx(); x++) {
                const ftxui::Cell& p = s.PixelAt(x, y);
                any |= p.foreground_color != ftxui::Color::Default || p.background_color != ftxui::Color::Default;
                inverse |= p.inverted;
            }
        return any;
    };
    // Modern terminal (WT_SESSION set on Windows): blue selection color; classic Windows conhost and NO_COLOR: inverted
    EXPECT(in::use_inverted_selection(true, nullptr, nullptr, nullptr));
    EXPECT(!in::use_inverted_selection(true, "1", nullptr, nullptr));
    EXPECT(!in::use_inverted_selection(true, nullptr, "vscode", nullptr));
    EXPECT(in::use_inverted_selection(false, nullptr, nullptr, "1"));

    set_env("WT_SESSION", "1");
    bool inverse = false;
    EXPECT(colors(*w, inverse) && !inverse);
#ifdef _WIN32
    unset_env("WT_SESSION");
    unset_env("TERM_PROGRAM");
    inverse = false;
    colors(*w, inverse);
    EXPECT(inverse);
    set_env("WT_SESSION", "1");
#endif
    set_env("NO_COLOR", "1");
    const std::string plain = w->screen_text();
    inverse = false;
    EXPECT(!colors(*w, inverse) && inverse);
    unset_env("NO_COLOR");
    unset_env("WT_SESSION");
    EXPECT(plain == w->screen_text());
}

void test_pages(const char* unit) {
    const std::string dump = dump_of(fs::temp_directory_path() / "tona-test-tui");
    test_step1_page(page(dump, "1 Languages & Coding"));
    test_step2_page(page(dump, "2 Recommended"));
    test_details_page(page(dump, "Model details (i)"), unit);
    test_options_page(page(dump, "Options (o)"), page(dump, "Options (e)"));
    test_running_page(page(dump, "2 Recommended (running)"), page(dump, "2 Recommended"));
    EXPECT(page(dump, "no suitable graphics card").contains("GTX 1060"));
}

void test_mac_machine() {
    in::Hardware h = ref_pc();
    h.os = "macos", h.distro_name = "macOS 15", h.cpu = "Apple M1 Max", h.cpu_vendor = "Apple";
    in::Gpu g;
    g.vendor = "Apple", g.name = "Apple M1 Max", g.arch = "apple-m1-max", g.vram_total = static_cast<int64_t>(50e9);
    h.gpus = {g};
    h.disk_path = "/Users/x/.local/share/tona";
    in::Start st;
    st.h = h;
    st.module = in::find_module(h);
    st.match = in::match_hw_class(h);
    st.recommended = st.module->recommend(h);
    st.settings = st.recommended;
    st.selection = in::default_selection(st.match.budget);
    in::Wizard w(std::move(st), in::Options{}, in::release_target("/Users/x/.local/share/tona"));
    const std::string dump = w.dump_all();
    const std::string machine = page(dump, "Hardware");
    EXPECT(machine.contains("Apple M1 Max") && !machine.contains("Apple Apple"));
    EXPECT(machine.contains("Model class") && machine.contains("Mac, 64 GB") && !machine.contains("none of Tona's"));
    EXPECT(dump.contains("Ornith") && dump.contains("Cohere Transcribe 2.0"));
    const std::string options = page(dump, "Options (o)");
    EXPECT(options.contains("Start at login") && options.contains("Unload when idle"));
    const std::string advanced = page(dump, "Options (e)");
    // Inkling runs one conversation on a Mac while its drafter is on: the row is not offered then (the Options page
    // says that chats take turns); HIP-only knobs are hidden on Metal
    EXPECT(!advanced.contains("Parallel agents"));
    EXPECT(!advanced.contains("Shared experts") && !advanced.contains("Keep the GPU clock up"));
    EXPECT(options.contains("One chat answers at a time"));
    EXPECT(options.contains("Context per agent") && options.contains("( ) 256K") &&
           options.contains("(•) auto"));  // the Mac starts with the planner's context: its KV grows on demand
    const std::string text = in::hardware_text(h, nullptr);
    EXPECT(text.contains("free under /Users/x/.local/share/tona") && !text.contains("(?"));
}

void test_room_marks_the_current_context() {
    in::Start st;
    st.h = ref_pc();
    st.module = in::find_module(st.h);
    st.match = in::match_hw_class(st.h);
    st.recommended = st.module->recommend(st.h);
    st.selection = in::default_selection(st.match.cls);
    st.settings = in::apply_selection(st.recommended, st.selection);
    st.settings.ctx_auto = false, st.settings.ctx = 32768;
    in::Wizard w(std::move(st), in::Options{}, in::release_target("/Users/x/.local/share/tona"));
    const std::string options = page(w.dump_all(), "Options (o)");
    EXPECT(options.contains("(•) 32K") && options.contains("( ) auto") && options.contains("256K"));
    EXPECT(count(options, std::regex("Context per agent[^\n]*\\(•\\)")) == 1);
}

void test_options_and_advanced_tuning() {
    using ftxui::Event;
    auto w = wizard_on_step2();
    // Inkling runs two conversations on the AMD backend (regions of one cache): Parallel agents sits in Advanced
    EXPECT(w->settings().seqs == 2 && w->settings().ctx_auto && w->settings().ctx >= 65536);
    w->press(Event::Character('o'));  // open Options (cursor starts on Context per agent)
    EXPECT(w->screen_text().contains("Context per agent") && !w->screen_text().contains("Parallel agents"));
    w->press(Event::ArrowRight);  // auto -> 64K
    EXPECT(!w->settings().ctx_auto && w->settings().ctx == 65536);
    w->press(Event::ArrowRight);  // 64K -> 128K
    EXPECT(!w->settings().ctx_auto && w->settings().ctx == 131072);
    w->press(Event::Character('e'));  // open Advanced from Options
    EXPECT(w->screen_text().contains("Parallel agents") && w->screen_text().contains("RAM limit of the engine"));
    w->press(Event::Escape);  // back to Options
    EXPECT(w->screen_text().contains("Options"));
    w->press(Event::Escape);  // back to Step 2
    EXPECT(w->screen_text().contains("You chose"));
}

// The detail line of a recommended row says why: the chosen languages it wins; a row that is not recommended says
// nothing of the kind
void test_detail_line_says_why_a_model_is_recommended() {
    using ftxui::Event;
    auto w = wizard_on_step2();
    const std::string first = w->screen_text();  // the cursor is on the recommended model
    EXPECT(first.contains("Recommended: best in Python of the models that fit"));
    w->press(Event::ArrowDown);  // a model that is not recommended
    EXPECT(!w->screen_text().contains("Recommended: best in"));
}

void type_text(in::Wizard& w, const std::string& text) {
    for (char c : text) w.press(ftxui::Event::Character(std::string(1, c)));
}

// Options > Directory is a field for the models folder: Enter opens it (and does not leave the page), a folder the
// install must not hold or Tona cannot write is refused with the reason, a good one is taken with its free space
void test_options_models_folder_is_editable() {
    using ftxui::Event;
    TempDir dir("options-folder");
    const fs::path root = dir.path() / "root";
    fs::create_directories(root);
    std::ofstream(dir.path() / "a-file") << "x";
    in::Start st;
    st.h = ref_pc();
    st.module = in::find_module(st.h);
    st.match = in::match_hw_class(st.h);
    st.recommended = st.module->recommend(st.h);
    st.selection = in::default_selection(st.match.budget);
    st.settings = in::apply_selection(st.recommended, st.selection);
    in::Wizard w(std::move(st), in::Options{}, in::release_target(root.string()));
    w.press(Event::Return);  // step 1 -> step 2
    w.press(Event::Character('o'));
    // Directory: below Context and Room, and below Parallel agents where the backend measures more than one
    for (int i = 0; i < 6 && !w.screen_text().contains("--models-dir"); i++) w.press(Event::ArrowDown);
    EXPECT(w.screen_text().contains("install folder") && w.screen_text().contains("--models-dir"));
    EXPECT(w.screen_text().contains("Enter/Space"));  // the footer of this row
    w.press(Event::Return);
    EXPECT(w.screen_text().contains("Options") && w.screen_text().contains("type the folder"));  // not left
    w.press(Event::Escape);
    EXPECT(w.screen_text().contains("Options") && !w.screen_text().contains("type the folder"));
    EXPECT(w.settings().models_dir.empty());
    // the install folder itself is refused
    w.press(Event::Character(' '));
    for (int i = 0; i < 200; i++) w.press(Event::Backspace);
    type_text(w, root.string());
    w.press(Event::Return);
    EXPECT(w.screen_text().contains("install folder") && w.screen_text().contains("type the folder"));
    EXPECT(w.settings().models_dir.empty());
    // below a file: cannot be written
    for (int i = 0; i < 200; i++) w.press(Event::Backspace);
    type_text(w, (dir.path() / "a-file" / "models").string());
    w.press(Event::Return);
    EXPECT(w.screen_text().contains("This is a file, not a folder") && w.settings().models_dir.empty());
    // a folder that does not exist yet, below one that is writable
    for (int i = 0; i < 200; i++) w.press(Event::Backspace);
    const fs::path good = dir.path() / "big-drive" / "models";
    type_text(w, good.string());
    w.press(Event::Return);
    EXPECT(w.settings().models_dir == good.string());
    const std::string shown = w.screen_text();
    EXPECT(shown.contains("Options") && !shown.contains("type the folder") && shown.contains(" free"));
    EXPECT(!fs::exists(good));  // setup makes it with the download, not while asking
}

// The details of an audio model name the time for an hour of audio, not a decode speed it does not have
void test_audio_model_details() {
    using ftxui::Event;
    auto w = wizard_on_step2();
    for (int i = 0; i < 4; i++) w->press(Event::ArrowDown);  // the first audio row, below the four coding models
    w->press(Event::Character('i'));
    const std::string s = w->screen_text();
    EXPECT(s.contains("Cohere Transcribe 2.0") && s.contains("Speed: an hour of audio takes about "));
    EXPECT(!s.contains("unknown") && !s.contains("Writing speed"));
}

void test_step1_sizes_and_no_color() {
    in::Start st;
    st.h = ref_pc();
    st.module = in::find_module(st.h);
    st.match = in::match_hw_class(st.h);
    st.recommended = st.module->recommend(st.h);
    st.selection = in::default_selection(st.match.cls);
    st.settings = in::apply_selection(st.recommended, st.selection);
    in::Wizard w(std::move(st), in::Options{},
                 in::release_target((fs::temp_directory_path() / "tona-test-step1").string()));

    for (const auto& [cols, rows] : {std::pair{80, 24}, std::pair{120, 32}}) {
        w.set_size(cols, rows);
        const std::string colored = w.screen_text();
        EXPECT(line_count(colored) == static_cast<size_t>(rows) && lines_fit(colored, cols));
        EXPECT(colored.contains("Set up tona") && colored.contains("Spoken languages") &&
               colored.contains("Coding languages"));
        set_env("NO_COLOR", "1");
        const std::string mono = w.screen_text();
        EXPECT(mono == colored);
        const ftxui::Screen s = w.screen_image();
        bool any_color = false;
        for (int y = 0; y < s.dimy(); y++)
            for (int x = 0; x < s.dimx(); x++) {
                const ftxui::Cell& p = s.PixelAt(x, y);
                any_color |= p.foreground_color != ftxui::Color::Default || p.background_color != ftxui::Color::Default;
            }
        unset_env("NO_COLOR");
        EXPECT(!any_color);
    }
}

void test_low_disk_shows_all_models_and_warns() {
    const std::string dump = dump_of(fs::temp_directory_path() / "tona-test-low-disk", 10e9);
    const std::string step1 = page(dump, "1 Languages & Coding");
    const std::string step2 = page(dump, "2 Recommended");
    EXPECT(!step1.contains("free"));
    // Low disk space never hides a model; Step 2 keeps its tables and shows an inline space warning
    for (const char* m : {"Inkling 2 Mini", "Ornith 1.5 35B", "Qwen3.8 Flash Next Coder", "Qwen4 35B"})
        EXPECT(step2.contains(m));
    EXPECT(step2.contains("10.0 GB free") && step2.contains("Not enough disk: need "));
}

}  // namespace

int main() {
    return run("tui", [] {
        test_mac_machine();
        test_room_marks_the_current_context();
        test_options_and_advanced_tuning();
        test_detail_line_says_why_a_model_is_recommended();
        test_options_models_folder_is_editable();
        test_audio_model_details();
        test_step2_detail_line_and_no_color();
        test_low_disk_shows_all_models_and_warns();
        test_step1_sizes_and_no_color();
        test_pages("tok/s");
        return 0;
    });
}
