// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Snapshots of the pages that show speed and steps: the model page, its details and the Go page, on
// an invented reference PC (the dump of the Wizard at 80 x 24). Usage: test_tui
#include <filesystem>
#include <memory>
#include <regex>
#include <string>

#include "core/flow.h"
#include "core/module.h"
#include "core/report.h"
#include "testing/list_testkit.h"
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
    h.cores = 16, h.ram_total = static_cast<int64_t>(64e9), h.ram_avail = static_cast<int64_t>(50e9), h.ram_gbs = 72;
    h.kfd_access = true, h.disk_free = static_cast<int64_t>(500e9);
    in::Gpu g;
    g.pci_vendor = 0x1002, g.pci_device = 0x7590, g.vendor = "AMD", g.arch = "gfx1200";
    g.vram_total = static_cast<int64_t>(17.1e9), g.vram_used = static_cast<int64_t>(1.6e9);
    h.gpus = {g};
    return h;
}

// The text of the pages of the dump, one string per page name ("=== Models" up to the next "===")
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

// Rows of "N. text" of the Go page: the number of the steps listed
size_t numbered_rows(const std::string& go) { return count(go, std::regex("\n\\s*[0-9]+\\. ")); }

bool has_range(const std::string& text, const std::string& unit) {
    return count(text, std::regex("[0-9]+–[0-9]+ " + unit)) > 0;
}

// rows: a range per model, no exact number, calm Quality-first columns
void test_models_page(const std::string& models, const std::string& unit) {
    EXPECT(count(models, std::regex("[0-9]+–[0-9]+ " + unit)) >= 3);
    EXPECT(!std::regex_search(models, std::regex("≈ [0-9]+ " + unit)));
    EXPECT(!std::regex_search(models, std::regex("[0-9]\\.[0-9] " + unit)));
    EXPECT(!models.contains("measured"));
    EXPECT(models.contains("Model") && models.contains("Quality") && models.contains("This PC") &&
           models.contains("Size") && models.contains("Task"));
}

// details: both rates as ranges, the inputs and the anchor line
void test_details_page(const std::string& details, const std::string& unit) {
    EXPECT(count(details, std::regex("[0-9]+–[0-9]+ " + unit)) == 2 && has_range(details, unit));
    EXPECT(details.contains("Anchor: measured on RX 9060 XT 16 GB"));
    EXPECT(details.contains("Inputs: "));
    EXPECT(details.contains("±15 %"));
}

// Review: crisp confirmation only — numbered steps, download size & ETA, licences, no surprise settings section
void test_review_page(const std::string& review) {
    EXPECT(numbered_rows(review) >= 8 && !review.contains("…"));
    EXPECT(review.contains("Download and verify: Inkling Mini ·") &&
           review.contains("Download and verify: Ornith · 21.7 GB"));
    EXPECT(!review.contains("inkling-2-mini-iq3_s") && !review.contains("Fetch and verify"));
    EXPECT(review.contains("Ready to install") && review.contains("Summary"));
    EXPECT(!review.contains("What you get") && !review.contains("Memory      balanced"));
    EXPECT(std::regex_search(review, std::regex("Download    [0-9]+\\.[0-9] GB · ≈ ")));
    EXPECT(!review.contains("[Y/n]") && !review.contains("checked once a day"));
    EXPECT(!review.contains("Check for updates") && !review.contains("to PATH in"));  // asked on the Finish screen
}

// Running: the header has no page count, finished steps a check mark, the running one its bar, then the total bar
void test_running_page(const std::string& run) {
    EXPECT(run.contains("Setting up Tona") && run.contains("step 3 of ") && !run.contains("tona setup"));
    EXPECT(!run.contains("Hardware ›"));
    EXPECT(run.contains("✓  Download, verify and install the signed release"));
    EXPECT(run.contains("▸  Download and verify: Ornith"));
    EXPECT(std::regex_search(run, std::regex("downloading +[█▒░]+ [0-9]+ %")));
    EXPECT(std::regex_search(run, std::regex("\nTotal +[█▒░]+ 70 %  74\\.8 GB of 106\\.3 GB  .* left\n")));
    EXPECT(run.contains("Ctrl+C ends after the step; a download resumes where it left off"));
}

// Options: 5 functional controls (no Memory mode 3-button picker, no static Context & agents); Advanced behind `e`
void test_options_page(const std::string& options, const std::string& advanced) {
    EXPECT(!options.contains("Parallel agents") && !options.contains("Context per agent"));
    EXPECT(!options.contains("When it gets tight") && !options.contains("work first"));
    EXPECT(options.contains("Start at login") && options.contains("[ ] off"));
    EXPECT(options.contains("Unload when idle") && options.contains("[x] on"));
    EXPECT(options.contains("Server access") && options.contains("Local only (127.0.0.1)") &&
           options.contains("Network / LAN (0.0.0.0)"));
    EXPECT(options.contains("Port") && options.contains("API key"));
    EXPECT(!options.contains("check for a new release"));
    EXPECT(advanced.contains("Parallel agents") && advanced.contains("(•) 2"));
    EXPECT(advanced.contains("Context per agent") && advanced.contains("(•) auto") && advanced.contains("256K"));
    EXPECT(!advanced.contains("Simultaneous"));
}

// The model page follows Tasks & Languages: calm 1-list view showing all 6 launch models (Inkling Mini, Bolt,
// Coder, Ornith, Kolibri 1.1, Ministral 3 14B), Quality before This PC and Size, and the 2-line detail strip
void test_follows_languages(const std::string& models) {
    EXPECT(models.contains("[x] Inkling Mini") && models.contains("[x] Ornith"));
    EXPECT(models.contains("Coder") && models.contains("Bolt") && models.contains("Kolibri 1.1") &&
           models.contains("Ministral 3 14B") && models.contains("Qwen4 35B"));
    EXPECT(!models.contains("is stronger in your languages") && !models.contains("is off"));
    EXPECT(models.contains("To download ") && models.contains("Free ") && models.contains("Mbit/s"));
    EXPECT(models.contains("1 of 7"));
    EXPECT(models.contains("/ search") && models.contains("sort recommended ▼"));
}

// A drive with limited space keeps Inkling Mini and Ornith off if a proposed model does not fit
void test_proposal_too_big() {
    const std::string models = page(dump_of(fs::temp_directory_path() / "tona-test-tui", 35e9), "2 Models");
    EXPECT(models.contains("[x] Inkling Mini") && models.contains("[x] Ornith"));
    EXPECT(!models.contains("add it with the space bar"));
}

std::unique_ptr<in::Wizard> wizard_on_room();

std::unique_ptr<in::Wizard> wizard_on_models(int cols, int rows) {
    auto w = wizard_on_room();
    w->press(ftxui::Event::Escape);  // Room -> Models
    w->use_models(synthetic_models(50));
    w->set_size(cols, rows);
    return w;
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

// Sort with s, search with / (q is text there), Enter keeps the search, Esc clears it
void check_sort_and_search(in::Wizard& wz) {
    using ftxui::Event;
    auto* w = &wz;
    w->press(Event::Home);
    w->press(Event::Character('s'));
    EXPECT(w->screen_text().contains("sort size ▼"));
    w->press(Event::Character('/'));
    for (const char c : std::string("model-04")) w->press(Event::Character(c));
    const std::string t = w->screen_text();
    EXPECT(t.contains("/ model-04▏") && t.contains("1 of 10") && t.contains("type to search"));
    w->press(Event::Character('q'));  // text in the search, not quit
    EXPECT(w->screen_text().contains("/ model-04q▏") && w->screen_text().contains("0 of 0"));
    w->press(Event::Backspace);
    w->press(Event::Return);
    EXPECT(!w->screen_text().contains("type to search") && w->screen_text().contains("1 of 10"));
    w->press(Event::Escape);  // clears the search; the page stays
    EXPECT(w->screen_text().contains("1 of 50") && !w->screen_text().contains("/ model"));
}

// 50 models at 80 x 24: the window holds 24 rows with the headers, the scrollbar and the position; keys move,
// search and sort, and the page never grows
void test_models_80x24() {
    using ftxui::Event;
    auto w = wizard_on_models(80, 24);
    std::string t = w->screen_text();
    EXPECT(line_count(t) == 24 && lines_fit(t, 80));
    EXPECT(t.contains("── Recommended for you · ") && t.contains("1 of 50") && t.contains("┃"));
    EXPECT(t.contains("Model 001") && t.contains("i details") && t.contains("To download"));
    for (int i = 0; i < 20; i++) w->press(Event::ArrowDown);
    t = w->screen_text();
    EXPECT(t.contains("21 of 50") && line_count(t) == 24 && lines_fit(t, 80));
    w->press(Event::End);
    t = w->screen_text();
    EXPECT(t.contains("50 of 50") && t.contains("── Too large for this machine · "));
    check_sort_and_search(*w);
}

// The offer data: Space switches any catalog model under the cursor (including Inkling Mini); `i` shows details
void test_models_keys() {
    using ftxui::Event;
    auto w = wizard_on_room();
    w->press(Event::Escape);
    EXPECT(w->screen_text().contains("[x] Inkling Mini") && w->settings().model == "inkling-2-mini-iq3_s");
    w->press(Event::Character(' '));
    EXPECT(w->screen_text().contains("[ ] Inkling Mini"));
    w->press(Event::Character(' '));
    EXPECT(w->screen_text().contains("1 of 7") && w->screen_text().contains("Ministral 3 14B"));
    w->press(Event::End);
    w->press(Event::Character('i'));
    EXPECT(w->screen_text().contains("GB"));
}

// 132 x 32: the detail pane stands beside the list and the list takes the height
void test_models_132x32() {
    auto w = wizard_on_models(132, 32);
    const std::string t = w->screen_text();
    EXPECT(line_count(t) == 32 && lines_fit(t, 132));
    EXPECT(t.contains("Our pick for knowledge label") && t.contains("│") && t.contains("Licence   MIT"));
    EXPECT(t.contains("Fit       ✓ all in graphics memory") && t.contains("on 16 GB VRAM, 64 GB RAM"));
    EXPECT(!t.contains("Model 001  ✓"));  // the detail line under the list belongs to the narrow page
    EXPECT(t.contains("1 of 50"));
}

// NO_COLOR: no color in any cell, the cursor row is inverse; with color it has the selection background
void test_models_no_color() {
    const auto colors = [](in::Wizard& w, bool& inverse) {
        const ftxui::Screen s = w.screen_image();
        bool any = false;
        for (int y = 0; y < s.dimy(); y++)
            for (int x = 0; x < s.dimx(); x++) {
                const ftxui::Cell& p = s.PixelAt(x, y);
                any |= p.foreground_color != ftxui::Color::Default || p.background_color != ftxui::Color::Default;
                inverse |= p.inverted;
            }
        return any;
    };
    for (const auto& [cols, rows] : {std::pair{80, 24}, std::pair{132, 32}}) {
        auto w = wizard_on_models(cols, rows);
        bool inverse = false;
        EXPECT(colors(*w, inverse));  // with color
        set_env("NO_COLOR", "1");
        const std::string plain = w->screen_text();
        inverse = false;
        EXPECT(!colors(*w, inverse) && inverse);
        unset_env("NO_COLOR");
        EXPECT(plain == w->screen_text());  // the same words with and without color
    }
}

void test_pages(const char* unit) {
    const std::string dump = dump_of(fs::temp_directory_path() / "tona-test-tui");
    test_models_page(page(dump, "2 Models"), unit);
    test_follows_languages(page(dump, "2 Models"));
    test_proposal_too_big();
    test_details_page(page(dump, "2 Models (i)"), unit);
    test_review_page(page(dump, "4 Review"));
    test_options_page(page(dump, "3 Options"), page(dump, "3 Options (e)"));
    test_running_page(page(dump, "4 Review (running)"));
}

// A Mac: the chip name is not shown twice, and the plan text names the real folder and no "?" for the drive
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
    EXPECT(machine.contains("Your class") && machine.contains("Mac, 64 GB") && !machine.contains("none of Tona's"));
    EXPECT(dump.contains("Ornith") && dump.contains("Bolt"));  // Metal runs Ornith and Bolt, both are offered
    const std::string options = page(dump, "3 Options");
    EXPECT(options.contains("Start at login") && options.contains("Unload when idle"));
    EXPECT(!options.contains("Parallel agents") && !options.contains("Context per agent"));
    // the Mac recommends 1 agent at 32K, and stepped dynamic KV offers multi-agent and up to 256K under Advanced (e)
    const std::string advanced = page(dump, "3 Options (e)");
    EXPECT(advanced.contains("Parallel agents") && advanced.contains("(•) 1"));
    EXPECT(advanced.contains("Context per agent") && advanced.contains("(•) 32K") && advanced.contains("256K") &&
           !advanced.contains(") auto"));
    const std::string text = in::hardware_text(h, nullptr);
    EXPECT(text.contains("free under /Users/x/.local/share/tona") && !text.contains("(?"));
}

// A size that is no radio (a hand-written configuration) is listed and marked under Advanced (e), never an empty choice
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
    const std::string advanced = page(w.dump_all(), "3 Options (e)");
    EXPECT(advanced.contains("(•) 32K") && advanced.contains("( ) auto") && advanced.contains("256K"));
    EXPECT(count(advanced, std::regex("Context per agent[^\n]*\\(•\\)")) == 1);
}

std::unique_ptr<in::Wizard> wizard_on_room() {
    in::Start st;
    st.h = ref_pc();
    st.module = in::find_module(st.h);
    st.match = in::match_hw_class(st.h);
    st.recommended = st.module->recommend(st.h);
    st.selection = in::default_selection(st.match.budget);
    st.settings = in::apply_selection(st.recommended, st.selection);
    auto w = std::make_unique<in::Wizard>(std::move(st), in::Options{}, in::release_target("/tmp/tona-test-tui"));
    for (int i = 0; i < 2; i++) w->press(ftxui::Event::Return);  // Tasks -> Models -> Options
    return w;
}

// Tuning Parallel agents under Advanced (e) cycles seqs and re-resolves auto context live
void test_advanced_agents() {
    using ftxui::Event;
    auto w = wizard_on_room();
    EXPECT(w->settings().seqs == 2 && w->settings().ctx_auto && w->settings().ctx >= 65536);
    w->press(Event::Character('e'));  // open Advanced (cursor lands on Parallel agents)
    w->press(Event::ArrowRight);      // 2 -> 3 agents
    EXPECT(w->settings().seqs == 3 && w->settings().ctx_auto);
    EXPECT(w->screen_text().contains("(•) 3"));
    w->press(Event::ArrowRight);  // 3 -> 4 agents
    EXPECT(w->settings().seqs == 4 && w->settings().ctx_auto);
    EXPECT(w->screen_text().contains("(•) 4"));
    w->press(Event::ArrowLeft);  // 4 -> 3 agents
    EXPECT(w->settings().seqs == 3 && w->settings().ctx_auto);
    w->press(Event::Character(' '));  // Space also cycles: 3 -> 4
    EXPECT(w->settings().seqs == 4);
}

// Tuning Context per agent under Advanced (e) updates ctx / ctx_auto
void test_advanced_context() {
    using ftxui::Event;
    auto w = wizard_on_room();
    w->press(Event::Character('e'));
    w->press(Event::ArrowRight);  // 2 -> 3
    w->press(Event::ArrowRight);  // 3 -> 4
    w->press(Event::ArrowDown);   // move to Context per agent
    w->press(Event::ArrowRight);  // auto -> 64K
    EXPECT(!w->settings().ctx_auto && w->settings().ctx == 65536);
    w->press(Event::ArrowRight);  // 64K -> 128K
    EXPECT(!w->settings().ctx_auto && w->settings().ctx == 131072);
    EXPECT(w->screen_text().contains("(•) 128K"));
    w->press(Event::Escape);
    w->press(Event::Character('e'));
    w->press(Event::ArrowDown);
    w->press(Event::ArrowRight);  // 128K -> 256K
    EXPECT(!w->settings().ctx_auto && w->settings().ctx == 262144);
    w->press(Event::ArrowRight);  // 256K -> auto
    EXPECT(w->settings().ctx_auto && w->settings().ctx >= 65536);
}

// Interactive TTY welcome screen shows the canonical 5-line 20x10 Tuna mark; non-interactive omits it
void test_welcome_tuna_mark() {
    in::Start st;
    st.h = ref_pc();
    st.module = in::find_module(st.h);
    st.match = in::match_hw_class(st.h);
    st.recommended = st.module->recommend(st.h);
    st.selection = in::default_selection(st.match.cls);
    st.settings = in::apply_selection(st.recommended, st.selection);
    in::Wizard w(std::move(st), in::Options{},
                 in::release_target((fs::temp_directory_path() / "tona-test-tuna").string()));

    // Default (non-interactive): no Tuna mark
    EXPECT(!w.screen_text().contains("▄      ▄██"));

    // Interactive TTY at 80x24 and 120x32: shows Tuna mark without clipping any task or language section
    w.set_interactive(true);
    for (const auto& [cols, rows] : {std::pair{80, 24}, std::pair{120, 32}}) {
        w.set_size(cols, rows);
        const std::string colored = w.screen_text();
        EXPECT(line_count(colored) == static_cast<size_t>(rows) && lines_fit(colored, cols));
        EXPECT(colored.contains("What do you want to do?") && colored.contains("Coding languages") &&
               colored.contains("Knowledge languages"));
        set_env("NO_COLOR", "1");
        const std::string mono = w.screen_text();
        EXPECT(mono.contains(" ▄      ▄██") && mono.contains("  ▀█▄ █▄██████▄▄") &&
               mono.contains("    ██████████████▄") && mono.contains("  ▄█▀ ▀███████████▀▀") &&
               mono.contains(" ▀       ▀█ ▀▀▀▀"));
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

}  // namespace

int main() {
    return run("tui", [] {
        test_mac_machine();
        test_room_marks_the_current_context();
        test_advanced_agents();
        test_advanced_context();
        test_models_80x24();
        test_models_keys();
        test_models_132x32();
        test_models_no_color();
        test_welcome_tuna_mark();
        test_pages("tok/s");
        return 0;
    });
}
