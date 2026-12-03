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

// rows: a range per model, no exact number, the one footer line
void test_models_page(const std::string& models, const std::string& footer, const std::string& unit) {
    EXPECT(count(models, std::regex("[0-9]+–[0-9]+ " + unit)) >= 3);
    EXPECT(!std::regex_search(models, std::regex("≈ [0-9]+ " + unit)));
    EXPECT(!std::regex_search(models, std::regex("[0-9]\\.[0-9] " + unit)));
    EXPECT(!models.contains("measured"));
    EXPECT(models.contains(footer));
}

// details: both rates as ranges, the inputs and the anchor line
void test_details_page(const std::string& details, const std::string& unit) {
    EXPECT(count(details, std::regex("[0-9]+–[0-9]+ " + unit)) == 2 && has_range(details, unit));
    EXPECT(details.contains("Anchor: measured on RX 9060 XT 16 GB"));
    EXPECT(details.contains("Inputs: "));
    EXPECT(details.contains("±15 %"));
}

// Go: every step listed, none cut off, the models by their names
void test_go_page(const std::string& go) {
    EXPECT(numbered_rows(go) >= 8 && !go.contains("…"));
    EXPECT(go.contains("Download and verify: Coder · 62.5 GB"));
    EXPECT(!go.contains("coder-iq1_m") && !go.contains("Fetch and verify") && !go.contains("Expert profile coder"));
    EXPECT(go.contains("What you get") && go.contains("Server      port 8662 · this PC only · not at login"));
    EXPECT(go.contains("Agents      2 · context auto"));
    EXPECT(std::regex_search(go, std::regex("Download    [0-9]+\\.[0-9] GB · ≈ ")));
    EXPECT(!go.contains("[Y/n]") && !go.contains("checked once a day"));
    EXPECT(!go.contains("Check for updates") && !go.contains("to PATH in"));  // asked on the Finish screen
    EXPECT(go.contains("Ready to set up") && go.contains("Memory      balanced · Tona"));
}

// Running: the header has no page count, finished steps a check mark, the running one its bar, then the total bar
void test_running_page(const std::string& run) {
    EXPECT(run.contains("Setting up Tona") && run.contains("step 3 of ") && !run.contains("tona setup"));
    EXPECT(!run.contains("Machine ›"));
    EXPECT(run.contains("✓  Download, verify and install the signed release"));
    EXPECT(run.contains("▸  Download and verify: Ornith") && run.contains("·  Download and verify: Bolt"));
    EXPECT(std::regex_search(run, std::regex("downloading +[█▒░]+ [0-9]+ %")));
    EXPECT(std::regex_search(run, std::regex("\nTotal +[█▒░]+ 70 %  74\\.8 GB of 106\\.3 GB  .* left\n")));
    EXPECT(run.contains("Ctrl+C ends after the step; a download resumes where it left off"));
}

// Room: no Parallel agents / Context per agent rows, shows the auto-parking hint; both sit under Advanced (e)
void test_room_page(const std::string& room, const std::string& advanced) {
    EXPECT(!room.contains("Parallel agents") && !room.contains("Context per agent"));
    EXPECT(room.contains("More agents work automatically; idle ones park in RAM/SSD (press e to tune)."));
    // one line per chosen model: the sizes are planned per model; rate of each agent and of all together
    EXPECT(room.contains("Decode on this PC, estimated"));
    EXPECT(std::regex_search(room, std::regex("Coder +2 x 128K +[0-9]+–[0-9]+ tok/s each, [0-9]+–[0-9]+ together")));
    EXPECT(std::regex_search(room, std::regex("Bolt +2 x [0-9]+K +[0-9]+–[0-9]+ tok/s each")) &&
           !room.contains("not pinned"));  // auto: 38 GB, experts pinned
    EXPECT(room.contains("Port") && !room.contains("check for a new release"));
    EXPECT(advanced.contains("Parallel agents") && advanced.contains("(•) 2"));
    EXPECT(advanced.contains("Context per agent") && advanced.contains("(•) auto") && advanced.contains("256K"));
    EXPECT(!advanced.contains("Simultaneous"));
}

// The model page follows the language page (Python, TypeScript, Rust: Ornith is strong in Rust): the purposes on top,
// the list in groups with the position, the detail line of the model under the cursor, the sums and the speed line
void test_follows_languages(const std::string& models) {
    EXPECT(models.contains("[x] ★ Coder") && models.contains("[x] ◆ Ornith") && models.contains("[x] ★ Bolt"));
    EXPECT(!models.contains("is stronger in your languages") && !models.contains("is off"));
    EXPECT(models.contains("strong: Python, JavaScript, C#"));  // the detail line of the first row
    EXPECT(std::regex_search(models, std::regex("Coder +code +62\\.5 GB +[0-9]+–[0-9]+ tok/s +✓ \\+RAM")));
    EXPECT(models.contains(" To download ") && models.contains("   Free ") && models.contains("Mbit/s"));
    EXPECT(models.contains("For 1■Coding  2■Knowledge  3–Documents") && models.contains("– coming"));
    EXPECT(models.contains("── Recommended for you · 4 ") && models.contains("1 of 4"));
    EXPECT(models.contains("/ search") && models.contains("sort recommended ▼"));
}

// A drive that holds Coder and Bolt but not Ornith too: Ornith stays off and the page says why in one line
void test_proposal_too_big() {
    const std::string models = page(dump_of(fs::temp_directory_path() / "tona-test-tui", 100e9), "Models");
    EXPECT(models.contains("[ ] ◆ Ornith") && models.contains("[x] ★ Coder"));
    EXPECT(models.contains("Ornith (21.7 GB) is off: not enough free disk"));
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
    EXPECT(t.contains("Model 001  ✓ fits") && t.contains("i details") && t.contains("To download"));
    for (int i = 0; i < 20; i++) w->press(Event::ArrowDown);
    t = w->screen_text();
    EXPECT(t.contains("21 of 50") && line_count(t) == 24 && lines_fit(t, 80));
    w->press(Event::End);
    t = w->screen_text();
    EXPECT(t.contains("50 of 50") && t.contains("── Too large for this PC · "));
    check_sort_and_search(*w);
    w->press(Event::Character('3'));  // Documents: coming, nothing switches
    EXPECT(w->screen_text().contains("Documents and images is coming."));
}

// The offer data: Space switches the model under the cursor, a purpose key switches a task with its models; a model of
// a task that is off sits under "Other purposes" and says what to do first
void test_models_keys() {
    using ftxui::Event;
    auto w = wizard_on_room();
    w->press(Event::Escape);
    EXPECT(w->screen_text().contains("[x] ★ Coder") && w->settings().model == "coder-iq1_m");
    w->press(Event::Character(' '));
    EXPECT(w->screen_text().contains("[ ] ★ Coder"));
    w->press(Event::Character(' '));
    w->press(Event::Character('2'));  // Knowledge off: Bolt and Kolibri 1.1 leave the recommended group
    std::string t = w->screen_text();
    EXPECT(t.contains("── Recommended for you · 2 ") && t.contains("── Other purposes · 2 ") &&
           t.contains("[ ]   Bolt"));
    w->press(Event::End);
    w->press(Event::Character(' '));
    EXPECT(w->screen_text().contains("Switch on its purpose first"));
    w->press(Event::Character('2'));
    EXPECT(w->screen_text().contains("── Recommended for you · 4 ") && w->screen_text().contains("[x] ★ Bolt"));
    w->press(Event::Character('i'));
    EXPECT(w->screen_text().contains("Kolibri 1.1 · 45.5 GB"));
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

void test_pages(const char* footer, const char* unit) {
    const std::string dump = dump_of(fs::temp_directory_path() / "tona-test-tui");
    test_models_page(page(dump, "Models"), footer, unit);
    test_follows_languages(page(dump, "Models"));
    test_proposal_too_big();
    test_details_page(page(dump, "Models (i)"), unit);
    test_go_page(page(dump, "Go"));
    test_room_page(page(dump, "Room"), page(dump, "Room (e)"));
    test_running_page(page(dump, "Go (running)"));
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
    st.selection = in::default_selection(st.match.cls);
    in::Wizard w(std::move(st), in::Options{}, in::release_target("/Users/x/.local/share/tona"));
    const std::string dump = w.dump_all();
    const std::string machine = page(dump, "Machine");
    EXPECT(machine.contains("Apple M1 Max") && !machine.contains("Apple Apple"));
    EXPECT(machine.contains("Your class") && machine.contains("Mac, 64 GB") && !machine.contains("none of Tona's"));
    EXPECT(!dump.contains("this PC") && !dump.contains("other PCs"));
    EXPECT(dump.contains("Ornith") && dump.contains("Bolt"));  // Metal runs Ornith and Bolt, both are offered
    const std::string room = page(dump, "Room");
    EXPECT(room.contains("Decode on this Mac") && room.contains("I work on this Mac"));
    EXPECT(!room.contains("Parallel agents") && !room.contains("Context per agent"));
    EXPECT(room.contains("More agents work automatically; idle ones park in RAM/SSD (press e to tune)."));
    EXPECT(room.contains("When it gets tight") && !room.contains("(coming)") &&
           std::regex_search(room, std::regex("Coder +1 x 32K")));
    // the Mac recommends 1 agent at 32K, and stepped dynamic KV offers multi-agent and up to 256K under Advanced (e)
    const std::string advanced = page(dump, "Room (e)");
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
    const std::string advanced = page(w.dump_all(), "Room (e)");
    EXPECT(advanced.contains("(•) 32K") && advanced.contains("( ) auto") && advanced.contains("256K"));
    EXPECT(count(advanced, std::regex("Context per agent[^\n]*\\(•\\)")) == 1);
}

std::unique_ptr<in::Wizard> wizard_on_room() {
    in::Start st;
    st.h = ref_pc();
    st.module = in::find_module(st.h);
    st.match = in::match_hw_class(st.h);
    st.recommended = st.module->recommend(st.h);
    st.selection = in::default_selection(st.match.cls);
    st.settings = in::apply_selection(st.recommended, st.selection);
    auto w = std::make_unique<in::Wizard>(std::move(st), in::Options{}, in::release_target("/tmp/tona-test-tui"));
    for (int i = 0; i < 4; i++) w->press(ftxui::Event::Return);  // Machine -> Tasks -> Languages -> Models -> Room
    return w;
}

// Tuning Parallel agents under Advanced (e) cycles seqs and re-resolves auto context live
void test_advanced_agents() {
    using ftxui::Event;
    auto w = wizard_on_room();
    for (int i = 0; i < 6; i++) w->press(Event::ArrowDown);
    EXPECT(w->screen_text().contains("Controls VRAM reserve, elastic shrink and preemption"));
    EXPECT(w->settings().seqs == 2 && w->settings().ctx_auto && w->settings().ctx == 131072);
    w->press(Event::Character('e'));  // open Advanced (cursor lands on Parallel agents)
    w->press(Event::ArrowRight);      // 2 -> 3 agents (auto stays 128K for Coder on 38 GB)
    EXPECT(w->settings().seqs == 3 && w->settings().ctx_auto && w->settings().ctx == 131072);
    EXPECT(w->screen_text().contains("(•) 3"));
    w->press(Event::ArrowRight);  // 3 -> 4 agents (auto drops to 64K so experts stay pinned)
    EXPECT(w->settings().seqs == 4 && w->settings().ctx_auto && w->settings().ctx == 65536);
    EXPECT(w->screen_text().contains("(•) 4"));
    w->press(Event::ArrowLeft);  // 4 -> 3 agents (auto resolves back to 128K)
    EXPECT(w->settings().seqs == 3 && w->settings().ctx_auto && w->settings().ctx == 131072);
    w->press(Event::Character(' '));  // Space also cycles: 3 -> 4
    EXPECT(w->settings().seqs == 4 && w->settings().ctx == 65536);
}

// Tuning Context per agent under Advanced (e) updates ctx / ctx_auto and Room's speed line
void test_advanced_context() {
    using ftxui::Event;
    auto w = wizard_on_room();
    w->press(Event::Character('e'));
    w->press(Event::ArrowRight);  // 2 -> 3
    w->press(Event::ArrowRight);  // 3 -> 4 (auto = 64K)
    w->press(Event::ArrowDown);   // move to Context per agent
    w->press(Event::ArrowRight);  // auto -> 64K
    EXPECT(!w->settings().ctx_auto && w->settings().ctx == 65536);
    w->press(Event::ArrowRight);  // 64K -> 128K
    EXPECT(!w->settings().ctx_auto && w->settings().ctx == 131072);
    EXPECT(w->screen_text().contains("(•) 128K"));
    w->press(Event::Escape);  // back to Room: speed line shows the tuned 4 x 128K
    EXPECT(std::regex_search(w->screen_text(), std::regex("Coder +4 x 128K")));
    w->press(Event::Character('e'));
    w->press(Event::ArrowDown);
    w->press(Event::ArrowRight);  // 128K -> 256K
    EXPECT(!w->settings().ctx_auto && w->settings().ctx == 262144);
    w->press(Event::ArrowRight);  // 256K -> auto (re-resolved for 4 agents: 64K)
    EXPECT(w->settings().ctx_auto && w->settings().ctx == 65536);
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
        test_pages("Decode at 16K context, estimated for this PC from GPU, RAM and CPU.", "tok/s");
        return 0;
    });
}
