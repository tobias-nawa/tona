// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The models page with many models: the window, the scrollbar, search and sort, the wide layout and NO_COLOR.
#include "client/tests/client_testkit.h"
#include "client/tests/client_viewkit.h"
#include "testing/list_testkit.h"

using namespace tona::client;
using namespace tona::test;

namespace {

std::string g_data;

UiState state(const char* status) { return view_state(status, g_data); }

// 50 models: a card per synthetic model, every third one installed
UiState many_models() {
    UiState s = state("status-decode.json");
    s.tab = Tab::Models, s.filter.fits_only = false;
    const tona::install::list::ListInput in = synthetic_models(50);
    s.offer.tasks.clear(), s.offer.cards.clear(), s.catalog.clear(), s.loaded_id.clear();
    for (const auto& p : in.purposes) s.offer.tasks.push_back({p.id, p.label, false});
    for (size_t i = 0; i < in.items.size(); i++) {
        const auto& m = in.items[i];
        ModelCard c = card(m.id, m.name, m.size_gb, {"Rust"});
        c.tasks = m.purposes, c.recommended_for = m.recommended_for, c.alternative_for = m.alternative_for;
        c.decode_tok_s = m.speed, c.speed_context = 16000, c.speed_basis = Basis::Measured,
        c.coming = m.status != tona::install::list::Status::Offered;
        if (c.coming) c.id.clear(), c.note = "being built in";
        s.offer.cards.push_back(c);
        if (!c.coming) s.catalog.push_back(info(m.id, m.id + ".gguf", i % 3 == 0));
    }
    s.ram_total_gb = 64, s.vram_total_gb = 16;
    return s;
}

// 50 models at 80 x 24: the window, the scrollbar, the position, search and sort, nothing runs off the screen
void test_models_page_many() {
    UiState s = many_models();
    Lines lines = render(s);
    expect_fits(lines, 80, 24);
    std::string t = plain(lines);
    EXPECT(has(t, "Model") && has(t, "Quality") && has(t, "1 of 50") && has(t, "┃") && has(t, "sort recommended ▼"));
    for (int i = 0; i < 30; i++) handle_key(s, {KeyCode::Down, 0});
    lines = render(s);
    expect_fits(lines, 80, 24);
    EXPECT(has(plain(lines), "31 of 50"));
    handle_key(s, {KeyCode::End, 0});
    EXPECT(has(plain(render(s)), "50 of 50"));
    handle_key(s, {KeyCode::Home, 0}), handle_key(s, {KeyCode::Char, '/'});
    for (const char c : std::string("model-04")) handle_key(s, {KeyCode::Char, c});
    t = plain(render(s));
    EXPECT(has(t, "/ model-04▏") && !has(t, "of 50") && has(t, "type to search") && has(t, "Esc clear"));
    handle_key(s, {KeyCode::Esc, 0});
    EXPECT(has(plain(render(s)), " of 50") && !s.list.typing);
    handle_key(s, {KeyCode::Char, 's'});
    EXPECT(has(plain(render(s)), "sort size ▼"));
    dump("models-50", render(s));
}

// 132 x 32: the detail pane beside the list; every line is exactly as wide as the terminal
void test_models_page_wide() {
    UiState s = many_models();
    s.width = 132, s.height = 32;
    const Lines lines = render(s);
    expect_fits(lines, 132, 32);
    const std::string t = plain(lines);
    EXPECT(has(t, "│") && has(t, "Recommended for") && has(t, "Weaker at") && has(t, "License") && has(t, "1 of 50"));
    EXPECT(!has(t, "Weaker at Rust"));  // the narrow detail lines are not drawn under the list
    dump("models-50-wide", lines);
}

// NO_COLOR: no color sequence is left on the page, the cursor row keeps its mark
void test_models_no_color() {
    for (const auto& [w, h] : {std::pair{80, 24}, std::pair{132, 32}}) {
        UiState s = many_models();
        s.width = w, s.height = h;
        const Lines lines = render(s);
        const std::string coloured = frame_text(lines, true), bare = frame_text(lines, false);
        EXPECT(has(coloured, "\x1b[3") && !has(bare, "\x1b[3") && !has(bare, "\x1b[9") && !has(bare, "\x1b[4"));
        EXPECT(has(bare, "Model") && has(bare, "1 of 50"));
    }
}

// Unified memory TooLarge rows format the Apple memory tier across all size buckets
void test_models_unified_too_large() {
    UiState s = state("status-decode.json");
    s.tab = Tab::Models, s.filter.fits_only = false, s.width = 132, s.height = 32;
    s.offer.fits_by_class = true, s.ram_total_gb = 8, s.vram_total_gb = 6;
    s.offer.tasks = {{"coding", "Coding", false}};
    s.offer.cards.clear(), s.catalog.clear(), s.loaded_id.clear();
    const double sizes[] = {10.0, 14.0, 20.0, 28.0, 40.0, 60.0};
    for (size_t i = 0; i < std::size(sizes); i++) {
        const std::string id = "big-" + std::to_string(i);
        ModelCard c = card(id, "Big " + std::to_string(i), sizes[i], {"Python"});
        c.tasks = {"coding"};
        s.offer.cards.push_back(c);
        s.catalog.push_back(info(id, id + ".gguf", false));
    }
    const std::string t = plain(render(s));
    for (const char* need : {"needs 16 GB", "needs 24 GB", "needs 32 GB", "needs 48 GB", "needs 64 GB", "needs 96 GB"})
        EXPECT(has(t, need));
}

// Three installed models, the first one loaded, and an audio model on the disk
UiState with_audio() {
    UiState s = state("status-decode.json");
    s.tab = Tab::Models, s.filter.fits_only = false, s.width = 120, s.height = 40;
    s.offer.tasks = {{"coding", "Coding", false}};
    s.offer.cards = {card("m-a", "Alpha", 10, {"Rust"}), card("m-b", "Beta", 12, {"Go"}),
                     card("nemotron-3-diarization", "Diarizer", 0.1, {})};
    s.catalog = {info("m-a", "a.gguf", true), info("m-b", "b.gguf", true),
                 info("nemotron-3-diarization", "d.gguf", true)};
    s.loaded_id = "m-a", s.server.model_file = "a.gguf";
    s.list.cursor_id = "nemotron-3-diarization";
    return s;
}

// An audio model has no switch: Enter opens no dialog, the hint line says what it is used for, and the other keys of
// its row (remove here) still work
void test_audio_model_has_no_switch() {
    UiState s = with_audio();
    EXPECT(has(plain(render(s)), "Audio models are used via tona transcribe and the app, not switched to."));
    EXPECT(!has(plain(render(s)), "Enter switches to") && !has(plain(render(s)), "Enter switch"));
    const Action a = handle_key(s, {KeyCode::Enter, 0});
    EXPECT(a.kind == ActionKind::None && s.modal == Modal::None && s.message.empty());
    handle_key(s, {KeyCode::Char, 'x'});
    EXPECT(s.modal == Modal::Confirm && s.ask == Ask::Remove && s.ask_arg == "nemotron-3-diarization");
    s.modal = Modal::None, s.ask = Ask::None;
    s.list.cursor_id = "m-b";  // a text model on the same page still switches
    handle_key(s, {KeyCode::Enter, 0});
    EXPECT(s.modal == Modal::Confirm && s.ask == Ask::SwitchModel);
}

// A search without a match leaves no row: Enter, d and x act on nothing and the footer lists no row key
void test_no_match_acts_on_nothing() {
    UiState s = with_audio();
    s.list.cursor_id = "m-b";
    for (const char c : std::string("/zzzzqq")) handle_key(s, {KeyCode::Char, c});
    handle_key(s, {KeyCode::Enter, 0});  // keeps the search
    EXPECT(has(plain(render(s)), "0 of 0") && has(plain(render(s)), "No model matches"));
    for (const Key k : {Key{KeyCode::Enter, 0}, Key{KeyCode::Char, 'd'}, Key{KeyCode::Char, 'x'}}) {
        const Action a = handle_key(s, k);
        EXPECT(a.kind == ActionKind::None && s.modal == Modal::None);
    }
    const std::string footer = plain(render(s));
    EXPECT(!has(footer, "Enter switch") && !has(footer, "x remove") && has(footer, "/ search"));
}

// The cursor row has a mark of its own (with color and without); the model that runs says "active" in the state column
void test_cursor_mark_without_color() {
    UiState s = with_audio();
    s.list.cursor_id = "m-b";
    const std::string t = frame_text(render(s), false);
    EXPECT(has(t, "▸ Beta") && !has(t, "▸ Alpha") && has(t, "active"));
    EXPECT(has(plain(render(s)), "▸ Beta"));
}

// "fits this Mac" lists nothing the row calls "needs N GB", and the column says "This Mac"
void test_mac_filter_and_header() {
    UiState s = with_audio();
    s.offer.fits_by_class = true, s.ram_total_gb = 32, s.vram_total_gb = 24, s.filter.fits_only = true;
    s.offer.cards.push_back(card("m-big", "Big", 58, {"Rust"}));
    s.catalog.push_back(info("m-big", "big.gguf", true));
    std::string t = plain(render(s));
    EXPECT(has(t, "fits this Mac") && has(t, "This Mac") && !has(t, "This PC") && !has(t, "Big") && !has(t, "needs"));
    s.filter.fits_only = false;
    t = plain(render(s));
    EXPECT(has(t, "Big") && has(t, "needs 96 GB"));
    s.offer.fits_by_class = false, s.ram_total_gb = 16, s.vram_total_gb = 8, s.filter.fits_only = true;
    EXPECT(has(plain(render(s)), "This PC") && !has(plain(render(s)), "Big"));
}

// The target of a switch says "loading N%" like the Start page, not "active" or "installed"
void test_target_row_says_loading() {
    UiState s = with_audio();
    s.switching_from = "m-a", s.switching_to = "m-b";
    s.server = parse_status(nlohmann::json::parse(read_text(g_data + "/status-loading.json")), true, "");
    s.server.model_file = "a.gguf";
    const std::string t = plain(render(s));
    EXPECT(has(t, "loading 80%") && has(t, "Esc loads Alpha again"));
    EXPECT(!has(t, "Esc cancels"));
    // what the hint promises is what Esc does: a switch back to the old model
    const Action back = handle_key(s, {KeyCode::Esc, 0});
    EXPECT(back.kind == ActionKind::SwitchModel && back.arg == "m-a");
    s.switching_from.clear();  // nothing was loaded before: there is nothing to go back to, and the hint says nothing
    EXPECT(!has(plain(render(s)), "goes back to"));
}

// The switch dialog says what the code does (the server restarts, Esc goes back and loads the old model again), names
// no duration, and shows the figures the page has for the target: its size and where it sits on this machine
void test_switch_dialog_text() {
    UiState s = with_audio();
    s.ask_arg = "m-b", s.modal = Modal::Confirm, s.ask = Ask::SwitchModel;
    std::string t = plain(render(s));
    EXPECT(has(t, "Switch to Beta?") && has(t, "The server restarts and loads the model"));
    EXPECT(has(t, "goes back to Alpha") && has(t, "12.0 GB; all in graphics memory."));
    EXPECT(!has(t, "minutes") && !has(t, "Esc cancels the load"));
    s.loaded_id.clear();
    EXPECT(!has(plain(render(s)), "goes back to"));
    s.offer.cards.push_back(card("m-big", "Big", 90, {"Rust"}));
    s.ask_arg = "m-big";
    EXPECT(has(plain(render(s)), "90.0 GB; needs 64 GB, more than this machine has"));
}

// #1470: the close dialog names what the server holds (the graphics memory of its config, its main memory) and calls
// the rest "in use": on a 16 GB card 10.5 GB were used, the server held about 6, other programs the difference. On a
// Mac the one figure of the shared memory (the page says "tona 15" there).
void test_close_dialog_memory() {
    UiState s = state("status-decode.json");
    s.modal = Modal::Close;
    s.server.mem.vram_used = 10.5e9, s.server.mem.vram_total = 17163091968.0;
    s.server.mem.ram_tona = 22e9, s.server.mem.tona_gpu = 6.4e9;
    std::string t = plain(render(s));
    EXPECT(has(t, "The server holds 6.4 GB graphics memory and 22.0 GB main memory."));
    EXPECT(has(t, "Graphics memory in use now: 10.5 of 16 GB, other programs included."));
    EXPECT(!has(t, "It then holds") && !has(t, "10.5 GB graphics"));
    s.server.mem.unified = true, s.server.mem.vram_used = 0, s.server.mem.ram_tona = 0, s.server.mem.tona_gpu = 15e9;
    t = plain(render(s));
    EXPECT(has(t, "The server holds 15.0 GB of the memory CPU and GPU share") && !has(t, "in use now"));
}

// A failed switch at 80 x 24: the reason comes last in the message and stays on the screen (a second row), the screen
// keeps its height
void test_long_message_keeps_its_reason() {
    UiState s = many_models();
    s.width = 80, s.height = 24;
    s.message =
        "Switching model: the drafter dspark-inkling-2-mini-q8_0 of inkling-2-mini-iq3_s is not installed: "
        "download it first";
    const Lines screen = render(s);
    EXPECT(screen.size() == 24);
    EXPECT(has(plain(screen), "download it first"));
    s.message = "Model loaded.";
    EXPECT(render(s).size() == 24 && has(plain(render(s)), "Model loaded."));
}

}  // namespace

int main(int argc, char** argv) {
    return run("client_models_view", [argc, argv] {
        g_data = argc > 1 ? argv[1] : ".";
        test_models_page_many();
        test_models_page_wide();
        test_models_no_color();
        test_models_unified_too_large();
        test_audio_model_has_no_switch();
        test_no_match_acts_on_nothing();
        test_cursor_mark_without_color();
        test_mac_filter_and_header();
        test_target_row_says_loading();
        test_switch_dialog_text();
        test_close_dialog_memory();
        test_long_message_keeps_its_reason();
    });
}
