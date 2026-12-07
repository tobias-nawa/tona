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

}  // namespace

int main(int argc, char** argv) {
    return run("client_models_view", [argc, argv] {
        g_data = argc > 1 ? argv[1] : ".";
        test_models_page_many();
        test_models_page_wide();
        test_models_no_color();
        test_models_unified_too_large();
    });
}
