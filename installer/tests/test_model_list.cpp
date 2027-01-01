// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The shared model list without a terminal: score, groups, order, cursor, window, scrollbar, search and sort, on 50
// synthetic models. Usage: test_model_list
#include <algorithm>
#include <set>

#include "core/ui/model_list.h"
#include "core/ui/theme.h"
#include "testing/list_testkit.h"
#include "testing/test_support.h"

using namespace tona::install;
using namespace tona::test;

namespace {

list::Input key(list::Input::Code c, const char* text = "") { return {c, text}; }

std::string joined(const list::Line& line) {
    std::string s;
    for (const list::Cell& c : line.cells) s += c.text;
    return s;
}

int header_count(const list::ListView& v) {
    return static_cast<int>(
        std::count_if(v.rows.begin(), v.rows.end(), [](const list::Line& l) { return joined(l).starts_with("── "); }));
}

void test_score_and_groups() {
    const list::ListInput in = synthetic_models(50);
    const list::Item& pick = in.items[0];  // recommended for coding, fits with RAM
    EXPECT(list::rank_of(pick, in.purposes) == list::Rank::Recommended);
    EXPECT(list::score(pick, in.purposes) == 0.9);               // 1.0 purpose x 0.9 fit x 1.0 pick
    EXPECT(list::score(in.items[6], in.purposes) == 0.9 * 0.9);  // alternative
    EXPECT(list::score(in.items[1], in.purposes) == 1.0);        // pick, all in VRAM
    EXPECT(list::group_of(pick, in.purposes) == list::Group::Recommended);
    EXPECT(list::group_of(in.items[3], in.purposes) == list::Group::TooLarge);  // fit 3 = too large
    list::Item other = in.items[2];                                             // vision: no chosen purpose
    other.fit = list::Fit::Vram, other.status = list::Status::Offered;
    EXPECT(list::group_of(other, in.purposes) == list::Group::OtherPurposes);
    EXPECT(list::score(other, in.purposes) == 0.3 * 0.8);
    list::Item coming = in.items[12];  // coding, fit 0, status offered by default
    coming.status = list::Status::Coming, coming.fit = list::Fit::Vram, coming.recommended_for.clear();
    EXPECT(list::group_of(coming, in.purposes) == list::Group::Coming);
}

void test_fit_rule() {
    EXPECT(list::fit_for(10, 64, 16, false, false) == list::Fit::Vram);  // up to 90 % of graphics memory
    EXPECT(list::fit_for(30, 64, 16, false, false) == list::Fit::Ram);
    EXPECT(list::fit_for(70, 64, 16, false, false) == list::Fit::Tight);  // 72 GB room, 2 GB left
    EXPECT(list::fit_for(80, 64, 16, false, false) == list::Fit::TooLarge);
    EXPECT(list::fit_for(80, 64, 16, false, true) == list::Fit::Tight);  // the offer of the class runs by definition
    EXPECT(list::fit_for(20, 32, 26, true, true) == list::Fit::Vram);    // a Mac counts its one memory
    EXPECT(list::fit_for(58, 32, 26, true, true) == list::Fit::Tight);   // and streams the rest from the SSD
    EXPECT(list::fit_for(500, 0, 0, false, false) == list::Fit::Ram);    // memory unknown
}

void test_order_is_by_group() {
    const list::ListInput in = synthetic_models(50);
    list::ListState st;
    const std::vector<int> shown = list::order(in, st);
    EXPECT(shown.size() == 50);
    for (size_t i = 1; i < shown.size(); i++)
        EXPECT(list::group_of(in.items[shown[i - 1]], in.purposes) <= list::group_of(in.items[shown[i]], in.purposes));
    EXPECT(shown.front() == 1 || shown.front() == 0);  // a pick first: score 1.0 beats 0.9
    EXPECT(shown.front() == 1);
}

// The cursor moves over models only; walking down visits each model once and ends on the last
void test_cursor_skips_headers() {
    const list::ListInput in = synthetic_models(50);
    list::ListState st;
    list::ListView v = list::layout(in, st, 80, 15);
    std::set<std::string> seen{st.cursor_id};
    for (int i = 0; i < 80; i++) {
        list::handle_key(in, st, key(list::Input::Down));
        v = list::layout(in, st, 80, 15);
        seen.insert(st.cursor_id);
        EXPECT(v.current && v.current->id == st.cursor_id);
        EXPECT(std::count_if(v.rows.begin(), v.rows.end(), [](const list::Line& l) { return l.cursor; }) == 1);
    }
    EXPECT(seen.size() == 50 && v.position == 50);
    list::handle_key(in, st, key(list::Input::Home));
    EXPECT(list::layout(in, st, 80, 15).position == 1);
    list::handle_key(in, st, key(list::Input::End));
    EXPECT(list::layout(in, st, 80, 15).position == 50);
}

// A window of 15 rows holds the cursor and its header at every position; the scrollbar shows a thumb
void test_window_and_scrollbar() {
    const list::ListInput in = synthetic_models(50);
    list::ListState st;
    list::layout(in, st, 80, 15);
    for (int i = 0; i < 50; i++) {
        const list::ListView v = list::layout(in, st, 80, 15);
        EXPECT(v.rows.size() == 15);
        EXPECT(std::count_if(v.rows.begin(), v.rows.end(), [](const list::Line& l) { return l.cursor; }) == 1);
        const int thumbs = static_cast<int>(
            std::count_if(v.rows.begin(), v.rows.end(), [](const list::Line& l) { return l.bar.text == "┃"; }));
        EXPECT(thumbs >= 1 && thumbs < 15);
        for (const list::Line& l : v.rows) EXPECT(list::text_width(joined(l)) <= 78);
        list::handle_key(in, st, key(list::Input::Down));
    }
    list::handle_key(in, st, key(list::Input::Home));
    list::ListView v = list::layout(in, st, 80, 15);
    EXPECT(joined(v.rows[0]).starts_with("── Recommended for you · "));
    EXPECT(v.rows[0].bar.text == "┃");  // at the top the thumb is at the top
    list::handle_key(in, st, key(list::Input::End));
    v = list::layout(in, st, 80, 15);
    EXPECT(v.rows.back().bar.text == "┃" && header_count(v) >= 1);
    list::handle_key(in, st, key(list::Input::PageUp));
    EXPECT(list::layout(in, st, 80, 15).position == 50 - 13);  // a page is rows - 2
    // all models in view: no scrollbar
    list::ListState tiny;
    EXPECT(list::layout(synthetic_models(3), tiny, 80, 15).rows[0].bar.text == " ");
}

// 500 models: the same window, nothing laid out outside it
void test_many_models() {
    const list::ListInput in = synthetic_models(500);
    list::ListState st;
    list::handle_key(in, st, key(list::Input::End));
    const list::ListView v = list::layout(in, st, 132, 20);
    EXPECT(v.rows.size() == 20 && v.count == 500 && v.position == 500);
}

void test_search() {
    const list::ListInput in = synthetic_models(50);
    list::ListState st;
    EXPECT(!list::handle_key(in, st, key(list::Input::Esc)));  // nothing to clear: the page goes back
    list::handle_key(in, st, key(list::Input::Text, "/"));
    EXPECT(st.typing);
    for (const char* c : {"m", "o", "d", "e", "l", " ", "0", "0", "7"})
        list::handle_key(in, st, key(list::Input::Text, c));
    list::ListView v = list::layout(in, st, 80, 15);
    EXPECT(st.query == "model 007" && v.count == 1 && v.current->name == "Model 007");
    EXPECT(joined(v.head).contains("/ model 007▏") && joined(v.head).contains("1 of 1"));
    list::handle_key(in, st, key(list::Input::Backspace));
    v = list::layout(in, st, 80, 15);
    EXPECT(st.query == "model 00" && v.count == 10);  // live count
    list::handle_key(in, st, key(list::Input::Enter));
    EXPECT(!st.typing && st.query == "model 00");
    list::handle_key(in, st, key(list::Input::Text, "j"));  // a command again, not text
    EXPECT(st.query == "model 00");
    EXPECT(list::handle_key(in, st, key(list::Input::Esc)) && st.query.empty());
    st.query = "zzz";
    v = list::layout(in, st, 80, 15);
    EXPECT(v.count == 0 && v.current == nullptr && joined(v.rows[0]).contains("No model matches “zzz”"));
    EXPECT(joined(v.head).contains("0 of 0"));
    st.query = "MIT coding";  // tokens: licence and purpose, any case
    EXPECT(list::layout(in, st, 80, 15).count > 0);
    EXPECT(list::matches(in.items[1], "know") && !list::matches(in.items[1], "know zzz"));
}

// Search and the recommended sort use one score: a search for a purpose keeps the order of the full list
void test_search_keeps_the_order() {
    const list::ListInput in = synthetic_models(50);
    list::ListState all, found;
    found.query = "model";
    EXPECT(list::order(in, all) == list::order(in, found));
    found.query = "mit";
    const std::vector<int> full = list::order(in, all), part = list::order(in, found);
    std::vector<int> expect;
    for (const int i : full)
        if (list::matches(in.items[i], "mit")) expect.push_back(i);
    EXPECT(part == expect);
}

void test_sort_and_stable_cursor() {
    const list::ListInput in = synthetic_models(50);
    list::ListState st;
    st.cursor_id = "model-030";
    list::layout(in, st, 80, 15);
    std::set<std::string> names;
    for (int s = 0; s < list::kSorts; s++) {
        list::handle_key(in, st, key(list::Input::Text, "s"));
        const list::ListView v = list::layout(in, st, 80, 15);
        EXPECT(st.cursor_id == "model-030" && v.current &&
               v.current->id == "model-030");  // the cursor stays on its model
        EXPECT(joined(v.head).contains(list::sort_label(st.sort)));
        const std::vector<int> shown = list::order(in, st);
        names.insert(in.items[shown[0]].id + list::sort_label(st.sort));
        if (st.sort == list::Sort::Size) {  // within the group by size
            const std::vector<int> o = list::order(in, st);
            for (size_t i = 1; i < o.size(); i++)
                if (list::group_of(in.items[o[i - 1]], in.purposes) == list::group_of(in.items[o[i]], in.purposes))
                    EXPECT(in.items[o[i - 1]].size_gb <= in.items[o[i]].size_gb);
        }
        if (st.sort == list::Sort::Newest) {
            EXPECT(in.items[list::order(in, st).front()].added >= 0);
        }
    }
    EXPECT(st.sort == list::Sort::Recommended);  // five presses are a full cycle
    st.hide_big = true;
    const std::vector<int> shown = list::order(in, st);
    EXPECT(std::none_of(shown.begin(), shown.end(), [&](int i) { return in.items[i].fit == list::Fit::TooLarge; }));
    EXPECT(shown.size() < 50);
}

void test_cursor_leaves_a_hidden_model() {
    const list::ListInput in = synthetic_models(50);
    list::ListState st;
    st.cursor_id = "model-003";  // too large
    st.hide_big = true;
    const list::ListView v = list::layout(in, st, 80, 15);
    EXPECT(v.current && v.current->fit != list::Fit::TooLarge && v.position == 1);
}

void test_detail() {
    const list::ListInput in = synthetic_models(50);
    list::Item m = in.items[0];
    m.facts = {{"Why", "Best measured agent", Role::Plain}};
    const std::vector<list::Line> d = list::detail(m, in, 40);
    EXPECT(joined(d[0]) == "Model 000" && joined(d[1]) == "Recommended for coding label");
    bool why = false, fit = false;
    for (const list::Line& l : d) {
        why |= joined(l).starts_with("Why       Best");
        fit |= joined(l).contains("✓ experts stream from RAM");
        EXPECT(list::text_width(joined(l)) <= 40);
    }
    EXPECT(why && fit);
    EXPECT(list::text_width(joined(list::detail_line(m, 78))) <= 78);
}

// A label as long as the label column ("Still open", 10 characters) keeps a space before its value
void test_detail_label_and_value_are_apart() {
    const list::ListInput in = synthetic_models(50);
    list::Item m = in.items[0];
    m.facts = {{"Good for", "Python", Role::Ok}, {"Still open", "Java, C++, PHP", Role::Dim}};
    bool open = false;
    for (const list::Line& l : list::detail(m, in, 60)) {
        EXPECT(!joined(l).contains("openJava"));
        open |= joined(l).starts_with("Still open Java");
    }
    EXPECT(open);
}

void test_theme() {
    EXPECT(style_of(Role::Ok).fg == 2 && style_of(Role::Tight).fg == 3 && style_of(Role::Bad).fg == 1);
    EXPECT(sgr_of(style_of(Role::Selected)) == "\x1b[97;44m");
    EXPECT(sgr_of(style_of(Role::Active)) == "\x1b[1;97;44m");
    EXPECT(sgr_of(style_of(Role::Dim)) == "\x1b[2m" && sgr_of(style_of(Role::Plain)).empty());
    // NO_COLOR: no color of any role is left, the cursor row stays visible
    const Role roles[] = {Role::Plain, Role::Title, Role::Accent, Role::Dim,      Role::Ok,    Role::Tight,
                          Role::Bad,   Role::Star,  Role::New,    Role::Selected, Role::Active};
    for (const Role r : roles) EXPECT(style_of(r, false).fg < 0 && style_of(r, false).bg < 0);
    EXPECT(style_of(Role::Selected, false).inverse && style_of(Role::Bad, false).bold);
    // Classic Windows PowerShell Blue (#012456): WT_SESSION and TERM_PROGRAM unset -> reverse video selection
    EXPECT(use_inverted_selection(true, nullptr, nullptr));
    EXPECT(use_inverted_selection(true, "", ""));
    EXPECT(!use_inverted_selection(true, "wt-session-guid", nullptr));
    EXPECT(!use_inverted_selection(true, nullptr, "vscode"));
    EXPECT(!use_inverted_selection(false, nullptr, nullptr));
    EXPECT(use_inverted_selection(false, nullptr, nullptr, "1"));
    const Style ps_sel = style_of(Role::Selected, true, true);
    const Style ps_act = style_of(Role::Active, true, true);
    EXPECT(ps_sel.inverse && ps_sel.fg < 0 && ps_sel.bg < 0 && sgr_of(ps_sel) == "\x1b[7m");
    EXPECT(ps_act.inverse && ps_act.bold && ps_act.fg < 0 && ps_act.bg < 0 && sgr_of(ps_act) == "\x1b[1;7m");
}

void test_calm_one_list_view() {
    list::ListInput in;
    in.calm = true;
    in.boxes = true;
    in.status_col = "Task";
    in.purposes = {{"coding", "Coding", "code", true}, {"knowledge", "Knowledge", "know", true}};
    list::Item rec;
    rec.id = "inkling", rec.name = "Inkling Mini", rec.purposes = {"coding"}, rec.recommended_for = {"coding"};
    rec.size_gb = 11.9, rec.speed = 70, rec.speed_text = "~70 tok/s", rec.fit = list::Fit::Vram;
    rec.quality_bars = 5, rec.quality_text = "90 %", rec.marked = true;
    rec.detail_summary = "Rust 90 % · Python 89 %", rec.detail_note = "Fits in VRAM.";
    list::Item unfit;
    unfit.id = "big", unfit.name = "Big Model", unfit.purposes = {"knowledge"};
    unfit.size_gb = 45.5, unfit.fit = list::Fit::TooLarge, unfit.unfit_text = "needs 64 GB";
    unfit.quality_bars = 5, unfit.quality_text = "DE·EN";
    in.items = {unfit, rec};
    list::ListState st;
    const list::ListView v = list::layout(in, st, 80, 6);
    EXPECT(joined(v.rows[0]).contains("Model") && joined(v.rows[0]).contains("Quality") &&
           joined(v.rows[0]).find("Quality") < joined(v.rows[0]).find("This PC"));
    EXPECT(joined(v.rows[1]).contains("[x] Inkling Mini") && joined(v.rows[1]).contains("█████") &&
           joined(v.rows[1]).contains("90 %"));
    EXPECT(joined(v.rows[2]).contains("───"));  // hairline separator between recommended and others
    EXPECT(joined(v.rows[3]).contains("—") && joined(v.rows[3]).contains("needs 64 GB"));
    const std::vector<list::Line> strip = list::detail_strip(rec, 80);
    EXPECT(strip.size() == 2 && joined(strip[0]).contains("Inkling Mini  Rust 90 %") &&
           joined(strip[1]).contains("Fits in VRAM."));
}

void test_calm_installed_grouping() {
    list::ListInput in;
    in.calm = true;
    in.boxes = false;
    in.group_installed = true;
    in.status_col = "Status";
    in.divider_label = "Available to download";
    in.purposes = {{"coding", "Coding", "code", true}};
    list::Item dl;
    dl.id = "qwen4", dl.name = "Qwen4 35B", dl.purposes = {"coding"}, dl.recommended_for = {"coding"};
    dl.size_gb = 34.9, dl.fit = list::Fit::Ram, dl.state = "to download";
    list::Item inst;
    inst.id = "ornith", inst.name = "Ornith 1.5 35B", inst.purposes = {"coding"};
    inst.size_gb = 21.7, inst.fit = list::Fit::Ram, inst.installed = true, inst.state = "installed";
    list::Item act;
    act.id = "coder", act.name = "Coder", act.purposes = {"coding"};
    act.size_gb = 62.5, act.fit = list::Fit::Ram, act.installed = true, act.active = true, act.state = "running";
    in.items = {dl, inst, act};
    list::ListState st;
    const list::ListView v = list::layout(in, st, 80, 6);
    EXPECT(joined(v.rows[1]).contains("Coder") && joined(v.rows[1]).contains("active"));
    EXPECT(joined(v.rows[2]).contains("Ornith 1.5 35B") && joined(v.rows[2]).contains("installed"));
    EXPECT(joined(v.rows[3]).contains("Available to download"));
    EXPECT(joined(v.rows[4]).contains("Qwen4 35B") && joined(v.rows[4]).contains("to download"));
}

}  // namespace

int main() {
    return run("model_list", [] {
        test_score_and_groups();
        test_fit_rule();
        test_order_is_by_group();
        test_cursor_skips_headers();
        test_window_and_scrollbar();
        test_many_models();
        test_search();
        test_search_keeps_the_order();
        test_sort_and_stable_cursor();
        test_cursor_leaves_a_hidden_model();
        test_detail();
        test_detail_label_and_value_are_apart();
        test_theme();
        test_calm_one_list_view();
        test_calm_installed_grouping();
    });
}
