// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Step 2: one table per chosen task, the recommended models ticked, and under the tables what the focused model did in
// Tona's own test, language by language (chosen languages green, one far behind the best model red and marked).
#include <algorithm>
#include <cmath>
#include <format>

#include "core/describe.h"
#include "core/setup/score.h"
#include "core/space.h"
#include "tui.h"
#include "tui_widgets.h"

using namespace ftxui;

namespace tona::install {

namespace {

constexpr int kTickW = 6;                            // cursor, "[x]" and a space
constexpr int kRecW = 13;                            // "Recommended" and a space
constexpr int kSizeW = 9;                            // "62.5 GB" right aligned and a space
constexpr int kSpeedMinW = 20;                       // "1 h of audio takes" is the longest column title and a gap
constexpr int kNameMaxW = 52;                        // the name column grows with the terminal up to this width
constexpr int kChrome = 4;                           // title, two rules and the key line of the frame
constexpr int kDetailRows = 4;                       // name line, the reason of a recommendation, two lines of tests
constexpr int kFixedRows = 1 + 1 + kDetailRows + 1;  // You chose, rule, detail, download line
constexpr int kRoomyRows = 30;                       // from this height a blank line follows "You chose"

std::string right(const std::string& s, int width) {
    const int w = list::text_width(s);
    return w >= width ? ui::fit(s, width) : std::string(static_cast<size_t>(width - w), ' ') + s;
}

// Why a model is ticked as the recommendation: the chosen languages it wins, or the default when no language applies
std::string recommendation_reason(const std::string& task, const RankedModel& m) {
    // One reader, no language to choose: nothing was compared, so the line says what the model is
    if (task == "documents") return "Recommended: the only document reader that fits your memory";
    if (m.recommended_for.empty()) {
        if (task == "coding") return "Recommended: default coding pick for your memory";
        return "Recommended: best speed and memory fit; no test applies to your choice";
    }
    std::string names;
    for (size_t i = 0; i < m.recommended_for.size(); ++i)
        names += (i == 0 ? "" : i + 1 == m.recommended_for.size() ? " and " : ", ") + m.recommended_for[i];
    return "Recommended: best in " + names + " of the models that fit";
}

std::string with_commas(int64_t n) {
    const std::string raw = std::to_string(n);
    std::string out;
    for (size_t i = 0; i < raw.size(); ++i) {
        if (i > 0 && (raw.size() - i) % 3 == 0) out += ',';
        out += raw[i];
    }
    return out;
}

std::string task_title(const std::string& task) {
    if (task == "coding") return "Coding";
    if (task == "knowledge") return "Knowledge";
    if (task == "documents") return "Read scanned documents";
    return "Audio to text";
}

std::string join(const std::vector<std::string>& v) {
    std::string out;
    for (const std::string& s : v) out += (out.empty() ? "" : ", ") + s;
    return out;
}

std::string label_of(const std::string& task, const std::string& id) {
    if (task == "coding")
        for (const offer::Language& l : offer::languages())
            if (l.id == id) return l.label;
    return setup_detail::english_label(id);
}

// A piece of a line with its role
struct Seg {
    std::string text;
    Role role = Role::Plain;
};

Element line_of(const std::vector<Seg>& segs) {
    Elements parts;
    for (const Seg& s : segs) parts.push_back(ui::paint(s.text, s.role));
    return hbox(std::move(parts));
}

// The segments cut into lines of at most `width` glyphs, at the segment borders
std::vector<std::vector<Seg>> wrap_segs(const std::vector<Seg>& segs, int width) {
    std::vector<std::vector<Seg>> lines(1);
    int used = 0;
    for (const Seg& s : segs) {
        const int w = list::text_width(s.text);
        if (used > 0 && used + w > width) lines.emplace_back(), used = 0;
        lines.back().push_back(s);
        used += w;
    }
    return lines;
}

// The test line of a model: the measured line of a document reader, else the share per language test
std::vector<Seg> test_segs(const PickRow& r) {
    std::vector<Seg> segs = {{std::format("Tona {} test: ", r.task), Role::Dim}};
    // A document reader has one test for all languages: the card's measured line says it
    const auto measured = std::ranges::find_if(
        r.card->strengths, [](const offer::Remark& m) { return m.basis == offer::Basis::Measured; });
    if (r.task == "documents" && measured != r.card->strengths.end())
        segs.push_back({measured->brief.empty() ? measured->text : measured->brief, Role::Plain});
    else if (r.ranked->tests.empty())
        segs.push_back({"not tested yet", Role::Dim});
    for (size_t i = 0; i < r.ranked->tests.size(); ++i) {
        const LangTest& t = r.ranked->tests[i];
        // The mark carries the meaning without color
        segs.push_back({std::format("{} {}%{}", t.label, t.pct, t.distant ? " ✗" : ""), t.distant  ? Role::Bad
                                                                                        : t.chosen ? Role::Ok
                                                                                                   : Role::Dim});
        if (i + 1 < r.ranked->tests.size()) segs.push_back({" · ", Role::Dim});
    }
    return segs;
}

}  // namespace

PickPage Wizard::pick_page() const {
    PickPage page;
    page.tables = rank_tasks(st_.selection, st_.match.budget);
    const offer::ModelCard* speaker = speaker_label_model();
    for (size_t t = 0; t < page.tables.size(); ++t) {
        const TaskTable& table = page.tables[t];
        for (const RankedModel& m : table.rows) page.rows.push_back({table.task, &m, m.card});
        const bool fits = speaker && model_fit(*speaker, st_.match.budget) != list::Fit::TooLarge;
        if (table.task == "transcription" && !table.rows.empty() && fits) page.rows.push_back({"", nullptr, speaker});
    }
    return page;
}

std::vector<Seg> pick_chose_line(const Selection& sel) {
    std::vector<Seg> out = {{"You chose  ", Role::Dim}};
    const auto add = [&](const std::string& title, const std::string& task, const std::vector<std::string>& ids) {
        if (ids.empty()) return;
        std::vector<std::string> names;
        names.reserve(ids.size());
        for (const std::string& id : ids) names.push_back(label_of(task, id));
        if (out.size() > 1) out.push_back({"  ·  ", Role::Dim});
        out.push_back({title + ": " + join(names), Role::Plain});
    };
    // The words and the order of the first page: the user ticked spoken and coding languages, not model sections
    add("Spoken", "knowledge", sel.knowledge_languages);  // the recording model is ranked by them too
    if (contains(sel.tasks, "coding")) add("Coding", "coding", sel.languages);
    return out;
}

std::string Wizard::pick_speed_text(const PickRow& r) const {
    if (!r.ranked) return "";
    if (r.task == "transcription") return hour_text(r.ranked->speed);
    if (r.task == "documents") return page_text(r.ranked->speed);
    const Estimate e = model_estimate(r.card->id);
    if (e.decode.hi <= 0) return "–";
    return std::format("~{} tok/s", with_commas(std::llround((e.decode.lo + e.decode.hi) / 2.0)));
}

Element Wizard::pick_header(const std::string& task, int name_w, int speed_w) const {
    const std::string speed = task == "transcription" ? "1 h of audio takes"
                              : task == "documents"   ? "1 page takes"
                                                      : "Speed";
    return hbox({ui::plain(std::string(kTickW, ' ')), ui::title(ui::pad(task_title(task), name_w + kRecW)),
                 ui::dim(right("Download", kSizeW - 1) + " "), ui::dim(right(speed, speed_w))});
}

// "also in Knowledge" / "also in Coding" for a model that two chosen tasks offer; empty otherwise
std::string Wizard::also_in(const PickRow& r) const {
    const bool coding = r.task == "coding";
    if (!coding && r.task != "knowledge") return "";
    const char* other = coding ? "knowledge" : "coding";
    if (!contains(st_.selection.tasks, other)) return "";
    return contains(fitting_models(other, st_.match.budget), r.card->id)
               ? coding ? "also in Knowledge" : "also in Coding"
               : "";
}

Element Wizard::pick_row(const PickRow& r, bool here, int name_w, int speed_w) const {
    const bool on = contains(st_.selection.models, r.card->id);
    const std::string head = ui::cursor(here) + ui::box(on) + " ";
    // What still downloads, as the total under the table counts it: a model that is on disk says so
    const LoadSplit split = model_split(r.card->id, models_dir_of(target_));
    const std::string left = split.download == 0 && split.here > 0 ? "on disk" : size_text(double(split.download));
    const std::string size = right(left, kSizeW - 1) + " ";
    Elements cells = {ui::plain(head)};
    if (!r.ranked) {
        // One cell over the name and the "Recommended" column
        const std::string lead = "Speaker labels";
        const int span = name_w + kRecW;
        cells.push_back(ui::plain(lead));
        cells.push_back(ui::dim(ui::pad(" (" + r.card->name + ")", std::max(0, span - list::text_width(lead)))));
        cells.push_back(ui::plain(size));
        cells.push_back(ui::plain(std::string(static_cast<size_t>(speed_w), ' ')));
    } else {
        // A model in both tables has one tick: the row says where else it stands. It takes the room of the empty
        // "Recommended" column, and on a recommended row only what the name leaves free
        const std::string also = also_in(r);
        const int room = r.ranked->recommended ? name_w : name_w + kRecW;
        const bool says = !also.empty() && list::text_width(r.card->name) + 2 + list::text_width(also) <= room;
        const std::string name_cell = ui::pad(r.card->name, says ? list::text_width(r.card->name) : name_w);
        cells.push_back(ui::plain(name_cell));
        if (says) cells.push_back(ui::dim(ui::pad("  " + also, room - list::text_width(r.card->name))));
        // Green on the blue of the focused row cannot be read: there the word takes the color of the row
        const std::string word = ui::pad("Recommended", kRecW);
        if (!(says && !r.ranked->recommended))
            cells.push_back(r.ranked->recommended ? (here ? ui::plain(word) : ui::good(word))
                                                  : ui::plain(std::string(kRecW, ' ')));
        cells.push_back(ui::plain(size));
        cells.push_back(ui::plain(right(pick_speed_text(r), speed_w)));
    }
    return ui::highlight(hbox(std::move(cells)), here);
}

Elements Wizard::pick_detail(const PickRow& r, int width) const {
    Elements out;
    std::string rest;
    if (!r.card->maker.empty()) rest += " · " + r.card->maker;
    if (!r.card->license.name.empty()) rest += " · " + r.card->license.name;
    out.push_back(
        hbox({ui::title(r.card->name), ui::dim(ui::fit(rest, std::max(10, width - list::text_width(r.card->name))))}));
    if (!r.ranked) {
        out.push_back(ui::dim("Speaker 1, Speaker 2 in the text"));
        return out;
    }
    if (r.ranked->recommended)
        out.push_back(ui::dim(ui::fit(recommendation_reason(r.task, *r.ranked), std::max(10, width))));
    const std::vector<Seg> segs = test_segs(r);
    for (const std::vector<Seg>& line : wrap_segs(segs, width))
        if (static_cast<int>(out.size()) < kDetailRows) out.push_back(line_of(line));
    return out;
}

// Keeps the focused row inside the window of `rows` lines of the list
int Wizard::pick_window(int focus_line, int total, int rows) {
    pick_scroll_ = std::clamp(pick_scroll_, 0, std::max(0, total - rows));
    if (focus_line < pick_scroll_ + 1) pick_scroll_ = std::max(0, focus_line - 1);
    if (focus_line >= pick_scroll_ + rows) pick_scroll_ = focus_line - rows + 1;
    return std::clamp(pick_scroll_, 0, std::max(0, total - rows));
}

uint64_t Wizard::selected_download() const { return load_split(selected_settings(), models_dir_of(target_)).download; }

bool Wizard::pick_short_of_space() const {
    const LoadSplit load = load_split(selected_settings(), models_dir_of(target_));
    return load.download > 0 && !fits(selected_settings(), models_dir_of(target_),
                                      static_cast<uint64_t>(std::max<int64_t>(0, st_.h.disk_free)));
}

Element Wizard::pick_download_line() const {
    const std::string dir = models_dir_of(target_);
    const Settings applied = selected_settings();
    const LoadSplit load = load_split(applied, dir);
    const size_t n = st_.selection.models.size();
    const std::string count = n == 1 ? "1 model" : std::format("{} models", n);
    const uint64_t free_b = static_cast<uint64_t>(std::max<int64_t>(0, st_.h.disk_free));
    const std::string dl = load.download == 0 && n > 0
                               ? std::format("0.0 GB ({}, on disk)", count)
                               : std::format("{} ({})", size_text(static_cast<double>(load.download)), count);
    Elements block = {
        hbox({ui::title("Download: "), ui::plain(dl + "  ·  " + size_text(static_cast<double>(free_b)) + " free")})};
    if (pick_short_of_space()) {
        for (const std::string& w : ui::wrap_lines(
                 "Not enough disk: " + disk_need_text(load.download, free_b) + ". Free up space or untick a model.",
                 std::max(40, cols_ - 2)))
            block.push_back(ui::bad(w));
    }
    return vbox(std::move(block));
}

// The list lines of all tables, a header before the first row of each; `hits` says which row a line shows
Elements Wizard::pick_lines(const PickPage& page, int name_w, int speed_w, std::vector<int>& hits, int& focus_line) {
    Elements lines;
    std::string last;
    for (size_t i = 0; i < page.rows.size(); ++i) {
        const PickRow& r = page.rows[i];
        if (r.ranked && r.task != last)
            lines.push_back(pick_header(r.task, name_w, speed_w)), hits.push_back(-1), last = r.task;
        if (static_cast<int>(i) == cursor_) focus_line = static_cast<int>(lines.size());
        lines.push_back(pick_row(r, static_cast<int>(i) == cursor_, name_w, speed_w));
        hits.push_back(static_cast<int>(i));
    }
    return lines;
}

// What stands above the download line: models that stay off for lack of disk, and why Enter did nothing
Elements Wizard::pick_notes() const {
    Elements notes;
    for (const std::string& id : unfit_)
        if (const offer::ModelCard* c = offer::model_card(id);
            c && !contains(st_.selection.models, id) && notes.size() < 2)
            notes.push_back(ui::warn(ui::fit(std::format(" {} ({}) is off: not enough free disk", c->name,
                                                         size_text(static_cast<double>(model_bytes(c->id)))),
                                             cols_ - 2)));
    if (!message_.empty()) notes.push_back(ui::warn(message_));
    return notes;
}

Element Wizard::pick_body() {
    const PickPage page = pick_page();
    pick_rows_ = static_cast<int>(page.rows.size());
    cursor_ = std::clamp(cursor_, 0, std::max(0, pick_rows_ - 1));
    const int name_w = std::clamp(cols_ - kTickW - kRecW - kSizeW - kSpeedMinW, 24, kNameMaxW);
    const int speed_w = kSpeedMinW;  // the numbers stay next to the names; a wide terminal shows more detail instead
    std::vector<int> hits;
    int focus_line = 0;
    const Elements lines = pick_lines(page, name_w, speed_w, hits, focus_line);
    Elements notes = pick_notes();
    const bool gap = rows_ >= kRoomyRows;
    const int avail = std::max(3, rows_ - kChrome - kFixedRows - (gap ? 1 : 0) - static_cast<int>(notes.size()) -
                                      (pick_short_of_space() ? 1 : 0));
    // Rows that do not fit are cut with a line that says so: the audio table is not simply missing
    const int total = static_cast<int>(lines.size());
    const int shown = total > avail ? avail - 1 : avail;
    const int top = pick_window(focus_line, total, shown);
    Elements out = {line_of(pick_chose_line(st_.selection))};
    pick_hits_.assign(1, -1);
    if (gap) out.push_back(ui::blank()), pick_hits_.push_back(-1);
    for (int i = top; i < std::min(total, top + shown); ++i)
        out.push_back(lines[static_cast<size_t>(i)]), pick_hits_.push_back(hits[static_cast<size_t>(i)]);
    if (total > avail) {
        const int below = total - (top + shown);
        std::string cue = top > 0 ? std::format("↑ {} more above", top) : "";
        if (below > 0) cue += std::string(cue.empty() ? "" : "  ") + std::format("↓ {} more below", below);
        out.push_back(ui::dim("  " + cue)), pick_hits_.push_back(-1);
    }
    if (page.rows.empty()) out.push_back(ui::warn("No model fits this machine."));
    out.push_back(filler());
    out.push_back(ui::rule());
    if (cursor_ < pick_rows_)
        for (Element& e : pick_detail(page.rows[static_cast<size_t>(cursor_)], cols_ - 1)) out.push_back(std::move(e));
    out.push_back(filler());
    for (Element& e : notes) out.push_back(std::move(e));
    out.push_back(pick_download_line());
    return vbox(std::move(out));
}

// A model of the audio table is ticked: the speaker-label model alone writes no text
bool Wizard::audio_text_ticked() const { return tona::install::audio_text_ticked(st_.selection); }

// A recording needs a model for the text, and its speakers are named only with the speaker-label model (recommend.h)
void Wizard::tick_audio_defaults() {
    tona::install::tick_audio_defaults(st_.selection, recs_, st_.match.budget);
    sync_selection_settings();
    resolve_context(st_.module, s());
}

void Wizard::pick_toggle(const PickRow& r) {
    const offer::ModelCard* speaker = speaker_label_model();
    const auto labels_ticked = [&] { return speaker && contains(st_.selection.models, speaker->id); };
    if (speaker && r.card->id == speaker->id && !labels_ticked() && !audio_text_ticked()) {
        message_ = "Speaker labels need a model for audio to text.";
        return;
    }
    if (toggle_model(st_.selection, r.card->id, st_.match.budget)) {
        // Without a model for the text there is nothing to label
        if (labels_ticked() && !audio_text_ticked()) toggle_model(st_.selection, speaker->id, st_.match.budget);
        if (is_document_model(r.card->id)) documents_declined_ = !contains(st_.selection.models, r.card->id);
        message_.clear(), sync_selection_settings(), resolve_context(st_.module, s());
        return;
    }
    message_ = "This model cannot be ticked.";
}

bool Wizard::key_pick(const Event& e) {
    const PickPage page = pick_page();
    const int n = static_cast<int>(page.rows.size());
    if (ui::is_down(e)) return cursor_ = std::min(std::max(0, n - 1), cursor_ + 1), true;
    if (ui::is_up(e)) return cursor_ = std::max(0, cursor_ - 1), true;
    if (e == Event::Home) return cursor_ = 0, true;
    if (e == Event::End) return cursor_ = std::max(0, n - 1), true;
    if (ui::is_space(e) && cursor_ < n) return pick_toggle(page.rows[static_cast<size_t>(cursor_)]), true;
    return false;
}

// A click on the tick column ticks the model, a click anywhere else on a row moves the focus there
bool Wizard::mouse_pick(const Event& e) {
    Event ev = e;
    const Mouse& m = ev.mouse();
    if (m.button != Mouse::Left || m.motion != Mouse::Pressed) return true;
    const int line = m.y - 2;  // the frame takes the title and a rule
    if (line < 0 || line >= static_cast<int>(pick_hits_.size()) || pick_hits_[static_cast<size_t>(line)] < 0)
        return true;
    const PickPage page = pick_page();
    const int idx = pick_hits_[static_cast<size_t>(line)];
    if (idx >= static_cast<int>(page.rows.size())) return true;
    cursor_ = idx;
    if (m.x < kTickW) pick_toggle(page.rows[static_cast<size_t>(idx)]);
    return true;
}

}  // namespace tona::install
