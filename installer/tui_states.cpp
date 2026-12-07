// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Step 2 (Recommended + More models with all supported models inline) and the non-page states:
// no suitable GPU, not enough space, download failed, help.
#include <algorithm>
#include <cmath>
#include <format>

#include "core/context_plan.h"
#include "core/describe.h"
#include "core/licence.h"
#include "tui.h"
#include "tui_widgets.h"

using namespace ftxui;

namespace tona::install {

namespace {

std::string pad_left(const std::string& s, int width) {
    const int w = list::text_width(s);
    return w >= width ? ui::fit(s, width) : std::string(static_cast<size_t>(width - w), ' ') + s;
}

std::string format_int_commas(int64_t n) {
    const std::string raw = std::to_string(n);
    std::string out;
    const size_t len = raw.size();
    for (size_t i = 0; i < len; ++i) {
        if (i > 0 && (len - i) % 3 == 0) out += ',';
        out += raw[i];
    }
    return out;
}

std::string approx_decode(const Estimate& e) {
    if (e.decode.hi <= 0) return "—";
    const int64_t mid = static_cast<int64_t>(std::llround((e.decode.lo + e.decode.hi) / 2.0));
    return std::format("~{} tok/s", format_int_commas(mid));
}

std::string needs_gb_short(double size_gb, bool one_memory) {
    if (one_memory) {
        const double need = size_gb / 0.78;
        if (need > 64.0) return "needs 96 GB";
        if (need > 48.0) return "needs 64 GB";
        if (need > 32.0) return "needs 48 GB";
        if (need > 24.0) return "needs 32 GB";
        if (need > 16.0) return "needs 24 GB";
        return "needs 16 GB";
    }
    if (size_gb > 32.0) return "needs 64 GB";
    if (size_gb > 16.0) return "needs 32 GB";
    return "needs 16 GB";
}

// Short role for More models rows: clean keywords from offer.json that never clip with an ellipsis.
std::string short_role_of(const offer::ModelCard& c, int max_w) {
    std::string raw;
    if (!c.strengths.empty())
        raw = c.strengths.front().brief.empty() ? c.strengths.front().text : c.strengths.front().brief;
    if (raw.empty()) raw = c.license.name;
    if (list::text_width(raw) <= max_w) return raw;
    // Trim cleanly at a comma boundary instead of clipping mid-word with an ellipsis
    std::string out = raw;
    while (list::text_width(out) > max_w) {
        const size_t comma = out.rfind(',');
        if (comma == std::string::npos || comma == 0) break;
        out = out.substr(0, comma);
    }
    return out;
}

Element more_models_divider() { return hbox({ui::dim("── More models "), ui::rule() | flex}); }

// One calm detail line below the list: focused model write (decode) & read (prefill) speeds + license.
Element focused_detail_line(const offer::ModelCard& c, const Estimate& e, list::Fit fit, bool one_memory, int width) {
    std::string line = c.name;
    if (fit == list::Fit::TooLarge) {
        line += " · " + needs_gb_short(c.size_gb(), one_memory);
    } else if (e.decode.hi > 0) {
        const int64_t dec = static_cast<int64_t>(std::llround((e.decode.lo + e.decode.hi) / 2.0));
        line += std::format(" · ~{} tok/s write", format_int_commas(dec));
        if (e.prefill.hi > 0) {
            const int64_t pre = static_cast<int64_t>(std::llround((e.prefill.lo + e.prefill.hi) / 2.0));
            line += std::format(" · ~{} tok/s read ({})", format_int_commas(pre), context_label(e.context_tokens));
        }
    }
    if (!c.license.name.empty()) line += " · " + c.license.name;
    return ui::dim(ui::fit(line, std::max(20, width - 1)));
}

}  // namespace

Element plan_line(const std::string& prefix, const std::string& text) {
    const size_t at = text.find("(already here)");
    if (at == std::string::npos) return hbox({ui::dim(prefix), ui::plain(text)});
    return hbox({ui::dim(prefix), ui::plain(text.substr(0, at)), ui::good(text.substr(at))});
}

// The numbered steps of the plan; a step without text (the drafter, part of its model) has no row
Elements Wizard::plan_rows() const {
    Elements l;
    size_t number = 0;
    for (size_t i = 0; i < plan_.size(); i++) {
        const std::string label = step_label(plan_[i]);
        if (label.empty()) continue;
        const std::string text = label + (plan_[i].done && !label.contains("already here") ? " (done)" : "");
        number++;
        const std::vector<std::string> lines = ui::wrap_lines(text, 72);
        for (size_t k = 0; k < lines.size(); k++)
            l.push_back(plan_line(k == 0 ? std::format("{:>2}. ", number) : "    ", lines[k]));
    }
    return l;
}

// All listed models for Step 2: Recommended (preselected) first, then optional narrow-margin specialists,
// then the remaining supported models (fitting before too-large).
std::vector<SetupRec> Wizard::step2_rows() const {
    std::vector<SetupRec> rows;
    auto has_id = [&](const std::string& id) {
        return std::any_of(rows.begin(), rows.end(), [&](const SetupRec& r) { return r.model_id == id; });
    };
    for (const SetupRec& r : recs_)
        if (r.preselected && !has_id(r.model_id)) rows.push_back(r);
    for (const SetupRec& r : recs_)
        if (!r.preselected && !has_id(r.model_id)) rows.push_back(r);
    std::vector<const offer::ModelCard*> rest;
    for (const offer::ModelCard& c : offer::model_cards())
        if (c.listed && !has_id(c.id)) rest.push_back(&c);
    std::stable_sort(rest.begin(), rest.end(), [&](const offer::ModelCard* a, const offer::ModelCard* b) {
        const bool fa = model_fit(*a, st_.match.budget) != list::Fit::TooLarge;
        const bool fb = model_fit(*b, st_.match.budget) != list::Fit::TooLarge;
        return fa != fb ? fa : a->size_bytes < b->size_bytes;
    });
    for (const offer::ModelCard* c : rest) rows.push_back({c->id, short_role_of(*c, 32), false});
    return rows;
}

Element Wizard::step2_row(const SetupRec& rec, bool here, int role_w) const {
    const offer::ModelCard* c = offer::model_card(rec.model_id);
    const std::string name = c ? c->name : rec.model_id;
    const bool unfit = c && model_fit(*c, st_.match.budget) == list::Fit::TooLarge;
    const bool on = !unfit && contains(st_.selection.models, rec.model_id);
    const std::string box = unfit ? " — " : ui::box(on);
    const std::string size_str = pad_left(size_text(static_cast<double>(model_bytes(rec.model_id))), 8) + "  ";
    const std::string spd = pad_left(
        unfit ? needs_gb_short(c->size_gb(), st_.match.budget.one_memory) : approx_decode(model_estimate(rec.model_id)),
        13);
    const std::string head = ui::cursor(here) + box + " " + ui::pad(name, 16);
    const std::string role = ui::pad(rec.reason, role_w);
    Element row = here    ? ui::plain(head + role + size_str + spd)
                  : unfit ? ui::dim(head + role + size_str + spd)
                          : hbox({ui::plain(head), ui::dim(role), ui::plain(size_str + spd)});
    return ui::highlight(std::move(row), here);
}

Element Wizard::step2_download_line(const std::string& dir) const {
    const Settings applied = apply_selection(s(), st_.selection);
    const LoadSplit load = load_split(applied, dir);
    const size_t n = st_.selection.models.size();
    const std::string count = n == 1 ? "1 model" : std::format("{} models", n);
    const uint64_t free_b = static_cast<uint64_t>(std::max<int64_t>(0, st_.h.disk_free));
    const std::string free_str = size_text(static_cast<double>(free_b)) + " free";
    const std::string dl =
        load.download == 0 && n > 0
            ? std::format("0.0 GB ({}, on disk) · {}", count, free_str)
            : std::format("{} ({}) · {}", size_text(static_cast<double>(load.download)), count, free_str);
    Elements block = {hbox({ui::title("Download: "), ui::plain(dl), filler(), ui::dim("OpenAI & Anthropic API")})};
    if (load.download > 0 && !fits(applied, dir, free_b)) {
        const uint64_t need = load.download + kBufferBytes;
        const uint64_t short_by = need > free_b ? need - free_b : 0;
        block.push_back(ui::bad(std::format("Need {} more free disk space: free up space or toggle a model",
                                            size_text(static_cast<double>(short_by)))));
    }
    return vbox(std::move(block));
}

Element Wizard::review_body() {
    if (installing_) return finishing() ? finish_body() : step_rows();
    const std::vector<SetupRec> rows = step2_rows();
    const std::string speed_note = st_.h.os == "macos" ? "Estimated for this Mac" : "Estimated for this PC";
    Elements l = {ui::spread("Recommended", speed_note, cols_)};
    const int role_w = std::max(20, cols_ - 6 - 16 - 10 - 13);
    bool drew_more = false;
    for (size_t i = 0; i < rows.size(); i++) {
        if (!rows[i].preselected && !drew_more) {
            l.push_back(more_models_divider());
            drew_more = true;
        }
        l.push_back(step2_row(rows[i], static_cast<int>(i) == cursor_, role_w));
    }
    l.push_back(ui::rule());
    if (!rows.empty() && cursor_ < static_cast<int>(rows.size())) {
        if (const offer::ModelCard* cur = offer::model_card(rows[static_cast<size_t>(cursor_)].model_id))
            l.push_back(focused_detail_line(*cur, model_estimate(cur->id), model_fit(*cur, st_.match.budget),
                                            st_.match.budget.one_memory, cols_));
    }
    l.push_back(ui::blank());
    l.push_back(step2_download_line(models_dir_of(target_)));
    if (!message_.empty()) l.push_back(ui::warn(message_));
    return vbox(l);
}

bool Wizard::key_review_installing(const Event& e) {
    if (finishing()) return key_finish(e);
    if (e == Event::Character('l')) show_log_ = !show_log_;
    if (!finished_ || result_ != 0) return true;
    if (e == Event::Return) leave();
    if (e == Event::Character('k')) show_api_key_ = !show_api_key_;
    return true;
}

void Wizard::toggle_step2_cursor(const std::vector<SetupRec>& rows) {
    const std::string& id = rows[static_cast<size_t>(cursor_)].model_id;
    const offer::ModelCard* c = offer::model_card(id);
    if (c && model_fit(*c, st_.match.budget) == list::Fit::TooLarge) {
        message_ = c->name + ": " + needs_gb_short(c->size_gb(), st_.match.budget.one_memory);
        return;
    }
    toggle_model(st_.selection, id, st_.match.budget);
    s() = apply_selection(s(), st_.selection);
    resolve_context(st_.module, s());
    message_.clear();
}

bool Wizard::key_review(const Event& e) {
    if (installing_) return key_review_installing(e);
    const std::vector<SetupRec> rows = step2_rows();
    const int n = static_cast<int>(rows.size());
    if (ui::is_down(e)) return cursor_ = std::min(std::max(0, n - 1), cursor_ + 1), true;
    if (ui::is_up(e)) return cursor_ = std::max(0, cursor_ - 1), true;
    if (ui::is_space(e) && cursor_ < n) return toggle_step2_cursor(rows), true;
    if (e == Event::Character('o'))
        return options_changed(), cursor_ = 0, view_ = View::Options, message_.clear(), true;
    if (e == Event::Character('e'))
        return before_advanced_ = View::Pages, adv_cursor_ = 0, view_ = View::Advanced, message_.clear(), true;
    if (e == Event::Character('i') && cursor_ < n)
        return list_.cursor_id = rows[static_cast<size_t>(cursor_)].model_id, before_details_ = View::Pages,
               view_ = View::Details, true;
    if (e == Event::Return) {
        if (st_.selection.models.empty()) return message_ = "Choose at least one model.", true;
        s() = apply_selection(s(), st_.selection);
        options_changed();
        check_space();
        return view_ == View::NoSpace ? true : (start_install(), true);
    }
    if (ui::is_back(e)) return back(), true;
    return true;
}

Element Wizard::help_body() {
    const auto k = [](const char* key, const std::string& what) { return ui::plain(ui::pad(key, 14) + what); };
    return vbox({ui::title("Help"), ui::blank(), k("↑↓←→ / Tab", "move between choices"),
                 k("Space", "toggle a choice on or off"), k("Enter", "continue or install & start"),
                 k("o  e", "options / advanced engine tuning"), k("i", "model details"),
                 k("Esc ⌫", "back, leave a field"), k("?  q", "this help / quit"), ui::blank(), ui::title("Words"),
                 ui::plain("token          word piece, about ¾ of a word"),
                 ui::plain("write (decode) how fast the answer appears"),
                 ui::plain("read (prefill) how fast tona reads your prompt"),
                 ui::plain("speed          estimate for this machine: docs/use/installer.md#speed-estimate")});
}

Element Wizard::no_gpu_body() {
    Elements l = {ui::title("Your machine"), support_row()};
    for (Element& r : machine_rows()) l.push_back(std::move(r));
    l.push_back(ui::bad("Tona has no backend for this graphics card yet."));
    if (report_) {
        l.push_back(ui::title("Report for developers"));
        for (Element& w : ui::wrap(hardware_text(st_.h, nullptr))) l.push_back(std::move(w));
    } else {
        for (Element& r : preflight_rows()) l.push_back(std::move(r));
    }
    l.push_back(ui::blank());
    l.push_back(ui::title("What you can do now"));
    l.push_back(ui::highlight(ui::plain(ui::cursor(true) + "Quit, nothing is installed"), true));
    l.push_back(
        ui::dim("Supported: AMD RX 7700/7800 XT / 9060 XT / 9070 / R9700, NVIDIA RTX 30/40/50, Apple silicon."));
    l.push_back(ui::dim("tona changed nothing. Report for developers: key b (docs/backends/README.md)"));
    return vbox(l);
}

bool Wizard::key_no_gpu(const Event& e) {
    if (e == Event::Return || ui::is_back(e)) return leave(), true;
    if (e == Event::Character('b')) report_ = !report_;
    return true;
}

Element Wizard::no_space_body() {
    const uint64_t load = bytes_to_load(s(), models_dir_of(target_));
    Elements l = {ui::title("Your models"),
                  ui::bad("Not enough space:"),
                  ui::plain(std::format("{} {}, {} {}.", "to download", size_text(static_cast<double>(load)), "free",
                                        size_text(static_cast<double>(st_.h.disk_free)))),
                  ui::plain(std::format("{} {}.", "A buffer for conversations on the SSD comes on top:",
                                        size_text(static_cast<double>(kBufferBytes)))),
                  ui::blank(),
                  ui::title("What you can do")};
    for (size_t i = 0; i < space_opts_.size(); i++) {
        const bool here = static_cast<int>(i) == cursor_;
        l.push_back(ui::highlight(ui::plain(ui::cursor(here) + ui::fit(space_opts_[i].label, 76)), here));
        if (!space_opts_[i].note.empty()) l.push_back(ui::dim("    " + space_opts_[i].note));
    }
    if (space_opts_.empty()) l.push_back(ui::warn("None of it fits. Free some space, then p."));
    l.push_back(ui::blank());
    l.push_back(ui::dim("Nothing is downloaded before it fits."));
    return vbox(l);
}

void Wizard::check_space() {
    const std::string dir = models_dir_of(target_);
    if (target_.release && places_.empty()) places_ = find_places(dir);
    if (fits(s(), dir, static_cast<uint64_t>(st_.h.disk_free))) return;
    SpaceContext ctx;
    ctx.free_bytes = static_cast<uint64_t>(st_.h.disk_free), ctx.models_dir = dir, ctx.places = places_;
    space_opts_ = space_options(s(), st_.selection, st_.match.budget, ctx);
    view_ = View::NoSpace, cursor_ = 0;
}

void Wizard::recheck_space() {
    st_.h.disk_free = detect(target_.dir()).disk_free;
    view_ = View::Pages;
    check_space();
}

void Wizard::apply_space_option(size_t i) {
    const SpaceOption& o = space_opts_[i];
    st_.selection = o.selection;
    s() = apply_selection(s(), st_.selection);
    if (!o.place.empty()) {
        target_.models_dir = o.place + "/models";
        for (const Place& p : places_)
            if (o.place == p.path + "/tona") st_.h.disk_free = static_cast<int64_t>(p.free_bytes);
    }
    view_ = View::Pages, cursor_ = 0;
    check_space();
}

bool Wizard::key_no_space(const Event& e) {
    const int n = static_cast<int>(space_opts_.size());
    if (ui::is_down(e) && cursor_ + 1 < n) return ++cursor_, true;
    if (ui::is_up(e) && cursor_ > 0) return --cursor_, true;
    if (e == Event::Return && cursor_ < n) return apply_space_option(static_cast<size_t>(cursor_)), true;
    if (e == Event::Character('p')) return recheck_space(), true;
    if (ui::is_back(e)) return view_ = View::Pages, cursor_ = 0, true;
    return true;
}

Element Wizard::failed_body() {
    std::string why;
    {
        std::lock_guard lk(log_mu_);
        for (auto it = log_.rbegin(); it != log_.rend() && why.empty(); ++it)
            if (it->starts_with("Failed:") || it->contains("interrupted")) why = *it;
    }
    Elements l = {ui::title("Here we go"),
                  ui::bad("Download failed"),
                  ui::plain(ui::fit(why.empty() ? std::string("The connection broke.") : why, 78)),
                  ui::dim(ui::fit("What is there stays and is verified.", 79)),
                  ui::blank(),
                  step_rows(),
                  ui::blank(),
                  ui::title("What you can do")};
    const char* const en[] = {"Resume", "Quit; the next tona setup goes on"};
    for (int i = 0; i < 2; i++) l.push_back(ui::highlight(ui::plain(ui::cursor(i == cursor_) + en[i]), i == cursor_));
    l.push_back(ui::dim("Same from a shell: tona setup --models <name> --yes"));
    return vbox(l);
}

bool Wizard::key_failed(const Event& e) {
    if (ui::is_down(e) && cursor_ < 1) return ++cursor_, true;
    if (ui::is_up(e) && cursor_ > 0) return --cursor_, true;
    if (e == Event::Return) {
        if (cursor_ == 1) return leave(), true;
        if (worker_.joinable()) worker_.join();
        fetch_failed_ = false, view_ = View::Pages;
        return start_install(), true;
    }
    return true;
}

}  // namespace tona::install
