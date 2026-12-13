// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Use-policy confirmation step of the guided setup: fetches and displays the publisher's live policy text before any
// model with a use policy begins downloading.
#include <algorithm>
#include <format>
#include <string>
#include <vector>

#include "core/catalog.h"
#include "core/licence.h"
#include "core/policy/use_policy.h"
#include "offer/offer.h"
#include "tui.h"
#include "tui_widgets.h"

using namespace ftxui;

namespace tona::install {

namespace {

std::vector<std::string> card_limitations(const std::string& id) {
    std::vector<std::string> out;
    const offer::ModelCard* c = offer::model_card(id);
    if (!c) return out;
    for (const offer::Remark& w : c->weaknesses) {
        const std::string text = w.text.empty() ? w.brief : w.text;
        if (!text.empty()) out.push_back(text);
    }
    return out;
}

void append_wrapped(std::vector<std::string>& out, const std::string& text, int width) {
    if (text.empty()) {
        out.emplace_back("");
        return;
    }
    for (std::string& line : ui::wrap_lines(text, width)) out.push_back(std::move(line));
}

int policy_viewport_rows(int rows) { return std::max(6, rows - 9); }

int policy_scroll_delta(const Event& e, int page_step) {
    if (ui::is_down(e) || e == Event::Character('j')) return 1;
    if (ui::is_up(e) || e == Event::Character('k')) return -1;
    if (e == Event::PageDown || ui::is_space(e)) return page_step;
    if (e == Event::PageUp) return -page_step;
    return 0;
}

bool is_policy_decline(const Event& e) {
    return ui::is_back(e) || e == Event::Character('n') || e == Event::Character('N');
}

bool is_policy_accept(const Event& e) {
    return e == Event::Return || e == Event::Character('y') || e == Event::Character('Y');
}

}  // namespace

std::vector<std::string> Wizard::unaccepted_policy_models() const {
    std::vector<std::string> pending;
    const std::string dir = models_dir_of(target_);
    for (const std::string& id : models_of(s())) {
        const CatalogEntry* e = find_entry(id);
        if (!e) continue;
        const UsePolicy p = use_policy_of(*e);
        if (!p.url.empty() && !policy_start_gate(*e, p, dir).empty()) pending.push_back(id);
    }
    return pending;
}

bool Wizard::begin_policy_review() {
    std::vector<std::string> pending = unaccepted_policy_models();
    if (pending.empty()) return false;
    {
        std::lock_guard lk(log_mu_);
        policy_.queue = std::move(pending);
        policy_.index = 0;
    }
    message_.clear();
    view_ = View::Policy;
    start_policy_fetch();
    return true;
}

void Wizard::start_policy_fetch() {
    if (policy_worker_.joinable()) policy_worker_.join();
    std::string id;
    UsePolicy p;
    {
        std::lock_guard lk(log_mu_);
        if (policy_.index >= policy_.queue.size()) return;
        id = policy_.queue[policy_.index];
        const CatalogEntry* e = find_entry(id);
        p = e ? use_policy_of(*e) : UsePolicy{};
        policy_.model_id = id;
        policy_.policy = p;
        policy_.live = {};
        policy_.scroll = 0;
        policy_.changed_since_read = false;
        policy_.state = PolicyLoad::Loading;
    }
    if (!interactive_) {
        finish_policy_fetch(id, p);
        return;
    }
    policy_worker_ = std::thread([this, id = std::move(id), p = std::move(p)] {
        finish_policy_fetch(id, p);
        screen_.PostEvent(Event::Custom);
    });
}

void Wizard::finish_policy_fetch(const std::string& id, const UsePolicy& p) {
    const PolicyText live = p.url.empty() ? PolicyText{} : fetch_policy(policy_source_, p);
    std::lock_guard lk(log_mu_);
    if (policy_.model_id != id) return;
    policy_.live = live;
    policy_.changed_since_read = live.ok && !p.sha256.empty() && live.sha256 != p.sha256;
    policy_.state = live.ok ? PolicyLoad::Ready : PolicyLoad::Failed;
}

// Builds wrapped display lines for the current policy prompt. Caller holds log_mu_.
std::vector<std::string> Wizard::policy_text_lines() const {
    const int width = std::max(40, cols_ - 4);
    std::vector<std::string> out;
    if (const CatalogEntry* e = find_entry(policy_.model_id)) {
        for (const std::string& line : licence_lines(licence_of(*e))) append_wrapped(out, line, width);
    }
    for (const std::string& line : policy_notice(policy_.policy, card_limitations(policy_.model_id)))
        append_wrapped(out, line, width);
    out.emplace_back("");
    if (policy_.state == PolicyLoad::Loading) {
        append_wrapped(out, "Loading use policy from " + policy_.policy.url + "...", width);
    } else if (policy_.state == PolicyLoad::Failed) {
        append_wrapped(out,
                       "The use policy could not be fetched, so it cannot be shown and accepted. "
                       "Check your connection and press r to retry, or Esc to go back.",
                       width);
    } else if (policy_.state == PolicyLoad::Ready) {
        if (policy_.changed_since_read) {
            append_wrapped(out,
                           "The policy changed since " + policy_.policy.read + ", when it was last reviewed for Tona.",
                           width);
            out.emplace_back("");
        }
        append_wrapped(out, policy_.live.text, width);
    }
    return out;
}

Element Wizard::policy_body() {
    std::lock_guard lk(log_mu_);
    const offer::ModelCard* c = offer::model_card(policy_.model_id);
    const std::string display = c ? c->name : policy_.model_id;
    std::string heading = policy_.policy.name + " · " + display;
    if (policy_.queue.size() > 1) heading += std::format(" ({} of {})", policy_.index + 1, policy_.queue.size());
    const std::vector<std::string> all = policy_text_lines();
    const int view_rows = policy_viewport_rows(rows_);
    const int max_scroll = std::max(0, static_cast<int>(all.size()) - view_rows);
    policy_.scroll = std::clamp(policy_.scroll, 0, max_scroll);
    const int shown = std::min(view_rows, static_cast<int>(all.size()) - policy_.scroll);
    Elements l = {ui::title(ui::fit(heading, std::max(20, cols_ - 2))), ui::blank()};
    for (int i = 0; i < view_rows; i++) {
        if (i < shown) {
            const std::string& row = all[static_cast<size_t>(policy_.scroll) + static_cast<size_t>(i)];
            l.push_back(policy_.state == PolicyLoad::Failed && row.starts_with("The use policy could not be fetched")
                            ? ui::bad(row)
                            : ui::plain(row));
        } else {
            l.push_back(ui::blank());
        }
    }
    l.push_back(ui::blank());
    const int first_line = all.empty() ? 0 : policy_.scroll + 1;
    const int last_line = policy_.scroll + shown;
    l.push_back(ui::dim(std::format("Lines {}-{} of {} · Press y or Enter to accept, n or Esc to go back", first_line,
                                    last_line, all.size())));
    if (!message_.empty()) l.push_back(ui::warn(message_));
    return vbox(std::move(l));
}

void Wizard::accept_current_policy() {
    std::string id;
    UsePolicy p;
    PolicyText live;
    {
        std::lock_guard lk(log_mu_);
        if (policy_.state != PolicyLoad::Ready) return;
        id = policy_.model_id, p = policy_.policy, live = policy_.live;
    }
    const CatalogEntry* entry = find_entry(id);
    if (!entry) return void(view_ = View::Pages);
    if (const std::string err = record_acceptance(*entry, p, live, models_dir_of(target_), now_utc()); !err.empty())
        return void(message_ = err);
    bool has_more = false;
    {
        std::lock_guard lk(log_mu_);
        policy_.index++;
        has_more = policy_.index < policy_.queue.size();
    }
    if (has_more) return start_policy_fetch();
    if (policy_worker_.joinable()) policy_worker_.join();
    view_ = View::Pages, message_.clear();
    start_install();
}

bool Wizard::key_policy(const Event& e) {
    if (is_policy_decline(e)) {
        if (policy_worker_.joinable()) policy_worker_.join();
        view_ = View::Pages, message_.clear();
        return true;
    }
    if (const int delta = policy_scroll_delta(e, std::max(1, policy_viewport_rows(rows_) - 2)); delta != 0) {
        std::lock_guard lk(log_mu_);
        policy_.scroll = std::max(0, policy_.scroll + delta);
        return true;
    }
    if (e == Event::Character('r') || e == Event::Character('R')) {
        PolicyLoad st = PolicyLoad::Idle;
        {
            std::lock_guard lk(log_mu_);
            st = policy_.state;
        }
        if (st == PolicyLoad::Failed) start_policy_fetch();
        return true;
    }
    if (is_policy_accept(e)) accept_current_policy();
    return true;
}

}  // namespace tona::install
