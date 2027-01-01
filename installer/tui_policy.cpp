// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Licenses page of the guided setup: one page for all chosen models (licence and extra terms with their link); the
// live text of every use policy is fetched and recorded on acceptance before any model with a policy downloads.
#include <algorithm>
#include <format>
#include <string>
#include <vector>

#include "core/catalog.h"
#include "core/policy/use_policy.h"
#include "core/release/licence.h"
#include "offer/offer.h"
#include "tui.h"
#include "tui_widgets.h"
#include "update/fsutil.h"
#include "update/layout.h"

using namespace ftxui;

namespace tona::install {

namespace {

constexpr int kNameCol = 30;  // the names of the models, then their licences

bool is_policy_decline(const Event& e) {
    return ui::is_back(e) || e == Event::Character('n') || e == Event::Character('N');
}

bool is_policy_accept(const Event& e) {
    return e == Event::Return || e == Event::Character('y') || e == Event::Character('Y');
}

// What the page says when a publisher's terms could not be fetched: the retry and the way on that needs no network,
// which is leaving the models whose terms are out of reach behind
Elements unreachable_rows(int fetches, const std::vector<std::string>& unreachable, int cols) {
    Elements l;
    const std::string again = fetches > 1 ? std::format(" (tried {} times)", fetches) : "";
    for (const std::string& w : ui::wrap_lines(
             "A publisher's terms could not be fetched" + again + ". Check your connection and press r to retry.",
             std::max(40, cols - 2)))
        l.push_back(ui::bad(w));
    std::string names;
    for (const std::string& id : unreachable) {
        const offer::ModelCard* card = offer::model_card(id);
        names += (names.empty() ? "" : ", ") + (card ? card->name : id);
    }
    const std::string way_on =
        "Or press Esc and untick " + names + ": setup goes on without " + (unreachable.size() > 1 ? "them." : "it.");
    for (const std::string& w : ui::wrap_lines(way_on, std::max(40, cols - 2))) l.push_back(ui::plain(w));
    return l;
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
        policy_.policies.clear(), policy_.live.assign(policy_.queue.size(), PolicyText{});
        policy_.drift.assign(policy_.queue.size(), false);
        for (const std::string& id : policy_.queue) {
            const CatalogEntry* e = find_entry(id);
            policy_.policies.push_back(e ? use_policy_of(*e) : UsePolicy{});
        }
    }
    message_.clear();
    view_ = View::Policy;
    start_policy_fetch();
    return true;
}

// Fetches the live text of every pending policy: it is what the acceptance records
void Wizard::start_policy_fetch() {
    if (policy_worker_.joinable()) policy_worker_.join();
    {
        std::lock_guard lk(log_mu_);
        policy_.state = PolicyLoad::Loading;
    }
    if (!interactive_) {
        finish_policy_fetch();
        return;
    }
    policy_worker_ = std::thread([this] {
        finish_policy_fetch();
        screen_.PostEvent(Event::Custom);
    });
}

void Wizard::finish_policy_fetch() {
    std::vector<UsePolicy> policies;
    {
        std::lock_guard lk(log_mu_);
        policies = policy_.policies;
    }
    std::vector<PolicyText> live;
    live.reserve(policies.size());
    for (const UsePolicy& p : policies) live.push_back(p.url.empty() ? PolicyText{} : fetch_policy(policy_source_, p));
    std::lock_guard lk(log_mu_);
    policy_.live = std::move(live);
    bool all_ok = true;
    for (size_t i = 0; i < policy_.live.size(); ++i) {
        const PolicyText& l = policy_.live[i];
        all_ok = all_ok && l.ok;
        // A page that differs from the text reviewed for Tona is a review matter, not something the user decides here
        policy_.drift[i] = l.ok && !policy_.policies[i].sha256.empty() && l.sha256 != policy_.policies[i].sha256;
    }
    policy_.state = all_ok ? PolicyLoad::Ready : PolicyLoad::Failed;
    policy_.fetches++;
}

// The rows of the page: every chosen model with its licence, and the extra terms with their link beneath
Elements Wizard::policy_rows() const {
    Elements l;
    for (const std::string& id : models_of(s())) {
        const CatalogEntry* e = find_entry(id);
        if (!e) continue;
        const offer::ModelCard* card = offer::model_card(id);
        std::string licence = licence_of(*e).name;
        const UsePolicy p = use_policy_of(*e);
        if (!p.url.empty()) licence += " + " + p.name;
        l.push_back(hbox({ui::plain(ui::pad(card ? card->name : id, kNameCol)),
                          ui::plain(ui::fit(licence, std::max(10, cols_ - kNameCol - 2)))}));
        if (!p.url.empty()) l.push_back(ui::dim(ui::fit("    " + p.url, std::max(20, cols_ - 2))));
    }
    return l;
}

Element Wizard::policy_body() {
    Elements l = {ui::title("Licenses"), ui::blank()};
    for (Element& r : policy_rows()) l.push_back(std::move(r));
    l.push_back(ui::blank());
    l.push_back(ui::plain("The weights come from the publishers. Their terms bind you directly."));
    l.push_back(ui::plain("If you open Tona's API to others, pass the terms on."));
    PolicyLoad state = PolicyLoad::Idle;
    int fetches = 0;
    std::vector<std::string> unreachable;  // the models whose terms could not be fetched
    {
        std::lock_guard lk(log_mu_);
        state = policy_.state;
        fetches = policy_.fetches;
        for (size_t i = 0; state == PolicyLoad::Failed && i < policy_.live.size(); ++i)
            if (!policy_.live[i].ok) unreachable.push_back(policy_.queue[i]);
    }
    if (state == PolicyLoad::Ready) {
        l.push_back(ui::blank());
        l.push_back(ui::title("Accept these terms and install?"));
    }
    if (state == PolicyLoad::Loading) l.push_back(ui::dim("Fetching the terms of the publishers now."));
    if (state == PolicyLoad::Failed)
        for (Element& r : unreachable_rows(fetches, unreachable, cols_)) l.push_back(std::move(r));
    if (!message_.empty()) l.push_back(ui::warn(message_));
    return vbox(std::move(l));
}

// Records the acceptance of every pending policy exactly as before: the live text, next to the model files
void Wizard::accept_policies() {
    std::vector<std::string> queue;
    std::vector<UsePolicy> policies;
    std::vector<PolicyText> live;
    {
        std::lock_guard lk(log_mu_);
        if (policy_.state != PolicyLoad::Ready) return;
        queue = policy_.queue, policies = policy_.policies, live = policy_.live;
    }
    // The record creates the folders of the model: the install root must exist as the owner's alone first, or the
    // install that follows refuses it ("install root is open to others")
    try {
        update::ensure_private_root(update::Layout{target_.root});
    } catch (const std::exception& ex) {
        return void(message_ = ex.what());
    }
    for (size_t i = 0; i < queue.size(); ++i) {
        const CatalogEntry* entry = find_entry(queue[i]);
        if (!entry) continue;
        if (const std::string err = record_acceptance(*entry, policies[i], live[i], models_dir_of(target_), now_utc());
            !err.empty())
            return void(message_ = err);
    }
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
    if (e == Event::Character('r') || e == Event::Character('R')) {
        PolicyLoad st = PolicyLoad::Idle;
        {
            std::lock_guard lk(log_mu_);
            st = policy_.state;
        }
        if (st == PolicyLoad::Failed) start_policy_fetch();
        return true;
    }
    if (is_policy_accept(e)) accept_policies();
    return true;
}

}  // namespace tona::install
