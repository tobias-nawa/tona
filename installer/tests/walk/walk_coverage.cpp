// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The screen list against the enums of the wizard. The switches have no `default`: a page, view or step state that is
// added to the wizard fails to compile here until it is named, and the walker fails until the list has a screen for it.
#include <map>
#include <set>

#include "tests/walk/walk_check.h"

namespace tona::walk {

namespace sc = tona::test::screen;

namespace {

// The glyph of each state of a step, as the screen shows it (a character as well as a color)
const char* step_glyph(in::StepState s) {
    switch (s) {
        case in::StepState::Waiting:
            return "·";
        case in::StepState::Running:
            return "▸";
        case in::StepState::Done:
            return "✓";
        case in::StepState::Failed:
            return "✗";
    }
    return "";
}

// The text of each state of the licence page that a person can read
const char* policy_text(in::PolicyLoad s) {
    switch (s) {
        case in::PolicyLoad::Idle:
            return "";  // not on screen: the page opens with the fetch already running
        case in::PolicyLoad::Loading:
            return "Fetching the terms of the publishers now.";
        case in::PolicyLoad::Ready:
            return "Enter/y accept and install";
        case in::PolicyLoad::Failed:
            return "could not be fetched";
    }
    return "";
}

const char* view_name(in::View v) {
    switch (v) {
        case in::View::Pages:
            return "pages";
        case in::View::Options:
            return "options";
        case in::View::Details:
            return "details";
        case in::View::Advanced:
            return "advanced";
        case in::View::Help:
            return "help";
        case in::View::NoGpu:
            return "no graphics card";
        case in::View::NoSpace:
            return "no space";
        case in::View::Policy:
            return "licence";
        case in::View::Failed:
            return "download failed";
        case in::View::Plan:
            return "steps";
    }
    return "";
}

const char* page_name(in::Page p) {
    switch (p) {
        case in::Page::Machine:
            return "hardware";
        case in::Page::Tasks:
            return "welcome";
        case in::Page::Review:
            return "models";
    }
    return "";
}

}  // namespace

sc::Findings check_distinct(const std::vector<Screen>& screens, const std::vector<Reached>& reached) {
    sc::Findings out;
    std::map<std::string, std::string> seen;
    for (size_t i = 0; i < screens.size() && i < reached.size(); i++) {
        const std::pair<std::string, std::string> stored[] = {
            {screens[i].path + ".txt", reached[i].snapshot},
            {small_snapshot_path(screens[i]), reached[i].small_snapshot}};
        for (const auto& [name, text] : stored) {
            if (text.empty()) continue;
            const std::string key = (name.starts_with("small/") ? "80x24 " : "120x40 ") + text;
            const auto [it, fresh] = seen.emplace(key, name);
            if (!fresh) out.push_back(name + " and " + it->second + " are byte-identical: change one or remove it");
        }
    }
    return out;
}

sc::Findings check_coverage(const std::vector<Screen>& screens, const std::vector<Reached>& reached) {
    sc::Findings out;
    std::set<int> views;
    std::set<int> pages;
    std::string all_text;
    for (const Reached& r : reached) {
        views.insert(static_cast<int>(r.view));
        if (r.view == in::View::Pages) pages.insert(static_cast<int>(r.page));
        all_text += r.text;
    }
    // Keep Failed the last view: the loop ends there
    for (int v = 0; v <= static_cast<int>(in::View::Failed); v++)
        if (!views.contains(v))
            out.push_back(std::string("no screen of the list shows the view \"") + view_name(static_cast<in::View>(v)) +
                          "\"");
    for (int p = 0; p <= static_cast<int>(in::Page::Review); p++)
        if (!pages.contains(p))
            out.push_back(std::string("no screen of the list shows the page \"") + page_name(static_cast<in::Page>(p)) +
                          "\"");
    for (const in::StepState s :
         {in::StepState::Waiting, in::StepState::Running, in::StepState::Done, in::StepState::Failed})
        if (!all_text.contains(step_glyph(s)))
            out.push_back(std::string("no screen shows a step with the mark ") + step_glyph(s));
    for (const in::PolicyLoad s :
         {in::PolicyLoad::Idle, in::PolicyLoad::Loading, in::PolicyLoad::Ready, in::PolicyLoad::Failed})
        if (!all_text.contains(policy_text(s)))
            out.push_back(std::string("no screen shows the licence page with \"") + policy_text(s) + "\"");
    if (screens.size() != reached.size()) out.emplace_back("a screen of the list was not walked");
    return out;
}

}  // namespace tona::walk
