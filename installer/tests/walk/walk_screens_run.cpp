// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The licence page, the installation while it runs (download, verification), the Finish page and the last page.
#include "tests/walk/walk_screens.h"

namespace tona::walk {

namespace {

// The steps run; the model step reports `phase` at `done` of `total` bytes and waits there
Screen running(const std::string& path, in::Phase phase, uint64_t done, uint64_t total,
               const std::string& after_keys = "") {
    return {path, [=](World& w) {
                auto rig = std::make_unique<Rig>(w, pc_16gb());
                rig->hold_at(phase, done, total);
                rig->keys("enter enter");
                rig->settle();
                if (!after_keys.empty()) rig->keys(after_keys);
                return rig;
            }};
}

// The steps ran to the end
Screen finished(const std::string& path, const std::string& after_keys) {
    return {path, [=](World& w) {
                auto rig = std::make_unique<Rig>(w, pc_16gb());
                rig->keys("enter enter");
                rig->finish();
                if (!after_keys.empty()) rig->keys(after_keys);
                return rig;
            }};
}

// The steps ran to the end after keys on the first pages (a different choice of models or options)
Screen finished_after(const std::string& path, const std::string& first_keys, const std::string& after_keys) {
    return {path, [=](World& w) {
                auto rig = std::make_unique<Rig>(w, pc_16gb());
                rig->keys(first_keys);
                rig->finish();
                if (!after_keys.empty()) rig->keys(after_keys);
                return rig;
            }};
}

// The steps ran to the end on a config without an API key: the last page has no key row and no [k] in its footer
Screen finished_without_key(const std::string& path, const std::string& after_keys) {
    return {path, [=](World& w) {
                auto rig = std::make_unique<Rig>(w, pc_16gb(), Net::Ok, "TONA_PORT=8662\nTONA_API_KEY_FILE=none\n");
                rig->keys("enter enter");
                rig->finish();
                if (!after_keys.empty()) rig->keys(after_keys);
                return rig;
            }};
}

Screen licence(const std::string& path, Terms terms, const std::string& keys, bool install_runs = false,
               bool interactive = false) {
    return {path, [=](World& w) {
                auto rig = std::make_unique<Rig>(w, pc_16gb());
                rig->terms(terms);
                rig->keys("enter");
                if (interactive) rig->wizard().set_interactive(true);  // the terms come in on a thread, as for a person
                rig->keys(keys);
                if (install_runs) rig->finish();
                return rig;
            }};
}

}  // namespace

std::vector<Screen> run_screens() {
    std::vector<Screen> v;
    v.push_back(licence("licence/ready", Terms::Reachable, "down space enter"));
    v.push_back(licence("licence/loading", Terms::Slow, "down space enter", false, true));
    v.back().probe_keys = false;  // the page changes by itself after 1.5 s; the footer is the one of licence/ready
    v.push_back(licence("licence/help", Terms::Reachable, "down space enter ?"));
    v.push_back(licence("licence/unreachable", Terms::Unreachable, "down space enter"));
    v.push_back(licence("licence/declined", Terms::Reachable, "down space enter n"));
    v.push_back(licence("licence/accepted", Terms::Reachable, "down space enter enter", true));
    v.push_back(running("run/downloading", in::Phase::Download, 12'300'000'000, 21'700'000'000));
    v.push_back(running("run/downloading-start", in::Phase::Download, 0, 21'700'000'000));
    v.push_back(running("run/verifying", in::Phase::Verify, 8'000'000'000, 21'700'000'000));
    v.push_back(running("run/log", in::Phase::Download, 12'300'000'000, 21'700'000'000, "l"));
    v.push_back(running("run/quit-asked", in::Phase::Download, 12'300'000'000, 21'700'000'000, "q"));
    v.push_back(running("run/help", in::Phase::Download, 12'300'000'000, 21'700'000'000, "?"));
    v.push_back(finished("finish/page", ""));
    v.push_back(finished("finish/one-off", "down space"));
    v.push_back(finished("finish/updates-off", "down down down space"));
    v.push_back(finished("finish/help", "?"));
    v.push_back(finished("ready/page", "enter"));
    v.push_back(finished("ready/key", "enter k"));
    v.push_back(finished_without_key("ready/no-key", "enter"));
    v.push_back(finished("ready/log", "enter l"));
    // Only the audio models ticked: no model name to show and no use for coding agents
    v.push_back(finished_after("ready/audio-only", "enter space enter enter", "enter"));
    // "Command tona" off on the advanced page (its 13th row): the page names the program by its path
    v.push_back(finished_after("ready/no-command",
                               "enter e down down down down down down down down down down down down space esc "
                               "enter enter",
                               "enter"));
    return v;
}

}  // namespace tona::walk
