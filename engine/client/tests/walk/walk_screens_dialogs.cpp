// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The dialogs: help of each page, the Close dialog, the questions (switch, restart, update, remove, stop, download)
// and the use-policy dialog in each of its states
#include <string>

#include "client/tests/walk/walk_screens.h"

namespace tona::walk {

using namespace tona::client;

namespace {

UiState on_tab(const World& w, const char* tab, const std::string& keys = "",
               const std::string& status = "status-decode.json") {
    UiState s = w.running(status);
    press(s, tab);
    press(s, keys);
    return s;
}

// Down until the cursor row is `id`
void goto_model(UiState& s, const std::string& id) {
    for (int i = 0; i < 200 && s.list.cursor_id != id; i++) {
        const std::vector<ModelRow> rows = model_rows(s);
        if (const ModelRow* row = selected_model(s, rows); row && row->card->id == id) return;
        press(s, kDown);
    }
}

UiState model_dialog(const World& w, const std::string& id, const char* key) {
    UiState s = on_tab(w, "2");
    goto_model(s, id);
    press(s, key);
    return s;
}

UiState update_dialog(const World& w) {
    UiState s = w.running("status-idle.json");
    s.update.enabled = s.update.checks_on = s.update.available = true;
    s.update.version = "1.0.1", s.update.download_mb = 310;
    s.update.changelog =
        "Faster start of the server.\nThe model list shows what fits your machine.\nFixes the log view.";
    press(s, "u");
    return s;
}

// The use policy of the model to download: Enter on the download question opens it, the program fetches the text
UiState policy_dialog(const World& w, PolicyView::State state, bool changed = false, const char* keys = "") {
    UiState s = on_tab(w, "2");
    give_policy(s, w.download_id);
    goto_model(s, w.download_id);
    press(s, "d");
    press(s, kEnter);
    s.policy.state = state;
    if (state == PolicyView::State::Ready) {
        s.policy.text =
            "You may use the model for lawful purposes only. Do not use it to harm others. The publisher may "
            "change these terms. Read the full text on the publisher's page before you go on.\n\nSection 2. "
            "Prohibited uses include generating malware, harassment, and disinformation. Section 3. The "
            "publisher provides the model as it is, without warranty of any kind.";
        s.policy.sha256 = "0123456789abcdef", s.policy.changed = changed;
    }
    press(s, keys);
    return s;
}

}  // namespace

std::vector<Screen> dialog_screens() {
    return {
        {"dialogs/help-start", [](const World& w) { return on_tab(w, "?"); }},
        {"dialogs/help-models", [](const World& w) { return on_tab(w, "2", "?"); }},
        {"dialogs/help-agents", [](const World& w) { return on_tab(w, "3", "?"); }},
        {"dialogs/help-settings", [](const World& w) { return on_tab(w, "4", "?"); }},
        {"dialogs/recommendation",
         [](const World& w) {
             UiState s = on_tab(w, "4");
             s.recommendation.settings = s.config.s;
             s.recommendation.settings.ram_gb = 24, s.recommendation.settings.vram_gb = 14.5;
             s.recommendation.settings.seqs = 2, s.recommendation.settings.ctx_auto = false;
             s.recommendation.settings.ctx = 65536, s.recommendation.settings.oea = true;
             s.modal = Modal::Confirm, s.ask = Ask::Recommendation;
             return s;
         }},
        {"dialogs/leave-unsaved", [](const World& w) { return on_tab(w, "4", std::string(kRight) + "1"); }},
        {"dialogs/close", [](const World& w) { return on_tab(w, "q"); }},
        {"dialogs/close-stop-selected", [](const World& w) { return on_tab(w, "q", kDown); }},
        {"dialogs/close-remember", [](const World& w) { return on_tab(w, "q", " "); }},
        {"dialogs/close-mac",
         [](const World& w) {
             UiState s = on_tab(w, "q");
             s.server.mem.unified = true, s.server.mem.tona_gpu = 15e9;
             return s;
         }},
        {"dialogs/close-idle", [](const World& w) { return on_tab(w, "q", "", "status-idle.json"); }},
        {"dialogs/switch", [](const World& w) { return model_dialog(w, w.other_id, kEnter); }},
        {"dialogs/switch-idle",
         [](const World& w) {
             UiState s = on_tab(w, "2", "", "status-idle.json");
             goto_model(s, w.other_id);
             press(s, kEnter);
             return s;
         }},
        {"dialogs/switch-mac",
         [](const World& w) {
             UiState s = on_tab(w, "2");
             s.offer.fits_by_class = true, s.ram_total_gb = 32, s.vram_total_gb = 24;
             goto_model(s, w.other_id);
             press(s, kEnter);
             return s;
         }},
        {"dialogs/switch-nothing-loaded",
         [](const World& w) {
             UiState s = on_tab(w, "2", "", "status-idle.json");
             s.loaded_id.clear();
             goto_model(s, w.other_id);
             press(s, kEnter);
             return s;
         }},
        {"dialogs/restart", [](const World& w) { return on_tab(w, "r"); }},
        {"dialogs/restart-idle", [](const World& w) { return on_tab(w, "r", "", "status-idle.json"); }},
        {"dialogs/stop", [](const World& w) { return on_tab(w, "x"); }},
        {"dialogs/update", update_dialog},
        {"dialogs/remove", [](const World& w) { return model_dialog(w, w.other_id, "x"); }},
        {"dialogs/download", [](const World& w) { return model_dialog(w, w.download_id, "d"); }},
        {"dialogs/policy-loading", [](const World& w) { return policy_dialog(w, PolicyView::State::Loading); }},
        {"dialogs/policy-failed", [](const World& w) { return policy_dialog(w, PolicyView::State::Failed); }},
        {"dialogs/policy-ready", [](const World& w) { return policy_dialog(w, PolicyView::State::Ready); }},
        {"dialogs/policy-changed", [](const World& w) { return policy_dialog(w, PolicyView::State::Ready, true); }},
        {"dialogs/policy-scrolled",
         [](const World& w) { return policy_dialog(w, PolicyView::State::Ready, false, " "); }},
    };
}

std::vector<Screen> all_screens() {
    std::vector<Screen> out;
    for (auto* group : {&start_screens, &page_screens, &dialog_screens, &fault_screens})
        for (Screen& s : group()) out.push_back(std::move(s));
    return out;
}

}  // namespace tona::walk
